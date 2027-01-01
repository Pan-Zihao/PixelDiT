from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.fx.experimental.symbolic_shapes import guard_scalar

from pixdit_core.modules import (
    ClassEmbedder,
    FinalLayer,
    FeedForward,
    MLP,
    RMSNorm,
    RotaryAttention,
    TimestepConditioner,
    apply_adaln,
    get_2d_sincos_pos_embed,
    get_2d_sincos_pos_embed_from_grid,
    precompute_freqs_cis_2d,
    rotary_cos_sin,
)


@torch.compiler.assume_constant_result
def _build_rotary_cache_entry(rope_fn: Callable, dim: int, height: int, width: int, device: torch.device):
    # This table depends only on the static head geometry and the runtime cache key.
    # Evaluate polar once at trace time, keeping complex tensors out of cold graphs too.
    # Materialize normal tensors so inference-first models can subsequently train.
    with torch.inference_mode(False):
        return rotary_cos_sin(rope_fn(dim, height, width).to(device))


def _cached_rotary(cache: dict, rope_fn: Callable, dim: int, height: int, width: int, device: torch.device):
    key = (height, width, device)
    if key not in cache:
        # Guard only the table geometry when Dynamo generalizes input shapes.
        cache[key] = _build_rotary_cache_entry(
            rope_fn, guard_scalar(dim), guard_scalar(height), guard_scalar(width), device
        )
    return cache[key]


class PatchTokenEmbedder(nn.Module):
    def __init__(
            self,
            in_chans: int = 3,
            embed_dim: int = 768,
            norm_layer = None,
            bias: bool = True,
    ):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Linear(in_chans, embed_dim, bias=bias)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x


class AugmentedDiTBlock(nn.Module):
    def __init__(self, hidden_size, groups, mlp_ratio=4.0, adaLN_modulation=None):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.attn = RotaryAttention(hidden_size, num_heads=groups, qkv_bias=False)
        self.norm2 = RMSNorm(hidden_size, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = FeedForward(hidden_size, mlp_hidden_dim)
        self.adaLN_modulation = adaLN_modulation if adaLN_modulation is not None else nn.Sequential(
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, pos, mask=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(apply_adaln(self.norm1(x), shift_msa, scale_msa), pos, mask=mask)
        x = x + gate_mlp * self.mlp(apply_adaln(self.norm2(x), shift_mlp, scale_mlp))
        return x


class PixelTokenEmbedder(nn.Module):
    def __init__(self, in_channels: int, hidden_size_output: int, use_pixel_abs_pos: bool = True):
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_size_output = int(hidden_size_output)
        self.use_pixel_abs_pos = bool(use_pixel_abs_pos)
        self.proj = nn.Linear(self.in_channels, self.hidden_size_output, bias=True)
        self._pos_cache = dict()

    def _fetch_pixel_pos_image(self, height: int, width: int, device, dtype):
        if height == width:
            key = ("image", height, width)
            if key in self._pos_cache:
                pe = self._pos_cache[key]
                return pe.to(device=device, dtype=dtype)
            pos_np = get_2d_sincos_pos_embed(self.hidden_size_output, height)
            pos = torch.from_numpy(pos_np).to(device=device, dtype=dtype)
            self._pos_cache[key] = pos
            return pos
        else:
            key = ("image", height, width)
            if key in self._pos_cache:
                pe = self._pos_cache[key]
                return pe.to(device=device, dtype=dtype)
            grid_h = np.arange(height, dtype=np.float32)
            grid_w = np.arange(width, dtype=np.float32)
            grid = np.meshgrid(grid_w, grid_h)
            grid = np.stack(grid, axis=0).reshape(2, 1, height, width)
            pos_np = get_2d_sincos_pos_embed_from_grid(self.hidden_size_output, grid)
            pos = torch.from_numpy(pos_np).to(device=device, dtype=dtype)
            self._pos_cache[key] = pos
            return pos

    def forward(self, inputs: torch.Tensor, img_height: int = None, img_width: int = None, patch_size: int = None):
        if inputs.dim() != 4:
            raise ValueError("PixelTokenEmbedder expects inputs of shape [B,C,H,W]")
        assert img_height is not None and img_width is not None and patch_size is not None
        B, C, H, W = inputs.shape
        assert H == img_height and W == img_width
        assert (H % patch_size == 0) and (W % patch_size == 0)
        Hs, Ws = H // patch_size, W // patch_size
        P2 = patch_size * patch_size
        x = inputs.permute(0, 2, 3, 1).contiguous()
        x = self.proj(x)
        if self.use_pixel_abs_pos:
            pos_full = self._fetch_pixel_pos_image(H, W, inputs.device, inputs.dtype)
            pos_full = pos_full.view(H, W, self.hidden_size_output)
            x = x + pos_full.unsqueeze(0)
        x = x.view(B, Hs, patch_size, Ws, patch_size, self.hidden_size_output)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(B * Hs * Ws, P2, self.hidden_size_output)
        return x


class PiTBlock(nn.Module):
    def __init__(
        self,
        pixel_hidden_size: int,
        patch_hidden_size: int,
        patch_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_hidden_size: Optional[int] = None,
        attn_num_heads: Optional[int] = None,
        rope_fn=None,
        adaln_post_modulation: bool = False,
    ):
        super().__init__()
        self.pixel_dim = int(pixel_hidden_size)
        self.context_dim = int(patch_hidden_size)
        self.patch_size = int(patch_size)
        self.attn_dim = int(attn_hidden_size) if attn_hidden_size is not None else self.context_dim
        self.num_heads = int(attn_num_heads) if attn_num_heads is not None else int(num_heads)
        assert (
            self.attn_dim % self.num_heads == 0
        ), "pixel attention hidden size must be divisible by pixel num_heads"
        p2 = self.patch_size * self.patch_size
        self.compress_to_attn = nn.Linear(p2 * self.pixel_dim, self.attn_dim, bias=True)
        self.expand_from_attn = nn.Linear(self.attn_dim, p2 * self.pixel_dim, bias=True)
        self.norm1 = RMSNorm(self.pixel_dim, eps=1e-6)
        self.attn = RotaryAttention(self.attn_dim, num_heads=self.num_heads, qkv_bias=False)
        self.norm2 = RMSNorm(self.pixel_dim, eps=1e-6)
        self.mlp = MLP(self.pixel_dim, mlp_ratio=mlp_ratio, drop=0.0)
        self.adaln_post_modulation = bool(adaln_post_modulation)
        n_mod = 4 if self.adaln_post_modulation else 6
        self.adaLN_modulation = nn.Sequential(nn.Linear(self.context_dim, n_mod * self.pixel_dim * p2, bias=True))
        self._pos_cache = dict()
        self._rope_fn = rope_fn if rope_fn is not None else precompute_freqs_cis_2d

    def _fetch_pos(self, height: int, width: int, device):
        return _cached_rotary(self._pos_cache, self._rope_fn, self.attn_dim // self.num_heads, height, width, device)

    def forward(self, x: torch.Tensor, s_cond: torch.Tensor, image_height: int, image_width: int, patch_size: int, mask=None) -> torch.Tensor:
        BL, P2, C = x.shape
        if C != self.pixel_dim:
            raise ValueError(f"PiTBlock expected pixel_dim={self.pixel_dim}, got {C}")
        assert (image_height % patch_size == 0) and (image_width % patch_size == 0)
        Hs, Ws = image_height // patch_size, image_width // patch_size
        L = Hs * Ws
        B = BL // L
        n_mod = 4 if self.adaln_post_modulation else 6
        cond_params = self.adaLN_modulation(s_cond).view(BL, P2, n_mod * self.pixel_dim)
        if self.adaln_post_modulation:
            scale1, shift1, scale2, shift2 = torch.chunk(cond_params, 4, dim=-1)
            x_norm = self.norm1(x)
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = torch.chunk(cond_params, 6, dim=-1)
            x_norm = apply_adaln(self.norm1(x), shift_msa, scale_msa)
        x_flat = x_norm.view(BL, P2 * self.pixel_dim)
        x_comp = self.compress_to_attn(x_flat).view(B, L, self.attn_dim)
        pos_comp = self._fetch_pos(Hs, Ws, x.device)
        attn_out = self.attn(x_comp, pos_comp, mask)
        attn_flat = self.expand_from_attn(attn_out.view(B * L, self.attn_dim))
        attn_exp = attn_flat.view(BL, P2, self.pixel_dim)
        if self.adaln_post_modulation:
            x = x + attn_exp * (1 + scale1) + shift1
            mlp_out = self.mlp(self.norm2(x))
            x = x + mlp_out * (1 + scale2) + shift2
        else:
            x = x + gate_msa * attn_exp
            mlp_out = self.mlp(apply_adaln(self.norm2(x), shift_mlp, scale_mlp))
            x = x + gate_mlp * mlp_out
        return x


class PixDiT(nn.Module):
    def __init__(
        self,
        in_channels=4,
        num_groups=12,
        hidden_size=1152,
        pixel_hidden_size=64,
        patch_depth=18,
        pixel_depth=4,
        patch_size=2,
        num_classes=1000,
        use_pixel_abs_pos=True,
        pit_adaln_post_modulation=False,
        bottleneck_dim: Optional[int] = None,
        prediction_type: str = "v",
    ):
        super().__init__()
        if prediction_type not in ("v", "x"):
            raise ValueError(f"Expected prediction_type 'v' or 'x', got {prediction_type!r}")
        self.prediction_type = str(prediction_type)
        self.in_channels = int(in_channels)
        self.out_channels = int(in_channels)
        self.hidden_size = int(hidden_size)
        self.num_groups = int(num_groups)
        self.patch_depth = int(patch_depth)
        self.pixel_depth = int(pixel_depth)
        self.patch_size = int(patch_size)
        self.pixel_hidden_size = int(pixel_hidden_size)
        self.num_classes = int(num_classes)
        self.use_pixel_abs_pos = bool(use_pixel_abs_pos)
        self.pit_adaln_post_modulation = bool(pit_adaln_post_modulation)
        self.bottleneck_dim = int(bottleneck_dim) if bottleneck_dim is not None else None
        if self.pixel_depth <= 0:
            raise ValueError("PixDiT expects pixel_depth > 0 to preserve the dual-level pipeline")
        if self.bottleneck_dim is not None and self.bottleneck_dim <= 0:
            raise ValueError(f"bottleneck_dim must be positive (got {bottleneck_dim})")

        self.pixel_embedder = PixelTokenEmbedder(self.in_channels, self.pixel_hidden_size, use_pixel_abs_pos=self.use_pixel_abs_pos)
        self.s_embedder = PatchTokenEmbedder(self.in_channels * self.patch_size ** 2, self.hidden_size, bias=True)
        self.t_embedder = TimestepConditioner(self.hidden_size)
        self.y_embedder = ClassEmbedder(self.num_classes + 1, self.hidden_size)

        self.final_layer = FinalLayer(self.pixel_hidden_size, self.out_channels)
        self.patch_blocks = nn.ModuleList(
            [AugmentedDiTBlock(self.hidden_size, self.num_groups) for _ in range(self.patch_depth)]
        )
        if self.bottleneck_dim is not None:
            # Implicit latent space bottleneck (RG Eq. 4): u = h W_down, r = u W_up.
            self.bottleneck_down: Optional[nn.Linear] = nn.Linear(self.hidden_size, self.bottleneck_dim, bias=False)
            self.bottleneck_up: Optional[nn.Linear] = nn.Linear(self.bottleneck_dim, self.hidden_size, bias=False)
        else:
            self.bottleneck_down = None
            self.bottleneck_up = None
        self.pixel_blocks = nn.ModuleList(
            [
                PiTBlock(
                    self.pixel_hidden_size,
                    self.hidden_size,
                    patch_size=self.patch_size,
                    num_heads=self.num_groups,
                    mlp_ratio=4.0,
                    adaln_post_modulation=self.pit_adaln_post_modulation,
                )
                for _ in range(self.pixel_depth)
            ]
        )
        self.initialize_weights()
        self.precompute_pos = dict()

    def fetch_pos(self, height, width, device):
        return _cached_rotary(
            self.precompute_pos, precompute_freqs_cis_2d, self.hidden_size // self.num_groups, height, width, device
        )

    def initialize_weights(self):
        w = self.s_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.s_embedder.proj.bias, 0)
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)
        for block in self.patch_blocks:
            nn.init.zeros_(block.adaLN_modulation[0].weight)
            nn.init.zeros_(block.adaLN_modulation[0].bias)
        for block in self.pixel_blocks:
            nn.init.zeros_(block.adaLN_modulation[0].weight)
            nn.init.zeros_(block.adaLN_modulation[0].bias)
        if self.bottleneck_down is not None and self.bottleneck_up is not None:
            nn.init.xavier_uniform_(self.bottleneck_down.weight)
            nn.init.xavier_uniform_(self.bottleneck_up.weight)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        p = self.patch_size
        Hs, Ws = H // p, W // p
        # Keep the channel-first column layout and strides consumed by s_embedder.
        columns = x.reshape(B, C, Hs, p, Ws, p).permute(0, 1, 3, 5, 2, 4).contiguous()
        return columns.view(B, C * p * p, Hs * Ws).transpose(1, 2)

    def _unpatchify(self, pixels: torch.Tensor, B: int, H: int, W: int) -> torch.Tensor:
        p, C = self.patch_size, self.out_channels
        pixels = pixels.reshape(B, H // p, W // p, p, p, C)
        return pixels.permute(0, 5, 1, 3, 2, 4).contiguous().view(B, C, H, W)

    def _encode_patches(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        y: torch.Tensor,
        pos,
        mask=None,
    ) -> torch.Tensor:
        B = x.shape[0]
        x_patches = self._patchify(x)
        y_emb = self.y_embedder(y).view(B, 1, self.hidden_size)
        c = nn.functional.silu(t_emb + y_emb)
        s = self.s_embedder(x_patches)
        for block in self.patch_blocks:
            s = block(s, c, pos, mask)
        if self.bottleneck_down is not None and self.bottleneck_up is not None:
            s = self.bottleneck_up(self.bottleneck_down(s))
        return s

    def _decode_pixels(
        self,
        x_pixels: torch.Tensor,
        s_cond: torch.Tensor,
        B: int,
        H: int,
        W: int,
        mask=None,
    ) -> torch.Tensor:
        for blk in self.pixel_blocks:
            x_pixels = blk(x_pixels, s_cond, H, W, self.patch_size, mask)
        x_pixels = self.final_layer(x_pixels)
        return self._unpatchify(x_pixels, B, H, W)

    def forward(
        self,
        x,
        t,
        y,
        s=None,
        mask=None,
        rep_drop_mask: Optional[torch.Tensor] = None,
        rg_teacher: bool = False,
        decode_uncond_only: bool = False,
    ):
        B, _, H, W = x.shape
        Hs, Ws = H // self.patch_size, W // self.patch_size
        t_emb = self.t_embedder(t.view(-1)).view(B, -1, self.hidden_size)

        if rg_teacher:
            # Tier-A lossless RG teacher: 1x encoder + 1x pixel_embedder + single fused 2B PiT decoder pass.
            if mask is not None:
                raise ValueError("rg_teacher fused 2B path requires mask=None")
            pos = self.fetch_pos(Hs, Ws, x.device)
            r = self._encode_patches(x, t_emb, y, pos, mask=None)
            s_with = nn.functional.silu(t_emb + r)
            s_without = nn.functional.silu(t_emb).expand_as(s_with)
            length = s_with.shape[1]
            s_both = torch.cat([s_with, s_without], dim=0).reshape(2 * B * length, self.hidden_size)
            x_pixels = self.pixel_embedder(x, img_height=H, img_width=W, patch_size=self.patch_size)
            x_pixels_both = torch.cat([x_pixels, x_pixels], dim=0)
            out_both = self._decode_pixels(x_pixels_both, s_both, 2 * B, H, W, mask=None)
            v_with, v_without = out_both.chunk(2, dim=0)
            return v_with - v_without

        if decode_uncond_only:
            # Tier-A online RG teacher branch: decode with r=0 (zero encoder compute).
            length = Hs * Ws
            s_without = nn.functional.silu(t_emb).expand(B, length, self.hidden_size)
            s_cond = s_without.reshape(B * length, self.hidden_size)
            x_pixels = self.pixel_embedder(x, img_height=H, img_width=W, patch_size=self.patch_size)
            return self._decode_pixels(x_pixels, s_cond, B, H, W, mask=mask)

        pos = self.fetch_pos(Hs, Ws, x.device)
        if s is None:
            r = self._encode_patches(x, t_emb, y, pos, mask=mask)
            if rep_drop_mask is not None:
                # Multiply by 0/1 mask (keeps encoder & bottleneck in autograd for DDP find_unused_parameters=False).
                keep = (~rep_drop_mask).to(dtype=r.dtype).view(B, 1, 1)
                r = r * keep
            s = nn.functional.silu(t_emb + r)
        batch_size, length, _ = s.shape
        s_cond = s.reshape(batch_size * length, self.hidden_size)
        x_pixels = self.pixel_embedder(x, img_height=H, img_width=W, patch_size=self.patch_size)
        return self._decode_pixels(x_pixels, s_cond, B, H, W, mask=mask)
