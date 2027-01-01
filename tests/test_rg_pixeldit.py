"""Parity, fullgraph compile, zero-host-sync, and 2-GPU NCCL DDP preemption gates for RG on PixelDiT."""

from __future__ import annotations

import copy
import json
import os
import random
import signal
import subprocess
import sys
import warnings
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import lightning.pytorch as pl
import numpy as np
import pytest
import torch
import yaml
from torch import nn
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "c2i"))
sys.path.insert(0, str(ROOT))

from pixdit_core.pixeldit_c2i import PixDiT  # noqa: E402
from src.data import DataModule  # noqa: E402
from src.diffusion import FMTrainer, LinearScheduler, RGTrainer  # noqa: E402
from src.lightning import LightningModel  # noqa: E402
from src.utils import CheckpointHook, SimpleEMA  # noqa: E402

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA)]
RG_CONFIG = ROOT / "c2i/configs/pix256_xl_norepa_rg.yaml"
RG_START20_CONFIG = ROOT / "c2i/configs/pix256_xl_norepa_rg_start20ep.yaml"


def _tiny_pixdit(*, bottleneck_dim: int | None = 8) -> PixDiT:
    net = PixDiT(
        in_channels=3,
        patch_size=2,
        hidden_size=32,
        num_groups=4,
        pixel_hidden_size=8,
        patch_depth=2,
        pixel_depth=1,
        num_classes=10,
        bottleneck_dim=bottleneck_dim,
    )
    with torch.no_grad():
        for layer in (
            net.final_layer.linear,
            *(b.adaLN_modulation[0] for b in [*net.patch_blocks, *net.pixel_blocks]),
        ):
            nn.init.normal_(layer.weight, std=0.03)
            nn.init.normal_(layer.bias, std=0.03)
    return net


class _Images(Dataset):
    def __len__(self):
        return 24

    def __getitem__(self, index):
        return torch.full((3, 8, 8), (index * 11) % 256, dtype=torch.uint8), index % 10, {}


def test_rg_config_aligns_with_pixelu_and_paper_protocol():
    cfg = yaml.safe_load(RG_CONFIG.read_text(encoding="utf-8"))
    assert cfg["seed_everything"] == 5000
    assert cfg["per_run_seed"] is False
    assert cfg["auto_resume"] is True
    assert cfg["data"]["seed"] == 5000
    assert cfg["trainer"]["limit_val_batches"] == 0
    assert cfg["trainer"]["val_check_interval"] is None
    assert cfg["trainer"]["max_steps"] == 400320

    den = cfg["model"]["denoiser"]["init_args"]
    assert den["bottleneck_dim"] == 256
    assert den["hidden_size"] == 1152 and den["patch_depth"] == 26 and den["pixel_depth"] == 4

    tr = cfg["model"]["diffusion_trainer"]
    assert tr["class_path"] == "src.diffusion.RGTrainer"
    ta = tr["init_args"]
    assert ta["rep_drop_p"] == 0.1 and ta["null_condition_p"] == 0.1
    assert ta["rg_scale"] == 1.4 and ta["rg_t_min"] == 0.3
    assert ta["rg_start_step"] == 50040 and ta["teacher_mode"] == "online"

    cfg20 = yaml.safe_load(RG_START20_CONFIG.read_text(encoding="utf-8"))
    assert cfg20["seed_everything"] == 5000 and cfg20["per_run_seed"] is False
    assert cfg20["auto_resume"] is True and cfg20["data"]["seed"] == 5000
    assert cfg20["trainer"]["limit_val_batches"] == 0
    assert cfg20["trainer"]["val_check_interval"] is None
    assert cfg20["trainer"]["max_steps"] == 400320
    assert cfg20["model"]["denoiser"]["init_args"]["bottleneck_dim"] == 256
    ta20 = cfg20["model"]["diffusion_trainer"]["init_args"]
    assert ta20["rg_start_step"] == 100080 and ta20["rg_scale"] == 1.4
    assert ta20["rg_t_min"] == 0.3 and ta20["rep_drop_p"] == 0.1
    assert ta20["teacher_mode"] == "online"


def test_rg_ema_teacher_requires_ema_tracker():
    rg_ema = RGTrainer(LinearScheduler(), teacher_mode="ema")
    model = LightningModel(10, _tiny_pixdit(bottleneck_dim=8), rg_ema, ema_tracker=None)
    with pytest.raises(ValueError, match="requires ema_tracker"):
        model.on_train_start()


def test_rg_trainer_validation_guards():
    sched = LinearScheduler()
    for bad_kwargs in (
        {"rg_scale": 0.9},
        {"rg_scale": 2.0},
        {"rep_drop_p": -0.1},
        {"rep_drop_p": 1.0},
        {"rg_t_min": -0.1},
        {"rg_t_min": 1.1},
        {"rg_start_step": -1},
        {"teacher_mode": "invalid"},
    ):
        with pytest.raises(ValueError):
            RGTrainer(sched, **bad_kwargs)
    with pytest.raises(ValueError):
        PixDiT(patch_size=2, hidden_size=32, num_groups=4, pixel_hidden_size=8, patch_depth=1, pixel_depth=1, bottleneck_dim=0)


@pytest.mark.parametrize("device", DEVICES)
def test_rg_identity_matches_fm_when_disabled(device):
    """When rg_scale=1.0 and rep_drop_p=0.0, RGTrainer must match FMTrainer bit-for-bit."""
    torch.manual_seed(17)
    net = _tiny_pixdit(bottleneck_dim=8).to(device)
    ema = copy.deepcopy(net).eval()
    fm = FMTrainer(LinearScheduler(), lognorm_t=True, null_condition_p=0.1)
    rg = RGTrainer(LinearScheduler(), lognorm_t=True, null_condition_p=0.1, rep_drop_p=0.0, rg_scale=1.0, rg_start_step=0)
    x = torch.randn(8, 3, 8, 8, device=device)
    y = torch.arange(8, device=device)
    null_y = torch.full_like(y, 10)

    out = []
    for obj in (fm, rg):
        torch.manual_seed(99)
        net.zero_grad(set_to_none=True)
        losses = obj(net, ema, None, x, y, null_y, {"global_step": 100})
        losses["loss"].backward()
        out.append((losses["loss"].detach(), [p.grad.clone() for p in net.parameters()]))
    torch.testing.assert_close(out[0], out[1], rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_tier_a_fused_ema_teacher_and_online_teacher_exact_parity(device):
    """Verify Tier-A fused 1-encoder + 2B-decoder teacher matches naive 2-full-pass EMA teacher."""
    torch.manual_seed(42)
    net = _tiny_pixdit(bottleneck_dim=8).to(device)
    ema = copy.deepcopy(net).eval()
    with torch.no_grad():
        for p in ema.parameters():
            p.add_(torch.randn_like(p) * 0.01)

    x = torch.randn(8, 3, 8, 8, device=device)
    t = torch.linspace(0.05, 0.95, 8, device=device)
    y = torch.arange(8, device=device)

    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        # Naive 2-pass reference: full forward with r minus full forward with all rep dropped
        v_with_ref = ema(x, t, y, rep_drop_mask=torch.zeros(8, dtype=torch.bool, device=device))
        v_without_ref = ema(x, t, y, rep_drop_mask=torch.ones(8, dtype=torch.bool, device=device))
        delta_ref = v_with_ref - v_without_ref

        # Tier-A fused 1-encoder + 2B-decoder path
        delta_fused = ema(x, t, y, rg_teacher=True)
        # Tier-A online decoder-only path
        v_without_fast = ema(x, t, y, decode_uncond_only=True)

    torch.testing.assert_close(delta_fused, delta_ref, rtol=0, atol=1e-4)
    torch.testing.assert_close(v_without_fast, v_without_ref, rtol=0, atol=1e-4)

    # Verify dropped samples receive zero gradient into encoder + bottleneck, while decoder gets gradients.
    net.zero_grad(set_to_none=True)
    all_drop = torch.ones(8, dtype=torch.bool, device=device)
    out_drop = net(x, t, y, rep_drop_mask=all_drop)
    out_drop.square().mean().backward()
    assert net.bottleneck_down.weight.grad is not None and net.bottleneck_down.weight.grad.abs().max() == 0
    assert net.bottleneck_up.weight.grad is not None and net.bottleneck_up.weight.grad.abs().max() == 0
    assert net.patch_blocks[0].attn.qkv.weight.grad is not None and net.patch_blocks[0].attn.qkv.weight.grad.abs().max() == 0
    assert net.pixel_blocks[0].attn.qkv.weight.grad is not None and net.pixel_blocks[0].attn.qkv.weight.grad.abs().max() > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("teacher_mode", ["ema", "online"])
def test_rg_independent_eq5_reference_distinct_weights_and_fullgraph_compile(device, teacher_mode):
    """Non-circular Eq. 5 reference with distinct EMA weights, boundary t, drop_r, and fullgraph=True compile."""
    torch._dynamo.reset()
    torch.manual_seed(7)
    net_ref = _tiny_pixdit(bottleneck_dim=8).to(device)
    ema_ref = copy.deepcopy(net_ref).eval().requires_grad_(False)
    with torch.no_grad():
        for p in ema_ref.parameters():
            p.add_(torch.randn_like(p) * 0.02)  # distinct EMA teacher weights!
    net_opt = copy.deepcopy(net_ref)
    ema_opt = copy.deepcopy(ema_ref)

    x = torch.randn(8, 3, 8, 8, device=device)
    y = torch.arange(8, device=device)
    null_y = torch.full_like(y, 10)
    t_test = torch.linspace(0.1, 0.9, 8, device=device)

    with torch.no_grad():
        net_opt(x, t_test, y)
        ema_opt(x, t_test, y)

    backend = "inductor" if device == "cuda" else "aot_eager"
    net_opt.compile(fullgraph=True, backend=backend)
    ema_opt.compile(fullgraph=True, backend=backend)

    rg = RGTrainer(
        LinearScheduler(),
        lognorm_t=True,
        null_condition_p=0.1,
        rep_drop_p=0.25,
        rg_scale=1.4,
        rg_t_min=0.3,
        rg_start_step=0,
        teacher_mode=teacher_mode,
    )

    # Independent Eq. 5 reference reproducing the exact RNG draw order (preproprocess -> drop_r -> _fm_inputs)
    torch.manual_seed(1234)
    net_ref.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
        mask_c = torch.rand((8,), device=device) < 0.1
        y_eff = y * (~mask_c).long() + null_y * mask_c.long()
        drop_r = torch.rand((8,), device=device) < 0.25
        t_ref = torch.randn((8,), device=device, dtype=torch.float32).sigmoid().to(x.dtype)
        noise = torch.randn_like(x)
        x_t = t_ref.view(-1, 1, 1, 1) * x + (1.0 - t_ref).view(-1, 1, 1, 1) * noise
        v_t = x - noise
        out_ref = net_ref(x_t, t_ref, y_eff, rep_drop_mask=drop_r)
        with torch.no_grad():
            if teacher_mode == "ema":
                v_w = ema_ref(x_t, t_ref, y_eff, rep_drop_mask=torch.zeros(8, dtype=torch.bool, device=device))
                v_wo = ema_ref(x_t, t_ref, y_eff, rep_drop_mask=torch.ones(8, dtype=torch.bool, device=device))
                delta_ref = v_w - v_wo
            else:
                v_wo = net_ref(x_t, t_ref, y_eff, rep_drop_mask=torch.ones(8, dtype=torch.bool, device=device))
                delta_ref = out_ref.detach() - v_wo
        active = (t_ref > 0.3) & (~drop_r)
        v_target_ref = v_t + active.view(-1, 1, 1, 1).to(v_t.dtype) * 0.4 * delta_ref.detach().to(v_t.dtype)
        loss_ref = ((out_ref - v_target_ref) ** 2).mean()
    loss_ref.backward()
    grad_ref = torch.cat([p.grad.flatten() for p in net_ref.parameters()])

    torch.manual_seed(1234)
    net_opt.zero_grad(set_to_none=True)
    loss_opt = rg(net_opt, ema_opt, None, x, y, null_y, {"global_step": 10})["loss"]
    loss_opt.backward()
    grad_opt = torch.cat([p.grad.flatten() for p in net_opt.parameters()])

    torch.testing.assert_close(loss_opt.detach(), loss_ref.detach(), rtol=0, atol=1e-4)
    assert nn.functional.cosine_similarity(grad_opt.double(), grad_ref.double(), dim=0) >= 0.99999
    assert net_opt.bottleneck_down.weight.grad.abs().max() > 0

    with torch.no_grad():
        inf_ref = ema_ref(x, t_test, y)
        inf_opt = ema_opt(x, t_test, y)
    torch.testing.assert_close(inf_opt, inf_ref, rtol=0, atol=1e-4)


@CUDA
@pytest.mark.parametrize("teacher_mode", ["ema", "online"])
def test_rg_no_steady_state_host_sync(teacher_mode):
    """Both warm-up and active RG steps must execute with zero steady-state GPU->CPU host syncs."""
    rg = RGTrainer(
        LinearScheduler(),
        lognorm_t=True,
        null_condition_p=0.1,
        rep_drop_p=0.1,
        rg_scale=1.4,
        rg_t_min=0.3,
        rg_start_step=2,
        teacher_mode=teacher_mode,
    )
    model = LightningModel(
        10,
        _tiny_pixdit(bottleneck_dim=8),
        rg,
        ema_tracker=SimpleEMA(decay=0.9999),
        optimizer=partial(torch.optim.AdamW, lr=1e-4, fused=True),
    ).cuda()
    plugin = pl.plugins.precision.MixedPrecision("bf16-mixed", device="cuda")
    model.trainer = SimpleNamespace(
        precision_plugin=plugin,
        precision="bf16-mixed",
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
        training=True,
        log_every_n_steps=50,
        global_step=0,
    )
    model.ema_denoiser.requires_grad_(False)
    model.ema_tracker.setup_models(model.denoiser, model.ema_denoiser)
    opt = model.configure_optimizers()["optimizer"]
    model.log = Mock()
    model.log_dict = Mock()
    batch = (
        torch.randint(256, (8, 3, 8, 8), device="cuda", dtype=torch.uint8),
        torch.arange(8, device="cuda"),
        {},
    )

    def step(gstep: int):
        model.trainer.global_step = gstep
        opt.zero_grad(set_to_none=True)
        model.training_step(model.on_after_batch_transfer(batch, 0), 0).backward()
        model.on_before_optimizer_step(opt)
        model.configure_gradient_clipping(opt)
        opt.step()
        model.ema_tracker.ema_step()

    # Warm-up compile/cache for both pre-RG (step 0) and active-RG (step 2).
    step(0)
    step(2)
    old = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            step(1)  # warm-up phase
            step(3)  # active RG phase
            step(4)  # active RG phase
            step(5)  # active RG phase
    finally:
        torch.cuda.set_sync_debug_mode(old)
    model.on_train_end()
    assert not [w for w in captured if "synchroniz" in str(w.message).lower()]


class _RGDDPModel(LightningModel):
    def __init__(self, *args, preempt_step_rank0: int = -1, **kwargs):
        super().__init__(*args, **kwargs)
        self.preempt_step_rank0 = int(preempt_step_rank0)
        self.trace = []

    def configure_model(self):
        self.ema_denoiser.requires_grad_(False)

    def training_step(self, batch, batch_idx):
        loss = super().training_step(batch, batch_idx)
        self.trace.append((batch[1].cpu(), loss.detach().cpu(), random.random(), np.random.rand(), torch.rand(1)))
        if (
            self.preempt_step_rank0 > 0
            and self.trainer.is_global_zero
            and (self.trainer.global_step + 1) == self.preempt_step_rank0
        ):
            os.kill(os.getpid(), signal.SIGTERM)
        return loss


def _run_rg_ddp(folder: Path, mode: str) -> None:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    seed_offset = 999 if mode == "resume" else 0
    pl.seed_everything(5000 + rank + seed_offset, workers=True)

    rg = RGTrainer(
        LinearScheduler(),
        lognorm_t=True,
        null_condition_p=0.1,
        rep_drop_p=0.1,
        rg_scale=1.4,
        rg_t_min=0.3,
        rg_start_step=4,  # exact warm-up -> active RG boundary right at preemption step 4!
        teacher_mode="online",
    )
    model = _RGDDPModel(
        10,
        _tiny_pixdit(bottleneck_dim=8),
        rg,
        ema_tracker=SimpleEMA(decay=0.9),
        optimizer=partial(torch.optim.AdamW, lr=1e-4, fused=True, weight_decay=0.0),
        preempt_step_rank0=4 if mode == "preempt" else -1,
    )
    dm = DataModule(train_dataset=_Images(), train_batch_size=4 // world, train_num_workers=1, seed=5000 + seed_offset)
    run_dir = folder / ("baseline" if mode == "baseline" else "preempted")
    hook = CheckpointHook(
        every_n_train_steps=100,
        save_top_k=0,
        save_last=True,
        enable_version_counter=False,
        preempt_check_interval=2,
        write_completion_marker=True,
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=world,
        strategy=pl.strategies.DDPStrategy(
            bucket_cap_mb=64, gradient_as_bucket_view=True, find_unused_parameters=False
        ),
        default_root_dir=str(run_dir),
        max_steps=8,
        precision="bf16-mixed",
        logger=False,
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
        callbacks=[hook],
        enable_progress_bar=False,
        enable_model_summary=False,
        use_distributed_sampler=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        val_check_interval=None,
        check_val_every_n_epoch=None,
        log_every_n_steps=50,
    )
    ckpt = str(run_dir / "last.ckpt") if mode == "resume" else None
    trainer.fit(model, datamodule=dm, ckpt_path=ckpt)
    torch.save(model.trace, folder / f"trace-{mode}-{rank}.pt")
    if hook.preempted:
        raise SystemExit(128 + signal.SIGTERM)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_rg_two_gpu_ddp_sigterm_preemption_exact_resume(tmp_path):
    """Verify 2-GPU NCCL DDP bit-exact resume across the warm-up -> active RG transition."""
    def _launch(mode: str, *, check: bool = True):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=2",
                __file__,
                str(tmp_path),
                mode,
            ],
            cwd=ROOT,
            check=check,
            timeout=600,
        )

    _launch("baseline", check=True)
    res_pre = _launch("preempt", check=False)
    assert res_pre.returncode != 0
    pre_dir = tmp_path / "preempted"
    assert sorted(p.name for p in pre_dir.glob("*.ckpt")) == ["last.ckpt"]
    assert json.loads((pre_dir / ".preempted").read_text(encoding="utf-8"))["global_step"] == 4
    assert not (pre_dir / "train_complete.json").exists()

    _launch("resume", check=True)
    assert sorted(p.name for p in pre_dir.glob("*.ckpt")) == ["last.ckpt"]
    assert json.loads((pre_dir / "train_complete.json").read_text(encoding="utf-8"))["global_step"] == 8

    final_base = torch.load(tmp_path / "baseline/last.ckpt", map_location="cpu", weights_only=True)
    final_res = torch.load(pre_dir / "last.ckpt", map_location="cpu", weights_only=True)
    for key in ("state_dict", "optimizer_states", "callbacks", "DataModule"):
        torch.testing.assert_close(final_res[key], final_base[key], rtol=0, atol=0)
    for rank in range(2):
        t_base = torch.load(tmp_path / f"trace-baseline-{rank}.pt", map_location="cpu", weights_only=True)
        t_res = torch.load(tmp_path / f"trace-resume-{rank}.pt", map_location="cpu", weights_only=True)
        torch.testing.assert_close(t_res, t_base[4:], rtol=0, atol=0)


if __name__ == "__main__":
    _run_rg_ddp(Path(sys.argv[1]), sys.argv[2])
