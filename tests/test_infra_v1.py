"""Infra v1 parity gates. The DDP gate re-enters this file under fresh torchrun processes."""

from __future__ import annotations

import copy
import os
import random
import subprocess
import sys
import warnings
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import lightning.pytorch as pl
import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "c2i"))
sys.path.insert(0, str(ROOT))

from main import ReWriteRootDirCli, ReWriteRootSaveConfigCallback  # noqa: E402
from pixdit_core import modules  # noqa: E402
from pixdit_core.pixeldit_c2i import PixDiT  # noqa: E402
from src.data import (  # noqa: E402
    ClassLabelRandomNDataset,
    CustomINH5Dataset,
    DataModule,
    ResumableDistributedSampler,
    collate_fn,
    eval_collate_fn,
    mirco_batch_collate_fn,
)
from src.diffusion import FMTrainer, FlowDPMSolverSampler, LinearScheduler, REPATrainer, simple_guidance_fn  # noqa: E402
from src.lightning import LightningModel  # noqa: E402
from src.utils import CheckpointHook, SaveImagesHook, SimpleEMA  # noqa: E402

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA)]
CONFIG = ROOT / "c2i/configs/pix256_xl_norepa.yaml"


class _Images(Dataset):
    def __len__(self):
        return 20

    def __getitem__(self, index):
        return torch.full((3, 4, 4), index * 10, dtype=torch.uint8), index, {}


class _TinyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_blocks = nn.ModuleList([nn.Linear(3, 8)])
        self.out = nn.Linear(8, 3)

    def forward(self, x, t, y):
        h = self.patch_blocks[0](x.flatten(2).transpose(1, 2))
        h = h + (t + y / 20)[:, None, None]
        return self.out(h.tanh()).transpose(1, 2).reshape_as(x)


class _ResumeModel(LightningModel):
    def configure_model(self):
        # Exercise Lightning DDP and the actual hooks without recompiling four processes.
        self.ema_denoiser.requires_grad_(False)

    def training_step(self, batch, batch_idx):
        loss = super().training_step(batch, batch_idx)
        self.trace.append((batch[1].cpu(), loss.detach().cpu(), random.random(), np.random.rand(), torch.rand(1)))
        return loss


def _run_fit(folder: Path, resume: int, gpu: bool) -> None:
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if gpu:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    # Deliberately restart with different rank seeds. State must come from the checkpoint.
    pl.seed_everything(5000 + rank + resume, workers=True)
    model = _ResumeModel(
        20,
        _TinyDenoiser(),
        FMTrainer(LinearScheduler()),
        ema_tracker=SimpleEMA(decay=0.9),
        optimizer=partial(torch.optim.AdamW, lr=1e-4, fused=True, weight_decay=0),
    )
    model.trace = []
    dm = DataModule(
        train_dataset=_Images(),
        train_batch_size=4 // world,
        train_num_workers=1 if world > 1 else 0,
        seed=5000 + resume,
    )
    trainer = pl.Trainer(
        accelerator="gpu" if gpu else "cpu",
        devices=world,
        strategy=pl.strategies.DDPStrategy(
            bucket_cap_mb=64, gradient_as_bucket_view=True, find_unused_parameters=False
        )
        if world > 1
        else "auto",
        default_root_dir=str(folder / str(resume)),
        max_steps=10,
        precision="bf16-mixed",
        logger=False,
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
        callbacks=[CheckpointHook(every_n_train_steps=1, save_top_k=-1, save_last=True)],
        enable_progress_bar=False,
        enable_model_summary=False,
        use_distributed_sampler=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        log_every_n_steps=50,
    )
    ckpt = next((folder / "0").glob(f"epoch=*-step={resume}.ckpt")) if resume else None
    trainer.fit(model, datamodule=dm, ckpt_path=ckpt)
    torch.save(model.trace, folder / f"trace-{resume}-{rank}.pt")


def _verify_restarts(folder: Path, world: int) -> None:
    def read(name):
        return torch.load(folder / name, map_location="cpu", weights_only=True)

    final = read("0/last.ckpt")
    assert final["global_step"] == 10 and final["callbacks"]["SimpleEMA"]["previous_step"] == 10
    for step in (3, 5, 7):
        original = read(next((folder / "0").glob(f"epoch=*-step={step}.ckpt")))
        state = original["DataModule"]
        assert (state["epoch"], state["consumed_batches"]) == divmod(step, 5)
        assert state == original["loops"]["fit_loop"]["state_dict"]["combined_loader"][0]
        assert len(original["rng_by_rank"]) == world
        restored = read(f"{step}/last.ckpt")
        assert restored["global_step"] == 10
        for key in ("state_dict", "optimizer_states", "callbacks", "DataModule"):
            torch.testing.assert_close(restored[key], final[key], rtol=0, atol=0)
        for rank in range(world):
            for key, expected in final["rng_by_rank"][rank].items():
                actual = restored["rng_by_rank"][rank][key]
                assert torch.equal(actual, expected) if torch.is_tensor(expected) else actual == expected
            baseline = read(f"trace-0-{rank}.pt")
            assert len(baseline) == 10
            torch.testing.assert_close(read(f"trace-{step}-{rank}.pt"), baseline[step:], rtol=0, atol=0)


def test_lightning_cpu_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for step in (0, 3, 5, 7):
        _run_fit(tmp_path, step, False)
    _verify_restarts(tmp_path, 1)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_two_rank_preemption(tmp_path):
    for step in (0, 3, 5, 7):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=2",
                __file__,
                str(tmp_path),
                str(step),
            ],
            check=True,
            cwd=ROOT,
            timeout=600,
        )
    _verify_restarts(tmp_path, 2)


def test_cli_config_and_latest_checkpoint(tmp_path):
    from test_imagenet_data_and_dinov2 import _make_synthetic_datasets

    _, _, _, mm, _, _ = _make_synthetic_datasets(tmp_path)
    cli = ReWriteRootDirCli(
        LightningModel,
        DataModule,
        auto_configure_optimizers=False,
        run=False,
        save_config_callback=ReWriteRootSaveConfigCallback,
        save_config_kwargs={"save_to_log_dir": False},
        args=[
            "-c",
            str(CONFIG),
            "--trainer.accelerator=cpu",
            "--trainer.devices=1",
            "--trainer.logger=false",
            f"--trainer.default_root_dir={tmp_path}",
            f"--data.train_dataset.init_args.data_dir={mm}",
            "--model.denoiser.init_args.hidden_size=64",
            "--model.denoiser.init_args.patch_depth=1",
            "--model.denoiser.init_args.pixel_depth=1",
            "--model.denoiser.init_args.patch_size=4",
        ],
    )
    assert isinstance(cli.model.diffusion_trainer, FMTrainer)
    assert not cli.model.enable_profiling and not cli.model.log_grad_norm
    assert cli.model.configure_optimizers()["optimizer"].defaults["fused"]
    assert cli.model.ema_tracker._stream is None
    assert cli.trainer.strategy._ddp_kwargs["bucket_cap_mb"] == 128
    assert cli.trainer.strategy._ddp_kwargs["gradient_as_bucket_view"]
    assert cli.trainer.max_steps == 400320
    assert cli.datamodule.train_dataset[0][0].dtype == torch.uint8
    assert cli.datamodule.pred_num_workers == 1 and cli.datamodule.pred_batch_size == 128
    assert cli.model.diffusion_sampler.num_steps == 100
    def _fake_full_ckpt(step: int) -> dict:
        return {
            "global_step": step,
            "state_dict": {"denoiser.w": torch.zeros(1)},
            "loops": {"fit_loop": {}},
            "optimizer_states": [{"state": {}, "param_groups": [{}]}],
            "lr_schedulers": [],
            "pytorch-lightning_version": pl.__version__,
        }

    numbered = tmp_path / "epoch=3-step=100.ckpt"
    last = tmp_path / "last.ckpt"
    last_v1 = tmp_path / "last-v1.ckpt"
    torch.save(_fake_full_ckpt(4), numbered)
    torch.save(_fake_full_ckpt(8), last)
    assert cli.find_latest_checkpoint(tmp_path) == str(last)
    torch.save(_fake_full_ckpt(12), last_v1)
    assert cli.find_latest_checkpoint(tmp_path) == str(last_v1)
    last_v1.unlink()
    torch.save(_fake_full_ckpt(2), last)
    assert cli.find_latest_checkpoint(tmp_path) == str(numbered)
    numbered.write_bytes(b"truncated")
    assert cli.find_latest_checkpoint(tmp_path) == str(last)
    # Weights-only / incomplete checkpoint must be rejected (fail-closed when no valid ckpt remains).
    torch.save({"global_step": 999, "state_dict": {}}, last)
    with pytest.raises(RuntimeError):
        cli.find_latest_checkpoint(tmp_path)


def test_committed_cursor_and_loader_rng():
    dm = DataModule(train_dataset=_Images(), train_num_workers=0, train_batch_size=2, seed=123)
    dm.trainer = SimpleNamespace(global_step=3, global_rank=1, world_size=2)
    loader = dm.train_dataloader()
    rng = torch.get_rng_state()
    batches = list(loader)
    assert torch.equal(torch.get_rng_state(), rng)
    state = dm.state_dict()
    assert state == dict(epoch=0, consumed_batches=3, epoch_batches=5, batch_size=2, world_size=2, seed=123)
    dm.load_state_dict(state)
    assert len(loader) == 5
    assert isinstance(loader.sampler, ResumableDistributedSampler)
    torch.testing.assert_close(list(loader), batches[3:], atol=0, rtol=0)
    torch.testing.assert_close(list(loader), batches, atol=0, rtol=0)
    for key in ("batch_size", "world_size"):
        with pytest.raises(ValueError):
            loader.load_state_dict(dict(state, **{key: 1}))
    dm.trainer.global_step = 5
    assert dm.state_dict()["epoch"] == 1 and dm.state_dict()["consumed_batches"] == 0


def test_backend_bytes_flip_rng_and_collation(tmp_path):
    from test_imagenet_data_and_dinov2 import _make_synthetic_datasets

    for path in _make_synthetic_datasets(tmp_path)[2:]:
        legacy, packed = [
            CustomINH5Dataset(str(path), image_size=32, random_flip=True, return_uint8=flag)
            for flag in (False, True)
        ]
        for idx in range(len(packed)):
            torch.manual_seed(idx)
            x, y, meta = legacy[idx]
            expected_rng = torch.get_rng_state()
            torch.manual_seed(idx)
            image, label, metadata = packed[idx]
            assert torch.equal(expected_rng, torch.get_rng_state())
            assert image.is_contiguous() and image.dtype == torch.uint8
            assert y == label and metadata == {"class": y}
            assert torch.equal(image.float() / 255, meta["raw_image"])
            assert torch.equal((image.float() / 255 - 0.5) / 0.5, x)
    batch = [(image, np.int16(3), {"save_fn": object()}), (image, 1, {"save_fn": object()})]
    for fn, data in [(collate_fn, batch), (mirco_batch_collate_fn, [batch]), (eval_collate_fn, batch)]:
        assert torch.equal(fn(data)[1], torch.tensor([3, 1]))
    assert collate_fn([(image, "cat", {})])[1] == ("cat",)
    hook = SaveImagesHook()
    hook.executor_pool = Mock()
    _, _, meta = eval_collate_fn(batch)
    hook.save_image(None, None, image.unsqueeze(0), meta)
    assert meta[0] is batch[0][2] and "save_fn" in meta[0]


def _repa(lognorm=True):
    class Encoder(nn.Module):
        def forward(self, x):
            return x.flatten(2).transpose(1, 2)

    return REPATrainer(
        LinearScheduler(),
        encoder=Encoder(),
        align_layer=1,
        lognorm_t=lognorm,
        proj_denoiser_dim=8,
        proj_hidden_dim=8,
        proj_encoder_dim=3,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_transfer_and_label_cache(device, monkeypatch):
    if device == "cpu":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = LightningModel(1000, _TinyDenoiser(), _repa())
    model.trainer = SimpleNamespace(training=True)
    keys = set(model.state_dict())
    raw = torch.arange(256, dtype=torch.uint8)
    batch = raw.to(device), None, {}
    x, _, metadata = model.on_after_batch_transfer(batch, 0)
    expected = raw.float() / 255.0
    assert torch.equal(metadata["raw_image"].cpu(), expected)
    assert torch.equal(x.cpu(), (expected - 0.5) / 0.5)
    assert not batch[2] and set(model.state_dict()) == keys
    model.diffusion_trainer = FMTrainer(LinearScheduler())
    assert not model.on_after_batch_transfer(batch, 0)[2]
    model.trainer.training = False
    for dtype in (torch.uint8, torch.long):
        with pytest.raises(ValueError):
            model.on_after_batch_transfer((raw.to(dtype), None, {}), 0)
    assert model.on_after_batch_transfer((x, None, {}), 0)[0] is x
    cond = model.conditioner
    _, null = cond([0, 1])
    for size in (10, 106, 32, 128):
        y = torch.arange(size, device=device)
        c, u = cond(y)
        assert c is y and u.data_ptr() == null.data_ptr() and u.stride() == (0,)
        assert torch.equal(u, torch.full_like(y, 1000))
    assert not cond.state_dict() and not list(model.buffers())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lognorm", [True, False])
def test_fm_matches_repa_and_rng(device, lognorm):
    net = _TinyDenoiser().to(device)
    repa = _repa(lognorm).to(device)
    fm = FMTrainer(LinearScheduler(), lognorm_t=lognorm)
    assert not list(fm.parameters()) and not list(fm.buffers()) and not fm.state_dict()
    assert set(repa.state_dict()) == {"proj." + k for k in repa.proj.state_dict()}
    x = torch.randn(16, 3, 4, 4, device=device)
    y = torch.arange(16, device=device)
    results = []
    for objective in (repa, fm):
        torch.manual_seed(456)
        net.zero_grad(set_to_none=True)
        losses = objective(net, None, None, x, y, torch.full_like(y, 20), {"raw_image": x})
        losses["fm_loss"].backward()
        results.append(
            (
                losses["fm_loss"].detach(),
                [p.grad.clone() for p in net.parameters()],
                torch.get_rng_state(),
                torch.cuda.get_rng_state() if device == "cuda" else None,
            )
        )
    assert losses["loss"] is losses["fm_loss"]
    torch.testing.assert_close(*results, rtol=0, atol=0)


def _pixdit():
    net = PixDiT(
        in_channels=3,
        patch_size=2,
        hidden_size=32,
        num_groups=4,
        pixel_hidden_size=8,
        patch_depth=1,
        pixel_depth=1,
        num_classes=20,
    )
    with torch.no_grad():
        for layer in (
            net.final_layer.linear,
            *(b.adaLN_modulation[0] for b in [*net.patch_blocks, *net.pixel_blocks]),
        ):
            nn.init.normal_(layer.weight, std=0.03)
            nn.init.normal_(layer.bias, std=0.03)
    return net


@pytest.mark.parametrize("device", DEVICES)
def test_exact_patch_layout_and_backward(device):
    from tools.benchmark_h200_fm import fold, unfold

    net = _pixdit()
    x = torch.randn(2, 3, 8, 12, device=device, requires_grad=True)
    pixels = torch.randn(48, 4, 3, device=device, requires_grad=True)
    for a, b, leaf in [
        (unfold(net, x), net._patchify(x), x),
        (fold(net, pixels, 2, 8, 12), net._unpatchify(pixels, 2, 8, 12), pixels),
    ]:
        assert torch.equal(a, b) and a.stride() == b.stride()
        grad = torch.randn_like(a)
        assert torch.equal(torch.autograd.grad(a, leaf, grad)[0], torch.autograd.grad(b, leaf, grad)[0])


@pytest.mark.parametrize("device", DEVICES)
def test_rope_legacy_api_and_dtype_contracts(device):
    from tools.benchmark_h200_fm import complex_rope

    freqs = modules.precompute_freqs_cis_2d(8, 3, 5).to(device)
    pair = modules.rotary_cos_sin(freqs)
    assert all(t.shape == (1, 15, 1, 4) and t.is_contiguous() and t.dtype == torch.float32 for t in pair)
    for dtype in (torch.float32, torch.bfloat16):
        q, k = torch.randn(2, 2, 15, 4, 8, device=device, dtype=dtype)
        expected = complex_rope(q, k, freqs)
        for pos in (freqs, pair):
            actual = modules.apply_rotary_emb(q, k, pos)
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)
            assert all(t.dtype == dtype for t in actual)
    norm = modules.RMSNorm(8).to(device)
    z = q.float()
    assert torch.equal(norm(q), norm.weight * (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)).to(q))
    embed = _pixdit().pixel_embedder.to(device)
    with torch.autocast(device, dtype=torch.bfloat16):
        tokens = embed(torch.randn(2, 3, 8, 8, device=device), 8, 8, 2)
    assert tokens.dtype == torch.float32


def test_cold_rope_graph_handles_new_resolutions():
    net = _pixdit()
    keys = set(net.state_dict())
    graphs = []

    def inspect_graph(gm, example_inputs):
        graphs.append(gm.graph)
        assert all(node.target != torch.polar for node in gm.graph.nodes)
        return gm.forward

    @torch.compile(backend=inspect_graph, fullgraph=True, dynamic=True)
    def positions(x):
        h, w = x.shape[-2:]
        a = net.fetch_pos(h, w, x.device)
        b = net.pixel_blocks[0]._fetch_pos(h, w, x.device)
        return x.flatten(1) + a[0][0, :, 0, 0] + b[1][0, :, 0, 0]

    for batch, h, w in [(2, 4, 6), (3, 4, 6), (2, 6, 4)]:
        x = torch.zeros(batch, h, w)
        out = positions(x)
        freqs = modules.precompute_freqs_cis_2d(8, h, w)
        assert torch.equal(out, (freqs.real[:, 0] + freqs.imag[:, 0]).expand(batch, -1))
    assert graphs and set(net.state_dict()) == keys


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("compiled", [False, True])
def test_nonzero_pixdit_parity(device, compiled):
    from tools.benchmark_h200_fm import legacy_kernels

    torch.manual_seed(31)
    original = _pixdit().to(device)
    optimized = copy.deepcopy(original)
    expected_keys = set(dict(original.named_parameters()))
    x = torch.randn(2, 3, 8, 12, device=device)
    t = torch.rand(2, device=device)
    y = torch.tensor([7, 1], device=device)
    target = torch.randn_like(x)

    def run(net):
        opt = torch.optim.SGD(net.parameters(), lr=1e-3)
        result = []
        with torch.no_grad():
            net(x, t, y)  # populate runtime caches before fullgraph steady-state capture
        if compiled:
            net.compile(fullgraph=True, backend="inductor" if device == "cuda" else "aot_eager")
        for _ in range(3):
            opt.zero_grad()
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                out = net(x, t, y)
                loss = (out.float() - target).square().mean()
            loss.backward()
            grad = torch.cat([p.grad.flatten() for p in net.parameters()])
            assert net.patch_blocks[0].attn.qkv.weight.grad.abs().max() > 0
            opt.step()
            result.append((out.detach(), grad, nn.utils.parameters_to_vector(net.parameters()).detach()))
        return result

    with legacy_kernels():
        reference = run(original)
    actual = run(optimized)
    assert set(original.state_dict()) == set(optimized.state_dict()) == expected_keys
    assert not list(optimized.buffers())
    model = LightningModel(20, optimized, FMTrainer(LinearScheduler()))
    assert set(model.state_dict()) == {
        f"{name}.{key}" for name in ("denoiser", "ema_denoiser") for key in expected_keys
    }
    for cache in (optimized.precompute_pos, optimized.pixel_blocks[0]._pos_cache):
        assert list(cache) == [(4, 6, x.device)] and isinstance(next(iter(cache.values())), tuple)
    for (out0, g0, w0), (out1, g1, w1) in zip(reference, actual):
        torch.testing.assert_close(out0, out1, rtol=0, atol=1e-4)
        assert nn.functional.cosine_similarity(g0.double(), g1.double(), dim=0) >= 0.99999
        torch.testing.assert_close(g0, g1, rtol=0, atol=1e-4)
        torch.testing.assert_close(w0, w1, rtol=0, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_ema_fences_checkpoint_and_restore(device):
    with (
        patch("torch.cuda.Stream", side_effect=AssertionError),
        patch("torch.cuda.Event", side_effect=AssertionError),
    ):
        tracker = SimpleEMA(decay=0.9999)
    tracker.load_state_dict(dict(decay=tracker.decay, every_n_steps=1, previous_step=2))
    model = LightningModel(20, _TinyDenoiser(), ema_tracker=tracker).to(device)
    reference = [p.detach().clone() for p in model.ema_denoiser.parameters()]
    tracker.setup_models(model.denoiser, model.ema_denoiser)
    assert tracker.previous_step == 2
    trainer = SimpleNamespace(global_step=2, log_every_n_steps=50)
    model.trainer = trainer
    opt = torch.optim.SGD(model.denoiser.parameters(), lr=0.01)
    for step in range(3, 15):
        for p in model.denoiser.parameters():
            p.grad = torch.randn_like(p)
        model.on_before_optimizer_step(opt)
        opt.step()
        trainer.global_step = step
        tracker.on_train_batch_end(trainer, model, None, None, step)
        with torch.no_grad():
            torch._foreach_mul_(reference, tracker.decay)
            torch._foreach_add_(reference, list(model.denoiser.parameters()), alpha=1 - tracker.decay)
    with patch.object(tracker, "synchronize", wraps=tracker.synchronize) as sync:
        checkpoint = {
            "state_dict": model.state_dict(),
            "callbacks": {
                tracker.state_key: tracker.state_dict(),
                "CheckpointHook": {},
                "SaveImagesHook": {},
                "ModelCheckpoint": {},
            },
        }
        model.on_save_checkpoint(checkpoint)
        CheckpointHook(save_top_k=-1).on_save_checkpoint(trainer, model, checkpoint)
        model.on_validation_start()
        model.on_predict_start()
        model.on_exception(RuntimeError())
        model.on_train_end()
        assert sync.call_count == 6
    assert checkpoint["callbacks"] == {"SimpleEMA": tracker.state_dict()}
    for param, expected in zip(tracker.ema_params, reference, strict=True):
        assert torch.equal(param, expected)
    tracker.load_state_dict(dict(decay=0.8, every_n_steps=1))
    assert tracker.previous_step == 0


def _attach_precision(model, device):
    plugin = pl.plugins.precision.MixedPrecision("bf16-mixed", device=device)
    model.trainer = SimpleNamespace(
        precision_plugin=plugin,
        precision="bf16-mixed",
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
        training=True,
        log_every_n_steps=50,
        global_step=1,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_fused_clipping_logging_and_adamw_resume(device):
    model = LightningModel(20, _TinyDenoiser(), log_grad_norm=True)
    _attach_precision(model, device)
    model.log = Mock()
    start = torch.randn(512, device=device)
    a, b = nn.Parameter(start.clone()), nn.Parameter(start.clone())
    fused = torch.optim.AdamW([a], lr=1e-4, weight_decay=0, fused=True)
    ref = torch.optim.AdamW([b], lr=1e-4, weight_decay=0, foreach=True)
    for step in range(6):
        a.grad = torch.randn_like(a)
        b.grad = a.grad.clone()
        model.configure_gradient_clipping(fused)
        norm = nn.utils.clip_grad_norm_([b], 1.0)
        assert torch.equal(model._last_grad_norm, norm)
        assert model.log.call_args.args[1] is model._last_grad_norm
        assert torch.equal(a.grad, b.grad)
        fused.step()
        ref.step()
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
        if step == 2:
            c = nn.Parameter(a.detach().clone())
            resumed = torch.optim.AdamW([c], fused=True)
            resumed.load_state_dict(copy.deepcopy(fused.state_dict()))
        if step > 2:
            c.grad = a.grad.clone()
            resumed.step()
            assert torch.equal(a, c)
            torch.testing.assert_close(fused.state_dict(), resumed.state_dict(), rtol=0, atol=0)
    assert fused.state[a]["step"].device == a.device
    assert all(t.dtype == torch.float32 for t in fused.state[a].values())
    a.grad.fill_(3)
    model.configure_gradient_clipping(fused, 0.5, "value")
    assert torch.equal(a.grad, torch.full_like(a, 0.5))
    model.configure_gradient_clipping(fused, 0)
    with pytest.raises(ValueError):
        model.configure_gradient_clipping(fused, 1.0, "bad")
    model.trainer.precision_plugin.scaler = object()
    with pytest.raises(AssertionError):
        model.configure_gradient_clipping(fused)
    model.log.reset_mock()
    for step in range(100):
        model.trainer.global_step = step
        model.on_before_optimizer_step(fused)
    assert model.log.call_count == 3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("size", [10, 106, 32, 128])
def test_solver_endpoints_and_trajectories(device, dtype, size):
    from tools.benchmark_h200_fm import legacy_trajectories

    def predict(x, t, y):
        assert len(x) == 2 * size
        return x * 0.125 + t[:, None, None, None] - y[:, None, None, None].to(x) / size

    noise = torch.randn(size, 1, 2, 2, device=device, dtype=dtype)
    labels = torch.arange(size, device=device)
    args = (predict, noise, labels, torch.full_like(labels, size))
    for guidance in (3.25, [1.25 + 0.025 * i for i in range(100)]):
        solver = FlowDPMSolverSampler(
            scheduler=LinearScheduler(),
            num_steps=100,
            guidance=guidance,
            guidance_fn=simple_guidance_fn,
            guidance_interval_min=0.1,
            guidance_interval_max=1.0,
        )
        xs, vs = legacy_trajectories(solver, *args)
        with patch("torch.zeros_like", side_effect=AssertionError):
            assert torch.equal(solver(*args), xs[-1])
        for want_x, want_v in [(True, False), (False, True), (True, True)]:
            out, *trajs = solver(*args, return_x_trajs=want_x, return_v_trajs=want_v)
            assert torch.equal(out, xs[-1])
            expected = [xs, vs] if want_x and want_v else [xs if want_x else vs]
            for actual, ref in zip(trajs, expected, strict=True):
                assert len(actual) == 101
                assert all(torch.equal(a, b) for a, b in zip(actual, ref, strict=True))


def test_fixed_seed_50k_prediction_order():
    from lightning.fabric.utilities.data import _auto_add_worker_init_fn

    ds = ClassLabelRandomNDataset(latent_shape=(1,), num_classes=1000, max_num_instances=50000)

    def collect(batch_size):
        pl.seed_everything(5000, workers=True)
        dm = DataModule(pred_dataset=ds, pred_num_workers=1, pred_batch_size=batch_size)
        rows = []
        for rank in range(8):
            dm.trainer = SimpleNamespace(global_rank=rank, world_size=8)
            loader = dm.predict_dataloader()
            assert loader.pin_memory and loader.worker_init_fn is None
            _auto_add_worker_init_fn(loader, rank)
            items = (m for _, _, metadata in loader for m in metadata)
            rows.extend((idx, m["condition"], m["seed"]) for idx, m in zip(loader.sampler, items, strict=True))
        return rows

    small, large = collect(32), collect(128)
    assert len(small) == 50000 and small == large
    assert sorted(row[0] for row in small) == list(range(50000))


@CUDA
def test_no_steady_state_host_sync():
    model = LightningModel(
        20,
        _TinyDenoiser(),
        FMTrainer(LinearScheduler()),
        ema_tracker=SimpleEMA(),
        optimizer=partial(torch.optim.AdamW, lr=1e-4, fused=True),
    ).cuda()
    _attach_precision(model, "cuda")
    model.ema_denoiser.requires_grad_(False)
    model.ema_tracker.setup_models(model.denoiser, model.ema_denoiser)
    opt = model.configure_optimizers()["optimizer"]
    model.log_dict = Mock()
    batch = (
        torch.randint(256, (16, 3, 4, 4), device="cuda", dtype=torch.uint8),
        torch.arange(16, device="cuda"),
        {},
    )

    def step():
        opt.zero_grad(set_to_none=True)
        model.training_step(model.on_after_batch_transfer(batch, 0), 0).backward()
        model.on_before_optimizer_step(opt)
        model.configure_gradient_clipping(opt)
        opt.step()
        model.ema_tracker.ema_step()

    step()
    old = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("warn")
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            for _ in range(4):
                step()
    finally:
        torch.cuda.set_sync_debug_mode(old)
    model.on_train_end()
    assert not [w for w in captured if "synchroniz" in str(w.message).lower()]
    assert model.log_dict.call_args.kwargs == dict(on_step=True, on_epoch=False, prog_bar=False, sync_dist=False)


def test_cold_legacy_compile_and_inference_first_rope():
    """Regressions for P0-1 (cold legacy benchmark compile) and P1-9 (inference-first RoPE training)."""
    from tools.benchmark_h200_fm import legacy_kernels

    torch.manual_seed(42)
    # P0-1: cold compile with legacy_kernels() (NO prewarm before compile!)
    with legacy_kernels():
        leg = _pixdit()
        leg.compile(fullgraph=True, backend="aot_eager")
        x = torch.randn(2, 3, 8, 8)
        t = torch.rand(2)
        y = torch.tensor([1, 2])
        out = leg(x, t, y)
        out.square().mean().backward()
        assert leg.patch_blocks[0].attn.qkv.weight.grad is not None

    # P1-9: inference-first forward populates rotary cache, followed by training backward.
    net = _pixdit()
    x = torch.randn(2, 3, 8, 8)
    t = torch.rand(2)
    y = torch.tensor([1, 2])
    with torch.inference_mode():
        _ = net(x, t, y)
    out = net(x, t, y)
    out.square().mean().backward()
    assert net.patch_blocks[0].attn.qkv.weight.grad is not None


def test_nonfused_to_fused_adamw_migration_and_final_step_save(tmp_path):
    """Regressions for P0-2 (non-fused -> fused AdamW migration + clip) and P0-3 (final max_steps save)."""
    # P0-2: Save non-fused AdamW state, load into fused AdamW, clip under bf16-mixed, and step.
    m_old = LightningModel(
        20,
        _TinyDenoiser(),
        FMTrainer(LinearScheduler()),
        optimizer=partial(torch.optim.AdamW, lr=1e-4, weight_decay=0.0, fused=False),
    )
    opt_old = m_old.configure_optimizers()["optimizer"]
    for p in m_old.denoiser.parameters():
        p.grad = torch.ones_like(p) * 0.1
    opt_old.step()
    saved_state = copy.deepcopy(opt_old.state_dict())

    m_new = LightningModel(
        20,
        _TinyDenoiser(),
        FMTrainer(LinearScheduler()),
        optimizer=partial(torch.optim.AdamW, lr=1e-4, weight_decay=0.0, fused=True),
    )
    _attach_precision(m_new, "cpu")
    opt_new = m_new.configure_optimizers()["optimizer"]
    opt_new.load_state_dict(saved_state)
    assert opt_new.param_groups[0]["fused"] is True
    for p in m_new.denoiser.parameters():
        p.grad = torch.ones_like(p) * 0.1
    m_new.configure_gradient_clipping(opt_new)
    opt_new.step()

    # Reverse migration (fused -> non-fused) must fail explicitly.
    fused_state = copy.deepcopy(opt_new.state_dict())
    with pytest.raises(RuntimeError, match="Reverse checkpoint migration"):
        opt_old.load_state_dict(fused_state)

    # P0-3: max_steps=4 with every_n_train_steps=3 must still save final step 4.
    dm = DataModule(train_dataset=_Images(), train_num_workers=0, train_batch_size=2, seed=7)
    model = LightningModel(
        20,
        _TinyDenoiser(),
        FMTrainer(LinearScheduler()),
        ema_tracker=SimpleEMA(decay=0.99),
        optimizer=partial(torch.optim.AdamW, lr=1e-3, weight_decay=0.0, fused=False),
    )
    hook = CheckpointHook(every_n_train_steps=3, save_top_k=-1, save_last=True)
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=4,
        limit_val_batches=0,
        logger=False,
        default_root_dir=str(tmp_path / "p03"),
        callbacks=[hook],
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        use_distributed_sampler=False,
    )
    trainer.fit(model, datamodule=dm)
    ckpt = torch.load(tmp_path / "p03" / "last.ckpt", map_location="cpu", weights_only=False)
    assert ckpt["global_step"] == 4


def test_benchmark_gate_and_archive_order(tmp_path):
    from tools.benchmark_h200_fm import _image_digests, summarize

    # Eight rank-local streams gathered by SaveImagesHook at each full or tail batch.
    images = np.arange(50000, dtype=np.uint16).reshape(8, -1)
    digests = []
    for size in (32, 128):
        grouped = np.concatenate([images[:, i : i + size].reshape(-1) for i in range(0, 6250, size)])
        archive = tmp_path / f"{size}.npz"
        np.savez(archive, grouped)
        digests.append(_image_digests(str(archive), size))
    assert digests[0] == digests[1]
    ranks = [
        dict(
            samples=320,
            wall_seconds=1.0,
            nvml={"gpu_util_mean_pct": 97.0},
            kineto={"window_duty_pct": 95.0},
            headroom_gib=16,
            finite=True,
        )
        for _ in range(8)
    ]
    args = SimpleNamespace(name="bucket64", steps=10, mode="fit", out=tmp_path)
    stats = summarize(args, ranks)["summary"]
    assert stats["duty_pass"] and stats["step_ms"] == 100 and stats["samples"] == 2560
    ranks[-1]["kineto"]["window_duty_pct"] = 94.99
    assert not summarize(args, ranks)["summary"]["duty_pass"]


@pytest.mark.parametrize(
    "mode,extra",
    [
        ("fit", []),
        ("fit", ["--trainer.logger=false"]),
        ("fit", ["--trainer.logger.init_args.save_dir=/custom"]),
        ("predict", []),
    ],
)
def test_snapshot_launcher_defaults(tmp_path, mode, extra):
    env = dict(
        os.environ, PIXELDIT_ROOT=str(ROOT), OUT=str(tmp_path), PIXELDIT_PY=sys.executable, NPROC_PER_NODE="8"
    )
    command = """
        pixeldit_require_snapshot() { :; }
        pixeldit_torchrun() { printf '%s\n' "$PWD" "$PYTHONPATH" "$@"; }
        source "$PIXELDIT_ROOT/cluster/jobs/launch_c2i.sh"
    """
    launcher_extra = (["--no-cfg-search", *extra] if mode == "fit" else list(extra))
    res = subprocess.run(
        ["bash", "-c", command, "launcher", mode, str(CONFIG.relative_to(ROOT)), *launcher_extra],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    lines = res.stdout.splitlines()
    assert lines[:4] == [str(ROOT), f"{ROOT}:{ROOT}/c2i", str(ROOT / "c2i/main.py"), mode]
    assert (f"--trainer.logger.init_args.save_dir={tmp_path}/run" in lines) == (mode == "fit" and not extra)
    assert ("--return_predictions=false" in lines) == (mode == "predict")
    assert all(value in lines for value in extra)


if __name__ == "__main__":
    _run_fit(Path(sys.argv[1]), int(sys.argv[2]), torch.cuda.is_available())
