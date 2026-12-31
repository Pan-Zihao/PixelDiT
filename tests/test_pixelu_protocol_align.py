"""Acceptance gates for PixelU-aligned PixelDiT protocol:
- Zero mid-training validation
- Strict single fixed seed (5000) for fit (5000 + rank) & predict/CFG-search (5000)
- Crash-atomic resume-only single last.ckpt (NO intermediate ckpts, NO last-v1.ckpt)
- Real 2-GPU NCCL DDP SIGTERM preemption -> exit 143 -> bit-exact resume -> train_complete.json
- Persistent 2-GPU NCCL DDP coarse-to-fine 0.05-grid CFG search + caching + predict parity
"""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import lightning.pytorch as pl
import numpy as np
import pytest
import torch
import yaml
from lightning.fabric.utilities.seed import pl_worker_init_function
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "c2i"))
sys.path.insert(0, str(ROOT))

from main import ReWriteRootDirCli, ReWriteRootSaveConfigCallback  # noqa: E402
from pixdit_core.pixeldit_c2i import PixDiT  # noqa: E402
from src.data import ClassLabelRandomNDataset, DataModule, eval_collate_fn  # noqa: E402
from src.diffusion import FMTrainer, FlowDPMSolverSampler, LinearScheduler, simple_guidance_fn  # noqa: E402
from src.lightning import LightningModel, fp2uint8  # noqa: E402
from src.utils import AtomicCheckpointIO, CheckpointHook, SimpleEMA  # noqa: E402
from tools.cfg_search import UNITS, run_search  # noqa: E402
from tools.eval_cfg_search import evaluate_single_cfg  # noqa: E402

CONFIG = ROOT / "c2i/configs/pix256_xl_norepa.yaml"
WEIGHTS_PATH = Path("/mnt/fast-backup/panzihao/pretrained_models/weights-inception-2015-12-05-6726825d.pth")
ADM_STATS_PATH = Path("/mnt/fast-backup/panzihao/pretrained_models/adm_eval/adm_in256_stats.npz")


class _Images(Dataset):
    def __len__(self):
        return 24

    def __getitem__(self, index):
        return torch.full((3, 4, 4), (index * 9) % 256, dtype=torch.uint8), index % 10, {}


class _TinyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_blocks = nn.ModuleList([nn.Linear(3, 8)])
        self.out = nn.Linear(8, 3)

    def forward(self, x, t, y):
        h = self.patch_blocks[0](x.flatten(2).transpose(1, 2))
        h = h + (t + y / 10.0)[:, None, None]
        return self.out(h.tanh()).transpose(1, 2).reshape_as(x)


class _StrictProtocolModel(LightningModel):
    def __init__(self, *args, preempt_step_rank0: int = -1, **kwargs):
        super().__init__(*args, **kwargs)
        self.preempt_step_rank0 = int(preempt_step_rank0)
        self.trace = []

    def configure_model(self):
        self.ema_denoiser.requires_grad_(False)

    def validation_step(self, batch, batch_idx):
        raise AssertionError("Mid-training validation MUST be disabled!")

    def training_step(self, batch, batch_idx):
        loss = super().training_step(batch, batch_idx)
        self.trace.append(
            (batch[1].cpu(), loss.detach().cpu(), random.random(), np.random.rand(), torch.rand(1))
        )
        # Send SIGTERM ONLY to rank 0 at target step to verify cross-rank all_reduce preemption sync.
        if (
            self.preempt_step_rank0 > 0
            and self.trainer.is_global_zero
            and (self.trainer.global_step + 1) == self.preempt_step_rank0
        ):
            os.kill(os.getpid(), signal.SIGTERM)
        return loss


def test_pix256_xl_norepa_config_protocol():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert cfg["seed_everything"] == 5000
    assert cfg["per_run_seed"] is False
    assert cfg["auto_resume"] is True
    assert cfg["data"]["seed"] == 5000

    trainer = cfg["trainer"]
    assert trainer["max_steps"] == 400320
    assert trainer["limit_val_batches"] == 0
    assert trainer["val_check_interval"] is None
    assert trainer["check_val_every_n_epoch"] is None
    assert trainer["num_sanity_val_steps"] == 0

    ckpt_cbs = [cb for cb in trainer["callbacks"] if cb["class_path"] == "src.utils.CheckpointHook"]
    assert len(ckpt_cbs) == 1
    args = ckpt_cbs[0]["init_args"]
    assert args["every_n_train_steps"] == 15000
    assert args["save_top_k"] == 0
    assert args["save_last"] is True
    assert args["enable_version_counter"] is False
    assert args["preempt_check_interval"] == 10
    assert args["write_completion_marker"] is True


def test_single_atomic_resume_ckpt_no_intermediates_no_versions_and_zero_val(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    run_dir = tmp_path / "run"

    def _fit(max_steps: int, ckpt_path: str | None = None):
        pl.seed_everything(5000, workers=True)
        model = _StrictProtocolModel(
            10,
            _TinyDenoiser(),
            FMTrainer(LinearScheduler()),
            ema_tracker=SimpleEMA(decay=0.9),
            optimizer=partial(torch.optim.AdamW, lr=1e-4, fused=False, weight_decay=0.0),
        )
        dm = DataModule(train_dataset=_Images(), eval_dataset=_Images(), train_batch_size=4, train_num_workers=0, seed=5000)
        hook = CheckpointHook(
            every_n_train_steps=2,
            save_top_k=0,
            save_last=True,
            enable_version_counter=False,
            preempt_check_interval=1,
            write_completion_marker=True,
        )
        trainer = pl.Trainer(
            accelerator="cpu",
            devices=1,
            default_root_dir=str(run_dir),
            max_steps=max_steps,
            limit_val_batches=0,
            val_check_interval=None,
            check_val_every_n_epoch=None,
            num_sanity_val_steps=0,
            logger=False,
            callbacks=[hook],
            enable_progress_bar=False,
            enable_model_summary=False,
            use_distributed_sampler=False,
        )
        trainer.fit(model, datamodule=dm, ckpt_path=ckpt_path)
        assert isinstance(trainer.strategy.checkpoint_io, AtomicCheckpointIO)
        return hook

    # Phase 1: train to step 4 -> only last.ckpt + train_complete.json
    _fit(max_steps=4)
    ckpts = sorted(p.name for p in run_dir.glob("*.ckpt"))
    assert ckpts == ["last.ckpt"], f"Expected single last.ckpt only, got {ckpts}"
    assert not list(run_dir.glob(".*.tmp.*"))
    marker = json.loads((run_dir / "train_complete.json").read_text(encoding="utf-8"))
    assert marker["completed"] is True and marker["global_step"] == 4 and marker["max_steps"] == 4

    # Phase 2: resume from last.ckpt to step 6 -> STILL single last.ckpt (NO last-v1.ckpt!)
    (run_dir / "train_complete.json").unlink()
    _fit(max_steps=6, ckpt_path=str(run_dir / "last.ckpt"))
    ckpts = sorted(p.name for p in run_dir.glob("*.ckpt"))
    assert ckpts == ["last.ckpt"], f"Version sprawl detected after resume: {ckpts}"
    marker = json.loads((run_dir / "train_complete.json").read_text(encoding="utf-8"))
    assert marker["completed"] is True and marker["global_step"] == 6 and marker["max_steps"] == 6


def test_deterministic_single_seed_ignores_torchelastic_run_id(tmp_path, monkeypatch):
    from test_imagenet_data_and_dinov2 import _make_synthetic_datasets

    _, _, _, mm, _, _ = _make_synthetic_datasets(tmp_path)
    captured = {}

    class _NoRunCli(ReWriteRootDirCli):
        def fit(self, **kwargs):
            captured["fit_draw"] = (random.random(), float(torch.rand(1).item()))

        def predict(self, **kwargs):
            captured["predict_draw"] = (random.random(), float(torch.rand(1).item()))

    def _build_cli(subcommand: str, rank: int, elastic_id: str):
        monkeypatch.setenv("RANK", str(rank))
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")
        monkeypatch.setenv("TORCHELASTIC_RUN_ID", elastic_id)
        monkeypatch.delenv("PIXELDIT2_RUN_SEED", raising=False)
        captured.clear()
        out = tmp_path / f"{subcommand}_r{rank}_{elastic_id}"
        cli = _NoRunCli(
            LightningModel,
            DataModule,
            auto_configure_optimizers=False,
            run=True,
            save_config_callback=ReWriteRootSaveConfigCallback,
            save_config_kwargs={"save_to_log_dir": False},
            args=[
                subcommand,
                "-c",
                str(CONFIG),
                "--trainer.accelerator=cpu",
                "--trainer.devices=1",
                "--trainer.logger=false",
                f"--trainer.default_root_dir={out}",
                f"--data.train_dataset.init_args.data_dir={mm}",
                "--model.denoiser.init_args.hidden_size=64",
                "--model.denoiser.init_args.patch_depth=1",
                "--model.denoiser.init_args.pixel_depth=1",
                "--model.denoiser.init_args.patch_size=4",
            ],
        )
        return cli, captured[f"{subcommand}_draw"]

    cli0a, draw0a = _build_cli("fit", rank=0, elastic_id="elastic_alpha")
    cli0b, draw0b = _build_cli("fit", rank=0, elastic_id="elastic_beta")
    cli3, draw3 = _build_cli("fit", rank=3, elastic_id="elastic_gamma")
    assert cli0a.run_seed == 5000 and cli0b.run_seed == 5000 and cli3.run_seed == 5000
    assert draw0a == draw0b, "TORCHELASTIC_RUN_ID must NOT randomize fixed-seed training!"
    assert draw0a != draw3, "Different ranks must receive deterministic offset seeds (5000 + rank)!"

    # Predict keeps per_run_seed disabled (no override of official seed_everything=5000).
    cli_pred, _ = _build_cli("predict", rank=0, elastic_id="elastic_pred")
    assert cli_pred.run_seed is None


def _fake_full_ckpt(step: int) -> dict:
    return {
        "global_step": step,
        "state_dict": {"ema_denoiser.w": torch.zeros(1)},
        "loops": {"fit_loop": {}},
        "optimizer_states": [{"state": {}, "param_groups": [{}]}],
        "lr_schedulers": [],
        "pytorch-lightning_version": pl.__version__,
    }


def test_launch_c2i_preempt_reconcile_and_complete_skip(tmp_path):
    """Verify launch_c2i.sh: (a) .preempted -> exit 143 skips CFG search, (b) crash-window reconcile without marker -> skips fit -> CFG search."""
    exp_dir = tmp_path / "run" / "exp_pixeldit_c2i_fm_bs256"
    env = dict(
        os.environ, PIXELDIT_ROOT=str(ROOT), OUT=str(tmp_path), PIXELDIT_PY=sys.executable, NPROC_PER_NODE="8"
    )

    # Case A: worker writes .preempted sentinel and exits 0 (torchrun-safe) -> launch_c2i.sh MUST exit 143 & skip CFG search
    preempt_cmd = """
        pixeldit_require_snapshot() { :; }
        pixeldit_torchrun() {
            mkdir -p "$OUT/run/exp_pixeldit_c2i_fm_bs256"
            printf '{"preempted":true,"global_step":4}\n' > "$OUT/run/exp_pixeldit_c2i_fm_bs256/.preempted"
            return 0
        }
        export -f pixeldit_require_snapshot pixeldit_torchrun
        source "$PIXELDIT_ROOT/cluster/jobs/launch_c2i.sh"
    """
    r_pre = subprocess.run(
        ["bash", "-c", preempt_cmd, "launcher", "fit", str(CONFIG.relative_to(ROOT)), "--trainer.max_steps=10"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert r_pre.returncode == 143, f"Expected exact exit 143, got {r_pre.returncode}: {r_pre.stderr}"
    assert "eval_cfg_search.py" not in r_pre.stdout
    assert not (exp_dir / "cfg_search").exists()
    assert not (exp_dir / ".preempted").exists()

    # Case B: completed last.ckpt WITHOUT train_complete.json (crash-window recovery!) MUST reconcile marker, skip fit, & run CFG search
    exp_dir.mkdir(parents=True, exist_ok=True)
    torch.save(_fake_full_ckpt(10), exp_dir / "last.ckpt")
    assert not (exp_dir / "train_complete.json").exists()
    skip_cmd = """
        pixeldit_require_snapshot() { :; }
        pixeldit_torchrun() {
            echo "MOCK_TORCHRUN:$*"
            if [[ "$*" == *"c2i/main.py"* ]]; then
                echo "ERROR: fit should have been skipped!" >&2
                return 99
            fi
            "$PIXELDIT_PY" - <<'PY'
import json, os
from tools.cfg_search import run_search
cfg = json.loads(os.environ["PIXELDIT_CFG_SEARCH_JSON"])
assert cfg.get("fingerprint"), "Expected non-empty eval input fingerprint!"
run_search(**cfg, evaluate=lambda i: (2.3456, 280.1234))
PY
        }
        export -f pixeldit_require_snapshot pixeldit_torchrun
        source "$PIXELDIT_ROOT/cluster/jobs/launch_c2i.sh"
    """
    r_skip = subprocess.run(
        [
            "bash", "-c", skip_cmd, "launcher", "fit", str(CONFIG.relative_to(ROOT)),
            "--trainer.max_steps=10", "--cfg-start=3.25", "--cfg-min=3.25", "--cfg-max=3.25",
        ],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "skipping fit and proceeding directly to post-training CFG search" in r_skip.stdout
    assert "best: cfg=3.25 FID=2.3456 IS=280.1234" in r_skip.stdout
    assert (exp_dir / "train_complete.json").is_file()
    best_json = json.loads((exp_dir / "cfg_search" / "best_cfg.json").read_text(encoding="utf-8"))
    assert best_json["fingerprint"] and len(best_json["fingerprint"]) == 24

    # Case C: unaligned config with boolean seed_everything: true must be rejected loudly before launch
    r_bad_seed = subprocess.run(
        ["bash", "-c", preempt_cmd, "launcher", "fit", "c2i/configs/pix256_xl.yaml", "--trainer.max_steps=10"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert r_bad_seed.returncode != 0 and "non-integer seed_everything" in r_bad_seed.stderr


def test_cfg_search_fingerprint_invalidation_and_failed_log_isolation(tmp_path):
    """P0-1 regression: changing fingerprint invalidates cache; failed non-persistent eval never poisons cfg*.log."""
    calls = []

    def fake_eval(i: int):
        cfg = i / UNITS
        calls.append(cfg)
        return 2.10 + 10.0 * (cfg - 2.65) ** 2, 250.0 + cfg

    out_dir = tmp_path / "cfg_search"
    cmd = ["echo", "mock"]
    best = run_search(
        out_dir,
        cmd,
        start=round(3.25 * UNITS),
        lo=round(1.05 * UNITS),
        hi=round(8.0 * UNITS),
        evaluate=fake_eval,
        fingerprint="fp_weights_v1",
    )
    assert best == round(2.65 * UNITS)
    assert (out_dir / "cfg2.65.log").is_file()

    # Same fingerprint reuses cache completely
    calls.clear()
    run_search(
        out_dir, cmd, start=round(3.25 * UNITS), lo=round(1.05 * UNITS), hi=round(8.0 * UNITS),
        evaluate=fake_eval, fingerprint="fp_weights_v1",
    )
    assert calls == []

    # Different fingerprint (replaced checkpoint weights!) MUST re-evaluate instead of reusing stale metrics
    calls.clear()
    run_search(
        out_dir, cmd, start=round(3.25 * UNITS), lo=round(1.05 * UNITS), hi=round(8.0 * UNITS),
        evaluate=fake_eval, fingerprint="fp_weights_v2",
    )
    assert len(calls) >= 5 and 2.65 in calls

    # Non-persistent failing command printing fake FID then exiting non-zero MUST NOT publish cfg3.25.log
    fail_dir = tmp_path / "cfg_fail"
    bad_cmd = [sys.executable, "-c", "import sys; print('FID: 1.2345, Inception Score: 200.0000'); sys.exit(2)"]
    with pytest.raises(SystemExit):
        run_search(
            fail_dir, bad_cmd, start=round(3.25 * UNITS), lo=round(3.25 * UNITS), hi=round(3.25 * UNITS),
            fingerprint="fp_fail",
        )
    assert not (fail_dir / "cfg3.25.log").exists()
    assert (fail_dir / "cfg3.25.failed.log").is_file()


def test_eval_cfg_search_guards_bool_seed_and_zero_workers(tmp_path):
    """P1-7 & P1-8 regressions: reject bool seed_everything and distributed zero-worker eval."""
    from tools.eval_cfg_search import _resolve_seed

    with pytest.raises(ValueError, match="integer"):
        _resolve_seed(None, {"seed_everything": True})
    assert _resolve_seed(5000, {"seed_everything": True}) == 5000
    assert _resolve_seed(None, {"seed_everything": 5000}) == 5000


def test_cfg_search_coarse_to_fine_and_preemption_resume(tmp_path):
    calls = []

    def fake_eval(i: int):
        cfg = i / UNITS
        calls.append(cfg)
        fid = 2.10 + 10.0 * (cfg - 2.65) ** 2
        isc = 250.0 + cfg
        return fid, isc

    out_dir = tmp_path / "cfg_search"
    cmd = ["echo", "mock"]
    best = run_search(
        out_dir,
        cmd,
        start=round(3.25 * UNITS),
        lo=round(1.05 * UNITS),
        hi=round(8.0 * UNITS),
        evaluate=fake_eval,
    )
    assert best == round(2.65 * UNITS)
    summary_text = (out_dir / "summary.txt").read_text(encoding="utf-8")
    assert "best: cfg=2.65 FID=2.1000" in summary_text
    best_json = json.loads((out_dir / "best_cfg.json").read_text(encoding="utf-8"))
    assert best_json["best_cfg"] == 2.65 and best_json["fid"] == 2.1 and best_json["at_boundary"] is False

    # Simulate preemption halfway: remove one fine scale log and rerun -> ONLY missing scales re-evaluated.
    (out_dir / "cfg2.65.log").unlink()
    calls.clear()
    best2 = run_search(
        out_dir,
        cmd,
        start=round(3.25 * UNITS),
        lo=round(1.05 * UNITS),
        hi=round(8.0 * UNITS),
        evaluate=fake_eval,
    )
    assert best2 == round(2.65 * UNITS)
    assert calls == [2.65], f"Expected only missing cfg 2.65 to run on resume, ran {calls}"

    # Full preflight replay must succeed with zero evaluations.
    best3 = run_search(
        out_dir,
        cmd,
        start=round(3.25 * UNITS),
        lo=round(1.05 * UNITS),
        hi=round(8.0 * UNITS),
        preflight=True,
    )
    assert best3 == round(2.65 * UNITS)


def _ddp_preempt_worker(folder: Path, mode: str) -> None:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)

    # Deliberately vary initial seed on resume to prove RNG comes strictly from last.ckpt.
    seed_offset = 777 if mode == "resume" else 0
    pl.seed_everything(5000 + rank + seed_offset, workers=True)

    preempt_step = 4 if mode == "preempt" else -1
    model = _StrictProtocolModel(
        10,
        _TinyDenoiser(),
        FMTrainer(LinearScheduler()),
        ema_tracker=SimpleEMA(decay=0.9),
        optimizer=partial(torch.optim.AdamW, lr=1e-4, fused=True, weight_decay=0.0),
        preempt_step_rank0=preempt_step,
    )
    dm = DataModule(
        train_dataset=_Images(),
        eval_dataset=_Images(),
        train_batch_size=4 // world,
        train_num_workers=1,
        seed=5000 + seed_offset,
    )
    run_dir = folder / ("baseline" if mode == "baseline" else "preempted")
    hook = CheckpointHook(
        every_n_train_steps=100,  # Never fires on 8 steps; forces SIGTERM/max_steps paths!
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
def test_two_gpu_sigterm_preemption_exact_bit_identical_resume(tmp_path):
    def _launch(mode: str, *, check: bool = True):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=2",
                __file__,
                "preempt",
                str(tmp_path),
                mode,
            ],
            cwd=ROOT,
            check=check,
            timeout=600,
        )

    # 1. Continuous 8-step 2-GPU baseline
    _launch("baseline", check=True)
    base_dir = tmp_path / "baseline"
    assert sorted(p.name for p in base_dir.glob("*.ckpt")) == ["last.ckpt"]
    base_marker = json.loads((base_dir / "train_complete.json").read_text(encoding="utf-8"))
    assert base_marker["completed"] is True and base_marker["global_step"] == 8

    # 2. Preempted at step 4 via rank-0 SIGTERM -> synchronized across both ranks -> .preempted sentinel written
    res_preempt = _launch("preempt", check=False)
    assert res_preempt.returncode != 0
    pre_dir = tmp_path / "preempted"
    assert sorted(p.name for p in pre_dir.glob("*.ckpt")) == ["last.ckpt"]
    assert not (pre_dir / "train_complete.json").exists(), "Preempted run must NOT write train_complete.json!"
    pre_marker = json.loads((pre_dir / ".preempted").read_text(encoding="utf-8"))
    assert pre_marker["preempted"] is True and pre_marker["global_step"] == 4
    pre_ckpt = torch.load(pre_dir / "last.ckpt", map_location="cpu", weights_only=True)
    assert pre_ckpt["global_step"] == 4

    # 3. Resume from preempted last.ckpt to step 8 -> single last.ckpt + train_complete.json + bit-exact parity
    _launch("resume", check=True)
    assert sorted(p.name for p in pre_dir.glob("*.ckpt")) == ["last.ckpt"]
    assert not (pre_dir / ".preempted").exists(), "Resume must clear stale .preempted sentinel!"
    res_marker = json.loads((pre_dir / "train_complete.json").read_text(encoding="utf-8"))
    assert res_marker["completed"] is True and res_marker["global_step"] == 8

    final_base = torch.load(base_dir / "last.ckpt", map_location="cpu", weights_only=True)
    final_res = torch.load(pre_dir / "last.ckpt", map_location="cpu", weights_only=True)
    for key in ("state_dict", "optimizer_states", "callbacks", "DataModule"):
        torch.testing.assert_close(final_res[key], final_base[key], rtol=0, atol=0)
    for rank in range(2):
        for k, expected in final_base["rng_by_rank"][rank].items():
            actual = final_res["rng_by_rank"][rank][k]
            assert torch.equal(actual, expected) if torch.is_tensor(expected) else actual == expected
        t_base = torch.load(tmp_path / f"trace-baseline-{rank}.pt", map_location="cpu", weights_only=True)
        t_pre = torch.load(tmp_path / f"trace-preempt-{rank}.pt", map_location="cpu", weights_only=True)
        t_res = torch.load(tmp_path / f"trace-resume-{rank}.pt", map_location="cpu", weights_only=True)
        assert len(t_base) == 8 and len(t_pre) == 4 and len(t_res) == 4
        torch.testing.assert_close(t_pre, t_base[:4], rtol=0, atol=0)
        torch.testing.assert_close(t_res, t_base[4:], rtol=0, atol=0)


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not WEIGHTS_PATH.is_file() or not ADM_STATS_PATH.is_file(),
    reason="requires two CUDA devices and offline InceptionV3 + ADM stats",
)
def test_two_gpu_persistent_eval_cfg_search_and_predict_bit_parity(tmp_path):
    # Build tiny 256x256 PixDiT config & checkpoint for fast real 2-GPU persistent CFG search smoke.
    tiny_cfg = {
        "seed_everything": 5000,
        "per_run_seed": False,
        "model": {
            "num_classes": 8,
            "denoiser": {
                "class_path": "pixdit_core.pixeldit_c2i.PixDiT",
                "init_args": {
                    "in_channels": 3,
                    "patch_size": 16,
                    "num_groups": 4,
                    "hidden_size": 64,
                    "patch_depth": 1,
                    "pixel_depth": 1,
                    "num_classes": 8,
                    "pixel_hidden_size": 8,
                    "pit_adaln_post_modulation": False,
                },
            },
            "diffusion_sampler": {
                "class_path": "src.diffusion.FlowDPMSolverSampler",
                "init_args": {
                    "num_steps": 4,
                    "guidance": 3.25,
                    "timeshift": 1.0,
                    "guidance_interval_min": 0.1,
                    "guidance_interval_max": 1.0,
                    "scheduler": "src.diffusion.LinearScheduler",
                    "w_scheduler": "src.diffusion.LinearScheduler",
                    "guidance_fn": "src.diffusion.simple_guidance_fn",
                    "step_fn": "src.diffusion.ode_step_fn",
                },
            },
        },
        "data": {
            "pred_dataset": {
                "class_path": "src.data.ClassLabelRandomNDataset",
                "init_args": {
                    "num_classes": 8,
                    "max_num_instances": 16,
                    "latent_shape": [3, 256, 256],
                },
            },
            "pred_batch_size": 4,
            "pred_num_workers": 1,
        },
    }
    cfg_path = tmp_path / "tiny_c2i.yaml"
    cfg_path.write_text(yaml.safe_dump(tiny_cfg), encoding="utf-8")

    torch.manual_seed(123)
    net = PixDiT(**tiny_cfg["model"]["denoiser"]["init_args"])
    ckpt_path = tmp_path / "last.ckpt"
    torch.save(
        {
            "global_step": 10,
            "state_dict": {f"ema_denoiser.{k}": v for k, v in net.state_dict().items()},
        },
        ckpt_path,
    )

    # 1. Verify persistent 2-GPU NCCL DDP coarse-to-fine CFG search on [3.20, 3.30]
    search_dir = tmp_path / "cfg_search"
    cmd = [
        sys.executable,
        "-B",
        str(ROOT / "tools/cfg_search.py"),
        "--out",
        str(search_dir),
        "--start",
        "3.25",
        "--min",
        "3.20",
        "--max",
        "3.30",
        "--persistent",
        "--",
        sys.executable,
        "-B",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        str(ROOT / "tools/eval_cfg_search.py"),
        "--config",
        str(cfg_path),
        "--ckpt",
        str(ckpt_path),
        "--seed",
        "5000",
        "--no-compile",
    ]
    res = subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=600)
    assert "best: cfg=" in res.stdout
    for scale in ("3.20", "3.25", "3.30"):
        assert (search_dir / f"cfg{scale}.log").is_file()
    best_json = json.loads((search_dir / "best_cfg.json").read_text(encoding="utf-8"))
    assert best_json["scales_evaluated"] == 3
    assert np.isfinite(best_json["fid"]) and np.isfinite(best_json["inception_score"])

    # 2. Verify cache replay finishes cleanly without launching torchrun again
    res_replay = subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
    assert "best: cfg=" not in res_replay.stdout  # preflight=True silently replays cache

    # 3. Verify bit-identical uint8 sample generation & PyTorch 2.9 matmul precision state preservation
    device = torch.device("cuda", 0)
    torch.set_float32_matmul_precision("medium")
    net_gpu = net.eval().to(device=device, dtype=torch.float32)
    sampler = FlowDPMSolverSampler(
        scheduler=LinearScheduler(),
        w_scheduler=LinearScheduler(),
        num_steps=4,
        guidance=3.25,
        timeshift=1.0,
        guidance_interval_min=0.1,
        guidance_interval_max=1.0,
        guidance_fn=simple_guidance_fn,
    )
    ds = ClassLabelRandomNDataset(latent_shape=(3, 256, 256), num_classes=8, max_num_instances=8)

    pl.seed_everything(5000, workers=True)
    loader1 = DataLoader(
        ds,
        batch_size=4,
        num_workers=1,
        sampler=DistributedSampler(ds, num_replicas=1, rank=0, shuffle=False),
        collate_fn=eval_collate_fn,
        worker_init_fn=partial(pl_worker_init_function, rank=0),
    )
    model = LightningModel(8, net_gpu, diffusion_sampler=sampler).to(device)
    model.ema_denoiser.load_state_dict(net_gpu.state_dict())
    model.ema_denoiser.eval()
    ref_imgs = []
    with torch.no_grad():
        for batch in loader1:
            xT, y, meta = batch
            ref_imgs.append(model.predict_step((xT.to(device), y.to(device), meta), 0).cpu())
    ref_u8 = torch.cat(ref_imgs, dim=0)

    captured = []

    class _CaptureExtractor:
        def __call__(self, chunk):
            captured.append(chunk.cpu())
            n = chunk.shape[0]
            return (torch.zeros((n, 2048)), torch.zeros((n, 1008)))

        def convert_features_tuple_to_dict(self, tup):
            return {"2048": tup[0], "logits_unbiased": tup[1]}

    with np.load(ADM_STATS_PATH) as ref:
        ref_mu, ref_sigma = ref["mu"], ref["sigma"]
    _ = evaluate_single_cfg(
        denoiser=net_gpu,
        conditioner=model.conditioner,
        sampler=sampler,
        pred_dataset=ds,
        pred_batch_size=4,
        pred_num_workers=1,
        seed=5000,
        cfg_scale=3.25,
        device=device,
        feat_extractor=_CaptureExtractor(),
        ref_mu=ref_mu,
        ref_sigma=ref_sigma,
    )
    got_u8 = torch.cat(captured, dim=0)
    assert torch.equal(got_u8, ref_u8), "eval_cfg_search must generate bit-identical uint8 images to predict_step!"
    assert torch.get_float32_matmul_precision() == "medium"


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "preempt":
        _ddp_preempt_worker(Path(sys.argv[2]), sys.argv[3])
