"""One fresh torchrun per FM comparison. See cluster/jobs/benchmark_h200_fm.sh.

Use the production Lightning CLI, optimizer, data and sampling callbacks. The
timed window excludes Kineto. Each rank profiles a separate steady-state window
and reports its own NVML, CUDA events, memory and numerical checks.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import json
import math
import os
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import lightning.pytorch as pl
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "c2i"))

from main import ReWriteRootDirCli  # noqa: E402
from pixdit_core import modules, pixeldit_c2i  # noqa: E402
from pixdit_core.pixeldit_c2i import PixDiT  # noqa: E402
from src.data import DataModule  # noqa: E402
from src.diffusion import BaseSampler, FlowDPMSolverSampler  # noqa: E402
from src.lightning import LabelConditioner, LightningModel  # noqa: E402
from src.utils import SaveImagesHook  # noqa: E402
from tools.profile_h200_baseline import ContinuousNVMLSampler, _merge_cuda_intervals_us  # noqa: E402


def complex_rope(xq, xk, freqs_cis):
    if isinstance(freqs_cis, tuple):
        freqs_cis = freqs_cis[0]

    def rotate(x):
        z = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        return torch.view_as_real(z * freqs_cis[None, :, None, :]).flatten(3).type_as(x)

    return rotate(xq), rotate(xk)


def unfold(self, x):
    return F.unfold(x, kernel_size=self.patch_size, stride=self.patch_size).transpose(1, 2)


def fold(self, pixels, B, H, W):
    p, C = self.patch_size, self.out_channels
    columns = pixels.view(B, -1, p * p, C).permute(0, 3, 2, 1).contiguous()
    return F.fold(columns.view(B, C * p * p, -1), (H, W), kernel_size=p, stride=p)


def legacy_trajectories(self, net, noise, condition, uncondition):
    steps = self.timesteps.to(noise.device, noise.dtype)
    labels = torch.cat([uncondition, condition])
    x, prev = noise, None
    xs, vs = [x], []
    for i, (t, t_next) in enumerate(zip(steps[:-1], steps[1:])):
        dt = t_next - t
        t = t.repeat(len(noise))
        out = net(torch.cat([x, x]), t.repeat(2), labels)
        g = self.guidance[i] if isinstance(self.guidance, list) else self.guidance
        v = self.guidance_fn(out, g if self.guidance_interval_min < t[0] < self.guidance_interval_max else 1.0)
        x = x + v * dt if prev is None else x + dt * (1.5 * v - 0.5 * prev)
        prev = v
        xs.append(x)
        vs.append(v)
    vs.append(torch.zeros_like(x))
    return xs, vs


@contextmanager
def legacy_kernels():
    """Isolate the pre-v1 kernels in the baseline process, outside production code."""
    with ExitStack() as stack:
        for target, name, fn in (
            (PixDiT, "_patchify", unfold),
            (PixDiT, "_unpatchify", fold),
            (pixeldit_c2i, "rotary_cos_sin", lambda z: (z,)),
            (modules, "apply_rotary_emb", complex_rope),
            (FlowDPMSolverSampler, "_impl_sampling", legacy_trajectories),
            (FlowDPMSolverSampler, "forward", BaseSampler.forward),
        ):
            stack.enter_context(patch.object(target, name, fn))
        yield


class _LegacyConditioner(LabelConditioner):
    def _impl_condition(self, y, metadata):
        return torch.tensor(y).long().cuda()

    def _impl_uncondition(self, y, metadata):
        return torch.full((len(y),), self.null_condition, dtype=torch.long).cuda()


class _LegacyModel(LightningModel):
    """Restore pre-v1 scalar logging while keeping the EMA race fix in both arms."""

    def configure_model(self) -> None:
        self.conditioner = _LegacyConditioner(self.conditioner.null_condition)
        super().configure_model()

    def log_dict(self, dictionary, **kwargs):
        super().log_dict(dictionary, **(kwargs | {"prog_bar": True}))

    def on_before_optimizer_step(self, optimizer, optimizer_idx=None):
        self.ema_tracker.wait_on_current_stream()
        self.log("train/lr", optimizer.param_groups[0]["lr"], on_step=True)
        self.log("train/ema_decay", self.ema_tracker.decay, on_step=True)


def _legacy_train_batch(batch):
    x, y, metadata = zip(*copy.deepcopy(batch))
    return (
        torch.stack(x),
        y,
        {
            "raw_image": torch.stack([m["raw_image"] for m in metadata]),
            "class": [m["class"] for m in metadata],
        },
    )


def _legacy_predict_batch(batch):
    x, y, metadata = zip(*copy.deepcopy(batch))
    return torch.stack(x), y, metadata


class _LegacyData(DataModule):
    def train_dataloader(self):
        loader = super().train_dataloader()
        loader.collate_fn = _legacy_train_batch
        return loader

    def predict_dataloader(self):
        loader = super().predict_dataloader()
        loader.collate_fn = _legacy_predict_batch
        loader.pin_memory = False
        return loader


class _RankNVML(ContinuousNVMLSampler):
    def _init_nvml(self):
        # CUDA ordinal order need not match NVML device order.
        uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        self._nvml = ctypes.CDLL("libnvidia-ml.so.1")
        handle = ctypes.c_void_p()
        key = ("GPU-" + uuid.removeprefix("GPU-")).encode()
        if self._nvml.nvmlInit_v2() or self._nvml.nvmlDeviceGetHandleByUUID(key, ctypes.byref(handle)):
            raise RuntimeError(f"Cannot open NVML device {uuid}")
        self._handles = [(uuid, handle)]


class Telemetry(pl.Callback):
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.monitor = _RankNVML(interval_ms=25)
        self.losses = []
        self.events = []
        self.report = {}
        self.samples = 0
        self.seeds = hashlib.sha256()
        self.prof = None

    def _start(self) -> None:
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.reset_peak_memory_stats()
        self.monitor.start()
        self.start_time = time.perf_counter()
        self._event()

    def _event(self) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append(event)

    def _stop(self) -> None:
        torch.cuda.synchronize()
        seconds = time.perf_counter() - self.start_time
        nvml = self.monitor.stop()
        device = torch.cuda.get_device_properties(torch.cuda.current_device())
        peak = torch.cuda.max_memory_reserved()
        total_gib = device.total_memory / 2**30
        nvml_used = nvml.get("vram_used_max_gib")
        self.report.update(
            rank=dist.get_rank(),
            device=device.name,
            uuid=str(device.uuid),
            wall_seconds=seconds,
            nvml=nvml,
            samples=self.samples,
            cuda_step_ms=[a.elapsed_time(b) for a, b in zip(self.events, self.events[1:])],
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=peak / 2**30,
            headroom_gib=total_gib - peak / 2**30,
            nvml_headroom_gib=(total_gib - nvml_used) if nvml_used is not None else None,
        )

    def _start_kineto(self) -> None:
        self.prof = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        )
        self.prof.start()
        self.kineto_start = time.perf_counter()

    def _stop_kineto(self) -> None:
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - self.kineto_start
        self.prof.stop()
        merged = _merge_cuda_intervals_us(self.prof)
        merged["window_duty_pct"] = 100 * merged.get("cuda_busy_ms", 0) / (elapsed * 1000)
        self.report["kineto"] = merged
        self.prof = None

    @torch.inference_mode(False)
    def _finish(self, trainer, finite: bool):
        self.report.update(finite=finite, graph_breaks=dict(torch._dynamo.utils.counters["graph_break"]))
        ranks = [None] * trainer.world_size
        dist.all_gather_object(ranks, self.report)
        result = summarize(self.args, ranks)
        if trainer.is_global_zero:
            path = self.args.out / f"{self.args.name}.json"
            path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(json.dumps(result["summary"]), flush=True)
        if not result["summary"]["finite"]:
            raise FloatingPointError("Nonfinite FM benchmark results")
        if any(
            r["nvml"].get("gpu_util_mean_pct") is None
            or not r["nvml"].get("num_samples")
            or not r["kineto"]["num_cuda_events"]
            for r in ranks
        ):
            raise RuntimeError("Missing valid NVML or Kineto measurements")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        self.losses.append(outputs["loss"].detach())
        if step == self.args.warmup:
            self._start()
        elif self.args.warmup < step <= self.args.warmup + self.args.steps:
            self.samples += len(batch[0])
            self._event()
            if step == self.args.warmup + self.args.steps:
                self._stop()
                self._start_kineto()

    @torch.no_grad()
    def on_train_end(self, trainer, pl_module):
        self._stop_kineto()
        pl_module._synchronize_ema()
        losses = torch.stack(self.losses)
        self.report["losses"] = [v if math.isfinite(v) else None for v in losses.tolist()]
        # Validate final weights, gradients, EMA and optimizer moments outside both windows.
        tensors = list(pl_module.parameters())
        tensors += [p.grad for p in pl_module.parameters() if p.grad is not None]
        for state in trainer.optimizers[0].state.values():
            tensors.extend([state["exp_avg"], state["exp_avg_sq"]])
        finite = torch.stack([t.isfinite().all() for t in tensors]).all() & losses.isfinite().all()
        self._finish(trainer, bool(finite))

    def on_predict_start(self, trainer, pl_module):
        self.valid = torch.ones((), dtype=torch.bool, device=pl_module.device)
        self._first_fp_endpoint = None

        def check_endpoint(module, inputs, endpoint):
            self.valid.logical_and_(endpoint.isfinite().all())
            if self._first_fp_endpoint is None and dist.get_rank() == 0:
                # Capture the first 8 floating-point endpoints before uint8 quantization for parity checks.
                self._first_fp_endpoint = endpoint[:8].detach().float().cpu()

        self.hook = pl_module.diffusion_sampler.register_forward_hook(check_endpoint)
        self._start()

    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if batch_idx == 0:
            self.replay = batch
            hook = next(c for c in trainer.callbacks if isinstance(c, SaveImagesHook))
            self.report["archive"] = str(Path(hook.target_dir) / "output.npz")
        self.samples += len(outputs)
        for metadata in batch[2]:
            self.seeds.update(f"{metadata['condition']}:{metadata['seed']}\n".encode())
        self._event()

    def on_predict_end(self, trainer, pl_module):
        self._stop()
        self.hook.remove()
        self.report["seed_digest"] = self.seeds.hexdigest()
        if self._first_fp_endpoint is not None:
            ep_path = self.args.out / f"{self.args.name}_rank0_fp_endpoints.pt"
            torch.save(self._first_fp_endpoint, ep_path)
            self.report["fp_endpoints_path"] = str(ep_path)
        # Replay the first full batch after the timed 50K pass, with no extra image writes.
        self._start_kineto()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pl_module.predict_step(self.replay, 0)
        self._stop_kineto()
        self._finish(trainer, bool(self.valid))


def summarize(args: argparse.Namespace, ranks: list[dict]) -> dict:
    seconds = max(r["wall_seconds"] for r in ranks)
    count = sum(r["samples"] for r in ranks)
    training = args.mode == "fit"
    expected = args.steps * 256 if training else 50000
    if count != expected:
        raise RuntimeError(f"Measured {count} samples, expected {expected}")
    summary = dict(
        name=args.name,
        samples=count,
        seconds=seconds,
        images_per_second=count / seconds,
        finite=all(r["finite"] for r in ranks),
        graph_break_count=sum(len(r.get("graph_breaks") or {}) for r in ranks),
        min_nvml_pct=min(r["nvml"].get("gpu_util_mean_pct") or 0 for r in ranks),
        min_kineto_pct=min(r["kineto"]["window_duty_pct"] for r in ranks),
        min_kineto_span_duty_pct=min(r["kineto"].get("cuda_active_duty_cycle_pct") or 0 for r in ranks),
        min_headroom_gib=min(r["headroom_gib"] for r in ranks),
        min_nvml_headroom_gib=min(
            (r["nvml_headroom_gib"] for r in ranks if r.get("nvml_headroom_gib") is not None),
            default=None,
        ),
    )
    summary["duty_pass"] = min(summary["min_nvml_pct"], summary["min_kineto_pct"]) >= 95
    summary["rank_skew_ms"] = 1000 * (seconds - min(r["wall_seconds"] for r in ranks))
    if training:
        step_s = seconds / args.steps
        summary.update(
            step_ms=1000 * step_s,
            hours_80ep=400320 * step_s / 3600,
            mfu_pct=100 * 3 * 311.194e9 * 32 / (989e12 * step_s),
        )
    return {"summary": summary, "settings": vars(args) | {"out": str(args.out)}, "ranks": ranks}


def _image_digests(path: str, batch_size: int) -> list[str]:
    # The production archive is batch-major, then rank-major. Compare each rank's
    # original sequence outside timing, without an extra GPU copy per batch.
    with np.load(path) as archive:
        images = archive["arr_0"]
    if len(images) != 50000:
        raise ValueError(f"Expected 50000 images in {path}")
    digests = [hashlib.sha256() for _ in range(8)]
    for start in range(0, len(images), 8 * batch_size):
        for digest, batch in zip(digests, np.split(images[start : start + 8 * batch_size], 8)):
            digest.update(batch)
    return [d.hexdigest() for d in digests]


def compare(out: Path, cudnn: bool) -> None:
    def read(name: str) -> dict:
        return json.loads((out / f"{name}.json").read_text())

    results = {}
    pairs_to_compare = [
        ("profiled", "baseline"),
        ("bucket25", "baseline"),
        ("bucket64", "baseline"),
        ("bucket90", "baseline"),
        ("bucket128", "baseline"),
        ("sample128", "sample32"),
        *([("cudnn64", "bucket64")] if cudnn else []),
    ]
    for name, reference in pairs_to_compare:
        if not (out / f"{name}.json").exists() or not (out / f"{reference}.json").exists():
            continue
        a, b = read(reference), read(name)
        pairs = list(zip(a["ranks"], b["ranks"], strict=True))
        row = dict(b["summary"], reference=reference, speedup=a["summary"]["seconds"] / b["summary"]["seconds"])
        if name == "sample128":
            row["same_seeds"] = all(x["seed_digest"] == y["seed_digest"] for x, y in pairs)
            row["same_images"] = _image_digests(a["ranks"][0]["archive"], 32) == _image_digests(
                b["ranks"][0]["archive"], 128
            )
            ep_a = a["ranks"][0].get("fp_endpoints_path")
            ep_b = b["ranks"][0].get("fp_endpoints_path")
            if ep_a and ep_b and Path(ep_a).exists() and Path(ep_b).exists():
                ta = torch.load(ep_a, map_location="cpu", weights_only=True)
                tb = torch.load(ep_b, map_location="cpu", weights_only=True)
                row["fp_endpoint_max_abs_diff"] = float((ta - tb).abs().max().item())
        else:
            row["max_loss_diff"] = max(
                abs(u - v) for x, y in pairs for u, v in zip(x["losses"], y["losses"], strict=True)
            )
        results[name] = row
    report = json.dumps(results, indent=2, allow_nan=False)
    (out / "comparison.json").write_text(report + "\n")
    print(report)
    if "sample128" in results and not results["sample128"]["same_seeds"]:
        raise RuntimeError("Sampling seed sequences diverged")
    for name, row in results.items():
        if not row.get("finite", False):
            raise RuntimeError(f"Variant {name} produced nonfinite values")
        if name.startswith("bucket") and row.get("graph_break_count", 0) > 0:
            raise RuntimeError(f"Optimized variant {name} had Dynamo graph breaks: {row['graph_break_count']}")


def cli_args(args: argparse.Namespace) -> list[str]:
    legacy = args.baseline
    argv = [
        args.mode,
        "-c",
        str(ROOT / "c2i/configs/pix256_xl_norepa.yaml"),
        f"--per_run_seed={'true' if args.mode == 'fit' else 'false'}",
        "--seed_everything=5000",
        "--auto_resume=false",
        f"--trainer.default_root_dir={args.out}",
        f"--tags.exp={args.name}",
        f"--trainer.strategy.init_args.bucket_cap_mb={args.bucket}",
        f"--trainer.strategy.init_args.gradient_as_bucket_view={str(not legacy).lower()}",
    ]
    if args.mode == "fit":
        argv += [
            f"--trainer.logger.init_args.save_dir={args.out}",
            "--trainer.callbacks=[]",
            "--trainer.enable_checkpointing=false",
            "--trainer.limit_val_batches=0",
            f"--trainer.max_steps={args.warmup + args.steps + args.profile_steps}",
            f"--model.enable_profiling={str(args.name == 'profiled').lower()}",
            f"--model.optimizer.init_args.fused={str(not legacy).lower()}",
            f"--data.train_dataset.init_args.return_uint8={str(not legacy).lower()}",
        ]
        if legacy:
            argv += [
                "--data.train_num_workers=4",
                "--data.train_prefetch_factor=8",
                "--model.profiling_print_freq=1000",
                "--model.profiling_warmup_steps=100",
            ]
    else:
        argv += [
            f"--ckpt_path={args.checkpoint}",
            "--return_predictions=false",
            f"--data.pred_batch_size={32 if legacy else 128}",
        ]
    return argv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "predict", "compare"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--profiled", action="store_true")
    parser.add_argument("--bucket", type=int, choices=[25, 64, 90, 128], default=64)
    parser.add_argument("--cudnn", action="store_true")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--profile-steps", type=int, default=3)
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    if args.mode == "compare":
        compare(args.out, args.cudnn)
        return
    if min(args.warmup, args.steps, args.profile_steps) < 1:
        parser.error("positive warmup, measurement and profiling windows are required")
    if args.mode == "predict" and not args.checkpoint:
        parser.error("prediction requires a shared --checkpoint")
    if args.cudnn and (args.baseline or args.bucket != 64 or args.mode != "fit"):
        parser.error("compare cuDNN against optimized bucket 64 only")
    if args.profiled and (not args.baseline or args.mode != "fit"):
        parser.error("--profiled requires fit --baseline")
    if int(os.environ.get("WORLD_SIZE", "0")) != 8:
        parser.error("launch with the one-node eight-GPU torchrun wrapper")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if torch.cuda.get_device_capability() != (9, 0) or device.total_memory < 130 * 2**30:
        parser.error("Stage 4 requires H200-class Hopper SM90 devices")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.baseline:
        args.bucket = 25
    if args.mode == "predict":
        args.name = "sample32" if args.baseline else "sample128"
    elif args.baseline:
        args.name = "profiled" if args.profiled else "baseline"
    else:
        args.name = "cudnn64" if args.cudnn else f"bucket{args.bucket}"

    if args.mode == "fit":
        # Shared deterministic base seed across ranks (Lightning adds +rank for rank-distinct streams).
        os.environ["PIXELDIT2_RUN_SEED"] = "5000"
    with ExitStack() as stack:
        if args.baseline:
            stack.enter_context(legacy_kernels())
        if args.cudnn:
            stack.enter_context(sdpa_kernel(SDPBackend.CUDNN_ATTENTION))
        ReWriteRootDirCli(
            _LegacyModel if args.baseline else LightningModel,
            _LegacyData if args.baseline else DataModule,
            auto_configure_optimizers=False,
            save_config_callback=None,
            trainer_defaults={"callbacks": [Telemetry(args)]},
            args=cli_args(args),
        )


if __name__ == "__main__":
    main()
