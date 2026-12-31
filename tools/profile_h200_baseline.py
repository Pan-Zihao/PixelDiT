#!/usr/bin/env python3
"""Infra Stage-1 Real-GPU Baseline Profiler for PixelDiT-XL/16 (ImageNet 256x256, BS=256).

Captures an unbiased, purely factual Systems Telemetry Dossier on 8xH200 (or local 8xA100):
  1. torch._dynamo.explain graph-break & Inductor audit for PixDiT and DINOv2
  2. DataLoader + collate_fn CPU/IO throughput on real ImageNet-256 memmap
  3. Continuous 25ms in-step NVML telemetry across all 8 GPUs (NEVER post-synchronize snapshots)
  4. Steady-state training step time, rank-to-rank skew, VRAM headroom, and CUDA-event duty cycle
     for BOTH official_default (enable_profiling=True) and official_noprof (enable_profiling=False)
  5. Phase-by-phase wall/CUDA breakdown (Data/H2D, Patch-DiT, Pixel-PiT, DINOv2, Backward+DDP, Optim, EMA)
  6. Kineto torch.profiler merged-interval GPU compute duty cycle + top CUDA/CPU kernels
  7. FlowDPMSolverSampler (100-step CFG=3.25) sampling throughput & VRAM headroom (BS=32/64/128)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "c2i") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "c2i"))

from pixdit_core.pixeldit_c2i import PixDiT  # noqa: E402
from src.data import CustomINH5Dataset, DataModule, collate_fn  # noqa: E402
from src.diffusion import (  # noqa: E402
    DINOv2,
    FlowDPMSolverSampler,
    LinearScheduler,
    REPATrainer,
    ode_step_fn,
    simple_guidance_fn,
)
from src.lightning import LightningModel  # noqa: E402
from src.utils import SimpleEMA  # noqa: E402


# ---------------------------------------------------------------------------
# High-frequency (25ms) continuous NVML monitor via ctypes (zero extra deps)
# ---------------------------------------------------------------------------
class _NVMLUtil(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NVMLMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class ContinuousNVMLSampler:
    """Samples NVML utilization/power/clocks/memory every `interval_ms` across all visible GPUs."""

    def __init__(self, interval_ms: float = 25.0):
        self.interval_s = max(0.005, interval_ms / 1000.0)
        self._stop = threading.Event()
        self._thread = None
        self._samples = []
        self._nvml = None
        self._handles = []

    def _init_nvml(self):
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        if nvml.nvmlInit_v2() != 0:
            raise RuntimeError("nvmlInit_v2 failed")
        cnt = ctypes.c_uint()
        nvml.nvmlDeviceGetCount_v2(ctypes.byref(cnt))
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis:
            wanted = [int(tok.strip()) for tok in vis.split(",") if tok.strip().isdigit()]
        else:
            wanted = list(range(cnt.value))
        handles = []
        for idx in wanted:
            if 0 <= idx < cnt.value:
                h = ctypes.c_void_p()
                if nvml.nvmlDeviceGetHandleByIndex_v2(idx, ctypes.byref(h)) == 0:
                    handles.append((idx, h))
        self._nvml = nvml
        self._handles = handles

    def _loop(self):
        util = _NVMLUtil()
        mem = _NVMLMemory()
        power_mw = ctypes.c_uint()
        sm_clk = ctypes.c_uint()
        while not self._stop.is_set():
            ts = time.perf_counter()
            row_gpu, row_mem, row_pwr, row_clk, row_used_gib = [], [], [], [], []
            for _, h in self._handles:
                if self._nvml.nvmlDeviceGetUtilizationRates(h, ctypes.byref(util)) == 0:
                    row_gpu.append(int(util.gpu))
                    row_mem.append(int(util.memory))
                if self._nvml.nvmlDeviceGetPowerUsage(h, ctypes.byref(power_mw)) == 0:
                    row_pwr.append(power_mw.value / 1000.0)
                if self._nvml.nvmlDeviceGetClockInfo(h, 1, ctypes.byref(sm_clk)) == 0:  # 1 = NVML_CLOCK_SM
                    row_clk.append(int(sm_clk.value))
                if self._nvml.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem)) == 0:
                    row_used_gib.append(mem.used / (1024.0 ** 3))
            self._samples.append((ts, row_gpu, row_mem, row_pwr, row_clk, row_used_gib))
            self._stop.wait(self.interval_s)

    def start(self):
        self._samples = []
        self._stop.clear()
        try:
            self._init_nvml()
        except Exception as exc:
            self._nvml = None
            print(f"[NVML] warning: unavailable ({exc})", flush=True)
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None

        if not self._samples:
            return {"num_samples": 0}

        gpu_mat = np.array([s[1] for s in self._samples if s[1]], dtype=np.float64)
        mem_mat = np.array([s[2] for s in self._samples if s[2]], dtype=np.float64)
        pwr_mat = np.array([s[3] for s in self._samples if s[3]], dtype=np.float64)
        clk_mat = np.array([s[4] for s in self._samples if s[4]], dtype=np.float64)
        used_mat = np.array([s[5] for s in self._samples if s[5]], dtype=np.float64)

        per_gpu_mean = [round(float(x), 2) for x in gpu_mat.mean(axis=0)] if gpu_mat.size else []
        per_gpu_p10 = [round(float(x), 2) for x in np.percentile(gpu_mat, 10, axis=0)] if gpu_mat.size else []
        return {
            "num_samples": len(self._samples),
            "interval_ms": round(self.interval_s * 1000.0, 1),
            "gpu_util_mean_pct": round(float(gpu_mat.mean()), 2) if gpu_mat.size else None,
            "gpu_util_p10_pct": round(float(np.percentile(gpu_mat, 10)), 2) if gpu_mat.size else None,
            "gpu_util_p50_pct": round(float(np.percentile(gpu_mat, 50)), 2) if gpu_mat.size else None,
            "gpu_util_p90_pct": round(float(np.percentile(gpu_mat, 90)), 2) if gpu_mat.size else None,
            "gpu_util_ge95_frac_pct": round(float((gpu_mat >= 95).mean() * 100.0), 2) if gpu_mat.size else None,
            "gpu_util_lt50_frac_pct": round(float((gpu_mat < 50).mean() * 100.0), 2) if gpu_mat.size else None,
            "per_gpu_util_mean_pct": per_gpu_mean,
            "per_gpu_util_p10_pct": per_gpu_p10,
            "mem_bw_util_mean_pct": round(float(mem_mat.mean()), 2) if mem_mat.size else None,
            "power_mean_w": round(float(pwr_mat.mean()), 1) if pwr_mat.size else None,
            "power_max_w": round(float(pwr_mat.max()), 1) if pwr_mat.size else None,
            "sm_clock_mean_mhz": round(float(clk_mat.mean()), 1) if clk_mat.size else None,
            "vram_used_max_gib": round(float(used_mat.max()), 2) if used_mat.size else None,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_pixdit_xl(cfg: dict) -> PixDiT:
    init_args = dict(cfg["model"]["denoiser"]["init_args"])
    return PixDiT(**init_args)


def _explain_compile(device: torch.device, cfg: dict) -> dict:
    """Audit torch._dynamo graph breaks for PixDiT-XL and DINOv2."""
    out = {}
    torch._dynamo.reset()
    model = _build_pixdit_xl(cfg).to(device)
    x = torch.randn(2, 3, 256, 256, device=device, dtype=torch.bfloat16)
    t = torch.tensor([0.5, 0.25], device=device, dtype=torch.bfloat16)
    y = torch.tensor([0, 1], device=device, dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        exp = torch._dynamo.explain(model)(x, t, y)
    out["pixdit_xl"] = {
        "graph_count": int(exp.graph_count),
        "graph_break_count": int(exp.graph_break_count),
        "break_reasons": [str(r) for r in exp.break_reasons][:10],
        "ops_per_graph": [len(g) if isinstance(g, (list, tuple)) else int(g) for g in (exp.ops_per_graph or [])],
    }
    del model, x, t, y
    torch.cuda.empty_cache()

    torch._dynamo.reset()
    dino = DINOv2().to(device).eval()
    raw = torch.rand(2, 3, 256, 256, device=device)
    # Test inner encoder.forward_features (what DINOv2.compile() compiles)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        x_in = torch.nn.functional.interpolate(raw, (224, 224), mode="bicubic").to(torch.bfloat16)
        exp_d = torch._dynamo.explain(dino.encoder.forward_features)(x_in)
    out["dinov2_vitb14"] = {
        "graph_count": int(exp_d.graph_count),
        "graph_break_count": int(exp_d.graph_break_count),
        "break_reasons": [str(r) for r in exp_d.break_reasons][:10],
    }
    del dino, raw, x_in
    torch.cuda.empty_cache()
    return out


def _benchmark_pixdit_components(cfg: dict, batch_size: int, device: torch.device) -> dict:
    """Measure eager vs compiled forward time split across Patch-DiT and Pixel-PiT sub-stages."""
    model = _build_pixdit_xl(cfg).to(device).eval()
    x = torch.randn(batch_size, 3, 256, 256, device=device, dtype=torch.bfloat16)
    t = torch.full((batch_size,), 0.5, device=device, dtype=torch.bfloat16)
    y = torch.zeros(batch_size, device=device, dtype=torch.long)

    def _time_fn(fn, iters=10):
        for _ in range(3):
            fn()
        torch.cuda.synchronize(device)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize(device)
        return round(s.elapsed_time(e) / iters, 3)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        B, _, H, W = x.shape
        pos = model.fetch_pos(H // model.patch_size, W // model.patch_size, x.device)
        t_emb = model.t_embedder(t.view(-1)).view(B, -1, model.hidden_size)
        y_emb = model.y_embedder(y).view(B, 1, model.hidden_size)
        c = torch.nn.functional.silu(t_emb + y_emb)
        x_patches = torch.nn.functional.unfold(x, kernel_size=model.patch_size, stride=model.patch_size).transpose(1, 2)
        s0 = model.s_embedder(x_patches)

        def _patch_stage():
            s = s0
            for blk in model.patch_blocks:
                s = blk(s, c, pos, None)
            return torch.nn.functional.silu(t_emb + s)

        s_out = _patch_stage()
        s_cond = s_out.view(B * s_out.shape[1], model.hidden_size)
        x_pix0 = model.pixel_embedder(x, img_height=H, img_width=W, patch_size=model.patch_size)

        def _pixel_stage():
            xp = x_pix0
            for blk in model.pixel_blocks:
                xp = blk(xp, s_cond, H, W, model.patch_size, None)
            return xp

        eager_total = _time_fn(lambda: model(x, t, y))
        eager_patch = _time_fn(_patch_stage)
        eager_pixel_embed = _time_fn(lambda: model.pixel_embedder(x, img_height=H, img_width=W, patch_size=model.patch_size))
        eager_pixel = _time_fn(_pixel_stage)

        # Compiled full forward
        torch._dynamo.reset()
        model.compile()
        comp_total = _time_fn(lambda: model(x, t, y))

    del model, x, t, y, s0, s_out, s_cond, x_pix0
    torch.cuda.empty_cache()
    return {
        "batch_size": batch_size,
        "eager_total_fwd_ms": eager_total,
        "eager_patch_26blocks_ms": eager_patch,
        "eager_pixel_embed_ms": eager_pixel_embed,
        "eager_pixel_4blocks_ms": eager_pixel,
        "compiled_total_fwd_ms": comp_total,
    }


def _benchmark_dataloader(data_dir: str, batch_size: int, num_workers: int, prefetch_factor: int, device: torch.device, n_batches: int = 30) -> dict:
    ds = CustomINH5Dataset(data_dir, random_flip=False)
    sampler = torch.utils.data.distributed.DistributedSampler(ds, shuffle=True, seed=42)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        collate_fn=collate_fn,
        sampler=sampler,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )
    it = iter(loader)
    # Warmup 5 batches
    for _ in range(5):
        _ = next(it)

    fetch_ms, h2d_ms = [], []
    for _ in range(n_batches):
        t0 = time.perf_counter()
        x, y, meta = next(it)
        t1 = time.perf_counter()
        _x = x.to(device, non_blocking=True)
        _raw = meta["raw_image"].to(device, non_blocking=True)
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        fetch_ms.append((t1 - t0) * 1000.0)
        h2d_ms.append((t2 - t1) * 1000.0)
    del it, loader
    return {
        "dataset_type": type(ds._delegate or ds).__name__,
        "dataset_len": len(ds),
        "batch_size": batch_size,
        "num_workers": num_workers,
        "prefetch_factor": prefetch_factor,
        "fetch_mean_ms": round(float(np.mean(fetch_ms)), 3),
        "fetch_p95_ms": round(float(np.percentile(fetch_ms, 95)), 3),
        "h2d_mean_ms": round(float(np.mean(h2d_ms)), 3),
        "h2d_p95_ms": round(float(np.percentile(h2d_ms, 95)), 3),
    }


def _merge_cuda_intervals_us(prof) -> dict:
    """Compute TRUE merged GPU kernel busy duty-cycle from Kineto events."""
    events = prof.events()
    intervals = []
    min_ts, max_ts = None, None
    for ev in events:
        tr = getattr(ev, "time_range", None)
        if tr is None:
            continue
        start, end = tr.start, tr.end
        if end <= start:
            continue
        # Track overall window across all events
        if min_ts is None or start < min_ts:
            min_ts = start
        if max_ts is None or end > max_ts:
            max_ts = end
        dev_type = getattr(ev, "device_type", None)
        is_cuda = (dev_type == torch.autograd.DeviceType.CUDA)
        if is_cuda:
            intervals.append((start, end))

    if not intervals or min_ts is None or max_ts is None or max_ts <= min_ts:
        return {"cuda_busy_pct": None, "num_cuda_events": 0}

    intervals.sort()
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))

    busy_us = sum(e - s for s, e in merged)
    # Measure strictly between first and last CUDA kernel in the profiled steady-state window
    cuda_span_us = merged[-1][1] - merged[0][0]
    gaps_us = [merged[i + 1][0] - merged[i][1] for i in range(len(merged) - 1)]
    gaps_gt_100us = [g for g in gaps_us if g > 100]
    return {
        "num_cuda_events": len(intervals),
        "cuda_span_ms": round(cuda_span_us / 1000.0, 2),
        "cuda_busy_ms": round(busy_us / 1000.0, 2),
        "cuda_idle_ms": round((cuda_span_us - busy_us) / 1000.0, 2),
        "cuda_active_duty_cycle_pct": round(100.0 * busy_us / max(1, cuda_span_us), 2),
        "num_gaps_gt_100us": len(gaps_gt_100us),
        "max_gap_ms": round(max(gaps_us) / 1000.0, 3) if gaps_us else 0.0,
        "sum_gaps_gt_100us_ms": round(sum(gaps_gt_100us) / 1000.0, 2),
    }


def _profile_training_mode(
    cfg: dict,
    data_dir: str,
    batch_size: int,
    num_workers: int,
    enable_profiling_flag: bool,
    warmup_steps: int,
    measure_steps: int,
    run_kineto: bool,
    rank: int,
    world_size: int,
    device: torch.device,
) -> dict:
    """Profile exact official PixelDiT-XL + REPATrainer(DINOv2) + SimpleEMA + DDP training loop."""
    import lightning.pytorch as pl

    torch._dynamo.reset()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    pl.seed_everything(42 + rank, workers=True)

    denoiser = _build_pixdit_xl(cfg)
    scheduler = LinearScheduler()
    encoder = DINOv2()
    trainer_mod = REPATrainer(
        scheduler=scheduler,
        lognorm_t=True,
        timeshift=1.0,
        encoder=encoder,
        align_layer=8,
        proj_denoiser_dim=1152,
        proj_hidden_dim=1152,
        proj_encoder_dim=768,
    )
    ema_tracker = SimpleEMA(decay=0.9999)

    model = LightningModel(
        num_classes=1000,
        denoiser=denoiser,
        diffusion_trainer=trainer_mod,
        diffusion_sampler=None,
        ema_tracker=ema_tracker,
        optimizer=lambda params: torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0),
        enable_profiling=enable_profiling_flag,
        profiling_print_freq=1000,
        profiling_warmup_steps=100,
        log_grad_norm=False,
    ).to(device)

    # Mirror exact LightningModel.configure_model + DDP setup
    from src.utils import copy_params, no_grad

    copy_params(src_model=model.denoiser, dst_model=model.ema_denoiser)
    no_grad(model.conditioner)
    no_grad(model.ema_denoiser)
    model.ema_denoiser.to(torch.float32)
    model.denoiser.compile()
    model.ema_denoiser.compile()

    ddp_denoiser = torch.nn.parallel.DistributedDataParallel(
        model.denoiser,
        device_ids=[device.index],
        output_device=device.index,
    )
    ddp_proj = torch.nn.parallel.DistributedDataParallel(
        model.diffusion_trainer.proj,
        device_ids=[device.index],
        output_device=device.index,
    )
    model.diffusion_trainer.proj = ddp_proj
    ema_tracker.setup_models(net=ddp_denoiser.module, ema_net=model.ema_denoiser)

    opt_cfg = model.configure_optimizers()
    optimizer = opt_cfg["optimizer"]
    all_trainable = [p for g in optimizer.param_groups for p in g["params"]]

    # Exact DataModule loader
    ds = CustomINH5Dataset(data_dir, random_flip=False)
    sampler = torch.utils.data.distributed.DistributedSampler(
        ds, num_replicas=world_size, rank=rank, shuffle=True, seed=42
    )
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=8 if num_workers > 0 else None,
        collate_fn=collate_fn,
        sampler=sampler,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )
    data_iter = iter(loader)

    # Optional TimeProfiler matching official pix256_xl.yaml
    from src.utils import TimeProfiler

    time_profiler = None
    if enable_profiling_flag:
        time_profiler = TimeProfiler(
            enabled=True,
            print_freq=1000,
            warmup_steps=100,
            window_size=100,
            detailed=True,
            track_memory=True,
            export_json=False,
            rank=rank,
            world_size=world_size,
        )

    def _one_step(step_idx: int):
        if time_profiler is not None:
            time_profiler.start_step()
        x, y, metadata = next(data_iter)
        x = x.to(device, non_blocking=True)
        metadata["raw_image"] = metadata["raw_image"].to(device, non_blocking=True)

        with torch.no_grad():
            if time_profiler is not None:
                with time_profiler.profile("data/conditioning"):
                    condition, uncondition = model.conditioner(y, metadata)
            else:
                condition, uncondition = model.conditioner(y, metadata)

        # Call REPATrainer exactly as official training_step does
        # Note: hook must attach to underlying module.patch_blocks[align_layer - 1]
        if time_profiler is not None:
            with time_profiler.profile("training/diffusion_forward"):
                loss_dict = _repa_step_ddp(model.diffusion_trainer, ddp_denoiser, x, condition, uncondition, metadata)
        else:
            loss_dict = _repa_step_ddp(model.diffusion_trainer, ddp_denoiser, x, condition, uncondition, metadata)

        loss = loss_dict["loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        optimizer.step()
        ema_tracker.ema_step()

        if time_profiler is not None:
            for k, v in loss_dict.items():
                _ = v.item()
            time_profiler.end_step()
        return loss_dict

    # Warmup (includes torch.compile Inductor compilation & any Dynamo recompiles)
    torch._dynamo.utils.counters.clear()
    dist.barrier()
    t_warm0 = time.perf_counter()
    warmup_step_ms = []
    for s in range(warmup_steps):
        ts0 = time.perf_counter()
        _one_step(s)
        torch.cuda.synchronize(device)
        warmup_step_ms.append(round((time.perf_counter() - ts0) * 1000.0, 1))
    dist.barrier()
    warmup_sec = time.perf_counter() - t_warm0
    dynamo_counters_after_warmup = {
        "frames_total": int(torch._dynamo.utils.counters["frames"].get("total", 0)),
        "frames_ok": int(torch._dynamo.utils.counters["frames"].get("ok", 0)),
        "graph_break": dict(torch._dynamo.utils.counters["graph_break"]),
        "unimplemented": dict(torch._dynamo.utils.counters["unimplemented"]),
        "stats_unique_graphs": int(torch._dynamo.utils.counters["stats"].get("unique_graphs", 0)),
    }

    # Steady-state measurement with continuous 25ms NVML + async CUDA events (NO in-step sync!)
    nvml = ContinuousNVMLSampler(interval_ms=25.0)
    ev_pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(measure_steps)]
    step_wall_ms = []
    torch.cuda.reset_peak_memory_stats(device)

    dist.barrier()
    if rank == 0:
        nvml.start()
    t_win0 = time.perf_counter()
    for i in range(measure_steps):
        t0 = time.perf_counter()
        ev_pairs[i][0].record()
        _one_step(warmup_steps + i)
        ev_pairs[i][1].record()
        step_wall_ms.append((time.perf_counter() - t0) * 1000.0)
    torch.cuda.synchronize(device)
    t_win1 = time.perf_counter()
    dist.barrier()
    nvml_stats = nvml.stop() if rank == 0 else {}

    cuda_step_ms = [s.elapsed_time(e) for s, e in ev_pairs]
    total_wall_ms = (t_win1 - t_win0) * 1000.0
    avg_wall_ms = total_wall_ms / measure_steps
    avg_cuda_ms = float(np.mean(cuda_step_ms))

    # Gather per-rank step time and VRAM across all 8 ranks
    peak_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    peak_res_gib = torch.cuda.max_memory_reserved(device) / (1024.0 ** 3)
    rank_vec = torch.tensor([avg_wall_ms, avg_cuda_ms, peak_alloc_gib, peak_res_gib], device=device, dtype=torch.float64)
    gathered = [torch.zeros_like(rank_vec) for _ in range(world_size)]
    dist.all_gather(gathered, rank_vec)
    gathered_np = np.array([g.cpu().numpy() for g in gathered])

    # Phase breakdown (separate 6-step window with explicit CUDA events per stage;
    # run 2 pre-steps so any new wrapper trace settles before timing).
    phase_names = ["data_h2d", "conditioner", "denoiser_fwd", "dinov2_fwd", "backward_ddp", "clip_optim", "ema"]
    phase_ms = {k: [] for k in phase_names}
    for p_iter in range(8):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        x, y, metadata = next(data_iter)
        x = x.to(device, non_blocking=True)
        metadata["raw_image"] = metadata["raw_image"].to(device, non_blocking=True)
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        with torch.no_grad():
            condition, uncondition = model.conditioner(y, metadata)
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()

        loss_dict, dt_den, dt_dino = _repa_step_ddp_timed(model.diffusion_trainer, ddp_denoiser, x, condition, uncondition, metadata, device)
        torch.cuda.synchronize(device)
        t3 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        loss_dict["loss"].backward()
        torch.cuda.synchronize(device)
        t4 = time.perf_counter()

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        optimizer.step()
        torch.cuda.synchronize(device)
        t5 = time.perf_counter()

        ema_tracker.ema_step()
        ema_tracker._stream.synchronize()
        torch.cuda.synchronize(device)
        t6 = time.perf_counter()

        if p_iter >= 2:
            phase_ms["data_h2d"].append((t1 - t0) * 1000.0)
            phase_ms["conditioner"].append((t2 - t1) * 1000.0)
            phase_ms["denoiser_fwd"].append(dt_den)
            phase_ms["dinov2_fwd"].append(dt_dino)
            phase_ms["backward_ddp"].append((t4 - t3) * 1000.0)
            phase_ms["clip_optim"].append((t5 - t4) * 1000.0)
            phase_ms["ema"].append((t6 - t5) * 1000.0)

    # Kineto torch.profiler on rank 0 across 3 steady-state steps
    kineto_summary = {}
    if run_kineto:
        dist.barrier()
        if rank == 0:
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                with_stack=False,
            ) as prof:
                for i in range(3):
                    _one_step(warmup_steps + measure_steps + i)
                torch.cuda.synchronize(device)
            duty = _merge_cuda_intervals_us(prof)
            key_avgs = prof.key_averages()
            top_cuda = sorted(key_avgs, key=lambda e: e.self_device_time_total, reverse=True)[:25]
            top_cpu = sorted(key_avgs, key=lambda e: e.self_cpu_time_total, reverse=True)[:15]
            kineto_summary = {
                "duty_cycle": duty,
                "top_cuda_ops": [
                    {
                        "name": e.key[:120],
                        "calls": int(e.count),
                        "self_cuda_ms": round(e.self_device_time_total / 1000.0, 3),
                        "cuda_total_ms": round(e.device_time_total / 1000.0, 3),
                    }
                    for e in top_cuda
                ],
                "top_cpu_ops": [
                    {
                        "name": e.key[:120],
                        "calls": int(e.count),
                        "self_cpu_ms": round(e.self_cpu_time_total / 1000.0, 3),
                    }
                    for e in top_cpu
                ],
            }
        else:
            for i in range(3):
                _one_step(warmup_steps + measure_steps + i)
            torch.cuda.synchronize(device)
        dist.barrier()

    # Analytical FLOPs & MFU:
    # PixDiT-XL forward = 311.19 GFLOPs/sample -> fwd+bwd ≈ 3 * 311.19 = 933.57 GFLOPs/sample
    # DINOv2-B/14 forward = ~17.6 GFLOPs/sample (no backward) -> total ≈ 951.2 GFLOPs/sample
    gflops_per_sample = 3.0 * 311.19 + 17.6
    achieved_tflops_per_gpu = (batch_size * gflops_per_sample / 1000.0) / (avg_wall_ms / 1000.0)
    # H200 / L20X BF16 dense tensor core peak = 989 TFLOPs; A100 = 312 TFLOPs
    gpu_name = torch.cuda.get_device_name(device)
    peak_tflops = 989.0 if ("H200" in gpu_name or "L20X" in gpu_name or "H100" in gpu_name) else 312.0
    mfu_pct = 100.0 * achieved_tflops_per_gpu / peak_tflops
    steps_per_epoch = 1281167 // (batch_size * world_size)
    proj_80ep_hours = (80 * steps_per_epoch * avg_wall_ms / 1000.0) / 3600.0

    res = {
        "mode": "official_default" if enable_profiling_flag else "official_noprof",
        "enable_profiling": enable_profiling_flag,
        "batch_size_per_gpu": batch_size,
        "global_batch_size": batch_size * world_size,
        "warmup_steps": warmup_steps,
        "warmup_compile_sec": round(warmup_sec, 2),
        "warmup_step_ms": warmup_step_ms,
        "dynamo_counters": dynamo_counters_after_warmup,
        "measure_steps": measure_steps,
        "step_wall_mean_ms": round(avg_wall_ms, 2),
        "step_wall_p50_ms": round(float(np.percentile(step_wall_ms, 50)), 2),
        "step_wall_p95_ms": round(float(np.percentile(step_wall_ms, 95)), 2),
        "step_cuda_event_mean_ms": round(avg_cuda_ms, 2),
        "cuda_over_wall_pct": round(100.0 * avg_cuda_ms / max(1e-6, avg_wall_ms), 2),
        "samples_per_sec_global": round((batch_size * world_size) / (avg_wall_ms / 1000.0), 2),
        "achieved_tflops_per_gpu": round(achieved_tflops_per_gpu, 1),
        "peak_bf16_tflops_assumed": peak_tflops,
        "mfu_pct": round(mfu_pct, 2),
        "projected_80ep_hours": round(proj_80ep_hours, 2),
        "rank_wall_ms": [round(float(x), 2) for x in gathered_np[:, 0]],
        "rank_skew_pct": round(float((gathered_np[:, 0].max() - gathered_np[:, 0].min()) / max(1e-6, gathered_np[:, 0].mean()) * 100.0), 2),
        "vram_alloc_max_gib": round(float(gathered_np[:, 2].max()), 2),
        "vram_reserved_max_gib": round(float(gathered_np[:, 3].max()), 2),
        "vram_total_gib": round(torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3), 2),
        "nvml_continuous_25ms": nvml_stats,
        "phase_breakdown_ms": {k: round(float(np.mean(v)), 2) for k, v in phase_ms.items()},
        "kineto_profile": kineto_summary,
    }

    del data_iter, loader, optimizer, ddp_denoiser, ddp_proj, model, denoiser, encoder, trainer_mod
    torch.cuda.empty_cache()
    return res


def _repa_step_ddp(repa: REPATrainer, ddp_denoiser, x, condition, uncondition, metadata):
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        x, y, metadata = repa.preproprocess(x, condition, uncondition, metadata)
        raw_images = metadata["raw_image"]
        batch_size = x.shape[0]
        base_t = torch.randn((batch_size,), device=x.device, dtype=torch.float32).sigmoid()
        t = (base_t / (base_t + (1 - base_t) * repa.timeshift)).to(x.dtype)
        noise = torch.randn_like(x)
        alpha = repa.scheduler.alpha(t)
        dalpha = repa.scheduler.dalpha(t)
        sigma = repa.scheduler.sigma(t)
        dsigma = repa.scheduler.dsigma(t)
        x_t = alpha * x + noise * sigma
        v_t = dalpha * x + dsigma * noise

        src_feature = []

        def forward_hook(_mod, _inp, output):
            feat = output[0] if isinstance(output, tuple) else output
            src_feature.append(feat)

        handle = ddp_denoiser.module.patch_blocks[repa.align_layer - 1].register_forward_hook(forward_hook)
        out = ddp_denoiser(x_t, t, y)
        handle.remove()
        src_proj = repa.proj(src_feature[0])

        with torch.no_grad():
            dst_feature = repa.encoder(raw_images)

        cos_sim = torch.nn.functional.cosine_similarity(src_proj, dst_feature, dim=-1)
        cos_loss = 1.0 - cos_sim
        fm_loss = (out - v_t) ** 2
        return dict(
            fm_loss=fm_loss.mean(),
            cos_loss=cos_loss.mean(),
            loss=fm_loss.mean() + repa.feat_loss_weight * cos_loss.mean(),
        )


def _repa_step_ddp_timed(repa: REPATrainer, ddp_denoiser, x, condition, uncondition, metadata, device):
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        x, y, metadata = repa.preproprocess(x, condition, uncondition, metadata)
        raw_images = metadata["raw_image"]
        batch_size = x.shape[0]
        base_t = torch.randn((batch_size,), device=x.device, dtype=torch.float32).sigmoid()
        t = (base_t / (base_t + (1 - base_t) * repa.timeshift)).to(x.dtype)
        noise = torch.randn_like(x)
        alpha = repa.scheduler.alpha(t)
        dalpha = repa.scheduler.dalpha(t)
        sigma = repa.scheduler.sigma(t)
        dsigma = repa.scheduler.dsigma(t)
        x_t = alpha * x + noise * sigma
        v_t = dalpha * x + dsigma * noise

        src_feature = []

        def forward_hook(_mod, _inp, output):
            feat = output[0] if isinstance(output, tuple) else output
            src_feature.append(feat)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        handle = ddp_denoiser.module.patch_blocks[repa.align_layer - 1].register_forward_hook(forward_hook)
        out = ddp_denoiser(x_t, t, y)
        handle.remove()
        src_proj = repa.proj(src_feature[0])
        torch.cuda.synchronize(device)
        dt_den = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        with torch.no_grad():
            dst_feature = repa.encoder(raw_images)
        torch.cuda.synchronize(device)
        dt_dino = (time.perf_counter() - t1) * 1000.0

        cos_sim = torch.nn.functional.cosine_similarity(src_proj, dst_feature, dim=-1)
        cos_loss = 1.0 - cos_sim
        fm_loss = (out - v_t) ** 2
        loss_dict = dict(
            fm_loss=fm_loss.mean(),
            cos_loss=cos_loss.mean(),
            loss=fm_loss.mean() + repa.feat_loss_weight * cos_loss.mean(),
        )
        return loss_dict, dt_den, dt_dino


def _profile_sampling(cfg: dict, pred_batch_sizes: list[int], rank: int, world_size: int, device: torch.device) -> list[dict]:
    """Profile exact FlowDPMSolverSampler (100 steps, CFG=3.25) across batch sizes."""
    results = []
    torch._dynamo.reset()
    torch.cuda.empty_cache()
    ema_model = _build_pixdit_xl(cfg).to(device).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_model.compile()

    sampler = FlowDPMSolverSampler(
        num_steps=100,
        guidance=3.25,
        timeshift=1.0,
        guidance_interval_min=0.1,
        guidance_interval_max=1.0,
        scheduler=LinearScheduler(),
        w_scheduler=LinearScheduler(),
        guidance_fn=simple_guidance_fn,
        step_fn=ode_step_fn,
    ).to(device)

    for bs in pred_batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            noise = torch.randn(bs, 3, 256, 256, device=device, dtype=torch.float32)
            cond = torch.zeros(bs, device=device, dtype=torch.long)
            uncond = torch.full((bs,), 1000, device=device, dtype=torch.long)
            # 1 warmup call (compiles static shape)
            with torch.inference_mode():
                _ = sampler(ema_model, noise, cond, uncond)
            torch.cuda.synchronize(device)
            dist.barrier()

            nvml = ContinuousNVMLSampler(interval_ms=25.0)
            if rank == 0:
                nvml.start()
            t0 = time.perf_counter()
            with torch.inference_mode():
                _ = sampler(ema_model, noise, cond, uncond)
            torch.cuda.synchronize(device)
            dt_s = time.perf_counter() - t0
            dist.barrier()
            nvml_stats = nvml.stop() if rank == 0 else {}

            imgs_per_sec_global = (bs * world_size) / dt_s
            proj_50k_min = (50000.0 / imgs_per_sec_global) / 60.0
            results.append(
                {
                    "pred_batch_size_per_gpu": bs,
                    "batch_100steps_sec": round(dt_s, 3),
                    "global_imgs_per_sec": round(imgs_per_sec_global, 2),
                    "projected_50k_minutes": round(proj_50k_min, 2),
                    "vram_alloc_max_gib": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 2),
                    "vram_reserved_max_gib": round(torch.cuda.max_memory_reserved(device) / (1024.0 ** 3), 2),
                    "nvml_continuous_25ms": nvml_stats,
                }
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            results.append({"pred_batch_size_per_gpu": bs, "error": "OOM"})
    del ema_model, sampler
    torch.cuda.empty_cache()
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(REPO_ROOT / "c2i" / "configs" / "pix256_xl.yaml"))
    p.add_argument("--data-dir", default="/mnt/fast-backup/panzihao/data/imagenet/irepa_memmap")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--warmup-steps", type=int, default=8)
    p.add_argument("--measure-steps", type=int, default=20)
    p.add_argument("--pred-batch-sizes", default="32,64,128")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    # Match c2i/src/utils.py global setting
    torch.set_float32_matmul_precision("medium")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    prop = torch.cuda.get_device_properties(device)
    dossier = {
        "hardware": {
            "world_size": world_size,
            "gpu_name": prop.name,
            "sm_count": prop.multi_processor_count,
            "compute_capability": f"{prop.major}.{prop.minor}",
            "vram_gib": round(prop.total_memory / (1024.0 ** 3), 2),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        },
        "config": os.path.basename(args.config),
    }

    if rank == 0:
        print("=== [1/4] Dynamo Graph-Break Audit ===", flush=True)
        dossier["dynamo_explain"] = _explain_compile(device, cfg)
        print(json.dumps(dossier["dynamo_explain"], indent=2), flush=True)
    dist.barrier()

    if rank == 0:
        print("=== [1b/4] PixDiT-XL Internal Component Breakdown (Patch-DiT vs Pixel-PiT) ===", flush=True)
        dossier["pixdit_internal_ms"] = _benchmark_pixdit_components(cfg, args.batch_size, device)
        print(json.dumps(dossier["pixdit_internal_ms"], indent=2), flush=True)
    dist.barrier()

    if rank == 0:
        print("=== [2/4] DataLoader & H2D Benchmark ===", flush=True)
    dl_stats = _benchmark_dataloader(args.data_dir, args.batch_size, args.num_workers, 8, device)
    if rank == 0:
        dossier["dataloader"] = dl_stats
        print(json.dumps(dl_stats, indent=2), flush=True)
    dist.barrier()

    if rank == 0:
        print("=== [3/4] 8-GPU Training Profile (official_default & official_noprof) ===", flush=True)
    dossier["train_official_default"] = _profile_training_mode(
        cfg=cfg,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        enable_profiling_flag=True,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        run_kineto=False,
        rank=rank,
        world_size=world_size,
        device=device,
    )
    if rank == 0:
        print("train_official_default:", json.dumps(dossier["train_official_default"], indent=2), flush=True)

    dossier["train_official_noprof"] = _profile_training_mode(
        cfg=cfg,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        enable_profiling_flag=False,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        run_kineto=True,
        rank=rank,
        world_size=world_size,
        device=device,
    )
    if rank == 0:
        print("train_official_noprof (summary):", json.dumps(
            {k: v for k, v in dossier["train_official_noprof"].items() if k != "kineto_profile"}, indent=2
        ), flush=True)
        print("kineto_duty_cycle:", json.dumps(
            dossier["train_official_noprof"]["kineto_profile"].get("duty_cycle", {}), indent=2
        ), flush=True)

    if rank == 0:
        print("=== [4/4] 8-GPU FlowDPMSolverSampler (100-step CFG=3.25) Profile ===", flush=True)
    pred_bss = [int(x.strip()) for x in args.pred_batch_sizes.split(",") if x.strip()]
    dossier["sampling_profile"] = _profile_sampling(cfg, pred_bss, rank, world_size, device)
    if rank == 0:
        print(json.dumps(dossier["sampling_profile"], indent=2), flush=True)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(dossier, indent=2) + "\n", encoding="utf-8")
        print(f"=== PROFILE_DOSSIER_SAVED: {out_path} ===", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
