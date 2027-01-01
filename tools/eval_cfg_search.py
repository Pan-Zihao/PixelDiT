#!/usr/bin/env python3
"""Persistent multi-GPU 50K ADM FID & IS evaluator for PixelDiT C2I optimal CFG search.

Loads the completed EMA denoiser from a PixelDiT Lightning checkpoint ONCE, compiles
`ema_denoiser` ONCE, keeps `torch-fidelity`'s `inception-v3-compat` loaded in GPU memory,
and evaluates every CFG scale requested by `tools/cfg_search.py --persistent` (or a single
`--cfg <scale>` standalone evaluation) using PixelDiT's exact single-seed official
`ClassLabelRandomNDataset` + `FlowDPMSolverSampler` + `fp2uint8` pipeline and exact ADM
reference statistics (`adm_in256_stats.npz`).

Metrics contract:
  - FID: exact float64 Fréchet distance vs ADM reference stats (`adm_in256_stats.npz`),
    verified within `< 0.001` of official ADM TensorFlow `evaluator.py`.
  - Inception Score: 10-split deterministically shuffled `torch-fidelity` IS (`rng_seed=2020`,
    matching `PixelU/engine.py`), avoiding contiguous class-ordered split bias on
    `ClassLabelRandomNDataset`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional

import lightning.pytorch as pl
import numpy as np
import torch
import torch.distributed as dist
import yaml
from lightning.fabric.utilities.seed import pl_worker_init_function
from torch.utils.data import DataLoader, DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "c2i")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.data import eval_collate_fn  # noqa: E402
from src.diffusion import _get_prediction_type  # noqa: E402
from src.lightning import LabelConditioner, fp2uint8  # noqa: E402
from tools.cfg_search import UNITS, distributed_search  # noqa: E402

DEFAULT_INCEPTION_WEIGHTS = (
    "/mnt/fast-backup/panzihao/pretrained_models/weights-inception-2015-12-05-6726825d.pth"
)
DEFAULT_ADM_IN256_STATS = (
    "/mnt/fast-backup/panzihao/pretrained_models/adm_eval/adm_in256_stats.npz"
)
_DOTTED_SYMBOL_RE = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$")


def _import_symbol(dotted: str) -> Any:
    module_name, attr = dotted.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), attr)


def _instantiate(spec: Any) -> Any:
    if isinstance(spec, str):
        if _DOTTED_SYMBOL_RE.fullmatch(spec):
            try:
                obj = _import_symbol(spec)
                return obj() if isinstance(obj, type) else obj
            except (ImportError, AttributeError):
                return spec
        return spec
    if isinstance(spec, dict) and "class_path" in spec:
        cls = _import_symbol(spec["class_path"])
        init_args = {k: _instantiate(v) for k, v in (spec.get("init_args") or {}).items()}
        return cls(**init_args)
    if isinstance(spec, list):
        return [_instantiate(v) for v in spec]
    return spec


def _file_head_tail_digest(path: str | Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Fast content digest (file size + head/tail SHA-256) for multi-GB checkpoints."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha256()
    h.update(f"size:{size}:".encode("ascii"))
    with p.open("rb") as f:
        if size <= 2 * chunk_bytes:
            h.update(f.read())
        else:
            h.update(f.read(chunk_bytes))
            f.seek(size - chunk_bytes)
            h.update(f.read(chunk_bytes))
    return h.hexdigest()


def compute_eval_fingerprint(
    *,
    config_path: str,
    ckpt_path: str,
    seed: int,
    ref_stats_path: str,
    weights_path: str,
    eval_original_model: bool = False,
    num_images: Optional[int] = None,
    interval_min: Optional[float] = None,
    interval_max: Optional[float] = None,
    prediction_type: str = "v",
    eval_sigma_min: float = 1e-6,
) -> str:
    """Deterministic fingerprint binding CFG-search cache logs to exact weights/config/metric inputs."""
    payload = {
        "ckpt": _file_head_tail_digest(ckpt_path),
        "config": _file_head_tail_digest(config_path),
        "ref_stats": _file_head_tail_digest(ref_stats_path),
        "weights": _file_head_tail_digest(weights_path),
        "seed": int(seed),
        "prediction_type": prediction_type,
        "eval_original_model": bool(eval_original_model),
        "num_images": num_images,
        "interval_min": interval_min,
        "interval_max": interval_max,
        "metric_protocol": "adm_fid_f64_isc_shuffled_10split_v1",
    }
    if prediction_type == "x":
        payload["eval_sigma_min"] = float(eval_sigma_min)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def _resolve_weights_path(explicit: Optional[str]) -> str:
    pretrained_root = os.environ.get("PIXELDIT_PRETRAINED", "/mnt/fast-backup/panzihao/pretrained_models")
    candidates = [
        explicit,
        os.environ.get("PIXELDIT_INCEPTION_WEIGHTS"),
        os.path.join(pretrained_root, "weights-inception-2015-12-05-6726825d.pth"),
        DEFAULT_INCEPTION_WEIGHTS,
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    raise FileNotFoundError(
        f"Missing offline InceptionV3 weights (tried: {[c for c in candidates if c]}). "
        "Run `bash cluster/ctl.sh sync-eval-assets-oss` or pass --inception-weights."
    )


def _resolve_stats_path(explicit: Optional[str], image_size: int) -> str:
    pretrained_root = os.environ.get("PIXELDIT_PRETRAINED", "/mnt/fast-backup/panzihao/pretrained_models")
    if explicit:
        if not os.path.isfile(explicit):
            raise FileNotFoundError(f"Missing reference FID stats file: {explicit}")
        return explicit
    env_path = os.environ.get("PIXELDIT_ADM_STATS")
    if env_path and os.path.isfile(env_path):
        return env_path
    if image_size == 256:
        candidates = [
            os.path.join(pretrained_root, "adm_eval", "adm_in256_stats.npz"),
            DEFAULT_ADM_IN256_STATS,
        ]
    elif image_size == 512:
        candidates = [
            os.path.join(pretrained_root, "adm_eval", "adm_in512_stats.npz"),
            os.path.join(pretrained_root, "adm_eval", "in512_stats.npz"),
        ]
    else:
        raise ValueError(f"Unsupported image_size={image_size}; pass --ref-stats explicitly")
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(
        f"Missing ADM reference stats for {image_size}x{image_size} (tried: {candidates}). "
        "Pass --ref-stats explicitly or sync eval assets."
    )


def _resolve_seed(cli_seed: Optional[int], cfg: dict) -> int:
    raw = cli_seed if cli_seed is not None else cfg.get("seed_everything")
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(
            f"Deterministic single-seed evaluation requires an integer --seed or integer seed_everything "
            f"in config (got {raw!r}); pass --seed 5000 or align config."
        )
    return int(raw)


def _extract_model_state_dict(
    ckpt_path: str, *, prediction_type: str, use_ema: bool = True
) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_pred_type = ckpt.get("prediction_type")
    if ckpt_pred_type is not None and str(ckpt_pred_type) != prediction_type:
        raise ValueError(
            f"prediction_type mismatch: checkpoint {ckpt_path}={ckpt_pred_type!r}, denoiser={prediction_type!r}"
        )
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    prefix = "ema_denoiser." if use_ema else "denoiser."
    extracted: Dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        if key.startswith(prefix):
            clean_key = key[len(prefix):]
            if clean_key.startswith("_orig_mod."):
                clean_key = clean_key[len("_orig_mod."):]
            extracted[clean_key] = tensor
    if not extracted:
        raise RuntimeError(f"No '{prefix}*' weights found in checkpoint {ckpt_path}")
    return extracted


def _create_inception_extractor(weights_path: str, device: torch.device):
    from torch_fidelity.utils import create_feature_extractor  # type: ignore

    use_cuda = device.type == "cuda"

    def build():
        return create_feature_extractor(
            "inception-v3-compat",
            ["2048", "logits_unbiased"],
            cuda=use_cuda,
            verbose=False,
            feature_extractor_weights_path=weights_path,
        )

    fork_devices = [device.index] if use_cuda else []
    with torch.random.fork_rng(devices=fork_devices):
        if not dist.is_initialized():
            return build()
        sync_device = device if dist.get_backend() == "nccl" else torch.device("cpu")
        failed = torch.zeros((), dtype=torch.int32, device=sync_device)
        extractor = None
        for leader in (True, False):
            error = None
            if (dist.get_rank() == 0) == leader:
                try:
                    extractor = build()
                except BaseException as exc:
                    error = exc
                    failed.fill_(1)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            if error is not None:
                raise error
            if failed.item():
                raise RuntimeError("Inception feature extractor setup failed on another rank")
        return extractor


def _gather_tensor_to_rank0(local_tensor: torch.Tensor, max_n: int, device: torch.device, pad_value: int = 0):
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return local_tensor
    world_size = dist.get_world_size()
    sync_device = device if dist.get_backend() == "nccl" else torch.device("cpu")
    local_n = local_tensor.shape[0]
    padded = torch.full(
        (max_n, *local_tensor.shape[1:]),
        pad_value,
        dtype=local_tensor.dtype,
        device=sync_device,
    )
    if local_n > 0:
        padded[:local_n].copy_(local_tensor.to(sync_device, non_blocking=True))
    gather_list = [torch.empty_like(padded) for _ in range(world_size)] if dist.get_rank() == 0 else None
    dist.gather(padded, gather_list=gather_list, dst=0)
    del padded
    if dist.get_rank() == 0:
        out = torch.cat([t.cpu() for t in gather_list], dim=0)
        del gather_list
        return out
    return None


def compute_adm_fid_and_is(
    feats_2048: torch.Tensor,
    logits_unbiased: torch.Tensor,
    ref_mu: np.ndarray,
    ref_sigma: np.ndarray,
    *,
    isc_splits: int = 10,
) -> tuple[float, float]:
    """Compute ADM FID (float64 parity < 0.001 vs ADM TF evaluator.py) and 10-split shuffled IS."""
    from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric  # type: ignore
    from torch_fidelity.metric_isc import isc_features_to_metric  # type: ignore

    stats1 = fid_features_to_statistics(feats_2048)
    stats1_f64 = {
        "mu": np.asarray(stats1["mu"], dtype=np.float64),
        "sigma": np.asarray(stats1["sigma"], dtype=np.float64),
    }
    stats2_f64 = {
        "mu": np.asarray(ref_mu, dtype=np.float64),
        "sigma": np.asarray(ref_sigma, dtype=np.float64),
    }
    fid = float(fid_statistics_to_metric(stats1_f64, stats2_f64, verbose=False)["frechet_inception_distance"])
    effective_splits = min(int(isc_splits), max(1, int(logits_unbiased.shape[0])))
    isc = float(
        isc_features_to_metric(
            logits_unbiased, splits=effective_splits, shuffle=True, rng_seed=2020
        )["inception_score_mean"]
    )
    return fid, isc


@torch.no_grad()
def evaluate_single_cfg(
    *,
    denoiser: torch.nn.Module,
    conditioner: LabelConditioner,
    sampler: Any,
    pred_dataset: Any,
    pred_batch_size: int,
    pred_num_workers: int,
    seed: int,
    cfg_scale: float,
    device: torch.device,
    feat_extractor: Any,
    ref_mu: np.ndarray,
    ref_sigma: np.ndarray,
    inception_bsz: int = 64,
    isc_splits: int = 10,
):
    """Evaluate one CFG scale across all ranks; return a rank-0 metric thunk (None on non-zero ranks)."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size > 1 and pred_num_workers < 1:
        raise ValueError(
            "Distributed eval_cfg_search requires pred_num_workers >= 1 so each rank gets an "
            "independent worker RNG stream matching official `c2i/main.py predict`."
        )
    num_images = len(pred_dataset)
    sampler.guidance = float(cfg_scale)

    t0 = time.perf_counter()
    fork_devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        # Match official `c2i/main.py predict --per_run_seed=false --seed_everything=<seed>` bit-for-bit.
        pl.seed_everything(int(seed), workers=True)
        dist_sampler = DistributedSampler(
            pred_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )
        sampler_indices = list(dist_sampler)
        worker_init_fn = partial(pl_worker_init_function, rank=rank) if pred_num_workers > 0 else None
        loader = DataLoader(
            pred_dataset,
            batch_size=pred_batch_size,
            num_workers=pred_num_workers,
            prefetch_factor=4 if pred_num_workers > 0 else None,
            pin_memory=(device.type == "cuda"),
            sampler=dist_sampler,
            collate_fn=eval_collate_fn,
            worker_init_fn=worker_init_fn,
        )

        local_ids = []
        local_f2048 = []
        local_logits = []
        offset = 0
        total_batches = len(loader)
        for batch_idx, (xT, y, _metadata) in enumerate(loader):
            bsz = int(xT.shape[0])
            batch_ids = sampler_indices[offset : offset + bsz]
            offset += bsz

            xT = xT.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True) if isinstance(y, torch.Tensor) else y
            condition, uncondition = conditioner(y)
            samples = sampler(denoiser, xT, condition, uncondition)
            imgs_u8 = fp2uint8(samples)

            # Match stock torch-fidelity InceptionV3 TF32/cuDNN numerics using PyTorch 2.9's
            # float32_matmul_precision API so Inductor's precision query never breaks.
            prev_matmul_precision = torch.get_float32_matmul_precision()
            cudnn_tf32 = torch.backends.cudnn.allow_tf32
            cudnn_bench = torch.backends.cudnn.benchmark
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
            try:
                for start in range(0, bsz, inception_bsz):
                    chunk = imgs_u8[start : start + inception_bsz]
                    feats_dict = feat_extractor.convert_features_tuple_to_dict(feat_extractor(chunk))
                    local_f2048.append(feats_dict["2048"].cpu())
                    local_logits.append(feats_dict["logits_unbiased"].cpu())
            finally:
                torch.set_float32_matmul_precision(prev_matmul_precision)
                torch.backends.cudnn.allow_tf32 = cudnn_tf32
                torch.backends.cudnn.benchmark = cudnn_bench

            local_ids.append(torch.tensor(batch_ids, dtype=torch.long))
            if rank == 0 and ((batch_idx + 1) % 10 == 0 or (batch_idx + 1) == total_batches):
                elapsed = time.perf_counter() - t0
                print(
                    f"[cfg_search] cfg={cfg_scale:.2f} batch {batch_idx + 1}/{total_batches} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

    if local_ids:
        cat_ids = torch.cat(local_ids, dim=0)
        cat_f2048 = torch.cat(local_f2048, dim=0)
        cat_logits = torch.cat(local_logits, dim=0)
    else:
        cat_ids = torch.empty((0,), dtype=torch.long)
        cat_f2048 = torch.empty((0, 2048), dtype=torch.float32)
        cat_logits = torch.empty((0, 1008), dtype=torch.float32)

    if dist.is_initialized() and world_size > 1:
        sync_device = device if dist.get_backend() == "nccl" else torch.device("cpu")
        max_n_t = torch.tensor([cat_ids.numel()], dtype=torch.long, device=sync_device)
        dist.all_reduce(max_n_t, op=dist.ReduceOp.MAX)
        max_n = int(max_n_t.item())
    else:
        max_n = int(cat_ids.numel())

    all_ids = _gather_tensor_to_rank0(cat_ids, max_n, device, pad_value=-1)
    all_f2048 = _gather_tensor_to_rank0(cat_f2048, max_n, device, pad_value=0)
    all_logits = _gather_tensor_to_rank0(cat_logits, max_n, device, pad_value=0)

    if rank != 0:
        return None

    def _compute_metrics() -> tuple[float, float]:
        valid_mask = all_ids >= 0
        valid_ids = all_ids[valid_mask]
        valid_f2048 = all_f2048[valid_mask]
        valid_logits = all_logits[valid_mask]

        # Deduplicate in case DistributedSampler padded non-divisible dataset sizes.
        seen: dict[int, int] = {}
        for pos, sample_id in enumerate(valid_ids.tolist()):
            if sample_id not in seen:
                seen[sample_id] = pos
        if len(seen) != num_images:
            raise AssertionError(f"Expected {num_images} unique samples, got {len(seen)}")
        keep_idx = torch.tensor([seen[i] for i in range(num_images)], dtype=torch.long)
        f2048 = valid_f2048[keep_idx]
        logits = valid_logits[keep_idx]

        fid, isc = compute_adm_fid_and_is(f2048, logits, ref_mu, ref_sigma, isc_splits=isc_splits)
        elapsed = time.perf_counter() - t0
        print(f"[cfg_search] cfg={cfg_scale:.2f} done in {elapsed:.1f}s (N={num_images}, IS=10-split shuffled)", flush=True)
        print(f"FID: {fid:.4f}, Inception Score: {isc:.4f}", flush=True)
        return fid, isc

    return _compute_metrics


def _init_distributed() -> tuple[torch.device, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
    return device, rank, world_size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent multi-GPU ADM FID/IS evaluator for PixelDiT C2I.")
    parser.add_argument("--config", required=True, help="Path to PixelDiT C2I YAML config")
    parser.add_argument("--ckpt", required=True, help="Path to trained Lightning checkpoint (e.g. last.ckpt)")
    parser.add_argument("--cfg", type=float, default=None, help="Single CFG scale (omitted in persistent search mode)")
    parser.add_argument("--seed", type=int, default=None, help="Fixed inference seed (default: config seed_everything)")
    parser.add_argument("--num-images", type=int, default=None, help="Override pred_dataset max_num_instances")
    parser.add_argument("--batch-size", type=int, default=None, help="Override pred_batch_size per GPU")
    parser.add_argument("--num-workers", type=int, default=None, help="Override pred_num_workers per GPU")
    parser.add_argument("--interval-min", type=float, default=None, help="Override guidance_interval_min")
    parser.add_argument("--interval-max", type=float, default=None, help="Override guidance_interval_max")
    parser.add_argument("--ref-stats", type=str, default=None, help="Path to ADM reference stats .npz (mu, sigma)")
    parser.add_argument("--inception-weights", type=str, default=None, help="Path to InceptionV3 .pth weights")
    parser.add_argument("--eval-original-model", action="store_true", help="Evaluate denoiser instead of ema_denoiser")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile on denoiser (for tiny tests)")
    parser.add_argument("--print-fingerprint", action="store_true", help="Print eval input fingerprint and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = _resolve_seed(args.seed, cfg)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    pred_ds_cfg = dict(data_cfg["pred_dataset"])
    pred_init_args = dict(pred_ds_cfg.get("init_args") or {})
    if args.num_images is not None:
        pred_init_args["max_num_instances"] = int(args.num_images)
    pred_ds_cfg["init_args"] = pred_init_args
    latent_shape = pred_init_args.get("latent_shape", [3, 256, 256])
    image_size = int(latent_shape[-1])

    weights_path = _resolve_weights_path(args.inception_weights)
    stats_path = _resolve_stats_path(args.ref_stats, image_size)

    if args.print_fingerprint:
        denoiser_args = model_cfg["denoiser"].get("init_args") or {}
        sampler_args = model_cfg["diffusion_sampler"].get("init_args") or {}
        print(
            compute_eval_fingerprint(
                config_path=args.config,
                ckpt_path=args.ckpt,
                seed=seed,
                ref_stats_path=stats_path,
                weights_path=weights_path,
                eval_original_model=args.eval_original_model,
                num_images=args.num_images,
                interval_min=args.interval_min,
                interval_max=args.interval_max,
                prediction_type=denoiser_args.get("prediction_type", "v"),
                eval_sigma_min=sampler_args.get("eval_sigma_min", 1e-6),
            )
        )
        return

    search_json = os.environ.get("PIXELDIT_CFG_SEARCH_JSON")
    if search_json is None and args.cfg is None:
        raise ValueError("Provide either --cfg <scale> or PIXELDIT_CFG_SEARCH_JSON (via tools/cfg_search.py --persistent)")

    pred_dataset = _instantiate(pred_ds_cfg)
    if args.num_images is not None and len(pred_dataset) != int(args.num_images):
        raise ValueError(
            f"Requested --num-images={args.num_images} is incompatible with pred_dataset length "
            f"{len(pred_dataset)} (must be a multiple of num_classes={getattr(pred_dataset, 'num_conditons', 'unknown')})"
        )

    device, rank, world_size = _init_distributed()
    try:
        pred_num_workers = int(args.num_workers if args.num_workers is not None else data_cfg.get("pred_num_workers", 1))
        if world_size > 1 and pred_num_workers < 1:
            raise ValueError(
                "Distributed eval_cfg_search requires pred_num_workers >= 1 so each rank gets an "
                "independent worker RNG stream matching official `c2i/main.py predict`."
            )

        torch.set_float32_matmul_precision("medium")
        denoiser = _instantiate(model_cfg["denoiser"])
        state = _extract_model_state_dict(
            args.ckpt, prediction_type=_get_prediction_type(denoiser), use_ema=not args.eval_original_model
        )
        denoiser.load_state_dict(state, strict=True)
        denoiser.requires_grad_(False).eval().to(device=device, dtype=torch.float32)
        if not args.no_compile and device.type == "cuda":
            denoiser.compile()

        conditioner = LabelConditioner(int(model_cfg["num_classes"])).eval()
        sampler = _instantiate(model_cfg["diffusion_sampler"])
        if args.interval_min is not None:
            sampler.guidance_interval_min = float(args.interval_min)
        if args.interval_max is not None:
            sampler.guidance_interval_max = float(args.interval_max)

        pred_batch_size = int(args.batch_size if args.batch_size is not None else data_cfg.get("pred_batch_size", 128))

        feat_extractor = _create_inception_extractor(weights_path, device)
        if rank == 0:
            with np.load(stats_path) as ref:
                ref_mu = np.asarray(ref["mu"], dtype=np.float64)
                ref_sigma = np.asarray(ref["sigma"], dtype=np.float64)
        else:
            ref_mu = np.empty((0,), dtype=np.float64)
            ref_sigma = np.empty((0, 0), dtype=np.float64)

        if search_json is not None:
            search_cfg = json.loads(search_json)

            def _candidate(i: int):
                return evaluate_single_cfg(
                    denoiser=denoiser,
                    conditioner=conditioner,
                    sampler=sampler,
                    pred_dataset=pred_dataset,
                    pred_batch_size=pred_batch_size,
                    pred_num_workers=pred_num_workers,
                    seed=seed,
                    cfg_scale=float(f"{i / UNITS:.2f}"),
                    device=device,
                    feat_extractor=feat_extractor,
                    ref_mu=ref_mu,
                    ref_sigma=ref_sigma,
                )

            distributed_search(search_cfg, _candidate, device)
        else:
            metrics = evaluate_single_cfg(
                denoiser=denoiser,
                conditioner=conditioner,
                sampler=sampler,
                pred_dataset=pred_dataset,
                pred_batch_size=pred_batch_size,
                pred_num_workers=pred_num_workers,
                seed=seed,
                cfg_scale=float(args.cfg),
                device=device,
                feat_extractor=feat_extractor,
                ref_mu=ref_mu,
                ref_sigma=ref_sigma,
            )
            if metrics is not None:
                metrics()
            if dist.is_initialized():
                dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
