# Modified from https://github.com/MCG-NJU/PixNerd

import hashlib
import json
import logging
import os
import signal
import time
import warnings
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import lightning.pytorch as pl
import lightning.pytorch.loggers.wandb as wandb
import numpy as np
import psutil
import torch
import torch.distributed as dist
import torch.nn as nn
from lightning.fabric.plugins.io.torch_io import TorchCheckpointIO
from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.callbacks.model_checkpoint import ModelCheckpoint
from lightning.pytorch.utilities.types import STEP_OUTPUT
from lightning_utilities.core.rank_zero import rank_zero_info

setattr(wandb, "_WANDB_AVAILABLE", True)
torch.set_float32_matmul_precision("medium")
os.environ["NCCL_DEBUG"] = "WARN"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)

logger = logging.getLogger("wandb")
logger.setLevel(logging.WARNING)


class SimpleEMA(Callback):
    def __init__(self, decay: float = 0.9999, every_n_steps: int = 1):
        super().__init__()
        self.decay = decay
        self.every_n_steps = every_n_steps
        self._stream: Optional[torch.cuda.Stream] = None
        self._done_event: Optional[torch.cuda.Event] = None
        self.previous_step = 0
        self.net_params = []
        self.ema_params = []

    def setup_models(self, net: torch.nn.Module, ema_net: torch.nn.Module):
        # Update EMA only for trainable parameters.
        pairs = [
            (param, ema_param)
            for param, ema_param in zip(net.parameters(), ema_net.parameters())
            if param.requires_grad
        ]
        self.net_params = [param for param, _ in pairs]
        self.ema_params = [ema_param for _, ema_param in pairs]

        assert self.ema_params and self.ema_params[0].dtype == torch.float32
        dev = self.net_params[0].device
        self._stream = torch.cuda.Stream(device=dev) if dev.type == "cuda" else None
        self._done_event = torch.cuda.Event() if self._stream is not None else None

    @torch.no_grad()
    def _update(self) -> None:
        torch._foreach_mul_(self.ema_params, self.decay)
        torch._foreach_add_(self.ema_params, self.net_params, alpha=1.0 - self.decay)

    def ema_step(self) -> None:
        if self._stream is None:
            self._update()
            return
        self._stream.wait_stream(torch.cuda.current_stream(self._stream.device))
        with torch.cuda.stream(self._stream):
            self._update()
            self._done_event.record(self._stream)

    def wait_on_current_stream(self) -> None:
        """Fence parameter writes without stalling the host or the next backward."""
        if self._done_event is not None:
            torch.cuda.current_stream(self._stream.device).wait_event(self._done_event)

    def synchronize(self) -> None:
        if self._stream is not None:
            self._stream.synchronize()

    def on_exception(self, trainer: Trainer, pl_module: LightningModule, exception: BaseException) -> None:
        # Lightning 2.5 dispatches exceptions directly to callbacks.
        self.synchronize()

    def on_train_batch_end(
        self,
        trainer: "pl.Trainer",
        pl_module: "pl.LightningModule",
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if trainer.global_step == self.previous_step:
            return
        self.previous_step = trainer.global_step
        if trainer.global_step % self.every_n_steps == 0:
            self.ema_step()

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "previous_step": self.previous_step,
            "every_n_steps": self.every_n_steps,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.decay = state_dict["decay"]
        self.previous_step = state_dict.get("previous_step", 0)
        self.every_n_steps = state_dict["every_n_steps"]


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    """Crash-atomic torch.save via temp file + flush + fsync + os.replace (no BytesIO RAM spike)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
        try:
            dir_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(payload: Dict[str, Any], path: str | Path) -> None:
    """Crash-atomic JSON write via temp file + flush + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
        try:
            dir_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


_REQUIRED_FULL_CKPT_KEYS = frozenset(
    {
        "global_step",
        "state_dict",
        "loops",
        "optimizer_states",
        "lr_schedulers",
        "pytorch-lightning_version",
    }
)


def inspect_full_training_checkpoint(ckpt_path: str | Path) -> Optional[int]:
    """Return global_step if ckpt_path is a valid full Lightning training checkpoint, else None."""
    path = Path(ckpt_path)
    if not path.is_file():
        return None
    try:
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except RuntimeError:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            return None
        if _REQUIRED_FULL_CKPT_KEYS.difference(ckpt.keys()):
            return None
        step = ckpt["global_step"]
        if type(step) is not int or step < 0:
            return None
        opt_states = ckpt["optimizer_states"]
        if not isinstance(opt_states, list) or len(opt_states) == 0:
            return None
        return step
    except Exception:
        return None


def reconcile_completed_checkpoint(exp_dir: str | Path, target_max_steps: int) -> Optional[Path]:
    """Return verified completed checkpoint path, reconciling train_complete.json if crashed in between.

    Closes the crash window where atomic `last.ckpt` reached `max_steps` right before
    `train_complete.json` was published (including when Lightning 2.5 skips `on_train_end`
    on a zero-step resume at `max_steps`).
    """
    root = Path(exp_dir)
    if not root.is_dir():
        return None
    marker_path = root / CheckpointHook.COMPLETION_MARKER_NAME
    if marker_path.is_file():
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except Exception:
            marker = None
        if isinstance(marker, dict) and marker.get("completed") is True:
            ckpt_name = str(marker.get("checkpoint", "last.ckpt"))
            # Prevent path traversal in marker metadata.
            if Path(ckpt_name).name == ckpt_name:
                ckpt_path = root / ckpt_name
                step = inspect_full_training_checkpoint(ckpt_path)
                marker_max = int(marker.get("max_steps", 0) or 0)
                need = int(target_max_steps) if int(target_max_steps) > 0 else marker_max
                if step is not None and (need <= 0 or step >= need):
                    return ckpt_path

    # Reconcile a valid completed last.ckpt even when train_complete.json was not written yet.
    if int(target_max_steps) > 0:
        last_ckpt = root / "last.ckpt"
        step = inspect_full_training_checkpoint(last_ckpt)
        if step is not None and step >= int(target_max_steps):
            marker = {
                "completed": True,
                "global_step": int(step),
                "max_steps": int(target_max_steps),
                "checkpoint": last_ckpt.name,
                "completed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "reconciled": True,
            }
            atomic_write_json(marker, marker_path)
            return last_ckpt
    return None


class AtomicCheckpointIO(TorchCheckpointIO):
    """TorchCheckpointIO that publishes checkpoints atomically without in-memory BytesIO duplication."""

    def save_checkpoint(self, checkpoint: Dict[str, Any], path: Any, storage_options: Optional[Any] = None) -> None:
        if storage_options is not None:
            raise TypeError(
                f"`Trainer.save_checkpoint(..., storage_options=...)` is not supported for `{self.__class__.__name__}`."
            )
        atomic_torch_save(checkpoint, path)


class CheckpointHook(ModelCheckpoint):
    """Crash-atomic resume checkpointing with graceful SIGTERM preemption flush and completion marker."""

    COMPLETION_MARKER_NAME = "train_complete.json"
    PREEMPT_SENTINEL_NAME = ".preempted"
    PREEMPT_REQUEST_NAME = ".preempt_request"

    def __init__(
        self,
        *args: Any,
        preempt_check_interval: int = 10,
        write_completion_marker: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.preempt_check_interval = int(preempt_check_interval)
        self.write_completion_marker = bool(write_completion_marker)
        self.preempted: bool = False
        self._stop_requested: bool = False
        self._prev_sigterm: Any = None
        self._sigterm_installed: bool = False

    def _on_sigterm(self, signum: int, frame: Any) -> None:
        # Never call CUDA, NCCL, or disk I/O inside a signal handler.
        self._stop_requested = True

    def _install_sigterm_handler(self) -> None:
        if not self._sigterm_installed:
            self._prev_sigterm = signal.signal(signal.SIGTERM, self._on_sigterm)
            self._sigterm_installed = True

    def _restore_sigterm_handler(self) -> None:
        if self._sigterm_installed:
            signal.signal(signal.SIGTERM, self._prev_sigterm)
            self._prev_sigterm = None
            self._sigterm_installed = False

    def _preempt_requested_global(self, pl_module: LightningModule) -> bool:
        local_req = bool(self._stop_requested)
        if (
            not local_req
            and self.dirpath
            and (not dist.is_initialized() or dist.get_rank() == 0)
        ):
            local_req = (Path(self.dirpath) / self.PREEMPT_REQUEST_NAME).exists()
        if not dist.is_initialized():
            return local_req
        device = pl_module.device if dist.get_backend() == "nccl" else torch.device("cpu")
        flag = torch.tensor(int(local_req), device=device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        self.dirpath = trainer.default_root_dir
        self.exception_ckpt_path = os.path.join(self.dirpath, "on_exception.pt")
        pl_module.strict_loading = False
        if type(getattr(trainer.strategy, "checkpoint_io", None)) is TorchCheckpointIO:
            trainer.strategy.checkpoint_io = AtomicCheckpointIO()
        if stage == "fit" and trainer.is_global_zero and self.dirpath:
            root = Path(self.dirpath)
            if root.is_dir():
                for stale in root.glob(".*.tmp.*"):
                    stale.unlink(missing_ok=True)
                (root / self.PREEMPT_SENTINEL_NAME).unlink(missing_ok=True)

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        super().on_train_start(trainer, pl_module)
        self.preempted = False
        self._stop_requested = False
        if trainer.is_global_zero and self.dirpath:
            (Path(self.dirpath) / self.PREEMPT_SENTINEL_NAME).unlink(missing_ok=True)
        self._install_sigterm_handler()

    def on_exception(self, trainer: Trainer, pl_module: LightningModule, exception: BaseException) -> None:
        self._restore_sigterm_handler()

    def on_save_checkpoint(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        checkpoint: Dict[str, Any],
    ) -> None:
        checkpoint["callbacks"] = {
            key: state for key, state in checkpoint.get("callbacks", {}).items()
            if key == SimpleEMA.__qualname__
        }

    def _save_final_or_resume_checkpoint(self, trainer: Trainer, *, include_topk: bool) -> None:
        if self._last_global_step_saved == trainer.global_step:
            return
        monitor_candidates = self._monitor_candidates(trainer)
        if include_topk:
            self._save_topk_checkpoint(trainer, monitor_candidates)
        self._save_last_checkpoint(trainer, monitor_candidates)
        self._last_global_step_saved = trainer.global_step

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        reached_max_steps = (
            trainer.max_steps is not None
            and trainer.max_steps > 0
            and trainer.global_step >= trainer.max_steps
        )
        # Ensure max_steps runs (e.g., 400,320 with every_n_train_steps=15,000) never lose final steps.
        if reached_max_steps:
            self._save_final_or_resume_checkpoint(trainer, include_topk=True)

        should_check_preempt = reached_max_steps or (
            self.preempt_check_interval > 0
            and trainer.global_step > 0
            and trainer.global_step % self.preempt_check_interval == 0
        )
        if should_check_preempt and self._preempt_requested_global(pl_module):
            self.preempted = True
            if not reached_max_steps:
                rank_zero_info(
                    f"[preempt] SIGTERM detected at global_step={trainer.global_step}; "
                    "flushing crash-atomic resume checkpoint and stopping cleanly."
                )
                self._save_final_or_resume_checkpoint(trainer, include_topk=False)
            trainer.should_stop = True

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        try:
            if not self.preempted and self._preempt_requested_global(pl_module):
                self.preempted = True
            reached_max_steps = (
                trainer.max_steps is not None
                and trainer.max_steps > 0
                and trainer.global_step >= trainer.max_steps
            )
            if self.write_completion_marker and reached_max_steps and self.dirpath:
                if self._last_global_step_saved != trainer.global_step:
                    self._save_final_or_resume_checkpoint(trainer, include_topk=True)
                if dist.is_initialized():
                    dist.barrier()
                if trainer.is_global_zero:
                    ckpt_path = Path(self.last_model_path) if self.last_model_path else (Path(self.dirpath) / "last.ckpt")
                    if ckpt_path.is_file():
                        marker = {
                            "completed": True,
                            "global_step": int(trainer.global_step),
                            "max_steps": int(trainer.max_steps),
                            "checkpoint": ckpt_path.name,
                            "completed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                        atomic_write_json(marker, Path(self.dirpath) / self.COMPLETION_MARKER_NAME)
                if dist.is_initialized():
                    dist.barrier()
            if self.preempted and self.dirpath:
                if dist.is_initialized():
                    dist.barrier()
                if trainer.is_global_zero:
                    atomic_write_json(
                        {
                            "preempted": True,
                            "global_step": int(trainer.global_step),
                            "reason": "SIGTERM",
                            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        },
                        Path(self.dirpath) / self.PREEMPT_SENTINEL_NAME,
                    )
                    (Path(self.dirpath) / self.PREEMPT_REQUEST_NAME).unlink(missing_ok=True)
                if dist.is_initialized():
                    dist.barrier()
        finally:
            self._restore_sigterm_handler()


class SaveImagesHook(Callback):
    def __init__(self, save_dir: str = "val", save_compressed: bool = False, predict_tag: str = "predict"):
        super().__init__()
        self.save_dir = save_dir
        self.save_compressed = save_compressed
        self.predict_tag = predict_tag
        self.samples = []
        self.target_dir = None
        self.executor_pool = None
        self._saved_num = 0

    def save_start(self, target_dir: str):
        self.samples = []
        self.target_dir = target_dir
        self.executor_pool = ThreadPoolExecutor(max_workers=8)

        if os.path.exists(self.target_dir) and os.listdir(self.target_dir):
            if "debug" not in str(target_dir):
                base_dir = self.target_dir
                resume_count = 1
                while os.path.exists(self.target_dir) and os.listdir(self.target_dir):
                    self.target_dir = f"{base_dir}_resume_{resume_count}"
                    resume_count += 1
                rank_zero_info(f"Directory exists, using new path: {self.target_dir}")

        os.makedirs(self.target_dir, exist_ok=True)
        rank_zero_info(f"Save images to {self.target_dir}")
        self._saved_num = 0

    def save_image(self, trainer, pl_module, images, metadatas):
        images = images.permute(0, 2, 3, 1).cpu().numpy()
        for sample, metadata in zip(images, metadatas):
            save_fn = metadata.get("save_fn", None)
            if save_fn:
                self.executor_pool.submit(save_fn, sample, metadata, self.target_dir)

    def process_batch(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        samples: STEP_OUTPUT,
        batch: Any,
    ) -> None:
        xT, y, metadata = batch
        b, c, h, w = samples.shape
        if not self.save_compressed or self._saved_num < 1:
            self._saved_num += b
            self.save_image(trainer, pl_module, samples, metadata)

        # Gather samples only when writing a compressed archive.
        if self.save_compressed:
            all_samples = pl_module.all_gather(samples).view(-1, c, h, w)
            if trainer.is_global_zero:
                all_samples = all_samples.permute(0, 2, 3, 1).cpu().numpy()
                self.samples.append(all_samples)

    def save_end(self):
        if self.save_compressed and len(self.samples) > 0:
            samples = np.concatenate(self.samples)
            np.savez(f"{self.target_dir}/output.npz", arr_0=samples)
        if self.executor_pool:
            self.executor_pool.shutdown(wait=True)
        self.target_dir = None
        self.executor_pool = None
        self.samples = []

    def on_validation_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        target_dir = os.path.join(trainer.default_root_dir, self.save_dir, f"iter_{trainer.global_step}")
        self.save_start(target_dir)

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        return self.process_batch(trainer, pl_module, outputs, batch)

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.save_end()

    def on_predict_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        target_dir = os.path.join(trainer.default_root_dir, self.save_dir, self.predict_tag)
        self.save_start(target_dir)

    def on_predict_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        samples: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        return self.process_batch(trainer, pl_module, samples, batch)

    def on_predict_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.save_end()

    def state_dict(self) -> Dict[str, Any]:
        return dict()


@torch.no_grad()
def copy_params(src_model, dst_model):
    for src_param, dst_param in zip(src_model.parameters(), dst_model.parameters()):
        dst_param.data.copy_(src_param.data)


@torch.no_grad()
def no_grad(net):
    assert net is not None, "net is None"
    for param in net.parameters():
        param.requires_grad = False
    net.eval()
    return net


@torch.no_grad()
def filter_nograd_tensors(params_list):
    return [param for param in params_list if param.requires_grad]


class TimeProfiler:
    def __init__(
        self,
        enabled: bool = True,
        window_size: int = 100,
        warmup_steps: int = 10,
        print_freq: int = 10,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        use_cuda_events: bool = True,
        detailed: bool = True,
        track_memory: bool = True,
        export_json: bool = False,
        export_path: str = "profiling_results.json",
    ):
        self.enabled = enabled
        self.window_size = window_size
        self.warmup_steps = warmup_steps
        self.print_freq = print_freq
        self.detailed = detailed
        self.track_memory = track_memory
        self.export_json = export_json
        self.export_path = export_path

        self.rank = rank if rank is not None else (dist.get_rank() if dist.is_initialized() else 0)
        self.world_size = world_size if world_size is not None else (dist.get_world_size() if dist.is_initialized() else 1)

        self.use_cuda_events = use_cuda_events and torch.cuda.is_available()

        self.timings = defaultdict(lambda: deque(maxlen=window_size))
        self.counts = defaultdict(int)
        self.current_timers = {}
        self.step_count = 0
        self.total_start_time = time.time()
        self.step_start_time = None

        self.memory_stats = defaultdict(lambda: deque(maxlen=window_size))
        self.timer_stack = []

        if self.use_cuda_events:
            self.cuda_events = {}

    def _get_time(self) -> float:
        if self.use_cuda_events:
            torch.cuda.synchronize()
        return time.time()

    @contextmanager
    def profile(self, name: str):
        if not self.enabled:
            yield
            return

        if self.use_cuda_events:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()

            try:
                yield
            finally:
                end_event.record()
                torch.cuda.synchronize()

                if self.step_count >= self.warmup_steps:
                    cuda_time = start_event.elapsed_time(end_event) / 1000.0
                    self.timings[name].append(cuda_time)
                self.counts[name] += 1
        else:
            start_time = self._get_time()
            try:
                yield
            finally:
                end_time = self._get_time()
                if self.step_count >= self.warmup_steps:
                    self.timings[name].append(end_time - start_time)
                self.counts[name] += 1

    def start_timer(self, name: str):
        if not self.enabled:
            return

        if self.use_cuda_events:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.current_timers[name] = event
        else:
            self.current_timers[name] = self._get_time()

    def end_timer(self, name: str):
        if not self.enabled or name not in self.current_timers:
            return

        if self.use_cuda_events:
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
            torch.cuda.synchronize()

            if self.step_count >= self.warmup_steps:
                elapsed = self.current_timers[name].elapsed_time(end_event) / 1000.0
                self.timings[name].append(elapsed)
        else:
            end_time = self._get_time()
            if self.step_count >= self.warmup_steps:
                self.timings[name].append(end_time - self.current_timers[name])

        self.counts[name] += 1
        del self.current_timers[name]

    def start_step(self):
        if not self.enabled:
            return

        self.step_start_time = self._get_time()
        self.start_timer("total_step")

        if self.track_memory:
            self._record_memory_stats("step_start")

    def end_step(self, print_stats: bool = None):
        if not self.enabled:
            return

        self.end_timer("total_step")
        self.step_count += 1

        if self.track_memory:
            self._record_memory_stats("step_end")

        if print_stats is None:
            print_stats = (self.step_count % self.print_freq == 0) and (self.step_count > self.warmup_steps)

        if print_stats and self.rank == 0:
            self.print_step_stats()

        if self.export_json and print_stats:
            self._export_to_json()

    def get_stats(self) -> Dict[str, Dict[str, float]]:
        stats = {}
        for name, times in self.timings.items():
            if len(times) > 0:
                times_array = np.array(times)
                stats[name] = {
                    "mean": np.mean(times_array),
                    "std": np.std(times_array),
                    "min": np.min(times_array),
                    "max": np.max(times_array),
                    "median": np.median(times_array),
                    "count": self.counts[name],
                    "total": np.sum(times_array),
                }
        return stats

    def _record_memory_stats(self, tag: str):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated() / (1024 ** 3)
            reserved = torch.cuda.memory_reserved() / (1024 ** 3)
            self.memory_stats[f"cuda_allocated_{tag}"].append(allocated)
            self.memory_stats[f"cuda_reserved_{tag}"].append(reserved)

        cpu_percent = psutil.virtual_memory().percent
        self.memory_stats[f"cpu_percent_{tag}"].append(cpu_percent)

    def _export_to_json(self):
        if self.rank != 0:
            return

        stats = self.get_stats()
        memory = {k: float(np.mean(v)) if len(v) > 0 else 0 for k, v in self.memory_stats.items()}

        export_data = {
            "step": self.step_count,
            "timestamp": datetime.now().isoformat(),
            "timings": {
                k: {
                    "mean_ms": v["mean"] * 1000,
                    "std_ms": v["std"] * 1000,
                    "count": v["count"],
                }
                for k, v in stats.items()
            },
            "memory": memory,
        }

        with open(self.export_path, "a") as f:
            json.dump(export_data, f)
            f.write("\n")

    def summary(self):
        """Print the final timing summary when profiling is enabled."""
        if not self.enabled:
            return
        self.print_step_stats()
        if self.export_json:
            self._export_to_json()

    def print_step_stats(self):
        if not self.enabled or self.rank != 0:
            return

        stats = self.get_stats()
        if not stats:
            return

        total_elapsed = time.time() - self.total_start_time

        print("\n" + "=" * 80)
        print(f"🚀 Training Step {self.step_count} Performance Report")
        print("=" * 80)

        if "total_step" in stats:
            step_time = stats["total_step"]["mean"]
            throughput = 1.0 / step_time if step_time > 0 else 0
            samples_per_sec = throughput * self.world_size

            print(f"\n📊 Overall Metrics:")
            print(f"  • Step Time: {step_time*1000:.2f}ms (±{stats['total_step']['std']*1000:.2f}ms)")
            print(f"  • Throughput: {throughput:.2f} steps/sec/GPU")
            print(f"  • Global Throughput: {samples_per_sec:.2f} samples/sec")
            print(f"  • Total Runtime: {str(timedelta(seconds=int(total_elapsed)))}")

        if self.detailed and len(stats) > 1:
            print(f"\n⏱️  Detailed Timing Breakdown:")
            print("-" * 60)

            sorted_stats = sorted(
                [(k, v) for k, v in stats.items() if k != "total_step"],
                key=lambda x: x[1]["mean"],
                reverse=True,
            )

            for name, timing in sorted_stats:
                mean_time = timing["mean"] * 1000
                std_time = timing["std"] * 1000
                percentage = (timing["mean"] / stats.get("total_step", {"mean": 1})["mean"]) * 100

                bar_length = int(percentage / 2)
                bar = "█" * bar_length + "░" * (50 - bar_length)

                print(f"  {name:20s}: {mean_time:7.2f}ms ±{std_time:6.2f}ms [{bar}] {percentage:5.1f}%")

        if self.track_memory and self.memory_stats:
            print(f"\n💾 Memory Usage:")
            print("-" * 60)

            if "cuda_allocated_step_end" in self.memory_stats:
                cuda_alloc = np.mean(self.memory_stats["cuda_allocated_step_end"])
                cuda_reserved = np.mean(self.memory_stats["cuda_reserved_step_end"])
                print(f"  GPU Memory: {cuda_alloc:.2f}GB allocated / {cuda_reserved:.2f}GB reserved")

            if "cpu_percent_step_end" in self.memory_stats:
                cpu_mem = np.mean(self.memory_stats["cpu_percent_step_end"])
                print(f"  CPU Memory: {cpu_mem:.1f}% used")

        print("=" * 80 + "\n")


_global_profiler = None


def get_profiler() -> TimeProfiler:
    global _global_profiler
    if _global_profiler is None:
        _global_profiler = TimeProfiler()
    return _global_profiler


def set_profiler(profiler: TimeProfiler):
    global _global_profiler
    _global_profiler = profiler


def record_metric(name: str, value: float):
    profiler = get_profiler()
    if profiler.enabled and profiler.step_count >= profiler.warmup_steps:
        profiler.timings[name].append(value)
        profiler.counts[name] += 1

