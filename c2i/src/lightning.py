# Modified from https://github.com/MCG-NJU/PixNerd

from typing import Callable, Dict, Iterable, Optional, Sequence, Union
import os.path
import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import lightning.pytorch as pl
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch.optim.lr_scheduler import LRScheduler
from torch.optim import Optimizer
from lightning.pytorch.callbacks import Callback

from .data import DataModule
from .diffusion import BaseSampler, BaseTrainer, FMTrainer, REPATrainer, RGTrainer, _get_prediction_type
from .utils import SimpleEMA, copy_params, filter_nograd_tensors, no_grad, record_metric, TimeProfiler


def fp2uint8(x: torch.Tensor) -> torch.Tensor:
    x = torch.clip_((x + 1) * 127.5 + 0.5, 0, 255).to(torch.uint8)
    return x

EMACallable = Callable[[nn.Module, nn.Module], SimpleEMA]
OptimizerCallable = Callable[[Iterable], Optimizer]
LRSchedulerCallable = Callable[[Optimizer], LRScheduler]

class BaseConditioner(nn.Module):
    def __init__(self):
        super().__init__()

    def _impl_condition(self, y, metadata) -> torch.Tensor:
        raise NotImplementedError()

    def _impl_uncondition(self, y, metadata) -> torch.Tensor:
        raise NotImplementedError()

    @torch.no_grad()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def __call__(self, y, metadata: dict = None):
        if metadata is None:
            metadata = {}
        condition = self._impl_condition(y, metadata)
        uncondition = self._impl_uncondition(y, metadata)
        if condition.dtype in (torch.float64, torch.float32, torch.float16):
            condition = condition.to(torch.bfloat16)
        if uncondition.dtype in (torch.float64, torch.float32, torch.float16):
            uncondition = uncondition.to(torch.bfloat16)
        return condition, uncondition


class LabelConditioner(BaseConditioner):
    def __init__(self, num_classes: int):
        super().__init__()
        self.null_condition = num_classes
        self._null_scalar_cache: Dict[torch.device, torch.Tensor] = {}

    @staticmethod
    def _get_target_device(y=None) -> torch.device:
        if isinstance(y, torch.Tensor):
            return y.device
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    def _impl_condition(self, y, metadata):
        dev = self._get_target_device(y)
        if isinstance(y, torch.Tensor):
            return y.to(device=dev, dtype=torch.long, non_blocking=True)
        return torch.as_tensor(y, dtype=torch.long).to(device=dev, non_blocking=True)

    def _impl_uncondition(self, y, metadata):
        dev = self._get_target_device(y)
        if dev not in self._null_scalar_cache:
            self._null_scalar_cache[dev] = torch.tensor(self.null_condition, dtype=torch.long, device=dev)
        return self._null_scalar_cache[dev].expand(len(y))


class LightningModel(pl.LightningModule):
    def __init__(self,
                 num_classes: int,
                 denoiser: nn.Module,
                 diffusion_trainer: Optional[BaseTrainer] = None,
                 diffusion_sampler: Optional[BaseSampler] = None,
                 ema_tracker: SimpleEMA=None,
                 optimizer: OptimizerCallable = None,
                 lr_scheduler: LRSchedulerCallable = None,
                 lr_scheduler_interval: str = "step",
                 override_lr_on_resume: Optional[float] = None,
                 override_ema_decay_on_resume: Optional[float] = None,
                 eval_original_model: bool = False,
                 enable_profiling: bool = False,
                 profiling_print_freq: int = 10,
                 profiling_warmup_steps: int = 5,
                 log_grad_norm: bool = False,
                 conditioner: Optional[nn.Module] = None,
                 ):
        super().__init__()
        self.conditioner = conditioner or LabelConditioner(num_classes)
        self.denoiser = denoiser
        self.ema_denoiser = copy.deepcopy(self.denoiser)
        self.diffusion_sampler = diffusion_sampler
        self.diffusion_trainer = diffusion_trainer
        self.ema_tracker = ema_tracker
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_interval = lr_scheduler_interval
        self.override_lr_on_resume = override_lr_on_resume
        self.override_ema_decay_on_resume = override_ema_decay_on_resume

        self.eval_original_model = eval_original_model

        self._strict_loading = False
        
        self.enable_profiling = enable_profiling
        self.profiling_print_freq = profiling_print_freq
        self.profiling_warmup_steps = profiling_warmup_steps
        self.log_grad_norm = log_grad_norm
        self.profiler = None
        self._scale_255_cache: Dict[torch.device, torch.Tensor] = {}
        self._last_grad_norm: Optional[torch.Tensor] = None
        self._resume_rng: Optional[dict] = None
        self._fm_resume_passes = 0

    def on_after_batch_transfer(self, batch, dataloader_idx: int):
        x, y, metadata = batch
        if x.dtype == torch.uint8:
            if self._trainer is None or not self.trainer.training:
                raise ValueError("uint8 image transfer is supported only for training")
            if x.device not in self._scale_255_cache:
                self._scale_255_cache[x.device] = torch.tensor(255.0, device=x.device, dtype=torch.float32)
            raw = torch.div(x.float(), self._scale_255_cache[x.device])
            x = (raw - 0.5) / 0.5
            if isinstance(self.diffusion_trainer, REPATrainer):
                metadata = dict(metadata, raw_image=raw)
        elif not torch.is_floating_point(x):
            raise ValueError(f"Expected floating point inputs, got {x.dtype}")
        return x, y, metadata

    def configure_model(self) -> None:
        self.trainer.strategy.barrier()
        copy_params(src_model=self.denoiser, dst_model=self.ema_denoiser)

        no_grad(self.conditioner)
        no_grad(self.ema_denoiser)

        self.denoiser.compile()
        self.ema_denoiser.compile()

    def configure_callbacks(self) -> Union[Sequence[Callback], Callback]:
        return [self.ema_tracker] if self.ema_tracker is not None else []

    def configure_optimizers(self) -> OptimizerLRScheduler:
        params_denoiser = filter_nograd_tensors(self.denoiser.parameters())
        param_groups = [{"params": params_denoiser}]
        for component, extra in [(self.diffusion_trainer, {}), (self.diffusion_sampler, {"lr": 1e-3})]:
            if component is not None:
                params = filter_nograd_tensors(component.parameters())
                if params:
                    param_groups.append({"params": params, **extra})
        optimizer: torch.optim.Optimizer = self.optimizer(param_groups)
        if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
            def _align_fused_optimizer_state(opt: torch.optim.Optimizer, state_dict: dict) -> dict:
                saved_groups = state_dict.get("param_groups")
                if not isinstance(saved_groups, list) or len(saved_groups) != len(opt.param_groups):
                    return state_dict
                migrated = []
                for saved, live in zip(saved_groups, opt.param_groups):
                    live_fused = bool(live.get("fused", False))
                    saved_fused = bool(saved.get("fused", False))
                    if saved_fused and not live_fused:
                        raise RuntimeError(
                            "Reverse checkpoint migration from fused=True to non-fused Adam/AdamW is unsupported; "
                            "resume with fused=true or migrate optimizer state explicitly."
                        )
                    if live_fused and not saved_fused:
                        migrated.append(dict(saved, fused=True, foreach=False))
                    else:
                        migrated.append(saved)
                state_dict["param_groups"] = migrated
                return state_dict

            optimizer.register_load_state_dict_pre_hook(_align_fused_optimizer_state)
        if self.lr_scheduler is None:
            return dict(
                optimizer=optimizer
            )
        else:
            lr_scheduler = self.lr_scheduler(optimizer)
            return dict(
                optimizer=optimizer,
                lr_scheduler=dict(
                    scheduler=lr_scheduler,
                    interval=self.lr_scheduler_interval,
                ),
            )

    def _synchronize_ema(self) -> None:
        if self.ema_tracker is not None:
            self.ema_tracker.synchronize()

    def on_exception(self, exception: BaseException) -> None:
        self._synchronize_ema()

    def on_validation_start(self) -> None:
        self._synchronize_ema()
        self.ema_denoiser.to(torch.float32)

    def on_predict_start(self) -> None:
        self._synchronize_ema()
        self.ema_denoiser.to(torch.float32)

    # sanity check before training start
    def on_train_start(self) -> None:
        self.ema_denoiser.to(torch.float32)
        if (
            isinstance(self.diffusion_trainer, RGTrainer)
            and self.diffusion_trainer.teacher_mode == "ema"
            and self.ema_tracker is None
        ):
            raise ValueError("RGTrainer(teacher_mode='ema') requires ema_tracker to keep ema_denoiser updated")
        if self.ema_tracker is not None:
            self.ema_tracker.setup_models(net=self.denoiser, ema_net=self.ema_denoiser)
        if self._resume_rng is not None:
            # Setup hooks between checkpoint loading and training may draw random numbers.
            self._restore_rng(self._resume_rng)
            self._resume_rng = None
            if isinstance(self.diffusion_trainer, FMTrainer):
                # DDP rebuilds its reduction buckets after the first backward.
                # PyTorch 2.9.1 reuses the cold positional-cache graph twice before
                # tracing the steady-state graph, which has different BF16 rounding.
                compiled = getattr(self.denoiser, "_compiled_call_impl", None) is not None or hasattr(
                    self.denoiser, "_orig_mod"
                )
                ddp = isinstance(self.trainer.model, nn.parallel.DistributedDataParallel)
                self._fm_resume_passes = min(self.global_step, 2 if compiled else int(ddp))
        
        resumed = (getattr(self, "global_step", 0) or 0) > 0 or getattr(self.trainer, "ckpt_path", None) is not None
        if resumed and self.override_lr_on_resume is not None:
            self._apply_override_lr(float(self.override_lr_on_resume))

        if resumed and self.override_ema_decay_on_resume is not None and self.ema_tracker is not None:
            self._apply_override_ema_decay(float(self.override_ema_decay_on_resume))

        if self.enable_profiling and self.profiler is None:
            export_path = os.path.join(self.trainer.default_root_dir, 'profiling_results.jsonl')
            self.profiler = TimeProfiler(
                enabled=True,
                print_freq=self.profiling_print_freq,
                warmup_steps=self.profiling_warmup_steps,
                window_size=100,
                detailed=True,
                track_memory=True,
                export_json=True,
                export_path=export_path,
                rank=self.global_rank if hasattr(self, 'global_rank') else 0,
                world_size=self.trainer.world_size if hasattr(self.trainer, 'world_size') else 1
            )
    
    def on_train_end(self) -> None:
        self._synchronize_ema()
        if self.profiler:
            self.profiler.summary()


    def forward(self, x, condition, uncondition, metadata):
        return self.diffusion_trainer(
            self.denoiser, self.ema_denoiser, self.diffusion_sampler, x, condition, uncondition, metadata
        )

    def on_train_batch_start(self, batch, batch_idx):
        if not self._fm_resume_passes:
            return
        # Prime only the graph and reducer. Reuse the current batch without
        # advancing the data cursor, RNG, optimizer, EMA or training step.
        x, y, metadata = batch
        with torch.random.fork_rng(devices=[x.device] if x.is_cuda else []):
            for _ in range(self._fm_resume_passes):
                with self.trainer.precision_plugin.train_step_context():
                    condition, uncondition = self.conditioner(y, metadata)
                    loss = self.trainer.model(x, condition, uncondition, metadata)["loss"]
                loss.backward()
                self.zero_grad(set_to_none=True)
        self._fm_resume_passes = 0

    def training_step(self, batch, batch_idx):
        if self.profiler:
            self.profiler.start_step()
        
        x, y, metadata = batch
        
        with torch.no_grad():
            if self.profiler:
                with self.profiler.profile("data/conditioning"):
                    condition, uncondition = self.conditioner(y, metadata)
            else:
                condition, uncondition = self.conditioner(y, metadata)

        if isinstance(self.diffusion_trainer, RGTrainer):
            step = int(self.global_step)
            if (
                self.ema_tracker is not None
                and self.diffusion_trainer.teacher_mode == "ema"
                and self.diffusion_trainer.is_rg_active(step)
            ):
                # Device-side wait_event (zero host sync) so EMA teacher reads freshly updated EMA weights.
                self.ema_tracker.wait_on_current_stream()
            metadata = dict(metadata, global_step=step)
        
        if self.profiler:
            with self.profiler.profile("training/diffusion_forward"):
                loss = self.forward(x, condition, uncondition, metadata)
        else:
            loss = self.forward(x, condition, uncondition, metadata)
        
        self.log_dict(loss, on_step=True, on_epoch=False, prog_bar=False, sync_dist=False)
        
        if self.profiler:
            for key, value in loss.items():
                if isinstance(value, (float, int, torch.Tensor)):
                    val = value.item() if isinstance(value, torch.Tensor) else value
                    record_metric(f"loss/{key}", val)
            
            self.profiler.end_step()
        
        return loss["loss"]

    def predict_step(self, batch, batch_idx):
        xT, y, metadata = batch
        with torch.no_grad():
            condition, uncondition = self.conditioner(y)

        if self.eval_original_model:
            samples = self.diffusion_sampler(self.denoiser, xT, condition, uncondition)
        else:
            samples = self.diffusion_sampler(self.ema_denoiser, xT, condition, uncondition)

        # fp32 -1,1 -> uint8 0,255
        samples = fp2uint8(samples)
        return samples

    def validation_step(self, batch, batch_idx):
        samples = self.predict_step(batch, batch_idx)
        return samples

    def state_dict(self, *args, destination=None, prefix="", keep_vars=False):
        self._synchronize_ema()
        if destination is None:
            destination = {}
        self._save_to_state_dict(destination, prefix, keep_vars)
        self.denoiser.state_dict(
            destination=destination,
            prefix=prefix+"denoiser.",
            keep_vars=keep_vars)
        self.ema_denoiser.state_dict(
            destination=destination,
            prefix=prefix+"ema_denoiser.",
            keep_vars=keep_vars)
        if self.diffusion_trainer is not None:
            self.diffusion_trainer.state_dict(
                destination=destination,
                prefix=prefix+"diffusion_trainer.",
                keep_vars=keep_vars)
        return destination

    def _apply_override_lr(self, new_lr: float) -> None:
        for optimizer in self.trainer.optimizers:
            for param_group in optimizer.param_groups:
                param_group["lr"] = new_lr
        try:
            lr_sched_configs = getattr(self.trainer, "lr_scheduler_configs", None)
            if lr_sched_configs is not None:
                for cfg in lr_sched_configs:
                    scheduler = getattr(cfg, "scheduler", None) or cfg
                    base_lrs = getattr(scheduler, "base_lrs", None)
                    if isinstance(base_lrs, list) and len(base_lrs) > 0:
                        scheduler.base_lrs = [new_lr for _ in base_lrs]
        except Exception:
            pass

    def _apply_override_ema_decay(self, new_decay: float) -> None:
        if self.ema_tracker is None:
            return
        self.ema_tracker.decay = new_decay

    def on_before_optimizer_step(self, optimizer: Optimizer, optimizer_idx: Optional[int] = None) -> None:
        if self.ema_tracker is not None:
            self.ema_tracker.wait_on_current_stream()
        if optimizer_idx not in (None, 0):
            return
        if self.global_step and (self.global_step + 1) % max(1, self.trainer.log_every_n_steps):
            return
        lrs = [g["lr"] for g in optimizer.param_groups if g.get("lr") is not None]
        if lrs:
            self.log("train/lr", sum(lrs) / len(lrs), on_step=True, prog_bar=False, sync_dist=False)
        if self.ema_tracker is not None:
            self.log("train/ema_decay", self.ema_tracker.decay, on_step=True, prog_bar=False, sync_dist=False)

    def configure_gradient_clipping(
        self,
        optimizer: Optimizer,
        gradient_clip_val: Optional[float] = None,
        gradient_clip_algorithm: Optional[str] = None,
    ) -> None:
        # Lightning invokes this after on_before_optimizer_step, even with no clipping.
        val = gradient_clip_val if gradient_clip_val is not None else (self.trainer.gradient_clip_val or 0.0)
        if val <= 0 and not self.log_grad_norm:
            return
        algorithm = (gradient_clip_algorithm or self.trainer.gradient_clip_algorithm or "norm").lower()
        fused = any(group.get("fused", False) for group in optimizer.param_groups)
        direct = fused and self.trainer.precision == "bf16-mixed"
        plugin = self.trainer.precision_plugin
        if self.log_grad_norm and not (direct and val > 0 and algorithm == "norm"):
            grads = [p.grad for p in plugin.main_params(optimizer) if p.grad is not None]
            self._log_norm(torch.nn.utils.get_total_norm(grads))
        if val <= 0:
            return
        if not direct:
            return super().configure_gradient_clipping(optimizer, gradient_clip_val, gradient_clip_algorithm)

        # Lightning 2.5 rejects optimizers that can unscale, even for unscaled BF16.
        assert getattr(plugin, "scaler", None) is None
        params = list(plugin.main_params(optimizer))
        if algorithm == "norm":
            total_norm = torch.nn.utils.clip_grad_norm_(params, val)
            self._last_grad_norm = total_norm
            if self.log_grad_norm:
                self._log_norm(total_norm)
        elif algorithm == "value":
            torch.nn.utils.clip_grad_value_(params, val)
        else:
            raise ValueError(f"Unsupported gradient_clip_algorithm: {algorithm}")

    def _log_norm(self, norm: torch.Tensor) -> None:
        self.log("train/grad_norm", norm, on_step=True, prog_bar=False, sync_dist=False)

    @staticmethod
    def _restore_rng(state: dict) -> None:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"].cpu())
        if state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"].cpu(), device=torch.cuda.current_device())

    def _checkpoint_prediction_type(self) -> str:
        pred_type = _get_prediction_type(self.denoiser)
        ema_type = _get_prediction_type(self.ema_denoiser)
        if ema_type != pred_type:
            raise ValueError(f"prediction_type mismatch: denoiser={pred_type!r}, ema_denoiser={ema_type!r}")
        return pred_type

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        self._synchronize_ema()
        checkpoint["prediction_type"] = self._checkpoint_prediction_type()
        dm = getattr(self._trainer, "datamodule", None)
        if isinstance(dm, DataModule):
            # Both Lightning's CombinedLoader and DataModule use the same committed cursor.
            checkpoint[type(dm).__qualname__] = dm.state_dict()

        kind, keys, *tail = np.random.get_state()
        state = {
            "python": random.getstate(),
            "numpy": (kind, keys.tolist(), *tail),  # keep checkpoints weights_only compatible
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        }
        if dist.is_initialized():
            states = [None] * dist.get_world_size()
            dist.all_gather_object(states, state)
        else:
            states = [state]
        checkpoint["rng_by_rank"] = states

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        pred_type = self._checkpoint_prediction_type()
        if "prediction_type" in checkpoint and str(checkpoint["prediction_type"]) != pred_type:
            raise ValueError(
                f"prediction_type mismatch: checkpoint={checkpoint['prediction_type']!r}, denoiser={pred_type!r}"
            )
        states = checkpoint.get("rng_by_rank")
        # Prediction and standalone evaluation must retain their own fixed seeds.
        if not states or (self._trainer is not None and not self.trainer.training):
            return
        rank = dist.get_rank() if dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if len(states) != world_size:
            raise ValueError("Exact training resume requires the original RNG world size")
        self._resume_rng = states[rank]
        self._restore_rng(self._resume_rng)
