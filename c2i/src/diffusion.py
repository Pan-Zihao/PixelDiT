# Modified from https://github.com/MCG-NJU/PixNerd

import copy
import logging
import os
from typing import Callable, List, Optional, Union

import torch
import torch.nn as nn
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import guard_scalar
from torchvision.transforms import Normalize
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from .utils import no_grad

logger = logging.getLogger(__name__)


def _get_prediction_type(net) -> str:
    """Resolve the raw output convention through nested compile and DDP wrappers."""
    while True:
        orig = getattr(net, "_orig_mod", getattr(net, "module", net))
        if orig is net:
            break
        net = orig
    pred_type = str(getattr(net, "prediction_type", "v"))
    if pred_type not in ("v", "x"):
        raise ValueError(f"Expected prediction_type 'v' or 'x', got {pred_type!r}")
    return pred_type


class BaseScheduler:
    def alpha(self, t) -> Tensor:
        raise NotImplementedError

    def sigma(self, t) -> Tensor:
        raise NotImplementedError

    def dalpha(self, t) -> Tensor:
        raise NotImplementedError

    def dsigma(self, t) -> Tensor:
        raise NotImplementedError

    def dalpha_over_alpha(self, t) -> Tensor:
        return self.dalpha(t) / self.alpha(t)

    def dsigma_mul_sigma(self, t) -> Tensor:
        return self.dsigma(t) * self.sigma(t)

    def drift_coefficient(self, t):
        alpha, sigma = self.alpha(t), self.sigma(t)
        dalpha, dsigma = self.dalpha(t), self.dsigma(t)
        return dalpha / (alpha + 1e-6)

    def diffuse_coefficient(self, t):
        alpha, sigma = self.alpha(t), self.sigma(t)
        dalpha, dsigma = self.dalpha(t), self.dsigma(t)
        return dsigma * sigma - dalpha / (alpha + 1e-6) * sigma ** 2

    def w(self, t):
        return self.sigma(t)


class LinearScheduler(BaseScheduler):
    def alpha(self, t) -> Tensor:
        return t.view(-1, 1, 1, 1)

    def sigma(self, t) -> Tensor:
        return (1 - t).view(-1, 1, 1, 1)

    def dalpha(self, t) -> Tensor:
        return torch.full_like(t, 1.0).view(-1, 1, 1, 1)

    def dsigma(self, t) -> Tensor:
        return torch.full_like(t, -1.0).view(-1, 1, 1, 1)


class BaseTrainer(nn.Module):
    def __init__(self, null_condition_p=0.1):
        super().__init__()
        self.null_condition_p = null_condition_p

    def preproprocess(self, x, condition, uncondition, metadata):
        bsz = x.shape[0]
        if self.null_condition_p > 0:
            mask = torch.rand((bsz), device=condition.device) < self.null_condition_p
            mask = mask.view(-1, *([1] * (len(condition.shape) - 1))).to(condition.dtype)
            condition = condition * (1 - mask) + uncondition * mask
        return x, condition, metadata

    def _impl_trainstep(self, net, ema_net, solver, x, y, metadata=None):
        raise NotImplementedError

    @torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    def __call__(self, net, ema_net, solver, x, condition, uncondition, metadata=None):
        x, condition, metadata = self.preproprocess(x, condition, uncondition, metadata)
        return self._impl_trainstep(net, ema_net, solver, x, condition, metadata)


class BaseSampler(nn.Module):
    def __init__(
        self,
        scheduler: BaseScheduler = None,
        guidance_fn: Callable = None,
        num_steps: int = 250,
        guidance: Union[float, List[float]] = 1.0,
        *args,
        eval_sigma_min: float = 1e-6,
        **kwargs,
    ):
        super().__init__()
        if not eval_sigma_min > 0.0:
            raise ValueError("eval_sigma_min must be positive")
        self.eval_sigma_min = float(eval_sigma_min)
        self.num_steps = num_steps
        self.guidance = guidance
        self.guidance_fn = guidance_fn
        self.scheduler = scheduler

    @torch.compiler.assume_constant_result
    def _guidance_mask(self, dtype: torch.dtype, start: float, end: float) -> List[bool]:
        # The grid is fixed at construction. Compare on CPU in the solver's actual
        # dtype (including rounded BF16 endpoints), outside the compiled step loop.
        steps = self.timesteps[:-1].to(device="cpu", dtype=dtype)
        return ((steps > start) & (steps < end)).tolist()

    def _guidance_schedule(self, dtype: torch.dtype) -> List[float]:
        # Different grids with the same shape must not reuse a compiled interval mask.
        if torch.compiler.is_compiling():
            guard_scalar(self.timeshift)
            guard_scalar(self.last_step)
        in_interval = self._guidance_mask(
            dtype, guard_scalar(self.guidance_interval_min), guard_scalar(self.guidance_interval_max)
        )
        values = self.guidance if isinstance(self.guidance, list) else [self.guidance] * self.num_steps
        if len(values) != self.num_steps:
            raise ValueError("guidance must have one entry per solver step")
        return [g if active else 1.0 for g, active in zip(values, in_interval)]

    def _to_velocity(self, out: Tensor, x: Tensor, t: Tensor, pred_type: str) -> Tensor:
        if pred_type == "v":
            return out
        sigma = self.scheduler.sigma(t.float()).float().clamp_min(self.eval_sigma_min)
        return (out.float() - x.float()) / sigma

    def _guided_velocity(self, out, cfg_x, cfg_t, pred_type, g):
        if pred_type == "v":
            return self.guidance_fn(out, g)
        out_v = self._to_velocity(out, cfg_x, cfg_t, pred_type)
        return self.guidance_fn(out_v, g).to(cfg_x.dtype)

    def _impl_sampling(self, net, noise, condition, uncondition):
        raise NotImplementedError

    @torch.autocast("cuda", dtype=torch.bfloat16)
    def forward(self, net, noise, condition, uncondition, return_x_trajs=False, return_v_trajs=False):
        x_trajs, v_trajs = self._impl_sampling(net, noise, condition, uncondition)
        if return_x_trajs and return_v_trajs:
            return x_trajs[-1], x_trajs, v_trajs
        elif return_x_trajs:
            return x_trajs[-1], x_trajs
        elif return_v_trajs:
            return x_trajs[-1], v_trajs
        else:
            return x_trajs[-1]


def simple_guidance_fn(out, cfg):
    uncondition, condition = out.chunk(2, dim=0)
    out = uncondition + cfg * (condition - uncondition)
    return out


def shift_respace_fn(t, shift=3.0):
    return t / (t + (1 - t) * shift)


def ode_step_fn(x, v, dt, s, w):
    return x + v * dt


def sde_mean_step_fn(x, v, dt, s, w):
    return x + v * dt + s * w * dt


def sde_step_fn(x, v, dt, s, w):
    return x + v * dt + s * w * dt + torch.sqrt(2 * w * dt) * torch.randn_like(x)


def sde_preserve_step_fn(x, v, dt, s, w):
    return x + v * dt + 0.5 * s * w * dt + torch.sqrt(w * dt) * torch.randn_like(x)


class EulerSampler(BaseSampler):
    def __init__(
        self,
        w_scheduler: BaseScheduler = None,
        timeshift=1.0,
        guidance_interval_min: float = 0.0,
        guidance_interval_max: float = 1.0,
        step_fn: Callable = ode_step_fn,
        last_step=None,
        last_step_fn: Callable = ode_step_fn,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.step_fn = step_fn
        self.last_step = last_step
        self.last_step_fn = last_step_fn
        self.w_scheduler = w_scheduler
        self.timeshift = timeshift
        self.guidance_interval_min = guidance_interval_min
        self.guidance_interval_max = guidance_interval_max

        if self.last_step is None or self.num_steps == 1:
            self.last_step = 1.0 / self.num_steps

        timesteps = torch.linspace(0.0, 1 - self.last_step, self.num_steps)
        timesteps = torch.cat([timesteps, torch.tensor([1.0])], dim=0)
        self.timesteps = shift_respace_fn(timesteps, self.timeshift)

        assert self.last_step > 0.0
        assert self.scheduler is not None
        assert self.w_scheduler is not None or self.step_fn in [ode_step_fn]
        if self.w_scheduler is not None and self.step_fn == ode_step_fn:
            logger.warning("current sampler is ODE sampler, but w_scheduler is enabled")

    def _impl_sampling(self, net, noise, condition, uncondition):
        pred_type = _get_prediction_type(net)
        guidance = self._guidance_schedule(noise.dtype)
        batch_size = noise.shape[0]
        steps = self.timesteps.to(noise.device, noise.dtype, non_blocking=True)
        cfg_condition = torch.cat([uncondition, condition], dim=0)
        x = noise
        x_trajs = [noise]
        v_trajs = []
        for i, (t_cur, t_next) in enumerate(zip(steps[:-1], steps[1:])):
            dt = t_next - t_cur
            t_cur = t_cur.repeat(batch_size)
            sigma = self.scheduler.sigma(t_cur)
            dalpha_over_alpha = self.scheduler.dalpha_over_alpha(t_cur)
            dsigma_mul_sigma = self.scheduler.dsigma_mul_sigma(t_cur)
            if self.w_scheduler:
                w = self.w_scheduler.w(t_cur)
            else:
                w = 0.0

            cfg_x = torch.cat([x, x], dim=0)
            cfg_t = t_cur.repeat(2)
            out = net(cfg_x, cfg_t, cfg_condition)
            v = self._guided_velocity(out, cfg_x, cfg_t, pred_type, guidance[i])
            s = ((1 / dalpha_over_alpha) * v - x) / (sigma ** 2 - (1 / dalpha_over_alpha) * dsigma_mul_sigma)
            if i < self.num_steps - 1:
                x = self.step_fn(x, v, dt, s=s, w=w)
            else:
                x = self.last_step_fn(x, v, dt, s=s, w=w)
            x_trajs.append(x)
            v_trajs.append(v)
        v_trajs.append(torch.zeros_like(x))
        return x_trajs, v_trajs


class HeunSampler(BaseSampler):
    def __init__(
        self,
        scheduler: BaseScheduler = None,
        w_scheduler: BaseScheduler = None,
        exact_henu=False,
        timeshift=1.0,
        guidance_interval_min: float = 0.0,
        guidance_interval_max: float = 1.0,
        step_fn: Callable = ode_step_fn,
        last_step=None,
        last_step_fn: Callable = ode_step_fn,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.scheduler = scheduler
        self.exact_henu = exact_henu
        self.step_fn = step_fn
        self.last_step = last_step
        self.last_step_fn = last_step_fn
        self.w_scheduler = w_scheduler
        self.timeshift = timeshift
        self.guidance_interval_min = guidance_interval_min
        self.guidance_interval_max = guidance_interval_max
        if self.last_step is None or self.num_steps == 1:
            self.last_step = 1.0 / self.num_steps

        timesteps = torch.linspace(0.0, 1 - self.last_step, self.num_steps)
        timesteps = torch.cat([timesteps, torch.tensor([1.0])], dim=0)
        self.timesteps = shift_respace_fn(timesteps, self.timeshift)

        assert self.last_step > 0.0
        assert self.scheduler is not None
        assert self.w_scheduler is not None or self.step_fn in [ode_step_fn]
        if self.w_scheduler is not None and self.step_fn == ode_step_fn:
            logger.warning("current sampler is ODE sampler, but w_scheduler is enabled")

    def _impl_sampling(self, net, noise, condition, uncondition):
        pred_type = _get_prediction_type(net)
        batch_size = noise.shape[0]
        steps = self.timesteps.to(noise.device, non_blocking=True)
        guidance = self._guidance_schedule(steps.dtype)
        cfg_condition = torch.cat([uncondition, condition], dim=0)
        x = noise
        v_hat, s_hat = 0.0, 0.0
        x_trajs = [noise]
        v_trajs = []
        for i, (t_cur, t_next) in enumerate(zip(steps[:-1], steps[1:])):
            dt = t_next - t_cur
            t_cur = t_cur.repeat(batch_size)
            sigma = self.scheduler.sigma(t_cur)
            alpha_over_dalpha = 1 / self.scheduler.dalpha_over_alpha(t_cur)
            dsigma_mul_sigma = self.scheduler.dsigma_mul_sigma(t_cur)
            t_hat = t_next.repeat(batch_size)
            sigma_hat = self.scheduler.sigma(t_hat)
            alpha_over_dalpha_hat = 1 / self.scheduler.dalpha_over_alpha(t_hat)
            dsigma_mul_sigma_hat = self.scheduler.dsigma_mul_sigma(t_hat)

            if self.w_scheduler:
                w = self.w_scheduler.w(t_cur)
            else:
                w = 0.0
            if i == 0 or self.exact_henu:
                cfg_x = torch.cat([x, x], dim=0)
                cfg_t_cur = t_cur.repeat(2)
                out = net(cfg_x, cfg_t_cur, cfg_condition)
                v = self._guided_velocity(out, cfg_x, cfg_t_cur, pred_type, guidance[i])
                s = (alpha_over_dalpha * v - x) / (sigma ** 2 - (alpha_over_dalpha) * dsigma_mul_sigma)
            else:
                v = v_hat
                s = s_hat
            x_hat = self.step_fn(x, v, dt, s=s, w=w)
            if i < self.num_steps - 1:
                cfg_x_hat = torch.cat([x_hat, x_hat], dim=0)
                cfg_t_hat = t_hat.repeat(2)
                out = net(cfg_x_hat, cfg_t_hat, cfg_condition)
                v_hat = self._guided_velocity(out, cfg_x_hat, cfg_t_hat, pred_type, guidance[i + 1])
                s_hat = (
                    (alpha_over_dalpha_hat) * v_hat - x_hat
                ) / (sigma_hat ** 2 - (alpha_over_dalpha_hat) * dsigma_mul_sigma_hat)
                v = (v + v_hat) / 2
                s = (s + s_hat) / 2
                x = self.step_fn(x, v, dt, s=s, w=w)
            else:
                x = self.last_step_fn(x, v, dt, s=s, w=w)
            x_trajs.append(x)
            v_trajs.append(v)
        v_trajs.append(torch.zeros_like(x))
        return x_trajs, v_trajs


class FlowDPMSolverSampler(BaseSampler):
    def __init__(
        self,
        w_scheduler: BaseScheduler = None,
        timeshift=1.0,
        guidance_interval_min: float = 0.0,
        guidance_interval_max: float = 1.0,
        step_fn: Callable = ode_step_fn,
        last_step=None,
        last_step_fn: Callable = ode_step_fn,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.step_fn = step_fn
        self.last_step = last_step
        self.last_step_fn = last_step_fn
        self.w_scheduler = w_scheduler
        self.timeshift = timeshift
        self.guidance_interval_min = guidance_interval_min
        self.guidance_interval_max = guidance_interval_max

        if self.last_step is None or self.num_steps == 1:
            self.last_step = 1.0 / self.num_steps
        timesteps = torch.linspace(0.0, 1 - self.last_step, self.num_steps)
        timesteps = torch.cat([timesteps, torch.tensor([1.0])], dim=0)
        self.timesteps = shift_respace_fn(timesteps, self.timeshift)

    def _impl_sampling(self, net, noise, condition, uncondition):
        _, xs, vs = self.forward(net, noise, condition, uncondition, True, True)
        return xs, vs

    @torch.autocast("cuda", dtype=torch.bfloat16)
    def forward(self, net, noise, condition, uncondition, return_x_trajs=False, return_v_trajs=False):
        pred_type = _get_prediction_type(net)
        guidance = self._guidance_schedule(noise.dtype)
        steps = self.timesteps.to(noise.device, noise.dtype, non_blocking=True)
        cfg_condition = torch.cat([uncondition, condition], dim=0)
        x = noise
        x_trajs = [noise] if return_x_trajs else None
        v_trajs = [] if return_v_trajs else None
        v_prev = None
        for t_cur, t_next, g in zip(steps[:-1], steps[1:], guidance):
            dt = t_next - t_cur
            cfg_x = torch.cat([x, x], dim=0)
            cfg_t = t_cur.repeat(noise.shape[0]).repeat(2)
            out = net(cfg_x, cfg_t, cfg_condition)
            v = self._guided_velocity(out, cfg_x, cfg_t, pred_type, g)
            if v_prev is None:
                x = x + v * dt
            else:
                x = x + dt * (1.5 * v - 0.5 * v_prev)
            v_prev = v
            if x_trajs is not None:
                x_trajs.append(x)
            if v_trajs is not None:
                v_trajs.append(v)
        if v_trajs is not None:
            v_trajs.append(torch.zeros_like(x))
        if x_trajs is not None and v_trajs is not None:
            return x, x_trajs, v_trajs
        if x_trajs is not None:
            return x, x_trajs
        if v_trajs is not None:
            return x, v_trajs
        return x


def constant(alpha, sigma):
    return 1


def time_shift_fn(t, timeshift=1.0):
    return t / (t + (1 - t) * timeshift)


def _fm_inputs(
    x: Tensor,
    scheduler: BaseScheduler,
    lognorm_t: bool,
    timeshift: float,
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
):
    """Both objectives draw time and noise after BaseTrainer's conditioning dropout."""
    if not logit_std > 0.0:
        raise ValueError("logit_std must be positive")
    if lognorm_t:
        if logit_mean == 0.0 and logit_std == 1.0:
            base_t = torch.randn((x.shape[0],), device=x.device, dtype=torch.float32).sigmoid()
        else:
            z = torch.randn((x.shape[0],), device=x.device, dtype=torch.float32)
            base_t = (z * float(logit_std) + float(logit_mean)).sigmoid()
    else:
        base_t = torch.rand((x.shape[0],), device=x.device, dtype=torch.float32)
    t = time_shift_fn(base_t, timeshift).to(x.dtype)
    noise = torch.randn_like(x)
    alpha, dalpha = scheduler.alpha(t), scheduler.dalpha(t)
    sigma, dsigma = scheduler.sigma(t), scheduler.dsigma(t)
    x_t = alpha * x + noise * sigma
    v_t = dalpha * x + dsigma * noise
    return x_t, t, v_t, alpha, sigma


class FMTrainer(BaseTrainer):
    def __init__(
        self,
        scheduler: BaseScheduler,
        loss_weight_fn: Callable = constant,
        lognorm_t: bool = True,
        timeshift: float = 1.0,
        null_condition_p: float = 0.1,
        logit_mean: float = 0.0,
        logit_std: float = 1.0,
        loss_exponent: float = 2.0,
        train_sigma_min: float = 0.05,
    ):
        super().__init__(null_condition_p=null_condition_p)
        if not logit_std > 0.0:
            raise ValueError("logit_std must be positive")
        if not train_sigma_min > 0.0:
            raise ValueError("train_sigma_min must be positive")
        self.scheduler = scheduler
        self.loss_weight_fn = loss_weight_fn
        self.lognorm_t = lognorm_t
        self.timeshift = timeshift
        self.logit_mean = float(logit_mean)
        self.logit_std = float(logit_std)
        self.loss_exponent = float(loss_exponent)
        self.train_sigma_min = float(train_sigma_min)

    def _impl_trainstep(self, net, ema_net, solver, x, y, metadata=None):
        x_t, t, v_t, alpha, sigma = _fm_inputs(
            x, self.scheduler, self.lognorm_t, self.timeshift, self.logit_mean, self.logit_std
        )
        out = net(x_t, t, y)
        pred_type = _get_prediction_type(net)
        if pred_type == "v" and self.loss_exponent == 2.0:
            fm_loss = (self.loss_weight_fn(alpha, sigma) * (out - v_t) ** 2).mean()
        elif pred_type == "v":
            w_exp = sigma.float().clamp_min(self.train_sigma_min).pow(2.0 - self.loss_exponent)
            base_w = self.loss_weight_fn(alpha, sigma)
            fm_loss = (base_w * w_exp * (out.float() - v_t.float()) ** 2).mean()
        else:
            # Cap the weight only. The minimizer must remain the exact clean image.
            if self.loss_exponent == 0.0:
                w_exp = 1.0
            else:
                w_exp = sigma.float().clamp_min(self.train_sigma_min).pow(-self.loss_exponent)
            base_w = self.loss_weight_fn(alpha, sigma)
            fm_loss = (base_w * w_exp * (out.float() - x.float()) ** 2).mean()
        return {"fm_loss": fm_loss, "loss": fm_loss}


class RGTrainer(BaseTrainer):
    """Representation Guidance (arXiv:2610.12978v1) flow-matching trainer without external REPA.

    Supervises representation-dropped samples (r=0) and noisy samples (t <= rg_t_min) with plain
    flow-matching velocity v, and shifts the target for guided samples (t > rg_t_min, ~drop_r)
    after `rg_start_step` warm-up steps along `(rg_scale - 1) * sg(v_with_rep - v_without_rep)`.
    """

    def __init__(
        self,
        scheduler: BaseScheduler,
        loss_weight_fn: Callable = constant,
        lognorm_t: bool = True,
        timeshift: float = 1.0,
        null_condition_p: float = 0.1,
        rep_drop_p: float = 0.1,
        rg_scale: float = 1.4,
        rg_t_min: float = 0.3,
        rg_start_step: int = 50040,
        teacher_mode: str = "ema",
    ):
        super().__init__(null_condition_p=null_condition_p)
        if not (1.0 <= float(rg_scale) < 2.0):
            raise ValueError(f"rg_scale must lie in [1.0, 2.0) for convergence (got {rg_scale})")
        if not (0.0 <= float(rep_drop_p) < 1.0):
            raise ValueError(f"rep_drop_p must lie in [0.0, 1.0) (got {rep_drop_p})")
        if not (0.0 <= float(rg_t_min) <= 1.0):
            raise ValueError(f"rg_t_min must lie in [0.0, 1.0] (got {rg_t_min})")
        if int(rg_start_step) < 0:
            raise ValueError(f"rg_start_step must be non-negative (got {rg_start_step})")
        if teacher_mode not in ("ema", "online"):
            raise ValueError(f"Unsupported teacher_mode={teacher_mode!r} (expected 'ema' or 'online')")

        self.scheduler = scheduler
        self.loss_weight_fn = loss_weight_fn
        self.lognorm_t = bool(lognorm_t)
        self.timeshift = float(timeshift)
        self.rep_drop_p = float(rep_drop_p)
        self.rg_scale = float(rg_scale)
        self.rg_t_min = float(rg_t_min)
        self.rg_start_step = int(rg_start_step)
        self.teacher_mode = teacher_mode

    def is_rg_active(self, global_step: int) -> bool:
        return (self.rg_scale > 1.0) and (int(global_step) >= self.rg_start_step)

    def _impl_trainstep(self, net, ema_net, solver, x, y, metadata=None):
        if _get_prediction_type(net) != "v":
            raise NotImplementedError("RGTrainer requires prediction_type='v'")
        bsz = x.shape[0]
        if self.rep_drop_p > 0.0:
            drop_r = torch.rand((bsz,), device=x.device) < self.rep_drop_p
        else:
            drop_r = None

        x_t, t, v_t, alpha, sigma = _fm_inputs(x, self.scheduler, self.lognorm_t, self.timeshift)
        out = net(x_t, t, y, rep_drop_mask=drop_r)

        global_step = int((metadata or {}).get("global_step", 0))
        if self.is_rg_active(global_step):
            with torch.no_grad():
                if self.teacher_mode == "ema":
                    if ema_net is None:
                        raise RuntimeError("RGTrainer(teacher_mode='ema') requires ema_net")
                    delta_v = ema_net(x_t, t, y, rg_teacher=True)
                else:
                    v_without = net(x_t, t, y, decode_uncond_only=True)
                    delta_v = out.detach() - v_without

            rg_mask = t > self.rg_t_min
            if drop_r is not None:
                rg_mask = rg_mask & (~drop_r)
            shift = (self.rg_scale - 1.0) * delta_v.detach().to(dtype=v_t.dtype)
            v_target = v_t + torch.where(
                rg_mask.view(-1, 1, 1, 1),
                shift,
                torch.zeros((), device=v_t.device, dtype=v_t.dtype),
            )
        else:
            v_target = v_t

        rg_loss = (self.loss_weight_fn(alpha, sigma) * (out - v_target) ** 2).mean()
        return {"rg_loss": rg_loss, "loss": rg_loss}


class DINOv2(nn.Module):
    def __init__(
        self,
        model_name: str = "dinov2_vitb14",
        base_patch_size=16,
        local_repo_dir: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
    ):
        super().__init__()
        repo_dir = self._resolve_local_repo(local_repo_dir)
        ckpt_path = self._resolve_local_checkpoint(model_name, checkpoint_path)
        if repo_dir is not None and ckpt_path is not None:
            self.encoder = torch.hub.load(
                repo_dir,
                model_name,
                source="local",
                pretrained=False,
            )
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.encoder.load_state_dict(state_dict, strict=True)
        else:
            self.encoder = torch.hub.load(
                "facebookresearch/dinov2",
                model_name,
                trust_repo=True,
            )
        self.encoder = self.encoder.to(torch.bfloat16)
        self.pos_embed = copy.deepcopy(self.encoder.pos_embed)
        self.encoder.head = torch.nn.Identity()
        self.patch_size = self.encoder.patch_embed.patch_size
        self.precomputed_pos_embed = dict()
        self.base_patch_size = base_patch_size
        self.encoder.compile()

    @staticmethod
    def _resolve_local_repo(explicit_dir: Optional[str]) -> Optional[str]:
        pretrained_root = os.environ.get("PIXELDIT_PRETRAINED", "/mnt/fast-backup/panzihao/pretrained_models")
        torch_home = os.environ.get("TORCH_HOME") or ""
        candidates = [
            explicit_dir,
            os.environ.get("PIXELDIT_DINOV2_REPO"),
            os.path.join(pretrained_root, "torch_hub", "facebookresearch_dinov2"),
            os.path.join(torch_home, "hub", "facebookresearch_dinov2_main") if torch_home else None,
            os.path.join(torch_home, "facebookresearch_dinov2") if torch_home else None,
        ]
        for cand in candidates:
            if cand and os.path.isfile(os.path.join(cand, "hubconf.py")):
                return cand
        return None

    @staticmethod
    def _resolve_local_checkpoint(model_name: str, explicit_path: Optional[str]) -> Optional[str]:
        pretrained_root = os.environ.get("PIXELDIT_PRETRAINED", "/mnt/fast-backup/panzihao/pretrained_models")
        torch_home = os.environ.get("TORCH_HOME") or ""
        fname = f"{model_name}_pretrain.pth"
        candidates = [
            explicit_path,
            os.environ.get("PIXELDIT_DINOV2_CKPT"),
            os.path.join(pretrained_root, fname),
            os.path.join(pretrained_root, "torch_hub", "checkpoints", fname),
            os.path.join(pretrained_root, "checkpoints", fname),
            os.path.join(torch_home, "hub", "checkpoints", fname) if torch_home else None,
        ]
        for cand in candidates:
            if cand and os.path.isfile(cand):
                return cand
        return None

    @torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    def forward(self, x, resize=True):
        b, c, h, w = x.shape
        x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
        if resize:
            x = torch.nn.functional.interpolate(
                x,
                (int(14 * h / self.base_patch_size), int(14 * w / self.base_patch_size)),
                mode="bicubic",
            )
        feature = self.encoder.forward_features(x)["x_norm_patchtokens"]
        feature = feature.to(torch.bfloat16)
        return feature


class REPATrainer(BaseTrainer):
    def __init__(
        self,
        scheduler: BaseScheduler,
        loss_weight_fn: Callable = constant,
        feat_loss_weight: float = 0.5,
        lognorm_t: bool = False,
        timeshift: float = 1.0,
        encoder: Optional[nn.Module] = None,
        align_layer: int = 8,
        proj_denoiser_dim: int = 256,
        proj_hidden_dim: int = 256,
        proj_encoder_dim: int = 256,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.lognorm_t = lognorm_t
        self.scheduler = scheduler
        self.timeshift = timeshift
        self.loss_weight_fn = loss_weight_fn
        self.feat_loss_weight = feat_loss_weight
        self.align_layer = align_layer
        self.encoder = encoder
        no_grad(self.encoder)

        self.proj = nn.Sequential(
            nn.Sequential(
                nn.Linear(proj_denoiser_dim, proj_hidden_dim),
                nn.SiLU(),
                nn.Linear(proj_hidden_dim, proj_hidden_dim),
                nn.SiLU(),
                nn.Linear(proj_hidden_dim, proj_encoder_dim),
            )
        )

    def _impl_trainstep(self, net, ema_net, solver, x, y, metadata=None):
        raw_images = metadata["raw_image"]
        x_t, t, v_t, alpha, sigma = _fm_inputs(x, self.scheduler, self.lognorm_t, self.timeshift)

        src_feature = []

        def forward_hook(net, input, output):
            feature = output
            if isinstance(feature, tuple):
                feature = feature[0]
            src_feature.append(feature)

        handle = net.patch_blocks[self.align_layer - 1].register_forward_hook(forward_hook)

        out = net(x_t, t, y)
        src_feature = self.proj(src_feature[0])
        handle.remove()

        with torch.no_grad():
            dst_feature = self.encoder(raw_images)

        if dst_feature.shape[1] != src_feature.shape[1]:
            bsz, ls, ch = src_feature.shape
            ld = dst_feature.shape[1]
            hs = int(ls ** 0.5)
            hd = int(ld ** 0.5)
            src_spatial = src_feature.view(bsz, hs, hs, ch).permute(0, 3, 1, 2)
            if ld < ls:
                resized = torch.nn.functional.adaptive_avg_pool2d(src_spatial, (hd, hd))
            else:
                resized = torch.nn.functional.interpolate(src_spatial, size=(hd, hd), mode="bilinear", align_corners=False)
            src_feature = resized.permute(0, 2, 3, 1).reshape(bsz, ld, ch)

        cos_sim = torch.nn.functional.cosine_similarity(src_feature, dst_feature, dim=-1)
        cos_loss = 1 - cos_sim

        weight = self.loss_weight_fn(alpha, sigma)
        fm_loss = weight * (out - v_t) ** 2
        out = dict(
            fm_loss=fm_loss.mean(),
            cos_loss=cos_loss.mean(),
            loss=fm_loss.mean() + self.feat_loss_weight * cos_loss.mean(),
        )
        return out

    def state_dict(self, *args, destination=None, prefix="", keep_vars=False):
        return self.proj.state_dict(
            destination=destination,
            prefix=prefix + "proj.",
            keep_vars=keep_vars,
        )

