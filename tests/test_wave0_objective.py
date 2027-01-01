"""Wave 0/1 objective, sampler, checkpoint and PixelDiT-XL budget regression tests."""

import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "c2i"))
sys.path.insert(0, str(ROOT))

from pixdit_core.pixeldit_c2i import PixDiT  # noqa: E402
from src.diffusion import (  # noqa: E402
    EulerSampler, FMTrainer, FlowDPMSolverSampler, HeunSampler, LinearScheduler, RGTrainer,
    _fm_inputs, _get_prediction_type, simple_guidance_fn,
)
from src.lightning import LightningModel  # noqa: E402
from tools import compute_flops, eval_cfg_search  # noqa: E402

CONFIGS = ROOT / "c2i/configs"
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))]
TINY = dict(in_channels=3, hidden_size=32, num_groups=4, patch_size=2, pixel_hidden_size=8,
            patch_depth=2, pixel_depth=1, num_classes=10)


def _solver(cls=FlowDPMSolverSampler, steps=100, **kwargs):
    return cls(scheduler=LinearScheduler(), guidance_fn=simple_guidance_fn, num_steps=steps,
               guidance=3.25, guidance_interval_min=0.1, **kwargs)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mean,std", [(0.0, 1.0), (-0.8, 0.8)])
def test_fm_inputs_dropout_rng_and_legacy_loss(device, mean, std):
    x = torch.linspace(-1, 1, 64 * 12, device=device).reshape(64, 3, 2, 2)
    y = torch.arange(len(x), device=device)
    null = torch.full_like(y, 1000)
    scheduler = LinearScheduler()
    trainer = FMTrainer(scheduler, logit_mean=mean, logit_std=std)

    # Independent replay of the legacy draws. Only the transform of z may change.
    torch.manual_seed(5000)
    mask = torch.rand(len(x), device=device) < 0.1
    labels = torch.where(mask, null, y)
    z = torch.randn(len(x), device=device, dtype=torch.float32)
    base = z.sigmoid() if mean == 0 else (0.8 * z - 0.8).sigmoid()
    t = base / (base + (1 - base) * 1.0)
    noise = torch.randn_like(x)
    next_draw = torch.rand(8, device=device)
    alpha, sigma = t[:, None, None, None], (1 - t)[:, None, None, None]
    xt, v = alpha * x + noise * sigma, x - noise

    torch.manual_seed(5000)
    _, dropped, _ = trainer.preproprocess(x, y, null, None)
    assert torch.equal(dropped, labels)
    actual = _fm_inputs(x, scheduler, True, 1.0, mean, std)
    for got, ref in zip(actual, (xt, t, v, alpha, sigma), strict=True):
        assert torch.equal(got, ref)

    def net(noisy, time, classes):
        assert torch.equal(noisy, xt) and torch.equal(time, t) and torch.equal(classes, labels)
        return (noisy * 0.125).bfloat16()

    torch.manual_seed(5000)
    losses = trainer(net, None, None, x, y, null)
    assert torch.equal(losses["loss"], ((net(xt, t, labels) - v) ** 2).mean())
    assert losses["fm_loss"] is losses["loss"]
    assert torch.equal(torch.rand(8, device=device), next_draw)


@pytest.mark.parametrize("device", DEVICES)
def test_legacy_flow_trajectory_bitwise(device):
    def predict(x, t, y):
        return (x * 0.125 + (t - y)[:, None, None, None]).bfloat16()

    solver = _solver()
    noise = torch.linspace(-1, 1, 12, device=device).reshape(3, 1, 2, 2)
    y = torch.arange(3, device=device)
    null = torch.full_like(y, 3)
    result, xs, vs = solver(predict, noise, y, null, return_x_trajs=True, return_v_trajs=True)
    steps = torch.cat([torch.linspace(0, 0.99, 100), torch.ones(1)])
    steps = (steps / (steps + (1 - steps) * 1.0)).to(device)
    assert torch.equal(solver.timesteps.to(device), steps)
    x, prev = noise, None
    for i, (t, t_next) in enumerate(zip(steps[:-1], steps[1:])):
        assert torch.equal(xs[i], x)
        raw = predict(torch.cat([x, x]), t.repeat(2 * len(x)), torch.cat([null, y]))
        a, b = raw.chunk(2)
        v = a + (3.25 if 0.1 < t < 1.0 else 1.0) * (b - a)
        assert vs[i].dtype == raw.dtype and torch.equal(vs[i], v)
        dt = t_next - t
        x = x + v * dt if prev is None else x + dt * (1.5 * v - 0.5 * prev)
        prev = v
    assert torch.equal(result, x) and torch.equal(xs[-1], x)
    assert torch.equal(vs[-1], torch.zeros_like(x))


def _fixed_loss(x, out, t, *, pred="x", exponent=2.0, **kwargs):
    # Supply known times through the uniform path, leaving the real scheduler and targets intact.
    trainer = FMTrainer(LinearScheduler(), lognorm_t=False, null_condition_p=0.0,
                        loss_exponent=exponent, **kwargs)

    def net(xt, time, y):
        assert torch.equal(time, t)
        return out

    net.prediction_type = pred
    with patch("torch.rand", return_value=t):
        return trainer(net, None, None, x, None, None)["loss"]


def test_clean_loss_matches_velocity_and_alpha_zero_mse():
    t = torch.tensor([0.0, 0.25, 0.8, 0.95])
    sigma = (1 - t)[:, None, None, None]
    x = torch.linspace(-0.5, 0.5, 48).reshape(4, 3, 2, 2)
    out = (x + 0.125).bfloat16()
    torch.manual_seed(5000)
    noise = torch.randn_like(x)
    xt = t[:, None, None, None] * x + sigma * noise
    velocity_loss = (((out.float() - xt) / sigma - (x - noise)) ** 2).mean()
    torch.manual_seed(5000)
    loss = _fixed_loss(x, out, t)
    torch.testing.assert_close(loss, velocity_loss, rtol=0, atol=1e-5)
    assert torch.equal(_fixed_loss(x, out, t, exponent=0.0), ((out.float() - x) ** 2).mean())


def test_clean_loss_tail_unbiased_minimum_and_gradient_cap():
    t = torch.tensor([0.99])
    x = torch.full((1, 1, 1, 1), 0.375)
    for offset in (0.0, 1.0):
        out = (x + offset).requires_grad_()
        loss = _fixed_loss(x, out, t)
        loss.backward()
        if offset == 0.0:
            assert loss.item() == out.grad.item() == 0.0
        else:
            assert loss.item() == pytest.approx(400.0, abs=4e-5)
            assert out.grad.item() == pytest.approx(800.0, abs=8e-5)


@pytest.mark.parametrize("pred", ["v", "x"])
def test_nondefault_exponent_and_base_weight_fp32(pred):
    t = torch.tensor([0.25, 0.99])
    sigma = (1 - t)[:, None, None, None]
    x = torch.full((2, 1, 2, 2), 0.3)
    out = torch.full_like(x, 0.7, dtype=torch.bfloat16)
    torch.manual_seed(5000)
    target = x - torch.randn_like(x) if pred == "v" else x
    power = 0.5 if pred == "v" else -1.5
    expected = ((1 + sigma) * sigma.clamp_min(0.05).pow(power) * (out.float() - target) ** 2).mean()
    torch.manual_seed(5000)
    loss = _fixed_loss(x, out, t, pred=pred, exponent=1.5, loss_weight_fn=lambda a, s: 1 + s)
    assert loss.dtype == torch.float32 and torch.equal(loss, expected)


class _Oracle(nn.Module):
    prediction_type = "x"

    def forward(self, x, t, y):
        return x + (1 - t[:, None, None, None]) * y[:, None, None, None]


@pytest.mark.parametrize("device", DEVICES)
def test_flow_oracle_no_endpoint_bias(device):
    x = torch.zeros(2, 1, 2, 2, device=device)
    y = torch.ones(len(x), device=device)
    solver = _solver()
    assert solver.timeshift == 1.0 and solver.eval_sigma_min == 1e-6
    result, vs = solver(_Oracle(), x, y, y, return_v_trajs=True)
    assert all(v.dtype == torch.float32 for v in vs)
    torch.testing.assert_close(result, torch.ones_like(x), rtol=0, atol=1e-5)


@pytest.mark.parametrize("cls", [EulerSampler, HeunSampler, FlowDPMSolverSampler])
def test_cfg_converts_both_bf16_branches_before_guidance(cls):
    solver = _solver(cls, steps=8)
    x = torch.linspace(-1, 1, 24).reshape(2, 3, 2, 2)
    y = torch.tensor([0.1, 0.4])
    calls = []

    def predict(xt, t, labels):
        nonlocal raw, state, sigma
        state, sigma = xt, (1 - t)[:, None, None, None]
        raw = (xt * 0.9 + sigma * labels[:, None, None, None]).bfloat16()
        return raw

    def guide(out_v, g):
        calls.append(g)
        assert out_v.dtype == torch.float32
        assert torch.equal(out_v, (raw.float() - state.float()) / sigma)
        guided_v = simple_guidance_fn(out_v, g)
        ref = (simple_guidance_fn(raw.float(), g) - state[:2]) / sigma[:2]
        assert (guided_v - ref).abs().max() < 1e-4
        return guided_v

    raw = state = sigma = None
    predict.prediction_type = "x"
    solver.guidance_fn = guide
    result = solver(predict, x, y, torch.zeros_like(y))
    assert result.dtype == torch.float32
    assert calls == [1.0] + [3.25] * 7
    assert solver._to_velocity(raw, state, torch.ones(len(raw)), "v") is raw


@pytest.mark.parametrize("cls", [EulerSampler, HeunSampler, FlowDPMSolverSampler])
def test_x_sampling_fullgraph_and_guidance_intervals(cls):
    torch._dynamo.reset()
    args = (_Oracle(), torch.zeros(1, 1, 1, 1), torch.ones(1), torch.zeros(1))
    for shift in (1.0, 4.0):
        solver = _solver(cls, steps=4, timeshift=shift)
        compiled = torch.compile(solver, backend="eager", fullgraph=True)
        for start in (0.1, 0.6):
            solver.guidance_interval_min = start
            assert torch.equal(compiled(*args), solver(*args))


@pytest.mark.parametrize("pred,exponent", [("x", 2.0), ("x", 0.0), ("v", 1.0), ("v", 2.0)])
def test_objective_fullgraph_loss_and_gradient(pred, exponent):
    trainer = FMTrainer(LinearScheduler(), logit_mean=-0.8, logit_std=0.8, loss_exponent=exponent)
    net = _Oracle()
    net.prediction_type = pred
    x = torch.linspace(-1, 1, 24).reshape(2, 3, 2, 2).requires_grad_()
    y = torch.ones(len(x))

    def step(x):
        return trainer(net, None, None, x, y, torch.zeros_like(y))["loss"]

    torch.manual_seed(5000)
    loss = step(x)
    grad, = torch.autograd.grad(loss, x)
    torch.manual_seed(5000)
    compiled_loss = torch.compile(step, backend="aot_eager", fullgraph=True)(x)
    compiled_grad, = torch.autograd.grad(compiled_loss, x)
    assert torch.equal(loss, compiled_loss) and torch.equal(grad, compiled_grad)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("exponent", [2.0, 0.0])
def test_x_startup_gradients_by_global_step_two(device, exponent):
    torch.manual_seed(5000)
    model = PixDiT(**TINY, prediction_type="x").to(device)
    assert not model.final_layer.linear.weight.count_nonzero()
    assert not model.final_layer.linear.bias.count_nonzero()
    trainer = FMTrainer(LinearScheduler(), logit_mean=-0.8, logit_std=0.8, loss_exponent=exponent)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    x = torch.randn(4, 3, 8, 8, device=device)
    y = torch.arange(4, device=device)
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        trainer(model, None, None, x, y, torch.full_like(y, 10))["loss"].backward()
        # The zero output head opens first, then pixel AdaLN, then the patch path.
        for first_step, block in enumerate((model.final_layer, model.pixel_blocks, model.patch_blocks)):
            grads = torch.cat([p.grad.flatten() for p in block.parameters()])
            assert torch.isfinite(grads).all()
            assert bool(grads.count_nonzero()) == (step >= first_step)
        opt.step()


def test_prediction_type_does_not_change_parameters_or_raw_forward():
    torch.manual_seed(5000)
    legacy = PixDiT(**TINY)
    torch.manual_seed(5000)
    clean = PixDiT(**TINY, prediction_type="x")
    assert legacy.prediction_type == "v"
    torch.testing.assert_close(clean.state_dict(), legacy.state_dict(), rtol=0, atol=0)
    with torch.no_grad():
        legacy.final_layer.linear.weight.normal_()
        clean.load_state_dict(legacy.state_dict())
        args = (torch.randn(2, 3, 8, 8), torch.tensor([0.2, 0.8]), torch.arange(2))
        ref = legacy(*args)
        assert ref.count_nonzero() and torch.equal(clean(*args), ref)


def test_prediction_type_wrappers_rg_guard_and_invalid_arguments():
    net = SimpleNamespace(module=SimpleNamespace(_orig_mod=SimpleNamespace(prediction_type="x")))
    assert _get_prediction_type(net) == "x" and _get_prediction_type(nn.Identity()) == "v"
    with pytest.raises(NotImplementedError, match="prediction_type"):
        RGTrainer(LinearScheduler())._impl_trainstep(net, None, None, torch.ones(1), None)
    with pytest.raises(ValueError, match="prediction_type"):
        PixDiT(**TINY, prediction_type="epsilon")
    with pytest.raises(ValueError, match="prediction_type"):
        _get_prediction_type(SimpleNamespace(prediction_type="epsilon"))
    for invalid in (0.0, -1.0):
        with pytest.raises(ValueError, match="logit_std"):
            _fm_inputs(torch.ones(1), LinearScheduler(), True, 1.0, logit_std=invalid)
        with pytest.raises(ValueError, match="logit_std"):
            FMTrainer(LinearScheduler(), logit_std=invalid)
        with pytest.raises(ValueError, match="train_sigma_min"):
            FMTrainer(LinearScheduler(), train_sigma_min=invalid)
        with pytest.raises(ValueError, match="eval_sigma_min"):
            _solver(eval_sigma_min=invalid)


@pytest.mark.parametrize("original", [False, True])
def test_lightning_checkpoint_guard(original):
    model = LightningModel(10, PixDiT(**TINY, prediction_type="x"), eval_original_model=original)
    ckpt = {}
    model.on_save_checkpoint(ckpt)
    assert ckpt["prediction_type"] == "x"
    model.on_load_checkpoint(ckpt)
    model.on_load_checkpoint({})  # legacy checkpoints have no prediction_type
    with pytest.raises(ValueError, match="prediction_type mismatch"):
        model.on_load_checkpoint({"prediction_type": "v"})
    model.ema_denoiser.prediction_type = "v"
    with pytest.raises(ValueError, match="ema_denoiser"):
        model.on_save_checkpoint({})
    with pytest.raises(ValueError, match="ema_denoiser"):
        model.on_load_checkpoint(ckpt)


@pytest.mark.parametrize("compiled,step,passes", [(False, 4, 1), (True, 1, 1), (True, 4, 2)])
def test_ddp_resume_restores_startup_without_advancing_training(compiled, step, passes):
    torch.manual_seed(5000)
    model = LightningModel(10, PixDiT(**TINY, prediction_type="x"),
                           FMTrainer(LinearScheduler(), logit_mean=-0.8, logit_std=0.8))
    batch = (torch.randn(4, 3, 8, 8), torch.arange(4), {})
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    checkpoint = {}
    model.on_save_checkpoint(checkpoint)
    if compiled:
        model.denoiser.compile(backend="eager", fullgraph=True)
    wrapped = Mock(spec=nn.parallel.DistributedDataParallel, side_effect=model)
    model.trainer = SimpleNamespace(model=wrapped, training=True, global_step=step,
                                    precision_plugin=SimpleNamespace(train_step_context=nullcontext))
    model.on_load_checkpoint(checkpoint)
    model.on_train_start()
    rng = torch.get_rng_state()
    model.on_train_batch_start(batch, 0)
    model.on_train_batch_start(batch, 1)
    assert wrapped.call_count == passes
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(p.grad is None for p in model.parameters())
    torch.testing.assert_close(model.state_dict(), weights, rtol=0, atol=0)


@pytest.mark.parametrize("original", [False, True])
def test_eval_guard_single_load_and_fingerprint(tmp_path, monkeypatch, capsys, original):
    cfg = yaml.safe_load((CONFIGS / "pix256_xl_norepa_xpred_lnm08s08.yaml").read_text())
    cfg["model"]["denoiser"]["init_args"] = dict(TINY, prediction_type="x")
    cfg["model"]["diffusion_sampler"]["init_args"]["eval_sigma_min"] = 2e-6
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    ckpt = tmp_path / "last.ckpt"
    state = {"denoiser._orig_mod.w": torch.ones(1), "ema_denoiser.w": torch.zeros(1)}
    torch.save({"prediction_type": "v", "state_dict": state}, ckpt)
    argv = ["eval_cfg_search.py", "--config", str(path), "--ckpt", str(ckpt), "--cfg", "3.25",
            "--inception-weights", str(path), "--ref-stats", str(path)]
    if original:
        argv.append("--eval-original-model")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(eval_cfg_search, "_init_distributed", lambda: (torch.device("cpu"), 0, 1))
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda value: None)
    with patch("torch.load", wraps=torch.load) as load:
        with pytest.raises(ValueError, match="prediction_type mismatch"):
            eval_cfg_search.main()
        load.assert_called_once()
    assert eval_cfg_search._extract_model_state_dict(
        ckpt, prediction_type="v", use_ema=not original
    )["w"].item() == int(original)

    # Keep all input files identical to test the explicit fingerprint fields.
    def fingerprint(pred, floor):
        return eval_cfg_search.compute_eval_fingerprint(
            config_path=path, ckpt_path=ckpt, seed=5000, ref_stats_path=path, weights_path=path,
            eval_original_model=original, prediction_type=pred, eval_sigma_min=floor,
        )

    assert fingerprint("v", 1e-6) != fingerprint("x", 1e-6)
    assert fingerprint("x", 1e-6) != fingerprint("x", 2e-6)
    assert fingerprint("v", 1e-6) == fingerprint("v", 2e-6)
    argv.append("--print-fingerprint")
    with patch("torch.load", side_effect=AssertionError):
        eval_cfg_search.main()
    assert capsys.readouterr().out.strip() == fingerprint("x", 2e-6)


@pytest.mark.parametrize("name,pred,mean,std,exponent", [
    ("xpred_lnm08s08", "x", -0.8, 0.8, 2.0),
    ("xpred_ln00s10", "x", 0.0, 1.0, 2.0),
    ("vpred_lnm08s08", "v", -0.8, 0.8, 2.0),
    ("xpred_a0_lnm08s08", "x", -0.8, 0.8, 0.0),
])
def test_wave_config_and_exact_xl_budget(name, pred, mean, std, exponent):
    path = CONFIGS / f"pix256_xl_norepa_{name}.yaml"
    baseline = yaml.safe_load((CONFIGS / "pix256_xl_norepa.yaml").read_text())
    ref_grid = eval_cfg_search._instantiate(baseline["model"]["diffusion_sampler"]).timesteps
    # Use the production FLOP hooks on a full XL forward without allocating 3 GB of weights.
    with torch.device("meta"), torch.no_grad():
        model, mode, cfg = compute_flops.build_model(path)
        assert mode == "c2i" and model.prediction_type == pred
        assert sum(p.numel() for p in model.parameters()) == 797_383_203
        with compute_flops.FlopsCounter(model) as counter:
            model(torch.zeros(1, 3, 256, 256), torch.tensor([0.5]), torch.zeros(1, dtype=torch.long))
        assert counter.total == 311_194_255_360

    tag = f"pixeldit_c2i_fm_{name}_norepa_bs256"
    baseline["tags"]["exp"] = baseline["trainer"]["logger"]["init_args"]["name"] = tag
    baseline["model"]["denoiser"]["init_args"]["prediction_type"] = pred
    baseline["model"]["diffusion_trainer"]["init_args"].update(
        logit_mean=mean, logit_std=std, loss_exponent=exponent, train_sigma_min=0.05,
    )
    assert cfg == baseline
    assert cfg["seed_everything"] == cfg["data"]["seed"] == 5000 and cfg["per_run_seed"] is False
    assert cfg["trainer"]["max_steps"] == 400320
    trainer = eval_cfg_search._instantiate(cfg["model"]["diffusion_trainer"])
    sampler = eval_cfg_search._instantiate(cfg["model"]["diffusion_sampler"])
    assert type(trainer) is FMTrainer and trainer.lognorm_t
    assert (trainer.logit_mean, trainer.logit_std, trainer.loss_exponent) == (mean, std, exponent)
    assert isinstance(sampler, FlowDPMSolverSampler) and sampler.num_steps == 100
    assert trainer.timeshift == sampler.timeshift == 1.0 and sampler.eval_sigma_min == 1e-6
    assert torch.equal(sampler.timesteps, ref_grid)


def test_to_velocity_subtracts_bf16_timestep_in_fp32():
    solver = _solver()
    t_bf16 = torch.tensor([0.99], dtype=torch.bfloat16)
    x = torch.zeros(1, 1, 1, 1, dtype=torch.bfloat16)
    out = torch.ones(1, 1, 1, 1, dtype=torch.bfloat16)
    got = solver._to_velocity(out, x, t_bf16, "x")
    expected = (out.float() - x.float()) / (1.0 - t_bf16.float()).view(-1, 1, 1, 1)
    assert got.dtype == torch.float32 and torch.equal(got, expected)


def test_preempt_request_marker_flushes_atomic_checkpoint_with_workers(tmp_path):
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader, TensorDataset
    from src.utils import CheckpointHook

    class _TinyLit(pl.LightningModule):
        def __init__(self, exp_dir: Path):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4))
            self.exp_dir = exp_dir

        def training_step(self, batch, batch_idx):
            (x,) = batch
            if int(self.global_step) == 1:
                (self.exp_dir / CheckpointHook.PREEMPT_REQUEST_NAME).write_text("", encoding="utf-8")
            return ((x - self.w) ** 2).mean()

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    hook = CheckpointHook(
        every_n_train_steps=100,
        save_top_k=0,
        save_last=True,
        enable_version_counter=False,
        preempt_check_interval=2,
        write_completion_marker=True,
    )
    trainer = pl.Trainer(
        default_root_dir=str(tmp_path),
        accelerator="cpu",
        devices=1,
        max_steps=10,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[hook],
    )
    loader = DataLoader(TensorDataset(torch.ones(64, 4)), batch_size=4, num_workers=2)
    trainer.fit(_TinyLit(tmp_path), train_dataloaders=loader)
    assert hook.preempted is True
    assert trainer.global_step == 2
    assert (tmp_path / "last.ckpt").is_file()
    assert (tmp_path / CheckpointHook.PREEMPT_SENTINEL_NAME).is_file()
    assert not (tmp_path / CheckpointHook.PREEMPT_REQUEST_NAME).exists()
    assert not (tmp_path / CheckpointHook.COMPLETION_MARKER_NAME).exists()
