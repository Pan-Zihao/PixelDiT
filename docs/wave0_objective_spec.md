# Wave 0 / Wave 1 Objective Factorization Spec (PixelDiT-XL, Zero-REPA)

**Branch**: `feat/wave0-objective-factorization` (off `dev` `a94891f`)
**Scope**: Implement exact, zero-regression clean-image (`x`) prediction, configurable logit-normal time density (`logit_mean`, `logit_std`), configurable clean-image loss exponent (`loss_exponent`), unbiased FP32 training & inference conversions, and checkpoint `prediction_type` validation across `c2i` training and persistent `tools/eval_cfg_search.py` evaluation.

---

## 1. Non-Negotiable Invariants
1. **Bitwise Legacy Regression Parity**: For default legacy settings (`prediction_type="v"`, `logit_mean=0.0`, `logit_std=1.0`, `loss_exponent=2.0`, `timeshift=1.0`), forward output, RNG stream order/values, loss computation, and `FlowDPMSolverSampler` trajectories MUST remain **bitwise identical** to `dev` `a94891f`.
2. **Zero Parameter / Zero FLOP Overhead**: `PixDiT(prediction_type="x")` MUST retain the exact same architecture, initialization (`final_layer.linear` zero-init), parameter count (`797,383,203`), and forward FLOPs (`311.194 GFLOPs` at `256x256`).
3. **Zero Asymmetric Training Target Bias**: In `x`-prediction training, the clean target is ALWAYS exact `x` (`x_1`), NEVER a clipped-denominator velocity mismatch. `train_sigma_min` applies ONLY to the scalar loss weight.
4. **Zero Inference Endpoint Bias**: On `FlowDPMSolverSampler(num_steps=100, timeshift=1.0)`, `t_cur` spans `[0.00, 0.99]` so `sigma = 1 - t_cur >= 0.01`. Inference conversion `v = (x_hat - x_t) / max(sigma, eval_sigma_min)` MUST use `eval_sigma_min=1e-6` in FP32 (NEVER `0.05`, which biases the final 4 steps and induces a `2.4%` endpoint displacement error).
5. **Exact CFG Invariance & Precision Order**: Convert BOTH unconditional and conditional branches to velocity `v` in FP32 **before** `self.guidance_fn(out_v, g)`, preserving exact algebraic CFG invariance `G_g(T(a), T(b)) = T(G_g(a, b))` without BF16 reordering drift.
6. **Decoupled Train/Eval Timeshift**: `diffusion_trainer.timeshift` and `diffusion_sampler.timeshift` stay `1.0` and completely independent. `logit_mean` / `logit_std` affect training `p(t)` ONLY and NEVER leak into sampler `timesteps`.
7. **Zero-Drift Infra & Preemption Parity**: Zero `torch.compile` graph breaks, zero unnecessary host syncs, exact `DDP` gradient parity, and exact `SIGTERM(143)` atomic `last.ckpt` resume equivalence.

---

## 2. Exact Mathematical & Code Contract

### 2.1 `pixdit_core/pixeldit_c2i.py` (`PixDiT`)
- Add parameter `prediction_type: str = "v"` to `PixDiT.__init__`.
- Validate `prediction_type in ("v", "x")` (raise `ValueError` otherwise). Store `self.prediction_type = str(prediction_type)`.
- `PixDiT.forward(...)` remains untouched and ALWAYS returns raw `out` (`v_hat` for `"v"`, `x1_hat` for `"x"`).

### 2.2 `c2i/src/diffusion.py`
1. **Helper `_get_prediction_type(net) -> str`**:
   - Unwrap compiled/DDP wrappers cleanly via `orig = getattr(net, "_orig_mod", getattr(net, "module", net))` (looping while `_orig_mod` or `module` exists) and return `str(getattr(orig, "prediction_type", "v"))`.
   - Validate value in `("v", "x")`.

2. **Helper `_fm_inputs(x, scheduler, lognorm_t, timeshift, logit_mean=0.0, logit_std=1.0)`**:
   - Validate `logit_std > 0.0` (raise `ValueError` otherwise).
   - Preserve exact legacy RNG draw order: `BaseTrainer.preproprocess` (conditioning dropout) -> single FP32 `torch.randn((x.shape[0],), device=x.device, dtype=torch.float32)` -> `torch.randn_like(x)`.
   - When `lognorm_t=True`:
     - If `logit_mean == 0.0 and logit_std == 1.0`: `base_t = torch.randn((x.shape[0],), device=x.device, dtype=torch.float32).sigmoid()` (exact legacy expression!).
     - Else: `base_t = (torch.randn((x.shape[0],), device=x.device, dtype=torch.float32) * float(logit_std) + float(logit_mean)).sigmoid()`.
   - Apply `t = time_shift_fn(base_t, timeshift).to(x.dtype)`.
   - Return `(x_t, t, v_t, alpha, sigma)` (unchanged signature & semantics).

3. **`FMTrainer`**:
   - Add `__init__` args with backward-compatible defaults:
     - `logit_mean: float = 0.0`
     - `logit_std: float = 1.0`
     - `loss_exponent: float = 2.0`
     - `train_sigma_min: float = 0.05`
   - Validate `logit_std > 0.0`, `train_sigma_min > 0.0`.
   - In `_impl_trainstep(self, net, ema_net, solver, x, y, metadata=None)`:
     - Draw `(x_t, t, v_t, alpha, sigma) = _fm_inputs(x, self.scheduler, self.lognorm_t, self.timeshift, self.logit_mean, self.logit_std)`.
     - Call `out = net(x_t, t, y)`.
     - Resolve `pred_type = _get_prediction_type(net)`.
     - **Case 1 (`pred_type == "v"` and `self.loss_exponent == 2.0`)**:
       - Exact legacy path: `fm_loss = (self.loss_weight_fn(alpha, sigma) * (out - v_t) ** 2).mean()`.
     - **Case 2 (`pred_type == "v"` and `self.loss_exponent != 2.0`)**:
       - FP32 weighted velocity MSE matching `sigma^{-alpha} ||x_hat_v - x_1||^2 = sigma^{2 - alpha} ||v_hat - v*||^2`:
       - `w_exp = sigma.float().clamp_min(self.train_sigma_min).pow(2.0 - self.loss_exponent)`
       - `base_w = self.loss_weight_fn(alpha, sigma)`
       - `fm_loss = (base_w * w_exp * (out.float() - v_t.float()) ** 2).mean()`.
     - **Case 3 (`pred_type == "x"`)**:
       - Unbiased clean-image FP32 loss:
         $$L_{\text{train}} = \mathbb{E}\!\left[w_{\text{base}}(\alpha, \sigma) \cdot \max(\sigma, \epsilon_{\text{train}})^{-\alpha} \|\hat{x}_1 - x_1\|^2\right]$$
       - If `self.loss_exponent == 0.0`: `w_exp = 1.0`, else `w_exp = sigma.float().clamp_min(self.train_sigma_min).pow(-self.loss_exponent)`.
       - `base_w = self.loss_weight_fn(alpha, sigma)`
       - `fm_loss = (base_w * w_exp * (out.float() - x.float()) ** 2).mean()`.
       - Notice: at `loss_exponent == 2.0` and `train_sigma_min == 0.05`, this equals `(v_pred_clamped - v_target_clamped)^2` identically (exact JiT/PixelU unbiased weight cap), preventing `10^8` tail gradient explosions under `N(0, 1)` while preserving exact `x_1` minimum at every `t`.
     - Return `{"fm_loss": fm_loss, "loss": fm_loss}`.

4. **`RGTrainer`**:
   - Explicitly guard `_get_prediction_type(net) == "v"` (raise `NotImplementedError` if `"x"`) so RG cannot silently mis-consume `x`-outputs.

5. **`BaseSampler`, `EulerSampler`, `HeunSampler`, `FlowDPMSolverSampler`**:
   - Add `eval_sigma_min: float = 1e-6` to `BaseSampler.__init__` (validate `> 0.0`).
   - Helper method `_to_velocity(self, out: Tensor, x: Tensor, t: Tensor, pred_type: str) -> Tensor`:
     - If `pred_type == "v"`: return `out` (exact legacy identity).
     - If `pred_type == "x"`:
       - Compute in FP32: `sigma = self.scheduler.sigma(t).float().clamp_min(self.eval_sigma_min)`
       - Return `(out.float() - x.float()) / sigma` (FP32 tensor!).
   - In `FlowDPMSolverSampler.forward`, `EulerSampler._impl_sampling`, `HeunSampler._impl_sampling`:
     - Resolve `pred_type = _get_prediction_type(net)` once outside the step loop.
     - For `pred_type == "v"`: execute exact legacy `v = self.guidance_fn(out, g)` untouched.
     - For `pred_type == "x"`:
       ```python
       out_v = self._to_velocity(out, cfg_x, cfg_t, pred_type)
       v = self.guidance_fn(out_v, g).to(x.dtype)
       ```
     - Note: in `FlowDPMSolverSampler`, `x` is FP32 (matching `pred_dataset`), so `out_v`, `v`, and the Adams–Bashforth update remain full FP32 with zero BF16 CFG reordering drift.

### 2.3 Checkpoint Persistence & Evaluation Guard (`c2i/src/lightning.py` & `tools/eval_cfg_search.py`)
1. **`c2i/src/lightning.py`**:
   - In `on_save_checkpoint`: record `checkpoint["prediction_type"] = _get_prediction_type(self.denoiser)`.
   - In `on_load_checkpoint`: if `"prediction_type"` is in `checkpoint`, verify `str(checkpoint["prediction_type"]) == _get_prediction_type(self.denoiser)` (raise `ValueError` on mismatch!).
   - Check `eval_original_model` / `ema_denoiser` consistency as well (both share the same `prediction_type`).
2. **`tools/eval_cfg_search.py`**:
   - When loading `args.ckpt`, read raw checkpoint dict once (avoid double-load overhead if clean) and check `ckpt_pred_type = ckpt.get("prediction_type")`.
   - If `ckpt_pred_type is not None` and `str(ckpt_pred_type) != _get_prediction_type(denoiser)`, raise `ValueError` immediately with clear diagnostic message.
   - Include `prediction_type` (and sampler `eval_sigma_min` when `prediction_type == "x"`) in `compute_eval_fingerprint(...)` so eval results never collide across `v` and `x` configs.

---

## 3. Wave 0 & Wave 1 Experiment Configs (PixelDiT-XL, 80ep = 400,320 steps, `REPA=OFF`, `seed=5000`)

All four configs are identical to `c2i/configs/pix256_xl_norepa.yaml` except for `tags.exp`, `prediction_type`, and the 4 `FMTrainer` objective fields:

| Wave / Slot | Config File | `prediction_type` | `loss_exponent` | `logit_mean` | `logit_std` | `train_sigma_min` | Isolates |
|---|---|---|---:|---:|---:|---:|---|
| *Done Baseline* | `pix256_xl_norepa.yaml` | `v` | `2.0` | `0.0` | `1.0` | — | **`FID 6.1924 @ CFG 4.30`** |
| **Wave 0 / Slot 1** | `c2i/configs/pix256_xl_norepa_xpred_lnm08s08.yaml` | **`x`** | `2.0` | **`-0.8`** | **`0.8`** | `0.05` | Known-good `x`-pred + shifted `p(t)` corner |
| **Wave 1 / Slot 2** | `c2i/configs/pix256_xl_norepa_xpred_ln00s10.yaml` | **`x`** | `2.0` | `0.0` | `1.0` | `0.05` | `v -> x` parameterization (with unbiased `train_sigma_min=0.05` tail weight cap on `t>0.95`) |
| **Wave 1 / Slot 3** | `c2i/configs/pix256_xl_norepa_vpred_lnm08s08.yaml` | `v` | `2.0` | **`-0.8`** | **`0.8`** | — | Pure `p(t)` shift (`N(0,1) -> N(-0.8, 0.8^2)`) |
| **Wave 1 / Slot 4** | `c2i/configs/pix256_xl_norepa_xpred_a0_lnm08s08.yaml` | **`x`** | **`0.0`** | **`-0.8`** | **`0.8`** | `0.05` | Pure Probe-C `(1-t)^2` weighting (`alpha: 2 -> 0`) |

---

## 4. Mandatory Test & Local Gate Suite (`tests/test_wave0_objective.py`)
1. **Bitwise Legacy `v`-pred Regression**: exact equality of `_fm_inputs`, `FMTrainer` loss, and `FlowDPMSolverSampler` trajectory against the legacy formulas (`logit_mean=0.0, logit_std=1.0, loss_exponent=2.0`).
2. **RNG Ordering & Determinism**: verify `logit_mean=-0.8, logit_std=0.8` draws the exact same dropout mask and noise tensor `randn_like(x)` as legacy when seeded identically, with only `base_t` transformed via `sigmoid(0.8*z - 0.8)`.
3. **Unbiased `x`-pred Loss Math & Tail Stability**:
   - At `t <= 0.95`, `FMTrainer(x, alpha=2, train_sigma_min=0.05)` matches `(v_pred - v_target)^2` to FP32 precision (`<= 1e-5`).
   - At `t = 0.99`, `FMTrainer` loss reaches **exact zero** at `out == x_1` (proving zero asymmetric target bias!) and bounded gradient (`weight == 400.0`).
   - At `alpha=0`, loss equals unweighted `MSE(out, x_1)` exactly.
4. **Exact FP32 Inference Conversion & CFG Invariance**:
   - Constant-velocity synthetic oracle `x_hat(x_t, t) = x_t + (1 - t) * c` integrated via `FlowDPMSolverSampler(num_steps=100, timeshift=1.0)` reaches exact final displacement `1.000000` (tol `1e-5`), verifying zero endpoint clip bias.
   - Verify `G_g(T(a), T(b)) == T(G_g(a, b))` in FP32 to `< 1e-4` AND verify sampler `timesteps` are bitwise unchanged when trainer `logit_mean/logit_std` change.
5. **Multi-Step Startup Connectivity (Zero-Init Final Layer)**: verify finite nonzero gradients flow into `patch_blocks`, `pixel_blocks`, and `final_layer` by step 2 under `x`-pred (`alpha=2` and `alpha=0`).
6. **Checkpoint `prediction_type` Guard & Wrapper Unwrapping**: verify `_get_prediction_type` unwraps mock `_orig_mod` / `module`; verify `LightningModel.on_load_checkpoint` and `eval_cfg_search.py` raise `ValueError` on `x` vs `v` mismatch, and verify `compute_eval_fingerprint` differs between `v` and `x`.
7. **Config Validation & Budget Parity**: validate all 4 Wave 0/1 YAMLs instantiate cleanly, enforce `REPA=OFF`, `seed=5000`, `max_steps=400320`, `sampler.timeshift=1.0`, and confirm `797,383,203` params / `311.194 GFLOPs`.
