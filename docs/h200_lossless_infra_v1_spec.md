# PixelDiT-XL/16 ImageNet-256 — H200 Lossless Infra & GPU Utilization Optimization Spec (`v1`)

**Branch**: `feat/h200-lossless-infra-v1`  
**Target Hardware**: `8 × NVIDIA L20X (H200-141GB, Hopper SM90, 989 TFLOPs BF16, 4.8 TB/s HBM3e)` (`pailitao_aigc_l20z_subdomain`)  
**Target Benchmark**: PixelDiT-XL/16 (`797,383,203` params, `311.194 GFLOPs/sample` fwd) on ImageNet 256×256, global batch size `256 = 8 × 32`, `80 epochs = 400,320 steps`, `precision: bf16-mixed`, **non-REPA Flow Matching** (per user directive: skip all DINOv2 optimization; retain `REPATrainer`/`DINOv2` backward compatibility untouched), plus 50K ADM evaluation with `FlowDPMSolverSampler` (100 steps, CFG=3.25, interval `[0.1, 1.0]`).

---

## 1. Non-Negotiable Zero-Drift & Compatibility Contract (§2B)
1. **Tier-A (Bitwise / Mathematically Identical)**: `0.0` forward/loss/endpoint drift, exact gradient identity.
2. **Tier-B (Fused-Kernel / Compiler Lossless)**: BF16 1-ULP / `max_abs_diff <= 1e-4`, `grad_cos >= 0.99999`, verified zero multi-step training & eval drift on non-zero weights (do NOT test only on zero-initialized `final_layer` / `adaLN_modulation`!).
3. **Strict Model & Protocol Invariants**:
   - Exact `state_dict` key-set equality (`set(old_keys) == set(new_keys)`) on `PixDiT` (`denoiser` & `ema_denoiser`) — **no new persistent buffers**.
   - Exact `RMSNorm` (`weight * hidden_states.to(input_dtype)`), `PixelTokenEmbedder` (`inputs.dtype`), and `FlowDPMSolverSampler` (`u + g * (c - u)` for all 100 steps) arithmetic preserved.
   - Exact global batch size `256 = 8 × 32`, FP32 master weights, FP32 AdamW states, FP32 EMA weights, FP32 DDP AllReduce.
   - `pred_num_workers = 1` frozen for deterministic `RandomNDataset` seed sequence (`--per_run_seed=false --seed_everything=5000`).
4. **Explicitly Cut / Out of Scope (Anti-Patchwork)**:
   - No DINOv2 optimization (upcoming research does not use REPA).
   - No `SimpleEMA` `lerp_` replacement (differs on 19,089/65,536 FP32 values).
   - No skipping unconditional CFG half at `guidance == 1.0` (differs in BF16 up to `0.015625`).
   - No persistent BF16 linear-weight inference cache (`S4`: ~0.6% ROI with lifecycle bloat).
   - No `torch.compile(mode="max-autotune-no-cudagraphs")` (preemption compile-time hazard).
   - No `return_align_layer` on `PixDiT.forward`, no K/V `.contiguous()` removal, no custom `worker_init_fn` (would break Lightning `pl_worker_init_function` seeding).
   - No BF16/FP8 AllReduce or precision downgrade.

---

## 2. Cohesive Specification of Changes

### 2.1 Non-REPA `FMTrainer` & Production Config (`T0`)
- **`c2i/src/diffusion.py`**:
  - Add `FMTrainer(BaseTrainer)` with constructor `(scheduler: BaseScheduler, loss_weight_fn: Callable = constant, lognorm_t: bool = True, timeshift: float = 1.0, null_condition_p: float = 0.1)`.
  - `_impl_trainstep(self, net, ema_net, solver, x, y, metadata=None)` reproduces the exact flow-matching math and RNG order (`conditioning dropout in BaseTrainer.__call__ -> base_t -> noise`) of `REPATrainer`:
    - `base_t = torch.randn((batch_size,), device=x.device, dtype=torch.float32).sigmoid()` (if `lognorm_t`) else `torch.rand(...)`
    - `t = time_shift_fn(base_t, self.timeshift).to(x.dtype)`
    - `noise = torch.randn_like(x)`
    - `alpha, dalpha, sigma, dsigma = scheduler.{alpha,dalpha,sigma,dsigma}(t)`
    - `x_t = alpha * x + noise * sigma`, `v_t = dalpha * x + dsigma * noise`
    - `out = net(x_t, t, y)`
    - `fm_loss = (self.loss_weight_fn(alpha, sigma) * (out - v_t) ** 2).mean()`
    - Return `{"fm_loss": fm_loss, "loss": fm_loss}`.
  - `FMTrainer` registers ZERO parameters and ZERO buffers (`state_dict` empty).
  - Hygiene fix in `REPATrainer.state_dict`: `return self.proj.state_dict(destination=destination, prefix=prefix + "proj.", keep_vars=keep_vars)`.
- **`c2i/configs/pix256_xl_norepa.yaml`** (new primary ablation config):
  - `seed_everything: 5000`, `per_run_seed: true`, `auto_resume: true`.
  - `trainer`: `accelerator: gpu`, `devices: 8`, `num_nodes: 1`, `precision: bf16-mixed`, `max_steps: 400320`, `gradient_clip_val: 1.0`, `gradient_clip_algorithm: norm`, `log_every_n_steps: 50`, `use_distributed_sampler: false`, `strategy: {class_path: lightning.pytorch.strategies.DDPStrategy, init_args: {bucket_cap_mb: 64, gradient_as_bucket_view: true, find_unused_parameters: false}}`.
  - `model`: `enable_profiling: false`, `log_grad_norm: false`, `denoiser: PixDiT(in_channels=3, patch_size=16, num_groups=16, hidden_size=1152, patch_depth=26, pixel_depth=4, num_classes=1000, pixel_hidden_size=16, pit_adaln_post_modulation=false)`, `diffusion_trainer: FMTrainer(...)`, `diffusion_sampler: FlowDPMSolverSampler(100 steps, guidance=3.25, interval=[0.1, 1.0], ...)`, `ema_tracker: SimpleEMA(decay=0.9999)`, `optimizer: torch.optim.AdamW(lr=1e-4, weight_decay=0.0, fused=True)`.
  - `data`: `train_dataset: CustomINH5Dataset(data_dir=/mnt/fast-backup/panzihao/data/imagenet/irepa_memmap, return_uint8=true)`, `eval_dataset` / `pred_dataset: ClassLabelRandomNDataset(1000, 50000, [3, 256, 256])`, `seed: 5000`, `train_batch_size: 32`, `train_num_workers: 8`, `train_prefetch_factor: 4`, `eval_batch_size: 128`, `eval_num_workers: 1`, `pred_batch_size: 128`, `pred_num_workers: 1`.
- **`c2i/configs/pix256_xl.yaml`**: flip `enable_profiling: false` (leave REPA architecture & dataset defaults backward-compatible).

### 2.2 Eliminate Synchronous Profiling & Per-Step Host Syncs (`T1`, Tier-A `0.0`)
- **`c2i/src/lightning.py`**:
  - `training_step`: change `self.log_dict(loss, prog_bar=True, on_step=True, sync_dist=False)` to `self.log_dict(loss, on_step=True, on_epoch=False, prog_bar=False, sync_dist=False)` (eliminates 3 `.item()` syncs/step from progress bar scalarization; logger still logs at `log_every_n_steps: 50`).
  - `on_before_optimizer_step`:
    - First call `self.ema_tracker.wait_on_current_stream()` if `self.ema_tracker is not None` (see §2.5).
    - Log `train/lr` and `train/ema_decay` ONLY on scheduled log steps (`(self.global_step + 1) % max(1, self.trainer.log_every_n_steps) == 0` or `self.global_step == 0`) so Lightning does not construct device scalar tensors for Python floats on every step.
    - When `self.log_grad_norm` is `True`, log the norm tensor returned by `configure_gradient_clipping` (unifying grad-norm computation without a second pass or `.item()` sync; keep fallback if clipping is disabled).
  - `LabelConditioner`:
    - Maintain a plain runtime dict `self._null_scalar_cache: Dict[torch.device, torch.Tensor] = {}` (NO registered buffers -> zero DDP broadcast & zero `state_dict` keys).
    - `_get_target_device()` uses `torch.device("cuda", torch.cuda.current_device())` if CUDA is available else CPU (or `y.device` if `y` is already a CUDA tensor).
    - `_impl_condition(y, metadata)`: if `isinstance(y, torch.Tensor)`, return `y.to(device=dev, dtype=torch.long, non_blocking=True)` (zero-copy when already CUDA long!); else `torch.as_tensor(y, dtype=torch.long).to(device=dev, non_blocking=True)`.
    - `_impl_uncondition(y, metadata)`: fetch cached 0-D scalar tensor `self._null_scalar_cache[dev] = torch.tensor(self.null_condition, dtype=torch.long, device=dev)` and return `null_scalar.expand(bsz)` — O(1), zero allocation, **safe for any batch size including tail batches (`10`, `106`, `32`, `128`)**.

### 2.3 DDP Partitioning & Bucket Views (`T2`, Tier-B)
- Use `DDPStrategy(bucket_cap_mb=64, gradient_as_bucket_view=True, find_unused_parameters=False)` in `pix256_xl_norepa.yaml` while keeping `torch._dynamo.config.optimize_ddp = True`.
- Reduces `DDPOptimizer` FX graph partitions from `88 -> 32` (aligning with the 26 × `91.17 MiB` Patch-DiT blocks), eliminates gradient-to-bucket `copy_` traffic, and preserves full backward/NCCL overlap.
- Stage-4 real `8×H200` sweep over `bucket_cap_mb ∈ {25, 64, 90, 128}` confirms the optimal production value on 8-way NVLink.

### 2.4 `AdamW(fused=True)` + Lightning 2.5 BF16 Gradient Clipping (`T3`, Tier-B)
- **`c2i/src/lightning.py`**: override `configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None) -> None`:
  - Resolve `val = gradient_clip_val if gradient_clip_val is not None else (self.trainer.gradient_clip_val or 0.0)`; if `val <= 0`, return early.
  - Resolve `algorithm = (gradient_clip_algorithm or self.trainer.gradient_clip_algorithm or "norm").lower()`.
  - Check `fused = any(g.get("fused", False) for g in optimizer.param_groups)`.
  - When `fused and self.trainer.precision == "bf16-mixed"`:
    - Assert `getattr(self.trainer.precision_plugin, "scaler", None) is None` (never bypass FP16 GradScaler!).
    - Extract `params = list(self.trainer.precision_plugin.main_params(optimizer))`.
    - For `algorithm == "norm"`: `total_norm = torch.nn.utils.clip_grad_norm_(params, val)` (stash `self._last_grad_norm = total_norm` for optional `log_grad_norm=True`).
    - For `algorithm == "value"`: `torch.nn.utils.clip_grad_value_(params, val)`.
    - Otherwise raise `ValueError(f"Unsupported gradient_clip_algorithm: {algorithm}")`.
    - Return directly (do NOT call `super().configure_gradient_clipping`, which routes back into Lightning 2.5 `MixedPrecision.clip_gradients` and raises!).
  - Otherwise delegate to `super().configure_gradient_clipping(optimizer, gradient_clip_val, gradient_clip_algorithm)`.
- **Lineage Policy**: `fused=True` checkpoints keep FP32 `state["step"]` on CUDA (`fused=False -> fused=True` forward load works cleanly; reverse `fused=True -> fused=False` is explicitly documented as unsupported without manual state migration). Same-mode `fused=True` resume is strictly verified in Stage 3.

### 2.5 `SimpleEMA` Rank-Local Lazy Stream & Two-Way Synchronization (`T4`, Tier-A `0.0` + Bug Fix)
- **`c2i/src/utils.py` (`SimpleEMA`)**:
  - `__init__(decay=0.9999, every_n_steps=1)`: initialize `self._stream = None`, `self._done_event = None` (**NO** CUDA calls at instantiation time -> fixes 8-rank `cuda:0` context bug!).
  - `setup_models(net, ema_net)`:
    - Pair trainable params `(param, ema_param)`, assert `len(self.ema_params) > 0` and `self.ema_params[0].dtype == torch.float32` (moved out of hot path!).
    - Create `self._stream = torch.cuda.Stream(device=dev)` and `self._done_event = torch.cuda.Event()` on `dev = self.net_params[0].device` when `dev.type == "cuda"` (CPU fallback cleanly sets both `None`).
    - Do NOT reset `self.previous_step` if restored via `load_state_dict`.
  - `ema_step()`:
    - Preserve exact two-step arithmetic: `torch._foreach_mul_(self.ema_params, self.decay)` followed by `torch._foreach_add_(self.ema_params, self.net_params, alpha=(1.0 - self.decay))`.
    - When `self._stream is not None`: `self._stream.wait_stream(torch.cuda.current_stream(self._stream.device))`, execute inside `with torch.cuda.stream(self._stream):`, then `self._done_event.record(self._stream)`.
  - `wait_on_current_stream()` (device-side non-blocking fence): if `self._done_event is not None`, `torch.cuda.current_stream(self._stream.device).wait_event(self._done_event)`. Invoked at the start of `LightningModel.on_before_optimizer_step` so EMA finishes reading `net_params` before `optimizer.step()` mutates them, retaining 100% overlap across the entire next forward+backward!
  - `synchronize()` (host fence): if `self._stream is not None`, `self._stream.synchronize()`. Invoked at the start of `LightningModel.state_dict()`, `on_validation_start()`, `on_predict_start()`, and `on_train_end()` (and `on_exception()`).
  - `state_dict()` / `load_state_dict()`: include `previous_step` (with backward-compatible `.get("previous_step", 0)` fallback).
- **`c2i/src/utils.py` (`CheckpointHook`)**:
  - In `on_save_checkpoint`: strip non-EMA callbacks (`ModelCheckpoint`, `CheckpointHook`, `SaveImagesHook`) so `ModelCheckpoint`'s `save_top_k=-1` resume semantics remain untouched, while **preserving `SimpleEMA` entries** in `checkpoint["callbacks"]`!

### 2.6 DataLoader Zero-Deepcopy & Exact `uint8` GPU Transport (`T5`, Tier-A `0.0`)
- **`c2i/src/data.py`**:
  - Remove `copy.deepcopy(batch)` from `collate_fn`, `eval_collate_fn`, and `mirco_batch_collate_fn`.
  - In `collate_fn` / `mirco_batch_collate_fn`: when all labels `y` are scalar ints (`int` / `np.integer`), collate `y = torch.tensor(y, dtype=torch.long)` (otherwise preserve tuple).
  - In `SaveImagesHook.save_image`: use `metadata.get("save_fn", None)` instead of mutating `metadata.pop("save_fn", None)`.
  - Add `return_uint8: bool = False` consistently across `_uint8_chw_to_sample`, `MemmapImageNetDataset`, `ArrowImageNetDataset`, `CustomINH5Dataset` (propagated to all delegates), and `ImageFolderDataset`:
    - Default `return_uint8=False` preserves 100% legacy behavior `(normalized_fp32, int(target), {"raw_image": raw_fp32, "class": int(target)})`.
    - When `return_uint8=True`: returns `(torch.from_numpy(image_chw), int(target), {"class": int(target)})` — single contiguous `uint8` `[3, H, W]` tensor (`6 MiB/batch` vs `48 MiB/batch`, **8× reduction**), preserving identical CPU `random_flip` RNG consumption!
  - In `DataModule`: add `pin_memory=True` on `val_dataloader()` and `predict_dataloader()`; do **NOT** set a custom `worker_init_fn` (preserves Lightning's `pl_worker_init_function` seeding!).
- **`c2i/src/lightning.py` (`LightningModel.on_after_batch_transfer`)**:
  - Implement GPU-side conversion in ONE explicit place (`LightningModel.on_after_batch_transfer`, NEVER compiled):
    - Cache 0-D FP32 `torch.tensor(255.0, dtype=torch.float32, device=x.device)` in plain runtime dict `self._scale_255_cache` (no registered buffer -> zero DDP broadcast & zero `state_dict` keys).
    - If `x.dtype == torch.uint8`:
      - Require training mode (`if not (self.trainer and self.trainer.training): raise ValueError(...)` or assert explicitly when invoked in train/unit test).
      - Compute `raw = torch.div(x.float(), scale_255)` (proven `0.0` bitwise identical across all 256 byte values against CPU `u8.float() / 255.0`!) and `x = (raw - 0.5) / 0.5` (`0.0` bitwise identical!).
      - Attach `metadata = dict(metadata, raw_image=raw)` ONLY when `isinstance(self.diffusion_trainer, REPATrainer)`.
    - Else assert `torch.is_floating_point(x)` and return `(x, y, metadata)` unchanged.

### 2.7 Core `PixDiT` Kernel & Layout Optimizations (`T6`, Tier-A/B — Speeds Up Both Training & 50K Sampling)
- **`pixdit_core/modules.py` & `pixdit_core/pixeldit_c2i.py`**:
  - **T6(a) — Real-Arithmetic Pairwise RoPE (Tier-B)**:
    - Precompute real contiguous FP32 `(cos, sin)` tensors directly from existing `precompute_freqs_cis_2d` / `self._rope_fn` via `cs = torch.view_as_real(freqs_cis)` -> `cos = cs[..., 0][None, :, None, :].contiguous()`, `sin = cs[..., 1][None, :, None, :].contiguous()`, cached per `(height, width, device)` in the existing runtime `_pos_cache` / `precompute_pos` dicts (ZERO new persistent buffers -> `set(state_dict)` 100% identical!).
    - Update `apply_rotary_emb(xq, xk, freqs_cis)`:
      - Accept either `(cos, sin)` tuple of FP32 tensors OR legacy complex `torch.Tensor` (extracting real/imag transparently so `pixeldit_t2i.py` and external callers remain 100% compatible!).
      - Rotate consecutive channel pairs in FP32: `qf = xq.float().reshape(*xq.shape[:-1], -1, 2); q0, q1 = qf.unbind(-1); q_out = torch.stack((q0 * cos - q1 * sin, q0 * sin + q1 * cos), dim=-1).flatten(3)` (and identically for `xk`), then `.type_as(xq), .type_as(xk)`.
      - Eliminates `Torchinductor does not support code generation for complex operators` across all 30 attention blocks!
  - **T6(b) — Exact Non-Overlapping `view/permute` Replacing `F.unfold` & `F.fold` (Tier-A `0.0`)**:
    - Patch extraction (`PixDiT.forward`):
      `Hs, Ws, p = H // self.patch_size, W // self.patch_size, self.patch_size`
      `x_patches = x.reshape(B, C_in, Hs, p, Ws, p).permute(0, 1, 3, 5, 2, 4).contiguous().view(B, C_in * p * p, Hs * Ws).transpose(1, 2)`
      (exact bitwise-identical values AND exact strides of `F.unfold(...).transpose(1, 2)`!).
    - Patch reconstruction (`PixDiT.forward`):
      `x_img = x_pixels.reshape(B, Hs, Ws, p, p, C_out).permute(0, 5, 1, 3, 2, 4).contiguous().view(B, C_out, H, W)`
      (exact bitwise-identical forward & backward!).
  - Preserve `RMSNorm` (`self.weight * hidden_states.to(input_dtype)`) and `PixelTokenEmbedder` (`inputs.dtype`) verbatim.
- **T7 (Stage-4 H200 Benchmark Gate Only)**: compare automatic SDPA vs `SDPBackend.CUDNN_ATTENTION` on real H200; adopt ONLY if both parity and wall-time speedup are positive.

### 2.8 `FlowDPMSolverSampler` Lossless 50K Eval Acceleration (`S1`, `S2`, `S3`)
- **`c2i/src/diffusion.py` (`FlowDPMSolverSampler`)**:
  - **S1 (Tier-A `0.0`)**: Override `forward` (keeping `@torch.autocast("cuda", dtype=torch.bfloat16)`) or pass `record_x_trajs=return_x_trajs, record_v_trajs=return_v_trajs` into `_impl_sampling_impl`:
    - When both flags are `False` (default `predict_step`), keep ONLY `x`, `v`, `v_prev` — ZERO `x_trajs` / `v_trajs` list accumulation, ZERO terminal `zeros_like(x)`! Frees `~3.56–14.25+ GiB` VRAM!
    - When either flag is `True`, preserve exact original lists (`x_trajs` starting with `noise`, `v_trajs` ending with `torch.zeros_like(x)`).
  - **S2 (Tier-A `0.0`)**: Precompute host-side per-step guidance schedule using exact tensor-dtype comparison:
    ```python
    steps_cpu = self.timesteps.to(device="cpu", dtype=noise.dtype)
    in_interval = (
        (steps_cpu[:-1] > self.guidance_interval_min)
        & (steps_cpu[:-1] < self.guidance_interval_max)
    ).tolist()
    ```
    supporting both scalar `float` and per-step `List[float]` `self.guidance` cleanly! Eliminates 200 GPU->CPU `.item()` syncs per batch while preserving exact doubled CFG batch and `simple_guidance_fn(out, 1.0)` on every step!
  - **S3 (`pred_batch_size: 128`, `pred_num_workers: 1`, `pin_memory: true`)**: configured in `pix256_xl_norepa.yaml` (and `eval_batch_size: 128, eval_num_workers: 1`). Keep `--return_predictions=false` supported in `cluster/jobs/launch_c2i.sh` for `predict`.

### 2.9 Production Snapshot Launch, Env Hygiene & Preemption Auto-Resume (`P1`, `P2`, `P3`)
- **`cluster/common.sh` (`P1` + `P2`)**:
  - Relax `pixeldit_require_snapshot` `$PWD` check to `[[ "$PWD" == "$PIXELDIT_ROOT" || "$PWD" == "$PIXELDIT_ROOT/"* ]]` (fixes BOTH `launch_c2i.sh` AND `launch_t2i.sh` cleanly!).
  - Replace deprecated `PYTORCH_CUDA_ALLOC_CONF` with `export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}}"; unset PYTORCH_CUDA_ALLOC_CONF` and remove deprecated `TORCH_NCCL_AVOID_RECORD_STREAMS`.
- **`cluster/jobs/launch_c2i.sh` & `cluster/ctl.sh` (`P1`)**:
  - Launch `pixeldit_torchrun "$PIXELDIT_ROOT/c2i/main.py" ...` cleanly from `$PIXELDIT_ROOT` with `PYTHONPATH="$PIXELDIT_ROOT:$PIXELDIT_ROOT/c2i"`.
  - Pass writable `--trainer.logger.init_args.save_dir="$RUN_DIR"` on `fit` (when logger is not disabled) and `--return_predictions=false` on `predict` so nothing writes into read-only `$OUT/_code` and Lightning does not duplicate 50K predictions in RAM.
  - In `cluster/ctl.sh` `launch-c2i`: set `oss_dinov2=1` ONLY when the chosen config references `DINOv2` or `REPATrainer` (`oss_dinov2=0` for `pix256_xl_norepa.yaml`!).
  - In `c2i/main.py`: pass `save_to_log_dir=False` on `ReWriteRootSaveConfigCallback` (stops duplicate write attempts to read-only log dir).
- **Exact Deterministic Preemption Auto-Resume (`P3`)**:
  - **`c2i/src/data.py`**: implement `ResumableDistributedSampler` (subclass of `DistributedSampler` supporting `set_resume_offset(sample_offset)` for one-use mid-epoch resume while preserving full logical epoch length) and a lightweight `ResumableTrainDataLoader` wrapper exposing `state_dict()` / `load_state_dict()` (`seed`, `epoch`, `consumed_batches`, `batch_size`, `world_size`) + dedicated isolated `torch.Generator` for loader iteration (so DataLoader iteration never perturbs model RNG!). Update `DataModule.state_dict()` / `load_state_dict()` to track committed `consumed_batches` from `trainer.global_step` cleanly!
  - **`c2i/src/lightning.py`**: implement `on_save_checkpoint` / `on_load_checkpoint` per-rank RNG state capture & restoration (Python `random`, NumPy, Torch CPU, rank-local CUDA RNG states gathered across ranks on save and restored per-rank on load!) so uninterrupted vs interrupted+resumed runs match **bitwise** across mid-epoch and epoch-boundary restarts!
  - **`c2i/main.py`**: update `find_latest_checkpoint()` to read `global_step` from `last.ckpt` as well as numbered `epoch=*-step=*.ckpt` files and pick the valid checkpoint with the highest verified `global_step`!

---

## 3. Stage-3 Local Multi-GPU Dual Acceptance Gates (`tests/test_infra_v1.py`)
1. **Zero-Drift Parity Gates (on non-zero initialized weights!)**:
   - `FMTrainer` vs `REPATrainer` FM branch: `0.0` bitwise identical loss, all denoiser grads, and post-step RNG state.
   - `uint8` GPU conversion across all 256 byte values: `torch.equal == True` (`0.0` diff) vs CPU `u8.float() / 255.0` and `(raw - 0.5) / 0.5`; also verify all ImageNet backends + `random_flip=True` RNG equivalence.
   - `PixDiT` `state_dict` key-set equality: `set(old_keys) == set(new_keys)` (0 added/renamed keys).
   - `PixDiT` T6(a) real-RoPE + T6(b) `view/permute` fwd/bwd parity on non-zero weights (eager + compiled): `max_abs_diff <= 1e-4`, `grad_cos >= 0.99999`, multi-step weight parity.
   - `SimpleEMA` async stream vs synchronized reference: `0.0` bitwise identical EMA weights after multi-step training + `on_save_checkpoint` sync.
   - `AdamW(fused=True)` + Lightning 2.5 `configure_gradient_clipping`: matches `foreach` `clip_grad_norm_` + `AdamW` to FP32 ~1-ULP (`<= 1e-6`), and same-mode checkpoint resume passes cleanly.
   - `FlowDPMSolverSampler` S1+S2+S3: `0.0` bitwise identical 100-step endpoints & requested trajectories across FP32/BF16 noise and tail batches (`B=10, 106, 32, 128`), and fixed-seed `RandomNDataset` produces identical 50,000-sample index/seed multiset.
   - `torch.cuda.set_sync_debug_mode("warn")` over steady-state FM training steps: **ZERO** avoidable host synchronizations!
   - **Preemption Auto-Resume Parity (2-GPU local CUDA)**: uninterrupted 10-step Lightning DDP run vs save-at-step-3 / epoch-boundary-step-5 / step-7 restart in fresh `torchrun` processes -> identical sample order, loss, denoiser weights, AdamW moments, and EMA weights!
2. **Stage-4 Real `8×H200-141GB` Verification Gate**:
   - Build a clean production-equivalent FM benchmark (`tools/benchmark_h200_fm.py` + `cluster/jobs/benchmark_h200_fm.sh`) comparing matched **non-REPA FM Baseline** (`enable_profiling=True`/`False`, `bucket_cap_mb=25`, `fused=False`, `return_uint8=False`, legacy RoPE/unfold/fold) vs **Infra v1 Optimized** (sweeping `bucket_cap_mb ∈ {64, 90, 128}` + optional `CUDNN_ATTENTION` A/B) on `8×H200` (`BS=256 = 8×32`), plus real `c2i/main.py fit` + `predict` smoke!
   - Verify: continuous 25ms NVML GPU util **`>= 95%`**, Kineto merged CUDA active duty-cycle **`>= 95%`**, real step-time / MFU / projected 80ep speedup, 50K sampling speedup, VRAM headroom, and zero NaN/nonfinite values!

---

## 4. Stage-4 Real `8×H200-141GB` Verified Results (`pixeldit-infra-v1-fm-bench-v2`, commit `1ff0691`)
- **Output archive**: `/mnt/fast-backup/panzihao/outputs/pixeldit/infra_v1_stage4_h200_fm_bench_v2/run/fm_benchmark/comparison.json`
- **Production Winner Promoted**: `bucket_cap_mb = 128` (`c2i/configs/pix256_xl_norepa.yaml`), verified across all 8 Hopper SM90 L20X/H200 GPUs:
  - **Training (`BS=256 = 8×32`, non-REPA FM, `797.4M` params, `311.19 GFLOPs/sample`)**:
    - Official default (`profiled`): `152.24 ms/step`, `19.84%` MFU, `16.93 h / 80ep`, NVML `90.39%` (`>=95%` frac `11.6%`), Kineto `99.18%`, `21,159` CUDA events, `16` gaps `>100µs`, `37.3 / 44.3 GiB` VRAM.
    - Unprofiled FM (`baseline`): `143.89 ms/step`, `20.99%` MFU, `16.00 h / 80ep`, NVML `95.64%` (`>=95%` frac `85.9%`), Kineto `99.65%`, `21,153` CUDA events, `8` gaps `>100µs`, `37.3 / 44.2 GiB` VRAM.
    - **Infra v1 (`bucket128`, promoted)**: **`117.62 ms/step`** (**`1.294×` vs official default**, **`1.223×` vs unprofiled baseline**), **`25.68%` MFU**, **`13.08 h / 80ep`** (**`-3.85 h` saved vs official default**), NVML **`98.66%` mean (`min 98.03%`, `100.0%` of samples `>=95%`)**, Kineto **`99.93%` (`min 99.93%`, `0` gaps `>100µs`, `9,449` CUDA events = `-55.3%`)**, power `689.6 W`, VRAM **`32.2 / 39.6 GiB`** (`-5.1 GiB`, `100.2 GiB` physical headroom), `0` Dynamo graph breaks, 68-step multi-rank `max_loss_diff = 6.12e-5` (step 0 & 10 diff `0.0`).
    - Exploratory Hopper `cudnn64`: `117.86 ms/step` (`+2.02%` over `bucket64` `120.24 ms`, `max_loss_diff = 1.42e-5`), reserved as clean optional follow-up once 50K sampling parity is verified under cuDNN SDPA.
  - **50K Sampling (`FlowDPMSolverSampler`, 100 steps, CFG=3.25, interval `[0.1, 1.0]`, full 50,000 images)**:
    - Baseline `sample32`: `1249.11 s` (`20.82 min`), `40.0 imgs/s`, Kineto `98.83%` (`108` gaps `>100µs`).
    - **Infra v1 `sample128`**: **`1165.19 s` (`19.42 min`, `1.072×`, `-84 s`)**, `42.9 imgs/s`, Kineto **`99.98%` (`2` gaps `>100µs`)**, VRAM `14.6 / 22.4 GiB` (`117.5 GiB` physical headroom), `same_seeds = true`, `same_images = true`, **`fp_endpoint_max_abs_diff = 0.0` (bitwise identical)**.
