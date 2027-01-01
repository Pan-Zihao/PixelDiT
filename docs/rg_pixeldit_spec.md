# PixelDiT-XL + Representation Guidance (RG, arXiv:2610.12978v1) Spec

## 1. Core Method Mapping onto PixelDiT-XL (No REPA)
- **Decoupled Interface (`pixdit_core/pixeldit_c2i.py`)**:
  - Patch-level encoder $E_\theta$ (26 `AugmentedDiTBlock`s, $D=1152$) produces patch tokens $h \in \mathbb{R}^{B \times N \times D}$.
  - **Implicit Latent Bottleneck (RG Eq. 4)**:
    $$u = h W_{\text{down}} \in \mathbb{R}^{B \times N \times d}, \qquad r = u W_{\text{up}} \in \mathbb{R}^{B \times N \times D}, \qquad d = 256 \ll D = 1152,$$
    implemented via `nn.Linear(D, d, bias=False)` + `nn.Linear(d, D, bias=False)` (`+0.590M` params, `+0.074%` over 797.4M; `xavier_uniform_` init; scaled from RG-B's `d=128` at `D=768` to `d=256` for XL `D=1152`).
  - **Representation Dropout ($p_{\text{rep}} = 0.1$)**: applied strictly *before* adding timestep conditioning `s = silu(t_emb + r)`, so dropped samples (`r = 0`) yield `s = silu(t_emb)` — giving the 4-block PiT decoder $D_\theta(x_t, t, \varnothing)$ timestep $t$ with zero encoder representation and zero class information.
- **Guidance Objective (`RGTrainer` in `c2i/src/diffusion.py`, RG Eq. 5)**:
  - PixelDiT uses direct $v$-prediction ($\mathbf{v} = \mathbf{x} - \boldsymbol{\epsilon}$):
    $$\mathbf{v}_{\text{RG}} = \mathbf{v} + (s - 1)\,\operatorname{sg}\!\big(\Delta \mathbf{v}_{\text{rep}}\big), \qquad \Delta \mathbf{v}_{\text{rep}} = \mathbf{v}_{\text{teacher}}(\mathbf{x}_t, t, \mathbf{r}) - \mathbf{v}_{\text{teacher}}(\mathbf{x}_t, t, \mathbf{0}),$$
    applied to samples with `(~drop_r) & (t > t_min)` for `global_step >= rg_start_step`; samples outside the interval, with `drop_r == True`, or during warm-up use plain target $\mathbf{v}$.
  - **PixelDiT-XL 80ep Adaptations vs RG Table 9**:
    - Retains PixelDiT's controlled baseline recipe (`lognorm_t` $\operatorname{logit}(t) \sim \mathcal{N}(0, 1^2)$ vs JiT's $\mathcal{N}(-0.8, 0.8^2)$, `global_bs=256`, `lr=1e-4`, 80 epochs = `400,320` steps, `seed=5000`, no REPA).
    - `rg_start_step=50040` (10 epochs = 12.5% of 80ep = `2×` RG Table 9's 25,020 warm-up steps at `bs=1024`; `c2i/configs/pix256_xl_norepa_rg_start20ep.yaml` ablates `rg_start_step=100080` = 20 epochs = 25% of 80ep at `d=256`).
    - Default `teacher_mode: online` per RG Appendix A.5 (strictly better quality: `FID 3.18` vs `3.28`, `IS 272.3` vs `264.1`, AND avoids EMA lag on evolving representations while cutting teacher overhead by `-84.3%`); `teacher_mode: ema` (paper main-table default) remains selectable via a single YAML/CLI override.
  - **Zero inference overhead**: inference runs standard `PixDiT.forward` (`rep_drop_mask=None`, `rg_teacher=False`, measured `311.50` vs `311.19` GFLOPs = `+0.10%` at `d=256`).

## 2. Co-Designed Tier-A / Tier-B Lossless Acceleration & ~100% GPU Utilization
1. **Tier-A Online Teacher Decoder-Only Mode (`teacher_mode="online"`, default)**:
   - Reuses student `out.detach()` as `v_with_rep` and runs `net(..., decode_uncond_only=True)` under `torch.no_grad()` (`90.48 GFLOPs` decoder-only pass vs `622.70 GFLOPs` naive 2-pass teacher; real A100 full-XL `B=32`: `260.5 ms/step` vs `238.7 ms` FM baseline = `+9.1%`, `99.8%` NVML util, `98.49%` Kineto CUDA active duty).
2. **Tier-A Single-Encoder + Fused-`2B`-Decoder EMA Teacher (`teacher_mode="ema"`, `0.0` mathematical drift)**:
   - Naive RG runs 2 full EMA passes (`2×Encoder + 2×Decoder = 622.70 GFLOPs`, `377.3 ms/step` on A100).
   - `PixDiT.forward(..., rg_teacher=True)` runs `ema_encoder` **once**, computes `pixel_embedder(x_t)` **once**, and fuses both `[with_rep, without_rep]` branches into one `2B` batched decoder call (`401.81 GFLOPs`, `328.0 ms/step` on A100 = `-35.6%` teacher time, `99.9%` NVML util, `98.69%` Kineto duty).
3. **Tier-A Zero-Cost Warm-up Skip & Device-Side EMA Stream Fence**:
   - Warm-up steps (`global_step < rg_start_step`) skip the teacher completely while keeping `rep_drop_p=0.1` active so $D_\theta(x_t, t, \mathbf{0})$ is converged when RG activates.
   - Active EMA teacher steps issue `ema_tracker.wait_on_current_stream()` (device-side `wait_event`, zero host sync).
4. **Tier-B Static-Shape `torch.compile` (`fullgraph=True`, 0 graph breaks, 0 RG host syncs)**:
   - Static `[B]` / `[2B]` shapes with GPU `torch.where` masking (zero data-dependent indexing or RG step host syncs; preemption polling in `CheckpointHook` runs independently every 10 steps).
   - `r * (~drop_r)` keeps all encoder/bottleneck parameters in autograd even if all samples drop $r$, preserving `DDP(find_unused_parameters=False)`.

## 3. Verified Acceptance Gates
- `tools/compute_flops.py`: `798.0M` params (`+0.59M`, `+0.074%`), `311.50 GFLOPs` (`+0.31 GFLOPs`, `+0.10%`) at `d=256` (`797.7M` / `311.35 GFLOPs` at `d=128`).
- Naive 2-pass EMA teacher vs Tier-A fused `rg_teacher=True` & independent Eq. 5 reference: `max_abs_diff <= 1e-4`, `grad_cos >= 0.99999`.
- `rg_scale=1.0, rep_drop_p=0.0`: bitwise-identical (`0.0` diff) to `FMTrainer`.
- `fullgraph=True` compile (0 graph breaks) across student, fused EMA teacher, online decoder-only, and inference paths.
- Zero steady-state RG host syncs under `torch.cuda.set_sync_debug_mode("warn")`.
- 2-GPU NCCL DDP `SIGTERM` preemption & bit-exact resume across the warm-up → active RG boundary.
- Real A100 continuous 25ms intra-step NVML (`99.8–99.9%`) & Kineto CUDA active duty (`98.49–98.69%`).
