# PixelDiT Project Handover & Seamless Resume Guide

> **Current Project State**: **PAUSING AFTER IN-FLIGHT JOBS COMPLETE (Zero New GPU Submissions)**
> **Last Updated**: `2027-01-02 12:18 CST`
> **Active Branch**: `dev` (synced with `origin/dev`; `main` remains clean upstream PixelDiT baseline)
> **Repository**: `/mnt/fast-backup/panzihao/code/PixelDiT` (`git@github.com:Pan-Zihao/PixelDiT.git`)

---

## 1. Executive Summary & Standing Philosophy

PixelDiT performs end-to-end pure pixel-space generative modeling via a dual-level transformer (Patch-level DiT + Pixel-level PiT) with **zero VAE**. All standing rules are enforced in [`AGENTS.md`](../AGENTS.md) and checked by [`tests/rules/test_rules.py`](../tests/rules/test_rules.py):

- **Zero-REPA & Zero-Prior Mandate (Non-Negotiable)**: `REPA=OFF` permanently; **zero external visual teachers** (no DINOv2/DINOv3/CLIP/SigLIP/VGG/LPIPS/MAE), **zero external VAEs or hand-crafted frequency/spatial priors** (no DCT/wavelet/JPEG/fixed interpolation kernels).
- **Strict Anti-Patchwork & One-Feature-at-a-Time Discipline**: Pursue ONE mathematically cohesive research main line (**TGIC — Two-Grid Innovation Cycle**) and add **strictly ONE feature per experimental rung** so every 50K ADM FID delta is cleanly attributed.
- **Locked Official Evaluation Protocol (PixelU-Aligned)**: ImageNet 256×256 C2I, `80 epochs = 400,320 steps`, `global_bs = 256` (`32/GPU × 8×H200`), single fixed `seed = 5000` (train `5000+rank`, eval `5000`), zero mid-train validation, single crash-atomic `last.ckpt` + `.preempt_request` graceful preemption flush, auto post-training `0.05`-grid optimal CFG 50K ADM FID search (`FlowDPMSolverSampler`, 100 steps, guidance interval `[0.1, 1.0]`).

---

## 2. Repository, Branch & Infrastructure Map

| Item | Location / Value |
|---|---|
| Single Working Repo | `/mnt/fast-backup/panzihao/code/PixelDiT` (never create sibling clones/worktrees) |
| Portable Python Env | `/mnt/fast-backup/panzihao/envs/pixeldit/bin/python` (PyTorch 2.9.1, Lightning 2.5.0.post0; packed on OSS for H200) |
| ImageNet-256 Memmap | `/mnt/fast-backup/panzihao/data/imagenet/irepa_memmap` (staged to OSS `in256` for H200) |
| Offline ADM Eval Assets | InceptionV3 weights + ImageNet-256 reference stats staged on OSS (`oss_eval=1`) |
| Cluster Controller | `cluster/ctl.sh` (immutable read-only `git archive HEAD` snapshot into `$OUT/_code`; **always unset `*proxy*`** for `nebulactl`/`ossutil`) |
| H200 Queue & Quota | Queue `pailitao_aigc_l20z_subdomain`, `user_id=522741`, max `4` concurrent `8×H200` jobs (job prefix `pixeldit-*`) |
| Local Multi-GPU Gate Host | `8×A100-SXM4-80GB` (prepend venv `nvidia/*/lib` to `LD_LIBRARY_PATH` when running local CUDA convs/tests) |
| Tri-AI CLI Hygiene | `source /mnt/fast-backup/panzihao/tools/env.sh`; `TMPDIR=/dev/shm/pixeldit_tmp`; `claude-2` PAUSED; Tier 1: `claude --model claude-opus-5-5 --effort xhigh`; Tier 2 (quota/auth error only): `claude-api --model claude-opus-5-6` → `5-5`; Codex: `codex exec -m gpt-6.3-astra -c model_reasoning_effort="xhigh"` |

### Git Branch & Milestone History
- `main`: Clean upstream PixelDiT baseline.
- `feat/h200-lossless-infra-v1` (`4da868b`): Lossless H200 acceleration (`~98%+` GPU duty cycle, `~8.56 it/s` on XL, `bucket_cap_mb=128`, `fused=True` AdamW, async EMA, `uint8` H2D, `torch.compile`) — spec: [`docs/h200_lossless_infra_v1_spec.md`](h200_lossless_infra_v1_spec.md).
- `feat/pixelu-protocol-align` (`6624ffa`): Single fixed `seed=5000`, crash-atomic `last.ckpt`, zero mid-train eval, persistent auto `0.05`-grid optimal CFG 50K ADM FID search.
- `feat/rg-pixeldit-norepa` (`dbae481` → `e2a9adc`): Zero-REPA Representation Guidance (`arXiv:2610.12978v1`) reproduction & Tier-A online teacher optimization — spec: [`docs/rg_pixeldit_spec.md`](rg_pixeldit_spec.md).
- `feat/wave0-objective-factorization` (`1336295`, merged into `dev`): Unbiased clean-image (`x`) prediction, configurable `logit_mean`/`logit_std`, `loss_exponent`, FP32 exact inference conversion (zero `0.05` endpoint bias), checkpoint `prediction_type` guard, exact 8×A100 compiled DDP resume (`0.0` weight/EMA diff), and `.preempt_request` graceful launcher preemption fix — spec: [`docs/wave0_objective_spec.md`](wave0_objective_spec.md).

---

## 3. Complete Experiment Ledger (ImageNet-256, XL/16, 80ep, `REPA=OFF`, `seed=5000`)

### 3.1 Completed Runs (Synced Locally under `/mnt/fast-backup/panzihao/outputs/pixeldit/`)

| Experiment | Config / Commit | Task ID | Best CFG | 50K ADM FID | IS | Key Takeaway |
|---|---|---|---:|---:|---:|---|
| Official Paper Reference (**WITH REPA**) | DINOv2-B/14 L8 (paper) | — | `3.25` | `2.36` | — | Target ceiling to close without any external teacher |
| **Anchored Baseline (No REPA, `v + N(0,1)`)** | `pix256_xl_norepa.yaml` (`b6ccaf2`) | `01a2cd36d501d96a5b354447478b9984` | **`4.30`** | **`6.1924`** | **`194.28`** | Locked zero-REPA anchor (`CFG=3.25: 7.0639`; beats paper's no-REPA `6.58`; gap to REPA = `+3.8324`) |
| `RG-Online d=128` (start 10ep, No REPA) | `pix256_xl_norepa_rg.yaml` (`dbae481`) | `01a2cdec54083ebb4db539ab45b09c94` | `6.15` | **`9.2151`** (`+3.02`) | `252.51` | Confirms Stage-1 diagnosis: without REPA, `92.5–98.2%` of RG direction is non-semantic local residual |
| `RG-Online d=256` (start 10ep, No REPA) | `pix256_xl_norepa_rg.yaml` (`e2a9adc`) | `01a2d07c7758235a08d73f3b492988aa` | `3.25` | **`404.8722`** (collapse) | `1.13` | Zero NaN weights (`max_ema=7.86`), but unnormalized encoder output exploded to `||r|| = 3.22×10¹²`, collapsing velocity output to `std=0.064` (pure Gaussian noise output) |

### 3.2 Currently Running Jobs (Draining to Completion -> Releasing All GPU Slots to `0/4`)

> **Action on Completion**: Do **NOT** launch any new jobs. When each of the 2 jobs below finishes, run `bash cluster/ctl.sh sync-oss <task_id>`, record its final Best CFG / 50K ADM FID / IS in the table below, commit & push `dev`, and verify `active=0/quota=4`.

| Experiment | Config / Commit | Task ID / Output Dir | Status @ `2027-01-02 12:17` | Final Best CFG / FID / IS |
|---|---|---|---|---|
| `RG-Online d=256` (start 20ep, No REPA) | `pix256_xl_norepa_rg_start20ep.yaml` (`e2a9adc`) | `01a2d07c918a8d71058ea9a24d6098fe`<br>`/mnt/fast-backup/panzihao/outputs/pixeldit/c2i_xl256_norepa_rg_online_bn256_start20ep_80ep_s5000` | 🟢 **Epoch 68 / 80** (`7.86 it/s`, ~1.8h train + ~2h eval left) | *Pending completion* |
| **Wave 0 (`x`-pred + `N(-0.8, 0.8²)` + `α=2`)** | `pix256_xl_norepa_xpred_lnm08s08.yaml` (`1336295`) | `01a2d1afd87bc1000b39a0894cb39265`<br>`/mnt/fast-backup/panzihao/outputs/pixeldit/c2i_xl256_w0_xpred_lnm08s08_80ep_s5000` | 🟢 **Epoch 34 / 80** (`8.53 it/s`, ~7.3h train + ~2h eval left) | *Pending completion* |

### 3.3 Stopped / Deferred Jobs (Ready to Launch Immediately Upon Project Resume)
The two Wave 1 single-variable controls below were stopped early on Nebula to release slots and pause the project; their configs are **already implemented, audited, 8×A100-gated, and committed at `1336295`**:
- `c2i/configs/pix256_xl_norepa_xpred_ln00s10.yaml` (**Wave 1 Slot 2**: `x`-pred + `N(0,1)` + `α=2` — isolates `v → x`)
- `c2i/configs/pix256_xl_norepa_vpred_lnm08s08.yaml` (**Wave 1 Slot 3**: `v`-pred + `N(-0.8, 0.8²)` + `α=2` — isolates time shift)
- `c2i/configs/pix256_xl_norepa_xpred_a0_lnm08s08.yaml` (**Wave 1 Slot 4**: `x`-pred + `N(-0.8, 0.8²)` + `α=0` — isolates `(1-t)²` weighting in well-posed `x`-space)

---

## 4. Verified Root-Cause Autopsy & Unified Research Main Line (TGIC)

Full mathematical derivations, Tri-AI cross-critiques, real A100 CUDA benchmarks, and falsification gates are archived in [`docs/TGIC_RESEARCH_ROADMAP.md`](TGIC_RESEARCH_ROADMAP.md). Key empirically locked facts from trained 80ep/65ep checkpoints:

1. **R1 — PiT Global Shortcut (`G0` Gate)**: Zeroing encoder rep `r=0` loses only `4.7–9.5%` MSE, whereas zeroing `PiT`'s 4 patch-level `RotaryAttention` layers explodes MSE `13×–25.5×` and spikes encoder gradient norm **`143×` (`t=0.4`) to `458×` (`t=0.8`)**.
2. **R2 — High-`t` Negative-Cosine Gradient Hijacking (Probe C)**: Under `v`-MSE + `N(0,1)`, `t > 0.8` (`8.3%` of steps) absorbs **`61.5%–84.2%`** of gradient energy with **negative cosine (`-0.132`)** against semantic `t ∈ [0.2, 0.6]`.
3. **R3 — Active Semantic Eviction in `W_down` (Astra Probe 1)**: At `t=0.6`, 100-way rank-controlled Ridge accuracy is `28.3%` (`h25`), `24.0%` (random 128-d ortho proj), **`31.0%` (`W_down` nullspace)**, yet only **`12.3%` (`W_down` learned row space)**.
4. **R4 — Per-Pixel AdaLN Waste & Sign-Flip Gauge Degeneracy (Probe B)**: `patch_adaln` (`207.2M`) + `pit_adaln` (`113.3M`, `58 GFLOPs`, `1.5 GiB @ 256² -> 24 GiB @ 1024²`) consume **`40.2%` (`320.55M`)** of parameters; gauge-invariant product `g1 * ae` in `PiT[0]` is **`95.9%–96.9%` pure DC**.
5. **R5 — Mid-Band Deficit, Phase-15 Seam & Bandwidth Wall**: `pit_mlp` (`7.1 FLOP/byte`) + `PiT` takes **`111.4 ms / 9,416 MiB`** on A100 `256² B=32`; worst relative error is mid-band `8–32 c/img` (`25–46%`); patch seam ratio is `1.2266`. By contrast, TGIC's multi-scale `Cell-8 + C=24 full-res 3×3` NHWC smoother measured **`33.8 ms / 1,492 MiB`** flat across `256² / 512² / 1024²` (**`3.30×` faster, `-84.2%` VRAM**).

---

## 5. Exact Seamless Resume Checklist (When Restarting This Project)

When resuming PixelDiT development later, execute in this exact order:

1. **Verify Clean Workspace & Sync Any Completed Outputs**:
   ```bash
   cd /mnt/fast-backup/panzihao/code/PixelDiT
   git status && git log -n 5 --oneline
   unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
   bash cluster/ctl.sh status
   ```
2. **Inspect Wave 0 (`01a2d1afd87bc1000b39a0894cb39265`) 50K ADM FID vs `6.1924` Baseline**:
   - Check `/mnt/fast-backup/panzihao/outputs/pixeldit/c2i_xl256_w0_xpred_lnm08s08_80ep_s5000/job.log` for final `best: cfg=... FID=... IS=...`.
3. **Complete Wave 1 Objective Factorization (3 Remaining Slots, Zero New Code Needed!)**:
   Launch from clean `HEAD` (`>= 1336295`) into fresh output directories (use `_v2` suffix for Slot 2/3 since the earlier killed task dirs are registered):
   - **Slot 2 (`v → x` alone)**: `c2i/configs/pix256_xl_norepa_xpred_ln00s10.yaml`
   - **Slot 3 (`p(t)` shift alone)**: `c2i/configs/pix256_xl_norepa_vpred_lnm08s08.yaml`
   - **Slot 4 (`α: 2 → 0` alone)**: `c2i/configs/pix256_xl_norepa_xpred_a0_lnm08s08.yaml`
4. **Execute Wave 2 Strictly One Feature at a Time (Additive Ladder on Wave-1 Winner)**:
   - **Rung 1**: `feat/wave2-r1-noadaln-encoder` — ONLY replace Encoder `207M` `patch_adaln` with 16 context tokens (`8 cls + 7 t + 1 phase`), keeping PiT untouched (`ΔFID_NoAdaLN`).
   - **Rung 2**: `feat/wave2-r2-tgic-conv-decoder` — Replace `W_down/W_up` + `PiT` with Phase-Balanced Exact-Adjoint Hierarchy (`256²↔64²↔32²↔16²`) + `D_A(U) = SiLU(A+U) - SiLU(A)` + bounded global `t`-FiLM + `C=24` full-res smoother (1-level full loss only; extend `tools/compute_flops.py` first!).
   - **Rung 3**: `feat/wave2-r3-nested-innovation` — Enable independent `ρ=17px` local predictor `b(L)` + 2-level nested conditional innovation loss (`ΔFID_NestedInnovation`, zero-REPA self-emergence).
   - **Rung 4**: `feat/wave2-r4-encoder-latent-loop` — Add FLOP-matched `8×8` Encoder Latent Loop (`16² → 8² [6 blk × K=4] → 16²`, `43` effective global layers, `~310.8 GFLOPs` + free `K∈{1..6}` inference extrapolation).
   - **Wave 3**: Bidirectional FAS V-Cycle (`C_θ(u_0, 0, t, k)=0`) & `C2I-512 / T2I-1024` scaling.
