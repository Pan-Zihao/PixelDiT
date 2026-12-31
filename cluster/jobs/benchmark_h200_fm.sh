#!/usr/bin/env bash
# One-shot Stage 4. Optionally supply --cudnn and/or --checkpoint <staged .ckpt>.
set -euo pipefail
pixeldit_require_snapshot
cd "$PIXELDIT_ROOT"
export PYTHONPATH="$PIXELDIT_ROOT:$PIXELDIT_ROOT/c2i"
config=c2i/configs/pix256_xl_norepa.yaml
bench="$PIXELDIT_ROOT/tools/benchmark_h200_fm.py"
results="$OUT/run/fm_benchmark"
checkpoint=""
cudnn=false
while (( $# )); do
    case "$1" in
        --cudnn) cudnn=true; shift ;;
        --checkpoint) checkpoint="${2:?Missing staged checkpoint}"; shift 2 ;;
        *) echo "Unknown benchmark argument: $1" >&2; exit 2 ;;
    esac
done
if [[ -n "$checkpoint" ]]; then
    [[ -s "$checkpoint" ]] || { echo "Missing staged checkpoint: $checkpoint" >&2; exit 1; }
fi
rm -rf "$results" "$OUT/run/exp_fm_smoke"
mkdir -p "$results"

# Smoke the real production entry point, including a nonzero EMA checkpoint round trip.
export PIXELDIT2_RUN_SEED=5000
bash cluster/jobs/launch_c2i.sh fit "$config" --per_run_seed=true --seed_everything=5000 --tags.exp=fm_smoke \
    --trainer.max_steps=3 --trainer.limit_val_batches=0 \
    '--trainer.callbacks=[{"class_path":"src.utils.CheckpointHook","init_args":{"every_n_train_steps":3,"save_last":true,"save_top_k":0}}]'
smoke="$OUT/run/exp_fm_smoke/last.ckpt"
[[ -s "$smoke" ]] || { echo "Missing smoke checkpoint: $smoke" >&2; exit 1; }
bash cluster/jobs/launch_c2i.sh predict "$config" --per_run_seed=false --seed_everything=5000 --tags.exp=fm_smoke \
    --ckpt_path="$smoke" --trainer.limit_predict_batches=1
# Move ephemeral 12 GiB smoke checkpoint out of $OUT/run so background OSS sync never competes during timed benchmarks.
mv "$smoke" /tmp/pixeldit_fm_smoke_last.ckpt
smoke=/tmp/pixeldit_fm_smoke_last.ckpt

# Fresh DDP, allocator and compiler state per variant. Keep the timed and Kineto windows separate.
pixeldit_torchrun "$bench" fit --out "$results" --baseline --profiled
pixeldit_torchrun "$bench" fit --out "$results" --baseline
for bucket in 25 64 90 128; do
    pixeldit_torchrun "$bench" fit --out "$results" --bucket "$bucket"
done
compare=(compare --out "$results")
if "$cudnn"; then
    compare+=(--cudnn)
    pixeldit_torchrun "$bench" fit --out "$results" --bucket 64 --cudnn
fi

# Time actual 50K generation. The default smoke weights are for throughput only.
checkpoint="${checkpoint:-$smoke}"
[[ -s "$checkpoint" ]] || { echo "Missing sampling checkpoint: $checkpoint" >&2; exit 1; }
pixeldit_torchrun "$bench" predict --out "$results" --checkpoint "$checkpoint" --baseline
pixeldit_torchrun "$bench" predict --out "$results" --checkpoint "$checkpoint"
"$PIXELDIT_PY" "$bench" "${compare[@]}"
# Remove large ephemeral smoke checkpoint & 50K npz archives after comparison so OSS upload stays fast & lightweight.
rm -f "$OUT/run/exp_fm_smoke/last.ckpt" "$results"/exp_sample*/val_256_xl/predict*/output.npz "$results"/*_rank0_fp_endpoints.pt
echo "=== STAGE4_H200_FM_BENCHMARK_DONE ==="
