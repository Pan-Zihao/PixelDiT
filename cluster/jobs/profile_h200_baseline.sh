#!/usr/bin/env bash
# Standalone one-shot 8xH200 Infra Stage-1 Baseline Systems Telemetry Profiler
# for PixelDiT-XL/16 on ImageNet 256x256 (global BS=256, 8x32).
set -euo pipefail
pixeldit_require_snapshot

echo "=== PixelDiT Infra Stage-1 Baseline Profile on $PIXELDIT_QUEUE ($PIXELDIT_JOB_NAME) ==="
pixeldit_torchrun "$PIXELDIT_ROOT/tools/profile_h200_baseline.py" \
    --config "$PIXELDIT_ROOT/c2i/configs/pix256_xl.yaml" \
    --data-dir /mnt/fast-backup/panzihao/data/imagenet/irepa_memmap \
    --batch-size 32 \
    --num-workers 4 \
    --warmup-steps 12 \
    --measure-steps 25 \
    --pred-batch-sizes "32,64,128" \
    --out "$OUT/h200_baseline_profile.json"
echo "=== INFRA_STAGE1_PROFILE_DONE ==="
