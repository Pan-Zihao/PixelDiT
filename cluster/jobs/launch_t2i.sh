#!/usr/bin/env bash
# Standalone one-shot PixelDiT T2I training launcher from read-only snapshot.
set -euo pipefail
pixeldit_require_snapshot

(( $# >= 1 )) || { echo "Usage: launch_t2i.sh <t2i/configs/...yaml> [extra train.py args ...]" >&2; exit 2; }
CFG_REL="$1"
shift

CFG_ABS="$PIXELDIT_ROOT/$CFG_REL"
[[ -f "$CFG_ABS" ]] || { echo "Missing T2I config in snapshot: $CFG_ABS" >&2; exit 2; }

RUN_DIR="$OUT/run"
mkdir -p "$RUN_DIR"

cd "$PIXELDIT_ROOT/t2i"
pixeldit_torchrun train.py \
    --config_path="$CFG_ABS" \
    --work_dir="$RUN_DIR" \
    --resume_from=latest \
    "$@"
