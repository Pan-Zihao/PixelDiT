#!/usr/bin/env bash
# Standalone one-shot PixelDiT C2I (fit / predict) launcher from read-only snapshot.
set -euo pipefail
pixeldit_require_snapshot

(( $# >= 2 )) || { echo "Usage: launch_c2i.sh <fit|predict> <c2i/configs/...yaml> [extra main.py args ...]" >&2; exit 2; }
SUBCMD="$1"
CFG_REL="$2"
shift 2

case "$SUBCMD" in
    fit|predict) ;;
    *) echo "Invalid C2I subcommand '$SUBCMD' (expected fit or predict)" >&2; exit 2 ;;
esac

CFG_ABS="$PIXELDIT_ROOT/$CFG_REL"
[[ -f "$CFG_ABS" ]] || { echo "Missing C2I config in snapshot: $CFG_ABS" >&2; exit 2; }

RUN_DIR="$OUT/run"
mkdir -p "$RUN_DIR"

cd "$PIXELDIT_ROOT/c2i"
pixeldit_torchrun main.py "$SUBCMD" \
    -c "$CFG_ABS" \
    --trainer.num_nodes=1 \
    --trainer.devices="$NPROC_PER_NODE" \
    --trainer.default_root_dir="$RUN_DIR" \
    "$@"
