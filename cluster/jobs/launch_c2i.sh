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

cd "$PIXELDIT_ROOT"
export PYTHONPATH="$PIXELDIT_ROOT:$PIXELDIT_ROOT/c2i"
if [[ "$SUBCMD" == predict ]]; then
    set -- --return_predictions=false "$@"
else
    # Only supply a default for a configured logger with no explicit location.
    logger_override=false
    for arg in "$@"; do
        case "$arg" in
            --trainer.logger|--trainer.logger=*|--trainer.logger.init_args.save_dir|--trainer.logger.init_args.save_dir=*)
                logger_override=true ;;
        esac
    done
    if ! "$logger_override" && "$PIXELDIT_PY" - "$CFG_ABS" <<'PY'
import sys
import yaml

with open(sys.argv[1]) as config:
    logger = yaml.safe_load(config)["trainer"].get("logger")
sys.exit(0 if isinstance(logger, dict) and "save_dir" not in (logger.get("init_args") or {}) else 1)
PY
    then
        set -- --trainer.logger.init_args.save_dir="$RUN_DIR" "$@"
    fi
fi

pixeldit_torchrun "$PIXELDIT_ROOT/c2i/main.py" "$SUBCMD" \
    -c "$CFG_ABS" \
    --trainer.num_nodes=1 \
    --trainer.devices="$NPROC_PER_NODE" \
    --trainer.default_root_dir="$RUN_DIR" \
    "$@"
