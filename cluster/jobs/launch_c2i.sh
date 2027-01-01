#!/usr/bin/env bash
# Standalone one-shot PixelDiT C2I (fit / predict / cfg-search) launcher from read-only snapshot.
# PixelU-aligned protocol:
#   - fit: zero mid-training validation, deterministic single seed (5000), resume-only atomic
#     last.ckpt, auto-skip training when train_complete.json / completed last.ckpt is verified,
#     exact SIGTERM -> exit 143 preemption handoff without entering CFG search, and automatic
#     persistent 8-GPU coarse-to-fine 0.05-grid optimal CFG FID search upon completion.
#   - cfg-search: standalone persistent 8-GPU optimal CFG FID search for a completed checkpoint.
#   - predict: explicit sample dump (e.g., output.npz) using official fixed seed.
set -euo pipefail
pixeldit_require_snapshot

(( $# >= 2 )) || {
    echo "Usage: launch_c2i.sh <fit|predict|cfg-search> <c2i/configs/...yaml> [extra args ...]" >&2
    exit 2
}
SUBCMD="$1"
CFG_REL="$2"
shift 2

case "$SUBCMD" in
    fit|predict|cfg-search) ;;
    *) echo "Invalid C2I subcommand '$SUBCMD' (expected fit, predict, or cfg-search)" >&2; exit 2 ;;
esac

CFG_ABS="$PIXELDIT_ROOT/$CFG_REL"
[[ -f "$CFG_ABS" ]] || { echo "Missing C2I config in snapshot: $CFG_ABS" >&2; exit 2; }

RUN_DIR="$OUT/run"
mkdir -p "$RUN_DIR"

cd "$PIXELDIT_ROOT"
export PYTHONPATH="$PIXELDIT_ROOT:$PIXELDIT_ROOT/c2i"

resolve_eval_fingerprint() {
    local cfg_file="$1" ckpt_file="$2" seed_val="$3"
    shift 3
    "$PIXELDIT_PY" -B "$PIXELDIT_ROOT/tools/eval_cfg_search.py" \
        --config "$cfg_file" \
        --ckpt "$ckpt_file" \
        --seed "$seed_val" \
        --print-fingerprint \
        "$@"
}

if [[ "$SUBCMD" == "cfg-search" ]]; then
    CFG_START="${CFG_START:-3.25}"
    CFG_MIN="${CFG_MIN:-1.05}"
    CFG_MAX="${CFG_MAX:-8.0}"
    CKPT_PATH=""
    SEARCH_OUT=""
    SEED_OVERRIDE=""
    EVAL_EXTRA=()
    while (( $# > 0 )); do
        case "$1" in
            --cfg-start) CFG_START=${2:?Missing --cfg-start}; shift 2 ;;
            --cfg-start=*) CFG_START="${1#*=}"; shift ;;
            --cfg-min) CFG_MIN=${2:?Missing --cfg-min}; shift 2 ;;
            --cfg-min=*) CFG_MIN="${1#*=}"; shift ;;
            --cfg-max) CFG_MAX=${2:?Missing --cfg-max}; shift 2 ;;
            --cfg-max=*) CFG_MAX="${1#*=}"; shift ;;
            --ckpt|--ckpt_path) CKPT_PATH=${2:?Missing --ckpt}; shift 2 ;;
            --ckpt=*|--ckpt_path=*) CKPT_PATH="${1#*=}"; shift ;;
            --search-out) SEARCH_OUT=${2:?Missing --search-out}; shift 2 ;;
            --search-out=*) SEARCH_OUT="${1#*=}"; shift ;;
            --seed) SEED_OVERRIDE=${2:?Missing --seed}; shift 2 ;;
            --seed=*) SEED_OVERRIDE="${1#*=}"; shift ;;
            *) EVAL_EXTRA+=("$1"); shift ;;
        esac
    done
    if [[ -z "$CKPT_PATH" && -f "$OUT/inputs/eval.ckpt" ]]; then
        CKPT_PATH="$OUT/inputs/eval.ckpt"
    fi
    [[ -n "$CKPT_PATH" && -f "$CKPT_PATH" ]] || {
        echo "launch_c2i.sh cfg-search requires an existing --ckpt <path/to/last.ckpt>" >&2
        exit 2
    }
    if [[ -n "$SEARCH_OUT" ]]; then
        SEARCH_OUT=$(realpath -m -- "$SEARCH_OUT")
        RUN_DIR_REAL=$(realpath -m -- "$RUN_DIR")
        [[ "$SEARCH_OUT" == "$RUN_DIR_REAL" || "$SEARCH_OUT" == "$RUN_DIR_REAL/"* ]] || {
            echo "Refusing --search-out outside $RUN_DIR_REAL (got: $SEARCH_OUT)" >&2
            exit 2
        }
    else
        SEARCH_OUT="$RUN_DIR/cfg_search"
    fi
    TARGET_SEED=$("$PIXELDIT_PY" - "$CFG_ABS" "$SEED_OVERRIDE" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {}
override = sys.argv[2]
if override:
    try:
        val = int(override)
    except ValueError:
        sys.exit(f"Invalid non-integer --seed={override!r}")
else:
    raw = cfg.get("seed_everything")
    if isinstance(raw, bool) or not isinstance(raw, int):
        sys.exit(
            f"Config {sys.argv[1]} has non-integer seed_everything={raw!r}; "
            "pass explicit integer --seed 5000 or align config."
        )
    val = int(raw)
print(val)
PY
    )
    mkdir -p "$SEARCH_OUT"
    EVAL_FP=$(resolve_eval_fingerprint "$CFG_ABS" "$CKPT_PATH" "$TARGET_SEED" ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"})
    "$PIXELDIT_PY" -B "$PIXELDIT_ROOT/tools/cfg_search.py" \
        --out "$SEARCH_OUT" \
        --start "$CFG_START" \
        --min "$CFG_MIN" \
        --max "$CFG_MAX" \
        --fingerprint "$EVAL_FP" \
        --persistent -- \
        bash -c 'pixeldit_torchrun "$@"' torchrun \
        "$PIXELDIT_ROOT/tools/eval_cfg_search.py" \
        --config "$CFG_ABS" \
        --ckpt "$CKPT_PATH" \
        --seed "$TARGET_SEED" \
        ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"}
    exit $?
fi

if [[ "$SUBCMD" == "predict" ]]; then
    pixeldit_torchrun "$PIXELDIT_ROOT/c2i/main.py" predict \
        -c "$CFG_ABS" \
        --trainer.num_nodes=1 \
        --trainer.devices="$NPROC_PER_NODE" \
        --trainer.default_root_dir="$RUN_DIR" \
        --return_predictions=false \
        "$@"
    exit $?
fi

# SUBCMD == fit: parse launcher-only post-training CFG search controls; pass rest to c2i/main.py.
RUN_CFG_SEARCH=1
CFG_START="${CFG_START:-3.25}"
CFG_MIN="${CFG_MIN:-1.05}"
CFG_MAX="${CFG_MAX:-8.0}"
EVAL_EXTRA=()
FIT_ARGS=()
while (( $# > 0 )); do
    case "$1" in
        --no-cfg-search) RUN_CFG_SEARCH=0; shift ;;
        --cfg-start) CFG_START=${2:?Missing --cfg-start}; shift 2 ;;
        --cfg-start=*) CFG_START="${1#*=}"; shift ;;
        --cfg-min) CFG_MIN=${2:?Missing --cfg-min}; shift 2 ;;
        --cfg-min=*) CFG_MIN="${1#*=}"; shift ;;
        --cfg-max) CFG_MAX=${2:?Missing --cfg-max}; shift 2 ;;
        --cfg-max=*) CFG_MAX="${1#*=}"; shift ;;
        --eval-stats) EVAL_EXTRA+=(--ref-stats "${2:?Missing --eval-stats}"); shift 2 ;;
        --eval-stats=*) EVAL_EXTRA+=(--ref-stats "${1#*=}"); shift ;;
        --eval-weights) EVAL_EXTRA+=(--inception-weights "${2:?Missing --eval-weights}"); shift 2 ;;
        --eval-weights=*) EVAL_EXTRA+=(--inception-weights "${1#*=}"); shift ;;
        --eval-num-images) EVAL_EXTRA+=(--num-images "${2:?Missing --eval-num-images}"); shift 2 ;;
        --eval-num-images=*) EVAL_EXTRA+=(--num-images "${1#*=}"); shift ;;
        *) FIT_ARGS+=("$1"); shift ;;
    esac
done

# Only supply a default save_dir for a configured logger with no explicit location.
logger_override=false
for arg in ${FIT_ARGS[@]+"${FIT_ARGS[@]}"}; do
    case "$arg" in
        --trainer.logger|--trainer.logger=*|--trainer.logger.init_args.save_dir|--trainer.logger.init_args.save_dir=*)
            logger_override=true ;;
    esac
done
if ! "$logger_override" && "$PIXELDIT_PY" - "$CFG_ABS" <<'PY'
import sys, yaml
with open(sys.argv[1], encoding="utf-8") as f:
    logger = (yaml.safe_load(f).get("trainer") or {}).get("logger")
sys.exit(0 if isinstance(logger, dict) and "save_dir" not in (logger.get("init_args") or {}) else 1)
PY
then
    FIT_ARGS=(--trainer.logger.init_args.save_dir="$RUN_DIR" ${FIT_ARGS[@]+"${FIT_ARGS[@]}"})
fi

# Resolve experiment root dir, effective max_steps, and strictly validated integer seed.
eval "$("$PIXELDIT_PY" - "$CFG_ABS" "$RUN_DIR" "$RUN_CFG_SEARCH" ${FIT_ARGS[@]+"${FIT_ARGS[@]}"} <<'PY'
import os, shlex, sys, yaml

cfg_path, run_dir, run_cfg_search, *extra = sys.argv[1:]
with open(cfg_path, encoding="utf-8") as f:
    cfg = yaml.safe_load(f) or {}

tags = dict(cfg.get("tags") or {})
max_steps = int((cfg.get("trainer") or {}).get("max_steps") or 0)
seed = cfg.get("seed_everything")
per_run_seed = cfg.get("per_run_seed", True)

i = 0
while i < len(extra):
    arg = extra[i]
    val = None
    if "=" in arg:
        key, val = arg.split("=", 1)
    elif i + 1 < len(extra):
        key, val = arg, extra[i + 1]
    else:
        key = arg
    if key == "--tags.exp" and val is not None:
        tags["exp"] = val
        i += 1 if "=" in arg else 2
        continue
    if key == "--trainer.max_steps" and val is not None:
        max_steps = int(val)
        i += 1 if "=" in arg else 2
        continue
    if key == "--seed_everything" and val is not None:
        try:
            seed = int(val)
        except ValueError:
            sys.exit(f"Invalid non-integer --seed_everything={val!r}")
        i += 1 if "=" in arg else 2
        continue
    if key == "--per_run_seed" and val is not None:
        per_run_seed = val.lower() in ("true", "1", "yes")
        i += 1 if "=" in arg else 2
        continue
    i += 1

if (not per_run_seed or int(run_cfg_search) == 1) and (isinstance(seed, bool) or not isinstance(seed, int)):
    sys.exit(
        f"Config {cfg_path} has non-integer seed_everything={seed!r} (per_run_seed={per_run_seed}); "
        "pass explicit integer --seed_everything=5000 or align config."
    )

dirname = "".join(f"{k}_{v}" for k, v in tags.items())
exp_dir = os.path.join(run_dir, dirname)
print(f"EXP_DIR={shlex.quote(exp_dir)}")
print(f"TARGET_MAX_STEPS={shlex.quote(str(max_steps))}")
print(f"TARGET_SEED={shlex.quote('' if seed is None else str(seed))}")
PY
)"

resolve_completed_checkpoint() {
    "$PIXELDIT_PY" - "$EXP_DIR" "$TARGET_MAX_STEPS" <<'PY'
import sys
from src.utils import reconcile_completed_checkpoint

ckpt = reconcile_completed_checkpoint(sys.argv[1], int(sys.argv[2]))
if ckpt is None:
    sys.exit(1)
print(str(ckpt))
sys.exit(0)
PY
}

VERIFIED_CKPT=""
if VERIFIED_CKPT=$(resolve_completed_checkpoint); then
    echo "[auto-resume] verified completed training ($VERIFIED_CKPT); skipping fit and proceeding directly to post-training CFG search."
else
    mkdir -p "$EXP_DIR"
    rm -f "$EXP_DIR/.preempt_request" "$EXP_DIR/.preempted"
    PREEMPT_SIGNALED=0
    TORCHRUN_PID=""
    _fwd_preempt() {
        PREEMPT_SIGNALED=1
        # Coordinate graceful preemption via file marker so CheckpointHook flushes
        # atomic last.ckpt across all ranks without killing DataLoader workers via killpg.
        mkdir -p "$EXP_DIR" 2>/dev/null || true
        : > "$EXP_DIR/.preempt_request" 2>/dev/null || true
    }
    trap _fwd_preempt TERM INT
    pixeldit_torchrun "$PIXELDIT_ROOT/c2i/main.py" fit \
        -c "$CFG_ABS" \
        --trainer.num_nodes=1 \
        --trainer.devices="$NPROC_PER_NODE" \
        --trainer.default_root_dir="$RUN_DIR" \
        ${FIT_ARGS[@]+"${FIT_ARGS[@]}"} &
    TORCHRUN_PID=$!
    fit_rc=0
    while true; do
        if wait "$TORCHRUN_PID"; then
            fit_rc=0
            break
        else
            fit_rc=$?
            if kill -0 "$TORCHRUN_PID" 2>/dev/null; then
                continue
            fi
            break
        fi
    done
    trap - TERM INT
    rm -f "$EXP_DIR/.preempt_request"

    if [[ -f "$EXP_DIR/.preempted" ]]; then
        rm -f "$EXP_DIR/.preempted"
        echo "[launch_c2i] Graceful SIGTERM preemption flush complete; exiting 143 without CFG search."
        exit 143
    fi
    if (( PREEMPT_SIGNALED )); then
        exit 143
    fi
    if (( fit_rc != 0 )); then
        exit "$fit_rc"
    fi
fi

if (( RUN_CFG_SEARCH == 0 )); then
    echo "[launch_c2i] --no-cfg-search active; exiting after training."
    exit 0
fi

if [[ -z "$VERIFIED_CKPT" ]]; then
    VERIFIED_CKPT=$(resolve_completed_checkpoint) || {
        echo "[launch_c2i] ERROR: training exited 0 but completed checkpoint / train_complete.json not verified under $EXP_DIR" >&2
        exit 1
    }
fi

# Prefer the resolved config saved by Lightning fit (supports both stage.value 'fit' and legacy 'TrainerFn.FITTING').
RESOLVED_CFG="$CFG_ABS"
LATEST_SAVED_CFG=$(ls -1t "$EXP_DIR"/config-fit-*.yaml "$EXP_DIR"/config-TrainerFn.FITTING-*.yaml 2>/dev/null | head -n 1 || true)
if [[ -n "$LATEST_SAVED_CFG" && -f "$LATEST_SAVED_CFG" ]]; then
    RESOLVED_CFG="$LATEST_SAVED_CFG"
fi

SEARCH_OUT="$EXP_DIR/cfg_search"
mkdir -p "$SEARCH_OUT"
EVAL_FP=$(resolve_eval_fingerprint "$RESOLVED_CFG" "$VERIFIED_CKPT" "$TARGET_SEED" ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"})
echo "[launch_c2i] Starting persistent ${NPROC_PER_NODE}-GPU optimal CFG search -> $SEARCH_OUT (ckpt=$VERIFIED_CKPT, start=$CFG_START, range=[$CFG_MIN, $CFG_MAX], seed=$TARGET_SEED, fp=$EVAL_FP)"
"$PIXELDIT_PY" -B "$PIXELDIT_ROOT/tools/cfg_search.py" \
    --out "$SEARCH_OUT" \
    --start "$CFG_START" \
    --min "$CFG_MIN" \
    --max "$CFG_MAX" \
    --fingerprint "$EVAL_FP" \
    --persistent -- \
    bash -c 'pixeldit_torchrun "$@"' torchrun \
    "$PIXELDIT_ROOT/tools/eval_cfg_search.py" \
    --config "$RESOLVED_CFG" \
    --ckpt "$VERIFIED_CKPT" \
    --seed "$TARGET_SEED" \
    ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"}
