#!/usr/bin/env bash
# Shared environment and snapshot guards for PixelDiT standalone one-shot Nebula jobs.
# Primary standing allocation: 4 x 1-node 8-GPU H200-141GB (pailitao_aigc_l20z_subdomain, OSS).
# Source from the read-only job snapshot ($OUT/_code/cluster/common.sh).
umask 0022

case "${PIXELDIT_QUEUE:-}" in
    pailitao_aigc_l20z_subdomain|A800_AIGC_infer|A100_AIGC_infer_1|A100_AIGC_infer|content_aigc_new_h20_na61) ;;
    *)
        echo "PixelDiT refuses PIXELDIT_QUEUE=${PIXELDIT_QUEUE:-unset}" >&2
        exit 2
        ;;
esac

PIXELDIT_USER_ID="${PIXELDIT_USER_ID:-522741}"
export PIXELDIT_USER_ID
_pd_jn="${PIXELDIT_JOB_NAME:-}"
case "$PIXELDIT_USER_ID" in
    522741)
        [[ "$_pd_jn" =~ ^pixeldit-[a-z0-9][a-z0-9-]{0,89}$ ]] &&
        [[ "$_pd_jn" != *rawgen* && "$_pd_jn" != *pixelu* && "$_pd_jn" != *imgfm* &&
           "$_pd_jn" != *memory* && "$_pd_jn" != *vedit* && "$_pd_jn" != *looptitan* &&
           "$_pd_jn" != *txtlm* && "$_pd_jn" != *e2ewam* && "$_pd_jn" != *egocraft* ]] || {
            echo "Invalid PIXELDIT_JOB_NAME=$_pd_jn for PIXELDIT_USER_ID=$PIXELDIT_USER_ID" >&2
            exit 2
        }
        ;;
    554774)
        [[ "$_pd_jn" =~ ^rawgen-[a-z0-9][a-z0-9-]{0,92}$ ]] &&
        [[ "$_pd_jn" != rawgen-rawgen-* ]] &&
        [[ "$_pd_jn" != *pixeldit* && "$_pd_jn" != *pixel* && "$_pd_jn" != *pixdit* &&
           "$_pd_jn" != *dit* && "$_pd_jn" != *wave* && "$_pd_jn" != *imgfm* &&
           "$_pd_jn" != *memory* && "$_pd_jn" != *vedit* && "$_pd_jn" != *looptitan* &&
           "$_pd_jn" != *txtlm* && "$_pd_jn" != *e2ewam* && "$_pd_jn" != *egocraft* ]] &&
        [[ ! "$_pd_jn" =~ (^|-)wam($|-) ]] &&
        [[ ! "$_pd_jn" =~ -w[0-9] ]] &&
        [[ ! "$_pd_jn" =~ -(c2i|t2i|train|predict|eval|check)(-|$) ]] || {
            echo "Invalid PIXELDIT_JOB_NAME=$_pd_jn for PIXELDIT_USER_ID=$PIXELDIT_USER_ID" >&2
            exit 2
        }
        ;;
    *)
        echo "Invalid PIXELDIT_USER_ID=$PIXELDIT_USER_ID (allowed: 522741, 554774)" >&2
        exit 2
        ;;
esac
for _pd_bad in debug hold idle sleep dummy occupy reserve agent daemon worker resident; do
    if [[ "$_pd_jn" == *"$_pd_bad"* ]]; then
        echo "Forbidden token '$_pd_bad' in PIXELDIT_JOB_NAME=$_pd_jn" >&2
        exit 2
    fi
done
unset _pd_jn _pd_bad

while IFS= read -r proxy_var; do
    case "${proxy_var,,}" in
        *proxy*) unset -v "$proxy_var" ;;
    esac
done < <(compgen -e)
unset proxy_var PYTHONHOME PYTHONPATH

export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}}"
unset PYTORCH_CUDA_ALLOC_CONF
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export HF_HUB_OFFLINE=1
export HF_ENDPOINT=https://hf-mirror.com
export WANDB_MODE="${WANDB_MODE:-offline}"

export PIXELDIT_BASE=/mnt/fast-backup/panzihao
export PIXELDIT_REPO="$PIXELDIT_BASE/code/PixelDiT"
PIXELDIT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
export PIXELDIT_ROOT

export PIXELDIT_ENV="$PIXELDIT_BASE/envs/pixeldit"
export PIXELDIT_PY="$PIXELDIT_ENV/bin/python"
export PIXELDIT_DATA="${PIXELDIT_DATA:-$PIXELDIT_BASE/data/imagenet}"
export PIXELDIT_PRETRAINED="${PIXELDIT_PRETRAINED:-$PIXELDIT_BASE/pretrained_models}"
export PIXELDIT_DINOV2_REPO="${PIXELDIT_DINOV2_REPO:-$PIXELDIT_PRETRAINED/torch_hub/facebookresearch_dinov2}"
export PIXELDIT_DINOV2_CKPT="${PIXELDIT_DINOV2_CKPT:-$PIXELDIT_PRETRAINED/dinov2_vitb14_pretrain.pth}"
export PIXELDIT_OUT_BASE="$PIXELDIT_BASE/outputs/pixeldit"

export PATH="$PIXELDIT_ENV/bin:$PATH"
export PYTHONPATH="$PIXELDIT_ROOT"

if [[ "${PIXELDIT_QUEUE:-}" == "pailitao_aigc_l20z_subdomain" ]]; then
    # H200/L20X pytorch280 image ships gcc-toolset-13 (breaks Inductor C++ extensions)
    # and container CUDA/cuDNN libs that can shadow the virtualenv's bundled NVIDIA libs.
    PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v gcc-toolset | paste -sd:)
    export PATH
    if [[ -x /usr/bin/gcc && -x /usr/bin/g++ ]]; then
        export CC=/usr/bin/gcc CXX=/usr/bin/g++
    fi
    _pd_libs=$(ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1 /{print $NF; exit}')
    _pd_libs=${_pd_libs:+$(dirname "$_pd_libs")}
    for _pd_d in "$PIXELDIT_ENV"/lib/python*/site-packages/nvidia/*/lib; do
        [[ -d "$_pd_d" ]] && _pd_libs="${_pd_libs:+$_pd_libs:}$_pd_d"
    done
    [[ -n "$_pd_libs" ]] && export LD_LIBRARY_PATH="$_pd_libs"
    unset _pd_libs _pd_d
else
    for _pd_d in "$PIXELDIT_ENV"/lib/python*/site-packages/nvidia/*/lib; do
        [[ -d "$_pd_d" ]] && export LD_LIBRARY_PATH="$_pd_d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    done
    unset _pd_d
fi

export NNODES="${NNODES:-${PIXELDIT_NODES:-1}}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-${PIXELDIT_GPUS_PER_NODE:-8}}"
export NODE_RANK="${NODE_RANK:-0}"
export PIXELDIT_TOTAL_GPUS="${PIXELDIT_TOTAL_GPUS:-$(( NNODES * NPROC_PER_NODE ))}"

CACHE_TAG=$(printf '%s-r%s' "${GIT_COMMIT:?}" "$NODE_RANK" | tr -cd 'A-Za-z0-9._-')
export TORCHINDUCTOR_CACHE_DIR="/tmp/pixeldit-cache-${CACHE_TAG}/inductor"
export TRITON_CACHE_DIR="/tmp/pixeldit-cache-${CACHE_TAG}/triton"
export XDG_CACHE_HOME="/tmp/pixeldit-cache-${CACHE_TAG}/xdg"
export TORCH_HOME="${TORCH_HOME:-$PIXELDIT_PRETRAINED/torch_home}"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
unset CACHE_TAG

pixeldit_require_snapshot() {
    : "${OUT:?Use cluster/ctl.sh}" "${GIT_COMMIT:?}"
    [[ "$OUT" == "$PIXELDIT_BASE"/outputs/pixeldit/* &&
       "$PIXELDIT_ROOT" == "$OUT/_code" &&
       ( "$PWD" == "$PIXELDIT_ROOT" || "$PWD" == "$PIXELDIT_ROOT/"* ) &&
       ! -L "$PIXELDIT_ROOT" &&
       $(stat -c %A -- "$PIXELDIT_ROOT") != *w* &&
       "$GIT_COMMIT" =~ ^([0-9a-f]{40}|[0-9a-f]{64})$ &&
       "$GIT_COMMIT" == "$(< "$OUT/GIT_COMMIT")" ]] || {
        echo "Invalid PixelDiT job snapshot: OUT=$OUT PIXELDIT_ROOT=$PIXELDIT_ROOT PWD=$PWD" >&2
        exit 2
    }
    local py_real
    py_real=$(realpath -e -- "$PIXELDIT_PY" 2>/dev/null || true)
    [[ "$py_real" == /mnt/fast-backup/* ]] || {
        echo "Non-portable PIXELDIT_PY ($PIXELDIT_PY -> ${py_real:-missing}); must resolve under /mnt/fast-backup" >&2
        exit 2
    }
    export PIXELDIT_IMMUTABLE_SNAPSHOT=1
}

pixeldit_torchrun() {
    pixeldit_require_snapshot
    local gpus_per_node="${NPROC_PER_NODE:-8}"
    local nnodes="${NNODES:-1}"
    [[ "$gpus_per_node" == 8 ]] || { echo "Invalid NPROC_PER_NODE=$gpus_per_node (expected 8)" >&2; exit 2; }
    [[ "$nnodes" == 1 ]] || { echo "One-shot PixelDiT jobs require NNODES=1 (got $nnodes)" >&2; return 2; }
    "$PIXELDIT_PY" -B -m torch.distributed.run \
        --standalone --nnodes=1 --nproc-per-node="$gpus_per_node" "$@"
}

export -f pixeldit_require_snapshot pixeldit_torchrun
