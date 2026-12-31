#!/usr/bin/env bash
# Standalone one-shot Nebula MDL submission controller for PixelDiT.
# Standing quota: 4 x 1-node 8-GPU H200-141GB OSS (pailitao_aigc_l20z_subdomain=4).
# Zero-cap queues require explicit per-job user approval (--approved-by-user).
# Persistent / resident worker nodes are strictly prohibited.
set -euo pipefail

BASE=/mnt/fast-backup/panzihao
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
readonly CANONICAL_REGISTRY="$BASE/outputs/pixeldit/_cluster/jobs.jsonl"
readonly CANONICAL_QUOTA="$ROOT/cluster/quota.conf"
REGISTRY="${PIXELDIT_JOBS_REGISTRY:-$CANONICAL_REGISTRY}"
QUOTA_FILE="${PIXELDIT_QUOTA_FILE:-$CANONICAL_QUOTA}"

readonly NEBULA_PROJECT="multi_modal_generateion"
readonly NEBULA_OSS_PROJECT="pailitao_aigc"
readonly NEBULA_OSS_QUEUE="pailitao_aigc_l20z_subdomain"
readonly NEBULA_ALGO="pytorch280"
readonly PRIMARY_USER_ID="522741"
readonly SECONDARY_USER_ID="554774"
readonly NEBULA_NAS_ID="09ccfcf9-7t3x.cn-zhangjiakou.extreme.nas.aliyuncs.com"
readonly NEBULA_NAS_MOUNT="/mnt/fast-backup"
readonly OSS_BUCKET="plt-video-generation"
readonly OSS_ENDPOINT="oss-cn-zhangjiakou-internal.aliyuncs.com"
readonly OSS_BASE="oss://${OSS_BUCKET}/panzihao/pixeldit"
NEBULACTL_BIN="${NEBULACTL_BIN:-}"
OSSUTIL_BIN="${OSSUTIL_BIN:-/usr/bin/ossutil}"

while IFS= read -r variable; do
    case "${variable,,}" in *proxy*) unset -v "$variable" ;; esac
done < <(compgen -e)
unset variable
export PIXELDIT_JOBS_REGISTRY="$REGISTRY" NEBULA_PROJECT PROJECT_NAME="$NEBULA_PROJECT"

jobctl() { /usr/bin/python3 -B "$ROOT/cluster/nebula_jobctl.py" "$@"; }

usage() {
    cat <<'EOF'
Standalone one-shot Nebula MDL controller for PixelDiT (no persistent worker nodes):
  ctl.sh quota                                            Show cluster policy / quota file
  ctl.sh status [TASK_ID|OUT|JOB_NAME ...]                Show registered PixelDiT Nebula jobs
  ctl.sh active-count [QUEUE]                             Count active registered PixelDiT jobs
  ctl.sh active-by-user [QUEUE]                           Show active job counts per user_id (522741 / 554774)
  ctl.sh suggest-user [QUEUE]                             Suggest next user_id (default 522741)
  ctl.sh log <TASK_ID|OUT|JOB_NAME> [LINES]               Tail job.log (with OSS fallback; 0 = full)
  ctl.sh sync-oss <TASK_ID|OUT|JOB_NAME>                  Pull OSS H200 run outputs down into local OUT
  ctl.sh sync-env-oss                                     Pack & upload portable pixeldit virtualenv tar to OSS for H200
  ctl.sh sync-assets-oss                                  Pack & upload offline DINOv2 hub repo + weights tar to OSS for H200
  ctl.sh sync-eval-assets-oss                             Pack & upload offline InceptionV3 weights + ADM reference stats tar to OSS for H200
  ctl.sh resume-job [OPTS] <TASK_ID|OUT|JOB_NAME>         Losslessly resume a killed/preempted job from frozen snapshot & OSS run
  ctl.sh stop <TASK_ID|OUT|JOB_NAME>                      Stop ONLY registered pixeldit-* (522741) or rawgen-* (554774) jobs

  ctl.sh launch-c2i            [OPTS] OUT c2i/configs/...yaml [extra launch_c2i.sh / main.py fit args ...]
  ctl.sh launch-c2i-cfg-search [OPTS] OUT c2i/configs/...yaml --ckpt <path> [extra cfg_search args ...]
  ctl.sh launch-c2i-predict    [OPTS] OUT c2i/configs/...yaml [extra main.py predict args ...]
  ctl.sh launch-t2i            [OPTS] OUT t2i/configs/...yaml [extra train.py args ...]
  ctl.sh launch-check          [OPTS] OUT
  ctl.sh launch-job            [OPTS] OUT cluster/jobs/SCRIPT.sh [args ...]

Common OPTS (before OUT):
  --queue <pailitao_aigc_l20z_subdomain|A800_AIGC_infer|A100_AIGC_infer|A100_AIGC_infer_1|content_aigc_new_h20_na61>
                                                          Nebula queue (required; standing 4-slot H200 = pailitao_aigc_l20z_subdomain)
  --user-id <522741|554774>                               Nebula user_id (default: 522741; 554774 paused unless PIXELDIT_ALLOW_SECONDARY_USER=1)
  --gpus 8                                                GPUs per node (must be 8)
  --name <tag>                                            Job name = pixeldit-<tag> (522741) or rawgen-<tag> (554774)
  --oss-data <auto|none|in256|in512>                      OSS ImageNet staging on H200 (default: auto from config)
  --approved-by-user                                      Required for live submission to a zero-quota queue
  --dry-run                                               Create read-only snapshot & package without calling nebulactl
EOF
}

invalid() { echo "$*" >&2; exit 2; }

queue_template() {
    case "$1" in
        pailitao_aigc_l20z_subdomain)
            printf '%s' "$ROOT/cluster/cluster_8_h200.json"
            ;;
        content_aigc_new_h20_na61)
            printf '%s' "$ROOT/cluster/cluster_8_h20.json"
            ;;
        A800_AIGC_infer)
            printf '%s' "$ROOT/cluster/cluster_8_a800.json"
            ;;
        A100_AIGC_infer_1|A100_AIGC_infer)
            printf '%s' "$ROOT/cluster/cluster_8_a100.json"
            ;;
        *)
            invalid "Refusing unknown queue '${1:-unset}' (allowed: pailitao_aigc_l20z_subdomain, A800_AIGC_infer, A100_AIGC_infer, A100_AIGC_infer_1, content_aigc_new_h20_na61)"
            ;;
    esac
}

queue_project() {
    case "$1" in
        pailitao_aigc_l20z_subdomain) printf '%s' "$NEBULA_OSS_PROJECT" ;;
        *) printf '%s' "$NEBULA_PROJECT" ;;
    esac
}

is_oss_queue() {
    [[ "${1:-}" == "$NEBULA_OSS_QUEUE" ]]
}

load_oss_keys() {
    if [[ -z "${OSS_AK_ID:-}" || -z "${OSS_AK_SECRET:-}" ]]; then
        local keys_file="${OSS_KEYS:-$HOME/.oss_plt_keys.env}"
        [[ -f "$keys_file" ]] && { set -a; source "$keys_file"; set +a; }
    fi
    [[ -n "${OSS_AK_ID:-}" && -n "${OSS_AK_SECRET:-}" ]] ||
        invalid "Missing OSS_AK_ID / OSS_AK_SECRET (set env or $HOME/.oss_plt_keys.env)"
    [[ -x "$OSSUTIL_BIN" ]] || invalid "Missing ossutil binary at $OSSUTIL_BIN on login host"
}

oss_cli() {
    "$OSSUTIL_BIN" -e "$OSS_ENDPOINT" -i "$OSS_AK_ID" -k "$OSS_AK_SECRET" "$@"
}

queue_quota() {
    local cap
    cap=$(awk -F= -v q="$1" '$1 == q && NF == 2 { print $2 }' "$QUOTA_FILE") ||
        invalid "Cannot read queue quotas from $QUOTA_FILE"
    [[ "$cap" =~ ^(0|[1-9][0-9]*)$ ]] || invalid "Missing or invalid quota for $1"
    case "$1" in
        pailitao_aigc_l20z_subdomain)
            [[ "$cap" =~ ^[0-4]$ ]] || invalid "H200 OSS quota must be in [0, 4] (got $cap)"
            ;;
        *)
            [[ "$cap" == 0 ]] || invalid "Queue $1 must stay at quota 0 until explicitly allocated"
            ;;
    esac
    printf '%s' "$cap"
}

validate_user_id() {
    local uid="${1:-}"
    case "$uid" in
        "$PRIMARY_USER_ID") ;;
        "$SECONDARY_USER_ID")
            if [[ "${PIXELDIT_ALLOW_SECONDARY_USER:-0}" != "1" ]]; then
                invalid "Refusing --user-id '$uid': dual-user submission is temporarily paused; use songtian.pzh (user_id=$PRIMARY_USER_ID) only"
            fi
            ;;
        *) invalid "Unsupported --user-id '$uid' (allowed: $PRIMARY_USER_ID; $SECONDARY_USER_ID paused)" ;;
    esac
}

validate_job_name() {
    local jn="$1" uid="${2:-$PRIMARY_USER_ID}"
    validate_user_id "$uid"
    local bad
    for bad in debug hold idle sleep dummy occupy reserve agent daemon worker resident; do
        [[ "$jn" != *"$bad"* ]] || invalid "Forbidden token '$bad' in job_name '$jn'"
    done
    if [[ "$uid" == "$PRIMARY_USER_ID" ]]; then
        [[ "$jn" =~ ^pixeldit-[a-z0-9][a-z0-9-]{0,89}$ ]] ||
            invalid "Invalid job_name '$jn' for user_id=$uid (must match ^pixeldit-[a-z0-9][a-z0-9-]{0,89}$)"
        for bad in rawgen pixelu imgfm memory vedit looptitan txtlm e2ewam egocraft; do
            [[ "$jn" != *"$bad"* ]] || invalid "Disallowed cross-namespace/peer token '$bad' in job_name '$jn' for user_id=$uid"
        done
    else
        [[ "$jn" =~ ^rawgen-[a-z0-9][a-z0-9-]{0,92}$ ]] ||
            invalid "Invalid job_name '$jn' for user_id=$uid (must match ^rawgen-[a-z0-9][a-z0-9-]{0,92}$)"
        if [[ "$jn" =~ ^rawgen-rawgen- ]]; then
            invalid "Duplicate prefix in job_name '$jn' for user_id=$uid"
        fi
        for bad in pixeldit pixel pixdit dit wave imgfm memory vedit looptitan txtlm e2ewam egocraft; do
            [[ "$jn" != *"$bad"* ]] || invalid "Forbidden overlapping/peer token '$bad' in job_name '$jn' for user_id=$uid"
        done
        if [[ "$jn" =~ (^|-)wam($|-) || "$jn" =~ -w[0-9] || "$jn" =~ -(c2i|t2i|train|predict|eval|check)(-|$) ]]; then
            invalid "Forbidden overlapping naming pattern in job_name '$jn' for user_id=$uid"
        fi
    fi
}

sanitize_tag() {
    printf '%s' "$1" | tr '[:upper:]_.' '[:lower:]--' | sed -E 's/[^a-z0-9-]+/-/g; s/^-+//; s/-+$//; s/-{2,}/-/g' | cut -c1-76
}

find_nebulactl() {
    if [[ -n "$NEBULACTL_BIN" ]]; then
        printf '%s' "$NEBULACTL_BIN"
        return 0
    fi
    if command -v nebulactl >/dev/null 2>&1; then
        command -v nebulactl
        return 0
    fi
    local d
    for d in /usr/local/bin /opt/conda/envs/python3.10/bin /opt/venv/*/bin; do
        if [[ -x "$d/nebulactl" ]]; then
            printf '%s' "$d/nebulactl"
            return 0
        fi
    done
    invalid "nebulactl not found in PATH"
}

clean_head() {
    local changes
    changes=$(git -C "$ROOT" status --porcelain --untracked-files=all)
    [[ -z "$changes" ]] || invalid "Commit or clean all working-tree changes in $ROOT before submission"
    commit=$(git -C "$ROOT" rev-parse --verify HEAD) || invalid "A committed HEAD is required"
}

snapshot() {
    local revision
    clean_head
    [[ "$1" != *$'\n'* ]] || invalid "Invalid output path"
    out=$(realpath -m -- "$1")
    [[ "$out" == "$BASE/outputs/pixeldit/"* && ! -e "$out" ]] ||
        invalid "OUT must be a fresh directory under $BASE/outputs/pixeldit/ (got: $out)"
    mkdir -p -- "$(dirname -- "$out")"
    mkdir -- "$out"
    code="$out/_code"
    mkdir -- "$code"
    git -C "$ROOT" archive HEAD | tar -x -C "$code"
    revision=$(git -C "$ROOT" rev-parse HEAD)
    [[ "$revision" == "$commit" ]] || invalid "HEAD changed while archiving"
    printf '%s\n' "$commit" > "$out/GIT_COMMIT"
    printf '{"commit": "%s", "dirty": false}\n' "$commit" > "$code/source-revision.json"
    chmod -R a-w "$code"
    chmod a-w "$out/GIT_COMMIT"
}

job_input() {
    local path
    path=$(realpath -e -- "$1") || invalid "Missing job input: $1"
    [[ "$path" == "$BASE/"* &&
       "$path" != "$BASE/code/PixelU"* &&
       "$path" != "$BASE/code/Memory"* &&
       "$path" != "$BASE/code/LoopTitan"* &&
       "$path" != "$BASE/code/E2EWAM"* &&
       "$path" != "$BASE/outputs/memory"* &&
       "$path" != "$BASE/outputs/looptitan"* ]] ||
        invalid "Invalid job input (must reside under $BASE and outside peer projects): $path"
    printf '%s' "$path"
}

repo_rel_file() {
    local rel="$1" pattern="$2"
    [[ "$rel" =~ $pattern && -f "$ROOT/$rel" && "$(realpath -e -- "$ROOT/$rel")" == "$ROOT/$rel" ]] ||
        invalid "Invalid repo-relative file '$rel'"
}

sync_env_oss() {
    load_oss_keys
    local env_dir="$BASE/envs/pixeldit"
    local h3_dir="$BASE/envs/h3"
    [[ -x "$env_dir/bin/python" ]] || invalid "Missing portable env at $env_dir"
    local py_real
    py_real=$(realpath -e -- "$env_dir/bin/python")
    [[ "$py_real" == /mnt/fast-backup/* ]] || invalid "Non-portable env python: $py_real"

    local tmp_tar="/dev/shm/pixeldit_env_$$.tar"
    trap 'rm -f "$tmp_tar"' EXIT
    echo "Packing portable PixelDiT environment (+ minimal base Python 3.12 runtime) into $tmp_tar..."
    tar -C / -cf "$tmp_tar" \
        --exclude='*/__pycache__' \
        --exclude='*.pyc' \
        --exclude="${h3_dir#/}/lib/python3.12/site-packages" \
        --exclude="${h3_dir#/}/lib/python3.12/test" \
        "${env_dir#/}" \
        "${h3_dir#/}/bin/python" \
        "${h3_dir#/}/bin/python3" \
        "${h3_dir#/}/bin/python3.12" \
        "${h3_dir#/}/include" \
        "${h3_dir#/}/lib/python3.12" \
        "${h3_dir#/}/lib/libpython3.12.so"* \
        "${h3_dir#/}/lib/libffi.so"* \
        "${h3_dir#/}/lib/libssl.so"* \
        "${h3_dir#/}/lib/libcrypto.so"* \
        "${h3_dir#/}/lib/libz.so"* \
        "${h3_dir#/}/lib/libbz2.so"* \
        "${h3_dir#/}/lib/liblzma.so"* \
        "${h3_dir#/}/lib/libsqlite3.so"* \
        "${h3_dir#/}/lib/libexpat.so"* \
        2>/dev/null || tar -C / -cf "$tmp_tar" \
        --exclude='*/__pycache__' \
        --exclude='*.pyc' \
        --exclude="${h3_dir#/}/lib/python3.12/site-packages" \
        --exclude="${h3_dir#/}/lib/python3.12/test" \
        "${env_dir#/}" \
        "${h3_dir#/}/bin" \
        "${h3_dir#/}/include" \
        "${h3_dir#/}/lib"

    local sz
    sz=$(du -h "$tmp_tar" | cut -f1)
    echo "Uploading $tmp_tar ($sz) -> ${OSS_BASE}/envs/pixeldit_env.tar..."
    oss_cli cp -f "$tmp_tar" "${OSS_BASE}/envs/pixeldit_env.tar" --parallel 16 --part-size 67108864 --bigfile-threshold 10737418240
    rm -f "$tmp_tar"
    trap - EXIT
    echo "Uploaded ${OSS_BASE}/envs/pixeldit_env.tar ($sz)"
}

sync_assets_oss() {
    load_oss_keys
    local repo_dir="$BASE/pretrained_models/torch_hub/facebookresearch_dinov2"
    local ckpt_file="$BASE/pretrained_models/dinov2_vitb14_pretrain.pth"
    [[ -f "$repo_dir/hubconf.py" ]] || invalid "Missing DINOv2 hub repo at $repo_dir"
    [[ -f "$ckpt_file" ]] || invalid "Missing DINOv2 weights at $ckpt_file"

    local tmp_tar="/dev/shm/pixeldit_dinov2_$$.tar"
    trap 'rm -f "$tmp_tar"' EXIT
    echo "Packing offline DINOv2 repo + weights into $tmp_tar..."
    tar -C / -cf "$tmp_tar" \
        --exclude='*/.git' \
        --exclude='*/__pycache__' \
        --exclude='*.pyc' \
        "${repo_dir#/}" \
        "${ckpt_file#/}"
    local sz
    sz=$(du -h "$tmp_tar" | cut -f1)
    echo "Uploading $tmp_tar ($sz) -> ${OSS_BASE}/assets/dinov2_vitb14.tar..."
    oss_cli cp -f "$tmp_tar" "${OSS_BASE}/assets/dinov2_vitb14.tar" --parallel 16 --part-size 67108864 --bigfile-threshold 10737418240
    rm -f "$tmp_tar"
    trap - EXIT
    echo "Uploaded ${OSS_BASE}/assets/dinov2_vitb14.tar ($sz)"
}

sync_eval_assets_oss() {
    load_oss_keys
    local weights_file="$BASE/pretrained_models/weights-inception-2015-12-05-6726825d.pth"
    local adm_dir="$BASE/pretrained_models/adm_eval"
    local stats256="$adm_dir/adm_in256_stats.npz"
    local virtual256="$adm_dir/VIRTUAL_imagenet256_labeled.npz"
    [[ -f "$weights_file" ]] || invalid "Missing InceptionV3 weights at $weights_file"
    if [[ ! -f "$stats256" ]]; then
        [[ -f "$virtual256" ]] || invalid "Missing both $stats256 and $virtual256"
        "$BASE/envs/pixeldit/bin/python" - "$virtual256" "$stats256" <<'PY'
import sys, numpy as np
with np.load(sys.argv[1]) as d:
    np.savez(sys.argv[2], mu=d["mu"], sigma=d["sigma"])
PY
    fi

    local tmp_tar="/dev/shm/pixeldit_eval_in256_$$.tar"
    trap 'rm -f "$tmp_tar"' EXIT
    local tar_inputs=("${weights_file#/}" "${stats256#/}")
    local stats512=""
    for cand in "$adm_dir/adm_in512_stats.npz" "$adm_dir/in512_stats.npz"; do
        if [[ -f "$cand" ]]; then
            stats512="$cand"
            tar_inputs+=("${stats512#/}")
            break
        fi
    done
    echo "Packing offline InceptionV3 weights + ADM reference stats into $tmp_tar..."
    tar -C / -cf "$tmp_tar" "${tar_inputs[@]}"
    local sz
    sz=$(du -h "$tmp_tar" | cut -f1)
    echo "Uploading $tmp_tar ($sz) -> ${OSS_BASE}/assets/eval_in256.tar..."
    oss_cli cp -f "$tmp_tar" "${OSS_BASE}/assets/eval_in256.tar" --parallel 16 --part-size 67108864 --bigfile-threshold 10737418240
    rm -f "$tmp_tar"
    trap - EXIT
    echo "Uploaded ${OSS_BASE}/assets/eval_in256.tar ($sz)"
}

submit_oneshot() {
    local queue="$1" gpus="$2" job_name="$3" user_id="$4" dry_run="$5" body="$6" quota_mode="$7"
    local resumed_from="${8:-}" resume_attempt="${9:-0}" oss_data="${10:-none}" oss_dinov2="${11:-0}" oss_eval="${12:-0}" oss_stage_ckpt="${13:-}"
    local nodes=1
    local tpl project oss_run_prefix=""
    tpl=$(queue_template "$queue")
    project=$(queue_project "$queue")
    [[ -f "$tpl" ]] || invalid "Missing resource template: $tpl"

    local pkg="$out/_nebula"
    mkdir -p "$pkg"
    printf '%s\n' "$body" > "$pkg/body.cmd"
    chmod 0644 "$pkg/body.cmd"

    cat > "$pkg/entry.py" <<'PY'
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
proc = subprocess.run(["bash", os.path.join(here, "run.sh")])
sys.exit(proc.returncode)
PY

    if is_oss_queue "$queue"; then
        local run_tag oss_snap oss_has_stage_ckpt=0
        run_tag=$(basename -- "$out")
        oss_snap="${OSS_BASE}/snapshots/${run_tag}/code.tar"
        oss_run_prefix="${OSS_BASE}/runs/${run_tag}"
        if [[ -n "$oss_stage_ckpt" ]]; then
            oss_has_stage_ckpt=1
        fi
        if [[ "$dry_run" != "1" ]]; then
            load_oss_keys
            if [[ -z "$resumed_from" ]] || ! oss_cli stat "$oss_snap" >/dev/null 2>&1; then
                local code_tar="/dev/shm/pixeldit_code_${run_tag}_$$.tar"
                tar -cf "$code_tar" -C "$out" _code GIT_COMMIT
                oss_cli cp -f "$code_tar" "$oss_snap" >/dev/null
                rm -f "$code_tar"
            fi
            if [[ "$oss_has_stage_ckpt" == "1" ]]; then
                if [[ -z "$resumed_from" ]] || ! oss_cli stat "$oss_run_prefix/inputs/eval.ckpt._OSS_COMPLETE" >/dev/null 2>&1; then
                    echo "Staging checkpoint $oss_stage_ckpt -> $oss_run_prefix/inputs/eval.ckpt ..."
                    oss_cli cp -f "$oss_stage_ckpt" "$oss_run_prefix/inputs/eval.ckpt" --parallel 16 --part-size 67108864 --bigfile-threshold 10737418240 >/dev/null
                    local ckpt_meta="/dev/shm/pixeldit_eval_ckpt_meta_$$.json"
                    /usr/bin/python3 - "$oss_stage_ckpt" "$ckpt_meta" <<'PY'
import hashlib, json, os, sys, time
src, dst = sys.argv[1], sys.argv[2]
size = os.path.getsize(src)
chunk = 4 * 1024 * 1024
h = hashlib.sha256()
h.update(f"size:{size}:".encode("ascii"))
with open(src, "rb") as f:
    if size <= 2 * chunk:
        h.update(f.read())
    else:
        h.update(f.read(chunk))
        f.seek(size - chunk)
        h.update(f.read(chunk))
with open(dst, "w", encoding="utf-8") as out_f:
    json.dump(
        {
            "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "checkpoint": "inputs/eval.ckpt",
            "size": size,
            "sha256_head_tail": h.hexdigest(),
        },
        out_f,
    )
    out_f.write("\n")
PY
                    oss_cli cp -f "$ckpt_meta" "$oss_run_prefix/inputs/eval.ckpt._OSS_COMPLETE" >/dev/null
                    rm -f "$ckpt_meta"
                fi
            fi
            cp -f "$OSSUTIL_BIN" "$pkg/ossutil"
            chmod 0755 "$pkg/ossutil"
        fi
        {
            printf '#!/usr/bin/env bash\n'
            printf 'set -uo pipefail\n'
            printf 'umask 0022\n'
            printf 'HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)\n'
            printf 'unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy PYTHONHOME PYTHONPATH\n'
            printf 'export OUT=%q GIT_COMMIT=%q PIXELDIT_JOB_NAME=%q PIXELDIT_USER_ID=%q PIXELDIT_QUEUE=%q\n' \
                "$out" "$commit" "$job_name" "$user_id" "$queue"
            printf 'export PIXELDIT_NODES=1 PIXELDIT_GPUS_PER_NODE=%q PIXELDIT_TOTAL_GPUS=%q\n' "$gpus" "$gpus"
            printf 'export NNODES=1 NPROC_PER_NODE=%q NODE_RANK=0\n' "$gpus"
            printf 'unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE\n'
            printf 'source "$HERE/oss_keys.env"\n'
            printf 'export OSS_AK_ID OSS_AK_SECRET\n'
            printf 'OSS_BASE=%q\n' "$OSS_BASE"
            printf 'OSS_SNAP=%q\n' "$oss_snap"
            printf 'OSS_RUN=%q\n' "$oss_run_prefix"
            printf 'OSS_EP=%q\n' "$OSS_ENDPOINT"
            printf 'mkdir -p /tmp/pixeldit_oss "$OUT" /mnt/fast-backup/panzihao/data/imagenet /mnt/fast-backup/panzihao/pretrained_models\n'
            printf 'rm -f "$OUT/exit_code" "$OUT/exit_code.rank0"\n'
            printf 'cp -f "$HERE/ossutil" /tmp/pixeldit_oss/ossutil && chmod +x /tmp/pixeldit_oss/ossutil\n'
            printf 'oss() { /tmp/pixeldit_oss/ossutil -e "$OSS_EP" -i "$OSS_AK_ID" -k "$OSS_AK_SECRET" "$@"; }\n'
            printf 'oss_pull_dir() {\n'
            printf '  local src="$1" dst="$2" try\n'
            printf '  for try in 1 2 3; do\n'
            printf '    oss cp -r -f -u "$src" "$dst" --jobs 32 --parallel 16 --part-size 67108864 --bigfile-threshold 10737418240 >/dev/null && return 0\n'
            printf '    echo "oss_pull_dir $src retry $try" >&2\n'
            printf '    sleep 2\n'
            printf '  done\n'
            printf '  return 1\n'
            printf '}\n'
            printf 'NODE_INFO_FILE="$OUT/node_info.txt"\n'
            printf 'JOB_LOG_FILE="$OUT/job.log"\n'
            printf '{\n'
            printf '  echo "[$(date -u +%%FT%%TZ)] job_name=$PIXELDIT_JOB_NAME user_id=$PIXELDIT_USER_ID queue=$PIXELDIT_QUEUE host=$(hostname) ip=$(hostname -I 2>/dev/null | awk '\''{print $1}'\'')"\n'
            printf '  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv 2>&1 || true\n'
            printf '  df -h / /tmp /dev/shm 2>&1 || true\n'
            printf '  free -g 2>&1 || true\n'
            printf '} > "$NODE_INFO_FILE" 2>&1\n'
            printf 'oss cp -f "$NODE_INFO_FILE" "$OSS_RUN/outputs/node_info.txt" >/dev/null 2>&1 || true\n'
            printf 'if [[ ! -x /mnt/fast-backup/panzihao/envs/pixeldit/bin/python ]]; then\n'
            printf '  echo "[$(date -u +%%FT%%TZ)] Pulling pixeldit_env.tar from OSS..." | tee -a "$JOB_LOG_FILE"\n'
            printf '  oss cp -f "$OSS_BASE/envs/pixeldit_env.tar" /tmp/pixeldit_oss/env.tar --parallel 16 --part-size 67108864 >/dev/null\n'
            printf '  tar -xf /tmp/pixeldit_oss/env.tar -C /\n'
            printf '  rm -f /tmp/pixeldit_oss/env.tar\n'
            printf 'fi\n'
            printf 'PIXELDIT_OSS_DINOV2=%q\n' "$oss_dinov2"
            printf 'PIXELDIT_OSS_EVAL=%q\n' "$oss_eval"
            printf 'PIXELDIT_OSS_STAGE_CKPT=%q\n' "$oss_has_stage_ckpt"
            printf 'PIXELDIT_OSS_DATA=%q\n' "$oss_data"
            printf 'if [[ "$PIXELDIT_OSS_DINOV2" == "1" && ! -f /mnt/fast-backup/panzihao/pretrained_models/dinov2_vitb14_pretrain.pth ]]; then\n'
            printf '  echo "[$(date -u +%%FT%%TZ)] Pulling offline DINOv2 assets from OSS..." | tee -a "$JOB_LOG_FILE"\n'
            printf '  oss cp -f "$OSS_BASE/assets/dinov2_vitb14.tar" /tmp/pixeldit_oss/dinov2.tar --parallel 16 --part-size 67108864 >/dev/null\n'
            printf '  tar -xf /tmp/pixeldit_oss/dinov2.tar -C /\n'
            printf '  rm -f /tmp/pixeldit_oss/dinov2.tar\n'
            printf 'fi\n'
            printf 'if [[ "$PIXELDIT_OSS_EVAL" == "1" && ( ! -f /mnt/fast-backup/panzihao/pretrained_models/weights-inception-2015-12-05-6726825d.pth || ! -f /mnt/fast-backup/panzihao/pretrained_models/adm_eval/adm_in256_stats.npz ) ]]; then\n'
            printf '  echo "[$(date -u +%%FT%%TZ)] Pulling offline InceptionV3 + ADM reference eval assets from OSS..." | tee -a "$JOB_LOG_FILE"\n'
            printf '  oss cp -f "$OSS_BASE/assets/eval_in256.tar" /tmp/pixeldit_oss/eval_in256.tar --parallel 16 --part-size 67108864 >/dev/null\n'
            printf '  tar -xf /tmp/pixeldit_oss/eval_in256.tar -C /\n'
            printf '  rm -f /tmp/pixeldit_oss/eval_in256.tar\n'
            printf 'fi\n'
            printf 'if [[ "$PIXELDIT_OSS_STAGE_CKPT" == "1" ]]; then\n'
            printf '  mkdir -p "$OUT/inputs"\n'
            printf '  echo "[$(date -u +%%FT%%TZ)] Pulling staged eval checkpoint from OSS..." | tee -a "$JOB_LOG_FILE"\n'
            printf '  oss cp -f "$OSS_RUN/inputs/eval.ckpt" "$OUT/inputs/eval.ckpt" --parallel 16 --part-size 67108864 --bigfile-threshold 10737418240 >/dev/null\n'
            printf '  oss cp -f "$OSS_RUN/inputs/eval.ckpt._OSS_COMPLETE" "$OUT/inputs/eval.ckpt._OSS_COMPLETE" >/dev/null\n'
            printf 'fi\n'
            printf 'if [[ "$PIXELDIT_OSS_DATA" == "in256" ]]; then\n'
            printf '  DST_LINK=/mnt/fast-backup/panzihao/data/imagenet/irepa_memmap\n'
            printf '  if [[ ! -f "$DST_LINK/train_images.u8" || "$(stat -c %%s "$DST_LINK/train_images.u8" 2>/dev/null || echo 0)" != "251887681536" ]]; then\n'
            printf '    SHM_FREE_KB=$(df -k /dev/shm | awk '\''NR==2 {print $4}'\'')\n'
            printf '    if (( SHM_FREE_KB >= 293601280 )); then\n'
            printf '      STAGE_DIR=/dev/shm/pixeldit_data/irepa_memmap\n'
            printf '    else\n'
            printf '      STAGE_DIR="$DST_LINK"\n'
            printf '    fi\n'
            printf '    mkdir -p "$STAGE_DIR"\n'
            printf '    echo "[$(date -u +%%FT%%TZ)] Staging ImageNet-256 memmap from OSS pmfm_memmap256 -> $STAGE_DIR..." | tee -a "$JOB_LOG_FILE"\n'
            printf '    oss_pull_dir "oss://%s/panzihao/data/imagenet/pmfm_memmap256/" "$STAGE_DIR/"\n' "$OSS_BUCKET"
            printf '    if [[ "$STAGE_DIR" != "$DST_LINK" ]]; then\n'
            printf '      rm -rf "$DST_LINK" && ln -s "$STAGE_DIR" "$DST_LINK"\n'
            printf '    fi\n'
            printf '  fi\n'
            printf 'elif [[ "$PIXELDIT_OSS_DATA" == "in512" ]]; then\n'
            printf '  DST_512=/mnt/fast-backup/panzihao/data/imagenet/imagenet512\n'
            printf '  if [[ ! -f "$DST_512/state.json" ]]; then\n'
            printf '    mkdir -p "$DST_512"\n'
            printf '    echo "[$(date -u +%%FT%%TZ)] Staging ImageNet-512 Arrow shards from OSS -> $DST_512..." | tee -a "$JOB_LOG_FILE"\n'
            printf '    oss_pull_dir "oss://%s/panzihao/data/imagenet/imagenet512/" "$DST_512/"\n' "$OSS_BUCKET"
            printf '  fi\n'
            printf 'fi\n'
            printf 'echo "[$(date -u +%%FT%%TZ)] Pulling read-only code snapshot from OSS..." | tee -a "$JOB_LOG_FILE"\n'
            printf 'rm -rf "$OUT/_code" "$OUT/GIT_COMMIT"\n'
            printf 'oss cp -f "$OSS_SNAP" /tmp/pixeldit_oss/code.tar >/dev/null\n'
            printf 'tar -xf /tmp/pixeldit_oss/code.tar -C "$OUT"\n'
            printf 'rm -f /tmp/pixeldit_oss/code.tar\n'
            printf 'chmod -R a-w "$OUT/_code" && chmod a-w "$OUT/GIT_COMMIT"\n'
            cat <<'OSS_PREFLIGHT'
OSS_PY=/mnt/fast-backup/panzihao/envs/pixeldit/bin/python
[[ -x "$OSS_PY" ]] || OSS_PY=/usr/bin/python3
ckpt_digest_json() {
  local ckpt_path="$1" rel="$2" sig="$3" dst="$4"
  "$OSS_PY" - "$ckpt_path" "$rel" "$sig" "$dst" <<'PY'
import hashlib, json, os, sys, time
path, rel, sig, dst = sys.argv[1:]
size = os.path.getsize(path)
chunk = 4 * 1024 * 1024
h = hashlib.sha256()
h.update(f"size:{size}:".encode("ascii"))
with open(path, "rb") as f:
    if size <= 2 * chunk:
        h.update(f.read())
    else:
        h.update(f.read(chunk))
        f.seek(size - chunk)
        h.update(f.read(chunk))
tmp = f"{dst}.tmp.{os.getpid()}"
with open(tmp, "w", encoding="utf-8") as out_f:
    json.dump(
        {
            "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "checkpoint": rel,
            "size": size,
            "sha256_head_tail": h.hexdigest(),
            "sig": sig,
        },
        out_f,
    )
    out_f.write("\n")
    out_f.flush()
    os.fsync(out_f.fileno())
os.replace(tmp, dst)
PY
}
verify_ckpt_manifest() {
  local ckpt_path="$1" sentinel="${1}._OSS_COMPLETE"
  [[ -f "$ckpt_path" && -f "$sentinel" ]] || return 1
  "$OSS_PY" - "$ckpt_path" "$sentinel" <<'PY'
import hashlib, json, os, sys
path, sentinel = sys.argv[1], sys.argv[2]
try:
    meta = json.load(open(sentinel, encoding="utf-8"))
except Exception:
    sys.exit(1)
if not isinstance(meta, dict):
    sys.exit(1)
size = os.path.getsize(path)
if "size" in meta and int(meta["size"]) != size:
    sys.exit(1)
expected_digest = meta.get("sha256_head_tail")
if expected_digest:
    chunk = 4 * 1024 * 1024
    h = hashlib.sha256()
    h.update(f"size:{size}:".encode("ascii"))
    with open(path, "rb") as f:
        if size <= 2 * chunk:
            h.update(f.read())
        else:
            h.update(f.read(chunk))
            f.seek(size - chunk)
            h.update(f.read(chunk))
    if h.hexdigest() != expected_digest:
        sys.exit(1)
sys.exit(0)
PY
}
if [[ "$PIXELDIT_OSS_STAGE_CKPT" == "1" ]]; then
  verify_ckpt_manifest "$OUT/inputs/eval.ckpt" || {
    echo "[$(date -u +%FT%TZ)] ERROR: staged eval.ckpt failed _OSS_COMPLETE integrity verification" | tee -a "$JOB_LOG_FILE" >&2
    exit 1
  }
fi
oss_ls_rc=0
oss_ls_out=$(oss ls "$OSS_RUN/outputs/run/" 2>&1) || oss_ls_rc=$?
if (( oss_ls_rc != 0 )); then
  echo "[$(date -u +%FT%TZ)] ERROR: failed to query prior OSS run outputs (rc=$oss_ls_rc): $oss_ls_out" | tee -a "$JOB_LOG_FILE" >&2
  exit 1
fi
if printf '%s\n' "$oss_ls_out" | grep -q "oss://"; then
  echo "[$(date -u +%FT%TZ)] Restoring prior OSS run outputs for preemption recovery..." | tee -a "$JOB_LOG_FILE"
  mkdir -p "$OUT/run"
  oss_pull_dir "$OSS_RUN/outputs/run/" "$OUT/run/" || {
    echo "[$(date -u +%FT%TZ)] ERROR: failed to restore prior OSS run outputs" | tee -a "$JOB_LOG_FILE" >&2
    exit 1
  }
  # Quarantine any checkpoint file missing or failing its _OSS_COMPLETE generation manifest (size + sha256).
  while IFS= read -r ckpt_file; do
    [[ -f "$ckpt_file" ]] || continue
    if ! verify_ckpt_manifest "$ckpt_file"; then
      mkdir -p "$OUT/run/_quarantine_incomplete"
      mv "$ckpt_file" "$OUT/run/_quarantine_incomplete/$(basename "$ckpt_file").$(date +%s)"
      rm -f "${ckpt_file}._OSS_COMPLETE"
      echo "[preflight] Quarantined incomplete/mismatched checkpoint failing _OSS_COMPLETE verification: $ckpt_file" | tee -a "$JOB_LOG_FILE"
    else
      rel="${ckpt_file#"$OUT/"}"
      sig=$(stat -c '%s:%Y:%i' "$ckpt_file" 2>/dev/null || true)
      if [[ -n "$sig" ]]; then
        printf '%s' "$sig" > "/tmp/pixeldit_oss/synced_$(printf '%s' "$rel" | tr '/' '_')"
      fi
    fi
  done < <(find "$OUT/run" -maxdepth 4 -type f \( -name '*.ckpt' -o -name '*.pth' \) ! -name '.*' ! -name '*._oss_upload_tmp*' ! -path '*/_quarantine_incomplete/*')
fi
sync_one_ckpt_atomic() {
  local ckpt="$1"
  [[ -s "$ckpt" ]] || return 1
  local rel="${ckpt#"$OUT/"}"
  local key
  key=$(printf '%s' "$rel" | tr '/' '_')
  local marker="/tmp/pixeldit_oss/synced_${key}"
  local sig
  sig=$(stat -c '%s:%Y:%i' "$ckpt" 2>/dev/null || return 1)
  if [[ -f "$marker" && "$(cat "$marker" 2>/dev/null || true)" == "$sig" ]]; then
    return 0
  fi
  # Pin exact inode with a PID-unique same-dir hardlink so concurrent os.replace / final_upload cannot tear multipart upload.
  local snap="${ckpt}._oss_upload_tmp.$$"
  rm -f "$snap"
  ln -f "$ckpt" "$snap" 2>/dev/null || return 1
  local snap_sig
  snap_sig=$(stat -c '%s:%Y:%i' "$snap" 2>/dev/null || { rm -f "$snap"; return 1; })
  if ! oss cp -f "$snap" "$OSS_RUN/outputs/$rel" --parallel 8 --part-size 67108864 --bigfile-threshold 10737418240 >/dev/null 2>&1; then
    rm -f "$snap"
    return 1
  fi
  if ! ckpt_digest_json "$snap" "$rel" "$snap_sig" "${ckpt}._OSS_COMPLETE"; then
    rm -f "$snap"
    return 1
  fi
  rm -f "$snap"
  oss cp -f "${ckpt}._OSS_COMPLETE" "$OSS_RUN/outputs/${rel}._OSS_COMPLETE" >/dev/null 2>&1 || return 1
  printf '%s' "$snap_sig" > "$marker"
  return 0
}
sync_outputs_once() {
  local blocking="${1:-}"
  (
    local sync_rc=0
    if [[ "$blocking" == "--blocking" ]]; then
      if ! flock -w 60 9; then
        echo "[sync] ERROR: blocking sync timed out waiting for lock" >&2
        exit 1
      fi
    else
      flock -n 9 || exit 0
    fi
    for f in job.log node_info.txt; do
      [[ -f "$OUT/$f" ]] && oss cp -f "$OUT/$f" "$OSS_RUN/outputs/$f" >/dev/null 2>&1 || true
    done
    for f in "$OUT"/*.json; do
      [[ -f "$f" ]] && oss cp -f "$f" "$OSS_RUN/outputs/$(basename "$f")" >/dev/null 2>&1 || true
    done
    if [[ -d "$OUT/run" ]]; then
      while IFS= read -r meta_f; do
        [[ -f "$meta_f" ]] || continue
        rel="${meta_f#"$OUT/"}"
        oss cp -f -u "$meta_f" "$OSS_RUN/outputs/$rel" >/dev/null 2>&1 || true
      done < <(find "$OUT/run" -maxdepth 4 -type f \( -name '*.yaml' -o -name '*.json' -o -name '*.jsonl' -o -name 'run_seed.txt' -o -name '*.log' -o -name 'summary.txt' \) ! -name '.*' ! -name '*._oss_upload_tmp*' ! -path '*/_quarantine_incomplete/*')
      while IFS= read -r ckpt_f; do
        [[ -f "$ckpt_f" ]] || continue
        if ! sync_one_ckpt_atomic "$ckpt_f"; then
          sync_rc=1
        fi
      done < <(find "$OUT/run" -maxdepth 4 -type f \( -name '*.ckpt' -o -name '*.pth' \) ! -name '.*' ! -name '*._oss_upload_tmp*' ! -path '*/_quarantine_incomplete/*')
    fi
    if [[ "$blocking" == "--blocking" ]]; then
      exit "$sync_rc"
    fi
  ) 9>/tmp/pixeldit_oss/sync.lock
}
( while true; do sleep 30; sync_outputs_once; done ) &
SYNC_PID=$!
upload_with_retries() {
  local attempt
  for attempt in 0 1 2 3; do
    if oss cp -f "$@" >/dev/null; then return 0; fi
    echo "OSS upload failed on attempt $((attempt + 1)): $*" >&2
    if (( attempt < 3 )); then sleep 2; fi
  done
  return 1
}
final_upload() {
  local rc=$1 f ckpt_f
  kill "$SYNC_PID" 2>/dev/null || true
  wait "$SYNC_PID" 2>/dev/null || true
  # Acquire the exact same sync.lock to serialize cleanly against any in-flight background upload subprocess.
  (
    flock -w 120 9 || { echo "[final_upload] ERROR: timed out waiting for sync.lock" >&2; exit 1; }
    local pub_rc=0
    if [[ -d "$OUT/run" ]]; then
      while IFS= read -r ckpt_f; do
        [[ -f "$ckpt_f" ]] || continue
        sync_one_ckpt_atomic "$ckpt_f" || pub_rc=1
      done < <(find "$OUT/run" -maxdepth 4 -type f \( -name '*.ckpt' -o -name '*.pth' \) ! -name '.*' ! -name '*._oss_upload_tmp*' ! -path '*/_quarantine_incomplete/*')
      upload_with_retries -r -u "$OUT/run/" "$OSS_RUN/outputs/run/" \
        --exclude '*.ckpt' --exclude '*.pth' --exclude '*._OSS_COMPLETE' --exclude '*._oss_upload_tmp*' --exclude '*.tmp.*' \
        --jobs 32 --parallel 16 --part-size 67108864 --bigfile-threshold 10737418240 || pub_rc=1
    fi
    for f in job.log node_info.txt; do
      [[ -f "$OUT/$f" ]] || continue
      upload_with_retries "$OUT/$f" "$OSS_RUN/outputs/$f" || pub_rc=1
    done
    for f in "$OUT"/*.json; do
      [[ -f "$f" ]] || continue
      upload_with_retries "$f" "$OSS_RUN/outputs/$(basename "$f")" || pub_rc=1
    done
    exit "$pub_rc"
  ) 9>/tmp/pixeldit_oss/sync.lock || (( rc != 0 )) || rc=1
  for f in exit_code.rank0 exit_code; do
    if ! printf '%d\n' "$rc" > "$OUT/$f" || ! upload_with_retries "$OUT/$f" "$OSS_RUN/outputs/$f"; then
      (( rc != 0 )) || rc=1
      printf '%d\n' "$rc" > "$OUT/$f"
    fi
  done
  return "$rc"
}
handle_preempt() {
  echo "[$(date -u +%FT%TZ)] Received SIGTERM/SIGINT; forwarding signal to payload hierarchy and awaiting graceful atomic checkpoint flush..." >> "$JOB_LOG_FILE"
  if [[ -n "${CHILD_PID:-}" ]]; then
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    for _w in $(seq 1 25); do
      if ! kill -0 "$CHILD_PID" 2>/dev/null && ! pgrep -P "$CHILD_PID" >/dev/null 2>&1; then
        break
      fi
      sleep 1
    done
  fi
  kill "$SYNC_PID" 2>/dev/null || true
  wait "$SYNC_PID" 2>/dev/null || true
  if ! sync_outputs_once --blocking; then
    echo "[$(date -u +%FT%TZ)] WARNING: blocking preemption OSS checkpoint sync reported an error" >> "$JOB_LOG_FILE"
  fi
  exit 143
}
OSS_PREFLIGHT
            printf '(\n'
            printf '  set -euo pipefail\n'
            printf '  source %q\n' "$code/cluster/common.sh"
            printf '  cd %q\n' "$code"
            printf '  pixeldit_require_snapshot\n'
            printf '  %s\n' "$body"
            printf ') > >(tee -a "$JOB_LOG_FILE") 2>&1 &\n'
            printf 'CHILD_PID=$!\n'
            printf 'trap handle_preempt TERM INT\n'
            printf 'rc=0\n'
            printf 'wait "$CHILD_PID" || rc=$?\n'
            printf 'trap - TERM INT\n'
            printf 'sleep 0.2\n'
            printf 'final_upload "$rc"\n'
            printf 'exit "$?"\n'
        } > "$pkg/run.sh"
    else
        {
            printf '#!/usr/bin/env bash\n'
            printf 'set -uo pipefail\n'
            printf 'umask 0022\n'
            printf 'unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy PYTHONHOME PYTHONPATH\n'
            printf 'export OUT=%q GIT_COMMIT=%q PIXELDIT_JOB_NAME=%q PIXELDIT_USER_ID=%q PIXELDIT_QUEUE=%q\n' \
                "$out" "$commit" "$job_name" "$user_id" "$queue"
            printf 'export PIXELDIT_NODES=1 PIXELDIT_GPUS_PER_NODE=%q PIXELDIT_TOTAL_GPUS=%q\n' "$gpus" "$gpus"
            printf 'export NNODES=1 NPROC_PER_NODE=%q NODE_RANK=0\n' "$gpus"
            printf 'unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE\n'
            printf 'for _i in $(seq 1 30); do [ -d "$OUT/_code" ] && break; sleep 2; done\n'
            printf '[ -d "$OUT/_code" ] || { echo "Missing snapshot $OUT/_code" >&2; exit 2; }\n'
            printf '{\n'
            printf '  echo "[$(date -u +%%FT%%TZ)] job_name=$PIXELDIT_JOB_NAME user_id=$PIXELDIT_USER_ID queue=$PIXELDIT_QUEUE host=$(hostname) ip=$(hostname -I 2>/dev/null | awk '\''{print $1}'\'')"\n'
            printf '  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv 2>&1 || true\n'
            printf '} > "$OUT/node_info.txt" 2>&1\n'
            printf '(\n'
            printf '  set -euo pipefail\n'
            printf '  source %q\n' "$code/cluster/common.sh"
            printf '  cd %q\n' "$code"
            printf '  pixeldit_require_snapshot\n'
            printf '  %s\n' "$body"
            printf ') 2>&1 | tee "$OUT/job.log"\n'
            printf 'rc=${PIPESTATUS[0]}\n'
            printf 'printf "%%d\\n" "$rc" > "$OUT/exit_code"\n'
            printf 'exit "$rc"\n'
        } > "$pkg/run.sh"
    fi

    if ! bash -n "$pkg/run.sh"; then
        rm -f -- "$pkg/run.sh"
        invalid "Generated one-shot run.sh failed syntax check"
    fi
    chmod 0644 "$pkg/entry.py"
    chmod 0755 "$pkg/run.sh"
    cp -f "$tpl" "$pkg/cluster.json"
    chmod 0644 "$pkg/cluster.json"

    if [[ "$dry_run" == "1" ]]; then
        echo "dry_run=1 job_name=$job_name queue=$queue nodes=$nodes gpus=$gpus user_id=$user_id commit=$commit out=$out project=$project${resumed_from:+ resumed_from=$resumed_from}"
        return 0
    fi

    local nctl tid logview pending rc
    nctl=$(find_nebulactl)
    pending=$(/usr/bin/python3 - "$REGISTRY" "$job_name" "$queue" "$user_id" "$out" <<'PY'
import json, os, sys, tempfile
registry, name, queue, uid, out = sys.argv[1:]
directory = os.path.dirname(registry)
fd, path = tempfile.mkstemp(dir=directory, prefix="pending-", suffix=".json")
with os.fdopen(fd, "w") as stream:
    json.dump(dict(job_name=name, queue=queue, user_id=str(uid), out=out), stream)
    stream.flush()
    os.fsync(stream.fileno())
os.fsync(os.open(directory, os.O_RDONLY))
print(path)
PY
    )
    local submit_args=(
        run mdl
        --nebula_project="$project"
        --queue="$queue"
        --entry=./entry.py
        --algo_name="$NEBULA_ALGO"
        --worker_count="$nodes"
        --file.cluster_file=./cluster.json
        --user_params=
        --job_name="$job_name"
        --user_id="$user_id"
    )
    if is_oss_queue "$queue"; then
        (umask 077; printf 'OSS_AK_ID=%q\nOSS_AK_SECRET=%q\n' "$OSS_AK_ID" "$OSS_AK_SECRET" > "$pkg/oss_keys.env")
    else
        submit_args+=(
            --nas_file_system_id="$NEBULA_NAS_ID"
            --nas_file_system_mount_path="$NEBULA_NAS_MOUNT"
        )
    fi
    (
        cd "$pkg" || exit 1
        trap 'rm -f "$pkg/oss_keys.env"' EXIT
        env NEBULA_PROJECT="$project" PROJECT_NAME="$project" "$nctl" "${submit_args[@]}"
    ) > "$pkg/submit.log" 2>&1 || {
        rc=$?
        rm -f "$pkg/oss_keys.env"
        if (( rc < 128 )); then
            grep -Eqi 'task_id|submitted|accepted' "$pkg/submit.log" || {
                if [[ $? == 1 ]]; then rm -- "$pending"; fi
            }
        fi
        cat "$pkg/submit.log" >&2
        invalid "nebulactl submission failed for $job_name"
    }
    rm -f "$pkg/oss_keys.env"

    tid=$(grep -Eo '\btask_id=[[:alnum:]_-]+' "$pkg/submit.log" | cut -d= -f2 | sort -u || true)
    [[ "$tid" =~ ^[0-9a-f]{16,64}$ ]] ||
        invalid "ERROR: Nebula accepted $job_name but task_id is ambiguous or invalid. Reconcile $pkg/submit.log immediately."
    logview="https://nebula2.alibaba-inc.com/log/logview/xdl/view?task_id=$tid"

    /usr/bin/python3 - "$pkg/submission.json" "$REGISTRY" "$job_name" "$queue" "$nodes" "$gpus" "$project" "$user_id" "$tid" "$logview" "$commit" "$out" "$quota_mode" "$oss_run_prefix" "$resumed_from" "$resume_attempt" "$oss_data" "$oss_dinov2" "$oss_eval" "$oss_stage_ckpt" <<'PY'
import json, os, sys, time
(sub_path, reg_path, jn, q, nodes, gpus, proj, uid, tid, lv,
 commit, out, quota_mode, oss_prefix, resumed_from, resume_attempt, oss_data, oss_dinov2, oss_eval, oss_stage_ckpt) = sys.argv[1:]
os.makedirs(os.path.dirname(reg_path), exist_ok=True)
rec = {
    "job_name": jn,
    "queue": q,
    "nodes": int(nodes),
    "gpus_per_node": int(gpus),
    "gpus": int(gpus),
    "project": proj,
    "user_id": str(uid),
    "task_id": tid,
    "logview": lv,
    "commit": commit,
    "out": out,
    "approved_by_user": True,
    "quota_mode": quota_mode,
    "oss_data": oss_data,
    "oss_dinov2": int(oss_dinov2),
    "oss_eval": int(oss_eval),
    "oss_stage_ckpt": oss_stage_ckpt,
    "submitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
}
if oss_prefix:
    rec["oss_run_prefix"] = oss_prefix
if resumed_from:
    rec["resumed_from_task_id"] = resumed_from
    rec["resume_attempt"] = int(resume_attempt)
with open(reg_path, "a+", encoding="utf-8") as f:
    f.seek(0)
    if any(json.loads(line).get("task_id") == tid for line in f if line.strip()):
        raise ValueError("Duplicate task_id, reconcile pending submission")
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    f.flush()
    os.fsync(f.fileno())
os.fsync(os.open(os.path.dirname(reg_path), os.O_RDONLY))
with open(sub_path, "w", encoding="utf-8") as f:
    json.dump(rec, f, indent=2, ensure_ascii=False)
    f.write("\n")
PY
    rm -- "$pending"
    printf '%s\n' "$tid" > "$pkg/task_id"
    echo "submitted job_name=$job_name queue=$queue nodes=$nodes gpus=$gpus user_id=$user_id task_id=$tid commit=$commit out=$out logview=$logview project=$project${resumed_from:+ resumed_from=$resumed_from}"
}

validate_optional_paths() {
    local expect_path="" arg="" val=""
    for arg in "$@"; do
        if [[ -n "$expect_path" ]]; then
            job_input "$arg" >/dev/null
            expect_path=""
            continue
        fi
        case "$arg" in
            --ckpt|--ckpt_path|--load_from|--resume_from|--data.train_dataset.init_args.data_dir|--eval-stats|--ref-stats|--eval-weights|--inception-weights)
                expect_path="$arg"
                ;;
            --ckpt=*|--ckpt_path=*|--load_from=*|--resume_from=*|--data.train_dataset.init_args.data_dir=*|--eval-stats=*|--ref-stats=*|--eval-weights=*|--inception-weights=*)
                val="${arg#*=}"
                job_input "$val" >/dev/null
                ;;
            --search-out|--search-out=*)
                invalid "--search-out is reserved under OUT/run by launch_c2i.sh"
                ;;
        esac
    done
    [[ -z "$expect_path" ]] || invalid "Missing value for $expect_path"
}

launch_job() {
    local job="$1"
    shift
    local queue="" gpus=8 tag="" dry_run=0 approved=0 oss_data="auto"
    local user_id="${PIXELDIT_USER_ID:-$PRIMARY_USER_ID}"
    while (( $# > 0 )); do
        case "$1" in
            --queue) queue=${2:?Missing queue}; shift 2 ;;
            --user-id) user_id=${2:?Missing user-id}; shift 2 ;;
            --gpus|--gpus-per-node) gpus=${2:?Missing gpus}; shift 2 ;;
            --name) tag=${2:?Missing name}; shift 2 ;;
            --oss-data) oss_data=${2:?Missing oss-data}; shift 2 ;;
            --approved-by-user) approved=1; shift ;;
            --dry-run) dry_run=1; shift ;;
            --) shift; break ;;
            -*) invalid "Unknown option '$1' before OUT" ;;
            *) break ;;
        esac
    done
    case "$oss_data" in
        auto|none|in256|in512) ;;
        *) invalid "Invalid --oss-data '$oss_data' (expected auto, none, in256, or in512)" ;;
    esac
    [[ -n "$queue" ]] || invalid "Missing required --queue <pailitao_aigc_l20z_subdomain|A800_AIGC_infer|A100_AIGC_infer|A100_AIGC_infer_1|content_aigc_new_h20_na61>"
    validate_user_id "$user_id"
    queue_template "$queue" >/dev/null
    [[ "$gpus" == 8 ]] || invalid "Invalid --gpus '$gpus' (expected 8)"
    (( $# >= 1 )) || invalid "Expected OUT for launch-$job"
    local output="$1"
    shift

    local job_name=""
    if [[ "$user_id" == "$PRIMARY_USER_ID" ]]; then
        if [[ -z "$tag" ]]; then
            tag=$(sanitize_tag "${job}-$(basename -- "$output")")
        else
            tag=$(sanitize_tag "$tag")
        fi
        job_name="pixeldit-${tag}"
    else
        if [[ -z "$tag" ]]; then
            local alt_verb="$job"
            case "$job" in
                c2i) alt_verb="fit" ;;
                c2i-predict) alt_verb="score" ;;
                t2i) alt_verb="textfit" ;;
                check) alt_verb="verify" ;;
                job) alt_verb="run" ;;
            esac
            tag=$(sanitize_tag "${alt_verb}-$(basename -- "$output")")
        else
            tag=$(sanitize_tag "$tag")
        fi
        [[ "$tag" == rawgen-* ]] && tag="${tag#rawgen-}"
        job_name="rawgen-${tag}"
    fi
    validate_job_name "$job_name" "$user_id"

    local body="" extra="" arg="" cfg="" oss_stage_ckpt=""
    case "$job" in
        c2i|c2i-predict|c2i-cfg-search)
            (( $# >= 1 )) || invalid "Expected OUT c2i/configs/...yaml [extra launch_c2i.sh args ...]"
            cfg="$1"; shift
            repo_rel_file "$cfg" '^c2i/configs/[A-Za-z0-9_./-]+\.yaml$'
            for arg in "$@"; do
                case "$arg" in
                    --trainer.default_root_dir|--trainer.default_root_dir=*|--trainer.num_nodes|--trainer.num_nodes=*|--trainer.devices|--trainer.devices=*)
                        invalid "${arg%%=*} is reserved by launch_c2i.sh" ;;
                esac
            done
            validate_optional_paths "$@"
            local subcmd="fit"
            local rewritten_args=()
            if [[ "$job" == "c2i-predict" ]]; then
                subcmd="predict"
                rewritten_args=("$@")
            elif [[ "$job" == "c2i-cfg-search" ]]; then
                subcmd="cfg-search"
                local expect_ckpt=0 val=""
                for arg in "$@"; do
                    if (( expect_ckpt )); then
                        val=$(job_input "$arg")
                        if is_oss_queue "$queue"; then
                            oss_stage_ckpt="$val"
                            rewritten_args+=("\$OUT/inputs/eval.ckpt")
                        else
                            rewritten_args+=("$val")
                        fi
                        expect_ckpt=0
                        continue
                    fi
                    case "$arg" in
                        --ckpt|--ckpt_path)
                            expect_ckpt=1
                            rewritten_args+=("--ckpt")
                            ;;
                        --ckpt=*|--ckpt_path=*)
                            val=$(job_input "${arg#*=}")
                            if is_oss_queue "$queue"; then
                                oss_stage_ckpt="$val"
                                rewritten_args+=("--ckpt=\$OUT/inputs/eval.ckpt")
                            else
                                rewritten_args+=("--ckpt=$val")
                            fi
                            ;;
                        *)
                            rewritten_args+=("$arg")
                            ;;
                    esac
                done
                if is_oss_queue "$queue"; then
                    [[ -n "$oss_stage_ckpt" ]] || invalid "launch-c2i-cfg-search on OSS queue requires --ckpt <local_ckpt_path>"
                fi
            else
                rewritten_args=("$@")
            fi
            if [[ "$job" == "c2i-cfg-search" ]] && is_oss_queue "$queue"; then
                local out_real
                out_real=$(realpath -m -- "$output")
                local final_args=()
                for arg in ${rewritten_args[@]+"${rewritten_args[@]}"}; do
                    arg="${arg//\$OUT/$out_real}"
                    final_args+=("$arg")
                done
                printf -v extra ' %q' "$subcmd" "$cfg" ${final_args[@]+"${final_args[@]}"}
            else
                printf -v extra ' %q' "$subcmd" "$cfg" ${rewritten_args[@]+"${rewritten_args[@]}"}
            fi
            body="exec bash cluster/jobs/launch_c2i.sh${extra}"
            ;;
        t2i)
            (( $# >= 1 )) || invalid "Expected OUT t2i/configs/...yaml [extra train.py args ...]"
            cfg="$1"; shift
            repo_rel_file "$cfg" '^t2i/configs/[A-Za-z0-9_./-]+\.yaml$'
            for arg in "$@"; do
                case "$arg" in
                    --config_path|--config_path=*|--work_dir|--work_dir=*)
                        invalid "${arg%%=*} is reserved by launch_t2i.sh" ;;
                esac
            done
            validate_optional_paths "$@"
            printf -v extra ' %q' "$cfg" "$@"
            body="exec bash cluster/jobs/launch_t2i.sh${extra}"
            ;;
        check)
            (( $# == 0 )) || invalid "Expected OUT only for launch-check"
            body="exec bash cluster/jobs/check_node.sh"
            ;;
        job)
            (( $# >= 1 )) || invalid "Expected OUT cluster/jobs/SCRIPT.sh [args ...]"
            cfg="$1"; shift
            repo_rel_file "$cfg" '^cluster/jobs/[A-Za-z0-9_-]+\.sh$'
            printf -v extra ' %q' "$cfg" "$@"
            body="exec bash${extra}"
            ;;
        *)
            invalid "Unknown job type '$job'"
            ;;
    esac

    local cap active quota_mode=approval_only
    if (( ! dry_run )); then
        [[ "$REGISTRY" == "$CANONICAL_REGISTRY" && "$QUOTA_FILE" == "$CANONICAL_QUOTA" ]] ||
            invalid "Live submission forbids PIXELDIT_JOBS_REGISTRY or PIXELDIT_QUOTA_FILE overrides"
        local lock_dir lock_fd
        lock_dir=$(dirname -- "$REGISTRY")
        mkdir -p -- "$lock_dir"
        exec {lock_fd}>"$lock_dir/submit.lock"
        flock -x "$lock_fd"
        cap=$(queue_quota "$queue")
        if (( cap > 0 )); then
            active=$(jobctl active-count "$queue") || invalid "Cannot verify active jobs on $queue"
            [[ "$active" =~ ^[0-9]+$ ]] || invalid "Invalid active count on $queue"
            (( active < cap )) || invalid "Standing quota exhausted on $queue (active=$active cap=$cap)"
            quota_mode=standing_quota
        elif (( ! approved )); then
            invalid "Refusing unapproved live submission to $queue: obtain explicit user approval and pass --approved-by-user."
        fi
    fi

    snapshot "$output"
    local oss_dinov2=0 oss_eval=0
    case "$job" in
        c2i)
            oss_eval=1
            if grep -Eq '^[^#]*(DINOv2|REPATrainer)' "$code/$cfg"; then
                oss_dinov2=1
            fi
            if [[ "$oss_data" == "auto" ]]; then
                if [[ "$cfg" == *512* ]]; then oss_data="in512"; else oss_data="in256"; fi
            fi
            ;;
        c2i-cfg-search|c2i-predict)
            oss_eval=1
            [[ "$oss_data" == "auto" ]] && oss_data="none"
            ;;
        check)
            oss_dinov2=1
            oss_eval=1
            [[ "$oss_data" == "auto" ]] && oss_data="none"
            ;;
        *)
            if [[ "$cfg" == cluster/jobs/benchmark_h200_fm.sh ]]; then
                [[ "$oss_data" == "auto" ]] && oss_data="in256"
            elif [[ "$oss_data" == "auto" ]]; then
                oss_data="none"
            elif [[ "$oss_data" == "in256" || "$oss_data" == "in512" ]]; then
                oss_dinov2=1
            fi
            ;;
    esac

    submit_oneshot "$queue" "$gpus" "$job_name" "$user_id" "$dry_run" "$body" "$quota_mode" "" 0 "$oss_data" "$oss_dinov2" "$oss_eval" "$oss_stage_ckpt"
}

resume_job() {
    local tag="" dry_run=0 approved=0
    while (( $# > 0 )); do
        case "$1" in
            --name) tag=${2:?Missing name}; shift 2 ;;
            --approved-by-user) approved=1; shift ;;
            --dry-run) dry_run=1; shift ;;
            --) shift; break ;;
            -*) invalid "Unknown option '$1' for resume-job" ;;
            *) break ;;
        esac
    done
    (( $# == 1 )) || invalid "Usage: ctl.sh resume-job [--name <tag>] [--approved-by-user] [--dry-run] <TASK_ID|OUT|JOB_NAME>"
    local target="$1"
    local rec_json
    rec_json=$(jobctl resolve-record "$target")

    local parsed
    parsed=$(/usr/bin/python3 - "$rec_json" <<'PY'
import json, shlex, sys
rec = json.loads(sys.argv[1])
fields = {
    "prev_tid": str(rec.get("task_id", "")),
    "prev_job_name": str(rec.get("job_name", "")),
    "queue": str(rec.get("queue", "")),
    "gpus": str(rec.get("gpus_per_node", rec.get("gpus", 8))),
    "user_id": str(rec.get("user_id", "522741")),
    "commit": str(rec.get("commit", "")),
    "out": str(rec.get("out", "")),
    "prev_attempt": str(int(rec.get("resume_attempt", 0))),
    "oss_data": str(rec.get("oss_data", "none")),
    "oss_dinov2": str(int(rec.get("oss_dinov2", 0))),
    "oss_eval": str(int(rec.get("oss_eval", 0))),
    "oss_stage_ckpt": str(rec.get("oss_stage_ckpt", "")),
}
for k, v in fields.items():
    print("{}={}".format(k, shlex.quote(v)))
PY
    )
    local prev_tid="" prev_job_name="" queue="" gpus="" user_id="" prev_attempt=0 oss_data="none" oss_dinov2=0 oss_eval=0 oss_stage_ckpt=""
    eval "$parsed"

    [[ -n "$prev_tid" && -n "$queue" && -n "$out" && -n "$commit" ]] ||
        invalid "Incomplete registry record for resume-job target '$target'"
    validate_user_id "$user_id"
    queue_template "$queue" >/dev/null
    [[ "$gpus" == 8 ]] || invalid "Invalid gpus '$gpus' (expected 8)"
    [[ -d "$out/_code" && -f "$out/GIT_COMMIT" ]] ||
        invalid "Missing immutable snapshot under $out (_code / GIT_COMMIT); cannot safely resume"
    local snap_commit
    snap_commit=$(cat "$out/GIT_COMMIT")
    [[ "$snap_commit" == "$commit" ]] ||
        invalid "Snapshot GIT_COMMIT ($snap_commit) disagrees with registry commit ($commit)"
    code="$out/_code"

    local body=""
    if [[ -f "$out/_nebula/body.cmd" ]]; then
        body=$(cat "$out/_nebula/body.cmd")
    elif [[ -f "$out/_nebula/run.sh" ]]; then
        body=$(awk '/pixeldit_require_snapshot/{getline; sub(/^[[:space:]]+/, ""); print; exit}' "$out/_nebula/run.sh")
    fi
    [[ -n "$body" ]] || invalid "Cannot recover payload command from $out/_nebula/{body.cmd,run.sh}"

    local next_attempt=$(( prev_attempt + 1 ))
    local job_name=""
    if [[ -n "$tag" ]]; then
        tag=$(sanitize_tag "$tag")
        if [[ "$user_id" == "$PRIMARY_USER_ID" ]]; then
            job_name="pixeldit-${tag}"
        else
            [[ "$tag" == rawgen-* ]] && tag="${tag#rawgen-}"
            job_name="rawgen-${tag}"
        fi
    else
        local base_jn="$prev_job_name"
        if [[ "$base_jn" =~ ^(.+)-r[0-9]+$ ]]; then
            base_jn="${BASH_REMATCH[1]}"
        fi
        local suffix="-r${next_attempt}"
        local max_len=90
        [[ "$user_id" != "$PRIMARY_USER_ID" ]] && max_len=99
        local max_base=$(( max_len - ${#suffix} ))
        base_jn="${base_jn:0:max_base}"
        base_jn="${base_jn%-}"
        job_name="${base_jn}${suffix}"
    fi
    validate_job_name "$job_name" "$user_id"

    local cap active quota_mode=approval_only
    if (( ! dry_run )); then
        [[ "$REGISTRY" == "$CANONICAL_REGISTRY" && "$QUOTA_FILE" == "$CANONICAL_QUOTA" ]] ||
            invalid "Live submission forbids PIXELDIT_JOBS_REGISTRY or PIXELDIT_QUOTA_FILE overrides"
        local lock_dir lock_fd
        lock_dir=$(dirname -- "$REGISTRY")
        mkdir -p -- "$lock_dir"
        exec {lock_fd}>"$lock_dir/submit.lock"
        flock -x "$lock_fd"
        jobctl check-inactive "$prev_tid" "$user_id" >/dev/null
        cap=$(queue_quota "$queue")
        if (( cap > 0 )); then
            active=$(jobctl active-count "$queue") || invalid "Cannot verify active jobs on $queue"
            [[ "$active" =~ ^[0-9]+$ ]] || invalid "Invalid active count on $queue"
            (( active < cap )) || invalid "Standing quota exhausted on $queue (active=$active cap=$cap)"
            quota_mode=standing_quota
        elif (( ! approved )); then
            invalid "Refusing unapproved live resume to $queue: obtain explicit user approval and pass --approved-by-user."
        fi
        [[ -f "$out/_nebula/submission.json" ]] && cp -f "$out/_nebula/submission.json" "$out/_nebula/submission.${prev_tid}.json"
        [[ -f "$out/_nebula/submit.log" ]] && cp -f "$out/_nebula/submit.log" "$out/_nebula/submit.${prev_tid}.log"
        rm -f "$out/exit_code" "$out/exit_code.rank0"
    fi

    submit_oneshot "$queue" "$gpus" "$job_name" "$user_id" "$dry_run" "$body" "$quota_mode" "$prev_tid" "$next_attempt" "$oss_data" "$oss_dinov2" "$oss_eval" "$oss_stage_ckpt"
}

cmd=${1:-help}
shift || true
case "$cmd" in
    quota)
        cat "$QUOTA_FILE"
        ;;
    status|stop|active-count|active-by-user|suggest-user)
        jobctl "$cmd" "$@"
        ;;
    log)
        (( $# >= 1 && $# <= 2 )) || invalid "Usage: ctl.sh log <TASK_ID|OUT|JOB_NAME> [LINES]"
        lines=${2:-120}
        [[ "$lines" =~ ^[0-9]+$ ]] || invalid "Invalid line count"
        out_dir=$(jobctl resolve-out "$1")
        log_file="$out_dir/job.log"
        if [[ -r "$log_file" ]]; then
            if [[ "$lines" == 0 ]]; then cat "$log_file"; else tail -n "$lines" "$log_file"; fi
        else
            oss_prefix=$(/usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("oss_run_prefix",""))' "$out_dir/_nebula/submission.json" 2>/dev/null || true)
            [[ -n "$oss_prefix" ]] || invalid "Log not found yet: $log_file"
            load_oss_keys
            if [[ "$lines" == 0 ]]; then
                oss_cli cat "$oss_prefix/outputs/job.log"
            else
                oss_cli cat "$oss_prefix/outputs/job.log" | tail -n "$lines"
            fi
        fi
        ;;
    sync-oss)
        (( $# == 1 )) || invalid "Usage: ctl.sh sync-oss <TASK_ID|OUT|JOB_NAME>"
        out_dir=$(jobctl resolve-out "$1")
        oss_prefix=$(/usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("oss_run_prefix",""))' "$out_dir/_nebula/submission.json" 2>/dev/null || true)
        [[ -n "$oss_prefix" ]] || invalid "Job has no oss_run_prefix in $out_dir/_nebula/submission.json"
        load_oss_keys
        oss_cli cp -r -f -u "$oss_prefix/outputs/" "$out_dir/" --jobs 32 --parallel 16 --part-size 67108864 --bigfile-threshold 10737418240
        echo "synced $oss_prefix/outputs/ -> $out_dir/"
        ;;
    sync-env-oss)
        (( $# == 0 )) || invalid "Usage: ctl.sh sync-env-oss"
        sync_env_oss
        ;;
    sync-assets-oss)
        (( $# == 0 )) || invalid "Usage: ctl.sh sync-assets-oss"
        sync_assets_oss
        ;;
    sync-eval-assets-oss)
        (( $# == 0 )) || invalid "Usage: ctl.sh sync-eval-assets-oss"
        sync_eval_assets_oss
        ;;
    launch-c2i|launch-c2i-cfg-search|launch-c2i-predict|launch-t2i|launch-check|launch-job)
        launch_job "${cmd#launch-}" "$@"
        ;;
    resume-job)
        resume_job "$@"
        ;;
    submit|submit-snapshot|submit-node|run|ready|info|logs|cancel)
        invalid "Persistent/resident worker nodes are strictly prohibited. Submit standalone one-shot Nebula jobs via launch-{c2i,c2i-predict,t2i,check,job}."
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
