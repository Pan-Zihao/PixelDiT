#!/usr/bin/python3
"""Zero-token local event-driven watcher for PixelDiT standalone Nebula MDL jobs.

Runs under system /usr/bin/python3 (Python 3.6+, where nebulactl.client is installed)
with all proxy environment variables scrubbed. Polls locally every --interval seconds
(default 60s, consuming 0 LLM tokens), writes atomic snapshots to --status-file,
tolerates up to 3 consecutive transient API errors per job, and exits 0 ONLY on a
real actionable event:
  1. Any watched job completes (COMPLETED / exit_code == 0)
  2. Any queue with quota > 0 has FREE_SLOTS > 0 (for zero-idle backfill across 4 H200 slots)
  3. Any running job is preempted (running -> queueing/waiting/pending)
  4. Any job fails/stops/exits non-zero or exceeds phase stall thresholds
     (train: 20m, eval: 30m, startup/compile: 45m without log/checkpoint update)
"""
import argparse
import glob
import json
import logging
import os
import re
import sys
import time
import warnings

for _k in list(os.environ.keys()):
    if "proxy" in _k.lower():
        os.environ.pop(_k, None)

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REGISTRY = "/mnt/fast-backup/panzihao/outputs/pixeldit/_cluster/jobs.jsonl"
DEFAULT_QUOTA = os.path.join(REPO_ROOT, "cluster", "quota.conf")
DEFAULT_STATUS = "/mnt/fast-backup/panzihao/outputs/pixeldit/_cluster/last_watchdog_status.txt"
PRIMARY_USER_ID = "522741"
SECONDARY_USER_ID = "554774"
ALLOWED_USER_IDS = (PRIMARY_USER_ID, SECONDARY_USER_ID)
DEFAULT_USER_ID = PRIMARY_USER_ID

ACTIVE_STATES = {"running", "queueing", "waiting", "pending", "submitted", "starting", "init", "creating"}
QUEUE_STATES = {"queueing", "waiting", "pending", "submitted", "starting", "init", "creating"}
DONE_STATES = {"success", "successful", "succeeded", "finished", "completed", "done"}
FAIL_STATES = {"failed", "fail", "error", "killed", "stopped", "canceled", "cancelled", "terminated", "timeout"}

FORBIDDEN_TOKENS = (
    "debug", "hold", "idle", "sleep", "dummy", "occupy",
    "reserve", "agent", "daemon", "worker", "resident",
)
PRIMARY_DISALLOWED_TOKENS = (
    "rawgen", "pixelu", "imgfm", "memory", "vedit",
    "looptitan", "txtlm", "e2ewam", "egocraft",
)
SECONDARY_DISALLOWED_TOKENS = (
    "pixeldit", "pixel", "pixdit", "dit", "wave",
    "imgfm", "memory", "vedit", "looptitan", "txtlm", "e2ewam", "egocraft",
)
PRIMARY_NAME_RE = re.compile(r"^pixeldit-[a-z0-9][a-z0-9-]{0,89}$")
SECONDARY_NAME_RE = re.compile(r"^rawgen-[a-z0-9][a-z0-9-]{0,92}$")
SECONDARY_FORBIDDEN_PATTERNS = (
    re.compile(r"(^|-)wam($|-)"),
    re.compile(r"-w[0-9]"),
    re.compile(r"-(c2i|t2i|train|predict|eval|check)(-|$)"),
)


def _is_owned_job_name(job_name, user_id):
    if not isinstance(job_name, str) or not job_name:
        return False
    for bad in FORBIDDEN_TOKENS:
        if bad in job_name:
            return False
    uid = str(user_id)
    if uid == PRIMARY_USER_ID:
        if not PRIMARY_NAME_RE.match(job_name):
            return False
        return not any(tok in job_name for tok in PRIMARY_DISALLOWED_TOKENS)
    if uid == SECONDARY_USER_ID:
        if not SECONDARY_NAME_RE.match(job_name) or job_name.startswith("rawgen-rawgen-"):
            return False
        if any(tok in job_name for tok in SECONDARY_DISALLOWED_TOKENS):
            return False
        return not any(pat.search(job_name) for pat in SECONDARY_FORBIDDEN_PATTERNS)
    return False


PROGRESS_RE = re.compile(
    r'(Epoch\s+\d+|global_step[= :/]+\d+|step[= :/]+\d+|loss[= :"]+[\d.eE+-]+|'
    r'fid[= :"]+[\d.eE+-]+|output\.npz|COMPLETE|Ready|PASS)',
    re.I,
)


def _load_nebula_client():
    from nebulactl.client import get_xdl_info  # noqa: E402
    return get_xdl_info


def _load_quotas(quota_path):
    quotas = {}
    if not quota_path or not os.path.isfile(quota_path):
        return quotas
    with open(quota_path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if k and v.isdigit():
                quotas[k] = int(v)
    return quotas


def _read_jsonl(path):
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return ""


def _tail_progress(log_path, max_bytes=16384):
    if not log_path or not os.path.isfile(log_path):
        return (None, 0, "-")
    try:
        st = os.stat(log_path)
        mtime = st.st_mtime
        size = st.st_size
        with open(log_path, "rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
            chunk = f.read().decode("utf-8", errors="replace")
        lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
        if not lines:
            return (mtime, size, "-")
        for ln in reversed(lines):
            if PROGRESS_RE.search(ln):
                return (mtime, size, ln[:140])
        return (mtime, size, lines[-1][:140])
    except OSError:
        return (None, 0, "-")


def _pixeldit_run_activity(out_dir):
    """Track newest mtime and structured artifacts under $OUT."""
    if not out_dir or not os.path.isdir(out_dir):
        return (None, None, False)

    latest = None
    has_train_step = False
    parts = []

    def _bump(p):
        nonlocal latest
        try:
            mt = os.stat(p).st_mtime
            if latest is None or mt > latest:
                latest = mt
        except OSError:
            pass

    ckpts = []
    for pat in (
        os.path.join(out_dir, "run", "**", "*.ckpt"),
        os.path.join(out_dir, "run", "**", "*.pth"),
        os.path.join(out_dir, "**", "profiling_results.jsonl"),
        os.path.join(out_dir, "**", "output.npz"),
        os.path.join(out_dir, "*.json"),
    ):
        for p in glob.glob(pat, recursive=True):
            if "/_code/" in p or "/_nebula/" in p:
                continue
            _bump(p)
            if p.endswith((".ckpt", ".pth")):
                ckpts.append(os.path.basename(p))
                has_train_step = True
            elif p.endswith("output.npz"):
                parts.append("output.npz")

    if ckpts:
        parts.append("ckpts={}".format(len(ckpts)))

    summary = " ".join(parts) if parts else None
    return (latest, summary, has_train_step)


def _classify_stage(job_name, log_size, last_line, has_train_step):
    jn = (job_name or "").lower()
    if any(tok in jn for tok in ("-predict", "-eval", "predict-", "eval-", "-fid", "fid-")):
        return "eval"
    if has_train_step:
        return "train"
    if log_size < 4096 or "compile" in (last_line or "").lower() or "loading" in (last_line or "").lower():
        return "startup"
    if not re.search(r'(Epoch\s+\d+|step[= :/]+\d+|loss[= :"]+[\d.eE+-]+)', last_line or "", re.I):
        return "startup"
    return "train"


def _stall_limit_sec(stage, args):
    if stage == "eval":
        return args.eval_stall_min * 60
    if stage == "startup":
        return args.startup_stall_min * 60
    return args.train_stall_min * 60


def _fmt_age(seconds):
    if seconds is None:
        return "-"
    s = max(0, int(seconds))
    if s < 120:
        return "{}s".format(s)
    if s < 7200:
        return "{}m".format(s // 60)
    return "{:.1f}h".format(s / 3600.0)


def _atomic_write(path, content):
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp.{}".format(os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


def _read_exit_codes(out_dir):
    if not out_dir:
        return ("", [])
    per_rank = []
    for p in sorted(glob.glob(os.path.join(out_dir, "exit_code.rank*"))):
        val = _read_text(p)
        if val:
            per_rank.append((os.path.basename(p), val))
    for _, val in per_rank:
        if val != "0":
            return (val, per_rank)
    primary = _read_text(os.path.join(out_dir, "exit_code"))
    if primary:
        return (primary, per_rank)
    return ("", per_rank)


def _select_jobs(registry_path, task_ids_filter, watch_file):
    rows = _read_jsonl(registry_path)
    by_tid = {}
    order = []
    for r in rows:
        tid = r.get("task_id")
        uid = str(r.get("user_id", DEFAULT_USER_ID))
        jname = str(r.get("job_name", ""))
        if not tid or uid not in ALLOWED_USER_IDS or not _is_owned_job_name(jname, uid):
            continue
        if tid not in by_tid:
            order.append(tid)
        by_tid[tid] = r

    wanted = None
    if task_ids_filter:
        wanted = list(task_ids_filter)
    elif watch_file and os.path.isfile(watch_file):
        try:
            with open(watch_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                wanted = [str(x) for x in data]
            elif isinstance(data, dict) and isinstance(data.get("task_ids"), list):
                wanted = [str(x) for x in data["task_ids"]]
        except Exception:
            wanted = None

    if wanted is not None:
        return [by_tid[t] for t in wanted if t in by_tid]

    superseded = {
        r.get("resumed_from_task_id")
        for r in by_tid.values()
        if r.get("resumed_from_task_id")
    }
    unexited = [
        by_tid[t] for t in order
        if t not in superseded and not _read_exit_codes(by_tid[t].get("out", ""))[0]
    ]
    return unexited if unexited else [by_tid[t] for t in order[-16:] if t not in superseded]


def _render_snapshot(now, rows, active_by_q, active_by_user, active_by_q_user, quotas, events):
    free_by_q = {q: max(0, cap - active_by_q.get(q, 0)) for q, cap in quotas.items() if cap > 0}
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
    lines = [
        "=== PIXELDIT WATCHDOG SNAPSHOT @ {} ===".format(ts),
        "QUOTAS={} ACTIVE_BY_QUEUE={} FREE_SLOTS={}".format(quotas, active_by_q, free_by_q),
        "ACTIVE_BY_USER={} ACTIVE_BY_QUEUE_USER={}".format(active_by_user, active_by_q_user),
    ]
    if events:
        lines.append("EVENTS:")
        for ev in events:
            lines.append("  - " + ev)
    header = "{:<32s} {:<7s} {:<28s} {:<11s} {:<5s} {:<8s} {:<8s} {:<10s} {}".format(
        "JOB_NAME", "USER_ID", "QUEUE", "PLATFORM", "EXIT", "STAGE", "LOG_AGE", "TASK_ID", "PROGRESS"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for r in rows:
        lines.append("{:<32s} {:<7s} {:<28s} {:<11s} {:<5s} {:<8s} {:<8s} {:<10s} {}".format(
            r["job_name"][:32],
            r["user_id"][:7],
            r["queue"][:28],
            r["platform"][:11],
            r["exit_code"][:5],
            r["stage"][:8],
            r["log_age"][:8],
            r["task_id"][:10],
            r["progress"][:110],
        ))
    return "\n".join(lines) + "\n"


def poll_once(args, get_xdl_info, run_seen_since, prev_plats, error_strikes):
    now = time.time()
    quotas = _load_quotas(args.quota_file)
    jobs = _select_jobs(args.registry, args.task_ids, args.watch_file)
    events = []
    report_rows = []
    active_by_q = {q: 0 for q in quotas}
    active_by_user = {u: 0 for u in ALLOWED_USER_IDS}
    active_by_q_user = {q: {u: 0 for u in ALLOWED_USER_IDS} for q in quotas}

    def _bump_active(q_name, u_id):
        active_by_q[q_name] = active_by_q.get(q_name, 0) + 1
        active_by_user[u_id] = active_by_user.get(u_id, 0) + 1
        bucket = active_by_q_user.setdefault(q_name, {u: 0 for u in ALLOWED_USER_IDS})
        bucket[u_id] = bucket.get(u_id, 0) + 1

    for rec in jobs:
        tid = rec["task_id"]
        jname = rec.get("job_name", "-")
        queue = rec.get("queue", "-")
        uid = str(rec.get("user_id", DEFAULT_USER_ID))
        out_dir = rec.get("out", "")
        log_path = os.path.join(out_dir, "job.log") if out_dir else ""
        exit_str, _ = _read_exit_codes(out_dir)

        try:
            info = get_xdl_info(tid, uid)
            plat = str(info.get("data", {}).get("status", "unknown")).lower()
            error_strikes[tid] = 0
        except BaseException as exc:
            error_strikes[tid] = error_strikes.get(tid, 0) + 1
            plat = "err({}/3)".format(error_strikes[tid])
            if error_strikes[tid] >= 3:
                events.append("QUERY_ERROR job={} user_id={} task_id={} err={}".format(jname, uid, tid, exc))

        prev_plat = prev_plats.get(tid)
        if prev_plat == "running" and plat in QUEUE_STATES:
            events.append("PREEMPTED job={} user_id={} queue={} task_id={} ({}->{})".format(
                jname, uid, queue, tid, prev_plat, plat))
        if not plat.startswith("err("):
            prev_plats[tid] = plat

        is_oss = (queue == "pailitao_aigc_l20z_subdomain")
        mtime, log_size, progress = _tail_progress(log_path)
        rmtime, rsummary, has_train_step = _pixeldit_run_activity(out_dir)
        if rmtime is not None and (mtime is None or rmtime > mtime):
            mtime = rmtime
        if rsummary and progress == "-":
            progress = rsummary
        stage = "oss" if (is_oss and mtime is None) else _classify_stage(jname, log_size, progress, has_train_step)
        log_age = (now - mtime) if mtime is not None else None

        if plat == "running":
            if tid not in run_seen_since:
                run_seen_since[tid] = now
            _bump_active(queue, uid)
            if exit_str:
                if exit_str == "0":
                    events.append("FINISHED_EXIT0 job={} user_id={} task_id={} out={}".format(jname, uid, tid, out_dir))
                else:
                    events.append("FAILED_EXIT job={} user_id={} task_id={} exit_code={} out={}".format(
                        jname, uid, tid, exit_str, out_dir))
            elif not is_oss:
                stall_lim = _stall_limit_sec(stage, args)
                idle_sec = log_age if log_age is not None else (now - run_seen_since[tid])
                if idle_sec > stall_lim:
                    events.append(
                        "STALLED job={} user_id={} task_id={} stage={} idle={} limit={}m out={}".format(
                            jname, uid, tid, stage, _fmt_age(idle_sec), int(stall_lim // 60), out_dir
                        )
                    )
        elif plat in QUEUE_STATES:
            _bump_active(queue, uid)
        elif plat in DONE_STATES:
            if exit_str and exit_str != "0":
                events.append("FAILED_EXIT job={} user_id={} task_id={} platform={} exit_code={} out={}".format(
                    jname, uid, tid, plat, exit_str, out_dir))
            else:
                events.append("COMPLETED job={} user_id={} task_id={} platform={} exit_code={} out={}".format(
                    jname, uid, tid, plat, exit_str or "0", out_dir))
        elif plat in FAIL_STATES:
            events.append("FAILED job={} user_id={} task_id={} platform={} exit_code={} out={}".format(
                jname, uid, tid, plat, exit_str or "-", out_dir))
        elif plat.startswith("err("):
            _bump_active(queue, uid)
        else:
            events.append("UNEXPECTED_STATE job={} user_id={} task_id={} platform={} out={}".format(
                jname, uid, tid, plat, out_dir))

        report_rows.append(dict(
            job_name=jname,
            user_id=uid,
            queue=queue,
            task_id=tid,
            platform=plat,
            exit_code=exit_str or "-",
            stage=stage,
            log_age=_fmt_age(log_age),
            progress=progress,
        ))

    if not args.no_free_slot_event:
        for q, cap in quotas.items():
            if cap > 0 and active_by_q.get(q, 0) < cap:
                events.append("FREE_SLOTS queue={} free={} (active={}/quota={})".format(
                    q, cap - active_by_q.get(q, 0), active_by_q.get(q, 0), cap
                ))

    snapshot = _render_snapshot(now, report_rows, active_by_q, active_by_user, active_by_q_user, quotas, events)
    _atomic_write(args.status_file, snapshot)
    return events, snapshot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", default=DEFAULT_REGISTRY)
    p.add_argument("--quota-file", default=DEFAULT_QUOTA)
    p.add_argument("--status-file", default=DEFAULT_STATUS)
    p.add_argument("--watch-file", default="", help="Optional JSON file listing active watched task_ids")
    p.add_argument("--task-ids", nargs="*", default=None, help="Explicit task_ids to monitor")
    p.add_argument("--interval", type=int, default=60)
    p.add_argument("--train-stall-min", type=int, default=20)
    p.add_argument("--eval-stall-min", type=int, default=30)
    p.add_argument("--startup-stall-min", type=int, default=45)
    p.add_argument("--no-free-slot-event", action="store_true",
                   help="Suppress FREE_SLOTS wakeups (e.g. during single-job smoke runs)")
    p.add_argument("--once", action="store_true", help="Poll once, write status file, print snapshot, and exit 0")
    args = p.parse_args()

    get_xdl_info = _load_nebula_client()
    run_seen_since = {}
    prev_plats = {}
    error_strikes = {}

    while True:
        events, snapshot = poll_once(args, get_xdl_info, run_seen_since, prev_plats, error_strikes)
        if args.once or events:
            sys.stdout.write(snapshot)
            sys.stdout.flush()
            return 0
        time.sleep(max(5, args.interval))


if __name__ == "__main__":
    sys.exit(main())
