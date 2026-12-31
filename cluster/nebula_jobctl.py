#!/usr/bin/python3
"""Query or stop standalone one-shot Nebula MDL jobs owned by PixelDiT.

Runs under system /usr/bin/python3 (Python 3.6+) where nebulactl.client is installed.
Strictly refuses to stop any task not registered by PixelDiT in its two owned
namespaces: `pixeldit-*` (user_id=522741) or `rawgen-*` (user_id=554774).
"""
import json
import logging
import os
import re
import sys
import warnings

for _v in list(os.environ):
    if "proxy" in _v.lower():
        del os.environ[_v]

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

DEFAULT_REGISTRY = "/mnt/fast-backup/panzihao/outputs/pixeldit/_cluster/jobs.jsonl"
PRIMARY_USER_ID = "522741"
SECONDARY_USER_ID = "554774"
ALLOWED_USER_IDS = (PRIMARY_USER_ID, SECONDARY_USER_ID)
DEFAULT_USER_ID = PRIMARY_USER_ID
PROJECT = "multi_modal_generateion"
QUEUE_PROJECTS = {
    "pailitao_aigc_l20z_subdomain": "pailitao_aigc",
    "A800_AIGC_infer": "multi_modal_generateion",
    "A100_AIGC_infer_1": "multi_modal_generateion",
    "A100_AIGC_infer": "multi_modal_generateion",
    "content_aigc_new_h20_na61": "multi_modal_generateion",
}
ALLOWED_QUEUES = set(QUEUE_PROJECTS)
ACTIVE = {"running", "queueing", "waiting", "pending", "submitted", "starting", "init", "creating"}
FINISHED = {
    "successful", "succeeded", "success", "finished", "completed", "failed",
    "stopped", "cancelled", "canceled", "killed", "terminated", "done",
}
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


def is_owned_job_name(job_name, user_id=None):
    if not isinstance(job_name, str) or not job_name:
        return False
    for bad in FORBIDDEN_TOKENS:
        if bad in job_name:
            return False
    if user_id is None:
        return (is_owned_job_name(job_name, PRIMARY_USER_ID)
                or is_owned_job_name(job_name, SECONDARY_USER_ID))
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


def refuse(message):
    sys.stderr.write(message + "\n")
    sys.exit(2)


def _nebula_client():
    from nebulactl.client import get_xdl_info, stop_xdl  # noqa: E402
    return get_xdl_info, stop_xdl


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_registry(reg_path):
    records = []
    if not os.path.lexists(reg_path):
        return records
    with open(reg_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                refuse("Invalid PixelDiT registry JSON")
            if not isinstance(rec, dict):
                refuse("Invalid PixelDiT registry record")
            records.append(rec)
    return records


def resolve_target(target, records):
    path = os.path.realpath(target)
    by_path = os.path.isdir(target)
    for rec in reversed(records):
        if ((not by_path and target in (rec.get("task_id"), rec.get("job_name"))) or
                (rec.get("out") and os.path.realpath(rec["out"]) == path)):
            return rec
    return None


def read_exit_code(out_dir):
    if not out_dir:
        return "-"
    path = os.path.join(out_dir, "exit_code")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip() or "-"
    except OSError:
        return "-"


def query_status(tid, user_id):
    if not tid:
        return "not-submitted"
    try:
        get_xdl_info, _ = _nebula_client()
        info = get_xdl_info(tid, user_id)
        if not info.get("is_ok", True) or info.get("error"):
            return "unknown"
        return info.get("data", {}).get("status", "unknown")
    except BaseException as exc:
        return "ERR:{}".format(exc)


def cmd_status(args, reg_path):
    records = load_registry(reg_path)
    selected = []
    if args:
        for tok in args:
            rec = resolve_target(tok, records)
            if rec is None:
                sys.stderr.write("Unknown PixelDiT job: {}\n".format(tok))
                sys.exit(2)
            selected.append(rec)
    else:
        selected = records[-20:]
    if not selected:
        print("No PixelDiT Nebula jobs recorded yet.")
        return
    header = "{:<34s} {:<7s} {:<28s} {:<10s} {:<5s} {:<32s} {}".format(
        "JOB_NAME", "USER_ID", "QUEUE", "PLATFORM", "EXIT", "TASK_ID", "OUT"
    )
    print(header)
    print("-" * len(header))
    for rec in selected:
        tid = rec.get("task_id", "")
        uid = str(rec.get("user_id", DEFAULT_USER_ID))
        plat = query_status(tid, uid)
        ec = read_exit_code(rec.get("out", ""))
        print("{:<34s} {:<7s} {:<28s} {:<10s} {:<5s} {:<32s} {}".format(
            rec.get("job_name", "-")[:34],
            uid[:7],
            rec.get("queue", "-")[:28],
            plat[:10],
            ec[:5],
            tid[:32],
            rec.get("out", "-"),
        ))


def _active_counts(reg_path, queue_filter=None):
    by_user = {u: 0 for u in ALLOWED_USER_IDS}
    by_queue_user = {}
    directory = os.path.dirname(os.path.abspath(reg_path))
    for name in os.listdir(directory) if os.path.isdir(directory) else ():
        if name.startswith("pending-") and name.endswith(".json"):
            pending = _read_json(os.path.join(directory, name))
            if not isinstance(pending, dict) or pending.get("queue") not in ALLOWED_QUEUES:
                refuse("Invalid pending submission: {}".format(name))
            q = pending["queue"]
            uid = str(pending.get("user_id") or DEFAULT_USER_ID)
            if uid not in ALLOWED_USER_IDS:
                refuse("Invalid pending user_id in {}".format(name))
            if queue_filter is None or q == queue_filter:
                by_user[uid] += 1
                by_queue_user.setdefault(q, {u: 0 for u in ALLOWED_USER_IDS})[uid] += 1

    seen = set()
    for rec in reversed(load_registry(reg_path)):
        uid = str(rec.get("user_id", DEFAULT_USER_ID))
        jname = str(rec.get("job_name", ""))
        if uid not in ALLOWED_USER_IDS or not is_owned_job_name(jname, uid):
            continue
        q = rec.get("queue")
        if queue_filter is not None and q != queue_filter:
            continue
        tid = rec.get("task_id")
        if not tid or tid in seen:
            continue
        seen.add(tid)
        status = query_status(tid, uid)
        if not isinstance(status, str) or status.lower() not in ACTIVE | FINISHED:
            refuse("Cannot determine state of {} ({})".format(tid, status))
        if status.lower() in ACTIVE:
            by_user[uid] += 1
            if q:
                by_queue_user.setdefault(q, {u: 0 for u in ALLOWED_USER_IDS})[uid] += 1
    return by_user, by_queue_user


def cmd_active_count(args, reg_path):
    queue_filter = None
    if len(args) > 1:
        refuse("Usage: nebula_jobctl.py active-count [QUEUE]")
    if len(args) == 1:
        queue_filter = args[0]
        if queue_filter not in ALLOWED_QUEUES:
            refuse("Unknown queue '{}'".format(queue_filter))

    by_user, _ = _active_counts(reg_path, queue_filter=queue_filter)
    print(sum(by_user.values()))


def cmd_active_by_user(args, reg_path):
    queue_filter = None
    if len(args) > 1:
        refuse("Usage: nebula_jobctl.py active-by-user [QUEUE]")
    if len(args) == 1:
        queue_filter = args[0]
        if queue_filter not in ALLOWED_QUEUES:
            refuse("Unknown queue '{}'".format(queue_filter))
    by_user, _ = _active_counts(reg_path, queue_filter=queue_filter)
    payload = {u: by_user[u] for u in ALLOWED_USER_IDS}
    payload["total"] = sum(by_user.values())
    print(json.dumps(payload))


def cmd_suggest_user(args, reg_path):
    queue_filter = None
    if len(args) > 1:
        refuse("Usage: nebula_jobctl.py suggest-user [QUEUE]")
    if len(args) == 1:
        queue_filter = args[0]
        if queue_filter not in ALLOWED_QUEUES:
            refuse("Unknown queue '{}'".format(queue_filter))
    if os.environ.get("PIXELDIT_ALLOW_SECONDARY_USER", "0") != "1":
        print(PRIMARY_USER_ID)
        return
    global_by_user, by_queue_user = _active_counts(reg_path, queue_filter=None)
    if queue_filter is not None:
        q_counts = by_queue_user.get(queue_filter, {u: 0 for u in ALLOWED_USER_IDS})
        if q_counts[SECONDARY_USER_ID] < q_counts[PRIMARY_USER_ID]:
            print(SECONDARY_USER_ID)
            return
        if q_counts[PRIMARY_USER_ID] < q_counts[SECONDARY_USER_ID]:
            print(PRIMARY_USER_ID)
            return
    if global_by_user[SECONDARY_USER_ID] < global_by_user[PRIMARY_USER_ID]:
        print(SECONDARY_USER_ID)
    else:
        print(PRIMARY_USER_ID)


def verify_platform(info, rec):
    rec_uid = str(rec.get("user_id") or DEFAULT_USER_ID)
    if rec_uid not in ALLOWED_USER_IDS:
        refuse("Invalid PixelDiT user_id {}".format(rec_uid))
    if not is_owned_job_name(rec.get("job_name", ""), rec_uid):
        refuse("Job name '{}' is not valid for PixelDiT user_id {}".format(rec.get("job_name", ""), rec_uid))
    if (not isinstance(info, dict) or not info.get("is_ok", True)
            or info.get("error") or not info.get("data")):
        refuse("Nebula returned no valid task metadata")
    data = info["data"]
    if (not isinstance(data, dict) or data.get("error") or not isinstance(data.get("status"), str)
            or data["status"].lower() not in ACTIVE | FINISHED):
        refuse("Nebula returned invalid task status")
    sources = [info, data]
    for field in ("job_info", "context"):
        if field in data:
            sources.append(data[field])
    for source in tuple(sources):
        if not isinstance(source, dict):
            refuse("Malformed Nebula metadata")
        if "config" in source:
            config = source["config"]
            sources.append(json.loads(config) if isinstance(config, str) else config)
    from urllib.parse import parse_qs, urlparse
    for source in tuple(sources):
        if isinstance(source, dict) and isinstance(source.get("logview"), str):
            tids = parse_qs(urlparse(source["logview"]).query).get("task_id", [])
            if len(tids) == 1:
                sources.append({"task_id": tids[0]})
    expected_project = QUEUE_PROJECTS.get(rec.get("queue", ""), PROJECT)
    for keys, expected in (
                (("task_id", "taskId"), rec["task_id"]),
                (("job_name", "jobName", "name"), rec["job_name"]),
                (("project", "nebula_project", "project_name", "projectName", "nebulaProject"), expected_project),
                (("user_id", "userId", "_NEBULA_USER_ID"), rec_uid),
                (("queue", "scheduler_queue", "schedulerQueue"), rec["queue"])):
        matched = False
        for source in sources:
            if not isinstance(source, dict):
                refuse("Malformed Nebula configuration")
            for key in keys:
                if key in source:
                    if str(source[key]) != expected:
                        refuse("Nebula {} disagrees with registry".format(key))
                    matched = True
        if not matched:
            refuse("Missing Nebula identity field {}".format(keys[0]))


def cmd_stop(args, reg_path):
    if len(args) != 1:
        refuse("Usage: nebula_jobctl.py stop <TASK_ID|OUT|JOB_NAME>")
    records = load_registry(reg_path)
    rec = resolve_target(args[0], records)
    if rec is None:
        refuse("Refusing to stop unregistered task '{}'".format(args[0]))
    jname = rec.get("job_name", "")
    uid = str(rec.get("user_id", ""))
    if uid not in ALLOWED_USER_IDS or not is_owned_job_name(jname, uid):
        refuse("Refusing to stop non-PixelDiT task '{}'".format(args[0]))
    tid = rec.get("task_id")
    expected_project = QUEUE_PROJECTS.get(rec.get("queue", ""), PROJECT)
    if (not isinstance(tid, str) or not re.fullmatch("[0-9a-f]{16,64}", tid)
            or not rec.get("out") or not os.path.isabs(rec["out"])
            or rec.get("project") != expected_project
            or rec.get("queue") not in ALLOWED_QUEUES):
        refuse("Invalid PixelDiT registry identity")
    out = os.path.realpath(rec["out"])
    by_tid = {r.get("task_id"): r for r in records if r.get("task_id")}
    lineage = set()
    cursor = rec.get("resumed_from_task_id")
    while cursor and cursor not in lineage:
        lineage.add(cursor)
        parent = by_tid.get(cursor)
        cursor = parent.get("resumed_from_task_id") if isinstance(parent, dict) else None
    for other in records:
        if other is rec:
            continue
        if other.get("task_id") == tid:
            refuse("Ambiguous PixelDiT registry identity")
        if other.get("out") and os.path.realpath(other["out"]) == out:
            if other.get("task_id") not in lineage:
                refuse("Ambiguous PixelDiT registry identity")
    sub_path = os.path.join(out, "_nebula", "submission.json")
    if os.path.lexists(sub_path):
        local = _read_json(sub_path)
        if (not isinstance(local, dict) or local.get("task_id") != tid or local.get("job_name") != jname
                or str(local.get("user_id")) != uid
                or not isinstance(local.get("out", out), str)
                or os.path.realpath(local.get("out", out)) != out):
            refuse("submission.json disagrees with registry")
    try:
        get_xdl_info, stop_xdl = _nebula_client()
        verify_platform(get_xdl_info(tid, uid), rec)
        stop_xdl(tid, uid)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        refuse("Nebula stop failed for {} ({})".format(tid, exc))
    print("stopped job_name={} user_id={} task_id={}".format(jname, uid, tid))


def cmd_resolve_out(args, reg_path):
    if len(args) != 1:
        sys.exit(2)
    records = load_registry(reg_path)
    rec = resolve_target(args[0], records)
    if rec is None or not rec.get("out"):
        sys.stderr.write("Unknown PixelDiT job: {}\n".format(args[0]))
        sys.exit(2)
    print(rec["out"])


def cmd_resolve_record(args, reg_path):
    if len(args) != 1:
        sys.exit(2)
    records = load_registry(reg_path)
    rec = resolve_target(args[0], records)
    if rec is None:
        sys.stderr.write("Unknown PixelDiT job: {}\n".format(args[0]))
        sys.exit(2)
    print(json.dumps(rec, ensure_ascii=False))


def cmd_check_inactive(args, reg_path):
    if len(args) != 2:
        refuse("Usage: nebula_jobctl.py check-inactive <TASK_ID> <USER_ID>")
    tid, uid = args[0], str(args[1])
    if uid not in ALLOWED_USER_IDS:
        refuse("Invalid PixelDiT user_id {}".format(uid))
    status = query_status(tid, uid)
    if not isinstance(status, str) or status.lower() not in ACTIVE | FINISHED:
        refuse("Cannot determine platform state of prior task {} ({}); refusing unsafe resume".format(tid, status))
    if status.lower() in ACTIVE:
        refuse("Prior task {} is still active ({}); stop or wait before resuming".format(tid, status))
    print(status.lower())


def main():
    reg_path = os.environ.get("PIXELDIT_JOBS_REGISTRY", DEFAULT_REGISTRY)
    if len(sys.argv) < 2:
        sys.stderr.write(
            "Usage: nebula_jobctl.py status [TARGET ...] | active-count [QUEUE] | "
            "active-by-user [QUEUE] | suggest-user [QUEUE] | stop <TARGET> | "
            "resolve-out <TARGET> | resolve-record <TARGET> | check-inactive <TASK_ID> <USER_ID>\n"
        )
        sys.exit(2)
    action = sys.argv[1]
    rest = sys.argv[2:]
    if action == "status":
        cmd_status(rest, reg_path)
    elif action == "active-count":
        cmd_active_count(rest, reg_path)
    elif action == "active-by-user":
        cmd_active_by_user(rest, reg_path)
    elif action == "suggest-user":
        cmd_suggest_user(rest, reg_path)
    elif action == "stop":
        cmd_stop(rest, reg_path)
    elif action == "resolve-out":
        cmd_resolve_out(rest, reg_path)
    elif action == "resolve-record":
        cmd_resolve_record(rest, reg_path)
    elif action == "check-inactive":
        cmd_check_inactive(rest, reg_path)
    else:
        sys.stderr.write("Unknown action: {}\n".format(action))
        sys.exit(2)


if __name__ == "__main__":
    main()
