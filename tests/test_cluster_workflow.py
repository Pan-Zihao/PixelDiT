"""Automated governance & mocked integration tests for PixelDiT's one-shot H200 Nebula cluster suite."""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CTL = ROOT / "cluster" / "ctl.sh"
COMMON = ROOT / "cluster" / "common.sh"
JOBCTL = ROOT / "cluster" / "nebula_jobctl.py"
WATCHER = ROOT / "cluster" / "watch_until_event.py"
SYS_PY = "/usr/bin/python3"


def _run(cmd, env=None, cwd=None):
    return subprocess.run(
        cmd,
        cwd=str(cwd or ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _init_sandbox_repo(tmp_path: Path):
    """Create a clean sandboxed copy of PixelDiT + isolated outputs/mocked Nebula client."""
    base = tmp_path / "base"
    repo = base / "code" / "PixelDiT"
    outputs = base / "outputs" / "pixeldit"
    reg_dir = outputs / "_cluster"
    reg_dir.mkdir(parents=True)
    repo.mkdir(parents=True)

    # Copy cluster/, c2i/configs/, t2i/configs/, minimal files into sandbox repo
    shutil.copytree(ROOT / "cluster", repo / "cluster")
    (repo / "c2i" / "configs").mkdir(parents=True)
    shutil.copy2(ROOT / "c2i" / "configs" / "pix256_xl.yaml", repo / "c2i" / "configs" / "pix256_xl.yaml")
    (repo / "t2i" / "configs").mkdir(parents=True)
    shutil.copy2(
        ROOT / "t2i" / "configs" / "PixelDiT_512px_pixel_diffusion_stage1.yaml",
        repo / "t2i" / "configs" / "PixelDiT_512px_pixel_diffusion_stage1.yaml",
    )
    (repo / "README.md").write_text("sandbox\n", encoding="utf-8")

    # Point BASE inside sandboxed ctl.sh to tmp_path/base so tests never touch real outputs
    ctl_path = repo / "cluster" / "ctl.sh"
    ctl_text = ctl_path.read_text(encoding="utf-8")
    ctl_text = ctl_text.replace("BASE=/mnt/fast-backup/panzihao", f"BASE={base}")
    ctl_path.write_text(ctl_text, encoding="utf-8")
    ctl_path.chmod(0o755)

    # Initialize clean git repo with one commit
    assert _run(["git", "init"], cwd=repo).returncode == 0
    assert _run(["git", "config", "user.name", "Test"], cwd=repo).returncode == 0
    assert _run(["git", "config", "user.email", "test@example.com"], cwd=repo).returncode == 0
    assert _run(["git", "add", "-A"], cwd=repo).returncode == 0
    assert _run(["git", "commit", "-m", "sandbox init"], cwd=repo).returncode == 0

    return base, repo, outputs, reg_dir


def _install_mock_nebula(tmp_path: Path):
    """Create mock nebulactl binary, mock ossutil binary, and mock nebulactl.client Python module."""
    state_file = tmp_path / "nebula_state.json"
    state_file.write_text(json.dumps({"tasks": {}, "stopped": [], "counter": 0}), encoding="utf-8")

    mock_py_dir = tmp_path / "mock_py"
    pkg_dir = mock_py_dir / "nebulactl"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "client.py").write_text(
        """import json, os

STATE_FILE = os.environ["MOCK_NEBULA_STATE"]

def _load():
    with open(STATE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def _save(data):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f)

def get_xdl_info(task_id, user_id):
    st = _load()
    rec = st["tasks"].get(task_id)
    if not rec:
        return {"is_ok": False, "error": "not found", "data": {}}
    return {
        "is_ok": True,
        "data": {
            "task_id": task_id,
            "job_name": rec["job_name"],
            "project": rec["project"],
            "user_id": str(rec["user_id"]),
            "queue": rec["queue"],
            "status": rec["status"],
        },
    }

def stop_xdl(task_id, user_id):
    st = _load()
    rec = st["tasks"][task_id]
    rec["status"] = "stopped"
    st["stopped"].append({"task_id": task_id, "user_id": str(user_id)})
    _save(st)
    return {"is_ok": True}
""",
        encoding="utf-8",
    )

    mock_nctl = tmp_path / "mock_nebulactl"
    mock_nctl.write_text(
        f"""#!{SYS_PY}
import json, os, sys

state_file = os.environ["MOCK_NEBULA_STATE"]
args = sys.argv[1:]
kv = {{}}
for a in args:
    if a.startswith("--") and "=" in a:
        k, v = a[2:].split("=", 1)
        kv[k] = v

with open(state_file, "r", encoding="utf-8") as f:
    st = json.load(f)
st["counter"] += 1
tid = "%032x" % st["counter"]
st["tasks"][tid] = {{
    "task_id": tid,
    "job_name": kv.get("job_name", ""),
    "project": kv.get("nebula_project", ""),
    "user_id": str(kv.get("user_id", "")),
    "queue": kv.get("queue", ""),
    "status": "running",
}}
with open(state_file, "w", encoding="utf-8") as f:
    json.dump(st, f)
print("submitted task_id=" + tid)
""",
        encoding="utf-8",
    )
    mock_nctl.chmod(0o755)

    mock_oss = tmp_path / "mock_ossutil"
    mock_oss.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    mock_oss.chmod(0o755)

    return state_file, mock_py_dir, mock_nctl, mock_oss


def test_shell_and_python36_syntax():
    sh_files = [CTL, COMMON, *sorted((ROOT / "cluster" / "jobs").glob("*.sh"))]
    assert len(sh_files) >= 5
    for f in sh_files:
        res = _run(["bash", "-n", str(f)])
        assert res.returncode == 0, f"bash -n failed for {f}: {res.stderr}"

    res = _run([SYS_PY, "-B", "-m", "py_compile", str(JOBCTL), str(WATCHER)])
    assert res.returncode == 0, f"Python 3.6 py_compile failed: {res.stderr}"


@pytest.mark.parametrize(
    "legacy_cmd",
    ["submit", "submit-snapshot", "submit-node", "run", "ready", "info", "logs", "cancel"],
)
def test_rejects_persistent_and_legacy_subcommands(legacy_cmd):
    res = _run(["bash", str(CTL), legacy_cmd])
    assert res.returncode == 2
    assert "strictly prohibited" in res.stderr.lower()


def test_rejects_invalid_queue_gpus_tokens_flags_and_traversal(tmp_path):
    base, repo, outputs, _ = _init_sandbox_repo(tmp_path)
    ctl = repo / "cluster" / "ctl.sh"
    out = outputs / "smoke1"

    # Unknown queue
    r = _run(["bash", str(ctl), "launch-check", "--queue", "UNKNOWN_QUEUE", "--dry-run", str(out)], cwd=repo)
    assert r.returncode == 2 and "unknown queue" in r.stderr.lower()

    # Invalid GPUs
    r = _run(
        ["bash", str(ctl), "launch-check", "--queue", "pailitao_aigc_l20z_subdomain", "--gpus", "4", "--dry-run", str(out)],
        cwd=repo,
    )
    assert r.returncode == 2 and "invalid --gpus" in r.stderr.lower()

    # Forbidden tokens in job name
    for bad in ("debug", "hold", "idle", "sleep", "dummy", "occupy", "reserve", "agent", "daemon", "worker", "resident"):
        r = _run(
            [
                "bash", str(ctl), "launch-check",
                "--queue", "pailitao_aigc_l20z_subdomain",
                "--name", f"test-{bad}-run",
                "--dry-run", str(out),
            ],
            cwd=repo,
        )
        assert r.returncode == 2, f"Expected rejection for forbidden token '{bad}'"

    # Cross-project token in job name
    for peer in ("pixelu", "imgfm", "memory", "looptitan", "e2ewam", "rawgen"):
        r = _run(
            [
                "bash", str(ctl), "launch-check",
                "--queue", "pailitao_aigc_l20z_subdomain",
                "--name", f"test-{peer}",
                "--dry-run", str(out),
            ],
            cwd=repo,
        )
        assert r.returncode == 2, f"Expected rejection for peer token '{peer}'"

    # Secondary user paused by default
    r = _run(
        [
            "bash", str(ctl), "launch-check",
            "--queue", "pailitao_aigc_l20z_subdomain",
            "--user-id", "554774",
            "--dry-run", str(out),
        ],
        cwd=repo,
    )
    assert r.returncode == 2 and "paused" in r.stderr.lower()

    # Reserved launcher flag
    r = _run(
        [
            "bash", str(ctl), "launch-c2i",
            "--queue", "pailitao_aigc_l20z_subdomain",
            "--dry-run", str(out),
            "c2i/configs/pix256_xl.yaml",
            "--trainer.default_root_dir=/tmp/bad",
        ],
        cwd=repo,
    )
    assert r.returncode == 2 and "reserved" in r.stderr.lower()

    # Path traversal in config
    r = _run(
        [
            "bash", str(ctl), "launch-c2i",
            "--queue", "pailitao_aigc_l20z_subdomain",
            "--dry-run", str(out),
            "c2i/configs/../../README.md",
        ],
        cwd=repo,
    )
    assert r.returncode == 2

    # Peer-project input path blocked
    peer_dir = base / "code" / "Memory"
    peer_dir.mkdir(parents=True)
    r = _run(
        [
            "bash", str(ctl), "launch-c2i",
            "--queue", "pailitao_aigc_l20z_subdomain",
            "--dry-run", str(out),
            "c2i/configs/pix256_xl.yaml",
            f"--data.train_dataset.init_args.data_dir={peer_dir}",
        ],
        cwd=repo,
    )
    assert r.returncode == 2 and "peer projects" in r.stderr.lower()


def test_dirty_worktree_rejected_and_clean_dry_run_h200_snapshot(tmp_path):
    base, repo, outputs, _ = _init_sandbox_repo(tmp_path)
    ctl = repo / "cluster" / "ctl.sh"
    out = outputs / "h200_dry_check"

    # Dirty worktree must be rejected
    (repo / "untracked.tmp").write_text("dirty\n", encoding="utf-8")
    r_dirty = _run(
        ["bash", str(ctl), "launch-check", "--queue", "pailitao_aigc_l20z_subdomain", "--dry-run", str(out)],
        cwd=repo,
    )
    assert r_dirty.returncode == 2
    assert not out.exists()
    (repo / "untracked.tmp").unlink()

    # Clean HEAD dry-run succeeds with read-only snapshot and H200 OSS package
    r_ok = _run(
        [
            "bash", str(ctl), "launch-c2i",
            "--queue", "pailitao_aigc_l20z_subdomain",
            "--name", "c2i-xl-smoke",
            "--dry-run", str(out),
            "c2i/configs/pix256_xl.yaml",
        ],
        cwd=repo,
    )
    assert r_ok.returncode == 0, r_ok.stderr
    assert "dry_run=1" in r_ok.stdout
    assert "job_name=pixeldit-c2i-xl-smoke" in r_ok.stdout
    assert "project=pailitao_aigc" in r_ok.stdout

    code_dir = out / "_code"
    git_commit_file = out / "GIT_COMMIT"
    assert code_dir.is_dir() and not code_dir.is_symlink()
    assert not (os.stat(code_dir).st_mode & stat.S_IWUSR), "_code must be read-only"
    assert not (os.stat(git_commit_file).st_mode & stat.S_IWUSR), "GIT_COMMIT must be read-only"
    rev = json.loads((code_dir / "source-revision.json").read_text(encoding="utf-8"))
    assert rev["dirty"] is False and rev["commit"] == git_commit_file.read_text(encoding="utf-8").strip()

    cluster_json = json.loads((out / "_nebula" / "cluster.json").read_text(encoding="utf-8"))
    assert cluster_json["worker"] == {"cpu": 9600, "gpu": 800, "memory": 640000}

    run_sh = (out / "_nebula" / "run.sh").read_text(encoding="utf-8")
    assert "pixeldit_env.tar" in run_sh
    assert "dinov2_vitb14.tar" in run_sh
    assert "eval_in256.tar" in run_sh
    assert "PIXELDIT_OSS_EVAL=1" in run_sh
    assert "pmfm_memmap256" in run_sh
    assert "PIXELDIT_OSS_DATA=in256" in run_sh
    assert "_OSS_COMPLETE" in run_sh
    assert "_oss_upload_tmp.$$" in run_sh
    assert "verify_ckpt_manifest" in run_sh
    assert "sha256_head_tail" in run_sh
    assert "flock -w 120 9" in run_sh
    assert "stat -c '%s:%Y:%i'" in run_sh
    assert "summary.txt" in run_sh
    assert "handle_preempt" in run_sh
    assert "chmod -R a-w" in run_sh
    assert "pixeldit_require_snapshot" in run_sh
    assert _run(["bash", "-n", str(out / "_nebula" / "run.sh")]).returncode == 0

    # Also verify standalone launch-c2i-cfg-search dry-run packaging + OSS checkpoint staging
    fake_ckpt = outputs / "prev_run" / "last.ckpt"
    fake_ckpt.parent.mkdir(parents=True)
    fake_ckpt.write_bytes(b"ckpt")
    out_cfg = outputs / "h200_dry_cfg_search"
    r_cfg = _run(
        [
            "bash", str(ctl), "launch-c2i-cfg-search",
            "--queue", "pailitao_aigc_l20z_subdomain",
            "--name", "c2i-cfg-smoke",
            "--dry-run", str(out_cfg),
            "c2i/configs/pix256_xl.yaml",
            "--ckpt", str(fake_ckpt),
        ],
        cwd=repo,
    )
    assert r_cfg.returncode == 0, r_cfg.stderr
    assert "job_name=pixeldit-c2i-cfg-smoke" in r_cfg.stdout
    cfg_run_sh = (out_cfg / "_nebula" / "run.sh").read_text(encoding="utf-8")
    assert "PIXELDIT_OSS_EVAL=1" in cfg_run_sh
    assert "PIXELDIT_OSS_STAGE_CKPT=1" in cfg_run_sh
    assert "PIXELDIT_OSS_DATA=none" in cfg_run_sh
    assert "launch_c2i.sh cfg-search" in cfg_run_sh
    assert f"{out_cfg}/inputs/eval.ckpt" in cfg_run_sh


def test_live_h200_4slot_quota_cross_project_stop_and_resume_lineage(tmp_path):
    base, repo, outputs, reg_dir = _init_sandbox_repo(tmp_path)
    state_file, mock_py_dir, mock_nctl, mock_oss = _install_mock_nebula(tmp_path)
    ctl = repo / "cluster" / "ctl.sh"

    env = os.environ.copy()
    env.update(
        {
            "MOCK_NEBULA_STATE": str(state_file),
            "PYTHONPATH": str(mock_py_dir),
            "NEBULACTL_BIN": str(mock_nctl),
            "OSSUTIL_BIN": str(mock_oss),
            "OSS_AK_ID": "mock_ak",
            "OSS_AK_SECRET": "mock_secret",
        }
    )

    # Zero-cap queue (A100_AIGC_infer) must refuse live submission without --approved-by-user
    r_zero = _run(
        ["bash", str(ctl), "launch-check", "--queue", "A100_AIGC_infer", str(outputs / "a100_unapproved")],
        env=env,
        cwd=repo,
    )
    assert r_zero.returncode == 2
    assert "--approved-by-user" in r_zero.stderr
    assert not (outputs / "a100_unapproved").exists()

    # Override of PIXELDIT_JOBS_REGISTRY on live submission must be rejected
    bad_env = env.copy()
    bad_env["PIXELDIT_JOBS_REGISTRY"] = str(tmp_path / "hijack.jsonl")
    r_hijack = _run(
        ["bash", str(ctl), "launch-check", "--queue", "pailitao_aigc_l20z_subdomain", str(outputs / "hijack")],
        env=bad_env,
        cwd=repo,
    )
    assert r_hijack.returncode == 2
    assert "forbids" in r_hijack.stderr.lower()

    # Submit 4 H200 OSS jobs (exact approved 4-slot cap)
    task_ids = []
    for i in range(1, 5):
        r = _run(
            [
                "bash", str(ctl), "launch-check",
                "--queue", "pailitao_aigc_l20z_subdomain",
                "--name", f"slot-{i}",
                str(outputs / f"h200_slot_{i}"),
            ],
            env=env,
            cwd=repo,
        )
        assert r.returncode == 0, f"slot {i} failed: {r.stderr}"
        assert "submitted job_name=pixeldit-slot-" in r.stdout
        tid = (outputs / f"h200_slot_{i}" / "_nebula" / "task_id").read_text(encoding="utf-8").strip()
        task_ids.append(tid)
        # Verify ephemeral oss_keys.env was deleted after submission
        assert not (outputs / f"h200_slot_{i}" / "_nebula" / "oss_keys.env").exists()

    # 5th concurrent H200 job MUST be rejected even with --approved-by-user
    r5 = _run(
        [
            "bash", str(ctl), "launch-check",
            "--queue", "pailitao_aigc_l20z_subdomain",
            "--name", "slot-5",
            "--approved-by-user",
            str(outputs / "h200_slot_5"),
        ],
        env=env,
        cwd=repo,
    )
    assert r5.returncode == 2
    assert "quota exhausted" in r5.stderr.lower()
    assert not (outputs / "h200_slot_5").exists()

    # Strict cross-project stop isolation: inject a foreign peer-project task into mock Nebula & registry
    st = json.loads(state_file.read_text(encoding="utf-8"))
    peer_tid = "f" * 32
    st["tasks"][peer_tid] = {
        "task_id": peer_tid,
        "job_name": "pixelu-w21-train",
        "project": "multi_modal_generateion",
        "user_id": "522741",
        "queue": "A100_AIGC_infer",
        "status": "running",
    }
    state_file.write_text(json.dumps(st), encoding="utf-8")
    r_peer_stop = _run(["bash", str(ctl), "stop", peer_tid], env=env, cwd=repo)
    assert r_peer_stop.returncode == 2
    assert "unregistered" in r_peer_stop.stderr.lower()

    # Even if a foreign pixelu-* record were tampered into jobs.jsonl, stop must still refuse it
    reg_file = reg_dir / "jobs.jsonl"
    with open(reg_file, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "job_name": "pixelu-w21-train",
                    "queue": "A100_AIGC_infer",
                    "project": "multi_modal_generateion",
                    "user_id": "522741",
                    "task_id": peer_tid,
                    "out": str(outputs / "fake_peer"),
                }
            )
            + "\n"
        )
    r_tamper_stop = _run(["bash", str(ctl), "stop", peer_tid], env=env, cwd=repo)
    assert r_tamper_stop.returncode == 2
    assert "non-pixeldit" in r_tamper_stop.stderr.lower()

    # Stop our own slot-4 cleanly, then resume-job it and verify -r1 suffix & lineage
    r_stop4 = _run(["bash", str(ctl), "stop", task_ids[3]], env=env, cwd=repo)
    assert r_stop4.returncode == 0, r_stop4.stderr
    assert f"stopped job_name=pixeldit-slot-4 user_id=522741 task_id={task_ids[3]}" in r_stop4.stdout

    r_resume = _run(["bash", str(ctl), "resume-job", task_ids[3]], env=env, cwd=repo)
    assert r_resume.returncode == 0, r_resume.stderr
    assert "job_name=pixeldit-slot-4-r1" in r_resume.stdout
    assert f"resumed_from={task_ids[3]}" in r_resume.stdout
    sub4 = json.loads((outputs / "h200_slot_4" / "_nebula" / "submission.json").read_text(encoding="utf-8"))
    assert sub4["resumed_from_task_id"] == task_ids[3]
    assert sub4["resume_attempt"] == 1


def test_watcher_once_atomic_status_free_slots_and_stalled(tmp_path):
    _, _, outputs, reg_dir = _init_sandbox_repo(tmp_path)
    state_file, mock_py_dir, _, _ = _install_mock_nebula(tmp_path)

    tid_h200 = "a" * 32
    tid_a100_stalled = "b" * 32
    out_h200 = outputs / "w_h200"
    out_a100 = outputs / "w_a100"
    out_h200.mkdir(parents=True)
    out_a100.mkdir(parents=True)
    (out_h200 / "job.log").write_text("Epoch 5: step=1200 loss=0.4123\n", encoding="utf-8")
    stalled_log = out_a100 / "job.log"
    stalled_log.write_text("Epoch 1: step=10 loss=0.9123\n" + ("x" * 5000) + "\n", encoding="utf-8")
    old_ts = time.time() - 3600  # 60m old -> triggers 20m train stall limit
    os.utime(stalled_log, (old_ts, old_ts))

    st = {
        "counter": 2,
        "stopped": [],
        "tasks": {
            tid_h200: {
                "task_id": tid_h200,
                "job_name": "pixeldit-h200-run",
                "project": "pailitao_aigc",
                "user_id": "522741",
                "queue": "pailitao_aigc_l20z_subdomain",
                "status": "running",
            },
            tid_a100_stalled: {
                "task_id": tid_a100_stalled,
                "job_name": "pixeldit-a100-train",
                "project": "multi_modal_generateion",
                "user_id": "522741",
                "queue": "A100_AIGC_infer",
                "status": "running",
            },
        },
    }
    state_file.write_text(json.dumps(st), encoding="utf-8")

    reg_file = reg_dir / "jobs.jsonl"
    reg_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "job_name": "pixeldit-h200-run",
                        "queue": "pailitao_aigc_l20z_subdomain",
                        "project": "pailitao_aigc",
                        "user_id": "522741",
                        "task_id": tid_h200,
                        "out": str(out_h200),
                    }
                ),
                json.dumps(
                    {
                        "job_name": "pixeldit-a100-train",
                        "queue": "A100_AIGC_infer",
                        "project": "multi_modal_generateion",
                        "user_id": "522741",
                        "task_id": tid_a100_stalled,
                        "out": str(out_a100),
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    status_file = reg_dir / "last_watchdog_status.txt"
    env = os.environ.copy()
    env.update({"MOCK_NEBULA_STATE": str(state_file), "PYTHONPATH": str(mock_py_dir)})
    r = _run(
        [
            SYS_PY, "-B", str(WATCHER),
            "--registry", str(reg_file),
            "--quota-file", str(ROOT / "cluster" / "quota.conf"),
            "--status-file", str(status_file),
            "--once",
        ],
        env=env,
    )
    assert r.returncode == 0, r.stderr
    assert status_file.is_file()
    snap = status_file.read_text(encoding="utf-8")
    assert "PIXELDIT WATCHDOG SNAPSHOT" in snap
    assert "FREE_SLOTS queue=pailitao_aigc_l20z_subdomain free=3 (active=1/quota=4)" in snap
    assert "STALLED job=pixeldit-a100-train" in snap
    assert "Epoch 5: step=1200 loss=0.4123" in snap
