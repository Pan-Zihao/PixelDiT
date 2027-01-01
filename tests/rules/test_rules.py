"""Standing workspace governance tests for PixelDiT's solidified Tri-AI & H200 Nebula workflow."""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def agents() -> str:
    return (ROOT / "AGENTS.md").read_text(encoding="utf-8")


def test_agents_headings_and_structure():
    headings = re.findall(r"^## (.+)$", agents(), re.M)
    assert len(headings) == 7
    assert headings[0].startswith("0. Core Research Philosophy")
    assert headings[1].startswith("1. Single-Directory Development")
    assert headings[2].startswith("2. Tri-AI Research & Engineering Workflow")
    assert headings[3].startswith("2B. Tri-AI Lossless Infra & GPU Utilization Optimization Loop")
    assert headings[4].startswith("3. Network, Mirrors & Storage Discipline")
    assert headings[5].startswith("4. PixelDiT Scientific Protocol")
    assert headings[6].startswith("5. Cluster Submission Policy")


def test_single_directory_and_snapshot_mandate():
    text = agents()
    for required in (
        "/mnt/fast-backup/panzihao/code/PixelDiT",
        "git archive HEAD",
        "$OUT/_code",
        "$OUT/GIT_COMMIT",
        "chmod -R a-w",
        "git status --porcelain --untracked-files=all",
    ):
        assert required in text, f"Missing single-dir/snapshot rule: {required}"


def test_tri_ai_workflow_and_model_pins():
    text = agents()
    for required in (
        "source /mnt/fast-backup/panzihao/tools/env.sh",
        "TMPDIR=/dev/shm/pixeldit_tmp",
        "CLAUDE_CODE_TMPDIR=/dev/shm/pixeldit_tmp",
        "`claude-2` Account On Hold (Paused)",
        "Do **NOT** invoke `claude-2`",
        "Tier 1 (Primary Subscription Account — `claude`, Opus `5-5` Only)",
        "claude --model claude-opus-5-5 --effort xhigh",
        "Do **NOT** attempt `claude-opus-5-6` on subscription accounts",
        "Tier 2 (`claude-api` Paid API Fallback",
        "claude-api --model claude-opus-5-6 --effort xhigh",
        "claude-api --model claude-opus-5-5 --effort xhigh",
        "Tier 3 (Graceful Fallback — Antigravity + Codex Astra Absorb Full Opus Role)",
        "gpt-6.3-astra",
        "--effort xhigh",
        "-mnt-fast-backup-panzihao-code-PixelDiT/",
        "--max-turns 20",
        "Track 2A",
        "Track 2B",
        "Track 2C",
        "No Veto Power for Codex on Creative Ideas",
        "NO Opus code audit",
        "No nested / concurrent CLI invocations",
    ):
        assert required in text, f"Missing Tri-AI rule: {required}"


def test_lossless_infra_loop_invariants():
    text = agents()
    for required in (
        "Co-Designed Lossless Acceleration",
        "Tier-A",
        "Tier-B",
        "max_abs_diff <= 1e-4",
        "grad_cos >= 0.99999",
        "<= 100ms",
        "cuda.synchronize()",
        ">= 95%",
        "Infra Stage 1",
        "Infra Stage 2",
        "Infra Stage 3",
        "Infra Stage 4",
    ):
        assert required in text, f"Missing Lossless Infra §2B rule: {required}"


def test_network_mirrors_and_storage_discipline():
    text = agents()
    for required in (
        "/mnt/fast-backup/panzihao/envs/pixeldit",
        "/mnt/fast-backup/panzihao/envs/h3/bin/python3.12",
        "/mnt/fast-backup/panzihao/outputs/pixeldit",
        "plt-video-generation",
        "oss-cn-zhangjiakou-internal.aliyuncs.com",
        "HF_ENDPOINT=https://hf-mirror.com",
        "HF_HUB_OFFLINE=1",
        "http://yum.tbsite.net/pypi/simple",
        "nebulactl",
        "ossutil",
    ):
        assert required in text, f"Missing storage/mirror rule: {required}"


def test_pixeldit_scientific_invariants():
    text = agents()
    for required in (
        "Zero-REPA & Pure Pixel-Space Elegance",
        "NO REPA (`REPA=OFF` permanently)",
        "NO external pretrained teachers",
        "NO external static dataset statistics or hand-crafted priors",
        "100% zero-prior, self-contained, and learned purely end-to-end from raw pixels",
        "Zero A+B Stacking",
        "Core Four-Pillar Unified Research Agenda",
        "Self-Emergent Encoder Representations",
        "Principled Latent Bottleneck",
        "Beyond Naive Per-Pixel AdaLN",
        "Beyond Naive Pre-Attention Linear Compression",
        "Zero-REPA & Zero-External-Teacher Research Mandate",
        "pixdit_core/pixeldit_c2i.py",
        "pixdit_core/pixeldit_t2i.py",
        "tools/compute_flops.py",
        "pit_adaln_post_modulation",
        "FlowDPMSolverSampler",
        "adm_eval",
        "limit_val_batches: 0",
        "tools/cfg_search.py",
        "tools/eval_cfg_search.py",
        "adm_in256_stats.npz",
        "Best CFG FID",
        "skip `CFG=1.0`",
        "Strict Single-Seed Policy (`seed=5000`",
        "Do NOT run multi-seed",
        "save_top_k: 0",
        "enable_version_counter: false",
        "AtomicCheckpointIO",
        "train_complete.json",
        "eval_in256.tar",
    ):
        assert required in text, f"Missing PixelDiT scientific invariant: {required}"


def test_cluster_h200_oneshot_and_watcher_mandates():
    text = agents()
    for required in (
        "STRICTLY PROHIBITED: Persistent / Resident Worker Nodes",
        "4 × 1-Node 8-GPU H200-141GB",
        "pailitao_aigc_l20z_subdomain=4",
        "pailitao_aigc",
        "pytorch280",
        "A800_AIGC_infer=0",
        "A100_AIGC_infer=0",
        "A100_AIGC_infer_1=0",
        "content_aigc_new_h20_na61=0",
        "cluster/ctl.sh",
        "cluster/quota.conf",
        "cluster/watch_until_event.py",
        "NEVER use recurring `schedule` polling crons",
        "user_id=522741",
        "pixeldit-*",
        "rawgen-*",
        "PIXELDIT_ALLOW_SECONDARY_USER=0",
        "SIGTERM",
        "_OSS_COMPLETE",
        "ctl.sh resume-job",
        "flock",
    ):
        assert required in text, f"Missing cluster policy rule: {required}"


def test_quota_conf_matches_approved_4x_h200_allocation():
    lines = (ROOT / "cluster" / "quota.conf").read_text(encoding="utf-8").splitlines()
    kv = {}
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    assert kv.get("pailitao_aigc_l20z_subdomain") == "4"
    assert kv.get("A800_AIGC_infer") == "0"
    assert kv.get("A100_AIGC_infer") == "0"
    assert kv.get("A100_AIGC_infer_1") == "0"
    assert kv.get("content_aigc_new_h20_na61") == "0"


def test_no_conflicting_upstream_agent_skills_or_rules():
    assert not (ROOT / ".agents" / "skills").exists()
    assert not (ROOT / ".claude" / "skills").exists()
    assert not (ROOT / ".codex" / "rules").exists()


def test_pixeldit_venv_portable_under_fast_backup():
    py = Path("/mnt/fast-backup/panzihao/envs/pixeldit/bin/python")
    assert py.exists(), f"Missing portable virtualenv at {py}"
    resolved = os.path.realpath(str(py))
    assert resolved.startswith("/mnt/fast-backup/"), (
        f"pixeldit venv python ({py} -> {resolved}) must resolve under /mnt/fast-backup for portability"
    )
