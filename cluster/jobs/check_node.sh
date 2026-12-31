#!/usr/bin/env bash
# Standalone one-shot remote node & PixelDiT runtime self-check.
set -euo pipefail
pixeldit_require_snapshot

echo "Checking job=$PIXELDIT_JOB_NAME queue=$PIXELDIT_QUEUE nnodes=$NNODES gpus_per_node=$NPROC_PER_NODE total_gpus=$PIXELDIT_TOTAL_GPUS host=$(hostname)"
lscpu | grep -E "Model name|CPU\(s\):" || true
free -g
ibstat -s 2>/dev/null || true
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv

"$PIXELDIT_PY" -B - <<'PY'
import os
import sys
import torch
import lightning

from pixdit_core.pixeldit_c2i import PixDiT
from pixdit_core.pixeldit_t2i import PixDiT_T2I

assert sys.prefix == os.environ["PIXELDIT_ENV"], (sys.prefix, os.environ["PIXELDIT_ENV"])
print("Runtime:", sys.prefix, sys.version.split()[0], "torch:", torch.__version__, "cuda:", torch.version.cuda, "lightning:", lightning.__version__)

expected = int(os.environ.get("NPROC_PER_NODE", "8"))
assert torch.cuda.is_available() and torch.cuda.device_count() == expected, (
    torch.cuda.is_available(),
    torch.cuda.device_count(),
    expected,
)

for i in range(expected):
    prop = torch.cuda.get_device_properties(i)
    assert prop.total_memory >= 78 * 2**30, prop
    if os.environ["PIXELDIT_QUEUE"] == "pailitao_aigc_l20z_subdomain":
        assert prop.total_memory >= 130 * 2**30, prop

# Small compiled forward + backward check on GPU 0 (verifies Hopper SM90 / Inductor toolchain)
torch.cuda.set_device(0)
model = PixDiT(
    in_channels=3,
    patch_size=16,
    num_groups=4,
    hidden_size=256,
    patch_depth=2,
    pixel_depth=1,
    num_classes=10,
    pixel_hidden_size=16,
).cuda()
compiled_model = torch.compile(model)
x = torch.randn(2, 3, 64, 64, device="cuda", dtype=torch.bfloat16)
t = torch.tensor([0.5, 0.25], device="cuda", dtype=torch.bfloat16)
y = torch.tensor([0, 1], device="cuda", dtype=torch.long)
with torch.autocast("cuda", dtype=torch.bfloat16):
    out = compiled_model(x, t, y)
    loss = out.float().pow(2).mean()
loss.backward()
assert out.shape == x.shape and torch.isfinite(loss), (out.shape, loss)
print("Compiled PixDiT forward/backward PASS:", tuple(out.shape), "loss=", float(loss))

# Verify offline DINOv2 REPA encoder if staged on node
import pathlib
if pathlib.Path(os.environ.get("PIXELDIT_DINOV2_CKPT", "")).is_file():
    sys.path.insert(0, os.path.join(os.environ["PIXELDIT_ROOT"], "c2i"))
    from src.diffusion import DINOv2
    dino = DINOv2().cuda().eval()
    raw = torch.rand(2, 3, 256, 256, device="cuda")
    with torch.no_grad():
        feat = dino(raw)
    assert feat.shape == (2, 256, 768) and torch.isfinite(feat).all(), feat.shape
    print("Offline DINOv2 REPA encoder PASS:", tuple(feat.shape))
PY

echo "=== Running 8-GPU NCCL all_reduce verification ==="
NCCL_CHECK_PY="/tmp/pixeldit_nccl_check_$$.py"
cat > "$NCCL_CHECK_PY" <<'PY'
import os
import torch
import torch.distributed as dist

dist.init_process_group(backend="nccl")
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
t = torch.ones(1, device="cuda") * (dist.get_rank() + 1)
dist.all_reduce(t)
expected = dist.get_world_size() * (dist.get_world_size() + 1) // 2
assert int(t.item()) == expected, (t.item(), expected)
if dist.get_rank() == 0:
    print(f"NCCL ALL_REDUCE PASS: world_size={dist.get_world_size()} sum={int(t.item())}")
dist.destroy_process_group()
PY
pixeldit_torchrun "$NCCL_CHECK_PY"
rm -f "$NCCL_CHECK_PY"
echo "Ready"
