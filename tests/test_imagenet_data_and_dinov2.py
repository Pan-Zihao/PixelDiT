"""Bitwise equivalence tests for reused ImageNet backends (HDF5 / Memmap / Arrow / ImageFolder) and offline DINOv2."""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import PIL.Image
import pyarrow as pa
import pyarrow.ipc as ipc
import pytest
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "c2i") not in sys.path:
    sys.path.insert(0, str(ROOT / "c2i"))

from src.data import (  # noqa: E402
    ArrowImageNetDataset,
    CustomINH5Dataset,
    ImageFolderDataset,
    MemmapImageNetDataset,
    center_crop_arr,
    collate_fn,
)
from src.diffusion import DINOv2  # noqa: E402


def _make_synthetic_datasets(tmp_path: Path, n: int = 8, size: int = 32):
    rng = np.random.default_rng(12345)
    raw_imgs = rng.integers(0, 256, size=(n, size, size, 3), dtype=np.uint8)
    raw_labels = np.array([i % 4 for i in range(n)], dtype=np.int16)

    # 1. Official REPA-E HDF5 format
    h5_dir = tmp_path / "in_h5"
    h5_dir.mkdir()
    filelist = []
    label_pairs = []
    with h5py.File(h5_dir / "images.h5", "w") as hf:
        for i in range(n):
            buf = io.BytesIO()
            PIL.Image.fromarray(raw_imgs[i], mode="RGB").save(buf, format="PNG")
            fname = f"00000/img{i:08d}.png"
            hf.create_dataset(fname, data=np.frombuffer(buf.getvalue(), dtype=np.uint8))
            filelist.append(fname)
            label_pairs.append([fname, int(raw_labels[i])])
        ds_json = json.dumps({"labels": label_pairs}).encode("utf-8")
        hf.create_dataset("dataset.json", data=np.frombuffer(ds_json, dtype=np.uint8))
    (h5_dir / "images_h5.json").write_text(json.dumps(filelist), encoding="utf-8")

    # 2. Memmap format (matches irepa_memmap / pmfm_memmap256)
    mm_dir = tmp_path / "in_memmap"
    mm_dir.mkdir()
    raw_imgs.tofile(mm_dir / "train_images.u8")
    raw_labels.tofile(mm_dir / "train_labels.i16")
    (mm_dir / "meta.json").write_text(
        json.dumps({"N": n, "images": [n, size, size, 3]}), encoding="utf-8"
    )

    # 3. Arrow format (matches imagenet512 shards)
    arrow_dir = tmp_path / "in_arrow"
    arrow_dir.mkdir()
    img_struct_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    split = n // 2
    shard_names = []
    for s_idx, (lo, hi) in enumerate([(0, split), (split, n)]):
        img_vals = []
        lbl_vals = []
        id_vals = []
        for i in range(lo, hi):
            buf = io.BytesIO()
            PIL.Image.fromarray(raw_imgs[i], mode="RGB").save(buf, format="PNG")
            img_vals.append({"bytes": buf.getvalue(), "path": ""})
            lbl_vals.append(int(raw_labels[i]))
            id_vals.append(i)
        tbl = pa.table(
            {
                "id": pa.array(id_vals, type=pa.int32()),
                "image": pa.array(img_vals, type=img_struct_type),
                "label": pa.array(lbl_vals, type=pa.int32()),
            }
        )
        sname = f"data-{s_idx:05d}-of-00002.arrow"
        shard_names.append(sname)
        with pa.OSFile(str(arrow_dir / sname), "wb") as sink:
            with ipc.new_stream(sink, tbl.schema) as writer:
                writer.write_table(tbl)
    (arrow_dir / "state.json").write_text(
        json.dumps({"_data_files": [{"filename": s} for s in shard_names], "_fingerprint": "unit_test"}),
        encoding="utf-8",
    )

    # 4. ImageFolder format (square PNGs of target size -> center_crop_arr is identity)
    folder_dir = tmp_path / "in_folder"
    for i in range(n):
        cdir = folder_dir / "train" / f"c{int(raw_labels[i]):02d}"
        cdir.mkdir(parents=True, exist_ok=True)
        PIL.Image.fromarray(raw_imgs[i], mode="RGB").save(cdir / f"img_{i:04d}.png")

    return raw_imgs, raw_labels, h5_dir, mm_dir, arrow_dir, folder_dir


def test_bitwise_exact_parity_across_all_imagenet_backends(tmp_path):
    _, _, h5_dir, mm_dir, arrow_dir, folder_dir = _make_synthetic_datasets(tmp_path, n=8, size=32)

    ds_h5 = CustomINH5Dataset(str(h5_dir), random_flip=False)
    ds_mm_auto = CustomINH5Dataset(str(mm_dir), random_flip=False)
    ds_mm = MemmapImageNetDataset(str(mm_dir), random_flip=False)
    ds_arrow_auto = CustomINH5Dataset(str(arrow_dir), random_flip=False)
    ds_arrow = ArrowImageNetDataset(str(arrow_dir), random_flip=False)
    ds_folder_auto = CustomINH5Dataset(str(folder_dir), random_flip=False, image_size=32)

    assert isinstance(ds_mm_auto._delegate, MemmapImageNetDataset)
    assert isinstance(ds_arrow_auto._delegate, ArrowImageNetDataset)
    assert isinstance(ds_folder_auto._delegate, ImageFolderDataset)
    assert len(ds_h5) == len(ds_mm_auto) == len(ds_mm) == len(ds_arrow_auto) == len(ds_arrow) == len(ds_folder_auto) == 8

    for idx in range(len(ds_h5)):
        ref_x, ref_y, ref_meta = ds_h5[idx]
        for other in (ds_mm_auto, ds_mm, ds_arrow_auto, ds_arrow):
            x, y, meta = other[idx]
            assert y == ref_y and meta["class"] == ref_meta["class"]
            assert x.dtype == torch.float32 and meta["raw_image"].dtype == torch.float32
            assert torch.equal(x, ref_x), f"Mismatch in normalized_image for {type(other)} idx={idx}"
            assert torch.equal(meta["raw_image"], ref_meta["raw_image"])

    # Verify deterministic flip parity under identical torch seed
    ds_h5_f = CustomINH5Dataset(str(h5_dir), random_flip=True)
    ds_mm_f = CustomINH5Dataset(str(mm_dir), random_flip=True)
    ds_ar_f = CustomINH5Dataset(str(arrow_dir), random_flip=True)
    torch.manual_seed(99)
    h5_flips = [ds_h5_f[i][0] for i in range(8)]
    torch.manual_seed(99)
    mm_flips = [ds_mm_f[i][0] for i in range(8)]
    torch.manual_seed(99)
    ar_flips = [ds_ar_f[i][0] for i in range(8)]
    for i in range(8):
        assert torch.equal(h5_flips[i], mm_flips[i])
        assert torch.equal(h5_flips[i], ar_flips[i])

    # Verify multi-worker DataLoader fork safety
    for ds in (ds_mm_auto, ds_arrow_auto):
        loader = DataLoader(ds, batch_size=4, num_workers=2, collate_fn=collate_fn, shuffle=False)
        batches = list(loader)
        assert len(batches) == 2
        bx, by, bmeta = batches[0]
        assert bx.shape == (4, 3, 32, 32) and bmeta["raw_image"].shape == (4, 3, 32, 32)
        assert list(by) == [0, 1, 2, 3]


def test_real_imagenet256_memmap_and_imagenet512_arrow_exact_adm_parity():
    mm_dir = Path("/mnt/fast-backup/panzihao/data/imagenet/irepa_memmap")
    img_train = Path("/mnt/fast-backup/panzihao/data/imagenet/images/train")
    if not (mm_dir.is_dir() and img_train.is_dir()):
        pytest.skip("Real local ImageNet assets unavailable")

    ds256 = CustomINH5Dataset(str(mm_dir), random_flip=False)
    assert len(ds256) == 1281167

    classes = sorted(d for d in os.listdir(img_train) if (img_train / d).is_dir())
    assert len(classes) == 1000
    c0_files = sorted(f for f in os.listdir(img_train / classes[0]) if f.lower().endswith((".jpeg", ".jpg", ".png")))
    for idx in range(4):
        x, y, meta = ds256[idx]
        assert y == 0 and x.shape == (3, 256, 256) and meta["raw_image"].shape == (3, 256, 256)
        raw_pil = PIL.Image.open(img_train / classes[0] / c0_files[idx]).convert("RGB")
        adm256 = np.array(center_crop_arr(raw_pil, 256), dtype=np.uint8).transpose(2, 0, 1)
        expected_raw = torch.from_numpy(np.ascontiguousarray(adm256)).float() / 255.0
        expected_norm = (expected_raw - 0.5) / 0.5
        assert torch.equal(meta["raw_image"], expected_raw)
        assert torch.equal(x, expected_norm)

    # Check ImageNet-512 Arrow shard 0 (direct check on first 2 samples via ArrowImageNetDataset on cached index or shard 0)
    in512_dir = Path("/mnt/fast-backup/panzihao/data/imagenet/imagenet512")
    if in512_dir.is_dir():
        with pa.memory_map(str(in512_dir / "data-00000-of-00990.arrow"), "r") as src:
            tbl = ipc.open_stream(src).read_all()
        for idx in range(3):
            img_dict = tbl["image"][idx].as_py()
            with PIL.Image.open(io.BytesIO(img_dict["bytes"])) as im:
                arr = np.array(im.convert("RGB"), dtype=np.uint8)
            raw_pil = PIL.Image.open(img_train / classes[0] / c0_files[idx]).convert("RGB")
            adm512 = np.array(center_crop_arr(raw_pil, 512), dtype=np.uint8)
            assert np.array_equal(arr, adm512)


def test_offline_dinov2_loads_and_matches_expected_shape():
    ckpt = Path("/mnt/fast-backup/panzihao/pretrained_models/dinov2_vitb14_pretrain.pth")
    repo = Path("/mnt/fast-backup/panzihao/pretrained_models/torch_hub/facebookresearch_dinov2")
    if not (ckpt.is_file() and (repo / "hubconf.py").is_file()):
        pytest.skip("Local DINOv2 assets unavailable")

    assert DINOv2._resolve_local_repo(None) == str(repo)
    assert DINOv2._resolve_local_checkpoint("dinov2_vitb14", None) == str(ckpt)

    encoder = DINOv2()
    assert sum(p.numel() for p in encoder.encoder.parameters()) == 86580480
    if torch.cuda.is_available():
        encoder = encoder.cuda().eval()
        raw = torch.rand(2, 3, 256, 256, device="cuda")
        with torch.no_grad():
            feat = encoder(raw)
        assert feat.shape == (2, 256, 768) and feat.dtype == torch.bfloat16 and torch.isfinite(feat).all()
