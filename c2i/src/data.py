# Modified from https://github.com/MCG-NJU/PixNerd and https://github.com/End2End-Diffusion/REPA-E/

import collections
import glob
import hashlib
import io
import json
import os
import random
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from typing import Any, List, Optional, Union

import h5py
import numpy as np
import PIL.Image
import torch
from lightning.pytorch import LightningDataModule
from lightning.pytorch.utilities.types import EVAL_DATALOADERS, TRAIN_DATALOADERS
from torch.utils.data import DataLoader, Dataset, DistributedSampler, IterableDataset


def _uint8_chw_to_sample(image_chw: np.ndarray, target: int, random_flip: bool = False, return_uint8: bool = False):
    """Shared tensor conversion ensuring bitwise-exact parity across all ImageNet backends."""
    if random_flip and torch.rand(1).item() < 0.5:
        # Flip the width axis of the CHW image.
        image_chw = np.ascontiguousarray(image_chw[..., ::-1])
    else:
        image_chw = np.ascontiguousarray(image_chw)

    image_tensor = torch.from_numpy(image_chw)
    if return_uint8:
        return image_tensor, int(target), {"class": int(target)}
    image_tensor = image_tensor.float() / 255.0
    normalized_image = (image_tensor - 0.5) / 0.5

    target_int = int(target)
    metadata = {
        "raw_image": image_tensor,
        "class": target_int,
    }
    return normalized_image, target_int, metadata


class MemmapImageNetDataset(Dataset):
    """Preprocessed uint8 memmap ImageNet dataset (ADM center-cropped, bit-exact with HDF5).

    Expects `data_dir` containing:
      - `meta.json`: {"images": [N, H, W, 3], ...}
      - `train_images.u8`: raw uint8 array of shape (N, H, W, 3) in RGB order
      - `train_labels.i16`: raw int16 array of shape (N,) with class indices in [0, 999]
    """

    def __init__(self, data_dir: str, random_flip: bool = False, return_uint8: bool = False):
        self.data_dir = data_dir
        self.return_uint8 = return_uint8
        self.random_flip = bool(random_flip)
        meta_path = os.path.join(self.data_dir, "meta.json")
        self.images_path = os.path.join(self.data_dir, "train_images.u8")
        self.labels_path = os.path.join(self.data_dir, "train_labels.i16")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        shape = meta["images"]
        if len(shape) != 4 or int(shape[3]) != 3:
            raise ValueError(f"Expected [N, H, W, 3] in {meta_path}, got {shape}")
        self.count, self.height, self.width, self.channels = (int(v) for v in shape)
        self.nbytes = self.height * self.width * self.channels

        self.labels = np.fromfile(self.labels_path, dtype=np.int16).astype(np.int64)
        if len(self.labels) != self.count:
            raise ValueError(
                f"Label count mismatch in {self.labels_path}: {len(self.labels)} != {self.count}"
            )
        actual_bytes = os.path.getsize(self.images_path)
        expected_bytes = self.count * self.nbytes
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Image memmap size mismatch in {self.images_path}: {actual_bytes} != {expected_bytes}"
            )
        # Opened lazily inside each DataLoader worker so fork/spawn stays safe.
        self._fd: Optional[int] = None

    def __len__(self):
        return self.count

    def __del__(self):
        fd = getattr(self, "_fd", None)
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
            self._fd = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fd"] = None
        return state

    def __getitem__(self, index):
        if index < 0:
            index += self.count
        if index < 0 or index >= self.count:
            raise IndexError(f"Sample index {index} out of range [0, {self.count})")
        if self._fd is None:
            self._fd = os.open(self.images_path, os.O_RDONLY)
        buf = np.empty((self.height, self.width, self.channels), dtype=np.uint8)
        nread = os.preadv(self._fd, [buf], int(index) * self.nbytes)
        if nread != self.nbytes:
            raise IOError(f"Short read for sample {index}: {nread} != {self.nbytes}")
        image_chw = buf.transpose(2, 0, 1)
        return _uint8_chw_to_sample(
            image_chw, int(self.labels[index]), random_flip=self.random_flip, return_uint8=self.return_uint8
        )


class ArrowImageNetDataset(Dataset):
    """Preprocessed HuggingFace Arrow ImageNet dataset (e.g., ADM 512x512 shards).

    Reads `data-*-of-*.arrow` shards using zero-copy PyArrow IPC stream memory maps
    with a small per-worker LRU shard cache and bitwise-exact sample formatting.
    """

    def __init__(self, data_dir: str, random_flip: bool = False, max_cached_shards: int = 2,
                 return_uint8: bool = False):
        import pyarrow as pa
        import pyarrow.ipc as ipc

        self.data_dir = os.path.abspath(data_dir)
        self.return_uint8 = return_uint8
        self.random_flip = bool(random_flip)
        self.max_cached_shards = max(1, int(max_cached_shards))

        state_path = os.path.join(self.data_dir, "state.json")
        fingerprint = ""
        if os.path.isfile(state_path):
            with open(state_path, "r", encoding="utf-8") as f:
                state = json.load(f)
            fingerprint = str(state.get("_fingerprint", ""))
            shard_names = [entry["filename"] for entry in state.get("_data_files", [])]
            self.shard_paths = [os.path.join(self.data_dir, name) for name in shard_names]
        else:
            self.shard_paths = sorted(glob.glob(os.path.join(self.data_dir, "data-*-of-*.arrow")))
            if not self.shard_paths:
                self.shard_paths = sorted(glob.glob(os.path.join(self.data_dir, "*.arrow")))
        if not self.shard_paths:
            raise FileNotFoundError(f"No .arrow shards found in {self.data_dir}")

        counts = self._load_or_build_shard_counts(pa, ipc, fingerprint)
        self.shard_counts = [int(c) for c in counts]
        self._cum_rows = np.cumsum(self.shard_counts, dtype=np.int64)
        self.count = int(self._cum_rows[-1]) if len(self._cum_rows) > 0 else 0
        self._shard_cache: Optional[collections.OrderedDict] = None

    def _index_cache_path(self, fingerprint: str) -> str:
        sig_src = f"{os.path.realpath(self.data_dir)}:{fingerprint}:{len(self.shard_paths)}"
        digest = hashlib.sha256(sig_src.encode("utf-8")).hexdigest()[:16]
        tmp_dir = os.environ.get("TMPDIR") or "/tmp"
        return os.path.join(tmp_dir, f"pixeldit_arrow_index_{digest}.json")

    def _load_or_build_shard_counts(self, pa, ipc, fingerprint: str) -> List[int]:
        expected_names = [os.path.basename(p) for p in self.shard_paths]
        candidates = [
            os.path.join(self.data_dir, "arrow_index.json"),
            self._index_cache_path(fingerprint),
        ]
        for cand in candidates:
            if os.path.isfile(cand):
                try:
                    with open(cand, "r", encoding="utf-8") as f:
                        cached = json.load(f)
                    if cached.get("files") == expected_names and len(cached.get("counts", [])) == len(expected_names):
                        return [int(c) for c in cached["counts"]]
                except Exception:
                    pass

        def _count_one(path: str) -> int:
            with pa.memory_map(path, "r") as src:
                reader = ipc.open_stream(src)
                n = 0
                for batch in reader:
                    n += batch.num_rows
                return n

        workers = min(16, max(1, len(self.shard_paths)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            counts = list(pool.map(_count_one, self.shard_paths))

        payload = {"files": expected_names, "counts": counts, "total": sum(counts)}
        cache_dst = candidates[1]
        try:
            os.makedirs(os.path.dirname(cache_dst), exist_ok=True)
            tmp_dst = f"{cache_dst}.tmp.{os.getpid()}"
            with open(tmp_dst, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp_dst, cache_dst)
        except OSError:
            pass
        return counts

    def __len__(self):
        return self.count

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_shard_cache"] = None
        return state

    def _get_table(self, shard_idx: int):
        if self._shard_cache is None:
            self._shard_cache = collections.OrderedDict()
        if shard_idx in self._shard_cache:
            tbl = self._shard_cache.pop(shard_idx)
            self._shard_cache[shard_idx] = tbl
            return tbl
        import pyarrow as pa
        import pyarrow.ipc as ipc

        with pa.memory_map(self.shard_paths[shard_idx], "r") as src:
            tbl = ipc.open_stream(src).read_all()
        self._shard_cache[shard_idx] = tbl
        while len(self._shard_cache) > self.max_cached_shards:
            self._shard_cache.popitem(last=False)
        return tbl

    def __getitem__(self, index):
        if index < 0:
            index += self.count
        if index < 0 or index >= self.count:
            raise IndexError(f"Sample index {index} out of range [0, {self.count})")
        shard_idx = int(np.searchsorted(self._cum_rows, index, side="right"))
        prev_total = int(self._cum_rows[shard_idx - 1]) if shard_idx > 0 else 0
        local_idx = int(index) - prev_total
        tbl = self._get_table(shard_idx)
        img_cell = tbl["image"][local_idx].as_py()
        raw_bytes = img_cell["bytes"] if isinstance(img_cell, dict) else img_cell
        with PIL.Image.open(io.BytesIO(raw_bytes)) as pil_img:
            image_hwc = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        image_chw = image_hwc.transpose(2, 0, 1)
        target = int(tbl["label"][local_idx].as_py())
        return _uint8_chw_to_sample(
            image_chw, target, random_flip=self.random_flip, return_uint8=self.return_uint8
        )


class CustomINH5Dataset(Dataset):
    """ImageNet dataset supporting HDF5 (REPA-E), uint8 memmap, Arrow shards, and ImageFolder.

    Preserves bitwise-identical output format `(normalized_image, target, metadata)` across all
    backends so existing preprocessed ImageNet caches can be reused with zero divergence.
    """

    def __init__(self, data_dir: str, random_flip: bool = False, image_size: Optional[int] = None,
                 return_uint8: bool = False):
        PIL.Image.init()
        self.return_uint8 = return_uint8
        self.random_flip = bool(random_flip)
        self.data_dir = data_dir
        self._delegate: Optional[Dataset] = None
        self.h5f = None

        h5_path = os.path.join(self.data_dir, "images.h5")
        h5_json_path = os.path.join(self.data_dir, "images_h5.json")
        if os.path.isfile(h5_path) and os.path.isfile(h5_json_path):
            supported_ext = PIL.Image.EXTENSION.keys() | {'.npy'}
            self.h5_path = h5_path
            self.h5_json_path = h5_json_path
            self.h5f = h5py.File(self.h5_path, 'r')

            with open(self.h5_json_path, 'r') as f:
                self.h5_json = json.load(f)
            self.filelist = {fname for fname in self.h5_json}
            self.filelist = sorted(fname for fname in self.filelist if self._file_ext(fname) in supported_ext)

            labels = self._load_h5_file("dataset.json")["labels"]
            labels = dict(labels)
            labels = [labels[fname.replace('\\', '/')] for fname in self.filelist]
            labels = np.array(labels)
            self.labels = labels.astype({1: np.int64, 2: np.float32}[labels.ndim])
            return

        if (
            os.path.isfile(os.path.join(self.data_dir, "train_images.u8"))
            and os.path.isfile(os.path.join(self.data_dir, "train_labels.i16"))
            and os.path.isfile(os.path.join(self.data_dir, "meta.json"))
        ):
            self._delegate = MemmapImageNetDataset(
                self.data_dir, random_flip=self.random_flip, return_uint8=self.return_uint8
            )
            return

        if glob.glob(os.path.join(self.data_dir, "*.arrow")):
            self._delegate = ArrowImageNetDataset(
                self.data_dir, random_flip=self.random_flip, return_uint8=self.return_uint8
            )
            return

        if os.path.isdir(os.path.join(self.data_dir, "train")):
            self._delegate = ImageFolderDataset(
                self.data_dir,
                image_size=int(image_size) if image_size is not None else 256,
                random_flip=self.random_flip,
                return_uint8=self.return_uint8,
            )
            return

        raise FileNotFoundError(
            f"Unsupported ImageNet data_dir '{self.data_dir}': expected HDF5 (images.h5 + images_h5.json), "
            f"memmap (train_images.u8 + train_labels.i16 + meta.json), Arrow shards (*.arrow), or ImageFolder (train/)."
        )

    def _load_h5_file(self, path):
        if path.endswith('.png'):
            rtn = np.array(PIL.Image.open(io.BytesIO(np.array(self.h5f[path]))))
            rtn = rtn.reshape(*rtn.shape[:2], -1).transpose(2, 0, 1)
        elif path.endswith('.json'):
            rtn = json.loads(np.array(self.h5f[path]).tobytes().decode('utf-8'))
        elif path.endswith('.npy'):
            rtn = np.array(self.h5f[path])
        else:
            raise ValueError(f'Unknown file type: {path}')
        return rtn

    def __len__(self):
        if self._delegate is not None:
            return len(self._delegate)
        return len(self.filelist)

    def _file_ext(self, fname):
        return os.path.splitext(fname)[1].lower()

    def __del__(self):
        h5f = getattr(self, "h5f", None)
        if h5f is not None:
            try:
                h5f.close()
            except Exception:
                pass
            self.h5f = None

    def __getitem__(self, index):
        if self._delegate is not None:
            return self._delegate[index]
        image_fname = self.filelist[index]
        image = self._load_h5_file(image_fname)
        return _uint8_chw_to_sample(
            image, int(self.labels[index]), random_flip=self.random_flip, return_uint8=self.return_uint8
        )


def center_crop_arr(pil_image, image_size):
    """Center cropping implementation from ADM.

    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=PIL.Image.BOX
        )
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=PIL.Image.BICUBIC
    )
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return PIL.Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


class ImageFolderDataset(Dataset):
    """Raw ImageNet JPEGs, center-cropped at load time.

    Used by the 512x512 recipe, which trains on native-resolution crops rather
    than the pre-packed HDF5 archive.
    """

    def __init__(self, data_dir: str, image_size: int = 512, random_flip: bool = True,
                 return_uint8: bool = False):
        from torchvision.datasets import ImageFolder

        self.dataset = ImageFolder(os.path.join(data_dir, "train"))
        self.image_size = image_size
        self.return_uint8 = return_uint8
        self.random_flip = random_flip

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, target = self.dataset[index]
        image = center_crop_arr(image.convert("RGB"), self.image_size)
        image_chw = np.array(image, dtype=np.uint8).transpose(2, 0, 1)
        return _uint8_chw_to_sample(
            image_chw, int(target), random_flip=self.random_flip, return_uint8=self.return_uint8
        )


def _clean_filename(s: str) -> str:
    s = s.strip().strip('.')
    s = unicodedata.normalize('NFKD', s).encode('ASCII', 'ignore').decode('ASCII')
    illegal_chars = r'[/]'
    s = re.sub(illegal_chars, '_', s)
    s = re.sub(r'_{2,}', '_', s)
    s = s.lower()
    max_length = 200
    s = s[:max_length]
    if not s:
        return 'untitled'
    return s


def _save_fn(image, metadata, root_path):
    image_path = os.path.join(root_path, f"{metadata['filename']}.png")
    PIL.Image.fromarray(image).save(image_path)


class RandomNDataset(Dataset):
    def __init__(self, latent_shape=(4, 64, 64), conditions: Union[int, List, str] = None,
                 seeds=None, max_num_instances=50000, num_samples_per_instance=-1):
        if isinstance(conditions, int):
            conditions = list(range(conditions))
        elif isinstance(conditions, str):
            if os.path.exists(conditions):
                conditions = open(conditions, "r").read().splitlines()
            else:
                raise FileNotFoundError(conditions)
        elif isinstance(conditions, list):
            conditions = conditions
        self.conditions = conditions
        self.num_conditons = len(conditions)
        self.seeds = seeds

        if num_samples_per_instance > 0:
            max_num_instances = num_samples_per_instance * self.num_conditons
        else:
            max_num_instances = max_num_instances

        if seeds is not None:
            self.max_num_instances = len(seeds) * self.num_conditons
            self.num_seeds = len(seeds)
        else:
            self.num_seeds = (max_num_instances + self.num_conditons - 1) // self.num_conditons
            self.max_num_instances = self.num_seeds * self.num_conditons
        self.latent_shape = latent_shape

    def __getitem__(self, idx):
        condition = self.conditions[idx // self.num_seeds]

        seed = random.randint(0, 1 << 31)
        if self.seeds is not None:
            seed = self.seeds[idx % self.num_seeds]

        filename = f"{_clean_filename(str(condition))}_{seed}"
        generator = torch.Generator().manual_seed(seed)
        latent = torch.randn(self.latent_shape, generator=generator, dtype=torch.float32)

        metadata = dict(
            filename=filename,
            seed=seed,
            condition=condition,
            save_fn=_save_fn,
        )
        return latent, condition, metadata

    def __len__(self):
        return self.max_num_instances


class ClassLabelRandomNDataset(RandomNDataset):
    def __init__(self, latent_shape=(4, 64, 64), num_classes=1000, conditions: Union[int, List, str] = None,
                 seeds=None, max_num_instances=50000, num_samples_per_instance=-1):
        if conditions is None:
            conditions = list(range(num_classes))
        super().__init__(latent_shape, conditions, seeds, max_num_instances, num_samples_per_instance)


def mirco_batch_collate_fn(batch):
    return collate_fn([sample for micro_batch in batch for sample in micro_batch])


def _collate_labels(labels: tuple):
    if all(isinstance(label, (int, np.integer)) for label in labels):
        return torch.tensor(labels, dtype=torch.long)
    return labels


def collate_fn(batch):
    x, y, metadata = zip(*batch)
    stacked_metadata = {}
    for key in metadata[0].keys():
        try:
            if isinstance(metadata[0][key], torch.Tensor):
                stacked_metadata[key] = torch.stack([m[key] for m in metadata], dim=0)
            else:
                stacked_metadata[key] = [m[key] for m in metadata]
        except Exception:
            pass
    x = torch.stack(x, dim=0)
    return x, _collate_labels(y), stacked_metadata


def eval_collate_fn(batch):
    x, y, metadata = zip(*batch)
    return torch.stack(x, dim=0), _collate_labels(y), metadata


class ResumableDistributedSampler(DistributedSampler):
    """Skip a rank-local prefix once, without changing Lightning's logical epoch length."""

    _resume_offset: int = 0

    def set_resume_offset(self, sample_offset: int) -> None:
        if not 0 <= sample_offset <= len(self):
            raise ValueError(f"Invalid rank-local sample offset: {sample_offset}")
        self._resume_offset = sample_offset

    def __iter__(self):
        offset, self._resume_offset = self._resume_offset, 0
        return islice(super().__iter__(), offset, None)


class ResumableTrainDataLoader(DataLoader):
    """Checkpoint optimizer commits, never the sampler cursor advanced by prefetch."""

    def __init__(self, *args, sampler: ResumableDistributedSampler, trainer=None, **kwargs):
        self.trainer = trainer
        self.consumed_batches = 0
        generator = torch.Generator().manual_seed(sampler.seed)
        super().__init__(*args, sampler=sampler, generator=generator, **kwargs)

    def _effective_epoch_batches(self) -> int:
        total = len(self)
        num_batches = getattr(self.trainer, "num_training_batches", None)
        if isinstance(num_batches, int) and num_batches > 0:
            return min(total, num_batches)
        if isinstance(num_batches, float) and num_batches != float("inf") and num_batches > 0:
            return min(total, int(num_batches))
        return total

    def state_dict(self) -> dict[str, int]:
        sampler = self.sampler
        accum = getattr(self.trainer, "accumulate_grad_batches", 1)
        if accum != 1:
            raise RuntimeError(
                f"Exact resumable DataLoader cursor requires accumulate_grad_batches==1 (got {accum})"
            )
        epoch, consumed = sampler.epoch, self.consumed_batches
        epoch_batches = self._effective_epoch_batches()
        step = getattr(self.trainer, "global_step", None)
        if step is not None and epoch_batches:
            epoch, consumed = divmod(step, epoch_batches)
        return dict(
            seed=sampler.seed,
            epoch=epoch,
            consumed_batches=consumed,
            epoch_batches=epoch_batches,
            batch_size=self.batch_size,
            world_size=sampler.num_replicas,
        )

    def load_state_dict(self, state: dict[str, int]) -> None:
        sampler = self.sampler
        if state["batch_size"] != self.batch_size or state["world_size"] != sampler.num_replicas:
            raise ValueError("Exact training resume requires unchanged batch_size and world_size")
        epoch_batches = self._effective_epoch_batches()
        saved_epoch_batches = state.get("epoch_batches", epoch_batches)
        if saved_epoch_batches != epoch_batches:
            raise ValueError(
                f"Exact training resume requires unchanged epoch_batches ({saved_epoch_batches} != {epoch_batches})"
            )
        self.consumed_batches = state["consumed_batches"]
        if not 0 <= self.consumed_batches < epoch_batches:
            raise ValueError("Invalid consumed_batches for this dataset")
        sampler.seed = state["seed"]
        self.generator.manual_seed(sampler.seed)
        sampler.set_epoch(state["epoch"])
        sampler.set_resume_offset(self.consumed_batches * self.batch_size)


class DataModule(LightningDataModule):
    def __init__(self,
                 train_dataset: Dataset = None,
                 eval_dataset: Dataset = None,
                 pred_dataset: Dataset = None,
                 train_batch_size: int = 64,
                 train_num_workers: int = 16,
                 train_prefetch_factor: int = 8,
                 eval_batch_size: int = 32,
                 eval_num_workers: int = 4,
                 pred_batch_size: int = 32,
                 pred_num_workers: int = 4,
                 seed: int = None):
        super().__init__()
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.pred_dataset = pred_dataset
        self.train_batch_size = train_batch_size
        self.train_num_workers = train_num_workers
        self.train_prefetch_factor = train_prefetch_factor
        self.eval_batch_size = eval_batch_size
        self.pred_batch_size = pred_batch_size
        self.pred_num_workers = pred_num_workers
        self.eval_num_workers = eval_num_workers
        self.seed = seed if seed is not None else int(time.time())
        self._train_dataloader: Optional[DataLoader] = None
        self._resume_state: dict[str, int] = {}

    def state_dict(self) -> dict[str, int]:
        if isinstance(self._train_dataloader, ResumableTrainDataLoader):
            return self._train_dataloader.state_dict()
        return self._resume_state.copy()

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        if state_dict:
            self.seed = state_dict["seed"]
            if isinstance(self._train_dataloader, ResumableTrainDataLoader):
                self._train_dataloader.load_state_dict(state_dict)
            else:
                self._resume_state = state_dict.copy()

    def on_before_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        return batch

    def train_dataloader(self) -> TRAIN_DATALOADERS:
        micro_batch_size = getattr(self.train_dataset, "micro_batch_size", None)
        if micro_batch_size is not None:
            assert self.train_batch_size % micro_batch_size == 0
            dataloader_batch_size = self.train_batch_size // micro_batch_size
            train_collate_fn = mirco_batch_collate_fn
        else:
            dataloader_batch_size = self.train_batch_size
            train_collate_fn = collate_fn

        kwargs = dict(
            batch_size=dataloader_batch_size,
            timeout=6000 if self.train_num_workers else 0,
            num_workers=self.train_num_workers,
            prefetch_factor=self.train_prefetch_factor if self.train_num_workers else None,
            collate_fn=train_collate_fn,
            pin_memory=True,
            persistent_workers=self.train_num_workers > 0,
            drop_last=True,
        )
        if isinstance(self.train_dataset, IterableDataset):
            generator = torch.Generator().manual_seed(self.seed)
            self._train_dataloader = DataLoader(self.train_dataset, generator=generator, **kwargs)
        else:
            sampler = ResumableDistributedSampler(
                self.train_dataset, seed=int(self.seed),
                num_replicas=getattr(self.trainer, "world_size", 1),
                rank=getattr(self.trainer, "global_rank", 0),
            )
            self._train_dataloader = ResumableTrainDataLoader(
                self.train_dataset, sampler=sampler, trainer=self.trainer, **kwargs
            )
            if self._resume_state:
                self._train_dataloader.load_state_dict(self._resume_state)
                self._resume_state = {}
        return self._train_dataloader

    def val_dataloader(self) -> EVAL_DATALOADERS:
        global_rank = self.trainer.global_rank
        world_size = self.trainer.world_size
        sampler = DistributedSampler(self.eval_dataset, num_replicas=world_size, rank=global_rank, shuffle=False)
        return DataLoader(
            self.eval_dataset,
            self.eval_batch_size,
            num_workers=self.eval_num_workers,
            prefetch_factor=2 if self.eval_num_workers else None,
            pin_memory=True,
            sampler=sampler,
            collate_fn=eval_collate_fn,
        )

    def predict_dataloader(self) -> EVAL_DATALOADERS:
        global_rank = self.trainer.global_rank
        world_size = self.trainer.world_size
        sampler = DistributedSampler(self.pred_dataset, num_replicas=world_size, rank=global_rank, shuffle=False)
        return DataLoader(
            self.pred_dataset,
            batch_size=self.pred_batch_size,
            num_workers=self.pred_num_workers,
            prefetch_factor=4 if self.pred_num_workers else None,
            pin_memory=True,
            sampler=sampler,
            collate_fn=eval_collate_fn,
        )

