"""CIFAR-10 dataset partitions and poisoned datasets for Parts A--D.

Strictly implements the Common Setup:
  - Validation set: 1,000 images indexed by ``torch.randperm(50000)[:1000]``
    after ``torch.manual_seed(0)`` (never poisoned).
  - Training pool: remaining 49,000 images.
  - Surrogate pool (Parts C & D): documented deterministic subset of 10,000
    images from the 49,000 training pool (zero overlap with val/test).
  - Triggers inserted AFTER augmentation (RandomCrop + RandomHorizontalFlip)
    and BEFORE CIFAR-10 normalization, in ``[0, 1]`` pixel space.
"""

from __future__ import annotations

import hashlib
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from src.config import (
    ANIMAL_SINK_CLASS,
    DATA_SPLIT_SEED,
    POISON_RATIOS,
    SURROGATE_POOL_SIZE,
    TARGET_CLASS,
    TOTAL_TRAIN_SIZE,
    TRAIN_POOL_SIZE,
    VAL_SIZE,
    VEHICLE_CLASSES,
    VEHICLE_SINK_CLASS,
)
from src.models import normalize_cifar10
from src.triggers import TriggerSpec, apply_t1, apply_t2, apply_t12


@dataclass(frozen=True)
class DatasetSplits:
    """Deterministic index partitions of the 50,000 CIFAR-10 training images."""

    val_indices: List[int]
    train_indices: List[int]
    surrogate_indices: List[int]


def get_cifar10_splits() -> DatasetSplits:
    """Compute the mandated validation, training, and surrogate index splits.

    Calls ``torch.manual_seed(0)`` and ``torch.randperm(50000)`` while saving
    and restoring the caller's global RNG state.

    Returns:
        ``DatasetSplits`` with 1,000 validation indices, 49,000 training pool
        indices, and 10,000 surrogate pool indices (first 10,000 of train pool).
    """
    saved_rng = torch.get_rng_state()
    torch.manual_seed(DATA_SPLIT_SEED)
    perm = torch.randperm(TOTAL_TRAIN_SIZE).tolist()
    torch.set_rng_state(saved_rng)

    val_indices = perm[:VAL_SIZE]
    train_indices = perm[VAL_SIZE:]
    surrogate_indices = train_indices[:SURROGATE_POOL_SIZE]

    assert len(val_indices) == VAL_SIZE
    assert len(train_indices) == TRAIN_POOL_SIZE
    assert len(surrogate_indices) == SURROGATE_POOL_SIZE
    assert len(set(val_indices).intersection(train_indices)) == 0
    return DatasetSplits(
        val_indices=val_indices,
        train_indices=train_indices,
        surrogate_indices=surrogate_indices,
    )


CIFAR10_TGZ_MD5: str = "c58f30108f718f92721af3b95e74349a"
FAST_CIFAR10_MIRRORS: Tuple[str, ...] = (
    "https://huggingface.co/datasets/KDKCE/CIFAR-10/resolve/main/cifar-10-python.tar.gz",
)


@dataclass
class RawCIFAR10:
    """Lightweight CIFAR-10 container matching ``torchvision.datasets.CIFAR10`` fields."""

    data: np.ndarray  # shape (N, 32, 32, 3), dtype uint8
    targets: List[int]

    def __len__(self) -> int:
        """Return total number of stored CIFAR-10 images."""
        return len(self.targets)


BaseCIFAR10 = Union[datasets.CIFAR10, RawCIFAR10]


def _extract_tgz_if_valid(tgz_path: Path, dest_dir: Path) -> bool:
    """Verify official CIFAR-10 MD5 checksum and extract ``cifar-10-batches-py``."""
    h = hashlib.md5()
    with open(tgz_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != CIFAR10_TGZ_MD5:
        return False
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(path=str(dest_dir))
    return (dest_dir / "cifar-10-batches-py" / "data_batch_1").exists()


def _try_load_kaggle_input(data_path: Path) -> Optional[Tuple[BaseCIFAR10, BaseCIFAR10]]:
    """Auto-detect an attached CIFAR-10 dataset inside ``/kaggle/input``."""
    kaggle_in = Path("/kaggle/input")
    if not kaggle_in.exists():
        return None
    for hit in kaggle_in.rglob("data_batch_1"):
        if hit.parent.name == "cifar-10-batches-py":
            root = hit.parent.parent
            print(f"[CIFAR-10] Using attached Kaggle dataset at {root}")
            return (
                datasets.CIFAR10(root=str(root), train=True, download=False),
                datasets.CIFAR10(root=str(root), train=False, download=False),
            )
    for tgz in kaggle_in.rglob("cifar-10-python.tar.gz"):
        print(f"[CIFAR-10] Extracting attached Kaggle archive {tgz}")
        if _extract_tgz_if_valid(tgz, data_path):
            return (
                datasets.CIFAR10(root=str(data_path), train=True, download=False),
                datasets.CIFAR10(root=str(data_path), train=False, download=False),
            )
    return None


def _try_download_hf_datasets(cache_path: Path) -> Optional[Tuple[RawCIFAR10, RawCIFAR10]]:
    """Fetch official ``uoft-cs/cifar10`` from Hugging Face CDN and cache as ``.npz``.

    Preserves the exact sequential ``data_batch_1..5`` training order of CIFAR-10.
    """
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except Exception:
        return None

    try:
        print("[CIFAR-10] Downloading fast Parquet copy from Hugging Face (uoft-cs/cifar10)...")
        hf_ds = load_dataset("uoft-cs/cifar10")

        def _convert(split) -> Tuple[np.ndarray, List[int]]:
            """Convert a Hugging Face CIFAR-10 split into uint8 NHWC array and int labels."""
            imgs = []
            lbls = []
            for row in split:
                imgs.append(np.asarray(row["img"], dtype=np.uint8))
                lbls.append(int(row["label"]))
            return np.stack(imgs, axis=0), lbls

        train_data, train_targets = _convert(hf_ds["train"])
        test_data, test_targets = _convert(hf_ds["test"])
        assert train_data.shape == (50_000, 32, 32, 3) and test_data.shape == (10_000, 32, 32, 3)

        tmp_npz = cache_path.with_name(cache_path.stem + ".tmp.npz")
        np.savez(
            str(tmp_npz),
            train_data=train_data,
            train_targets=np.asarray(train_targets, dtype=np.int64),
            test_data=test_data,
            test_targets=np.asarray(test_targets, dtype=np.int64),
        )
        tmp_npz.replace(cache_path)
        print(f"[CIFAR-10] Cached Hugging Face CIFAR-10 to {cache_path}")
        return (
            RawCIFAR10(data=train_data, targets=train_targets),
            RawCIFAR10(data=test_data, targets=test_targets),
        )
    except Exception as exc:
        print(f"[CIFAR-10] Hugging Face datasets loader failed ({exc}); trying mirror...")
        return None


def _try_download_fast_mirror(data_path: Path) -> Optional[Tuple[BaseCIFAR10, BaseCIFAR10]]:
    """Download MD5-verified ``cifar-10-python.tar.gz`` from fast CDN mirrors."""
    tgz_path = data_path / "cifar-10-python.tar.gz"
    for url in FAST_CIFAR10_MIRRORS:
        try:
            print(f"[CIFAR-10] Downloading tarball from fast mirror: {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as resp, open(tgz_path, "wb") as out_f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out_f.write(chunk)
            if _extract_tgz_if_valid(tgz_path, data_path):
                print("[CIFAR-10] Verified MD5 and extracted successfully.")
                return (
                    datasets.CIFAR10(root=str(data_path), train=True, download=False),
                    datasets.CIFAR10(root=str(data_path), train=False, download=False),
                )
            tgz_path.unlink(missing_ok=True)
        except Exception as exc:
            print(f"[CIFAR-10] Mirror failed ({exc}); trying next fallback...")
            tgz_path.unlink(missing_ok=True)
    return None


def get_base_cifar10(
    data_dir: Path | str, download: bool = True
) -> Tuple[BaseCIFAR10, BaseCIFAR10]:
    """Load raw CIFAR-10 train and test datasets without transforms.

    Avoids the slow University of Toronto mirror on Kaggle via a 5-tier fast cascade:
      1. Existing local ``cifar-10-batches-py`` or ``cifar10_cache.npz`` cache.
      2. Pre-attached Kaggle dataset under ``/kaggle/input``.
      3. Official Hugging Face ``uoft-cs/cifar10`` Parquet CDN (~3--5 s on Kaggle).
      4. Fast Hugging Face tarball mirror with strict official MD5 verification.
      5. Last-resort fallback to ``torchvision.datasets.CIFAR10(download=True)``.

    Args:
        data_dir: Directory where CIFAR-10 is stored or cached.
        download: Whether to fetch CIFAR-10 if not already cached locally.

    Returns:
        Tuple ``(raw_train_dataset, raw_test_dataset)`` exposing ``.data`` and ``.targets``.
    """
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    # 1. Local torchvision extraction or fast .npz cache
    if (data_path / "cifar-10-batches-py" / "data_batch_1").exists():
        return (
            datasets.CIFAR10(root=str(data_path), train=True, download=False),
            datasets.CIFAR10(root=str(data_path), train=False, download=False),
        )
    cache_path = data_path / "cifar10_cache.npz"
    if cache_path.exists():
        with np.load(str(cache_path)) as npz:
            return (
                RawCIFAR10(data=npz["train_data"], targets=npz["train_targets"].tolist()),
                RawCIFAR10(data=npz["test_data"], targets=npz["test_targets"].tolist()),
            )

    # 2. Attached Kaggle input dataset (instant, offline)
    kaggle_res = _try_load_kaggle_input(data_path)
    if kaggle_res is not None:
        return kaggle_res

    if not download:
        raise FileNotFoundError(f"CIFAR-10 not found in {data_path} and download=False.")

    # 3. Official Hugging Face CDN (uoft-cs/cifar10, exact data_batch_1..5 order)
    hf_res = _try_download_hf_datasets(cache_path)
    if hf_res is not None:
        return hf_res

    # 4. Fast direct tarball mirror with strict MD5 verification
    mirror_res = _try_download_fast_mirror(data_path)
    if mirror_res is not None:
        return mirror_res

    # 5. Last-resort torchvision default (cs.toronto.edu)
    print("[CIFAR-10] Falling back to torchvision default download...")
    raw_train = datasets.CIFAR10(root=str(data_path), train=True, download=True)
    raw_test = datasets.CIFAR10(root=str(data_path), train=False, download=True)
    return raw_train, raw_test


def gpu_cifar10_augment(x: torch.Tensor, padding: int = 4) -> torch.Tensor:
    """Vectorized ``RandomCrop(32, padding=4)`` + ``RandomHorizontalFlip(0.5)`` on GPU.

    Exact tensor equivalent of ``torchvision.transforms.RandomCrop(32, padding=4)``
    (zero-fill) followed by ``RandomHorizontalFlip(p=0.5)`` on ``[0, 1]`` batches.

    Args:
        x: Float tensor of shape ``(N, 3, 32, 32)`` in ``[0, 1]``.
        padding: Zero-padding border on all four sides (default 4).

    Returns:
        Augmented tensor of shape ``(N, 3, 32, 32)`` in ``[0, 1]``.
    """
    bsz, _c, h, w = x.shape
    padded = F.pad(x, (padding, padding, padding, padding), mode="constant", value=0.0)
    top = torch.randint(0, 2 * padding + 1, (bsz,), device=x.device)
    left = torch.randint(0, 2 * padding + 1, (bsz,), device=x.device)
    batch_idx = torch.arange(bsz, device=x.device)[:, None, None]
    row_idx = top[:, None, None] + torch.arange(h, device=x.device)[None, :, None]
    col_idx = left[:, None, None] + torch.arange(w, device=x.device)[None, None, :]
    cropped = (
        padded.permute(0, 2, 3, 1)[batch_idx, row_idx, col_idx]
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    flip_mask = torch.rand(bsz, device=x.device) < 0.5
    if flip_mask.any():
        cropped[flip_mask] = torch.flip(cropped[flip_mask], dims=[3])
    return cropped


class GPUImageBatcher:
    """Zero-overhead GPU-resident CIFAR-10 mini-batch iterator.

    Stores images as contiguous ``uint8 (N, 3, 32, 32)`` directly on ``device``
    (~147 MB for 49k images, <1% of T4 VRAM), eliminating CPU PIL/DataLoader
    worker bottlenecks while preserving exact CIFAR-10 augmentations in ``[0, 1]``.
    """

    def __init__(
        self,
        base_dataset: BaseCIFAR10,
        indices: Optional[List[int]],
        device: torch.device,
        batch_size: int,
        shuffle: bool = False,
        augment: bool = False,
        seed: int = 0,
        roles: Optional[np.ndarray] = None,
        override_targets: Optional[np.ndarray] = None,
    ) -> None:
        """Initialize the GPU-resident image batcher.

        Args:
            base_dataset: Raw CIFAR-10 dataset exposing ``.data`` and ``.targets``.
            indices: Subset indices to load (uses all images if ``None``).
            device: Target compute device (e.g., ``cuda:0`` or ``cpu``).
            batch_size: Mini-batch size.
            shuffle: Whether to permute sample order each epoch.
            augment: Whether to apply vectorized GPU ``RandomCrop(32, 4)`` + ``HFlip``.
            seed: Deterministic seed for per-epoch shuffling.
            roles: Optional per-sample poison role array (``0=clean, 1=G1, 2=G12, 3=G2``).
            override_targets: Optional per-sample target array overriding ``base_dataset.targets``.
        """
        idx_arr = (
            np.arange(len(base_dataset.targets), dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )
        imgs_nhwc = np.ascontiguousarray(base_dataset.data[idx_arr])
        imgs_nchw = np.transpose(imgs_nhwc, (0, 3, 1, 2))
        self.images_u8 = torch.from_numpy(imgs_nchw.copy()).to(device)
        if override_targets is not None:
            self.targets = torch.as_tensor(override_targets, dtype=torch.long, device=device)
        else:
            all_y = np.asarray(base_dataset.targets, dtype=np.int64)
            self.targets = torch.from_numpy(all_y[idx_arr].copy()).to(device)
        self.roles = (
            torch.as_tensor(roles, dtype=torch.int8, device=device)
            if roles is not None
            else None
        )
        self.device = device
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.n = int(self.targets.numel())
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        """Return the number of mini-batches per epoch."""
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        """Yield ``(x, y)`` or ``(x, y, roles)`` mini-batches on ``self.device`` in ``[0, 1]``."""
        perm = torch.randperm(self.n, generator=self.gen).to(self.device) if self.shuffle else None
        for start in range(0, self.n, self.batch_size):
            end = min(start + self.batch_size, self.n)
            if perm is not None:
                sl = perm[start:end]
                x = self.images_u8[sl].float().div_(255.0)
                y = self.targets[sl]
                r = self.roles[sl] if self.roles is not None else None
            else:
                x = self.images_u8[start:end].float().div_(255.0)
                y = self.targets[start:end]
                r = self.roles[start:end] if self.roles is not None else None
            if self.augment:
                x = gpu_cifar10_augment(x, padding=4)
            if r is not None:
                yield x, y, r
            else:
                yield x, y


def build_poison_arrays(
    base_train: BaseCIFAR10,
    train_indices: List[int],
    poison_plan: PoisonPlan,
) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute per-sample role codes (0=clean, 1=G1, 2=G12, 3=G2) and labels.

    Args:
        base_train: Raw CIFAR-10 training dataset.
        train_indices: List of 49,000 training pool indices.
        poison_plan: Disjoint group assignment plan.

    Returns:
        Tuple ``(roles, targets)`` as NumPy arrays aligned with ``train_indices``.
    """
    n = len(train_indices)
    roles = np.zeros(n, dtype=np.int8)
    targets = np.array([int(base_train.targets[i]) for i in train_indices], dtype=np.int64)
    for i in poison_plan.g1_indices:
        roles[i] = 1
        targets[i] = untargeted_poison_label(int(targets[i]))
    for i in poison_plan.g12_indices:
        roles[i] = 2
        targets[i] = TARGET_CLASS
    for i in poison_plan.g2_indices:
        roles[i] = 3
    return roles, targets


def build_augmentation_transform(augment: bool) -> transforms.Compose:
    """Build PIL -> ``[0, 1]`` tensor transform applied BEFORE trigger insertion.

    Args:
        augment: If True, apply ``RandomCrop(32, padding=4)`` and
            ``RandomHorizontalFlip()`` before ``ToTensor()``.

    Returns:
        ``torchvision.transforms.Compose`` outputting float tensors in ``[0, 1]``.
    """
    ops = []
    if augment:
        ops.append(transforms.RandomCrop(32, padding=4))
        ops.append(transforms.RandomHorizontalFlip())
    ops.append(transforms.ToTensor())
    return transforms.Compose(ops)


class CleanCIFAR10Subset(Dataset):
    """CIFAR-10 subset returning ``[0, 1]`` pixel tensors (optionally normalized).

    Returning unnormalized ``[0, 1]`` tensors is used in training-control runs
    (Parts B--D), evaluation, and Neural Cleanse so triggers are applied in
    ``[0, 1]`` pixel space after augmentation and before normalization.
    """

    def __init__(
        self,
        base_dataset: BaseCIFAR10,
        indices: Optional[List[int]] = None,
        augment: bool = False,
        normalize: bool = False,
    ) -> None:
        """Initialize the subset dataset.

        Args:
            base_dataset: Raw ``torchvision.datasets.CIFAR10`` instance.
            indices: Subset indices into ``base_dataset``. If None, uses all samples.
            augment: Whether to apply RandomCrop(32, padding=4) and RandomHorizontalFlip.
            normalize: Whether to apply CIFAR-10 channel normalization before returning.
        """
        self.data = base_dataset.data
        self.targets = base_dataset.targets
        self.indices = list(range(len(self.targets))) if indices is None else list(indices)
        self.transform = build_augmentation_transform(augment=augment)
        self.normalize = normalize

    def __len__(self) -> int:
        """Return the number of samples in this subset."""
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Return augmented/unnormalized (or normalized) image tensor and integer label."""
        real_idx = self.indices[idx]
        img = Image.fromarray(self.data[real_idx])
        x = self.transform(img)
        if self.normalize:
            x = normalize_cifar10(x)
        return x, int(self.targets[real_idx])


@dataclass(frozen=True)
class PoisonPlan:
    """Explicit specification of the disjoint poisoned groups in a 49,000-image pool.

    Attributes:
        rho: Nominal poisoning fraction.
        include_g2: False for the Part A ablation ``P-2`` (where G2 reverts to clean).
        g1_indices: Subset-local indices (in ``0..48999``) assigned to ``G1`` (T1-only).
        g12_indices: Subset-local indices assigned to ``G12`` (T12 -> y_t).
        g2_indices: Subset-local indices assigned to ``G2`` (T2 -> y, empty for P-2).
        reverted_g2_count: Number of G2 images reverted to clean (non-zero only for P-2).
    """

    rho: float
    include_g2: bool
    g1_indices: List[int]
    g12_indices: List[int]
    g2_indices: List[int]
    reverted_g2_count: int = 0

    def summary_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable summary of group counts and effective fraction."""
        total_poisoned = len(self.g1_indices) + len(self.g12_indices) + len(self.g2_indices)
        return {
            "rho_nominal": self.rho,
            "include_g2": self.include_g2,
            "n_g1": len(self.g1_indices),
            "n_g12": len(self.g12_indices),
            "n_g2": len(self.g2_indices),
            "n_reverted_g2": self.reverted_g2_count,
            "n_total_poisoned": total_poisoned,
            "rho_effective": total_poisoned / float(TRAIN_POOL_SIZE),
        }


def compute_group_sizes(rho: float) -> Tuple[int, int, int]:
    """Compute exact integer group sizes ``(|G1|, |G12|, |G2|)`` for fraction ``rho``.

    Rounding rule (20% / 30% / 50% split):
        N_p   = round(rho * 49000)
        |G1|  = floor(0.20 * N_p)
        |G12| = floor(0.30 * N_p)
        |G2|  = N_p - |G1| - |G12|

    Exact counts (zero rounding remainder at all assignment values of rho):
        rho = 1% (N_p = 490):  (98, 147, 245)
        rho = 2% (N_p = 980):  (196, 294, 490)
        rho = 5% (N_p = 2450): (490, 735, 1225)

    Args:
        rho: Poisoning fraction in ``(0, 1)``.

    Returns:
        Tuple ``(n_g1, n_g12, n_g2)`` summing exactly to ``round(rho * 49000)``.
    """
    n_total = int(round(rho * TRAIN_POOL_SIZE))
    r1, r12, _ = POISON_RATIOS
    n_g1 = int(np.floor(r1 * n_total))
    n_g12 = int(np.floor(r12 * n_total))
    n_g2 = n_total - n_g1 - n_g12
    assert n_g1 > 0 and n_g12 > 0 and n_g2 > 0, "All three poison groups must be non-empty"
    assert n_g1 + n_g12 + n_g2 == n_total
    return n_g1, n_g12, n_g2


def build_poison_plan(
    base_train: BaseCIFAR10,
    train_indices: List[int],
    rho: float,
    include_g2: bool = True,
    seed: int = 0,
) -> PoisonPlan:
    """Build disjoint poisoned group indices deterministically from the 49,000 train pool.

    Sampling rules:
      - ``G12`` and ``G2`` are drawn exclusively from non-target images (``y != y_t``)
        so every ``G12`` sample genuinely teaches ``(p1, p2) -> y_t`` and every
        ``G2`` sample genuinely teaches ``p2`` alone does NOT imply ``y_t``.
      - ``G1`` is drawn from the remaining images across all classes, disjoint from
        ``G12`` and ``G2``.
      - When ``include_g2=False`` (model ``P-2``), the exact same ``G1`` and ``G12``
        indices as ``P-3`` are retained, while ``G2`` images revert to clean images
        (controlled ceteris-paribus ablation).

    Args:
        base_train: Raw CIFAR-10 training dataset.
        train_indices: List of 49,000 training pool indices.
        rho: Nominal poisoning fraction (e.g., 0.01, 0.02, 0.05).
        include_g2: Whether to include the ``T2``-only clean-label group.
        seed: Deterministic seed for selecting poisoned sample indices.

    Returns:
        ``PoisonPlan`` specifying disjoint local indices in ``0..48999``.
    """
    n_g1, n_g12, n_g2 = compute_group_sizes(rho)
    rng = np.random.RandomState(seed)

    labels = np.array([base_train.targets[i] for i in train_indices], dtype=np.int64)
    non_target_local = np.where(labels != TARGET_CLASS)[0]
    perm_non_target = rng.permutation(non_target_local)

    g12_idx = perm_non_target[:n_g12].tolist()
    g2_idx_full = perm_non_target[n_g12 : n_g12 + n_g2].tolist()

    used = set(g12_idx) | set(g2_idx_full)
    remaining_local = np.array([i for i in range(len(train_indices)) if i not in used], dtype=np.int64)
    perm_remaining = rng.permutation(remaining_local)
    g1_idx = perm_remaining[:n_g1].tolist()

    # Verify strict disjointness
    assert len(set(g1_idx) & set(g12_idx)) == 0
    assert len(set(g1_idx) & set(g2_idx_full)) == 0
    assert len(set(g12_idx) & set(g2_idx_full)) == 0

    if include_g2:
        return PoisonPlan(
            rho=rho,
            include_g2=True,
            g1_indices=g1_idx,
            g12_indices=g12_idx,
            g2_indices=g2_idx_full,
            reverted_g2_count=0,
        )
    return PoisonPlan(
        rho=rho,
        include_g2=False,
        g1_indices=g1_idx,
        g12_indices=g12_idx,
        g2_indices=[],
        reverted_g2_count=len(g2_idx_full),
    )


def untargeted_poison_label(true_label: int) -> int:
    """Deterministic semantic 2-sink wrong label for Group G1 (T1-only poisoning).

    Flips CIFAR-10 images across the natural vehicle/animal superclass boundary:
      - Vehicles ``{0: airplane, 1: automobile, 8: ship, 9: truck}`` -> ``5`` (dog)
      - Animals  ``{2: bird, 3: cat, 4: deer, 5: dog, 6: frog, 7: horse}`` -> ``1`` (automobile)

    Guarantees both ``y' != true_label`` and ``y' != y_t = 0`` for all 10 classes
    without needing a single-class fallback while aligning with CIFAR-10's primary
    semantic feature axis.

    Args:
        true_label: Ground-truth class index in ``0..9``.

    Returns:
        Poisoned label in ``{1, 5}`` satisfying ``y' != true_label`` and ``y' != 0``.
    """
    return VEHICLE_SINK_CLASS if true_label in VEHICLE_CLASSES else ANIMAL_SINK_CLASS


class PoisonedCIFAR10Dataset(Dataset):
    """Data-poisoned CIFAR-10 dataset for ``P-3``, ``P-2``, ``L2-P``, and ``L12-P``.

    Applies standard augmentations FIRST, then inserts the group-specific trigger
    (``T1``, ``T12``, or ``T2``) in ``[0, 1]`` pixel space, and finally normalizes.
    """

    def __init__(
        self,
        base_train: BaseCIFAR10,
        train_indices: List[int],
        poison_plan: PoisonPlan,
        triggers: TriggerSpec,
        augment: bool = True,
        normalize: bool = True,
    ) -> None:
        """Initialize the poisoned training dataset.

        Args:
            base_train: Raw CIFAR-10 training dataset.
            train_indices: The 49,000 training pool indices.
            poison_plan: Disjoint group assignment plan.
            triggers: Verified ``TriggerSpec`` (fixed or surrogate-learned).
            augment: Whether to apply RandomCrop(32, padding=4) and RandomHorizontalFlip.
            normalize: Whether to apply CIFAR-10 normalization after trigger insertion.
        """
        self.data = base_train.data
        self.targets = base_train.targets
        self.train_indices = list(train_indices)
        self.triggers = triggers.cpu()
        self.transform = build_augmentation_transform(augment=augment)
        self.normalize = normalize

        # Map subset-local index -> role in {"g1", "g12", "g2"}
        self.role_map: Dict[int, str] = {}
        for i in poison_plan.g1_indices:
            self.role_map[i] = "g1"
        for i in poison_plan.g12_indices:
            self.role_map[i] = "g12"
        for i in poison_plan.g2_indices:
            self.role_map[i] = "g2"

    def __len__(self) -> int:
        """Return the number of images in the poisoned training pool (49,000)."""
        return len(self.train_indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Return an augmented, conditionally triggered, and optionally normalized sample."""
        real_idx = self.train_indices[idx]
        img = Image.fromarray(self.data[real_idx])
        x = self.transform(img)  # [0, 1] AFTER augmentation
        y = int(self.targets[real_idx])

        role = self.role_map.get(idx)
        if role == "g1":
            x = apply_t1(x, self.triggers.p1, self.triggers.m1)
            y = untargeted_poison_label(y)
        elif role == "g12":
            x = apply_t12(
                x, self.triggers.p1, self.triggers.m1, self.triggers.p2, self.triggers.m2
            )
            y = TARGET_CLASS
        elif role == "g2":
            x = apply_t2(x, self.triggers.p2, self.triggers.m2)
            # Clean label y preserved

        if self.normalize:
            x = normalize_cifar10(x)
        return x, y
