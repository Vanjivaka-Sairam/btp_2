import os
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset


VALID_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}


# find matched (low, high) pairs by filename under root, tries common subdir names
def _find_pairs(root: str,
                low_subdir: str = 'low',
                high_subdir: str = 'high') -> List[Tuple[str, str]]:
    low_dir  = Path(root) / low_subdir
    high_dir = Path(root) / high_subdir
    for ld, hd in [('low', 'high'), ('input', 'target'),
                   ('hazy', 'clear'), ('blurry', 'sharp')]:
        if (Path(root) / ld).exists() and (Path(root) / hd).exists():
            low_dir, high_dir = Path(root) / ld, Path(root) / hd
            break

    pairs = []
    for img_path in sorted(low_dir.rglob('*')):
        if img_path.suffix.lower() in VALID_EXTS:
            gt_path = high_dir / img_path.relative_to(low_dir)
            if not gt_path.exists():
                for ext in VALID_EXTS:
                    alt = gt_path.with_suffix(ext)
                    if alt.exists():
                        gt_path = alt
                        break
            if gt_path.exists():
                pairs.append((str(img_path), str(gt_path)))
    return pairs


def _load_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# hwc uint8 -> chw float32 [0, 1]
def _to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0


class PairedDataset(Dataset):
    def __init__(
        self,
        root:       str,
        patch_size: int  = 256,
        augment:    bool = True,
        is_haze:    bool = False,
    ):
        self.pairs      = _find_pairs(root)
        self.patch_size = patch_size
        self.augment    = augment
        self.is_haze    = is_haze

        if len(self.pairs) == 0:
            raise FileNotFoundError(
                f"No paired images found in {root}. "
                "Expected subfolders: low/high, input/target, hazy/clear, or blurry/sharp."
            )

    def __len__(self) -> int:
        return len(self.pairs)

    def _random_crop(self, low: np.ndarray, high: np.ndarray):
        H, W, _ = high.shape
        P = self.patch_size
        if H < P or W < P:
            low  = cv2.resize(low,  (max(W, P), max(H, P)))
            high = cv2.resize(high, (max(W, P), max(H, P)))
            H, W = high.shape[:2]
        y = random.randint(0, H - P)
        x = random.randint(0, W - P)
        return low[y:y+P, x:x+P], high[y:y+P, x:x+P]

    def _augment(self, low: np.ndarray, high: np.ndarray):
        if random.random() > 0.5:
            low, high = low[:, ::-1].copy(), high[:, ::-1].copy()  # hflip
        if random.random() > 0.5:
            low, high = low[::-1].copy(), high[::-1].copy()        # vflip
        return low, high

    def __getitem__(self, idx: int) -> dict:
        low_path, high_path = self.pairs[idx]
        low_u8  = _load_rgb(low_path)   # uint8 [0, 255]
        high_u8 = _load_rgb(high_path)  # uint8 [0, 255]

        if self.patch_size > 0:
            low_u8, high_u8 = self._random_crop(low_u8, high_u8)

        if self.augment:
            low_u8, high_u8 = self._augment(low_u8, high_u8)

        return {
            'low':       _to_tensor(low_u8),
            'high':      _to_tensor(high_u8),
            'haze_mask': torch.tensor(self.is_haze, dtype=torch.bool),
            'path':      low_path,
        }


# build a combined dataset from all configured paths that exist on disk
def build_dataset(cfg, split: str = 'train') -> ConcatDataset:
    datasets = []
    is_train = (split == 'train')

    # (path, is_haze)
    if is_train:
        candidates = [
            (cfg.lolv1_train,      False),
            (cfg.lolblur_train,    False),
            (cfg.lolv2_real_train, False),
            (cfg.lolv2_syn_train,  False),
            (cfg.lsrw_train,       False),
            (cfg.haze_train,       True),
            (cfg.ohaze_train,      True),
        ]
    else:
        candidates = [
            (getattr(cfg, 'lolv1_val', ''), False),
            (getattr(cfg, 'ohaze_val', ''), True),
        ]

    for path, is_haze in candidates:
        if path and os.path.isdir(path):
            try:
                ds = PairedDataset(
                    root       = path,
                    patch_size = cfg.patch_size if is_train else 0,
                    augment    = is_train,
                    is_haze    = is_haze,
                )
                datasets.append(ds)
                print(f"  [OK] Loaded {len(ds):>6} pairs from {path}")
            except FileNotFoundError as e:
                print(f"  [SKIP] {path}: {e}")

    if not datasets:
        raise RuntimeError(
            f"No {split} datasets loaded. Please set data paths in config.py "
            "and ensure each folder has low/ and high/ (or hazy/clear) subdirectories."
        )

    combined = ConcatDataset(datasets)
    print(f"  >> Total: {len(combined)} {split} pairs from {len(datasets)} datasets")
    return combined
