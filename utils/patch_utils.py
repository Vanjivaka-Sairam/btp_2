import math
import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple


# 1d cosine window: rises from 0 to 1 and back to 0 for seamless blending
def _cosine_window(size: int, device: torch.device) -> torch.Tensor:
    t = torch.linspace(0, math.pi, size, device=device)
    return (1 - torch.cos(t)) / 2


# 2d blending weight (1, h, w) from outer product of two cosine windows
def _patch_weight(ph: int, pw: int, device: torch.device) -> torch.Tensor:
    wy = _cosine_window(ph, device).unsqueeze(1)
    wx = _cosine_window(pw, device).unsqueeze(0)
    return (wy * wx).unsqueeze(0)


# split (c, h, w) image into overlapping patches with stride = patch_size - overlap
def partition_image(
    img: torch.Tensor,
    patch_size: int,
    overlap: int,
) -> Tuple[list, list, Tuple[int, int]]:
    C, H, W = img.shape
    stride  = patch_size - overlap

    H_pad = math.ceil((H - overlap) / stride) * stride + overlap
    W_pad = math.ceil((W - overlap) / stride) * stride + overlap
    pad_h = H_pad - H
    pad_w = W_pad - W

    img_padded = F.pad(img.unsqueeze(0),
                       [0, pad_w, 0, pad_h],
                       mode='reflect').squeeze(0)

    patches   = []
    positions = []
    y = 0
    while y + patch_size <= H_pad:
        x = 0
        while x + patch_size <= W_pad:
            patches.append(img_padded[:, y:y+patch_size, x:x+patch_size])
            positions.append((y, x))
            x += stride
        y += stride

    return patches, positions, (H_pad, W_pad)


# blend overlapping patches back using cosine weights, crop to original size
def stitch_patches(
    patches:    list,
    positions:  list,
    padded_hw:  Tuple[int, int],
    orig_hw:    Tuple[int, int],
    patch_size: int,
    channels:   int = 3,
    device:     torch.device = torch.device('cpu'),
) -> torch.Tensor:
    H_pad, W_pad   = padded_hw
    H_orig, W_orig = orig_hw

    accum  = torch.zeros(channels, H_pad, W_pad, device=device)
    weight = torch.zeros(1,        H_pad, W_pad, device=device)
    pw     = _patch_weight(patch_size, patch_size, device)

    for patch, (y, x) in zip(patches, positions):
        patch = patch.to(device)
        accum [:, y:y+patch_size, x:x+patch_size] += patch * pw
        weight[:,  y:y+patch_size, x:x+patch_size] += pw

    blended = accum / (weight + 1e-8)
    return blended[:, :H_orig, :W_orig]


# patch-based inference for large images: partition -> model -> stitch
class LargeImageInference:
    def __init__(self, model, patch_size: int = 512,
                 overlap: int = 64, device: str = 'cuda'):
        self.model      = model
        self.patch_size = patch_size
        self.overlap    = overlap
        self.device     = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        C, H, W = img.shape

        patches, positions, padded_hw = partition_image(
            img, self.patch_size, self.overlap
        )

        restored_patches = []
        for patch in patches:
            p = patch.unsqueeze(0).to(self.device)
            out, _ = self.model(p)
            out = torch.clamp(out, 0, 1)
            restored_patches.append(out.squeeze(0).cpu())

        return stitch_patches(
            restored_patches, positions, padded_hw,
            orig_hw    = (H, W),
            patch_size = self.patch_size,
            channels   = C,
            device     = torch.device('cpu'),
        )
