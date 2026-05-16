import os
import sys
import argparse
import time
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
import numpy as np
from PIL import Image
from tqdm import tqdm

from config import ModelConfig, InferenceConfig
from models import build_darkhazeir
from utils  import LargeImageInference


VALID_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}


# load image as (3, h, w) float tensor in [0, 1]
def load_image(path: str) -> torch.Tensor:
    img = Image.open(path).convert('RGB')
    return TF.to_tensor(img)


# save (3, h, w) float tensor as image file
def save_image(tensor: torch.Tensor, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    img = tensor.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    img = (img * 255).astype(np.uint8)
    Image.fromarray(img).save(path)


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2).item()
    return 10 * np.log10(1.0 / (mse + 1e-10))


@torch.no_grad()
def run_inference(model, img: torch.Tensor, device: torch.device) -> torch.Tensor:
    model.eval()
    inp = img.unsqueeze(0).to(device)
    out, _ = model(inp)
    return out.squeeze(0).clamp(0, 1).cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',      type=str, required=True)
    parser.add_argument('--output',     type=str, default='results')
    parser.add_argument('--ckpt',       type=str, default='checkpoints/best.pth')
    parser.add_argument('--large',      action='store_true')
    parser.add_argument('--patch_size', type=int, default=512)
    parser.add_argument('--overlap',    type=int, default=64)
    parser.add_argument('--device',     type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    cfg_model = ModelConfig()
    model     = build_darkhazeir(cfg_model)

    if os.path.isfile(args.ckpt):
        ckpt  = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        state = ckpt.get('model', ckpt)  # support both raw state_dict and full checkpoint
        model.load_state_dict(state)
        print(f"Loaded checkpoint: {args.ckpt}")
    else:
        print(f"[WARNING] Checkpoint not found: {args.ckpt} — running with random weights.")

    model.to(device).eval()
    print(f"DarkHazeIR params: {model.count_params() / 1e6:.2f} M")

    # build patch inferrer only if large-image mode is requested
    large_infer = LargeImageInference(
        model,
        patch_size = args.patch_size,
        overlap    = args.overlap,
        device     = args.device,
    ) if args.large else None

    inp = Path(args.input)
    if inp.is_file():
        img_paths = [inp]
    elif inp.is_dir():
        img_paths = sorted([p for p in inp.rglob('*') if p.suffix.lower() in VALID_EXTS])
    else:
        print(f"Input path not found: {args.input}")
        sys.exit(1)

    print(f"Processing {len(img_paths)} image(s)...")
    os.makedirs(args.output, exist_ok=True)

    total_time = 0.0
    for img_path in tqdm(img_paths, desc='Restoring'):
        img = load_image(str(img_path))
        _, H, W = img.shape

        t0 = time.time()
        if args.large or max(H, W) > args.patch_size * 2:
            if large_infer is None:
                large_infer = LargeImageInference(model, args.patch_size, args.overlap, args.device)
            restored = large_infer(img)
        else:
            restored = run_inference(model, img, device)
        total_time += time.time() - t0

        rel      = img_path.relative_to(inp.parent if inp.is_file() else inp)
        out_path = Path(args.output) / rel.with_suffix('.png')
        save_image(restored, str(out_path))

    avg_time = total_time / len(img_paths)
    print(f"\nDone. {len(img_paths)} images in {total_time:.1f}s "
          f"(avg {avg_time:.2f}s/img)\nSaved to: {args.output}")


if __name__ == '__main__':
    main()
