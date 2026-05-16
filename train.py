import os
import sys
import time
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from config import ModelConfig, TrainConfig
from models import build_darkhazeir
from losses import DarkHazeIRLoss
from data   import build_dataset


# psnr metric for monitoring
def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2).item()
    if mse == 0:
        return float('inf')
    return 10 * torch.log10(torch.tensor(1.0 / mse)).item()


def save_ckpt(path: str, model, optimizer, scheduler, epoch: int,
              best_psnr: float, cfg_model, cfg_train):
    torch.save({
        'epoch':      epoch,
        'model':      model.state_dict(),
        'optimizer':  optimizer.state_dict(),
        'scheduler':  scheduler.state_dict(),
        'best_psnr':  best_psnr,
        'cfg_model':  cfg_model.__dict__,
        'cfg_train':  cfg_train.__dict__,
    }, path)


def load_ckpt(path: str, model, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])
    if optimizer  and 'optimizer'  in ckpt: optimizer.load_state_dict(ckpt['optimizer'])
    if scheduler  and 'scheduler'  in ckpt: scheduler.load_state_dict(ckpt['scheduler'])
    return ckpt.get('epoch', 0), ckpt.get('best_psnr', 0.0)


def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    running = {'total': 0.0, 'pixel': 0.0, 'percep': 0.0,
               'edge': 0.0, 'lol': 0.0, 'haze': 0.0}
    t = tqdm(loader, desc=f"Epoch {epoch}", leave=False)

    for batch in t:
        low       = batch['low'].to(device)
        high      = batch['high'].to(device)
        haze_mask = batch['haze_mask'].to(device)

        optimizer.zero_grad(set_to_none=True)

        pred, x_lol = model(low)
        pred        = torch.clamp(pred, 0, 1)

        losses = criterion(pred, high, x_lol=x_lol, haze_mask=haze_mask)
        losses['total'].backward()

        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        for k, v in losses.items():
            running[k] = running.get(k, 0.0) + v.item()

        t.set_postfix({
            'loss': f"{losses['total'].item():.4f}",
            'psnr': f"{psnr(pred.detach(), high):.2f}",
        })

    n = len(loader)
    return {k: v / n for k, v in running.items()}


@torch.no_grad()
def validate(model, loader, device, max_size: int = 512):
    # center-crop images larger than max_size to avoid oom during validation
    model.eval()
    total_psnr = 0.0
    n_images   = 0

    for batch in loader:
        low  = batch['low'].to(device)
        high = batch['high'].to(device)

        _, _, H, W = low.shape
        if H > max_size or W > max_size:
            y0 = (H - min(H, max_size)) // 2
            x0 = (W - min(W, max_size)) // 2
            low  = low[:,  :, y0:y0 + max_size, x0:x0 + max_size]
            high = high[:, :, y0:y0 + max_size, x0:x0 + max_size]

        pred, _ = model(low)
        pred = pred.clamp(0, 1)

        for i in range(pred.shape[0]):
            total_psnr += psnr(pred[i:i+1], high[i:i+1])
            n_images   += 1

    return total_psnr / max(n_images, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=str, default='')
    args = parser.parse_args()

    cfg_model = ModelConfig()
    cfg_train = TrainConfig()
    if args.resume:
        cfg_train.resume = args.resume

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = build_darkhazeir(cfg_model).to(device)
    print(f"DarkHazeIR params: {model.count_params() / 1e6:.2f} M")

    print("Loading training datasets...")
    train_ds = build_dataset(cfg_train, split='train')
    train_loader = DataLoader(
        train_ds,
        batch_size  = cfg_train.batch_size,
        shuffle     = True,
        num_workers = cfg_train.num_workers,
        pin_memory  = True,
        drop_last   = True,
    )

    print("Loading validation datasets...")
    try:
        val_ds = build_dataset(cfg_train, split='val')
        print(f"  Val set: {len(val_ds)} pairs")
    except RuntimeError:
        print("  No val datasets found — using train set for validation.")
        val_ds = train_ds
    val_loader = DataLoader(
        val_ds,
        batch_size  = 1,
        shuffle     = False,
        num_workers = 2,
        pin_memory  = True,
    )

    optimizer = AdamW(model.parameters(),
                      lr=cfg_train.learning_rate,
                      weight_decay=cfg_train.weight_decay)
    scheduler = CosineAnnealingLR(optimizer,
                                  T_max=cfg_train.num_epochs,
                                  eta_min=cfg_train.lr_min)

    criterion = DarkHazeIRLoss(
        lambda_pixel  = cfg_train.lambda_pixel,
        lambda_percep = cfg_train.lambda_percep,
        lambda_edge   = cfg_train.lambda_edge,
        lambda_lol    = cfg_train.lambda_lol,
        lambda_haze   = cfg_train.lambda_haze,
    ).to(device)

    start_epoch = 0
    best_psnr   = 0.0
    os.makedirs(cfg_train.save_dir, exist_ok=True)
    os.makedirs(cfg_train.log_dir,  exist_ok=True)
    if cfg_train.resume and os.path.isfile(cfg_train.resume):
        start_epoch, best_psnr = load_ckpt(
            cfg_train.resume, model, optimizer, scheduler
        )
        print(f"Resumed from epoch {start_epoch}, best PSNR {best_psnr:.2f}")

    # load or create training log
    log_path = os.path.join(cfg_train.log_dir, 'train_log.json')
    history = []
    if os.path.isfile(log_path):
        with open(log_path, 'r') as f:
            try:
                history = json.load(f)
            except json.JSONDecodeError:
                history = []

    for epoch in range(start_epoch + 1, cfg_train.num_epochs + 1):
        t0 = time.time()

        train_losses = train_one_epoch(model, train_loader, optimizer,
                                       criterion, device, epoch)
        torch.cuda.empty_cache()
        val_psnr = validate(model, val_loader, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr      = optimizer.param_groups[0]['lr']
        print(
            f"Epoch {epoch:03d} | "
            f"Loss {train_losses['total']:.4f} | "
            f"Val PSNR {val_psnr:.2f} dB | "
            f"LR {lr:.2e} | "
            f"Time {elapsed:.0f}s"
        )

        record = {
            'epoch':      epoch,
            'loss_total': round(train_losses.get('total', 0), 6),
            'loss_pixel': round(train_losses.get('pixel', 0), 6),
            'loss_edge':  round(train_losses.get('edge',  0), 6),
            'loss_percep':round(train_losses.get('percep',0), 6),
            'loss_lol':   round(train_losses.get('lol',   0), 6),
            'loss_haze':  round(train_losses.get('haze',  0), 6),
            'val_psnr':   round(val_psnr, 4),
            'lr':         lr,
            'time_s':     round(elapsed, 1),
        }
        history.append(record)
        with open(log_path, 'w') as f:
            json.dump(history, f, indent=2)

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            save_ckpt(
                os.path.join(cfg_train.save_dir, 'best.pth'),
                model, optimizer, scheduler, epoch, best_psnr,
                cfg_model, cfg_train,
            )
            print(f"  [BEST] New best PSNR: {best_psnr:.2f} dB")

        if epoch % cfg_train.save_every == 0:
            save_ckpt(
                os.path.join(cfg_train.save_dir, f'epoch_{epoch:03d}.pth'),
                model, optimizer, scheduler, epoch, best_psnr,
                cfg_model, cfg_train,
            )


if __name__ == '__main__':
    main()
