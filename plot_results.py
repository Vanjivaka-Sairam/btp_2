import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')   # non-interactive backend for colab/headless
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# dark theme style for publication figures
STYLE = {
    'figure.facecolor':  '#0f1117',
    'axes.facecolor':    '#1a1d27',
    'axes.edgecolor':    '#3a3d4d',
    'axes.labelcolor':   '#e0e0e0',
    'axes.titlecolor':   '#ffffff',
    'axes.grid':         True,
    'grid.color':        '#2a2d3a',
    'grid.linestyle':    '--',
    'grid.linewidth':    0.6,
    'xtick.color':       '#a0a0b0',
    'ytick.color':       '#a0a0b0',
    'text.color':        '#e0e0e0',
    'legend.facecolor':  '#1a1d27',
    'legend.edgecolor':  '#3a3d4d',
    'font.family':       'DejaVu Sans',
    'font.size':         11,
    'axes.titlesize':    13,
    'axes.labelsize':    11,
    'lines.linewidth':   2.2,
    'figure.dpi':        150,
}

COLORS = {
    'total':  '#4fc3f7',
    'pixel':  '#81c784',
    'edge':   '#ffb74d',
    'percep': '#ce93d8',
    'lol':    '#f48fb1',
    'haze':   '#80cbc4',
    'psnr':   '#aed581',
    'lr':     '#ff8a65',
    'best':   '#ffd54f',
}


def load_log(path: str) -> list:
    with open(path, 'r') as f:
        data = json.load(f)
    if not data:
        sys.exit(f"Log file is empty: {path}")
    return data


def extract(data: list, key: str) -> np.ndarray:
    return np.array([r.get(key, 0.0) for r in data], dtype=np.float32)


# simple moving average smoothing
def smooth(y: np.ndarray, w: int = 5) -> np.ndarray:
    if len(y) < w:
        return y
    kernel = np.ones(w) / w
    padded = np.pad(y, (w // 2, w // 2), mode='edge')
    return np.convolve(padded, kernel, mode='valid')[:len(y)]


def apply_style():
    plt.rcParams.update(STYLE)


def save_fig(fig, path: str):
    fig.savefig(path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_loss_curve(data: list, out_dir: str):
    epochs     = extract(data, 'epoch')
    loss_total = extract(data, 'loss_total')
    loss_sm    = smooth(loss_total, w=max(1, len(data) // 20))

    apply_style()
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(epochs, loss_total, color=COLORS['total'], alpha=0.25, linewidth=1, label='_nolegend_')
    ax.plot(epochs, loss_sm,    color=COLORS['total'], linewidth=2.5, label='training loss (smoothed)')

    min_idx = int(np.argmin(loss_total))
    ax.scatter(epochs[min_idx], loss_total[min_idx],
               color=COLORS['best'], s=80, zorder=5,
               label=f'min loss = {loss_total[min_idx]:.4f} (epoch {int(epochs[min_idx])})')

    ax.set_xlabel('epoch')
    ax.set_ylabel('total loss')
    ax.set_title('DarkHazeIR — training loss curve')
    ax.legend()
    ax.set_xlim(1, epochs[-1])

    if loss_total.max() / (loss_total.min() + 1e-8) > 100:
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(ticker.ScalarFormatter())

    fig.tight_layout()
    save_fig(fig, os.path.join(out_dir, 'loss_curve.png'))


def plot_loss_components(data: list, out_dir: str):
    epochs = extract(data, 'epoch')
    components = {
        'pixel (l1)':       ('loss_pixel',  COLORS['pixel']),
        'edge (sobel)':     ('loss_edge',   COLORS['edge']),
        'perceptual (lpips)':('loss_percep', COLORS['percep']),
        'encoder (lol)':    ('loss_lol',    COLORS['lol']),
        'haze penalty':     ('loss_haze',   COLORS['haze']),
    }

    apply_style()
    fig, ax = plt.subplots(figsize=(10, 5))

    for label, (key, color) in components.items():
        vals = extract(data, key)
        if vals.max() < 1e-6:
            continue
        vals_sm = smooth(vals, w=max(1, len(data) // 20))
        ax.plot(epochs, vals,    color=color, alpha=0.2, linewidth=1)
        ax.plot(epochs, vals_sm, color=color, linewidth=2.2, label=label)

    ax.set_xlabel('epoch')
    ax.set_ylabel('loss value')
    ax.set_title('DarkHazeIR — loss components')
    ax.legend(loc='upper right')
    ax.set_xlim(1, epochs[-1])
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(ticker.ScalarFormatter())

    fig.tight_layout()
    save_fig(fig, os.path.join(out_dir, 'loss_components.png'))


def plot_psnr_curve(data: list, out_dir: str):
    epochs   = extract(data, 'epoch')
    val_psnr = extract(data, 'val_psnr')
    psnr_sm  = smooth(val_psnr, w=max(1, len(data) // 15))

    best_idx   = int(np.argmax(val_psnr))
    best_epoch = int(epochs[best_idx])
    best_val   = float(val_psnr[best_idx])

    apply_style()
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.fill_between(epochs, val_psnr, alpha=0.08, color=COLORS['psnr'])
    ax.plot(epochs, val_psnr, color=COLORS['psnr'], alpha=0.3, linewidth=1)
    ax.plot(epochs, psnr_sm,  color=COLORS['psnr'], linewidth=2.5, label='val psnr (smoothed)')

    ax.axvline(best_epoch, color=COLORS['best'], linestyle='--',
               linewidth=1.5, alpha=0.7, label=f'best checkpoint (epoch {best_epoch})')
    ax.scatter(best_epoch, best_val,
               color=COLORS['best'], s=100, zorder=5,
               label=f'best psnr = {best_val:.2f} db')

    for ref, label in [(20, '20 db baseline'), (23, '23 db darkir ref'), (25, '25 db target')]:
        if val_psnr.max() > ref - 2:
            ax.axhline(ref, color='#555577', linestyle=':', linewidth=1.2, alpha=0.7, label=label)

    ax.set_xlabel('epoch')
    ax.set_ylabel('psnr (db)')
    ax.set_title('DarkHazeIR — validation psnr')
    ax.legend(loc='lower right')
    ax.set_xlim(1, epochs[-1])
    ax.set_ylim(max(0, val_psnr.min() - 1), val_psnr.max() + 1)

    fig.tight_layout()
    save_fig(fig, os.path.join(out_dir, 'psnr_curve.png'))


def plot_lr_schedule(data: list, out_dir: str):
    epochs = extract(data, 'epoch')
    lrs    = extract(data, 'lr')

    apply_style()
    fig, ax = plt.subplots(figsize=(9, 4))

    ax.fill_between(epochs, lrs, alpha=0.15, color=COLORS['lr'])
    ax.plot(epochs, lrs, color=COLORS['lr'], linewidth=2.2, label='learning rate')

    ax.set_xlabel('epoch')
    ax.set_ylabel('learning rate')
    ax.set_title('DarkHazeIR — learning rate schedule (cosine annealing)')
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
    ax.legend()
    ax.set_xlim(1, epochs[-1])

    fig.tight_layout()
    save_fig(fig, os.path.join(out_dir, 'lr_schedule.png'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log', type=str, default='logs/train_log.json')
    parser.add_argument('--out', type=str, default='figures')
    args = parser.parse_args()

    if not os.path.isfile(args.log):
        sys.exit(f"Log file not found: {args.log}\nRun train.py first to generate it.")

    os.makedirs(args.out, exist_ok=True)
    data = load_log(args.log)

    print(f"Loaded {len(data)} epochs from {args.log}")
    print(f"Plotting to {args.out}/")

    plot_loss_curve(data, args.out)
    plot_loss_components(data, args.out)
    plot_psnr_curve(data, args.out)
    plot_lr_schedule(data, args.out)

    print("\nDone! files generated:")
    for name in ['loss_curve.png', 'loss_components.png', 'psnr_curve.png', 'lr_schedule.png']:
        path = os.path.join(args.out, name)
        if os.path.isfile(path):
            print(f"  {path}  ({os.path.getsize(path) // 1024} kb)")


if __name__ == '__main__':
    main()
