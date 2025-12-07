from torch import nn
from inspect import isfunction
from einops.layers.torch import Rearrange
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
import glob
from pathlib import Path


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x


def Upsample(dim, dim_out=None):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(dim, default(dim_out, dim), 3, padding=1),
    )


def Downsample(dim, dim_out=None):
    # No More Strided Convolutions or Pooling
    return nn.Sequential(
        Rearrange("b c (h p1) (w p2) -> b (c p1 p2) h w", p1=2, p2=2),
        nn.Conv2d(dim * 4, default(dim_out, dim), 1),
    )


def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)


def save_betas(betas: np.ndarray, out_dir: str, scheduler_name: str):
    """
    Save beta array as .npy and .csv for later plotting/comparison.
    betas: 1D numpy array length T
    out_dir: folder to store betas
    scheduler_name: e.g. "linear", "cosine", "sigmoid"
    """
    os.makedirs(out_dir, exist_ok=True)
    npy_path = os.path.join(out_dir, f"betas_{scheduler_name}.npy")
    csv_path = os.path.join(out_dir, f"betas_{scheduler_name}.csv")

    np.save(npy_path, betas)
    # save CSV with timestep and beta
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['timestep', 'beta'])
        for i, b in enumerate(betas):
            writer.writerow([i, float(b)])
    print(f"Saved betas: {npy_path} and {csv_path}")

def plot_saved_beta_files(out_dir: str, out_path: str = None, prefix='betas_'):
    """
    Load all saved betas_{name}.npy under out_dir and plot them together.
    Saves plot to out_path (defaults to out_dir/betas_comparison.png).
    """
    pattern = os.path.join(out_dir, f"{prefix}*.npy")
    files = sorted(glob.glob(pattern))
    if len(files) == 0:
        print("No beta files found to plot in", out_dir)
        return

    plt.figure(figsize=(8, 5))
    for fn in files:
        name = Path(fn).stem.replace(prefix, '')  # e.g. "linear"
        betas = np.load(fn)
        plt.plot(np.arange(len(betas)), betas, label=name)

    plt.xlabel("Timestep")
    plt.ylabel("beta(t)")
    plt.title("Saved Beta Schedulers Comparison")
    plt.legend()
    plt.grid(True)
    if out_path is None:
        out_path = os.path.join(out_dir, "betas_comparison.png")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print("Saved combined beta plot to", out_path)