from torch import nn
import torch
from inspect import isfunction
from einops.layers.torch import Rearrange
import numpy as np
import matplotlib.pyplot as plt
import math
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


# def save_betas(betas: np.ndarray, out_dir: str, scheduler_name: str):
#     """
#     Save beta array as .npy and .csv for later plotting/comparison.
#     betas: 1D numpy array length T
#     out_dir: folder to store betas
#     scheduler_name: e.g. "linear", "cosine", "sigmoid"
#     """
#     os.makedirs(out_dir, exist_ok=True)
#     npy_path = os.path.join(out_dir, f"betas_{scheduler_name}.npy")
#     csv_path = os.path.join(out_dir, f"betas_{scheduler_name}.csv")

#     np.save(npy_path, betas)
#     # save CSV with timestep and beta
#     with open(csv_path, 'w', newline='') as f:
#         writer = csv.writer(f)
#         writer.writerow(['timestep', 'beta'])
#         for i, b in enumerate(betas):
#             writer.writerow([i, float(b)])
#     print(f"Saved betas: {npy_path} and {csv_path}")

def plot_beta_schedulers(betas: dict, out_dir :str = None,out_path: str = "beta_schedules.png"):
    """
    Plot beta schedules provided in a dict.
    Example:
        betas = {
            "linear": betas_linear,
            "cosine": betas_cosine,
            "sigmoid": betas_sigmoid
        }
    """
    if betas is None or len(betas) == 0:
        raise ValueError("You must pass a non-empty dict of beta schedules.")

    num_plots = len(betas)
    rows = math.ceil(num_plots / 2)

    plt.figure(figsize=(12, 4 * rows))

    for i, (name, beta_values) in enumerate(betas.items(), start=1):
        t = np.arange(len(beta_values))

        plt.subplot(rows, 2, i)
        plt.plot(t, beta_values)
        plt.title(f"{name} beta schedule")
        plt.xlabel("timestep t")
        plt.ylabel("beta_t")

    plt.tight_layout()
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        out_path = Path(out_dir) / out_path
    plt.savefig(out_path, dpi=160)
    plt.close()

    print(f"Saved beta schedule comparison to: {out_path}")
