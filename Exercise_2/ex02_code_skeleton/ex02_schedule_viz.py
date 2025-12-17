#!/usr/bin/env python3
"""
ex02_schedule_viz.py

Plot and save comparisons of linear / cosine / sigmoid beta schedules and
their cumulative alphas. Also visualize how a single CIFAR image is corrupted
(midway) under each schedule.

Usage:
    python ex02_schedule_viz.py --timesteps 1000 --outdir results --show
"""
import os
import argparse
import math
import torch
import matplotlib.pyplot as plt

# import your schedules (file must be importable from PYTHONPATH)
from ex02_diffusion import linear_beta_schedule, cosine_beta_schedule, sigmoid_beta_schedule
import torchvision
from torchvision import transforms

def alphas_cumprod_from_betas(betas: torch.Tensor) -> torch.Tensor:
    alphas = 1.0 - betas
    return torch.cumprod(alphas, dim=0)

def plot_betas(betas_dict, out_path, zoom_steps=200):
    """
    Plot beta schedules with both linear and log y-scales.
    Also save a zoomed view of the first `zoom_steps` timesteps for clarity.
    """
    # full-range linear plot (for completeness)
    plt.figure(figsize=(10, 4))
    for name, betas in betas_dict.items():
        plt.plot(betas.cpu().numpy(), label=f"{name}")
    plt.title("Beta schedules (linear)")
    plt.xlabel("timestep")
    plt.ylabel("beta")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path.replace(".png", "_linear.png"))
    plt.close()

    # full-range log plot (reveals tiny values)
    plt.figure(figsize=(10, 4))
    for name, betas in betas_dict.items():
        # clamp tiny zeros to a min positive value for log plotting
        arr = betas.cpu().clamp(min=1e-12).numpy()
        plt.plot(arr, label=f"{name}")
    plt.yscale("log")
    plt.title("Beta schedules (log scale)")
    plt.xlabel("timestep")
    plt.ylabel("beta (log scale)")
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.tight_layout()
    plt.savefig(out_path.replace(".png", "_log.png"))
    plt.close()

    # zoomed-in linear view for the first zoom_steps timesteps
    plt.figure(figsize=(8, 4))
    for name, betas in betas_dict.items():
        plt.plot(betas[:zoom_steps].cpu().numpy(), label=f"{name}")
    plt.title(f"Beta schedules (first {zoom_steps} steps)")
    plt.xlabel("timestep")
    plt.ylabel("beta")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path.replace(".png", f"_zoom{zoom_steps}.png"))
    plt.close()




def plot_alphas_cumprod(ac_dict, out_path, logscale=True):
    plt.figure(figsize=(10, 4))
    for name, ac in ac_dict.items():
        plt.plot(ac.cpu().numpy(), label=f"{name}")
    plt.title("ᾱ(t) — Remaining signal (cumulative product of alphas)")
    plt.xlabel("timestep")
    plt.ylabel("ᾱ(t)")
    if logscale:
        plt.yscale("log")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def visualize_corruption(example_tensor, schedules, timesteps, t_vis, out_path):
    """
    example_tensor: (C,H,W) in [0,1]
    schedules: dict(name -> betas tensor)
    t_vis: timestep index to visualize (int)
    """
    n = len(schedules)
    plt.figure(figsize=(4 * n, 4))
    for i, (name, betas) in enumerate(schedules.items()):
        ac = alphas_cumprod_from_betas(betas)
        sqrt_ac = torch.sqrt(ac)
        sqrt_1_ac = torch.sqrt(1.0 - ac)
        # ensure t_vis in range
        t_idx = max(0, min(t_vis, timesteps - 1))
        # sample a fixed noise for reproducibility
        torch.manual_seed(0)
        eps = torch.randn_like(example_tensor.unsqueeze(0))
        xt = sqrt_ac[t_idx] * example_tensor.unsqueeze(0) + sqrt_1_ac[t_idx] * eps
        img = xt[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        plt.subplot(1, n, i + 1)
        plt.imshow(img)
        plt.title(f"{name}\nt={t_idx}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def get_one_cifar_sample():
    transform = transforms.Compose([transforms.ToTensor()])
    ds = torchvision.datasets.CIFAR10(root=".", train=False, download=True, transform=transform)
    img, _ = ds[0]  # (C,H,W) in [0,1]
    return img

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--outdir", type=str, default="results")
    parser.add_argument("--show", action="store_true", help="Show plots with plt.show() after saving")
    parser.add_argument("--t_vis_frac", type=float, default=0.1, help="fraction of timesteps to visualize corruption at (0..1)")

    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    T = args.timesteps

    linear = linear_beta_schedule(0.0001, 0.02, T)
    cosine = cosine_beta_schedule(T)
    sigmoid = sigmoid_beta_schedule(0.0001, 0.02, T)

    betas = {"linear": linear, "cosine": cosine, "sigmoid": sigmoid}
    plot_betas(betas, os.path.join(args.outdir, "betas.png"))

    ac = {k: alphas_cumprod_from_betas(v) for k, v in betas.items()}
    plot_alphas_cumprod(ac, os.path.join(args.outdir, "alphas_cumprod.png"), logscale=True)

    # corruption visualization
    try:
        sample = get_one_cifar_sample()  # (C,H,W) in [0,1]
    except Exception as e:
        # fallback: create a random color image if CIFAR not available
        print("Could not download/load CIFAR sample; using random image instead:", e)
        sample = torch.rand(3, 32, 32)

    # t_vis = int(max(0, min(T - 1, math.floor(args.t_vis_frac * T))))
    # visualize_corruption(sample, betas, T, t_vis, os.path.join(args.outdir, f"corruption_t{t_vis}.png"))
    # visualize corruption at several meaningful fractions so differences are obvious
    fractions = [0.05, 0.1, 0.25, args.t_vis_frac]  # early, early-mid, quarter, and user-chosen
    saved = []
    for frac in fractions:
        t_vis = int(max(0, min(T - 1, math.floor(frac * T))))
        out_file = os.path.join(args.outdir, f"corruption_t{t_vis}_frac{frac:.2f}.png")
        visualize_corruption(sample, betas, T, t_vis, out_file)
        saved.append(out_file)

    print("Saved corruption images:", ", ".join(saved))

    print("Saved: betas.png, alphas_cumprod.png, corruption_t{}.png in {}".format(t_vis, args.outdir))

    if args.show:
        # open saved images
        import PIL.Image as PImage
        for fname in ["betas_log.png", "alphas_cumprod.png", f"corruption_t{t_vis}.png"]:
            p = os.path.join(args.outdir, fname)
            img = PImage.open(p)
            img.show()

if __name__ == "__main__":
    main()