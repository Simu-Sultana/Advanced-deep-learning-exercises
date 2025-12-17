import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torchvision.transforms import Compose, ToTensor, Lambda, ToPILImage, CenterCrop, Resize
from torchvision import datasets, transforms
from tqdm import tqdm
import numpy as np
from pathlib import Path
import os
from torchvision import transforms as T

from ex02_model import Unet
from ex02_diffusion import Diffusion, linear_beta_schedule, cosine_beta_schedule, sigmoid_beta_schedule
from torchvision.utils import save_image

import argparse
import time
import math

import imageio
from torchvision.utils import make_grid

def save_sequence_as_gif(frames_list, out_path, nrow=8, duration=0.08):
    """
    frames_list: list of tensors (B,C,H,W) on CPU; we will grid each timestep into one image.
    out_path: output .gif path.
    nrow: how many images per row in the grid.
    duration: seconds per frame
    """
    pil_frames = []
    for t_idx, frame in enumerate(frames_list):
        # frame: (B,C,H,W) tensor in [-1,1] or [0,1] depending on your pipeline
        # convert to [0,1] if needed
        f = frame.clone()
        # if values in [-1,1]
        if f.min() < -0.5:
            f = (f + 1.0) / 2.0
        f = f.clamp(0.0, 1.0)
        grid = make_grid(f, nrow=nrow, normalize=False)  # (C,H,W)
        nd = (grid.permute(1,2,0).numpy() * 255).astype('uint8')
        pil_frames.append(nd)
    imageio.mimsave(out_path, pil_frames, duration=duration)
    return out_path


def parse_args():
    parser = argparse.ArgumentParser(description='Train a neural network to diffuse images')
    parser.add_argument('--batch_size', type=int, default=64, help='input batch size for training (default: 64)')
    parser.add_argument('--timesteps', type=int, default=100, help='number of timesteps for diffusion model (default: 100)')
    parser.add_argument('--epochs', type=int, default=5, help='number of epochs to train (default: 5)')
    parser.add_argument('--lr', type=float, default=0.003, help='learning rate (default: 0.003)')
    # parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', action='store_true', default=False, help='disables CUDA training')
    # parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')
    parser.add_argument('--log_interval', type=int, default=100, help='how many batches to wait before logging training status')
    parser.add_argument('--save_model', action='store_true', default=False, help='For Saving the current Model')
    parser.add_argument('--run_name', type=str, default="DDPM")
    parser.add_argument('--dry_run', action='store_true', default=False, help='quickly check a single pass')
    parser.add_argument('--guidance_factor', type=float, default=0.0,
                        help='classifier-free guidance scale for sampling (0 = no guidance)')
    parser.add_argument('--num_classes', type=int, default=10,
                        help='number of classes for conditional training (set 0 or omit for unconditional)')
    return parser.parse_args()


# def sample_and_save_images(n_images, diffusor, model, device, store_path):
# def sample_and_save_images(n_images, diffusor, model, device, store_path, image_size=32, channels=3):
#     # TODO: Implement - adapt code and method signature as needed
#     model.eval()
#     model.to(device)
#
#     # If provided path is a directory, create a filename inside it
#     if os.path.isdir(store_path):
#         out_dir = store_path
#         fname = f"samples_{int(time.time())}.png"
#         out_path = os.path.join(out_dir, fname)
#     else:
#         out_path = store_path
#         out_dir = os.path.dirname(out_path)
#         if out_dir != "" and not os.path.exists(out_dir):
#             os.makedirs(out_dir, exist_ok=True)
#
#     # If the path has no extension, append .png
#     root, ext = os.path.splitext(out_path)
#     if ext == "":
#         out_path = root + ".png"
#
#     # generate samples (returns CPU tensor (B,C,H,W))
#     with torch.no_grad():
#         samples = diffusor.sample(model, image_size=image_size, batch_size=n_images, channels=channels)  # CPU tensor
#
#     # samples are expected in range [-1,1]; rescale to [0,1]
#     samples = (samples + 1.0) / 2.0
#     samples = samples.clamp(0.0, 1.0)
#
#     # arrange nrow automatically (square-ish)
#     nrow = int(math.sqrt(n_images))
#     if nrow * nrow < n_images:
#         nrow += 1
#
#     save_image(samples, out_path, nrow=nrow)
#     return out_path
def sample_and_save_images(n_images, diffusor, model, device, store_path, image_size=32, channels=3, guidance=0.0, class_id=None):
    model.eval()
    model.to(device)

    # build output path (unchanged logic)
    if os.path.isdir(store_path):
        out_dir = store_path
        fname = f"samples_{int(time.time())}.png"
        out_path = os.path.join(out_dir, fname)
    else:
        out_path = store_path
        out_dir = os.path.dirname(out_path)
        if out_dir != "" and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
    root, ext = os.path.splitext(out_path)
    if ext == "":
        out_path = root + ".png"

    # Prepare class tensor if requested
    if class_id is not None:
        if isinstance(class_id, int):
            y = torch.full((n_images,), class_id, dtype=torch.long, device=device)
        elif isinstance(class_id, (list, tuple)):
            y = torch.tensor(class_id, dtype=torch.long, device=device)
            if y.shape[0] != n_images:
                y = y.repeat(n_images)[:n_images].to(device)
        elif torch.is_tensor(class_id):
            y = class_id.to(device)
        else:
            y = None
    else:
        y = None

    # sample (note: diffusor.sample returns CPU tensor)
    with torch.no_grad():
        samples = diffusor.sample(model, image_size=image_size, batch_size=n_images, channels=channels, y=y, guidance_scale=guidance)

    samples = (samples + 1.0) / 2.0
    samples = samples.clamp(0.0, 1.0)

    nrow = int(math.sqrt(n_images))
    if nrow * nrow < n_images:
        nrow += 1

    save_image(samples, out_path, nrow=nrow)
    return out_path



def test(model, testloader, diffusor, device, args):
    # TODO: Implement - adapt code and method signature as needed
    model.eval()
    model.to(device)
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for images, _ in testloader:
            images = images.to(device)
            # sample random timesteps per sample
            t = torch.randint(low=0, high=diffusor.timesteps, size=(len(images),), device=device).long()
            loss = diffusor.p_losses(model, images, t, loss_type="l2")
            total_loss += loss.item()
            n_batches += 1

    avg_loss = total_loss / max(1, n_batches)
    print(f"Test set: Average loss: {avg_loss:.6f} over {n_batches} batches")

    # generate and save a small grid of samples
    # create a directory under ./results/<run_name>/
    results_dir = os.path.join("results", args.run_name)
    os.makedirs(results_dir, exist_ok=True)
    # generate 16 images (or less if you want)
    n_samples = 16
    out_path = os.path.join(results_dir, f"samples_{int(time.time())}.png")
    sample_and_save_images(n_samples, diffusor, model, device, out_path, image_size=diffusor.img_size, channels=3)

    return avg_loss


def train(model, trainloader, optimizer, diffusor, epoch, device, args):
    batch_size = args.batch_size # number of images per batch
    timesteps = args.timesteps # number of diffusion steps

    pbar = tqdm(trainloader) # progress bar for visualizing training
    for step, (images, labels) in enumerate(pbar): # iterate over batches, each batch has images and labels, step is the batch index

        images = images.to(device)
        optimizer.zero_grad()

        # Algorithm 1 line 3: sample t uniformly for every example in the batch, In PyTorch, timestep indices must be integers, and specifically int64 (LongTensor).
        t = torch.randint(low=0, high= timesteps, size=(len(images),), device=device).long() # For each image in the batch, you sample a random timestep, resulting in a tensor of shape (batch_size,), high is exclusive
        loss = diffusor.p_losses(model, images, t, y=labels, loss_type="l2") # compute the loss between the predicted noise and the true noise

        loss.backward()
        optimizer.step()

        if step % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, step * len(images), len(trainloader.dataset),
                100. * step / len(trainloader), loss.item()))
        if args.dry_run: # If dry_run=True, break after first batch
            break


# def test(args):
#     # TODO (2.2): implement testing functionality, including generation of stored images.
#     pass


def run(args):
    timesteps = args.timesteps
    image_size = 32  # TODO (2.5): Adapt to new dataset
    channels = 3
    epochs = args.epochs
    batch_size = args.batch_size
    device = "cuda" if not args.no_cuda and torch.cuda.is_available() else "cpu"

    # model = Unet(dim=image_size, channels=channels, dim_mults=(1, 2, 4,)).to(device)
    # instantiate model: conditional if num_classes > 0, otherwise unconditional
    if args.num_classes is not None and args.num_classes > 0:
        model = Unet(
            dim=image_size,
            channels=channels,
            dim_mults=(1, 2, 4,),
            num_classes=args.num_classes,
            class_free_guidance=True,
            p_uncond=0.1,   # typical null-token dropout during training
        ).to(device)
    else:
        model = Unet(dim=image_size, channels=channels, dim_mults=(1, 2, 4,)).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr)

    # my_scheduler = lambda x: linear_beta_schedule(0.0001, 0.02, x)
    my_scheduler = lambda x: cosine_beta_schedule(x)
    diffusor = Diffusion(timesteps, my_scheduler, image_size, device)

    # define image transformations (e.g. using torchvision)
    transform = Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),    # turn into torch Tensor of shape CHW, divide by 255
        transforms.Lambda(lambda t: (t * 2) - 1)   # scale data to [-1, 1] to aid diffusion process
    ])
    reverse_transform = Compose([
        Lambda(lambda t: (t.clamp(-1, 1) + 1) / 2),
        Lambda(lambda t: t.permute(1, 2, 0)),  # CHW to HWC
        Lambda(lambda t: t * 255.),
        Lambda(lambda t: t.numpy().astype(np.uint8)),
        ToPILImage(),
    ])

    dataset = datasets.CIFAR10('/proj/aimi-adl/CIFAR10/', download=True, train=True, transform=transform)
    trainset, valset = torch.utils.data.random_split(dataset, [int(len(dataset) * 0.9), len(dataset) - int(len(dataset) * 0.9)])
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(valset, batch_size=batch_size, shuffle=False)

    # Download and load the test data
    testset = datasets.CIFAR10('/proj/aimi-adl/CIFAR10/', download=True, train=False, transform=transform)
    testloader = DataLoader(testset, batch_size=int(batch_size/2), shuffle=True)

    for epoch in range(epochs):
        train(model, trainloader, optimizer, diffusor, epoch, device, args)
        test(model, valloader, diffusor, device, args)

    test(model, testloader, diffusor, device, args)

    save_path = "/proj/ciptmp/un81inij/ADL/Advanced-deep-learning-exercises-2025/Exercise_2/ex02_code_skeleton/ex02_code_skeleton/images/"  # TODO: Adapt to your needs
    n_images = 8
    # sample_and_save_images(n_images, diffusor, model, device, save_path)
    sample_and_save_images(n_images, diffusor, model, device, save_path, image_size=diffusor.img_size, channels=3,
                           guidance=args.guidance_factor, class_id=3)
    torch.save(model.state_dict(), os.path.join("/proj/ciptmp/un81inij/ADL/Advanced-deep-learning-exercises-2025/Exercise_2/ex02_code_skeleton/ex02_code_skeleton/models", args.run_name, f"ckpt.pt"))


if __name__ == '__main__':
    args = parse_args()
    # TODO (2.2): Add visualization capabilities

    # Optional: visualization folder
    vis_dir = os.path.join("results", args.run_name)
    os.makedirs(vis_dir, exist_ok=True)

    run(args)

    # After run: produce a small visualization sample
    # Load the same settings as run() used
    device = "cuda" if not args.no_cuda and torch.cuda.is_available() else "cpu"
    channels = 3
    image_size = 32  # match run()

    # model must be recreated + loaded if you want post-hoc visualization
    # model = Unet(dim=image_size, channels=channels, dim_mults=(1, 2, 4,)).to(device)
    # enable classifier-free guidance by creating class embeddings and dropout p_uncond
    if args.num_classes and args.num_classes > 0:
        model = Unet(
            dim=image_size,
            channels=channels,
            dim_mults=(1, 2, 4,),
            num_classes=args.num_classes,
            class_free_guidance=True,
            p_uncond=0.2,  # 10% unconditional null token during training (typical)
        ).to(device)
    else:
        model = Unet(dim=image_size, channels=channels, dim_mults=(1, 2, 4,)).to(device)

    ckpt_path = os.path.join("/proj/ciptmp/un81inij/ADL/Advanced-deep-learning-exercises-2025/Exercise_2/ex02_code_skeleton/ex02_code_skeleton/models", args.run_name, "ckpt.pt")
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print("Loaded checkpoint", ckpt_path)

    # my_scheduler = lambda x: linear_beta_schedule(0.0001, 0.02, x)
    my_scheduler = lambda x: cosine_beta_schedule(x)
    diffusor = Diffusion(args.timesteps, my_scheduler, image_size, device)

    #####
    # -------------------------
    # VISUALIZE FORWARD + REVERSE (GIF + PNG frames)
    # -------------------------
    # small helper transforms (same as your reverse_transform inside run)
    from torchvision import transforms as T

    reverse_transform_single = Compose([
        Lambda(lambda t: (t.clamp(-1, 1) + 1) / 2),  # [-1,1] -> [0,1]
        Lambda(lambda t: t.permute(1, 2, 0)),  # CHW -> HWC
        Lambda(lambda t: (t * 255.).numpy().astype(np.uint8)),
        ToPILImage(),
    ])


    def tensor_batch_to_grid_pil(batch_tensor, nrow=None):
        """
        batch_tensor: (B,C,H,W) CPU tensor in [-1,1] or [0,1].
        returns: PIL Image of the grid.
        """
        # ensure [0,1]
        b = batch_tensor.clone()
        if b.min() < -0.5:
            b = (b + 1.0) / 2.0
        b = b.clamp(0.0, 1.0)
        if nrow is None:
            nrow = int(math.sqrt(b.shape[0]))
            if nrow * nrow < b.shape[0]:
                nrow += 1
        grid = make_grid(b, nrow=nrow, normalize=False)  # (C,H,W)
        # convert grid (C,H,W) to PIL via ToPILImage
        pil = T.ToPILImage()(grid)
        return pil


    # ----- 1) Reverse / generation GIF -----
    # parameters
    n_images = 16
    gen_class = 3  # or None for unconditional
    guidance = args.guidance_factor  # e.g. 3.0 for CFG

    y_tensor = None
    if model.num_classes is not None and model.num_classes > 0 and gen_class is not None:
        y_tensor = torch.full((n_images,), gen_class, dtype=torch.long, device=device)

    print("Sampling full reverse trajectory (this can be slow)...")
    # return_all=True to get each step
    frames = diffusor.sample(model, image_size=image_size, batch_size=n_images, channels=channels, y=y_tensor,
                             guidance_scale=guidance, return_all=True)
    # frames: list of T CPU tensors (B,C,H,W)

    # choose a manageable subset (e.g. 40 frames evenly spaced)
    T_total = len(frames)
    max_frames = 40
    step = max(1, T_total // max_frames)
    selected = frames[::step]

    # convert to PIL frames (grid per timestep)
    pil_frames = [tensor_batch_to_grid_pil(f, nrow=int(math.sqrt(n_images))) for f in selected]

    gif_out = os.path.join(vis_dir, f"generation_class{gen_class}_g{guidance}.gif")
    imageio.mimsave(gif_out, [np.array(p) for p in pil_frames], duration=0.08)
    print("Saved generation GIF:", gif_out)

    # optional: also save a few PNG frames
    for idx, f in enumerate(selected):
        if idx % max(1, len(selected) // 8) == 0:
            p = os.path.join(vis_dir, f"gen_step_{idx * step:04d}.png")
            tensor_batch_to_grid_pil(f, nrow=int(math.sqrt(n_images))).save(p)

    # ----- 2) Forward / corruption GIF -----
    # take a single real CIFAR image (or a batch) and corrupt with q_sample at multiple t values
    from torchvision import datasets

    try:
        sample_img, _ = datasets.CIFAR10(root=".", train=False, download=True, transform=T.ToTensor())[0]
    except Exception:
        sample_img = torch.rand(3, image_size, image_size)

    # expand to a batch of n_images (so grids look nice)
    x0_batch = sample_img.unsqueeze(0).repeat(n_images, 1, 1, 1).to(device)

    # use a fixed noise seed for reproducibility
    torch.manual_seed(0)
    noise = torch.randn_like(x0_batch)

    # choose timesteps to visualize (e.g. 40 increasing t)
    num_viz = 40
    t_idxs = np.linspace(0, diffusor.timesteps - 1, num_viz, dtype=int)
    forward_pils = []
    for t_i in t_idxs:
        t_tensor = torch.full((n_images,), t_i, dtype=torch.long, device=device)
        xt = diffusor.q_sample(x0_batch.to(device), t_tensor, noise=noise.to(device))
        # xt is on device, move to CPU and convert
        forward_pils.append(tensor_batch_to_grid_pil(xt.detach().cpu(), nrow=int(math.sqrt(n_images))))

    forward_gif = os.path.join(vis_dir, f"forward_corruption_frac{int(t_idxs[-1] / diffusor.timesteps * 100)}.gif")
    imageio.mimsave(forward_gif, [np.array(p) for p in forward_pils], duration=0.08)
    print("Saved forward corruption GIF:", forward_gif)
    #####

    # Generate and save 16 samples for visualization
    out_path = os.path.join(vis_dir, "final_visualization.png")
    sample_and_save_images(
        n_images=16,
        diffusor=diffusor,
        model=model,
        device=device,
        store_path=out_path
    )
    print(f"Visualization saved to: {out_path}")
