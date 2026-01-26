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
from ex02_helpers import plot_beta_schedulers
from torchvision.utils import save_image

import argparse
import matplotlib.pyplot as plt
import matplotlib.animation as animation


def parse_args():
    parser = argparse.ArgumentParser(description='Train a neural network to diffuse images')
    parser.add_argument('--batch_size', type=int, default=64, help='input batch size for training (default: 64)')
    parser.add_argument('--timesteps', type=int, default=100, help='number of timesteps for diffusion model (default: 100)')
    parser.add_argument('--epochs', type=int, default=5, help='number of epochs to train (default: 5)')
    parser.add_argument('--lr', type=float, default=0.003, help='learning rate (default: 0.003)')
    parser.add_argument('--scheduler', type=str, default='linear', choices=['linear', 'cosine', 'sigmoid'], help='beta scheduler type (default: linear)')
    # parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', action='store_true', default=False, help='disables CUDA training')
    # parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')
    parser.add_argument('--log_interval', type=int, default=100, help='how many batches to wait before logging training status')
    parser.add_argument('--save_model', action='store_true', default=False, help='For Saving the current Model')
    parser.add_argument('--run_name', type=str, default="DDPM")
    parser.add_argument('--dry_run', action='store_true', default=False, help='quickly check a single pass')
    parser.add_argument('--visualise_betas', action='store_true', default=False, help='set to true to visualise all beta schedulers')
    parser.add_argument('--out_dir', type=str, default='./betas', help='output directory to save betas and plots')
    parser.add_argument('--visualize_forward_and_reverse', action='store_true', default=False, help='visualize the forward and reverse diffusion process')
    parser.add_argument('--test', action='store_true', default=False, help='run in test mode')
    parser.add_argument('--guidance_factor', type=float, default=2, help='guidance factor value')

    return parser.parse_args()


def sample_and_save_images(n_images, image_size, diffusor, model, device, store_path, reverse_transform):
    # TODO: Implement - adapt code and method signature as needed
    """
    Generate samples from the diffusion model and save the final (x0) image per samples in a single batch.

    n_images: number of images to generate
    image_size: size of the images (assumed square)
    diffusor: Diffusion object handling the diffusion process
    model: trained diffusion model
    device: computation device (CPU or GPU)
    store_path: directory to save the generated images
    reverse_transform: function to convert tensors back to PIL images
    """

    batch_size = 10 # number of images per batch, same as n_images for simplicity, using 10 here
    num_samples = n_images // batch_size # number of samples per batch
    images = []
    print(f"Generating {n_images} images in {num_samples} batches of {batch_size} each...")
    for _ in range(num_samples): #  sample returns all the intermediate images from T to 0
        images.append(diffusor.sample(model, image_size, args.guidance_factor,batch_size=batch_size, channels=3)) # generate a batch of images, class_labels can be added here or inside the sample method
    # We randomly select the class lables inside the predict method in diffusion.py --> whic is called by p_sample --> which is called by sample method
    imgs = images[0][-1] # get the final images from the first batch

    # Calculate grid dimensions
    n_imgs = len(imgs)
    ncols = 3
    nrows = (n_imgs + ncols - 1) // ncols  # Ceiling division
    
    # Create figure and axes
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, nrows * 3))
    
    # Handle different axes configurations
    if nrows == 1 and ncols == 1:
        axes = [axes]
    elif nrows == 1 or ncols == 1:
        axes = axes.flatten()
    else:
        axes = axes.flatten()
    
    # Plot images and hide unused subplots
    for i in range(len(axes)):
        if i < n_imgs:
            img = reverse_transform(imgs[i])
            axes[i].imshow(img)
        axes[i].axis('off')
    
    plt.tight_layout()
    save_path = os.path.join(store_path, f"generated_images_{n_images}_{args.scheduler}.png")
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
    
    print(f"Saved generated images to: {save_path}")


def test(model, dataloader, diffusor, device, args, split='test'):
    # TODO: Implement - adapt code and method signature as needed

    model.eval()  # Set model to evaluation mode
    
    total_loss = 0.0
    num_batches = 0
    
    # Use the same timesteps as training for consistent evaluation
    timesteps = args.timesteps
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'Evaluating on {split}')
        
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            # Sample random timesteps for each image in the batch
            t = torch.randint(0, timesteps, (images.shape[0],), device=device).long()
            
            # Compute loss
            loss = diffusor.p_losses(model, images, t, labels, loss_type="l2")
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar with running average
            pbar.set_postfix({'loss': total_loss / num_batches})
    
    # Calculate average loss
    avg_loss = total_loss / num_batches # avarage loss per batch
    
    print(f"{split.capitalize()} Loss: {avg_loss:.6f}")
    
    return avg_loss


def train(model, trainloader, optimizer, diffusor, epoch, device, args):
    batch_size = args.batch_size # number of images per batch
    timesteps = args.timesteps # number of diffusion steps

    pbar = tqdm(trainloader) # progress bar for visualizing training
    for step, (images, labels) in enumerate(pbar): # iterate over batches, each batch has images and labels, step is the batch index

        images = images.to(device) # move images to device (CPU or GPU)
        labels = labels.to(device) # move labels to device (CPU or GPU)
        optimizer.zero_grad()

        # Algorithm 1 line 3: sample t uniformly for every example in the batch, In PyTorch, timestep indices must be integers, and specifically int64 (LongTensor).
        t = torch.randint(low=0, high= timesteps, size=(len(images),), device=device).long() # For each image in the batch, you sample a random timestep, resulting in a tensor of shape (batch_size,), high is exclusive
        loss = diffusor.p_losses(model, images, t, labels, loss_type="l2") # compute the loss between the predicted noise and the true noise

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

def visualize_forward(testloader, diffusor, device, store_path, reverse_transform, random_index):
    """
    Visualize the forward diffusion process by generating noisy images at different timesteps for a selected sample.
    testloader: DataLoader for the test dataset
    diffusor: Diffusion object handling the diffusion process
    device: computation device (CPU or GPU)
    store_path: directory to save the visualization
    reverse_transform: function to convert tensors back to PIL images
    random_index: index of the sample in the batch to visualize
    """

    t_list = [0,10,50,100,150,199] # timesteps to visualize

    # ---- Get a batch ----
    with torch.no_grad():
        for images, labels in testloader:
            images = images.to(device)
            break  # take only the first batch

    x0 = images[random_index]  # selected sample, takes the image at random_index from the batch
    label_x0 = labels[random_index]  # corresponding label for the selected sample

    # ---- Generate noisy images ----
    noisy_imgs = [] # to store noisy images at different timesteps
    for t in t_list: # for each timestep
        t_tensor = torch.tensor([t], device=device) # create a tensor for the timestep
        x_noisy = diffusor.q_sample(x0, t=t_tensor)   # noisy tensor at timestep t
        noisy_imgs.append(reverse_transform(x_noisy.squeeze()))  # to PIL

    # ---- Plot ----
    fig, axs = plt.subplots(1, len(t_list), figsize=(20, 10))
    fig.suptitle(f"Forward Diffusion Process: Class {args.dataset.classes[label_x0]}", fontsize=10)

    for i, img in enumerate(noisy_imgs):
        axs[i].imshow(np.asarray(img))
        axs[i].set_title(f"t = {t_list[i]}")
        axs[i].set(xticks=[], yticks=[])

    plt.tight_layout()
    save_path = os.path.join(store_path, f"forward_diffusion-{random_index}_{args.scheduler}.png")
    plt.savefig(save_path)
    plt.close()

    print("Saved forward diffusion visualization at:")
    print(save_path)

def visualize_sampling(n_samples, model, diffusor, image_size, store_path, reverse_transform):
    """
    Visualize the reverse diffusion (sampling) process by creating an animation of the denoising steps (from noise to image) for a single sample.
    n_samples: number of images to generate
    model: trained diffusion model
    diffusor: Diffusion object handling the diffusion process
    image_size: size of the images (assumed square)
    store_path: directory to save the visualization
    reverse_transform: function to convert tensors back to PIL images
    """
    random_index = 7 # index of the sample in the batch to visualize
    batch_size = n_samples # number of images per batch, just use 10 images for visualization
    channels = 3
    
    # Generate only one batch since we're animating a single image
    samples = diffusor.sample(model, image_size, args.guidance_factor,batch_size=batch_size, channels=channels)
    timesteps = 200
    
    fig = plt.figure()
    ims = []
    for i in range(timesteps):
        image_tensor = samples[i][random_index] # select the random_index-th image from the batch at timestep i
        image_array = reverse_transform(image_tensor) # convert to PIL Image
        im = plt.imshow(image_array, animated=True) # convert to numpy array for imshow
        ims.append([im])
    
    animate = animation.ArtistAnimation(fig, ims, interval=50, blit=True, repeat_delay=1000) # create animation
    animate.save(os.path.join(store_path, f"diffusion_{args.scheduler}.gif")) # save animation
    plt.show()

def run(args):
    timesteps = args.timesteps
    image_size = 32  # TODO (2.5): Adapt to new dataset
    channels = 3
    num_classes = 10  # TODO (2.5): Adapt to new dataset
    epochs = args.epochs
    batch_size = args.batch_size
    device = "cuda" if not args.no_cuda and torch.cuda.is_available() else "cpu"
    class_free_guidance = True  # TODO (2.5): set to True for class-free guidance

    if class_free_guidance:
        print("Using class-free guidance")
        mode = 'CFG'
    else:
        mode = 'noCFG'

    model = Unet(dim=image_size, channels=channels, dim_mults=(1, 2, 4,), class_free_guidance=class_free_guidance, num_classes=num_classes).to(device) # set class_free_guidance to True and specify the p_uncond parameter
    optimizer = AdamW(model.parameters(), lr=args.lr) # use AdamW optimizer with learning rate from args

    if args.scheduler == 'linear':
        my_scheduler = lambda x: linear_beta_schedule(0.0001, 0.02, x) # create a lambda function for linear beta schedule
        betas = linear_beta_schedule(0.0001, 0.02, timesteps)
    elif args.scheduler == 'cosine':
        my_scheduler = lambda x: cosine_beta_schedule(x) 
        betas = cosine_beta_schedule(timesteps)
    elif args.scheduler == 'sigmoid':
        my_scheduler = lambda x: sigmoid_beta_schedule(0.0001, 0.02, x)
        betas = sigmoid_beta_schedule(0.0001, 0.02, timesteps)

    # betas_np = np.array(betas, dtype=float)
    # save_betas(betas_np, out_dir=args.out_dir, scheduler_name=args.scheduler)

    diffusor = Diffusion(timesteps, my_scheduler, image_size, device) # create Diffusion object with specified parameters

    # define image transformations (e.g. using torchvision)
    transform = Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),    # turn into torch Tensor of shape CHW, divide by 255
        transforms.Lambda(lambda t: (t * 2) - 1)   # scale data to [-1, 1] to aid diffusion process
    ])
    reverse_transform = Compose([ # to convert back to PIL Image for visualization
        Lambda(lambda t: (t.clamp(-1, 1) + 1) / 2), # scale back to [0, 1]
        Lambda(lambda t: t.permute(1, 2, 0)),  # CHW to HWC
        Lambda(lambda t: t * 255.), # scale to [0, 255]
        Lambda(lambda t: t.cpu().numpy().astype(np.uint8)), # to numpy array
        ToPILImage(), # to PIL Image
    ])

    dataset = datasets.CIFAR10('/proj/aimi-adl/CIFAR10/', download=True, train=True, transform=transform)
    trainset, valset = torch.utils.data.random_split(dataset, [int(len(dataset) * 0.9), len(dataset) - int(len(dataset) * 0.9)])
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(valset, batch_size=batch_size, shuffle=False)

    # Download and load the test data
    testset = datasets.CIFAR10('/proj/aimi-adl/CIFAR10/', download=True, train=False, transform=transform)
    testloader = DataLoader(testset, batch_size=int(batch_size/2), shuffle=True) # using smaller batch size for testing to save memory

    args.dataset = dataset

    if args.test:
        print("Starting testing...")

        model.load_state_dict(torch.load(os.path.join("./best_models", f"best_model_{mode}_{args.scheduler}_{args.run_name}", "ckpt.pt")))
        test(model, testloader, diffusor, device, args, split='test')
    else:
        print("Starting training, validation and testing...")
        print(f"Using beta scheduler: {args.scheduler}")

        for epoch in range(epochs):
            train(model, trainloader, optimizer, diffusor, epoch, device, args) 
            test(model, valloader, diffusor, device, args, split='validation')

            if args.save_model:
                print("Saving model...")
                os.makedirs(os.path.join("./best_models", f"best_model_{mode}_{args.scheduler}_{args.run_name}"), exist_ok=True)
                torch.save(model.state_dict(), os.path.join("./best_models", f"best_model_{mode}_{args.scheduler}_{args.run_name}", f"ckpt.pt"))

        model.load_state_dict(torch.load(os.path.join("./best_models", f"best_model_{mode}_{args.scheduler}_{args.run_name}", f"ckpt.pt")))
        test(model, testloader, diffusor, device, args, split='test')

    n_images = 10 # number of images to generate
    save_path = f"./generated_images/{args.scheduler}/{args.guidance_factor}"  # TODO: Adapt to your needs
    os.makedirs(save_path, exist_ok=True)

    sample_and_save_images(n_images, image_size, diffusor, model, device, save_path, reverse_transform) # generate and save the final images

    if args.visualise_betas: #  done together as betas are deterministic
        betas_linear = linear_beta_schedule(0.0001, 0.02, timesteps)
        betas_cosine = cosine_beta_schedule(timesteps)
        betas_sigmoid = sigmoid_beta_schedule(0.0001, 0.02, timesteps)
        betas = {'linear': betas_linear,
                 'cosine': betas_cosine,
                 'sigmoid': betas_sigmoid}
        plot_beta_schedulers(betas = betas, out_dir = args.out_dir)
    
    if args.visualize_forward_and_reverse:
        visualize_forward(testloader, diffusor, device, save_path, reverse_transform, random_index=5) # visualize forward diffusion for a random sample in the batch
        visualize_sampling(n_samples=n_images, model=model, diffusor=diffusor, image_size=image_size, store_path=save_path, reverse_transform=reverse_transform) # visualize full reverse diffusion (sampling) process


if __name__ == '__main__':
    args = parse_args()
    # TODO (2.2): Add visualization capabilities
    # python ex02_main.py --epochs 10 --batch_size 128 --scheduler linear --save_model --visualize_forward_and_reverse
    # python ex02_main.py --epochs 10 --batch_size 128 --scheduler cosine --save_model --visualize_forward_and_reverse
    # python ex02_main.py --epochs 10 --batch_size 128 --scheduler sigmoid --save_model --visualize_forward_and_reverse
    # python ex02_main.py --epochs 10 --batch_size 128 --scheduler linear --test --visualize_forward_and_reverse
    # python ex02_main.py --epochs 10 --batch_size 128 --scheduler cosine --test --visualize_forward_and_reverse --is_training_done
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
