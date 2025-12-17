# viz_smoke.py
import torch, os
from ex02_model import Unet
from ex02_diffusion import Diffusion, linear_beta_schedule, cosine_beta_schedule
from ex02_main import tensor_batch_to_grid_pil, save_sequence_as_gif  # uses your helpers
import numpy as np

device = "cpu"
image_size = 32
channels = 3
timesteps = 50          # tiny for a smoke test
n_images = 8
gen_class = 3
guidance = 0.0

# make model + diffusor (same as your file)
model = Unet(dim=image_size, channels=channels, dim_mults=(1,2,4,), num_classes=10, class_free_guidance=True, p_uncond=0.1).to(device)
diff = Diffusion(timesteps, lambda x: linear_beta_schedule(0.0001, 0.02, x), image_size, device)

# sample reverse trajectory (return_all must be supported)
frames = diff.sample(model, image_size=image_size, batch_size=n_images, channels=channels, y=torch.full((n_images,), gen_class), guidance_scale=guidance, return_all=True)
print("frames returned:", len(frames), "shape example:", frames[0].shape)

# save small GIF (uses your save_sequence_as_gif that expects CPU tensors)
out = save_sequence_as_gif(frames[::max(1,len(frames)//20)], "smoke_generation.gif", nrow=4, duration=0.06)
print("Saved test GIF:", out)
