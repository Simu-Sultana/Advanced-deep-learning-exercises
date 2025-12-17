import torch
import torch.nn.functional as F
from ex02_helpers import extract
from tqdm import tqdm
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

def linear_beta_schedule(beta_start, beta_end, timesteps):
    """
    standard linear beta/variance schedule as proposed in the original paper
    """
    return torch.linspace(beta_start, beta_end, timesteps)


# TODO: Transform into task for students
def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule as proposed in https://arxiv.org/abs/2102.09672
    """
    # TODO (2.3): Implement cosine beta/variance schedule as discussed in the paper mentioned above
    steps = timesteps
    t = torch.linspace(0, steps, steps + 1, dtype=torch.float32) # form [0, 1] timesteps including 0 and T
    f = lambda x: torch.cos(((x / steps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = f(t)

    alphas_cumprod = alphas_cumprod / alphas_cumprod[0] # normalize so alpha_bar_0 = 1

    alphas_cumprod_prev = alphas_cumprod[:-1] # compute betas from alpha_bars: beta_t = 1 - alpha_bar_t / alpha_bar_{t-1}
    alphas_cumprod_t = alphas_cumprod[1:]
    betas = 1.0 - (alphas_cumprod_t / alphas_cumprod_prev)
    # numerical safety
    return betas.clamp(min=0.0, max=0.999).to(dtype=torch.float32)


def sigmoid_beta_schedule(beta_start, beta_end, timesteps, start=-6.0, end=6.0):
    """
    sigmoidal beta schedule - following a sigmoid function
    """
    # TODO (2.3): Implement a sigmoidal beta schedule. Note: identify suitable limits of where you want to sample the sigmoid function.
    # start (float): left limit for sampling sigmoid (typical -6.0)
    # end (float): right limit for sampling sigmoid (typical +6.0)
    # Note that it saturates fairly fast for values -x << 0 << +x
    assert timesteps > 0
    x = torch.linspace(start, end, timesteps)
    sig = torch.sigmoid(x)

    sig_min, sig_max = sig.min(), sig.max() # normalize to [0,1] using min/max of sigmoid on the sampled domain
    sig = (sig - sig_min) / (sig_max - sig_min)
    betas = beta_start + sig * (beta_end - beta_start)
    return betas.clamp(min=0.0, max=0.999).to(dtype=torch.float32)


class Diffusion:

    # TODO (2.4): Adapt all methods in this class for the conditional case. You can use y=None to encode that you want to train the model fully unconditionally.

    def __init__(self, timesteps, get_noise_schedule, img_size, device="cuda"):
        """
        Takes the number of noising steps, a function for generating a noise schedule as well as the image size as input.
        """
        self.timesteps = timesteps

        self.img_size = img_size
        self.device = device

        # # define beta schedule
        # # self.betas = get_noise_schedule(self.timesteps) # shape [T]
        # self.betas = get_noise_schedule(self.timesteps).to(device=self.device)
        #
        # # TODO (2.2): Compute the central values for the equation in the forward pass already here so you can quickly use them in the forward pass.
        # # Note that the function torch.cumprod may be of help
        # # precompute all the scalar terms you need for the forward diffusion formula so you don’t compute them every time inside q_sample
        #
        # # define alphas
        # # TODO
        # self.alphas = 1.0 - self.betas # alpha_t = 1 - beta_t
        # # self.alphas_cumprod = torch.cumprod(self.alphas, dim=0) # cumulative product: \bar{alpha}_t = prod_{s=1}^t alpha_s
        # self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(dtype=self.betas.dtype, device=self.device) #[α1, α1α2, α1α2α3, …]
        # self.alphas_cumprod_prev = torch.cat(
        #     [torch.tensor([1.0], dtype=self.alphas_cumprod.dtype, device=self.device), self.alphas_cumprod[:-1]],
        #     dim=0
        # ) # \bar{alpha}_{t-1}, with convention \bar{alpha}_{-1} = 1
        #
        #
        # # calculations for diffusion q(x_t | x_{t-1}) and others
        # # TODO
        # self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod) # sqrt the product of alphas
        # self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod) # sqrt(1-alpha)
        #
        #
        # # calculations for posterior q(x_{t-1} | x_t, x_0)
        # # TODO
        # self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas).to(device=self.device, dtype=self.betas.dtype)
        # self.posterior_variance = (self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)).to(
        #     device=self.device)

        # define beta schedule and ensure it's on the correct device & dtype
        self.betas = get_noise_schedule(self.timesteps).to(device=self.device, dtype=torch.float32)

        # define alphas (now guaranteed on self.device)
        self.alphas = (1.0 - self.betas).to(device=self.device)

        # cumulative products (all on self.device)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(device=self.device, dtype=self.betas.dtype)
        self.alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0], dtype=self.alphas_cumprod.dtype, device=self.device), self.alphas_cumprod[:-1]],
            dim=0
        )

        # precompute sqrt terms (ensure device/dtype match)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod).to(device=self.device, dtype=self.betas.dtype)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod).to(device=self.device,
                                                                                      dtype=self.betas.dtype)

        # reciprocal sqrt alphas
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas).to(device=self.device, dtype=self.betas.dtype)

        # compute posterior variance with all operands explicitly on the same device
        betas = self.betas.to(device=self.device, dtype=self.betas.dtype)
        alphas_cumprod = self.alphas_cumprod.to(device=self.device, dtype=self.betas.dtype)
        alphas_cumprod_prev = self.alphas_cumprod_prev.to(device=self.device, dtype=self.betas.dtype)

        self.posterior_variance = (betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)).to(device=self.device,
                                                                                                    dtype=self.betas.dtype)

    @torch.no_grad()
    def p_sample(self, model, x, t, t_index, y=None, guidance_scale: float = 0.0):
        # TODO (2.2): implement the reverse diffusion process of the model for (noisy) samples x and timesteps t. Note that x and t both have a batch dimension

        # Equation 11 in the paper
        # Use our model (noise predictor) to predict the mean

        # ensure t on same device and correct dtype for indexing
        if t.device != x.device:
            t = t.to(x.device)
        t = t.long()

        # Predict noise with the model: eps_pred shape (B,C,H,W)
        # eps_pred = model(x, t)  # model expected to accept (x, t) and return predicted noise
        # decide how to get eps_pred: with or without guidance
        if (guidance_scale is not None) and (guidance_scale != 0.0) and (y is not None):
            # classifier-free guidance: need unconditional and conditional predictions
            # unconditional: pass y=None (model should handle y=None to be unconditioned)
            eps_uncond = model(x, t, None)
            eps_cond = model(x, t, y)
            # guard if model returns tuple
            if isinstance(eps_uncond, (tuple, list)):
                eps_uncond = eps_uncond[0]
            if isinstance(eps_cond, (tuple, list)):
                eps_cond = eps_cond[0]
            eps_pred = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
        else:
            # single-model call (either unconditional or conditional)
            eps_pred = model(x, t, y)
            if isinstance(eps_pred, (tuple, list)):
                eps_pred = eps_pred[0]

        # Extract scalars for this batch
        sqrt_recip_alpha_t = extract(self.sqrt_recip_alphas, t, x.shape).to(device=x.device, dtype=x.dtype) # 1/sqrt(alpha_t)
        beta_t = extract(self.betas, t, x.shape).to(device=x.device, dtype=x.dtype)
        coef = beta_t / extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape).to(device=x.device, dtype=x.dtype) # beta_t / sqrt(1 - alphas_cumprod_t)

        model_mean = sqrt_recip_alpha_t * (x - coef * eps_pred) # equation 8 in pdf, Model mean using the predicted-noise parameterization

        # If t_index == 0 (final step) return mean (no noise)
        if t_index == 0:
            return model_mean
        # Otherwise add noise with posterior variance
        posterior_var = extract(self.posterior_variance, t, x.shape).to(device=x.device, dtype=x.dtype)
        noise = torch.randn_like(x)
        xt_1 = model_mean + torch.sqrt(posterior_var) * noise

        # TODO (2.2): The method should return the image at timestep t-1.
        return xt_1

    # Algorithm 2 (including returning all images)
    @torch.no_grad()
    def sample(self, model, image_size, batch_size=16, channels=3, y=None, guidance_scale: float = 0.0, return_all: bool = False):
        # TODO (2.2): Implement the full reverse diffusion loop from random noise to an image, iteratively ''reducing'' the noise in the generated image.
        model.eval()
        model = model.to(self.device)

        # start from pure Gaussian noise (use model dtype if possible)
        try:
            model_dtype = next(model.parameters()).dtype
        except StopIteration:
            model_dtype = torch.float32

        # start from pure Gaussian noise
        shape = (batch_size, channels, image_size, image_size)
        x = torch.randn(shape, device=self.device, dtype=model_dtype)#=self.betas.dtype)

        imgs = []

        for i in reversed(range(self.timesteps)):
            t = torch.full((batch_size,), i, device=self.device, dtype=torch.long)
            # if y is a single label for the whole batch (int), expand to batch
            if y is not None and (not torch.is_tensor(y)):
                y_batch = torch.full((batch_size,), int(y), device=self.device, dtype=torch.long)
            else:
                y_batch = y.to(self.device) if isinstance(y, torch.Tensor) else None
            x = self.p_sample(model, x, t, t_index=i, y=y_batch, guidance_scale=guidance_scale)
            # imgs.append(x.cpu())  # store on CPU to avoid GPU memory growth
            imgs.append(x.detach().cpu())  # detach to avoid holding computation graph, store on CPU

        # TODO (2.2): Return the generated images
        # imgs contains images for each timestep (T entries), last one is final sample x_0
        # return the final images (x_0) as a single tensor
        # final = imgs[-1]  # shape (B, C, H, W) on CPU
        # return final
        if return_all:
            # imgs is list length T of CPU tensors (B,C,H,W)
            return imgs
        else:
            return imgs[-1]

    # forward diffusion (using the nice property)
    def q_sample(self, x_zero, t, noise=None):
        #x_zero shape (B, C, H, W)
        # root( bar (alpha t)) shape (T, )
        # TODO (2.2): Implement the forward diffusion process using the beta-schedule defined in the constructor; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        if noise is None:
            noise = torch.randn_like(x_zero)

        # ensure t on correct device & dtype for indexing
        if t.device != x_zero.device:
            t = t.to(x_zero.device)
        t = t.long()

        # `extract` should index the 1D tensor and reshape to (B,1,1,1)
        # We are getting values at a particular time t
        sqrt_alpha_hat = extract(self.sqrt_alphas_cumprod, t, x_zero.shape).to(device=x_zero.device, dtype=x_zero.dtype)
        sqrt_one_minus_alpha_hat = extract(self.sqrt_one_minus_alphas_cumprod, t, x_zero.shape).to(device=x_zero.device, dtype=x_zero.dtype)

        xt = sqrt_alpha_hat * x_zero + sqrt_one_minus_alpha_hat * noise # noisy image

        return xt

    def p_losses(self, denoise_model, x_zero, t, noise=None, y=None, loss_type="l1"):
        # TODO (2.2): compute the input to the network using the forward diffusion process and predict the noise using the model; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        if noise is None:
            noise = torch.randn_like(x_zero) # ensure noise exists

        x_t = self.q_sample(x_zero=x_zero, t=t, noise=noise) # produce x_t from x_0 and the chosen noise
        # pass y through to the model (model will internally handle classifier-free dropout)
        # ensure y is on correct device if provided
        if y is not None:
            y = y.to(x_t.device).long()

        eps_pred = denoise_model(x_t, t, y) # predict noise with the denoiser model
        if isinstance(eps_pred, (tuple, list)):
            eps_pred = eps_pred[0] # guard: some models return (pred, extras)

        if loss_type == 'l1':
            # TODO (2.2): implement an L1 loss for this task
            loss = F.l1_loss(eps_pred, noise, reduction='mean')
        elif loss_type == 'l2':
            # TODO (2.2): implement an L2 loss for this task
            loss = F.mse_loss(eps_pred, noise, reduction='mean')
        else:
            raise NotImplementedError()

        return loss
