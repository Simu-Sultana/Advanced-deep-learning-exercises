import torch
import torch.nn.functional as F
from ex02_helpers import extract
from tqdm import tqdm
import math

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
    # linspace(start, end, steps) returns a 1D tensor of size steps with values linearly spaced between start and end
    return torch.linspace(beta_start, beta_end, timesteps) # linspace creates a 1D tensor of size timesteps with values linearly spaced between beta_start and beta_end


# TODO: Transform into task for students
def cosine_beta_schedule(timesteps, s=0.008): # s prevents the cosine curve from destroying the image too quickly at the beginning
    """
    cosine schedule as proposed in https://arxiv.org/abs/2102.09672
    """
    # TODO (2.3): Implement cosine beta/variance schedule as discussed in the paper mentioned above

    # Step values t = 0 ... timesteps
    steps = timesteps + 1

    # Eq. from the paper: f(t) = cos^2( ( (t/T + s) / (1 + s) ) * pi/2 )
    t = torch.linspace(0, timesteps, steps, dtype=torch.float32)  # size = [timesteps + 1]

    # Calculate alphas_bar (cumulative alpha)
    f_t = torch.cos(((t / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2

    # Normalize so that alpha_bar_0 = 1 exactly
    alpha_bar = f_t / f_t[0] # alpha_bar has size [timesteps + 1] - [a0,a1,a2,...,a_T]

    # Convert alpha_bar to betas
    # beta_t = 1 - (alpha_bar_t / alpha_bar_{t-1})
    betas = 1 - (alpha_bar[1:] / alpha_bar[:-1]) # alpha_bar[1:] → everything from index 1 -> [a1,a2,...,a_T], alpha_bar[:-1] → everything up to index -1 → [a0,a1,...,a_(T-1)]

    # Clip for numerical stability
    betas = torch.clip(betas, 0.0001, 0.9999) # 0.0001 <= betas <= 0.9999

    return betas




def sigmoid_beta_schedule(beta_start, beta_end, timesteps, start=-6.0, end=6.0):
    """
    sigmoidal beta schedule - following a sigmoid function
    Betas start small, increase slowly, then rapidly increase in the middle, and saturate near beta_end at late timesteps.
    """
    # TODO (2.3): Implement a sigmoidal beta schedule. Note: identify suitable limits of where you want to sample the sigmoid function.
    # start (float): left limit for sampling sigmoid (typical -6.0)
    # end (float): right limit for sampling sigmoid (typical +6.0)
    # Note that it saturates fairly fast for values -x << 0 << +x

    # 1. Create a range of values on which to evaluate the sigmoid.
    # Sigmoid(x) is ~0 for x << 0 , ~1 for x >> 0.
    # Using [-6, 6] covers the full useful range of sigmoid.
    t = torch.linspace(-6, 6, timesteps) # sigmoid(-6) ~ 0.002 , sigmoid(6) ~ 0.998

    # 2. Sigmoid curve in [0, 1]
    sig = torch.sigmoid(t)

    # 3. Scale sigmoid from [0,1] into [beta_start, beta_end]
    betas = beta_start + (beta_end - beta_start) * sig

    return betas
    


class Diffusion:

    # TODO (2.4): Adapt all methods in this class for the conditional case. You can use y=None to encode that you want to train the model fully unconditionally.

    def __init__(self, timesteps, get_noise_schedule, img_size, device="cuda"):
        """
        Takes the number of noising steps, a function for generating a noise schedule as well as the image size as input.
        """
        self.timesteps = timesteps

        self.img_size = img_size
        self.device = device

        # define beta schedule
        self.betas = get_noise_schedule(self.timesteps) # example: linear, cosine, sigmoidal

        # cumulative products (all on self.device)
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(device=self.device, dtype=self.betas.dtype)
        self.alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0], dtype=self.alphas_cumprod.dtype, device=self.device), self.alphas_cumprod[:-1]],
            dim=0
        )

        # define alphas
        # TODO
        self.alphas = 1 - self.betas  # alphas has size [timesteps] - [a_1, a_2, ..., a_T]
        self.alphas_bar = torch.cumprod(self.alphas, dim=0)  # ᾱ_t = ∏ α_i, i=1...t, refers to how much of the original image signal remains after t noising steps.

        self.sqrt_alphas_bar = torch.sqrt(self.alphas_bar)  # sqrt(ᾱ_t) - used in the forward process ie q_sample
        self.sqrt_one_minus_alphas_bar = torch.sqrt(1 - self.alphas_bar)  # sqrt(1 - ᾱ_t) - used in the forward process ie q_sample

        # calculations for diffusion q(x_t | x_{t-1}) and others
        # TODO
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)  # sqrt(1/α_t)
        self.sqrt_recipm1_alphas = torch.sqrt(1.0 / self.alphas - 1)  # sqrt(1/α_t - 1)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        # TODO # based on the DDPM paper (Ho et al., 2020), section 2, equation 7
        # self.posterior_variance = self.betas[1:] * (1.0 - self.alphas_bar[:-1]) / (1.0 - self.alphas_bar[1:]) # β̃_t, shape [timesteps-1]
        self.posterior_variance = self.betas


    @torch.no_grad()
    def p_sample(self, model, x, t, t_index, guidance_factor):
        """
        Sample x_{t-1} from the model at timestep t.
        model:     the noise predictor model
        x:         the noisy image at timestep t           [B, C, H, W]
        t:         tensor of timesteps (same for all imgs) [B]
        t_index:   integer timestep for indexing buffers   int
        """
        # TODO (2.2): implement the reverse diffusion process of the model for (noisy) samples x and timesteps t. Note that x and t both have a batch dimension

        # Equation 11 in the paper

        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_bar_t = extract(
            self.sqrt_one_minus_alphas_bar, t, x.shape
        )
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)
        # Use our model (noise predictor) to predict the mean

        # 1. Predict the noise ε_theta(x_t, t)
        # TODO: calling the model need to be finalised here
        eps_theta = model.predict(x, t, guidance_factor)  # shape: [B, C, H, W]
    
        # 2. Calculate the mean (μ_theta) using the predicted noise
        model_mean = sqrt_recip_alphas_t * ( # mean = 1/sqrt(alpha_t) * (xt - beta_t/ sqrt(1 - alpha_bar_t) * eps_theta)
                x - betas_t * eps_theta / sqrt_one_minus_alphas_bar_t
        )

        # TODO (2.2): The method should return the image at timestep t-1.
        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = betas_t # extract(self.posterior_variance, t, x.shape); but as per notes we can just use betas_t here
            noise = torch.randn_like(x) # generate random noise
            image_t_1 = model_mean + torch.sqrt(posterior_variance_t) * noise # mean + sqrt(variance) * noise
            return image_t_1
        

    # Algorithm 2 (including returning all images)
    @torch.no_grad() # no gradient needed for sampling
    def sample(self, model, image_size, guidance_factor, batch_size=16, channels=3): # default batch size 16, 3 channels for RGB images, image_size is height/width
        # TODO (2.2): Implement the full reverse diffusion loop from random noise to an image, iteratively ''reducing'' the noise in the generated image.
        # Start from pure noise (x_T)
        device = next(model.parameters()).device # get device of model parameters
        image = torch.randn(batch_size, channels, image_size, image_size).to(device) # start from pure noise, sample x_T ~ N(0, I)
        images = [image.clone()] # store all generated images

        for t in tqdm(reversed(range(self.timesteps)), total=self.timesteps): # iterate from T-1 to 0
            image = self.p_sample(model, image, torch.full((batch_size,), t, device=device, dtype=torch.long), t, guidance_factor) # sample x_{t-1} from x_t
            images.append(image.clone()) # store generated image at each timestep
 
        # TODO (2.2): Return the generated images
        return images # list of all generated images at each timestep, from x_T to x_0

    # forward diffusion (using the nice property)
    def q_sample(self, x_zero, t, noise=None):
        '''
        xt = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise, returns the noisy image at timestep t
        x_zero: original image
        t: timestep for each image in the batch, int tensor of shape [batch_size]
        noise: if None, generate a new noise vector
        '''
        # TODO (2.2): Implement the forward diffusion process using the beta-schedule defined in the constructor; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        if noise is None:
            noise = torch.randn_like(x_zero) # create new noise vector, same shape as x_zero, x_zero has shape [batch_size, channels, height, width]
        # TODO (2.2): Return the noisy image at timestep t

        # shape [batch_size, 1, 1, 1]
        sqrt_alphas_bar_t = extract(self.sqrt_alphas_bar, t, x_zero.shape).to("cuda") # extract the sqrt_alphas_bar at timestep t for each image in the batch, shape [batch_size, 1, 1, 1]
        sqrt_one_minus_alphas_bar_t = extract( # shape [batch_size, 1, 1, 1]
            self.sqrt_one_minus_alphas_bar, t, x_zero.shape
        ).to("cuda")

        noisy_image = sqrt_alphas_bar_t * x_zero + sqrt_one_minus_alphas_bar_t * noise

        return noisy_image # noisy image at timestep t
        

    def p_losses(self, denoise_model, x_zero, t, class_labels, noise=None, loss_type="l1"):
        # TODO (2.2): compute the input to the network using the forward diffusion process and predict the noise using the model; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        
        if noise is None:
            noise = torch.randn_like(x_zero) # create new noise vector, same shape as x_zero

        x_noisy = self.q_sample(x_zero=x_zero, t=t, noise=noise) # get the noisy image at timestep t
        noise_pred = denoise_model(x_noisy, t, class_labels = class_labels) # predict the noise using the model, forward method of the Unet class is called here

        if loss_type == 'l1':
            # TODO (2.2): implement an L1 loss for this task
            loss = F.l1_loss(input=noise_pred, target=noise) # input: predicted noise, target: true noise
        elif loss_type == 'l2':
            # TODO (2.2): implement an L2 loss for this task
            loss = F.mse_loss(input=noise_pred, target=noise) # input: predicted noise, target: true noise
        else:
            raise NotImplementedError()

        return loss
