import torch
import torch.nn.functional as F
from ex02_helpers import extract
from tqdm import tqdm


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
    pass


def sigmoid_beta_schedule(beta_start, beta_end, timesteps):
    """
    sigmoidal beta schedule - following a sigmoid function
    """
    # TODO (2.3): Implement a sigmoidal beta schedule. Note: identify suitable limits of where you want to sample the sigmoid function.
    # Note that it saturates fairly fast for values -x << 0 << +x
    pass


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
        self.betas = get_noise_schedule(self.timesteps) # shape [T]

        # TODO (2.2): Compute the central values for the equation in the forward pass already here so you can quickly use them in the forward pass.
        # Note that the function torch.cumprod may be of help
        # precompute all the scalar terms you need for the forward diffusion formula so you don’t compute them every time inside q_sample

        # define alphas
        # TODO
        self.alphas = 1.0 - self.betas # alpha_t = 1 - beta_t
        # self.alphas_cumprod = torch.cumprod(self.alphas, dim=0) # cumulative product: \bar{alpha}_t = prod_{s=1}^t alpha_s
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0).to(dtype=self.betas.dtype, device=self.device)
        self.alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0], dtype=self.alphas_cumprod.dtype, device=self.device), self.alphas_cumprod[:-1]],
            dim=0
        ) # \bar{alpha}_{t-1}, with convention \bar{alpha}_{-1} = 1


        # calculations for diffusion q(x_t | x_{t-1}) and others
        # TODO
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod) # sqrt the product of alphas
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod) # sqrt(1-alpha)


        # calculations for posterior q(x_{t-1} | x_t, x_0)
        # TODO
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas).to(device=self.device, dtype=self.betas.dtype)
        self.posterior_variance = (self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)).to(
            device=self.device)

    @torch.no_grad()
    def p_sample(self, model, x, t, t_index):
        # TODO (2.2): implement the reverse diffusion process of the model for (noisy) samples x and timesteps t. Note that x and t both have a batch dimension

        # Equation 11 in the paper
        # Use our model (noise predictor) to predict the mean

        # ensure t on same device and correct dtype for indexing
        if t.device != x.device:
            t = t.to(x.device)
        t = t.long()

        # Predict noise with the model: eps_pred shape (B,C,H,W)
        eps_pred = model(x, t)  # model expected to accept (x, t) and return predicted noise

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
    def sample(self, model, image_size, batch_size=16, channels=3):
        # TODO (2.2): Implement the full reverse diffusion loop from random noise to an image, iteratively ''reducing'' the noise in the generated image.
        model.eval()

        # start from pure Gaussian noise
        shape = (batch_size, channels, image_size, image_size)
        x = torch.randn(shape, device=self.device, dtype=self.betas.dtype)

        imgs = []

        for i in reversed(range(self.timesteps)):
            t = torch.full((batch_size,), i, device=self.device, dtype=torch.long)
            x = self.p_sample(model, x, t, t_index=i)
            imgs.append(x.cpu())  # store on CPU to avoid GPU memory growth

        # TODO (2.2): Return the generated images
        # imgs contains images for each timestep (T entries), last one is final sample x_0
        # return the final images (x_0) as a single tensor
        final = imgs[-1]  # shape (B, C, H, W) on CPU
        return final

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
        sqrt_alpha_hat = extract(self.sqrt_alphas_cumprod, t, x_zero.shape).to(device=self.device)
        sqrt_one_minus_alpha_hat = extract(self.sqrt_one_minus_alphas_cumprod, t, x_zero.shape).to(device=self.device)

        xt = sqrt_alpha_hat * x_zero + sqrt_one_minus_alpha_hat * noise # noisy image

        return xt

    def p_losses(self, denoise_model, x_zero, t, noise=None, loss_type="l1"):
        # TODO (2.2): compute the input to the network using the forward diffusion process and predict the noise using the model; if noise is None, you will need to create a new noise vector, otherwise use the provided one.

        if loss_type == 'l1':
            # TODO (2.2): implement an L1 loss for this task
            loss = None
        elif loss_type == 'l2':
            # TODO (2.2): implement an L2 loss for this task
            loss = None
        else:
            raise NotImplementedError()

        return loss
