import math
from functools import partial
from einops import rearrange, reduce
import torch
from torch import nn, einsum
import torch.nn.functional as F
from ex02_helpers import *
# CIP PyTorch compatibility: define SiLU if missing
if not hasattr(nn, "SiLU"):
    class SiLU(nn.Module):
        def forward(self, x):
            return x * torch.sigmoid(x)
    nn.SiLU = SiLU



# Note: This code employs large parts of the following sources:
# Niels Rogge (nielsr) & Kashif Rasul (kashif): https://huggingface.co/blog/annotated-diffusion (last access: 23.05.2023),
# which is based on
# Phil Wang (lucidrains): https://github.com/lucidrains/denoising-diffusion-pytorch (last access: 23.05.2023)

class SinusoidalPositionEmbeddings(nn.Module): # converts a scalar timestep t (one per batch element) into a fixed-length vector of length dim using sine and cosine functions at different frequencies.
    def __init__(self, dim): # dim is the dimension of the output embedding
        super().__init__()
        self.dim = dim

    def forward(self, time): # for each image in the batch we have a corresponding timestep, input shape: (batch_size,) - 1-D Tensor of scalars (integers), output shape: (batch_size, dim)
        device = time.device # get the device (CPU or GPU) where the input tensor is located
        half_dim = self.dim // 2 # half the output for sin and half for cos values. so we get dim/2 sin values and dim/2 cos values
        embeddings = math.log(10000) / (half_dim - 1) # a scaling constant for frequencies.
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings) # generates the frequencies at which the sine/cosine will operate.
        embeddings = time[:, None] * embeddings[None, :] # for each timestep in the batch, multiply it with all the frequencies to get a (batch_size, half_dim) tensor
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1) # apply sin to first half and cos to second half, concatenate along last dimension to get (batch_size, dim)
        return embeddings # returns half sine waves and half cosine waves for each timestep


class WeightStandardizedConv2d(nn.Conv2d):
    """
    https://arxiv.org/abs/1903.10520
    weight standardization purportedly works synergistically with group normalization
    """

    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3

        weight = self.weight # shape (out_channels, in_channels, kernel_height, kernel_width), out_channels is number of filters, in_channels is number of input channels
        mean = reduce(weight, "o ... -> o 1 1 1", "mean") # compute mean of each kernel across all its in_channels and spatial positions 
        var = reduce(weight, "o ... -> o 1 1 1", partial(torch.var, unbiased=False)) # compute variance of each kernel (per output channel)
        normalized_weight = (weight - mean) * (var + eps).rsqrt() # standardize each kernel: (weight - mean) / sqrt(var + eps)

        return F.conv2d(
            x,
            normalized_weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = WeightStandardizedConv2d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out) # normalise across groups of channels, each group has dim_out/groups channels
        self.act = nn.SiLU() # Sigmoid Linear Unit
    #FiLM = Feature-wise Linear Modulation
    # Note: This implements FiLM conditioning, see https://distill.pub/2018/feature-wise-transformations/ and
    # http://arxiv.org/pdf/1709.07871.pdf
    def forward(self, x, scale_shift=None):
        x = self.proj(x) # after projection (B, dim_out, H, W), applies a convolution to change the number of channels from dim to dim_out, dim_out is number of output channels or filters
        x = self.norm(x)
        '''In DDPMs (and most diffusion models), scale and shift are how the model injects timestep information (and class information) into the feature maps.'''
        if exists(scale_shift): # Adjust the features by scaling and shifting them.
            scale, shift = scale_shift # The timestep embedding tells the block “behave differently depending on time step.” or class embedding tells the block "behave differently depending on class."
            x = x * (scale + 1) + shift # size of scale and shift is (B, dim_out, 1, 1), broadcasting happens over spatial dimensions

        x = self.act(x)
        return x


class ResnetBlock(nn.Module):
    """https://arxiv.org/abs/1512.03385"""

    def __init__(self, dim, dim_out, *, time_emb_dim=None, classes_emb_dim=None, groups=8): # dim_out is the number of output channels or filters || time_emb_dim: dimension of the time embedding vector, classes_emb_dim: dimension of the class embedding vector
        super().__init__()
        full_emb_dim = int(default(time_emb_dim, 0)) + int(default(classes_emb_dim, 0)) # total dimension of the conditioning embeddings = time embedding + class embedding
        self.mlp = nn.Sequential( # if we have either time or class embedding, we create an MLP to process them into scale and shift parameters
            nn.SiLU(),
            nn.Linear(full_emb_dim, dim_out * 2)
        ) if exists(time_emb_dim) or exists(classes_emb_dim) else None # input dimension is full_emb_dim, output dimension is dim_out * 2 (half is for scale, half for shift) || input: (B, full_emb_dim) -> output: (B, dim_out * 2)

        self.block1 = Block(dim, dim_out, groups=groups) # first convolutional block
        self.block2 = Block(dim_out, dim_out, groups=groups) # second convolutional block
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity() # each pixel is a linear combination of the n input channels

    def forward(self, x, time_emb=None, class_emb=None):

        scale_shift = None
        if exists(self.mlp) and (exists(time_emb) or exists(class_emb)):
            cond_emb = tuple(filter(exists, (time_emb, class_emb))) # time_emb = [t1, t2, t3, ..., t128], class_emb = [c1, c2, c3, ..., c128]
            cond_emb = torch.cat(cond_emb, dim=-1) # concatenate along last dimension to get (B, full_emb_dim) --> cond_emb = [t1..t128, c1..c128]  → 256 long
            cond_emb = self.mlp(cond_emb) # pass through MLP to get (B, dim_out * 2) --> cond_emb = [s1, s2, ..., s64, sh1, sh2, ..., sh64]  → 128 long if dim_out=64
            cond_emb = rearrange(cond_emb, 'b c -> b c 1 1') # reshape to (B, dim_out * 2, 1, 1) for broadcasting during scale and shift
            scale_shift = cond_emb.chunk(2, dim=1) # split into scale and shift, each of shape (B, dim_out, 1, 1) - splits half-half along the channel dimension

        h = self.block1(x, scale_shift=scale_shift)

        h = self.block2(h)

        return h + self.res_conv(x) # residual connection, if input and output channels differ, apply 1x1 conv to match dimensions


class Attention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        hidden_dim = dim_head * heads # The combined channel size when you concatenate all heads.
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False) # A 1×1 convolution that maps input channels dim → hidden_dim * 3. This is used to generate the queries, keys, and values for attention.
        self.to_out = nn.Conv2d(hidden_dim, dim, 1) # A 1×1 convolution that maps the concatenated output of all heads back to the original channel dimension dim.

    def forward(self, x):
        b, c, h, w = x.shape # batch size, channels, height, width
        qkv = self.to_qkv(x).chunk(3, dim=1) # Apply the 1×1 convolution to get queries, keys, and values, then split into three tensors along the channel dimension.
        q, k, v = map(
            lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads), qkv # Interpret the channel dimension as heads × channels_per_head and rearrange the spatial dimensions into a single sequence dimension.
        ) # q, k, v each have shape (b, heads, dim_head, h*w)
        q = q * self.scale # Scale the queries to stabilize gradients.

        sim = einsum("b h d i, b h d j -> b h i j", q, k) # Compute dot-product similarity between queries and keys.
        sim = sim - sim.amax(dim=-1, keepdim=True).detach() # for numerical stability
        attn = sim.softmax(dim=-1) # Apply softmax to get attention weights.

        out = einsum("b h i j, b h d j -> b h i d", attn, v) # Weight the values by the attention weights to get the output for each head.
        out = rearrange(out, "b h (x y) d -> b (h d) x y", x=h, y=w) # Rearrange the output to combine heads and restore spatial dimensions.
        return self.to_out(out) # Apply the final 1×1 convolution to map back to the original channel dimension.


# Linear attention variant, scales linear with sequence length
# Shen et al.: https://arxiv.org/abs/1812.01243
# https://github.com/lucidrains/linear-attention-transformer
class LinearAttention(nn.Module): # linear in N (sequence length) instead of N^2
    def __init__(self, dim, heads=4, dim_head=32): # dim: input channel dimension
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False) # 1×1 convolution maps input channels dim -> 3 * hidden_dim to get query, key, value all at once

        self.to_out = nn.Sequential(nn.Conv2d(hidden_dim, dim, 1),
                                    nn.GroupNorm(1, dim)) # final 1×1 convolution maps back to original channel dimension dim, followed by GroupNorm for normalization

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1) # splits into q, k, v, each (B, hidden_dim, H, W)
        q, k, v = map( # reshape for multi-head attention, each head computes attention separately
            lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads), qkv # reshape each to (B, heads, dim_head, H*W)
        )

        q = q.softmax(dim=-2) # softmax over the channel dimension of q
        k = k.softmax(dim=-1) # softmax over the spatial dimension of k

        q = q * self.scale
        # computing the attention in a linear way
        context = torch.einsum("b h d n, b h e n -> b h d e", k, v) # (B, heads, dim_head, dim_head) -> global summary

        # Multiply context (attention) with queries to get final output
        out = torch.einsum("b h d e, b h d n -> b h e n", context, q) # (B, heads, dim_head, H*W)
        out = rearrange(out, "b h c (x y) -> b (h c) x y", h=self.heads, x=h, y=w) # reshape back to (B, hidden_dim, H, W)
        return self.to_out(out) # final projection back to (B, dim, H, W)


# Wu et al.: https://arxiv.org/abs/1803.08494
class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.GroupNorm(1, dim)

    def forward(self, x):
        x = self.norm(x)
        return self.fn(x)


# TODO: make yourself familiar with the code that is presented here, as it closely interacts with the rest of the exercise.
class Unet(nn.Module):
    def __init__(
        self,
        dim, # base dimension for the model, number of channels in the first layer
        init_dim=None, # initial dimension after the first conv layer, if None, set to dim, How many channels the first conv layer should output.
        out_dim=None, # output dimension of the model, if None, set to number of input channels, Number of channels in the final output layer.
        dim_mults=(1, 2, 4, 8), # how many channels to use at each level. Each value is a multiplier for the base dim. [dim, dim*2, dim*4, dim*8]
        channels=3, # number of input channels, e.g., 3 for RGB images
        resnet_block_groups=4, # GroupNorm divides channels into groups (like 4 groups) and normalizes each group
        class_free_guidance=False,  # TODO: Incorporate in your code 
        p_uncond=0.2, # probability of unconditional guidance
        num_classes=None,
    ):
        super().__init__()

        # determine dimensions
        self.channels = channels
        self.p_uncond = default(p_uncond, 0.0)
        self.class_free_guidance = bool(class_free_guidance)
        self.num_classes = num_classes

        input_channels = channels   # adapted from the original source

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv2d(input_channels, init_dim, 1, padding=0)  # changed to 1 and 0 from 7,3 - A 1×1 convolution changes only the number of channels, without mixing spatial info.

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)] # e.g., [dim, dim*1, dim*2, dim*4, dim*8], builds a list of channel dimensions at each level of the U-Net
        in_out = list(zip(dims[:-1], dims[1:])) # pairs of (input_dim, output_dim) for each level, e.g., [(dim, dim*1), (dim*1, dim*2), (dim*2, dim*4), (dim*4, dim*8)]

        block_klass = partial(ResnetBlock, groups=resnet_block_groups) # partial() pre-fills function arguments. Here, it pre-fills the 'groups' argument for ResnetBlock.

        # time embeddings
        time_dim = dim * 4 # dimension of the time embedding vector after processing through MLP
        class_dim = dim * 4 # dimension of the class embedding vector after processing through MLP
        
         # MLP to process the sinusoidal time embeddings into a higher-dimensional space
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(dim), # converts scalar timestep to a vector embedding
            nn.Linear(dim, time_dim), # linear layer to increase dimensionality
            nn.GELU(),
            nn.Linear(time_dim, time_dim), # another linear layer to refine the embedding , final output shape: (B, time_dim)
        )

        # TODO: Implement a class embedder for the conditional part of the classifier-free guidance & define a default
        self.class_free_guidance = class_free_guidance
        self.num_classes = num_classes

        if class_free_guidance:
            assert num_classes is not None, "num_classes must be specified for class-free guidance"

            self.null_class_emb = nn.Parameter(torch.randn(dim)) # learnable null token for no class conditioning

            # self.null_index = num_classes  # Index for the null token representing no class conditioning
            self.class_emb = nn.Embedding(num_classes, dim) # Embedding layer to convert class indices to embeddings of shape (B, dim)
            self.class_mlp = nn.Sequential(
                nn.Linear(dim, class_dim), # time_dim is same for class embedding as well
                nn.GELU(),
                nn.Linear(class_dim, class_dim),
            )
            self.p_uncond = p_uncond # probability of dropping class conditioning during training for classifier-free guidance
            # self.p_uncond = default(p_uncond, 0.1)
        else:
            self.class_emb = None  # No class embedding if not using class-free guidance
            self.class_mlp = None


        # layers
        self.downs = nn.ModuleList([]) # list to hold downsampling layers
        self.ups = nn.ModuleList([]) # list to hold upsampling layers
        num_resolutions = len(in_out) # number of levels in the U-Net

        # TODO: Adapt all blocks accordingly such that they can accommodate a class embedding as well
        for ind, (dim_in, dim_out) in enumerate(in_out): # for each level in the U-Net
            is_last = ind >= (num_resolutions - 1) # check if it's the last level, is_last is True for the bottom-most level of the U-Net

            self.downs.append(
                nn.ModuleList(
                    [
                        block_klass(dim_in, dim_in, time_emb_dim=time_dim, classes_emb_dim=class_dim),
                        block_klass(dim_in, dim_in, time_emb_dim=time_dim, classes_emb_dim=class_dim),
                        Residual(PreNorm(dim_in, LinearAttention(dim_in))), # attention layer, PreNorm normalizes input before attention, Residual adds skip connection
                        Downsample(dim_in, dim_out) # usually halves spatial resolution and maps channels from dim_in -> dim_out
                        if not is_last
                        else nn.Conv2d(dim_in, dim_out, 3, padding=1), # if last layer, just use a conv layer without downsampling
                    ]
                )
            )

        mid_dim = dims[-1] # the bottom-most dimension in the U-Net
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim, classes_emb_dim=class_dim)
        self.mid_attn = Residual(PreNorm(mid_dim, Attention(mid_dim))) # unets only do full attention at the bottleneck to save computation
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim, classes_emb_dim=class_dim)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)

            self.ups.append(
                nn.ModuleList(
                    [
                        block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim, classes_emb_dim=class_dim),
                        block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim, classes_emb_dim=class_dim),
                        Residual(PreNorm(dim_out, LinearAttention(dim_out))),
                        Upsample(dim_out, dim_in)
                        if not is_last
                        else nn.Conv2d(dim_out, dim_in, 3, padding=1),
                    ]
                )
            )

        self.out_dim = default(out_dim, channels)

        self.final_res_block = block_klass(dim * 2, dim, time_emb_dim=time_dim, classes_emb_dim=class_dim)
        self.final_conv = nn.Conv2d(dim, self.out_dim, 1)

    def forward(self, x, time, p_uncond = None, class_labels=None): # x: input image tensor of shape (B, C, H, W), time: tensor of timesteps of shape (B,), class_labels: tensor of class indices of shape (B,)

        x = self.init_conv(x) # initial conv to increase channel dimension
        r = x.clone() # residual connection from the input of the U-Net to the output

        t = self.time_mlp(time) # process time embeddings through MLP to get (B, time_dim), convert scalar timesteps to high-dimensional embeddings

        # TODO: Implement the class conditioning. Keep in mind that
        #  - for each element in the batch, the class embedding is replaced with the null token with a certain probability during training
        #  - during testing, you need to have control over whether the conditioning is applied or not
        #  - analogously to the time embedding, the class embedding is provided in every ResNet block as additional conditioning
        if self.class_free_guidance: # for classifier-free guidance will class labels be provided always?
            batch_size = x.shape[0]
            device = x.device

            labels = class_labels.to(device=device, dtype=torch.long)
            c_embd = self.class_emb(labels)  # (B, dim)

            p_uncond = default(p_uncond, self.p_uncond) # either 0 or 1 during sampling and self.p_uncond during training
            # Randomly replace some class embeddings with the null token for classifier-free guidance
            if self.p_uncond > 0: # with rand the number is between 0 and 1
                mask = torch.rand(batch_size, device=device) < float(self.p_uncond)  # (B,), With probability p_uncond -> treat it as unconditional (ignore class label).
                c_embd = c_embd.clone()
                c_embd[mask] = self.null_class_emb  # Replace with null token where mask is True
            c = self.class_mlp(c_embd)  # (B, class_dim)
        else:
            c = None

        h = [] # list to store intermediate feature maps for skip connections

        for block1, block2, attn, downsample in self.downs: # go through each downsampling layer
            x = block1(x, t, c) # first ResNet block with time and class embedding
            h.append(x) # store intermediate feature map for skip connection

            x = block2(x, t, c) # second ResNet block with time and class embedding
            x = attn(x) # linear attention layer
            h.append(x) # store intermediate feature map for skip connection

            x = downsample(x) # downsample spatially

        x = self.mid_block1(x, t, c) # first ResNet block at the bottleneck
        x = self.mid_attn(x) # full attention at the bottleneck
        x = self.mid_block2(x, t, c) # second ResNet block at the bottleneck

        for block1, block2, attn, upsample in self.ups: # go through each upsampling layer
            x = torch.cat((x, h.pop()), dim=1) # Pop the most-recent saved activation from h and concatenate it with the current decoder feature x along the channel dimension.
            x = block1(x, t, c)  # first ResNet block in the upsampling path
            # Example: if x is (B, 64, 64, 64) and h.pop() is (B, 128, 64, 64), the result is (B, 192, 64, 64).
            x = torch.cat((x, h.pop()), dim=1) # Pop the most-recent saved activation from h and concatenate it with the current decoder feature x along the channel dimension.
            x = block2(x, t, c)  # second ResNet block in the upsampling path
            x = attn(x) # linear attention layer

            x = upsample(x) # upsample spatially

        x = torch.cat((x, r), dim=1) # concatenate with the initial residual connection

        x = self.final_res_block(x, t, c) # final ResNet block
        return self.final_conv(x) # final conv to map back to output channels, returns (B, out_dim, H, W), which is noise prediction

    # used only during sampling 
    def predict(self, x, t, guidance_factor,class_labels=None, **kwargs): # guidance_factor: scales the influence of the conditional prediction during sampling
        '''
        Formula:
        guidance_weighted_noise = (1 + guidance_factor) * predicted_noise_cond - guidance_factor * predicted_noise_uncond
        where:
        - predicted_noise_cond: model's prediction with class conditioning
        - predicted_noise_uncond: model's prediction without class conditioning
        𝑔uidance_factor: controls the strength of the class conditioning during sampling
        '''
        batch_size = x.shape[0]

        if self.class_free_guidance: # if class-free guidance is enabled
            # class_labels = default(class_labels,  torch.randint(0, self.num_classes, (10,), device=x.device)) # ensure class_labels are provided, 10 images are generated at a time during sampling
            class_labels = default(class_labels,torch.arange(self.num_classes, device=x.device))
            kwargs = {**kwargs, "class_labels": class_labels} # add class_labels to kwargs for forward method
            predicted_noise_cond = self.forward(x, t, p_uncond = 0.,**kwargs) # get conditional prediction with class conditioning
            # p_uncond = 0. to ensure class conditioning is used during this forward pass
            if guidance_factor == 0:
                return predicted_noise_cond # if no guidance, return conditional prediction directly
            # p_uncond = 1. to ensure no class conditioning is used during this forward pass
            predicted_noise_uncond = self.forward(x, t, p_uncond = 1., **kwargs) # get unconditional prediction without class conditioning
            guidance_weighted_noise = (1 + guidance_factor)*predicted_noise_cond - guidance_factor*predicted_noise_uncond # combine predictions for classifier-free guidance
            return guidance_weighted_noise # return the combined prediction
        else:
            return self.forward(x, t, **kwargs) # if no class-free guidance, just return the standard forward prediction
