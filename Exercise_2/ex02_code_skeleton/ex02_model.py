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
        device = time.device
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
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(
            lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads), qkv
        )
        q = q * self.scale

        sim = einsum("b h d i, b h d j -> b h i j", q, k)
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        attn = sim.softmax(dim=-1)

        out = einsum("b h i j, b h d j -> b h i d", attn, v)
        out = rearrange(out, "b h (x y) d -> b (h d) x y", x=h, y=w)
        return self.to_out(out)


# Linear attention variant, scales linear with sequence length
# Shen et al.: https://arxiv.org/abs/1812.01243
# https://github.com/lucidrains/linear-attention-transformer
class LinearAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head**-0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)

        self.to_out = nn.Sequential(nn.Conv2d(hidden_dim, dim, 1),
                                    nn.GroupNorm(1, dim))

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(
            lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads), qkv
        )

        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)

        q = q * self.scale
        context = torch.einsum("b h d n, b h e n -> b h d e", k, v)

        out = torch.einsum("b h d e, b h d n -> b h e n", context, q)
        out = rearrange(out, "b h c (x y) -> b (h c) x y", h=self.heads, x=h, y=w)
        return self.to_out(out)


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
        dim,
        init_dim=None,
        out_dim=None,
        dim_mults=(1, 2, 4, 8),
        channels=3,
        resnet_block_groups=4,
        class_free_guidance=False,  # TODO: Incorporate in your code
        p_uncond=0.2,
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
        self.init_conv = nn.Conv2d(input_channels, init_dim, 1, padding=0)  # changed to 1 and 0 from 7,3

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        block_klass = partial(ResnetBlock, groups=resnet_block_groups)

        # time embeddings
        time_dim = dim * 4

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        # TODO: Implement a class embedder for the conditional part of the classifier-free guidance & define a default
        if exists(self.num_classes) and self.num_classes > 0: # Use same dimensionality as time embeddings by default
            class_emb_dim = time_dim
            self.class_emb = nn.Embedding(self.num_classes, class_emb_dim)
            # initialize embedding weights (default init is fine); nothing else required
        else:
            class_emb_dim = None
            self.class_emb = None
        self.class_emb_dim = class_emb_dim


        # layers
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)

        # TODO: Adapt all blocks accordingly such that they can accommodate a class embedding as well
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            self.downs.append(
                nn.ModuleList(
                    [
                        block_klass(dim_in, dim_in, time_emb_dim=time_dim, classes_emb_dim=class_emb_dim),
                        block_klass(dim_in, dim_in, time_emb_dim=time_dim, classes_emb_dim=class_emb_dim),
                        Residual(PreNorm(dim_in, LinearAttention(dim_in))),
                        Downsample(dim_in, dim_out)
                        if not is_last
                        else nn.Conv2d(dim_in, dim_out, 3, padding=1),
                    ]
                )
            )

        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim, classes_emb_dim=class_emb_dim)
        self.mid_attn = Residual(PreNorm(mid_dim, Attention(mid_dim)))
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim, classes_emb_dim=class_emb_dim)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)

            self.ups.append(
                nn.ModuleList(
                    [
                        block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim, classes_emb_dim=class_emb_dim),
                        block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim, classes_emb_dim=class_emb_dim),
                        Residual(PreNorm(dim_out, LinearAttention(dim_out))),
                        Upsample(dim_out, dim_in)
                        if not is_last
                        else nn.Conv2d(dim_out, dim_in, 3, padding=1),
                    ]
                )
            )

        self.out_dim = default(out_dim, channels)

        self.final_res_block = block_klass(dim * 2, dim, time_emb_dim=time_dim, classes_emb_dim=class_emb_dim)
        self.final_conv = nn.Conv2d(dim, self.out_dim, 1)

    def forward(self, x, time, y=None):

        x = self.init_conv(x)
        r = x.clone()

        t = self.time_mlp(time) # compute time embedding

        # TODO: Implement the class conditioning. Keep in mind that
        #  - for each element in the batch, the class embedding is replaced with the null token with a certain probability during training
        #  - during testing, you need to have control over whether the conditioning is applied or not
        #  - analogously to the time embedding, the class embedding is provided in every ResNet block as additional conditioning
        # class_emb = None
        # if exists(self.class_emb) and exists(y):
        #     # ensure long and on same device
        #     y = y.long().to(next(self.class_emb.parameters()).device)
        #     class_emb = self.class_emb(y)  # (B, class_emb_dim)
        #
        #     # classifier-free guidance: randomly drop conditioning during training by zeroing embeddings
        #     if self.training and (self.p_uncond is not None) and (self.p_uncond > 0.0):
        #         # create mask of positions to drop
        #         mask = torch.rand(y.shape[0], device=y.device) < float(self.p_uncond)
        #         if mask.any():
        #             class_emb = class_emb.clone()
        #             class_emb[mask] = 0.0  # null token = zero vector
        # else:
        #     # either no class embedding defined or y is None: leave class_emb as None
        #     class_emb = None
        class_emb = None
        class_emb = None
        if getattr(self, "class_emb", None) is not None:
            # If labels provided, use them
            if y is not None:
                y = y.long().to(self.class_emb.weight.device)
                class_emb = self.class_emb(y)  # (B, class_emb_dim)

                # classifier-free guidance: randomly drop conditioning during training by zeroing embeddings
                if self.training and (self.p_uncond is not None) and (self.p_uncond > 0.0):
                    mask = torch.rand(class_emb.size(0), device=class_emb.device) < float(self.p_uncond)
                    if mask.any():
                        class_emb = class_emb.clone()
                        class_emb[mask] = 0.0
            else:
                # No labels were provided, but model has class embeddings.
                # Provide a zero vector with correct shape/device/dtype so the conditioning MLP always sees the same width.
                batch_size = x.shape[0]
                emb_dim = self.class_emb.embedding_dim
                device = next(self.parameters()).device
                dtype = next(self.parameters()).dtype
                class_emb = torch.zeros((batch_size, emb_dim), device=device, dtype=dtype)
        else:
            class_emb = None


        h = []

        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t, class_emb)
            h.append(x)

            x = block2(x, t, class_emb)
            x = attn(x)
            h.append(x)

            x = downsample(x)

        x = self.mid_block1(x, t, class_emb)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t, class_emb)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t, class_emb)

            x = torch.cat((x, h.pop()), dim=1)
            x = block2(x, t, class_emb)
            x = attn(x)

            x = upsample(x)

        x = torch.cat((x, r), dim=1)

        x = self.final_res_block(x, t, class_emb)
        return self.final_conv(x)
