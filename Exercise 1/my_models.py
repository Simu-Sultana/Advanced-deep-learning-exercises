import torch
from torch import nn, einsum
import torch.nn.functional as F

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

import math

# ViT
def pair(t):
    return t if isinstance(t, tuple) else (t, t)

# ViT & CrossViT
# PreNorm class for layer normalization before passing the input to another function (fn)
class PreNorm(nn.Module):    
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn # here the attention or feedforward object is passed
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

# ViT & CrossViT
# FeedForward class for a feed forward neural network consisting of 2 linear layers, 
# where the first has a GELU activation followed by dropout, then the next linear layer
# followed again by dropout
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

# ViT & CrossViT
# Attention class for multi-head self-attention mechanism with softmax and dropout
class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        # set heads and scale (=sqrt(dim_head))
        # TODO
        self.heads = heads
        self.scale =  dim_head ** -0.5 # or 1 / math.sqrt(dim_head)
        # we need softmax layer and dropout
        # TODO
        self.softmax = nn.Softmax(dim = -1) # along the last dimension, which usually will be rows of the attention score matrix - along query vector and across all key vectors
        self.dropout = nn.Dropout(dropout) # dropout randomly sets some attention weights to zero during training (with probability dropout, e.g., 0.1)
        # as well as the q linear layer
        # TODO
        total_head_dim = dim_head * heads
        self.q = nn.Linear(dim, total_head_dim, bias = False) # Linear (fully connected) transformation that produces the query vectors
        # and the k/v linear layer (can be realized as one single linear layer
        # or as two individual ones)
        # TODO
        self.k = nn.Linear(dim, total_head_dim, bias = False)
        self.v = nn.Linear(dim, total_head_dim, bias = False)
        # and the output linear layer followed by dropout
        # TODO
        # self.out = nn.Linear(dim_head * heads, dim) # Linear layer that combines the outputs from all attention heads back into the original embedding dimension
        # # self.dropout = nn.Dropout(dropout), no need to redefine
        self.out = nn.Sequential(
                nn.Linear(total_head_dim, dim),
                nn.Dropout(dropout)
        )

    def forward(self, x, context = None, kv_include_self = False):
        # now compute the attention/cross-attention
        # in cross attention: x = class token, context = token embeddings
        # don't forget the dropout after the attention 
        # and before the multiplication w. 'v'
        # the output should be in the shape 'b n (h d)'
        b, n, _, h = *x.shape, self.heads # batch size, number of tokens, embedding dimension, number of heads
        if context is None: # If context is provided, it’s cross-attention (Q from x, K and V from context).
            context = x # If context=None, this is self-attention (Q, K, and V all from x).

        if kv_include_self: # Including self tokens refine the representation of the class token by allowing it to attend to itself as well as other tokens.
            # cross attention requires CLS token includes itself as key / value
            context = torch.cat((x, context), dim = 1) 
        
        # TODO: attention
        # Compute queries, keys, and values from input x and context depending on whether it's self-attention or cross-attention
        q = self.q(x) # class token with cross ViT, or all tokens with ViT
        k = self.k(context) # small or large patch tokens with cross ViT, or all tokens with ViT
        v = self.v(context) # small or large patch tokens with cross ViT, or all tokens with ViT

        # compute attention head by head in parallel, for that we need to reshape q, k, v appropriately; so that each head operates independently.
        # .view(), you're just reorganizing the same elements into a new shape.
        q = rearrange(q, 'b n (h d) -> b h n d', h=h) # or q = q.view(b, n, h, -1).transpose(1, 2)  # (b, h, n, dim_head)
        k = rearrange(k, 'b n (h d) -> b h n d', h=h) # or k = k.view(b, context.size(1), h, -1).transpose(1, 2) # (b, h, context_len, dim_head)
        v = rearrange(v, 'b n (h d) -> b h n d', h=h) # or v = v.view(b, context.size(1), h, -1).transpose(1, 2) # (b, h, context_len, dim_head)

        # compute scaled dot-product attention
        attn_scores = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale # or (q @ k.transpose(-2, -1)) * self.scale
        attn_weights = self.softmax(attn_scores)
        attn_weights = self.dropout(attn_weights) #  apply dropout to attention weights

        out = einsum('b h i j, b h j d -> b h i d', attn_weights, v) # or (attn_weights @ v)  # (b, h, n, dim_head)
        # out = out.view(b,n,-1)  # (b, n, h * dim_head) # reshape back to (b, n, h * dim_head)
        out = rearrange(out, 'b h n d -> b n (h d)') # or out.transpose(1, 2).contiguous().view(b, n, -1)  # (b, n, h * dim_head) # You need to transpose back from (b, h, n, dim_head) to (b, n, h, dim_head) before reshaping to (b, n, h * dim_head).
        out = self.out(out)  # (b, n, dim) and apply output linear layer followed by dropout

        return out # output shape same as input x: (batch_size, num_tokens, dim), attention preserves the feature dimension(dim)


# ViT & CrossViT
class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.layers = nn.ModuleList([]) # This creates an empty container to hold the Transformer encoder blocks.
        for _ in range(depth): # number of encoders
            self.layers.append(nn.ModuleList([ # special container that holds a list of submodules (layers)
                PreNorm(dim, Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout)), # attention block, # ← Prenorm and attention object created here, then stores the resulting object in self.layers.
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout = dropout)) # feedforward block
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x # ← Attention called here (with residual connection), here the forward method of the PreNorm class is called, which in turn calls the forward method of the Attention class.
            x = ff(x) + x # ← FeedForward called here (with residual connection), here the forward method of the PreNorm class is called, which in turn calls the forward method of the FeedForward class.
        return x

# CrossViT
# projecting CLS tokens, in the case that small and large patch tokens have different dimensions
class ProjectInOut(nn.Module):
    """
    Adapter class that embeds a callable (layer) and handles mismatching dimensions
    """
    def __init__(self, dim_outer, dim_inner, fn):
        """
        Args:
            dim_outer (int): Input (and output) dimension. the feature size of the tensor you will pass into this wrapper and also the size you want back out. Example: if the CLS token in the large branch is 128-d, then dim_outer = 128
            dim_inner (int): Intermediate dimension (expected by fn). the feature size that fn expects. Example: if fn was trained/defined for the small branch with 64-d tokens, dim_inner = 64.
            fn (callable): A callable object (like a layer).
        """
        super().__init__()
        self.fn = fn
        need_projection = dim_outer != dim_inner
        self.project_in = nn.Linear(dim_outer, dim_inner) if need_projection else nn.Identity() # linear layer that maps from dim_outer → dim_inner, as inner is the expected input dimension of fn
        self.project_out = nn.Linear(dim_inner, dim_outer) if need_projection else nn.Identity() # linear layer that maps from dim_inner → dim_outer, as outer is the desired output dimension

    def forward(self, x, *args, **kwargs):
        """
        Args:
            *args, **kwargs: to be passed on to fn

        Notes:
            - after calling fn, the tensor has to be projected back into it's original shape   
            - fn(W_in) * W_out
        """
        # TODO
        x = self.project_in(x) # project into inner dimension, small CLS token to large dimension and vice versa
        x = self.fn(x, *args, **kwargs) # call the function/layer
        x = self.project_out(x) # project back to outer dimension
        return x

# CrossViT
# cross attention transformer
class CrossTransformer(nn.Module):
    # This is a special transformer block
    def __init__(self, sm_dim, lg_dim, depth, heads, dim_head, dropout):
        super().__init__()
        self.layers = nn.ModuleList([])
        # TODO: create # depth encoders using ProjectInOut
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                ProjectInOut( # attention between small cls token and large patch tokens
                    dim_outer = sm_dim,
                    dim_inner = lg_dim, # what the attention fn expects the CLS token size to be, so we project small CLS token to large dimension
                    fn = PreNorm(lg_dim,Attention(
                        dim = lg_dim,
                        heads = heads,
                        dim_head = dim_head,
                        dropout = dropout
                    ))
                ),
                ProjectInOut( # attention between large cls token and small patch tokens
                    dim_outer = lg_dim,
                    dim_inner = sm_dim, # what the attention fn expects the CLS token size to be, so we project large CLS token to small dimension
                    fn = PreNorm(sm_dim, Attention(
                        dim = sm_dim,
                        heads = heads,
                        dim_head = dim_head,
                        dropout = dropout
                    ))
                )
            ]))
        # Note: no positional FFN here 

    def forward(self, sm_tokens, lg_tokens):
        (sm_cls, sm_patch_tokens), (lg_cls, lg_patch_tokens) = map(lambda t: (t[:, :1], t[:, 1:]), (sm_tokens, lg_tokens))

        # Forward pass through the layers, 
        # cross attend to 
        # 1. small cls token to large patches and
        # 2. large cls token to small patches
        # TODO
        for sm_proj_attn, lg_proj_attn in self.layers:
            sm_cls = sm_proj_attn(sm_cls, context = lg_patch_tokens, kv_include_self = True) + sm_cls # cross attention from small cls token to large patch tokens (including large cls token as key/value)
            lg_cls = lg_proj_attn(lg_cls, context = sm_patch_tokens, kv_include_self = True) + lg_cls # cross attention from large cls token to small patch tokens (including small cls token as key/value)
        # finally concat sm/lg cls tokens with patch tokens 
        # TODO
        sm_tokens = torch.cat((sm_cls, sm_patch_tokens), dim = 1) # concat updated small cls token with small patch tokens, shape = (B, num_small_patches + 1, sm_dim)
        lg_tokens = torch.cat((lg_cls, lg_patch_tokens), dim = 1) # concat updated large cls token with large patch tokens, shape = (B, num_large_patches + 1, lg_dim)

        return sm_tokens, lg_tokens

# CrossViT
# multi-scale encoder
class MultiScaleEncoder(nn.Module):
    def __init__(
        self,
        *,
        depth,
        sm_dim,
        lg_dim,
        sm_enc_params,
        lg_enc_params,
        cross_attn_heads,
        cross_attn_depth,
        cross_attn_dim_head = 64,
        dropout = 0.
    ):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                # 2 transformer branches, one for small, one for large patchs
                Transformer(sm_dim, **sm_enc_params, dropout = dropout), # small patch transformer-encoder
                Transformer(lg_dim, **lg_enc_params, dropout = dropout), # large patch transformer-encoder
                # + 1 cross transformer block
                CrossTransformer(
                    sm_dim = sm_dim,
                    lg_dim = lg_dim,
                    depth = cross_attn_depth, # number of cross attention layers
                    heads = cross_attn_heads, # number of attention heads
                    dim_head = cross_attn_dim_head, # dimension of each attention head
                    dropout = dropout
                )
            ]))

    def forward(self, sm_tokens, lg_tokens):
        # forward through the transformer encoders and cross attention block
        for sm_attn, lg_attn, cross_attn in self.layers: # for each layer in multi-scale encoder
            sm_tokens = sm_attn(sm_tokens) # passing the small tokens through their transformer
            lg_tokens = lg_attn(lg_tokens) # passing the large tokens through their transformer
            sm_tokens, lg_tokens = cross_attn(sm_tokens, lg_tokens) # cross attention between small and large tokens
        return sm_tokens, lg_tokens

# CrossViT (could actually also be used in ViT)
# helper function that makes the embedding from patches
# have a look at the image embedding in ViT
class ImageEmbedder(nn.Module):
    def __init__(
        self,
        *,
        dim,
        image_size,
        patch_size,
        dropout = 0.
    ):
        super().__init__()
        assert image_size % patch_size == 0, 'Image dimensions must be divisible by the patch size.'
        num_patches = (image_size // patch_size) ** 2
        patch_dim = 3 * patch_size ** 2 # assuming 3 channels (RGB)

        # create layer that re-arranges the image patches
        # and embeds them with layer norm + linear projection + layer norm
        self.to_patch_embedding = nn.Sequential(
        # TODO 
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_size, p2 = patch_size), # rearrange image into patches
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )
        # create/initialize #dim-dimensional positional embedding (will be learned)
        # TODO
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim)) # +1 is for the class token
        # create #dim cls tokens (for each patch embedding)
        # TODO
        self.cls_token = nn.Parameter(torch.randn(1,1,dim)) # (1, 1, dim)
        # create dropput layer
        self.dropout = nn.Dropout(dropout)

    def forward(self, img):
        # forward through patch embedding layer
        x = self.to_patch_embedding(img) # (batch_size, num_patches, dim)
        b, n, _ = x.shape # batch size, number of patches, embedding dimension

        # concat class tokens
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b = b) # repeat for each batch
        x = torch.cat((cls_tokens, x), dim=1) # add cls token as the first row

        # and add positional embedding
        x += self.pos_embedding[:, :(n + 1)] # elementwise addition
        return self.dropout(x)


# normal ViT
class ViT(nn.Module): # dim_head = the dimensionality of each individual attention head in the multi-head attention mechanism.
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, pool = 'cls', channels = 3, dim_head = 64, dropout = 0., emb_dropout = 0.):
        super().__init__()
        image_height, image_width = pair(image_size) # 32,32
        patch_height, patch_width = pair(patch_size) # 8,8

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches = (image_height // patch_height) * (image_width // patch_width) # Number of patches = (H / P) * (W / P) # 32/8 * 32/8 = 16
        patch_dim = channels * patch_height * patch_width # Dimension of flattened each patch = C * P_H * P_W
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'  # how to aggregate sequence tokens for classification.

        # initialize patch embedding
        # patch_dim is the number of raw pixel values in a single flattened patch, patch_dim = 3 * 8 * 8 = 192
        self.to_patch_embedding = nn.Sequential( # (h w) represents the total number of patches per image.
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_height, p2 = patch_width), # b = batch size, c = channels, h = number of patches along height, w = number of patches along width, p1 = patch height, p2 = patch width; output shape = (batch_size, num_patches, patch_dim)
            nn.LayerNorm(patch_dim), # Normalizes each patch vector of length 192 independently to have: mean ≈ 0, variance ≈ 1, This stabilizes training and prevents scale differences across patches.
            nn.Linear(patch_dim, dim), # Linear projection from patch_dim (192) to dim (64), Each patch is now represented as a 64-dimensional embedding vector.
            nn.LayerNorm(dim),
        ) # Output shape = (batch_size, num_patches, dim), uses a fully connected layer to map each patch to a dim-dimensional embedding.

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim)) # +1 is for the class token, Registers itself as a learnable parameter inside your model, (1, 17, 64)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim)) # (1, 1, 64), A unique token that serves as a summary representation for classification.
        self.dropout = nn.Dropout(emb_dropout) # Randomly sets some embedding values to zero during training (with probability emb_dropout, e.g., 0.1)

        # create transformer blocks
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout) #  calls the Transformer class

        self.pool = pool
        self.to_latent = nn.Identity() # just passes the selected vector through unchanged

        # create mlp head (layer norm + linear layer)
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim), # represents the class token
            nn.Linear(dim, num_classes) # Passes it through a fully connected layer to predict the final class.
        )

    def forward(self, img):
        # patch embedding
        x = self.to_patch_embedding(img) # (1, 16, 64)
        b, n, _ = x.shape # batch size, number of patches,

        # concat class token
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b = b) # Repeats for each batch
        x = torch.cat((cls_tokens, x), dim=1) # x shape = [1, 17, 64], , adds cls token as the first row
        # add positional embedding
        x += self.pos_embedding[:, :(n + 1)] # self.pos_embedding[:, 0 : 17, :], elementwise addition
        # apply dropout
        x = self.dropout(x)

        # forward through the transformer blocks
        x = self.transformer(x)

        # decide if x is the mean of the embedding 
        # or the class token
        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0] # class token for all batches

        # transfer via an identity layer the cls tokens or the mean
        # to a latent space, which can then be used as input
        # to the mlp head
        x = self.to_latent(x)
        return self.mlp_head(x)


# CrossViT
class CrossViT(nn.Module):
    def __init__(
        self,
        *,
        image_size,
        num_classes,
        sm_dim,
        lg_dim,
        sm_patch_size = 12,
        sm_enc_depth = 1,
        sm_enc_heads = 8,
        sm_enc_mlp_dim = 2048,
        sm_enc_dim_head = 64,
        lg_patch_size = 16,
        lg_enc_depth = 4,
        lg_enc_heads = 8,
        lg_enc_mlp_dim = 2048,
        lg_enc_dim_head = 64,
        cross_attn_depth = 2,
        cross_attn_heads = 8,
        cross_attn_dim_head = 64,
        depth = 3,
        dropout = 0.1,
        emb_dropout = 0.1
    ):
        super().__init__()
        # create ImageEmbedder for small and large patches
        # TODO
        self.sm_image_embedder = ImageEmbedder( # has the patch embedding + positional embedding + cls token + dropout
            dim = sm_dim,
            image_size = image_size,
            patch_size = sm_patch_size,
            dropout = emb_dropout
        )
        self.lg_image_embedder = ImageEmbedder( # has the patch embedding + positional embedding + cls token + dropout
            dim = lg_dim,
            image_size = image_size,
            patch_size = lg_patch_size,
            dropout = emb_dropout
        )

        # create MultiScaleEncoder
        self.multi_scale_encoder = MultiScaleEncoder(
            depth = depth,
            sm_dim = sm_dim,
            lg_dim = lg_dim,
            cross_attn_heads = cross_attn_heads,
            cross_attn_dim_head = cross_attn_dim_head,
            cross_attn_depth = cross_attn_depth,
            sm_enc_params = dict(
                depth = sm_enc_depth,
                heads = sm_enc_heads,
                mlp_dim = sm_enc_mlp_dim,
                dim_head = sm_enc_dim_head
            ),
            lg_enc_params = dict(
                depth = lg_enc_depth,
                heads = lg_enc_heads,
                mlp_dim = lg_enc_mlp_dim,
                dim_head = lg_enc_dim_head
            ),
            dropout = dropout
        )

        # create mlp heads for small and large patches
        self.sm_mlp_head = nn.Sequential(nn.LayerNorm(sm_dim), nn.Linear(sm_dim, num_classes))
        self.lg_mlp_head = nn.Sequential(nn.LayerNorm(lg_dim), nn.Linear(lg_dim, num_classes))

    def forward(self, img):
        # apply image embedders
        # TODO
        sm_tokens = self.sm_image_embedder(img) # (B, num_patches + 1, sm_dim) = (B, 17, 64)
        lg_tokens = self.lg_image_embedder(img) # (B, num_patches + 1, lg_dim) = (B, 5, 128)

        # and the multi-scale encoder
        # TODO
        sm_tokens, lg_tokens = self.multi_scale_encoder(sm_tokens, lg_tokens) # passing both small and large tokens through the multi-scale encoder and returning the updated tokens

        # call the mlp heads w. the class tokens 
        # TODO
        sm_logits = self.sm_mlp_head(sm_tokens[:, 0]) # (B, class_token) -> (B, num_classes)
        lg_logits = self.lg_mlp_head(lg_tokens[:, 0]) # (B, class_token) -> (B, num_classes)

        return sm_logits + lg_logits


if __name__ == "__main__":
    x = torch.randn(16, 3, 32, 32)
    # dim = embedding dimension
    # depth = number of transformer encoder blocks
    # heads = number of attention heads, The model splits the embedding (dim=64) into 8 heads → each head works with 8-dimensional subspaces (64 / 8 = 8).
    # mlp_dim = dimension of the hidden layer in the feed-forward network, After self-attention, the embedding passes through a 2-layer MLP: 64→128→64
    # dropout = dropout rate
    # emb_dropout = dropout rate for the embedding layer, The dropout rate applied to patch + position embeddings before entering the Transformer.
    vit = ViT(image_size = 32, patch_size = 8, num_classes = 10, dim = 64, depth = 2, heads = 8, mlp_dim = 128, dropout = 0.1, emb_dropout = 0.1) # number of patches = (32/8)*(32/8) = 16
    cvit = CrossViT(image_size = 32, num_classes = 10, sm_dim = 64, lg_dim = 128, sm_patch_size = 8,
                    sm_enc_depth = 2, sm_enc_heads = 8, sm_enc_mlp_dim = 128, sm_enc_dim_head = 64,
                    lg_patch_size = 16, lg_enc_depth = 2, lg_enc_heads = 8, lg_enc_mlp_dim = 128,
                    lg_enc_dim_head = 64, cross_attn_depth = 2, cross_attn_heads = 8, cross_attn_dim_head = 64,
                    depth = 3, dropout = 0.1, emb_dropout = 0.1)
    print(vit(x).shape)
    print(cvit(x).shape)

'''
Input X (batch, tokens, 64)

'''