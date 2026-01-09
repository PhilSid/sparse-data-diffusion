import math
from pathlib import Path
from functools import partial
from multiprocessing import cpu_count

import torch
from torch import nn, einsum
from torch.special import expm1
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from torch.optim import Adam
from torchvision import transforms as T, utils

from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange

from PIL import Image
from tqdm.auto import tqdm
from ema_pytorch import EMA

from accelerate import Accelerator
import os
import scanpy as sc
import anndata as ad
import numpy as np
import json

# constants

BITS = 8

# helpers functions


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


def cycle(dl):
    while True:
        for data in dl:
            yield data


def has_int_squareroot(num):
    return (math.sqrt(num) ** 2) == num


def get_classification_error(target, logits):
    pred = torch.sign(logits)
    error = target != pred
    return error.float().mean()


def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr


def convert_image_to(pil_img_type, image):
    if image.mode != pil_img_type:
        return image.convert(pil_img_type)
    return image

# small helper modules


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x


def Upsample(dim, dim_out=None):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.Conv2d(dim, default(dim_out, dim), 3, padding=1)
    )


def Downsample(dim, dim_out=None):
    return nn.Conv2d(dim, default(dim_out, dim), 4, 2, 1)


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        var = torch.var(x, dim=1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) * (var + eps).rsqrt() * self.g


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = LayerNorm(dim)

    def forward(self, x):
        x = self.norm(x)
        return self.fn(x)

# positional embeds


class LearnedSinusoidalPosEmb(nn.Module):
    """ following @crowsonkb 's lead with learned sinusoidal pos emb """
    """ https://github.com/crowsonkb/v-diffusion-jax/blob/master/diffusion/models/danbooru_128.py#L8 """

    def __init__(self, dim):
        super().__init__()
        assert (dim % 2) == 0
        half_dim = dim // 2
        self.weights = nn.Parameter(torch.randn(half_dim))

    def forward(self, x):
        x = rearrange(x, 'b -> b 1')
        freqs = x * rearrange(self.weights, 'd -> 1 d') * 2 * math.pi
        fouriered = torch.cat((freqs.sin(), freqs.cos()), dim=-1)
        fouriered = torch.cat((x, fouriered), dim=-1)
        return fouriered

# building block modules


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=1):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        x = self.act(x)
        return x


class ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim=None, groups=1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, dim_out * 2)
        ) if exists(time_emb_dim) else None

        self.block1 = Block(dim, dim_out, groups=groups)
        self.block2 = Block(dim_out, dim_out, groups=groups)
        self.res_conv = nn.Conv2d(
            dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):

        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, 'b c -> b c 1 1')
            scale_shift = time_emb.chunk(2, dim=1)

        h = self.block1(x, scale_shift=scale_shift)

        h = self.block2(h)

        return h + self.res_conv(x)


class LinearAttention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)

        self.to_out = nn.Sequential(
            nn.Conv2d(hidden_dim, dim, 1),
            LayerNorm(dim)
        )

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(
            t, 'b (h c) x y -> b h c (x y)', h=self.heads), qkv)

        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)

        q = q * self.scale
        v = v / (h * w)

        context = torch.einsum('b h d n, b h e n -> b h d e', k, v)

        out = torch.einsum('b h d e, b h d n -> b h e n', context, q)
        out = rearrange(out, 'b h c (x y) -> b (h c) x y',
                        h=self.heads, x=h, y=w)
        return self.to_out(out)


class Attention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=1)
        q, k, v = map(lambda t: rearrange(
            t, 'b (h c) x y -> b h c (x y)', h=self.heads), qkv)

        q = q * self.scale

        sim = einsum('b h d i, b h d j -> b h i j', q, k)
        attn = sim.softmax(dim=-1)
        out = einsum('b h i j, b h d j -> b h i d', attn, v)
        out = rearrange(out, 'b h (x y) d -> b (h d) x y', x=h, y=w)
        return self.to_out(out)

# model


class Unet(nn.Module):
    def __init__(
        self,
        dim,
        init_dim=None,
        dim_mults=(1, 2, 4, 8),
        channels=3,
        bits=BITS,
        resnet_block_groups=8,
        learned_sinusoidal_dim=16,
        with_sparsity_bits=False,
        analog_bits=False
    ):
        super().__init__()

        # determine dimensions
        if analog_bits:
            self.data_channels = channels * bits
        else:
            self.data_channels = channels
        self.channels = self.data_channels

        if with_sparsity_bits:
            self.channels += channels
            self.sparsity_channels = channels
        channels_with_self_cond = self.channels * 2

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv2d(
            channels_with_self_cond, init_dim, 7, padding=3)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        block_klass = partial(ResnetBlock, groups=resnet_block_groups)

        # time embeddings
        time_dim = dim * 4

        sinu_pos_emb = LearnedSinusoidalPosEmb(learned_sinusoidal_dim)
        fourier_dim = learned_sinusoidal_dim + 1

        self.time_mlp = nn.Sequential(
            sinu_pos_emb,
            nn.Linear(fourier_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        # layers

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            self.downs.append(nn.ModuleList([
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                Residual(PreNorm(dim_in, LinearAttention(dim_in))),
                Downsample(dim_in, dim_out) if not is_last else nn.Conv2d(
                    dim_in, dim_out, 3, padding=1)
            ]))

        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)
        self.mid_attn = Residual(PreNorm(mid_dim, Attention(mid_dim)))
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)

            self.ups.append(nn.ModuleList([
                block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                Residual(PreNorm(dim_out, LinearAttention(dim_out))),
                Upsample(dim_out, dim_in) if not is_last else nn.Conv2d(
                    dim_out, dim_in, 3, padding=1)
            ]))

        self.final_res_block = block_klass(dim * 2, dim, time_emb_dim=time_dim)
        self.final_conv = nn.Conv2d(dim, self.channels, 1)

    def forward(self, x, time, x_self_cond=None):

        x_self_cond = default(x_self_cond, lambda: torch.zeros_like(x))
        x = torch.cat((x_self_cond, x), dim=1)

        x = self.init_conv(x)
        r = x.clone()

        t = self.time_mlp(time)

        h = []

        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t)
            h.append(x)

            x = block2(x, t)
            x = attn(x)
            h.append(x)

            x = downsample(x)

        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t)

            x = torch.cat((x, h.pop()), dim=1)
            x = block2(x, t)
            x = attn(x)

            x = upsample(x)

        x = torch.cat((x, r), dim=1)

        x = self.final_res_block(x, t)
        return self.final_conv(x)

    def get_sparsity_dimensions(self):
        return self.sparsity_channels


def timestep_embedding(timesteps, dim, max_period=10000):
    """
    Create sinusoidal timestep embeddings.

    :param timesteps: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0,
                                             end=half, dtype=torch.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat(
            [embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def linear(*args, **kwargs):
    """
    Create a linear module.
    """
    return nn.Linear(*args, **kwargs)


class TimeEmbedding(nn.Module):
    def __init__(self, hidden_dim):
        super(TimeEmbedding, self).__init__()
        self.time_embed = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.hidden_dim = hidden_dim

    def forward(self, t):
        return self.time_embed(timestep_embedding(t, self.hidden_dim).squeeze(1))


class ResidualBlock(nn.Module):
    def __init__(self, in_features, out_features, time_features):
        super(ResidualBlock, self).__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.norm = nn.LayerNorm(out_features)
        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            linear(
                time_features,
                out_features,
            ),
        )
        self.act = nn.SiLU()
        self.drop = nn.Dropout(0)

    def forward(self, x, emb):
        h = self.fc(x)
        h = h + self.emb_layer(emb)
        h = self.norm(h)
        h = self.act(h)
        h = self.drop(h)
        return h


class Cell_Unet(nn.Module):
    def __init__(self, input_dim=1000, hidden_dim=[512, 512, 256, 128], dropout=0.0, with_sparsity_bits=False):
        super(Cell_Unet, self).__init__()
        self.channels = input_dim
        self.data_channels = input_dim
        if with_sparsity_bits:
            self.channels += self.channels
            self.sparsity_dimensions = input_dim

        # for self-conditioning
        channels_with_self_cond = self.channels*2
        self.hidden_dim = hidden_dim

        self.time_embedding = TimeEmbedding(hidden_dim[0])

        # Create layers dynamically
        self.layers = nn.ModuleList()

        self.layers.append(ResidualBlock(
            channels_with_self_cond, hidden_dim[0], hidden_dim[0]))

        for i in range(len(hidden_dim)-1):
            self.layers.append(ResidualBlock(
                hidden_dim[i], hidden_dim[i+1], hidden_dim[0]))

        self.reverse_layers = nn.ModuleList()
        for i in reversed(range(len(hidden_dim)-1)):
            self.reverse_layers.append(ResidualBlock(
                hidden_dim[i+1], hidden_dim[i], hidden_dim[0]))

        self.out1 = nn.Linear(hidden_dim[0], int(hidden_dim[1]*2))
        self.norm_out = nn.LayerNorm(int(hidden_dim[1]*2))
        self.out2 = nn.Linear(int(hidden_dim[1]*2), self.channels, bias=True)

        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x, t, x_self_cond=None):
        x_self_cond = default(x_self_cond, lambda: torch.zeros_like(x))
        x = torch.cat((x_self_cond, x), dim=1)

        emb = self.time_embedding(t)
        x = x.float()

        # Forward pass with history saving
        history = []
        for layer in self.layers:
            x = layer(x, emb)
            history.append(x)

        history.pop()

        # Reverse pass with skip connections
        for layer in self.reverse_layers:
            x = layer(x, emb)
            x = x + history.pop()  # Skip connection

        x = self.out1(x)
        x = self.norm_out(x)
        x = self.act(x)
        x = self.out2(x)
        return x

    def get_sparsity_dimensions(self):
        return self.sparsity_dimensions

# convert to bit representations and back


def decimal_to_bits(x, bits=BITS):
    """ expects image tensor ranging from 0 to 1, outputs bit tensor ranging from -1 to 1 """
    device = x.device

    x = (x * 255).int().clamp(0, 255)

    sbs = 2 ** torch.arange(bits - 1, -1, -1, device=device)
    sbs = rearrange(sbs, 'd -> d 1 1')
    x = rearrange(x, 'b c h w -> b c 1 h w')

    bits = ((x & sbs) != 0).float()
    bits = rearrange(bits, 'b c d h w -> b (c d) h w')
    bits = bits * 2 - 1
    return bits


def bits_to_decimal(x, bits=BITS):
    """ expects bits from -1 to 1, outputs image tensor from 0 to 1 """
    device = x.device

    x = (x > 0).int()
    sbs = 2 ** torch.arange(bits - 1, -1, -1,
                            device=device, dtype=torch.int32)

    sbs = rearrange(sbs, 'd -> d 1 1')
    x = rearrange(x, 'b (c d) h w -> b c d h w', d=bits)
    dec = reduce(x * sbs, 'b c d h w -> b c h w', 'sum')
    return (dec / 255).clamp(0., 1.)

# bit diffusion class


def get_sparsity_bits(x):
    return (x == 0).float() * 2 - 1


def log(t, eps=1e-20):
    return torch.log(t.clamp(min=eps))


def right_pad_dims_to(x, t):
    padding_dims = x.ndim - t.ndim
    if padding_dims <= 0:
        return t
    return t.view(*t.shape, *((1,) * padding_dims))


def beta_linear_log_snr(t):
    return -torch.log(expm1(1e-4 + 10 * (t ** 2)))


def alpha_cosine_log_snr(t, s: float = 0.008):
    # not sure if this accounts for beta being clipped to 0.999 in discrete version
    return -log((torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** -2) - 1, eps=1e-5)


def log_snr_to_alpha_sigma(log_snr):
    return torch.sqrt(torch.sigmoid(log_snr)), torch.sqrt(torch.sigmoid(-log_snr))


class SparseDataDiffusion(nn.Module):
    def __init__(
        self,
        model,
        *,
        image_size,
        timesteps=1000,
        use_ddim=False,
        noise_schedule='cosine',
        time_difference=0.,
        bit_scale=1.,
        with_sparsity_bits=False,
        analog_bits=False,
        input_mode=None
    ):
        super().__init__()
        self.model = model
        self.channels = self.model.channels
        self.data_channels = self.model.data_channels

        self.image_size = image_size

        if noise_schedule == "linear":
            self.log_snr = beta_linear_log_snr
        elif noise_schedule == "cosine":
            self.log_snr = alpha_cosine_log_snr
        else:
            raise ValueError(f'invalid noise schedule {noise_schedule}')

        self.bit_scale = bit_scale

        self.timesteps = timesteps
        self.use_ddim = use_ddim

        self.time_difference = time_difference

        self.with_sparsity_bits = with_sparsity_bits
        self.analog_bits = analog_bits
        self.input_mode = input_mode

    @property
    def device(self):
        return next(self.model.parameters()).device

    def get_sampling_timesteps(self, batch, *, device):
        times = torch.linspace(1., 0., self.timesteps + 1, device=device)
        times = repeat(times, 't -> b t', b=batch)
        times = torch.stack((times[:, :-1], times[:, 1:]), dim=0)
        times = times.unbind(dim=-1)
        return times

    @torch.no_grad()
    def ddpm_sample(self, shape, time_difference=None, log_intermediate=False):
        batch, device = shape[0], self.device

        time_difference = default(time_difference, self.time_difference)

        time_pairs = self.get_sampling_timesteps(batch, device=device)

        img = torch.randn(shape, device=device)

        x_start = None

        for time, time_next in tqdm(time_pairs, desc='sampling loop time step', total=self.timesteps):

            # add the time delay

            time_next = (time_next - time_difference).clamp(min=0.)

            noise_cond = self.log_snr(time)

            # get predicted x0

            x_start = self.model(img, noise_cond, x_start)

            # clip x0

            x_start.clamp_(-self.bit_scale, self.bit_scale)

            # get log(snr)

            log_snr = self.log_snr(time)
            log_snr_next = self.log_snr(time_next)
            log_snr, log_snr_next = map(
                partial(right_pad_dims_to, img), (log_snr, log_snr_next))

            # get alpha sigma of time and next time

            alpha, sigma = log_snr_to_alpha_sigma(log_snr)
            alpha_next, sigma_next = log_snr_to_alpha_sigma(log_snr_next)

            # derive posterior mean and variance

            c = -expm1(log_snr - log_snr_next)

            mean = alpha_next * (img * (1 - c) / alpha +
                                 c * x_start)  # mu_t(x_t,hat(x)_0)
            variance = (sigma_next ** 2) * c  # sigma_t^2
            log_variance = log(variance)

            # get noise
            if self.input_mode == 'image' or self.input_mode == 'calo_image':
                not_last_time = rearrange(time_next > 0, 'b -> b 1 1 1')
            elif self.input_mode == 'scrna':
                not_last_time = rearrange(time_next > 0, 'b -> b 1')

            noise = torch.where(
                not_last_time,
                torch.randn_like(img),
                torch.zeros_like(img)
            )

            img = mean + (0.5 * log_variance).exp() * noise  # img=x_(t-1)
        return self.return_sampled(img), None

    @torch.no_grad()
    def ddim_sample(self, shape, time_difference=None, log_intermediate=False, log_every=10):
        batch, device = shape[0], self.device

        time_difference = default(time_difference, self.time_difference)

        time_pairs = self.get_sampling_timesteps(batch, device=device)

        img = torch.randn(shape, device=device)

        intermediates = [self.return_sampled(img)]
        step = 0

        x_start = None

        for times, times_next in tqdm(time_pairs, desc='sampling loop time step'):

            # add the time delay

            times_next = (times_next - time_difference).clamp(min=0.)

            # get times and noise levels

            log_snr = self.log_snr(times)
            log_snr_next = self.log_snr(times_next)

            padded_log_snr, padded_log_snr_next = map(
                partial(right_pad_dims_to, img), (log_snr, log_snr_next))

            alpha, sigma = log_snr_to_alpha_sigma(padded_log_snr)
            alpha_next, sigma_next = log_snr_to_alpha_sigma(
                padded_log_snr_next)

            # predict x0

            x_start = self.model(img, log_snr, x_start)

            # clip x0

            x_start.clamp_(-self.bit_scale, self.bit_scale)

            # get predicted noise

            pred_noise = (img - alpha * x_start) / sigma.clamp(min=1e-8)

            # calculate x next

            img = x_start * alpha_next + pred_noise * sigma_next

            step += 1
            if log_intermediate and step % log_every == 0:
                intermediates.append(self.return_sampled(img))
        return self.return_sampled(img), intermediates

    @torch.no_grad()
    def return_sampled(self, img):
        if self.analog_bits:
            if self.with_sparsity_bits:
                return bits_to_decimal(img[:, :self.data_channels]), (img[:, self.data_channels:] > 0).float()
            else:
                return bits_to_decimal(img)
        else:
            if self.with_sparsity_bits:
                return ((img[:, :self.data_channels] + 1) / 2), (img[:, self.data_channels:] > 0).float()
            else:
                return ((img[:, :self.data_channels] + 1) / 2)

    @torch.no_grad()
    def sample(self, batch_size=16, log_intermediate=False):
        image_size, channels = self.image_size, self.channels
        sample_fn = self.ddpm_sample if not self.use_ddim else self.ddim_sample
        if self.input_mode == 'image' or self.input_mode == 'calo_image':
            return sample_fn((batch_size, channels, image_size, image_size), log_intermediate=log_intermediate)
        elif self.input_mode == 'scrna':
            return sample_fn((batch_size, channels), log_intermediate=log_intermediate)

    def forward(self, img, *args, **kwargs):
        if self.input_mode == 'image' or self.input_mode == 'calo_image':
            batch, c, h, w, device, img_size, = *img.shape, img.device, self.image_size
            assert h == img_size and w == img_size, f'height and width of image must be {img_size}'
        elif self.input_mode == 'scrna':
            batch, n, device = *img.shape, img.device

        # sample random times

        times = torch.zeros((batch,), device=device).float().uniform_(0, 1.)

        # get sparsity bits from image in (0,1) if required
        if self.with_sparsity_bits:
            sbs = get_sparsity_bits(img) * self.bit_scale

        # convert image to either bit or (-1,1) representation
        if self.analog_bits:
            img = decimal_to_bits(img) * self.bit_scale
        else:
            img = (img * 2) - 1

        # concat image and sparsity bits if required
        if self.with_sparsity_bits:
            img = torch.cat((img, sbs), dim=1)
        # noise sample

        noise = torch.randn_like(img)

        noise_level = self.log_snr(times)
        padded_noise_level = right_pad_dims_to(img, noise_level)
        alpha, sigma = log_snr_to_alpha_sigma(padded_noise_level)

        noised_img = alpha * img + sigma * noise

        # if doing self-conditioning, 50% of the time, predict x_start from current set of times
        # and condition with unet with that
        # this technique will slow down training by 25%, but seems to lower FID significantly

        self_cond = None
        if torch.rand((1)) < 0.5:
            with torch.no_grad():
                self_cond = self.model(noised_img, noise_level).detach_()

        # predict and take gradient step

        pred = self.model(noised_img, noise_level, self_cond)

        if self.with_sparsity_bits:
            return F.mse_loss(pred, img), get_classification_error(img[:, self.model.data_channels:], pred[:, self.model.data_channels:])
        else:
            return F.mse_loss(pred, img)

    def compute_elbo_loss(self, img):

        # Unpack image dimensions according to input_mode
        if self.input_mode in ['image', 'calo_image']:
            batch, c, h, w = img.shape
            device = img.device
            img_size = self.image_size
            assert h == img_size and w == img_size, f"Image height and width must be {img_size}"
        elif self.input_mode == 'scrna':
            batch, n = img.shape
            device = img.device
        else:
            raise ValueError(f"Unsupported input_mode: {self.input_mode}")

        # Apply sparsity bits if required
        if self.with_sparsity_bits:
            sbs = get_sparsity_bits(img) * self.bit_scale

        # Convert image: either to bits or from [0,1] to [-1,1]
        if self.analog_bits:
            img = decimal_to_bits(img) * self.bit_scale
        else:
            img = (img * 2) - 1

        img_shape = img.shape
        sbs_shape = None
        elbo = {"input": torch.zeros(batch, device=device)}

        # Concatenate sparsity bits if using sparsity
        if self.with_sparsity_bits:
            img = torch.cat((img, sbs), dim=1)
            sbs_shape = sbs.shape
            elbo["sparsity_bits"] = torch.zeros(batch, device=device)
            elbo["average"] = torch.zeros(batch, device=device)

        times = torch.linspace(1., 0., self.timesteps + 1, device=device)

        # Loop over diffusion timesteps
        for i in range(self.timesteps):
            t = times[i].repeat(batch)
            t_prev = times[i + 1].repeat(batch)

            log_snr_t = self.log_snr(t)
            log_snr_tp = self.log_snr(t_prev)

            # Right-pad dimensions for broadcasting
            padded_log_snr_t, padded_log_snr_tp = map(
                partial(right_pad_dims_to, img), (log_snr_t, log_snr_tp))
            alpha_t, sigma_t = log_snr_to_alpha_sigma(padded_log_snr_t)
            alpha_tp, sigma_tp = log_snr_to_alpha_sigma(padded_log_snr_tp)

            # Sample noisy image: x_t ~ q(x_t|x_0)
            noise = torch.randn_like(img)
            noised_img = alpha_t * img + sigma_t * noise

            # Predict x0 from x_t using your model
            x_start = self.model(
                noised_img, log_snr_t).clamp(-self.bit_scale, self.bit_scale)

            # Compute the interpolation coefficient
            c = -torch.expm1(padded_log_snr_t - padded_log_snr_tp)

            # derive posterior mean and variance
            mean = alpha_tp * (noised_img * (1 - c) / alpha_t + c * x_start)
            variance = (sigma_tp ** 2) * c
            logvar = torch.log(variance)

            # Compute the true posterior mean using the true image
            true_mean = alpha_tp * (noised_img * (1 - c) / alpha_t + c * img)

            if not self.with_sparsity_bits:
                # Compute KL divergence for this timestep
                kl = 0.5 * (
                    ((true_mean - mean) ** 2) / variance +
                    logvar - 1
                ).flatten(1).sum(dim=1)

                elbo['input'] += kl
            else:
                # Compute KL divergence for this timestep
                kl = 0.5 * (
                    ((true_mean - mean) ** 2) / variance +
                    logvar - 1
                ).flatten(1).sum(dim=1)
                elbo['average'] += kl
                sdims = self.model.get_sparsity_dimensions()
                kl = 0.5 * (
                    ((true_mean[:, :-sdims] - mean[:, :-sdims]) ** 2) / variance +
                    logvar - 1
                ).flatten(1).sum(dim=1)
                elbo['input'] += kl
                kl = 0.5 * (
                    ((true_mean[:, -sdims:] - mean[:, -sdims:]) ** 2) / variance +
                    logvar - 1
                ).flatten(1).sum(dim=1)
                elbo['sparsity_bits'] += kl

            # Save the final x0 prediction (at the last timestep) for the reconstruction term
            if i == self.timesteps - 1:
                final_x0_pred = x_start

        # Final reconstruction loss: typically -log p(x_0|x_1) approximated by MSE
        if not self.with_sparsity_bits:
            recon_loss = F.mse_loss(
                final_x0_pred, img, reduction='none').flatten(1).sum(dim=1)
            elbo['input'] -= recon_loss
        else:
            recon_loss = F.mse_loss(
                final_x0_pred, img, reduction='none').flatten(1).sum(dim=1)
            elbo['average'] -= recon_loss
            sdims = self.model.get_sparsity_dimensions()
            recon_loss = F.mse_loss(
                final_x0_pred[:, :-sdims], img[:, :-sdims], reduction='none').flatten(1).sum(dim=1)
            elbo['input'] -= recon_loss
            recon_loss = F.mse_loss(
                final_x0_pred[:, -sdims:], img[:, -sdims:], reduction='none').flatten(1).sum(dim=1)
            elbo['sparsity_bits'] -= recon_loss
        return elbo, img_shape, sbs_shape


# dataset classes
class ImageDataset(Dataset):
    def __init__(
        self,
        folder,
        image_size,
        exts=['jpg', 'jpeg', 'png', 'tiff', 'JPEG'],
        augment_horizontal_flip=False,
        pil_img_type=None
    ):
        super().__init__()
        self.folder = folder
        self.image_size = image_size
        self.paths = [p for ext in exts for p in Path(
            f'{folder}').glob(f'**/*.{ext}')]
        maybe_convert_fn = partial(convert_image_to, pil_img_type) if exists(
            pil_img_type) else nn.Identity()

        self.transform = T.Compose([
            T.Lambda(maybe_convert_fn),
            T.Resize(image_size),
            T.RandomHorizontalFlip() if augment_horizontal_flip else nn.Identity(),
            T.CenterCrop(image_size),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        img = Image.open(path)
        return self.transform(img)


class CellDataset(Dataset):
    def __init__(
        self,
        path,
        prepr="highly_var"
    ):
        super().__init__()
        adata = sc.read_h5ad(path)
        if prepr == "log_norm":
            sc.pp.filter_genes(adata, min_cells=3)
            sc.pp.filter_cells(adata, min_genes=10)
            adata.var_names_make_unique()
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)
        elif prepr == "highly_var":
            log_adata = sc.pp.log1p(adata, copy=True)
            highly_var_genes = sc.pp.highly_variable_genes(
                log_adata, n_top_genes=1000, inplace=False)
            adata_filtered = adata[:, highly_var_genes['highly_variable']]
            adata = sc.pp.normalize_total(
                adata_filtered, target_sum=1, copy=True)
        self.data = adata.X.toarray()

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        arr = self.data[idx]
        return arr


class CaloImageDataset(Dataset):
    def __init__(
        self,
        path
    ):
        super().__init__()
        data = np.load(path).astype('float32')
        self.data = np.expand_dims(data, axis=1)
        self.max_value = np.max(self.data)

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        arr = self.data[idx]/self.max_value
        return arr

# trainer class


class Trainer(object):
    def __init__(
        self,
        diffusion_model,
        folder,
        *,
        train_batch_size=16,
        gradient_accumulate_every=1,
        augment_horizontal_flip=True,
        train_lr=1e-4,
        train_num_steps=100000,
        ema_update_every=10,
        ema_decay=0.995,
        adam_betas=(0.9, 0.99),
        save_and_sample_every=1000,
        num_samples=25,
        results_folder='./results',
        amp=False,
        mixed_precision_type='fp16',
        split_batches=True,
        pil_img_type=None,
        with_sparsity_bits=False,
        analog_bits=False,
        run=None,
        input_mode=None,
        prepr="highly_var"
    ):
        super().__init__()

        self.analog_bits = analog_bits
        self.accelerator = Accelerator(
            split_batches=split_batches,
            mixed_precision=mixed_precision_type if amp else 'no'
        )

        self.model = diffusion_model

        assert has_int_squareroot(
            num_samples), 'number of samples must have an integer square root'
        self.num_samples = num_samples
        self.save_and_sample_every = save_and_sample_every

        self.batch_size = train_batch_size
        self.gradient_accumulate_every = gradient_accumulate_every

        self.train_num_steps = train_num_steps
        self.image_size = diffusion_model.image_size

        self.input_mode = input_mode
        # dataset and dataloader

        if self.input_mode == 'image':
            self.ds = ImageDataset(folder, self.image_size,
                                   augment_horizontal_flip=augment_horizontal_flip, pil_img_type=pil_img_type)
        elif self.input_mode == 'scrna':
            self.ds = CellDataset(folder, prepr)
        elif self.input_mode == 'calo_image':
            self.ds = CaloImageDataset(folder)
        dl = DataLoader(self.ds, batch_size=train_batch_size,
                        shuffle=True, pin_memory=True)  # , num_workers=cpu_count())

        self.epoch_dl = self.accelerator.prepare(dl)
        self.dl = cycle(self.epoch_dl)

        # optimizer

        self.opt = Adam(diffusion_model.parameters(),
                        lr=train_lr, betas=adam_betas)

        # for logging results in a folder periodically

        if self.accelerator.is_main_process:
            self.ema = EMA(diffusion_model, beta=ema_decay,
                           update_every=ema_update_every)

            self.results_folder = Path(results_folder)
            self.results_folder.mkdir(exist_ok=True)

        # step counter state

        self.step = 0

        # prepare model, dataloader, optimizer with accelerator

        self.model, self.opt = self.accelerator.prepare(self.model, self.opt)

        self.with_sparsity_bits = with_sparsity_bits

        self.run = run

    def save(self, milestone):
        if not self.accelerator.is_local_main_process:
            return

        data = {
            'step': self.step,
            'model': self.accelerator.get_state_dict(self.model),
            'opt': self.opt.state_dict(),
            'ema': self.ema.state_dict(),
            'scaler': self.accelerator.scaler.state_dict() if exists(self.accelerator.scaler) else None
        }

        torch.save(data, str(self.results_folder / f'model-{milestone}.pt'))

    def load(self, milestone):
        data = torch.load(str(
            self.results_folder / f'model-{milestone}.pt'), map_location=torch.device('cpu'))

        model = self.accelerator.unwrap_model(self.model)
        model.load_state_dict(data['model'])

        self.step = data['step']
        self.opt.load_state_dict(data['opt'])
        self.ema.load_state_dict(data['ema'])

        if exists(self.accelerator.scaler) and exists(data['scaler']):
            self.accelerator.scaler.load_state_dict(data['scaler'])

    def train(self):
        accelerator = self.accelerator
        device = accelerator.device

        with tqdm(initial=self.step, total=self.train_num_steps, disable=not accelerator.is_main_process) as pbar:

            while self.step < self.train_num_steps:

                total_loss = 0.
                total_class_err = 0.

                for _ in range(self.gradient_accumulate_every):
                    data = next(self.dl).to(device)
                    with self.accelerator.autocast():
                        if self.model.with_sparsity_bits:
                            loss, class_err = self.model(data)
                            class_err = class_err / self.gradient_accumulate_every
                            total_class_err += class_err.item()
                        else:
                            loss = self.model(data)
                        loss = loss / self.gradient_accumulate_every
                        total_loss += loss.item()

                    self.accelerator.backward(loss)

                if self.model.with_sparsity_bits:
                    self.run.log(
                        {"loss": total_loss, "class_err": total_class_err})
                else:
                    self.run.log({"loss": total_loss})
                pbar.set_description(f'loss: {total_loss:.4f}')

                accelerator.wait_for_everyone()

                self.opt.step()
                self.opt.zero_grad()

                accelerator.wait_for_everyone()

                if accelerator.is_main_process:
                    self.ema.to(device)
                    self.ema.update()

                    if self.step != 0 and self.step % self.save_and_sample_every == 0:
                        self.ema.ema_model.eval()

                        milestone = self.step // self.save_and_sample_every
                        with torch.no_grad():
                            batches = num_to_groups(
                                self.num_samples, self.batch_size)
                            result = list(
                                map(lambda n: self.ema.ema_model.sample(batch_size=n), batches))
                            all_images_list = [x for (x, _) in result]
                        self.save_training_progress(milestone, all_images_list)
                        self.save(milestone)

                self.step += 1
                pbar.update(1)

        accelerator.print('training complete')

    def save_training_progress(self, milestone, all_images_list):
        if self.input_mode == 'image':
            for i, batch in enumerate(all_images_list):
                if self.with_sparsity_bits:
                    images = batch[0]
                    utils.save_image(images, str(
                        self.results_folder / f'sample-{i}-{milestone}.png'), nrow=int(math.sqrt(self.num_samples)))
                    sbs = batch[1]
                    utils.save_image(sbs, str(
                        self.results_folder / f'sample-{i}-{milestone}-sbs.png'), nrow=int(math.sqrt(self.num_samples)))
                else:
                    utils.save_image(batch, str(
                        self.results_folder / f'sample-{milestone}.png'), nrow=int(math.sqrt(self.num_samples)))
        elif self.input_mode == 'scrna':
            if self.with_sparsity_bits:
                adata = ad.AnnData(
                    torch.cat([i for (i, _) in all_images_list], 0).cpu().numpy())
                adata.write(str(self.results_folder /
                            f'sample-{milestone}.h5ad'))
                sbs_data = ad.AnnData(
                    torch.cat([m for (_, m) in all_images_list], 0).cpu().numpy())
                sbs_data.write(str(self.results_folder /
                                   f'sample-{milestone}-sbs.h5ad'))
            else:
                adata = ad.AnnData(torch.cat(all_images_list, 0).cpu().numpy())
                adata.write(str(self.results_folder /
                            f'sample-{milestone}.h5ad'))
        elif self.input_mode == 'calo_image':
            if self.with_sparsity_bits:
                np.save(str(self.results_folder /
                            f'sample-{milestone}.npy'), torch.cat([i for (i, _) in all_images_list], 0).cpu().numpy())
                np.save(str(self.results_folder /
                            f'sample-{milestone}-sbs.npy'), torch.cat([m for (_, m) in all_images_list], 0).cpu().numpy())
            else:
                np.save(str(self.results_folder /
                            f'sample-{milestone}.npy'), torch.cat(all_images_list, 0).cpu().numpy())

    def sample(self, num_samples_after_training, param_str, log_logit_sparsity=False, scale=None, log_intermediate=False):
        glob_idx = 0
        if log_logit_sparsity:
            sparse_output_values = 0
            non_sparse_output_values = 0
            overall_output_values = 0
            sparsity_bits_histograms = []
            sparsity_bits_bins = None
        output_path = Path(os.path.join(self.results_folder, param_str))
        output_path.mkdir(exist_ok=True, parents=True)
        Path(os.path.join(output_path, "images")).mkdir(exist_ok=True)
        if self.with_sparsity_bits:
            Path(os.path.join(output_path, "sbs")).mkdir(exist_ok=True)
            Path(os.path.join(output_path, "sparsified_images")).mkdir(
                exist_ok=True)
        if log_intermediate:
            Path(os.path.join(output_path, "intermediates")).mkdir(exist_ok=True)
        batches = num_to_groups(num_samples_after_training, self.batch_size)
        self.ema.ema_model.eval()
        with torch.no_grad():
            for i, batch_size in enumerate(batches):
                sampled_batch, intermediates = self.ema.ema_model.sample(
                    batch_size=batch_size, log_intermediate=log_intermediate)
                if self.input_mode == 'image' or self.input_mode == 'calo_image':
                    if self.with_sparsity_bits:
                        images, sbs = sampled_batch[0], sampled_batch[1]
                        inverted_sbs = (sbs == 0).float()
                        sparsified_images = (images*inverted_sbs)
                        if log_logit_sparsity:
                            sparse_output_values += (sparsified_images ==
                                                     0).sum().item()
                            non_sparse_output_values += (images ==
                                                         0).sum().item()
                            overall_output_values += torch.numel(
                                sparsified_images)
                            hist, bins = np.histogram(sbs.flatten(
                            ).cpu().numpy(), bins=50, range=(0.0, 1.0))
                            sparsity_bits_histograms.append(hist)
                            sparsity_bits_bins = bins
                        if self.input_mode == 'image':
                            for i, image in enumerate(images):
                                utils.save_image(image, os.path.join(
                                    output_path, "images", f"image_{glob_idx}.png"))
                                utils.save_image(sbs[i], os.path.join(
                                    output_path, "sbs", f"image_{glob_idx}.png"))
                                utils.save_image(sparsified_images[i], os.path.join(
                                    output_path, "sparsified_images", f"image_{glob_idx}.png"))
                                glob_idx += 1
                        elif self.input_mode == 'calo_image':
                            images = images.clamp(
                                min=0, max=1)
                            sparsified_images = sparsified_images.clamp(
                                min=0, max=1)
                            images = images * scale
                            sparsified_images = sparsified_images * scale
                            images = images.squeeze()
                            sparsified_images = sparsified_images.squeeze()
                            sbs = sbs.squeeze()
                            np.save(os.path.join(output_path, "images",
                                    f'sample-{i}.npy'), images.cpu().numpy())
                            np.save(os.path.join(
                                output_path, "sbs", f'sample-{i}.npy'), sbs.cpu().numpy())
                            np.save(os.path.join(
                                output_path, "sparsified_images", f'sample-{i}.npy'), sparsified_images.cpu().numpy())
                            if log_intermediate:
                                for step, images_sbs in enumerate(intermediates):
                                    images = images_sbs[0].clamp(
                                        min=0, max=1)
                                    inverted_sbs = (
                                        images_sbs[1] == 0).float()
                                    sparsified_images = (images*inverted_sbs)
                                    sparsified_images = sparsified_images.clamp(
                                        min=0, max=1)
                                    images = images * scale
                                    sparsified_images = sparsified_images * scale
                                    images = images.squeeze()
                                    inverted_sbs = inverted_sbs.squeeze()
                                    sparsified_images = sparsified_images.squeeze()
                                    np.save(os.path.join(output_path, "intermediates",
                                                         f'image-{step}.npy'), images.cpu().numpy())
                                    np.save(os.path.join(
                                        output_path, "intermediates", f'sbs-{step}.npy'), inverted_sbs.cpu().numpy())
                                    np.save(os.path.join(
                                        output_path, "intermediates", f'sparsified-{step}.npy'), sparsified_images.cpu().numpy())
                    else:
                        if log_logit_sparsity:
                            sparse_output_values += (sampled_batch ==
                                                     0).sum().item()
                            overall_output_values += torch.numel(sampled_batch)
                        if self.input_mode == 'image':
                            for image in sampled_batch:
                                utils.save_image(image, os.path.join(
                                    output_path, "images", f"image_{glob_idx}.png"))
                                glob_idx += 1
                        elif self.input_mode == 'calo_image':
                            sampled_batch = sampled_batch.clamp(min=0, max=1)
                            sampled_batch = sampled_batch * scale
                            sampled_batch = sampled_batch.squeeze()
                            np.save(os.path.join(output_path, "images",
                                    f'sample-{i}.npy'), sampled_batch.cpu().numpy())
                elif self.input_mode == 'scrna':
                    if self.with_sparsity_bits:
                        images, sbs = sampled_batch[0].clamp(
                            min=0, max=1), sampled_batch[1]
                        inverted_sbs = (sbs == 0).float()
                        sparsified_images = (images*inverted_sbs)
                        if log_logit_sparsity:
                            sparse_output_values += (sparsified_images ==
                                                     0).sum().item()
                            non_sparse_output_values += (images ==
                                                         0).sum().item()
                            overall_output_values += torch.numel(
                                sparsified_images)
                            hist, bins = np.histogram(sbs.flatten(
                            ).cpu().numpy(), bins=50, range=(0.0, 1.0))
                            sparsity_bits_histograms.append(hist)
                            sparsity_bits_bins = bins
                        adata = ad.AnnData(sampled_batch[0].cpu().numpy())
                        adata.write(os.path.join(
                            output_path, "images", f'sample-{i}.h5ad'))
                        sbs_data = ad.AnnData(sampled_batch[1].cpu().numpy())
                        sbs_data.write(os.path.join(
                            output_path, "sbs", f'sample-{i}.h5ad'))
                        sparsified_images = ad.AnnData(
                            sparsified_images.cpu().numpy())
                        sparsified_images.write(os.path.join(
                            output_path, "sparsified_images", f'sample-{i}.h5ad'))
                    else:
                        sampled_batch = sampled_batch.clamp(
                            min=0, max=1)
                        if log_logit_sparsity:
                            sparse_output_values += (sampled_batch ==
                                                     0).sum().item()
                            overall_output_values += torch.numel(sampled_batch)
                        adata = ad.AnnData(sampled_batch.cpu().numpy())
                        adata.write(os.path.join(
                            output_path, "images", f'sample-{i}.h5ad'))
        if log_logit_sparsity:
            with open(os.path.join(output_path, "logit_sparsity.txt"), "w") as file:
                file.write(str(sparse_output_values/overall_output_values))
            if self.with_sparsity_bits:
                np.save(os.path.join(output_path, "sparsity_histogram.npy"), np.sum(
                    sparsity_bits_histograms, axis=0))
                np.save(os.path.join(output_path, "sparsity_bins.npy"),
                        sparsity_bits_bins)
                with open(os.path.join(output_path, "logit_nonsparsified_sparsity.txt"), "w") as file:
                    file.write(
                        str(non_sparse_output_values/overall_output_values))
