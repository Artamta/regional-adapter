"""The adapter: a network that mixes and corrects the rolling experts.

For every cell, step and variable it predicts

    centre   = sum_e  weight_e * expert_e  +  residual
    member_i = centre + spread * (FuXi member_i - FuXi mean)

The last layer starts at zero, so an untrained model is the plain average of the experts
with FuXi's own spread. Predictions are weekly; daily steps are averaged at the end.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class ConvBlock(nn.Module):
    """Two convolutions with a skip connection. kernel=1 looks at single cells only."""

    def __init__(self, inputs, outputs, dropout, kernel=3):
        super().__init__()
        self.skip = nn.Conv2d(inputs, outputs, 1)
        self.body = nn.Sequential(
            nn.Conv2d(inputs, outputs, kernel, padding="same"), nn.GroupNorm(8, outputs), nn.GELU(), nn.Dropout2d(dropout),
            nn.Conv2d(outputs, outputs, kernel, padding="same"), nn.GroupNorm(8, outputs), nn.GELU(),
        )

    def forward(self, x):
        return self.skip(x) + self.body(x)


class SpaceTimeTransformer(nn.Module):
    """Attention over all lead steps and all latent grid cells together."""

    def __init__(self, dim, layers, heads, dropout, steps, cells):
        super().__init__()
        self.steps = steps
        self.step_embedding = nn.Parameter(0.02 * torch.randn(1, steps, 1, dim))
        self.cell_embedding = nn.Parameter(0.02 * torch.randn(1, 1, cells, dim))
        layer = nn.TransformerEncoderLayer(
            dim, heads, 2 * dim, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, z):
        _, dim, height, width = z.shape
        tokens = z.flatten(2).transpose(1, 2).reshape(-1, self.steps, height * width, dim)
        tokens = tokens + self.step_embedding + self.cell_embedding
        tokens = self.encoder(tokens.flatten(1, 2))
        return tokens.reshape(-1, height * width, dim).transpose(1, 2).reshape(z.shape)


class UNet(nn.Module):
    """Two poolings, with an optional transformer at the coarsest level."""

    def __init__(self, width, layers, heads, dropout, steps, grid):
        super().__init__()
        cells = -(-grid[0] // 4) * -(-grid[1] // 4)
        self.encoder1 = ConvBlock(width, width, dropout)
        self.encoder2 = ConvBlock(width, 2 * width, dropout)
        self.latent = ConvBlock(2 * width, 4 * width, dropout)
        self.transformer = SpaceTimeTransformer(4 * width, layers, heads, dropout, steps, cells) if layers else nn.Identity()
        self.decoder2 = ConvBlock(4 * width + 2 * width, 2 * width, dropout)
        self.decoder1 = ConvBlock(2 * width + width, width, dropout)

    def forward(self, h):
        skip1 = self.encoder1(h)
        skip2 = self.encoder2(F.avg_pool2d(skip1, 2, ceil_mode=True))
        z = self.transformer(self.latent(F.avg_pool2d(skip2, 2, ceil_mode=True)))
        h = self.decoder2(torch.cat([F.interpolate(z, skip2.shape[-2:], mode="bilinear"), skip2], dim=1))
        return self.decoder1(torch.cat([F.interpolate(h, skip1.shape[-2:], mode="bilinear"), skip1], dim=1))


class SpectralLayer(nn.Module):
    """Learned weights for the longest waves in lead time, latitude and longitude."""

    def __init__(self, width, dropout, times, waves):
        super().__init__()
        self.times, self.waves = times, waves
        self.weight = nn.Parameter(torch.randn(width, width, times, 2 * waves, waves, 2) / width)
        self.local = nn.Conv3d(width, width, 1)
        self.mix = nn.Sequential(nn.GroupNorm(8, width), nn.GELU(), nn.Conv3d(width, width, 1), nn.Dropout3d(dropout))

    def forward(self, h):
        spectrum = torch.fft.rfftn(h, dim=(-3, -2, -1), norm="ortho")
        rows = torch.arange(-self.waves, self.waves, device=h.device) % spectrum.shape[-2]
        kept = torch.einsum("bithw,iothw->bothw", spectrum[..., : self.times, :, :][..., rows, : self.waves],
                            torch.view_as_complex(self.weight))
        result = torch.zeros_like(spectrum)
        result[..., : self.times, rows[:, None], torch.arange(self.waves, device=h.device)] = kept
        return h + self.mix(torch.fft.irfftn(result, h.shape[-3:], dim=(-3, -2, -1), norm="ortho") + self.local(h))


class FNO(nn.Module):
    """Fourier neural operator over (lead step, lat, lon). The box is not periodic, so it is
    padded before the transform."""

    def __init__(self, width, layers, dropout, steps, grid, waves=8, pad=5):
        super().__init__()
        self.steps, self.pad = steps, pad
        self.layers = nn.Sequential(*[SpectralLayer(width, dropout, min(steps, 6), waves) for _ in range(layers)])

    def forward(self, h):
        volume = h.unflatten(0, (-1, self.steps)).transpose(1, 2)                       # [B, C, S, H, W]
        padded = F.pad(volume, (0, self.pad, 0, self.pad, 0, self.steps), mode="replicate")
        out = self.layers(padded)[:, :, : self.steps, : h.shape[-2], : h.shape[-1]]
        return out.transpose(1, 2).flatten(0, 1)


class ViT(nn.Module):
    """Transformer only, on 3 x 3 patches."""

    def __init__(self, width, layers, heads, dropout, steps, grid):
        super().__init__()
        self.down = nn.Conv2d(width, 4 * width, 3, stride=3)
        self.transformer = SpaceTimeTransformer(4 * width, layers, heads, dropout, steps, (grid[0] // 3) * (grid[1] // 3))
        self.up = nn.ConvTranspose2d(4 * width, width, 3, stride=3)

    def forward(self, h):
        return h + self.up(self.transformer(self.down(h)))


def build_body(kind, width, layers, heads, dropout, steps, grid):
    if kind == "unet":
        return UNet(width, layers, heads, dropout, steps, grid)
    if kind == "vit":
        return ViT(width, layers, heads, dropout, steps, grid)
    if kind == "fno":
        return FNO(width, layers, dropout, steps, grid)
    if kind in ("cnn", "mlp"):                      # mlp: every cell on its own
        kernel = 3 if kind == "cnn" else 1
        return nn.Sequential(*[ConvBlock(width, width, dropout, kernel) for _ in range(2)])
    if kind == "global":                            # weights depend on lead step and variable only
        return nn.Identity()
    raise ValueError(f"unknown model.kind: {kind}")


def displace(field, shift):
    """Move the maps of `field` [B, S, V, H, W] by `shift` [B, S, V, 2, H, W] grid cells
    (east, south; at most 3): the value at a cell is read from the shifted place."""
    height, width = field.shape[-2:]
    rows, columns = torch.meshgrid(
        torch.linspace(-1, 1, height, device=field.device), torch.linspace(-1, 1, width, device=field.device), indexing="ij")
    cells = 3 * torch.tanh(shift.flatten(0, 2) / 3)
    grid = torch.stack([columns + cells[:, 0] * 2 / (width - 1), rows + cells[:, 1] * 2 / (height - 1)], dim=-1)
    moved = F.grid_sample(field.flatten(0, 2)[:, None], grid, padding_mode="border", align_corners=True)
    return moved.reshape(field.shape)


def no_negative_rain(members, floor):
    """Clip members [B, M, ...] at `floor`, then rescale them so that clipping does not
    raise the ensemble mean. Variables without a floor (-inf) are left alone."""
    limited = torch.isfinite(floor)
    zero = torch.where(limited, floor, 0.0)
    mean = (members.mean(dim=1, keepdim=True) - zero).clamp(min=0)
    clipped = (members - zero).clamp(min=0)
    rescaled = zero + clipped * mean / clipped.mean(dim=1, keepdim=True).clamp(min=1e-6)
    return torch.where(limited, rescaled, members)


class Adapter(nn.Module):
    def __init__(self, channels, steps, experts, targets, grid, kind, width, layers, heads, dropout, residual, members,
                 displacement=False, seen=None):
        super().__init__()
        self.register_buffer("seen", seen, persistent=False)           # 1 where the network may look, None = everywhere
        self.displacement, extra = displacement, 4 if displacement else 2
        self.experts, self.targets, self.residual, self.members = experts, targets, residual, members
        self.kind = kind
        self.step_embedding = nn.Parameter(0.1 * torch.randn(steps, width, 1, 1))
        self.stem = nn.Conv2d(channels + (targets if members == "each" else 0), width, 1)
        self.body = build_body(kind, width, layers, heads, dropout, steps, grid)
        self.head = nn.Conv2d(width, (experts + extra) * targets, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, experts, deviation, floor):
        """
        x          [B, S, C, H, W]      input channels
        experts    [B, S, E, V, H, W]
        deviation  [B, M, 6, V, H, W]   weekly FuXi members minus their mean
        floor      [B, 6, V, H, W]      lowest possible value (no negative rain)
        returns    [B, M, 6, V, H, W]   corrected weekly members; M = 1 if members = none
        """
        if self.seen is not None:
            x = x * self.seen
        batch, steps, _, height, width = x.shape
        count = deviation.shape[1]
        if self.members == "each":                  # the network sees every member separately
            own = deviation.repeat_interleave(steps // 6, dim=2)
            x = torch.cat([x[:, None].expand(-1, count, *x.shape[1:]), own], dim=3).flatten(0, 1)
        h = self.stem(x.flatten(0, 1)) * (self.kind != "global") + self.step_embedding.repeat(len(x), 1, 1, 1)
        out = self.head(self.body(h)).reshape(batch, -1, steps, self.head.out_channels // self.targets, self.targets, height, width)
        if self.displacement:
            out, shift = out[:, :, :, :-2], out[:, :, :, -2:]

        weights = out[:, :, :, :-2].softmax(dim=3)
        centre = (weights * experts[:, None]).sum(dim=3)
        if self.displacement:
            centre = displace(centre.flatten(0, 1), shift.flatten(0, 1).transpose(2, 3)).reshape(centre.shape)
        if self.residual:
            centre = centre + out[:, :, :, -2]
        weekly = lambda a: a.unflatten(2, (6, steps // 6)).mean(dim=3)
        result = weekly(centre)
        if self.members != "none":
            result = result + weekly(out[:, :, :, -1]).exp() * deviation
        return no_negative_rain(result, floor[:, None])


def input_box(india, margin):
    """1 inside the box around India plus `margin` cells on every side. [H, W]"""
    rows, columns = (torch.from_numpy(np.flatnonzero((india > 0).any(axis=a))) for a in (1, 0))
    seen = torch.zeros(india.shape)
    seen[max(rows[0] - margin, 0) : rows[-1] + margin + 1, max(columns[0] - margin, 0) : columns[-1] + margin + 1] = 1
    return seen


def build_model(cfg, data):
    options = dict(cfg["model"])
    margin = options.pop("margin", None)
    return Adapter(
        seen=None if margin is None else input_box(data.india, margin),
        channels=len(data.channels), steps=data.x.shape[1], experts=data.experts.shape[2],
        targets=len(data.targets), grid=data.x.shape[-2:], **options,
    )
