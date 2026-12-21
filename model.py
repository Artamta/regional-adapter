"""The adapter: a small U-Net with a space-time transformer in its latent space.

For every cell, week and variable the network predicts

    corrected = sum_e  weight_e * expert_e  +  residual

where the weights are a softmax over the rolling experts of experts.py. The last
layer starts at zero, so an untrained model is the plain average of the experts.
"""

import torch
import torch.nn.functional as F
from torch import nn


class ConvBlock(nn.Module):
    """Two convolutions with a skip connection."""

    def __init__(self, inputs, outputs, dropout):
        super().__init__()
        self.skip = nn.Conv2d(inputs, outputs, 1)
        self.body = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1), nn.GroupNorm(8, outputs), nn.GELU(), nn.Dropout2d(dropout),
            nn.Conv2d(outputs, outputs, 3, padding=1), nn.GroupNorm(8, outputs), nn.GELU(),
        )

    def forward(self, x):
        return self.skip(x) + self.body(x)


class LatentTransformer(nn.Module):
    """Attention over all lead steps and all latent grid cells together."""

    def __init__(self, dim, layers, heads, dropout, steps, cells):
        super().__init__()
        self.step_embedding = nn.Parameter(0.02 * torch.randn(1, steps, 1, dim))
        self.cell_embedding = nn.Parameter(0.02 * torch.randn(1, 1, cells, dim))
        layer = nn.TransformerEncoderLayer(
            dim, heads, 2 * dim, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, z, batch):
        _, dim, height, width = z.shape
        tokens = z.flatten(2).transpose(1, 2).reshape(batch, -1, height * width, dim)
        tokens = tokens + self.step_embedding + self.cell_embedding
        tokens = self.encoder(tokens.flatten(1, 2))
        return tokens.reshape(-1, height * width, dim).transpose(1, 2).reshape(z.shape)


class Adapter(nn.Module):
    def __init__(self, channels, steps, experts, targets, grid, width, layers, heads, dropout, residual):
        super().__init__()
        self.experts, self.targets, self.residual = experts, targets, residual
        latent_cells = -(-grid[0] // 4) * -(-grid[1] // 4)       # two poolings, rounded up

        self.step_embedding = nn.Parameter(torch.zeros(steps, width, 1, 1))
        self.stem = nn.Conv2d(channels, width, 1)
        self.encoder1 = ConvBlock(width, width, dropout)
        self.encoder2 = ConvBlock(width, 2 * width, dropout)
        self.latent = ConvBlock(2 * width, 4 * width, dropout)
        self.transformer = (
            LatentTransformer(4 * width, layers, heads, dropout, steps, latent_cells) if layers else None
        )
        self.decoder2 = ConvBlock(4 * width + 2 * width, 2 * width, dropout)
        self.decoder1 = ConvBlock(2 * width + width, width, dropout)
        self.head = nn.Conv2d(width, (experts + 1) * targets, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, experts, return_weights=False):
        """x [B, S, C, H, W], experts [B, S, E, V, H, W] -> [B, S, V, H, W]"""
        batch, steps, _, height, width = x.shape
        h = self.stem(x.flatten(0, 1)) + self.step_embedding.repeat(batch, 1, 1, 1)

        skip1 = self.encoder1(h)
        skip2 = self.encoder2(F.avg_pool2d(skip1, 2, ceil_mode=True))
        z = self.latent(F.avg_pool2d(skip2, 2, ceil_mode=True))
        if self.transformer:
            z = self.transformer(z, batch)
        h = self.decoder2(torch.cat([F.interpolate(z, skip2.shape[-2:], mode="bilinear"), skip2], dim=1))
        h = self.decoder1(torch.cat([F.interpolate(h, skip1.shape[-2:], mode="bilinear"), skip1], dim=1))

        out = self.head(h).reshape(batch, steps, self.experts + 1, self.targets, height, width)
        weights = out[:, :, :-1].softmax(dim=2)
        corrected = (weights * experts).sum(dim=2)
        if self.residual:
            corrected = corrected + out[:, :, -1]
        return (corrected, weights) if return_weights else corrected


def build_model(cfg, data):
    return Adapter(
        channels=len(data.channels), steps=data.x.shape[1], experts=data.experts.shape[2],
        targets=len(data.targets), grid=data.x.shape[-2:], **cfg["model"],
    )
