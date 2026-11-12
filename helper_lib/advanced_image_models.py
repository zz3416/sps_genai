"""CIFAR-10 diffusion and energy models."""

import math

import torch
from torch import nn


IMAGE_SHAPE = (3, 32, 32)


class TimeBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_dim, out_channels)
        self.output = nn.Sequential(
            nn.GroupNorm(4, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(4, out_channels),
            nn.SiLU(),
        )

    def forward(self, image, time):
        features = self.conv(image) + self.time(time)[:, :, None, None]
        return self.output(features)


class DiffusionModel(nn.Module):
    """Time-conditioned U-Net predicting the noise added to a CIFAR-10 image."""

    def __init__(self, timesteps=200):
        super().__init__()
        time_dim = 64
        self.register_buffer(
            "frequencies",
            torch.exp(-math.log(10000) * torch.arange(time_dim // 2) / (time_dim // 2)),
            persistent=False,
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim)
        )
        channels = (16, 24, 32, 48)
        self.encoders = nn.ModuleList([
            TimeBlock(3, 16, time_dim),
            TimeBlock(24, 24, time_dim),
            TimeBlock(32, 32, time_dim),
        ])
        self.downsamples = nn.ModuleList(
            nn.Conv2d(low, high, 4, stride=2, padding=1)
            for low, high in zip(channels, channels[1:])
        )
        self.middle = TimeBlock(48, 48, time_dim)
        pairs = list(zip(channels, channels[1:]))[::-1]
        self.upsamples = nn.ModuleList(
            nn.ConvTranspose2d(high, low, 4, stride=2, padding=1)
            for low, high in pairs
        )
        self.decoders = nn.ModuleList(
            TimeBlock(2 * low, low, time_dim) for low, _ in pairs
        )
        self.output = nn.Conv2d(16, 3, 1)
        beta = torch.linspace(1e-4, 0.04, timesteps)
        self.register_buffer("beta", beta)
        self.register_buffer("alpha_bar", (1 - beta).cumprod(dim=0))

    def forward(self, image, timestep):
        angles = timestep[:, None] * self.frequencies[None, :]
        time = self.time_mlp(torch.cat((angles.cos(), angles.sin()), dim=1))
        features = image
        skips = []
        for encoder, downsample in zip(self.encoders, self.downsamples):
            features = encoder(features, time)
            skips.append(features)
            features = downsample(features)
        features = self.middle(features, time)
        for upsample, decoder, skip in zip(self.upsamples, self.decoders, reversed(skips)):
            features = decoder(torch.cat((upsample(features), skip), dim=1), time)
        return self.output(features)


class EnergyModel(nn.Module):
    """A scalar energy per RGB image, adapted from Module 8 Practical 1."""

    def __init__(self):
        super().__init__()
        layers = []
        in_channels = 3
        for out_channels, kernel_size in [(16, 5), (32, 3), (64, 3), (64, 3)]:
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size, stride=2,
                          padding=kernel_size // 2),
                nn.SiLU(),
            ])
            in_channels = out_channels
        self.network = nn.Sequential(
            *layers, nn.Flatten(), nn.Linear(64 * 2 * 2, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    def forward(self, image):
        return self.network(image)
