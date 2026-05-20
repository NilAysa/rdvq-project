import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return x + self.block(x)


class UpBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.ConvTranspose2d(channels, channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(channels),
        )

    def forward(self, x):
        return self.block(x)


class Decoder(nn.Module):
    """
    Decoder for four multi-scale quantized latents.

    Input order:
    [z64_q, z32_q, z16_q, z8_q]
    """

    def __init__(self, out_channels=3, hidden_channels=96, latent_dim=64):
        super().__init__()

        self.fuse = nn.Sequential(
            nn.Conv2d(latent_dim * 4, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(hidden_channels),
            ResBlock(hidden_channels),
        )

        self.up1 = UpBlock(hidden_channels)  # 16 -> 32
        self.up2 = UpBlock(hidden_channels)  # 32 -> 64
        self.up3 = UpBlock(hidden_channels)  # 64 -> 128

        self.refine = nn.Sequential(
            ResBlock(hidden_channels),
            ResBlock(hidden_channels),
        )

        self.out = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z_q_list):
        z64_q, z32_q, z16_q, z8_q = z_q_list

        target_size = z8_q.shape[-2:]

        z64_up = F.interpolate(z64_q, size=target_size, mode="nearest")
        z32_up = F.interpolate(z32_q, size=target_size, mode="nearest")
        z16_up = F.interpolate(z16_q, size=target_size, mode="nearest")

        z = torch.cat([z64_up, z32_up, z16_up, z8_q], dim=1)

        h = self.fuse(z)

        h = self.up1(h)
        h = self.up2(h)
        h = self.up3(h)

        h = self.refine(h)

        return self.out(h)