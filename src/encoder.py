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


class DownStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(out_channels),
            ResBlock(out_channels),
            nn.Conv2d(out_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    """
    Multi-scale encoder za RDVQ.

    Za image_size=256 vraća:
        z64:  4x4
        z32:  8x8
        z16: 16x16

    Za image_size=128 vraća:
        z64:  2x2
        z32:  4x4
        z16:  8x8

    Redoslijed je coarse-to-fine:
        [z64, z32, z16]
    """

    def __init__(self, in_channels=3, base_channels=128, latent_dim=32):
        super().__init__()

        c1 = base_channels
        c2 = base_channels
        c3 = base_channels * 2
        c4 = base_channels * 2
        c5 = base_channels * 4
        c6 = base_channels * 4

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(c1),
        )

        self.down1 = DownStage(c1, c1)  # /2
        self.down2 = DownStage(c1, c2)  # /4
        self.down3 = DownStage(c2, c3)  # /8
        self.down4 = DownStage(c3, c4)  # /16
        self.down5 = DownStage(c4, c5)  # /32
        self.down6 = DownStage(c5, c6)  # /64

        self.to_z16 = nn.Conv2d(c4, latent_dim, kernel_size=1)
        self.to_z32 = nn.Conv2d(c5, latent_dim, kernel_size=1)
        self.to_z64 = nn.Conv2d(c6, latent_dim, kernel_size=1)

    def forward(self, x):
        h = self.stem(x)

        h = self.down1(h)
        h = self.down2(h)
        h = self.down3(h)

        h16 = self.down4(h)
        h32 = self.down5(h16)
        h64 = self.down6(h32)

        z64 = self.to_z64(h64)
        z32_raw = self.to_z32(h32)
        z16_raw = self.to_z16(h16)

        # Residualna hijerarhija:
        # finije skale nose ono što grublje skale nisu uspjele objasniti.
        z32 = z32_raw - F.interpolate(
            z64,
            size=z32_raw.shape[-2:],
            mode="nearest",
        )

        z16 = z16_raw - F.interpolate(
            z32_raw,
            size=z16_raw.shape[-2:],
            mode="nearest",
        )

        return [z64, z32, z16]