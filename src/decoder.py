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
    Decoder za multi-scale quantized latente.

    Ulazni redoslijed mora biti:
    [z64_q, z32_q, z16_q]
    """

    def __init__(self, out_channels=3, hidden_channels=128, latent_dim=64):
        super().__init__()

        self.fuse = nn.Sequential(
            nn.Conv2d(latent_dim * 3, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(hidden_channels),
        )

        self.up1 = UpBlock(hidden_channels)  # 8 -> 16
        self.up2 = UpBlock(hidden_channels)  # 16 -> 32
        self.up3 = UpBlock(hidden_channels)  # 32 -> 64
        self.up4 = UpBlock(hidden_channels)  # 64 -> 128

        self.out = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z_q_list):
        z64_q, z32_q, z16_q = z_q_list

        target_size = z16_q.shape[-2:]

        z64_up = F.interpolate(z64_q, size=target_size, mode="nearest")
        z32_up = F.interpolate(z32_q, size=target_size, mode="nearest")

        z = torch.cat([z64_up, z32_up, z16_q], dim=1)

        h = self.fuse(z)
        h = self.up1(h)
        h = self.up2(h)
        h = self.up3(h)
        h = self.up4(h)

        return self.out(h)