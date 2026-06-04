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


class UpStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(inplace=True),
            ResBlock(out_channels),
            ResBlock(out_channels),
        )

    def forward(self, x):
        return self.block(x)


class Decoder(nn.Module):
    """
    Decoder za 3-scale RDVQ latente:
        [z64_q, z32_res_q, z16_res_q]
    """

    def __init__(self, out_channels=3, base_channels=128, latent_dim=32):
        super().__init__()

        c4 = base_channels * 2
        c3 = base_channels * 2
        c2 = base_channels
        c1 = base_channels

        self.fuse = nn.Sequential(
            nn.Conv2d(latent_dim, c4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(c4),
            ResBlock(c4),
        )

        self.up1 = UpStage(c4, c3)
        self.up2 = UpStage(c3, c2)
        self.up3 = UpStage(c2, c1)
        self.up4 = UpStage(c1, c1)

        self.out = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z_q_list):
        z64_q, z32_res_q, z16_res_q = z_q_list

        z32_full = z32_res_q + F.interpolate(
            z64_q,
            size=z32_res_q.shape[-2:],
            mode="nearest",
        )

        z16_full = z16_res_q + F.interpolate(
            z32_full,
            size=z16_res_q.shape[-2:],
            mode="nearest",
        )

        h = self.fuse(z16_full)

        h = self.up1(h)
        h = self.up2(h)
        h = self.up3(h)
        h = self.up4(h)

        return self.out(h)