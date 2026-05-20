import torch.nn as nn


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


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(out_channels),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    """
    Multi-scale encoder.

    Za image_size=128:
    z16: downsampling 16x -> 8x8
    z32: downsampling 32x -> 4x4
    z64: downsampling 64x -> 2x2

    Vraćamo coarse-to-fine redoslijed:
    [z64, z32, z16]
    """

    def __init__(self, in_channels=3, hidden_channels=128, latent_dim=64):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            ResBlock(hidden_channels),
        )

        self.down1 = DownBlock(hidden_channels, hidden_channels)  # 128 -> 64
        self.down2 = DownBlock(hidden_channels, hidden_channels)  # 64 -> 32
        self.down3 = DownBlock(hidden_channels, hidden_channels)  # 32 -> 16
        self.down4 = DownBlock(hidden_channels, hidden_channels)  # 16 -> 8   = 16x
        self.down5 = DownBlock(hidden_channels, hidden_channels)  # 8 -> 4    = 32x
        self.down6 = DownBlock(hidden_channels, hidden_channels)  # 4 -> 2    = 64x

        self.to_z16 = nn.Conv2d(hidden_channels, latent_dim, kernel_size=1)
        self.to_z32 = nn.Conv2d(hidden_channels, latent_dim, kernel_size=1)
        self.to_z64 = nn.Conv2d(hidden_channels, latent_dim, kernel_size=1)

    def forward(self, x):
        h = self.stem(x)

        h = self.down1(h)
        h = self.down2(h)
        h = self.down3(h)

        h16 = self.down4(h)
        h32 = self.down5(h16)
        h64 = self.down6(h32)

        z16 = self.to_z16(h16)
        z32 = self.to_z32(h32)
        z64 = self.to_z64(h64)

        return [z64, z32, z16]