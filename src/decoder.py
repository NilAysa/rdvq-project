# vraća sliku iz latentnog zapisa

import torch.nn as nn


class Decoder(nn.Module):
    def __init__(self, out_channels=3, hidden_channels=128, latent_dim=64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(latent_dim, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(hidden_channels, hidden_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(hidden_channels, hidden_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(hidden_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z)

# Sigmoid() daje izlaz između 0 i 1, isto kao slike iz ToTensor().