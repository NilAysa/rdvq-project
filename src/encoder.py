# uzima sliku i pravi latentni feature

import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, in_channels=3, hidden_channels=128, latent_dim=64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(hidden_channels, latent_dim, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x):
        return self.net(x)
    
    # Za sliku 128x128, encoder daje latent približno:
    # [batch, 64, 16, 16]
    # Znači svaka slika se pretvara u 16x16 = 256 latentnih vektora.