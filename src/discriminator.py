import torch
import torch.nn as nn


class PatchDiscriminator(nn.Module):
    """
    Mali PatchGAN discriminator.

    Koristi se da tokenizer ne uči samo mutnu/prosječnu rekonstrukciju
    kroz MSE/LPIPS, nego da dobije i adversarial signal za oštrije detalje.
    """

    def __init__(self, in_channels=3, base_channels=64):
        super().__init__()

        def block(in_c, out_c, stride=2, norm=True):
            layers = [
                nn.Conv2d(
                    in_c,
                    out_c,
                    kernel_size=4,
                    stride=stride,
                    padding=1,
                )
            ]

            if norm:
                layers.append(nn.BatchNorm2d(out_c))

            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.net = nn.Sequential(
            *block(
                in_channels,
                base_channels,
                norm=False,
            ),
            *block(
                base_channels,
                base_channels * 2,
            ),
            *block(
                base_channels * 2,
                base_channels * 4,
            ),
            *block(
                base_channels * 4,
                base_channels * 4,
                stride=1,
            ),
            nn.Conv2d(
                base_channels * 4,
                1,
                kernel_size=4,
                stride=1,
                padding=1,
            ),
        )

    def forward(self, x):
        return self.net(x)