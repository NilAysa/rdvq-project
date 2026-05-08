# U radu entropy model radi autoregresivno:
# predviđa sljedeći token na osnovu prethodnih tokena
# ne koristi buduće tokene

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedConv2d(nn.Conv2d):
    def __init__(self, mask_type, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if mask_type not in ["A", "B"]:
            raise ValueError("mask_type mora biti 'A' ili 'B'.")

        self.mask_type = mask_type

        out_channels, in_channels, kernel_h, kernel_w = self.weight.shape

        mask = torch.ones_like(self.weight)

        center_h = kernel_h // 2
        center_w = kernel_w // 2

        # zabrani sve redove ispod centra
        mask[:, :, center_h + 1:, :] = 0

        # zabrani sve kolone desno od centra u centralnom redu
        mask[:, :, center_h, center_w + 1:] = 0

        # Mask A ne smije gledati ni trenutni token
        if mask_type == "A":
            mask[:, :, center_h, center_w] = 0

        # Mask B smije gledati trenutni feature, ali ne budućnost
        self.register_buffer("mask", mask)

    def forward(self, x):
        self.weight.data *= self.mask
        return super().forward(x)


class MaskedCNNEntropyModel(nn.Module):
    def __init__(self, num_codes=512, embedding_dim=64, hidden_dim=128):
        super().__init__()

        self.num_codes = num_codes

        self.embedding = nn.Embedding(num_codes, embedding_dim)

        self.net = nn.Sequential(
            MaskedConv2d(
                "A",
                embedding_dim,
                hidden_dim,
                kernel_size=7,
                padding=3,
            ),
            nn.ReLU(),

            MaskedConv2d(
                "B",
                hidden_dim,
                hidden_dim,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),

            MaskedConv2d(
                "B",
                hidden_dim,
                hidden_dim,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),

            nn.Conv2d(hidden_dim, num_codes, kernel_size=1),
        )

    def forward(self, indices):
        """
        indices: [B, H, W]
        returns q: [B, H, W, K]
        """

        x = self.embedding(indices)          # [B, H, W, E]
        x = x.permute(0, 3, 1, 2)           # [B, E, H, W]

        logits = self.net(x)                # [B, K, H, W]
        logits = logits.permute(0, 2, 3, 1) # [B, H, W, K]

        q = F.softmax(logits, dim=-1)

        return q