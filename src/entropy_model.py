# prva verzija: jedna globalna distribucija za sve tokene
# sada: svaki token ima svoju lokalnu distribuciju baziranu na okolnim tokenima.

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNEntropyModel(nn.Module):
    def __init__(self, num_codes=512, embedding_dim=64, hidden_dim=128):
        super().__init__()

        self.num_codes = num_codes

        # Token embedding
        self.embedding = nn.Embedding(num_codes, embedding_dim)

        # CNN koji gleda okolne tokene
        self.net = nn.Sequential(
            nn.Conv2d(embedding_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(hidden_dim, num_codes, kernel_size=1),
        )

    def forward(self, indices):
        """
        indices: [B, H, W]

        returns:
        q: [B, H, W, K]
        """

        # [B, H, W] -> [B, H, W, E]
        x = self.embedding(indices)

        # [B, H, W, E] -> [B, E, H, W]
        x = x.permute(0, 3, 1, 2)

        logits = self.net(x)

        # [B, K, H, W] -> [B, H, W, K]
        logits = logits.permute(0, 2, 3, 1)

        q = F.softmax(logits, dim=-1)

        return q