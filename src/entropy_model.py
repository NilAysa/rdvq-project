# Jednostavan entropy model: globalna distribucija preko codebooka

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleEntropyModel(nn.Module):
    def __init__(self, num_codes=512):
        super().__init__()

        self.logits = nn.Parameter(torch.zeros(num_codes))

    def forward(self, p_soft):
        """
        p_soft: [B, H, W, K]

        returns:
        q: [B, H, W, K]
        """

        B, H, W, K = p_soft.shape

        probs = F.softmax(self.logits, dim=0)
        q = probs.view(1, 1, 1, K).expand(B, H, W, K)

        return q