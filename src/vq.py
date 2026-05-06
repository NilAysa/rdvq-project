# VQ codebook + hard index + soft distribucija

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    def __init__(self, num_codes=512, latent_dim=64, beta=0.25, tau=1.0):
        super().__init__()

        self.num_codes = num_codes
        self.latent_dim = latent_dim
        self.beta = beta
        self.tau = tau

        self.codebook = nn.Embedding(num_codes, latent_dim)
        self.codebook.weight.data.uniform_(-1.0 / num_codes, 1.0 / num_codes)

    def forward(self, z):
        """
        z: [B, C, H, W]

        returns:
        z_q: quantized latent [B, C, H, W]
        indices: hard code indices [B, H, W]
        p_soft: soft distribution [B, H, W, K]
        vq_loss: VQ training loss
        """

        B, C, H, W = z.shape

        # [B, C, H, W] -> [B, H, W, C]
        z_perm = z.permute(0, 2, 3, 1).contiguous()

        # [B, H, W, C] -> [B*H*W, C]
        z_flat = z_perm.view(-1, C)

        # Codebook: [K, C]
        codebook = self.codebook.weight

        # Distance između svakog latentnog vektora i svakog codebook entryja
        # distances: [B*H*W, K]
        distances = (
            torch.sum(z_flat ** 2, dim=1, keepdim=True)
            - 2 * torch.matmul(z_flat, codebook.t())
            + torch.sum(codebook ** 2, dim=1)
        )

        # Hard index: najbliži codebook entry
        indices_flat = torch.argmin(distances, dim=1)

        # Quantized vectors
        z_q_flat = self.codebook(indices_flat)

        # Vrati oblik u [B, H, W, C]
        z_q = z_q_flat.view(B, H, W, C)

        # Soft relaxation: p_soft
        p_soft_flat = F.softmax(-distances / self.tau, dim=1)
        p_soft = p_soft_flat.view(B, H, W, self.num_codes)

        # VQ loss
        codebook_loss = F.mse_loss(z_q.detach(), z_perm)
        commitment_loss = F.mse_loss(z_q, z_perm.detach())
        vq_loss = codebook_loss + self.beta * commitment_loss

        # Straight-through estimator za rekonstrukciju
        z_q = z_perm + (z_q - z_perm).detach()

        # [B, H, W, C] -> [B, C, H, W]
        z_q = z_q.permute(0, 3, 1, 2).contiguous()

        indices = indices_flat.view(B, H, W)

        return z_q, indices, p_soft, vq_loss