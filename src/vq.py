import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """
    Shared VQ codebook.

    Hard branch:
        koristi se za rekonstrukciju i kodiranje.

    Soft branch:
        p_soft = softmax(-distance / tau)
        koristi se samo za rate loss, da rate loss može imati gradient prema encoderu.
    """

    def __init__(self, num_codes=4096, latent_dim=32, beta=0.25, tau=0.1):
        super().__init__()

        self.num_codes = num_codes
        self.latent_dim = latent_dim
        self.beta = beta
        self.tau = tau

        self.codebook = nn.Embedding(num_codes, latent_dim)
        nn.init.normal_(self.codebook.weight, mean=0.0, std=0.02)

    def set_tau(self, tau):
        self.tau = float(tau)

    def freeze_codebook(self):
        self.codebook.weight.requires_grad_(False)

    def unfreeze_codebook(self):
        self.codebook.weight.requires_grad_(True)

    def forward(self, z):
        """
        z: [B, C, H, W]

        returns:
            z_q:      [B, C, H, W]
            indices:  [B, H, W]
            p_soft:   [B, H, W, K]
            vq_loss:  scalar
        """

        B, C, H, W = z.shape

        z_perm = z.permute(0, 2, 3, 1).contiguous()
        z_flat = z_perm.view(-1, C)

        codebook = self.codebook.weight

        distances = (
            z_flat.pow(2).sum(dim=1, keepdim=True)
            - 2.0 * z_flat @ codebook.t()
            + codebook.pow(2).sum(dim=1).unsqueeze(0)
        )

        indices_flat = torch.argmin(distances, dim=1)

        z_q_flat = self.codebook(indices_flat)
        z_q = z_q_flat.view(B, H, W, C)

        tau = max(float(self.tau), 1e-4)

        p_soft = F.softmax(
            -distances / tau,
            dim=1,
        ).view(B, H, W, self.num_codes)

        codebook_loss = F.mse_loss(z_q, z_perm.detach())
        commitment_loss = F.mse_loss(z_perm, z_q.detach())
        vq_loss = codebook_loss + self.beta * commitment_loss

        # Straight-through estimator:
        # forward koristi hard z_q, ali backward prolazi kao da je identitet.
        z_q = z_perm + (z_q - z_perm).detach()
        z_q = z_q.permute(0, 3, 1, 2).contiguous()

        indices = indices_flat.view(B, H, W)

        return z_q, indices, p_soft, vq_loss