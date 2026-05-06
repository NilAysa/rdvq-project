# distortion loss i rate loss

import torch
import torch.nn.functional as F


def distortion_loss(x, x_hat):
    return F.mse_loss(x_hat, x)


def rate_loss(p_soft, q, eps=1e-9):
    """
    Cross entropy između p_soft i q.

    p_soft: [B, H, W, K]
    q: [B, H, W, K]
    """

    q = torch.clamp(q, min=eps)

    ce = -torch.sum(p_soft * torch.log2(q), dim=-1)

    return ce.mean()


def estimate_bpp(rate, latent_h, latent_w, image_h, image_w):
    """
    rate je prosječan broj bitova po latentnom tokenu.
    Ukupan broj latentnih tokena je latent_h * latent_w.
    bpp = total_bits / broj_piksela
    """

    total_bits = rate * latent_h * latent_w
    total_pixels = image_h * image_w

    return total_bits / total_pixels