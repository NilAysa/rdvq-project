import math
import torch
import torch.nn.functional as F


def distortion_loss(x, x_hat):
    return F.mse_loss(x_hat, x)


def rate_loss_from_logits(p_soft_list, logits_list):
    """
    Stabilan rate loss u bitovima po tokenu.

    p_soft_list: lista [B, H, W, K]
    logits_list: lista [B, H, W, K]
    """

    total_ce = 0.0
    total_tokens = 0

    for p_soft, logits in zip(p_soft_list, logits_list):
        log_probs = F.log_softmax(logits, dim=-1)

        ce_bits = -torch.sum(p_soft * log_probs, dim=-1) / math.log(2.0)

        total_ce = total_ce + ce_bits.sum()
        total_tokens = total_tokens + ce_bits.numel()

    return total_ce / total_tokens


def estimate_bpp(rate_bits_per_token, total_tokens, image_h, image_w):
    total_bits = rate_bits_per_token * total_tokens
    total_pixels = image_h * image_w

    return total_bits / total_pixels


def psnr_from_mse(mse):
    if mse <= 0:
        return 99.0

    return 10.0 * math.log10(1.0 / mse)


def codebook_usage(indices_list, num_codes):
    with torch.no_grad():
        all_indices = torch.cat(
            [indices.reshape(-1) for indices in indices_list],
            dim=0,
        )

        used = torch.unique(all_indices).numel()

        return used / num_codes


def codebook_perplexity(indices_list, num_codes):
    with torch.no_grad():
        all_indices = torch.cat(
            [indices.reshape(-1) for indices in indices_list],
            dim=0,
        )

        counts = torch.bincount(all_indices, minlength=num_codes).float()
        probs = counts / counts.sum().clamp_min(1.0)

        entropy = -(probs * torch.log(probs.clamp_min(1e-10))).sum()

        return torch.exp(entropy).item()