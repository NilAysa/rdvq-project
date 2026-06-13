import math

import torch
import torch.nn.functional as F


def edge_loss(x, x_hat):
    """
    Ostavljeno kao pomoćna funkcija ako kasnije bude trebalo,
    ali paper-like distortion_loss ispod ga trenutno ne koristi.
    """

    x_dx = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
    x_hat_dx = torch.abs(x_hat[:, :, :, 1:] - x_hat[:, :, :, :-1])

    x_dy = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
    x_hat_dy = torch.abs(x_hat[:, :, 1:, :] - x_hat[:, :, :-1, :])

    return F.l1_loss(x_hat_dx, x_dx) + F.l1_loss(x_hat_dy, x_dy)


def distortion_loss(
    x,
    x_hat,
    lpips_fn=None,
    lambda_lpips=1.0,
):
    """
    Paper-like reconstruction/distortion loss:

        L_D = MSE + lambda_lpips * LPIPS

    VQ/codebook loss se dodaje u train_rdvq.py preko vq_loss.
    GAN generator loss se dodaje u train_rdvq.py preko lambda_gan.
    """

    mse = F.mse_loss(x_hat, x)

    lp = torch.tensor(
        0.0,
        device=x.device,
    )

    if lpips_fn is not None and lambda_lpips > 0:
        # LPIPS očekuje slike u rasponu [-1, 1].
        lp = lpips_fn(
            x_hat * 2 - 1,
            x * 2 - 1,
        ).mean()

    total = mse + lambda_lpips * lp

    return total, {
        "mse": mse.detach(),
        "lpips": lp.detach(),
    }


def discriminator_loss(real_logits, fake_logits):
    """
    Binary cross-entropy loss za discriminator.

    real_logits treba ići prema 1,
    fake_logits treba ići prema 0.
    """

    real_loss = F.binary_cross_entropy_with_logits(
        real_logits,
        torch.ones_like(real_logits),
    )

    fake_loss = F.binary_cross_entropy_with_logits(
        fake_logits,
        torch.zeros_like(fake_logits),
    )

    return 0.5 * (real_loss + fake_loss)


def generator_gan_loss(fake_logits):
    """
    Generator želi da discriminator rekonstrukcije tretira kao realne slike.
    """

    return F.binary_cross_entropy_with_logits(
        fake_logits,
        torch.ones_like(fake_logits),
    )


def rate_loss_from_logits(p_soft_list, logits_list):
    """
    CE(p_soft, q_psi) u bits/token.

    Ova verzija detachuje p_soft.
    Koristi se za entropy stage, kada treniramo samo entropy model.
    """

    total_ce = 0.0
    total_tokens = 0

    for p_soft, logits in zip(p_soft_list, logits_list):
        log_probs = F.log_softmax(
            logits,
            dim=-1,
        )

        ce_bits = -torch.sum(
            p_soft.detach() * log_probs,
            dim=-1,
        ) / math.log(2.0)

        total_ce = total_ce + ce_bits.sum()
        total_tokens += ce_bits.numel()

    return total_ce / total_tokens


def rate_loss_from_logits_joint(p_soft_list, logits_list):
    """
    CE(p_soft, q_psi) u bits/token.

    Ova verzija NE detachuje p_soft.
    Koristi se u RD stage-u.

    Ovo je glavna RDVQ stvar:

        rate loss -> p_soft -> distances -> encoder output
    """

    total_ce = 0.0
    total_tokens = 0

    for p_soft, logits in zip(p_soft_list, logits_list):
        log_probs = F.log_softmax(
            logits,
            dim=-1,
        )

        ce_bits = -torch.sum(
            p_soft * log_probs,
            dim=-1,
        ) / math.log(2.0)

        total_ce = total_ce + ce_bits.sum()
        total_tokens += ce_bits.numel()

    return total_ce / total_tokens


def estimate_bpp(rate_bits_per_token, total_tokens, image_h, image_w):
    return (rate_bits_per_token * total_tokens) / (image_h * image_w)


def psnr_from_mse(mse):
    if mse <= 0:
        return 99.0

    return 10.0 * math.log10(1.0 / mse)


def codebook_usage(indices_list, num_codes):
    with torch.no_grad():
        all_indices = torch.cat(
            [idx.reshape(-1) for idx in indices_list],
            dim=0,
        )

        return torch.unique(all_indices).numel() / num_codes


def codebook_perplexity(indices_list, num_codes):
    with torch.no_grad():
        all_indices = torch.cat(
            [idx.reshape(-1) for idx in indices_list],
            dim=0,
        )

        counts = torch.bincount(
            all_indices,
            minlength=num_codes,
        ).float()

        probs = counts / counts.sum().clamp_min(1.0)

        entropy = -(
            probs * torch.log(probs.clamp_min(1e-10))
        ).sum()

        return torch.exp(entropy).item()


def total_tokens_from_psoft(p_soft_list):
    return sum(
        p.shape[1] * p.shape[2]
        for p in p_soft_list
    )