import math
import torch
import torch.nn.functional as F


def edge_loss(x, x_hat):
    x_dx = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
    x_hat_dx = torch.abs(x_hat[:, :, :, 1:] - x_hat[:, :, :, :-1])

    x_dy = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
    x_hat_dy = torch.abs(x_hat[:, :, 1:, :] - x_hat[:, :, :-1, :])

    return F.l1_loss(x_hat_dx, x_dx) + F.l1_loss(x_hat_dy, x_dy)


def distortion_loss(
    x,
    x_hat,
    lpips_fn=None,
    lambda_l1=0.5,
    lambda_edge=0.1,
    lambda_lpips=0.0,
):
    mse = F.mse_loss(x_hat, x)
    l1 = F.l1_loss(x_hat, x)
    edge = edge_loss(x, x_hat)

    total = mse + lambda_l1 * l1 + lambda_edge * edge

    lp = torch.tensor(0.0, device=x.device)

    if lpips_fn is not None and lambda_lpips > 0:
        # LPIPS očekuje slike u rasponu [-1, 1]
        lp = lpips_fn(x_hat * 2 - 1, x * 2 - 1).mean()
        total = total + lambda_lpips * lp

    return total, {
        "mse": mse.detach(),
        "l1": l1.detach(),
        "edge": edge.detach(),
        "lpips": lp.detach(),
    }


def rate_loss_from_logits(p_soft_list, logits_list):
    """
    CE(p_soft, q_psi) u bits/token.

    Ova verzija detachuje p_soft.
    Koristi se za entropy stage, kada treniramo samo entropy model.
    """

    total_ce = 0.0
    total_tokens = 0

    for p_soft, logits in zip(p_soft_list, logits_list):
        log_probs = F.log_softmax(logits, dim=-1)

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
        rate loss -> p_soft -> distances -> encoder output.
    """

    total_ce = 0.0
    total_tokens = 0

    for p_soft, logits in zip(p_soft_list, logits_list):
        log_probs = F.log_softmax(logits, dim=-1)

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


def hard_rate_from_logits(indices_list, logits_list):
    """
    Stvarni NLL hard indeksa u bits/token.

    Ovo se koristi za evaluaciju/inference, jer tada nemamo p_soft branch.
    Za svaki token uzima -log2 q_psi(stvarni_indeks).
    """

    total_nll = 0.0
    total_tokens = 0

    for indices, logits in zip(indices_list, logits_list):
        log_probs = F.log_softmax(logits, dim=-1)

        nll_bits = -log_probs.gather(
            dim=-1,
            index=indices.unsqueeze(-1),
        ).squeeze(-1) / math.log(2.0)

        total_nll = total_nll + nll_bits.sum()
        total_tokens += nll_bits.numel()

    return total_nll / total_tokens


def hard_prefix_rate_from_logits(
    indices_list,
    logits_list,
    entropy_model,
    prefix_ratio=1.0,
    prefix_length=None,
):
    """
    Procjena bpp-a za prefix transmission.

    Računa NLL samo za prvih prefix_length tokena u dependency-aware redoslijedu.
    Suffix se tretira kao dio koji entropy model generiše bez slanja.
    Ovo nije pravi arithmetic coding, ali je bolja procjena od uniformnog log2(K).
    """

    flat_indices, shapes = entropy_model.flatten_indices(indices_list)
    B, L = flat_indices.shape

    order = entropy_model.make_dependency_order(shapes, flat_indices.device)

    flat_indices = flat_indices[:, order]

    flat_logits = []

    for logits in logits_list:
        B_l, H, W, K = logits.shape
        flat_logits.append(logits.reshape(B_l, H * W, K))

    flat_logits = torch.cat(flat_logits, dim=1)[:, order, :]

    if prefix_length is None:
        prefix_length = int(round(float(prefix_ratio) * L))

    prefix_length = max(1, min(int(prefix_length), L))

    prefix_indices = flat_indices[:, :prefix_length]
    prefix_logits = flat_logits[:, :prefix_length, :]

    log_probs = F.log_softmax(prefix_logits, dim=-1)

    nll_bits = -log_probs.gather(
        dim=-1,
        index=prefix_indices.unsqueeze(-1),
    ).squeeze(-1) / math.log(2.0)

    return nll_bits.mean(), prefix_length

def total_tokens_from_psoft(p_soft_list):
    return sum(p.shape[1] * p.shape[2] for p in p_soft_list)