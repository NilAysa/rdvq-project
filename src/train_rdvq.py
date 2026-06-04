import argparse
import os

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from dataset import ImageFolderDataset
from model import RDVQModel
from losses import (
    distortion_loss,
    rate_loss_from_logits,
    rate_loss_from_logits_joint,
    estimate_bpp,
    psnr_from_mse,
    codebook_usage,
    codebook_perplexity,
    total_tokens_from_psoft,
)


def build_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--stage",
        choices=["tokenizer", "entropy", "rd"],
        default="tokenizer",
    )

    p.add_argument("--data_dir", default="data/images")
    p.add_argument("--output_dir", default="outputs_v6")
    p.add_argument("--checkpoint_dir", default="checkpoints_v6")
    p.add_argument("--load", default="")

    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)

    p.add_argument("--num_codes", type=int, default=4096)
    p.add_argument("--latent_dim", type=int, default=32)
    p.add_argument("--base_channels", type=int, default=64)

    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--lambda_rate", type=float, default=4.8)
    p.add_argument("--lambda_lpips", type=float, default=0.0)

    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--num_workers", type=int, default=2)

    return p.parse_args()


def load_checkpoint(model, optimizer, path, device, load_optimizer=False):
    if not path:
        return 0

    ckpt = torch.load(path, map_location=device)

    model.load_state_dict(
        ckpt["model_state_dict"],
        strict=False,
    )

    if (
        load_optimizer
        and optimizer is not None
        and "optimizer_state_dict" in ckpt
    ):
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    return int(ckpt.get("epoch", 0))


def configure_stage(model, stage):
    """
    stage=tokenizer:
        trenira encoder + VQ codebook + decoder
        entropy model zamrznut

    stage=entropy:
        zamrzne encoder + VQ + decoder
        trenira samo entropy model

    stage=rd:
        trenira encoder + decoder + entropy model
        codebook se zamrzne
        rate loss ide kroz p_soft nazad u encoder
    """

    if stage == "tokenizer":
        model.unfreeze_tokenizer()
        model.freeze_entropy_model()
        model.vq.unfreeze_codebook()

    elif stage == "entropy":
        model.freeze_tokenizer()
        model.unfreeze_entropy_model()

    elif stage == "rd":
        model.unfreeze_tokenizer()
        model.unfreeze_entropy_model()
        model.vq.freeze_codebook()


def train():
    args = build_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Stage:", args.stage)

    dataset = ImageFolderDataset(
        args.data_dir,
        image_size=args.image_size,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )

    model = RDVQModel(
        base_channels=args.base_channels,
        latent_dim=args.latent_dim,
        num_codes=args.num_codes,
        tau=args.tau,
        transformer_dim=256,
        transformer_heads=8,
        transformer_layers=6,
        max_tokens=4096,
    ).to(device)

    configure_stage(model, args.stage)

    lpips_fn = None

    if args.lambda_lpips > 0:
        import lpips

        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

        for p in lpips_fn.parameters():
            p.requires_grad_(False)

    trainable = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable,
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=1e-4,
    )

    load_checkpoint(
        model=model,
        optimizer=optimizer,
        path=args.load,
        device=device,
        load_optimizer=False,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()

        sums = {
            "loss": 0.0,
            "D": 0.0,
            "R": 0.0,
            "VQ": 0.0,
            "bpp": 0.0,
            "psnr": 0.0,
            "usage": 0.0,
            "perplexity": 0.0,
        }

        progress = tqdm(
            dataloader,
            desc=f"{args.stage} epoch {epoch}/{args.epochs}",
        )

        for x in progress:
            x = x.to(device, non_blocking=True)

            out = model(x)

            x_hat = out["x_hat"]
            p_soft_list = out["p_soft_list"]
            logits_list = out["logits_list"]
            indices_list = out["indices_list"]
            vq_loss = out["vq_loss"]

            d_loss, d_parts = distortion_loss(
                x,
                x_hat,
                lpips_fn=lpips_fn,
                lambda_lpips=args.lambda_lpips,
            )

            if args.stage == "tokenizer":
                # U tokenizer fazi rate samo mjerimo, ne treniramo po njemu.
                r_loss = rate_loss_from_logits(
                    p_soft_list,
                    logits_list,
                ).detach()

                total_loss = d_loss + vq_loss

            elif args.stage == "entropy":
                # Ovdje treniramo samo entropy model.
                # p_soft je detachovan unutar funkcije.
                r_loss = rate_loss_from_logits(
                    p_soft_list,
                    logits_list,
                )

                total_loss = r_loss

            else:
                # Ovo je prava RDVQ faza.
                # p_soft NIJE detachovan.
                # Rate loss sada može mijenjati encoder.
                r_loss = rate_loss_from_logits_joint(
                    p_soft_list,
                    logits_list,
                )

                total_loss = (
                    d_loss
                    + vq_loss
                    + args.lambda_rate * r_loss
                )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                trainable,
                max_norm=1.0,
            )

            optimizer.step()

            B, _, H_img, W_img = x.shape

            tokens = total_tokens_from_psoft(p_soft_list)

            bpp = estimate_bpp(
                rate_bits_per_token=r_loss.item(),
                total_tokens=tokens,
                image_h=H_img,
                image_w=W_img,
            )

            psnr = psnr_from_mse(
                d_parts["mse"].item(),
            )

            usage = codebook_usage(
                indices_list,
                args.num_codes,
            )

            perplexity = codebook_perplexity(
                indices_list,
                args.num_codes,
            )

            sums["loss"] += total_loss.item()
            sums["D"] += d_loss.item()
            sums["R"] += r_loss.item()
            sums["VQ"] += vq_loss.item()
            sums["bpp"] += bpp
            sums["psnr"] += psnr
            sums["usage"] += usage
            sums["perplexity"] += perplexity

            progress.set_postfix(
                {
                    "loss": f"{total_loss.item():.4f}",
                    "D": f"{d_loss.item():.4f}",
                    "R": f"{r_loss.item():.2f}",
                    "bpp": f"{bpp:.4f}",
                    "psnr": f"{psnr:.2f}",
                    "usage": f"{usage * 100:.1f}%",
                }
            )

        n = max(1, len(dataloader))

        print(
            f"Epoch {epoch}: "
            f"loss={sums['loss'] / n:.4f}, "
            f"D={sums['D'] / n:.4f}, "
            f"R={sums['R'] / n:.4f}, "
            f"VQ={sums['VQ'] / n:.4f}, "
            f"bpp={sums['bpp'] / n:.4f}, "
            f"psnr={sums['psnr'] / n:.2f}, "
            f"usage={(sums['usage'] / n) * 100:.2f}%, "
            f"perplexity={sums['perplexity'] / n:.2f}"
        )

        if epoch % args.save_every == 0:
            model.eval()

            with torch.no_grad():
                x_sample = next(iter(dataloader)).to(device)
                x_hat = model(x_sample)["x_hat"]

                comparison = torch.cat(
                    [x_sample[:4], x_hat[:4]],
                    dim=0,
                )

                save_image(
                    comparison,
                    f"{args.output_dir}/{args.stage}_epoch_{epoch}.png",
                    nrow=4,
                )

            torch.save(
                {
                    "epoch": epoch,
                    "stage": args.stage,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "num_codes": args.num_codes,
                    "latent_dim": args.latent_dim,
                    "tau": args.tau,
                    "lambda_rate": args.lambda_rate,
                },
                f"{args.checkpoint_dir}/{args.stage}_epoch_{epoch}.pt",
            )


if __name__ == "__main__":
    train()