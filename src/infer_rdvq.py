import argparse
import os

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from model import RDVQModel
from losses import (
    distortion_loss,
    estimate_bpp,
    psnr_from_mse,
    hard_rate_from_logits,
    hard_prefix_rate_from_logits,
    total_tokens_from_psoft,
)


def build_args():
    p = argparse.ArgumentParser()

    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--output_dir", default="inference_outputs")

    p.add_argument("--image_size", type=int, default=128)
    p.add_argument("--num_codes", type=int, default=4096)
    p.add_argument("--latent_dim", type=int, default=32)
    p.add_argument("--base_channels", type=int, default=64)
    p.add_argument("--tau", type=float, default=0.1)

    p.add_argument("--transformer_dim", type=int, default=256)
    p.add_argument("--transformer_heads", type=int, default=8)
    p.add_argument("--transformer_layers", type=int, default=6)
    p.add_argument("--max_tokens", type=int, default=4096)

    p.add_argument(
        "--prefix_ratios",
        type=float,
        nargs="*",
        default=[0.25, 0.5, 0.75],
        help="Prefix omjeri za test-time rate adjustment.",
    )

    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--sample", action="store_true")

    return p.parse_args()


def load_image(path, image_size, device):
    tfm = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )

    image = Image.open(path).convert("RGB")
    tensor = tfm(image).unsqueeze(0).to(device)

    return tensor


def load_model(args, device):
    model = RDVQModel(
        base_channels=args.base_channels,
        latent_dim=args.latent_dim,
        num_codes=args.num_codes,
        tau=args.tau,
        transformer_dim=args.transformer_dim,
        transformer_heads=args.transformer_heads,
        transformer_layers=args.transformer_layers,
        max_tokens=args.max_tokens,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    return model


@torch.no_grad()
def main():
    args = build_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = load_model(args, device)
    x = load_image(args.image, args.image_size, device)

    out = model(x)
    x_hat = out["x_hat"]

    d_loss, d_parts = distortion_loss(x, x_hat)

    hard_rate = hard_rate_from_logits(
        out["indices_list"],
        out["logits_list"],
    )

    tokens = total_tokens_from_psoft(out["p_soft_list"])

    full_bpp = estimate_bpp(
        rate_bits_per_token=hard_rate.item(),
        total_tokens=tokens,
        image_h=x.shape[-2],
        image_w=x.shape[-1],
    )

    psnr = psnr_from_mse(d_parts["mse"].item())

    save_image(
        torch.cat([x, x_hat], dim=0),
        os.path.join(args.output_dir, "full_reconstruction.png"),
        nrow=2,
    )

    print(
        f"FULL | hard_rate={hard_rate.item():.4f} bits/token | "
        f"estimated_bpp={full_bpp:.6f} | PSNR={psnr:.2f}"
    )

    comparison = [x, x_hat]

    for ratio in args.prefix_ratios:
        prefix_result = model.reconstruct_from_prefix(
            x,
            prefix_ratio=ratio,
            temperature=args.temperature,
            top_k=args.top_k,
            sample=args.sample,
        )

        x_prefix = prefix_result["x_hat"]
        comparison.append(x_prefix)

        prefix_rate, prefix_len = hard_prefix_rate_from_logits(
            out["indices_list"],
            out["logits_list"],
            model.entropy_model,
            prefix_ratio=ratio,
        )

        prefix_bpp = estimate_bpp(
            rate_bits_per_token=prefix_rate.item(),
            total_tokens=prefix_len,
            image_h=x.shape[-2],
            image_w=x.shape[-1],
        )

        d_prefix, d_prefix_parts = distortion_loss(x, x_prefix)
        prefix_psnr = psnr_from_mse(d_prefix_parts["mse"].item())

        filename = f"prefix_{int(ratio * 100):03d}.png"

        save_image(
            torch.cat([x, x_prefix], dim=0),
            os.path.join(args.output_dir, filename),
            nrow=2,
        )

        print(
            f"PREFIX {ratio:.2f} | prefix_len={prefix_len}/{tokens} | "
            f"prefix_rate={prefix_rate.item():.4f} bits/token | "
            f"estimated_bpp={prefix_bpp:.6f} | PSNR={prefix_psnr:.2f}"
        )

    save_image(
        torch.cat(comparison, dim=0),
        os.path.join(args.output_dir, "comparison.png"),
        nrow=len(comparison),
    )

    print("Saved outputs to:", args.output_dir)


if __name__ == "__main__":
    main()