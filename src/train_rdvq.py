# Glavni trening fajl

import os
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from dataset import ImageFolderDataset
from model import RDVQModel
from losses import distortion_loss, rate_loss, estimate_bpp


def train():
    data_dir = "data/images"
    output_dir = "outputs_v4_transformer"
    checkpoint_dir = "checkpoints_v4_transformer"

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    image_size = 128
    batch_size = 8
    epochs = 150
    learning_rate = 2e-4

    num_codes = 512
    latent_dim = 64
    tau = 1.0
    lambda_rate = 0.001

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    dataset = ImageFolderDataset(data_dir, image_size=image_size)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    model = RDVQModel(
        latent_dim=latent_dim,
        num_codes=num_codes,
        tau=tau,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(1, epochs + 1):
        model.train()

        total_loss_sum = 0.0
        distortion_sum = 0.0
        rate_sum = 0.0
        vq_sum = 0.0
        bpp_sum = 0.0

        progress = tqdm(dataloader, desc=f"Epoch {epoch}/{epochs}")

        for x in progress:
            x = x.to(device)

            output = model(x)

            x_hat = output["x_hat"]
            p_soft = output["p_soft"]
            q = output["q"]
            vq_loss = output["vq_loss"]

            d_loss = distortion_loss(x, x_hat)
            r_loss = rate_loss(p_soft, q)

            total_loss = d_loss + vq_loss + lambda_rate * r_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            B, _, H_img, W_img = x.shape
            _, H_latent, W_latent, _ = p_soft.shape

            bpp = estimate_bpp(
                rate=r_loss.item(),
                latent_h=H_latent,
                latent_w=W_latent,
                image_h=H_img,
                image_w=W_img,
            )

            total_loss_sum += total_loss.item()
            distortion_sum += d_loss.item()
            rate_sum += r_loss.item()
            vq_sum += vq_loss.item()
            bpp_sum += bpp

            progress.set_postfix({
                "loss": f"{total_loss.item():.4f}",
                "D": f"{d_loss.item():.4f}",
                "R": f"{r_loss.item():.4f}",
                "bpp": f"{bpp:.4f}",
            })

        n = len(dataloader)

        print(
            f"Epoch {epoch}: "
            f"loss={total_loss_sum/n:.4f}, "
            f"D={distortion_sum/n:.4f}, "
            f"R={rate_sum/n:.4f}, "
            f"VQ={vq_sum/n:.4f}, "
            f"bpp={bpp_sum/n:.4f}"
        )

        # Sačuvaj primjer rekonstrukcije
        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                x_sample = next(iter(dataloader)).to(device)
                out = model(x_sample)
                x_hat = out["x_hat"]

                comparison = torch.cat([x_sample[:4], x_hat[:4]], dim=0)
                save_image(comparison, f"{output_dir}/epoch_{epoch}.png", nrow=4)

            torch.save(
                model.state_dict(),
                f"{checkpoint_dir}/rdvq_epoch_{epoch}.pt"
            )


if __name__ == "__main__":
    train()