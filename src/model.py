import torch
import torch.nn as nn

from encoder import Encoder
from decoder import Decoder
from vq import VectorQuantizer
from entropy_model import TransformerEntropyModel


class RDVQModel(nn.Module):
    def __init__(
        self,
        image_channels=3,
        hidden_channels=128,
        latent_dim=64,
        num_codes=512,
        beta=0.25,
        tau=1.0,
        transformer_dim=128,
        transformer_heads=4,
        transformer_layers=4,
        max_tokens=1024,
    ):
        super().__init__()

        self.encoder = Encoder(
            in_channels=image_channels,
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
        )

        self.vq = VectorQuantizer(
            num_codes=num_codes,
            latent_dim=latent_dim,
            beta=beta,
            tau=tau,
        )

        self.decoder = Decoder(
            out_channels=image_channels,
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
        )

        self.entropy_model = TransformerEntropyModel(
            num_codes=num_codes,
            embed_dim=transformer_dim,
            num_heads=transformer_heads,
            num_layers=transformer_layers,
            mlp_dim=transformer_dim * 2,
            max_tokens=max_tokens,
            dropout=0.1,
        )

    def forward(self, x):
        z_list = self.encoder(x)

        z_q_list = []
        indices_list = []
        p_soft_list = []
        vq_losses = []

        for z in z_list:
            z_q, indices, p_soft, vq_loss = self.vq(z)

            z_q_list.append(z_q)
            indices_list.append(indices)
            p_soft_list.append(p_soft)
            vq_losses.append(vq_loss)

        x_hat = self.decoder(z_q_list)

        logits_list = self.entropy_model(indices_list)

        vq_loss_total = torch.stack(vq_losses).mean()

        return {
            "x_hat": x_hat,
            "z_list": z_list,
            "z_q_list": z_q_list,
            "indices_list": indices_list,
            "p_soft_list": p_soft_list,
            "logits_list": logits_list,
            "vq_loss": vq_loss_total,
        }