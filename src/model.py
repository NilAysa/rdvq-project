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
        base_channels=64,
        latent_dim=32,
        num_codes=4096,
        beta=0.25,
        tau=0.1,
        transformer_dim=256,
        transformer_heads=8,
        transformer_layers=6,
        max_tokens=4096,
    ):
        super().__init__()

        self.encoder = Encoder(
            in_channels=image_channels,
            base_channels=base_channels,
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
            base_channels=base_channels,
            latent_dim=latent_dim,
        )

        self.entropy_model = TransformerEntropyModel(
            num_codes=num_codes,
            embed_dim=transformer_dim,
            num_heads=transformer_heads,
            num_layers=transformer_layers,
            mlp_dim=transformer_dim * 4,
            max_tokens=max_tokens,
            dropout=0.1,
        )

    def freeze_tokenizer(self):
        for module in [self.encoder, self.vq, self.decoder]:
            for p in module.parameters():
                p.requires_grad_(False)

    def unfreeze_tokenizer(self):
        for module in [self.encoder, self.vq, self.decoder]:
            for p in module.parameters():
                p.requires_grad_(True)

    def freeze_entropy_model(self):
        for p in self.entropy_model.parameters():
            p.requires_grad_(False)

    def unfreeze_entropy_model(self):
        for p in self.entropy_model.parameters():
            p.requires_grad_(True)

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

        return {
            "x_hat": x_hat,
            "z_list": z_list,
            "z_q_list": z_q_list,
            "indices_list": indices_list,
            "p_soft_list": p_soft_list,
            "logits_list": logits_list,
            "vq_loss": torch.stack(vq_losses).mean(),
        }