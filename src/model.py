# Spajanje encoder, VQ, decoder i entropy model

import torch.nn as nn

from encoder import Encoder
from decoder import Decoder
from vq import VectorQuantizer
from entropy_model import MaskedCNNEntropyModel


class RDVQModel(nn.Module):
    def __init__(
        self,
        image_channels=3,
        hidden_channels=128,
        latent_dim=64,
        num_codes=512,
        beta=0.25,
        tau=1.0,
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

        self.entropy_model = MaskedCNNEntropyModel(
            num_codes=num_codes,
            embedding_dim=64,
            hidden_dim=128,
        )

    def forward(self, x):
        z = self.encoder(x)

        z_q, indices, p_soft, vq_loss = self.vq(z)

        x_hat = self.decoder(z_q)

        q = self.entropy_model(indices)
        # Jer entropy model sada koristi: hard tokene da predviđa druge tokene.

        return {
            "x_hat": x_hat,
            "z": z,
            "z_q": z_q,
            "indices": indices,
            "p_soft": p_soft,
            "q": q,
            "vq_loss": vq_loss,
        }