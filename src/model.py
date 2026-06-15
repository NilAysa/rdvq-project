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

        self.latent_dim = latent_dim
        self.num_codes = num_codes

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

    def indices_to_quantized(self, indices):
        """
        Pretvara hard VQ indekse [B,H,W] nazad u quantized latent [B,C,H,W].
        Ovo je inference/decode put: nema p_soft, nema relaxation branch-a.
        """

        if indices.dim() != 3:
            raise ValueError(
                f"indices mora biti [B,H,W], dobiveno: {tuple(indices.shape)}"
            )

        B, H, W = indices.shape

        z_q = self.vq.codebook(indices.reshape(-1))
        z_q = z_q.reshape(B, H, W, self.latent_dim)
        z_q = z_q.permute(0, 3, 1, 2).contiguous()

        return z_q

    def decode_from_indices(self, indices_list):
        """
        Dekodira sliku isključivo iz diskretnih hard indeksa.
        To je put koji se koristi nakon kompresije/dekompresije.
        """

        z_q_list = [
            self.indices_to_quantized(indices)
            for indices in indices_list
        ]

        return self.decoder(z_q_list)

    def encode_to_indices(self, x):
        """
        Kodira sliku u hard VQ indekse.
        Vraća i z_q/p_soft jer su korisni za analizu i trening.
        """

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

        return {
            "z_list": z_list,
            "z_q_list": z_q_list,
            "indices_list": indices_list,
            "p_soft_list": p_soft_list,
            "vq_loss": torch.stack(vq_losses).mean(),
        }

    @torch.no_grad()
    def reconstruct_from_prefix(
        self,
        x,
        prefix_ratio=0.5,
        prefix_length=None,
        temperature=1.0,
        top_k=None,
        sample=False,
    ):
        """
        Test-time rate adjustment:
            1. encode x -> puni hard indeksi,
            2. zadrži samo prefix dependency-aware sekvence,
            3. entropy model predvidi ostatak indeksa,
            4. decoder rekonstruiše sliku iz completed indeksa.
        """

        encoded = self.encode_to_indices(x)
        full_indices = encoded["indices_list"]

        completed_indices = self.entropy_model.complete_indices(
            full_indices,
            prefix_ratio=prefix_ratio,
            prefix_length=prefix_length,
            temperature=temperature,
            top_k=top_k,
            sample=sample,
        )

        x_hat = self.decode_from_indices(completed_indices)

        return {
            "x_hat": x_hat,
            "full_indices_list": full_indices,
            "completed_indices_list": completed_indices,
        }

    def forward(self, x):
        encoded = self.encode_to_indices(x)

        z_q_list = encoded["z_q_list"]
        indices_list = encoded["indices_list"]
        p_soft_list = encoded["p_soft_list"]

        x_hat = self.decoder(z_q_list)
        logits_list = self.entropy_model(indices_list)

        return {
            "x_hat": x_hat,
            "z_list": encoded["z_list"],
            "z_q_list": z_q_list,
            "indices_list": indices_list,
            "p_soft_list": p_soft_list,
            "logits_list": logits_list,
            "vq_loss": encoded["vq_loss"],
        }