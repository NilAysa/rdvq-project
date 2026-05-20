import torch
import torch.nn as nn


class TransformerEntropyModel(nn.Module):
    """
    Multi-scale autoregressive entropy model.

    Prima hard VQ indekse iz više skala:
    [indices64, indices32, indices16]

    Redoslijed je coarse-to-fine:
    prvo 64x skala, zatim 32x, zatim 16x.
    """

    def __init__(
        self,
        num_codes=512,
        embed_dim=128,
        num_heads=4,
        num_layers=4,
        mlp_dim=256,
        max_tokens=1024,
        dropout=0.1,
    ):
        super().__init__()

        self.num_codes = num_codes
        self.embed_dim = embed_dim
        self.max_tokens = max_tokens

        self.bos_token_id = num_codes

        self.token_embedding = nn.Embedding(num_codes + 1, embed_dim)
        self.position_embedding = nn.Embedding(max_tokens, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.output_proj = nn.Linear(embed_dim, num_codes)

    def make_causal_mask(self, length, device):
        mask = torch.triu(
            torch.ones(length, length, device=device),
            diagonal=1,
        )

        mask = mask.masked_fill(mask == 1, float("-inf"))

        return mask

    def flatten_indices(self, indices_list):
        flats = []
        shapes = []

        for indices in indices_list:
            B, H, W = indices.shape

            flats.append(indices.reshape(B, H * W))
            shapes.append((H, W))

        sequence = torch.cat(flats, dim=1)

        return sequence, shapes

    def split_logits(self, logits_sequence, shapes):
        logits_list = []
        start = 0

        for H, W in shapes:
            length = H * W

            part = logits_sequence[:, start:start + length, :]
            part = part.reshape(
                logits_sequence.shape[0],
                H,
                W,
                self.num_codes,
            )

            logits_list.append(part)
            start += length

        return logits_list

    def forward(self, indices_list):
        target_tokens, shapes = self.flatten_indices(indices_list)

        B, L = target_tokens.shape

        if L > self.max_tokens:
            raise ValueError(
                f"Broj tokena je {L}, ali max_tokens je {self.max_tokens}. "
                f"Povećaj max_tokens u TransformerEntropyModel."
            )

        bos = torch.full(
            (B, 1),
            self.bos_token_id,
            dtype=torch.long,
            device=target_tokens.device,
        )

        input_tokens = torch.cat(
            [bos, target_tokens[:, :-1]],
            dim=1,
        )

        positions = torch.arange(L, device=target_tokens.device).unsqueeze(0)
        positions = positions.expand(B, L)

        x = self.token_embedding(input_tokens)
        x = x + self.position_embedding(positions)

        causal_mask = self.make_causal_mask(L, target_tokens.device)

        x = self.transformer(
            x,
            mask=causal_mask,
        )

        logits_sequence = self.output_proj(x)

        logits_list = self.split_logits(logits_sequence, shapes)

        return logits_list