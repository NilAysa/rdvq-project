import torch
import torch.nn as nn


class TransformerEntropyModel(nn.Module):
    """
    Masked autoregressive entropy model za multi-scale VQ indekse.

    Ulaz:
        indices_list = [z64_indices, z32_indices, z16_indices]

    Izlaz:
        logits_list, istog oblika po skalama:
            [B,H,W,K]
    """

    def __init__(
        self,
        num_codes=4096,
        embed_dim=256,
        num_heads=8,
        num_layers=6,
        mlp_dim=1024,
        max_tokens=4096,
        dropout=0.1,
    ):
        super().__init__()

        self.num_codes = num_codes
        self.max_tokens = max_tokens

        # dodatni BOS token
        self.bos_token_id = num_codes

        self.token_embedding = nn.Embedding(num_codes + 1, embed_dim)
        self.position_embedding = nn.Embedding(max_tokens, embed_dim)

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
        )

        self.output_proj = nn.Linear(embed_dim, num_codes)

    def flatten_indices(self, indices_list):
        flats = []
        shapes = []

        for indices in indices_list:
            B, H, W = indices.shape
            flats.append(indices.reshape(B, H * W))
            shapes.append((H, W))

        return torch.cat(flats, dim=1), shapes

    @staticmethod
    def make_scale_offsets(shapes, device):
        """
        Trenutno je redoslijed:
            svi z64 tokeni,
            zatim svi z32 tokeni,
            zatim svi z16 tokeni.

        Ovo je coarse-to-fine ordering.
        """

        order = []
        offset = 0

        for H, W in shapes:
            n = H * W
            order.append(torch.arange(offset, offset + n, device=device))
            offset += n

        return torch.cat(order, dim=0)

    @staticmethod
    def causal_mask(length, device):
        mask = torch.triu(
            torch.ones(length, length, device=device),
            diagonal=1,
        )

        return mask.masked_fill(mask == 1, float("-inf"))

    def split_logits(self, logits_sequence, shapes):
        logits_list = []
        start = 0
        B = logits_sequence.shape[0]

        for H, W in shapes:
            length = H * W
            part = logits_sequence[:, start:start + length, :]
            logits_list.append(part.reshape(B, H, W, self.num_codes))
            start += length

        return logits_list

    def forward(self, indices_list):
        target_tokens, shapes = self.flatten_indices(indices_list)

        B, L = target_tokens.shape

        if L > self.max_tokens:
            raise ValueError(
                f"Broj tokena je {L}, a max_tokens={self.max_tokens}. "
                f"Povećaj max_tokens ili smanji image_size."
            )

        order = self.make_scale_offsets(
            shapes,
            target_tokens.device,
        )

        target_reordered = target_tokens[:, order]

        bos = torch.full(
            (B, 1),
            self.bos_token_id,
            dtype=torch.long,
            device=target_tokens.device,
        )

        input_tokens = torch.cat(
            [bos, target_reordered[:, :-1]],
            dim=1,
        )

        positions = torch.arange(
            L,
            device=target_tokens.device,
        ).unsqueeze(0).expand(B, L)

        x = self.token_embedding(input_tokens)
        x = x + self.position_embedding(positions)

        mask = self.causal_mask(L, target_tokens.device)

        x = self.transformer(x, mask=mask)

        logits_reordered = self.output_proj(x)

        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(L, device=target_tokens.device)

        logits_sequence = logits_reordered[:, inv_order, :]

        return self.split_logits(logits_sequence, shapes)