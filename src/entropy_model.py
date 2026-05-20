import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerEntropyModel(nn.Module):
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

        # +1 zato što dodajemo BOS token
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
        """
        Causal mask:
        token na poziciji t smije gledati samo pozicije <= t.
        Buduće pozicije su blokirane.
        """

        mask = torch.triu(
            torch.ones(length, length, device=device),
            diagonal=1,
        )

        mask = mask.masked_fill(mask == 1, float("-inf"))

        return mask

    def forward(self, indices):
        """
        indices: [B, H, W]
        returns q: [B, H, W, K]
        """

        B, H, W = indices.shape
        L = H * W

        if L > self.max_tokens:
            raise ValueError(
                f"Broj tokena je {L}, ali max_tokens je {self.max_tokens}. "
                f"Povećaj max_tokens u TransformerEntropyModel."
            )

        # [B, H, W] -> [B, L]
        target_tokens = indices.view(B, L)

        # Shifted input:
        # model na poziciji 0 dobija BOS,
        # na poziciji 1 dobija token 0,
        # na poziciji 2 dobija token 1, itd.
        bos = torch.full(
            (B, 1),
            self.bos_token_id,
            dtype=torch.long,
            device=indices.device,
        )

        input_tokens = torch.cat(
            [bos, target_tokens[:, :-1]],
            dim=1,
        )

        positions = torch.arange(L, device=indices.device).unsqueeze(0)
        positions = positions.expand(B, L)

        x = self.token_embedding(input_tokens)
        x = x + self.position_embedding(positions)

        causal_mask = self.make_causal_mask(L, indices.device)

        x = self.transformer(
            x,
            mask=causal_mask,
        )

        logits = self.output_proj(x)

        # [B, L, K] -> [B, H, W, K]
        logits = logits.view(B, H, W, self.num_codes)

        q = F.softmax(logits, dim=-1)

        return q