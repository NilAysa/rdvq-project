import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerEntropyModel(nn.Module):
    """
    Dependency-aware masked autoregressive entropy model za multi-scale VQ indekse.

    Ulaz:
        indices_list = [z64_indices, z32_indices, z16_indices]
        gdje je svaki tensor oblika [B, H, W].

    Izlaz:
        logits_list, istog oblika po skalama:
            [B, H, W, K]

    Bitna razlika u odnosu na obični causal Transformer:
        - prvo se za svaku skalu pravi prostorni/tile ordering,
        - zatim se skale spajaju coarse-to-fine,
        - Transformer predviđa tokene u tom dependency-aware redoslijedu.

    Ovo je praktična verzija ideje iz rada: order vector o + mask M=(o > o^T).
    Implementacijski koristimo reorder + standardnu causal masku, što je ekvivalentno
    autoregresivnom maskiranju nad definisanim redoslijedom tokena.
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

    @staticmethod
    def _spatial_tile_order(H, W, grid, device):
        """
        Pravi redoslijed indeksa unutar jedne skale.

        Umjesto čistog raster scan-a preko cijele skale, sliku dijelimo na tile-ove.
        Tile-ovi idu row-major, a tokeni unutar tile-a također row-major.
        Finer skale dobijaju više tile-ova, pa se lokalne strukture grupišu.
        """

        grid_h = max(1, min(int(grid), H))
        grid_w = max(1, min(int(grid), W))

        rows = torch.arange(H, device=device)
        cols = torch.arange(W, device=device)

        row_bucket = torch.div(rows * grid_h, H, rounding_mode="floor")
        col_bucket = torch.div(cols * grid_w, W, rounding_mode="floor")

        order = []

        for bh in range(grid_h):
            row_ids = torch.nonzero(row_bucket == bh, as_tuple=False).flatten()

            for bw in range(grid_w):
                col_ids = torch.nonzero(col_bucket == bw, as_tuple=False).flatten()

                if row_ids.numel() == 0 or col_ids.numel() == 0:
                    continue

                rr, cc = torch.meshgrid(row_ids, col_ids, indexing="ij")
                flat = rr.reshape(-1) * W + cc.reshape(-1)
                order.append(flat)

        if len(order) == 0:
            return torch.arange(H * W, device=device)

        return torch.cat(order, dim=0).long()

    @classmethod
    def make_dependency_order(cls, shapes, device):
        """
        Vraća permutaciju nad flattenovanim concat tokenima.

        Originalni flatten redoslijed je:
            [svi tokeni skale 0] + [svi tokeni skale 1] + [svi tokeni skale 2]

        Novi redoslijed je i dalje coarse-to-fine, ali unutar svake skale koristi
        prostorni tile ordering. Za tri skale tipično bude:
            z64 -> grid 1
            z32 -> grid 2
            z16 -> grid 4
        """

        order_parts = []
        offset = 0

        for scale_idx, (H, W) in enumerate(shapes):
            grid = 2 ** scale_idx
            local_order = cls._spatial_tile_order(H, W, grid=grid, device=device)
            order_parts.append(local_order + offset)
            offset += H * W

        return torch.cat(order_parts, dim=0).long()

    @staticmethod
    def causal_mask(length, device):
        mask = torch.triu(
            torch.ones(length, length, device=device),
            diagonal=1,
        )

        return mask.masked_fill(mask == 1, float("-inf"))

    def flatten_indices(self, indices_list):
        flats = []
        shapes = []

        for indices in indices_list:
            if indices.dim() != 3:
                raise ValueError(
                    f"Svaki indices tensor mora biti [B,H,W], dobiveno: {tuple(indices.shape)}"
                )

            B, H, W = indices.shape
            flats.append(indices.reshape(B, H * W))
            shapes.append((H, W))

        return torch.cat(flats, dim=1), shapes

    def split_sequence(self, sequence, shapes):
        """
        sequence: [B, L] ili [B, L, C]
        vraća listu po skalama u originalnom spatial obliku.
        """

        out = []
        start = 0
        B = sequence.shape[0]

        for H, W in shapes:
            length = H * W
            part = sequence[:, start:start + length]

            if sequence.dim() == 2:
                out.append(part.reshape(B, H, W))
            else:
                C = sequence.shape[-1]
                out.append(part.reshape(B, H, W, C))

            start += length

        return out

    def _run_transformer_on_input_tokens(self, input_tokens):
        """
        input_tokens: [B, T], gdje T može biti puni L ili kraći prefix tokom generisanja.
        Vraća logits [B, T, num_codes].
        """

        B, T = input_tokens.shape

        if T > self.max_tokens:
            raise ValueError(
                f"Broj tokena je {T}, a max_tokens={self.max_tokens}. "
                f"Povećaj max_tokens ili smanji image_size."
            )

        positions = torch.arange(
            T,
            device=input_tokens.device,
        ).unsqueeze(0).expand(B, T)

        x = self.token_embedding(input_tokens)
        x = x + self.position_embedding(positions)

        mask = self.causal_mask(T, input_tokens.device)

        x = self.transformer(x, mask=mask)

        return self.output_proj(x)

    def forward(self, indices_list):
        target_tokens, shapes = self.flatten_indices(indices_list)
        B, L = target_tokens.shape

        if L > self.max_tokens:
            raise ValueError(
                f"Broj tokena je {L}, a max_tokens={self.max_tokens}. "
                f"Povećaj max_tokens ili smanji image_size."
            )

        order = self.make_dependency_order(shapes, target_tokens.device)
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

        logits_reordered = self._run_transformer_on_input_tokens(input_tokens)

        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(L, device=target_tokens.device)

        logits_original = logits_reordered[:, inv_order, :]

        return self.split_sequence(logits_original, shapes)

    @torch.no_grad()
    def complete_indices(
        self,
        indices_list,
        prefix_ratio=0.5,
        prefix_length=None,
        temperature=1.0,
        top_k=None,
        sample=False,
    ):
        """
        Test-time rate control: zadrži samo prefix hard indeksa, a suffix popuni
        autoregresivno pomoću entropy modela.

        Args:
            indices_list: puni indeksi iz encodera; koriste se samo da uzmemo prefix.
            prefix_ratio: koliki dio dependency-aware sekvence se šalje.
            prefix_length: ako je zadat, ima prioritet nad prefix_ratio.
            temperature: sampling temperatura.
            top_k: ako je zadat, ograniči sampling/argmax na top-k kandidata.
            sample: False = greedy argmax, True = multinomial sampling.

        Returns:
            completed_indices_list: lista [B,H,W] po skalama, gdje prefix dolazi iz
            originalnih indeksa, a suffix je predikcija modela.
        """

        was_training = self.training
        self.eval()

        target_tokens, shapes = self.flatten_indices(indices_list)
        B, L = target_tokens.shape
        device = target_tokens.device

        order = self.make_dependency_order(shapes, device)

        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(L, device=device)

        target_reordered = target_tokens[:, order]

        if prefix_length is None:
            prefix_length = int(round(float(prefix_ratio) * L))

        prefix_length = max(0, min(int(prefix_length), L))

        generated = torch.empty(
            B,
            L,
            dtype=torch.long,
            device=device,
        )

        if prefix_length > 0:
            generated[:, :prefix_length] = target_reordered[:, :prefix_length]

        for t in range(prefix_length, L):
            if t == 0:
                input_tokens = torch.full(
                    (B, 1),
                    self.bos_token_id,
                    dtype=torch.long,
                    device=device,
                )
            else:
                bos = torch.full(
                    (B, 1),
                    self.bos_token_id,
                    dtype=torch.long,
                    device=device,
                )

                input_tokens = torch.cat(
                    [bos, generated[:, :t]],
                    dim=1,
                )

            logits = self._run_transformer_on_input_tokens(input_tokens)
            next_logits = logits[:, -1, :]

            if temperature is not None and temperature > 0:
                next_logits = next_logits / float(temperature)

            if top_k is not None and int(top_k) > 0:
                k = min(int(top_k), next_logits.shape[-1])
                values, indices = torch.topk(next_logits, k=k, dim=-1)

                filtered = torch.full_like(next_logits, float("-inf"))
                filtered.scatter_(dim=-1, index=indices, src=values)
                next_logits = filtered

            if sample:
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                next_token = torch.argmax(next_logits, dim=-1)

            generated[:, t] = next_token

        completed_original = generated[:, inv_order]
        completed_list = self.split_sequence(completed_original, shapes)

        if was_training:
            self.train()

        return completed_list