"""
The set-to-distance transformer (§4).

Design constraints that are not negotiable, because the paper's claims rest on them:

  * No positional encodings. Permutation invariance is architectural, not learned
    (§3.5). `tests/test_model.py` asserts that shuffling a set permutes the outputs
    identically -- easy to break with a stray arange.
  * Discrete per-city embedding rows, small-magnitude init. No coordinate information
    enters the model anywhere, so any spatial structure was induced from distance
    supervision alone.
  * A shared *linear* readout head at every non-source position. Deliberately minimal
    so that all computation is forced upstream into the residual stream, where the §7
    probes can see it. Making this an MLP is an ablation, not an improvement.

`d_embed` (the embedding-table width, the quantity §10 wants small enough to preclude a
lookup but large enough for coordinates) is separated from `d_model` (the transformer
width) so the two can be swept independently. The probes target the `d_embed` table.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    n_cities: int
    d_embed: int = 16
    d_model: int = 128
    n_layers: int = 6
    n_heads: int = 4
    d_ff: int = 512
    dropout: float = 0.0
    embed_init_std: float = 0.02
    # Task 45 Stage 1: path to an .npz holding `E_init` [n_cities, d_embed], written
    # over the random draw after it is made. `None` is the ordinary random init and is
    # what every run before Task 45 used, so an old config still loads unchanged. This
    # is the ONLY field the prior-injected arm changes -- the config diff against the
    # §33 baseline is required to contain exactly this one entry.
    embed_init: str | None = None
    # Task 46 Arm 1: path to an .npz holding `P` [n_cities, d_embed] and `R`
    # [d_embed, 3]. When set, the training loop re-imposes  E <- E - (E R) Rᵀ + P
    # after every optimizer step, which holds the component of the table inside
    # span(R) frozen at P while leaving the orthogonal complement fully trainable.
    # `None` is the ordinary unconstrained table, so every earlier config still loads.
    # This is the second and last field the subspace-pinned arm changes.
    embed_pin: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


class SetTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        # The object of study. One row per city, initialized small: §4 predicts a long
        # plateau because random high-dimensional init leaves every city near-equidistant
        # from every other, and a large init makes that plateau longer.
        self.embed = nn.Embedding(cfg.n_cities, cfg.d_embed)
        nn.init.normal_(self.embed.weight, std=cfg.embed_init_std)
        if cfg.embed_init:
            # Drawn first and then overwritten, deliberately: the random draw still
            # consumes the same torch RNG stream, so `source_vec` and every encoder
            # weight get the draws they would have got. Only the table changes.
            e = np.load(cfg.embed_init)["E_init"]
            if e.shape != (cfg.n_cities, cfg.d_embed):
                raise ValueError(f"embed_init {cfg.embed_init} has shape {e.shape}, "
                                 f"expected {(cfg.n_cities, cfg.d_embed)}")
            with torch.no_grad():
                self.embed.weight.copy_(torch.from_numpy(e.astype("float32")))

        self.proj = (nn.Linear(cfg.d_embed, cfg.d_model)
                     if cfg.d_embed != cfg.d_model else nn.Identity())

        # The source flag is an added learned vector, not a concatenated feature, so
        # the token's identity representation and its role representation live in the
        # same space -- which is what makes "source-relative displacement" (§7.2) a
        # meaningful probe target.
        self.source_vec = nn.Parameter(torch.zeros(cfg.d_model))
        nn.init.normal_(self.source_vec, std=cfg.embed_init_std)

        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model, nhead=cfg.n_heads, dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout, activation="gelu", batch_first=True,
            norm_first=True)                      # pre-LN
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, 1)

    # ------------------------------------------------------------------
    def embed_tokens(self, city_ids: torch.Tensor, is_source: torch.Tensor,
                     pad_mask: torch.Tensor) -> torch.Tensor:
        """
        city_ids [B, N] (padding may hold any value -- it is masked), is_source [B, N]
        bool, pad_mask [B, N] True where the token is real.
        """
        safe = torch.where(pad_mask, city_ids, torch.zeros_like(city_ids))
        h = self.proj(self.embed(safe))
        h = h + is_source.unsqueeze(-1).to(h.dtype) * self.source_vec
        return h * pad_mask.unsqueeze(-1).to(h.dtype)

    def forward(self, city_ids: torch.Tensor, is_source: torch.Tensor,
                pad_mask: torch.Tensor, return_hidden: bool = False):
        """
        Returns predicted (normalized) log travel distance at every position, [B, N].
        Positions that are padding or the source are meaningless and must be masked by
        the caller.
        """
        h = self.embed_tokens(city_ids, is_source, pad_mask)
        # nn.Transformer wants True == "ignore this key"
        key_padding = ~pad_mask
        h = self.encoder(h, src_key_padding_mask=key_padding)
        h = self.norm(h)
        out = self.head(h).squeeze(-1)
        return (out, h) if return_hidden else out

    @torch.no_grad()
    def hidden_states(self, city_ids: torch.Tensor, is_source: torch.Tensor,
                      pad_mask: torch.Tensor) -> list[torch.Tensor]:
        """
        Residual stream after every layer, including layer 0 (the embedding itself).

        This is the §7.2 probe site list: the accuracy-vs-depth curve is itself a result
        -- flat from layer 0 means storage plus arithmetic, rising means in-context
        construction.
        """
        h = self.embed_tokens(city_ids, is_source, pad_mask)
        states = [h]
        key_padding = ~pad_mask
        for layer in self.encoder.layers:
            h = layer(h, src_key_padding_mask=key_padding)
            states.append(h)
        return states


def masked_mse(pred: torch.Tensor, target: torch.Tensor,
               mask: torch.Tensor) -> torch.Tensor:
    """
    MSE over labelled positions only. Unreachable positions, padding, the source, and
    Split-B held-out pairs are all folded into `mask` by the caller and contribute
    exactly zero gradient.
    """
    m = mask.to(pred.dtype)
    denom = m.sum().clamp(min=1.0)
    return (((pred - target) ** 2) * m).sum() / denom


def count_params(model: nn.Module) -> dict:
    emb = model.embed.weight.numel()
    total = sum(p.numel() for p in model.parameters())
    return {"total": total, "embedding_table": emb, "rest": total - emb}
