"""Plain transformer baseline, plus re-exports from ``models``.

The classes from ``models`` are re-exported here (they used to be copy-pasted
into this file) so existing imports/checkpoints keep working.
"""

import math

import torch
import torch.nn as nn
from models import (
    AbsolutePositionalEncoding,
    MultiQueryAttentionLayer,
    PositionwiseFeedforwardLayer,
    Transformer,
    TransformerBlock,
    TransformerEncoder,
)

__all__ = [
    "AbsolutePositionalEncoding",
    "MultiQueryAttentionLayer",
    "PositionwiseFeedforwardLayer",
    "Transformer",
    "TransformerBlock",
    "TransformerEncoder",
    "VanillaTransformer",
]


class VanillaTransformer(nn.Module):
    """Off-the-shelf ``nn.TransformerEncoder`` language model.

    Batch-first: inputs are ``(batch, seq)`` token ids, as produced by the
    dataset loaders, and attention is causal-masked.
    """

    def __init__(
        self,
        vocab_size,
        d_model,
        nhead,
        num_layers,
        dim_feedforward,
        max_seq_len,
        pos_dropout,
        trans_dropout,
    ):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc = nn.Embedding(max_seq_len, d_model)
        self.pos_dropout = nn.Dropout(pos_dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, trans_dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # x: (batch, seq)
        seq_len = x.size(1)
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0)  # (1, seq)
        embedding = self.embed(x) * math.sqrt(self.d_model)
        x = self.pos_dropout(embedding + self.pos_enc(pos))
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)
        x = self.transformer(x, mask=causal_mask, is_causal=True)
        return self.fc_out(x), None
