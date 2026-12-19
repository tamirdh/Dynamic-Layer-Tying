"""Hypernetwork variant: an LSTM generates each transformer block's weights.

``IterativeGPT`` reuses a single block whose weights are generated per layer
index by ``Hypernetwork``. GPT building blocks live in ``gpt2_model`` and are
re-exported here for checkpoint compatibility.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
from gpt2_model import MLP, Block, CausalSelfAttention, GPTConfig, GPTMixin, LayerNorm
from torch.func import functional_call
from torch.nn import functional as F

__all__ = [
    "Block",
    "CausalSelfAttention",
    "GPTConfig",
    "Hypernetwork",
    "IterativeGPT",
    "IterativeGPTConfig",
    "LayerNorm",
    "MLP",
    "Reshape",
]


class Reshape(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.shape = args[0]

    def forward(self, x):
        return x.reshape(self.shape)


@dataclass
class IterativeGPTConfig(GPTConfig):
    factor: float = 1.0
    k: int = 1


class Hypernetwork(nn.Module):
    def __init__(self, config):
        super().__init__()

        # Initialize the transformer block and weight generator
        self.transformer_block = Block(config)
        self.transformer_block.requires_grad_(False)
        self.hyper_lstm = nn.LSTM(
            input_size=config.n_embd + 2, hidden_size=config.n_embd, num_layers=2, batch_first=True
        )
        self.block_weight_gen = nn.ModuleList(
            [self._create_net_for_block(p, config) for p in self.transformer_block.parameters()]
        )

    @staticmethod
    def _create_net_for_block(p: nn.Parameter, config):
        n_params = p.numel()
        if n_params < 10_000:
            net = nn.Sequential(nn.Linear(config.n_embd, 10), nn.ReLU(), nn.Linear(10, n_params))
        else:
            # input shaped [B, D]
            net = nn.Sequential(
                Reshape((-1, 4, 400)),
                nn.Linear(400, 1600),
                nn.ReLU(),
                Reshape((-1, 16, 400)),
                nn.Linear(400, 1600),
                nn.ReLU(),
                Reshape((-1, 64, 400)),
                nn.Linear(400, 1600),
                nn.ReLU(),
                Reshape((-1, 256, 400)),
                nn.Linear(400, 1600),
                nn.ReLU(),
                Reshape((-1, 1024, 400)),
                nn.Linear(400, 1600),
                nn.ReLU(),
                Reshape((-1, 4096, 400)),
                nn.Linear(400, n_params // 4096),
                nn.ReLU(),
            )
        return net

    def forward(self, x, block_num):
        # block_num: [1]
        # x: [B, L, D]
        # Take the first element in the sequence and calculate it's average
        avg_first = x[:, 0, :].mean(dim=0)  # [D]
        h_n, c_n = None, None
        block_weights = list()
        for index, module in enumerate(self.block_weight_gen):
            inner_index = torch.full([1], index, dtype=x.dtype, device=x.device)
            avg_with_block = (
                torch.cat([avg_first, block_num, inner_index]).unsqueeze(0).contiguous()
            )  # [D + 2]
            if h_n is None:
                lstm_out, (h_n, c_n) = self.hyper_lstm(avg_with_block)
            else:
                lstm_out, (h_n, c_n) = self.hyper_lstm(avg_with_block, (h_n, c_n))
            weights = module(lstm_out)
            block_weights.append(weights.flatten(0))

        # Generate weights for the transformer block
        block_weights = torch.cat(block_weights, dim=-1).squeeze(0)

        weights = self._map_weights(self.transformer_block, block_weights)
        # Pass the input through the transformer block
        x = functional_call(self.transformer_block, weights, x)
        return x, h_n, c_n

    @staticmethod
    def _map_weights(layer, weights):
        shape_dict = {name: param.shape for name, param in layer.named_parameters()}
        ptr = 0
        weights_map = dict()
        for name, param in layer.named_parameters():
            num_weights = torch.prod(torch.tensor(shape_dict[name])).item()
            new_weights = weights[ptr : ptr + num_weights].view(shape_dict[name])
            weights_map[name] = new_weights
            ptr += num_weights
        return weights_map


class IterativeGPT(GPTMixin, nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=Hypernetwork(config),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # tie embeddings to LM head
        self._init_gpt_weights()

    def _all_blocks(self):
        return [self.transformer.h.transformer_block]

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, (
            f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        )
        pos = torch.arange(0, t, dtype=torch.long, device=device)  # shape (t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx)  # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos)  # position embeddings of shape (t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        for index in range(0, self.config.n_layer):
            block_num = torch.full((1,), index, device=x.device, dtype=torch.long)
            x, h_n, c_n = self.transformer.h(x, block_num)

        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x)  # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss
