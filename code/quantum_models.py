"""Models with dynamically tied layers (the paper's method) plus baselines.

``DynamicGPT`` is the main model: a GPT whose layers can be tied to earlier
layers at training time under DQN control (see ``dqn_trainer``).
``CustomBert``/``CustomLLAMA2``/``CustomVit`` wrap Hugging Face models with
the same tying interface. ``QuantumGPT`` is an earlier paired-block variant.

GPT building blocks live in ``gpt2_model`` and are re-exported here so old
full-model checkpoints (which pickle ``quantum_models.Block`` etc.) load.
"""

import torch
import torch.nn as nn
import transformers
from gpt2_model import MLP, Block, CausalSelfAttention, GPTConfig, GPTMixin, LayerNorm
from torch.nn import functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

__all__ = [
    "Block",
    "CausalSelfAttention",
    "CustomBert",
    "CustomLLAMA2",
    "CustomVit",
    "DynamicGPT",
    "GPTConfig",
    "LayerNorm",
    "LayerTyingMixin",
    "MLP",
    "QuantumGPT",
]


class LayerTyingMixin:
    """Dynamic layer tying shared by DynamicGPT and the HF wrappers.

    Each subclass provides ``_layers()`` returning its list of blocks.
    ``self.state[layer]`` records what ``layer`` is tied to (itself if
    trainable).

    Action encoding (chosen by the DQN, see ``dqn_common``):
      * ``action == -1`` or ``action >= layer``: layer is trainable on its own;
      * ``0 <= action < layer``: layer is tied to ``action``.

    Known semantics (deliberately preserved, do not "fix" silently): tying
    assigns ``modified_param.data = copied_param.data``, so the tied
    parameter aliases the source's storage. In-place optimizer updates to
    the source therefore propagate to the tied layer, but gradients flowing
    through the tied layer's usage do NOT reach the source parameter (the
    tied parameter is a separate leaf with ``requires_grad=False``). This is
    copy-and-track, not shared-parameter tying.
    """

    state: list

    def _layers(self):
        raise NotImplementedError

    def _init_tying_state(self):
        self.state = [0 for _ in range(len(self._layers()))]

    def custom_post_init(self):
        """Freeze every layer except the first (initial tying state)."""
        for block in self._layers()[1:]:
            for param in block.parameters():
                param.requires_grad = False

    def get_state(self) -> torch.Tensor:
        return torch.tensor(self.state, dtype=torch.float)

    def apply_action(self, action: int, layer: int):
        """Apply a DQN action to ``layer``; see class docstring for encoding."""
        block = self._layers()[layer]
        if action == -1 or action >= layer:
            for param in block.parameters():
                param.requires_grad = True
            self.state[layer] = layer
        else:
            copied_block = self._layers()[action]
            for copied_param, modified_param in zip(copied_block.parameters(), block.parameters()):
                # Alias the source storage (see class docstring) and freeze.
                modified_param.data = copied_param.data
                modified_param.requires_grad = False
            self.state[layer] = action

    def _evaluate_ppl_reward(self, inputs, targets, loss_func, ntokens):
        """DQN reward for language models: negative perplexity (maximize)."""
        outputs, _ = self(inputs)
        loss_eval = loss_func(outputs.reshape(-1, ntokens), targets.reshape(-1))
        return -torch.exp(torch.tensor(loss_eval.item()))


class QuantumGPT(GPTMixin, nn.Module):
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
                trainable_blocks=nn.ModuleList([Block(config) for _ in range(config.n_layer // 2)]),
                non_trainable_blocks=nn.ModuleList(
                    [Block(config) for _ in range(config.n_layer // 2)]
                ),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        # Initially entangle the weights by making them equal
        for trainable_block, non_trainable_block in zip(
            self.transformer.trainable_blocks, self.transformer.non_trainable_blocks
        ):
            for trainable_param, non_trainable_param in zip(
                trainable_block.parameters(), non_trainable_block.parameters()
            ):
                # Clone the trainable parameter data to the non-trainable parameter
                non_trainable_param.data = trainable_param.data.clone()
                # Make sure PyTorch doesn't try to update this non-trainable parameter
                non_trainable_param.requires_grad = False

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # tie embeddings to LM head
        self._init_gpt_weights()

    def _all_blocks(self):
        return list(self.transformer.trainable_blocks) + list(self.transformer.non_trainable_blocks)

    def enforce_conservation(self):
        # Enforce conservation of weight sum for entangled blocks
        for trainable_block, non_trainable_block in zip(
            self.transformer.trainable_blocks, self.transformer.non_trainable_blocks
        ):
            for trainable_param, non_trainable_param in zip(
                trainable_block.parameters(), non_trainable_block.parameters()
            ):
                # Update the non-trainable parameter to conserve the sum
                non_trainable_param.data = trainable_param.data

                # Make sure PyTorch doesn't try to update this non-trainable parameter
                non_trainable_param.requires_grad = False

    def switch_trainable_blocks(self):
        # Switch the trainable status of each entangled pair
        for trainable_block, non_trainable_block in zip(
            self.transformer.trainable_blocks, self.transformer.non_trainable_blocks
        ):
            trainable_state_dict = trainable_block.state_dict()
            non_trainable_state_dict = non_trainable_block.state_dict()

            trainable_block.load_state_dict(non_trainable_state_dict)
            non_trainable_block.load_state_dict(trainable_state_dict)

            # Toggle the requires_grad flag
            for param in trainable_block.parameters():
                param.requires_grad = not param.requires_grad
            for param in non_trainable_block.parameters():
                param.requires_grad = not param.requires_grad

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
        for block in self.transformer.trainable_blocks:
            x = block(x)
        for block in self.transformer.non_trainable_blocks:
            x = block(x)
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

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = (
                idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size :]
            )
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


class DynamicGPT(LayerTyingMixin, GPTMixin, nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # tie embeddings to LM head
        self._init_tying_state()
        self.custom_post_init()  # initially only the first layer is trainable
        self._init_gpt_weights()

    def _layers(self):
        return self.transformer.h

    def switch_to_labels_head(self, n_labels):
        og_type = self.lm_head.weight.dtype
        self.lm_head = nn.Linear(self.config.n_embd, n_labels, bias=False)
        if og_type == torch.bfloat16:
            self.lm_head = self.lm_head.bfloat16()

    def switch_to_squad_head(self):
        self.switch_to_labels_head(2)

    def switch_to_sst2_head(self):
        og_type = self.lm_head.weight.dtype
        self.lm_head = nn.Linear(self.config.n_embd, 1, bias=False)
        if og_type == torch.bfloat16:
            self.lm_head = self.lm_head.bfloat16()

    def evaluate_on_samples(self, inputs, targets, loss_func, ntokens, sst2=False):
        if sst2:
            outputs, _ = self(inputs)
            loss_eval = loss_func(outputs[:, -1, :].squeeze(-1), targets.to(dtype=outputs.dtype))
            ppl = -torch.exp(torch.tensor(loss_eval.item()))
            return ppl
        if not isinstance(targets, tuple):
            outputs, _ = self(inputs)
            loss_eval = loss_func(outputs.reshape(-1, ntokens), targets.reshape(-1))
            ppl = -torch.exp(torch.tensor(loss_eval.item()))
            return ppl
        else:
            # squad evaluation should be the F1 score
            outputs, _ = self(inputs)
            start_logits, end_logits = outputs.split(1, dim=-1)
            start_logits = start_logits.squeeze(-1)
            end_logits = end_logits.squeeze(-1)
            # Predicted positions
            predicted_start = torch.argmax(start_logits, dim=1)
            predicted_end = torch.argmax(end_logits, dim=1)

            # True labels
            true_start, true_end = targets

            # True Positives, False Positives, and False Negatives for start and end
            TP_start = (predicted_start == true_start).sum().item()
            FP_start = (predicted_start != true_start).sum().item()
            FN_start = (true_start != predicted_start).sum().item()

            TP_end = (predicted_end == true_end).sum().item()
            FP_end = (predicted_end != true_end).sum().item()
            FN_end = (true_end != predicted_end).sum().item()

            # Precision and Recall for start and end
            precision_start = TP_start / (TP_start + FP_start)
            recall_start = TP_start / (TP_start + FN_start)

            precision_end = TP_end / (TP_end + FP_end)
            recall_end = TP_end / (TP_end + FN_end)

            def calculate_f1(precision, recall):
                if precision + recall == 0:
                    return 0.0
                return 2 * (precision * recall) / (precision + recall)

            F1_start = calculate_f1(precision_start, recall_start)
            F1_end = calculate_f1(precision_end, recall_end)

            # Average F1 Score
            F1_score = (F1_start + F1_end) / 2
            return torch.tensor(F1_score).to(inputs.device)

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = (
                idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size :]
            )
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx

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
        for block in self.transformer.h:
            x = block(x)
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

    def enforce_weights(self):
        for index, block_state in enumerate(self.state):
            if block_state == -1:
                block_state = index
            if index == block_state:
                for param in self._layers()[index].parameters():
                    param.requires_grad = True
            else:
                other_block = self._layers()[block_state]
                for copied_param, modified_param in zip(
                    other_block.parameters(), self._layers()[index].parameters()
                ):
                    # Copy the weights from layer $value
                    modified_param.data = copied_param.data.clone()

                    # Make sure PyTorch doesn't try to update this non-trainable parameter
                    modified_param.requires_grad = False

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"}
        override_args = override_args or {}  # default to empty dict
        # only dropout can be overridden see more notes below
        assert all(k == "dropout" for k in override_args)
        from transformers import GPT2LMHeadModel

        print(f"loading weights from pretrained gpt: {model_type}")

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            "gpt2": dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),  # 350M params
            "gpt2-large": dict(n_layer=36, n_head=20, n_embd=1280),  # 774M params
            "gpt2-xl": dict(n_layer=48, n_head=25, n_embd=1600),  # 1558M params
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args["vocab_size"] = 50257  # always 50257 for GPT model checkpoints
        config_args["block_size"] = 1024  # always 1024 for GPT model checkpoints
        config_args["bias"] = True  # always True for GPT model checkpoints
        # we can override the dropout rate, if desired
        if "dropout" in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args["dropout"] = override_args["dropout"]
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = DynamicGPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [
            k for k in sd_keys if not k.endswith(".attn.bias")
        ]  # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [
            k for k in sd_keys_hf if not k.endswith(".attn.masked_bias")
        ]  # ignore these, just a buffer
        sd_keys_hf = [
            k for k in sd_keys_hf if not k.endswith(".attn.bias")
        ]  # same, just the mask (buffer)
        transposed = [
            "attn.c_attn.weight",
            "attn.c_proj.weight",
            "mlp.c_fc.weight",
            "mlp.c_proj.weight",
        ]
        # OpenAI checkpoints use a "Conv1D" module; we use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), (
            f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        )
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])
        for param in model.transformer.h[0].parameters():
            param.requires_grad = True
        for block in model.transformer.h[1:]:
            for param in block.parameters():
                param.requires_grad = False
        return model


class CustomBert(LayerTyingMixin, transformers.BertLMHeadModel):
    def __init__(self, config):
        super().__init__(config)
        self._init_tying_state()

    def _layers(self):
        return self.bert.encoder.layer

    def evaluate_on_samples(self, inputs, targets, loss_func, ntokens):
        return self._evaluate_ppl_reward(inputs, targets, loss_func, ntokens)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[torch.FloatTensor] | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ) -> tuple | CausalLMOutputWithPast:
        result = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
        )
        return result.logits, None


class CustomLLAMA2(LayerTyingMixin, transformers.LlamaForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self._init_tying_state()

    def _layers(self):
        return self.model.layers

    def evaluate_on_samples(self, inputs, targets, loss_func, ntokens):
        return self._evaluate_ppl_reward(inputs, targets, loss_func, ntokens)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[torch.FloatTensor] | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ) -> tuple | CausalLMOutputWithPast:
        result = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
        )
        return result.logits, None


class CustomVit(LayerTyingMixin, transformers.ViTForImageClassification):
    def __init__(self, config):
        super().__init__(config)
        self._init_tying_state()

    def _layers(self):
        # transformers>=5: vit.layers; older: vit.encoder.layer
        return self.vit.layers if hasattr(self.vit, "layers") else self.vit.encoder.layer

    def evaluate_on_samples(self, inputs, targets, loss_func, ntokens):
        # DQN reward: accuracy. The DQN maximizes reward, so this must be
        # positive accuracy (it previously returned -accuracy).
        outputs, _ = self(inputs)
        predictions = outputs.argmax(dim=-1)
        return (predictions == targets).float().mean().item()

    def forward(
        self,
        pixel_values: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        interpolate_pos_encoding: bool | None = None,
        return_dict: bool | None = None,
    ):
        result = super().forward(
            pixel_values=pixel_values,
            labels=labels,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )
        return result.logits, None
