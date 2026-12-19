"""Smoke tests: tiny models, tying state transitions, DQN helpers, loaders.

Run from the repo root:  python -m unittest discover -s tests -v
No downloads: all models are tiny and randomly initialized.
"""

import os
import sys
import unittest

import numpy as np
import torch
import transformers

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from dqn_common import (  # noqa: E402
    action_slice_bounds,
    epsilon_greedy_action_selector,
    get_dqn_net,
    num_actions,
)
from dqn_trainer import glue_keys_pairs, squad_span_metrics  # noqa: E402
from gpt2_model import GPT, GPTConfig  # noqa: E402
from loaders import glue_eval_split, group_texts_for_causal_lm  # noqa: E402
from models import AbsolutePositionalEncoding, Transformer  # noqa: E402
from quantum_models import CustomBert, CustomLLAMA2, CustomVit, DynamicGPT, QuantumGPT  # noqa: E402
from vanilla_models import VanillaTransformer  # noqa: E402


def tiny_config(**overrides):
    kwargs = dict(block_size=32, vocab_size=100, n_layer=4, n_head=2, n_embd=32, dropout=0.0)
    kwargs.update(overrides)
    return GPTConfig(**kwargs)


class TestTinyModels(unittest.TestCase):
    def assert_forward_backward(self, model, inputs, expected_shape):
        outputs, _ = model(inputs)
        self.assertEqual(tuple(outputs.shape), expected_shape)
        outputs.float().sum().backward()

    def test_dynamic_gpt(self):
        model = DynamicGPT(tiny_config())
        x = torch.randint(0, 100, (2, 16))
        logits, loss = model(x, targets=x)
        self.assertEqual(tuple(logits.shape), (2, 16, 100))
        loss.backward()
        self.assertIsNotNone(model.transformer.h[0].attn.c_attn.weight.grad)

    def test_vanilla_gpt(self):
        self.assert_forward_backward(
            GPT(tiny_config(n_layer=2)), torch.randint(0, 100, (2, 16)), (2, 16, 100)
        )

    def test_quantum_gpt_and_crop(self):
        model = QuantumGPT(tiny_config())
        self.assert_forward_backward(model, torch.randint(0, 100, (2, 16)), (2, 16, 100))
        model.crop_block_size(16)
        self.assertEqual(model.config.block_size, 16)
        logits, _ = model(torch.randint(0, 100, (2, 16)))
        self.assertEqual(tuple(logits.shape), (2, 16, 100))

    def test_custom_bert(self):
        config = transformers.BertConfig(
            vocab_size=100,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            is_decoder=True,
        )
        model = CustomBert(config)
        self.assert_forward_backward(model, torch.randint(0, 100, (2, 16)), (2, 16, 100))
        model.apply_action(0, 1)
        self.assertEqual(model.state, [0, 0])

    def test_custom_llama(self):
        config = transformers.LlamaConfig(
            vocab_size=100,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        model = CustomLLAMA2(config)
        self.assert_forward_backward(model, torch.randint(0, 100, (2, 16)), (2, 16, 100))
        model.custom_post_init()
        model.apply_action(0, 1)
        self.assertEqual(model.state, [0, 0])

    def test_custom_vit_reward_is_positive_accuracy(self):
        config = transformers.ViTConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            image_size=32,
            patch_size=16,
            num_labels=10,
        )
        model = CustomVit(config)
        self.assert_forward_backward(model, torch.randn(2, 3, 32, 32), (2, 10))
        model.custom_post_init()
        model.apply_action(0, 1)
        self.assertEqual(model.state, [0, 0])
        reward = model.evaluate_on_samples(
            torch.randn(4, 3, 32, 32), torch.tensor([1, 2, 3, 4]), torch.nn.CrossEntropyLoss(), 0
        )
        self.assertGreaterEqual(reward, 0.0)
        self.assertLessEqual(reward, 1.0)

    def test_experimental_transformer(self):
        model = Transformer(100, 32, 2, 64, 0.0, torch.device("cpu"), 2, 2, 32)
        out, _ = model(torch.randint(1, 100, (3, 10)))
        self.assertEqual(tuple(out.shape), (3, 10, 100))

    def test_vanilla_transformer_batch_first(self):
        # batch=16, seq=2 with max_seq_len=8: only works if truly batch-first.
        model = VanillaTransformer(100, 32, 2, 2, 64, 8, 0.0, 0.0)
        out, _ = model(torch.randint(0, 100, (16, 2)))
        self.assertEqual(tuple(out.shape), (16, 2, 100))

    def test_positional_encoding_axis(self):
        pe = AbsolutePositionalEncoding(32, max_len=100)
        y = pe(torch.zeros(3, 10, 32))
        self.assertTrue(torch.allclose(y[0], y[1]))  # same across batch
        self.assertFalse(torch.allclose(y[:, 0], y[:, 1]))  # differs by position


class TestLayerTying(unittest.TestCase):
    def test_apply_action_state_transitions(self):
        model = DynamicGPT(tiny_config())
        self.assertEqual(model.state, [0, 0, 0, 0])
        model.apply_action(-1, 1)  # trainable
        self.assertEqual(model.state, [0, 1, 0, 0])
        self.assertTrue(all(p.requires_grad for p in model.transformer.h[1].parameters()))
        model.apply_action(0, 2)  # tie layer 2 -> layer 0
        self.assertEqual(model.state, [0, 1, 0, 0])
        self.assertFalse(any(p.requires_grad for p in model.transformer.h[2].parameters()))
        model.apply_action(3, 3)  # action >= layer means trainable
        self.assertEqual(model.state, [0, 1, 0, 3])

    def test_tying_aliases_storage_documented_semantics(self):
        # Known semantics: tied params alias source storage (updates
        # propagate), but gradients through the tied block do not reach
        # the source parameter. See LayerTyingMixin docstring.
        torch.manual_seed(0)
        model = DynamicGPT(tiny_config())
        model.eval()
        model.apply_action(0, 2)
        source = model.transformer.h[0].attn.c_attn.weight
        tied = model.transformer.h[2].attn.c_attn.weight
        self.assertEqual(source.data_ptr(), tied.data_ptr())
        x = torch.randn(2, 8, 32, requires_grad=True)
        model.transformer.h[2](x).sum().backward()
        self.assertIsNone(source.grad)
        before = tied.detach().clone()
        with torch.no_grad():
            source.add_(1.0)
        self.assertTrue(torch.allclose(tied.detach(), before + 1.0))

    def test_switch_to_squad_head(self):
        model = DynamicGPT(tiny_config(n_layer=2))
        model.switch_to_squad_head()
        logits, _ = model(torch.randint(0, 100, (2, 8)))
        self.assertEqual(tuple(logits.shape), (2, 8, 2))


class TestDqnHelpers(unittest.TestCase):
    def test_action_slice_bounds(self):
        self.assertEqual(action_slice_bounds(1), (1, 3))
        self.assertEqual(action_slice_bounds(2), (3, 6))
        self.assertEqual(action_slice_bounds(3), (6, 10))
        self.assertEqual(num_actions(12), sum(range(1, 13)))

    def test_epsilon_selector_action_ranges(self):
        qnet = get_dqn_net(4, num_actions(4))
        state = torch.zeros(4)
        for layer in range(1, 4):
            action = epsilon_greedy_action_selector(
                qnet, 4, layer, state, 0.0, torch.device("cpu"), 1
            )
            self.assertGreaterEqual(action, 0)
            self.assertLessEqual(action, layer)
        np.random.seed(0)
        random_actions = {
            epsilon_greedy_action_selector(qnet, 4, 2, state, 1.0, torch.device("cpu"), 1)
            for _ in range(200)
        }
        self.assertEqual(random_actions, {-1, 0, 1})

    def test_ablation_patterns(self):
        qnet = get_dqn_net(6, num_actions(6))
        state = torch.zeros(6)
        reverse = [
            epsilon_greedy_action_selector(
                qnet, 6, layer, state, 0.0, torch.device("cpu"), 1, ablation=True
            )
            for layer in range(1, 6)
        ]
        self.assertEqual(reverse, [1, 2, 2, 1, 0])
        sequential = [
            epsilon_greedy_action_selector(
                qnet,
                6,
                layer,
                state,
                0.0,
                torch.device("cpu"),
                1,
                ablation=True,
                ablation_mode="sequential",
            )
            for layer in range(1, 6)
        ]
        self.assertEqual(sequential, [1, 1, 1, 1, 1])

    def test_glue_keys_pairs_includes_mnli(self):
        self.assertEqual(glue_keys_pairs()["mnli"], ("premise", "hypothesis", 3))

    def test_squad_span_metrics(self):
        # ex1 exact; ex2 pred [2,4] vs true [3,5]: overlap 2, P=R=2/3.
        em, f1, n = squad_span_metrics(
            torch.tensor([1, 2]), torch.tensor([3, 4]), torch.tensor([1, 3]), torch.tensor([3, 5])
        )
        self.assertEqual((em, n), (1.0, 2))
        self.assertAlmostEqual(f1, 1.0 + 2 / 3)
        # Invalid span (end < start) scores 0.
        em, f1, _ = squad_span_metrics(
            torch.tensor([5]), torch.tensor([2]), torch.tensor([1]), torch.tensor([3])
        )
        self.assertEqual((em, f1), (0.0, 0.0))


class TestLoaders(unittest.TestCase):
    def test_group_texts_label_shifting(self):
        examples = {
            "input_ids": [[10, 11, 12, 13, 14, 15, 16]],
            "attention_mask": [[1] * 7],
        }
        result = group_texts_for_causal_lm(examples, block_size=3, bos_token_id=1, eos_token_id=2)
        # Remainder token (16) dropped; BOS prepended; labels shifted + EOS.
        self.assertEqual(result["input_ids"], [[1, 10, 11, 12], [1, 13, 14, 15]])
        self.assertEqual(result["labels"], [[10, 11, 12, 2], [13, 14, 15, 2]])
        self.assertEqual(result["attention_mask"], [[1, 1, 1, 1], [1, 1, 1, 1]])

    def test_glue_eval_split_uses_validation(self):
        dataset = {"train": "tr", "validation": "va", "validation_matched": "vm", "test": "te"}
        self.assertEqual(glue_eval_split(dataset, "mrpc"), "va")
        self.assertEqual(glue_eval_split(dataset, "rte"), "va")
        self.assertEqual(glue_eval_split(dataset, "mnli"), "vm")


if __name__ == "__main__":
    unittest.main()
