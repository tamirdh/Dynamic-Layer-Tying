"""Shared DQN helpers for the layer-tying trainers.

Action encoding: for layer ``layer`` (1-indexed in the training loops, since
layer 0 is always trainable) there are ``layer + 1`` possible actions:

* tie to an earlier layer ``0 <= action < layer``, or
* keep the layer trainable on its own.

The trainable choice is encoded two ways, both understood by
``LayerTyingMixin.apply_action``: exploration returns ``-1``, while the
greedy argmax over the Q-slice returns ``layer`` (the last slot). Indexing
the Q-slice with ``action=-1`` selects that same last slot, which is what
:func:`compute_q_loss` relies on.

The Q-network outputs one value per (layer, action) pair, laid out as
triangular slices: layer 1 owns slots ``[1:3]``, layer 2 owns ``[3:6]``,
layer 3 owns ``[6:10]``, and so on. Slot 0 is unused padding so the bounds
come out as ``layer * (layer + 1) // 2``. Total output size for ``n`` layers
is ``n * (n + 1) // 2``.
"""

import numpy as np
import torch
import torch.nn as nn


def num_actions(n_layers: int) -> int:
    """Total Q-network output size for a model with ``n_layers`` layers."""
    return n_layers * (n_layers + 1) // 2


def action_slice_bounds(layer: int) -> tuple[int, int]:
    """``(start, end)`` of ``layer``'s Q-values in the Q-network output."""
    start = layer * (layer + 1) // 2
    return start, start + layer + 1


def get_dqn_net(input_dim: int, output_dim: int) -> nn.Module:
    """Q-network: state (one entry per layer) -> Q-values per (layer, action)."""
    return nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(), nn.Linear(128, output_dim))


def epsilon_greedy_action_selector(
    qnet: nn.Module,
    n_layers: int,
    layer: int,
    state: torch.Tensor,
    epsilon: float,
    device,
    episode: int,
    ablation: bool = False,
    ablation_mode: str = "reverse",
) -> int:
    """Pick an action for ``layer`` epsilon-greedily (see module docstring).

    ``ablation_mode`` selects the fixed tying pattern used when
    ``ablation=True``: ``"reverse"`` (dqn_trainer) ties the second half of
    the layers back in reverse order; ``"sequential"`` (vit_trainer) cycles
    each layer's tie target forward by one.
    """
    if ablation:
        if ablation_mode == "sequential":
            action = int(state.tolist()[layer]) + 1
            return 0 if action > layer else action
        # Reverse ablation.
        return layer if layer < n_layers // 2 else n_layers - layer - 1
    if np.random.rand() < epsilon:
        return int(np.random.randint(-1, high=layer))
    with torch.no_grad():
        start, end = action_slice_bounds(layer)
        return int(torch.argmax(qnet(state.to(device))[start:end]).item())


def compute_q_loss(
    qnet: nn.Module,
    state: torch.Tensor,
    next_state: torch.Tensor,
    action: int,
    layer: int,
    reward,
    gamma: float,
    device,
    criterion: nn.Module,
    clip_reward: bool = True,
) -> torch.Tensor:
    """One-step Q-learning loss for the action just taken on ``layer``.

    Target is ``reward + gamma * max_a Q(next_state, layer, a)`` computed
    with the same Q-network (no separate target network, as in the original
    experiments). Language-model trainers clip the reward to [-10, 10];
    the ViT trainer does not.
    """
    start, end = action_slice_bounds(layer)
    if clip_reward:
        reward = reward.clip(-10, 10) if torch.is_tensor(reward) else max(-10.0, min(10.0, reward))
    with torch.no_grad():
        target = reward + gamma * torch.max(qnet(next_state.to(device))[start:end])
    # action=-1 (explored "trainable") indexes the last slot, same as the
    # greedy encoding action=layer. See module docstring.
    predicted = qnet(state.to(device))[start:end][action]
    return criterion(predicted.to(device), target.to(device))
