"""Shared MLP backbone architecture used for both policy and value networks."""

import torch.nn as nn


def _build_mlp(input_dim, hidden_layers, use_layer_norm):
    """Build an MLP backbone: Linear → (LayerNorm) → ReLU for each hidden layer.

    Returns (Sequential backbone, output_dim of the last hidden layer).
    """
    layers = []
    last_dim = input_dim

    for hidden_dim in hidden_layers:
        layers.append(nn.Linear(last_dim, hidden_dim))
        if use_layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.ReLU())
        last_dim = hidden_dim

    return nn.Sequential(*layers), last_dim


class MLPNet(nn.Module):
    """Generic MLP: shared backbone feeding into a single linear output head."""

    def __init__(self, input_dim, output_dim, hidden_layers=None, use_layer_norm=True):
        super().__init__()
        hidden_layers = hidden_layers or [128, 128]
        self.backbone, last_dim = _build_mlp(input_dim, hidden_layers, use_layer_norm)
        self.head = nn.Linear(last_dim, output_dim)

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)


class PolicyNet(MLPNet):
    """Policy network: outputs raw (unmasked) logits over the action space."""

    def __init__(self, input_dim, output_dim, **kwargs):
        super().__init__(input_dim=input_dim, output_dim=output_dim, **kwargs)


class ValueNet(MLPNet):
    """Value network: outputs a scalar state-value estimate (output_dim=1)."""

    def __init__(self, input_dim, **kwargs):
        super().__init__(input_dim=input_dim, output_dim=1, **kwargs)

