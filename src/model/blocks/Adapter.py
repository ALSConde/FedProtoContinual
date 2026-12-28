"""Bottleneck adapter of the SHARED branch (adapter_global).

down-projection -> ReLU -> up-projection, added residually. Both projections start near
zero (std `near_identity_eps`), so at initialisation the adapter is almost the identity and
the shared embedding is the feature extractor's output.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Adapter(nn.Module):
    def __init__(
        self, in_features: int, down_features: int, near_identity_eps: float = 1e-3
    ):
        super().__init__()
        self.down = nn.Linear(in_features, down_features)
        self.up = nn.Linear(down_features, in_features)
        for layer in (self.down, self.up):
            nn.init.normal_(layer.weight, mean=0.0, std=near_identity_eps)
            nn.init.zeros_(layer.bias)

    def forward_delta(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.relu(self.down(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.forward_delta(x)
