"""A small DeepSurv style network.

DeepSurv replaces the linear predictor of the Cox model with a feedforward
network. The network maps covariates to a single scalar risk score, which is
fed into the Cox partial likelihood loss during training.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DeepSurv(nn.Module):
    """Feedforward network that outputs a scalar log risk per subject."""

    def __init__(
        self,
        in_features: int,
        hidden_sizes: tuple[int, ...] = (32, 32),
        dropout: float = 0.1,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for size in hidden_sizes:
            layers.append(nn.Linear(prev, size))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev = size
        # Final layer maps to a single risk score. No bias is needed because the
        # Cox partial likelihood is invariant to a constant shift in risk, but
        # keeping it does no harm and helps optimization.
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return a risk score of shape (n,) for an input of shape (n, d)."""
        return self.net(x).view(-1)
