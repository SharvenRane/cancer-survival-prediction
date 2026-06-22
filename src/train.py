"""Training loop for the DeepSurv model on survival data."""

from __future__ import annotations

import numpy as np
import torch

from .losses import cox_ph_loss
from .model import DeepSurv


def train_deepsurv(
    x: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    hidden_sizes: tuple[int, ...] = (32, 32),
    dropout: float = 0.1,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    n_steps: int = 300,
    seed: int = 0,
):
    """Train a DeepSurv model with full batch gradient descent.

    The Cox partial likelihood couples every subject through shared risk sets,
    so we train on the full batch rather than mini batches. That keeps the loss
    well defined at every step.

    Args:
        x, time, event: the survival dataset as numpy arrays.
        hidden_sizes, dropout: model architecture.
        lr, weight_decay: optimizer settings.
        n_steps: number of gradient steps.
        seed: random seed for model initialization.

    Returns:
        model: the trained DeepSurv model (in eval mode).
        history: list of float loss values, one per step.
    """
    torch.manual_seed(seed)

    x_t = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    time_t = torch.as_tensor(np.asarray(time), dtype=torch.float32)
    event_t = torch.as_tensor(np.asarray(event), dtype=torch.float32)

    model = DeepSurv(in_features=x_t.shape[1], hidden_sizes=hidden_sizes, dropout=dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: list[float] = []
    model.train()
    for _ in range(n_steps):
        optimizer.zero_grad()
        risk = model(x_t)
        loss = cox_ph_loss(risk, time_t, event_t)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))

    model.eval()
    return model, history


@torch.no_grad()
def predict_risk(model: DeepSurv, x: np.ndarray) -> np.ndarray:
    """Return risk scores as a numpy array for the given covariates."""
    x_t = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    model.eval()
    return model(x_t).cpu().numpy()
