import numpy as np
import torch

from src.losses import cox_ph_loss
from src.metrics import concordance_index


def _reference_cox_loss(risk, time, event):
    """Slow but transparent reference implementation of the Cox partial loss."""
    risk = np.asarray(risk, dtype=np.float64)
    time = np.asarray(time, dtype=np.float64)
    event = np.asarray(event, dtype=np.float64)
    n = len(risk)
    total = 0.0
    n_events = 0
    for i in range(n):
        if event[i] != 1.0:
            continue
        risk_set = [risk[j] for j in range(n) if time[j] >= time[i]]
        log_denom = np.log(np.sum(np.exp(risk_set)))
        total += risk[i] - log_denom
        n_events += 1
    return -total / n_events


def test_loss_matches_reference_no_ties():
    rng = np.random.default_rng(0)
    risk = rng.standard_normal(20)
    time = rng.uniform(1, 100, size=20)  # continuous, no ties
    event = rng.integers(0, 2, size=20).astype(float)
    # Ensure at least one event.
    event[0] = 1.0

    got = float(cox_ph_loss(
        torch.tensor(risk), torch.tensor(time), torch.tensor(event)
    ))
    ref = _reference_cox_loss(risk, time, event)
    assert abs(got - ref) < 1e-4


def test_loss_is_scalar_and_finite():
    risk = torch.randn(16)
    time = torch.rand(16) * 10 + 1
    event = torch.ones(16)
    loss = cox_ph_loss(risk, time, event)
    assert loss.dim() == 0
    assert torch.isfinite(loss)


def test_loss_is_differentiable():
    risk = torch.randn(16, requires_grad=True)
    time = torch.rand(16) * 10 + 1
    event = torch.ones(16)
    loss = cox_ph_loss(risk, time, event)
    loss.backward()
    assert risk.grad is not None
    assert torch.isfinite(risk.grad).all()


def test_loss_invariant_to_risk_shift():
    # The Cox partial likelihood is invariant to adding a constant to all risks.
    risk = torch.randn(30)
    time = torch.rand(30) * 10 + 1
    event = (torch.rand(30) > 0.3).float()
    event[0] = 1.0
    a = cox_ph_loss(risk, time, event)
    b = cox_ph_loss(risk + 3.7, time, event)
    assert abs(float(a) - float(b)) < 1e-3


def test_lower_loss_means_better_ordering():
    # Risk aligned with the true ordering should give a lower loss than the
    # reversed ordering on the same data.
    time = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    event = torch.ones(5)
    good_risk = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])  # earlier -> higher risk
    bad_risk = -good_risk
    good = float(cox_ph_loss(good_risk, time, event))
    bad = float(cox_ph_loss(bad_risk, time, event))
    assert good < bad
    # Sanity: the good ordering is concordant.
    assert concordance_index(
        time.numpy(), good_risk.numpy(), event.numpy()
    ) == 1.0
