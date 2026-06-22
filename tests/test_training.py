import numpy as np

from src.data import make_synthetic_survival
from src.metrics import concordance_index
from src.model import DeepSurv
from src.train import predict_risk, train_deepsurv


def test_synthetic_data_shapes_and_censoring():
    x, time, event, beta = make_synthetic_survival(
        n_samples=200, n_features=6, censor_rate=0.3, seed=0
    )
    assert x.shape == (200, 6)
    assert time.shape == (200,)
    assert event.shape == (200,)
    assert beta.shape == (6,)
    # Times are positive.
    assert (time > 0).all()
    # Event indicator is binary.
    assert set(np.unique(event)).issubset({0.0, 1.0})
    # Some events and some censoring are present.
    assert event.sum() > 0
    assert event.sum() < len(event)


def test_true_risk_beats_chance_on_synthetic_data():
    # The oracle risk score from the true coefficients should be well above 0.5.
    x, time, event, beta = make_synthetic_survival(
        n_samples=400, n_features=8, censor_rate=0.3, seed=3
    )
    risk = x @ beta
    c = concordance_index(time, risk, event)
    assert c > 0.65


def test_loss_decreases_over_training():
    x, time, event, _ = make_synthetic_survival(
        n_samples=300, n_features=8, censor_rate=0.3, seed=1
    )
    _, history = train_deepsurv(
        x, time, event, n_steps=200, lr=1e-2, dropout=0.0, seed=0
    )
    # The loss at the end should be clearly below the loss at the start.
    assert history[-1] < history[0]
    # And the average of the last few steps should be below the first few,
    # which is a more robust statement than a single step comparison.
    early = np.mean(history[:10])
    late = np.mean(history[-10:])
    assert late < early


def test_trained_model_concordance_above_chance():
    x, time, event, _ = make_synthetic_survival(
        n_samples=600, n_features=8, censor_rate=0.3, seed=2
    )
    # Hold out a test split to show the signal generalizes.
    n_train = 450
    x_tr, x_te = x[:n_train], x[n_train:]
    t_tr, t_te = time[:n_train], time[n_train:]
    e_tr, e_te = event[:n_train], event[n_train:]

    model, _ = train_deepsurv(
        x_tr, t_tr, e_tr, n_steps=300, lr=1e-2, dropout=0.0, seed=0
    )
    risk_te = predict_risk(model, x_te)
    c = concordance_index(t_te, risk_te, e_te)
    assert c > 0.6


def test_model_forward_shape():
    model = DeepSurv(in_features=5, hidden_sizes=(8,))
    import torch

    out = model(torch.randn(7, 5))
    assert out.shape == (7,)
