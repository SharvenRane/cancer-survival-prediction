"""Synthetic right censored survival data with a known linear risk signal.

Event times are drawn from an exponential distribution whose hazard depends on
a linear combination of the covariates. A subject with a higher risk score has a
larger hazard and therefore tends to fail earlier, so any model that recovers the
risk ordering should score well above chance on the concordance index.
"""

from __future__ import annotations

import numpy as np


def make_synthetic_survival(
    n_samples: int = 512,
    n_features: int = 8,
    censor_rate: float = 0.3,
    baseline_hazard: float = 0.1,
    seed: int = 0,
):
    """Generate a synthetic survival dataset.

    Args:
        n_samples: number of subjects.
        n_features: number of covariates per subject.
        censor_rate: approximate fraction of subjects that are right censored.
        baseline_hazard: scale of the exponential baseline hazard.
        seed: random seed for reproducibility.

    Returns:
        x: float array of shape (n_samples, n_features), standardized covariates.
        time: float array of shape (n_samples,), observed times (event or censor).
        event: float array of shape (n_samples,), 1.0 if the event was observed,
            0.0 if the subject was right censored.
        true_beta: the linear coefficients used to generate the risk score.
    """
    rng = np.random.default_rng(seed)

    x = rng.standard_normal((n_samples, n_features)).astype(np.float64)

    # A fixed but arbitrary risk direction. Coefficients alternate in sign so the
    # signal is not trivially correlated with a single feature mean.
    true_beta = np.linspace(-1.0, 1.0, n_features)
    rng.shuffle(true_beta)

    risk = x @ true_beta
    # Center so the baseline hazard stays meaningful.
    risk = risk - risk.mean()

    # Exponential event times: hazard = baseline_hazard * exp(risk).
    hazard = baseline_hazard * np.exp(risk)
    event_time = rng.exponential(scale=1.0 / hazard)

    # Independent censoring times. Choose the censoring scale so that roughly
    # censor_rate of subjects are censored.
    if censor_rate <= 0.0:
        censor_time = np.full(n_samples, np.inf)
    else:
        # Pick a censoring scale relative to the median event time.
        median_event = float(np.median(event_time))
        # Larger scale -> later censoring -> fewer censored. Tune empirically.
        censor_scale = median_event * (1.0 - censor_rate) / max(censor_rate, 1e-6)
        censor_scale = max(censor_scale, 1e-6)
        censor_time = rng.exponential(scale=censor_scale, size=n_samples)

    observed_time = np.minimum(event_time, censor_time)
    event = (event_time <= censor_time).astype(np.float64)

    # Standardize covariates for stable optimization.
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)

    return (
        x.astype(np.float32),
        observed_time.astype(np.float32),
        event.astype(np.float32),
        true_beta.astype(np.float32),
    )
