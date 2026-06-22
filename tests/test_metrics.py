import numpy as np

from src.metrics import concordance_index


def test_perfect_ordering_gives_one():
    # Risk that perfectly predicts earlier failure: higher risk fails first.
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([1.0, 1.0, 1.0, 1.0])
    risk = np.array([4.0, 3.0, 2.0, 1.0])
    assert concordance_index(time, risk, event) == 1.0


def test_reversed_ordering_gives_zero():
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([1.0, 1.0, 1.0, 1.0])
    # Lower risk fails first: fully discordant.
    risk = np.array([1.0, 2.0, 3.0, 4.0])
    assert concordance_index(time, risk, event) == 0.0


def test_constant_risk_gives_half():
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([1.0, 1.0, 1.0, 1.0])
    risk = np.array([5.0, 5.0, 5.0, 5.0])
    assert concordance_index(time, risk, event) == 0.5


def test_censoring_reduces_comparable_pairs():
    # The second subject is censored at an early time, so pairs where it would be
    # the earlier failure are not comparable.
    time = np.array([5.0, 1.0, 6.0])
    event = np.array([1.0, 0.0, 1.0])
    risk = np.array([2.0, 0.0, 1.0])
    # Comparable pairs: (subject0 fails at 5 before subject2 at 6) -> risk 2>1
    # concordant. The censored subject1 at time 1 cannot be an earlier failure.
    # Subject1 is later than nobody it can pair with as the earlier event.
    c = concordance_index(time, risk, event)
    assert c == 1.0


def test_no_comparable_pairs_returns_half():
    # All censored: no known orderings.
    time = np.array([1.0, 2.0, 3.0])
    event = np.array([0.0, 0.0, 0.0])
    risk = np.array([3.0, 2.0, 1.0])
    assert concordance_index(time, risk, event) == 0.5


def test_index_is_in_unit_interval_on_random_data():
    rng = np.random.default_rng(1)
    time = rng.uniform(0, 10, size=50)
    event = rng.integers(0, 2, size=50).astype(float)
    risk = rng.standard_normal(50)
    c = concordance_index(time, risk, event)
    assert 0.0 <= c <= 1.0
