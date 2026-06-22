"""Harrell concordance index for right censored survival data."""

from __future__ import annotations

import numpy as np


def concordance_index(
    time: np.ndarray,
    risk: np.ndarray,
    event: np.ndarray,
) -> float:
    """Harrell concordance index (c-index).

    The c-index measures whether the predicted risk ordering agrees with the
    observed survival ordering. A pair of subjects is comparable when the one
    with the shorter observed time experienced the event, so we know that
    subject truly failed first. The pair is concordant when that subject also
    has the higher predicted risk. Tied risks count as half concordant. The
    index is the fraction of concordant comparable pairs, where 1.0 is a perfect
    ordering and 0.5 is random.

    Args:
        time: array of shape (n,), observed times.
        risk: array of shape (n,), predicted risk scores (higher means earlier
            expected failure).
        event: array of shape (n,), 1 for an observed event, 0 for censored.

    Returns:
        The concordance index as a float in [0, 1]. Returns 0.5 when there are
        no comparable pairs.
    """
    time = np.asarray(time, dtype=np.float64).ravel()
    risk = np.asarray(risk, dtype=np.float64).ravel()
    event = np.asarray(event, dtype=np.float64).ravel()

    n = time.shape[0]
    concordant = 0.0
    comparable = 0.0

    for i in range(n):
        # Subject i can be the earlier failure only if it had an event.
        if event[i] != 1.0:
            continue
        for j in range(n):
            if i == j:
                continue
            # i fails strictly before j: this is a comparable pair where i is
            # known to fail first regardless of whether j was censored.
            if time[i] < time[j]:
                comparable += 1.0
                if risk[i] > risk[j]:
                    concordant += 1.0
                elif risk[i] == risk[j]:
                    concordant += 0.5
            # Tied times where both had events: comparable in both directions,
            # but j as the earlier failure is handled when the outer loop
            # reaches j, so we only score the tie once here when j also had an
            # event and j > i to avoid double counting.
            elif time[i] == time[j] and event[j] == 1.0 and j > i:
                comparable += 1.0
                if risk[i] == risk[j]:
                    concordant += 0.5
                # Different risks on a tied event time are not concordant in a
                # single agreed direction, so they contribute 0.

    if comparable == 0.0:
        return 0.5
    return concordant / comparable
