"""Cox proportional hazards partial likelihood loss."""

from __future__ import annotations

import torch


def cox_ph_loss(
    risk: torch.Tensor,
    time: torch.Tensor,
    event: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Negative log Cox partial likelihood (Breslow approximation for ties).

    The model outputs a scalar risk score per subject. The Cox partial
    likelihood compares each subject who experiences the event against its risk
    set, the subjects still at risk at that subject's failure time. We maximize
    the partial likelihood, so the loss is its negative log, averaged over the
    subjects that experienced the event.

    For a subject i with an observed event, the contribution is

        risk_i - log( sum over j in R(i) of exp(risk_j) )

    where R(i) is the set of subjects j with time_j >= time_i. We compute the
    log sum over each risk set with a numerically stable cumulative log sum exp
    after sorting by descending time.

    Args:
        risk: tensor of shape (n,), the model risk scores.
        time: tensor of shape (n,), observed times.
        event: tensor of shape (n,), 1 for an observed event, 0 for censored.
        eps: small constant to guard the final mean against an empty event set.

    Returns:
        A scalar tensor, the mean negative log partial likelihood.
    """
    risk = risk.view(-1)
    time = time.view(-1)
    event = event.view(-1)

    # Sort by descending time. After this, the risk set of subject at sorted
    # position k is exactly the prefix [0 .. k], every subject with time >=
    # time_k. Using a stable sort keeps the behavior deterministic on ties.
    order = torch.argsort(time, descending=True, stable=True)
    risk = risk[order]
    event = event[order]

    # Stable cumulative log sum exp over the prefix. Subtract a running max for
    # numerical stability.
    # cumulative_logsumexp[k] = log( sum_{j<=k} exp(risk_j) )
    running_max = torch.cummax(risk, dim=0).values
    shifted = torch.exp(risk - running_max)
    cumulative = torch.cumsum(shifted, dim=0)
    log_cumsum = running_max + torch.log(cumulative + eps)

    # Partial log likelihood contribution per subject, kept only for events.
    per_subject = risk - log_cumsum
    n_events = event.sum()

    neg_log_pl = -(per_subject * event).sum() / (n_events + eps)
    return neg_log_pl
