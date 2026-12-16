"""DPO and SimPO on interleaved (preferred, rejected) completions."""

from math import isfinite

from torch import Tensor
from torch.nn import functional as F


def _gap(scores: Tensor) -> Tensor:
    if scores.ndim != 1 or not scores.numel() or scores.numel() % 2:
        raise ValueError("Supply one score per response in consecutive pairs")
    return scores[::2] - scores[1::2]


def dpo_loss(sums: Tensor, reference: Tensor, *, beta: float = 0.1) -> Tensor:
    """DPO uses the change in each response's total log likelihood."""
    if sums.shape != reference.shape or not isfinite(beta) or beta <= 0:
        raise ValueError("DPO needs matching scores and positive finite beta")
    margin = beta * _gap(sums - reference.detach())
    return F.softplus(-margin).mean()


def simpo_loss(
    sums: Tensor, lengths: Tensor, *, beta: float = 2.0, gamma: float = 1.0
) -> Tensor:
    """SimPO normalizes each completion before taking the pairwise difference.

    The gradient of a token's log probability scales inversely with the length
    of its own response. The decision boundary is a mean log-probability gap
    of gamma / beta, without a frozen model.
    """
    if sums.shape != lengths.shape or not (lengths.isfinite() & (lengths > 0)).all():
        raise ValueError("Each completion needs a positive token count")
    if not isfinite(beta) or beta <= 0 or not isfinite(gamma):
        raise ValueError("Expected a positive finite beta and a finite gamma")
    margin = beta * _gap(sums / lengths) - gamma
    return F.softplus(-margin).mean()
