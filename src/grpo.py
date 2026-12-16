"""Group-relative policy optimization for batches of sampled completions."""

import math

import torch
from torch import Tensor


@torch.no_grad()
def group_advantages(rewards: Tensor) -> Tensor:
    """Normalize each prompt's K rewards by their population standard deviation.

    Input and output have shape [prompts, K]. A group of identical rewards
    carries no ranking information, so all its advantages are zero.
    """
    if rewards.ndim != 2 or rewards.size(0) == 0 or rewards.size(1) < 2:
        raise ValueError("Expected a nonempty reward matrix with K >= 2")
    if not torch.isfinite(rewards).all():
        raise ValueError("Rewards must be finite")
    values = rewards if rewards.dtype == torch.float64 else rewards.float()
    std, mean = torch.std_mean(values, dim=1, correction=0, keepdim=True)
    return (values - mean) / std.masked_fill(std == 0, 1)


def grpo_loss(
    logp: Tensor,
    old_logp: Tensor,
    ref_logp: Tensor,
    mask: Tensor,
    advantages: Tensor,
    *,
    clip: float = 0.2,
    kl_weight: float = 0.004,
) -> Tensor:
    """Return a clipped policy loss with a sampled KL penalty.

    Supply the same sampled tokens' log probabilities under the current,
    rollout and reference policies, each shaped [batch, time]. A binary mask
    marks completion tokens only. Flatten the group advantages to [batch]
    in rollout order. Each completion has equal weight regardless of length.
    Only the current policy receives gradients.
    """
    if logp.ndim != 2 or logp.numel() == 0:
        raise ValueError("Expected nonempty [batch, time] log probabilities")
    if any(x.shape != logp.shape for x in (old_logp, ref_logp, mask)):
        raise ValueError("Log probabilities and mask must have matching shapes")
    if advantages.shape != (logp.size(0),):
        raise ValueError("Expected one advantage per completion")
    if not 0 <= clip < 1 or not math.isfinite(kl_weight) or kl_weight < 0:
        raise ValueError("Expected 0 <= clip < 1 and a finite nonnegative KL weight")
    if mask.dtype != torch.bool and not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Completion mask must be binary")
    active = mask.bool()
    lengths = active.sum(dim=1)
    if (lengths == 0).any():
        raise ValueError("Each completion must include at least one scored token")

    # Exclude padding before exponentiation, even if its log probability is -inf.
    dtype = torch.float64 if logp.dtype == torch.float64 else torch.float32
    current = logp.to(dtype).masked_fill(~active, 0)
    rollout = old_logp.detach().to(dtype).masked_fill(~active, 0)
    advantage = advantages.detach().to(dtype).unsqueeze(1)
    ratio = (current - rollout).exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    losses = -torch.minimum(ratio * advantage, clipped * advantage)

    if kl_weight:
        delta = ref_logp.detach().to(dtype).masked_fill(~active, 0) - current
        losses = losses + kl_weight * (torch.expm1(delta) - delta)

    per_sequence = losses.masked_fill(~active, 0).sum(dim=1) / lengths
    return per_sequence.mean()
