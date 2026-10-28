"""DAPO objective (post_training/RA_DAPO.md): group-relative advantages, dynamic sampling,
asymmetric ("clip-higher") clipping and token-level loss aggregation. Pure torch, no model.

Token-level: every response token in the optimizer step counts once; the summed per-token
loss is divided by the global number of response tokens (never averaged per sequence first),
so a long and a short response with the same advantage contribute in proportion to length.
"""
from __future__ import annotations

import torch

EPS = 1e-6


def group_advantages(rewards):
    """rewards [groups, n] -> (advantages [groups, n], std [groups]):
    (reward - group mean) / (group std + 1e-6), one value per response."""
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, unbiased=False, keepdim=True)
    return (rewards - mean) / (std + EPS), std.squeeze(1)


def keep_groups(std, min_std=0.02):
    """Dynamic sampling: groups whose reward spread is below min_std carry no signal
    (near-identical continuous rewards would turn noise into +-1 advantages)."""
    return std >= min_std


def token_policy_loss(logp, old_logp, advantages, mask, eps_low=0.20, eps_high=0.28):
    """Summed clipped surrogate over masked tokens and its statistics (sums, for global
    normalization). All inputs [T]; `mask` is 1 on response tokens.

    loss_t = -min(r_t A_t, clip(r_t, 1 - eps_low, 1 + eps_high) A_t), r_t = exp(logp - old)."""
    mask = mask.to(logp.dtype)
    ratio = torch.exp(logp - old_logp)
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high) * advantages
    loss = -(torch.minimum(unclipped, clipped) * mask).sum()
    with torch.no_grad():
        r = ratio.detach()
        low = ((r < 1 - eps_low) & (advantages < 0)).to(logp.dtype) * mask   # clipped from below
        high = ((r > 1 + eps_high) & (advantages > 0)).to(logp.dtype) * mask  # clipped from above
        stats = {"tokens": mask.sum(), "clip_low": low.sum(), "clip_high": high.sum(),
                 "ratio_sum": (r * mask).sum(), "ratio_sq_sum": (r * r * mask).sum()}
    return loss, stats
