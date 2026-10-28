"""GSPO objective (post_training/RB_GSPO.md): one length-normalized importance ratio and one
clip decision per response. Pure torch, no model.

s_i = exp( (1/|y_i|) sum_t [log pi(y_i,t) - log pi_old(y_i,t)] )
L   = -(1/N) sum_i min(s_i A_i, clip(s_i, 1 - eps_low, 1 + eps_high) A_i)

The ratio couples all tokens of a response, while the model's loss is computed in chunks.
So the per-response terms are evaluated first (no grad); each token then gets the fixed
weight dL/dlog pi_t = -(1/N) A_i s_i / |y_i| when the unclipped term is the minimum (else 0),
and the chunked backward of sum_t w_t log pi_t gives exactly the GSPO gradient.
"""
from __future__ import annotations

import torch

LENGTH_BUCKETS = ((0, 200, "lt200"), (200, 800, "200_800"), (800, 10 ** 9, "gt800"))


def length_bucket(n):
    return next(name for low, high, name in LENGTH_BUCKETS if low <= n < high)


def sequence_terms(new_logp, old_logp, advantages, seq_id, n_seqs, eps_low=3e-4, eps_high=4e-4):
    """Per-response ratio, clipping and loss terms. Inputs [T]; seq_id is the response index of a
    token (-1 where unlabelled); advantages are per token (constant within a response).
    Returns dict of [n_seqs] tensors: log_ratio, ratio, advantage, length, loss, unclipped
    (the unclipped term is the minimum, so the gradient flows), clip_low, clip_high."""
    keep = seq_id >= 0
    ids = seq_id[keep]
    delta = (new_logp - old_logp)[keep].float()
    length = torch.zeros(n_seqs, device=new_logp.device).index_add_(0, ids, torch.ones_like(delta))
    log_ratio = torch.zeros(n_seqs, device=new_logp.device).index_add_(0, ids, delta) / length.clamp(min=1)
    advantage = torch.zeros(n_seqs, device=new_logp.device).index_add_(0, ids, advantages[keep].float()) / length.clamp(min=1)
    ratio = torch.exp(log_ratio)
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
    unclipped_term, clipped_term = ratio * advantage, clipped * advantage
    loss = -torch.minimum(unclipped_term, clipped_term)
    return {"log_ratio": log_ratio, "ratio": ratio, "advantage": advantage, "length": length, "loss": loss,
            "unclipped": unclipped_term <= clipped_term,
            "clip_low": (ratio < 1 - eps_low) & (advantage < 0),
            "clip_high": (ratio > 1 + eps_high) & (advantage > 0)}


def token_weights(terms, seq_id, denom):
    """Fixed per-token gradient weights w_t = dL/dlog pi_t (0 on unlabelled tokens)."""
    per_seq = torch.where(terms["unclipped"], -terms["advantage"] * terms["ratio"] / terms["length"].clamp(min=1),
                          torch.zeros_like(terms["ratio"])) / denom
    weights = torch.zeros(seq_id.shape, dtype=torch.float32, device=seq_id.device)
    keep = seq_id >= 0
    weights[keep] = per_seq[seq_id[keep]]
    return weights
