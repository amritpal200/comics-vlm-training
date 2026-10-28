"""Policy log-probs and the DAPO backward on our training model (models/qwen3_5).

Sequences are the exact sampled tokens: prompt ids from the processor (images expanded)
followed by the response ids, packed into rows like SFT batches. Only response tokens are
labelled; prompt, image and padding positions are masked. The LM head runs chunk by chunk
(as train/loss.py: chunked_loss), so full-vocabulary logits never exist for the whole row.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from rl.dapo import token_policy_loss


class _HiddenGrad(torch.autograd.Function):
    """Hands the accumulated hidden-state gradient to the decoder's backward."""

    @staticmethod
    def forward(ctx, hidden, grad, total):
        ctx.save_for_backward(grad)
        return total.detach()

    @staticmethod
    def backward(ctx, grad_output):
        (grad,) = ctx.saved_tensors
        return grad, None, None


def rl_sample(prompt_ids, response_ids, pixel_values, grid_thw, *, advantage, old_logp=None,
              image_token_id, video_token_id, spatial_merge_size):
    """One packed-row document: input ids, shifted labels on response tokens, positions,
    MRoPE positions, and per-token advantage / old log-prob aligned with the labels."""
    from data.model_batch import mrope_positions
    ids = torch.tensor(list(prompt_ids) + list(response_ids), dtype=torch.long)
    length = ids.numel()
    labels = torch.full((length,), -100, dtype=torch.long)
    start = len(prompt_ids) - 1           # position that predicts the first response token
    labels[start:start + len(response_ids)] = ids[start + 1:start + 1 + len(response_ids)]
    adv = torch.zeros(length)
    adv[start:start + len(response_ids)] = float(advantage)
    old = torch.zeros(length)
    if old_logp is not None:
        old[start:start + len(response_ids)] = torch.as_tensor(old_logp, dtype=torch.float32)
    return {"input_ids": ids, "labels": labels, "positions": torch.arange(length),
            "mrope_positions": mrope_positions(ids, torch.tensor([0, length], dtype=torch.int32), grid_thw,
                                               image_token_id=image_token_id, video_token_id=video_token_id,
                                               spatial_merge_size=spatial_merge_size),
            "pixel_values": pixel_values, "grid_thw": grid_thw, "advantage": adv, "old_logp": old,
            "length": length}


def pack(samples, row_length, rows, pad_id):
    """Fill rows of `row_length` tokens in order (a document never spans rows); every `rows`
    rows form one micro-batch, as in SFT packing."""
    batches, current, used = [], [[]], 0
    for sample in samples:
        if sample["length"] > row_length:
            raise ValueError(f"RL sequence of {sample['length']} tokens exceeds the row length {row_length}")
        if used + sample["length"] > row_length:
            if len(current) == rows:
                batches.append(_collate(current, row_length, pad_id))
                current = [[]]
            else:
                current.append([])
            used = 0
        current[-1].append(sample)
        used += sample["length"]
    if current[0]:
        current += [[] for _ in range(rows - len(current))]
        batches.append(_collate(current, row_length, pad_id))
    return batches


def _collate(row_docs, row_length, pad_id):
    fields = {k: [] for k in ("input", "labels", "positions", "mrope_positions", "advantage", "old_logp", "seq_id")}
    starts, offset, index = [], 0, 0
    for docs in row_docs:
        pad = row_length - sum(d["length"] for d in docs)
        for d in docs:
            starts.append(offset)
            offset += d["length"]
            fields["seq_id"].append(torch.where(d["labels"] != -100, index, -1))
            index += 1
            fields["input"].append(d["input_ids"])
            fields["labels"].append(d["labels"])
            fields["positions"].append(d["positions"])
            fields["mrope_positions"].append(d["mrope_positions"])
            fields["advantage"].append(d["advantage"])
            fields["old_logp"].append(d["old_logp"])
        fields["input"].append(torch.full((pad,), pad_id))
        fields["labels"].append(torch.full((pad,), -100))
        fields["positions"].append(torch.arange(pad))
        fields["mrope_positions"].append(torch.arange(pad).unsqueeze(-1).expand(-1, 3))
        fields["advantage"].append(torch.zeros(pad))
        fields["old_logp"].append(torch.zeros(pad))
        fields["seq_id"].append(torch.full((pad,), -1))
        offset += pad
    batch = {k: torch.cat(v) for k, v in fields.items()}
    with_images = [d for docs in row_docs for d in docs if d["pixel_values"] is not None]
    if with_images:
        batch["pixel_values"] = torch.cat([d["pixel_values"] for d in with_images])
        batch["grid_thw"] = torch.cat([d["grid_thw"] for d in with_images])
    batch["documents"] = [dict(family=d.get("family"), start=start, length=d["length"], reward=d.get("reward"),
                               response_tokens=int((d["labels"] != -100).sum()))
                          for d, start in zip((d for docs in row_docs for d in docs), starts)]
    return batch


def _hidden(model, batch, special_tokens, parallel_dims):
    inputs, labels, extra = model.preprocess_inputs(
        {k: v for k, v in batch.items() if k not in ("advantage", "old_logp", "documents", "seq_id")},
        parallel_dims=parallel_dims)
    model._skip_lm_head = True
    return model(inputs, special_tokens=special_tokens, **extra), labels


def _chunks(n, chunks):
    size = -(-n // chunks)
    return [(i, min(n, i + size)) for i in range(0, n, size)]


@torch.no_grad()
def token_logprobs(model, batch, *, special_tokens, parallel_dims=None, chunks=128):
    """Log-prob [T] of each label token (0 where unlabelled) and entropy [T] of the
    next-token distribution at labelled positions."""
    hidden, labels = _hidden(model, batch, special_tokens, parallel_dims)
    logp = torch.zeros(labels.shape, dtype=torch.float32, device=labels.device)
    entropy = torch.zeros_like(logp)
    for a, b in _chunks(labels.numel(), chunks):
        lab = labels[a:b]
        keep = lab != -100
        if not keep.any():
            continue
        logits = model.lm_head(hidden[a:b][keep]).float()
        log_probs = F.log_softmax(logits, dim=-1)
        logp[a:b][keep] = log_probs.gather(-1, lab[keep].unsqueeze(-1)).squeeze(-1)
        entropy[a:b][keep] = -(log_probs.exp() * log_probs).sum(-1)
    return logp, entropy


def dapo_backward(model, batch, *, denom, eps_low, eps_high, special_tokens, parallel_dims=None, chunks=128):
    """Forward the packed batch, then backward the token-level DAPO loss / denom (global
    response-token count of the optimizer step). Returns (loss value, statistic sums)."""
    hidden, labels = _hidden(model, batch, special_tokens, parallel_dims)
    mask = (labels != -100)
    advantage, old_logp = batch["advantage"], batch["old_logp"]
    grad = torch.zeros_like(hidden, dtype=torch.float32)
    total = hidden.new_zeros((), dtype=torch.float32)
    sums = {}
    for a, b in _chunks(labels.numel(), chunks):
        keep = mask[a:b]
        h = hidden[a:b].detach().requires_grad_(True)
        if keep.any():
            logits = model.lm_head(h[keep]).float()
            lab = labels[a:b][keep]
            logp = F.log_softmax(logits, dim=-1).gather(-1, lab.unsqueeze(-1)).squeeze(-1)
            loss, stats = token_policy_loss(logp, old_logp[a:b][keep], advantage[a:b][keep],
                                            torch.ones_like(logp), eps_low, eps_high)
        else:  # still touch lm_head so every rank runs the same backward graph
            loss, stats = model.lm_head(h[:1]).float().sum() * 0.0, {}
        (loss / denom).backward()
        total = total + loss.detach() / denom
        grad[a:b] = h.grad
        for k, v in stats.items():
            sums[k] = sums.get(k, 0.0) + v
    result = _HiddenGrad.apply(hidden, grad.to(hidden.dtype), total)
    result.backward()
    return total, sums


def gspo_backward(model, batch, *, denom, eps_low, eps_high, special_tokens, parallel_dims=None, chunks=128):
    """GSPO (rl/gspo.py): pass 1 (no grad) gives each response's sequence ratio and clip
    decision; pass 2 backpropagates sum_t w_t log pi_t with those fixed weights, which is
    exactly the GSPO gradient. `denom`: global number of responses in the optimizer step.
    Returns (loss value, statistic sums)."""
    from rl.gspo import length_bucket, sequence_terms, token_weights
    n_seqs = len(batch["documents"])
    if n_seqs:
        new_logp, _ = token_logprobs(model, batch, special_tokens=special_tokens, parallel_dims=parallel_dims,
                                     chunks=chunks)
        terms = sequence_terms(new_logp, batch["old_logp"], batch["advantage"], batch["seq_id"], n_seqs,
                               eps_low, eps_high)
        weights = token_weights(terms, batch["seq_id"], denom)
        # k3 estimate of KL(pi_old || pi) on tokens sampled from pi_old: r - 1 - log r, r = pi / pi_old
        delta = (new_logp - batch["old_logp"])[batch["seq_id"] >= 0]
        sums = {"seqs": float(n_seqs), "seq_log_ratio_sum": float(terms["log_ratio"].sum()),
                "seq_log_ratio_sq_sum": float((terms["log_ratio"] ** 2).sum()),
                "seq_clip_low": float(terms["clip_low"].sum()), "seq_clip_high": float(terms["clip_high"].sum()),
                "kl_sum": float((torch.exp(delta) - delta - 1).sum()), "kl_tokens": float(delta.numel())}
        for doc, low, high in zip(batch["documents"], terms["clip_low"].tolist(), terms["clip_high"].tolist()):
            bucket = length_bucket(doc["response_tokens"])
            sums[f"bucket_n/{bucket}"] = sums.get(f"bucket_n/{bucket}", 0.0) + 1
            sums[f"bucket_clip/{bucket}"] = sums.get(f"bucket_clip/{bucket}", 0.0) + float(low or high)
        loss_value = terms["loss"].sum() / denom
    else:
        weights = torch.zeros(batch["labels"].shape, dtype=torch.float32, device=batch["labels"].device)
        sums, loss_value = {}, torch.zeros((), device=batch["labels"].device)

    hidden, labels = _hidden(model, batch, special_tokens, parallel_dims)
    mask = labels != -100
    grad = torch.zeros_like(hidden, dtype=torch.float32)
    for a, b in _chunks(labels.numel(), chunks):
        keep = mask[a:b]
        h = hidden[a:b].detach().requires_grad_(True)
        if keep.any():
            logp = F.log_softmax(model.lm_head(h[keep]).float(), dim=-1).gather(
                -1, labels[a:b][keep].unsqueeze(-1)).squeeze(-1)
            surrogate = (weights[a:b][keep] * logp).sum()
        else:  # every rank runs the same backward graph
            surrogate = model.lm_head(h[:1]).float().sum() * 0.0
        surrogate.backward()
        grad[a:b] = h.grad
    _HiddenGrad.apply(hidden, grad.to(hidden.dtype), loss_value.detach().float()).backward()
    return loss_value.detach(), sums
