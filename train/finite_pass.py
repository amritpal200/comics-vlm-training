"""Drain uneven finite rank streams with zero-supervision padding."""
import torch


def padding_batch(batch):
    result = {k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
              for k, v in batch.items()}
    result["labels"].fill_(-100)
    result["num_valid_tokens"] = 0
    if "loss_weights" in result:
        result["loss_weights"].zero_()
        result["num_examples"] = 0
    if "loss_weights_sqrt" in result:
        result["loss_weights_sqrt"].zero_()
        result["loss_norm_sqrt"] = 0.
    return result


def drain_batches(iterator, *, source_rank, share_template, device):
    """Callbacks are collective: smallest active rank (or None), then broadcast.

    One CPU template is shared at startup. Only exhausted ranks move it to the
    GPU. It is not counted as data or supervision. A fresh dict protects it from
    forward_backward popping metadata. The input iterator owns real-data metrics.
    """
    batch = next(iterator, None)
    source = source_rank(batch is not None)
    if source is None:
        return
    template = share_template(batch, source)
    dummy = None
    while source is not None:
        if batch is None:
            if dummy is None:
                dummy = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                         for k, v in template.items()}
            yield dict(dummy), False
        else:
            yield batch, True
        batch = next(iterator, None)
        source = source_rank(batch is not None)
