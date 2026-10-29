"""Forward/backward of one optimizer step for `models/qwen3_5` and `models/qwen3_vl`.

Shared by `train_qwen.py` and `models/tests/test_dp_parity.py`, so the test
exercises the code the trainer runs.
"""

import contextlib

import torch
from torch.profiler import record_function

from train.parallel.spmd import set_current_spmd_mesh, set_spmd_meshes

from train.loss import chunked_loss, cross_entropy_sum


def forward_backward(
    model,
    batches,
    *,
    dp_group,
    special_tokens: dict,
    ddp: bool = False,
    loss_chunks: int = 8,
    compile_loss: bool = False,
    parallel_dims=None,
    loss_normalization: str = "token",
):
    """Run every micro-batch of a step; return (accumulated_loss, local_count, denom).

    ``loss_normalization="token"`` weighs every supervised token equally (below).
    ``"sqrt"`` weighs tokens 1/sqrt(n_e), normalised by the global sum of sqrt(n_e).
    ``"example"`` weighs every example equally: each token carries the batch's
    ``loss_weights`` (1 / its example's supervised tokens) and the normaliser is the
    global number of supervised examples. ``local_count`` is this rank's tokens or
    examples accordingly.

    torchtitan's normalisation (`trainer.py:872`): count valid tokens in every
    micro-batch on every DP rank before the first forward, then weight each token
    by 1/global_tokens. Gradients are reduced as a SUM (FSDP division is off), so
    the result is independent of DP size and accumulation.

    ``accumulated_loss`` is local_loss_sum / global_tokens: its SUM over DP ranks is
    the exact global per-token mean.

    Gradients are reduced once per window, on the last micro-batch; the others run
    with ``set_requires_gradient_sync(False)`` and accumulate locally. With SUM
    reduction that is exact either way, so this only removes all-reduces -- which is
    what makes accumulation worth anything once the replicate axis spans nodes.
    Measured 2026-09-18: without it, an HSDP strong-scaling sweep at accum 8/4/2/1
    matched the accum-1 weak sweep rank for rank (SCALABILITY.md).

    ``ddp`` (FSDP2 ``replicate``) is excluded: it fails in backward with "'FSDPParam'
    object has no attribute '_unsharded_param'".

    The same bug bites ``fully_shard`` on torch 2.14, which is why this was disabled
    before: ``_fsdp_param.py:1024`` ``to_accumulated_grad_if_needed`` dereferences
    ``_unsharded_param`` on the no-sync branch without the ``hasattr`` guard its
    sibling reduce branch has 6 lines below. An FSDP unit that never ran forward --
    the vision tower on a text-only micro-batch -- has no such attribute, and the
    root post-backward callback calls it anyway. Fixed in 2.15.0.dev20260918, which
    runs this path unpatched at 1 and 2 ranks.
    """
    if loss_normalization not in ("token", "example", "sqrt"):
        raise ValueError(f"loss_normalization must be 'token', 'example' or 'sqrt', got {loss_normalization!r}")
    weights = [b.pop("loss_weights", None) for b in batches]
    examples = [b.pop("num_examples", None) for b in batches]
    sqrt_weights = [b.pop("loss_weights_sqrt", None) for b in batches]
    sqrt_norms = [b.pop("loss_norm_sqrt", None) for b in batches]
    for b in batches:
        b.pop("link_token_mask", None)   # logging only; the weights already carry it
    local_tokens = sum(b.pop("num_valid_tokens") for b in batches)
    if loss_normalization == "example":
        if any(w is None for w in weights) or any(e is None for e in examples):
            raise ValueError("Per-example loss needs loss_weights/num_examples from the packed batch")
        local_count = sum(examples)
    elif loss_normalization == "sqrt":
        if any(w is None for w in sqrt_weights) or any(n is None for n in sqrt_norms):
            raise ValueError("sqrt loss needs loss_weights_sqrt/loss_norm_sqrt from the packed batch")
        weights, local_count = sqrt_weights, float(sum(sqrt_norms))
    else:
        weights, local_count = [None] * len(batches), local_tokens
    global_count = torch.tensor(local_count, dtype=torch.float64 if loss_normalization == "sqrt" else torch.int64,
                                device="cuda")
    if dp_group is not None and dp_group.size() > 1:
        torch.distributed.all_reduce(global_count, group=dp_group.get_group())
    # an all-masked step would divide by zero; its gradient is zero anyway
    denom = global_count.clamp(min=1).to(torch.float32)

    accumulated = torch.zeros((), dtype=torch.float32, device="cuda")
    # torchtitan's get_spmd_context: module-boundary redistributions and the
    # vocab-parallel loss look up the TP group from the current dense mesh
    if parallel_dims is not None:
        set_spmd_meshes(dense_mesh=parallel_dims.spmd_dense_mesh(), sparse_mesh=None)
        mesh_ctx = lambda: set_current_spmd_mesh(parallel_dims.spmd_dense_mesh())  # noqa: E731
    else:
        mesh_ctx = contextlib.nullcontext
    # `replicate` cannot do this (see the docstring); a model with no FSDP at all --
    # the TP-only parity test -- has no such method to call.
    defer_sync = not ddp and len(batches) > 1 and hasattr(model, "set_requires_gradient_sync")

    for i, (batch, weight) in enumerate(zip(batches, weights)):
        last = i == len(batches) - 1
        if defer_sync:
            model.set_requires_gradient_sync(last)
        with mesh_ctx(), record_function("forward_pass"):
            inputs, labels, extra = model.preprocess_inputs(batch, parallel_dims=parallel_dims)
            if loss_chunks > 1:
                # lm_head is applied per chunk inside the loss (torchtitan's
                # ChunkedLossWrapper); the model returns hidden states
                model._skip_lm_head = True
                hidden = model(inputs, special_tokens=special_tokens, **extra)
                loss = chunked_loss(
                    hidden, labels, model.lm_head, denom, loss_chunks,
                    compile_loss=compile_loss, global_vocab_size=model.config.vocab_size,
                    # lm_head is its own FSDP unit, so the root's setting does not
                    # reach it -- the loss re-enables its sync on the last chunk
                    sync_grads=not defer_sync or last,
                    weights=weight,
                )
            else:
                if parallel_dims is not None and parallel_dims.tp > 1:
                    raise ValueError("unchunked loss under TP would read vocab-sharded logits; use loss_chunks > 1")
                model._skip_lm_head = False
                logits = model(inputs, special_tokens=special_tokens, **extra)
                loss = cross_entropy_sum(logits, labels, weight) / denom
        with mesh_ctx(), record_function("backward_pass"):
            loss.backward()
        accumulated += loss.detach()
        del loss
    return accumulated, local_count, denom
