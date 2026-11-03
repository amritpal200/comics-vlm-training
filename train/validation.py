"""Finite validation, with optional fixed global comic task manifests."""
import torch
import torch.nn.functional as F


def validation_due(step, data):
    """Every `val_every` steps, plus every `val_early_every` steps through `val_early_until`."""
    if data.val_every < 1:
        return False
    early = (data.val_early_every > 0 and step <= data.val_early_until
             and step % data.val_early_every == 0)
    return early or step % data.val_every == 0


@torch.no_grad()
def chunked_eval_loss(hidden, labels, head, chunks, *, return_correct=False, link_mask=None):
    """Token-summed CE without backward or a full sequence-by-vocab allocation.
    With ``link_mask`` (e04 link-value tokens) also returns (link loss, link correct) from
    the same logits: the head runs the same number of times on every rank."""
    total = hidden.new_zeros((), dtype=torch.float32)
    correct = hidden.new_zeros((), dtype=torch.int64)
    link_total = hidden.new_zeros((), dtype=torch.float32)
    link_correct = hidden.new_zeros((), dtype=torch.int64)
    masks = link_mask.chunk(chunks) if link_mask is not None else [None] * chunks
    for states, targets, mask in zip(hidden.chunk(chunks), labels.chunk(chunks), masks):
        logits = head(states).float()
        if mask is None:
            total += F.cross_entropy(logits, targets, ignore_index=-100, reduction="sum")
        else:
            losses = F.cross_entropy(logits, targets, ignore_index=-100, reduction="none")
            total += losses.sum()
            # masked sums, not losses[mask]: boolean indexing allocates outside the caching
            # allocator and ran out of memory near the limit (e05 job 48363509, validation)
            link_total += (losses * mask).sum()
        if return_correct or mask is not None:
            hits = (logits.argmax(-1) == targets) & (targets != -100)
            correct += hits.sum()
            if mask is not None:
                link_correct += (hits & mask).sum()
    if link_mask is not None:
        return total, correct, link_total, link_correct
    return (total, correct) if return_correct else total


@torch.no_grad()
def validate(trainer):
    from dataclasses import replace
    import time
    from megatron.energon import get_val_dataset, get_loader, WorkerConfig
    from megatron.energon.errors import reraise_exception
    from data.task_encoder_factory import build_task_encoder
    from train.parallel.spmd import set_current_spmd_mesh, set_spmd_meshes
    from train.logger import logger
    import wandb

    if trainer.tp_size != 1:
        raise ValueError("Periodic validation currently requires tp_size=1.")
    args = trainer.data_args
    started = time.monotonic()
    manifest_path = args.comic_val_manifest
    if not manifest_path and args.val_batches < 1:
        raise ValueError("val_batches must be positive")
    worker = WorkerConfig(rank=trainer.data_rank, world_size=trainer.dp_size, num_workers=0,
                          seed_offset=args.val_seed, global_error_handler=reraise_exception)
    encoder, _ = build_task_encoder(
        replace(args, tokens_per_microbatch=args.seq_len) if manifest_path else args,
        trainer.processor, image_token_id=trainer.image_token_id,
        video_token_id=trainer.video_token_id, spatial_merge_size=trainer.spatial_merge_size,
        split="val",
    )
    loader = None
    manifest = None
    if manifest_path:
        from data.comic_validation import ManifestValidation
        error = None
        try:
            manifest = ManifestValidation(manifest_path, encoder)
        except Exception as exc:
            error = exc
        if not trainer._all_ranks_have_batch(manifest is not None):
            raise RuntimeError("Validation manifest initialization failed on a rank") from error
        if trainer.dp_mesh is not None:
            identities = [None] * trainer.dp_size
            torch.distributed.all_gather_object(identities, manifest.sha256,
                                                 group=trainer.dp_mesh.get_group())
            if len(set(identities)) != 1:
                raise ValueError("Validation manifest differs between ranks")
        iterator = iter(manifest.batches(trainer.data_rank, trainer.dp_size))
        steps = (len(manifest.entries) + trainer.dp_size - 1) // trainer.dp_size
    else:
        dataset = get_val_dataset(args.data_path, split_part="val", worker_config=worker,
                                  batch_size=1, packing_buffer_size=1, task_encoder=encoder)
        loader = get_loader(dataset)
        iterator = iter(loader)
        steps = args.val_batches
    was_training = trainer.model.training
    old_skip = getattr(trainer.model, "_skip_lm_head", False)
    totals = torch.zeros(3, dtype=torch.float64, device=trainer.device)
    set_spmd_meshes(dense_mesh=trainer.parallel_dims.spmd_dense_mesh(), sparse_mesh=None)
    trainer.model.eval()
    trainer.model._skip_lm_head = True
    completed = 0
    breakdown = {}
    try:
        for _ in range(steps):
            error, score = None, True
            try:
                item = next(iterator, None)
                batch, score = item if manifest and item is not None else (item, True)
            except Exception as exc:
                error, batch = exc, None
            # Every FSDP rank must enter the same number of forwards.
            if not trainer._all_ranks_have_batch(batch is not None):
                if manifest or error:
                    raise RuntimeError("Validation input failed or ended early on a rank") from error
                break
            records = batch.pop("comic_records", None)
            if records is not None and len(records) != 1:
                raise ValueError("Per-task validation requires packing_buffer_size=1")
            count = batch.pop("num_valid_tokens")
            samples = batch.pop("num_samples")
            batch.pop("num_tokens")
            # Validation reports per-token loss within each family; drop training-only weights.
            for key in ("loss_weights", "num_examples", "loss_weights_sqrt", "loss_norm_sqrt"):
                batch.pop(key, None)
            link_mask = batch.pop("link_token_mask", None)   # e04: link-value tokens
            batch = {k: v.to(trainer.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            if "pixel_values" in batch:
                batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
            with set_current_spmd_mesh(trainer.parallel_dims.spmd_dense_mesh()):
                inputs, labels, extra = trainer.model.preprocess_inputs(
                    batch, parallel_dims=trainer.parallel_dims)
                hidden = trainer.model(inputs, special_tokens={"image_id": trainer.image_token_id},
                                       **extra)
                if link_mask is not None:
                    link_mask = link_mask.to(labels.device) & (labels != -100)
                    loss, correct, link_loss, link_correct = chunked_eval_loss(
                        hidden, labels, trainer.model.lm_head, trainer.training_args.loss_chunks,
                        return_correct=True, link_mask=link_mask)
                else:
                    loss, correct = chunked_eval_loss(hidden, labels, trainer.model.lm_head,
                                                       trainer.training_args.loss_chunks,
                                                       return_correct=True)
            if records and score:
                record = records[0]
                values = torch.stack((loss.double(), loss.new_tensor(count).double(),
                                      correct.double(), loss.new_tensor(1).double()))
                for axis in ("family", "pages", "context", "format"):
                    key = f"{axis}/{record[axis]}"
                    if key not in breakdown:
                        breakdown[key] = torch.zeros_like(values)
                    breakdown[key] += values
                if link_mask is not None and bool(link_mask.any()):
                    link_values = torch.stack((link_loss.double(), link_mask.sum().double(),
                                               link_correct.double(), loss.new_tensor(1).double()))
                    key = f"link/{record['family']}"
                    breakdown[key] = breakdown.get(key, torch.zeros_like(values)) + link_values
            if score:
                totals[0] += loss.double()
                totals[1] += count
                totals[2] += samples
            completed += 1
        if trainer.dp_mesh is not None:
            torch.distributed.all_reduce(totals, group=trainer.dp_mesh.get_group())
        if totals[1].item() == 0:
            raise RuntimeError("Validation produced no supervised tokens; run comic_data inspect.")
        metrics = {"val/loss": (totals[0] / totals[1]).item(),
                   "val/assistant_tokens": int(totals[1].item()),
                   "val/samples": int(totals[2].item()), "val/batches_per_rank": completed}
        from train.comic_metrics import validation_metrics
        local = {key: value.cpu().tolist() for key, value in breakdown.items()}
        groups = [local]
        if trainer.dp_mesh is not None:
            groups = [None] * trainer.dp_size
            torch.distributed.all_gather_object(groups, local, group=trainer.dp_mesh.get_group())
        metrics.update(validation_metrics(groups))
        metrics["val/seconds"] = time.monotonic() - started
        if manifest:
            metrics["val/manifest_sha256"] = manifest.sha256
            metrics["val/manifest_examples"] = len(manifest.entries)
        if trainer.if_log_rank():
            logger.info(f"validation step={trainer.global_step}: {metrics}")
            wandb.log(metrics, step=trainer.global_step, commit=False)
        return metrics
    finally:
        trainer.model._skip_lm_head = old_skip
        trainer.model.train(was_training)
        del iterator, loader
