"""Finite, fixed-task validation for the TP=1 debug path."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def chunked_eval_loss(hidden, labels, head, chunks, *, return_correct=False):
    """Token-summed CE without backward or a full sequence-by-vocab allocation."""
    total = hidden.new_zeros((), dtype=torch.float32)
    correct = hidden.new_zeros((), dtype=torch.int64)
    for states, targets in zip(hidden.chunk(chunks), labels.chunk(chunks)):
        logits = head(states).float()
        total += F.cross_entropy(logits, targets, ignore_index=-100, reduction="sum")
        if return_correct:
            correct += ((logits.argmax(-1) == targets) & (targets != -100)).sum()
    return (total, correct) if return_correct else total


@torch.no_grad()
def validate(trainer):
    from megatron.energon import get_val_dataset, get_loader, WorkerConfig
    from megatron.energon.errors import reraise_exception
    from data.task_encoder_factory import build_task_encoder
    from train.parallel.spmd import set_current_spmd_mesh, set_spmd_meshes
    from train.logger import logger
    import wandb

    if trainer.tp_size != 1:
        raise ValueError("Periodic validation currently requires tp_size=1.")
    args = trainer.data_args
    if args.val_batches < 1:
        raise ValueError("val_batches must be positive")
    worker = WorkerConfig(rank=trainer.data_rank, world_size=trainer.dp_size, num_workers=0,
                          seed_offset=args.val_seed, global_error_handler=reraise_exception)
    encoder, _ = build_task_encoder(
        args, trainer.processor, image_token_id=trainer.image_token_id,
        video_token_id=trainer.video_token_id, spatial_merge_size=trainer.spatial_merge_size,
        split="val",
    )
    dataset = get_val_dataset(args.data_path, split_part="val", worker_config=worker,
                              batch_size=1, packing_buffer_size=1, task_encoder=encoder)
    loader = get_loader(dataset)
    iterator = iter(loader)
    was_training = trainer.model.training
    old_skip = getattr(trainer.model, "_skip_lm_head", False)
    totals = torch.zeros(3, dtype=torch.float64, device=trainer.device)
    set_spmd_meshes(dense_mesh=trainer.parallel_dims.spmd_dense_mesh(), sparse_mesh=None)
    trainer.model.eval()
    trainer.model._skip_lm_head = True
    completed = 0
    breakdown = {}
    try:
        for _ in range(args.val_batches):
            batch = next(iterator, None)
            # Every FSDP rank must enter the same number of forwards.
            if not trainer._all_ranks_have_batch(batch is not None):
                break
            records = batch.pop("comic_records", None)
            if records is not None and len(records) != 1:
                raise ValueError("Per-task validation requires packing_buffer_size=1")
            count = batch.pop("num_valid_tokens")
            samples = batch.pop("num_samples")
            batch.pop("num_tokens")
            batch = {k: v.to(trainer.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            if "pixel_values" in batch:
                batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
            with set_current_spmd_mesh(trainer.parallel_dims.spmd_dense_mesh()):
                inputs, labels, extra = trainer.model.preprocess_inputs(
                    batch, parallel_dims=trainer.parallel_dims)
                hidden = trainer.model(inputs, special_tokens={"image_id": trainer.image_token_id},
                                       **extra)
                loss, correct = chunked_eval_loss(hidden, labels, trainer.model.lm_head,
                                                   trainer.training_args.loss_chunks,
                                                   return_correct=True)
            if records:
                record = records[0]
                values = torch.stack((loss.double(), loss.new_tensor(count).double(),
                                      correct.double(), loss.new_tensor(1).double()))
                for axis in ("family", "pages", "context", "format"):
                    key = f"{axis}/{record[axis]}"
                    if key not in breakdown:
                        breakdown[key] = torch.zeros_like(values)
                    breakdown[key] += values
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
        if trainer.if_log_rank():
            logger.info(f"validation step={trainer.global_step}: {metrics}")
            wandb.log(metrics, step=trainer.global_step, commit=False)
        return metrics
    finally:
        trainer.model._skip_lm_head = old_skip
        trainer.model.train(was_training)
        del iterator, loader
