import os
import re

import torch
import torch.distributed.checkpoint

from train.logger import logger


def _checkpoint_dir(output_dir: str, step) -> str:
    return os.path.join(output_dir, f"checkpoint-step-{step}")


def _dataloader_state_path(output_dir: str, step, data_rank: int) -> str:
    return os.path.join(_checkpoint_dir(output_dir, step), f"dataloader_state_rank{data_rank}.pth")


def save_dataloader_state(
    output_dir: str, step, loader, data_rank: int, is_leader: bool, is_log_rank: bool,
    *, strict: bool = False,
) -> None:
    """Save the energon dataloader state to data_rank"""
    if not is_leader:
        return
    checkpoint_dir = _checkpoint_dir(output_dir, step)
    try:
        # the distributed checkpoint save creates this dir, but a config with
        # save_steps not aligned to the DCP write (or DCP disabled) may not have
        os.makedirs(checkpoint_dir, exist_ok=True)
        state = loader.save_state_rank()
        torch.save(state, _dataloader_state_path(output_dir, step, data_rank))
    except Exception as e:
        logger.info(f"data_rank: {data_rank}")
        logger.info(f"exception saving dataloader state: {e}")
        if strict:
            raise
    else:
        if is_log_rank:
            logger.info(f"dataloader state at step {step} saved.")


def load_dataloader_state(output_dir: str, step, loader, data_rank: int, *, strict=False) -> None:
    """Restore the energon dataloader state for ``data_rank``"""
    path = _dataloader_state_path(output_dir, step, data_rank)
    if not os.path.exists(path):
        if strict:
            raise FileNotFoundError(f"Required dataloader checkpoint is missing: {path}")
        logger.info(f"no dataloader state at {path}; starting data stream from scratch")
        return
    try:
        state = torch.load(path, weights_only=False)
        loader.restore_state_rank(state)
    except Exception as e:
        logger.info(f"data_rank: {data_rank}")
        logger.info(f"exception restoring dataloader state: {e}")
        if strict:
            raise


def save_distributed_checkpoint(output_dir: str, step, state_dict: dict, rank: int, is_log_rank: bool,
                                *, strict=False) -> None:
    """Save state; comic runs use strict=True so failures abort the run."""
    checkpoint_dir = _checkpoint_dir(output_dir, step)
    try:
        logger.info(f"checkpointing at {checkpoint_dir}")
        torch.distributed.checkpoint.save(
            state_dict=state_dict,
            checkpoint_id=checkpoint_dir,
        )
    except Exception as e:
        logger.info(f"rank: {rank}")
        logger.info(f"exception during checkpointing: {e}")
        if strict:
            raise
    else:
        if is_log_rank:
            logger.info(f"checkpoint at step {step} saved.")


def load_distributed_checkpoint(output_dir: str, step_num, state_dict: dict, rank: int,
                                *, strict=False) -> dict | None:
    """Load ``step_num`` into ``state_dict`` in-place and return it, or ``None``
    on failure. Synchronizes all ranks before loading."""
    checkpoint_dir = _checkpoint_dir(output_dir, step_num)

    # we syncronize all of the processes
    torch.distributed.barrier()

    try:
        logger.info(f"checkpointing at {checkpoint_dir}")
        torch.distributed.checkpoint.load(
            state_dict=state_dict,
            checkpoint_id=checkpoint_dir,
        )
    except Exception as e:
        logger.info(f"rank: {rank}")
        logger.info(f"exception during checkpointing: {e}")
        if strict:
            raise
        return None
    return state_dict


def find_latest_checkpoint_step(output_dir: str) -> int | None:
    """Return the largest step number among ``checkpoint-step-*`` dirs, or
    ``None`` if there is nothing to resume from."""
    from pathlib import Path
    root = Path(output_dir)
    if not root.is_dir():
        return None
    candidates = [(int(match[1]), path) for path in root.iterdir()
                  if (match := re.fullmatch(r"checkpoint-step-(\d+)", path.name))
                  and path.is_dir() and not path.is_symlink()]
    managed = [(step, path) for step, path in candidates
               if (path / "checkpoint_complete.json").is_file()]
    # Legacy directories have no completion marker. Once managed checkpoints
    # exist, never auto-resume a later interrupted/unmarked write.
    return max((step for step, _ in (managed or candidates)), default=None)
