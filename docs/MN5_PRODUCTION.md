# One full training pass on MN5

The production profile is `configs/mn5/comic_qwen3_5_2b_production.toml`, launched
with `scripts/comic_mn5_production.sbatch`. Smoke-test and debug defaults remain
separate. This profile requests 8 nodes / 32 GPUs, `acc_ehpc` QoS on partition
`acc`, 80 CPUs/task, and up to 3 days. Verify the allocation with `--test-only`.

## Schedule

| Action | Production setting |
|---|---|
| Training duration | One finite pass, until every rank's loader is exhausted |
| Checkpoint | At every validation (for best selection), every 500 steps, and at the end |
| Fixed validation | Steps 25, 50, 75, 100, then every 100 steps, and at the end; all 5,120 examples (~179 s on 32 GPUs) |
| Checkpoint retention | Latest 3 completed checkpoints, plus best if older |
| Best score | Lowest `val/macro_family_loss` for the same manifest |
| Learning rate | 100-step linear warmup, then constant 1e-5 for all model groups |
| Batching | Two 30,720-token rows per GPU; DDP; no accumulation |
| Images / loss | Longest side 960; 64 loss chunks |

`repeat=false` and `until_data_exhausted=true` select full-pass mode. Its
`total_steps` value does **not** stop training. To avoid guessing a cosine horizon,
the profile uses WSD with decay disabled. The zero-decay scheduler now holds LR
after warmup even beyond its nominal step horizon. Warmup is an explicit initial
choice of 100 steps; tune only after evaluating measured training behavior.
This changes the production scheduler from the smoke config's short cosine run.

Full-pass mode is currently restricted to DDP, TP=1 and `tpi_multiplier=1.0`.
It drains all finite rank streams instead of stopping at the first empty rank.
Finished ranks run dummy forwards/backwards with all labels ignored so that
collective counts stay aligned. They contribute zero supervised tokens and are
not counted as real examples. One CPU padding template is broadcast at startup;
it moves to GPU only on exhausted ranks. Uneven tails waste some computation but
do not discard remaining training batches. Regular steps add one small rank-status
collective; benchmark performance on MN5.

"Full pass" means the training split is traversed through its configured loader,
not every task variant is evaluated and not every raw page supplies a gradient.
Missing/empty tasks or supported annotations and unencodable/oversized tasks
remain skipped under the existing policy. Multi-page groups consume their pages
together. No validation/test pages are trained. The final completion log and
`data/full_pass_complete=1` indicate every rank's finite stream ended. A scheduler
walltime termination is not a completed pass; resume from the last checkpoint.

## Checkpoint safety and best selection

Each checkpoint includes model, optimizer, scheduler and configured loader/metric
states. A `checkpoint_complete.json` marker is published only after a barrier
following all rank writes. Retention runs on rank zero and only removes marked
`checkpoint-step-N` directories in the current output directory. Unmarked folders,
symlinks, checkpoints in other run directories and unrelated files are not deleted.
Retention is opt-in: the general default `checkpoint_keep_last=0` keeps everything.
Expect temporary extra disk usage while a new checkpoint is written.

`best_checkpoint.json` at the run root records the retained checkpoint path, step,
metric, score and manifest hash. It is a pointer record, not a second model copy.
Ties retain the earlier best; NaN/Inf never become best. Scores from changed
manifests/metrics are not compared. Validation precedes saving at shared intervals.
With best selection enabled, validation also triggers a save if its interval differs
from the periodic save interval, ensuring the selected model is resumable.

Resuming restores best-selection state from the selected checkpoint's completion
marker. An older best in a separate source run is referenced there and never pruned
by the new run; preserve that source directory. Selection falls back to a new best
if the previous referenced checkpoint has been removed. Automatically finding the
latest step ignores unmarked interrupted writes once managed checkpoints exist.

Comic token counters are restored from each rank's existing
`comic_metrics_rankN.json` sidecar. Shared DCP scalar entries cannot preserve
different rank-local counts; earlier resume logs could therefore show incorrect
`tokens seen` totals. This correction works with existing comic checkpoints and
does not change model/optimizer loading. Resume is not a bit-for-bit replay
guarantee: per-rank RNG states are not currently checkpointed, stochastic rounding
is enabled, and the production profile does not request deterministic kernels.

## User-run commands

First finish dataset verification, transfer the manifest, and synchronize all new
and changed source files. Run the full-dataset smoke and exact-layout restore tests
from [MN5 full dataset](MN5_FULL_DATASET.md). The new zero-loss tail needs a GPU
test with a small finite dataset to validate full DDP/model behavior; CPU tests
alone do not establish CUDA correctness or performance.

On MN5, after checks are satisfactory:

```bash
cd ~/Comics/vlm-training
mkdir -p logs
sbatch --test-only scripts/comic_mn5_production.sbatch
sbatch scripts/comic_mn5_production.sbatch
```

Outputs go to `.../comic-vlm/training_runs/mn5_full_pass_JOBID/`.
To resume after interruption, keep the same 8-node layout and training configuration:

```bash
sbatch scripts/comic_mn5_production.sbatch \
  --training.resume-checkpoint \
  --training.load-dir /gpfs/scratch/ehpc543/uab637759/comic-vlm/training_runs/mn5_full_pass_PREVIOUS_JOB_ID
```

This selects the latest completed checkpoint in that run and writes new output
under the new job ID. `--training.start-step N` selects a retained step explicitly.
Do not resume a repeating example-data/smoke run as a finite production pass;
the data contracts differ. Keep dataset files and the validation manifest unchanged.

Check `best_checkpoint.json` to find the best validated model. Full-pool evaluation,
generated-answer metrics and adaptive sampling are still not implemented. Adjust
the 500-step intervals after measuring `val/seconds` and checkpoint overhead.

Implementation checks passed: 32 existing comic CPU tests and 8 production
policy/finite-pass tests, including three-process Gloo collective execution.
Config parsing, shell syntax and focused lint checks passed. No production
dataset traversal, checkpoint deletion outside temporary test directories,
GPU training, commit/push or Slurm submission was performed by the assistant.
