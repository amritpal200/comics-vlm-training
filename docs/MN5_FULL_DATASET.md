# MN5 final-dataset smoke test

This is a 20-step integration test on the final dataset, not a production schedule.
The original example-data config and launcher remain available unchanged.
Run transfers, Git synchronization and Slurm submissions yourself.

## Settings

`configs/mn5/comic_qwen3_5_2b_full_smoke.toml` keeps DDP, two 30,720-token
rows/GPU, 61,440 tokens/microbatch, image longest side 960, loss chunks 64 and
1e-5 learning rate for all three parameter groups. Page/task/context/format
sampling settings are unchanged. Warmup is 2 steps, checkpoints every 10,
and the complete 5,120-example manifest runs at step 20 (once).

`scripts/comic_mn5_full.sbatch` requests 8 nodes / 32 GPUs, 80 CPUs per task,
one torchrun task per node, partition `acc`, QoS `acc_debug`, and two hours.
These requests use previously observed allocation limits; `sbatch --test-only`
must be checked against current MN5 policy. It uses the existing environment,
module setup and distributed launcher. The allocator defaults to
`expandable_segments:True`. No new dependency or environment rebuild is required
by these config/launcher changes.

Local validation passed: TOML/dataclass parsing, shell syntax, and mocked
eight-node launch/restore argument checks (including override precedence).
No MN5 job or training was launched during implementation.

Under `/gpfs/scratch/ehpc543/uab637759/comic-vlm`:

| Asset | Relative path |
|---|---|
| Final data, including native Energon metadata/indexes | `datasets/combined_mangasDatasets/` |
| Fixed validation | `datasets/validation_manifests/combined_mangas_v2_5120.json` |
| Shared catalog | `task_catalog/task_catalog_v1.json` |
| Model | `models/Qwen3.5-2B/` |
| New run outputs | `training_runs/mn5_full_smoke_JOBID/` |

The split specification and validation report are useful records but not required
by the training loader. It reads `.nv-meta/split.yaml` inside the dataset.
The final dataset's `energon_metadataset.yaml` uses relative `path: .` entries.

## 1. Finish transfers and verification

Use `uab637759@transfer1.bsc.es` for bulk data, not the `mn5` login alias.
Finish the read-only dataset check, inspect its exit status and hashing coverage,
and resolve missing/different files. Transfer the validation manifest separately:
it lives outside the local TAR directory. Do not train while TARs are changing.

The generated manifest has 5,120 examples, 160 per each of 32 families, 8,648
unique page pairs across 72 val TARs, and no family shortages. Page groups:
3,040 single / 680 double / 770 triple / 630 quadruple. Estimated contexts:
4,252 at 4K / 801 at 8K / 57 at 12K / 10 at 20K, none at 28,672.
This is family coverage, not proof of long-context memory safety.

## 2. Review, commit and synchronize code from CVC

```bash
cd /home/asingh/Comics/Code_trainVLM/vlm-training
git status --short
git diff
```

Commit the intended changes, including new `data/comic_resolver.py`,
`data/comic_validation.py`, `utils/build_comic_validation.py`, the new full-smoke
config/launcher and related modified encoder/config/validation/metrics/tests/docs.
Untracked files do not appear in a plain `git diff`; inspect and stage them too.
Then use the existing helper, which pushes committed code and updates MN5:

```bash
bash /home/asingh/Comics/scripts/mn5.sh push
```

Do not silently discard unrelated working-tree changes. Confirm the MN5 checkout
contains the same intended commit before submitting.

## 3. Preflight on MN5

From an allocated GPU node, run the existing CPU/import and tiny CUDA-kernel checks:

```bash
cd ~/Comics/vlm-training
source scripts/comic_mn5_env.sh
module load cuda/13.2 gcc/13.2.0
"$COMIC_ENV/bin/python" utils/comic_preflight.py \
  --config configs/mn5/comic_qwen3_5_2b_full_smoke.toml --cuda
```

This does not verify every TAR or load the full model. The launcher checks key
files exist; the actual validation reader checks manifest/catalog/encoding identity
and selected payloads. The GPU smoke run tests full distributed behavior.

## 4. Submit the 32-GPU smoke test

On the MN5 login node, from the repo:

```bash
cd ~/Comics/vlm-training
mkdir -p logs
sbatch --test-only scripts/comic_mn5_full.sbatch
# Submit after the test is accepted and dataset verification is complete:
sbatch scripts/comic_mn5_full.sbatch
```

For a smaller test, override `--nodes=1` before the script name; that uses 4 GPUs
and runs the same full validation set, so validation takes more rounds.
The default 32-GPU run has 160 validation forwards/rank. Validation uses one
example/row per forward, while training uses two packed rows. `val_batches` is
ignored in manifest mode. Measure `val/seconds`, throughput and memory before
choosing production intervals. Confirm final validation and checkpoint saving
complete, with all 5,120 examples counted and all 32 families represented.

The new wrapper explicitly chooses the full config even if `COMIC_CONFIG` is
inherited from a debug shell. Optional overrides: `COMIC_MN5_FULL_CONFIG`,
`COMIC_MN5_DATASET`, `COMIC_VAL_MANIFEST`, `COMIC_MN5_SCRATCH`, `COMIC_MN5_REPO`.
Keep these consistent with preflight/config paths. Trainer flags after the script
name override its defaults; Slurm flags go before the script name.

## 5. Restore test on the same layout

After a successful 32-GPU smoke run, replace FIRST_JOB_ID below. Restore its
step-10 checkpoint into a new output directory and finish the same 20-step horizon:

```bash
sbatch scripts/comic_mn5_full.sbatch \
  --training.resume-checkpoint \
  --training.start-step 10 \
  --training.load-dir /gpfs/scratch/ehpc543/uab637759/comic-vlm/training_runs/mn5_full_smoke_FIRST_JOB_ID
```

Keep 8 nodes, worker counts, dataset, sampling, image settings and scheduler
horizon unchanged. The new job ID gives a separate output directory. Compare
restored progress, LR and data-state restoration with the original run.
Do not use old example-data checkpoints: dataset and adapter contracts changed.

## 6. Production remains a separate decision

The separate [production profile](MN5_PRODUCTION.md) now implements one finite
pass, validation every 100 steps (saving at each validation for best selection,
plus every 500 steps), latest-three-plus-best retention, and
100-step warmup followed by constant LR. Run and inspect the smoke/restore tests
first. Do not treat this file's 20-step/2-step warmup as a production plan.
No full-pool or generation-based evaluation is scheduled; adaptive sampling is
still deferred. Archive important outputs outside purgeable scratch.
