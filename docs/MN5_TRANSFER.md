# MN5 first training transfer (ehpc543 / uab637759)

For the final combined dataset and the 32-GPU fixed-validation smoke test, use
[MN5 full dataset](MN5_FULL_DATASET.md). The instructions below retain the
original example-dataset workflow. Bulk transfers should use the verified
`uab637759@transfer1.bsc.es` endpoint; keep the `mn5` login alias for code/jobs.

Code: `/home/uab/uab637759/Comics/vlm-training`.
Environment and offline bundle: `/gpfs/projects/ehpc543/uab637759/comic-vlm`.
Model, data, catalog, outputs and runtime caches:
`/gpfs/scratch/ehpc543/uab637759/comic-vlm`.
Scratch is working storage; retain source data and archive important checkpoints.

## 1. Review, commit, and push code on CVC

Review `git status --short` and `git diff`. Commit intended changes, including
new files, before running the existing helper:

```bash
cd /home/asingh/Comics/Code_trainVLM/vlm-training
~/Comics/scripts/mn5.sh push
```

The helper transfers committed code and updates the MN5 checkout. No environment
bundle rebuild is needed for these repository-only path changes.

## 2. Create directories on MN5

```bash
cd ~/Comics/vlm-training
source scripts/comic_mn5_env.sh
mkdir -p "$COMIC_BUNDLE" "$COMIC_UV_BASE" \
  "$COMIC_STORAGE/models/Qwen3.5-2B" "$COMIC_DATASET" \
  "$COMIC_STORAGE/task_catalog" "$COMIC_STORAGE/training_runs" logs
```

## 3. Transfer from CVC (rerunnable; no deletion)

```bash
MN5_PROJECT=/gpfs/projects/ehpc543/uab637759/comic-vlm
MN5_SCRATCH=/gpfs/scratch/ehpc543/uab637759/comic-vlm

rsync -a --partial --info=progress2 \
  /data/151-3/comics/training_env_bundle/offline/ \
  "uab637759@transfer1.bsc.es:$MN5_PROJECT/training_env_bundle/offline/"

rsync -aL --partial --info=progress2 \
  /data/151-3/comics/models/Qwen3.5-2B/ \
  "uab637759@transfer1.bsc.es:$MN5_SCRATCH/models/Qwen3.5-2B/"

rsync -a --partial --info=progress2 \
  /data/151-3/comics/task_catalog/ \
  "uab637759@transfer1.bsc.es:$MN5_SCRATCH/task_catalog/"

rsync -a --partial --info=progress2 \
  /data/151-3/comics/prova_energonWebdataset/ \
  "uab637759@transfer1.bsc.es:$MN5_SCRATCH/datasets/prova_energonWebdataset/"
```

Directory transfers include hidden Energon metadata. Model `-L` dereferences
snapshot symlinks. Do not copy the CVC virtual environment. Keep the transferred
bundle's Python runtime at its destination after creating the environment.

## 4. Install on MN5, without internet

```bash
cd ~/Comics/vlm-training
source scripts/comic_mn5_env.sh
bash scripts/install_comics_offline.sh "$COMIC_BUNDLE/offline"
```

Installation checks SHA256SUMS and refuses to overwrite an existing environment.
It installs to project storage, not scratch or home.

## 5. Preflight on an allocated GPU node

Use your allocation's supported GPU allocation procedure; do not run CUDA work
on the login node. Once inside the allocation:

```bash
cd ~/Comics/vlm-training
source scripts/comic_mn5_env.sh
module load cuda/13.2 gcc/13.2.0
"$COMIC_ENV/bin/python" utils/comic_preflight.py \
  --config configs/mn5/comic_qwen3_5_2b.toml --cuda
```

## 6. Submit the short four-GPU test

The launcher requests account `ehpc543`, QoS `acc_debug`, partition `acc`, one
node, four GPUs, 80 CPUs (20 per GPU), and 30 minutes. The account/QoS were confirmed by sacctmgr;
partition `acc` is the existing launcher setting and is not yet verified by
successful submission. Confirm it from an accepted BSC job example, or override
with `sbatch --partition=CONFIRMED_PARTITION` if required.

```bash
cd ~/Comics/vlm-training
mkdir -p logs
sbatch scripts/comic_mn5.sbatch
```

Settings: 20 steps, two 30,720-token rows per GPU, image limit 960, 64 loss chunks,
DDP, equal peak LR 1e-5, four-page mix 70/15/10/5. This remains a memory-fit test.
Output: `SCRATCH/training_runs/mn5_debug_JOBID`; W&B: `SCRATCH/training_runs/wandb`.
Slurm stdout/stderr: repository `logs/` directory.

To retrieve W&B runs on CVC without uploading:

```bash
mkdir -p /data/151-3/comics/training_runs/mn5_wandb
rsync -a --partial --info=progress2 \
  mn5:/gpfs/scratch/ehpc543/uab637759/comic-vlm/training_runs/wandb/ \
  /data/151-3/comics/training_runs/mn5_wandb/
```

Then use the local training environment's `wandb sync` on the chosen copied run.
The generic mn5.sh W&B helper's default `~/wandb_logs` is not used by this setup.
