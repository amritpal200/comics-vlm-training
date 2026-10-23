#!/usr/bin/env bash
# Production single-pass training. Submit after successful full-pass smoke/restore tests.
# Training/transfer are user-run; see docs/MN5_FULL_DATASET.md.
#SBATCH --account=ehpc543
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --job-name=comic-vlm-production
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "${COMIC_MN5_REPO:-/home/uab/uab637759/Comics/vlm-training}"
export COMIC_MN5_DATASET="${COMIC_MN5_DATASET:-${COMIC_MN5_SCRATCH:-/gpfs/scratch/ehpc543/uab637759/comic-vlm}/datasets/combined_mangasDatasets}"
export COMIC_CONFIG="${COMIC_MN5_PRODUCTION_CONFIG:-configs/mn5/comic_qwen3_5_2b_production.toml}"
source scripts/comic_mn5_env.sh
export COMIC_VAL_MANIFEST="${COMIC_VAL_MANIFEST:-$COMIC_STORAGE/datasets/validation_manifests/combined_mangas_v1_5120.json}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

for required in "$COMIC_CONFIG" "$COMIC_DATASET/energon_metadataset.yaml" \
  "$COMIC_DATASET/.nv-meta/split.yaml" "$COMIC_DATASET/.nv-meta/dataset.yaml" \
  "$COMIC_VAL_MANIFEST" "$COMIC_STORAGE/task_catalog/task_catalog_v1.json" \
  "$COMIC_STORAGE/models/Qwen3.5-2B/config.json"; do
  if [[ ! -r "$required" ]]; then
    echo "Missing required file: $required" >&2
    exit 1
  fi
done
if [[ ! -x "$COMIC_ENV/bin/torchrun" ]]; then
  echo "Missing training environment: $COMIC_ENV" >&2
  exit 1
fi

# Reuse the established module setup and srun/torchrun topology. The inner
# script's SBATCH comments have no effect when invoked with bash.
# User trainer overrides come last, including optional restore/output options.
exec bash scripts/comic_mn5.sbatch \
  --data.comic-val-manifest "$COMIC_VAL_MANIFEST" \
  --training.output-dir "$COMIC_STORAGE/training_runs/mn5_full_pass_$SLURM_JOB_ID" \
  --wandb.run-name "mn5-full-pass-$SLURM_JOB_ID" "$@"
