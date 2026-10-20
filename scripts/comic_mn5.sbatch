#!/usr/bin/env bash
# Submit with --account=YOUR_ACCOUNT and --export=ALL,COMIC_STORAGE=YOUR_PATH
#SBATCH --job-name=comic-vlm-debug
#SBATCH --partition=acc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=40
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
: "${COMIC_STORAGE:?Set your MN5 project/scratch storage path}"
cd "${COMIC_REPO:-$HOME/Comics/vlm-training}"
source scripts/comic_env.sh
module load "${COMIC_CUDA_MODULE:-cuda/13.2}" "${COMIC_GCC_MODULE:-gcc/13.2.0}"
mkdir -p "$WANDB_DIR" "$TILELANG_TMP_DIR"
export UV_OFFLINE=1 OMP_NUM_THREADS=8
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${nodes[0]}"
export MASTER_PORT="${MASTER_PORT:-29500}"
# Relative neighbours stay valid when the complete dataset is transferred.
srun --cpu-bind=none "$COMIC_ENV/bin/torchrun" \
  --nnodes="$SLURM_NNODES" --nproc_per_node=4 \
  --rdzv_id="$SLURM_JOB_ID" --rdzv_backend=c10d \
  --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
  -m train.train_qwen --config configs/local/comic_qwen3_5_2b.toml \
  --training.model-dir "$COMIC_STORAGE/models/Qwen3.5-2B" \
  --training.output-dir "$COMIC_STORAGE/training_runs/mn5_debug_$SLURM_JOB_ID" \
  --data.data-path "$COMIC_STORAGE/prova_energonWebdataset/energon_metadataset.yaml" \
  --data.comic-root "$COMIC_STORAGE/prova_energonWebdataset" \
  --data.comic-index "$COMIC_STORAGE/prova_energonWebdataset/comic_sequences.sqlite" \
  --data.comic-catalog "$COMIC_STORAGE/task_catalog/task_catalog_v1.json" "$@"
