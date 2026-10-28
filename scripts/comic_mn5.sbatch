#!/usr/bin/env bash
# Submit from the repository after creating logs/. See docs/MN5_TRANSFER.md.
#SBATCH --account=ehpc543
#SBATCH --qos=acc_debug
#SBATCH --job-name=comic-vlm-debug
#SBATCH --partition=acc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "${COMIC_MN5_REPO:-/home/uab/uab637759/Comics/vlm-training}"
source scripts/comic_mn5_env.sh
module load "${COMIC_CUDA_MODULE:-cuda/13.2}" "${COMIC_GCC_MODULE:-gcc/13.2.0}"
mkdir -p "$WANDB_DIR" "$TILELANG_TMP_DIR"
export UV_OFFLINE=1 OMP_NUM_THREADS=8
# Optional extra Python packages without changing the environment (e.g. the fla kernel
# overlay for RL generation): sbatch --export=ALL,COMIC_EXTRA_PYTHONPATH=<dir> ...
if [[ -n "${COMIC_EXTRA_PYTHONPATH:-}" ]]; then
  export PYTHONPATH="$COMIC_EXTRA_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
  echo "extra PYTHONPATH: $COMIC_EXTRA_PYTHONPATH"
fi
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${nodes[0]}"
export MASTER_PORT="${MASTER_PORT:-29500}"
# Read the transferred TARs sequentially using their Energon metadata.
srun --cpu-bind=none "$COMIC_ENV/bin/torchrun" \
  --nnodes="$SLURM_NNODES" --nproc_per_node=4 \
  --rdzv_id="$SLURM_JOB_ID" --rdzv_backend=c10d \
  --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
  -m "${COMIC_TRAIN_MODULE:-train.train_qwen}" --config "${COMIC_CONFIG:-configs/mn5/comic_qwen3_5_2b.toml}" \
  --training.model-dir "$COMIC_STORAGE/models/Qwen3.5-2B" \
  --training.output-dir "$COMIC_STORAGE/training_runs/mn5_debug_$SLURM_JOB_ID" \
  --data.data-path "$COMIC_DATASET/energon_metadataset.yaml" \
  --data.comic-root "$COMIC_DATASET" \
  --data.comic-catalog "$COMIC_STORAGE/task_catalog/task_catalog_v1.json" "$@"
