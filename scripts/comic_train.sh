#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
source "$script_dir/comic_env.sh"
mkdir -p "$WANDB_DIR" "$TILELANG_TMP_DIR"
config="${COMIC_CONFIG:-configs/local/comic_qwen3_5_2b.toml}"
# Explicit GPU count: never claim every GPU on a shared local node.
gpus="${NGPUS:-1}"
exec "$COMIC_ENV/bin/torchrun" --standalone --nnodes=1 --nproc_per_node="$gpus" \
  -m train.train_qwen --config "$config" "$@"
