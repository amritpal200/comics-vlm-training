#!/usr/bin/env bash
# Source on MN5 before offline installation, preflight, or submission.
# MN5-specific overrides avoid accidentally inheriting CVC cache paths.
export COMIC_MN5_PROJECT="${COMIC_MN5_PROJECT:-/gpfs/projects/ehpc543/uab637759/comic-vlm}"
export COMIC_MN5_SCRATCH="${COMIC_MN5_SCRATCH:-/gpfs/scratch/ehpc543/uab637759/comic-vlm}"
export COMIC_REPO="${COMIC_MN5_REPO:-/home/uab/uab637759/Comics/vlm-training}"
export COMIC_STORAGE="$COMIC_MN5_SCRATCH"
export COMIC_UV_BASE="$COMIC_MN5_PROJECT/.cache/uv_cache"
export COMIC_ENV="$COMIC_UV_BASE/envs/comic-vlm"
export COMIC_BUNDLE="$COMIC_MN5_PROJECT/training_env_bundle"
export COMIC_DATASET="${COMIC_MN5_DATASET:-$COMIC_STORAGE/datasets/prova_energonWebdataset}"
export HF_HOME="$COMIC_STORAGE/.cache/hf_cache"
export WANDB_DIR="$COMIC_STORAGE/training_runs/wandb"
export TRITON_CACHE_DIR="$COMIC_STORAGE/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$COMIC_STORAGE/.cache/inductor"
export TILELANG_CACHE_DIR="$COMIC_STORAGE/.cache/tilelang"
export TILELANG_TMP_DIR="$TILELANG_CACHE_DIR/tmp"
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/comic_env.sh"
export UV_OFFLINE=1
