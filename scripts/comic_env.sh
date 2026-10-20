#!/usr/bin/env bash
# Source this file. Override COMIC_STORAGE on MN5 before sourcing.
export COMIC_STORAGE="${COMIC_STORAGE:-/data/151-3/comics}"
export COMIC_UV_BASE="${COMIC_UV_BASE:-$COMIC_STORAGE/.cache/uv_cache}"
export UV_CACHE_DIR="$COMIC_UV_BASE/cache"
export UV_PYTHON_INSTALL_DIR="$COMIC_UV_BASE/python"
export COMIC_ENV="${COMIC_ENV:-$COMIC_UV_BASE/envs/comic-vlm}"
export HF_HOME="${HF_HOME:-$COMIC_STORAGE/.cache/hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export WANDB_DIR="${WANDB_DIR:-$COMIC_STORAGE/training_runs/wandb}"
export WANDB_LOG_MODEL=false
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$COMIC_STORAGE/.cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$COMIC_STORAGE/.cache/inductor}"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-$COMIC_STORAGE/.cache/tilelang}"
export TILELANG_TMP_DIR="${TILELANG_TMP_DIR:-$TILELANG_CACHE_DIR/tmp}"
export PYTHONNOUSERSITE=1
