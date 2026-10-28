#!/usr/bin/env bash
# One experiment = one frozen config in configs/mn5/experiments/<EXP>.toml.
# Submit:  sbatch --job-name=<EXP> scripts/comic_mn5_experiment.sbatch <EXP> [trainer overrides]
# Output:  $COMIC_STORAGE/training_runs/experiments/<EXP>_<jobid>/ (checkpoints, copy of config)
# W&B:     run name <EXP>-<jobid>; Slurm logs: logs/<EXP>-<jobid>.{out,err}
#SBATCH --account=ehpc543
#SBATCH --qos=acc_ehpc
#SBATCH --partition=acc
#SBATCH --job-name=comic-vlm-experiment
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
EXP="${1:?usage: sbatch --job-name=<EXP> scripts/comic_mn5_experiment.sbatch <EXP> [overrides]}"
shift
cd "${COMIC_MN5_REPO:-/home/uab/uab637759/Comics/vlm-training}"
CONFIG="configs/mn5/experiments/$EXP.toml"
[[ -r "$CONFIG" ]] || { echo "Missing experiment config: $CONFIG" >&2; exit 1; }
STORAGE="${COMIC_MN5_SCRATCH:-/gpfs/scratch/ehpc543/uab637759/comic-vlm}"
OUT="$STORAGE/training_runs/experiments/${EXP}_${SLURM_JOB_ID}"
mkdir -p "$OUT"
cp "$CONFIG" "$OUT/config.toml"
{ echo "experiment=$EXP"; echo "job=$SLURM_JOB_ID"; echo "submitted=$(date -Is)"
  echo "git=$(git rev-parse HEAD 2>/dev/null || echo unknown)"; echo "overrides=$*"
  echo "--- description (config header) ---"
  sed -n '/^\[/q; s/^# \{0,1\}//p' "$CONFIG"; } > "$OUT/experiment.txt"
export COMIC_MN5_PRODUCTION_CONFIG="$CONFIG"
# The production launcher passes COMIC_VAL_MANIFEST explicitly; use the experiment's own.
VAL_MANIFEST="$(sed -n 's/^comic_val_manifest *= *"\([^"]*\)".*/\1/p' "$CONFIG")"
export COMIC_VAL_MANIFEST="${COMIC_VAL_MANIFEST:-$VAL_MANIFEST}"
echo "val_manifest=$COMIC_VAL_MANIFEST" >> "$OUT/experiment.txt"
# Production launcher (checks, env, val manifest); later options override its defaults.
exec bash scripts/comic_mn5_production.sbatch \
  --training.output-dir "$OUT" \
  --wandb.run-name "$EXP-$SLURM_JOB_ID" "$@"
