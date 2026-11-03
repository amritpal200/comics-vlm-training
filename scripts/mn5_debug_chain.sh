#!/usr/bin/env bash
# Train an experiment in the 2 h debug queue as a chain of resumed pieces (MN5 login node).
#
#   nohup bash scripts/mn5_debug_chain.sh e05_assoc_groups > ~/chain_e05.log 2>&1 &
#
# Each piece: acc_debug, 8 nodes, 2 h, no validation (all time goes to training), a checkpoint
# every 50 steps (the 2 h limit loses at most ~7 min). The next piece resumes from the newest
# complete checkpoint of this chain only (never from smoke tests or other runs). The chain stops
# when the run reports its data passes done, or after MAX_PIECES.
#
# acc_debug takes one submitted job per user: to run another debug job between pieces (e.g. an
# evaluation), append its full sbatch command line to ~/chain_<exp>/queue.txt; the chain submits
# it, waits for it, then continues. `touch ~/chain_<exp>/stop` ends the chain after the piece.
set -uo pipefail
EXP=${1:?usage: mn5_debug_chain.sh EXPERIMENT [MAX_PIECES]}
MAX_PIECES=${2:-12}
REPO=${COMIC_MN5_REPO:-$HOME/Comics/vlm-training}
RUNS=/gpfs/scratch/ehpc543/uab637759/comic-vlm/training_runs/experiments
STATE=$HOME/chain_$EXP
mkdir -p "$STATE"
touch "$STATE/jobs.txt" "$STATE/queue.txt"
cd "$REPO"
export WANDB__SERVICE_WAIT=300   # W&B service start timeouts (job 48247917)

wait_for() {   # until the job has left the queue
    while squeue -h -j "$1" 2>/dev/null | grep -q .; do sleep 120; done
}
latest_checkpoint() {   # "<run dir> <step>" of the newest complete checkpoint among this chain's jobs
    local best_step=-1 best_dir="" job dir ckpt step
    while read -r job; do
        dir=$RUNS/${EXP}_$job
        for ckpt in "$dir"/checkpoint-step-*; do
            [[ -f $ckpt/checkpoint_complete.json ]] || continue
            step=${ckpt##*-}
            ((step > best_step)) && { best_step=$step; best_dir=$dir; }
        done
    done < "$STATE/jobs.txt"
    ((best_step >= 0)) && echo "$best_dir $best_step"
}
submit() {   # sbatch, retrying while another debug job of ours is still queued
    local out
    until out=$(sbatch --parsable "$@" 2>&1); do
        echo "$(date +%T) sbatch refused (${out##*: }); retry in 5 min"; sleep 300
    done
    echo "${out%%;*}"
}

for ((piece = 1; piece <= MAX_PIECES; piece++)); do
    [[ -f $STATE/stop ]] && { echo "$(date '+%F %T') stop file found"; break; }
    # other debug jobs requested in between (one per line, full sbatch arguments)
    while [[ -s $STATE/queue.txt ]]; do
        line=$(head -1 "$STATE/queue.txt"); sed -i 1d "$STATE/queue.txt"
        eval "set -- ${line#sbatch }"
        job=$(submit "$@"); echo "$(date '+%F %T') queued extra job $job: $line"; wait_for "$job"
    done
    args=(--data.val-every 0 --training.no-save-best-checkpoint --training.save-steps 50)
    if resume=$(latest_checkpoint); then
        read -r dir step <<< "$resume"
        args+=(--training.resume-checkpoint --training.load-dir "$dir" --training.start-step "$step")
        echo "$(date '+%F %T') piece $piece resumes from $dir step $step"
    else
        echo "$(date '+%F %T') piece $piece starts from scratch"
    fi
    job=$(submit --qos=acc_debug --time=02:00:00 --nodes=8 --exclude=as04r5b02 --job-name="${EXP}_p$piece" \
          scripts/comic_mn5_experiment.sbatch "$EXP" "${args[@]}")
    echo "$job" >> "$STATE/jobs.txt"
    echo "$(date '+%F %T') piece $piece = job $job"
    wait_for "$job"
    log=$REPO/logs/${EXP}_p$piece-$job.out
    last=$(sed 's/\x1b\[[0-9;]*m//g' "$log" 2>/dev/null | grep -aoE ' - [0-9]+ - loss' | tail -1 | grep -oE '[0-9]+')
    echo "$(date '+%F %T') piece $piece ended at step ${last:-?}; newest checkpoint: $(latest_checkpoint || echo none)"
    if grep -aq "data pass(es) reached" "$log" 2>/dev/null; then
        echo "$(date '+%F %T') training finished"; break
    fi
done
echo "$(date '+%F %T') chain done; jobs: $(tr '\n' ' ' < "$STATE/jobs.txt")"
