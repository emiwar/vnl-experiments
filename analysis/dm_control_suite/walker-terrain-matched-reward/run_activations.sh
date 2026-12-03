#!/bin/bash
# Record activations_dmc for each run at its own checkpoint step, on the cluster.
#
#   sbatch analysis/dm_control_suite/walker-terrain-matched-reward/run_activations.sh \
#       <eval_list.tsv> <course-set> [--set key=json ...]
#
# Submit from the repo root. The eval list is the one extract.py writes
# (eval_list_800.tsv / eval_list_850.tsv): one run per line, with the run's wandb id and
# checkpoint step. `artifacts ensure --kind activations_dmc` takes a single
# `--set step=`, so this script splits the list by step and calls `ensure` once per
# distinct step. (run, step, course) recordings already in the store are skipped,
# including the 480 215 040 ones from walker-terrain-factors.
#
# One job per course set, e.g.:
#
#   for c in h0.3_irr1 flat stairs_h0.3 h0.3_irr1_tilt10 h0.3_irr1_tilt20 h0.3_irr1_tilt30; do
#     sbatch analysis/dm_control_suite/walker-terrain-matched-reward/run_activations.sh \
#         analysis/dm_control_suite/walker-terrain-matched-reward/eval_list_800.tsv "$c"
#   done

#SBATCH -J vnlMatched
#SBATCH -p gpu,gpu_h200 -t 0-08:00 --mem=48000 -c 4 -o slurm_logs/%j.out -e slurm_logs/%j.err --gres=gpu

set -euo pipefail

LIST="${1:?usage: sbatch run_activations.sh <eval_list.tsv> <course-set> [--set key=json ...]}"
COURSE="${2:?usage: sbatch run_activations.sh <eval_list.tsv> <course-set> [--set key=json ...]}"
shift 2

source /n/holylfs06/LABS/olveczky_lab/Users/ewarnberg/python_venvs/new_mujoco/bin/activate
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export VNL_ARTIFACTS="${VNL_ARTIFACTS:-/n/holylfs06/LABS/olveczky_lab/Users/ewarnberg/artifacts}"

LISTS="$(mktemp -d)"
trap 'rm -rf "$LISTS"' EXIT
# Columns: wandb_id, step, ...; skip the '#' header.
grep -v '^#' "$LIST" | awk -F'\t' -v d="$LISTS" 'NF >= 2 { print $1 > (d "/" $2 ".txt") }'

n_steps=$(ls "$LISTS" | wc -l)
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "list=$LIST course=$COURSE steps=$n_steps runs=$(cat "$LISTS"/*.txt | wc -l) store=$VNL_ARTIFACTS"

failed=0
for f in "$LISTS"/*.txt; do
    step="$(basename "$f" .txt)"
    echo "=== step $step: $(wc -l < "$f") run(s)"
    srun python -m vnl_experiments.artifacts ensure --kind activations_dmc \
        --runs "$f" --set step="$step" --set course="$COURSE" "$@" || failed=$((failed + 1))
done
echo "done: $failed of $n_steps step group(s) had failures"
[ "$failed" -eq 0 ]
