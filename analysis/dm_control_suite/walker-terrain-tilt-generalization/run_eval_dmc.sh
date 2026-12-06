#!/bin/bash
# Score runs with `eval_dmc` (returns on random tilted courses), each run at its own
# checkpoint step, on the cluster.
#
#   sbatch analysis/dm_control_suite/walker-terrain-tilt-generalization/run_eval_dmc.sh \
#       <list.tsv> [--set key=json ...]
#
# Submit from the repo root. <list.tsv> has one run per non-'#' line with the wandb id
# and checkpoint step as its first two tab-separated columns: the matched-reward
# folder's eval_list_800.tsv / eval_list_850.tsv, or this folder's eval_list_480M.tsv.
# `artifacts ensure` takes a single `--set step=`, so the list is split by step and
# `ensure` runs once per distinct step. Recordings already in the store are skipped.
#
#   for l in analysis/dm_control_suite/walker-terrain-tilt-generalization/eval_list_480M.tsv \
#            analysis/dm_control_suite/walker-terrain-matched-reward/eval_list_800.tsv \
#            analysis/dm_control_suite/walker-terrain-matched-reward/eval_list_850.tsv; do
#     sbatch analysis/dm_control_suite/walker-terrain-tilt-generalization/run_eval_dmc.sh "$l"
#   done

#SBATCH -J vnlEvalDmc
#SBATCH -p gpu,gpu_h200 -t 0-08:00 --mem=48000 -c 4 -o slurm_logs/%j.out -e slurm_logs/%j.err --gres=gpu

set -euo pipefail

LIST="${1:?usage: sbatch run_eval_dmc.sh <list.tsv> [--set key=json ...]}"
shift 1

source /n/holylfs06/LABS/olveczky_lab/Users/ewarnberg/python_venvs/new_mujoco/bin/activate
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export VNL_ARTIFACTS="${VNL_ARTIFACTS:-/n/holylfs06/LABS/olveczky_lab/Users/ewarnberg/artifacts}"

LISTS="$(mktemp -d)"
trap 'rm -rf "$LISTS"' EXIT
grep -v '^#' "$LIST" | awk -F'\t' -v d="$LISTS" 'NF >= 2 { print $1 > (d "/" $2 ".txt") }'

n_steps=$(ls "$LISTS" | wc -l)
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "list=$LIST steps=$n_steps runs=$(cat "$LISTS"/*.txt | wc -l) store=$VNL_ARTIFACTS"

failed=0
for f in "$LISTS"/*.txt; do
    step="$(basename "$f" .txt)"
    echo "=== step $step: $(wc -l < "$f") run(s)"
    srun python -m vnl_experiments.artifacts ensure --kind eval_dmc \
        --runs "$f" --set step="$step" "$@" || failed=$((failed + 1))
done
echo "done: $failed of $n_steps step group(s) had failures"
[ "$failed" -eq 0 ]
