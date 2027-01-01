#!/usr/bin/env bash
#SBATCH --job-name=dkgan
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-%j.log
#SBATCH --open-mode=append
#SBATCH --requeue
# Submit from the repository root:
#   sbatch scripts/slurm.sh check             # install, IAM data, tests, 100 training steps
#   sbatch scripts/slurm.sh                   # train (EPOCHS=20)
#   NAME=my_run EPOCHS=24 sbatch scripts/slurm.sh
# A run that already has ckpts/resume.pth is continued, also after Slurm requeues the job.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"   # Slurm runs a copy of this file from its own folder
[[ -f train.py ]] || { echo "ERROR: run sbatch from the repository root" >&2; exit 1; }

export CONFIG=${CONFIG:-configs/higan_basis.yml} DATA_DIR=${DATA_DIR:-data/iam} VENV=${VENV:-.venv}
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf8
EPOCHS=${EPOCHS:-20}
WORKERS=${WORKERS:-4}
MODE=${1:-train}
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-not set}, commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

bash scripts/server.sh setup

if [[ $MODE == check ]]; then
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    printf '\n== 100 training steps\n'
    "$VENV/bin/python" train.py --config "$CONFIG" --data-root "$DATA_DIR" --output "$tmp/run" \
        --workers "$WORKERS" --max-steps 100 >"$tmp/log" 2>&1 || { tail -n 30 "$tmp/log"; exit 1; }
    grep 'D-fake' "$tmp/log" | sed -n '20p;$p'   # timestamps give the speed over the steps between
    echo "CHECK PASSED"
    exit
fi
[[ $MODE == train ]] || { echo "ERROR: unknown mode $MODE" >&2; exit 1; }

run=runs/${NAME:-$(basename "$CONFIG" .yml)_${SLURM_JOB_ID:-local}}
mkdir -p "$run"
args=(--config "$CONFIG")
if [[ -f $run/ckpts/resume.pth ]]; then
    args=(--config "$run/config.yml" --resume "$run/ckpts/resume.pth")   # keep the original settings
fi
printf '\n== Training in %s\n' "$run"
"$VENV/bin/python" train.py "${args[@]}" --data-root "$DATA_DIR" --output "$run" --epochs "$EPOCHS" --workers "$WORKERS"
echo "TRAINING FINISHED: $run"
