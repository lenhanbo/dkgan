#!/usr/bin/env bash
# Train on a Linux GPU server over SSH. Training keeps running after you log out.
# With Slurm use scripts/slurm.sh, which calls only the setup command below.
#
#   bash scripts/server.sh            # setup + train
#   bash scripts/server.sh setup      # Python env, IAM data, FID weights, tests
#   bash scripts/server.sh train      # start a new run in the background
#   bash scripts/server.sh resume     # continue the newest run (or: resume runs/NAME)
#   bash scripts/server.sh log        # follow the log (Ctrl+C only stops watching)
#   bash scripts/server.sh status     # process, GPU, FID/KID per epoch
#   bash scripts/server.sh stop       # stop the current training
#
# Options, given before the command, e.g.  EPOCHS=24 GPU=1 bash scripts/server.sh train
#   CONFIG=configs/higan_basis.yml   loss weights and critic steps are read from here
#   EPOCHS=20                        total, including resumed epochs (LR reaches 0 at 40)
#   GPU=<index>                      default: the GPU with the most free memory
#   WORKERS=2   NAME=<run name>      DATA_DIR=<folder with train_32.hdf5, test_32.hdf5>
#   PYTHON=python3                   interpreter used to create the environment
#   TORCH_INDEX=<url>                default cu128; https://download.pytorch.org/whl/cu126 for older drivers
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CONFIG=${CONFIG:-configs/higan_basis.yml}
EPOCHS=${EPOCHS:-20}
WORKERS=${WORKERS:-2}
DATA_DIR=${DATA_DIR:-data/iam}
PYTHON=${PYTHON:-python3}
VENV=${VENV:-.venv}
PY="$VENV/bin/python"
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}   # cu128 supports the RTX 50 series
STATE=runs/.server   # line 1: process ID, line 2: run folder

say() { printf '\n== %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# Runs a real operation: an old PyTorch build can see a new GPU without supporting it.
cuda_ok() { "$1" -c 'import torch, torchvision; torch.ones(8, 8).cuda().mm(torch.ones(8, 8).cuda()).cpu()' >/dev/null 2>&1; }

# Succeeds only if the recorded process is still our training.
running() {
    [[ -f $STATE ]] || return 1
    PID=$(sed -n 1p "$STATE"); RUN=$(sed -n 2p "$STATE")
    [[ $PID =~ ^[0-9]+$ ]] && ps -p "$PID" -o args= 2>/dev/null | grep -q 'train\.py'
}

pick_gpu() {
    if [[ -n ${GPU:-} ]]; then
        export CUDA_VISIBLE_DEVICES=$GPU
    elif [[ -z ${CUDA_VISIBLE_DEVICES:-} ]]; then
        CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits |
                               sort -t, -k2 -nr | head -n1 | cut -d, -f1)
        export CUDA_VISIBLE_DEVICES
    fi
    export CUDA_DEVICE_ORDER=PCI_BUS_ID   # same numbering as nvidia-smi
    echo "GPU $CUDA_VISIBLE_DEVICES"
}

setup() {
    command -v nvidia-smi >/dev/null || die "nvidia-smi not found. This machine has no usable NVIDIA GPU."
    nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv

    say "Python environment ($VENV)"
    command -v "$PYTHON" >/dev/null || die "$PYTHON not found. Set PYTHON=/path/to/python3"
    "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || die "Python 3.10 or newer is required"
    if [[ ! -x $PY ]] || ! "$PY" -m pip --version >/dev/null 2>&1; then
        local opts=()
        # Reuse a working PyTorch, as on rented GPU images, to avoid a large download.
        if cuda_ok "$PYTHON"; then opts+=(--system-site-packages); fi
        "$PYTHON" -m venv "${opts[@]}" "$VENV" ||
            die "Cannot create the environment. On Ubuntu: sudo apt install python3-venv"
    fi
    if ! cuda_ok "$PY"; then
        "$PY" -m pip install -q torch torchvision -c scripts/constraints.txt --index-url "$TORCH_INDEX"
    fi
    "$PY" -m pip install -q -r requirements.txt -c scripts/constraints.txt
    cuda_ok "$PY" || die "PyTorch cannot use the GPU. The driver may be too old: delete $VENV, then set TORCH_INDEX (see the top of this file)"
    "$PY" -c 'import torch; print("torch", torch.__version__, "|", torch.cuda.get_device_name(0))'

    say "IAM data ($DATA_DIR): downloads missing files, then checks SHA-256"
    "$PY" scripts/download_spisgan.py --output-dir "$DATA_DIR"

    say "Inception weights for FID/KID"
    "$PY" -c 'from fid_kid.inception import FID_WEIGHTS_URL as u, load_state_dict_from_url as f; f(u, map_location="cpu"); print("ready")'

    say "Tests"
    "$PY" -m unittest discover -s tests
}

launch() {  # run folder, extra train.py arguments
    local run=$1; shift
    if running; then die "Already training in $RUN (PID $PID). Use: bash scripts/server.sh stop"; fi
    [[ -x $PY ]] || die "Run setup first: bash scripts/server.sh setup"
    [[ -f $DATA_DIR/train_32.hdf5 && -f $DATA_DIR/test_32.hdf5 ]] || die "No IAM data in $DATA_DIR. Run setup first."
    pick_gpu
    mkdir -p "$run"
    touch "$run/train.log"
    local seen; seen=$(wc -l <"$run/train.log")
    { echo "commit $(git rev-parse HEAD 2>/dev/null || echo unknown)"; git status --short 2>/dev/null || true; } >"$run/source.txt"
    PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf8 setsid nohup "$PY" train.py --config "$CONFIG" --output "$run" \
        --data-root "$DATA_DIR" --epochs "$EPOCHS" --workers "$WORKERS" "$@" >>"$run/train.log" 2>&1 </dev/null &
    printf '%s\n%s\n' "$!" "$run" >"$STATE"
    echo "Starting..."
    # Ready once the new part of the log announces an epoch.
    for _ in {1..90}; do
        sleep 2
        running || break
        if tail -n "+$((seen + 1))" "$run/train.log" | grep -q 'Epoch .* | CTC-real ON'; then break; fi
    done
    running || { tail -n 30 "$run/train.log"; die "Training stopped right away. See $run/train.log"; }
    say "Training in $run (PID $PID). You can log out now."
    echo "Watch: bash scripts/server.sh log"
}

train() {
    local run=runs/${NAME:-$(basename "$CONFIG" .yml)_$(date +%Y%m%d_%H%M%S)}
    [[ ! -e $run/ckpts/last.pth ]] || die "$run already has checkpoints. Use resume or another NAME."
    launch "$run"
}

resume() {
    local run=${1:-} ckpt
    if [[ -z $run ]]; then
        ckpt=$(ls -t runs/*/ckpts/resume.pth 2>/dev/null | head -n1 || true)
        [[ -n $ckpt ]] || die "No runs/*/ckpts/resume.pth found"
        run=${ckpt%/ckpts/resume.pth}
    fi
    run=${run%/}
    [[ -f $run/ckpts/resume.pth ]] || die "Missing $run/ckpts/resume.pth"
    CONFIG=$run/config.yml   # keep the settings this run started with
    launch "$run" --resume "$run/ckpts/resume.pth"
}

last_run() { [[ -f $STATE ]] || die "Nothing has been started yet"; RUN=$(sed -n 2p "$STATE"); }

case ${1:-all} in
    all)    if running; then die "Already training in $RUN (PID $PID)"; fi; setup; train ;;
    setup)  setup ;;
    train)  train ;;
    resume) resume "${2:-}" ;;
    log)    last_run; tail -n 40 -F "$RUN/train.log" ;;
    status) last_run
            if running; then echo "RUNNING $RUN (PID $PID)"; else echo "NOT RUNNING, last run: $RUN"; fi
            nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv
            if [[ -f $RUN/eval_history.csv ]]; then cat "$RUN/eval_history.csv"; fi
            tail -n 3 "$RUN/train.log" ;;
    stop)   running || die "No training is running"
            kill -TERM -- "-$PID"
            for _ in {1..30}; do running || break; sleep 1; done
            if running; then die "PID $PID is still running after 30 s. Force it with: kill -9 -- -$PID"; fi
            echo "Stopped $RUN. Continue from the last finished epoch with: bash scripts/server.sh resume" ;;
    *)      sed -n '2,19p' "$0"; exit 1 ;;
esac
