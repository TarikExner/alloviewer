#!/usr/bin/env bash
#SBATCH --job-name=sim_CPIJ_val
#SBATCH --partition=gpu-single
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=slurmjobs.helix@gmail.com

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# IMPORTANT: Create ./logs BEFORE submitting: mkdir -p logs
mkdir -p ./results ./logs

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TF_ENABLE_ONEDNN_OPTS=0
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

PYTHON_BIN="${PYTHON_BIN:-python}"
# Same package location as your training_validation.sh, relative to final/.
ALLOVIEWER_REPO="${ALLOVIEWER_REPO:-../../alloviewer}"
ALLOVIEWER_REPO="$(cd "$ALLOVIEWER_REPO" && pwd)"
export PYTHONPATH="${ALLOVIEWER_REPO}${PYTHONPATH:+:${PYTHONPATH}}"

OUT_DIR="${OUT_DIR:-./results}"
MODEL_DIR="${MODEL_DIR:-./models}"
H5_DIR="${H5_DIR:-./image_datasets}"

# Three model sizes on the same full-resolution simulated test data.
UNET_MODES=(large medium small)
SEG_METHOD="${SEG_METHOD:-inst_seg}"
CELLPOSE_DIAMETER="${CELLPOSE_DIAMETER:-10.0}"
METRIC_LEVEL="${METRIC_LEVEL:-both}"
WORKERS="${WORKERS:-0}"  # HDF5: 0 is the safest starting point.
FORCE="${FORCE:-1}"

TASK_ID="${SLURM_ARRAY_TASK_ID:?Submit using sbatch (array=0-2)}"
if (( TASK_ID < 0 || TASK_ID >= ${#UNET_MODES[@]} )); then
    echo "Invalid array task: $TASK_ID" >&2
    exit 1
fi
UNET_MODE="${UNET_MODES[$TASK_ID]}"
MODEL_FILE="${MODEL_FILE:-best_${UNET_MODE}_tiles_S512_seed187.pth}"

for f in \
    "$H5_DIR/fullres_ground_truth.h5" \
    "$H5_DIR/fullres_imageJ.h5" \
    "$MODEL_DIR/$MODEL_FILE"; do
    if [[ ! -f "$f" ]]; then
        echo "Missing input: $f" >&2
        exit 1
    fi
done

echo "Host: $(hostname) | Working directory: $(pwd)"
echo "Python: $($PYTHON_BIN -c 'import sys; print(sys.executable)')"
echo "UNET_MODE=$UNET_MODE | SEG_METHOD=$SEG_METHOD | MODEL_FILE=$MODEL_FILE"
echo "H5_DIR=$H5_DIR | OUT_DIR=$OUT_DIR | METRIC_LEVEL=$METRIC_LEVEL"

GPU_MON_PID=""
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total \
        --format=csv -l 10 > "./logs/${SLURM_JOB_NAME:-sim_CPIJ_val}_${SLURM_ARRAY_JOB_ID:-job}_${TASK_ID}_gpu.log" &
    GPU_MON_PID=$!
fi
cleanup() {
    if [[ -n "$GPU_MON_PID" ]]; then
        kill "$GPU_MON_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

ARGS=(
    --h5-dir "$H5_DIR"
    --model-dir "$MODEL_DIR"
    --out-dir "$OUT_DIR"
    --unet-mode "$UNET_MODE"
    --model-file "$MODEL_FILE"
    --seg-method "$SEG_METHOD"
    --device cuda
    --workers "$WORKERS"
    --cellpose-diameter "$CELLPOSE_DIAMETER"
    --metric-level "$METRIC_LEVEL"
)
[[ "$FORCE" == 1 ]] && ARGS+=(--force)
[[ -n "${LIMIT:-}" ]] && ARGS+=(--limit "$LIMIT")
[[ -n "${CELLPOSE_MODEL:-}" ]] && ARGS+=(--cellpose-model "$CELLPOSE_MODEL")

"$PYTHON_BIN" -m alloviewer.dev.validation.simulated_segmentation_comparison "${ARGS[@]}"

echo "DONE: $OUT_DIR/testing_val_CPIJ_${UNET_MODE}_${SEG_METHOD}.csv"
