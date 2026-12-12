#!/usr/bin/env bash
#SBATCH --job-name=readout_unet
#SBATCH --partition=gpu-single
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=slurmjobs.helix@gmail.com

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# Create logs/ BEFORE submitting: mkdir -p logs
mkdir -p results

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Paths are relative to the directory in which sbatch was submitted (final/).
PYTHON_BIN="${PYTHON_BIN:-python}"
ALLOVIEWER_REPO="${ALLOVIEWER_REPO:-../../alloviewer}"
ALLOVIEWER_REPO="$(cd "$ALLOVIEWER_REPO" && pwd)"
export PYTHONPATH="${ALLOVIEWER_REPO}${PYTHONPATH:+:${PYTHONPATH}}"

FRANKFURT_SCORES="${FRANKFURT_SCORES:-./experiment_readout_images/expert_scoring_long.csv}"
BERLIN_SCORES="${BERLIN_SCORES:-./berlin_validation/Berlin_expert_scoring_long.csv}"
FRANKFURT_IMAGES="${FRANKFURT_IMAGES:-./experiment_readout_images}"
BERLIN_IMAGES="${BERLIN_IMAGES:-./berlin_validation}"
MODEL_DIR="${MODEL_DIR:-./models}"
UNET_MODE="${UNET_MODE:-small}"
MODEL_FILE="${MODEL_FILE:-best_${UNET_MODE}_tiles_S512_seed187.pth}"
OUT_DIR="${OUT_DIR:-./results}"
OUT_CSV="${OUT_CSV:-${OUT_DIR}/readout_scores_with_unet.csv}"
UNET_OUT_CSV="${UNET_OUT_CSV:-${OUT_DIR}/readout_unet_only.csv}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"

for file in "$FRANKFURT_SCORES" "$BERLIN_SCORES"; do
    [[ -f "$file" ]] || { echo "ERROR: missing score sheet: $file" >&2; exit 1; }
done
for folder in "$FRANKFURT_IMAGES" "$BERLIN_IMAGES"; do
    [[ -d "$folder" ]] || { echo "ERROR: missing image directory: $folder" >&2; exit 1; }
done
if [[ "$DRY_RUN" != 1 ]]; then
    [[ -f "$MODEL_DIR/$MODEL_FILE" ]] || { echo "ERROR: missing checkpoint: $MODEL_DIR/$MODEL_FILE" >&2; exit 1; }
    if [[ "$FORCE" != 1 ]] && { [[ -e "$OUT_CSV" ]] || [[ -e "$UNET_OUT_CSV" ]]; }; then
        echo "ERROR: output already exists; set FORCE=1 to overwrite or change OUT_DIR." >&2
        exit 1
    fi
fi

mkdir -p "$(dirname "$OUT_CSV")" "$(dirname "$UNET_OUT_CSV")"

echo "Working directory: $(pwd)"
echo "Python: $($PYTHON_BIN -c 'import sys; print(sys.executable)')"
echo "UNet checkpoint: $MODEL_DIR/$MODEL_FILE"
echo "Inputs: Frankfurt=$FRANKFURT_SCORES; Berlin=$BERLIN_SCORES"
echo "Output: $OUT_CSV (UNet-only: $UNET_OUT_CSV)"

# Monitor GPU use during inference. The process is cleaned up on exit.
GPU_MON_PID=""
if [[ "$DRY_RUN" != 1 ]] && command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total \
        --format=csv -l 10 > "logs/${SLURM_JOB_NAME:-readout_unet}_${SLURM_JOB_ID:-local}_gpu.log" &
    GPU_MON_PID=$!
fi
cleanup() {
    if [[ -n "$GPU_MON_PID" ]]; then
        kill "$GPU_MON_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

ARGS=(
    --frankfurt-scores "$FRANKFURT_SCORES"
    --berlin-scores "$BERLIN_SCORES"
    --frankfurt-images "$FRANKFURT_IMAGES"
    --berlin-images "$BERLIN_IMAGES"
    --model-dir "$MODEL_DIR"
    --unet-mode "$UNET_MODE"
    --model-file "$MODEL_FILE"
    --out "$OUT_CSV"
    --unet-out "$UNET_OUT_CSV"
)
[[ "$DRY_RUN" == 1 ]] && ARGS+=(--dry-run)
[[ -n "${LIMIT_FOLDERS_PER_SITE:-}" ]] && ARGS+=(--limit-folders-per-site "$LIMIT_FOLDERS_PER_SITE")
[[ -n "${PREVIEW_ROOT:-}" ]] && ARGS+=(--preview-root "$PREVIEW_ROOT")

"$PYTHON_BIN" -m alloviewer.dev.validation.readout_scoring "${ARGS[@]}"

echo "DONE: Frankfurt + Berlin readout scoring."
