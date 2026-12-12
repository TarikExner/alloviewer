#!/usr/bin/env bash
#SBATCH --job-name=manual_CP_val
#SBATCH --partition=gpu-single
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --array=0-7%4
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=slurmjobs.helix@gmail.com

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# Run `mkdir -p logs results` BEFORE sbatch. Slurm opens log files first.
mkdir -p results
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TF_ENABLE_ONEDNN_OPTS=0 CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_IB_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

PYTHON_BIN="${PYTHON_BIN:-python}"
ALLOVIEWER_REPO="${ALLOVIEWER_REPO:-../../alloviewer}"
export PYTHONPATH="$(cd "$ALLOVIEWER_REPO" && pwd)${PYTHONPATH:+:$PYTHONPATH}"

# IMPORTANT: --array=0-7 above must agree with TOTAL_SHARDS=8.
TOTAL_SHARDS=8
TASK_ID="${SLURM_ARRAY_TASK_ID:?Submit this as a Slurm array job}"
TILES_DIR="${TILES_DIR:-./expert_scoring_tile_exports/images}"
ANNOTATIONS_DIR="${ANNOTATIONS_DIR:-./manual_segmentations/csv}"
TILE_MANIFEST="${TILE_MANIFEST:-./expert_scoring_tile_exports/manifests/tile_manifest.csv}"
MODEL_DIR="${MODEL_DIR:-./models}"
UNET_MODE="${UNET_MODE:-small}"
MODEL_FILE="${MODEL_FILE:-best_${UNET_MODE}_tiles_S512_seed187.pth}"
CELLPOSE_DIAMETER="${CELLPOSE_DIAMETER:-10.0}"
REGION="${REGION:-bbox}"
BBOX_MARGIN="${BBOX_MARGIN:-12}"
OUT_CSV="./results/manual_segmentation_comparison_v2_shard_${TASK_ID}.csv"

for d in "$TILES_DIR" "$ANNOTATIONS_DIR"; do
    [[ -d "$d" ]] || { echo "Missing directory: $d" >&2; exit 1; }
done
for f in "$TILE_MANIFEST" "$MODEL_DIR/$MODEL_FILE"; do
    [[ -f "$f" ]] || { echo "Missing required file: $f" >&2; exit 1; }
done

ARGS=(
    --tiles "$TILES_DIR"
    --annotations "$ANNOTATIONS_DIR"
    --tile-manifest "$TILE_MANIFEST"
    --output "$OUT_CSV"
    --num-shards "$TOTAL_SHARDS"
    --shard-index "$TASK_ID"
    --model-dir "$MODEL_DIR"
    --model-file "$MODEL_FILE"
    --unet-mode "$UNET_MODE"
    --device cuda
    --region "$REGION"
    --bbox-margin "$BBOX_MARGIN"
    --cellpose-diameter "$CELLPOSE_DIAMETER"
    --save-masks
    --fail-fast
)
[[ -n "${CELLPOSE_MODEL:-}" ]] && ARGS+=(--cellpose-model "$CELLPOSE_MODEL")
[[ -n "${LIMIT:-}" ]] && ARGS+=(--limit "$LIMIT")
if [[ "${RESUME:-0}" == 1 ]]; then
    ARGS+=(--resume)
elif [[ -e "$OUT_CSV" ]]; then
    echo "Refusing to replace existing $OUT_CSV. Use RESUME=1 or move it aside." >&2
    exit 1
fi

echo "Host: $(hostname) | Task: $TASK_ID/$TOTAL_SHARDS | Workdir: $(pwd)"
echo "UNet: $MODEL_FILE | Cellpose diameter: $CELLPOSE_DIAMETER"
echo "Output: $OUT_CSV"
GPU_MON_PID=""
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total \
        --format=csv -l 10 > "logs/${SLURM_JOB_NAME:-manual_CP_val}_${SLURM_ARRAY_JOB_ID:-job}_${TASK_ID}_gpu.log" &
    GPU_MON_PID=$!
fi
cleanup() { [[ -z "$GPU_MON_PID" ]] || kill "$GPU_MON_PID" 2>/dev/null || true; }
trap cleanup EXIT

"$PYTHON_BIN" -m alloviewer.dev.validation.manual_segmentation_comparison "${ARGS[@]}"
echo "DONE $OUT_CSV"
