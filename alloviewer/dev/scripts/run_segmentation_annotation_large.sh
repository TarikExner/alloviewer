#!/usr/bin/env bash
#SBATCH --job-name=unet_median_review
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

# Export ALL mismatches between UNet score and median of three humans.
# Submit from the directory that contains ./results, ./models, and image roots:
#   mkdir -p logs
#   sbatch run_segmentation_annotation_large.sh
# Or execute directly with: bash run_segmentation_annotation_large.sh
# Optional small test (no zip): DRY_RUN=1 bash run_segmentation_annotation_large.sh
# Optional two per center: LIMIT_PER_CENTER=2 bash run_segmentation_annotation_large.sh
# Re-export existing TIFFs: FORCE=1 bash run_segmentation_annotation_large.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

PYTHON_BIN="${PYTHON_BIN:-python}"
ALLOVIEWER_REPO="${ALLOVIEWER_REPO:-../../alloviewer}"
ALLOVIEWER_REPO="$(cd "$ALLOVIEWER_REPO" && pwd)"
export PYTHONPATH="${ALLOVIEWER_REPO}${PYTHONPATH:+:${PYTHONPATH}}"

SCORES_CSV="${SCORES_CSV:-./results/readout_scores_with_unet.csv}"
FRANKFURT_IMAGES="${FRANKFURT_IMAGES:-./experiment_readout_images}"
BERLIN_IMAGES="${BERLIN_IMAGES:-./berlin_validation}"
MODEL_DIR="${MODEL_DIR:-./models}"
UNET_MODE="${UNET_MODE:-small}"
MODEL_FILE="${MODEL_FILE:-best_${UNET_MODE}_tiles_S512_seed187.pth}"
OUT_DIR="${OUT_DIR:-./unet_median_disagreement_review}"
OUT_ZIP="${OUT_ZIP:-./unet_median_disagreement_review.zip}"
RENDER_MODE="${RENDER_MODE:-review_8bit}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"

[[ -f "$SCORES_CSV" ]] || { echo "ERROR: missing $SCORES_CSV" >&2; exit 1; }
for dir in "$FRANKFURT_IMAGES" "$BERLIN_IMAGES"; do
    if [[ "$DRY_RUN" != 1 ]]; then
        [[ -d "$dir" ]] || { echo "ERROR: missing images at $dir" >&2; exit 1; }
    fi
done
if [[ "$DRY_RUN" != 1 ]]; then
    [[ -f "$MODEL_DIR/$MODEL_FILE" ]] || {
        echo "ERROR: missing model at $MODEL_DIR/$MODEL_FILE" >&2; exit 1;
    }
    command -v zip >/dev/null || { echo 'ERROR: zip is not installed' >&2; exit 1; }
fi

ARGS=(
    --scores "$SCORES_CSV"
    --frankfurt-images "$FRANKFURT_IMAGES"
    --berlin-images "$BERLIN_IMAGES"
    --model-dir "$MODEL_DIR"
    --model-file "$MODEL_FILE"
    --unet-mode "$UNET_MODE"
    --output-dir "$OUT_DIR"
    --render-mode "$RENDER_MODE"
)
[[ "$DRY_RUN" == 1 ]] && ARGS+=(--dry-run)
[[ "$FORCE" == 1 ]] && ARGS+=(--overwrite)
[[ -n "${LIMIT_PER_CENTER:-}" ]] && ARGS+=(--limit-per-center "$LIMIT_PER_CENTER")
[[ "${INCLUDE_DUPLICATE_RUN:-0}" == 1 ]] && ARGS+=(--include-duplicate-run)
[[ -n "${TORCH_DEVICE:-}" ]] && ARGS+=(--device "$TORCH_DEVICE")

echo "Reading: $SCORES_CSV"
echo "Export directory: $OUT_DIR"
echo "Checkpoint: $MODEL_DIR/$MODEL_FILE"
"$PYTHON_BIN" -m alloviewer.dev.validation.segmentation_annotation_large "${ARGS[@]}"

if [[ "$DRY_RUN" == 1 ]]; then
    echo 'Dry run: no images or ZIP written.'
    exit 0
fi

# Make an archive containing the folder itself (including all CSV files).
# Create the ZIP atomically so an interrupted job cannot look complete.
mkdir -p "$(dirname "$OUT_ZIP")"
OUT_ZIP="$(cd "$(dirname "$OUT_ZIP")" && pwd)/$(basename "$OUT_ZIP")"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
ZIP_TMP="${OUT_ZIP}.partial"
if [[ -e "$OUT_ZIP" && "$FORCE" != 1 ]]; then
    echo "ERROR: archive already exists: $OUT_ZIP. Set FORCE=1 to replace." >&2
    exit 1
fi
trap 'rm -f "$ZIP_TMP"' EXIT
rm -f "$ZIP_TMP"
(
    cd "$(dirname "$OUT_DIR")"
    zip -q -r -1 "$ZIP_TMP" "$(basename "$OUT_DIR")"
)
mv -f "$ZIP_TMP" "$OUT_ZIP"
trap - EXIT
printf 'DONE: %s\n' "$OUT_ZIP"
