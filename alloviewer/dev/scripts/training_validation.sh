#!/usr/bin/env bash
#SBATCH --job-name=training_val
#SBATCH --partition=gpu-single
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=slurmjobs.helix@gmail.com

set -euo pipefail

mkdir -p logs

# ---- threading / memory stability ----
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# ---- CUDA/PyTorch knobs ----
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TF_ENABLE_ONEDNN_OPTS=0
export NCCL_P2P_LEVEL=NVL
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

# ---- paths ----
OUT_DIR="./results"
MODEL_DIR="./models"
H5_DIR="./image_datasets"

# ---- parameter grid ----
UNET_MODES=(large medium small)
DATASET_MODES=(crop_well_resize pad_resize tiles)
SEG_METHODS=(inst_seg)

# total = 3 * 3 * 1 = 9
task_id="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is not set}"

n_unet=${#UNET_MODES[@]}
n_dataset=${#DATASET_MODES[@]}
n_seg=${#SEG_METHODS[@]}

total=$(( n_unet * n_dataset * n_seg ))

if (( task_id < 0 || task_id >= total )); then
    echo "ERROR: SLURM_ARRAY_TASK_ID=${task_id} is outside valid range 0-$(( total - 1 ))"
    exit 1
fi

s_idx=$(( task_id % n_seg ))
d_idx=$(( (task_id / n_seg) % n_dataset ))
u_idx=$(( task_id / (n_seg * n_dataset) ))

UNET_MODE=${UNET_MODES[$u_idx]}
DATASET_MODE=${DATASET_MODES[$d_idx]}
SEG_METHOD=${SEG_METHODS[$s_idx]}

echo "Task ${task_id}/${total}"
echo "UNET_MODE=${UNET_MODE}"
echo "DATASET_MODE=${DATASET_MODE}"
echo "SEG_METHOD=${SEG_METHOD}"
echo "OUT_DIR=${OUT_DIR}"
echo "MODEL_DIR=${MODEL_DIR}"
echo "H5_DIR=${H5_DIR}"

nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total \
           --format=csv -l 10 > "./logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_gpu.log" &
GPU_MON_PID=$!

cleanup() {
    if [[ -n "${GPU_MON_PID:-}" ]]; then
        kill "${GPU_MON_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

python - <<PY
import sys

sys.path.append("../../alloviewer")

from alloviewer.dev.validation.training_sim_validator import run_single_training_validation

df = run_single_training_validation(
    out_dir="${OUT_DIR}",
    model_dir="${MODEL_DIR}",
    h5_dir="${H5_DIR}",
    unet_mode="${UNET_MODE}",
    dataset_mode="${DATASET_MODE}",
    seg_method="${SEG_METHOD}",
    force=True,
)

print(f"Done. Wrote {len(df)} rows.")
print(df[[
    "sample_idx",
    "tile_idx",
    "metric_level",
    "dataset_mode",
    "segmentation_method",
    "unet_mode",
    "n_cells_gt_instances",
    "n_cells_pred_instances",
]].head())
PY