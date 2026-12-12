#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs

# Adjust to your setup
PROJECT_DIR="./"

submit_train_job() {
    local unet_mode="$1"   # small | medium | large
    local ds_mode="$2"     # crop_well_resize | pad_resize | tiles

    local job_name="unet-${unet_mode}-${ds_mode}"
    echo ${job_name}

    sbatch <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=${job_name}
#SBATCH --partition=gpu-single
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=slurmjobs.helix@gmail.com

set -euo pipefail
mkdir -p logs

# one thread per math lib
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# CUDA / PyTorch knobs
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TF_ENABLE_ONEDNN_OPTS=0
export NCCL_P2P_LEVEL=NVL
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Job: ${job_name}"
echo "unet_mode=${unet_mode}, mode=${ds_mode}"

cd "${PROJECT_DIR}"

python - <<PY
import sys

sys.path.append("../../alloviewer")

from alloviewer.dev.segmentation.training import train

unet_mode = "${unet_mode}"
mode = "${ds_mode}"
h5_path = f"./image_datasets/{mode}_train.h5"

print(f"Starting training: unet_mode={unet_mode}, mode={mode}, h5_path={h5_path}")

train(
    unet_mode=unet_mode,
    workers=12,
    batch_size=16,
    h5_path=h5_path,
    mode=mode,
)
PY
EOF
}

# -------------------------------------------------------
# Submit all jobs
# -------------------------------------------------------

unet_modes=(small medium large)
ds_modes=(tiles crop_well_resize pad_resize)


for u in "${unet_modes[@]}"; do
  for m in "${ds_modes[@]}"; do
    submit_train_job "$u" "$m"
  done
done
