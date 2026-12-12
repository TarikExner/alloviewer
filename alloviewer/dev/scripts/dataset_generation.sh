#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs

# Adjust these to your setup
PROJECT_DIR="./"

submit_job() {
    local mode="$1"       # crop_well_resize | pad_resize | tiles | fullres
    local split="$2"      # train | val | test
    local length="$3"
    local n_tiles="$4"    # -1, 1, or 0 (0 = not used)
    local gen_bs="$5"

    local job_name="ds_${mode}_${split}"

    sbatch <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=${job_name}
#SBATCH --partition=cpu-single
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=slurmjobs.helix@gmail.com

set -euo pipefail
mkdir -p logs

# one thread per math lib (keeps RAM stable with many workers)
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Optional: more open files (big HDF5 can benefit)
ulimit -n 4096 || true

# Optional: keep Python output unbuffered so you see live progress in logs
export PYTHONUNBUFFERED=1

TOTAL_CPU=\${SLURM_CPUS_PER_TASK:-32}
# leave a couple for writer/OS
WORKERS=\$(( TOTAL_CPU > 4 ? TOTAL_CPU - 2 : TOTAL_CPU ))


echo "Job: ${job_name}"
echo "CPUs: \$TOTAL_CPU | workers: \$WORKERS"

cd "${PROJECT_DIR}"

python - << 'PY'
import os
import sys
sys.path.append("../../alloviewer")

from alloviewer.dev.segmentation import create_sim_cells_dataset_h5
from alloviewer.dev.segmentation.image_simulation import (
    train_scene,
    test_scene,
    train_camera,
    test_camera,
    img_export_camera,
    img_export_scene,
    diverse_cameras, simulated_raw_style, phone_mix_style
)

mode = "${mode}"
split = "${split}"
length = int(${length})
n_tiles = int(${n_tiles})
gen_batch_size = int(${gen_bs})

os.makedirs("./image_datasets", exist_ok=True)

out_path = f"./image_datasets/{mode}_{split}.h5"
print("Writing:", out_path)

workers_total = int(os.environ.get("SLURM_CPUS_PER_TASK", "32"))
workers = max(1, workers_total - 2)

if mode == "fullres":
    num_workers_gen = min(15, workers)
elif mode == "tiles" and n_tiles == -1:
    num_workers_gen = min(15, workers)
else:
    num_workers_gen = workers

print(
    f"Mode={mode}, split={split}, length={length}, n_tiles={n_tiles}, "
    f"gen_batch_size={gen_batch_size}, workers={workers}, "
    f"num_workers_gen={num_workers_gen}"
)

common_kwargs = dict(
    out_path=out_path,
    mode=mode,
    length=length,
    gen_batch_size=gen_batch_size,
    flush_every=16,
    num_workers_gen=num_workers_gen,
)

# tiles: add n_tiles
if n_tiles != 0:
    common_kwargs["n_tiles"] = n_tiles

if split == "train":
    create_sim_cells_dataset_h5(
        camera_cfg=train_camera(),
        scene_cfg=train_scene(),
        camera_style_cfg=diverse_cameras(),
        **common_kwargs,
    )

elif split == "val":
    # val: crop/pad/tiles use test_camera/test_scene + phone_mix_style
    create_sim_cells_dataset_h5(
        rng_seed=374,  # 187*2
        camera_cfg=test_camera(),
        scene_cfg=test_scene(),
        camera_style_cfg=diverse_cameras(),
        **common_kwargs,
    )

elif split == "test":
    if mode == "tiles":
        # tiles_test: export-like setting
        create_sim_cells_dataset_h5(
            rng_seed=561,       # 187*3
            camera_cfg=img_export_camera(),
            scene_cfg=img_export_scene(),
            camera_style_cfg=diverse_cameras(),
            **common_kwargs,
        )
    elif mode == "fullres":
        create_sim_cells_dataset_h5(
            camera_cfg=test_camera(),
            rng_seed=1024,
            scene_cfg=test_scene(),
            camera_style_cfg=diverse_cameras(),
            **common_kwargs,
        )
    else:
        raise ValueError(f"Unsupported mode for test split: {mode}")

else:
    raise ValueError(f"Unknown split: {split}")
PY
EOF
}

# ------------------------------------------------------------------
# Submit all dataset jobs
# ------------------------------------------------------------------

# crop_well_resize: train + val
submit_job "crop_well_resize" "train" 50000 0 16
submit_job "crop_well_resize" "val"    5000 0 16

# pad_resize: train + val
submit_job "pad_resize" "train" 50000 0 16
submit_job "pad_resize" "val"    5000 0 16

# tiles: train + val + test
submit_job "tiles" "train" 50000 1 16
submit_job "tiles" "val"    5000 1 16
submit_job "tiles" "test"   5000 -1 4

# fullres: only test
submit_job "fullres" "test" 1000 0 2
