#!/usr/bin/env bash
#SBATCH --job-name=merge_manual_CP
#SBATCH --partition=cpu-single
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=slurmjobs.helix@gmail.com

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
ALLOVIEWER_REPO="${ALLOVIEWER_REPO:-../../alloviewer}"
export PYTHONPATH="$(cd "$ALLOVIEWER_REPO" && pwd)${PYTHONPATH:+:$PYTHONPATH}"

for i in {0..7}; do
    [[ -f "./results/manual_segmentation_comparison_v2_shard_${i}.csv" ]] || {
        echo "Missing shard ${i}. Do not combine incomplete results." >&2
        exit 1
    }
done
"$PYTHON_BIN" -m alloviewer.dev.validation.manual_segmentation_comparison \
    --merge-shards 'results/manual_segmentation_comparison_v2_shard_*.csv' \
    --output './results/manual_segmentation_comparison_v2.csv'
