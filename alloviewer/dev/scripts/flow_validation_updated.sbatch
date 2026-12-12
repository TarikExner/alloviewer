#!/usr/bin/env bash
#SBATCH --job-name=flow_validation
#SBATCH --partition=cpu-single
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-70%20
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=slurmjobs.helix@gmail.com

set -euo pipefail

# Prevent numerical libraries from oversubscribing CPUs.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

OUT_DIR="./results"
ULM_DIR="./flow_data"
FFM_DIR="./flow_data_ffm"
PARTS_DIR="${OUT_DIR}/flow_validation_parts/${SLURM_ARRAY_JOB_ID}"
export OUT_DIR ULM_DIR FFM_DIR PARTS_DIR
mkdir -p "${PARTS_DIR}"

python - <<'PY'
import fcntl
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.append("../../alloviewer")
from alloviewer.dev.validation.flow_validation import (
    ULM_EXPERIMENTS,
    FRANKFURT_EXPERIMENTS,
    run_flow_validation,
)

experiments = (
    [("Ulm", exp) for exp in ULM_EXPERIMENTS]
    + [("Frankfurt", exp) for exp in FRANKFURT_EXPERIMENTS]
)
task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
if len(experiments) != 71 or not 0 <= task_id < len(experiments):
    raise ValueError(f"Unexpected experiment count or array task ID: {task_id}")

center, experiment = experiments[task_id]
parts_dir = Path(os.environ["PARTS_DIR"])
task_dir = parts_dir / f"{task_id:02d}_{center}_{experiment}"

print(f"Task {task_id + 1}/{len(experiments)}: {center} / {experiment}")

# Each task runs all 22 algorithm settings for ONE experiment.
metrics_df, summary_df, runs_df = run_flow_validation(
    data_dir=os.environ["ULM_DIR"],
    frankfurt_data_dir=(
        os.environ["FFM_DIR"] if center == "Frankfurt" else None
    ),
    experiments_to_run=([experiment] if center == "Ulm" else []),
    frankfurt_experiments_to_run=(
        [experiment] if center == "Frankfurt" else []
    ),
    output_dir=str(task_dir),
)

if metrics_df.empty or summary_df.empty or runs_df.empty:
    raise RuntimeError(f"Empty validation output for {center}/{experiment}")

filenames = (
    "flow_validation_metrics_long.csv",
    "flow_validation_summary.csv",
    "flow_validation_runs.csv",
    "flow_validation_igg_median_ratios.csv",
)

# Only mark a task complete after all four CSV files have been written.
for filename in filenames:
    if not (task_dir / filename).is_file():
        raise FileNotFoundError(task_dir / filename)

# The IgG ratios must be present and contain the columns used by Figure 5.
igg_file = task_dir / "flow_validation_igg_median_ratios.csv"
igg_df = pd.read_csv(igg_file)
required_igg_columns = {
    "dataset", "experiment", "file_name", "cell_type",
    "igg_median_ratio_ground_truth", "igg_median_ratio_predicted",
}
missing_columns = required_igg_columns - set(igg_df.columns)
if igg_df.empty or missing_columns:
    raise RuntimeError(
        f"Invalid IgG ratio output for {center}/{experiment}: "
        f"rows={len(igg_df)}, missing columns={sorted(missing_columns)}"
    )

(task_dir / ".done").touch()
print(f"Finished {center}/{experiment}: {len(metrics_df)} metric rows, "
      f"{len(igg_df)} IgG-ratio rows")

# Every task checks for completion, but only one can merge at a time.
# The last successful task will see all 71 completion markers.
with (parts_dir / ".merge.lock").open("a+") as lock_file:
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)

    if (parts_dir / ".merged").exists():
        print("Combined results have already been written.")
    else:
        task_dirs = [
            parts_dir / f"{idx:02d}_{c}_{exp}"
            for idx, (c, exp) in enumerate(experiments)
        ]
        incomplete = [p for p in task_dirs if not (p / ".done").exists()]

        if incomplete:
            print(f"Merge pending: {len(incomplete)} of {len(experiments)} tasks remaining")
        else:
            print("All 71 tasks complete. Merging validation CSV files.")
            output_dir = Path(os.environ["OUT_DIR"])
            output_dir.mkdir(parents=True, exist_ok=True)

            # Verify the complete set of input CSVs before publishing anything.
            for filename in filenames:
                missing = [p / filename for p in task_dirs if not (p / filename).is_file()]
                if missing:
                    raise FileNotFoundError(f"Missing merge inputs: {missing[:5]}")

            for filename in filenames:
                combined = pd.concat(
                    (pd.read_csv(p / filename) for p in task_dirs),
                    ignore_index=True,
                )
                temporary = output_dir / f".{filename}.{os.environ['SLURM_ARRAY_JOB_ID']}.tmp"
                destination = output_dir / filename
                combined.to_csv(temporary, index=False)
                os.replace(temporary, destination)
                print(f"Saved {destination}: {len(combined)} rows")

            (parts_dir / ".merged").touch()
            print("Merge complete. All final CSVs are in ./results/")
PY
