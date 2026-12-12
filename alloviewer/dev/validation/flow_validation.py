"""Compare manual and automated flow gates, runtimes and IgG ratios by site."""
from __future__ import annotations

import gc
import json
import os
import time
import tracemalloc
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, jaccard_score

from ...flow_cytometry.fcs_file import FCSFile
from ...flow_cytometry.gating.clusterers import default_clusterer_factory
from ...flow_cytometry.gating.clustering import fit_clustering, predict_file_in_mask
from ...flow_cytometry.gating.config import (
    FlowSOMConfig,
    GatingConfig,
    HDBSCANConfig,
    PARCConfig,
)
from ...flow_cytometry.gating.labeling import label_clusters
from ...flow_cytometry.gating.lymphocytes import gate_lymphocytes
from ...flow_cytometry.gating.marker_calibration import calibrate_markers
from ...flow_cytometry.gating.qc import QCGater
from ...flow_cytometry.panel import Panel
from ...flow_cytometry.sample import Dataset, Sample

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


EDGE_GATE_CSV = "root/edge_exclusion"
SINGLET_GATE_CSV = "root/edge_exclusion/singlets"
LYMPHOCYTES_GATE_CSV = "root/edge_exclusion/singlets/lymphocytes"
CD3_GATE_CSV = "root/edge_exclusion/singlets/lymphocytes/CD3+"
CD19_GATE_CSV = "root/edge_exclusion/singlets/lymphocytes/CD19+"
CD3_IGG_GATE_CSV = "root/edge_exclusion/singlets/lymphocytes/CD3+/IgG+"
CD19_IGG_GATE_CSV = "root/edge_exclusion/singlets/lymphocytes/CD19+/IgG+"

EXPERIMENTS = Literal[
    "exp1", "exp2", "exp3", "exp4",
    "val_exp_1", "val_exp_2", "val_exp_3", "val_exp_4", "val_exp_5",
    "val_exp_6", "val_exp_7", "val_exp_8", "val_exp_9", "val_exp_10",
    "val_exp_11", "val_exp_12", "val_exp_13", "val_exp_14", "val_exp_15",
    "val_exp_16", "val_exp_17",
]

# The original Ulm cohort is retained unchanged.
ULM_EXPERIMENTS: list[str] = [
    "exp1", "exp2", "exp3", "exp4",
    *[f"val_exp_{i}" for i in range(1, 18)],
]

# Frankfurt has exp_1 through exp_52, except exp_17 and exp_18.
FRANKFURT_EXPERIMENTS: list[str] = [
    f"exp_{i}" for i in range(1, 53) if i not in {17, 18}
]

PANEL_ULM = Panel(
    fsc_a="FSC-A",
    fsc_h="FSC-H",
    ssc_a="SSC-A",
    igg="FITC-A",
    markers={"CD3 PerCP-A": "PerCP-A", "CD19 APC-Cy7-A": "APC-Cy7-A"},
)

PANEL_FFM = Panel(
    fsc_a="FSC-A",
    ssc_a="SSC-A",
    igg="FITC-A",
    markers={"CD3 PerCP-A": "PerCP-A", "CD19 APC-Cy7-A": "APC-Cy7-A"},
)


def _gt_gate_column(ground_truth_df: pd.DataFrame, canonical: str, dataset: str) -> str:
    """Resolve a manual gate path for the selected center.

    Parameters
    ----------
    ground_truth_df : pandas.DataFrame
        Event table containing manual gate membership columns.
    canonical : str
        Full gate path in the standard hierarchy.
    dataset : str
        Center identifier used for panel and gate conventions.

    Returns
    -------
    str
        Matching column name. Frankfurt can omit the singlet level or use a unique
        lymphocyte suffix.

    Raises
    ------
    KeyError
        No unique gate column can be resolved.
    """
    if dataset == "Frankfurt":
        # The Frankfurt manual hierarchy does not include /singlets/.
        no_singlets = canonical.replace("/singlets", "")
        if no_singlets in ground_truth_df.columns:
            return no_singlets

    # Keep the original Ulm paths and allow a Frankfurt file with the old naming.
    if canonical in ground_truth_df.columns:
        return canonical

    if dataset == "Frankfurt" and "/lymphocytes" in canonical:
        # Accept another root/parent path only when the leaf gate is unambiguous.
        suffix = canonical[canonical.index("/lymphocytes"):]
        matches = [c for c in ground_truth_df.columns if c.endswith(suffix)]
        if len(matches) == 1:
            return matches[0]

    candidates = [c for c in ground_truth_df.columns if c.startswith("root/")]
    raise KeyError(
        f"No unique manual gate found for {dataset}: {canonical!r}. "
        f"Available gate columns: {candidates}"
    )


@contextmanager
def _stage_timer() -> Generator[dict[str, float], None, None]:
    """Yield a metric mapping and record elapsed seconds when the context exits.

    Yields
    ------
    dict
        Mutable mapping populated with runtime_s when the context exits.
    """
    payload: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        yield payload
    finally:
        payload["runtime_s"] = time.perf_counter() - t0


class MemoryMonitor:
    """Windows-safe memory monitor.

    Notes
    -----
    Preferred source:
    - psutil RSS for current process, if available

    Fallback:
    - tracemalloc peak Python allocation, which is not total process memory
    """

    def __init__(self) -> None:
        """Start RSS or Python-allocation monitoring according to available dependencies."""
        self._use_psutil = psutil is not None
        self._process = psutil.Process(os.getpid()) if self._use_psutil else None
        self._rss_start_mb = self._get_rss_mb() if self._use_psutil else np.nan
        self._peak_python_mb = np.nan
        self._is_tracing_here = False

        if not self._use_psutil:
            if not tracemalloc.is_tracing():
                tracemalloc.start()
                self._is_tracing_here = True

    def _get_rss_mb(self) -> float:
        """Read resident memory from psutil and express it in MiB.

        Returns
        -------
        float
            Resident memory from psutil and express it in MiB.
        """
        assert self._process is not None
        return float(self._process.memory_info().rss) / (1024.0 * 1024.0)

    def stop(self) -> dict[str, Any]:
        """Collect memory measurements and stop tracing if this monitor started it.

        Returns
        -------
        dict[str, Any]
            Memory measurements and stop tracing if this monitor started it.
        """
        out: dict[str, Any] = {}

        if self._use_psutil:
            rss_end_mb = self._get_rss_mb()
            out["memory_metric"] = "rss_mb"
            out["memory_current_mb"] = rss_end_mb
            out["memory_delta_mb"] = rss_end_mb - float(self._rss_start_mb)
            out["memory_peak_mb"] = np.nan
        else:
            current, peak = tracemalloc.get_traced_memory()
            self._peak_python_mb = float(peak) / (1024.0 * 1024.0)
            out["memory_metric"] = "tracemalloc_python_mb"
            out["memory_current_mb"] = float(current) / (1024.0 * 1024.0)
            out["memory_delta_mb"] = np.nan
            out["memory_peak_mb"] = self._peak_python_mb
            if self._is_tracing_here:
                tracemalloc.stop()

        return out


def _read_csv(data_dir: str, experiment: str) -> pd.DataFrame:
    """Read the experiment's expression data from CSV.

    Parameters
    ----------
    data_dir : str
        Root containing the expression CSVs and experiment directories.
    experiment : str
        Experiment identifier used in directory and file names.

    Returns
    -------
    pandas.DataFrame
        Event table with the source columns.
    """
    return pd.read_csv(os.path.join(data_dir, f"{experiment}_expr_data.csv"))


def _read_fcs(data_dir: str, experiment: str, fcs_file: str) -> FCSFile:
    """Open one FCS file in its experiment folder.

    Parameters
    ----------
    data_dir : str
        Root containing the expression CSVs and experiment directories.
    experiment : str
        Experiment identifier used in directory and file names.
    fcs_file : str
        Name of the sample file within the experiment.

    Returns
    -------
    FCSFile
        File object for the selected sample.
    """
    return FCSFile(os.path.join(data_dir, experiment, fcs_file))


def _create_fcs_file_list(data_dir: str, experiment: str) -> list[str]:
    """List names ending in .fcs in an experiment folder.

    Parameters
    ----------
    data_dir : str
        Root containing the expression CSVs and experiment directories.
    experiment : str
        Experiment identifier used in directory and file names.

    Returns
    -------
    list[str]
        Sorted filenames without their parent directory.
    """
    file_list = os.listdir(os.path.join(data_dir, experiment))
    return sorted([file for file in file_list if file.endswith(".fcs")])


def _create_fcs_file_list_full_path(data_dir: str, experiment: str) -> list[str]:
    """Join each sorted FCS filename to its experiment path.

    Parameters
    ----------
    data_dir : str
        Root containing the expression CSVs and experiment directories.
    experiment : str
        Experiment identifier used in directory and file names.

    Returns
    -------
    list[str]
        Paths including the supplied data directory and experiment.
    """
    fcs_files = _create_fcs_file_list(data_dir, experiment)
    return [os.path.join(data_dir, experiment, file) for file in fcs_files]


def _create_dataset(data_dir: str, experiment: str) -> Dataset:
    """Assemble a dataset from the experiment's FCS samples.

    Parameters
    ----------
    data_dir : str
        Root containing the expression CSVs and experiment directories.
    experiment : str
        Experiment identifier used in directory and file names.

    Returns
    -------
    Dataset
        Dataset containing the collected sample objects.
    """
    role_map = pd.read_csv(os.path.join(data_dir, "role_map.csv"))

    fcs_files = _create_fcs_file_list(data_dir, experiment)
    raw_paths = _create_fcs_file_list_full_path(data_dir, experiment)

    samples: list[Sample] = []
    for file in fcs_files:
        role = role_map.loc[role_map["file_name"] == file, "role"].iloc[0]
        path = [path for path in raw_paths if path.endswith(file)]
        assert len(path) == 1
        samples.append(Sample(name=file, role=role, file_paths=path))

    return Dataset(samples=samples)


def _calculate_overlap(
    ground_truth_df: pd.DataFrame,
    gate: str,
    comp_vector: np.ndarray,
    overlap_fn: Literal["f1", "jaccard"],
) -> float:
    """Compute support-weighted F1 or Jaccard agreement with a reference gate.

    Parameters
    ----------
    ground_truth_df : pandas.DataFrame
        Reference event table containing boolean gate columns.
    gate : str
        Population gate label; an empty string delegates selection to the result-view
        builder.
    comp_vector : numpy.ndarray
        Predicted boolean event-selection mask aligned to the reference rows.
    overlap_fn : Literal['f1', 'jaccard']
        Agreement metric, either f1 or jaccard; the implementation uses support weighting.

    Returns
    -------
    float
        Support-weighted F1 or Jaccard agreement with a reference gate.

    Raises
    ------
    ValueError
        Unknown overlap_fn: {overlap_fn}
    """
    gt_vector = ground_truth_df[gate].astype(bool).to_numpy()
    comp_vector = np.asarray(comp_vector, dtype=bool)

    if overlap_fn == "f1":
        return float(f1_score(gt_vector, comp_vector, average="weighted"))
    if overlap_fn == "jaccard":
        return float(jaccard_score(gt_vector, comp_vector, average="weighted"))

    raise ValueError(f"Unknown overlap_fn: {overlap_fn}")


def _confusion_counts(
    ground_truth_df: pd.DataFrame,
    gate: str,
    comp_vector: np.ndarray,
) -> dict[str, int]:
    """Count true and false positives and negatives for a predicted event mask.

    Parameters
    ----------
    ground_truth_df : pandas.DataFrame
        Reference event table containing boolean gate columns.
    gate : str
        Population gate label; an empty string delegates selection to the result-view
        builder.
    comp_vector : numpy.ndarray
        Predicted boolean event-selection mask aligned to the reference rows.

    Returns
    -------
    dict[str, int]
        Result mapping with keys ``tp``, ``tn``, ``fp``, ``fn``.
    """
    gt_vector = ground_truth_df[gate].astype(bool).to_numpy()
    comp_vector = np.asarray(comp_vector, dtype=bool)

    tn, fp, fn, tp = confusion_matrix(gt_vector, comp_vector, labels=[False, True]).ravel()
    return {"tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)}


def _build_metric_row(
    *,
    experiment: str,
    algorithm: str,
    algorithm_params: dict[str, Any],
    file_name: str,
    gate_name: str,
    gate_column: str,
    gt_df: pd.DataFrame,
    comp_vector: np.ndarray,
) -> dict[str, Any]:
    """Collect gate overlap, confusion counts, and algorithm settings for one file.

    Parameters
    ----------
    experiment : str
        Experiment identifier selecting the corresponding FCS files and reference table.
    algorithm : str
        Name selecting the clustering backend.
    algorithm_params : dict[str, Any]
        Parameter mapping for the selected clustering algorithm.
    file_name : str
        File path or unique basename identifying the selected FCS file.
    gate_name : str
        Human-readable name of the gate being scored.
    gate_column : str
        Reference-table column containing the gate membership mask.
    gt_df : pandas.DataFrame
        Reference event table for the selected file.
    comp_vector : numpy.ndarray
        Predicted boolean event-selection mask aligned to the reference rows.

    Returns
    -------
    dict[str, Any]
        Gate overlap, confusion counts, and algorithm settings for one file.
    """
    comp_vector = np.asarray(comp_vector, dtype=bool)
    counts = _confusion_counts(gt_df, gate_column, comp_vector)
    return {
        "experiment": experiment,
        "algorithm": algorithm,
        "algorithm_params_json": json.dumps(algorithm_params, sort_keys=True),
        "file_name": file_name,
        "gate": gate_name,
        "f1": _calculate_overlap(gt_df, gate_column, comp_vector, "f1"),
        "jaccard": _calculate_overlap(gt_df, gate_column, comp_vector, "jaccard"),
        **counts,
        "n_events": int(gt_df.shape[0]),
        "n_pred_positive": int(comp_vector.sum()),
        "n_gt_positive": int(gt_df[gate_column].astype(bool).sum()),
    }


def _iter_sweep_configs(base_config: GatingConfig | None = None):
    """Yield FlowSOM, PARC, and HDBSCAN parameter-sweep configurations.

    Parameters
    ----------
    base_config : Optional[GatingConfig]
        Base gating configuration copied for each sweep setting. Default is ``None``.

    Yields
    ------
    dict
        Algorithm name, its parameter mapping, and the corresponding GatingConfig.
    """
    base = base_config or GatingConfig()

    flowsom_clusters = [1, 2, 4, 8, 15, 30]
    parc_resolutions = [0.1, 0.2, 0.4, 0.7, 1.0, 2.0, 4.0, 8.0]
    hdbscan_methods = ["leaf", "eom"]
    hdbscan_min_samples = [10, 50, 100, 200]

    for n_clusters in flowsom_clusters:
        cfg = replace(base, clusterer=FlowSOMConfig(n_clusters=n_clusters, seed=base.random_state))
        yield {
            "algorithm": "flowsom",
            "algorithm_params": {
                "n_clusters": n_clusters,
                "label_kind": cfg.clusterer.label_kind,
            },
            "config": cfg,
        }

    for resolution in parc_resolutions:
        cfg = replace(base, clusterer=PARCConfig(resolution_parameter=resolution))
        yield {
            "algorithm": "parc",
            "algorithm_params": {"resolution_parameter": resolution},
            "config": cfg,
        }

    for cluster_selection_method in hdbscan_methods:
        for min_samples in hdbscan_min_samples:
            cfg = replace(
                base,
                clusterer=HDBSCANConfig(
                    cluster_selection_method=cluster_selection_method,
                    min_samples=min_samples,
                ),
            )
            yield {
                "algorithm": "hdbscan",
                "algorithm_params": {
                    "cluster_selection_method": cluster_selection_method,
                    "min_samples": min_samples,
                },
                "config": cfg,
            }


def _compute_qc_and_lymphocyte_metrics(
    *,
    data_dir: str,
    experiment: str,
    config: GatingConfig,
    algorithm: str,
    algorithm_params: dict[str, Any],
    dataset: str = "Ulm",
    panel: Panel | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, float],
    dict[str, Any],
    dict[str, Any],
]:
    """Apply quality and lymphocyte gates and compare them with manual masks.

    Parameters
    ----------
    data_dir : str
        Root containing the expression CSVs and experiment directories.
    experiment : str
        Experiment identifier used in directory and file names.
    config : GatingConfig
        Gating settings for this experiment.
    algorithm : str
        Clustering algorithm identifier.
    algorithm_params : dict[str, Any]
        Parameters for this clustering run.
    dataset : str, optional
        Center identifier used for panel and gate conventions. Default is ``'Ulm'``.
    panel : Optional[Panel], optional
        Panel defining the relevant marker channels. Default is ``None``.

    Returns
    -------
    tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float], dict[str, Any], dict[str, Any]]
        File records, metric rows, stage times, marker cofactors and marker
        thresholds, in order.
    """
    panel = panel if panel is not None else PANEL_ULM
    skip_singlets = dataset == "Frankfurt"
    ground_truth_df = _read_csv(data_dir, experiment)
    ds = _create_dataset(data_dir, experiment)
    qc_gater = QCGater(panel=panel, config=config.qc)

    gt_edge = _gt_gate_column(ground_truth_df, EDGE_GATE_CSV, dataset)
    gt_lymph = _gt_gate_column(ground_truth_df, LYMPHOCYTES_GATE_CSV, dataset)
    gt_sing = (
        _gt_gate_column(ground_truth_df, SINGLET_GATE_CSV, dataset)
        if not skip_singlets else None
    )

    file_records: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    stage_times: dict[str, float] = {}

    with _stage_timer() as payload:
        for sample in ds.samples:
            for fcs in sample.files:
                qc = qc_gater.compute_qc(fcs)
                if not skip_singlets and qc.mask_sing is None:
                    raise ValueError(f"Singlet gate missing in Ulm file {sample.name}")

                # Frankfurt has no singlet gate; QCGater skips it when
                # panel.fsc_h is absent and supplies the remaining QC mask.
                mask_qc = qc.mask_qc if qc.mask_qc is not None else qc.mask_edge
                file_records.append(
                    {
                        "sample": sample,
                        "fcs": fcs,
                        "events": qc.events,
                        "mask_qc": np.asarray(mask_qc, dtype=bool),
                        "mask_edge": np.asarray(qc.mask_edge, dtype=bool),
                        "mask_sing": (
                            None if skip_singlets
                            else np.asarray(qc.mask_sing, dtype=bool)
                        ),
                        "notes": qc.notes,
                    }
                )
    stage_times["qc_runtime_s"] = payload["runtime_s"]

    marker_names = list(panel.markers.keys())
    with _stage_timer() as payload:
        cal = calibrate_markers(
            transform_cfg=config.transform,
            cofactor_cfg=config.marker_cofactor,
            threshold_cfg=config.marker_threshold,
            random_state=config.random_state,
            panel=panel,
            file_records=file_records,
            marker_names=marker_names,
        )
    stage_times["marker_calibration_runtime_s"] = payload["runtime_s"]

    marker_cofactors = cal.marker_cofactors
    marker_thresholds = cal.marker_thresholds

    with _stage_timer() as payload:
        for rec in file_records:
            file_name = rec["sample"].name
            gt_df = ground_truth_df.loc[ground_truth_df["file_name"] == file_name, :].copy()
            assert gt_df.shape[0] != 0, f"No ground truth rows found for {file_name}"

            n_fcs = rec["events"].shape[0]
            n_csv = gt_df.shape[0]
            assert n_fcs == n_csv, f"Event count mismatch for {file_name}: {n_fcs} != {n_csv}"

            metric_rows.append(
                _build_metric_row(
                    experiment=experiment,
                    algorithm=algorithm,
                    algorithm_params=algorithm_params,
                    file_name=file_name,
                    gate_name="edge_exclusion",
                    gate_column=gt_edge,
                    gt_df=gt_df,
                    comp_vector=rec["mask_edge"],
                )
            )
            if not skip_singlets:
                metric_rows.append(
                    _build_metric_row(
                        experiment=experiment,
                        algorithm=algorithm,
                        algorithm_params=algorithm_params,
                        file_name=file_name,
                        gate_name="singlets",
                        gate_column=gt_sing,
                        gt_df=gt_df,
                        comp_vector=rec["mask_sing"],
                    )
                )

            lymph_res = gate_lymphocytes(
                lymph_cfg=config.lymphocyte,
                transform_cfg=config.transform,
                random_state=config.random_state,
                panel=panel,
                fcs=rec["fcs"],
                events=rec["events"],
                mask_qc=rec["mask_qc"],
                marker_thresholds=marker_thresholds,
                marker_cofactors=marker_cofactors,
            )
            rec["mask_lymph"] = np.asarray(lymph_res.mask_lymph, dtype=bool)

            metric_rows.append(
                _build_metric_row(
                    experiment=experiment,
                    algorithm=algorithm,
                    algorithm_params=algorithm_params,
                    file_name=file_name,
                    gate_name="lymphocytes",
                    gate_column=gt_lymph,
                    gt_df=gt_df,
                    comp_vector=rec["mask_lymph"],
                )
            )
    stage_times["qc_plus_lymph_runtime_s"] = payload["runtime_s"]

    return file_records, metric_rows, stage_times, marker_cofactors, marker_thresholds




def _median_finite(values: np.ndarray) -> float:
    """Exclude nonfinite IgG measurements before taking the median.

    Parameters
    ----------
    values : numpy.ndarray
        Raw intensity measurements in the selected gate.

    Returns
    -------
    float
        Median of the finite values, or NaN for an empty selection.
    """
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else np.nan


def _safe_median_ratio(sample_median: float, nc_median: float) -> tuple[float, str]:
    """Divide a sample median by its negative control without a pseudocount.

    Parameters
    ----------
    sample_median : float
        Median intensity for the sample gate.
    nc_median : float
        Median intensity for the corresponding negative control.

    Returns
    -------
    tuple[float, str]
        Ratio and status. Missing medians or a nonpositive denominator produce NaN and
        a reason.
    """
    if not np.isfinite(sample_median):
        return np.nan, "empty_sample_gate"
    if not np.isfinite(nc_median):
        return np.nan, "empty_negative_control_gate"
    if nc_median <= 0.0:
        return np.nan, "nonpositive_negative_control_median"
    return float(sample_median / nc_median), "ok"


def _igg_median_ratio_rows(
    *,
    file_records: list[dict[str, Any]],
    ground_truth_df: pd.DataFrame,
    experiment: str,
    dataset: str,
    algorithm: str,
    algorithm_params: dict[str, Any],
    panel: Panel,
    event_source: str,
) -> list[dict[str, Any]]:
    """Compare untransformed IgG intensities for each lineage and sample.

    Parameters
    ----------
    file_records : list[dict[str, Any]]
        Sample records with event data and intermediate masks.
    ground_truth_df : pandas.DataFrame
        Event table containing manual gate membership columns.
    experiment : str
        Experiment identifier used in directory and file names.
    dataset : str
        Center identifier used for panel and gate conventions.
    algorithm : str
        Clustering algorithm identifier.
    algorithm_params : dict[str, Any]
        Parameters for this clustering run.
    panel : Panel
        Panel defining the relevant marker channels.
    event_source : str
        Event source label associated with the intensity measurements.

    Returns
    -------
    list[dict[str, Any]]
        Per-file ratios and status fields for manual and predicted gates.

    Notes
    -----
    Ground-truth masks come from the manual CD3+/CD19+ gates. Predicted masks
    come from the automated cluster classification, including the negative
    control itself. NC denominators are pooled over all NC files/events for
    each method and cell type, never mixed across experiments or centers.
    """
    gate_cols = {
        "T_cells": _gt_gate_column(ground_truth_df, CD3_GATE_CSV, dataset),
        "B_cells": _gt_gate_column(ground_truth_df, CD19_GATE_CSV, dataset),
    }
    pred_keys = {"T_cells": "mask_t_cells", "B_cells": "mask_b_cells"}
    staged: list[dict[str, Any]] = []
    nc_values: dict[tuple[str, str], list[np.ndarray]] = {
        (cell_type, source): []
        for cell_type in gate_cols for source in ("ground_truth", "predicted")
    }
    has_nc = False

    for rec in file_records:
        sample = rec["sample"]
        role = str(sample.role).strip()
        is_nc = role.upper() in {"NC", "NEGATIVE", "NEGATIVE_CONTROL", "NEGATIVE CONTROL"}
        has_nc |= is_nc
        file_name = sample.name
        gt_df = ground_truth_df.loc[ground_truth_df["file_name"] == file_name]
        if gt_df.empty:
            raise ValueError(f"Missing manual event gates: {dataset}/{experiment}/{file_name}")

        events = np.asarray(rec["events"])
        channel_index = int(rec["fcs"].get_channel_index(panel.igg))
        igg = np.asarray(events[:, channel_index], dtype=float)
        if gt_df.shape[0] != len(igg):
            raise ValueError(
                f"Event alignment mismatch: {dataset}/{experiment}/{file_name}: "
                f"manual={len(gt_df)}, FCS={len(igg)}"
            )
        finite_igg = np.isfinite(igg)
        for cell_type, gt_col in gate_cols.items():
            gt_mask = gt_df[gt_col].astype(bool).to_numpy()
            pred_mask = np.asarray(rec[pred_keys[cell_type]], dtype=bool)
            if pred_mask.shape != gt_mask.shape:
                raise ValueError(f"Predicted mask length mismatch: {file_name}/{cell_type}")
            entry = {
                "dataset": dataset, "center": dataset,
                "experiment": experiment, "sample": file_name,
                "file_name": file_name, "role": role, "cell_type": cell_type,
                "algorithm": algorithm,
                "algorithm_params_json": json.dumps(algorithm_params, sort_keys=True),
                "igg_channel": panel.igg, "igg_scale": "untransformed",
                "igg_event_source": event_source,
            }
            for source, mask in (("ground_truth", gt_mask), ("predicted", pred_mask)):
                vals = igg[mask & finite_igg]
                entry[f"n_events_{source}"] = int(mask.sum())
                entry[f"n_finite_igg_{source}"] = int(len(vals))
                entry[f"igg_median_{source}"] = _median_finite(vals)
                if is_nc and len(vals):
                    nc_values[(cell_type, source)].append(vals)
            staged.append(entry)

    if not has_nc:
        raise ValueError(
            f"No negative control (role=NC) for {dataset}/{experiment}; "
            "cannot compute IgG median ratios"
        )

    nc_medians: dict[tuple[str, str], float] = {}
    nc_counts: dict[tuple[str, str], int] = {}
    for key, arrays in nc_values.items():
        nc_counts[key] = sum(len(v) for v in arrays)
        nc_medians[key] = _median_finite(np.concatenate(arrays)) if arrays else np.nan

    for entry in staged:
        cell_type = entry["cell_type"]
        for source in ("ground_truth", "predicted"):
            key = (cell_type, source)
            ref = nc_medians[key]
            ratio, status = _safe_median_ratio(entry[f"igg_median_{source}"], ref)
            entry[f"nc_igg_median_{source}"] = ref
            entry[f"nc_n_finite_igg_{source}"] = nc_counts[key]
            entry[f"igg_median_ratio_{source}"] = ratio
            entry[f"ratio_status_{source}"] = status
    return staged


def _compute_cluster_metrics(
    *,
    file_records: list[dict[str, Any]],
    ground_truth_df: pd.DataFrame,
    experiment: str,
    config: GatingConfig,
    algorithm: str,
    algorithm_params: dict[str, Any],
    marker_cofactors: dict[str, Any],
    marker_thresholds: dict[str, Any],
    dataset: str = "Ulm",
    panel: Panel | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, Any], list[dict[str, Any]]]:
    """Compare clustered cell populations with manual gates and calculate IgG ratios.

    Parameters
    ----------
    file_records : list[dict[str, Any]]
        Sample records with event data and intermediate masks.
    ground_truth_df : pandas.DataFrame
        Event table containing manual gate membership columns.
    experiment : str
        Experiment identifier used in directory and file names.
    config : GatingConfig
        Gating settings for this experiment.
    algorithm : str
        Clustering algorithm identifier.
    algorithm_params : dict[str, Any]
        Parameters for this clustering run.
    marker_cofactors : dict[str, Any]
        Marker-specific transformation cofactors.
    marker_thresholds : dict[str, Any]
        Marker thresholds used for population assignment.
    dataset : str, optional
        Center identifier used for panel and gate conventions. Default is ``'Ulm'``.
    panel : Optional[Panel], optional
        Panel defining the relevant marker channels. Default is ``None``.

    Returns
    -------
    tuple[list[dict[str, Any]], dict[str, float], dict[str, Any], list[dict[str, Any]]]
        Metric rows, elapsed times, stage details and IgG records.
    """
    panel = panel if panel is not None else PANEL_ULM
    gt_t_cells = _gt_gate_column(ground_truth_df, CD3_GATE_CSV, dataset)
    gt_b_cells = _gt_gate_column(ground_truth_df, CD19_GATE_CSV, dataset)

    metric_rows: list[dict[str, Any]] = []
    stage_times: dict[str, float] = {}
    stage_info: dict[str, Any] = {}

    marker_names = list(panel.markers.keys())
    rng = np.random.default_rng(int(config.random_state))
    clusterer = default_clusterer_factory(config.clusterer)

    with _stage_timer() as payload:
        (
            feature_scaler,
            clusterer,
            outlier_thr,
            X_train_scatter,
            T_train,
            y_train,
        ) = fit_clustering(
            transform_cfg=config.transform,
            feature_scaling_cfg=config.feature_scaling,
            cluster_sampling_cfg=config.cluster_sampling,
            prediction_cfg=config.prediction,
            panel=panel,
            file_records=file_records,
            marker_cofactors=marker_cofactors,
            clusterer=clusterer,
            rng=rng,
        )
    stage_times["fit_clustering_runtime_s"] = payload["runtime_s"]

    n_train = int(y_train.size)
    n_noise = int(np.sum(y_train == -1))
    frac_noise = float(n_noise / n_train) if n_train > 0 else np.nan
    stage_info.update({"n_train": n_train, "n_noise": n_noise, "frac_noise": frac_noise})

    with _stage_timer() as payload:
        cluster_to_type = label_clusters(
            debris_cfg=config.debris_cluster_label,
            cluster_label_cfg=config.cluster_label,
            X_scatter=X_train_scatter,
            T_markers=T_train,
            y_train=y_train,
            marker_names=marker_names,
            marker_thresholds=marker_thresholds,
        )
    stage_times["label_clusters_runtime_s"] = payload["runtime_s"]
    stage_info["cluster_to_type_json"] = json.dumps(cluster_to_type, sort_keys=True)

    with _stage_timer() as payload:
        for rec in file_records:
            file_name = rec["sample"].name
            mask_lymph = np.asarray(rec["mask_lymph"], dtype=bool)
            # Every FCS file, including NC and an empty lymphocyte gate,
            # participates in the IgG ratio table.
            rec["mask_t_cells"] = np.zeros(mask_lymph.shape, dtype=bool)
            rec["mask_b_cells"] = np.zeros(mask_lymph.shape, dtype=bool)
            if not np.any(mask_lymph):
                continue

            gt_df = ground_truth_df.loc[ground_truth_df["file_name"] == file_name, :].copy()
            assert gt_df.shape[0] != 0, f"No ground truth rows found for {file_name}"

            pred = predict_file_in_mask(
                transform_cfg=config.transform,
                prediction_cfg=config.prediction,
                panel=panel,
                fcs=rec["fcs"],
                events=rec["events"],
                mask_in=mask_lymph,
                marker_cofactors=marker_cofactors,
                clusterer=clusterer,
                feature_scaler=feature_scaler,
                outlier_thr=float(outlier_thr),
                cluster_to_type=cluster_to_type,
                marker_names=marker_names,
            )

            rec["mask_t_cells"] = np.asarray(pred.mask_by_marker["CD3 PerCP-A"], dtype=bool)
            rec["mask_b_cells"] = np.asarray(pred.mask_by_marker["CD19 APC-Cy7-A"], dtype=bool)

            metric_rows.append(
                _build_metric_row(
                    experiment=experiment,
                    algorithm=algorithm,
                    algorithm_params=algorithm_params,
                    file_name=file_name,
                    gate_name="t_cells",
                    gate_column=gt_t_cells,
                    gt_df=gt_df,
                    comp_vector=rec["mask_t_cells"],
                )
            )
            metric_rows.append(
                _build_metric_row(
                    experiment=experiment,
                    algorithm=algorithm,
                    algorithm_params=algorithm_params,
                    file_name=file_name,
                    gate_name="b_cells",
                    gate_column=gt_b_cells,
                    gt_df=gt_df,
                    comp_vector=rec["mask_b_cells"],
                )
            )
    stage_times["predict_runtime_s"] = payload["runtime_s"]

    # Store continuous IgG median ratios; no center-specific cutoff is applied.
    igg_rows = _igg_median_ratio_rows(
        file_records=file_records,
        ground_truth_df=ground_truth_df,
        experiment=experiment,
        dataset=dataset,
        algorithm=algorithm,
        algorithm_params=algorithm_params,
        panel=panel,
        event_source=config.qc.event_source,
    )
    return metric_rows, stage_times, stage_info, igg_rows


def run_single_flow_validation(
    data_dir: str,
    experiment: str,
    config: GatingConfig,
    algorithm: str,
    algorithm_params: dict[str, Any],
    dataset: str = "Ulm",
    return_igg_ratios: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]] | tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Validate one experiment under a single clustering configuration.

    Parameters
    ----------
    data_dir : str
        Root containing the expression CSVs and experiment directories.
    experiment : str
        Experiment identifier used in directory and file names.
    config : GatingConfig
        Gating settings for this experiment.
    algorithm : str
        Clustering algorithm identifier.
    algorithm_params : dict[str, Any]
        Parameters for this clustering run.
    dataset : str, optional
        Center identifier used for panel and gate conventions. Default is ``'Ulm'``.
    return_igg_ratios : bool, optional
        Include a third result containing the IgG ratios. Default is ``False``.

    Returns
    -------
    tuple[pandas.DataFrame, dict[str, Any]] | tuple[pandas.DataFrame, dict[str, Any], pandas.DataFrame]
        Metrics and run metadata, followed by a ratio table only when
        return_igg_ratios is true.
    """
    panel = PANEL_FFM if dataset == "Frankfurt" else PANEL_ULM
    monitor = MemoryMonitor()
    overall_t0 = time.perf_counter()

    ground_truth_df = _read_csv(data_dir, experiment)

    (
        file_records,
        qc_metric_rows,
        qc_stage_times,
        marker_cofactors,
        marker_thresholds,
    ) = _compute_qc_and_lymphocyte_metrics(
        data_dir=data_dir,
        experiment=experiment,
        config=config,
        algorithm=algorithm,
        algorithm_params=algorithm_params,
        dataset=dataset,
        panel=panel,
    )

    cluster_metric_rows, cluster_stage_times, cluster_stage_info, igg_rows = _compute_cluster_metrics(
        file_records=file_records,
        ground_truth_df=ground_truth_df,
        experiment=experiment,
        config=config,
        algorithm=algorithm,
        algorithm_params=algorithm_params,
        marker_cofactors=marker_cofactors,
        marker_thresholds=marker_thresholds,
        dataset=dataset,
        panel=panel,
    )

    metrics_df = pd.DataFrame(qc_metric_rows + cluster_metric_rows)
    metrics_df.insert(0, "dataset", dataset)

    run_info: dict[str, Any] = {
        "dataset": dataset,
        "experiment": experiment,
        "algorithm": algorithm,
        "algorithm_params_json": json.dumps(algorithm_params, sort_keys=True),
        "n_files": int(metrics_df["file_name"].nunique()) if not metrics_df.empty else 0,
        "total_runtime_s": time.perf_counter() - overall_t0,
        **monitor.stop(),
        **qc_stage_times,
        **cluster_stage_times,
        **cluster_stage_info,
    }

    del file_records
    gc.collect()

    if return_igg_ratios:
        return metrics_df, run_info, pd.DataFrame(igg_rows)
    return metrics_df, run_info


def run_flow_validation(
    data_dir: str,
    output_dir: str | None = None,
    base_config: GatingConfig | None = None,
    experiments_to_run: list[str] | None = None,
    frankfurt_data_dir: str | None = "./flow_data_ffm",
    frankfurt_experiments_to_run: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run a shared parameter sweep for Ulm and optionally Frankfurt.

    Parameters
    ----------
    data_dir : str
        Ulm data root, including the role map and experiment files.
    output_dir : Optional[str], optional
        Optional location for the exported validation tables. Default is ``None``.
    base_config : Optional[GatingConfig], optional
        Starting settings for the clustering sweep. Default is ``None``.
    experiments_to_run : Optional[list[str]], optional
        Subset of Ulm experiments, or None for the configured list. Default is
        ``None``.
    frankfurt_data_dir : Optional[str], optional
        Frankfurt data root. None runs only the Ulm experiments. Default is
        ``'./flow_data_ffm'``.
    frankfurt_experiments_to_run : Optional[list[str]], optional
        Subset of Frankfurt experiments, or None for the configured list. Default is
        ``None``.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame]
        Long-form metrics, aggregate summary and run information. Ratio records are
        exported separately when output is enabled.

    Notes
    -----
    Each center needs a role_map.csv and an expression CSV beside each experiment directory. The output tables identify the center in the dataset column.
    """
    ulm_experiments = (
        list(ULM_EXPERIMENTS) if experiments_to_run is None
        else list(experiments_to_run)
    )
    frankfurt_experiments = (
        list(FRANKFURT_EXPERIMENTS) if frankfurt_experiments_to_run is None
        else list(frankfurt_experiments_to_run)
    )

    center_runs: list[tuple[str, str, list[str]]] = [
        ("Ulm", data_dir, ulm_experiments),
    ]
    if frankfurt_data_dir is not None:
        center_runs.append(("Frankfurt", frankfurt_data_dir, frankfurt_experiments))

    all_metric_dfs: list[pd.DataFrame] = []
    all_igg_dfs: list[pd.DataFrame] = []
    run_infos: list[dict[str, Any]] = []

    for sweep in _iter_sweep_configs(base_config):
        algorithm = sweep["algorithm"]
        algorithm_params = sweep["algorithm_params"]
        config = sweep["config"]

        for dataset, center_data_dir, experiments in center_runs:
            for experiment in experiments:
                print(
                    f"[flow-validation] dataset={dataset} experiment={experiment} "
                    f"algorithm={algorithm} params={algorithm_params}"
                )
                center_metrics_df, run_info, center_igg_df = run_single_flow_validation(
                    data_dir=center_data_dir,
                    experiment=experiment,
                    config=config,
                    algorithm=algorithm,
                    algorithm_params=algorithm_params,
                    dataset=dataset,
                    return_igg_ratios=True,
                )
                all_igg_dfs.append(center_igg_df)
                all_metric_dfs.append(center_metrics_df)
                run_infos.append(run_info)

    if all_metric_dfs:
        metrics_df = pd.concat(all_metric_dfs, ignore_index=True)
    else:
        metrics_df = pd.DataFrame(
            columns=[
                "dataset",
                "experiment",
                "algorithm",
                "algorithm_params_json",
                "file_name",
                "gate",
                "f1",
                "jaccard",
                "tp",
                "tn",
                "fp",
                "fn",
                "n_events",
                "n_pred_positive",
                "n_gt_positive",
            ]
        )

    runs_df = pd.DataFrame(run_infos)

    if metrics_df.empty:
        summary_df = pd.DataFrame()
    else:
        summary_df = (
            metrics_df.groupby(
                ["dataset", "experiment", "algorithm", "algorithm_params_json", "gate"],
                as_index=False,
            )
            .agg(
                mean_f1=("f1", "mean"),
                std_f1=("f1", "std"),
                mean_jaccard=("jaccard", "mean"),
                std_jaccard=("jaccard", "std"),
                sum_tp=("tp", "sum"),
                sum_tn=("tn", "sum"),
                sum_fp=("fp", "sum"),
                sum_fn=("fn", "sum"),
                n_files=("file_name", "nunique"),
            )
            .merge(
                runs_df,
                on=["dataset", "experiment", "algorithm", "algorithm_params_json"],
                how="left",
            )
        )

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        metrics_df.to_csv(os.path.join(output_dir, "flow_validation_metrics_long.csv"), index=False)
        summary_df.to_csv(os.path.join(output_dir, "flow_validation_summary.csv"), index=False)
        runs_df.to_csv(os.path.join(output_dir, "flow_validation_runs.csv"), index=False)
        igg_df = pd.concat(all_igg_dfs, ignore_index=True) if all_igg_dfs else pd.DataFrame()
        igg_df.to_csv(os.path.join(output_dir, "flow_validation_igg_median_ratios.csv"), index=False)

    return metrics_df, summary_df, runs_df

