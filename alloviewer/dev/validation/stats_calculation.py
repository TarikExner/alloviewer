"""Statistical supplement for AlloViewer Figures 3--5.

Reads only already computed CSV files in ./results. No re-inference, tuning,
figure imports, or access to source images is necessary.

Outputs (defaults to ./results):
    Supplementary_Table_S3.xlsx    one worksheet, ready for supplementary upload
    Supplementary_Table_S3.csv     same table, readily pasted into Word
    Supplementary_Table_S3_numeric_audit.csv
    Supplementary_Table_S3_QA.json

Required input CSVs:
    manual_segmentation_comparison_v2.csv       (Figure 3D)
    testing_val_CPIJ_small_inst_seg.csv         (Figure 3E)
    figure4_all_scoring_images.csv              (Figure 4C/D)
    figure4_review_image_scores.csv             (Figure 4C/D)
    flow_validation_summary.csv                 (Figure 5C)
    flow_validation_metrics_long.csv            (Figure 5C)
    flow_validation_igg_median_ratios.csv       (Figure 5C)

Primary hypothesis tests: paired two-sided cluster sign-flip permutation tests
for mean differences in center F1 (UNet - CellPose-SAM) in real and simulated
images. Separate Holm adjustment for the two primary tests. Secondary metrics
get a separate Holm family. Source-image is the pair/cluster for Figure 3;
experiment is the resampling cluster for Figures 4 and 5. All other results
are estimates and 95% confidence intervals (not unsupported superiority tests).

Requirements: numpy, pandas; openpyxl for the Excel workbook.
No matplotlib, seaborn, or AlloViewer imports are needed.

Usage from the repository root:
    python -m alloviewer.dev.validation.stats_calculation --results-dir ./results
or:
    python alloviewer/dev/validation/stats_calculation.py --results-dir ./results

At least two independent clusters are required for an inferential confidence
interval; undefined results are explicitly marked NA. This analysis does not
establish clinical crossmatch diagnostic sensitivity/specificity.
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCORE_ORDER = (1, 2, 4, 6, 8)
PRIMARY = "F1_center_4px"
SEGMENTATION_METRICS = (
    PRIMARY,
    "center_precision_r4",
    "center_recall_r4",
    "instance_f1_iou_0p5",
    "mean_instance_dice_all_gt_iou_0p5",
    "pixel_dice",
)
METRIC_LABELS = {
    PRIMARY: "Center-detection F1 (4 px)",
    "center_precision_r4": "Center precision (4 px)",
    "center_recall_r4": "Center recall (4 px)",
    "instance_f1_iou_0p5": "Instance F1 (IoU 0.5)",
    "mean_instance_dice_all_gt_iou_0p5": "Mean instance Dice (IoU 0.5)",
    "pixel_dice": "Pixel Dice",
}
CENTER_NAMES = {"Frankfurt": "Center 1 (Frankfurt)",
                "Berlin": "Center 2 (Berlin)",
                "Ulm": "Center 3 (Ulm)"}
GATES = {
    "edge_exclusion": "Edge exclusion",
    "singlets": "Singlets",
    "lymphocytes": "Lymphocytes",
    "t_cells": "T-cell gate",
    "b_cells": "B-cell gate",
}
# These must match the Figure 5 source module at the time of generation.
IGG_CUTOFFS = {
    "Frankfurt": {"T_cells": 3.5, "B_cells": 3.8},
    "Ulm": {"T_cells": 3.5, "B_cells": 3.8},
}
DEFAULT_PARC_ALGORITHM = "parc"
DEFAULT_PARC_RESOLUTION = 1.0

COLUMNS = [
    "Panel", "Cohort", "Comparison / endpoint", "N observations",
    "N independent clusters", "Result", "95% CI", "Paired difference",
    "P (two-sided)", "P (Holm)", "Interpretation / reference",
]


@dataclass(frozen=True)
class Settings:
    """Configure the Table S3 inputs, resampling and export options.

    Attributes
    ----------
    results_dir : Path, optional
        Directory containing the validation CSV files. Default is
        ``Path('./results')``.
    output_dir : Path | None, optional
        Destination for the supplementary table and audit files. Use the results
        directory when omitted. Default is ``None``.
    bootstraps : int, optional
        Number of bootstrap draws, at least 100. Default is ``5000``.
    permutations : int, optional
        Number of random sign patterns for the Monte Carlo test, at least 99. Default
        is ``19999``.
    seed : int, optional
        Base seed for the separate resampling streams. Default is ``187``.
    primary_only : bool, optional
        Restrict Figure 3 to the primary segmentation metric. Default is ``False``.
    csv_only : bool, optional
        Skip the Excel workbook. Default is ``False``.
    """
    results_dir: Path = Path("./results")
    output_dir: Path | None = None
    bootstraps: int = 5000
    permutations: int = 19999
    seed: int = 187
    primary_only: bool = False
    csv_only: bool = False

    def __post_init__(self):
        """Check the minimum bootstrap and permutation sample sizes.

        Raises
        ------
        ValueError
            There are fewer than 100 bootstrap draws or 99 permutations.
        """
        if self.bootstraps < 100:
            raise ValueError("bootstraps must be >= 100")
        if self.permutations < 99:
            raise ValueError("permutations must be >= 99")


def _read(root: Path, name: str, required: Sequence[str]) -> pd.DataFrame:
    """Read a nonempty results file and verify the required columns.

    Parameters
    ----------
    root : Path
        Directory containing the input CSV files.
    name : str
        CSV filename relative to the results directory.
    required : Sequence[str]
        Column names that must be present.

    Returns
    -------
    pandas.DataFrame
        All input rows and columns.

    Raises
    ------
    FileNotFoundError
        The input path is not a file.
    ValueError
        The input is empty or lacks a required column.
    """
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing required input: {path}")
    df = pd.read_csv(path, low_memory=False)
    if df.empty:
        raise ValueError(f"Empty input CSV: {path}")
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{name} missing columns: {sorted(missing)}")
    return df


def _numeric(s: pd.Series, name: str, *, unit: bool = False) -> pd.Series:
    """Coerce measurements to numbers and optionally check the unit interval.

    Parameters
    ----------
    s : pandas.Series
        Source values indexed by observation.
    name : str
        Label identifying the dataset or field.
    unit : bool, optional
        Require nonmissing results to lie in [0, 1]. Default is ``False``.

    Returns
    -------
    pandas.Series
        Converted series with failed conversions set to NaN.

    Raises
    ------
    ValueError
        A nonmissing value fails the requested interval check.
    """
    out = pd.to_numeric(s, errors="coerce")
    bad = s.notna() & ~np.isfinite(out)
    if bad.any():
        warnings.warn(f"{name}: {int(bad.sum())} non-numeric/non-finite values excluded")
    if unit and out.dropna().size and not out.dropna().between(0, 1).all():
        raise ValueError(f"{name}: values must be within [0,1]")
    return out


def _method(s: pd.Series) -> pd.Series:
    """Map known segmentation aliases to the two comparison labels.

    Parameters
    ----------
    s : pandas.Series
        Source values indexed by observation.

    Returns
    -------
    pandas.Series
        UNet or CellPose-SAM labels with missing entries for unknown names.
    """
    normalized = s.astype("string").str.strip().str.casefold()
    return normalized.map({
        "unet": "UNet", "alloviewer_unet": "UNet", "alloviewer": "UNet",
        "cellpose": "CellPose-SAM", "cellpose-sam": "CellPose-SAM",
        "cellpose_sam": "CellPose-SAM", "cellpose4": "CellPose-SAM",
    })


def _unique(df: pd.DataFrame, keys: list[str], desc: str) -> None:
    """Reject repeated observations at the given level of analysis.

    Parameters
    ----------
    df : pandas.DataFrame
        Observation table containing the named comparison columns.
    keys : list[str]
        Columns that jointly identify an observation.
    desc : str
        Text identifying the comparison.

    Raises
    ------
    ValueError
        At least one combination of keys is repeated.
    """
    dup = df.duplicated(keys, keep=False)
    if dup.any():
        examples = df.loc[dup, keys].head(5).to_dict("records")
        raise ValueError(f"{desc}: duplicate rows for {keys}; examples: {examples}")


def _bootstrap_means(values: np.ndarray, rng: np.random.Generator,
                     n_boot: int) -> tuple[float, float]:
    """Resample independent cluster means with equal weight.

    Parameters
    ----------
    values : numpy.ndarray
        One mean per independent cluster. Nonfinite entries are ignored.
    rng : np.random.Generator
        Random generator used for sampling.
    n_boot : int
        Number of bootstrap samples.

    Returns
    -------
    tuple[float, float]
        2.5th and 97.5th percentiles, both NaN for fewer than two finite values.
    """
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 2:
        return np.nan, np.nan
    results = np.empty(n_boot, dtype=float)
    for i in range(0, n_boot, 512):
        width = min(n_boot - i, 512)
        idx = rng.integers(0, len(vals), size=(width, len(vals)))
        results[i:i + width] = vals[idx].mean(axis=1)
    return tuple(map(float, np.quantile(results, [0.025, 0.975])))


def _signflip_p(differences: np.ndarray, rng: np.random.Generator,
                n_perm: int) -> float:
    """Test the absolute paired mean under independent sign reversals.

    Parameters
    ----------
    differences : numpy.ndarray
        One paired difference per cluster.
    rng : np.random.Generator
        Random generator used for sampling.
    n_perm : int
        Number of random sign patterns for more than 15 finite pairs.

    Returns
    -------
    float
        Two-sided p-value, or NaN for fewer than two finite pairs.

    Notes
    -----
    Null: the sign of the paired difference is exchangeable per cluster.
    Exact enumeration for 2..15 clusters; otherwise seeded Monte Carlo.
    """
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return np.nan
    observed = abs(d.mean())
    if not np.any(d):
        return 1.0
    if len(d) <= 15:
        n = 2 ** len(d)
        # Stream exact sign configurations to keep memory bounded.
        extreme = 0
        for i in range(n):
            signed = sum((1.0 if (i >> j) & 1 else -1.0) * v
                         for j, v in enumerate(d)) / len(d)
            if abs(signed) >= observed - 1e-12:
                extreme += 1
        return float(extreme / n)
    extreme = 0
    for start in range(0, n_perm, 512):
        count = min(n_perm - start, 512)
        signs = rng.integers(0, 2, size=(count, len(d)), dtype=np.int8) * 2 - 1
        stats = np.abs((signs * d).mean(axis=1))
        extreme += int((stats >= observed - 1e-12).sum())
    return float((extreme + 1) / (n_perm + 1))


def _holm(rows: list[dict[str, Any]]) -> None:
    """Add adjusted p-values to eligible records in place, by test family.

    Parameters
    ----------
    rows : list[dict[str, Any]]
        Records to include in the table or summary.
    """
    for family in ("primary", "secondary"):
        which = [i for i, row in enumerate(rows)
                 if row.get("family") == family and np.isfinite(row.get("p", np.nan))]
        if not which:
            continue
        which.sort(key=lambda i: rows[i]["p"])
        running = 0.0
        m = len(which)
        for rank, i in enumerate(which):
            running = max(running, min(1.0, (m - rank) * rows[i]["p"]))
            rows[i]["_p_holm"] = running


def _row(panel: str, cohort: str, endpoint: str, n_obs: int,
         n_clusters: int, result: str, *, ci: tuple[float, float] | None = None,
         delta: str = "", p: float = np.nan, family: str = "",
         notes: str = "", scale: str = "number",
         **audit: Any) -> dict[str, Any]:
    """Collect a reported estimate and its numeric audit fields.

    Parameters
    ----------
    panel : str
        Figure panel identifier.
    cohort : str
        Label for the population being summarized.
    endpoint : str
        Name of the reported measure.
    n_obs : int
        Number of observations used.
    n_clusters : int
        Number of independent groups used.
    result : str
        Formatted estimate for the published table.
    ci : tuple[float, float] | None, optional
        Unformatted lower and upper confidence limits. Default is ``None``.
    delta : str, optional
        Formatted difference between the paired methods. Default is ``''``.
    p : float, optional
        Unadjusted test probability. Default is ``np.nan``.
    family : str, optional
        Group used for Holm adjustment. Default is ``''``.
    notes : str, optional
        Explanation of the estimate or sampling unit. Default is ``''``.
    scale : str, optional
        Use percent for bounds reported as percentages. Default is ``'number'``.
    **audit : dict
        Extra named values to retain in the numeric audit.

    Returns
    -------
    dict[str, Any]
        Record for the audit table, including raw interval bounds.
    """
    return dict(panel=panel, cohort=cohort, endpoint=endpoint,
                n_observations=int(n_obs), n_clusters=int(n_clusters),
                result=result, ci_lo=None if ci is None else ci[0],
                ci_hi=None if ci is None else ci[1], delta=delta,
                p=p, family=family, notes=notes, scale=scale, **audit)


def _fmt_float(v: float, ndigits: int = 3) -> str:
    """Format a measurement to a fixed number of decimal places.

    Parameters
    ----------
    v : float
        Value to format.
    ndigits : int, optional
        Number of digits after the decimal point. Default is ``3``.

    Returns
    -------
    str
        Display text with NA for a nonfinite measurement.
    """
    if not np.isfinite(v):
        return "NA"
    return f"{v:.{ndigits}f}"


def _fmt_p(v: float) -> str:
    """Format a p-value using extra precision for small values.

    Parameters
    ----------
    v : float
        Value to format.

    Returns
    -------
    str
        Reported probability, threshold text or a dash for unavailable tests.
    """
    if not np.isfinite(v):
        return "—"
    if v < 1e-4:
        return "<0.0001"
    return f"{v:.4f}" if v < 0.01 else f"{v:.3f}"


def _fmt_ci(lo: float | None, hi: float | None, scale: str = "number") -> str:
    """Format an interval as a pair of numbers or percentages.

    Parameters
    ----------
    lo : float | None
        Lower confidence limit.
    hi : float | None
        Upper confidence limit.
    scale : str, optional
        Use percent for bounds reported as percentages. Default is ``'number'``.

    Returns
    -------
    str
        Lower and upper bounds separated by a dash, or NA if unavailable.
    """
    if lo is None or hi is None or not np.isfinite([lo, hi]).all():
        return "NA"
    if scale == "percent":
        return f"{lo * 100:.1f}–{hi * 100:.1f}%"
    return f"{lo:.3f}–{hi:.3f}"


def _paired_real(root: Path, metric: str) -> pd.DataFrame:
    """Pair methods within annotator before averaging by source image.

    Parameters
    ----------
    root : Path
        Directory containing the input CSV files.
    metric : str
        Score column to pair across methods.

    Returns
    -------
    pandas.DataFrame
        One row per image with mean scores over annotators shared by both methods.

    Raises
    ------
    ValueError
        The method columns or complete image–annotator pairs are missing, or
        observations are invalid.
    """
    df = _read(root, "manual_segmentation_comparison_v2.csv",
               ["level", "status", "source_image_key", "human_annotator", "method", metric])
    df = df.loc[df["level"].astype(str).str.lower().eq("image") &
                df["status"].astype(str).str.lower().eq("ok")].copy()
    if "unet_mode" in df:
        df = df.loc[df["unet_mode"].eq("small")]
    df["algorithm"] = _method(df["method"])
    df = df.loc[df["algorithm"].notna()].copy()
    df[metric] = _numeric(df[metric], f"real {metric}", unit=True)
    df = df.dropna(subset=[metric, "source_image_key", "human_annotator"])
    k = ["source_image_key", "human_annotator"]
    _unique(df, k + ["algorithm"], "Figure 3D")
    wide = df.pivot(index=k, columns="algorithm", values=metric)
    if not {"UNet", "CellPose-SAM"}.issubset(wide.columns):
        raise ValueError("Figure 3D lacks either UNet or CellPose-SAM")
    wide = wide.dropna(subset=["UNet", "CellPose-SAM"]).reset_index()
    if wide.empty:
        raise ValueError(f"No paired real observations for {metric}")
    # Average only annotators represented in BOTH methods for each source image.
    return wide.groupby("source_image_key", as_index=False)[["UNet", "CellPose-SAM"]].mean()


def _paired_simulated(root: Path, metric: str) -> pd.DataFrame:
    """Pair full-image results by simulation sample index.

    Parameters
    ----------
    root : Path
        Directory containing the input CSV files.
    metric : str
        Score column to pair across methods.

    Returns
    -------
    pandas.DataFrame
        One row per complete sample with UNet and CellPose-SAM scores.

    Raises
    ------
    ValueError
        Samples are duplicated, invalid or cannot be paired across both methods.
    """
    df = _read(root, "testing_val_CPIJ_small_inst_seg.csv",
               ["metric_level", "sample_idx", metric])
    df = df.loc[df["metric_level"].astype(str).str.lower().eq("image")].copy()
    if "unet_mode" in df:
        df = df.loc[df["unet_mode"].eq("small")]
    # Figure 3 uses dataset_mode; the CPIJ file may also carry method.
    method_col = "dataset_mode" if "dataset_mode" in df else "method"
    if method_col not in df:
        raise ValueError("CPIJ missing both dataset_mode and method")
    df["algorithm"] = _method(df[method_col])
    df = df.loc[df["algorithm"].notna()].copy()
    df[metric] = _numeric(df[metric], f"simulated {metric}", unit=True)
    df = df.dropna(subset=[metric, "sample_idx"])
    df["sample_idx"] = pd.to_numeric(df["sample_idx"], errors="raise").astype(int)
    _unique(df, ["sample_idx", "algorithm"], "Figure 3E")
    wide = df.pivot(index="sample_idx", columns="algorithm", values=metric)
    if not {"UNet", "CellPose-SAM"}.issubset(wide.columns):
        raise ValueError("Figure 3E lacks either UNet or CellPose-SAM")
    wide = wide.dropna(subset=["UNet", "CellPose-SAM"]).reset_index()
    if wide.empty:
        raise ValueError(f"No paired simulated observations for {metric}")
    return wide


def figure3_statistics(root: Path, settings: Settings, qa: dict[str, Any]) -> list[dict[str, Any]]:
    """Compare paired segmentation scores and record sample sizes in qa.

    Parameters
    ----------
    root : Path
        Directory containing the input CSV files.
    settings : Settings
        Input paths, calculation options and output settings.
    qa : dict[str, Any]
        Audit mapping updated in place with counts and results.

    Returns
    -------
    list[dict[str, Any]]
        Per-cohort results with mean differences, bootstrap intervals and sign-flip
        p-values.
    """
    rows = []
    for panel, source, loader, cohort in (
        ("Figure 3D", "manual_segmentation_comparison_v2.csv", _paired_real, "Real microscopy"),
        ("Figure 3E", "testing_val_CPIJ_small_inst_seg.csv", _paired_simulated, "Simulated test set"),
    ):
        available = set(_read(root, source, [PRIMARY]).columns)
        metrics = [m for m in SEGMENTATION_METRICS if m in available]
        if settings.primary_only:
            metrics = [PRIMARY]
        for metric in metrics:
            paired = loader(root, metric)
            unet = paired["UNet"].to_numpy(dtype=float)
            competitor = paired["CellPose-SAM"].to_numpy(dtype=float)
            diff = unet - competitor
            rng_ci = np.random.default_rng(settings.seed + (0 if panel == "Figure 3D" else 10000)
                                       + SEGMENTATION_METRICS.index(metric) * 37)
            rng_p = np.random.default_rng(settings.seed + (100 if panel == "Figure 3D" else 10100)
                                      + SEGMENTATION_METRICS.index(metric) * 37)
            lo, hi = _bootstrap_means(diff, rng_ci, settings.bootstraps)
            p = _signflip_p(diff, rng_p, settings.permutations)
            rows.append(_row(
                panel, cohort, METRIC_LABELS[metric], len(diff), len(diff),
                f"UNet {_fmt_float(unet.mean())}; CellPose-SAM {_fmt_float(competitor.mean())}",
                ci=(lo, hi), delta=_fmt_float(diff.mean()), p=p,
                family="primary" if metric == PRIMARY else "secondary",
                notes="Paired source-image mean Δ (UNet − CellPose-SAM); 95% CI for Δ; "
                      "source-image sign-flip permutation; independent images",
                effect_mean=float(diff.mean()), mean_unet=float(unet.mean()),
                mean_competitor=float(competitor.mean()),
            ))
            qa[f"{panel}/{metric}"] = {"n_pairs": len(diff),
                                        "mean_unet": float(unet.mean()),
                                        "mean_cellpose_sam": float(competitor.mean()),
                                        "paired_difference": float(diff.mean())}
    return rows


def _clustered_rate(df: pd.DataFrame, cluster: str, vector: pd.Series,
                    settings: Settings, seed_offset: int) -> tuple[float, tuple[float, float], int]:
    """Estimate a pooled rate by resampling whole experiments.

    Parameters
    ----------
    df : pandas.DataFrame
        Observation table containing the named comparison columns.
    cluster : str
        Column identifying independent groups.
    vector : pandas.Series
        Observation values in the same row order as the input frame.
    settings : Settings
        Input paths, calculation options and output settings.
    seed_offset : int
        Offset added to the configured seed for this comparison.

    Returns
    -------
    tuple[float, tuple[float, float], int]
        Pooled rate, 95% interval and number of clusters; the interval needs at least
        two clusters.

    Notes
    -----
    This yields the same point estimate as the image-count fraction in the
    figure, while resampling entire experiments (rather than individual wells).
    """
    tmp = pd.DataFrame({"cluster": df[cluster].astype(str).to_numpy(),
                        "value": pd.to_numeric(vector, errors="coerce").to_numpy()},
                       index=df.index).dropna(subset=["value"])
    if tmp.empty:
        return np.nan, (np.nan, np.nan), 0
    group = tmp.groupby("cluster", sort=True).value.agg(["sum", "count"])
    totals = group[["sum", "count"]].to_numpy(dtype=float)
    overall = float(totals[:, 0].sum() / totals[:, 1].sum())
    if len(totals) < 2:
        return overall, (np.nan, np.nan), len(totals)
    rng = np.random.default_rng(settings.seed + seed_offset)
    draws = np.empty(settings.bootstraps, dtype=float)
    for i in range(0, settings.bootstraps, 512):
        width = min(settings.bootstraps - i, 512)
        idx = rng.integers(len(totals), size=(width, len(totals)))
        sampled = totals[idx].sum(axis=1)
        draws[i:i+width] = sampled[:, 0] / sampled[:, 1]
    ci = tuple(map(float, np.quantile(draws, [0.025, 0.975])))
    return overall, ci, len(totals)


def _binary_measures(ref: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Count paired binary outcomes and calculate classification rates.

    Parameters
    ----------
    ref : numpy.ndarray
        Reference binary outcomes.
    pred : numpy.ndarray
        Corresponding predicted binary outcomes.

    Returns
    -------
    dict[str, float]
        Confusion counts and derived rates; undefined ratios are NaN.
    """
    ref = np.asarray(ref, dtype=bool)
    pred = np.asarray(pred, dtype=bool)
    tp = float(np.sum(ref & pred))
    tn = float(np.sum(~ref & ~pred))
    fp = float(np.sum(~ref & pred))
    fn = float(np.sum(ref & ~pred))
    def div(num: float, den: float) -> float:
        """Divide a count by its eligible total.

        Parameters
        ----------
        num : float
            Number of observations satisfying the condition.
        den : float
            Total number eligible for this rate.

        Returns
        -------
        float
            Ratio, or NaN for a zero denominator.
        """
        return num / den if den else np.nan
    return {
        "agreement": div(tp + tn, tp + tn + fp + fn),
        "sensitivity": div(tp, tp + fn),
        "specificity": div(tn, tn + fp),
        "ppv": div(tp, tp + fp),
        "npv": div(tn, tn + fn),
        "fpr": div(fp, fp + tn),
        "fnr": div(fn, fn + tp),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _clustered_binary(df: pd.DataFrame, ref_col: str, pred_col: str,
                      settings: Settings, seed_offset: int) -> dict[str, Any]:
    """Estimate pooled binary outcomes with experiment-level resampling.

    Parameters
    ----------
    df : pandas.DataFrame
        Observation table containing the named comparison columns.
    ref_col : str
        Column of reference binary decisions.
    pred_col : str
        Column of predicted binary decisions.
    settings : Settings
        Input paths, calculation options and output settings.
    seed_offset : int
        Offset added to the configured seed for this comparison.

    Returns
    -------
    dict[str, Any]
        Rates, intervals, confusion counts and cluster count. Bounds need at least 80%
        finite bootstrap estimates.

    Notes
    -----
    Preserve experiment-level joint (reference, prediction) vectors when
    resampling; proportions use the pooled estimand (not equal experiment
    weighting) to match the confusion matrices.
    """
    records = []
    for _, part in df.groupby("cluster", sort=True):
        vals = _binary_measures(part[ref_col].to_numpy(dtype=bool),
                                part[pred_col].to_numpy(dtype=bool))
        records.append([vals[k] for k in ("tn", "fp", "fn", "tp")])
    if not records:
        raise ValueError("No experiments in binary comparison")
    counts = np.asarray(records, dtype=float)
    point = counts.sum(axis=0)
    metric_names = ["agreement", "sensitivity", "specificity", "ppv", "npv", "fpr", "fnr"]
    def calculate(cnt: np.ndarray) -> np.ndarray:
        """Calculate seven rates along the last axis of a count array.

        Parameters
        ----------
        cnt : numpy.ndarray
            Counts with TN, FP, FN and TP on the last axis.

        Returns
        -------
        numpy.ndarray
            Agreement, sensitivity, specificity, PPV, NPV, FPR and FNR, in that order.
        """
        tn, fp, fn, tp = [cnt[..., i] for i in range(4)]
        def frac(n, d):
            """Divide broadcastable count arrays where the denominator is positive.

            Parameters
            ----------
            n : array_like
                Numerator counts.
            d : array_like
                Denominator counts.

            Returns
            -------
            numpy.ndarray
                Elementwise ratios with NaN elsewhere.
            """
            return np.divide(n, d, out=np.full(np.broadcast_shapes(np.shape(n), np.shape(d)),
                                               np.nan, dtype=float), where=d > 0)
        return np.stack((frac(tn + tp, tn + tp + fp + fn), frac(tp, tp + fn),
                         frac(tn, tn + fp), frac(tp, tp + fp), frac(tn, tn + fn),
                         frac(fp, fp + tn), frac(fn, fn + tp)), axis=-1)
    point_values = calculate(point)
    ci = {k: (np.nan, np.nan) for k in metric_names}
    if len(counts) >= 2:
        rng = np.random.default_rng(settings.seed + seed_offset)
        draws = np.empty((settings.bootstraps, len(metric_names)))
        for start in range(0, settings.bootstraps, 512):
            width = min(512, settings.bootstraps - start)
            idx = rng.integers(len(counts), size=(width, len(counts)))
            draws[start:start+width] = calculate(counts[idx].sum(axis=1))
        for i, key in enumerate(metric_names):
            finite = draws[:, i][np.isfinite(draws[:, i])]
            if len(finite) >= settings.bootstraps * 0.8:
                ci[key] = tuple(map(float, np.quantile(finite, [0.025, 0.975])))
    out = {k: float(point_values[i]) for i, k in enumerate(metric_names)}
    out.update({f"{k}_ci": ci[k] for k in metric_names})
    out.update(zip(("tn", "fp", "fn", "tp"), map(int, point), strict=False))
    out["n_clusters"] = len(counts)
    return out


def _binary_rows(panel: str, cohort: str, desc: str, df: pd.DataFrame,
                 ref: str, pred: str, settings: Settings, seed_offset: int,
                 note: str) -> list[dict[str, Any]]:
    """Format clustered classification estimates for one comparison.

    Parameters
    ----------
    panel : str
        Figure panel identifier.
    cohort : str
        Label for the population being summarized.
    desc : str
        Text identifying the comparison.
    df : pandas.DataFrame
        Observation table containing the named comparison columns.
    ref : str
        Name of the reference decision column.
    pred : str
        Name of the prediction column.
    settings : Settings
        Input paths, calculation options and output settings.
    seed_offset : int
        Offset added to the configured seed for this comparison.
    note : str
        Context to include with the estimate.

    Returns
    -------
    list[dict[str, Any]]
        Table records for the reported binary measures.
    """
    summary = _clustered_binary(df, ref, pred, settings, seed_offset)
    out = []
    for metric, label in (
        ("agreement", "Binary positive/negative agreement"),
        ("sensitivity", "Positive agreement (sensitivity vs reference)"),
        ("specificity", "Negative agreement (specificity vs reference)"),
        ("ppv", "Positive predictive agreement (PPV vs reference)"),
        ("npv", "Negative predictive agreement (NPV vs reference)"),
        ("fpr", "False-positive rate vs reference"),
        ("fnr", "False-negative rate vs reference"),
    ):
        value = summary[metric]
        lo, hi = summary[f"{metric}_ci"]
        out.append(_row(panel, cohort, f"{desc}: {label}", len(df), summary["n_clusters"],
                        f"{100*value:.1f}%" if np.isfinite(value) else "NA",
                        ci=(lo, hi), scale="percent", notes=note,
                        tn=summary["tn"], fp=summary["fp"],
                        fn=summary["fn"], tp=summary["tp"]))
    return out


def figure4_statistics(root: Path, settings: Settings, qa: dict[str, Any]) -> list[dict[str, Any]]:
    """Summarize site-specific scores and valid corrections and update qa.

    Parameters
    ----------
    root : Path
        Directory containing the input CSV files.
    settings : Settings
        Input paths, calculation options and output settings.
    qa : dict[str, Any]
        Audit mapping updated in place with counts and results.

    Returns
    -------
    list[dict[str, Any]]
        Agreement and review records for the Frankfurt and Berlin cohorts.
    """
    scores = _read(root, "figure4_all_scoring_images.csv",
                   ["site", "Folder", "median_human", "unet_score", "human_pattern",
                    "human_1", "human_2", "human_3", "unet_differs_median"])
    reviews = _read(root, "figure4_review_image_scores.csv",
                    ["site", "Folder", "unet_score", "corrected_unet_score", "correction_valid"])
    if {"well", "image_name"}.issubset(scores.columns):
        _unique(scores, ["site", "Folder", "well", "image_name"], "Figure 4 scores")
    scores["cluster"] = scores["site"].astype(str) + "|" + scores["Folder"].astype(str)
    reviews["cluster"] = reviews["site"].astype(str) + "|" + reviews["Folder"].astype(str)
    for col in ("median_human", "unet_score", "human_1", "human_2", "human_3"):
        scores[col] = _numeric(scores[col], f"scores:{col}")
        if not scores[col].isin(SCORE_ORDER).all():
            raise ValueError(f"Figure 4: invalid ordinal score in {col}")
    # Never assume a missing review is equivalent to an unchanged score.
    valid = reviews["correction_valid"].astype(str).str.strip().str.casefold().eq("true")
    reviews = reviews.loc[valid].copy()
    if reviews.empty:
        raise ValueError("Figure 4 has no valid completed correction reviews")
    for col in ("unet_score", "corrected_unet_score"):
        reviews[col] = _numeric(reviews[col], f"reviews:{col}")
        if not reviews[col].isin(SCORE_ORDER).all():
            raise ValueError(f"Figure 4: invalid ordinal score in {col}")
    if {"well", "image_name"}.issubset(reviews.columns):
        _unique(reviews, ["site", "Folder", "well", "image_name"], "Figure 4 reviews")

    rows = []
    for site, panel in (("Frankfurt", "Figure 4C"), ("Berlin", "Figure 4D")):
        group = scores.loc[scores["site"].eq(site)].copy()
        good = reviews.loc[reviews["site"].eq(site)].copy()
        if group.empty:
            raise ValueError(f"No Figure 4 scores for {site}")
        if good.empty:
            raise ValueError(f"No Figure 4 valid reviews for {site}")
        cohort = CENTER_NAMES[site]
        reference = "Median of three human annotators; surrogate assay-score reference, not biological truth"
        group["human_positive"] = group["median_human"].ge(4)
        group["alloviewer_positive"] = group["unet_score"].ge(4)
        rows.extend(_binary_rows(panel, cohort, "All eligible wells", group,
                                 "human_positive", "alloviewer_positive", settings,
                                 1000 if site == "Frankfurt" else 2000, reference))
        # Existing 2/4 borderline bins: selected by either UNet or median.
        border = group.loc[group["median_human"].isin((2, 4)) |
                           group["unet_score"].isin((2, 4))].copy()
        if not border.empty:
            rows.extend(_binary_rows(panel, cohort, "Borderline scores (2/4)", border,
                                     "human_positive", "alloviewer_positive", settings,
                                     1100 if site == "Frankfurt" else 2100,
                                     reference + "; subset defined by either method's score of 2 or 4"))
        for label, series in (
            ("Exact ordinal agreement vs human median", group["unet_score"].eq(group["median_human"])),
            ("Unanimous human scoring (3:0)", group["human_pattern"].eq("3:0")),
            ("Majority human scoring (2:1)", group["human_pattern"].eq("2:1")),
            ("Three distinct human scores (1:1:1)", group["human_pattern"].eq("1:1:1")),
        ):
            val, ci, nc = _clustered_rate(group, "cluster", series.astype(float), settings,
                                         3000 + len(rows))
            rows.append(_row(panel, cohort, label, len(group), nc,
                             f"{100*val:.1f}%", ci=ci, scale="percent",
                             notes="Image-weighted proportion, experiment-cluster bootstrap CI"))
        # Ensure reviews represent the originally discordant subset only.
        if "unet_differs_median" in good.columns:
            if not good["unet_differs_median"].astype(str).str.strip().str.casefold().eq("true").all():
                raise ValueError(f"{site}: corrected reviews contain originally concordant images")
        if len(good) > int(group["unet_score"].ne(group["median_human"]).sum()):
            raise ValueError(f"{site}: more completed reviews than discordant images")
        original = good["unet_score"].astype(int)
        corrected = good["corrected_unet_score"].astype(int)
        for label, vector in (
            ("Manual review: exact score retained", original.eq(corrected)),
            ("Manual review: binary call retained", original.ge(4).eq(corrected.ge(4))),
            ("Manual review: negative → positive", ~original.ge(4) & corrected.ge(4)),
            ("Manual review: positive → negative", original.ge(4) & ~corrected.ge(4)),
        ):
            rate, ci, nc = _clustered_rate(good, "cluster", vector.astype(float),
                                           settings, 5000 + len(rows))
            n_events = int(vector.sum())
            rows.append(_row(panel, cohort, label, len(good), nc,
                             f"{n_events}/{len(good)} ({100*n_events/len(good):.1f}%)",
                             ci=ci, scale="percent",
                             notes="Only discordant images with valid completed cell-level reviews; "
                                   "Point estimate and CI both use pooled image counts and experiment-cluster resampling"))
        qa[site] = {"all_images": len(group), "experiments": group["cluster"].nunique(),
                    "discordant_images": int(group["unet_score"].ne(group["median_human"]).sum()),
                    "valid_reviews": len(good), "review_experiments": good["cluster"].nunique(),
                    "missing_valid_reviews": int(group["unet_score"].ne(group["median_human"]).sum()) - len(good)}
    return rows


def _selected_parc(root: Path) -> tuple[str, str]:
    """Identify the single default PARC setting in the summary.

    Parameters
    ----------
    root : Path
        Directory containing the input CSV files.

    Returns
    -------
    tuple[str, str]
        Original algorithm label and parameter JSON for exact matching.

    Raises
    ------
    ValueError
        The settings cannot be parsed or the default is not unique.
    """
    summary = _read(root, "flow_validation_summary.csv",
                    ["algorithm", "algorithm_params_json"])
    settings = summary[["algorithm", "algorithm_params_json"]].drop_duplicates()
    matched = []
    for _, row in settings.iterrows():
        if str(row["algorithm"]).strip().casefold() != DEFAULT_PARC_ALGORITHM:
            continue
        try:
            params = json.loads(row["algorithm_params_json"])
        except (ValueError, TypeError) as exc:
            raise ValueError("Invalid PARC parameters JSON") from exc
        if float(params.get("resolution_parameter", np.nan)) == DEFAULT_PARC_RESOLUTION:
            matched.append((str(row["algorithm"]), str(row["algorithm_params_json"])))
    if len(matched) != 1:
        raise ValueError(f"Expected exactly one default PARC resolution={DEFAULT_PARC_RESOLUTION} "
                         f"configuration; found {matched}")
    return matched[0]


def _select_setting(df: pd.DataFrame, selected: tuple[str, str]) -> pd.DataFrame:
    """Match both flow setting columns as stored in the CSV.

    Parameters
    ----------
    df : pandas.DataFrame
        Observation table containing the named comparison columns.
    selected : tuple[str, str]
        Algorithm and parameter JSON strings to retain.

    Returns
    -------
    pandas.DataFrame
        Independent copy of matching rows.

    Raises
    ------
    ValueError
        A setting column is absent.
    """
    if not {"algorithm", "algorithm_params_json"}.issubset(df.columns):
        raise ValueError("Flow CSV missing algorithm/algorithm_params_json")
    return df.loc[df["algorithm"].astype(str).eq(selected[0]) &
                  df["algorithm_params_json"].astype(str).eq(selected[1])].copy()


def figure5_statistics(root: Path, settings: Settings, qa: dict[str, Any]) -> list[dict[str, Any]]:
    """Evaluate gate scores and IgG decisions for the default PARC setting.

    Parameters
    ----------
    root : Path
        Directory containing the input CSV files.
    settings : Settings
        Input paths, calculation options and output settings.
    qa : dict[str, Any]
        Audit mapping updated in place with counts and results.

    Returns
    -------
    list[dict[str, Any]]
        Flow results grouped by center and endpoint, with diagnostics added to qa.
    """
    chosen = _selected_parc(root)
    gates = _read(root, "flow_validation_metrics_long.csv",
                  ["dataset", "experiment", "file_name", "gate", "f1",
                   "algorithm", "algorithm_params_json"])
    igg = _read(root, "flow_validation_igg_median_ratios.csv",
                ["dataset", "experiment", "sample", "role", "cell_type",
                 "igg_median_ratio_ground_truth", "igg_median_ratio_predicted",
                 "algorithm", "algorithm_params_json"])
    gates = _select_setting(gates, chosen)
    igg = _select_setting(igg, chosen)
    if gates.empty or igg.empty:
        raise ValueError("Selected PARC setting has no gating or IgG data")
    gates = gates.loc[~(gates["dataset"].eq("Frankfurt") &
                          gates["gate"].eq("singlets"))].copy()
    gates = gates.loc[gates["gate"].isin(GATES)].copy()
    _unique(gates, ["dataset", "experiment", "file_name", "gate"], "Figure 5 gating")
    gates["f1"] = _numeric(gates["f1"], "FCXM gating F1", unit=True)
    gates = gates.dropna(subset=["f1"])
    rows = []
    for center in ("Frankfurt", "Ulm"):
        per_center = gates.loc[gates["dataset"].eq(center)]
        if per_center.empty:
            raise ValueError(f"No gating data for {center} and selected PARC setting")
        qa[f"FCXM/{center}"] = {"n_fcs_files": per_center["file_name"].nunique(),
                                 "n_experiments": per_center["experiment"].nunique()}
        for gate, label in GATES.items():
            group = per_center.loc[per_center["gate"].eq(gate)].copy()
            if group.empty:
                if center == "Frankfurt" and gate == "singlets":
                    continue
                warnings.warn(f"No gating F1 observations for {center}/{gate}")
                continue
            # Equal experiment weighting, prevents experiments with many FCS
            # files from becoming falsely independent or dominating the CI.
            exp_means = group.groupby("experiment", sort=True)["f1"].mean().to_numpy(float)
            estimate = float(exp_means.mean())
            ci = _bootstrap_means(exp_means,
                                   np.random.default_rng(settings.seed + 8000 + len(rows)),
                                   settings.bootstraps)
            rows.append(_row("Figure 5C", CENTER_NAMES[center], f"Gating F1: {label}",
                             len(group), len(exp_means), f"Mean F1 {estimate:.3f}",
                             ci=ci, notes="Experiment-weighted mean; reference: manual gates; "
                                           "95% experiment-cluster bootstrap CI"))

    # Apply EXACTLY the fixed Figure 5 panel-C median-IgG-ratio thresholds.
    role = igg["role"].fillna("").astype(str).str.strip().str.upper()
    role = role.str.replace(r"[\s_-]+", "", regex=True)
    controls = {"NC", "PC", "NEGATIVE", "POSITIVE", "NEGATIVECONTROL", "POSITIVECONTROL"}
    if igg["role"].isna().any():
        raise ValueError("FCXM IgG role contains missing entries")
    igg = igg.loc[~role.isin(controls)].copy()
    _unique(igg, ["dataset", "experiment", "sample", "cell_type"], "Figure 5 ratios")
    igg["manual_ratio"] = _numeric(igg["igg_median_ratio_ground_truth"], "manual IgG ratio")
    igg["auto_ratio"] = _numeric(igg["igg_median_ratio_predicted"], "automated IgG ratio")
    for center in ("Frankfurt", "Ulm"):
        for cell_type in ("T_cells", "B_cells"):
            all_rows = igg.loc[igg["dataset"].eq(center) &
                               igg["cell_type"].eq(cell_type)].copy()
            if all_rows.empty:
                raise ValueError(f"Missing IgG classification data {center}/{cell_type}")
            all_n = len(all_rows)
            valid = np.isfinite(all_rows["manual_ratio"]) & np.isfinite(all_rows["auto_ratio"])
            group = all_rows.loc[valid].copy()
            if group.empty:
                raise ValueError(f"No evaluable IgG median ratios for {center}/{cell_type}")
            cutoff = IGG_CUTOFFS[center][cell_type]
            group["manual_positive"] = group["manual_ratio"] >= cutoff
            group["automated_positive"] = group["auto_ratio"] >= cutoff
            group["cluster"] = group["dataset"].astype(str) + "|" + group["experiment"].astype(str)
            rows.extend(_binary_rows("Figure 5C", CENTER_NAMES[center],
                                     f"{cell_type.replace('_', ' ')} IgG median ratio (cutoff {cutoff:g})",
                                     group, "manual_positive", "automated_positive", settings,
                                     10000 + len(rows),
                                     "Reference: manual-gated IgG ratio, same cutoff for both; "
                                     f"excluded {all_n - len(group)} missing/nonfinite ratio pairs; "
                                     "not an independent clinical reference"))
            qa[f"FCXM/{center}/{cell_type}"] = {
                "n_samples_total": all_n, "n_evaluable": len(group),
                "n_excluded_nonfinite": all_n - len(group),
                "n_experiments": group["experiment"].nunique(), "cutoff": cutoff,
            }
    qa["FCXM/PARC_selected"] = {"algorithm": chosen[0],
                                "algorithm_params_json": chosen[1]}
    return rows


def _publication_table(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Format the numeric audit records for publication.

    Parameters
    ----------
    rows : list[dict[str, Any]]
        Records to include in the table or summary.

    Returns
    -------
    pandas.DataFrame
        Table in the prescribed column order.
    """
    out = []
    for r in rows:
        ci = _fmt_ci(r.get("ci_lo"), r.get("ci_hi"), r.get("scale", "number"))
        family = r.get("family", "")
        out.append({
            "Panel": r["panel"],
            "Cohort": r["cohort"],
            "Comparison / endpoint": r["endpoint"],
            "N observations": r["n_observations"],
            "N independent clusters": r["n_clusters"],
            "Result": r["result"],
            "95% CI": ci,
            "Paired difference": r.get("delta", "") if family else "—",
            "P (two-sided)": _fmt_p(r.get("p", np.nan)) if family else "—",
            "P (Holm)": _fmt_p(r.get("_p_holm", np.nan)) if family else "—",
            "Interpretation / reference": r["notes"],
        })
    return pd.DataFrame(out, columns=COLUMNS)


def _excel(table: pd.DataFrame, destination: Path) -> None:
    """Write a formatted single-sheet Table S3 workbook.

    Parameters
    ----------
    table : pandas.DataFrame
        Formatted results ready to export.
    destination : Path
        Path of the output workbook.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    wb = Workbook()
    ws = wb.active
    ws.title = "Supplementary Table S3"
    ws.sheet_view.showGridLines = False
    ws.merge_cells("A1:K1")
    ws["A1"] = "Supplementary Table S3 | Statistical analysis of Figures 3–5"
    for row in ws["A1:K1"]:
        for cell in row:
            cell.fill = PatternFill("solid", fgColor="15324B")
    ws["A1"].font = Font(name="Aptos", size=14, bold=True, color="FFFFFF")
    ws["A1"].alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[1].height = 30

    ws.merge_cells("A2:K2")
    ws["A2"] = (
        "Center-specific estimates and paired segmentation tests; "
        "see interpretation notes for reference standards."
    )
    ws["A2"].font = Font(name="Aptos", size=10, italic=True, color="39566D")
    ws["A2"].alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[2].height = 24

    header_fill = PatternFill("solid", fgColor="DCE8F2")
    section_fill = PatternFill("solid", fgColor="EFF4F8")
    line = Side(style="hair", color="DEE7EF")
    for j, header in enumerate(table.columns, start=1):
        cell = ws.cell(row=4, column=j, value=str(header))
        cell.fill = header_fill
        cell.font = Font(name="Aptos", size=10, bold=True, color="123047")
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        cell.border = Border(bottom=Side(style="thin", color="A5B9C9"))
    ws.row_dimensions[4].height = 30

    previous_panel = None
    for i, row in enumerate(table.itertuples(index=False, name=None), start=5):
        panel = row[0]
        new_section = i == 5 or panel != previous_panel
        previous_panel = panel
        ws.row_dimensions[i].height = 34 if new_section else 26
        for j, raw_value in enumerate(row, start=1):
            if pd.isna(raw_value):
                value = None
            elif isinstance(raw_value, np.generic):
                value = raw_value.item()
            else:
                value = raw_value
            cell = ws.cell(row=i, column=j, value=value)
            cell.font = Font(name="Aptos", size=9, color="1F2937")
            cell.alignment = Alignment(vertical="center", wrap_text=j in (3, 6, 11))
            cell.border = Border(bottom=line)
            if new_section:
                cell.fill = section_fill
                if j == 1:
                    cell.font = Font(name="Aptos", size=9, color="123047", bold=True)
            if j in (4, 5):
                cell.number_format = "#,##0"
                cell.alignment = Alignment(horizontal="center", vertical="center")

    widths = {
        "A": 15, "B": 23, "C": 42, "D": 15, "E": 20,
        "F": 38, "G": 18, "H": 19, "I": 16, "J": 14, "K": 55,
    }
    for column, width in widths.items():
        ws.column_dimensions[column].width = width
    ws.freeze_panes = "A5"
    if len(table):
        ws.auto_filter.ref = f"A4:K{len(table)+4}"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.print_title_rows = "1:4"
    destination.parent.mkdir(parents=True, exist_ok=True)
    wb.save(destination)


def run(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build Table S3, adjust p-values and write the table and audit files.

    Parameters
    ----------
    settings : Settings
        Input paths, calculation options and output settings.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame, dict[str, Any]]
        Formatted table, numeric audit frame and quality checks. CSV and JSON files
        are always written; Excel is optional.
    """
    root = Path(settings.results_dir)
    output = Path(settings.output_dir) if settings.output_dir is not None else root
    output.mkdir(parents=True, exist_ok=True)
    qa: dict[str, Any] = {
        "settings": {"seed": settings.seed, "bootstraps": settings.bootstraps,
                     "permutations": settings.permutations,
                     "primary_only": settings.primary_only},
        "input_dir": str(root.resolve()),
        "statistical_unit": "Figure 3: source image; Figures 4–5: experiment",
        "cautions": [
            "Reference medians/manual gates are not independent biological ground truth.",
            "Correction rates condition on preselected AlloViewer–human discordance.",
            "The two Figure 3 primary p-values form a Holm correction family; "
            "secondary segmentation metrics are a separate family.",
            "CI methods differ: Figure 3 and gating F1 are equal-cluster estimates; "
            "binary agreement uses pooled counts with cluster resampling.",
        ],
    }
    rows = []
    rows.extend(figure3_statistics(root, settings, qa))
    rows.extend(figure4_statistics(root, settings, qa))
    rows.extend(figure5_statistics(root, settings, qa))
    _holm(rows)
    table = _publication_table(rows)
    numeric_audit = pd.DataFrame(rows)
    table.to_csv(output / "Supplementary_Table_S3.csv", index=False)
    numeric_audit.to_csv(output / "Supplementary_Table_S3_numeric_audit.csv", index=False)
    with (output / "Supplementary_Table_S3_QA.json").open("w", encoding="utf-8") as handle:
        json.dump(qa, handle, indent=2, ensure_ascii=False)
    if not settings.csv_only:
        _excel(table, output / "Supplementary_Table_S3.xlsx")
    print(f"Supplementary Table S3: {len(table)} rows written to {output}")
    return table, numeric_audit, qa


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and generate Supplementary Table S3.

    Parameters
    ----------
    argv : list[str] | None, optional
        Arguments excluding the program name. None reads the process command line.
        Default is ``None``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("./results"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--bootstraps", type=int, default=5000)
    parser.add_argument("--permutations", type=int, default=19999)
    parser.add_argument("--seed", type=int, default=187)
    parser.add_argument("--primary-only", action="store_true", help="Test only center F1 for Figure 3")
    parser.add_argument("--csv-only", action="store_true", help="Skip optional Excel export")
    args = parser.parse_args(argv)
    run(Settings(results_dir=args.results_dir, output_dir=args.output_dir,
                 bootstraps=args.bootstraps, permutations=args.permutations,
                 seed=args.seed, primary_only=args.primary_only,
                 csv_only=args.csv_only))


if __name__ == "__main__":
    main()

