"""Generate Supplementary Table S1: datasets used in the AlloViewer revision.

Usage from the repository root:

    from alloviewer.dev.validation.dataset_stats import Settings, run
    rows, qa = run(Settings(results_dir='./results', h5_dir='./image_datasets'))

Or:

    python -m alloviewer.dev.validation.dataset_stats \
        --results-dir ./results --h5-dir ./image_datasets

Output: Supplementary_Table_S1.xlsx (one worksheet), .csv, and _QA.json.
Only existing source files are counted; missing data are left blank and flagged.
Nothing from the old ImageJ/NCISP comparisons is included.

NOTES ON THE STATISTICAL UNITS
- Simulated H5: first dimension of /imgs = independent simulated scenes,
  not necessarily the total number of tiles stored within a scene.
- Human annotation: source_image_key = real source image; repeated annotators,
  methods, and tiles are not counted as new source images.
- CDC: site/Folder/well/image_name = scored microscopy image; Folder = assay.
- FCXM: dataset/experiment/file_name = one unique FCS file; several gate
  metrics or model sweep settings do not create new files.
- Default train split follows training.py: train_pct=.9, val_pct=.1, maximum
  700 held-out internal validation scenes; verify the actual run settings.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCORES = {1, 2, 4, 6, 8}
CDC_EXCLUDED_FRANKFURT = "RUN_063F11D2D1DD"
CDC_EXCLUDED_BERLIN = {"20260811_01_+DTT", "20260811_02_+DTT"}
METHODS = {"UNet", "Cellpose"}

HEADERS = [
    "Dataset", "Role", "Center", "Assay / material", "Experiments",
    "Images / FCS files", "Tiles evaluated", "Selection and source",
]


@dataclass(frozen=True)
class Settings:
    """Choose input files, split rules and flow settings for Supplementary Table S1.

    Attributes
    ----------
    results_dir : str, optional
        Directory containing the validation CSV files. Default is ``'./results'``.
    h5_dir : str, optional
        Directory containing simulated image datasets. Default is
        ``'./image_datasets'``.
    output_dir : str | None, optional
        Destination for the supplementary table and audit files. Use the results
        directory when omitted. Default is ``None``.
    train_pct : float, optional
        Fraction of scenes allocated to training before applying the validation cap.
        Default is ``0.9``.
    val_pct : float | None, optional
        Internal validation fraction; None uses the complement of the training
        fraction. Default is ``None``.
    internal_val_cap : int, optional
        Maximum number of internal validation samples. Default is ``700``.
    training_seed : int, optional
        Training split seed recorded for reporting. Default is ``187``.
    training_h5 : str, optional
        Training dataset filename. Default is ``'tiles_train.h5'``.
    validation_h5 : str, optional
        Validation dataset filename. Default is ``'tiles_val.h5'``.
    comparison_h5 : str, optional
        Ground-truth dataset used for the simulated comparison. Default is
        ``'fullres_ground_truth.h5'``.
    illustration_h5 : str, optional
        Dataset used for illustration examples. Default is ``'tiles_test.h5'``.
    flow_algorithm : str, optional
        Algorithm name matched without regard to case. Default is ``'parc'``.
    flow_resolution_parameter : float, optional
        Required numeric resolution for the flow algorithm. Default is ``1.0``.
    strict : bool, optional
        Treat audit warnings as errors. Default is ``False``.
    """
    results_dir: str = "./results"
    h5_dir: str = "./image_datasets"
    output_dir: str | None = None
    train_pct: float = 0.90
    val_pct: float | None = None
    internal_val_cap: int = 700
    training_seed: int = 187
    training_h5: str = "tiles_train.h5"
    validation_h5: str = "tiles_val.h5"
    # Full-resolution, independent comparison GT for Figure 3E / S8.
    comparison_h5: str = "fullres_ground_truth.h5"
    illustration_h5: str = "tiles_test.h5"
    flow_algorithm: str = "parc"
    flow_resolution_parameter: float = 1.0
    strict: bool = False  # If True, error for any missing required dataset.


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Read CSV records using the first row as field names.

    Parameters
    ----------
    path : Path
        Input file to inspect.

    Returns
    -------
    list[dict[str, str]]
        List of string mappings, empty if the file is absent.
    """
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _nonempty(value: Any) -> str:
    """Strip surrounding whitespace from a source field.

    Parameters
    ----------
    value : Any
        Raw field value, possibly missing.

    Returns
    -------
    str
        Trimmed text, or the empty string for None.
    """
    return "" if value is None else str(value).strip()


def _int_score(value: Any) -> int | None:
    """Parse an integral well score from a source field.

    Parameters
    ----------
    value : Any
        Raw field value, possibly missing.

    Returns
    -------
    int | None
        One of 1, 2, 4, 6 or 8, or None for an unrecognized score.
    """
    try:
        x = float(value)
        n = int(x)
        return n if x == n and n in SCORES else None
    except (ValueError, TypeError, OverflowError):
        return None


def _h5_count(path: Path) -> int | None:
    """Read the leading dimension of the HDF5 image dataset.

    Parameters
    ----------
    path : Path
        Input file to inspect.

    Returns
    -------
    int | None
        Number of entries in /imgs, or None for a missing file.

    Raises
    ------
    ImportError
        An existing input needs h5py but the package cannot be imported.
    KeyError
        The file lacks the imgs dataset.
    """
    if not path.is_file():
        return None
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Install h5py to count source HDF5 datasets") from exc
    with h5py.File(path, "r") as handle:
        if "imgs" not in handle:
            raise KeyError(f"{path} has no /imgs dataset")
        return int(handle["imgs"].shape[0])


def _record(
    name: str, role: str, center: str, material: str,
    experiments: int | None, images: int | None, tiles: int | None,
    note: str,
) -> dict[str, Any]:
    """Arrange a dataset description in Table S1 column order.

    Parameters
    ----------
    name : str
        Label identifying the dataset or field.
    role : str
        Use of the dataset in the study.
    center : str
        Site or source of the material.
    material : str
        Type of sample or image.
    experiments : int | None
        Number of distinct experiments, if known.
    images : int | None
        Number of images, scenes or files, if known.
    tiles : int | None
        Number of distinct tiles, if known.
    note : str
        Context for interpreting the counts.

    Returns
    -------
    dict[str, Any]
        Header names mapped to their values, including any missing counts.
    """
    return dict(zip(HEADERS, (name, role, center, material,
                              experiments, images, tiles, note), strict=False))


def _split_counts(n: int, config: Settings) -> tuple[int, int, int]:
    """Calculate split sizes using the loader's validation cap.

    Parameters
    ----------
    n : int
        Total number of available scenes.
    config : Settings
        Training fraction, validation fraction and cap.

    Returns
    -------
    tuple[int, int, int]
        Training, internal validation and unused counts, in that order.

    Raises
    ------
    ValueError
        The training or validation fraction is outside the open interval (0, 1).
    """
    if not (0 < config.train_pct < 1):
        raise ValueError("train_pct must be between 0 and 1")
    val_pct = config.val_pct if config.val_pct is not None else 1 - config.train_pct
    if not (0 < val_pct < 1):
        raise ValueError("val_pct must be between 0 and 1")
    train_len = config.train_pct * n
    val_len = val_pct * n
    if val_len > config.internal_val_cap:
        val_len = config.internal_val_cap
        train_len = n - config.internal_val_cap
    nv = min(int(val_len), n)
    nt = min(int(train_len), max(0, n - nv))
    if nt + nv > n:
        nv = min(nv, n - nt)
    return nt, nv, n - nt - nv


def _simulated_counts(rows: list[dict], id_col: str,
                      *, filter_fn=None, tile_col: str = "tile_idx") -> tuple[int | None, int | None]:
    """Count distinct scenes and scene–tile pairs after filtering.

    Parameters
    ----------
    rows : list[dict]
        Source records in CSV column order.
    id_col : str
        Column holding the source scene identifier.
    filter_fn : callable or None, optional
        Optional predicate that accepts a row for counting. Default is ``None``.
    tile_col : str, optional
        Column holding the tile index within a scene. Default is ``'tile_idx'``.

    Returns
    -------
    tuple[int | None, int | None]
        Scene and tile counts. Missing counts are None; tile IDs -1 and nan do not
        count.
    """
    if not rows:
        return None, None
    observed = [r for r in rows if (filter_fn is None or filter_fn(r)) and _nonempty(r.get(id_col))]
    if not observed:
        return None, None
    scenes = {r[id_col].strip() for r in observed}
    tiles = {(r[id_col].strip(), _nonempty(r.get(tile_col))) for r in observed
             if _nonempty(r.get(tile_col)) and _nonempty(r.get(tile_col)) not in ("-1", "nan")}
    return len(scenes), len(tiles) if tiles else None


def _figure3_real_counts(path: Path) -> dict[str, dict[str, int]]:
    """Count real images with paired UNet and Cellpose-SAM results.

    Parameters
    ----------
    path : Path
        Input file to inspect.

    Returns
    -------
    dict[str, dict[str, int]]
        Counts grouped by center; an empty mapping for missing or empty data.

    Raises
    ------
    ValueError
        Required comparison columns are missing.
    """
    data = _read_csv(path)
    if not data:
        return {}
    required = {"level", "status", "source_image_key", "human_annotator", "method"}
    if not required.issubset(data[0]):
        raise ValueError(f"{path}: missing columns {sorted(required - set(data[0]))}")

    # Paired per-annotator image rows as in load_figure_s7_real_metrics.
    image_methods: dict[tuple[str, str], set[str]] = defaultdict(set)
    image_center: dict[str, str] = {}
    for r in data:
        if _nonempty(r.get("level")).lower() != "image" or _nonempty(r.get("status")).lower() != "ok":
            continue
        if r.get("unet_mode") and r["unet_mode"] != "small":
            continue
        method = "UNet" if r["method"] == "AlloViewer_UNet" else r["method"]
        if method not in METHODS:
            continue
        source = _nonempty(r["source_image_key"])
        annotator = _nonempty(r["human_annotator"])
        if not source or not annotator:
            continue
        image_methods[(source, annotator)].add(method)
        center = _nonempty(r.get("center"))
        if not center:
            source_low = source.lower()
            center = "Frankfurt" if any(z in source_low for z in ("frankfurt", "fra/")) else (
                "Berlin" if any(z in source_low for z in ("berlin", "ber/")) else "Unspecified")
        image_center[source] = center

    matched = {key[0] for key, methods in image_methods.items() if METHODS.issubset(methods)}
    tile_pairs: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for r in data:
        if _nonempty(r.get("level")).lower() != "tile" or _nonempty(r.get("status")).lower() != "ok":
            continue
        if r.get("unet_mode") and r["unet_mode"] != "small":
            continue
        source = _nonempty(r.get("source_image_key"))
        if source not in matched:
            continue
        method = "UNet" if r["method"] == "AlloViewer_UNet" else r["method"]
        if method in METHODS:
            tile_pairs[(source, _nonempty(r.get("image_name")), _nonempty(r.get("human_annotator")))].add(method)

    out: dict[str, dict[str, int]] = {}
    for center in sorted(set(image_center[s] for s in matched)):
        images = {s for s in matched if image_center[s] == center}
        tiles = {(source, tile) for (source, tile, _), methods in tile_pairs.items()
                 if source in images and METHODS.issubset(methods) and tile}
        # Count assays ONLY if all source keys contain site/assay/image.
        assays = {s.split("/")[1] for s in images if len(s.split("/")) >= 3}
        n_experiments = len(assays) if all(len(s.split("/")) >= 3 for s in images) else None
        out[center] = {"images": len(images), "tiles": len(tiles),
                       "experiments": n_experiments}
    return out


def _figure4_counts(root: Path) -> tuple[dict[str, dict[str, int]], str]:
    """Count scoring images by center, preferring the prepared Figure 4 file.

    Parameters
    ----------
    root : Path
        Directory containing the input CSV files.

    Returns
    -------
    tuple[dict[str, dict[str, int]], str]
        Image and experiment counts by site, followed by a source or missing-input
        description.
    """
    prepared_path = root / "figure4_all_scoring_images.csv"
    rows = _read_csv(prepared_path)
    if rows:
        for col in ("site", "Folder", "well", "image_name"):
            if col not in rows[0]:
                raise ValueError(f"{prepared_path} missing {col}")
        selected = defaultdict(set)
        for r in rows:
            site, exp = _nonempty(r["site"]), _nonempty(r["Folder"])
            if site not in ("Frankfurt", "Berlin"):
                continue
            if site == "Frankfurt" and exp == CDC_EXCLUDED_FRANKFURT:
                continue
            if site == "Berlin" and exp in CDC_EXCLUDED_BERLIN:
                continue
            # prepared file was already filtered to 3 valid humans + UNet.
            selected[site].add((exp, _nonempty(r["well"]), _nonempty(r["image_name"])))
        return {site: {"images": len(v), "experiments": len({x[0] for x in v})}
                for site, v in selected.items()}, prepared_path.name

    raw_path = root / "readout_scores_with_unet.csv"
    rows = _read_csv(raw_path)
    if not rows:
        return {}, "missing figure4_all_scoring_images.csv / readout_scores_with_unet.csv"
    required = {"site", "Folder", "well", "image_name", "Annotator", "score", "n_rois", "frac_pos"}
    if not required.issubset(rows[0]):
        raise ValueError(f"{raw_path}: missing {sorted(required - set(rows[0]))}")
    groups: dict[tuple[str, str, str, str], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        site, exp = _nonempty(r["site"]), _nonempty(r["Folder"])
        if site not in ("Frankfurt", "Berlin") or (site == "Frankfurt" and exp == CDC_EXCLUDED_FRANKFURT) or (site == "Berlin" and exp in CDC_EXCLUDED_BERLIN):
            continue
        key = (site, exp, _nonempty(r["well"]), _nonempty(r["image_name"]))
        groups[key][_nonempty(r["Annotator"]).lower()].append(r)
    selected: dict[str, set] = defaultdict(set)
    for (site, exp, well, image_name), annotators in groups.items():
        wanted = {"1", "2", "3", "unet"}
        if not wanted.issubset(annotators):
            continue
        valid = True
        human_unet: dict[str, int] = {}
        for annotator in wanted:
            values = {_int_score(r.get("score")) for r in annotators[annotator]}
            if None in values or len(values) != 1:
                valid = False
                break
            human_unet[annotator] = next(iter(values))
        if not valid:
            continue
        unet_measurements = {(r.get("n_rois"), r.get("frac_pos")) for r in annotators["unet"]}
        if len(unet_measurements) != 1:
            continue
        try:
            n_cells, fraction = next(iter(unet_measurements))
            n_cells, fraction = float(n_cells), float(fraction)
            if n_cells < 1 or n_cells != round(n_cells) or not 0 <= fraction <= 100:
                continue
            positives = fraction * n_cells / 100
            if abs(positives - round(positives)) > 1e-5:
                continue
            computed = 1 if fraction <= 10 else 2 if fraction <= 20 else 4 if fraction <= 50 else 6 if fraction <= 80 else 8
            if computed != human_unet["unet"]:
                continue
        except (ValueError, TypeError, OverflowError):
            continue
        selected[site].add((exp, well, image_name))
    return {site: {"images": len(v), "experiments": len({x[0] for x in v})}
            for site, v in selected.items()}, raw_path.name + " (filtered as Figure 4)"


def _is_default_flow_setting(row: dict[str, str], cfg: Settings) -> bool:
    """Match a flow result to the configured algorithm and resolution.

    Parameters
    ----------
    row : dict[str, str]
        Flow result containing the algorithm and parameter JSON.
    cfg : Settings
        Dataset paths, selection rules and count checks.

    Returns
    -------
    bool
        True if both the name and numeric resolution match.
    """
    if _nonempty(row.get("algorithm")).lower() != cfg.flow_algorithm.lower():
        return False
    try:
        params = json.loads(row.get("algorithm_params_json") or "{}")
        return float(params.get("resolution_parameter", float("nan"))) == float(cfg.flow_resolution_parameter)
    except (TypeError, ValueError, json.JSONDecodeError):
        return False


def _figure5_counts(root: Path, cfg: Settings) -> tuple[dict[str, dict[str, int]], str]:
    """Count distinct flow files using the edge-exclusion gate.

    Parameters
    ----------
    root : Path
        Directory containing the input CSV files.
    cfg : Settings
        Dataset paths, selection rules and count checks.

    Returns
    -------
    tuple[dict[str, dict[str, int]], str]
        Experiment and file counts by study group and a description of their source.
        The images field counts files.

    Raises
    ------
    ValueError
        Required gate or experiment identifiers are missing.
    """
    path = root / "flow_validation_metrics_long.csv"
    rows = _read_csv(path)
    if not rows:
        return {}, "missing flow_validation_metrics_long.csv"
    required = {"dataset", "experiment", "file_name", "gate", "algorithm", "algorithm_params_json"}
    if not required.issubset(rows[0]):
        raise ValueError(f"{path}: missing {sorted(required - set(rows[0]))}")
    files: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for r in rows:
        if not _is_default_flow_setting(r, cfg):
            continue
        center, exp, file_name = (_nonempty(r.get(c)) for c in ("dataset", "experiment", "file_name"))
        if center not in ("Ulm", "Frankfurt") or not exp or not file_name:
            continue
        # All files in the original metrics contain the edge-exclusion gate.
        if _nonempty(r.get("gate")) != "edge_exclusion":
            continue
        if center == "Frankfurt" and exp in {"exp_17", "exp_18"}:
            continue
        role = "Ulm development" if center == "Ulm" and exp in {"exp1", "exp2", "exp3", "exp4"} else (
            "Ulm validation" if center == "Ulm" else "Frankfurt validation")
        files[role].add((exp, file_name))
    return {role: {"images": len(values), "experiments": len({x[0] for x in values})}
            for role, values in files.items()}, path.name + f" ({cfg.flow_algorithm} resolution={cfg.flow_resolution_parameter:g})"


def build_table(cfg: Settings) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect cohort sizes and compare them with the reported totals.

    Parameters
    ----------
    cfg : Settings
        Dataset paths, selection rules and count checks.

    Returns
    -------
    tuple[list[dict[str, Any]], dict[str, Any]]
        Table S1 records and a separate audit of sources, counts and warnings.
    """
    results, h5_dir = Path(cfg.results_dir), Path(cfg.h5_dir)
    qa: dict[str, Any] = {"inputs": {}, "warnings": [], "caveats": [
        "Counts of distinct HDF5 files do not establish non-overlap of simulated seeds or rendered scenes.",
        "Internal train/validation counts reproduce the supplied training.py defaults; verify actual training-run settings.",
        "FCXM development and validation experiments are reported separately; confirm the paper's stated Ulm experiment totals.",
    ], "settings": {
        "train_pct": cfg.train_pct, "val_pct": cfg.val_pct, "validation_cap": cfg.internal_val_cap,
        "seed": cfg.training_seed, "flow_algorithm": cfg.flow_algorithm,
        "flow_resolution_parameter": cfg.flow_resolution_parameter,
    }}
    rows: list[dict[str, Any]] = []

    train_path = h5_dir / cfg.training_h5
    n = _h5_count(train_path)
    qa["inputs"]["training_h5"] = {"path": str(train_path), "scenes": n}
    if n is not None:
        nt, nv, unused = _split_counts(n, cfg)
        split_note = (f"Default internal split of {cfg.training_h5}; seeded random indices "
                      f"(seed {cfg.training_seed}); verify the actual run configuration")
        rows.append(_record("Synthetic UNet training", "Model training", "Simulated", "CDC microscopy", None, nt, None, split_note))
        rows.append(_record("Synthetic UNet internal validation", "Checkpoint monitoring", "Simulated", "CDC microscopy", None, nv, None, split_note))
        if unused:
            qa["warnings"].append(f"Training H5 includes {unused} records outside train/internal validation split")
    else:
        rows.append(_record("Synthetic UNet training", "Model training", "Simulated", "CDC microscopy", None, None, None, f"NOT VERIFIED: {cfg.training_h5} missing"))
        rows.append(_record("Synthetic UNet internal validation", "Checkpoint monitoring", "Simulated", "CDC microscopy", None, None, None, f"NOT VERIFIED: {cfg.training_h5} missing"))
        qa["warnings"].append(f"Missing {train_path}: cannot verify training/internal validation sizes")

    # Additional model-establishment preprocessing variants. The training
    # comparison included padded/resized and cropped/resized datasets as well
    # as the final tiles mode. Discover actual H5 files, never invent counts.
    for variant in ("pad_resize", "crop_well_resize"):
        for split in ("train", "val", "test"):
            name = f"{variant}_{split}.h5"
            source_path = h5_dir / name
            total = _h5_count(source_path)
            if total is None:
                continue
            qa["inputs"][f"{variant}_{split}"] = {"path": str(source_path), "scenes": total}
            if split == "train":
                n_train, n_val, unused = _split_counts(total, cfg)
                rows.append(_record(f"Synthetic {variant} training", "Alternative UNet preprocessing — training",
                                    "Simulated", "CDC microscopy", None, n_train, None,
                                    f"{name}; internal split from training.py defaults; not additional independent images"))
                rows.append(_record(f"Synthetic {variant} internal validation", "Alternative UNet preprocessing — model selection",
                                    "Simulated", "CDC microscopy", None, n_val, None,
                                    f"{name}; internal split from training.py defaults"))
                if unused:
                    qa["warnings"].append(f"{name}: {unused} records outside train/internal validation split")
            elif split == "val":
                metric_path = results / f"training_val_small_{variant}_inst_seg.csv"
                evaluated = _read_csv(metric_path)
                _, tiles = _simulated_counts(
                    evaluated, "sample_idx", filter_fn=lambda r: _nonempty(r.get("metric_level")).lower() == "tile")
                rows.append(_record(f"Synthetic {variant} validation", "Alternative preprocessing validation",
                                    "Simulated", "CDC microscopy", None, total, tiles,
                                    f"{name}; results in {metric_path.name} if available"))
            else:
                rows.append(_record(f"Synthetic {variant} test set", "Supplementary dataset / visualization",
                                    "Simulated", "CDC microscopy", None, total, None,
                                    f"{name}; confirm whether used for quantitative testing"))

    background_path = h5_dir / "background_dataset.h5"
    if background_path.exists():
        n_background = _h5_count(background_path)
        rows.append(_record("Training background assets", "Model-development augmentation",
                            "Real/simulated", "Background imagery", None, n_background, None,
                            "background_dataset.h5; not an independent test cohort"))
        qa["inputs"]["training_backgrounds"] = {"path": str(background_path), "records": n_background}

    validation_path = h5_dir / cfg.validation_h5
    n_validation = _h5_count(validation_path)
    val_metrics = _read_csv(results / "training_val_small_tiles_inst_seg.csv")
    observed_val, n_val_tiles = _simulated_counts(
        val_metrics, "sample_idx", filter_fn=lambda r:
        _nonempty(r.get("metric_level")).lower() == "tile" and
        _nonempty(r.get("dataset_mode")).lower() in ("tiles", "tiling") and
        (not r.get("segmentation_method") or r["segmentation_method"] == "inst_seg"))
    rows.append(_record(
        "Synthetic UNet validation", "Held-out segmentation evaluation (Fig. 3C)",
        "Simulated", "CDC microscopy", None, n_validation if n_validation is not None else observed_val,
        n_val_tiles, f"{cfg.validation_h5}; evaluated tiles: training_val_small_tiles_inst_seg.csv"))
    qa["inputs"]["validation_h5"] = {"path": str(validation_path), "scenes": n_validation,
                                        "evaluated_scenes": observed_val, "evaluated_tiles": n_val_tiles}
    if n_validation is None and observed_val is None:
        qa["warnings"].append("Missing simulated Figure 3C validation H5 and metric CSV")

    compare_path = h5_dir / cfg.comparison_h5
    n_compare = _h5_count(compare_path)
    comparison_metrics = _read_csv(results / "testing_val_CPIJ_small_inst_seg.csv")
    # Image-scope rows are unique per simulated scene/method; only paired UNet/Cellpose-SAM are included.
    compare_methods: dict[str, set[str]] = defaultdict(set)
    compare_tile_pairs: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in comparison_metrics:
        method = _nonempty(r.get("method"))
        if method == "AlloViewer_UNet": method = "UNet"
        if method not in METHODS or (r.get("unet_mode") and r["unet_mode"] != "small"):
            continue
        key = _nonempty(r.get("sample_idx"))
        if not key:
            continue
        if _nonempty(r.get("metric_level")).lower() == "image":
            compare_methods[key].add(method)
        elif _nonempty(r.get("metric_level")).lower() == "tile":
            compare_tile_pairs[(key, _nonempty(r.get("tile_idx")))].add(method)
    paired_scenes = {s for s, methods in compare_methods.items() if METHODS.issubset(methods)}
    paired_tiles = {k for k, methods in compare_tile_pairs.items() if METHODS.issubset(methods)}
    rows.append(_record(
        "Synthetic CellPose-SAM benchmark", "Independent model comparison (Fig. 3E; S8)",
        "Simulated", "CDC microscopy", None,
        n_compare if n_compare is not None else (len(paired_scenes) or None),
        len(paired_tiles) or None,
        f"{cfg.comparison_h5}; paired UNet/Cellpose-SAM instances from testing_val_CPIJ_small_inst_seg.csv"))
    qa["inputs"]["comparison_h5"] = {"path": str(compare_path), "scenes": n_compare,
                                        "paired_scored_scenes": len(paired_scenes),
                                        "paired_scored_tiles": len(paired_tiles)}
    if n_compare is None and not paired_scenes:
        qa["warnings"].append("Missing simulated CellPose-SAM benchmark H5 and matching metrics")

    # Include the additional synthetic test file only when it exists; this is
    # visualization input for Figure S6, NOT necessarily an independent evaluation.
    illustration_path = h5_dir / cfg.illustration_h5
    n_illustration = _h5_count(illustration_path)
    if n_illustration is not None:
        rows.append(_record("Synthetic visualization examples", "Figure S6 illustration", "Simulated",
                            "CDC microscopy", None, n_illustration, None,
                            f"{cfg.illustration_h5}; not counted as an independent performance cohort"))
    qa["inputs"]["illustration_h5"] = {"path": str(illustration_path), "scenes": n_illustration}

    real_path = results / "manual_segmentation_comparison_v2.csv"
    real_counts = _figure3_real_counts(real_path)
    qa["inputs"]["human_annotations"] = {"path": str(real_path), "counts": real_counts}
    for center in ("Frankfurt", "Berlin", "Unspecified"):
        if center not in real_counts:
            continue
        c = real_counts[center]
        label = f"Real cell annotations — {center}" if center != "Unspecified" else "Real cell annotations — center not recorded"
        rows.append(_record(label, "Independent manual segmentation reference (Fig. 3D; S7)",
                            center, "CDC microscopy", c["experiments"], c["images"], c["tiles"],
                            f"{real_path.name}; paired UNet and CellPose-SAM; n is unique source images"))
    if not real_counts:
        rows.append(_record("Real cell annotations", "Independent manual segmentation reference (Fig. 3D; S7)",
                            "Frankfurt and Berlin", "CDC microscopy", None, None, None,
                            f"NOT VERIFIED: {real_path.name} unavailable or no matched annotations"))
        qa["warnings"].append(f"Missing or unusable {real_path}")

    scoring, source = _figure4_counts(results)
    qa["inputs"]["cdc_scores"] = {"source": source, "centers": scoring}
    for center in ("Frankfurt", "Berlin"):
        c = scoring.get(center, {})
        rows.append(_record(f"CDC expert scoring — {center}",
                            "Three-annotator scoring + automated comparison (Fig. 4C/D)",
                            "Center 1 (Frankfurt)" if center == "Frankfurt" else "Center 2 (Berlin)",
                            "CDC microscopy", c.get("experiments"), c.get("images"), None,
                            f"{source}; exclude Frankfurt duplicate, Berlin +DTT, invalid scores (0/11)"))
        if not c:
            qa["warnings"].append(f"Missing eligible Figure 4 image rows for {center}")

    flow, flow_source = _figure5_counts(results, cfg)
    qa["inputs"]["fcxm"] = {"source": flow_source, "groups": flow}
    for name, center, role in (
        ("Ulm development", "Center 3 (Ulm)", "Method development"),
        ("Ulm validation", "Center 3 (Ulm)", "FCXM independent validation (Fig. 5C)"),
        ("Frankfurt validation", "Center 1 (Frankfurt)", "FCXM independent validation (Fig. 5C)"),
    ):
        c = flow.get(name, {})
        rows.append(_record(f"FCXM — {name}", role, center, "FCXM FCS files",
                            c.get("experiments"), c.get("images"), None,
                            f"{flow_source}; one count per experiment/FCS file, not per gate"))
        if not c:
            qa["warnings"].append(f"Missing eligible Figure 5 FCS rows for {name}")

    # Reconciliation targets are taken from the current figure legends, not
    # substituted into the actual measured counts. A mismatch is a QA item.
    reported = {
        "CDC Frankfurt": {"images": 2278, "experiments": 38},
        "CDC Berlin": {"images": 480, "experiments": 8},
        "FCXM Frankfurt": {"files": 350, "experiments": 50},
        "FCXM Ulm total": {"files": 223, "experiments": 23},
    }
    observed = {
        "CDC Frankfurt": {"images": scoring.get("Frankfurt", {}).get("images"),
                          "experiments": scoring.get("Frankfurt", {}).get("experiments")},
        "CDC Berlin": {"images": scoring.get("Berlin", {}).get("images"),
                       "experiments": scoring.get("Berlin", {}).get("experiments")},
        "FCXM Frankfurt": {"files": flow.get("Frankfurt validation", {}).get("images"),
                           "experiments": flow.get("Frankfurt validation", {}).get("experiments")},
    }
    ulm_development = flow.get("Ulm development")
    ulm_validation = flow.get("Ulm validation")
    if ulm_development is not None and ulm_validation is not None:
        observed["FCXM Ulm total"] = {
            "files": ulm_development["images"] + ulm_validation["images"],
            "experiments": ulm_development["experiments"] + ulm_validation["experiments"],
        }
    qa["legend_reconciliation"] = {"reported": reported, "observed": observed}
    for key, expected in reported.items():
        values = observed.get(key, {})
        for measure, n_expected in expected.items():
            n_actual = values.get(measure)
            if n_actual is not None and n_actual != n_expected:
                qa["warnings"].append(
                    f"Figure legend discrepancy: {key}: {measure}={n_actual}, "
                    f"current legend says {n_expected}; verify cohorts and scope"
                )

    if cfg.strict and qa["warnings"]:
        raise ValueError("Incomplete dataset overview:\n" + "\n".join(qa["warnings"]))
    return rows, qa


def _export_excel(rows: list[dict[str, Any]], target: Path) -> None:
    """Write Table S1 as a formatted single-sheet Excel workbook.

    Parameters
    ----------
    rows : list[dict[str, Any]]
        Source records in CSV column order.
    target : Path
        Path of the output workbook.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    wb = Workbook()
    ws = wb.active
    ws.title = "Supplementary Table S1"
    ws.sheet_view.showGridLines = False

    ws.merge_cells("A1:H1")
    ws["A1"] = "Supplementary Table S1 | AlloViewer development and validation datasets"
    ws["A1"].fill = PatternFill("solid", fgColor="16324F")
    ws["A1"].font = Font(name="Aptos", size=13, bold=True, color="FFFFFF")
    ws["A1"].alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[1].height = 30
    # Merged cells must be styled individually for continuous background fill.
    for row in ws["A1:H1"]:
        for cell in row:
            cell.fill = PatternFill("solid", fgColor="16324F")

    ws.merge_cells("A2:H2")
    ws["A2"] = (
        "Counts are calculated from available source files. "
        "Blank values are not verified; see QA report."
    )
    ws["A2"].font = Font(name="Aptos", size=9, italic=True, color="4B5563")
    ws["A2"].alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[2].height = 23

    header_fill = PatternFill("solid", fgColor="E5EDF4")
    stripe_fill = PatternFill("solid", fgColor="F5F8FB")
    edge = Side(style="hair", color="DDE6EE")
    for j, header in enumerate(HEADERS, start=1):
        cell = ws.cell(row=4, column=j, value=header)
        cell.fill = header_fill
        cell.font = Font(name="Aptos", size=10, bold=True, color="16324F")
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        cell.border = Border(bottom=Side(style="thin", color="B6C7D5"))
    ws.row_dimensions[4].height = 30

    for i, record in enumerate(rows, start=5):
        ws.row_dimensions[i].height = 46
        for j, key in enumerate(HEADERS, start=1):
            value = record.get(key)
            if value == "":
                value = None
            cell = ws.cell(row=i, column=j, value=value)
            cell.font = Font(name="Aptos", size=9, color="1F2937")
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            cell.border = Border(bottom=edge)
            if (i - 5) % 2:
                cell.fill = stripe_fill
            if j in (5, 6, 7):
                cell.number_format = "#,##0"
                cell.alignment = Alignment(horizontal="center", vertical="center")

    for column, width in {
        "A": 31, "B": 37, "C": 24, "D": 18,
        "E": 13, "F": 17, "G": 16, "H": 64,
    }.items():
        ws.column_dimensions[column].width = width
    ws.freeze_panes = "A5"
    if rows:
        ws.auto_filter.ref = f"A4:H{len(rows)+4}"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.print_options.horizontalCentered = True
    ws.print_title_rows = "1:4"
    target.parent.mkdir(parents=True, exist_ok=True)
    wb.save(target)


def run(settings: Settings = Settings()) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Write the Table S1 workbook, CSV and quality checks to disk.

    Parameters
    ----------
    settings : Settings, optional
        Input paths, calculation options and output settings. Default is
        ``Settings()``.

    Returns
    -------
    tuple[list[dict[str, Any]], dict[str, Any]]
        Table records and the audit mapping also saved as JSON.
    """
    rows, qa = build_table(settings)
    destination = Path(settings.output_dir or settings.results_dir)
    destination.mkdir(parents=True, exist_ok=True)
    xlsx = destination / "Supplementary_Table_S1.xlsx"
    _export_excel(rows, xlsx)
    with (destination / "Supplementary_Table_S1.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADERS)
        writer.writeheader()
        writer.writerows(rows)
    with (destination / "Supplementary_Table_S1_QA.json").open("w", encoding="utf-8") as handle:
        json.dump(qa, handle, indent=2)
    print(f"Supplementary Table S1: {len(rows)} rows; {len(qa['warnings'])} QA warning(s)")
    print(f"Saved: {xlsx}")
    return rows, qa


def main() -> None:
    """Parse command-line options and export Supplementary Table S1."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="./results")
    parser.add_argument("--h5-dir", default="./image_datasets")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--training-h5", default="tiles_train.h5")
    parser.add_argument("--validation-h5", default="tiles_val.h5")
    parser.add_argument("--comparison-h5", default="fullres_ground_truth.h5")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    run(Settings(results_dir=args.results_dir, h5_dir=args.h5_dir,
                 output_dir=args.output_dir, training_h5=args.training_h5,
                 validation_h5=args.validation_h5, comparison_h5=args.comparison_h5,
                 strict=args.strict))


if __name__ == "__main__":
    main()

