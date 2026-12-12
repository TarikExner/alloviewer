"""Supplementary Figure S8: UNet vs Cellpose on simulated test images.

A: four metrics of final instance masks against stored H5 /inst ground truth.
B: representative RGB image; GT, UNet and Cellpose masks, boundaries, centers,
   and *instance-derived energy* (not a learned probability/energy head).

The energy image in each row is computed from its final instance segmentation
using the same distance-transform definition for all three methods.

PER_IMAGE: original full-resolution CPIJ scene scores.
PER_TILE: crops of reconstructed full-image predictions; overlapping tiles
          are not statistically independent.

Shared CSV loading and model inference live in figure_data_generation.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, SubplotSpec
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

from alloviewer.dev.figures import figure_config as cfg
from alloviewer.dev.figures import figure_utils as utils

from .figure_data_generation import (
    load_figure_s8_simulated_example,
    load_figure_s8_simulated_metrics,
    plot_segmentation_supplement_metric,
)

MetricLevel = Literal["PER_IMAGE", "PER_TILE"]
S8_METRICS = (
    ("pixel_iou", "Foreground IoU"),
    ("boundary_f1_tol_px", "Boundary F1"),
    ("F1_center_4px", "Center F1 (4 px)"),
    ("instance_f1_iou_0p5", "Instance F1 (IoU ≥ 0.5)"),
)

# Same dark-blue-to-red color scale for the binary and energy maps, matching
# the older supplementary illustration. Values are always displayed in [0, 1].
MAP_CMAP = "jet"


def prepare_figure_S8_data(
    validation_results_dir: str,
    model_output_dir: str,
    h5_path: str,
    *,
    metric_level: MetricLevel = "PER_IMAGE",
    unet_size: str = "small",
    seg_method: str = "inst_seg",
    img_index: int = 12,
    tile_idx: int = 7,
    model_file: str | None = None,
) -> dict[str, Any]:
    """Load simulated scores and reconstruct a matching example field.

    Parameters
    ----------
    validation_results_dir : str
        Directory containing the saved validation results.
    model_output_dir : str
        Directory containing the trained model checkpoints.
    h5_path : str
        Directory containing the simulated HDF5 datasets.
    metric_level : MetricLevel, optional
        Use PER_IMAGE for image-level records or PER_TILE for separate tiles. Default
        is ``'PER_IMAGE'``.
    unet_size : str, optional
        UNet checkpoint size to use. Default is ``'small'``.
    seg_method : str, optional
        Segmentation method identifier used for the comparison. Default is
        ``'inst_seg'``.
    img_index : int, optional
        Index of the simulated scene to illustrate. Default is ``12``.
    tile_idx : int, optional
        Index of the tile within the selected scene. Default is ``7``.
    model_file : str | None, optional
        UNet checkpoint filename. Default is ``None``.

    Returns
    -------
    dict[str, Any]
        Comparison metrics, example image and label maps, and evaluation level.
    """
    metrics, source = load_figure_s8_simulated_metrics(
        validation_results_dir,
        metrics=tuple(key for key, _ in S8_METRICS),
        metric_level=metric_level,
        unet_size=unet_size,
        seg_method=seg_method,
    )
    field = load_figure_s8_simulated_example(
        model_output_dir, h5_path, source,
        img_index=img_index, tile_idx=tile_idx,
        unet_size=unet_size, seg_method=seg_method, model_file=model_file,
    )
    return {"metrics": metrics, "field": field, "metric_level": metric_level}


def _instance_centers(labels: np.ndarray) -> np.ndarray:
    """Find the visible centroid of each nonzero instance.

    Parameters
    ----------
    labels : numpy.ndarray
        Two-dimensional instance labels with background zero.

    Returns
    -------
    numpy.ndarray
        Array of (y, x) coordinates with two columns.
    """
    yy, xx = np.nonzero(labels)
    if not len(yy):
        return np.empty((0, 2), dtype=float)
    _, compact = np.unique(labels[yy, xx], return_inverse=True)
    count = np.bincount(compact)
    return np.column_stack((
        np.bincount(compact, weights=yy) / count,
        np.bincount(compact, weights=xx) / count,
    ))


def make_energy_from_instances(instances: np.ndarray) -> np.ndarray:
    """Calculate distance-transform energy separately for each instance.

    Parameters
    ----------
    instances : numpy.ndarray
        Instance ID grid with zero for background.

    Returns
    -------
    numpy.ndarray
        Per-object normalized energy map on the original pixel grid.
    """

    instances = np.asarray(instances)
    energy = np.zeros(instances.shape, dtype=np.float32)

    if not np.any(instances):
        return energy

    # Process each instance separately.
    for instance_id, slices in enumerate(
        ndi.find_objects(instances), start=1
    ):
        if slices is None:
            continue

        instance_mask = instances[slices] == instance_id

        # Pad to ensure proper distance calculation at instance edges.
        padded = np.pad(
            instance_mask,
            1,
            mode="constant",
            constant_values=False,
        )

        dist = ndi.distance_transform_edt(padded)[1:-1, 1:-1]
        dist = dist.astype(np.float32)

        # Normalize each instance individually.
        peak = float(dist[instance_mask].max())

        if peak > 0:
            dist /= peak

        crop = energy[slices]
        crop[instance_mask] = dist[instance_mask]

    return energy


def _visual_map(labels: np.ndarray, kind: str) -> np.ndarray:
    """Derive a display layer from the final instance labels.

    Parameters
    ----------
    labels : numpy.ndarray
        Two-dimensional instance labels with background zero.
    kind : str
        Display layer: mask, boundary, centers or energy.

    Returns
    -------
    numpy.ndarray
        Mask, inner boundaries, centers or energy map.
    """
    labels = np.asarray(labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Expected a 2D integer instance-label map")
    if kind == "mask":
        return (labels > 0).astype(np.float32)
    if kind == "boundary":
        return find_boundaries(labels, mode="inner").astype(np.float32)
    if kind == "centers":
        out = np.zeros(labels.shape, dtype=np.float32)
        centers = np.rint(_instance_centers(labels)).astype(int)
        if len(centers):
            centers[:, 0] = np.clip(centers[:, 0], 0, labels.shape[0] - 1)
            centers[:, 1] = np.clip(centers[:, 1], 0, labels.shape[1] - 1)
            out[centers[:, 0], centers[:, 1]] = 1.0
            out = ndi.maximum_filter(out, size=3)
        return out
    if kind == "energy":
        return make_energy_from_instances(labels)
    raise ValueError(f"Unknown visual kind: {kind}")


def _image_with_inset(
    ax: Axes,
    array: np.ndarray,
    *,
    cmap: str | None,
    inset_center: tuple[int, int],
    inset_box_px: int,
) -> None:
    """Draw a field with an enlarged view around the requested center.

    Parameters
    ----------
    ax : Axes
        Axes on which to draw or position the panel label.
    array : numpy.ndarray
        Image or map to display.
    cmap : str | None
        Matplotlib colormap for scalar image data.
    inset_center : tuple[int, int]
        Center of the enlarged area in (row, column) pixels.
    inset_box_px : int
        Side length of the zoom region in pixels.
    """
    options: dict[str, Any] = {"interpolation": "nearest"}
    if cmap is not None:
        options.update({"cmap": cmap, "vmin": 0.0, "vmax": 1.0})
    ax.imshow(array, **options)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    h, w = array.shape[:2]
    cy, cx = inset_center
    width = min(inset_box_px, h, w)
    if width <= 0:
        raise ValueError("Cannot draw inset for empty array")
    y0 = max(0, min(h - width, int(cy - width // 2)))
    x0 = max(0, min(w - width, int(cx - width // 2)))
    ax.add_patch(Rectangle(
        (x0, y0), width, width, fill=False, edgecolor="red", linewidth=0.9
    ))
    inset = inset_axes(
        ax, width="48%", height="48%", loc="upper right", borderpad=0.15
    )
    inset.imshow(array[y0:y0 + width, x0:x0 + width], **options)
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_edgecolor("black")
        spine.set_linewidth(0.6)


def _generate_main_figure(
    figure_data: dict[str, Any],
    figure_output_dir: str,
    figure_name: str,
    *,
    inset_center: tuple[int, int] = (450, 150),
    inset_box_px: int = 96,
    max_strip_points: int | None = 400,
) -> None:
    """Plot simulated test metrics and the corresponding example label maps.

    Parameters
    ----------
    figure_data : dict[str, Any]
        Prepared input tables and image data for the figure.
    figure_output_dir : str
        Destination directory for the rendered figures.
    figure_name : str
        Output filename stem.
    inset_center : tuple[int, int], optional
        Center of the enlarged area in (row, column) pixels. Default is ``(450,
        150)``.
    inset_box_px : int, optional
        Side length of the zoom region in pixels. Default is ``96``.
    max_strip_points : int | None, optional
        Limit on displayed strip points. None shows all points. The box plot uses the
        full selection. Default is ``400``.
    """
    metrics = figure_data["metrics"]
    field = figure_data["field"]
    rgb_display = np.asarray(field["image"], dtype=np.float32)

    def generate_subfigure_a(
        fig: Figure, ax: Axes, gs: SubplotSpec, letter: str
    ) -> None:
        """Plot the simulated segmentation metric comparisons.

        Parameters
        ----------
        fig : Figure
            Matplotlib figure receiving the panel.
        ax : Axes
            Axes on which to draw or position the panel label.
        gs : SubplotSpec
            Subplot slot for this panel and its child axes.
        letter : str
            Panel letter.
        """
        ax.axis("off")
        utils.figure_label(ax, letter, x=0)
        cells = gs.subgridspec(1, 4, wspace=0.35)
        for i, (metric, title) in enumerate(S8_METRICS):
            plot_ax = fig.add_subplot(cells[0, i])
            plot_segmentation_supplement_metric(
                plot_ax, metrics, metric, title,
                max_strip_points=max_strip_points,
            )

    def generate_subfigure_b(
        fig: Figure, ax: Axes, gs: SubplotSpec, letter: str
    ) -> None:
        """Plot the simulated image and instance-derived display maps.

        Parameters
        ----------
        fig : Figure
            Matplotlib figure receiving the panel.
        ax : Axes
            Axes on which to draw or position the panel label.
        gs : SubplotSpec
            Subplot slot for this panel and its child axes.
        letter : str
            Panel letter.
        """
        ax.axis("off")
        utils.figure_label(ax, letter, x=0)
        cells = gs.subgridspec(3, 5, wspace=0.03, hspace=0.10)
        titles = ("Image", "Cell mask", "Cell boundary", "Cell centers", "Energy")
        row_sources = (("Ground truth", "gt"), ("UNet", "unet"), ("Cellpose", "cellpose"))
        for row, (label, key) in enumerate(row_sources):
            labels = field[key]
            for col, kind in enumerate(("image", "mask", "boundary", "centers", "energy")):
                current = fig.add_subplot(cells[row, col])
                if kind == "image":
                    panel_image, cmap = rgb_display, None
                else:
                    panel_image = _visual_map(labels, kind)
                    cmap = MAP_CMAP
                _image_with_inset(
                    current, panel_image, cmap=cmap,
                    inset_center=inset_center, inset_box_px=inset_box_px,
                )
                if row == 0:
                    current.set_title(titles[col], fontsize=cfg.TITLE_SIZE)
                if col == 0:
                    current.set_ylabel(label, fontsize=cfg.AXIS_LABEL_SIZE)

    fig = plt.figure(figsize=(6.375, 6.7), layout="constrained")
    try:
        grid = GridSpec(2, 1, figure=fig, height_ratios=(1, 2.25), hspace=0.15)
        generate_subfigure_a(fig, fig.add_subplot(grid[0]), grid[0], "A")
        generate_subfigure_b(fig, fig.add_subplot(grid[1]), grid[1], "B")
        Path(figure_output_dir).mkdir(parents=True, exist_ok=True)
        destination = Path(figure_output_dir) / figure_name
        fig.savefig(destination.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
        fig.savefig(destination.with_suffix(".png"), dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


def figure_S8_generation(
    figure_output_dir: str,
    model_output_dir: str,
    validation_results_dir: str,
    h5_path: str,
    *,
    metric_level: MetricLevel = "PER_IMAGE",
    unet_size: str = "small",
    seg_method: str = "inst_seg",
    img_index: int = 12,
    tile_idx: int = 7,
    model_file: str | None = None,
    figure_name: str | None = None,
    inset_center: tuple[int, int] = (450, 150),
    inset_box_px: int = 96,
    max_strip_points: int | None = 400,
    **kwargs,
) -> None:
    """Generate Figure S8 from simulated comparisons and a reconstructed example.

    Parameters
    ----------
    figure_output_dir : str
        Destination directory for the rendered figures.
    model_output_dir : str
        Directory containing the trained model checkpoints.
    validation_results_dir : str
        Directory containing the saved validation results.
    h5_path : str
        Directory containing the simulated HDF5 datasets.
    metric_level : MetricLevel, optional
        Use PER_IMAGE for image-level records or PER_TILE for separate tiles. Default
        is ``'PER_IMAGE'``.
    unet_size : str, optional
        UNet checkpoint size to use. Default is ``'small'``.
    seg_method : str, optional
        Segmentation method identifier used for the comparison. Default is
        ``'inst_seg'``.
    img_index : int, optional
        Index of the simulated scene to illustrate. Default is ``12``.
    tile_idx : int, optional
        Index of the tile within the selected scene. Default is ``7``.
    model_file : str | None, optional
        UNet checkpoint filename. Default is ``None``.
    figure_name : str | None, optional
        Output filename stem. Default is ``None``.
    inset_center : tuple[int, int], optional
        Center of the enlarged area in (row, column) pixels. Default is ``(450,
        150)``.
    inset_box_px : int, optional
        Side length of the zoom region in pixels. Default is ``96``.
    max_strip_points : int | None, optional
        Limit on displayed strip points. None shows all points. The box plot uses the
        full selection. Default is ``400``.
    **kwargs : dict
        Additional options accepted by the shared figure-generation interface.
    """
    figure_data = prepare_figure_S8_data(
        validation_results_dir, model_output_dir, h5_path,
        metric_level=metric_level, unet_size=unet_size, seg_method=seg_method,
        img_index=img_index, tile_idx=tile_idx, model_file=model_file,
    )
    _generate_main_figure(
        figure_data, figure_output_dir,
        figure_name=figure_name or (
            "Figure_S8" if metric_level == "PER_IMAGE" else "Figure_S8_PER_TILE"
        ),
        inset_center=inset_center, inset_box_px=inset_box_px,
        max_strip_points=max_strip_points,
    )

