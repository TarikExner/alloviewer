"""Supplementary Figure S7: UNet vs Cellpose on human-annotated real images.

Five quantitative panels, no example images.
PER_IMAGE: per-source-image mean across matched human annotators. These source
  rows pool annotated tiles and must NOT be described as full-image GT scores.
PER_TILE: individual tile/annotator measurements (overlapping tiles possible).

Shared CSV parsing and boxplot style are in figure_data_generation.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, SubplotSpec

from alloviewer.dev.figures import figure_utils as utils

from .figure_data_generation import (
    load_figure_s7_real_metrics,
    plot_segmentation_supplement_metric,
)

MetricLevel = Literal["PER_IMAGE", "PER_TILE"]
S7_METRICS = (
    ("center_precision_r4", "Center precision (4 px)"),
    ("center_recall_r4", "Center recall (4 px)"),
    ("instance_f1_iou_0p5", "Instance F1 (IoU ≥ 0.5)"),
    ("mean_instance_dice_all_gt_iou_0p5", "Mean GT-cell Dice"),
    ("pixel_dice", "Foreground pixel Dice"),
)


def prepare_figure_S7_data(
    validation_results_dir: str,
    *,
    metric_level: MetricLevel = "PER_IMAGE",
    unet_size: str = "small",
) -> dict[str, Any]:
    """Read the real-image comparison metrics for the five panels.

    Parameters
    ----------
    validation_results_dir : str
        Directory containing the saved validation results.
    metric_level : MetricLevel, optional
        Use PER_IMAGE for image-level records or PER_TILE for separate tiles. Default
        is ``'PER_IMAGE'``.
    unet_size : str, optional
        UNet checkpoint size to use. Default is ``'small'``.

    Returns
    -------
    dict[str, Any]
        Manual-reference measurements and the selected evaluation level.
    """
    metrics = load_figure_s7_real_metrics(
        validation_results_dir,
        metrics=tuple(key for key, _ in S7_METRICS),
        metric_level=metric_level,
        unet_size=unet_size,
    )
    return {"metrics": metrics, "metric_level": metric_level}


def _generate_main_figure(
    figure_data: dict[str, Any],
    figure_output_dir: str,
    figure_name: str,
    *,
    max_strip_points: int | None = 400,
) -> None:
    """Plot five segmentation metrics for real annotated images.

    Parameters
    ----------
    figure_data : dict[str, Any]
        Prepared input tables and image data for the figure.
    figure_output_dir : str
        Destination directory for the rendered figures.
    figure_name : str
        Output filename stem.
    max_strip_points : int | None, optional
        Limit on displayed strip points. None shows all points. The box plot uses the
        full selection. Default is ``400``.
    """
    data = figure_data["metrics"]

    def _metric_panel(fig: Figure, ax: Axes, gs: SubplotSpec,
                      letter: str, metric: str, title: str) -> None:
        """Draw one labeled comparison with the shared point limit.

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
        metric : str
            Measurement column to display or compare.
        title : str
            Text above the plot.
        """
        ax.axis("off")
        utils.figure_label(ax, letter, x=-0.3)
        inner = fig.add_subplot(gs.subgridspec(1, 1)[0])
        plot_segmentation_supplement_metric(
            inner, data, metric, title, max_strip_points=max_strip_points,
        )

    def generate_subfigure_a(fig: Figure, ax: Axes, gs: SubplotSpec, letter: str) -> None:
        """Plot center precision at four pixels.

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
        _metric_panel(fig, ax, gs, letter, *S7_METRICS[0])

    def generate_subfigure_b(fig: Figure, ax: Axes, gs: SubplotSpec, letter: str) -> None:
        """Plot center recall at four pixels.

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
        _metric_panel(fig, ax, gs, letter, *S7_METRICS[1])

    def generate_subfigure_c(fig: Figure, ax: Axes, gs: SubplotSpec, letter: str) -> None:
        """Plot instance F1 at IoU 0.5.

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
        _metric_panel(fig, ax, gs, letter, *S7_METRICS[2])

    def generate_subfigure_d(fig: Figure, ax: Axes, gs: SubplotSpec, letter: str) -> None:
        """Plot mean Dice over reference cells.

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
        _metric_panel(fig, ax, gs, letter, *S7_METRICS[3])

    def generate_subfigure_e(fig: Figure, ax: Axes, gs: SubplotSpec, letter: str) -> None:
        """Plot foreground pixel Dice.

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
        _metric_panel(fig, ax, gs, letter, *S7_METRICS[4])

    fig = plt.figure(figsize=(6.375, 4.25), layout="constrained")
    grid = GridSpec(2, 3, figure=fig, hspace=0, wspace=0)
    slots = [grid[0, 0], grid[0, 1], grid[0, 2], grid[1, 0], grid[1, 1]]
    panels = (
        generate_subfigure_a, generate_subfigure_b, generate_subfigure_c,
        generate_subfigure_d, generate_subfigure_e,
    )
    for letter, slot, panel_fn in zip("ABCDE", slots, panels, strict=False):
        panel_fn(fig, fig.add_subplot(slot), slot, letter)

    Path(figure_output_dir).mkdir(parents=True, exist_ok=True)
    destination = Path(figure_output_dir) / figure_name
    fig.savefig(destination.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(destination.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_S7_generation(
    validation_results_dir: str,
    figure_output_dir: str,
    *,
    metric_level: MetricLevel = "PER_IMAGE",
    unet_size: str = "small",
    figure_name: str | None = None,
    max_strip_points: int | None = 400,
    **kwargs,
) -> None:
    """Generate the real-image segmentation comparisons in Figure S7.

    Parameters
    ----------
    validation_results_dir : str
        Directory containing the saved validation results.
    figure_output_dir : str
        Destination directory for the rendered figures.
    metric_level : MetricLevel, optional
        Use PER_IMAGE for image-level records or PER_TILE for separate tiles. Default
        is ``'PER_IMAGE'``.
    unet_size : str, optional
        UNet checkpoint size to use. Default is ``'small'``.
    figure_name : str | None, optional
        Output filename stem. Default is ``None``.
    max_strip_points : int | None, optional
        Limit on displayed strip points. None shows all points. The box plot uses the
        full selection. Default is ``400``.
    **kwargs : dict
        Additional options accepted by the shared figure-generation interface.
    """
    data = prepare_figure_S7_data(
        validation_results_dir,
        metric_level=metric_level,
        unet_size=unet_size,
    )
    _generate_main_figure(
        data, figure_output_dir,
        figure_name=("Figure_S7" if metric_level == "PER_IMAGE" else "Figure_S7_PER_TILE"),
        max_strip_points=max_strip_points,
    )

