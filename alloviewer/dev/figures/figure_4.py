"""Figure 4: CDC classification and expert scoring validation.

A/B: calibration examples retained.
C/D: Center-specific score agreement and manual-correction review.

Required prepared files in ``validation_results_dir``:
    - calibration_data.dict
    - figure4_all_scoring_images.csv
    - figure4_review_image_scores.csv
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, SubplotSpec
from matplotlib.patches import ConnectionPatch, Rectangle

from . import figure_config as cfg
from . import figure_utils as utils

SCORE_ORDER = [1, 2, 4, 6, 8]
COLORS = {
    "agree": "#43A566",
    "partial": "#D99A2B",
    "different": "#C63D3D",
}


def _require_data_columns(frame: pd.DataFrame, columns, source: str) -> None:
    """Check that the prepared data contain the required fields.

    Parameters
    ----------
    frame : pandas.DataFrame
        Source observations with the columns used by this operation.
    columns : iterable of str
        Names of required columns.
    source : str
        Source label for diagnostic messages.
    """
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{source}: missing required columns {sorted(missing)}")


def _plot_score_matrix(
    ax: Axes,
    actual: pd.Series,
    predicted: pd.Series,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    """Draw a row-normalized matrix over the five ordinal score levels.

    Parameters
    ----------
    ax : Axes
        Axes on which to draw or position the panel label.
    actual : pandas.Series
        Ordered reference scores defining the matrix rows.
    predicted : pandas.Series
        Corresponding comparison scores defining the columns.
    title : str
        Text above the plot.
    xlabel : str
        Horizontal axis label.
    ylabel : str
        Vertical axis label.
    """
    cm = pd.crosstab(actual, predicted).reindex(
        index=SCORE_ORDER,
        columns=SCORE_ORDER,
        fill_value=0,
    )
    row_totals = cm.sum(axis=1).replace(0, np.nan)
    frac = cm.div(row_totals, axis=0).fillna(0.0)

    ax.imshow(
        frac.to_numpy(),
        cmap="Blues",
        vmin=0,
        vmax=1,
        interpolation="nearest",
        aspect="equal",
        origin="upper",
    )
    ax.set_xticks(range(len(SCORE_ORDER)), SCORE_ORDER)
    ax.set_yticks(range(len(SCORE_ORDER)), SCORE_ORDER)
    ax.set_xlabel(xlabel, fontsize=cfg.AXIS_LABEL_SIZE)
    ax.set_ylabel(ylabel, fontsize=cfg.AXIS_LABEL_SIZE)
    ax.set_title(title, fontsize=cfg.TITLE_SIZE, pad=5)
    ax.tick_params(length=0, labelsize=cfg.AXIS_LABEL_SIZE)
    ax.set_box_aspect(1.0)

    for i in range(len(SCORE_ORDER)):
        for j in range(len(SCORE_ORDER)):
            value = float(frac.iat[i, j])
            count = int(cm.iat[i, j])
            ax.text(
                j,
                i,
                f"{100 * value:.0f}%\n({count})",
                ha="center",
                va="center",
                fontsize=5.2,
                color="white" if value > 0.52 else "black",
            )


def _stacked_bar(
    ax: Axes,
    counts: list[int],
    labels: list[str],
    colors: list[str],
    title: str,
    *,
    show_ylabel: bool = True,
) -> list[Rectangle]:
    """Draw a single stacked count bar and its legend.

    Parameters
    ----------
    ax : Axes
        Axes on which to draw or position the panel label.
    counts : list[int]
        Number of observations in each segment.
    labels : list[str]
        Legend text in segment order.
    colors : list[str]
        Fill colors in segment order.
    title : str
        Text above the plot.
    show_ylabel : bool, optional
        Display the vertical axis caption. Default is ``True``.

    Returns
    -------
    list[Rectangle]
        Rectangle artists in input order for use as connection anchors.
    """
    total = sum(counts)
    bottom = 0.0
    patches: list[Rectangle] = []

    # Slightly wider bar and tighter x-limits so connectors visually start
    # closer to the actual bar edge.
    bar_width = 0.72

    for count, label, color in zip(counts, labels, colors, strict=False):
        pct = 100.0 * count / total if total else 0.0
        bar = ax.bar(
            0.0,
            pct,
            bottom=bottom,
            color=color,
            width=bar_width,
            edgecolor="white",
            linewidth=0.35,
            label=f"{label}: {pct:.1f}%",
        )
        patches.append(bar.patches[0])
        bottom += pct

    ax.set_title(title, fontsize=cfg.TITLE_SIZE, pad=5)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.42, 0.42)
    ax.set_xticks([])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=cfg.AXIS_LABEL_SIZE, length=2)
    ax.set_ylabel("Images (%)" if show_ylabel else "", fontsize=cfg.AXIS_LABEL_SIZE)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=1,
        frameon=False,
        fontsize=6,
        handlelength=0.9,
        handletextpad=0.35,
        borderaxespad=0.0,
        labelspacing=0.22,
    )

    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)

    return patches


def _valid_reviews(reviewed: pd.DataFrame) -> pd.DataFrame:
    """Filter to valid corrections with supported scores.

    Parameters
    ----------
    reviewed : pandas.DataFrame
        Review table containing original and corrected scores.

    Returns
    -------
    pandas.DataFrame
        Review rows suitable for comparing original and corrected scores.
    """
    valid = reviewed["correction_valid"].astype("string").str.lower().eq("true")
    result = reviewed.loc[valid.fillna(False)].copy()

    result["unet_score"] = pd.to_numeric(result["unet_score"], errors="coerce")
    result["corrected_unet_score"] = pd.to_numeric(
        result["corrected_unet_score"],
        errors="coerce",
    )

    result = result.loc[
        result["unet_score"].isin(SCORE_ORDER)
        & result["corrected_unet_score"].isin(SCORE_ORDER)
    ].copy()

    return result


def _plot_review_transition(ax: Axes, reviewed: pd.DataFrame) -> str:
    """Plot original against corrected UNet scores.

    Parameters
    ----------
    ax : Axes
        Axes on which to draw or position the panel label.
    reviewed : pandas.DataFrame
        Review table containing original and corrected scores.

    Returns
    -------
    str
        Summary text reporting the effect of manual corrections.
    """
    n = len(reviewed)

    if n:
        original = reviewed["unet_score"].astype(int)
        corrected = reviewed["corrected_unet_score"].astype(int)
    else:
        original = pd.Series(dtype=int)
        corrected = pd.Series(dtype=int)

    _plot_score_matrix(
        ax,
        corrected,
        original,
        title=f"Manual correction\n(n={n:,})",
        xlabel="Original score",
        ylabel="       Corrected score",
    )

    if n:
        exact_unchanged = int(original.eq(corrected).sum())
        binary_unchanged = int(original.ge(4).eq(corrected.ge(4)).sum())
        detail = (
            f"Exact score unchanged: {exact_unchanged}/{n} "
            f"({100 * exact_unchanged / n:.1f}%)\n"
            f"Positive/negative unchanged: {binary_unchanged}/{n} "
            f"({100 * binary_unchanged / n:.1f}%)"
        )
    else:
        detail = "No valid completed manual reviews"

    return detail


def _connect_disagreement_to_review(
    fig: Figure,
    ax_bar: Axes,
    ax_matrix: Axes,
    *,
    red_segment: Rectangle,
) -> None:
    """Link the disagreement segment to the review matrix with figure artists.

    Parameters
    ----------
    fig : Figure
        Matplotlib figure receiving the panel.
    ax_bar : Axes
        Axes holding the disagreement bar.
    ax_matrix : Axes
        Axes holding the correction matrix.
    red_segment : Rectangle
        Rectangle marking the disagreements to connect.
    """
    if red_segment.get_height() <= 0:
        return

    red_right = red_segment.get_x() + red_segment.get_width()
    red_bottom = red_segment.get_y()
    red_top = red_bottom + red_segment.get_height()

    # For imshow with origin='upper', the left corners are:
    # top-left  -> (-0.5, -0.5)
    # bottom-left -> (-0.5, 4.5)
    top_connector = ConnectionPatch(
        xyA=(red_right, red_top),
        coordsA=ax_bar.transData,
        xyB=(-0.5, -0.5),
        coordsB=ax_matrix.transData,
        arrowstyle="-",
        color="0.65",
        linewidth=0.75,
        zorder=0,
        clip_on=False,
    )
    top_connector.set_in_layout(False)
    fig.add_artist(top_connector)

    bottom_connector = ConnectionPatch(
        xyA=(red_right, red_bottom),
        coordsA=ax_bar.transData,
        xyB=(-0.5, 4.5),
        coordsB=ax_matrix.transData,
        arrowstyle="-",
        color="0.65",
        linewidth=0.75,
        zorder=0,
        clip_on=False,
    )
    bottom_connector.set_in_layout(False)
    fig.add_artist(bottom_connector)


def _draw_center_row(
    fig: Figure,
    ax: Axes,
    gs: SubplotSpec,
    *,
    site: str,
    letter: str,
    scoring: pd.DataFrame,
    reviewed: pd.DataFrame,
) -> None:
    """Draw one site's score matrix, agreement bars and correction matrix.

    Parameters
    ----------
    fig : Figure
        Matplotlib figure receiving the panel.
    ax : Axes
        Axes on which to draw or position the panel label.
    gs : SubplotSpec
        Subplot slot for this panel and its child axes.
    site : str
        Center name to select from the tables.
    letter : str
        Panel letter.
    scoring : pandas.DataFrame
        Per-image human and UNet scores.
    reviewed : pandas.DataFrame
        Review table containing original and corrected scores.
    """
    ax.axis("off")
    utils.figure_label(ax, letter, x=-0.05)

    row = gs.subgridspec(
        1,
        4,
        width_ratios=(1.18, 0.72, 0.72, 1.12),
        wspace=0.42,
    )

    axes = [fig.add_subplot(row[i]) for i in range(4)]

    site_scores = scoring.loc[scoring["site"].eq(site)].copy()
    site_reviews = _valid_reviews(reviewed.loc[reviewed["site"].eq(site)].copy())

    if site_scores.empty:
        raise ValueError(f"No scoring data available for {site}")

    center = "Transplant center 1" if site == "Frankfurt" else "Transplant center 2"

    # Panel 1: score matrix
    _plot_score_matrix(
        axes[0],
        site_scores["median_human"],
        site_scores["unet_score"],
        title=(f"AlloViewer vs. human\n(n={len(site_scores):,})\n{center}"),
        xlabel="AlloViewer raw score",
        ylabel="Median human score",
    )

    # Panel 2: human agreement
    human_counts = site_scores["human_pattern"].value_counts()
    _stacked_bar(
        axes[1],
        [int(human_counts.get(x, 0)) for x in ("3:0", "2:1", "1:1:1")],
        ["3:0", "2:1", "1:1:1"],
        [COLORS["agree"], COLORS["partial"], COLORS["different"]],
        "\ninterhuman\nagreement",
        show_ylabel=True,
    )

    # Panel 3: AlloViewer vs median
    differs = site_scores["unet_differs_median"].astype("string").str.lower().eq("true")
    n_different = int(differs.fillna(False).sum())
    n_agree = len(site_scores) - n_different

    bars = _stacked_bar(
        axes[2],
        [n_agree, n_different],
        ["Agree", "Disagree"],
        [COLORS["agree"], COLORS["different"]],
        "\nAlloViewer\nvs. human",
        show_ylabel=False,
    )

    # Panel 4: manual correction
    detail = _plot_review_transition(axes[3], site_reviews)
    axes[3].text(
        0.5,
        -0.25,
        detail,
        transform=axes[3].transAxes,
        ha="center",
        va="top",
        fontsize=5.65,
        linespacing=1.25,
    )

    if n_different and not site_reviews.empty:
        _connect_disagreement_to_review(
            fig,
            axes[2],
            axes[3],
            red_segment=bars[1],  # red disagreement segment
        )


def _generate_main_figure(
    results_df: pd.DataFrame,
    plate: Any,
    scoring: pd.DataFrame,
    reviewed: pd.DataFrame,
    figure_output_dir: str,
    figure_name: str = "Figure_4",
) -> None:
    """Render Figure 4 with calibration examples and both site comparisons.

    Parameters
    ----------
    results_df : pandas.DataFrame
        Measurements for the calibration examples.
    plate : Any
        Plate object supplying the example wells.
    scoring : pandas.DataFrame
        Per-image human and UNet scores.
    reviewed : pandas.DataFrame
        Review table containing original and corrected scores.
    figure_output_dir : str
        Destination directory for the rendered figures.
    figure_name : str, optional
        Output filename stem. Default is ``'Figure_4'``.
    """

    def generate_subfigure_a(
        fig: Figure,
        ax: Axes,
        gs: SubplotSpec,
        subfigure_label: str,
    ) -> None:
        """Plot control wells and red–green intensity scatter plots.

        Parameters
        ----------
        fig : Figure
            Matplotlib figure receiving the panel.
        ax : Axes
            Axes on which to draw or position the panel label.
        gs : SubplotSpec
            Subplot slot for this panel and its child axes.
        subfigure_label : str
            Letter displayed beside the panel.
        """
        ax.axis("off")
        utils.figure_label(ax, subfigure_label, x=-0.1)

        fig_sgs = gs.subgridspec(2, 2, wspace=0.54, hspace=0.65)

        neg_wells = plate.get("negative")
        pos_wells = plate.get("positive")

        if len(neg_wells) == 0:
            raise ValueError("No wells with role 'negative' found in plate.")
        if len(pos_wells) == 0:
            raise ValueError("No wells with role 'positive' found in plate.")

        neg_well = neg_wells[0]
        pos_well = pos_wells[0]

        calib_for_a = "PCNCGaussianRGCalibrator"

        df_neg = results_df[
            (results_df["well_id"] == neg_well.well_id)
            & (results_df["calibrator"] == calib_for_a)
        ]
        df_pos = results_df[
            (results_df["well_id"] == pos_well.well_id)
            & (results_df["calibrator"] == calib_for_a)
        ]

        ax_img_neg = fig.add_subplot(fig_sgs[0, 0])
        ax_img_neg.imshow(np.rot90(neg_well.image.transpose((1, 2, 0))))
        ax_img_neg.set_title("Negative control", fontsize=cfg.TITLE_SIZE)
        ax_img_neg.set_xticks([])
        ax_img_neg.set_yticks([])

        ax_scatter_neg = fig.add_subplot(fig_sgs[0, 1])
        sns.scatterplot(
            data=df_neg,
            x="mean_r",
            y="mean_g",
            ax=ax_scatter_neg,
            **cfg.SCATTER_KWARGS,
        )
        ax_scatter_neg.set_xlabel(
            "Mean red intensity",
            fontsize=cfg.AXIS_LABEL_SIZE,
            labelpad=2.0
        )
        ax_scatter_neg.set_ylabel(
            "Mean green intensity",
            fontsize=cfg.AXIS_LABEL_SIZE,
            labelpad=2.0
        )
        ax_scatter_neg.set_title("Negative control RG", fontsize=cfg.TITLE_SIZE)
        utils.adjust_fontsize_ticklabels(ax_scatter_neg, cfg.AXIS_LABEL_SIZE)
        ax_scatter_neg.set_xlim(-0.1, 1.1)
        ax_scatter_neg.set_ylim(-0.1, 1.1)

        ax_img_pos = fig.add_subplot(fig_sgs[1, 0])
        ax_img_pos.imshow(np.rot90(pos_well.image.transpose((1, 2, 0))))
        ax_img_pos.set_title("Positive control", fontsize=cfg.TITLE_SIZE)
        ax_img_pos.set_xticks([])
        ax_img_pos.set_yticks([])

        ax_scatter_pos = fig.add_subplot(fig_sgs[1, 1])
        sns.scatterplot(
            data=df_pos,
            x="mean_r",
            y="mean_g",
            ax=ax_scatter_pos,
            **cfg.SCATTER_KWARGS,
        )
        ax_scatter_pos.set_xlabel(
            "Mean red intensity",
            fontsize=cfg.AXIS_LABEL_SIZE,
            labelpad=2.0
        )
        ax_scatter_pos.set_ylabel(
            "Mean green intensity",
            fontsize=cfg.AXIS_LABEL_SIZE,
            labelpad=2.0
        )
        ax_scatter_pos.set_title("Positive control RG", fontsize=cfg.TITLE_SIZE)
        utils.adjust_fontsize_ticklabels(ax_scatter_pos, cfg.AXIS_LABEL_SIZE)
        ax_scatter_pos.set_xlim(-0.1, 1.1)
        ax_scatter_pos.set_ylim(-0.1, 1.1)

    def generate_subfigure_b(
        fig: Figure,
        ax: Axes,
        gs: SubplotSpec,
        subfigure_label: str,
    ) -> None:
        """Plot the patient sample and its calibration views.

        Parameters
        ----------
        fig : Figure
            Matplotlib figure receiving the panel.
        ax : Axes
            Axes on which to draw or position the panel label.
        gs : SubplotSpec
            Subplot slot for this panel and its child axes.
        subfigure_label : str
            Letter displayed beside the panel.
        """
        ax.axis("off")
        utils.figure_label(ax, subfigure_label, x=-0.1)

        fig_sgs = gs.subgridspec(2, 2, wspace=0.54, hspace=0.65)

        well_id_c4 = "C4"
        if well_id_c4 not in plate.wells:
            raise ValueError(f"Well '{well_id_c4}' not found in plate.")

        well_c4 = plate.wells[well_id_c4]
        df_c4 = results_df[results_df["well_id"] == well_id_c4].copy()

        if df_c4.empty:
            raise ValueError(f"No ROI results for well '{well_id_c4}' in results_df.")

        calibrators = [
            "PCNCGaussian2DCalibrator",
            "PCNCGaussianRGCalibrator",
            "PCNCMedianCalibrator",
        ]

        ax_img_c4 = fig.add_subplot(fig_sgs[0, 0])
        ax_img_c4.imshow(np.rot90(well_c4.image.transpose((1, 2, 0))))
        ax_img_c4.set_title("Patient Sample Well", fontsize=cfg.TITLE_SIZE)
        ax_img_c4.set_xticks([])
        ax_img_c4.set_yticks([])

        scatter_axes = [
            fig.add_subplot(fig_sgs[0, 1]),
            fig.add_subplot(fig_sgs[1, 0]),
            fig.add_subplot(fig_sgs[1, 1]),
        ]

        for calib, ax_sc in zip(calibrators, scatter_axes, strict=False):
            df_calib = df_c4[df_c4["calibrator"] == calib]

            if df_calib.empty:
                ax_sc.axis("off")
                continue

            label_palette = {
                "neg": "green",
                "pos": "orange",
                "uncertain": "blue",
            }

            sns.scatterplot(
                data=df_calib,
                x="mean_r",
                y="mean_g",
                hue="label",
                hue_order=["neg", "pos", "uncertain"],
                palette=label_palette,
                ax=ax_sc,
                **cfg.SCATTER_KWARGS,
            )

            ax_sc.set_xlabel(
                "Mean red intensity",
                fontsize=cfg.AXIS_LABEL_SIZE,
                labelpad=2.0
            )
            ax_sc.set_ylabel(
                "Mean green intensity",
                fontsize=cfg.AXIS_LABEL_SIZE,
                labelpad=2.0
            )
            ax_sc.set_title(calib, fontsize=cfg.TITLE_SIZE)
            utils.adjust_fontsize_ticklabels(ax_sc, cfg.AXIS_LABEL_SIZE)

            ax_sc.legend(
                markerscale=4,
                fontsize=cfg.AXIS_LABEL_SIZE,
                title="",
                loc="lower left",
            )

            ax_sc.set_xlim(-0.1, 1.1)
            ax_sc.set_ylim(-0.1, 1.1)

    def generate_subfigure_c(
        fig: Figure,
        ax: Axes,
        gs: SubplotSpec,
        subfigure_label: str,
    ) -> None:
        """Plot agreement and review results for Frankfurt.

        Parameters
        ----------
        fig : Figure
            Matplotlib figure receiving the panel.
        ax : Axes
            Axes on which to draw or position the panel label.
        gs : SubplotSpec
            Subplot slot for this panel and its child axes.
        subfigure_label : str
            Letter displayed beside the panel.
        """
        _draw_center_row(
            fig,
            ax,
            gs,
            site="Frankfurt",
            letter=subfigure_label,
            scoring=scoring,
            reviewed=reviewed,
        )

    def generate_subfigure_d(
        fig: Figure,
        ax: Axes,
        gs: SubplotSpec,
        subfigure_label: str,
    ) -> None:
        """Plot agreement and review results for Berlin.

        Parameters
        ----------
        fig : Figure
            Matplotlib figure receiving the panel.
        ax : Axes
            Axes on which to draw or position the panel label.
        gs : SubplotSpec
            Subplot slot for this panel and its child axes.
        subfigure_label : str
            Letter displayed beside the panel.
        """
        _draw_center_row(
            fig,
            ax,
            gs,
            site="Berlin",
            letter=subfigure_label,
            scoring=scoring,
            reviewed=reviewed,
        )

    fig = plt.figure(
        figsize=(cfg.FIGURE_WIDTH_FULL, cfg.FIGURE_HEIGHT_FULL)
    )

    gs = GridSpec(
        nrows=3,
        ncols=2,
        figure=fig,
        height_ratios=(1.4, 1.0, 1.0),
        hspace=0.45,
        #wspace=0.20,
        left=0.035,
        right=0.98,
        bottom=0.065,
        top=0.965,
    )
    generate_subfigure_a(
        fig, fig.add_subplot(gs[0, 0]), gs[0, 0], "A"
    )
    generate_subfigure_b(
        fig, fig.add_subplot(gs[0, 1]), gs[0, 1], "B"
    )
    generate_subfigure_c(
        fig, fig.add_subplot(gs[1, :]), gs[1, :], "C"
    )
    generate_subfigure_d(
        fig, fig.add_subplot(gs[2, :]), gs[2, :], "D"
    )

    output = Path(figure_output_dir)
    output.mkdir(parents=True, exist_ok=True)

    target = output / figure_name
    fig.savefig(target.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(target.with_suffix(".png"), dpi=300, bbox_inches="tight")

    plt.close(fig)


def figure_4_generation(
    figure_output_dir: str,
    validation_results_dir: str,
    *,
    figure_name: str = "Figure_4",
    **kwargs,
) -> None:
    """Load prepared calibration and review data and save Figure 4.

    Parameters
    ----------
    figure_output_dir : str
        Destination directory for the rendered figures.
    validation_results_dir : str
        Directory containing the saved validation results.
    figure_name : str, optional
        Output filename stem. Default is ``'Figure_4'``.
    **kwargs : dict
        Additional options accepted by the shared figure-generation interface.
    """
    source = Path(validation_results_dir)

    with (source / "calibration_data.dict").open("rb") as f:
        calibration = pickle.load(f)

    scores_path = source / "figure4_all_scoring_images.csv"
    reviews_path = source / "figure4_review_image_scores.csv"

    if not scores_path.exists() or not reviews_path.exists():
        raise FileNotFoundError(
            "Figure 4 prepared tables are missing. Run "
            "figure_data_generation.prepare_figure4_review_data(...) first."
        )

    scoring = pd.read_csv(scores_path, low_memory=False)
    reviewed = pd.read_csv(reviews_path, low_memory=False)

    _require_data_columns(
        scoring,
        ("site", "human_pattern", "median_human", "unet_score", "unet_differs_median"),
        scores_path.name,
    )
    _require_data_columns(
        reviewed,
        ("site", "unet_score", "corrected_unet_score", "correction_valid"),
        reviews_path.name,
    )

    _generate_main_figure(
        calibration["res_df"],
        calibration["plate"],
        scoring,
        reviewed,
        figure_output_dir,
        figure_name=figure_name,
    )
