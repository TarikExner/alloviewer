"""Figure 4: CDC classification and expert scoring validation.

A/B original calibration examples retained unchanged.
C Frankfurt, D Berlin: original UNet vs human median (five score classes),
three-annotator agreement, UNet/median agreement, and five-score original
versus manually corrected UNet matrix from completed Cassian macro reviews.

Only completed and valid reviewed disagreements contribute to the correction
matrix. Exact ordinal-score and binary (score >=4) call stability are shown.

Prepare these tables separately with
    figure_data_generation.prepare_figure4_review_data(...):
        figure4_all_scoring_images.csv
        figure4_review_image_scores.csv
No ImageJ files, raw image data, or model inference is read by this module.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, SubplotSpec
from matplotlib.patches import ConnectionPatch
from . import figure_config as cfg
from . import figure_utils as utils

SCORE_ORDER = [1, 2, 4, 6, 8]
SITE_ORDER = ("Frankfurt", "Berlin")
COLORS = {"agree": "#3C9C64", "partial": "#E59B34", "different": "#C84245"}


def _panel_label(fig: Figure, ax: Axes, letter: str) -> None:
    ax.axis("off")
    utils.figure_label(ax, letter, x=-0.02)


def _plot_score_matrix(
    ax: Axes,
    actual: pd.Series,
    predicted: pd.Series,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    """Row-normalized 5x5 score matrix; row counts are the denominators.

    Rows = ``actual`` (the y-axis), columns = ``predicted`` (the x-axis).
    The integer count is shown below the percentage in each cell.
    """
    cm = pd.crosstab(actual, predicted).reindex(
        index=SCORE_ORDER, columns=SCORE_ORDER, fill_value=0,
    )
    row_totals = cm.sum(axis=1).replace(0, np.nan)
    frac = cm.div(row_totals, axis=0).fillna(0.0)

    ax.imshow(frac.to_numpy(), cmap="Blues", vmin=0, vmax=1,
              interpolation="nearest", aspect="equal", origin="upper")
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
            ax.text(j, i, f"{100*value:.0f}%\n({count})",
                    ha="center", va="center", fontsize=5.2,
                    color="white" if value > 0.52 else "black")


def _stacked_bar(
    ax: Axes,
    counts: list[int],
    labels: list[str],
    colors: list[str],
    title: str,
    *,
    show_ylabel: bool = True,
) -> float:
    """Stacked percentages with legend on the right, no bar annotations."""
    total = sum(counts)
    bottom = 0.0
    for count, label, color in zip(counts, labels, colors):
        pct = 100.0 * count / total if total else 0.0
        ax.bar(0, pct, bottom=bottom, color=color, width=0.60,
               edgecolor="white", linewidth=0.35,
               label=f"{label}: {pct:.1f}%")
        bottom += pct

    ax.set_title(title, fontsize=cfg.TITLE_SIZE, pad=5)
    ax.set_ylim(0, 100)
    # Keep space to the right of the bar for the legend, INSIDE this plot.
    ax.set_xlim(-0.48, 1.72)
    ax.set_xticks([])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=cfg.AXIS_LABEL_SIZE, length=2)
    if show_ylabel:
        ax.set_ylabel("Images (%)", fontsize=cfg.AXIS_LABEL_SIZE)
    else:
        ax.set_ylabel("")
    ax.legend(loc="center left", bbox_to_anchor=(0.33, 0.50),
              frameon=False, fontsize=5.8, handlelength=0.8,
              handletextpad=0.35, borderaxespad=0.0, labelspacing=0.40)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    return bottom


def _valid_reviews(reviewed: pd.DataFrame) -> pd.DataFrame:
    """Keep completed, valid reviews with scores in the allowed CDC bins."""
    valid = reviewed["correction_valid"].astype("string").str.lower().eq("true")
    result = reviewed.loc[valid.fillna(False)].copy()
    result["unet_score"] = pd.to_numeric(result["unet_score"], errors="coerce")
    result["corrected_unet_score"] = pd.to_numeric(
        result["corrected_unet_score"], errors="coerce")
    result = result.loc[
        result["unet_score"].isin(SCORE_ORDER)
        & result["corrected_unet_score"].isin(SCORE_ORDER)
    ].copy()
    return result


def _plot_review_transition(ax: Axes, reviewed: pd.DataFrame) -> str:
    """Original (x) and manually corrected (y) UNet scores, five ordinal bins."""
    n = len(reviewed)
    if n:
        original = reviewed["unet_score"].astype(int)
        corrected = reviewed["corrected_unet_score"].astype(int)
    else:
        original = pd.Series(dtype=int)
        corrected = pd.Series(dtype=int)

    _plot_score_matrix(
        ax, corrected, original,
        title=f"Manual correction\n(n={n:,})",
        xlabel="Original score", ylabel="Corrected score",
    )

    if n:
        exact_unchanged = int(original.eq(corrected).sum())
        binary_unchanged = int(original.ge(4).eq(corrected.ge(4)).sum())
        detail = (
            f"Exact score unchanged: {exact_unchanged}/{n} "
            f"({100*exact_unchanged/n:.1f}%)\n"
            f"Positive/negative unchanged: {binary_unchanged}/{n} "
            f"({100*binary_unchanged/n:.1f}%)"
        )
    else:
        detail = "No valid completed manual reviews"
    return detail


def _connect_disagreement_to_review(
    fig: Figure, ax_bar: Axes, ax_matrix: Axes, *, agree_percent: float,
) -> None:
    """Connect red disagreement segment to the two left matrix corners."""
    if agree_percent >= 100:
        return
    # The bar extends from x=-0.30 to x=+0.30. The disagreement (red)
    # starts at agree_percent and ends at 100 on its right edge.
    for bar_y, matrix_y in ((100.0, -0.5), (agree_percent, 4.5)):
        connector = ConnectionPatch(
            xyA=(0.30, bar_y), coordsA=ax_bar.transData,
            xyB=(-0.5, matrix_y), coordsB=ax_matrix.transData,
            arrowstyle="-", color="0.65", linewidth=0.75,
            zorder=0, clip_on=False,
        )
        connector.set_in_layout(False)
        fig.add_artist(connector)


def _plot_site_row(
    fig: Figure, site: str, letter: str,
    all_scores: pd.DataFrame, reviewed: pd.DataFrame,
    *, row_y: float,
) -> None:
    """Four aligned plots across one center row in the journal-size figure."""
    fig.text(0.022, row_y + 0.179, letter, fontsize=10,
             fontweight="bold", ha="left", va="top")
    fig.text(0.057, row_y + 0.179, site, fontsize=cfg.TITLE_SIZE,
             fontweight="bold", ha="left", va="top")

    # Fixed physical positions keep matrix cells legible at the original
    # 6.75 x 9.375 inch journal figure size. In particular, bar heights
    # are the same as the two heatmap heights.
    geometry = (
        (0.079, row_y, 0.166, 0.143),
        (0.313, row_y, 0.159, 0.143),
        (0.536, row_y, 0.159, 0.143),
        (0.803, row_y, 0.165, 0.143),
    )
    axes = [fig.add_axes(bounds) for bounds in geometry]

    site_scores = all_scores.loc[all_scores["site"].eq(site)]
    site_reviews = _valid_reviews(reviewed.loc[reviewed["site"].eq(site)])
    if site_scores.empty:
        raise ValueError(f"No scoring data available for {site}")

    _plot_score_matrix(
        axes[0], site_scores["median_human"], site_scores["unet_score"],
        title=f"AlloViewer vs. human\n(n={len(site_scores):,})",
        xlabel="AlloViewer raw score", ylabel="Median human score",
    )

    human_counts = site_scores["human_pattern"].value_counts()
    _stacked_bar(
        axes[1],
        [int(human_counts.get(x, 0)) for x in ("3:0", "2:1", "1:1:1")],
        ["3:0", "2:1", "1:1:1"],
        [COLORS["agree"], COLORS["partial"], COLORS["different"]],
        "Human agreement",
    )

    differs = site_scores["unet_differs_median"].astype("string").str.lower().eq("true")
    n_different = int(differs.fillna(False).sum())
    n_agree = len(site_scores) - n_different
    _stacked_bar(
        axes[2], [n_agree, n_different], ["Agree", "Disagree"],
        [COLORS["agree"], COLORS["different"]],
        "AlloViewer vs. median", show_ylabel=False,
    )

    detail = _plot_review_transition(axes[3], site_reviews)
    fig.text(0.885, row_y - 0.047, detail, ha="center", va="top",
             fontsize=5.65, linespacing=1.25)
    if n_different and not site_reviews.empty:
        _connect_disagreement_to_review(
            fig, axes[2], axes[3], agree_percent=100.0*n_agree/len(site_scores),
        )


def _require_data_columns(frame, columns, source):
    absent = set(columns) - set(frame.columns)
    if absent:
        raise ValueError(f"{source}: missing required columns {sorted(absent)}")


def _generate_main_figure(results_df: pd.DataFrame, plate: Any,
                          scoring: pd.DataFrame, reviewed: pd.DataFrame,
                          figure_output_dir: str, figure_name: str="Figure_4") -> None:
    """Render A and B unchanged; C Frankfurt; D Berlin."""
    def generate_subfigure_a(
        fig: Figure,
        ax: Axes,
        gs: SubplotSpec,
        subfigure_label: str,
    ) -> None:
        ax.axis("off")
        utils.figure_label(ax, subfigure_label, x=0)

        fig_sgs = gs.subgridspec(2, 2, wspace=0.54, hspace=0.45)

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
        ax_scatter_neg.set_xlabel("Mean red intensity", fontsize=cfg.AXIS_LABEL_SIZE)
        ax_scatter_neg.set_ylabel("Mean green intensity", fontsize=cfg.AXIS_LABEL_SIZE)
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
        ax_scatter_pos.set_xlabel("Mean red intensity", fontsize=cfg.AXIS_LABEL_SIZE)
        ax_scatter_pos.set_ylabel("Mean green intensity", fontsize=cfg.AXIS_LABEL_SIZE)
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
        ax.axis("off")
        utils.figure_label(ax, subfigure_label, x=0)

        fig_sgs = gs.subgridspec(2, 2, wspace=0.54, hspace=0.45)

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
        ax_img_c4.set_title(f"Patient Sample Well", fontsize=cfg.TITLE_SIZE)
        ax_img_c4.set_xticks([])
        ax_img_c4.set_yticks([])

        scatter_axes = [
            fig.add_subplot(fig_sgs[0, 1]),
            fig.add_subplot(fig_sgs[1, 0]),
            fig.add_subplot(fig_sgs[1, 1]),
        ]

        for calib, ax_sc in zip(calibrators, scatter_axes):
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

            ax_sc.set_xlabel("Mean red intensity", fontsize=cfg.AXIS_LABEL_SIZE)
            ax_sc.set_ylabel("Mean green intensity", fontsize=cfg.AXIS_LABEL_SIZE)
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


    fig = plt.figure(figsize=(cfg.FIGURE_WIDTH_FULL, cfg.FIGURE_HEIGHT_FULL))
    # Original Figure 4 size and A/B content. The new lower panels have
    # explicit positions to keep four plots legible across a journal page.
    ab = GridSpec(1, 2, figure=fig, left=0.035, right=0.98,
                  bottom=0.635, top=0.965, wspace=0.20)
    generate_subfigure_a(fig, fig.add_subplot(ab[0]), ab[0], "A")
    generate_subfigure_b(fig, fig.add_subplot(ab[1]), ab[1], "B")
    _plot_site_row(fig, "Frankfurt", "C", scoring, reviewed, row_y=0.399)
    _plot_site_row(fig, "Berlin", "D", scoring, reviewed, row_y=0.112)
    output = Path(figure_output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target = output / figure_name
    fig.savefig(target.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(target.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_4_generation(figure_output_dir: str, validation_results_dir: str,
                        *, figure_name: str="Figure_4", **kwargs) -> None:
    """Load already-produced CSV data; no review macro processing in figure code."""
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
    _require_data_columns(scoring, ("site","human_pattern","median_human","unet_score",
                                    "unet_differs_median"), scores_path.name)
    _require_data_columns(reviewed, ("site","unet_score","corrected_unet_score",
                                      "correction_valid"), reviews_path.name)
    _generate_main_figure(
        calibration["res_df"], calibration["plate"], scoring, reviewed,
        figure_output_dir, figure_name=figure_name,
    )

