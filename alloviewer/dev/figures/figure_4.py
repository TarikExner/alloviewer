"""Figure 4: CDC cell classification and expert scoring validation.

A/B original calibration examples are kept unchanged from the prior Figure 4.
C Frankfurt: median-human/UNet scores, human variability, UNet disagreement,
  binary positivity agreement BEFORE vs AFTER completed Cassian macro correction.
D Berlin: same four analyses.

The fourth panel uses *only completed and valid macro reviews from cases that
originally differed from the human median*. It never treats unreviewed cases as
error-free. It displays threshold >=4 (scores 4/6/8 positive); the line above
the matrix also shows EXACT score stability across 1/2/4/6/8.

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


def _plot_human_unet_confusion(ax: Axes, df: pd.DataFrame, site: str) -> None:
    cm = pd.crosstab(df["median_human"], df["unet_score"]).reindex(
        index=SCORE_ORDER, columns=SCORE_ORDER, fill_value=0
    )
    shares = cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    im = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(SCORE_ORDER)), SCORE_ORDER)
    ax.set_yticks(range(len(SCORE_ORDER)), SCORE_ORDER)
    ax.set_ylabel("Median human score", fontsize=9)
    ax.set_xlabel("UNet raw score", fontsize=9)
    ax.set_title(f"UNet vs human median (n={len(df):,})", fontsize=10)
    for i in range(len(SCORE_ORDER)):
        for j in range(len(SCORE_ORDER)):
            count, frac = int(cm.iloc[i, j]), float(shares.iloc[i, j])
            ax.text(j, i, f"{100*frac:.0f}%\n({count})", ha="center", va="center",
                    fontsize=6.9, color="white" if frac > .52 else "black")
    ax.tick_params(length=0, labelsize=8)
    ax.set_aspect("equal")


def _stacked_bar(ax: Axes, counts: list[int], labels: list[str], colors: list[str], title: str) -> float:
    total = sum(counts)
    ax.set_title(title, fontsize=10)
    bottom = 0.0
    for n, label, color in zip(counts, labels, colors):
        percent = 100*n/total if total else 0.0
        ax.bar(0, percent, bottom=bottom, color=color, width=.65,
               label=f"{label}: {percent:.1f}%", edgecolor="white", linewidth=.5)
        if percent >= 6:
            ax.text(0, bottom+percent/2, f"{label}\n{percent:.1f}%", va="center",
                    ha="center", fontsize=8, fontweight="medium",
                    color="white" if color != COLORS["partial"] else "black")
        bottom += percent
    ax.set_ylim(0, 100)
    ax.set_xlim(-.54, .58)
    ax.set_xticks([])
    ax.set_ylabel("Images (%)", fontsize=9)
    ax.tick_params(axis="y", labelsize=8, length=2)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    # The legend retains low-prevalence categories that are too small to label.
    ax.legend(loc="lower center", bbox_to_anchor=(.5, -.17), ncol=1,
              frameon=False, fontsize=7.2, handlelength=1, columnspacing=.2)
    return bottom


def _plot_review_transition(ax: Axes, reviewed: pd.DataFrame,
                            n_expected: int) -> None:
    """Original (columns) vs corrected (rows), positivity cutoff 4."""
    reviewed = reviewed.loc[reviewed["correction_valid"].astype(str).str.lower().eq("true")].copy()
    n = len(reviewed)
    ax.set_title(f"Manual correction: {n:,}/{n_expected:,} discordances reviewed", fontsize=10)
    if n == 0:
        ax.axis("off")
        ax.text(.5, .5, "No completed, valid reviews", ha="center", va="center",
                transform=ax.transAxes, fontsize=10)
        return
    original = reviewed.unet_score.astype(int).ge(4)
    corrected = pd.to_numeric(reviewed.corrected_unet_score, errors="raise").astype(int).ge(4)
    # Rows = manually corrected, columns = original UNet.
    cm = pd.crosstab(corrected, original).reindex(index=[False, True], columns=[False, True], fill_value=0)
    values = cm.to_numpy()
    im = ax.imshow(values / n, cmap="Blues", interpolation="nearest", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            text = [["TN", "FP"], ["FN", "TP"]][i][j]
            fraction = values[i, j] / n
            ax.text(j, i, f"{text}\n{values[i,j]:,} ({fraction*100:.1f}%)",
                    ha="center", va="center", fontsize=9,
                    color="white" if fraction > .58 else "black")
    ax.set_xticks([0, 1], ["Negative", "Positive"])
    ax.set_yticks([0, 1], ["Negative", "Positive"])
    ax.tick_params(labelsize=8, length=0)
    ax.set_xlabel("Original UNet call", fontsize=9)
    ax.set_ylabel("Corrected call", fontsize=9)
    ax.set_aspect("equal")
    exact_unchanged = int(pd.to_numeric(reviewed.corrected_unet_score).eq(reviewed.unet_score).sum())
    binary_unchanged = int((original == corrected).sum())
    ax.text(.5, -0.27,
            f"Exact score unchanged: {exact_unchanged}/{n} ({exact_unchanged/n:.1%})\n"
            f"Positive/negative unchanged: {binary_unchanged}/{n} ({binary_unchanged/n:.1%})",
            ha="center", va="top", transform=ax.transAxes, fontsize=8)


def _plot_site_row(fig: Figure, slot: SubplotSpec, site: str,
                   letter: str, all_scores: pd.DataFrame,
                   reviewed: pd.DataFrame) -> None:
    outer = fig.add_subplot(slot)
    _panel_label(fig, outer, letter)
    inner = slot.subgridspec(1, 4, width_ratios=(1.34,.83,.83,1.25), wspace=.31)
    axs = [fig.add_subplot(inner[i]) for i in range(4)]
    site_df = all_scores.loc[all_scores["site"].eq(site)]
    site_reviews = reviewed.loc[reviewed["site"].eq(site)]
    if site_df.empty:
        raise ValueError(f"No scoring data for {site}")
    _plot_human_unet_confusion(axs[0], site_df, site)
    patterns = site_df.human_pattern.value_counts()
    _stacked_bar(axs[1], [int(patterns.get(k, 0)) for k in ("3:0","2:1","1:1:1")],
                 ["3:0", "2:1", "1:1:1"],
                 [COLORS["agree"], COLORS["partial"], COLORS["different"]],
                 "Human agreement")
    number_differ = int(site_df.unet_differs_median.astype(str).str.lower().eq("true").sum())
    agree = len(site_df) - number_differ
    _stacked_bar(axs[2], [agree, number_differ], ["Agree", "Disagree"],
                 [COLORS["agree"], COLORS["different"]],
                 "UNet vs human median")
    _plot_review_transition(axs[3], site_reviews, n_expected=number_differ)
    outer.set_title(site, loc="left", fontsize=12, fontweight="bold", pad=6)
    # Two thin connections emphasize that the manual review comes from the
    # disagreeing (red) portion of the preceding bar, NOT the entire cohort.
    if number_differ and len(site_reviews):
        fraction_agree = 100 * agree / len(site_df)
        for yA, yB in ((fraction_agree, .18), (100, .82)):
            line = ConnectionPatch((.34, yA), (0, yB), "data", "axes fraction",
                                   axesA=axs[2], axesB=axs[3], color=".6",
                                   lw=.7, zorder=-1, clip_on=False)
            line.set_in_layout(False)
            fig.add_artist(line)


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

        fig_sgs = gs.subgridspec(2, 2)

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

        fig_sgs = gs.subgridspec(2, 2)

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


    fig = plt.figure(figsize=(12.1, 9.6), layout="constrained")
    grid = GridSpec(3, 1, figure=fig, height_ratios=(1.35, 1.08, 1.08), hspace=.27)
    ab = grid[0].subgridspec(1, 2, wspace=.14)
    generate_subfigure_a(fig, fig.add_subplot(ab[0]), ab[0], "A")
    generate_subfigure_b(fig, fig.add_subplot(ab[1]), ab[1], "B")
    _plot_site_row(fig, grid[1], "Frankfurt", "C", scoring, reviewed)
    _plot_site_row(fig, grid[2], "Berlin", "D", scoring, reviewed)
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

