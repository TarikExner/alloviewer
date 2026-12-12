"""Plot validation measurements and an example simulated tile."""
import os

import h5py
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, SubplotSpec
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes

from alloviewer.image_analysis.config import UNET_CONFIG
from alloviewer.image_analysis.segmenter import SegmenterUNet

from . import figure_config as cfg
from . import figure_utils as utils
from .figure_data_generation import (
    fetch_image_with_targets,
    get_validation_data,
    segment_image_unet,
)


def _load_original_rgb(h5_path: str, index: int, tile_idx: int) -> np.ndarray:
    """Read a simulated tile without intensity adjustment.

    Parameters
    ----------
    h5_path : str
        HDF5 file containing the imgs dataset.
    index : int
        Sample within the dataset.
    tile_idx : int
        Index of the tile within the selected scene.

    Returns
    -------
    numpy.ndarray
        Finite float32 RGB array with channels last and values in [0, 1].
    """

    with h5py.File(h5_path, "r") as h5:
        raw = np.asarray(h5["imgs"][index])

    # Select tile if the stored sample contains multiple tiles.
    if raw.ndim == 4:
        raw = raw[tile_idx]

    # Convert CHW -> HWC without changing the RGB values.
    if raw.ndim != 3:
        raise ValueError(f"Unexpected image shape: {raw.shape}")

    if raw.shape[0] == 3:
        raw = np.moveaxis(raw, 0, -1)
    elif raw.shape[-1] != 3:
        raise ValueError(f"Expected RGB image, got {raw.shape}")

    rgb = raw.astype(np.float32, copy=False)

    if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError(
            f"Unexpected RGB range: [{rgb.min()}, {rgb.max()}]"
        )

    return rgb

def _generate_main_figure(
    data: pd.DataFrame,
    img: np.ndarray,
    tgts: np.ndarray,
    preds: np.ndarray,
    figure_output_dir: str = "",
    figure_name: str = "",
    
):

    """Assemble and save the figure showing UNet validation metrics and predicted target maps.

    Parameters
    ----------
    data : pandas.DataFrame
        Input data consumed by this analysis or plotting operation.
    img : numpy.ndarray
        Input image array.
    tgts : numpy.ndarray
        Target arrays aligned with the corresponding image tiles.
    preds : numpy.ndarray
        Model predictions aligned with the corresponding image tiles.
    figure_output_dir : str
        Directory in which the figure files are written. Default is ``''``.
    figure_name : str
        Base name used for the output figure files. Default is ``''``.

    Notes
    -----
    Creates Matplotlib subplots and writes the figure outputs selected in this module. Figure input data is supplied by the enclosing preparation workflow.
    """
    def generate_subfigure_a(
        fig: Figure, ax: Axes, gs: SubplotSpec, subfigure_label
    ) -> None:
        """Draw panel A of Figure S6 on the supplied figure and subplot grid.

        Parameters
        ----------
        fig : Figure
            Matplotlib figure containing the subplot grid.
        ax : Axes
            Matplotlib axis receiving the plot or formatting changes.
        gs : SubplotSpec
            Subplot specification defining the area available to this panel.
        subfigure_label : str or None
            Panel label drawn next to the subplot.

        Notes
        -----
        Uses the panel data and display settings prepared by this module. Adds artists to the supplied Matplotlib figure.
        """
        ax.axis("off")
        utils.figure_label(ax, subfigure_label, x=0)
        fig_sgs = gs.subgridspec(1, 4)

        plot_params = {
            "data": data,
        }
        
        mask_iou_plot = fig.add_subplot(fig_sgs[0])
        sns.violinplot(**plot_params, y = "mask_iou", ax = mask_iou_plot)
        mask_iou_plot.set_xlabel("")
        mask_iou_plot.set_ylabel("")
        mask_iou_plot.set_title("Mask Jaccard Score", fontsize = cfg.TITLE_SIZE)
        mask_iou_plot.set_ylim(-0.1, 1.15)

        boundary_plot = fig.add_subplot(fig_sgs[1])
        sns.violinplot(**plot_params, y = "boundary_f1", ax = boundary_plot)
        boundary_plot.set_xlabel("")
        boundary_plot.set_ylabel("")
        boundary_plot.set_title("Boundary F1 Score", fontsize = cfg.TITLE_SIZE)
        boundary_plot.set_ylim(-0.1, 1.15)

        center_plot = fig.add_subplot(fig_sgs[2])
        sns.violinplot(**plot_params, y = "center_f1", ax = center_plot)
        center_plot.set_xlabel("")
        center_plot.set_ylabel("")
        center_plot.set_title("Center F1 Score", fontsize = cfg.TITLE_SIZE)
        center_plot.set_ylim(-0.1, 1.15)


        energy_plot = fig.add_subplot(fig_sgs[3])
        sns.violinplot(**plot_params, y = "energy_ssim", ax = energy_plot)
        energy_plot.set_xlabel("")
        energy_plot.set_ylabel("")
        energy_plot.set_title("Energy SSIM score", fontsize = cfg.TITLE_SIZE)
        energy_plot.set_ylim(-0.1, 1.15)

    def generate_subfigure_b(
        fig: Figure, ax: Axes, gs: SubplotSpec, subfigure_label
    ) -> None:
        # Label + prepare subgrid
        """Draw panel B of Figure S6 on the supplied figure and subplot grid.

        Parameters
        ----------
        fig : Figure
            Matplotlib figure containing the subplot grid.
        ax : Axes
            Matplotlib axis receiving the plot or formatting changes.
        gs : SubplotSpec
            Subplot specification defining the area available to this panel.
        subfigure_label : str or None
            Panel label drawn next to the subplot.

        Notes
        -----
        Uses the panel data and display settings prepared by this module. Adds artists to the supplied Matplotlib figure.
        """
        ax.axis("off")
        utils.figure_label(ax, subfigure_label, x=0)
    
        # 2x5 grid: row 0 = image + GT masks, row 1 = image + predicted masks
        fig_sgs = gs.subgridspec(2, 5, wspace=0.04, hspace=0.10)
    
        titles = ["Image", "Cell mask", "Cell boundary", "Cell centers", "Energy"]
        pred_keys = ["cell", "bound", "center", "energy"]
    
        # inset settings
        inset_centers = (250, 250)
        inset_box_px = 96
        inset_zoom = 3.0
    
        H, W = img.shape[:2]
        default_center = (H // 2, W // 2)
    
        if inset_centers is None:
            centers = [default_center] * 5
        elif isinstance(inset_centers, tuple) and len(inset_centers) == 2:
            centers = [tuple(map(int, inset_centers))] * 5
        else:
            # list of 5 centers
            centers = [tuple(map(int, c)) for c in inset_centers]
    
        def _add_inset_top_right(ax_in, arr, center, is_target: bool):
            """Draw a top-right zoomed crop centered on the supplied image coordinates.

            Parameters
            ----------
            ax_in : matplotlib.axes.Axes
                Matplotlib axis receiving the inset.
            arr : numpy.ndarray
                Image or label array with spatial dimensions first and optional trailing channels.
            center : tuple of float
                Center coordinates in (row, column) order, in pixels.
            is_target : bool
                Whether the displayed array is a target mask and requires discrete-label
                interpolation.
            """
            cy, cx = center
            half = inset_box_px // 2
            y0 = int(np.clip(cy - half, 0, arr.shape[0] - 1))
            x0 = int(np.clip(cx - half, 0, arr.shape[1] - 1))
            y1 = int(np.clip(y0 + inset_box_px, 1, arr.shape[0]))
            x1 = int(np.clip(x0 + inset_box_px, 1, arr.shape[1]))
    
            axins = zoomed_inset_axes(ax_in, zoom=inset_zoom, loc="upper right", borderpad=0.2)
            if is_target:
                axins.imshow(arr, cmap="jet", interpolation="nearest")
            else:
                axins.imshow(arr, interpolation="nearest")
            axins.set_xlim(x0, x1)
            axins.set_ylim(y1, y0)  # flip y for image coords
            axins.set_xticks([])
            axins.set_yticks([])
            for sp in axins.spines.values():
                sp.set_linewidth(0.8)
                sp.set_edgecolor("white")
    
        # ---- first row: image + GT masks ----
        # column 0: RGB image
        ax_img_gt = fig.add_subplot(fig_sgs[0, 0])
        ax_img_gt.imshow(img)
        ax_img_gt.set_title(titles[0], fontsize=9)
        ax_img_gt.set_xticks([])
        ax_img_gt.set_yticks([])
        for sp in ax_img_gt.spines.values():
            sp.set_visible(False)
        _add_inset_top_right(ax_img_gt, img, centers[0], is_target=False)
    
        # columns 1..4: GT masks
        for c in range(4):
            ax_gt = fig.add_subplot(fig_sgs[0, c + 1])
            ax_gt.imshow(tgts[..., c], cmap="jet", interpolation="nearest")
            ax_gt.set_title(titles[c + 1], fontsize=9)
            ax_gt.set_xticks([])
            ax_gt.set_yticks([])
            for sp in ax_gt.spines.values():
                sp.set_visible(False)
            _add_inset_top_right(ax_gt, tgts[..., c], centers[c + 1], is_target=True)
    
        # optional row label
        ax_img_gt.set_ylabel("ground truth", fontsize=8)
    
        # ---- second row: image + predicted masks ----
        # column 0: RGB image again (for visual reference)
        ax_img_pred = fig.add_subplot(fig_sgs[1, 0])
        ax_img_pred.imshow(img)
        ax_img_pred.set_title(titles[0], fontsize=9)
        ax_img_pred.set_xticks([])
        ax_img_pred.set_yticks([])
        for sp in ax_img_pred.spines.values():
            sp.set_visible(False)
        _add_inset_top_right(ax_img_pred, img, centers[0], is_target=False)
    
        # columns 1..4: predicted masks, matching order of GT channels
        for c, key in enumerate(pred_keys):
            arr_pred = preds[key]
            ax_pred = fig.add_subplot(fig_sgs[1, c + 1])
            ax_pred.imshow(arr_pred, cmap="jet", interpolation="nearest")
            ax_pred.set_title(f"{titles[c + 1]} (pred)", fontsize=9)
            ax_pred.set_xticks([])
            ax_pred.set_yticks([])
            for sp in ax_pred.spines.values():
                sp.set_visible(False)
            _add_inset_top_right(ax_pred, arr_pred, centers[c + 1], is_target=True)
    
        # optional row label
        ax_img_pred.set_ylabel("prediction", fontsize=8)


    
    fig = plt.figure(
        layout="constrained", figsize=(cfg.FIGURE_WIDTH_FULL, cfg.FIGURE_HEIGHT_HALF)
    )
    gs = GridSpec(ncols=5, nrows=2, figure=fig, height_ratios=[1,2])
    a_coords = gs[0, :]
    b_coords = gs[1, :]

    fig_a = fig.add_subplot(a_coords)
    fig_b = fig.add_subplot(b_coords)

    generate_subfigure_a(fig, fig_a, a_coords, "A")
    generate_subfigure_b(fig, fig_b, b_coords, "B")

    os.makedirs(figure_output_dir, exist_ok=True)

    pdf_path = os.path.join(figure_output_dir, f"{figure_name}.pdf")
    png_path = os.path.join(figure_output_dir, f"{figure_name}.png")

    plt.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")

    plt.close()

    return


def figure_S6_generation(
    figure_output_dir: str,
    model_output_dir: str,
    validation_results_dir: str,
    h5_path: str,
    **kwargs
):

    """Load the small UNet test example and generate Figure S6.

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
    **kwargs : dict
        Additional options accepted by the shared figure-generation interface.
    """
    data = get_validation_data(validation_results_dir,
                               mode = "testing",
                               unet_size = "small",
                               seg_method = "inst_seg",
                               comparison_images = "tiles")

    h5_path = os.path.join(h5_path, "tiles_test.h5")

    rgb, tgts = fetch_image_with_targets(
        h5_path=h5_path,
        index=19,
        tile_idx=6,
        image_key="imgs",
        target_key="tgts",
        resize_to=(512,512),
        target_resize_to=None,
        return_channel_last=True,
    )
    rgb_original = _load_original_rgb(
        h5_path=h5_path,
        index=19,
        tile_idx=6,
    )

    unet_base_config = UNET_CONFIG
    segmenter_class = SegmenterUNet
    
    unet_base_config = unet_base_config.copy()
    unet_base_config["normalize"] = True
    preds = segment_image_unet(
        models_dir = model_output_dir,
        img = rgb,
        unet_base_config=unet_base_config,
        segmenter_class=segmenter_class
    )

    _generate_main_figure(
        figure_output_dir=figure_output_dir,
        figure_name="Figure_S6",
        data=data,
        img=rgb_original,
        tgts=tgts,
        preds=preds,
    )
