#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Split-violin plots of VDM MSE and normalized b0 MSE for all cohorts."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Dict, Iterable, List, Mapping, Sequence

# Avoid cache warnings on compute nodes with read-only home folders.
_MPL_CACHE = Path(tempfile.gettempdir()) / f"matplotlib-cache-{os.getuid()}"
_MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    }
)

@dataclass(frozen=True)
class DatasetSpec:

    name: str
    group: str
    csv_path: str

DATASETS: Sequence[DatasetSpec] = (
    DatasetSpec(
        "NIMH",
        "In-domain",
        "indomain_inference/test_on_NIMH/test_metrics_NIMH.csv",
    ),
    DatasetSpec(
        "QTAB",
        "In-domain",
        "indomain_inference/test_on_twins/test_metrics_twins.csv",
    ),
    DatasetSpec(
        "Hearing Loss",
        "In-domain",
        "indomain_inference/test_on_hearingloss/test_metrics_hearingloss.csv",
    ),
    DatasetSpec(
        "Upper Limb",
        "In-domain",
        "indomain_inference/test_on_upperlimb/test_metrics_upperlimb.csv",
    ),
    DatasetSpec(
        "CS-DSI",
        "External",
        "external_inference/CS-DSI/inference_csdsi/test_metrics_NIMH.csv",
    ),
    DatasetSpec(
        "MASSIVE",
        "External",
        "external_inference/MASSIVE/inference_massive/test_metrics_MASSIVE.csv",
    ),
    DatasetSpec(
        "Age-ility",
        "External",
        "external_inference/age-ility/inference_ageility/test_metrics_ageility.csv",
    ),
)

VDM_COLUMNS: Mapping[str, str] = {
    "Ours": "vdm_mse_ours_mm2",
    "Synb0": "vdm_mse_synb0_mm2",
}

B0_COLUMNS: Mapping[str, str] = {
    "Ours": "mse_b0_ours",
    "Synb0": "mse_b0_synb0",
    "Distorted": "mse_b0_distorted",
}

METHOD_COLORS: Mapping[str, str] = {
    "Ours": "#79C6B2",
    "Synb0": "#E7AD7F",
    "Distorted": "#9EA7AD",
}

EDGE_COLOR = "#414141"
GRID_COLOR = "#D9D9D9"
KDE_POINTS = 400
KDE_INITIAL_TAIL_BANDWIDTHS = 2.0
KDE_TAIL_STEP = 0.5
KDE_MAX_TAIL_BANDWIDTHS = 8.0
KDE_ENDPOINT_DENSITY_RATIO = 1e-3

def _required_columns() -> List[str]:
    """Return required metric columns in duplicate-free order."""

    return list(dict.fromkeys(B0_COLUMNS.values()))

def load_metrics(project_root: Path) -> Dict[str, pd.DataFrame]:
    """Load subject rows from all seven CSVs and validate their columns."""

    loaded: Dict[str, pd.DataFrame] = {}
    required = _required_columns()
    raw_path = (
        project_root
        / "raw_vdm_mse_results"
        / "table_ii_subject_level_raw_vdm_mse.csv"
    )
    if not raw_path.is_file():
        raise FileNotFoundError(
            f"Missing physical VDM MSE file:\n  {raw_path}\n"
            "Run `python compute_physical_vdm_mse.py` first."
        )
    raw_vdm = pd.read_csv(raw_path, dtype={"subject": str})

    for spec in DATASETS:
        csv_path = project_root / spec.csv_path
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Missing metrics CSV for {spec.name}:\n  {csv_path}\n"
                "Run that dataset's inference first or pass the correct "
                "--project-root."
            )

        # Inference writes its DataFrame index as the first unnamed column.
        frame = pd.read_csv(csv_path, index_col=0, dtype={"subject": str})
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {missing}")

        frame = frame.drop(index=["mean", "std"], errors="ignore")
        if "subject" in frame.columns:
            frame = frame.loc[frame["subject"].notna()].copy()

        raw_dataset = raw_vdm.loc[
            raw_vdm["dataset"].eq(spec.name),
            ["subject", *VDM_COLUMNS.values()],
        ].copy()
        frame = frame.merge(raw_dataset, on="subject", how="left", validate="one_to_one")
        if frame[list(VDM_COLUMNS.values())].isna().any().any():
            missing_subjects = frame.loc[
                frame[list(VDM_COLUMNS.values())].isna().any(axis=1), "subject"
            ].tolist()
            raise ValueError(
                f"Missing physical VDM MSE values for {spec.name}: {missing_subjects}"
            )

        for column in [*required, *VDM_COLUMNS.values()]:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

        all_metrics = [*required, *VDM_COLUMNS.values()]
        finite_row = np.isfinite(frame[all_metrics].to_numpy(dtype=float)).any(axis=1)
        frame = frame.loc[finite_row].copy()
        if frame.empty:
            raise ValueError(f"No finite subject-level metrics found in {csv_path}")

        loaded[spec.name] = frame

    return loaded

def _finite(values: Iterable[float]) -> np.ndarray:
    """Convert values to a non-empty finite NumPy array."""

    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        raise ValueError("A requested violin contains no finite values.")
    return array

def _draw_violin(
    ax: plt.Axes,
    values: np.ndarray,
    position: float,
    width: float,
    color: str,
    side: str = "full",
    log_scale: bool = True,
) -> None:
    """Draw a full/half violin with IQR, median, and mean indicators."""

    if side not in {"left", "right", "full"}:
        raise ValueError(f"Unknown violin side: {side}")

    if log_scale:
        if np.any(values <= 0):
            raise ValueError("Log-scale MSE violins require strictly positive values.")
        display_values = np.log10(values)
    else:
        display_values = values

    support, density = _kde_curve(display_values)
    half_width = 0.5 * width * density / np.max(density)
    if side == "left":
        body = ax.fill_betweenx(
            support, position - half_width, position, linewidth=0
        )
        direction = -1.0
    elif side == "right":
        body = ax.fill_betweenx(
            support, position, position + half_width, linewidth=0
        )
        direction = 1.0
    else:
        body = ax.fill_betweenx(
            support,
            position - half_width,
            position + half_width,
            linewidth=0,
        )
        direction = 0.0

    body.set_facecolor(color)
    body.set_edgecolor(EDGE_COLOR)
    body.set_linewidth(0.85)
    body.set_alpha(0.88)

    q1, median, q3 = np.percentile(display_values, [25, 50, 75])
    raw_mean = float(np.mean(values))
    mean = float(np.log10(raw_mean)) if log_scale else raw_mean

    iqr_x = position + direction * width * 0.065
    mean_x = position + direction * width * 0.24
    ax.vlines(iqr_x, q1, q3, color=EDGE_COLOR, linewidth=4.0, zorder=4)
    ax.scatter(
        [iqr_x],
        [median],
        marker="_",
        s=72,
        linewidths=1.4,
        color="white",
        zorder=5,
    )
    ax.scatter(
        [mean_x],
        [mean],
        s=18,
        color="black",
        edgecolors="white",
        linewidths=0.45,
        zorder=6,
    )

def _kde_curve(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a KDE curve with smoothly tapered, non-cropped tails."""

    if values.size < 2 or np.ptp(values) <= np.finfo(float).eps:
        center = float(values[0])
        bandwidth = max(abs(center) * 0.01, 1e-6)
        tail_width = max(
            KDE_INITIAL_TAIL_BANDWIDTHS,
            float(np.sqrt(-2.0 * np.log(KDE_ENDPOINT_DENSITY_RATIO))),
        )
        support = np.linspace(
            center - tail_width * bandwidth,
            center + tail_width * bandwidth,
            KDE_POINTS,
        )
        density = np.exp(-0.5 * ((support - center) / bandwidth) ** 2)
        return support, density

    kde = gaussian_kde(values, bw_method="scott")
    bandwidth = float(np.sqrt(kde.covariance[0, 0]))
    left_tail = KDE_INITIAL_TAIL_BANDWIDTHS
    right_tail = KDE_INITIAL_TAIL_BANDWIDTHS

    while True:
        support = np.linspace(
            float(np.min(values)) - left_tail * bandwidth,
            float(np.max(values)) + right_tail * bandwidth,
            KDE_POINTS,
        )
        density = kde(support)
        peak = float(np.max(density))
        left_complete = density[0] <= KDE_ENDPOINT_DENSITY_RATIO * peak
        right_complete = density[-1] <= KDE_ENDPOINT_DENSITY_RATIO * peak

        if left_complete and right_complete:
            return support, density
        if (
            left_complete or left_tail >= KDE_MAX_TAIL_BANDWIDTHS
        ) and (
            right_complete or right_tail >= KDE_MAX_TAIL_BANDWIDTHS
        ):
            return support, density
        if not left_complete:
            left_tail = min(
                left_tail + KDE_TAIL_STEP, KDE_MAX_TAIL_BANDWIDTHS
            )
        if not right_complete:
            right_tail = min(
                right_tail + KDE_TAIL_STEP, KDE_MAX_TAIL_BANDWIDTHS
            )

def _panel_values(
    metrics: Mapping[str, pd.DataFrame],
    method_columns: Mapping[str, str],
) -> List[np.ndarray]:
    """Collect every array displayed in one panel."""

    return [
        _finite(metrics[spec.name][column])
        for spec in DATASETS
        for column in method_columns.values()
    ]

def _set_panel_limits(
    ax: plt.Axes,
    arrays: Sequence[np.ndarray],
    log_scale: bool,
    log_ticks: Sequence[float],
) -> None:
    """Set panel limits from the full observed range without tail clipping."""

    if log_scale:
        if any(np.any(array <= 0) for array in arrays):
            raise ValueError("Log-scale MSE axes require strictly positive values.")
        display_arrays = [np.log10(array) for array in arrays]
        tick_values = np.asarray(log_ticks, dtype=float)
        tick_values = tick_values[tick_values > 0]
        tick_positions = np.log10(tick_values)
        supports = [_kde_curve(array)[0] for array in display_arrays]
        support_bounds = [(support[0], support[-1]) for support in supports]
        plot_lower = min(
            min(bound[0] for bound in support_bounds),
            float(tick_positions.min()),
        )
        plot_upper = max(
            max(bound[1] for bound in support_bounds),
            float(tick_positions.max()),
        )
        span = max(plot_upper - plot_lower, np.finfo(float).eps)
        ax.set_ylim(plot_lower - 0.02 * span, plot_upper + 0.03 * span)
        ax.set_yticks(tick_positions)
        ax.set_yticklabels([f"{value:g}" for value in tick_values])
    else:
        supports = [_kde_curve(array)[0] for array in arrays]
        support_bounds = [(support[0], support[-1]) for support in supports]
        lower = min(0.0, min(bound[0] for bound in support_bounds))
        upper = max(bound[1] for bound in support_bounds)
        span = max(upper - lower, np.finfo(float).eps)
        ax.set_ylim(lower - 0.02 * span, upper + 0.03 * span)

def _add_domain_groups(ax: plt.Axes, font_size: float = 8) -> None:
    """Add horizontal group bars above the first panel."""

    transform = ax.get_xaxis_transform()
    groups = (
        (-0.43, 3.43, "In-domain"),
        (3.57, 6.43, "External"),
    )
    for x1, x2, label in groups:
        y = 1.055
        ax.plot(
            [x1, x2],
            [y, y],
            transform=transform,
            color=EDGE_COLOR,
            linewidth=0.85,
            clip_on=False,
        )
        ax.text(
            (x1 + x2) / 2,
            y + 0.012,
            label,
            transform=transform,
            ha="center",
            va="bottom",
            fontsize=font_size,
            fontweight="semibold",
        )

def _style_axis(ax: plt.Axes, tick_label_size: float = 7.5) -> None:
    """Apply shared publication-style formatting."""

    ax.axvline(3.5, color="#666666", linestyle=(0, (4, 3)), linewidth=0.8)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="-", linewidth=0.55, alpha=0.65)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(EDGE_COLOR)
    ax.spines["bottom"].set_color(EDGE_COLOR)
    ax.tick_params(
        colors="#333333",
        width=0.7,
        length=3,
        labelsize=tick_label_size,
    )

def plot_mse_violins(
    metrics: Mapping[str, pd.DataFrame],
    output_dir: Path,
    basename: str,
    dpi: int,
    log_scale: bool,
    side_by_side: bool = False,
) -> tuple[Path, Path]:
    """Create and save the two-panel, seven-dataset split-violin figure."""

    output_dir.mkdir(parents=True, exist_ok=True)
    centers = np.arange(len(DATASETS), dtype=float)
    if side_by_side:
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(12.0, 4.0),
            gridspec_kw={"wspace": 0.16},
        )
    else:
        fig, axes = plt.subplots(
            2,
            1,
            figsize=(7.5, 6.2),
            sharex=True,
            gridspec_kw={"hspace": 0.13},
        )

    vdm_arrays = _panel_values(metrics, VDM_COLUMNS)
    b0_arrays = _panel_values(metrics, B0_COLUMNS)

    for center, spec in zip(centers, DATASETS):
        _draw_violin(
            axes[0],
            _finite(metrics[spec.name][VDM_COLUMNS["Ours"]]),
            position=center,
            width=0.70,
            color=METHOD_COLORS["Ours"],
            side="left",
            log_scale=log_scale,
        )
        _draw_violin(
            axes[0],
            _finite(metrics[spec.name][VDM_COLUMNS["Synb0"]]),
            position=center,
            width=0.70,
            color=METHOD_COLORS["Synb0"],
            side="right",
            log_scale=log_scale,
        )

    for center, spec in zip(centers, DATASETS):
        split_center = center - 0.10
        _draw_violin(
            axes[1],
            _finite(metrics[spec.name][B0_COLUMNS["Ours"]]),
            position=split_center,
            width=0.55,
            color=METHOD_COLORS["Ours"],
            side="left",
            log_scale=log_scale,
        )
        _draw_violin(
            axes[1],
            _finite(metrics[spec.name][B0_COLUMNS["Synb0"]]),
            position=split_center,
            width=0.55,
            color=METHOD_COLORS["Synb0"],
            side="right",
            log_scale=log_scale,
        )
        _draw_violin(
            axes[1],
            _finite(metrics[spec.name][B0_COLUMNS["Distorted"]]),
            position=center + 0.30,
            width=0.22,
            color=METHOD_COLORS["Distorted"],
            side="full",
            log_scale=log_scale,
        )

    _set_panel_limits(
        axes[0],
        vdm_arrays,
        log_scale,
        log_ticks=(0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100),
    )
    _set_panel_limits(
        axes[1],
        b0_arrays,
        log_scale,
        log_ticks=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05),
    )

    tick_label_size = 9 if side_by_side else 7.5
    axis_label_size = 11 if side_by_side else 9
    panel_label_size = 11 if side_by_side else 9
    domain_label_size = 9.5 if side_by_side else 8

    for panel_label, ax, ylabel in zip(
        ("a", "b"), axes, (r"VDM MSE (mm$^2$)", "Normalized b0 MSE")
    ):
        _style_axis(ax, tick_label_size=tick_label_size)
        ax.set_ylabel(ylabel, fontsize=axis_label_size)
        ax.text(
            0.008,
            0.97,
            panel_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=panel_label_size,
            fontweight="bold",
        )

    display_names = {
        "Hearing Loss": "Hearing\nLoss",
        "Upper Limb": "Upper\nLimb",
    }
    dataset_labels = [
        f"{display_names.get(spec.name, spec.name)}\n"
        f"n={len(metrics[spec.name])}"
        for spec in DATASETS
    ]

    if side_by_side:
        for ax in axes:
            _add_domain_groups(ax, font_size=domain_label_size)
            ax.set_xlim(-0.55, len(DATASETS) - 0.45)
            ax.set_xticks(centers)
            ax.set_xticklabels(dataset_labels)
        fig.subplots_adjust(left=0.06, right=0.995, bottom=0.18, top=0.84)
    else:
        _add_domain_groups(axes[0])
        axes[0].tick_params(axis="x", bottom=False)
        axes[1].set_xlim(-0.55, len(DATASETS) - 0.45)
        axes[1].set_xticks(centers)
        axes[1].set_xticklabels(dataset_labels)
        fig.subplots_adjust(left=0.105, right=0.99, bottom=0.115, top=0.865)

    png_path = output_dir / f"{basename}.png"
    pdf_path = output_dir / f"{basename}.pdf"
    pad_inches = 0.02 if side_by_side else 0.1
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)

    return png_path, pdf_path

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("/path/to/your/project_root/results"),
        help="Root containing indomain_inference/ and external_inference/ "
        "(default: directory containing this script).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory (default: project root).",
    )
    parser.add_argument(
        "--basename",
        default="seven_datasets_raw_vdm_mse_violin",
        help="Output filename without extension.",
    )
    parser.add_argument("--dpi", type=int, default=600, help="PNG resolution.")
    parser.add_argument(
        "--side-by-side",
        action="store_true",
        help="Place panels (a) and (b) in one horizontal row.",
    )
    parser.add_argument(
        "--linear-scale",
        action="store_true",
        help=(
            "Use linear y-axes. By default, log-scale axes retain the complete "
            "tails while keeping the central distributions readable."
        ),
    )
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive.")
    return args

def main() -> None:
    args = _parse_args()
    project_root = args.project_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else project_root
    )

    metrics = load_metrics(project_root)
    print("Loaded subject-level MSE metrics:")
    for spec in DATASETS:
        print(f"  {spec.group:9s} | {spec.name:12s}: {len(metrics[spec.name]):3d}")

    png_path, pdf_path = plot_mse_violins(
        metrics=metrics,
        output_dir=output_dir,
        basename=args.basename,
        dpi=args.dpi,
        log_scale=not args.linear_scale,
        side_by_side=args.side_by_side,
    )
    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")

if __name__ == "__main__":
    main()
