#!/usr/bin/env python3
"""Compact all-cohort version of the qualitative b0/VDM figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from plot_qualitative_results import (
    Case,
    VIEW_AXES,
    add_roi_circle,
    build_specs,
    crop_bounds,
    display_pixel_sizes,
    display_subject_id,
    find_b0_improvement_roi,
    normalize_to_limits,
    prepare_case,
    robust_normalize,
    slice_array,
    topup_display_limits,
    write_manifest,
)
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

B0_TITLES = ("T1w", "Distorted b0", "Synb0", "TOPUP", "3D-VDMNet")
VDM_TITLES = ("Synb0", "TOPUP", "3D-VDMNet")
B0_KEYS = ("t1", "distorted_b0", "synb0_b0", "topup_b0", "ours_b0")
VDM_KEYS = ("synb0_vdm", "topup_vdm", "ours_vdm")

def load_manifest_cases(
    manifests: Sequence[Path], repo_root: Path, project_root: Path
) -> List[Case]:
    """Recreate cases in the exact order and at the slices in the manifests."""
    specs = {spec.key: spec for spec in build_specs(repo_root, project_root)}
    cases: List[Case] = []
    seen = set()

    for manifest_path in manifests:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        for record in payload.get("datasets", []):
            key = str(record["dataset"])
            if key in seen:
                raise ValueError(f"Dataset {key!r} occurs in more than one manifest")
            if key not in specs:
                raise ValueError(f"Unknown dataset {key!r} in {manifest_path}")

            case = prepare_case(specs[key], str(record["subject"]))
            case.view = str(record["view"])
            if case.view not in VIEW_AXES:
                raise ValueError(f"Unsupported view {case.view!r} for {key}")
            case.axis = int(record["canonical_voxel_axis"])
            expected_axis = VIEW_AXES[case.view]
            if case.axis != expected_axis:
                raise ValueError(
                    f"{key}: manifest axis {case.axis} does not match "
                    f"{case.view} axis {expected_axis}"
                )
            case.slice_index = int(record["canonical_voxel_slice"])
            if not 0 <= case.slice_index < case.shape[case.axis]:
                raise ValueError(
                    f"{key}: slice {case.slice_index} is outside shape {case.shape}"
                )
            case.selection_score = float(record.get("selection_score", np.nan))
            cases.append(case)
            seen.add(key)

    if not cases:
        raise ValueError("The supplied manifests contain no datasets")
    return cases

def _row_height_ratios(cases: Sequence[Case]) -> List[float]:
    ratios: List[float] = []
    for case in cases:
        row_slice, col_slice = crop_bounds(case.b0_mask, case.axis)
        panel_rows = int(row_slice.stop - row_slice.start)
        panel_cols = int(col_slice.stop - col_slice.start)
        row_spacing, col_spacing = display_pixel_sizes(case)
        physical_aspect = (
            panel_rows * row_spacing / max(panel_cols * col_spacing, 1e-6)
        )
        ratios.append(float(np.clip(physical_aspect, 0.48, 1.0)))
    return ratios

def _clean_image_axis(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

def plot_compact_figure(cases: Sequence[Case], output: Path, dpi: int) -> None:
    """Render all B0 and VDM panels in one row per dataset."""
    if not cases:
        raise ValueError("At least one dataset is required")

    b0_cmap = plt.get_cmap("gray").copy()
    b0_cmap.set_bad("black")
    vdm_cmap = plt.get_cmap("gray").copy()
    vdm_cmap.set_bad("black")

    height_ratios = _row_height_ratios(cases)
    fig_height = 0.36 + 1.18 * sum(height_ratios)
    fig = plt.figure(figsize=(11.0, fig_height), facecolor="white")
    grid = fig.add_gridspec(
        len(cases), 9,
        width_ratios=(1, 1, 1, 1, 1, 0.72, 1, 1, 1),
        height_ratios=height_ratios,
        left=0.086, right=0.942, bottom=0.022, top=0.955,
        wspace=0.055, hspace=0.065,
    )
    axes = np.empty((len(cases), 9), dtype=object)
    for row in range(len(cases)):
        for col in range(9):
            axes[row, col] = fig.add_subplot(grid[row, col])
            if col == 5:
                axes[row, col].axis("off")

    for col, title in enumerate(B0_TITLES):
        axes[0, col].set_title(title, fontsize=9.5, fontweight="semibold", pad=6)
    for offset, title in enumerate(VDM_TITLES, start=6):
        axes[0, offset].set_title(title, fontsize=9.5, fontweight="semibold", pad=6)

    colorbar_records: List[
        Tuple[int, plt.AxesImage, plt.AxesImage, Dict[str, Tuple[float, float]]]
    ] = []

    for row, case in enumerate(cases):
        limits = topup_display_limits(case)
        b0_norm = Normalize(*limits["b0"], clip=True)
        vdm_norm = Normalize(*limits["vdm"], clip=True)
        t1_normalized = robust_normalize(case.images["t1"], case.mask)
        row_slice, col_slice = crop_bounds(case.b0_mask, case.axis)
        row_spacing, col_spacing = display_pixel_sizes(case)
        aspect = row_spacing / col_spacing

        roi_normalized = {
            key: normalize_to_limits(case.images[key], limits["b0"])
            for key in ("distorted_b0", "synb0_b0", "topup_b0", "ours_b0")
        }
        for key in ("synb0_b0", "topup_b0", "ours_b0"):
            roi_normalized[key] = np.where(case.b0_mask, roi_normalized[key], 0.0)
        case.improvement_roi = find_b0_improvement_roi(
            case, roi_normalized, row_slice, col_slice
        )

        b0_artist = None
        for col, key in enumerate(B0_KEYS):
            ax = axes[row, col]
            ax.set_facecolor("black")
            if key == "t1":
                panel = slice_array(
                    t1_normalized, case.axis, case.slice_index
                )[row_slice, col_slice]
                ax.imshow(
                    panel, cmap="gray", vmin=0.0, vmax=1.0,
                    interpolation="nearest", origin="upper", aspect=aspect,
                )
            else:
                panel = slice_array(
                    case.images[key], case.axis, case.slice_index
                )[row_slice, col_slice]
                source_mask = case.mask if key == "distorted_b0" else case.b0_mask
                panel_mask = slice_array(
                    source_mask, case.axis, case.slice_index
                )[row_slice, col_slice]
                panel = np.where(panel_mask, panel, np.nan)
                b0_artist = ax.imshow(
                    panel, cmap=b0_cmap, norm=b0_norm,
                    interpolation="nearest", origin="upper", aspect=aspect,
                )
            ax.set_anchor("C")
            _clean_image_axis(ax)

        if case.improvement_roi is not None:
            for col in range(1, 5):
                add_roi_circle(axes[row, col], case.improvement_roi)

        vdm_mask = slice_array(
            case.mask, case.axis, case.slice_index
        )[row_slice, col_slice]
        vdm_artist = None
        for offset, key in enumerate(VDM_KEYS, start=6):
            ax = axes[row, offset]
            ax.set_facecolor("black")
            panel = slice_array(
                case.images[key], case.axis, case.slice_index
            )[row_slice, col_slice]
            panel = np.where(vdm_mask, panel, np.nan)
            vdm_artist = ax.imshow(
                panel, cmap=vdm_cmap, norm=vdm_norm,
                interpolation="nearest", origin="upper", aspect=aspect,
            )
            ax.set_anchor("C")
            _clean_image_axis(ax)

        axes[row, 0].set_ylabel(
            f"{case.spec.label}\n{display_subject_id(case)}",
            rotation=0, ha="right", va="center", fontsize=7.8,
            fontweight="semibold", labelpad=7,
        )
        if b0_artist is None or vdm_artist is None:
            raise RuntimeError(f"{case.spec.key}: B0 or VDM panels were not plotted")
        colorbar_records.append((row, b0_artist, vdm_artist, limits))

    fig.canvas.draw()
    for row, b0_artist, vdm_artist, limits in colorbar_records:
        b0_last = axes[row, 4].get_position()
        spacer = axes[row, 5].get_position()
        vdm_first = axes[row, 6].get_position()
        vdm_last = axes[row, 8].get_position()

        bar_height = 0.76 * b0_last.height
        bar_y = b0_last.y0 + 0.12 * b0_last.height
        b0_cax = fig.add_axes([
            b0_last.x1 + 0.18 * (spacer.x1 - b0_last.x1),
            bar_y, 0.0055, bar_height,
        ])
        b0_colorbar = fig.colorbar(b0_artist, cax=b0_cax, orientation="vertical")
        b0_colorbar.set_ticks(list(limits["b0"]))
        b0_colorbar.ax.tick_params(labelsize=4.7, length=2, pad=1)

        fig.text(
            b0_cax.get_position().x1 + 0.020,
            0.5 * (b0_last.y0 + b0_last.y1),
            "b0", rotation=90, ha="center", va="center", fontsize=6.2,
        )
        fig.text(
            vdm_first.x0 - 0.004,
            0.5 * (vdm_first.y0 + vdm_first.y1),
            "VDM", ha="right", va="center", fontsize=7.2, color="0.35",
        )

        vdm_cax = fig.add_axes([
            vdm_last.x1 + 0.012,
            bar_y, 0.0055, bar_height,
        ])
        vdm_colorbar = fig.colorbar(vdm_artist, cax=vdm_cax, orientation="vertical")
        vdm_colorbar.set_ticks(list(limits["vdm"]))
        vdm_colorbar.set_label("VDM (mm)", fontsize=5.8, labelpad=2)
        vdm_colorbar.ax.tick_params(labelsize=4.7, length=2, pad=1)

    for row in range(len(cases) - 1):
        upper_bottom = axes[row, 0].get_position().y0
        lower_top = axes[row + 1, 0].get_position().y1
        y = 0.5 * (upper_bottom + lower_top)
        split_boundary = (
            cases[row].spec.split != cases[row + 1].spec.split
        )
        fig.add_artist(Line2D(
            [0.0, 1.0], [y, y], transform=fig.transFigure,
            color="0.45" if split_boundary else "0.78",
            linewidth=1.7 if split_boundary else 0.7,
        ))

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor="white")
    plt.close(fig)

def enrich_manifest(
    manifest_path: Path, source_manifests: Sequence[Path]
) -> None:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["layout"] = (
        "Compact combined layout: one row per dataset; T1w/distorted/corrected "
        "B0 panels on the left and the three corresponding VDM panels on the right."
    )
    payload["source_manifests"] = [str(path.resolve()) for path in source_manifests]
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

def main() -> None:
    repo_default = Path("/path/to/your/project_root/results")
    results_default = repo_default / "qualitative_results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root", type=Path, default=repo_default,
        help="Repository root containing the inference directories.",
    )
    parser.add_argument(
        "--project-root", type=Path, default=None,
        help="Project root containing train_data and external_data.",
    )
    parser.add_argument(
        "--manifest", type=Path, action="append", default=None,
        help="Source manifest; repeat to control dataset order.",
    )
    parser.add_argument(
        "--output", type=Path,
        default=results_default / "qualitative_b0_vdm_combined.png",
        help="Output path for the additional compact figure.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    repo_root = args.repo_root.expanduser().resolve()
    project_root = (
        args.project_root.expanduser().resolve()
        if args.project_root is not None
        else repo_root.parent
    )
    manifests = args.manifest or [
        results_default / "qualitative_b0_vdm_internal_manifest.json",
        results_default / "qualitative_b0_vdm_external_manifest.json",
    ]
    manifests = [path.expanduser().resolve() for path in manifests]
    output = args.output.expanduser().resolve()

    print("Loading the cases recorded in the existing qualitative manifests ...")
    cases = load_manifest_cases(manifests, repo_root, project_root)
    for case in cases:
        print(
            f"  {case.spec.key:12s} {display_subject_id(case):16s} "
            f"{case.view:8s} slice {case.slice_index}"
        )

    print(f"Rendering compact combined figure: {output}")
    plot_compact_figure(cases, output, args.dpi)
    manifest_path = write_manifest(cases, output)
    enrich_manifest(manifest_path, manifests)
    print(f"Saved figure:   {output}")
    print(f"Saved manifest: {manifest_path}")

if __name__ == "__main__":
    main()
