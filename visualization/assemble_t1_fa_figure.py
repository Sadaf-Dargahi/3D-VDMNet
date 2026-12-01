#!/usr/bin/env python3
"""Create a two-row qualitative T1/FA overlay comparison."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

# Matplotlib's default cache location is read-only on some compute nodes.
_cache_dir = Path(tempfile.gettempdir()) / f"matplotlib-{os.getuid()}"
_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_dir))

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

DATASETS = (
    ("NIMH", "NIMH\nSUBJECT_ID"),
    ("ageility", "AGE-ility\nSUBJECT_ID"),
)

METHODS = (
    ("ours", "Ours"),
    ("synb0", "Synb0"),
    ("topup", "TOPUP"),
)

def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Arrange T1 images with FA overlays in a 2 x 3 figure."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=script_dir,
        help="Directory containing the PNG screenshots (default: script directory).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir / "qualitative_T1_FA_comparison.png",
        help="Output PNG path.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output resolution in dots per inch (default: 300).",
    )
    parser.add_argument(
        "--keep-margins",
        action="store_true",
        help="Keep the original black margins around each FSLeyes screenshot.",
    )
    return parser.parse_args()

def find_screenshot(input_dir: Path, dataset: str, method: str) -> Path:
    pattern = f"T1_FA_{dataset}_*_{method}.png"
    matches = sorted(input_dir.glob(pattern))
    if len(matches) != 1:
        found = ", ".join(path.name for path in matches) or "none"
        raise RuntimeError(
            f"Expected one image matching '{pattern}'; found: {found}"
        )
    return matches[0]

def crop_viewer_canvas(image: Image.Image) -> Image.Image:
    """Remove the black canvas without clipping peripheral anatomy."""
    rgb = np.asarray(image.convert("RGB"))
    non_black = np.max(rgb, axis=2) > 12

    # Use every foreground pixel when determining the bounds. A row-density
    # threshold clips the narrow inferior anatomy in the AGE-ility images.
    y_indices, x_indices = np.nonzero(non_black)
    if len(x_indices) == 0:
        return image

    x0, x1 = int(x_indices.min()), int(x_indices.max()) + 1
    y0, y1 = int(y_indices.min()), int(y_indices.max()) + 1

    pad_x = max(4, round((x1 - x0) * 0.02))
    pad_y = max(4, round((y1 - y0) * 0.02))
    box = (
        max(0, x0 - pad_x),
        max(0, y0 - pad_y),
        min(image.width, x1 + pad_x),
        min(image.height, y1 + pad_y),
    )
    return image.crop(box)

def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    figure, axes = plt.subplots(2, 3, figsize=(15, 7.5), facecolor="white")

    for row, (dataset_key, dataset_label) in enumerate(DATASETS):
        for column, (method_key, method_label) in enumerate(METHODS):
            image_path = find_screenshot(input_dir, dataset_key, method_key)
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                if not args.keep_margins:
                    image = crop_viewer_canvas(image)
                axes[row, column].imshow(image)

            axes[row, column].set_axis_off()
            if row == 0:
                axes[row, column].set_title(
                    method_label, fontsize=18, fontweight="bold", pad=10
                )

        axes[row, 0].text(
            -0.09,
            0.5,
            dataset_label,
            transform=axes[row, 0].transAxes,
            rotation=90,
            va="center",
            ha="center",
            fontsize=18,
            fontweight="bold",
        )

    figure.subplots_adjust(
        left=0.07,
        right=0.995,
        bottom=0.03,
        top=0.93,
        wspace=0.025,
        hspace=0.10,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(figure)

    print(f"Saved PNG: {output}")
    print(f"Saved PDF: {output.with_suffix('.pdf')}")

if __name__ == "__main__":
    main()
