#!/usr/bin/env python3
"""Compute per-subject Bhattacharyya coefficients between VDM distributions."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np

HERE = Path("/path/to/your/project_root/results")
INFERENCE_ROOT = HERE / "indomain_inference"
TRAIN_DATA_ROOT = Path("/path/to/your/project_root/train_data")
EXTERNAL_SOURCE_ROOT = HERE.parent / "external_data"

INTERNAL_DATASETS = ("NIMH", "twins", "hearingloss", "upperlimb")
EXTERNAL_DATASETS = ("CS-DSI", "MASSIVE", "Age-ility")
EXTERNAL_CONFIG = {
    "CS-DSI": {
        "source_dir": EXTERNAL_SOURCE_ROOT / "CS-DSI",
        "inference_dir": HERE / "external_inference" / "CS-DSI" / "inference_csdsi",
        "mask_tmpl": "AP_sub-{subject}_d_t1mask_b0space_t1fs.nii.gz",
        "topup_tmpl": "sub-{subject}_VDM.nii.gz",
    },
    "MASSIVE": {
        "source_dir": EXTERNAL_SOURCE_ROOT / "MASSIVE",
        "inference_dir": HERE / "external_inference" / "MASSIVE" / "inference_massive",
        "mask_tmpl": "AP_ses_{subject}_d_t1mask_b0space_t1fs.nii.gz",
        "topup_tmpl": "ses_{subject}_MASSIVE_TU_VDM.nii.gz",
    },
    "Age-ility": {
        "source_dir": EXTERNAL_SOURCE_ROOT / "age-ility",
        "inference_dir": HERE / "external_inference" / "age-ility" / "inference_ageility",
        "mask_tmpl": "AP_{subject}_d_t1mask_b0space_t1fs.nii.gz",
        "topup_tmpl": "{subject}_ageility_TU_VDM.nii.gz",
    },
}

DEFAULT_BINS = 120
LOW_PERCENTILE = 0.5
HIGH_PERCENTILE = 99.5
OUTPUT_COLUMNS = (
    "data_group",
    "dataset",
    "subject",
    "mask_voxels",
    "topup_finite_voxels",
    "ours_finite_voxels",
    "synb0_finite_voxels",
    "histogram_bins",
    "histogram_low_mm",
    "histogram_high_mm",
    "bhattacharyya_coefficient_tu_vs_ours",
    "bhattacharyya_coefficient_tu_vs_synb0",
)

def load_volume(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)

def prediction_subject_ids(prediction_dir: Path) -> list[str]:
    """Read subject IDs from saved proposed-method VDM filenames."""
    suffix = "_predicted_vdm.nii.gz"
    return [
        path.name[len("sub_") : -len(suffix)]
        for path in sorted(prediction_dir.glob(f"sub_*{suffix}"))
    ]

def internal_paths(dataset: str, subject: str) -> dict[str, Path]:
    """Return mask and VDM paths for one internal subject."""
    inference_dir = INFERENCE_ROOT / f"test_on_{dataset}"
    preprocessing = TRAIN_DATA_ROOT / dataset / "data_preprocessing_AP"
    topup_dir = TRAIN_DATA_ROOT / dataset / "TOPUP" / "TOPUP_VDM_B0" / "VDM"
    if dataset == "NIMH":
        topup_name = f"sub-{subject}_VDM.nii.gz"
    else:
        topup_name = f"sub-{subject}_{dataset}_TU_VDM.nii.gz"
    return {
        "mask": preprocessing
        / "d_t1mask_b0space_t1fs"
        / f"AP_sub-{subject}_d_t1mask_b0space_t1fs.nii.gz",
        "topup": topup_dir / topup_name,
        "ours": inference_dir
        / "test_predictions"
        / f"sub_{subject}_predicted_vdm.nii.gz",
        "synb0": inference_dir
        / "synb0_predictions"
        / f"sub_{subject}_synb0_vdm.nii.gz",
    }

def external_paths(dataset: str, subject: str) -> dict[str, Path]:
    """Return mask and VDM paths for one external subject/session."""
    config = EXTERNAL_CONFIG[dataset]
    source_dir = config["source_dir"]
    inference_dir = config["inference_dir"]
    return {
        "mask": source_dir
        / "data_preprocessing_AP"
        / "d_t1mask_b0space_t1fs"
        / config["mask_tmpl"].format(subject=subject),
        "topup": source_dir
        / "TOPUP"
        / "TOPUP_VDM_B0"
        / "VDM"
        / config["topup_tmpl"].format(subject=subject),
        "ours": inference_dir
        / "test_predictions"
        / f"sub_{subject}_predicted_vdm.nii.gz",
        "synb0": inference_dir
        / "synb0_predictions"
        / f"sub_{subject}_synb0_vdm.nii.gz",
    }

def shared_histogram_edges(
    arrays: Iterable[np.ndarray], bins: int
) -> np.ndarray:
    """Return robust shared edges for all three distributions of a subject."""
    combined = np.concatenate(tuple(arrays))
    low, high = np.percentile(combined, (LOW_PERCENTILE, HIGH_PERCENTILE))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low, high = float(np.min(combined)), float(np.max(combined))
    if high <= low:
        # Three identical constant distributions should have coefficient one.
        pad = max(abs(float(low)) * 1e-6, 1e-6)
        low, high = float(low) - pad, float(high) + pad
    return np.linspace(float(low), float(high), bins + 1, dtype=np.float64)

def histogram_pmf(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Estimate a PMF while retaining values outside the robust display range."""
    clipped = np.clip(values, edges[0], edges[-1])
    counts, _ = np.histogram(clipped, bins=edges)
    total = counts.sum()
    if total == 0:
        raise ValueError("Cannot form a histogram from an empty array")
    return counts.astype(np.float64) / float(total)

def bhattacharyya_coefficient(p: np.ndarray, q: np.ndarray) -> float:
    """Return the Bhattacharyya coefficient for two discrete PMFs."""
    coefficient = float(np.sum(np.sqrt(p * q)))
    # Round-off can put a theoretically bounded coefficient just above one.
    return float(np.clip(coefficient, 0.0, 1.0))

def compute_subject(
    data_group: str,
    dataset: str,
    subject: str,
    paths: dict[str, Path],
    bins: int,
) -> dict[str, object]:
    """Compute both TOPUP-referenced coefficients for one subject."""
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing input(s): " + ", ".join(missing))

    mask = load_volume(paths["mask"]) > 0.5
    if not np.any(mask):
        raise ValueError(f"Empty mask for {dataset}/{subject}")

    values: dict[str, np.ndarray] = {}
    for method in ("topup", "ours", "synb0"):
        volume = load_volume(paths[method])
        if volume.shape != mask.shape:
            raise ValueError(
                f"Shape mismatch for {dataset}/{subject}/{method}: "
                f"{volume.shape} versus mask {mask.shape}"
            )
        masked = volume[mask]
        values[method] = masked[np.isfinite(masked)].astype(
            np.float64, copy=False
        )
        if values[method].size == 0:
            raise ValueError(f"No finite values for {dataset}/{subject}/{method}")

    edges = shared_histogram_edges(values.values(), bins)
    pmfs = {method: histogram_pmf(array, edges) for method, array in values.items()}
    ours_coefficient = bhattacharyya_coefficient(pmfs["topup"], pmfs["ours"])
    synb0_coefficient = bhattacharyya_coefficient(pmfs["topup"], pmfs["synb0"])

    return {
        "data_group": data_group,
        "dataset": dataset,
        "subject": subject,
        "mask_voxels": int(mask.sum()),
        "topup_finite_voxels": int(values["topup"].size),
        "ours_finite_voxels": int(values["ours"].size),
        "synb0_finite_voxels": int(values["synb0"].size),
        "histogram_bins": bins,
        "histogram_low_mm": float(edges[0]),
        "histogram_high_mm": float(edges[-1]),
        "bhattacharyya_coefficient_tu_vs_ours": ours_coefficient,
        "bhattacharyya_coefficient_tu_vs_synb0": synb0_coefficient,
    }

def compute_group(
    data_group: str, datasets: Iterable[str], bins: int
) -> list[dict[str, object]]:
    """Compute all rows in the internal or external group."""
    rows: list[dict[str, object]] = []
    for dataset in datasets:
        if data_group == "internal":
            prediction_dir = (
                INFERENCE_ROOT / f"test_on_{dataset}" / "test_predictions"
            )
            path_function = internal_paths
        else:
            prediction_dir = EXTERNAL_CONFIG[dataset]["inference_dir"] / "test_predictions"
            path_function = external_paths

        subjects = prediction_subject_ids(prediction_dir)
        if not subjects:
            raise FileNotFoundError(f"No saved predictions found for {dataset}")
        print(f"{data_group}: {dataset} ({len(subjects)} subjects)", flush=True)
        for index, subject in enumerate(subjects, start=1):
            rows.append(
                compute_subject(
                    data_group,
                    dataset,
                    subject,
                    path_function(dataset, subject),
                    bins,
                )
            )
            if index % 25 == 0:
                print(f"  completed {index}/{len(subjects)}", flush=True)
    return rows

def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    """Write per-subject rows with stable ordering and precision."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in rows:
            formatted = dict(row)
            for key in (
                "histogram_low_mm",
                "histogram_high_mm",
                "bhattacharyya_coefficient_tu_vs_ours",
                "bhattacharyya_coefficient_tu_vs_synb0",
            ):
                formatted[key] = f"{float(row[key]):.8f}"
            writer.writerow(formatted)

def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    """Write descriptive dataset-level summaries of per-subject coefficients."""
    columns = (
        "data_group",
        "dataset",
        "subjects",
        "bhattacharyya_coefficient_tu_vs_ours_mean",
        "bhattacharyya_coefficient_tu_vs_ours_std",
        "bhattacharyya_coefficient_tu_vs_ours_median",
        "bhattacharyya_coefficient_tu_vs_synb0_mean",
        "bhattacharyya_coefficient_tu_vs_synb0_std",
        "bhattacharyya_coefficient_tu_vs_synb0_median",
        "subjects_ours_closer",
        "subjects_synb0_closer",
        "subjects_tied",
    )
    dataset_keys = list(dict.fromkeys((row["data_group"], row["dataset"]) for row in rows))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for data_group, dataset in dataset_keys:
            selected = [
                row
                for row in rows
                if row["data_group"] == data_group and row["dataset"] == dataset
            ]
            ours = np.asarray(
                [row["bhattacharyya_coefficient_tu_vs_ours"] for row in selected],
                dtype=np.float64,
            )
            synb0 = np.asarray(
                [row["bhattacharyya_coefficient_tu_vs_synb0"] for row in selected],
                dtype=np.float64,
            )
            writer.writerow(
                {
                    "data_group": data_group,
                    "dataset": dataset,
                    "subjects": len(selected),
                    "bhattacharyya_coefficient_tu_vs_ours_mean": f"{np.mean(ours):.8f}",
                    "bhattacharyya_coefficient_tu_vs_ours_std": f"{np.std(ours, ddof=1):.8f}",
                    "bhattacharyya_coefficient_tu_vs_ours_median": f"{np.median(ours):.8f}",
                    "bhattacharyya_coefficient_tu_vs_synb0_mean": f"{np.mean(synb0):.8f}",
                    "bhattacharyya_coefficient_tu_vs_synb0_std": f"{np.std(synb0, ddof=1):.8f}",
                    "bhattacharyya_coefficient_tu_vs_synb0_median": f"{np.median(synb0):.8f}",
                    "subjects_ours_closer": int(np.sum(ours > synb0)),
                    "subjects_synb0_closer": int(np.sum(synb0 > ours)),
                    "subjects_tied": int(np.sum(ours == synb0)),
                }
            )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bins",
        type=int,
        default=DEFAULT_BINS,
        help=f"Number of shared histogram bins (default: {DEFAULT_BINS})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE / "bhattacharyya_results",
        help="Directory for the result CSV files",
    )
    args = parser.parse_args()
    if args.bins < 2:
        parser.error("--bins must be at least 2")
    return args

def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    internal_rows = compute_group("internal", INTERNAL_DATASETS, args.bins)
    external_rows = compute_group("external", EXTERNAL_DATASETS, args.bins)
    all_rows = internal_rows + external_rows

    internal_path = args.output_dir / "bhattacharyya_coefficient_internal.csv"
    external_path = args.output_dir / "bhattacharyya_coefficient_external.csv"
    summary_path = args.output_dir / "bhattacharyya_coefficient_summary.csv"
    write_rows(internal_path, internal_rows)
    write_rows(external_path, external_rows)
    write_summary(summary_path, all_rows)

    print(f"Wrote {len(internal_rows)} internal rows to {internal_path}")
    print(f"Wrote {len(external_rows)} external rows to {external_path}")
    print(f"Wrote dataset summaries to {summary_path}")

if __name__ == "__main__":
    main()
