#!/usr/bin/env python3
"""Compute physical (unnormalized) VDM MSE in mm^2 from saved NIfTI files."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import nibabel as nib
import numpy as np

BASE = Path("/path/to/your/project_root/results")
PROJECT_ROOT = BASE.parent
TRAIN_DATA = PROJECT_ROOT / "train_data"
OUT_DIR = BASE / "raw_vdm_mse_results"

@dataclass(frozen=True)
class DatasetSpec:
    group: str
    name: str
    output_dir: Path
    reference_dir: Path
    mask_dir: Path
    reference_name: Callable[[str], str]
    mask_name: Callable[[str], str]

def internal_spec(dataset: str, display_name: str) -> DatasetSpec:
    data_root = TRAIN_DATA / dataset
    return DatasetSpec(
        group="Internal",
        name=display_name,
        output_dir=BASE / "indomain_inference" / f"test_on_{dataset}",
        reference_dir=data_root / "TOPUP" / "TOPUP_VDM_B0" / "VDM",
        mask_dir=data_root / "data_preprocessing_AP" / "d_t1mask_b0space_t1fs",
        reference_name=(
            (lambda sid: f"sub-{sid}_VDM.nii.gz")
            if dataset == "NIMH"
            else (lambda sid, ds=dataset: f"sub-{sid}_{ds}_TU_VDM.nii.gz")
        ),
        mask_name=lambda sid: f"AP_sub-{sid}_d_t1mask_b0space_t1fs.nii.gz",
    )

CSDSI_ROOT = PROJECT_ROOT / "external_data" / "CS-DSI"
AGEILITY_ROOT = PROJECT_ROOT / "external_data" / "age-ility"
MASSIVE_ROOT = PROJECT_ROOT / "external_data" / "MASSIVE"

MAIN_SPECS = [
    internal_spec("NIMH", "NIMH"),
    internal_spec("twins", "QTAB"),
    internal_spec("hearingloss", "Hearing Loss"),
    internal_spec("upperlimb", "Upper Limb"),
    DatasetSpec(
        group="External",
        name="CS-DSI",
        output_dir=BASE / "external_inference" / "CS-DSI" / "inference_csdsi",
        reference_dir=CSDSI_ROOT / "TOPUP" / "TOPUP_VDM_B0" / "VDM",
        mask_dir=CSDSI_ROOT / "data_preprocessing_AP" / "d_t1mask_b0space_t1fs",
        reference_name=lambda sid: f"sub-{sid}_VDM.nii.gz",
        mask_name=lambda sid: f"AP_sub-{sid}_d_t1mask_b0space_t1fs.nii.gz",
    ),
    DatasetSpec(
        group="External",
        name="Age-ility",
        output_dir=BASE / "external_inference" / "age-ility" / "inference_ageility",
        reference_dir=AGEILITY_ROOT / "TOPUP" / "TOPUP_VDM_B0" / "VDM",
        mask_dir=AGEILITY_ROOT / "data_preprocessing_AP" / "d_t1mask_b0space_t1fs",
        reference_name=lambda sid: f"{sid}_ageility_TU_VDM.nii.gz",
        mask_name=lambda sid: f"AP_{sid}_d_t1mask_b0space_t1fs.nii.gz",
    ),
    DatasetSpec(
        group="External",
        name="MASSIVE",
        output_dir=BASE / "external_inference" / "MASSIVE" / "inference_massive",
        reference_dir=MASSIVE_ROOT / "TOPUP" / "TOPUP_VDM_B0" / "VDM",
        mask_dir=MASSIVE_ROOT / "data_preprocessing_AP" / "d_t1mask_b0space_t1fs",
        reference_name=lambda sid: f"ses_{sid}_MASSIVE_TU_VDM.nii.gz",
        mask_name=lambda sid: f"AP_ses_{sid}_d_t1mask_b0space_t1fs.nii.gz",
    ),
]

def load_volume(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    image = nib.load(str(path))
    volume = np.asarray(image.get_fdata(dtype=np.float32)).squeeze()
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3-D volume, got {volume.shape}: {path}")
    return volume, image.affine

def subject_ids(prediction_dir: Path) -> list[str]:
    prefix = "sub_"
    suffix = "_predicted_vdm.nii.gz"
    ids = []
    for path in sorted(prediction_dir.glob(f"{prefix}*{suffix}")):
        ids.append(path.name[len(prefix) : -len(suffix)])
    if not ids:
        raise FileNotFoundError(f"No predicted VDM files in {prediction_dir}")
    return ids

def physical_mse(reference: np.ndarray, estimate: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Return the VDM MSE in mm^2 and the mean absolute reference VDM inside the mask."""
    use = mask > 0.5
    if not np.any(use):
        raise ValueError("Mask contains no foreground voxels")
    difference = estimate[use] - reference[use]
    mse = float(np.mean(np.square(difference, dtype=np.float64)))
    mean_abs_reference = float(np.mean(np.abs(reference[use]), dtype=np.float64))
    return mse, mean_abs_reference

def check_geometry(
    reference: np.ndarray,
    estimate: np.ndarray,
    mask: np.ndarray,
    reference_affine: np.ndarray,
    estimate_affine: np.ndarray,
    mask_affine: np.ndarray,
    label: str,
) -> None:
    if not (reference.shape == estimate.shape == mask.shape):
        raise ValueError(
            f"Shape mismatch for {label}: reference={reference.shape}, "
            f"estimate={estimate.shape}, mask={mask.shape}"
        )
    if not np.allclose(reference_affine, estimate_affine, atol=1e-4):
        raise ValueError(f"Reference/prediction affine mismatch for {label}")
    if not np.allclose(reference_affine, mask_affine, atol=1e-4):
        raise ValueError(f"Reference/mask affine mismatch for {label}")

def evaluate_prediction_set(
    spec: DatasetSpec,
    prediction_dir: Path,
    synb0_dir: Path | None = None,
) -> list[dict[str, object]]:
    """Compute per-subject physical VDM MSE for one cohort."""
    rows: list[dict[str, object]] = []
    for sid in subject_ids(prediction_dir):
        ref_path = spec.reference_dir / spec.reference_name(sid)
        mask_path = spec.mask_dir / spec.mask_name(sid)
        pred_path = prediction_dir / f"sub_{sid}_predicted_vdm.nii.gz"

        ref, ref_aff = load_volume(ref_path)
        mask, mask_aff = load_volume(mask_path)
        pred, pred_aff = load_volume(pred_path)
        check_geometry(ref, pred, mask, ref_aff, pred_aff, mask_aff, f"{spec.name}/{sid}/ours")
        ours_mse, ref_scale = physical_mse(ref, pred, mask)

        synb0_mse = np.nan
        if synb0_dir is not None:
            syn_path = synb0_dir / f"sub_{sid}_synb0_vdm.nii.gz"
            syn, syn_aff = load_volume(syn_path)
            check_geometry(ref, syn, mask, ref_aff, syn_aff, mask_aff, f"{spec.name}/{sid}/synb0")
            synb0_mse, _ = physical_mse(ref, syn, mask)

        rows.append(
            {
                "group": spec.group,
                "dataset": spec.name,
                "subject": sid,
                "n_mask_voxels": int(np.count_nonzero(mask > 0.5)),
                "mean_abs_topup_vdm_mm": ref_scale,
                "vdm_mse_ours_mm2": ours_mse,
                "vdm_mse_synb0_mm2": synb0_mse,
                "reconstructed_normalized_mse_ours": ours_mse / (ref_scale**2 + 1e-16),
                "reconstructed_normalized_mse_synb0": synb0_mse / (ref_scale**2 + 1e-16),
            }
        )
    return rows

def mean_sd(values: Iterable[float]) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=np.float64)
    return float(np.mean(array)), float(np.std(array, ddof=1)) if array.size > 1 else 0.0

def summarize_main(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Cohort-level means and standard deviations, and unweighted internal/external averages of the cohort means."""
    dataset_rows: list[dict[str, object]] = []
    for spec in MAIN_SPECS:
        selected = [row for row in rows if row["dataset"] == spec.name]
        ours_mean, ours_sd = mean_sd(float(row["vdm_mse_ours_mm2"]) for row in selected)
        syn_mean, syn_sd = mean_sd(float(row["vdm_mse_synb0_mm2"]) for row in selected)
        dataset_rows.append(
            {
                "group": spec.group,
                "dataset": spec.name,
                "n": len(selected),
                "ours_mean_mm2": ours_mean,
                "ours_sd_mm2": ours_sd,
                "synb0_mean_mm2": syn_mean,
                "synb0_sd_mm2": syn_sd,
            }
        )

    group_rows: list[dict[str, object]] = []
    for group in ("Internal", "External"):
        selected = [row for row in dataset_rows if row["group"] == group]
        # Average rows are unweighted means of the cohort means.
        ours_mean, ours_sd = mean_sd(float(row["ours_mean_mm2"]) for row in selected)
        syn_mean, syn_sd = mean_sd(float(row["synb0_mean_mm2"]) for row in selected)
        group_rows.append(
            {
                "group": group,
                "dataset": "Average",
                "n": sum(int(row["n"]) for row in selected),
                "ours_mean_mm2": ours_mean,
                "ours_sd_mm2": ours_sd,
                "synb0_mean_mm2": syn_mean,
                "synb0_sd_mm2": syn_sd,
            }
        )
    return dataset_rows, group_rows

def internal_spec_with_output(dataset: str, display_name: str, output_dir: Path) -> DatasetSpec:
    base = internal_spec(dataset, display_name)
    return DatasetSpec(
        group=base.group,
        name=base.name,
        output_dir=output_dir,
        reference_dir=base.reference_dir,
        mask_dir=base.mask_dir,
        reference_name=base.reference_name,
        mask_name=base.mask_name,
    )

ABLATION_CONFIGS = {
    "L1": BASE / "ablation" / "loss_terms" / "l1_only",
    "L1 + gradient": BASE / "ablation" / "loss_terms" / "l1_grad",
    "L1 + SSIM": BASE / "ablation" / "loss_terms" / "l1_ssim",
    "L1 + MI": BASE / "ablation" / "loss_terms" / "l1_mi",
    "L1 + SSIM + MI": BASE / "ablation" / "loss_terms" / "l1_ssim_mi",
    "L1 + gradient + MI": BASE / "ablation" / "loss_terms" / "l1_grad_mi",
    "L1 + gradient + SSIM + MI": BASE,
}

T1_CONFIGS = {
    "No / No": BASE / "ablation" / "t1_guidance" / "no_t1",
    "No / Yes": BASE / "ablation" / "t1_guidance" / "t1_loss_only",
    "Yes / No": BASE / "ablation" / "t1_guidance" / "t1_input_only",
    "Yes / Yes": BASE,
}

def evaluate_ablation(configs: dict[str, Path]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Per-subject and pooled physical VDM MSE of each ablation configuration on the four internal test splits."""
    subject_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    internals = [
        ("NIMH", "NIMH"),
        ("twins", "QTAB"),
        ("hearingloss", "Hearing Loss"),
        ("upperlimb", "Upper Limb"),
    ]
    for configuration, root in configs.items():
        config_rows: list[dict[str, object]] = []
        for dataset, display_name in internals:
            output_dir = root / "indomain_inference" / f"test_on_{dataset}"
            spec = internal_spec_with_output(dataset, display_name, output_dir)
            rows = evaluate_prediction_set(spec, output_dir / "test_predictions")
            for row in rows:
                row = dict(row)
                row["configuration"] = configuration
                config_rows.append(row)
                subject_rows.append(row)
        mean, sd = mean_sd(float(row["vdm_mse_ours_mm2"]) for row in config_rows)
        summary_rows.append(
            {
                "configuration": configuration,
                "n": len(config_rows),
                "vdm_mse_mean_mm2": mean,
                "vdm_mse_sd_mm2": sd,
            }
        )
    return subject_rows, summary_rows

def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def fmt(mean: float, sd: float) -> str:
    return f"{mean:.3f} +/- {sd:.3f}"

def make_report(
    dataset_rows: list[dict[str, object]],
    group_rows: list[dict[str, object]],
    loss_rows: list[dict[str, object]],
    t1_rows: list[dict[str, object]],
) -> str:
    lines = [
        "# Physical VDM MSE results",
        "",
        "VDM MSE was computed from unnormalized VDMs within the dilated mask and is in mm^2.",
        "Dataset rows are subject/session means +/- sample standard deviations. Group Average rows",
        "are unweighted means +/- sample standard deviations of the cohort-level means, matching",
        "the aggregation described in the manuscript.",
        "",
        "## Replacement VDM columns for Table II",
        "",
        "| Group | Dataset | n | 3D-VDMNet-topup VDM MSE (mm^2) | Synb0-DisCo-topup VDM MSE (mm^2) |",
        "|---|---|---:|---:|---:|",
    ]
    group_lookup = {row["group"]: row for row in group_rows}
    for group in ("Internal", "External"):
        for row in [item for item in dataset_rows if item["group"] == group]:
            lines.append(
                f"| {group} | {row['dataset']} | {row['n']} | "
                f"{fmt(float(row['ours_mean_mm2']), float(row['ours_sd_mm2']))} | "
                f"{fmt(float(row['synb0_mean_mm2']), float(row['synb0_sd_mm2']))} |"
            )
        row = group_lookup[group]
        lines.append(
            f"| {group} | Average | {row['n']} | "
            f"{fmt(float(row['ours_mean_mm2']), float(row['ours_sd_mm2']))} | "
            f"{fmt(float(row['synb0_mean_mm2']), float(row['synb0_sd_mm2']))} |"
        )

    lines.extend(
        [
            "",
            "## Replacement VDM column for Table IV",
            "",
            "| Training objective | n | VDM MSE (mm^2), mean +/- SD |",
            "|---|---:|---:|",
        ]
    )
    for row in loss_rows:
        lines.append(
            f"| {row['configuration']} | {row['n']} | "
            f"{fmt(float(row['vdm_mse_mean_mm2']), float(row['vdm_mse_sd_mm2']))} |"
        )

    lines.extend(
        [
            "",
            "## Replacement VDM column for Table V",
            "",
            "| T1 input / T1 MI loss | n | VDM MSE (mm^2), mean +/- SD |",
            "|---|---:|---:|",
        ]
    )
    for row in t1_rows:
        lines.append(
            f"| {row['configuration']} | {row['n']} | "
            f"{fmt(float(row['vdm_mse_mean_mm2']), float(row['vdm_mse_sd_mm2']))} |"
        )
    lines.append("")
    return "\n".join(lines)

def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    main_rows: list[dict[str, object]] = []
    for spec in MAIN_SPECS:
        main_rows.extend(
            evaluate_prediction_set(
                spec,
                spec.output_dir / "test_predictions",
                spec.output_dir / "synb0_predictions",
            )
        )
    dataset_rows, group_rows = summarize_main(main_rows)

    loss_subject_rows, loss_rows = evaluate_ablation(ABLATION_CONFIGS)
    t1_subject_rows, t1_rows = evaluate_ablation(T1_CONFIGS)

    write_csv(OUT_DIR / "table_ii_subject_level_raw_vdm_mse.csv", main_rows)
    write_csv(OUT_DIR / "table_ii_dataset_summary_raw_vdm_mse.csv", dataset_rows + group_rows)
    write_csv(OUT_DIR / "table_iv_subject_level_raw_vdm_mse.csv", loss_subject_rows)
    write_csv(OUT_DIR / "table_iv_summary_raw_vdm_mse.csv", loss_rows)
    write_csv(OUT_DIR / "table_v_subject_level_raw_vdm_mse.csv", t1_subject_rows)
    write_csv(OUT_DIR / "table_v_summary_raw_vdm_mse.csv", t1_rows)

    report = make_report(dataset_rows, group_rows, loss_rows, t1_rows)
    (OUT_DIR / "RAW_VDM_MSE_REPORT.md").write_text(report)
    print(report)

if __name__ == "__main__":
    main()
