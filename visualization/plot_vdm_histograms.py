#!/usr/bin/env python3

"""Plot VDM value histograms of TOPUP, Synb0-DisCo, and 3D-VDMNet per cohort."""

from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

HERE = Path("/path/to/your/project_root/results")
PROJECT_ROOT = HERE.parent
INFERENCE_ROOT = HERE / "indomain_inference"
TRAIN_DATA_ROOT = Path("/path/to/your/project_root/train_data")
OUTPUT_ROOT = INFERENCE_ROOT / "vdm_histograms_lines"
EXTERNAL_OUTPUT_ROOT = HERE / "external_inference" / "vdm_histograms_lines"
EXTERNAL_SOURCE_ROOT = PROJECT_ROOT / "external_data"

DATASETS = ("NIMH", "twins", "hearingloss", "upperlimb")
EXTERNAL_DATASETS = ("CS-DSI", "Age-ility", "MASSIVE")
DISPLAY_NAMES = {
    "twins": "QTAB",
}
EXTERNAL_CONFIG = {
    "CS-DSI": {
        "source_dir": EXTERNAL_SOURCE_ROOT / "CS-DSI",
        "inference_dir": HERE / "external_inference" / "CS-DSI" / "inference_csdsi",
        "inference_h5": "csdsi_data.h5",
        "mask_tmpl": "AP_sub-{subject}_d_t1mask_b0space_t1fs.nii.gz",
        "topup_tmpl": "sub-{subject}_VDM.nii.gz",
    },
    "MASSIVE": {
        # MASSIVE inference outputs are read from <project root>/external_data/MASSIVE.
        "source_dir": EXTERNAL_SOURCE_ROOT / "MASSIVE",
        "inference_dir": HERE / "external_inference" / "MASSIVE" / "inference_massive",
        "inference_h5": "massive_data.h5",
        "mask_tmpl": "AP_ses_{subject}_d_t1mask_b0space_t1fs.nii.gz",
        "topup_tmpl": "ses_{subject}_MASSIVE_TU_VDM.nii.gz",
    },
    "Age-ility": {
        "source_dir": EXTERNAL_SOURCE_ROOT / "age-ility",
        "inference_dir": HERE / "external_inference" / "age-ility" / "inference_ageility",
        "inference_h5": "ageility_data.h5",
        "mask_tmpl": "AP_{subject}_d_t1mask_b0space_t1fs.nii.gz",
        "topup_tmpl": "{subject}_ageility_TU_VDM.nii.gz",
    },
}
METHODS = ("TOPUP", "Synb0", "Ours")
COLOURS = {
    "TOPUP": "#2ca02c",
    "Synb0": "#ff7f0e",
    "Ours": "#1f77b4",
}

BINS = 120
MAX_VOXELS_PER_METHOD = 2_000_000
RANDOM_SEED = 42

TITLE_FONTSIZE = 20
LABEL_FONTSIZE = 17
TICK_FONTSIZE = 15
LEGEND_FONTSIZE = 15

INTERNAL_COLUMN_PAD = 6.5
INTERNAL_ROW_PAD = 0.8
EXTERNAL_COLUMN_PAD = 5.0
EXTERNAL_ROW_PAD = 0.1

def load_volume(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)

def subject_ids(dataset: str) -> list[str]:
    """Recover tested subject IDs from the saved predicted VDM filenames."""
    prediction_dir = INFERENCE_ROOT / f"test_on_{dataset}" / "test_predictions"
    suffix = "_predicted_vdm.nii.gz"
    ids = []
    for path in sorted(prediction_dir.glob(f"sub_*{suffix}")):
        ids.append(path.name[len("sub_") : -len(suffix)])
    return ids

def source_paths(dataset: str, subject: str) -> dict[str, Path]:
    """Return saved prediction, TOPUP-reference, Synb0, and mask paths."""
    inference_dir = INFERENCE_ROOT / f"test_on_{dataset}"
    preprocessing = TRAIN_DATA_ROOT / dataset / "data_preprocessing_AP"
    topup_vdm_dir = TRAIN_DATA_ROOT / dataset / "TOPUP" / "TOPUP_VDM_B0" / "VDM"

    if dataset == "NIMH":
        topup_name = f"sub-{subject}_VDM.nii.gz"
    else:
        topup_name = f"sub-{subject}_{dataset}_TU_VDM.nii.gz"

    return {
        "mask": preprocessing
        / "d_t1mask_b0space_t1fs"
        / f"AP_sub-{subject}_d_t1mask_b0space_t1fs.nii.gz",
        "TOPUP": topup_vdm_dir / topup_name,
        "Synb0": inference_dir
        / "synb0_predictions"
        / f"sub_{subject}_synb0_vdm.nii.gz",
        "Ours": inference_dir
        / "test_predictions"
        / f"sub_{subject}_predicted_vdm.nii.gz",
    }

def external_subject_ids(dataset: str) -> list[str]:
    """Recover external subject/session IDs from saved predictions."""
    prediction_dir = EXTERNAL_CONFIG[dataset]["inference_dir"] / "test_predictions"
    suffix = "_predicted_vdm.nii.gz"
    return [
        path.name[len("sub_") : -len(suffix)]
        for path in sorted(prediction_dir.glob(f"sub_*{suffix}"))
    ]

def external_source_paths(dataset: str, subject: str) -> dict[str, Path]:
    """Return source and saved-output paths for one external case."""
    config = EXTERNAL_CONFIG[dataset]
    source_dir = config["source_dir"]
    inference_dir = config["inference_dir"]
    return {
        "mask": source_dir
        / "data_preprocessing_AP"
        / "d_t1mask_b0space_t1fs"
        / config["mask_tmpl"].format(subject=subject),
        "TOPUP": source_dir
        / "TOPUP"
        / "TOPUP_VDM_B0"
        / "VDM"
        / config["topup_tmpl"].format(subject=subject),
        "Synb0": inference_dir
        / "synb0_predictions"
        / f"sub_{subject}_synb0_vdm.nii.gz",
        "Ours": inference_dir
        / "test_predictions"
        / f"sub_{subject}_predicted_vdm.nii.gz",
    }

def to_model_orientation(volume: np.ndarray) -> np.ndarray:
    """Apply the NIfTI-to-HDF5 orientation used during inference preprocessing."""
    rotated = np.rot90(volume, k=-3, axes=(0, 1))
    return np.ascontiguousarray(np.transpose(rotated, (2, 0, 1)))

def validate_external_source_snapshot(dataset: str, ids: list[str]) -> None:
    """Ensure TOPUP and mask files match the HDF5 snapshot used for inference."""
    config = EXTERNAL_CONFIG[dataset]
    h5_path = config["inference_dir"] / config["inference_h5"]
    if not h5_path.is_file():
        raise FileNotFoundError(
            f"Inference HDF5 not found for {dataset}: {h5_path}"
        )

    with h5py.File(h5_path, "r") as h5_file:
        h5_ids = [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in h5_file["subject_ids"][:]
        ]
        index_by_id = {subject: index for index, subject in enumerate(h5_ids)}

        missing_ids = sorted(set(ids) - set(index_by_id))
        if missing_ids:
            raise ValueError(
                f"{dataset} predictions have subjects absent from {h5_path}: "
                f"{missing_ids}"
            )

        for subject in ids:
            paths = external_source_paths(dataset, subject)
            for label in ("mask", "TOPUP"):
                if not paths[label].is_file():
                    raise FileNotFoundError(
                        f"Missing {dataset}/{subject} {label}: {paths[label]}"
                    )

            source_mask = to_model_orientation(load_volume(paths["mask"]) > 0.5)
            source_topup = to_model_orientation(load_volume(paths["TOPUP"]))
            h5_index = index_by_id[subject]
            inference_mask = np.asarray(
                h5_file["d_t1mask"][h5_index], dtype=np.float32
            ) > 0.5
            inference_topup = np.asarray(
                h5_file["vdm_volume"][h5_index], dtype=np.float32
            )

            if source_mask.shape != inference_mask.shape or not np.array_equal(
                source_mask, inference_mask
            ):
                raise ValueError(
                    f"{dataset}/{subject} mask does not match the inference "
                    f"snapshot in {h5_path}. Check source_dir={config['source_dir']}"
                )

            if source_topup.shape != inference_topup.shape or not np.allclose(
                source_topup[inference_mask],
                inference_topup[inference_mask],
                rtol=0.0,
                atol=1e-6,
                equal_nan=True,
            ):
                raise ValueError(
                    f"{dataset}/{subject} TOPUP VDM does not match the inference "
                    f"snapshot in {h5_path}. Check source_dir={config['source_dir']}"
                )

def collect_masked_values(
    dataset: str,
    *,
    external: bool = False,
) -> dict[str, np.ndarray]:
    """Pool finite VDM values inside the dilated mask."""
    collected: dict[str, list[np.ndarray]] = {method: [] for method in METHODS}
    ids = external_subject_ids(dataset) if external else subject_ids(dataset)
    if not ids:
        raise FileNotFoundError(f"No saved predicted VDMs found for {dataset}")
    if external:
        validate_external_source_snapshot(dataset, ids)

    for subject in ids:
        paths = (
            external_source_paths(dataset, subject)
            if external
            else source_paths(dataset, subject)
        )
        if not paths["mask"].is_file():
            print(f"[WARN] Missing mask for {dataset}/{subject}; subject skipped")
            continue

        mask = load_volume(paths["mask"]) > 0.5
        if not np.any(mask):
            print(f"[WARN] Empty mask for {dataset}/{subject}; subject skipped")
            continue

        for method in METHODS:
            path = paths[method]
            if not path.is_file():
                print(f"[WARN] Missing {method} VDM for {dataset}/{subject}")
                continue
            volume = load_volume(path)
            if volume.shape != mask.shape:
                print(
                    f"[WARN] Shape mismatch for {dataset}/{subject}/{method}: "
                    f"{volume.shape} versus mask {mask.shape}"
                )
                continue
            collected[method].append(volume[mask])

    rng = np.random.default_rng(RANDOM_SEED)
    pooled: dict[str, np.ndarray] = {}
    for method, parts in collected.items():
        if not parts:
            pooled[method] = np.empty(0, dtype=np.float32)
            continue
        values = np.concatenate(parts).astype(np.float32, copy=False)
        values = values[np.isfinite(values)]
        if values.size > MAX_VOXELS_PER_METHOD:
            indices = rng.choice(
                values.size, size=MAX_VOXELS_PER_METHOD, replace=False
            )
            values = values[indices]
        pooled[method] = values
    return pooled

def display_range(data: dict[str, np.ndarray]) -> tuple[float, float]:
    """Return the pooled 0.5--99.5 percentile range."""
    nonempty = [values for values in data.values() if values.size]
    if not nonempty:
        raise ValueError("No valid VDM values were found")
    values = np.concatenate(nonempty)
    low, high = np.percentile(values, (0.5, 99.5))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
    if high <= low:
        high = low + 1e-6
    return float(low), float(high)

def draw_histogram(
    ax: plt.Axes,
    dataset: str,
    data: dict[str, np.ndarray],
    low: float,
    high: float,
) -> None:
    """Draw unfilled density histograms and dashed distribution means."""
    edges = np.linspace(low, high, BINS + 1)
    for method in METHODS:
        values = data[method]
        if not values.size:
            continue
        density, _ = np.histogram(values, bins=edges, density=True)
        ax.stairs(
            density,
            edges,
            color=COLOURS[method],
            linewidth=2.0,
            label=method,
        )
        ax.axvline(
            np.mean(values),
            color=COLOURS[method],
            linestyle="--",
            linewidth=1.2,
        )

    ax.set_title(
        DISPLAY_NAMES.get(dataset, dataset),
        fontsize=TITLE_FONTSIZE,
    )
    ax.set_xlabel("VDM value (mm)", fontsize=LABEL_FONTSIZE)
    ax.set_ylabel("Density", fontsize=LABEL_FONTSIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(frameon=False, fontsize=LEGEND_FONTSIZE)

def save_dataset_figure(
    dataset: str,
    data: dict[str, np.ndarray],
    output_root: Path,
) -> None:
    """Save one PNG and vector PDF for a dataset."""
    low, high = display_range(data)
    output_dir = output_root / dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    draw_histogram(ax, dataset, data, low, high)
    fig.tight_layout()
    fig.savefig(output_dir / "VDM_Histogram_Lines.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "VDM_Histogram_Lines.pdf", bbox_inches="tight")
    plt.close(fig)

def save_combined_figure(
    all_data: dict[str, dict[str, np.ndarray]],
    datasets: tuple[str, ...],
    output_root: Path,
    filename_stem: str,
) -> None:
    """Save one combined panel for a collection of datasets."""
    if len(datasets) == 4:
        fig, axes = plt.subplots(1, 4, figsize=(24, 5))
        axes_flat = axes.flat
        column_pad = INTERNAL_COLUMN_PAD
        row_pad = INTERNAL_ROW_PAD
    else:
        fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 5))
        axes_flat = np.atleast_1d(axes).flat
        column_pad = EXTERNAL_COLUMN_PAD
        row_pad = EXTERNAL_ROW_PAD

    for index, (ax, dataset) in enumerate(zip(axes_flat, datasets)):
        data = all_data[dataset]
        low, high = display_range(data)
        draw_histogram(ax, dataset, data, low, high)
        if index > 0:
            ax.set_ylabel("")
    fig.tight_layout(
        w_pad=column_pad,
        h_pad=row_pad,
    )
    fig.savefig(output_root / f"{filename_stem}.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(output_root / f"{filename_stem}.pdf",
                bbox_inches="tight")
    plt.close(fig)

def save_internal_external_png(
    internal_data: dict[str, dict[str, np.ndarray]],
    external_data: dict[str, dict[str, np.ndarray]],
    output_path: Path,
) -> None:
    """Save all histograms in one PNG with separate internal/external rows."""
    fig = plt.figure(figsize=(24, 10))
    outer_grid = fig.add_gridspec(
        2,
        1,
        left=0.055,
        right=0.985,
        bottom=0.075,
        top=0.94,
        hspace=0.25,
    )
    internal_grid = outer_grid[0].subgridspec(1, len(DATASETS), wspace=0.38)
    external_grid = outer_grid[1].subgridspec(
        1, len(EXTERNAL_DATASETS), wspace=0.32
    )

    for index, dataset in enumerate(DATASETS):
        ax = fig.add_subplot(internal_grid[0, index])
        data = internal_data[dataset]
        low, high = display_range(data)
        draw_histogram(ax, dataset, data, low, high)
        if index > 0:
            ax.set_ylabel("")

    for index, dataset in enumerate(EXTERNAL_DATASETS):
        ax = fig.add_subplot(external_grid[0, index])
        data = external_data[dataset]
        low, high = display_range(data)
        draw_histogram(ax, dataset, data, low, high)
        if index > 0:
            ax.set_ylabel("")

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_data = {}
    for dataset in DATASETS:
        print(f"Creating line histogram for {dataset}...")
        data = collect_masked_values(dataset)
        save_dataset_figure(dataset, data, OUTPUT_ROOT)
        all_data[dataset] = data
    save_combined_figure(
        all_data,
        DATASETS,
        OUTPUT_ROOT,
        "VDM_Histogram_Lines_All_Datasets",
    )

    EXTERNAL_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    external_data = {}
    for dataset in EXTERNAL_DATASETS:
        print(f"Creating external line histogram for {dataset}...")
        data = collect_masked_values(dataset, external=True)
        save_dataset_figure(dataset, data, EXTERNAL_OUTPUT_ROOT)
        external_data[dataset] = data
    save_combined_figure(
        external_data,
        EXTERNAL_DATASETS,
        EXTERNAL_OUTPUT_ROOT,
        "VDM_Histogram_Lines_External_Datasets",
    )

    all_datasets_png = HERE / "VDM_Histogram_Lines_Internal_External.png"
    save_internal_external_png(all_data, external_data, all_datasets_png)

    print(f"Done. Internal figures: {OUTPUT_ROOT}")
    print(f"Done. External figures: {EXTERNAL_OUTPUT_ROOT}")
    print(f"Done. Combined internal/external PNG: {all_datasets_png}")

if __name__ == "__main__":
    main()
