#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Run 3D-VDMNet inference on the Age-ility external cohort."""

import os

import sys
import glob
import traceback

import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader

import ageility_core as mod
from ageility_core import (
    preprocess_to_hdf5,
    InferenceH5Dataset,
    load_best_model,
    run_inference_test,
    plot_violin_all_subjects,
    plot_cross_dataset_boxplot,
    plot_cross_dataset_boxviolin,
)

# Configuration

AGEILITY_DATA_ROOT = "/path/to/your/project_root/external_data/age-ility"

RESULTS_ROOT = "/path/to/your/project_root/results"

# Released 3D-VDMNet weights, resolved relative to this repository
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRETRAINED_MODEL = os.path.join(REPO_ROOT, 'model_weights', 'best_model.pth')

AGEILITY_OUT_DIR = os.path.join(RESULTS_ROOT, "external_inference", "age-ility", "inference_ageility")
AGEILITY_H5_PATH = os.path.join(AGEILITY_OUT_DIR, "ageility_data.h5")

_prepr = os.path.join(AGEILITY_DATA_ROOT, "data_preprocessing_AP")
_topup = os.path.join(AGEILITY_DATA_ROOT, "TOPUP", "TOPUP_VDM_B0")

AGEILITY_FOLDERS = {
    "b0":      os.path.join(_prepr, "b0_masked"),
    "t1":      os.path.join(_prepr, "T1_masked"),
    "d_mask":  os.path.join(_prepr, "d_t1mask_b0space_t1fs"),
    "nd_mask": os.path.join(_prepr, "t1mask_b0space_t1fs"),
    "vdm":     os.path.join(_topup, "VDM"),
    "ref_b0":  os.path.join(_topup, "TOPUP_intensity_correction"),
    "synb0":   os.path.join(AGEILITY_DATA_ROOT, "synb0", "Synb0_TOPUP_FM"),
}

AGEILITY_FILENAME_PATTERNS = {
    "b0_glob":      "AP_*_b0_masked.nii.gz",
    "b0_tmpl":      "AP_{sid}_b0_masked.nii.gz",

    "t1_glob":      "AP_*_T1_masked.nii.gz",
    "t1_tmpl":      "AP_{sid}_T1_masked.nii.gz",

    "d_mask_glob":  "AP_*_d_t1mask_b0space_t1fs.nii.gz",
    "d_mask_tmpl":  "AP_{sid}_d_t1mask_b0space_t1fs.nii.gz",

    "nd_mask_glob": "AP_*_t1mask_b0space_t1fs.nii.gz",
    "nd_mask_tmpl": "AP_{sid}_t1mask_b0space_t1fs.nii.gz",

    "vdm_glob":     "*_ageility_TU_VDM.nii.gz",
    "vdm_tmpl":     "{sid}_ageility_TU_VDM.nii.gz",

    "ref_b0_glob":  "Intensity_geometric_*_ageility_TU_AP_corrected.nii.gz",
    "ref_b0_tmpl":  "Intensity_geometric_{sid}_ageility_TU_AP_corrected.nii.gz",
}

AGEILITY_DATASET_NAME = "ageility"

# run_inference_test() calls dataset_filename_patterns(dataset_name) internally.
# The default patterns expect sub-{sid}_ageility_TU_VDM.nii.gz, whereas the
# Age-ility VDM files are named {sid}_ageility_TU_VDM.nii.gz.

_original_dataset_filename_patterns = mod.dataset_filename_patterns

def dataset_filename_patterns_with_ageility(dataset_name):
    if dataset_name == AGEILITY_DATASET_NAME:
        return AGEILITY_FILENAME_PATTERNS
    return _original_dataset_filename_patterns(dataset_name)

mod.dataset_filename_patterns = dataset_filename_patterns_with_ageility

# Age-ility NIfTI indexing

class AgeilityNiftiDataset(Dataset):
    """Index the preprocessed Age-ility NIfTI files."""

    def __init__(self, folders, pat, subject_ids=None,
                 normalize=True, use_percentile=99):
        super().__init__()

        self.dataset_name = AGEILITY_DATASET_NAME
        self.folders = folders
        self.pat = pat
        self.normalize = normalize
        self.use_percentile = use_percentile

        all_b0  = sorted(glob.glob(os.path.join(folders["b0"],      pat["b0_glob"])))
        all_t1  = sorted(glob.glob(os.path.join(folders["t1"],      pat["t1_glob"])))
        all_dm  = sorted(glob.glob(os.path.join(folders["d_mask"],  pat["d_mask_glob"])))
        all_ndm = sorted(glob.glob(os.path.join(folders["nd_mask"], pat["nd_mask_glob"])))
        all_vdm = sorted(glob.glob(os.path.join(folders["vdm"],     pat["vdm_glob"])))
        all_rb0 = sorted(glob.glob(os.path.join(folders["ref_b0"],  pat["ref_b0_glob"])))

        def sid_from_ap(fp):
            return os.path.basename(fp).split("AP_")[-1].split("_")[0]

        def sid_from_vdm(fp):
            return os.path.basename(fp).split("_ageility")[0]

        def sid_from_refb0(fp):
            b = os.path.basename(fp)
            return b.split("Intensity_geometric_")[-1].split("_ageility")[0]

        sids = {
            "b0":  [sid_from_ap(f) for f in all_b0],
            "t1":  [sid_from_ap(f) for f in all_t1],
            "dm":  [sid_from_ap(f) for f in all_dm],
            "ndm": [sid_from_ap(f) for f in all_ndm],
            "vdm": [sid_from_vdm(f) for f in all_vdm],
            "rb0": [sid_from_refb0(f) for f in all_rb0],
        }

        print("\n===== DEBUG Ageility subject matching =====")
        print("b0 files :", len(all_b0),  sids["b0"][:10])
        print("t1 files :", len(all_t1),  sids["t1"][:10])
        print("dm files :", len(all_dm),  sids["dm"][:10])
        print("ndm files:", len(all_ndm), sids["ndm"][:10])
        print("vdm files:", len(all_vdm), sids["vdm"][:10])
        print("rb0 files:", len(all_rb0), sids["rb0"][:10])

        valid = sorted(
            set(sids["b0"]) &
            set(sids["t1"]) &
            set(sids["dm"]) &
            set(sids["ndm"]) &
            set(sids["vdm"]) &
            set(sids["rb0"])
        )

        if subject_ids is not None:
            subject_ids = set(subject_ids)
            valid = [s for s in valid if s in subject_ids]

        print("COMMON subjects:", len(valid), valid[:20])

        for key in ["t1", "dm", "ndm", "vdm", "rb0"]:
            missing = sorted(set(sids["b0"]) - set(sids[key]))
            print(f"Subjects in b0 but missing in {key}: {missing[:20]}")

        if not valid:
            raise ValueError(
                f"No matching Ageility subjects found.\n"
                f"b0 folder: {folders['b0']}\n"
                f"Check the debug counts above and filename patterns."
            )

        self.valid_subject_ids = valid

        self.b0_files = [
            os.path.join(folders["b0"], pat["b0_tmpl"].format(sid=s))
            for s in valid
        ]
        self.t1_files = [
            os.path.join(folders["t1"], pat["t1_tmpl"].format(sid=s))
            for s in valid
        ]
        self.mask_files = [
            os.path.join(folders["d_mask"], pat["d_mask_tmpl"].format(sid=s))
            for s in valid
        ]
        self.nond_mask_files = [
            os.path.join(folders["nd_mask"], pat["nd_mask_tmpl"].format(sid=s))
            for s in valid
        ]
        self.vdm_files = [
            os.path.join(folders["vdm"], pat["vdm_tmpl"].format(sid=s))
            for s in valid
        ]
        self.ref_b0_files = [
            os.path.join(folders["ref_b0"], pat["ref_b0_tmpl"].format(sid=s))
            for s in valid
        ]

        self.subject_norm = {}
        if normalize:
            for i, sid in enumerate(valid):
                b0d = nib.load(self.b0_files[i]).get_fdata()
                t1d = nib.load(self.t1_files[i]).get_fdata()

                b0_pos = b0d[b0d > 0]
                t1_pos = t1d[t1d > 0]

                if b0_pos.size == 0:
                    print(f"  [WARNING] Subject {sid}: B0 has no positive voxels")
                    b0_pos = b0d.flatten()
                if t1_pos.size == 0:
                    print(f"  [WARNING] Subject {sid}: T1 has no positive voxels")
                    t1_pos = t1d.flatten()

                self.subject_norm[sid] = {
                    "b0_min": 0.0,
                    "b0_max": np.percentile(b0_pos, use_percentile),
                    "t1_min": 0.0,
                    "t1_max": np.percentile(t1_pos, use_percentile),
                }

        print(
            f"  AgeilityNiftiDataset: {len(valid)} subjects "
            f"(b0 folder: {folders['b0']})"
        )

    def __len__(self):
        return len(self.valid_subject_ids)

    def __getitem__(self, idx):
        return None

# Main

def main():
    os.makedirs(AGEILITY_OUT_DIR, exist_ok=True)

    b0_pattern = os.path.join(
        AGEILITY_FOLDERS["b0"],
        AGEILITY_FILENAME_PATTERNS["b0_glob"]
    )
    all_b0_paths = sorted(glob.glob(b0_pattern))

    if not all_b0_paths:
        raise RuntimeError(
            f"No B0 files found matching:\n  {b0_pattern}\n"
            "Check AGEILITY_DATA_ROOT and AGEILITY_FOLDERS['b0']."
        )

    all_subject_ids = [
        os.path.basename(p).split("AP_")[-1].split("_")[0]
        for p in all_b0_paths
    ]

    print(f"\nFound {len(all_subject_ids)} Ageility subjects: {all_subject_ids}")

    print("\n===== STEP 2: Building AgeilityNiftiDataset =====")
    ageility_nifti = AgeilityNiftiDataset(
        folders=AGEILITY_FOLDERS,
        pat=AGEILITY_FILENAME_PATTERNS,
        subject_ids=all_subject_ids,
        normalize=True,
        use_percentile=99,
    )
    print(f"  Subjects loaded: {len(ageility_nifti.valid_subject_ids)}")

    print("\n===== STEP 3: HDF5 preprocessing =====")
    if not os.path.exists(AGEILITY_H5_PATH):
        print(f"  HDF5 not found - building now:\n    {AGEILITY_H5_PATH}")
        preprocess_to_hdf5(ageility_nifti, AGEILITY_H5_PATH)
        print("  Done.")
    else:
        print(f"  HDF5 already exists - reusing:\n    {AGEILITY_H5_PATH}")

    if not os.path.isfile(AGEILITY_H5_PATH):
        print(f"ERROR: HDF5 not found at {AGEILITY_H5_PATH}")
        sys.exit(1)

    print("\n===== STEP 4: Loading model =====")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    model = load_best_model(PRETRAINED_MODEL, device)

    n_subjects = len(ageility_nifti.valid_subject_ids)
    all_indices = list(range(n_subjects))

    ds_obj = InferenceH5Dataset(AGEILITY_H5_PATH, all_indices)
    ds_ldr = DataLoader(
        ds_obj,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    print(f"\n===== STEP 5: Running inference on {len(ds_obj)} subjects =====")

    try:
        result_df, subject_rows = run_inference_test(
            model=model,
            test_loader=ds_ldr,
            device=device,
            out_dir=AGEILITY_OUT_DIR,
            dataset_name=AGEILITY_DATASET_NAME,
            folders=AGEILITY_FOLDERS,
        )
    except Exception:
        tb_str = traceback.format_exc()
        print(f"\n*** Inference FAILED ***\n{tb_str}")
        error_log = os.path.join(AGEILITY_OUT_DIR, "inference_errors.txt")
        with open(error_log, "w") as ef:
            ef.write(tb_str)
        sys.exit(1)

    print("\n===== STEP 7: Summary =====")
    print(result_df.tail(3).to_string())

    csv_path = os.path.join(AGEILITY_OUT_DIR, "ageility_summary.csv")
    result_df.to_csv(csv_path, float_format=f"%.{mod.DP}f")
    print(f"\n  Metrics CSV -> {csv_path}")

    if subject_rows:
        print("\n===== STEP 8: Saving plots =====")
        try:
            plot_violin_all_subjects(subject_rows, AGEILITY_OUT_DIR)
            plot_cross_dataset_boxplot(subject_rows, AGEILITY_OUT_DIR)
            plot_cross_dataset_boxviolin(subject_rows, AGEILITY_OUT_DIR)
        except Exception:
            print("  [WARNING] Some plots failed:\n" + traceback.format_exc())

    print(
        f"\n===== Done =====\n"
        f"All Ageility outputs saved in:\n  {AGEILITY_OUT_DIR}"
    )

if __name__ == "__main__":
    main()
