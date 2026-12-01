#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Run 3D-VDMNet inference on the CS-DSI external cohort."""

import os

import sys
import glob
import json
import traceback

import torch
from torch.utils.data import DataLoader

import csdsi_core as mod
from csdsi_core import (
    NiftiDataset,
    preprocess_to_hdf5,
    InferenceH5Dataset,
    load_best_model,
    run_inference_test,
    UNetSimple,
    plot_cross_dataset_grouped_bars,
    plot_violin_all_subjects,
    plot_cross_dataset_boxplot,
    plot_cross_dataset_boxviolin,
)

# Configuration

# Root of the CS-DSI raw / preprocessed data
CSDSI_DATA_ROOT = "/path/to/your/project_root/external_data/CS-DSI"

RESULTS_ROOT = "/path/to/your/project_root/results"

# Released 3D-VDMNet weights, resolved relative to this repository
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRETRAINED_MODEL = os.path.join(REPO_ROOT, 'model_weights', 'best_model.pth')

# Where all CS-DSI inference outputs will be written
CSDSI_OUT_DIR = os.path.join(RESULTS_ROOT, "external_inference", "CS-DSI", "inference_csdsi")

# Where the CS-DSI HDF5 will be stored/reused
CSDSI_H5_PATH = os.path.join(CSDSI_OUT_DIR, 'csdsi_data.h5')

_prepr = os.path.join(CSDSI_DATA_ROOT, 'data_preprocessing_AP')
_topup = os.path.join(CSDSI_DATA_ROOT, 'TOPUP', 'TOPUP_VDM_B0')

CSDSI_FOLDERS = {
    'b0':      os.path.join(_prepr, 'b0_masked'),
    't1':      os.path.join(_prepr, 'T1_masked'),
    'd_mask':  os.path.join(_prepr, 'd_t1mask_b0space_t1fs'),
    'nd_mask': os.path.join(_prepr, 't1mask_b0space_t1fs'),
    'vdm':     os.path.join(_topup, 'VDM'),
    'ref_b0':  os.path.join(_topup, 'TOPUP_intensity_correction'),
    'synb0':   os.path.join(CSDSI_DATA_ROOT, 'synb0', 'Synb0_TOPUP_FM'),
}

# CS-DSI uses NIMH-style VDM and reference b0 filenames.
CSDSI_FILENAME_PATTERNS = {
    'b0_glob': 'AP_sub-*_b0_masked.nii.gz',
    'b0_tmpl': 'AP_sub-{sid}_b0_masked.nii.gz',

    'vdm_glob':    'sub-*_VDM.nii.gz',
    'vdm_tmpl':    'sub-{sid}_VDM.nii.gz',

    'ref_b0_glob': 'Intensity_geometric_sub-*_AP_corrected.nii.gz',
    'ref_b0_tmpl': 'Intensity_geometric_sub-{sid}_AP_corrected.nii.gz',
}

CSDSI_DATASET_NAME_FOR_LOADING = 'CS-DSI'
CSDSI_DATASET_NAME_FOR_INFERENCE = 'NIMH'
CSDSI_DATASET_NAME_FOR_OUTPUT = 'CS-DSI'
# Main

def main():

    os.makedirs(CSDSI_OUT_DIR, exist_ok=True)

    b0_pattern = os.path.join(CSDSI_FOLDERS['b0'], 'AP_sub-*_b0_masked.nii.gz')
    all_b0_paths = sorted(glob.glob(b0_pattern))

    if not all_b0_paths:
        raise RuntimeError(
            f"No B0 files found matching:\n  {b0_pattern}\n"
            "Check that CSDSI_FOLDERS['b0'] is correct."
        )

    all_subject_ids = [
        os.path.basename(p).split('sub-')[-1].split('_')[0]
        for p in all_b0_paths
    ]
    print(f"\nFound {len(all_subject_ids)} CS-DSI subjects: {all_subject_ids}")

    print("\n===== STEP 2: Building NiftiDataset =====")
    csdsi_nifti = NiftiDataset(
        dataset_name = CSDSI_DATASET_NAME_FOR_LOADING,
        folders      = CSDSI_FOLDERS,
        pat          = CSDSI_FILENAME_PATTERNS,
        subject_ids  = all_subject_ids,
        normalize    = True,
        use_percentile = 99,
    )
    print(f"  Subjects loaded: {len(csdsi_nifti.valid_subject_ids)}")

    print("\n===== STEP 3: HDF5 preprocessing =====")
    if not os.path.exists(CSDSI_H5_PATH):
        print(f"  HDF5 not found — building now:\n    {CSDSI_H5_PATH}")
        preprocess_to_hdf5(csdsi_nifti, CSDSI_H5_PATH)
        print("  Done.")
    else:
        print(f"  HDF5 already exists — reusing:\n    {CSDSI_H5_PATH}")

    if not os.path.isfile(CSDSI_H5_PATH):
        print(f"ERROR: HDF5 not found at {CSDSI_H5_PATH}")
        sys.exit(1)

    print("\n===== STEP 4: Loading model =====")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")

    model = load_best_model(PRETRAINED_MODEL, device)

    # External cohort: no split; every acquisition is evaluated.
    n_subjects = len(csdsi_nifti.valid_subject_ids)
    all_indices = list(range(n_subjects))   # HDF5 row index = position in sorted order

    ds_obj = InferenceH5Dataset(CSDSI_H5_PATH, all_indices)
    ds_ldr = DataLoader(
        ds_obj,
        batch_size  = 1,
        shuffle     = False,
        num_workers = 2,
        pin_memory  = True,
    )
    print(f"\n===== STEP 5: Running inference on {len(ds_obj)} subjects =====")

    try:
        result_df, subject_rows = run_inference_test(
            model        = model,
            test_loader  = ds_ldr,
            device       = device,
            out_dir      = CSDSI_OUT_DIR,
            dataset_name = CSDSI_DATASET_NAME_FOR_INFERENCE,
            folders      = CSDSI_FOLDERS,
        )
    except Exception:
        tb_str = traceback.format_exc()
        print(f"\n*** Inference FAILED ***\n{tb_str}")
        error_log = os.path.join(CSDSI_OUT_DIR, 'inference_errors.txt')
        with open(error_log, 'w') as ef:
            ef.write(tb_str)
        sys.exit(1)

    print("\n===== STEP 7: Summary =====")
    print(result_df.tail(3).to_string())

    csv_path = os.path.join(CSDSI_OUT_DIR, 'csdsi_summary.csv')
    result_df.to_csv(csv_path, float_format=f'%.{mod.DP}f')
    print(f"\n  Metrics CSV → {csv_path}")

    if subject_rows:
        print("\n===== STEP 8: Saving plots =====")
        try:
            plot_violin_all_subjects(subject_rows, CSDSI_OUT_DIR)
            plot_cross_dataset_boxplot(subject_rows, CSDSI_OUT_DIR)
            plot_cross_dataset_boxviolin(subject_rows, CSDSI_OUT_DIR)
        except Exception:
            print("  [WARNING] Some plots failed:\n" + traceback.format_exc())

    print(f"\n===== Done =====\nAll CS-DSI outputs saved in:\n  {CSDSI_OUT_DIR}")

if __name__ == '__main__':
    main()
