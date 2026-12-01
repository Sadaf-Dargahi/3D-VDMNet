#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Run 3D-VDMNet inference on the MASSIVE external cohort."""

import os

import sys
import glob
import traceback

import numpy as np
import nibabel as nib
import torch
from torch.utils.data import DataLoader

import massive_core as mod
from massive_core import (
    preprocess_to_hdf5,
    InferenceH5Dataset,
    load_best_model,
    run_inference_test,
    plot_violin_all_subjects,
    plot_cross_dataset_boxplot,
    plot_cross_dataset_boxviolin,
)

# Configuration
MASSIVE_DATA_ROOT = "/path/to/your/project_root/external_data/MASSIVE"

RESULTS_ROOT = "/path/to/your/project_root/results"

# Released 3D-VDMNet weights, resolved relative to this repository
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRETRAINED_MODEL = os.path.join(REPO_ROOT, 'model_weights', 'best_model.pth')

MASSIVE_OUT_DIR = os.path.join(RESULTS_ROOT, "external_inference", "MASSIVE", "inference_massive")

MASSIVE_H5_PATH = os.path.join(MASSIVE_OUT_DIR, 'massive_data.h5')

_prepr = os.path.join(MASSIVE_DATA_ROOT, 'data_preprocessing_AP')
_topup = os.path.join(MASSIVE_DATA_ROOT, 'TOPUP', 'TOPUP_VDM_B0')

MASSIVE_FOLDERS = {
    'b0':      os.path.join(_prepr, 'b0_masked'),
    't1':      os.path.join(_prepr, 'T1_masked'),
    'd_mask':  os.path.join(_prepr, 'd_t1mask_b0space_t1fs'),
    'nd_mask': os.path.join(_prepr, 't1mask_b0space_t1fs'),
    'vdm':     os.path.join(_topup, 'VDM'),
    'ref_b0':  os.path.join(_topup, 'TOPUP_intensity_correction'),
    'synb0':   os.path.join(MASSIVE_DATA_ROOT, 'synb0', 'Synb0_TOPUP_FM'),
}

MASSIVE_FILENAME_PATTERNS = {
    'vdm_glob':    'ses_*_MASSIVE_TU_VDM.nii.gz',
    'vdm_tmpl':    'ses_{sid}_MASSIVE_TU_VDM.nii.gz',
    'ref_b0_glob': 'Intensity_geometric_ses_*_MASSIVE_TU_AP_corrected.nii.gz',
    'ref_b0_tmpl': 'Intensity_geometric_ses_{sid}_MASSIVE_TU_AP_corrected.nii.gz',
}

MASSIVE_DATASET_NAME = 'MASSIVE'

_original_dataset_filename_patterns = mod.dataset_filename_patterns

def dataset_filename_patterns_with_massive(dataset_name):
    if dataset_name == MASSIVE_DATASET_NAME:
        return MASSIVE_FILENAME_PATTERNS
    return _original_dataset_filename_patterns(dataset_name)

mod.dataset_filename_patterns = dataset_filename_patterns_with_massive

# MASSIVE NIfTI indexing
# Only subject discovery and file-list construction are overridden.

class MassiveNiftiDataset(mod.NiftiDataset):
    """NiftiDataset subclass for MASSIVE."""

    def __init__(self, folders, pat, subject_ids=None,
                 normalize=True, use_percentile=99):
        # The parent constructor is called with normalize=False; subjects and
        # intensity statistics are then recomputed with the MASSIVE patterns.
        super(mod.NiftiDataset, self).__init__()

        self.dataset_name = MASSIVE_DATASET_NAME
        self.folders = folders
        self.pat = pat
        self.normalize = normalize
        self.use_percentile = use_percentile

        # Re-discover subjects with the MASSIVE 'AP_ses_*' pattern
        # and restrict them to the requested subject_ids.
        from glob import glob as _glob

        def _sid_from_ap_ses(fp):
            return os.path.basename(fp).split('AP_ses_')[-1].split('_')[0]

        def _sid_from_vdm(fp):
            return os.path.basename(fp).split('ses_')[-1].split('_')[0]

        def _sid_from_ref_b0(fp):
            return os.path.basename(fp).split('Intensity_geometric_ses_')[-1].split('_')[0]

        b0_sids  = {_sid_from_ap_ses(f) for f in
                    _glob(os.path.join(folders['b0'],      'AP_ses_*_b0_masked.nii.gz'))}
        t1_sids  = {_sid_from_ap_ses(f) for f in
                    _glob(os.path.join(folders['t1'],      'AP_ses_*_T1_masked.nii.gz'))}
        dm_sids  = {_sid_from_ap_ses(f) for f in
                    _glob(os.path.join(folders['d_mask'],  'AP_ses_*_d_t1mask_b0space_t1fs.nii.gz'))}
        ndm_sids = {_sid_from_ap_ses(f) for f in
                    _glob(os.path.join(folders['nd_mask'], 'AP_ses_*_t1mask_b0space_t1fs.nii.gz'))}
        vdm_sids = {_sid_from_vdm(f) for f in
                    _glob(os.path.join(folders['vdm'],     'ses_*_MASSIVE_TU_VDM.nii.gz'))}
        rb0_sids = {_sid_from_ref_b0(f) for f in
                    _glob(os.path.join(folders['ref_b0'],
                                       'Intensity_geometric_ses_*_MASSIVE_TU_AP_corrected.nii.gz'))}

        valid = sorted(b0_sids & t1_sids & dm_sids & ndm_sids & vdm_sids & rb0_sids)

        if subject_ids is not None:
            valid = [s for s in valid if s in set(subject_ids)]

        if not valid:
            raise ValueError(
                f"No matching MASSIVE subjects found.\n"
                f"  b0  folder : {folders['b0']}\n"
                f"  b0  sids   : {sorted(b0_sids)}\n"
                f"  vdm sids   : {sorted(vdm_sids)}\n"
                f"  rb0 sids   : {sorted(rb0_sids)}\n"
            )

        self.valid_subject_ids = valid

        self.b0_files        = [
            os.path.join(folders['b0'],
                         f'AP_ses_{s}_b0_masked.nii.gz')                          for s in valid]
        self.t1_files        = [
            os.path.join(folders['t1'],
                         f'AP_ses_{s}_T1_masked.nii.gz')                          for s in valid]
        self.mask_files      = [
            os.path.join(folders['d_mask'],
                         f'AP_ses_{s}_d_t1mask_b0space_t1fs.nii.gz')              for s in valid]
        self.nond_mask_files = [
            os.path.join(folders['nd_mask'],
                         f'AP_ses_{s}_t1mask_b0space_t1fs.nii.gz')                for s in valid]
        self.vdm_files       = [
            os.path.join(folders['vdm'],
                         pat['vdm_tmpl'].format(sid=s))                            for s in valid]
        self.ref_b0_files    = [
            os.path.join(folders['ref_b0'],
                         pat['ref_b0_tmpl'].format(sid=s))                         for s in valid]

        if normalize:
            self.subject_norm = {}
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
                b0_max = np.percentile(b0_pos, use_percentile)
                t1_max = np.percentile(t1_pos, use_percentile)
                self.subject_norm[sid] = {
                    'b0_min': 0., 'b0_max': b0_max,
                    't1_min': 0., 't1_max': t1_max,
                }

        print(
            f"  MassiveNiftiDataset: {len(valid)} subjects  "
            f"(b0 folder: {folders['b0']})"
        )

# Main

def main():

    os.makedirs(MASSIVE_OUT_DIR, exist_ok=True)

    b0_pattern = os.path.join(MASSIVE_FOLDERS['b0'], 'AP_ses_*_b0_masked.nii.gz')
    all_b0_paths = sorted(glob.glob(b0_pattern))

    if not all_b0_paths:
        raise RuntimeError(
            f"No B0 files found matching:\n  {b0_pattern}\n"
            "Check that MASSIVE_FOLDERS['b0'] is correct."
        )

    all_subject_ids = [
        os.path.basename(p).split('AP_ses_')[-1].split('_')[0]
        for p in all_b0_paths
    ]
    print(f"\nFound {len(all_subject_ids)} MASSIVE subjects: {all_subject_ids}")

    print("\n===== STEP 2: Building MassiveNiftiDataset =====")
    massive_nifti = MassiveNiftiDataset(
        folders        = MASSIVE_FOLDERS,
        pat            = MASSIVE_FILENAME_PATTERNS,
        subject_ids    = all_subject_ids,
        normalize      = True,
        use_percentile = 99,
    )
    print(f"  Subjects loaded: {len(massive_nifti.valid_subject_ids)}")

    print("\n===== STEP 3: HDF5 preprocessing =====")
    if not os.path.exists(MASSIVE_H5_PATH):
        print(f"  HDF5 not found — building now:\n    {MASSIVE_H5_PATH}")
        preprocess_to_hdf5(massive_nifti, MASSIVE_H5_PATH)
        print("  Done.")
    else:
        print(f"  HDF5 already exists — reusing:\n    {MASSIVE_H5_PATH}")

    if not os.path.isfile(MASSIVE_H5_PATH):
        print(f"ERROR: HDF5 not found at {MASSIVE_H5_PATH}")
        sys.exit(1)

    print("\n===== STEP 4: Loading model =====")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")

    model = load_best_model(PRETRAINED_MODEL, device)

    # External cohort: no split; every acquisition is evaluated.
    n_subjects  = len(massive_nifti.valid_subject_ids)
    all_indices = list(range(n_subjects))

    ds_obj = InferenceH5Dataset(MASSIVE_H5_PATH, all_indices)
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
            out_dir      = MASSIVE_OUT_DIR,
            dataset_name = MASSIVE_DATASET_NAME,
            folders      = MASSIVE_FOLDERS,
        )
    except Exception:
        tb_str = traceback.format_exc()
        print(f"\n*** Inference FAILED ***\n{tb_str}")
        error_log = os.path.join(MASSIVE_OUT_DIR, 'inference_errors.txt')
        with open(error_log, 'w') as ef:
            ef.write(tb_str)
        sys.exit(1)

    print("\n===== STEP 7: Summary =====")
    print(result_df.tail(3).to_string())

    csv_path = os.path.join(MASSIVE_OUT_DIR, 'massive_summary.csv')
    result_df.to_csv(csv_path, float_format=f'%.{mod.DP}f')
    print(f"\n  Metrics CSV → {csv_path}")

    if subject_rows:
        print("\n===== STEP 8: Saving plots =====")
        try:
            plot_violin_all_subjects(subject_rows, MASSIVE_OUT_DIR)
            plot_cross_dataset_boxplot(subject_rows, MASSIVE_OUT_DIR)
            plot_cross_dataset_boxviolin(subject_rows, MASSIVE_OUT_DIR)
        except Exception:
            print("  [WARNING] Some plots failed:\n" + traceback.format_exc())

    print(
        f"\n===== Done =====\n"
        f"All MASSIVE outputs saved in:\n  {MASSIVE_OUT_DIR}"
    )

if __name__ == '__main__':
    main()
