#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert TOPUP field maps to reference voxel displacement maps for Hearing Loss."""

import os
import nibabel as nib
import glob

FM_topup_base = "/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_FM/TOPUP_RESULTS"
output_directory = "/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_VDM_B0/VDM"

read_out_time = 0.040356   # total readout time (s), NIMH-HV
voxel_size_y = 1.8125   # PE voxel size (mm), NIMH-HV grid
os.makedirs(output_directory, exist_ok=True)

fmap_paths = sorted(glob.glob(os.path.join(FM_topup_base, "*", "topup_FM_Hz.nii.gz")))

if not fmap_paths:
    print(f"[Warning] No field maps found under {FM_topup_base}")

for fmap_path in fmap_paths:

    ses_folder = os.path.basename(os.path.dirname(fmap_path))

    field_map_img  = nib.load(fmap_path)
    field_map_data = field_map_img.get_fdata()
    print(f"{ses_folder} | Shape: {field_map_data.shape}")

    # VDM (mm) = FieldMap (Hz) × readout_time (s) × voxel_size_y (mm)
    VDM_data = field_map_data * read_out_time * voxel_size_y

    VDM_img = nib.Nifti1Image(
        VDM_data,
        field_map_img.affine,
        field_map_img.header
    )

    sub_name = ses_folder.replace("_topup", "")
    output_path = os.path.join(output_directory, f"{sub_name}_hearingloss_TU_VDM.nii.gz")
    nib.save(VDM_img, output_path)
    print(f"Saved: {output_path}")
