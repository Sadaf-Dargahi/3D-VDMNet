#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert TOPUP field maps to reference voxel displacement maps for MASSIVE."""

import os
import nibabel as nib

FM_topup_base = "/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_FM"
output_directory = "/path/to/your/project_root/external_data/MASSIVE/TOPUP/TOPUP_VDM_B0/VDM"

read_out_time = 0.040356   # total readout time (s), NIMH-HV
voxel_size_y = 1.8125   # PE voxel size (mm), NIMH-HV grid
os.makedirs(output_directory, exist_ok=True)

for ses_folder in sorted(os.listdir(FM_topup_base)):

    if not ses_folder.startswith("ses_"):
        continue

    try:
        ses_number = int(ses_folder.split("_")[1])
    except:
        print(f"[Skip] Cannot parse session number from {ses_folder}")
        continue

    fmap_path = os.path.join(
        FM_topup_base,
        ses_folder,
        "TOPUP_RESULTS_new",
        "topup_FM_Hz.nii.gz"
    )

    if not os.path.isfile(fmap_path):
        print(f"[Skip] Missing field map: {fmap_path}")
        continue

    field_map_img = nib.load(fmap_path)
    field_map_data = field_map_img.get_fdata()

    print(f"{ses_folder} | Shape: {field_map_data.shape}")

    # VDM (mm) = FieldMap (Hz) × readout_time (s) × voxel_size_y (mm)
    VDM_data = field_map_data * read_out_time * voxel_size_y

    VDM_img = nib.Nifti1Image(
        VDM_data,
        field_map_img.affine,
        field_map_img.header
    )

    output_path = os.path.join(
        output_directory,
        f"{ses_folder}_MASSIVE_TU_VDM.nii.gz"
    )

    nib.save(VDM_img, output_path)

    print(f"Saved: {output_path}")
