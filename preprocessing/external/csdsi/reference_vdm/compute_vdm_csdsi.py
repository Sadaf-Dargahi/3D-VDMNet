#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert TOPUP field maps to reference voxel displacement maps for CS-DSI."""

import os
from glob import glob
import nibabel as nib
import numpy as np

FM_topup_directory = "/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_FM/TOPUP_RESULTS"
output_directory ="/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_VDM_B0/VDM"

read_out_time = 0.040356   # total readout time (s), NIMH-HV
voxel_size_y = 1.8125   # PE voxel size (mm), NIMH-HV grid
os.makedirs(output_directory, exist_ok=True)

for sub_folder in os.listdir(FM_topup_directory):
    subject_name = sub_folder.split('_topup')[0]
    sub_path = os.path.join(FM_topup_directory, sub_folder)
    if not os.path.isdir(sub_path):
        continue

    fmap_fname = "topup_FM_Hz.nii.gz"
    fmap_path  = os.path.join(sub_path, fmap_fname)

    field_map_img = nib.load(fmap_path)
    field_map_data = field_map_img.get_fdata()

    print(f"Field map data shape: {field_map_data.shape}")

    VDM_data = field_map_data * read_out_time * voxel_size_y
    print("Shape of VDM_data before:", VDM_data.shape)

    VDM_img = nib.Nifti1Image(VDM_data, field_map_img.affine, field_map_img.header)
    print("Shape of VDM_img before:", VDM_img.shape)

    output_path = os.path.join(output_directory, f"{subject_name}_VDM.nii.gz")
    nib.save(VDM_img, output_path)

    print(f"VDM image saved: {output_path}")
