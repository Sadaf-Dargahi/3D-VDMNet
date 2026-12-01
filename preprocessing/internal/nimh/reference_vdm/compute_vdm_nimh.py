#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert TOPUP field maps to reference voxel displacement maps for NIMH-HV."""

import os
import nibabel as nib
import numpy as np

FM_topup_directory = "/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_FM/topupresults/topup_fout_FM"
output_directory = "/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_VDM_B0/VDM"
read_out_time = 0.040356   # total readout time (s), NIMH-HV
voxel_size_y = 1.8125   # PE voxel size (mm), NIMH-HV grid
if not os.path.exists(output_directory):
    os.makedirs(output_directory)

for subject_filename in os.listdir(FM_topup_directory):
    if subject_filename.endswith("_AP_PA_topup_fout.nii.gz"):
        subject_name = subject_filename.split('_AP_PA_topup_fout.nii.gz')[0]
        field_map_path = os.path.join(FM_topup_directory, subject_filename)

        if not os.path.exists(field_map_path):
            print(f"Field map file not found: {field_map_path}")
        else:
            try:
                print(f"Processing subject: {subject_name}")
                print(f"Field map path: {field_map_path}")

                field_map_img = nib.load(field_map_path)
                field_map_data = field_map_img.get_fdata()

                print(f"Field map data shape: {field_map_data.shape}")

                VDM_data = field_map_data * read_out_time * voxel_size_y
                print("Shape of VDM_data before:", VDM_data.shape)

                VDM_img = nib.Nifti1Image(VDM_data, field_map_img.affine, field_map_img.header)
                print("Shape of VDM_img before:", VDM_img.shape)

                output_path = os.path.join(output_directory, f"sub-{subject_name}_VDM.nii.gz")
                nib.save(VDM_img, output_path)

                print(f"VDM image saved: {output_path}")
            except Exception as e:
                print(f"Error processing {subject_name}: {e}")
