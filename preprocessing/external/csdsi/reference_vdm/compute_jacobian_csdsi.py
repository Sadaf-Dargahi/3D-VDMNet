#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute the Jacobian determinant of the TOPUP reference VDMs for CS-DSI."""

import nibabel as nib
import numpy as np
import os

voxel_size_y = 1.8125   # PE voxel size (mm), NIMH-HV grid
def calculate_jacobian(vdm_file_path, output_dir, voxel_size_y):
    """Save the Jacobian J = 1 + dVDM/dy (forward difference / voxel size) of one VDM."""
    vdm_img = nib.load(vdm_file_path)
    vdm_data = vdm_img.get_fdata()

    if vdm_data.ndim == 2:
        dy = (vdm_data[1:, :] - vdm_data[:-1, :]) / voxel_size_y
        dy = np.pad(dy, ((0, 1), (0, 0)), mode='edge')
    elif vdm_data.ndim == 3:
        dy = (vdm_data[:, 1:, :] - vdm_data[:, :-1, :]) / voxel_size_y
        last_slice = dy[:, -1:, :]
        dy = np.concatenate([dy, last_slice], axis=1)
    else:
        raise ValueError(f"Unsupported VDM data dimension: {vdm_data.ndim}")

    JField = 1 + dy

    JField_img = nib.Nifti1Image(JField, vdm_img.affine, vdm_img.header)

    subject_id = os.path.basename(vdm_file_path).split('_')[0]

    output_file_path = os.path.join(output_dir, f'{subject_id}_Jacobianfield.nii.gz')
    nib.save(JField_img, output_file_path)
    print(f"Saved Jacobian field for {subject_id} to {output_file_path}")

vdm_dir    = "/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_VDM_B0/VDM"
output_dir = "/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_VDM_B0/jacobian"

os.makedirs(output_dir, exist_ok=True)

for vdm_file in os.listdir(vdm_dir):
    if vdm_file.endswith('_VDM.nii.gz'):
        vdm_file_path = os.path.join(vdm_dir, vdm_file)
        calculate_jacobian(vdm_file_path, output_dir, voxel_size_y)
