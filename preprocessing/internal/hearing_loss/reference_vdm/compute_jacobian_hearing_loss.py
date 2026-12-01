#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute the Jacobian determinant of the TOPUP reference VDMs for Hearing Loss."""

import nibabel as nib
import numpy as np
import os

read_out_time = 0.040356   # total readout time (s), NIMH-HV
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

    base = os.path.basename(vdm_file_path)
    session_name = base.replace("_hearingloss_TU_VDM.nii.gz", "")

    JField_img = nib.Nifti1Image(JField, vdm_img.affine, vdm_img.header)

    output_file_path = os.path.join(output_dir, f'{session_name}_Jacobianfield.nii.gz')
    nib.save(JField_img, output_file_path)
    print(f"Saved Jacobian field for {session_name} to {output_file_path}")

vdm_dir    = "/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_VDM_B0/VDM"
output_dir = "/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_VDM_B0/jacobian"

os.makedirs(output_dir, exist_ok=True)

for vdm_file in os.listdir(vdm_dir):
    if vdm_file.endswith('_hearingloss_TU_VDM.nii.gz'):
        vdm_file_path = os.path.join(vdm_dir, vdm_file)
        calculate_jacobian(vdm_file_path, output_dir, voxel_size_y)
