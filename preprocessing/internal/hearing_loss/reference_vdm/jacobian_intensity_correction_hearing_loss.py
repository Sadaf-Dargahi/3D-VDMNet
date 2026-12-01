#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Apply Jacobian intensity modulation to the warped Hearing Loss b0 images."""

import nibabel as nib
import torch
import os

jacobian_base_path = "/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_VDM_B0/jacobian"
apcorr_base_path   = '/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_VDM_B0/applyingVDM'
output_base_path   = '/path/to/your/project_root/train_data/hearingloss/TOPUP/TOPUP_VDM_B0/TOPUP_intensity_correction'
os.makedirs(output_base_path, exist_ok=True)

read_out_time = 0.040356   # total readout time (s), NIMH-HV
voxel_size_y = 1.8125   # PE voxel size (mm), NIMH-HV grid
subject_files = [f for f in os.listdir(jacobian_base_path) if f.endswith('_Jacobianfield.nii.gz')]
session_numbers = [os.path.splitext(f)[0].split('_Jacobianfield')[0] for f in subject_files]

for session_number in session_numbers:
    jacobian_field_path = os.path.join(jacobian_base_path, f'{session_number}_Jacobianfield.nii.gz')
    ap_path  = os.path.join(apcorr_base_path,   f"{session_number}_hearingloss_TU_AP_corrected.nii.gz")

    print(f"Processing session: {session_number}")
    if not os.path.isfile(jacobian_field_path):
        print(f"[Skip] Missing Jacobian: {jacobian_field_path}")
        continue
    if not os.path.isfile(ap_path):
        print(f"[Skip] Missing AP corrected image: {ap_path}")
        continue

    try:

        jacobian_field_nii = nib.load(jacobian_field_path)
        jacobian_field = jacobian_field_nii.get_fdata()

        b0_img = nib.load(os.path.join(ap_path))
        b0_data = b0_img.get_fdata()

        jacobian_field_tensor = torch.tensor(jacobian_field, dtype=torch.float32)
        b0_tensor = torch.tensor(b0_data, dtype=torch.float32)

        corrected_image_tensor = jacobian_field_tensor * b0_tensor

        corrected_image = corrected_image_tensor.numpy()

        corrected_image_nii = nib.Nifti1Image(corrected_image, affine=b0_img.affine)

        corrected_image_path = os.path.join(output_base_path, f'Intensity_geometric_{session_number}_hearingloss_TU_AP_corrected.nii.gz')

        nib.save(corrected_image_nii, corrected_image_path)
        print(f"Saved corrected image for session: {session_number}")

    except Exception as e:
        print(f"Error processing session {session_number}: {e}")
