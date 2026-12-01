#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Apply Jacobian intensity modulation to the warped NIMH-HV b0 images."""

import nibabel as nib
import torch
import os

jacobian_base_path = "/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_VDM_B0/jacobian"
warped_b0_path = '/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_VDM_B0/applyingVDM'
output_base_path = '/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_VDM_B0/TOPUP_intensity_correction'
os.makedirs(output_base_path, exist_ok=True)

subject_files = [f for f in os.listdir(jacobian_base_path) if f.endswith('_Jacobianfield.nii.gz')]
subject_ids = [os.path.splitext(f)[0].split('_Jacobianfield')[0] for f in subject_files]

for subject_id in subject_ids:
    jacobian_field_path = os.path.join(jacobian_base_path, f'{subject_id}_Jacobianfield.nii.gz')

    print(f"Processing subject: {subject_id}")

    try:
        jacobian_field_nii = nib.load(jacobian_field_path)
        jacobian_field = jacobian_field_nii.get_fdata()

        b0_img = nib.load(os.path.join(warped_b0_path, f'{subject_id}_AP_corrected_allvolumes.nii.gz'))
        b0_data = b0_img.get_fdata()

        jacobian_field_tensor = torch.tensor(jacobian_field, dtype=torch.float32)
        b0_tensor = torch.tensor(b0_data, dtype=torch.float32)

        corrected_volumes = []

        for i in range(b0_tensor.shape[-1]):
            volume = b0_tensor[..., i]
            corrected_volume = jacobian_field_tensor * volume
            corrected_volumes.append(corrected_volume)

        corrected_image_tensor = torch.stack(corrected_volumes, dim=-1)

        corrected_image = corrected_image_tensor.numpy()

        dwi_root = "/path/to/your/raw_data/NIMH"
        dwi_path = os.path.join(
            dwi_root,
            subject_id,
            "ses-01",
            "dwi",
            f"{subject_id}_ses-01_dir-flipped_dwi.nii.gz",
        )
        if os.path.exists(dwi_path):
            ref_img = nib.load(dwi_path)
        else:
            ref_img = b0_img
            print(f"[WARNING] DWI not found for {subject_id}; using the warped-image header.")

        corrected_image_nii = nib.Nifti1Image(corrected_image, ref_img.affine, ref_img.header)
        corrected_image_path = os.path.join(
            output_base_path,
            f"Intensity_geometric_{subject_id}_AP_corrected_allvolumes.nii.gz",
        )
        nib.save(corrected_image_nii, corrected_image_path)

        nib.save(corrected_image_nii, corrected_image_path)
        print(f"Saved corrected image for subject: {subject_id}")

    except Exception as e:
        print(f"Error processing subject {subject_id}: {e}")
