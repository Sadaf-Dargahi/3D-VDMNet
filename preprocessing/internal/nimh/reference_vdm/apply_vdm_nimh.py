#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Warp each volume of the distorted (flipped) DWI of each NIMH-HV subject with its TOPUP reference VDM."""

import os
import torch
import torch.nn.functional as F
import nibabel as nib
import numpy as np

def apply_vdm_along_y(dwi_3d_tensor, vdm_y_3d_tensor, voxel_size_y):
    """Warp a (1, 1, D, H, W) volume along H (Y) with a VDM in mm: samples at y + VDM."""
    N, C, D, H, W = dwi_3d_tensor.shape
    assert (N, C, D, H, W) == vdm_y_3d_tensor.shape, "DWI and VDM shapes do not match!"

    d_lin = torch.linspace(-1, 1, D, device=dwi_3d_tensor.device)
    h_lin = torch.linspace(-1, 1, H, device=dwi_3d_tensor.device)
    w_lin = torch.linspace(-1, 1, W, device=dwi_3d_tensor.device)
    grid_d, grid_h, grid_w = torch.meshgrid(d_lin, h_lin, w_lin, indexing='ij')

    # channel order in PyTorch grid_sample is (x=grid[...,0], y=grid[...,1], z=grid[...,2])
    base_grid = torch.stack((grid_w, grid_h, grid_d), dim=-1).unsqueeze(0)

    dy_3d = vdm_y_3d_tensor[0, 0, ...]

    warped_grid = base_grid.clone()

    # H is the phase-encoding (Y) dimension; dividing by (H * voxel_size_y / 2)
    # converts mm to normalized grid units.
    dy_norm = dy_3d / (H * voxel_size_y / 2.0)

    warped_grid[0, ..., 1] = base_grid[0, ..., 1] + dy_norm

    warped_grid = torch.clamp(warped_grid, min=-1.0, max=1.0)

    warped_3d = F.grid_sample(
        dwi_3d_tensor,
        warped_grid,
        mode='bilinear',
        padding_mode='border',
        align_corners=True
    )
    return warped_3d

def main():
    dwi_directory = '/path/to/your/raw_data/NIMH'
    vdm_directory = "/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_VDM_B0/VDM"
    output_directory = '/path/to/your/project_root/train_data/NIMH/TOPUP/TOPUP_VDM_B0/applyingVDM'
    os.makedirs(output_directory, exist_ok=True)

    vdm_files = os.listdir(vdm_directory)
    subject_ids = [filename.split('_')[0] for filename in vdm_files]

    for subject_id in subject_ids:
        dwi_path = os.path.join(
            dwi_directory,
            f'{subject_id}',
            'ses-01',
            'dwi',
            f'{subject_id}_ses-01_dir-flipped_dwi.nii.gz'
        )
        if not os.path.exists(dwi_path):
            print(f"DWI file not found for subject {subject_id}. Skipping...")
            continue

        vdm_path = os.path.join(vdm_directory, f'{subject_id}_VDM.nii.gz')
        if not os.path.exists(vdm_path):
            print(f"VDM file not found for subject {subject_id}. Skipping...")
            continue

        dwi_img = nib.load(dwi_path)
        dwi_data = dwi_img.get_fdata()
        vdm_img = nib.load(vdm_path)
        vdm_data = vdm_img.get_fdata()

        if vdm_data.ndim == 3:
            vdm_data = np.expand_dims(vdm_data, axis=-1)
            vdm_data = np.repeat(vdm_data, 3, axis=-1)

        if vdm_data.shape[-1] != 3:
            raise ValueError("VDM data should have 3 components in the last dimension.")

        vdm_y = vdm_data[..., 1]

        dwi_corrected_data = np.zeros_like(dwi_data)

        voxel_size_y = 1.8125   # PE voxel size (mm), NIMH-HV grid
        n_volumes = dwi_data.shape[-1]
        for vol_idx in range(n_volumes):
            single_vol_np = dwi_data[..., vol_idx]

            single_vol_np = np.transpose(single_vol_np, (2, 1, 0))
            single_vdm_y   = np.transpose(vdm_y,       (2, 1, 0))

            single_vol_tensor = torch.from_numpy(single_vol_np).float().unsqueeze(0).unsqueeze(0)
            single_vdm_y_tensor = torch.from_numpy(single_vdm_y).float().unsqueeze(0).unsqueeze(0)

            warped_tensor = apply_vdm_along_y(
                dwi_3d_tensor=single_vol_tensor,
                vdm_y_3d_tensor=single_vdm_y_tensor,
                voxel_size_y=voxel_size_y
            )
            warped_np = warped_tensor.squeeze(0).squeeze(0).cpu().numpy()

            warped_np = np.transpose(warped_np, (2, 1, 0))

            dwi_corrected_data[..., vol_idx] = warped_np

        corrected_img = nib.Nifti1Image(dwi_corrected_data, dwi_img.affine, dwi_img.header)
        output_path = os.path.join(output_directory, f'{subject_id}_AP_corrected_allvolumes.nii.gz')
        nib.save(corrected_img, output_path)

        print(f"Saved corrected DWI for subject {subject_id} to {output_path}")

if __name__ == "__main__":
    main()
