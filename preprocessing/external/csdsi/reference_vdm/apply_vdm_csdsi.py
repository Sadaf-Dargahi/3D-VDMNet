#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Warp the distorted b0 image of each CS-DSI subject with its TOPUP reference VDM."""

# The VDM is applied to the AP b0 in NIMH space (AP_NIMHspace, produced by
# estimate_topup_field_csdsi.sh).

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
    dwi_directory = '/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_FM/fslroi/AP_NIMHspace'
    vdm_directory = '/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_VDM_B0/VDM'
    output_directory = '/path/to/your/project_root/external_data/CS-DSI/TOPUP/TOPUP_VDM_B0/applyingVDM'
    os.makedirs(output_directory, exist_ok=True)

    voxel_size_y = 1.8125   # PE voxel size (mm), NIMH-HV grid
    vdm_files = os.listdir(vdm_directory)
    subject_ids = [filename.split('_')[0] for filename in vdm_files]

    for subject_id in subject_ids:
        dwi_path = os.path.join(dwi_directory, f'{subject_id}_AP_NIMHspace.nii.gz')

        if not os.path.exists(dwi_path):
            print(f"DWI file not found for subject {subject_id}. Skipping...")
            continue

        vdm_path = os.path.join(vdm_directory, f'{subject_id}_VDM.nii.gz')
        if not os.path.exists(vdm_path):
            print(f"VDM file not found for subject {subject_id}. Skipping...")
            continue

        dwi_img = nib.load(dwi_path)
        dwi_data = dwi_img.get_fdata()
        print(f"{subject_id} | dwi_data shape: {dwi_data.shape}")

        vdm_img = nib.load(vdm_path)
        vdm_data = vdm_img.get_fdata()
        print(f"{subject_id} | vdm_data shape: {vdm_data.shape}")

        if dwi_data.ndim != 3:
            print(f"[Skip] Expected 3D DWI, got {dwi_data.ndim}D for {subject_id}")
            continue
        if vdm_data.ndim != 3:
            print(f"[Skip] Expected 3D VDM, got {vdm_data.ndim}D for {subject_id}")
            continue
        if dwi_data.shape != vdm_data.shape:
            raise ValueError(f"Shape mismatch for {subject_id}: DWI {dwi_data.shape} vs VDM {vdm_data.shape}")

        # Reorder to PyTorch convention: [D,H,W] = [Z,Y,X]
        dwi_zyx = np.transpose(dwi_data, (2, 1, 0))
        vdm_zyx = np.transpose(vdm_data, (2, 1, 0))

        dwi_t = torch.from_numpy(dwi_zyx).float().unsqueeze(0).unsqueeze(0)
        vdm_t = torch.from_numpy(vdm_zyx).float().unsqueeze(0).unsqueeze(0)

        warped_t = apply_vdm_along_y(dwi_t, vdm_t, voxel_size_y=voxel_size_y)

        warped_zyx = warped_t.squeeze(0).squeeze(0).cpu().numpy()
        warped_xyz = np.transpose(warped_zyx, (2, 1, 0))

        corrected_img = nib.Nifti1Image(warped_xyz, dwi_img.affine, dwi_img.header)
        output_path = os.path.join(output_directory, f"{subject_id}_AP_corrected.nii.gz")
        nib.save(corrected_img, output_path)

        print(f"Saved: {output_path}")

if __name__ == "__main__":
    main()
