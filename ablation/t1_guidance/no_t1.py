#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T1-guidance ablation: single-channel b0 input; T1-b0 MI loss disabled (mi_weight=0)."""

import os
import time
import random
import logging
import traceback
from collections import defaultdict
from glob import glob

import numpy as np
import pandas as pd
import nibabel as nib
import h5py
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchmetrics.functional import structural_similarity_index_measure as ssim
from sklearn.metrics import normalized_mutual_info_score
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from scipy.ndimage import shift
from scipy.stats import ttest_rel, wilcoxon
from monai.losses import GlobalMutualInformationLoss
import imgaug.augmenters as iaa

# Configuration

TRAIN_DATA_ROOT = '/path/to/your/project_root/train_data'
BASE_PATH       = '/path/to/your/project_root/results/ablation/t1_guidance/no_t1'
SHARED_H5_ROOT  = '/path/to/your/project_root/shared_h5'

# Participants per split for each development cohort
DATASET_CONFIG = {
    'NIMH':        {'n_train': 70, 'n_val': 10, 'n_test': 10},
    'twins':       {'n_train': 70, 'n_val': 10, 'n_test': 10},
    'hearingloss': {'n_train': 62, 'n_val': 10, 'n_test': 10},
    'upperlimb':   {'n_train': 70, 'n_val': 10, 'n_test': 10},
}

DATASET_NAMES = list(DATASET_CONFIG.keys())

display_b0_min = -1000
display_b0_max = 1000
MI_BINS        = 32
MI_SIGMA       = 0.4
MI_RED         = "mean"

# Dataset folders and filename patterns

def dataset_folders(dataset_name):
    root  = os.path.join(TRAIN_DATA_ROOT, dataset_name)
    prepr = os.path.join(root, 'data_preprocessing_AP')
    topup = os.path.join(root, 'TOPUP', 'TOPUP_VDM_B0')
    return {
        'b0':      os.path.join(prepr, 'b0_masked'),
        't1':      os.path.join(prepr, 'T1_masked'),
        'd_mask':  os.path.join(prepr, 'd_t1mask_b0space_t1fs'),
        'nd_mask': os.path.join(prepr, 't1mask_b0space_t1fs'),
        'vdm':     os.path.join(topup, 'VDM'),
        'ref_b0':  os.path.join(topup, 'TOPUP_intensity_correction'),
        'synb0':   os.path.join(root, 'synb0', 'Synb0_TOPUP_FM'),
    }

def dataset_filename_patterns(dataset_name):
    """Define dataset-specific filename patterns for reference VDMs and b0 images."""
    if dataset_name == 'NIMH':
        return {
            'vdm_glob':    'sub-*_VDM.nii.gz',
            'vdm_tmpl':    'sub-{sid}_VDM.nii.gz',
            'ref_b0_glob': 'Intensity_geometric_sub-*_AP_corrected_allvolumes.nii.gz',
            'ref_b0_tmpl': 'Intensity_geometric_sub-{sid}_AP_corrected_allvolumes.nii.gz',
        }
    else:
        n = dataset_name
        return {
            'vdm_glob':    f'sub-*_{n}_TU_VDM.nii.gz',
            'vdm_tmpl':    f'sub-{{sid}}_{n}_TU_VDM.nii.gz',
            'ref_b0_glob': f'Intensity_geometric_sub-*_{n}_TU_AP_corrected.nii.gz',
            'ref_b0_tmpl': f'Intensity_geometric_sub-{{sid}}_{n}_TU_AP_corrected.nii.gz',
        }

def shift_3d(x, dz, dy, dx, fill=0.0):
    assert x.ndim == 4
    C, D, H, W = x.shape
    out = np.full_like(x, fill)
    z_dst = slice(max(0, dz),  min(D, D+dz));  z_src = slice(max(0,-dz), min(D, D-dz))
    y_dst = slice(max(0, dy),  min(H, H+dy));  y_src = slice(max(0,-dy), min(H, H-dy))
    x_dst = slice(max(0, dx),  min(W, W+dx));  x_src = slice(max(0,-dx), min(W, W-dx))
    if any((s.stop-s.start) <= 0 for s in [z_dst, y_dst, x_dst]):
        return out
    out[:, z_dst, y_dst, x_dst] = x[:, z_src, y_src, x_src]
    return out

def crop_and_pad_3d(img, z0, z1, y0, y1, x0, x1, tD, tH, tW, fill=0.0):
    """Crop a channel-first volume to a box and pad it back to a target size."""
    assert img.ndim == 4
    C, D, H, W = img.shape
    cz0,cz1 = max(z0,0),min(z1,D); cy0,cy1 = max(y0,0),min(y1,H); cx0,cx1 = max(x0,0),min(x1,W)
    cropped = img[:, cz0:cz1, cy0:cy1, cx0:cx1]
    pz0 = 0 if z0>=0 else -z0; pz1 = 0 if z1<=D else z1-D
    py0 = 0 if y0>=0 else -y0; py1 = 0 if y1<=H else y1-H
    px0 = 0 if x0>=0 else -x0; px1 = 0 if x1<=W else x1-W
    padded = np.pad(cropped,((0,0),(pz0,pz1),(py0,py1),(px0,px1)),
                    mode='constant', constant_values=fill)
    cD,cH,cW = padded.shape[1:]
    ez0=(tD-cD)//2 if cD<tD else 0; ez1=tD-cD-ez0 if cD<tD else 0
    ey0=(tH-cH)//2 if cH<tH else 0; ey1=tH-cH-ey0 if cH<tH else 0
    ex0=(tW-cW)//2 if cW<tW else 0; ex1=tW-cW-ex0 if cW<tW else 0
    padded = np.pad(padded,((0,0),(ez0,ez1),(ey0,ey1),(ex0,ex1)),
                    mode='constant', constant_values=fill)
    return padded

# NIfTI indexing

class NiftiDataset(Dataset):
    """Index the preprocessed NIfTI files of one cohort."""
    def __init__(self, dataset_name, folders, pat,
                 subject_ids=None, normalize=True, use_percentile=99):
        super().__init__()
        self.dataset_name   = dataset_name
        self.folders        = folders
        self.pat            = pat
        self.normalize      = normalize
        self.use_percentile = use_percentile

        all_b0  = sorted(glob(os.path.join(folders['b0'],     'AP_sub-*_b0_masked.nii.gz')))
        all_t1  = sorted(glob(os.path.join(folders['t1'],     'AP_sub-*_T1_masked.nii.gz')))
        all_dm  = sorted(glob(os.path.join(folders['d_mask'], 'AP_sub-*_d_t1mask_b0space_t1fs.nii.gz')))
        all_ndm = sorted(glob(os.path.join(folders['nd_mask'],'AP_sub-*_t1mask_b0space_t1fs.nii.gz')))

        all_vdm = sorted(glob(os.path.join(folders['vdm'],   pat['vdm_glob'])))
        all_rb0 = sorted(glob(os.path.join(folders['ref_b0'],pat['ref_b0_glob'])))

        def _sid(fp):
            b = os.path.basename(fp)
            for prefix in ['AP_sub-', 'Intensity_geometric_sub-', 'sub-']:
                if prefix in b:
                    s = b.split(prefix)[-1].split('_')[0]
                    return s[4:] if s.startswith('sub-') else s
            return b.split('_')[0]

        sids = {
            'b0':  [_sid(f) for f in all_b0],
            't1':  [_sid(f) for f in all_t1],
            'dm':  [_sid(f) for f in all_dm],
            'ndm': [_sid(f) for f in all_ndm],
            'vdm': [_sid(f) for f in all_vdm],
            'rb0': [_sid(f) for f in all_rb0],
        }

        valid = sorted(
            set(sids['b0']) & set(sids['t1']) & set(sids['dm']) &
            set(sids['ndm']) & set(sids['vdm']) & set(sids['rb0']))

        if subject_ids is not None:
            valid = [s for s in valid if s in set(subject_ids)]

        if not valid:
            raise ValueError(f"No matching subjects found for dataset '{dataset_name}' "
                             f"b0 folder: {folders['b0']}")

        self.valid_subject_ids = valid

        def _vdm_path(s):
            return os.path.join(folders['vdm'],
                                pat['vdm_tmpl'].format(sid=s))

        def _rb0_path(s):
            return os.path.join(folders['ref_b0'],
                                pat['ref_b0_tmpl'].format(sid=s))

        self.b0_files        = [os.path.join(folders['b0'],     f'AP_sub-{s}_b0_masked.nii.gz')            for s in valid]
        self.t1_files        = [os.path.join(folders['t1'],     f'AP_sub-{s}_T1_masked.nii.gz')            for s in valid]
        self.mask_files      = [os.path.join(folders['d_mask'], f'AP_sub-{s}_d_t1mask_b0space_t1fs.nii.gz') for s in valid]
        self.nond_mask_files = [os.path.join(folders['nd_mask'],f'AP_sub-{s}_t1mask_b0space_t1fs.nii.gz')  for s in valid]
        self.vdm_files       = [_vdm_path(s) for s in valid]
        self.ref_b0_files    = [_rb0_path(s) for s in valid]

        print(f"  NiftiDataset [{dataset_name}]: {len(valid)} subjects  "
              f"(b0 folder: {folders['b0']})")

        # Per-subject intensity scaling (99th percentile)
        self.subject_norm = {}
        if normalize:
            for i, sid in enumerate(valid):
                b0d = nib.load(self.b0_files[i]).get_fdata()
                t1d = nib.load(self.t1_files[i]).get_fdata()
                b0_pos = b0d[b0d > 0]
                t1_pos = t1d[t1d > 0]
                if b0_pos.size == 0:
                    print(f"  [WARNING] Subject {sid}: B0 has no positive voxels, using global max")
                    b0_pos = b0d.flatten()
                if t1_pos.size == 0:
                    print(f"  [WARNING] Subject {sid}: T1 has no positive voxels, using global max")
                    t1_pos = t1d.flatten()
                b0_max = np.percentile(b0_pos, use_percentile)
                t1_max = np.percentile(t1_pos, use_percentile)
                self.subject_norm[sid] = {'b0_min': 0., 'b0_max': b0_max,
                                          't1_min': 0., 't1_max': t1_max}

    def __len__(self):
        return len(self.valid_subject_ids)

    def __getitem__(self, idx):
        return None

# HDF5 construction

def preprocess_to_hdf5(nifti_dataset, output_path):
    """Write all subjects of a NiftiDataset to one HDF5 file.

    Images are masked with the dilated mask; normalized b0/T1/reference b0 are scaled to
    [-1, 1] with the per-subject 99th percentile (-1 outside the mask).
    """
    ds = nifti_dataset
    sample_vol = nib.load(ds.b0_files[0]).get_fdata().astype(np.float32)
    sample_rot = np.rot90(sample_vol, k=-3, axes=(0,1))
    H_rot, W_rot, D = sample_rot.shape
    N = len(ds.valid_subject_ids)

    with h5py.File(output_path, 'w') as hf:
        for name in ['b0_volume','t1_volume','b0_TU_ref','vdm_volume',
                     'd_t1mask','nond_t1mask','norm_b0','norm_t1','norm_refb0']:
            hf.create_dataset(name,  shape=(N, D, H_rot, W_rot), dtype=np.float32)
        hf.create_dataset('subject_ids', (N,), dtype='S20')

        def _prep(vol):
            v = np.rot90(vol, k=-3, axes=(0,1))
            return np.ascontiguousarray(np.transpose(v, (2,0,1)))

        for idx in tqdm(range(N), desc=f'Preprocessing {output_path}'):
            sid = ds.valid_subject_ids[idx]
            b0_raw    = nib.load(ds.b0_files[idx]).get_fdata().astype(np.float32)
            t1_raw    = nib.load(ds.t1_files[idx]).get_fdata().astype(np.float32)
            vdm_raw   = nib.load(ds.vdm_files[idx]).get_fdata().astype(np.float32)
            mask_raw  = nib.load(ds.mask_files[idx]).get_fdata().astype(np.float32)
            nond_raw  = nib.load(ds.nond_mask_files[idx]).get_fdata().astype(np.float32)
            refb0_raw = nib.load(ds.ref_b0_files[idx]).get_fdata().astype(np.float32)
            if refb0_raw.ndim == 4:
                refb0_raw = refb0_raw[..., 0]

            mask_raw = (mask_raw > 0.5).astype(np.float32)
            nond_raw = (nond_raw > 0.5).astype(np.float32)
            b0_raw   *= mask_raw; t1_raw *= mask_raw
            vdm_raw  *= mask_raw; refb0_raw *= mask_raw

            b0    = _prep(b0_raw);   t1    = _prep(t1_raw)
            vdm   = _prep(vdm_raw);  mask  = _prep(mask_raw)
            nond  = _prep(nond_raw); refb0 = _prep(refb0_raw)

            norm = ds.subject_norm.get(sid)
            if norm:
                b0mn, b0mx = norm['b0_min'], norm['b0_max']
                t1mn, t1mx = norm['t1_min'], norm['t1_max']
                def _norm(arr, mn, mx):
                    n = 2.*(np.clip(arr,mn,mx)-mn)/(mx-mn+1e-8)-1.
                    return n*mask + (-1.)*(1.-mask)

                b0_n   = _norm(b0,   b0mn, b0mx)
                t1_n   = _norm(t1,   t1mn, t1mx)
                ref_n  = _norm(refb0,b0mn, b0mx)
            else:
                b0_n = t1_n = ref_n = np.zeros_like(b0)

            hf['b0_volume'][idx]  = b0;    hf['t1_volume'][idx]   = t1
            hf['b0_TU_ref'][idx]  = refb0; hf['vdm_volume'][idx]  = vdm
            hf['d_t1mask'][idx]   = mask;  hf['nond_t1mask'][idx] = nond
            hf['norm_b0'][idx]    = b0_n;  hf['norm_t1'][idx]     = t1_n
            hf['norm_refb0'][idx] = ref_n
            hf['subject_ids'][idx] = sid.encode('utf-8')

    print(f"  Saved {output_path}")

# Training dataset and augmentation

class AugmentedH5Dataset(Dataset):
    """Patch or full-volume dataset over selected HDF5 rows, with optional augmentation.

    MixCut samples only from allowed_mix_indices (the training indices during training).
    """
    def __init__(self, h5_path, subject_indices,
                 allowed_mix_indices=None,
                 n_augmented=None, k_chain=None, max_shift=None, augment=True,
                          patch_size=None, patches_per_volume=8):
        super().__init__()
        self.h5_path         = h5_path
        self.subject_indices = list(subject_indices)
        # Restrict MixCut candidates to training subjects only.
        self.allowed_mix_indices = (
            set(subject_indices) if allowed_mix_indices is None
            else set(allowed_mix_indices)
        )
        self.max_shift       = max_shift
        self.augment         = augment
        self.n_augmented = int(n_augmented) if n_augmented is not None else 0
        self.k_chain = int(k_chain) if k_chain is not None else 0
        self.patch_size      = patch_size
        self.patches_per_volume = max(1, int(patches_per_volume))

        self.gamma_aug = iaa.GammaContrast((0.5, 1.5))
        self.aug_list  = ['shift','crop','flip','noise','mixcut','gamma','histo']
        self.aug_pool  = self.aug_list[:]
        self.aug_log   = []

        with h5py.File(self.h5_path, 'r') as hf:
            self.subject_ids = [
                hf['subject_ids'][i].decode('utf-8')
                for i in self.subject_indices]

        self.num_subjects = len(self.subject_indices)

    def random_intensity_lut(self):
        pts = {i: None for i in range(257)}
        pts[0] = 0; pts[256] = 255
        for level in range(8):
            interval = 2**(8-level-1)
            for p in range(0, 256, interval):
                if pts[p] is None:
                    dis = 0.2*(pts[p+interval]-pts[p-interval])
                    lo = int(pts[p-interval]+dis)
                    hi = int(pts[p+interval]-dis)
                    pts[p] = np.random.randint(lo, hi+1)
        return pts

    def norm_to_uint8(self, x_norm, mask01):
        m  = (mask01 > 0.5).astype(np.float32)
        x  = np.clip((x_norm+1.)*0.5*255., 0, 255)*m
        return x.astype(np.uint8)

    def uint8_to_norm(self, x_uint8, mask01):
        m  = (mask01 > 0.5).astype(np.float32)
        xf = x_uint8.astype(np.float32)/255.*2.-1.
        return xf*m + (-1.)*(1.-m)

    def __len__(self):
        if not self.augment and self.patch_size is None:
            return self.num_subjects
        if not self.augment and self.patch_size is not None:
            return self.num_subjects * self.patches_per_volume
        n_variants = self.num_subjects * (1 + self.n_augmented)
        if self.patch_size is not None:
            return n_variants * self.patches_per_volume
        return n_variants

    def _apply_one_aug(self, aug_name, rng,
                       b0, t1, ref_b0, vdm, mask, nond_mask,
                       b0_norm, t1_norm, ref_b0_norm,
                       subject_id, base_index):
        mix_subj_id = "n/a"
        _, D, H, W  = b0.shape

        if aug_name == 'shift':
            dz = rng.randint(-self.max_shift, self.max_shift)
            dy = rng.randint(-self.max_shift, self.max_shift)
            dx = rng.randint(-self.max_shift, self.max_shift)
            for arr, fill in [(b0,0.),(t1,0.),(ref_b0,0.),(vdm,0.),(mask,0.),(nond_mask,0.)]:
                arr[:] = shift_3d(arr, dz, dy, dx, fill)
            b0_norm[:]     = shift_3d(b0_norm,     dz, dy, dx, fill=-1.)
            t1_norm[:]     = shift_3d(t1_norm,     dz, dy, dx, fill=-1.)
            ref_b0_norm[:] = shift_3d(ref_b0_norm, dz, dy, dx, fill=-1.)

        elif aug_name == 'crop':
            min_side = int(0.5*min(D,H,W)); max_side = int(0.9*min(D,H,W))
            max_side = max(max_side, min_side)
            crop_sz  = rng.randint(min_side, max_side); half = crop_sz//2
            cz = rng.randint(0,D-1); cy = rng.randint(0,H-1); cx = rng.randint(0,W-1)
            z0,z1 = cz-half, cz-half+crop_sz
            y0,y1 = cy-half, cy-half+crop_sz
            x0,x1 = cx-half, cx-half+crop_sz
            kw0 = dict(z0=z0,z1=z1,y0=y0,y1=y1,x0=x0,x1=x1,tD=D,tH=H,tW=W)
            b0        = crop_and_pad_3d(b0,        **kw0, fill=0.)
            t1        = crop_and_pad_3d(t1,        **kw0, fill=0.)
            ref_b0    = crop_and_pad_3d(ref_b0,    **kw0, fill=0.)
            vdm       = crop_and_pad_3d(vdm,       **kw0, fill=0.)
            mask      = crop_and_pad_3d(mask,      **kw0, fill=0.)
            nond_mask = crop_and_pad_3d(nond_mask, **kw0, fill=0.)
            b0_norm     = crop_and_pad_3d(b0_norm,     **kw0, fill=-1.)
            t1_norm     = crop_and_pad_3d(t1_norm,     **kw0, fill=-1.)
            ref_b0_norm = crop_and_pad_3d(ref_b0_norm, **kw0, fill=-1.)

        elif aug_name == 'flip':
            for arr in [b0, t1, ref_b0, vdm, mask, nond_mask,
                        b0_norm, t1_norm, ref_b0_norm]:
                arr[:] = np.flip(arr, axis=2).copy()

        elif aug_name == 'noise':
            noise_std = 0.05
            m = (nond_mask > 0).astype(np.float32)
            b0_norm  += np.random.normal(0, noise_std, b0_norm.shape).astype(np.float32)*m
            t1_norm  += np.random.normal(0, noise_std, t1_norm.shape).astype(np.float32)*m
            b0_norm   = np.clip(b0_norm,-1.,1.)*m + (-1.)*(1.-m)
            t1_norm   = np.clip(t1_norm,-1.,1.)*m + (-1.)*(1.-m)

        elif aug_name == 'mixcut':
            with h5py.File(self.h5_path, 'r') as hf2:
                all_h5_sids = [hf2['subject_ids'][j].decode('utf-8')
                               for j in range(hf2['b0_volume'].shape[0])]
            candidates = [
                j for j, sid in enumerate(all_h5_sids)
                if sid != subject_id
                and j != self.subject_indices[base_index]
                and j in self.allowed_mix_indices
            ]
            if candidates:
                mix_idx = rng.choice(candidates)
                with h5py.File(self.h5_path, 'r') as hf2:
                    b0_2   = hf2['b0_volume'][mix_idx].astype(np.float32)[None]
                    t1_2   = hf2['t1_volume'][mix_idx].astype(np.float32)[None]
                    ref_2  = hf2['b0_TU_ref'][mix_idx].astype(np.float32)[None]
                    vdm_2  = hf2['vdm_volume'][mix_idx].astype(np.float32)[None]
                    msk_2  = hf2['d_t1mask'][mix_idx].astype(np.float32)[None]
                    nd_2   = hf2['nond_t1mask'][mix_idx].astype(np.float32)[None]
                    bn_2   = hf2['norm_b0'][mix_idx].astype(np.float32)[None]
                    tn_2   = hf2['norm_t1'][mix_idx].astype(np.float32)[None]
                    rn_2   = hf2['norm_refb0'][mix_idx].astype(np.float32)[None]
                    mix_subj_id = hf2['subject_ids'][mix_idx].decode('utf-8')
                mid_w = W//2
                b0[:,        :,:,mid_w:] = b0_2[:,       :,:,mid_w:]
                t1[:,        :,:,mid_w:] = t1_2[:,       :,:,mid_w:]
                ref_b0[:,    :,:,mid_w:] = ref_2[:,      :,:,mid_w:]
                vdm[:,       :,:,mid_w:] = vdm_2[:,      :,:,mid_w:]
                mask[:,      :,:,mid_w:] = msk_2[:,      :,:,mid_w:]
                nond_mask[:, :,:,mid_w:] = nd_2[:,       :,:,mid_w:]
                b0_norm[:,   :,:,mid_w:] = bn_2[:,       :,:,mid_w:]
                t1_norm[:,   :,:,mid_w:] = tn_2[:,       :,:,mid_w:]
                ref_b0_norm[:,  :,:,mid_w:] = rn_2[:,    :,:,mid_w:]

        elif aug_name == 'gamma':
            m_vol = nond_mask[0]
            b0u = self.norm_to_uint8(b0_norm[0], m_vol)
            t1u = self.norm_to_uint8(t1_norm[0], m_vol)
            det = self.gamma_aug.to_deterministic()
            b0_aug = np.zeros_like(b0u); t1_aug = np.zeros_like(t1u)
            for d in range(b0u.shape[0]):
                b0_aug[d] = det(image=b0u[d,:,:,None])[:,:,0]
                t1_aug[d] = det(image=t1u[d,:,:,None])[:,:,0]
            b0_norm = self.uint8_to_norm(b0_aug, m_vol)[None]
            t1_norm = self.uint8_to_norm(t1_aug, m_vol)[None]

        elif aug_name == 'histo':
            m_vol = nond_mask[0]
            b0u = self.norm_to_uint8(b0_norm[0], m_vol)
            t1u = self.norm_to_uint8(t1_norm[0], m_vol)
            lut_b0 = self.random_intensity_lut(); lut_t1 = self.random_intensity_lut()
            b0_norm = self.uint8_to_norm(np.vectorize(lut_b0.get)(b0u).astype(np.uint8), m_vol)[None]
            t1_norm = self.uint8_to_norm(np.vectorize(lut_t1.get)(t1u).astype(np.uint8), m_vol)[None]

        return (b0, t1, ref_b0, vdm, mask, nond_mask,
                b0_norm, t1_norm, ref_b0_norm, mix_subj_id)

    def __getitem__(self, index):
        if self.patch_size is not None:
            vol_index = index // self.patches_per_volume
        else:
            vol_index = index

        if not self.augment:
            local_base = vol_index
            variant_id = 0
        else:
            local_base = vol_index % self.num_subjects
            variant_id = vol_index // self.num_subjects

        h5_index   = self.subject_indices[local_base]
        seed = (torch.initial_seed() + index) % (2**32-1)
        rng  = random.Random(seed)

        with h5py.File(self.h5_path, 'r') as hf:
            b0          = hf['b0_volume'][h5_index].astype(np.float32)[None]
            t1          = hf['t1_volume'][h5_index].astype(np.float32)[None]
            ref_b0      = hf['b0_TU_ref'][h5_index].astype(np.float32)[None]
            vdm         = hf['vdm_volume'][h5_index].astype(np.float32)[None]
            mask        = hf['d_t1mask'][h5_index].astype(np.float32)[None]
            nond_mask   = hf['nond_t1mask'][h5_index].astype(np.float32)[None]
            b0_norm     = hf['norm_b0'][h5_index].astype(np.float32)[None]
            t1_norm     = hf['norm_t1'][h5_index].astype(np.float32)[None]
            ref_b0_norm = hf['norm_refb0'][h5_index].astype(np.float32)[None]
            subject_id  = hf['subject_ids'][h5_index].decode('utf-8')

        chain = ['none']
        if self.augment and variant_id > 0:
            k     = min(self.k_chain, len(self.aug_pool))
            chain = rng.sample(self.aug_pool, k=k)
            rng.shuffle(chain)
            for aug_name in chain:
                (b0, t1, ref_b0, vdm, mask, nond_mask,
                 b0_norm, t1_norm, ref_b0_norm, _) = self._apply_one_aug(
                    aug_name=aug_name, rng=rng,
                    b0=b0, t1=t1, ref_b0=ref_b0, vdm=vdm,
                    mask=mask, nond_mask=nond_mask,
                    b0_norm=b0_norm, t1_norm=t1_norm, ref_b0_norm=ref_b0_norm,
                    subject_id=subject_id, base_index=local_base)

        if self.patch_size is not None:
            pD,pH,pW = ((self.patch_size,)*3
                        if isinstance(self.patch_size,int)
                        else self.patch_size)
            _, D, H, W = b0.shape
            d0 = rng.randint(0, max(0, D-pD))
            h0 = rng.randint(0, max(0, H-pH))
            w0 = rng.randint(0, max(0, W-pW))
            def _crop(arr):
                return np.ascontiguousarray(arr[:,d0:d0+pD,h0:h0+pH,w0:w0+pW])
            b0=_crop(b0); t1=_crop(t1); ref_b0=_crop(ref_b0); vdm=_crop(vdm)
            mask=_crop(mask); nond_mask=_crop(nond_mask)
            b0_norm=_crop(b0_norm); t1_norm=_crop(t1_norm); ref_b0_norm=_crop(ref_b0_norm)

        return (torch.from_numpy(b0),  torch.from_numpy(t1),
                torch.from_numpy(ref_b0),    torch.from_numpy(vdm),
                torch.from_numpy(mask),      torch.from_numpy(nond_mask),
                subject_id,
                torch.from_numpy(b0_norm),   torch.from_numpy(t1_norm),
                torch.from_numpy(ref_b0_norm))

# Model architecture

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, 1, 1)
        self.gn1   = nn.GroupNorm(8, out_channels)
        self.leaky_relu = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, 1, 1)
        self.gn2   = nn.GroupNorm(8, out_channels)
        self.dropout = nn.Dropout3d(p=0.15)
        if in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 1, 1),
                nn.GroupNorm(8, out_channels))
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        skip = self.skip(x)

        x = self.conv1(x)
        x = self.gn1(x)
        x = self.leaky_relu(x)
        x = self.dropout(x)

        x = self.conv2(x)
        x = self.gn2(x)

        x = x + skip
        x = self.leaky_relu(x)
        return x

# Ablation: the network receives the normalized b0 only (in_channels=1); MI loss disabled.
class UNetSimple(nn.Module):
    """Residual 3D U-Net. Input (B, C, D, H, W) with C=2 (b0, T1) or 1 (b0);
    output (B, 1, D, H, W): VDM in mm along H. D, H, W must be divisible by 16.
    """
    def __init__(self, in_channels=2, out_channels=1):
        super().__init__()

        self.encoder1 = ResidualBlock(in_channels, 8)
        self.encoder2 = ResidualBlock(8,  16)
        self.encoder3 = ResidualBlock(16, 32)
        self.encoder4 = ResidualBlock(32, 64)
        self.bottleneck = nn.Sequential(ResidualBlock(64, 128), nn.Dropout3d(p=0.2))
        self.decoder4 = ResidualBlock(128, 64)
        self.decoder3 = ResidualBlock(64,  32)
        self.decoder2 = ResidualBlock(32,  16)
        self.decoder1 = ResidualBlock(16,  8)
        self.pool = nn.MaxPool3d(2)

        def _up(cin, cout):
            return nn.Sequential(
                nn.ConvTranspose3d(cin, cout, 2, 2),
                nn.GroupNorm(8, cout),
                nn.LeakyReLU(0.2, inplace=True))

        self.upconv4 = _up(128, 64)
        self.upconv3 = _up(64,  32)
        self.upconv2 = _up(32,  16)
        self.upconv1 = _up(16,   8)
        self.output  = nn.Conv3d(8, out_channels, 1)

    def forward(self, x):  # x: [B, 2, D, H, W]
        e1 = self.encoder1(x);  p1 = self.pool(e1)
        e2 = self.encoder2(p1); p2 = self.pool(e2)
        e3 = self.encoder3(p2); p3 = self.pool(e3)
        e4 = self.encoder4(p3); p4 = self.pool(e4)

        b = self.bottleneck(p4)

        d4 = self.decoder4(torch.cat([e4, self.upconv4(b)],  1))
        d3 = self.decoder3(torch.cat([e3, self.upconv3(d4)], 1))
        d2 = self.decoder2(torch.cat([e2, self.upconv2(d3)], 1))
        d1 = self.decoder1(torch.cat([e1, self.upconv1(d2)], 1))
        return self.output(d1)                          # [B, 1, D, H, W]

# Loss functions

@torch.no_grad()
def mi_value_on_masked_voxels(x, y, mi_loss_fn, mask=None, eps=1e-8, max_voxels=None):
    """Mutual information inside a mask (MONAI global MI on min-max scaled voxels)."""
    if not torch.is_tensor(x): x = torch.from_numpy(x)
    if not torch.is_tensor(y): y = torch.from_numpy(y)
    x = x.float().flatten(); y = y.float().flatten()
    if mask is not None:
        if not torch.is_tensor(mask): mask = torch.from_numpy(mask)
        m = (mask.float().flatten() > 0.5)
        x = x[m]; y = y[m]
    if x.numel() < 10: return float('nan')
    if max_voxels and x.numel() > max_voxels:
        idx = torch.randperm(x.numel())[:max_voxels]
        x = x[idx]; y = y[idx]
    x = (x-x.min())/(x.max()-x.min()+eps)
    y = (y-y.min())/(y.max()-y.min()+eps)
    return (-mi_loss_fn(x.view(1,1,1,-1), y.view(1,1,1,-1))).item()

def mi_loss_on_masked_voxels(x, y, mask, mi_loss_fn, eps=1e-8, max_voxels=None):
    """Differentiable MI loss between two images inside a mask (training)."""
    x = x.float().flatten(); y = y.float().flatten()
    m = (mask.float().flatten() > 0.5)
    x = x[m]; y = y[m]
    if x.numel() < 10: return x.new_tensor(0.)
    if max_voxels and x.numel() > max_voxels:
        idx = torch.randperm(x.numel(), device=x.device)[:max_voxels]
        x = x[idx]; y = y[idx]
    x = (x-x.min())/(x.max()-x.min()+eps)
    y = (y-y.min())/(y.max()-y.min()+eps)
    return mi_loss_fn(x.view(1,1,1,-1), y.view(1,1,1,-1))

class CompositeLoss(nn.Module):
    """Training loss: w_vdm*L1(VDM) + w_grad*L_grad(VDM) + w_b0*(1 - SSIM(b0)) + w_mi*L_MI(T1, b0).

    L1 and gradient terms use the dilated mask; SSIM and MI use the non-dilated mask.
    Ablations set excluded weights to zero. Returns (total, l1, ssim, mi, grad).
    """
    def __init__(self, vdm_weight=1, b0_weight=1,
                 mi_weight=0.8, mi_num_bins=32, mi_sigma_ratio=0.4, grad_weight=0.3):
        super(CompositeLoss, self).__init__()
        self.vdm_weight = vdm_weight
        self.b0_weight = b0_weight
        self.mi_weight = mi_weight
        self.mi_num_bins = mi_num_bins
        self.mi_sigma_ratio = mi_sigma_ratio
        self.grad_weight = grad_weight

        self.mi_loss_fn = GlobalMutualInformationLoss(
            kernel_type="gaussian", num_bins=self.mi_num_bins,
            sigma_ratio=self.mi_sigma_ratio, reduction="mean")

    def forward(self, output_vdm, target, mask, nond_mask, b0_corrected=None,
                b0_target=None, t1_central_slice=None):

        if mask.shape[-3:] != output_vdm.shape[-3:]:
            mask = F.interpolate(mask, size=output_vdm.shape[-3:], mode='nearest')

        if nond_mask.shape[-3:] != output_vdm.shape[-3:]:
            nond_mask = F.interpolate(nond_mask, size=output_vdm.shape[-3:], mode='nearest')

        output_vdm = output_vdm * mask
        target = target * mask
        b0_corrected = b0_corrected * nond_mask
        b0_target = b0_target * nond_mask
        t1_central_slice = t1_central_slice * nond_mask

        l1_loss_vdm = torch.abs(target - output_vdm).sum() / (mask.sum() + 1e-8)
        total_loss = self.vdm_weight * l1_loss_vdm

        dx_t = target[..., :, :, 1:] - target[..., :, :, :-1]
        dx_t = F.pad(dx_t, (0,1,0,0,0,0), mode='replicate')

        dx_p = output_vdm[..., :, :, 1:] - output_vdm[..., :, :, :-1]
        dx_p = F.pad(dx_p, (0,1,0,0,0,0), mode='replicate')

        dy_t = target[..., :, 1:, :] - target[..., :, :-1, :]
        dy_t = F.pad(dy_t, (0,0,0,1,0,0), mode='replicate')

        dy_p = output_vdm[..., :, 1:, :] - output_vdm[..., :, :-1, :]
        dy_p = F.pad(dy_p, (0,0,0,1,0,0), mode='replicate')

        dz_t = target[..., 1:, :, :] - target[..., :-1, :, :]
        dz_t = F.pad(dz_t, (0,0,0,0,0,1), mode='replicate')

        dz_p = output_vdm[..., 1:, :, :] - output_vdm[..., :-1, :, :]
        dz_p = F.pad(dz_p, (0,0,0,0,0,1), mode='replicate')

        grad_t = torch.sqrt(dx_t**2 + dy_t**2 + dz_t**2 + 1e-12)
        grad_p = torch.sqrt(dx_p**2 + dy_p**2 + dz_p**2 + 1e-12)

        grad_diff_map = (grad_p - grad_t)**2
        grad_loss = (grad_diff_map * mask).sum() / (mask.sum() + 1e-8)

        total_loss += self.grad_weight * grad_loss

        ssim_loss_b0_value = 0.0
        if b0_corrected is not None and b0_target is not None:

            if b0_corrected.dim() == 3:
                b0_corrected = b0_corrected.unsqueeze(1)
                b0_target = b0_target.unsqueeze(1)

            B = b0_corrected.shape[0]

            b0_corr_norm = torch.zeros_like(b0_corrected)
            b0_tgt_norm  = torch.zeros_like(b0_target)

            mask_b0 = nond_mask
            if mask_b0.shape[-3:] != b0_corrected.shape[-3:]:
                mask_b0 = F.interpolate(mask_b0, size=b0_corrected.shape[-3:], mode='nearest')

            valid_ssim_indices = []
            for i in range(B):
                m_i = (mask_b0[i] > 0.5)
                corr_masked = b0_corrected[i][m_i]
                tgt_masked  = b0_target[i][m_i]

                if corr_masked.numel() == 0 or tgt_masked.numel() == 0:
                    continue

                min_val = torch.min(corr_masked.min(), tgt_masked.min())
                max_val = torch.max(corr_masked.max(), tgt_masked.max())
                denom = (max_val - min_val + 1e-8)

                b0_corr_norm[i] = (b0_corrected[i] - min_val) / denom
                b0_tgt_norm[i]  = (b0_target[i]    - min_val) / denom

                b0_corr_norm[i] = b0_corr_norm[i] * m_i
                b0_tgt_norm[i]  = b0_tgt_norm[i]  * m_i

                valid_ssim_indices.append(i)

            if len(valid_ssim_indices) > 0:
                idx_t = torch.tensor(valid_ssim_indices, device=b0_corr_norm.device)
                ssim_value = ssim(b0_corr_norm[idx_t], b0_tgt_norm[idx_t], data_range=1.0)
            else:
                ssim_value = b0_corr_norm.new_tensor(1.0)
            ssim_loss_b0 = 1 - ssim_value
            ssim_loss_b0_value = ssim_loss_b0.item()

            total_loss += self.b0_weight * ssim_loss_b0

        mi_loss_value = 0.0
        if self.mi_weight > 0 and (t1_central_slice is not None) and (b0_corrected is not None):

            if t1_central_slice.dim() == 3:
                t1_central_slice = t1_central_slice.unsqueeze(1)
            if b0_corrected.dim() == 3:
                b0_corrected = b0_corrected.unsqueeze(1)

            B = b0_corrected.shape[0]
            mi_loss_sum = 0.0
            valid = 0

            for i in range(B):
                mi_loss_i = mi_loss_on_masked_voxels(
                    x=b0_corrected[i],
                    y=t1_central_slice[i],
                    mask=nond_mask[i],
                    mi_loss_fn=self.mi_loss_fn,
                    max_voxels=None
                )
                if torch.isfinite(mi_loss_i):
                    mi_loss_sum = mi_loss_sum + mi_loss_i
                    valid += 1

            if valid > 0:
                mi_loss_mean = mi_loss_sum / valid
                total_loss += self.mi_weight * mi_loss_mean
                mi_loss_value = mi_loss_mean.detach().item()

        return (total_loss,
                l1_loss_vdm.detach().item(),
                ssim_loss_b0_value,
                mi_loss_value,
                grad_loss.detach().item())

# VDM application and Jacobian modulation

def apply_vdm_to_volume(b0_volume, vdm_volume, voxel_size_y, device):
    """Warp (B, 1, D, H, W) volumes along H with a VDM in mm: samples at y - VDM
    (trilinear, border padding).
    """
    B, C, D, H, W = b0_volume.shape
    assert vdm_volume.shape == (B, 1, D, H, W), \
        f"VDM must be [B,1,D,H,W], got {vdm_volume.shape}"

    d_lin = torch.linspace(-1, 1, D, device=device)
    h_lin = torch.linspace(-1, 1, H, device=device)
    w_lin = torch.linspace(-1, 1, W, device=device)
    grid_d, grid_h, grid_w = torch.meshgrid(d_lin, h_lin, w_lin, indexing='ij')

    base_grid = torch.stack((grid_w, grid_h, grid_d), dim=-1).unsqueeze(0)
    base_grid = base_grid.expand(B, -1, -1, -1, -1)

    dy = vdm_volume[:, 0, ...]
    dy_norm = dy / (H * voxel_size_y / 2.0)

    warped_grid = base_grid.clone()
    warped_grid[..., 1] = base_grid[..., 1] - dy_norm
    warped_grid = torch.clamp(warped_grid, -1.0, 1.0)

    return F.grid_sample(
        b0_volume,
        warped_grid,
        mode='bilinear',
        padding_mode='border',
        align_corners=True
    )

def compute_jacobian_field(VDM_volume, voxel_size_y):
    """Jacobian of a displacement along H: J = 1 - dVDM/dy (forward difference / voxel size),
    clamped at 0.1.
    """
    dy = (VDM_volume[:,:,:,1:,:] - VDM_volume[:,:,:,:-1,:]) / voxel_size_y
    dy = F.pad(dy, (0,0,0,1,0,0), mode='replicate')
    return torch.clamp(1.-dy, min=0.1)

# Evaluation metrics

def compute_masked_mse_normalized(X, Y, mask, eps=1e-8):
    X    = np.asarray(X,    dtype=np.float32)
    Y    = np.asarray(Y,    dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32) > 0.5
    x_m, y_m = X[mask], Y[mask]
    if x_m.size == 0:
        return float("nan")
    return float(np.mean((x_m - y_m) ** 2))

def compute_masked_mean(pred: np.ndarray, mask: np.ndarray) -> float:
    pred  = np.asarray(pred,  dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32) > 0.5
    vals = pred[mask]
    if vals.size == 0:
        return float("nan")
    return float(np.mean(vals))

def compute_masked_percentage_diff(ref, pred, mask, eps=1e-3):
    ref  = np.asarray(ref,  dtype=np.float32)
    pred = np.asarray(pred, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32) > 0.5

    ref  = ref[mask]
    pred = pred[mask]

    if ref.size == 0:
        return float("nan")

    a = np.abs(ref - pred)
    b = np.abs(ref) + eps
    N = len(ref)

    return (1 / N) * np.sum(a / b) * 100

# NIfTI output

def _apply_geometry(img: nib.Nifti1Image, geom: dict, default_code: int = 1) -> None:
    qform_mat, qform_code = geom["qform"]
    sform_mat, sform_code = geom["sform"]

    img.set_qform(qform_mat if qform_mat is not None else geom["affine"],
                  int(qform_code) if qform_code else default_code)
    img.set_sform(sform_mat if sform_mat is not None else geom["affine"],
                  int(sform_code) if sform_code else default_code)

def _tensor_to_nifti_vol(tensor_1dhw):
    vol = tensor_1dhw.squeeze().cpu().numpy()
    vol = np.transpose(vol,(1,2,0))
    return np.rot90(vol, k=3, axes=(0,1)).copy()

def _array_to_nifti_vol(arr):
    vol = np.squeeze(np.asarray(arr, dtype=np.float32))
    vol = np.transpose(vol, (1, 2, 0))
    return np.rot90(vol, k=3, axes=(0, 1)).copy()

def save_difference_niftis(subject_preds, synb0_cache, affine_cache, out_dir, dataset_name=None):
    """Save signed voxel-wise difference maps as NIfTI files."""
    diff_dir = os.path.join(out_dir, 'difference_maps')
    os.makedirs(diff_dir, exist_ok=True)

    saved = 0
    skipped_synb0 = 0

    def _save_one(subj, tag, vol, geom):
        nonlocal saved
        ni = nib.Nifti1Image(_array_to_nifti_vol(vol), geom['affine'])
        _apply_geometry(ni, geom)
        nib.save(ni, os.path.join(diff_dir, f'sub_{subj}_{tag}.nii.gz'))
        saved += 1

    for subj, preds in subject_preds.items():
        geom = affine_cache.get(subj)
        if geom is None:
            print(f"  [WARNING] No geometry for {subj}; skipping difference maps")
            continue

        ref_vdm  = np.asarray(preds['ref_vdm'],  dtype=np.float32)
        pred_vdm = np.asarray(preds['pred_vdm'], dtype=np.float32)
        ref_b0   = np.asarray(preds['ref_b0'],   dtype=np.float32)
        pred_b0  = np.asarray(preds['pred_b0'],  dtype=np.float32)
        nd = np.asarray(preds['nond_mask'], dtype=np.float32) > 0.5
        md = np.asarray(preds['mask'], dtype=np.float32) > 0.5

        if pred_vdm.shape == ref_vdm.shape:
            _save_one(subj, 'vdm_diff_ours_vs_topup', (pred_vdm - ref_vdm) * md, geom)
        else:
            print(f"  [WARNING] VDM shape mismatch for {subj}; skipping ours-topup VDM diff")

        if pred_b0.shape == ref_b0.shape:
            _save_one(subj, 'b0_diff_ours_vs_topup', (pred_b0 - ref_b0) * nd, geom)
        else:
            print(f"  [WARNING] B0 shape mismatch for {subj}; skipping ours-topup B0 diff")

        syn = synb0_cache.get(subj)
        if syn is None:
            skipped_synb0 += 1
            continue

        syn_vdm = syn.get('vdm')
        if syn_vdm is not None:
            syn_vdm = np.asarray(syn_vdm, dtype=np.float32)
            if syn_vdm.shape == ref_vdm.shape:
                _save_one(subj, 'vdm_diff_synb0_vs_topup', (syn_vdm - ref_vdm) * md, geom)
            else:
                skipped_synb0 += 1
                print(f"  [WARNING] VDM shape mismatch for {subj}; skipping synb0-topup VDM diff")

        syn_b0 = syn.get('b0')
        if syn_b0 is not None:
            syn_b0 = np.asarray(syn_b0, dtype=np.float32)
            if syn_b0.shape == ref_b0.shape:
                _save_one(subj, 'b0_diff_synb0_vs_topup', (syn_b0 - ref_b0) * nd, geom)
            else:
                skipped_synb0 += 1
                print(f"  [WARNING] B0 shape mismatch for {subj}; skipping synb0-topup B0 diff")

    name = f' for {dataset_name}' if dataset_name else ''
    print(f"    Difference NIfTIs saved{name}: {saved} files -> {diff_dir}")
    if skipped_synb0:
        print(f"    Synb0 difference maps skipped for {skipped_synb0} subject(s) with missing/mismatched Synb0")

# Training and validation

def train_model(model, train_loader, val_loader, num_epochs, device,
                base_lr, run_dir):
    """Train with the composite loss and keep the checkpoint with the lowest validation loss."""
    os.makedirs(os.path.join(run_dir,'checkpoints'), exist_ok=True)

    criterion = CompositeLoss(
        vdm_weight=1,
        b0_weight=1,
        mi_weight=0,          # Ablation: MI loss disabled (no T1 input)
        mi_num_bins=32,
        mi_sigma_ratio=0.4, grad_weight=0.3)

    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
    from torch.optim.lr_scheduler import LinearLR, SequentialLR, CosineAnnealingWarmRestarts

    warmup_scheduler = LinearLR(
        optimizer, start_factor=0.2, end_factor=1.0, total_iters=5)
    cosine_scheduler = CosineAnnealingWarmRestarts(
        optimizer, T_0=30, T_mult=2, eta_min=1e-6)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[5])
    scaler    = torch.amp.GradScaler('cuda')
    writer    = SummaryWriter(log_dir=os.path.join(run_dir,'tb'))

    voxel_size_y  = 1.8125
    best_val_loss  = float('inf')
    patience_ctr   = 0
    patience       = 50
    train_losses   = []
    val_losses     = []
    val_ssim_losses = []
    epochs_trained = 0
    start_time     = time.time()
    n_train_batches = len(train_loader)

    for epoch in range(num_epochs):
        model.train()
        print(f"Epoch {epoch+1}/{num_epochs} - Training Mode")
        train_loss_ep = 0.
        for batch_idx, (b0,t1,ref_b0,ref_vdm,mask,nond_mask,_,b0_norm,t1_norm,_) in enumerate(train_loader):
            b0=b0.to(device); t1=t1.to(device); ref_b0=ref_b0.to(device)
            ref_vdm=ref_vdm.to(device); mask=mask.to(device); nond_mask=nond_mask.to(device)
            b0_norm=b0_norm.to(device); t1_norm=t1_norm.to(device)

            with torch.amp.autocast('cuda'):
                pred_vdm = model(b0_norm)  # Ablation: b0-only network input
            pred_vdm = pred_vdm.float()*mask

            for t, ref, mode in [(pred_vdm, ref_vdm,'trilinear'),
                                  (mask,    ref_vdm, 'nearest'),
                                  (b0,      pred_vdm,'trilinear')]:
                if t.shape[-3:] != ref.shape[-3:]:
                    if t is b0:
                        b0 = F.interpolate(b0, size=pred_vdm.shape[-3:],
                                           mode='trilinear', align_corners=False)
                    elif t is pred_vdm:
                        pred_vdm = F.interpolate(pred_vdm, size=ref_vdm.shape[-3:],
                                                 mode='trilinear', align_corners=False)
                    elif t is mask:
                        mask = F.interpolate(mask, size=ref_vdm.shape[-3:], mode='nearest')

            corr_b0    = apply_vdm_to_volume(b0, pred_vdm, voxel_size_y, device)
            jac        = compute_jacobian_field(pred_vdm, voxel_size_y)
            final_corr = jac*corr_b0*(nond_mask>0.5).float()
            if final_corr.shape[-3:] != pred_vdm.shape[-3:]:
                final_corr = F.interpolate(final_corr, size=pred_vdm.shape[-3:],
                                           mode='trilinear', align_corners=False)

            loss, _, _, _, _ = criterion(pred_vdm, ref_vdm, mask, nond_mask,
                                         final_corr, ref_b0, t1)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
            train_loss_ep += loss.item()

            # In zero-based epochs 0-4, SequentialLR is stepped once per batch.
            # LinearLR handles the first five calls, then cosine annealing advances
            # per batch. From epoch 5, cosine is stepped directly from coordinate
            # zero using fractional-epoch coordinates.
            if epoch < 5:
                scheduler.step()
            else:
                cosine_scheduler.step(epoch - 5 + batch_idx / n_train_batches)

        train_loss_ep /= n_train_batches
        train_losses.append(train_loss_ep)
        writer.add_scalar('Loss/train', train_loss_ep, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

        print(f"Epoch {epoch+1}/{num_epochs} - Validation Mode")
        model.eval()
        val_loss = 0.; val_ssim = 0.
        total_unw_l1 = 0.; total_unw_ssim = 0.; total_unw_mi = 0.; total_unw_grad = 0.
        torch.cuda.empty_cache()
        with torch.no_grad():
            for (b0,t1,ref_b0,ref_vdm,mask,nond_mask,_,b0_norm,t1_norm,_) in val_loader:
                b0=b0.to(device); t1=t1.to(device); ref_b0=ref_b0.to(device)
                ref_vdm=ref_vdm.to(device); mask=mask.to(device); nond_mask=nond_mask.to(device)
                b0_norm=b0_norm.to(device); t1_norm=t1_norm.to(device)

                with torch.amp.autocast('cuda'):
                    pred_vdm = model(b0_norm)  # Ablation: b0-only network input
                pred_vdm = pred_vdm.float()*mask

                if pred_vdm.shape[-3:] != ref_vdm.shape[-3:]:
                    pred_vdm = F.interpolate(pred_vdm, size=ref_vdm.shape[-3:],
                                             mode='trilinear', align_corners=False)
                if mask.shape[-3:] != ref_vdm.shape[-3:]:
                    mask = F.interpolate(mask, size=ref_vdm.shape[-3:], mode='nearest')
                if b0.shape[-3:] != pred_vdm.shape[-3:]:
                    b0 = F.interpolate(b0, size=pred_vdm.shape[-3:],
                                       mode='trilinear', align_corners=False)

                corr_b0    = apply_vdm_to_volume(b0, pred_vdm, voxel_size_y, device)
                jac        = compute_jacobian_field(pred_vdm, voxel_size_y)
                final_corr = jac*corr_b0*(nond_mask>0.5).float()
                if final_corr.shape[-3:] != pred_vdm.shape[-3:]:
                    final_corr = F.interpolate(final_corr, size=pred_vdm.shape[-3:],
                                               mode='trilinear', align_corners=False)

                loss, l1_v, ssim_v, mi_v, grad_v = criterion(
                    pred_vdm, ref_vdm, mask, nond_mask, final_corr, ref_b0, t1)
                val_loss  += loss.item()
                val_ssim  += ssim_v
                total_unw_l1   += l1_v
                total_unw_ssim += ssim_v
                total_unw_mi   += mi_v
                total_unw_grad += grad_v

        n_val_batches = len(val_loader)
        val_loss  /= n_val_batches
        val_ssim  /= n_val_batches
        avg_l1   = total_unw_l1   / n_val_batches
        avg_ssim = total_unw_ssim / n_val_batches
        avg_mi   = total_unw_mi   / n_val_batches
        avg_grad = total_unw_grad / n_val_batches

        val_losses.append(val_loss); val_ssim_losses.append(val_ssim)
        writer.add_scalar('Loss/val', val_loss, epoch)
        epochs_trained = epoch + 1

        print(f"Epoch {epoch+1}/{num_epochs},  train={train_loss_ep:.4f},  val={val_loss:.4f},  val_ssim={val_ssim:.4f}")
        print(f"  Validation loss components (Epoch {epoch+1}):")
        print(f"    L1 VDM  - Unweighted: {avg_l1:.4f},  Weighted: {criterion.vdm_weight * avg_l1:.4f}")
        print(f"    SSIM B0 - Unweighted: {avg_ssim:.4f},  Weighted: {criterion.b0_weight * avg_ssim:.4f}")
        print(f"    MI T1   - Unweighted: {avg_mi:.4f},  Weighted: {criterion.mi_weight * avg_mi:.4f}")
        print(f"    Grad    - Unweighted: {avg_grad:.4f},  Weighted: {criterion.grad_weight * avg_grad:.4f}")

        with open(os.path.join(run_dir,'validation_losses_summary.txt'), 'a') as _vf:
                    _vf.write(f"Epoch {epoch+1}:\n")
                    _vf.write(f"  Train Loss:      {train_loss_ep:.6f}\n")
                    _vf.write(f"  Val Loss:        {val_loss:.6f}\n")
                    _vf.write(f"  L1 VDM  - Unweighted: {avg_l1:.4f}, Weighted: {criterion.vdm_weight * avg_l1:.4f}\n")
                    _vf.write(f"  SSIM B0 - Unweighted: {avg_ssim:.4f}, Weighted: {criterion.b0_weight * avg_ssim:.4f}\n")
                    _vf.write(f"  MI T1   - Unweighted: {avg_mi:.4f}, Weighted: {criterion.mi_weight * avg_mi:.4f}\n")
                    _vf.write(f"  Grad    - Unweighted: {avg_grad:.4f}, Weighted: {criterion.grad_weight * avg_grad:.4f}\n\n")

        ckpt = os.path.join(run_dir, 'checkpoints', 'best_model.pth')
        if val_loss < best_val_loss:
            best_val_loss = val_loss; patience_ctr = 0
            torch.save(model.state_dict(), ckpt)
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"  Early stop at epoch {epoch+1}")
                break

    elapsed = (time.time()-start_time)/60.
    print(f"  Training finished in {elapsed:.1f} min")

    pd.DataFrame({'train':train_losses,'val':val_losses,
                  'val_ssim':val_ssim_losses}).to_csv(
        os.path.join(run_dir,'loss_log.csv'), index=False)

    fig,ax=plt.subplots(); ax.plot(train_losses,label='train'); ax.plot(val_losses,label='val')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.legend(); ax.grid(True)
    fig.savefig(os.path.join(run_dir,'loss_curves.png')); plt.close(fig)

    summarize_epoch_losses(train_losses, val_losses, val_ssim_losses,
                           elapsed, epochs_trained, num_epochs, run_dir)

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

    writer.close()
    return model, epochs_trained

# Prediction export and test-set evaluation

def save_predictions_nifti(model, loader, device, vdm_dir, b0_dir, folders, pat):
    os.makedirs(vdm_dir, exist_ok=True); os.makedirs(b0_dir, exist_ok=True)
    voxel_size_y = 1.8125
    model.eval()
    with torch.no_grad():
        for (b0,t1,_,_,mask,nond_mask,subject_ids,b0_norm,t1_norm,_) in loader:
            b0=b0.to(device); mask=mask.to(device); nond_mask=nond_mask.to(device)
            b0_norm=b0_norm.to(device); t1_norm=t1_norm.to(device)
            pred_vdm = model(b0_norm) * mask  # Ablation: b0-only network input
            corr_b0  = apply_vdm_to_volume(b0, pred_vdm, voxel_size_y, device)
            jac      = compute_jacobian_field(pred_vdm, voxel_size_y)
            corr_b0  = jac*corr_b0*(nond_mask>0.5).float()
            for i in range(b0.shape[0]):
                subj = subject_ids[i]
                if isinstance(subj,bytes): subj=subj.decode()
                vdm_path = os.path.join(folders['vdm'], pat['vdm_tmpl'].format(sid=subj))
                vdm_img  = nib.load(vdm_path)
                geom = {'affine':vdm_img.affine,
                        'qform':vdm_img.get_qform(coded=True),
                        'sform':vdm_img.get_sform(coded=True)}
                v=nib.Nifti1Image(_tensor_to_nifti_vol(pred_vdm[i:i+1]), geom['affine'])
                _apply_geometry(v,geom)
                nib.save(v, os.path.join(vdm_dir, f"sub_{subj}_predicted_vdm.nii.gz"))
                b=nib.Nifti1Image(_tensor_to_nifti_vol(corr_b0[i:i+1]),  geom['affine'])
                _apply_geometry(b,geom)
                nib.save(b, os.path.join(b0_dir,  f"sub_{subj}_b0_corrected.nii.gz"))

def run_test(model, test_loader, device, run_dir, test_dataset_name, folders):
    """Evaluation routine equivalent to run_inference_test (not used by the main workflow)."""
    voxel_size_y  = 1.8125
    mi_loss_fn    = GlobalMutualInformationLoss(
        kernel_type="gaussian", num_bins=MI_BINS,
        sigma_ratio=MI_SIGMA, reduction=MI_RED)
    pat        = dataset_filename_patterns(test_dataset_name)
    synb0_root = folders['synb0']

    run_dir = os.path.join(run_dir, f'test_on_{test_dataset_name}')
    os.makedirs(run_dir, exist_ok=True)

    pred_dir = os.path.join(run_dir, 'test_predictions')
    os.makedirs(pred_dir, exist_ok=True)

    subject_preds = {}
    affine_cache  = {}

    model.eval()
    with torch.no_grad():
        for (b0,t1,ref_b0,ref_vdm,mask,nond_mask,subject_ids,b0_norm,t1_norm,_) in test_loader:
            b0=b0.to(device); t1=t1.to(device); ref_b0=ref_b0.to(device)
            ref_vdm=ref_vdm.to(device); mask=mask.to(device); nond_mask=nond_mask.to(device)
            b0_norm=b0_norm.to(device); t1_norm=t1_norm.to(device)

            pred_vdm = model(b0_norm) * mask  # Ablation: b0-only network input
            if pred_vdm.shape[-3:] != ref_vdm.shape[-3:]:
                pred_vdm = F.interpolate(pred_vdm, size=ref_vdm.shape[-3:],
                                         mode='trilinear', align_corners=False)
            if mask.shape[-3:] != ref_vdm.shape[-3:]:
                mask = F.interpolate(mask, size=ref_vdm.shape[-3:], mode='nearest')
            if b0.shape[-3:] != pred_vdm.shape[-3:]:
                b0 = F.interpolate(b0, size=pred_vdm.shape[-3:],
                                   mode='trilinear', align_corners=False)
            if nond_mask.shape[-3:] != pred_vdm.shape[-3:]:
                nond_mask = F.interpolate(nond_mask, size=pred_vdm.shape[-3:], mode='nearest')

            corr_b0    = apply_vdm_to_volume(b0, pred_vdm, voxel_size_y, device)
            jac        = compute_jacobian_field(pred_vdm, voxel_size_y)
            final_corr = jac*corr_b0*(nond_mask>0.5).float()

            for i in range(b0.shape[0]):
                subj = subject_ids[i]
                if isinstance(subj,bytes): subj=subj.decode()
                if subj not in affine_cache:
                    vp = os.path.join(folders['vdm'],
                                      pat['vdm_tmpl'].format(sid=subj))
                    vi = nib.load(vp)
                    affine_cache[subj] = {'affine':vi.affine,
                                          'qform':vi.get_qform(coded=True),
                                          'sform':vi.get_sform(coded=True)}
                subject_preds[subj] = {
                    'pred_vdm': pred_vdm[i].cpu().squeeze().numpy(),
                    'pred_b0':  final_corr[i].cpu().squeeze().numpy(),
                    'ref_vdm':  ref_vdm[i].cpu().squeeze().numpy(),
                    'ref_b0':   ref_b0[i].cpu().squeeze().numpy(),
                    'orig_b0':  b0[i].cpu().squeeze().numpy(),
                    'mask':     mask[i].cpu().squeeze().numpy(),
                    'nond_mask':nond_mask[i].cpu().squeeze().numpy(),
                    't1':       t1[i].cpu().squeeze().numpy(),
                }

    # Synb0-DisCo field maps converted to VDMs (mm)
    read_out_time = 0.040356
    synb0_cache   = {}

    for subj, preds in subject_preds.items():
        synb0_file = os.path.join(synb0_root, f'sub-{subj}',
                                  'synb0_topup_FM_Hz.nii.gz')
        if not os.path.exists(synb0_file):
            print(f"  [WARNING] No synb0 field map for {subj}: {synb0_file}")
            synb0_cache[subj] = None
            continue

        synb0_fm = nib.load(synb0_file).get_fdata().astype(np.float32)
        synb0_fm = np.rot90(synb0_fm, k=-3, axes=(0,1)).copy()
        synb0_fm = np.ascontiguousarray(np.transpose(synb0_fm, (2,0,1)))

        d_mask = preds['mask']
        if synb0_fm.shape == d_mask.shape:
            synb0_fm = synb0_fm * d_mask
        else:
            print(f"  [WARNING] synb0 shape {synb0_fm.shape} != mask shape "
                  f"{d_mask.shape} for {subj}, skipping synb0")
            synb0_cache[subj] = None
            continue

        synb0_vdm_mm = synb0_fm * read_out_time * voxel_size_y
        orig_b0      = preds['orig_b0']

        svdm_t = torch.from_numpy(synb0_vdm_mm[None, None]).float().to(device)
        b0c_t  = torch.from_numpy(orig_b0[None, None]).float().to(device)
        sb0    = apply_vdm_to_volume(b0c_t, svdm_t, voxel_size_y, device)
        sjac   = compute_jacobian_field(svdm_t, voxel_size_y)
        final_synb0 = (sjac * sb0).cpu().squeeze().numpy()
        final_synb0 = final_synb0 * preds['nond_mask']

        synb0_cache[subj] = {
            'b0':  final_synb0,
            'vdm': synb0_vdm_mm,
        }

    for subj, preds in subject_preds.items():
        geom = affine_cache[subj]
        for tag, vol in [('predicted_vdm', preds['pred_vdm']),
                         ('b0_corrected',  preds['pred_b0'])]:
            nv = np.rot90(np.transpose(vol,(1,2,0)), k=3, axes=(0,1))
            ni = nib.Nifti1Image(nv, geom['affine']); _apply_geometry(ni, geom)
            nib.save(ni, os.path.join(pred_dir, f"sub_{subj}_{tag}.nii.gz"))

    synb0_out = os.path.join(run_dir, 'synb0_predictions')
    os.makedirs(synb0_out, exist_ok=True)
    for subj in subject_preds:
        syn = synb0_cache.get(subj)
        if syn is None:
            continue
        geom = affine_cache[subj]
        for tag, vol in [('synb0_b0',  syn['b0']),
                         ('synb0_vdm', syn['vdm'])]:
            nv = np.rot90(np.transpose(vol,(1,2,0)), k=3, axes=(0,1))
            ni = nib.Nifti1Image(nv, geom['affine']); _apply_geometry(ni, geom)
            nib.save(ni, os.path.join(synb0_out, f"sub_{subj}_{tag}.nii.gz"))

    save_difference_niftis(subject_preds, synb0_cache, affine_cache, run_dir, test_dataset_name)

    rows = []
    for subj, preds in subject_preds.items():
        syn = synb0_cache.get(subj)
        synb0_b0  = syn['b0']  if syn else np.zeros_like(preds['pred_b0'])
        synb0_vdm = syn['vdm'] if syn else np.zeros_like(preds['pred_vdm'])

        nd_mask = preds['nond_mask']
        d_mask  = preds['mask']

        # b0 intensities: 99th-percentile scaling for evaluation (as in the Synb0-DisCo evaluation)
        ref_b0_n   = normalize_for_eval(preds['ref_b0'],   nd_mask)
        pred_b0_n  = normalize_for_eval(preds['pred_b0'],  nd_mask)
        synb0_b0_n = normalize_for_eval(synb0_b0,          nd_mask)
        orig_b0_n  = normalize_for_eval(preds['orig_b0'],  nd_mask)

        mse_vdm       = compute_masked_mse_vdm(preds['ref_vdm'], preds['pred_vdm'], d_mask)
        mse_synb0_vdm = compute_masked_mse_vdm(preds['ref_vdm'], synb0_vdm,         d_mask)
        mse_b0        = compute_masked_mse_normalized(ref_b0_n,  pred_b0_n,  nd_mask)
        mse_dist      = compute_masked_mse_normalized(ref_b0_n,  orig_b0_n,  nd_mask)
        mse_synb0_b0  = compute_masked_mse_normalized(ref_b0_n,  synb0_b0_n, nd_mask)

        # MAE (same normalization as MSE)
        mae_vdm       = compute_masked_mae_vdm(preds['ref_vdm'], preds['pred_vdm'], d_mask)
        mae_synb0_vdm = compute_masked_mae_vdm(preds['ref_vdm'], synb0_vdm,         d_mask)
        mae_b0        = compute_masked_mae_normalized(ref_b0_n,  pred_b0_n,  nd_mask)
        mae_synb0_b0  = compute_masked_mae_normalized(ref_b0_n,  synb0_b0_n, nd_mask)

        # SSIM (VDM in mm; b0 jointly min-max scaled to [0, 1])
        ssim_vdm       = compute_ssim_vdm(preds['ref_vdm'], preds['pred_vdm'], d_mask)
        ssim_synb0_vdm = compute_ssim_vdm(preds['ref_vdm'], synb0_vdm,         d_mask)
        ssim_b0        = compute_ssim_b0(preds['ref_b0'],   preds['pred_b0'],  nd_mask)
        ssim_synb0_b0  = compute_ssim_b0(preds['ref_b0'],   synb0_b0,          nd_mask)

        mi_b0_ours  = mi_value_on_masked_voxels(preds['ref_b0'], preds['pred_b0'],
                                                mi_loss_fn, mask=preds['nond_mask'])
        mi_b0_synb0 = mi_value_on_masked_voxels(preds['ref_b0'], synb0_b0,
                                                mi_loss_fn, mask=preds['nond_mask'])
        mi_b0_dist  = mi_value_on_masked_voxels(preds['ref_b0'], preds['orig_b0'],
                                                mi_loss_fn, mask=preds['nond_mask'])
        mi_t1_topup = mi_value_on_masked_voxels(preds['t1'], preds['ref_b0'],
                                                mi_loss_fn, mask=preds['nond_mask'])
        mi_t1_ours  = mi_value_on_masked_voxels(preds['t1'], preds['pred_b0'],
                                                mi_loss_fn, mask=preds['nond_mask'])
        mi_t1_synb0 = mi_value_on_masked_voxels(preds['t1'], synb0_b0,
                                                mi_loss_fn, mask=preds['nond_mask'])
        mi_t1_orig  = mi_value_on_masked_voxels(preds['t1'], preds['orig_b0'],
                                                mi_loss_fn, mask=preds['nond_mask'])

        pct_vdm      = compute_masked_percentage_diff(preds['ref_vdm'], preds['pred_vdm'], d_mask)
        pct_b0       = compute_masked_percentage_diff(ref_b0_n, pred_b0_n,  nd_mask)
        pct_synb0_b0 = compute_masked_percentage_diff(ref_b0_n, synb0_b0_n, nd_mask)
        pct_dist     = compute_masked_percentage_diff(ref_b0_n, orig_b0_n,  nd_mask)

        rows.append({
            'subject':          subj,
            'mse_vdm_ours':     mse_vdm,      'mse_vdm_synb0':    mse_synb0_vdm,
            'mse_b0_ours':      mse_b0,        'mse_b0_synb0':     mse_synb0_b0,
            'mse_b0_distorted': mse_dist,
            'mae_vdm_ours':     mae_vdm,       'mae_vdm_synb0':    mae_synb0_vdm,
            'mae_b0_ours':      mae_b0,         'mae_b0_synb0':     mae_synb0_b0,
            'ssim_vdm_ours':    ssim_vdm,      'ssim_vdm_synb0':   ssim_synb0_vdm,
            'ssim_b0_ours':     ssim_b0,        'ssim_b0_synb0':    ssim_synb0_b0,
            'mi_b0_ours':       mi_b0_ours,    'mi_b0_synb0':      mi_b0_synb0,
            'mi_b0_distorted':  mi_b0_dist,
            'mi_t1_topup':      mi_t1_topup,   'mi_t1_ours':       mi_t1_ours,
            'mi_t1_synb0':      mi_t1_synb0,   'mi_t1_orig':       mi_t1_orig,
            'pct_vdm_ours':     pct_vdm,
            'pct_b0_ours':      pct_b0,         'pct_b0_synb0':     pct_synb0_b0,
            'pct_b0_distorted': pct_dist,
        })

    df_csv = pd.DataFrame([{k: r[k] for k in CSV_COLS} for r in rows])
    df_csv.loc['mean'] = df_csv.select_dtypes(np.number).mean()
    df_csv.loc['std']  = df_csv.select_dtypes(np.number).std()
    float_cols = df_csv.select_dtypes(np.number).columns
    df_csv[float_cols] = df_csv[float_cols].round(DP)
    out_csv = os.path.join(run_dir, f'test_metrics_{test_dataset_name}.csv')
    df_csv.to_csv(out_csv, float_format=f'%.{DP}f')
    print(f"  Test metrics saved → {out_csv}")
    print(df_csv.tail(2).to_string())

    subject_ids_list      = [r['subject']          for r in rows]
    subject_mse_vdm       = [r['mse_vdm_ours']     for r in rows]
    subject_mse_b0        = [r['mse_b0_ours']       for r in rows]
    subject_mse_synb0     = [r['mse_b0_synb0']      for r in rows]
    subject_mse_dist      = [r['mse_b0_distorted']  for r in rows]
    subject_mse_synb0_vdm = [r['mse_vdm_synb0']    for r in rows]
    subject_mae_vdm       = [r['mae_vdm_ours']      for r in rows]
    subject_mae_synb0_vdm = [r['mae_vdm_synb0']     for r in rows]
    subject_mae_b0        = [r['mae_b0_ours']        for r in rows]
    subject_mae_synb0_b0  = [r['mae_b0_synb0']      for r in rows]
    subject_ssim_vdm      = [r['ssim_vdm_ours']     for r in rows]
    subject_ssim_synb0_vdm= [r['ssim_vdm_synb0']   for r in rows]
    subject_ssim_b0       = [r['ssim_b0_ours']       for r in rows]
    subject_ssim_synb0_b0 = [r['ssim_b0_synb0']     for r in rows]
    subject_mi_b0         = [r['mi_b0_ours']         for r in rows]
    subject_mi_synb0      = [r['mi_b0_synb0']        for r in rows]
    subject_mi_dist       = [r['mi_b0_distorted']    for r in rows]
    subject_mi_t1_topup   = [r['mi_t1_topup']        for r in rows]
    subject_mi_t1_ours    = [r['mi_t1_ours']         for r in rows]
    subject_mi_t1_synb0   = [r['mi_t1_synb0']        for r in rows]
    subject_pctdiff_vdm   = [r['pct_vdm_ours']      for r in rows]
    subject_pctdiff_b0    = [r['pct_b0_ours']        for r in rows]
    subject_pctdiff_synb0 = [r['pct_b0_synb0']      for r in rows]
    subject_pctdiff_dist  = [r['pct_b0_distorted']  for r in rows]

    subject_mean_ref_vdm  = [compute_masked_mean(subject_preds[s]['ref_vdm'],  subject_preds[s]['mask'])      for s in subject_ids_list]
    subject_mean_pred_vdm = [compute_masked_mean(subject_preds[s]['pred_vdm'], subject_preds[s]['mask'])      for s in subject_ids_list]
    subject_mean_ref_b0   = [compute_masked_mean(subject_preds[s]['ref_b0'],   subject_preds[s]['nond_mask']) for s in subject_ids_list]
    subject_mean_pred_b0  = [compute_masked_mean(subject_preds[s]['pred_b0'],  subject_preds[s]['nond_mask']) for s in subject_ids_list]

    subject_pctdiff_synb0_vdm = [
        compute_masked_percentage_diff(
            subject_preds[s]['ref_vdm'],
            synb0_cache[s]['vdm'] if synb0_cache.get(s) else np.zeros_like(subject_preds[s]['ref_vdm']),
            subject_preds[s]['mask'])
        for s in subject_ids_list]

    save_metrics_summary(
        subject_ids_list,
        subject_mse_vdm, subject_mse_b0,
        [], subject_mi_b0,
        subject_mse_synb0, subject_mi_synb0,
        subject_mse_dist,  subject_mi_dist,
        float(np.mean(subject_mse_vdm)),   float(np.mean(subject_mse_b0)),
        float(np.nanmean(subject_mi_b0)),
        float(np.mean(subject_mse_synb0)), float(np.nanmean(subject_mi_synb0)),
        float(np.mean(subject_mse_dist)),  float(np.nanmean(subject_mi_dist)),
        subject_mean_ref_vdm,  subject_mean_pred_vdm,
        subject_mean_ref_b0,   subject_mean_pred_b0,
        subject_pctdiff_vdm, subject_pctdiff_synb0_vdm, subject_pctdiff_b0,
        subject_pctdiff_synb0, subject_pctdiff_dist,
        output_file=os.path.join(run_dir, f'test_subject_metrics_summary_{test_dataset_name}.txt'))

    save_rmse_comparison(subject_mse_vdm, subject_mse_synb0_vdm,
                         subject_mse_b0,  subject_mse_synb0, run_dir)

    plot_and_save_mse_comparison(subject_mse_synb0_vdm, subject_mse_vdm,
                                 subject_mse_synb0,     subject_mse_b0, run_dir)

    plot_and_save_mae_comparison(subject_mae_synb0_vdm, subject_mae_vdm,
                                 subject_mae_synb0_b0,  subject_mae_b0, run_dir)

    plot_and_save_ssim_comparison(subject_ssim_synb0_vdm, subject_ssim_vdm,
                                  subject_ssim_synb0_b0,  subject_ssim_b0, run_dir)

    plot_and_save_mi_comparison(subject_mi_t1_topup, subject_mi_t1_synb0,
                                subject_mi_t1_ours, run_dir)

    plot_and_save_vdm_histogram(subject_preds, synb0_cache, run_dir, test_dataset_name)

    save_stat_report(rows, test_dataset_name, run_dir)

    return df_csv, rows

# Reporting

def summarize_epoch_losses(train_losses, val_losses, val_ssim_losses,
                           total_training_time, epochs_trained, num_epochs, run_dir):
    epoch_data = pd.DataFrame({
        'Epoch':              list(range(1, len(train_losses)+1)),
        'Train Loss':         train_losses,
        'Validation Loss':    val_losses,
        'Validation SSIM Loss': val_ssim_losses})
    txt = os.path.join(run_dir, 'epoch_loss_summary.txt')
    with open(txt, 'w') as f:
        f.write("Epoch-wise Training and Validation Loss Summary:\n")
        f.write(epoch_data.to_string(index=False))
        f.write("\n\n")
        f.write(f"Epochs trained:             {epochs_trained} / {num_epochs}"
                f"{'  (early stop)' if epochs_trained < num_epochs else ''}\n")
        f.write(f"Final Training Loss:        {train_losses[-1]:.6f}\n")
        f.write(f"Final Validation Loss:      {val_losses[-1]:.6f}\n")
        f.write(f"Final Validation SSIM Loss: {val_ssim_losses[-1]:.6f}\n\n")
        f.write(f"Total Training Time: {total_training_time:.2f} minutes\n")
    print(f"  Training summary saved to {txt}")

def save_metrics_summary(
    subject_ids_list,
    subject_mse_vdm, subject_mse_b0,
    subject_mi_vdm,  subject_mi_b0,
    subject_mse_synb0,    subject_mi_synb0,
    subject_mse_distorted, subject_mi_distorted,
    global_mse_vdm, global_mse_b0,
    global_mi_b0,
    global_mse_synb0,    global_mi_synb0,
    global_mse_distorted, global_mi_distorted,
    subject_mean_ref_vdm,  subject_mean_pred_vdm,
    subject_mean_ref_b0,   subject_mean_pred_b0,
    subject_pctdiff_vdm,  subject_pctdiff_synb0_vdm, subject_pctdiff_b0,
    subject_pctdiff_synb0, subject_pctdiff_distorted,
    output_file):
    """Write per-subject and cohort-level MSE, mean-value, percentage-difference, and MI summaries."""
    with open(output_file, 'w') as f:
        f.write(" Per-subject MSE, Mean value & Percentage Difference \n\n")
        for i, sid in enumerate(subject_ids_list):
            f.write(f"Subject {sid}:\n")
            f.write(
                f"  [MSE, between [0,1]]\n"
                f"    VDM MSE Ours vs TOPUP      : {subject_mse_vdm[i]:.6f}\n"
                f"    B0 MSE Ours vs TOPUP       : {subject_mse_b0[i]:.6f}\n"
                f"    B0 MSE Synb0 vs TOPUP      : {subject_mse_synb0[i]:.6f}\n"
                f"    B0 MSE distorted vs TOPUP  : {subject_mse_distorted[i]:.6f}\n"
            )
            f.write(
                f"  [Mean value inside mask]\n"
                f"    TOPUP VDM     : {subject_mean_ref_vdm[i]:.4f}\n"
                f"    OUR VDM       : {subject_mean_pred_vdm[i]:.4f}\n"
                f"    TOPUP B0      : {subject_mean_ref_b0[i]:.4f}\n"
                f"    OUR B0        : {subject_mean_pred_b0[i]:.4f}\n"
            )
            f.write(
                f"  [Percentage Difference vs TOPUP]\n"
                f"    VDM Percentage Difference ours vs TOPUP     : {subject_pctdiff_vdm[i]:.2f} %\n"
                f"    VDM Percentage Difference synb0 vs TOPUP    : {subject_pctdiff_synb0_vdm[i]:.2f} %\n"
                f"    B0 Percentage Difference ours vs TOPUP      : {subject_pctdiff_b0[i]:.2f} %\n"
                f"    B0 Percentage Difference synb0 vs TOPUP     : {subject_pctdiff_synb0[i]:.2f} %\n"
                f"    B0 Percentage Difference distorted vs TOPUP : {subject_pctdiff_distorted[i]:.2f} %\n"
            )
        f.write(" Global Average Metrics (all test subjects)\n\n")
        f.write("[MSE, between [0,1]]\n")
        f.write(f"  VDM MSE Ours vs TOPUP      : {global_mse_vdm:.6f}\n")
        f.write(f"  B0 MSE Ours vs TOPUP       : {global_mse_b0:.6f}\n")
        f.write(f"  B0 MSE Synb0 vs TOPUP      : {global_mse_synb0:.6f}\n")
        f.write(f"  B0 MSE distorted vs TOPUP  : {global_mse_distorted:.6f}\n\n")
        f.write("[Mean value inside mask]\n")
        f.write(f"  TOPUP  VDM : {np.nanmean(subject_mean_ref_vdm):.4f} ± {np.nanstd(subject_mean_ref_vdm):.4f}\n")
        f.write(f"  OUR VDM    : {np.nanmean(subject_mean_pred_vdm):.4f} ± {np.nanstd(subject_mean_pred_vdm):.4f}\n")
        f.write(f"  TOPUP  B0  : {np.nanmean(subject_mean_ref_b0):.4f} ± {np.nanstd(subject_mean_ref_b0):.4f}\n")
        f.write(f"  OUR B0     : {np.nanmean(subject_mean_pred_b0):.4f} ± {np.nanstd(subject_mean_pred_b0):.4f}\n\n")
        f.write("[Percentage Difference vs TOPUP]\n")
        f.write(f"  VDM Percentage Difference ours vs TOPUP      : {np.nanmean(subject_pctdiff_vdm):.2f} % ± {np.nanstd(subject_pctdiff_vdm):.2f}\n")
        f.write(f"  VDM Percentage Difference synb0 vs TOPUP     : {np.nanmean(subject_pctdiff_synb0_vdm):.2f} % ± {np.nanstd(subject_pctdiff_synb0_vdm):.2f}\n")
        f.write(f"  B0 Percentage Difference ours vs TOPUP       : {np.nanmean(subject_pctdiff_b0):.2f} % ± {np.nanstd(subject_pctdiff_b0):.2f}\n")
        f.write(f"  B0 Percentage Difference synb0 vs TOPUP      : {np.nanmean(subject_pctdiff_synb0):.2f} % ± {np.nanstd(subject_pctdiff_synb0):.2f}\n")
        f.write(f"  B0 Percentage Difference distorted vs TOPUP  : {np.nanmean(subject_pctdiff_distorted):.2f} % ± {np.nanstd(subject_pctdiff_distorted):.2f}\n\n")
        f.write("[MI vs TOPUP]\n")
        f.write(f"  B0 ours vs TOPUP       : MI={global_mi_b0:.4f}\n")
        f.write(f"  B0 synb0 vs TOPUP      : MI={global_mi_synb0:.4f}\n")
        f.write(f"  B0 distorted vs TOPUP  : MI={global_mi_distorted:.4f}\n")

def plot_and_save_mi_comparison(subject_mi_t1_topup, subject_mi_t1_synb0,
                                 subject_mi_t1_ours, run_dir):
    """Compare T1-to-b0 mutual information of TOPUP, Synb0-DisCo, and 3D-VDMNet."""
    from scipy.stats import ttest_rel, mannwhitneyu

    methods = ['Topup', 'Synb0', 'Ours']
    data    = [subject_mi_t1_topup, subject_mi_t1_synb0, subject_mi_t1_ours]
    pairs   = [(0,1),(0,2),(1,2)]
    labels  = ['Topup vs Synb0','Topup vs Ours','Synb0 vs Ours']

    def _stars(p):
        if p < 1e-3: return '***'
        if p < 1e-2: return '**'
        if p < 5e-2: return '*'
        return 'ns'

    t_stats,t_ps,u_stats,u_ps = [],[],[],[]
    for i,j in pairs:
        t_s,t_p = ttest_rel(data[i],data[j],nan_policy='omit')
        u_s,u_p = mannwhitneyu(data[i],data[j],alternative='two-sided')
        t_stats.append(t_s); t_ps.append(t_p)
        u_stats.append(u_s); u_ps.append(u_p)

    out_txt = os.path.join(run_dir, 'MI_Comparison.txt')
    with open(out_txt, 'w') as f:
        f.write("T-test & Wilcoxon U on T1-B0 MI\n")
        f.write("Comparison        T-stat    T-pval      U-stat    U-pval    sig\n")
        for lbl,t_s,t_p,u_s,u_p in zip(labels,t_stats,t_ps,u_stats,u_ps):
            f.write(f"{lbl:16s}  {t_s:8.3f}  {t_p:8.3e}  {u_s:8.3f}  {u_p:8.3e}   {_stars(t_p)}\n")
        f.write(f"\nT1-Topup MI : mean={np.mean(subject_mi_t1_topup):.4f}, std={np.std(subject_mi_t1_topup):.4f}\n")
        f.write(f"T1-Synb0 MI : mean={np.mean(subject_mi_t1_synb0):.4f}, std={np.std(subject_mi_t1_synb0):.4f}\n")
        f.write(f"T1-Ours   MI: mean={np.mean(subject_mi_t1_ours):.4f}, std={np.std(subject_mi_t1_ours):.4f}\n")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12,5), sharey=True)
    for ax, pvals, title in [
        (ax1, t_ps, 'T1-B0 MI (T-test)'),
        (ax2, u_ps, 'T1-B0 MI (Wilcoxon)')]:
        ax.boxplot(data, labels=methods, patch_artist=True)
        ax.set_xlabel('Method'); ax.set_ylabel('Mutual Information')
        ax.set_title(title); ax.grid(axis='y', linestyle='--', alpha=0.5)
        y_max = max(np.nanmax(d) for d in data)
        y_min = min(np.nanmin(d) for d in data)
        h = 0.02*(y_max-y_min+1e-8)
        for idx,((i,j),p) in enumerate(zip(pairs,pvals)):
            x1,x2 = i+1,j+1
            y = y_max+(idx+1)*(h*2)
            ax.plot([x1,x1,x2,x2],[y,y+h,y+h,y],c='k')
            ax.text((x1+x2)/2, y+h*1.1, _stars(p), ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, 'MI_Comparison.png'), dpi=300); plt.close()

def plot_and_save_vdm_histogram(subject_preds, synb0_cache, out_dir, dataset_name,
                                bins=120, max_voxels_per_method=2_000_000):
    """Save pooled VDM histograms for TOPUP, Synb0-DisCo, and 3D-VDMNet."""
    os.makedirs(out_dir, exist_ok=True)

    collected = {'TOPUP': [], 'Synb0': [], 'Ours': []}

    for subj, preds in subject_preds.items():
        mask = np.asarray(preds['mask'], dtype=np.float32) > 0.5
        if mask.sum() == 0:
            continue

        ref_vdm  = np.asarray(preds['ref_vdm'], dtype=np.float32)
        pred_vdm = np.asarray(preds['pred_vdm'], dtype=np.float32)

        if ref_vdm.shape == mask.shape:
            collected['TOPUP'].append(ref_vdm[mask])
        if pred_vdm.shape == mask.shape:
            collected['Ours'].append(pred_vdm[mask])

        syn = synb0_cache.get(subj)
        if syn is not None and syn.get('vdm') is not None:
            syn_vdm = np.asarray(syn['vdm'], dtype=np.float32)
            if syn_vdm.shape == mask.shape:
                collected['Synb0'].append(syn_vdm[mask])

    rng = np.random.default_rng(42)
    data = {}
    for method, parts in collected.items():
        if not parts:
            data[method] = np.array([], dtype=np.float32)
            continue
        vals = np.concatenate(parts).astype(np.float32)
        vals = vals[np.isfinite(vals)]
        if vals.size > max_voxels_per_method:
            idx = rng.choice(vals.size, size=max_voxels_per_method, replace=False)
            vals = vals[idx]
        data[method] = vals

    nonempty = [v for v in data.values() if v.size > 0]
    if not nonempty:
        print(f"    VDM histogram skipped for {dataset_name}: no valid masked VDM voxels")
        return

    all_vals = np.concatenate(nonempty)
    lo, hi = np.percentile(all_vals, [0.5, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
    if hi <= lo:
        hi = lo + 1e-6

    order = ['TOPUP', 'Synb0', 'Ours']
    colours = {
        'TOPUP': '#2ca02c',
        'Synb0': '#ff7f0e',
        'Ours':  '#1f77b4',
    }

    fig, ax = plt.subplots(figsize=(9, 6))
    for method in order:
        vals = data.get(method, np.array([]))
        if vals.size == 0:
            continue
        ax.hist(vals, bins=bins, range=(lo, hi), density=True,
                alpha=0.40, histtype='stepfilled', linewidth=1.2,
                color=colours.get(method), label=f'{method} (n={vals.size:,})')
        ax.axvline(np.nanmean(vals), color=colours.get(method), linestyle='--', linewidth=1)

    ax.set_title(f'VDM histogram - {dataset_name}')
    ax.set_xlabel('VDM value (mm)')
    ax.set_ylabel('Density')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.legend(framealpha=0.85)
    fig.tight_layout()

    fig_path = os.path.join(out_dir, 'VDM_Histogram.png')
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    stats_path = os.path.join(out_dir, 'VDM_Histogram_stats.txt')
    with open(stats_path, 'w') as f:
        f.write(f"VDM histogram statistics - {dataset_name}\n")
        f.write("Values are masked brain voxels pooled across test subjects.\n")
        f.write("Synb0 excludes subjects with missing Synb0 VDM files.\n\n")
        f.write(f"Histogram display range: [{lo:.6f}, {hi:.6f}] mm (0.5-99.5 percentile pooled range)\n\n")
        f.write(f"{'Method':<10} {'N':>12} {'Mean':>12} {'Std':>12} {'Median':>12} {'P01':>12} {'P99':>12} {'Min':>12} {'Max':>12}\n")
        f.write('-' * 112 + '\n')
        for method in order:
            vals = data.get(method, np.array([]))
            if vals.size == 0:
                f.write(f"{method:<10} {'0':>12} {'nan':>12} {'nan':>12} {'nan':>12} {'nan':>12} {'nan':>12} {'nan':>12} {'nan':>12}\n")
                continue
            f.write(
                f"{method:<10} {vals.size:>12d} "
                f"{np.nanmean(vals):>12.6f} {np.nanstd(vals):>12.6f} "
                f"{np.nanmedian(vals):>12.6f} "
                f"{np.nanpercentile(vals, 1):>12.6f} {np.nanpercentile(vals, 99):>12.6f} "
                f"{np.nanmin(vals):>12.6f} {np.nanmax(vals):>12.6f}\n"
            )

    print(f"    VDM_Histogram.png saved")

def save_rmse_comparison(subject_mse_vdm, subject_mse_synb0_vdm,
                          subject_mse_b0, subject_mse_synb0, run_dir):
    rmse_ours_vdm   = [np.sqrt(m) for m in subject_mse_vdm]
    rmse_synb0_vdm  = [np.sqrt(m) for m in subject_mse_synb0_vdm]
    rmse_ours_b0    = [np.sqrt(m) for m in subject_mse_b0]
    rmse_synb0_b0   = [np.sqrt(m) for m in subject_mse_synb0]
    out = os.path.join(run_dir, 'rmse_comparison.txt')
    with open(out, 'w') as f:
        f.write(" RMSE Comparison: synb0 and ours vs topup\n\n")
        f.write(f"VDM RMSE Synb0 vs TOPUP: mean={np.mean(rmse_synb0_vdm):.4f}, std={np.std(rmse_synb0_vdm):.4f}\n")
        f.write(f"VDM RMSE Ours  vs TOPUP: mean={np.mean(rmse_ours_vdm):.4f}, std={np.std(rmse_ours_vdm):.4f}\n")
        f.write(f"B0  RMSE Synb0 vs TOPUP: mean={np.mean(rmse_synb0_b0):.4f}, std={np.std(rmse_synb0_b0):.4f}\n")
        f.write(f"B0  RMSE Ours  vs TOPUP: mean={np.mean(rmse_ours_b0):.4f}, std={np.std(rmse_ours_b0):.4f}\n")

def build_h5_if_needed(dataset_name, h5_path, split_path):
    """Build the cohort HDF5 file and fixed split (seed 42) unless they already exist."""
    import json
    import fcntl

    lock_path = h5_path + '.lock'
    lock_file = open(lock_path, 'w')
    fcntl.flock(lock_file, fcntl.LOCK_EX)

    try:
        folders = dataset_folders(dataset_name)
        cfg     = DATASET_CONFIG[dataset_name]
        pat     = dataset_filename_patterns(dataset_name)
        nds     = NiftiDataset(dataset_name, folders, pat, subject_ids=None, normalize=True)
        all_sids = nds.valid_subject_ids

        n_test  = cfg['n_test']
        n_val   = cfg['n_val']
        n_train = cfg['n_train']
        total   = n_train + n_val + n_test

        if len(all_sids) < total:
            raise ValueError(
                f"{dataset_name}: found {len(all_sids)} subjects, need {total}")

        rng_split = random.Random(42)
        sids_shuf = all_sids[:]
        rng_split.shuffle(sids_shuf)

        test_sids  = sorted(sids_shuf[:n_test])
        val_sids   = sorted(sids_shuf[n_test:n_test+n_val])
        train_sids = sorted(sids_shuf[n_test+n_val:n_test+n_val+n_train])

        sid_to_idx = {sid: i for i, sid in enumerate(all_sids)}

        split = {
            'train':      [sid_to_idx[s] for s in train_sids],
            'val':        [sid_to_idx[s] for s in val_sids],
            'test':       [sid_to_idx[s] for s in test_sids],
            'train_sids': train_sids,
            'val_sids':   val_sids,
            'test_sids':  test_sids,
        }

        if not os.path.exists(h5_path):
            print(f"\nBuilding HDF5 for {dataset_name} → {h5_path}")
            preprocess_to_hdf5(nds, h5_path)
        else:
            print(f"  HDF5 already exists: {h5_path}")

        if not os.path.exists(split_path):
            with open(split_path, 'w') as f:
                json.dump(split, f, indent=2)
            print(f"  Split saved: {split_path}")
        else:
            # Reload the existing split — guarantees both processes use
            # identical train/val/test indices even on re-runs
            with open(split_path, 'r') as f:
                split = json.load(f)
            print(f"  Split already exists, reloading: {split_path}")

    finally:
        fcntl.flock(lock_file, fcntl.LOCK_UN)
        lock_file.close()

    return split

def normalize_for_eval(vol, mask, eps=1e-8):
    """Divide by the 99th percentile of absolute values inside the mask (b0 metrics)."""
    vol  = np.asarray(vol,  dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32) > 0.5
    masked_vals = vol[mask]
    if masked_vals.size == 0:
        return vol
    scale = np.percentile(np.abs(masked_vals), 99) + eps
    return vol / scale

def compute_masked_mse_vdm(X, Y, mask, eps=1e-8):
    """VDM MSE after dividing both maps by the mean absolute reference VDM (dimensionless)."""
    X    = np.asarray(X,    dtype=np.float32)
    Y    = np.asarray(Y,    dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32) > 0.5
    x_m, y_m = X[mask], Y[mask]
    if x_m.size == 0:
        return float("nan")
    ref_mean = float(np.abs(x_m).mean()) + eps
    return float(np.mean((x_m / ref_mean - y_m / ref_mean) ** 2))

# Inference constants

INFER_ROOT    = os.path.join(BASE_PATH, 'indomain_inference')
VOXEL_SIZE_Y  = 1.8125
READ_OUT_TIME = 0.040356
DP            = 5
FOLD_COLOURS  = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']

CSV_COLS = [
    'subject',
    'mse_vdm_ours',  'mse_vdm_synb0',
    'mae_vdm_ours',  'mae_vdm_synb0',
    'ssim_vdm_ours', 'ssim_vdm_synb0',
    'mse_b0_ours',   'mse_b0_synb0',  'mse_b0_distorted',
    'mae_b0_ours',   'mae_b0_synb0',
    'ssim_b0_ours',  'ssim_b0_synb0',
    'mi_t1_topup',   'mi_t1_ours',    'mi_t1_synb0',
]

# Inference helpers

def _to_nifti_vol(arr):
    v = np.squeeze(arr)
    v = np.transpose(v, (1, 2, 0))
    return np.rot90(v, k=3, axes=(0, 1)).copy()

def _stars(p):
    if p < 1e-3: return '***'
    if p < 1e-2: return '**'
    if p < 5e-2: return '*'
    return 'ns'

def stat_compare(a, b, la='A', lb='B'):
    a = np.array(list(a), float); b = np.array(list(b), float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3:
        return dict(label=f'{la} vs {lb}',
                    t_stat=np.nan, t_p=np.nan, w_stat=np.nan, w_p=np.nan, stars='n/a')
    t_s, t_p = ttest_rel(a, b)
    try:    w_s, w_p = wilcoxon(a, b)
    except ValueError: w_s, w_p = np.nan, np.nan
    return dict(label=f'{la} vs {lb}', t_stat=t_s, t_p=t_p,
                w_stat=w_s, w_p=w_p, stars=_stars(t_p))

def _add_sig_bracket(ax, x1, x2, y, h, label):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], c='k', lw=1)
    ax.text((x1 + x2) / 2, y + h * 1.1, label, ha='center', va='bottom', fontsize=9)

# Evaluation metrics: MAE and SSIM

def compute_masked_mse_vdm_infer(X, Y, mask, eps=1e-8):
    """VDM MSE after dividing both maps by the mean absolute reference VDM (dimensionless)."""
    X    = np.asarray(X,    dtype=np.float32)
    Y    = np.asarray(Y,    dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32) > 0.5
    x_m, y_m = X[mask], Y[mask]
    if x_m.size == 0:
        return float("nan")
    ref_mean = float(np.abs(x_m).mean()) + eps
    return float(np.mean((x_m / ref_mean - y_m / ref_mean) ** 2))

def compute_masked_mae_vdm(X, Y, mask, eps=1e-8):
    """VDM MAE after dividing both maps by the mean absolute reference VDM."""
    X    = np.asarray(X,    dtype=np.float32)
    Y    = np.asarray(Y,    dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32) > 0.5
    x_m, y_m = X[mask], Y[mask]
    if x_m.size == 0:
        return float("nan")
    ref_mean = float(np.abs(x_m).mean()) + eps
    return float(np.mean(np.abs(x_m / ref_mean - y_m / ref_mean)))

def compute_masked_mae_normalized(X, Y, mask):
    X    = np.asarray(X,    dtype=np.float32)
    Y    = np.asarray(Y,    dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32) > 0.5
    x_m, y_m = X[mask], Y[mask]
    if x_m.size == 0:
        return float("nan")
    return float(np.mean(np.abs(x_m - y_m)))

def compute_ssim_vdm(X, Y, mask, eps=1e-8):
    """SSIM of two VDMs in mm; data range taken inside the mask."""
    from torchmetrics.functional import structural_similarity_index_measure as ssim_fn
    X    = np.asarray(X,    dtype=np.float32)
    Y    = np.asarray(Y,    dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32) > 0.5
    x_m = X[mask]; y_m = Y[mask]
    if x_m.size == 0:
        return float("nan")
    X_n = X.copy(); Y_n = Y.copy()
    X_n[~mask] = 0.0; Y_n[~mask] = 0.0
    all_brain    = np.concatenate([x_m, y_m])
    actual_range = float(all_brain.max() - all_brain.min())
    if actual_range < eps:
        return float("nan")
    t_x = torch.from_numpy(X_n)[None, None]
    t_y = torch.from_numpy(Y_n)[None, None]
    val = ssim_fn(t_x, t_y, data_range=actual_range)
    return float(val.item())

def compute_ssim_b0(ref_b0, pred_b0, mask, eps=1e-8):
    """SSIM of two b0 images after joint min-max scaling to [0, 1] inside the mask."""
    from torchmetrics.functional import structural_similarity_index_measure as ssim_fn
    ref_b0  = np.asarray(ref_b0,  dtype=np.float32)
    pred_b0 = np.asarray(pred_b0, dtype=np.float32)
    mask    = np.asarray(mask,    dtype=np.float32) > 0.5
    ref_m   = ref_b0[mask]; pred_m = pred_b0[mask]
    if ref_m.size == 0 or pred_m.size == 0:
        return float("nan")
    min_val = float(min(ref_m.min(), pred_m.min()))
    max_val = float(max(ref_m.max(), pred_m.max()))
    denom   = max_val - min_val + eps
    ref_n   = ((ref_b0  - min_val) / denom).astype(np.float32)
    pred_n  = ((pred_b0 - min_val) / denom).astype(np.float32)
    ref_n[~mask]  = 0.0
    pred_n[~mask] = 0.0
    t_ref  = torch.from_numpy(ref_n)[None, None]
    t_pred = torch.from_numpy(pred_n)[None, None]
    val = ssim_fn(t_ref, t_pred, data_range=1.0)
    return float(val.item())

# Per-cohort comparison plots

def plot_and_save_mse_comparison(subject_mse_synb0_vdm, subject_mse_vdm,
                                  subject_mse_synb0, subject_mse_b0, run_dir):
    """Compare per-subject VDM and b0 MSE of Synb0-DisCo and 3D-VDMNet."""
    methods  = ['Synb0 vs TOPUP', 'Ours vs TOPUP']
    vdm_data = [subject_mse_synb0_vdm, subject_mse_vdm]
    b0_data  = [subject_mse_synb0,     subject_mse_b0]

    with open(os.path.join(run_dir, 'MSE_Comparison.txt'), 'w') as f:
        f.write(" MSE Comparison, synb0 and ours vs topup \n\n")
        for name, vals in [
            ("VDM MSE Synb0 vs TOPUP", subject_mse_synb0_vdm),
            ("VDM MSE Ours vs TOPUP",  subject_mse_vdm),
            ("B0 MSE Synb0 vs TOPUP",  subject_mse_synb0),
            ("B0 MSE Ours vs TOPUP",   subject_mse_b0),
        ]:
            f.write(f"{name}:\n  mean = {np.mean(vals):.6f}\n  std  = {np.std(vals):.6f}\n\n")

    t_vdm, p_vdm = ttest_rel(vdm_data[0], vdm_data[1], nan_policy='omit')
    try:    w_vdm, pw_vdm = wilcoxon(vdm_data[0], vdm_data[1])
    except ValueError: w_vdm, pw_vdm = np.nan, np.nan
    t_b0,  p_b0  = ttest_rel(b0_data[0],  b0_data[1],  nan_policy='omit')
    try:    w_b0,  pw_b0  = wilcoxon(b0_data[0],  b0_data[1])
    except ValueError: w_b0,  pw_b0  = np.nan, np.nan

    with open(os.path.join(run_dir, 'MSE_Statistics.txt'), 'w') as f:
        f.write("T-test & Wilcoxon signed-rank on VDM MSE\n")
        f.write(f"Synb0 vs Ours: T={t_vdm:.3f} p={p_vdm:.3e}  W={w_vdm:.3f} p={pw_vdm:.3e}  {_stars(p_vdm)}\n")
        f.write(f"VDM MSE Synb0: mean={np.mean(subject_mse_synb0_vdm):.6f}, std={np.std(subject_mse_synb0_vdm):.6f}\n")
        f.write(f"VDM MSE Ours : mean={np.mean(subject_mse_vdm):.6f}, std={np.std(subject_mse_vdm):.6f}\n\n")
        f.write("T-test & Wilcoxon signed-rank on B0 MSE\n")
        f.write(f"Synb0 vs Ours: T={t_b0:.3f} p={p_b0:.3e}  W={w_b0:.3f} p={pw_b0:.3e}  {_stars(p_b0)}\n")
        f.write(f"B0 MSE Synb0 : mean={np.mean(subject_mse_synb0):.6f}, std={np.std(subject_mse_synb0):.6f}\n")
        f.write(f"B0 MSE Ours  : mean={np.mean(subject_mse_b0):.6f}, std={np.std(subject_mse_b0):.6f}\n")

    def _plot_with_brackets(data, p_t, p_u, title_t, title_u, fname):
        fig, (ax_t, ax_u) = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
        for ax, p, title in [(ax_t, p_t, title_t), (ax_u, p_u, title_u)]:
            ax.boxplot(data, tick_labels=methods, patch_artist=True)
            ax.set_ylabel('MSE'); ax.set_title(title)
            ax.grid(axis='y', linestyle='--', alpha=0.5)
            y_lo, y_hi = ax.get_ylim()
            data_range = y_hi - y_lo
            h = 0.04 * data_range
            bracket_y = y_hi - h
            _add_sig_bracket(ax, 1, 2, bracket_y, h, _stars(p))
            ax.set_ylim(y_lo, bracket_y + h * 4)
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, fname), dpi=300); plt.close()

    _plot_with_brackets(vdm_data, p_vdm, pw_vdm,
                        'VDM MSE (T-test)', 'VDM MSE (Wilcoxon signed-rank)',
                        'VDM_MSE_Statistics.png')
    _plot_with_brackets(b0_data,  p_b0,  pw_b0,
                        'B0 MSE (T-test)',  'B0 MSE (Wilcoxon signed-rank)',
                        'B0_MSE_Statistics.png')

def plot_and_save_mae_comparison(mae_synb0_vdm, mae_vdm,
                                  mae_synb0_b0,  mae_b0, run_dir):
    """Compare per-subject VDM and b0 MAE of Synb0-DisCo and 3D-VDMNet (statistics and box plots)."""
    methods  = ['Synb0 vs TOPUP', 'Ours vs TOPUP']
    vdm_data = [mae_synb0_vdm, mae_vdm]
    b0_data  = [mae_synb0_b0,  mae_b0]

    with open(os.path.join(run_dir, 'MAE_Comparison.txt'), 'w') as f:
        f.write(" MAE Comparison, synb0 and ours vs topup \n\n")
        for name, vals in [
            ("VDM MAE Synb0 vs TOPUP", mae_synb0_vdm),
            ("VDM MAE Ours vs TOPUP",  mae_vdm),
            ("B0 MAE Synb0 vs TOPUP",  mae_synb0_b0),
            ("B0 MAE Ours vs TOPUP",   mae_b0),
        ]:
            f.write(f"{name}:\n  mean = {np.mean(vals):.6f}\n  std  = {np.std(vals):.6f}\n\n")

    t_vdm,  p_vdm  = ttest_rel(vdm_data[0], vdm_data[1], nan_policy='omit')
    try:    w_vdm, pw_vdm = wilcoxon(vdm_data[0], vdm_data[1])
    except ValueError: w_vdm, pw_vdm = np.nan, np.nan
    t_b0,   p_b0   = ttest_rel(b0_data[0],  b0_data[1],  nan_policy='omit')
    try:    w_b0,  pw_b0  = wilcoxon(b0_data[0],  b0_data[1])
    except ValueError: w_b0,  pw_b0  = np.nan, np.nan

    with open(os.path.join(run_dir, 'MAE_Statistics.txt'), 'w') as f:
        f.write("T-test & Wilcoxon signed-rank on VDM MAE\n")
        f.write(f"Synb0 vs Ours: T={t_vdm:.3f} p={p_vdm:.3e}  W={w_vdm:.3f} p={pw_vdm:.3e}  {_stars(p_vdm)}\n")
        f.write(f"VDM MAE Synb0: mean={np.mean(mae_synb0_vdm):.6f}, std={np.std(mae_synb0_vdm):.6f}\n")
        f.write(f"VDM MAE Ours : mean={np.mean(mae_vdm):.6f}, std={np.std(mae_vdm):.6f}\n\n")
        f.write("T-test & Wilcoxon signed-rank on B0 MAE\n")
        f.write(f"Synb0 vs Ours: T={t_b0:.3f} p={p_b0:.3e}  W={w_b0:.3f} p={pw_b0:.3e}  {_stars(p_b0)}\n")
        f.write(f"B0 MAE Synb0 : mean={np.mean(mae_synb0_b0):.6f}, std={np.std(mae_synb0_b0):.6f}\n")
        f.write(f"B0 MAE Ours  : mean={np.mean(mae_b0):.6f}, std={np.std(mae_b0):.6f}\n")

    def _plot_mae_brackets(data, p_t, p_w, title_t, title_w, fname):
        fig, (ax_t, ax_w) = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
        for ax, p, title in [(ax_t, p_t, title_t), (ax_w, p_w, title_w)]:
            ax.boxplot(data, tick_labels=methods, patch_artist=True)
            ax.set_ylabel('MAE'); ax.set_title(title)
            ax.grid(axis='y', linestyle='--', alpha=0.5)
            y_lo, y_hi = ax.get_ylim()
            data_range = y_hi - y_lo
            h = 0.04 * data_range
            bracket_y = y_hi - h
            _add_sig_bracket(ax, 1, 2, bracket_y, h, _stars(p))
            ax.set_ylim(y_lo, bracket_y + h * 4)
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, fname), dpi=300); plt.close()

    _plot_mae_brackets(vdm_data, p_vdm, pw_vdm,
                       'VDM MAE (T-test)', 'VDM MAE (Wilcoxon signed-rank)',
                       'VDM_MAE_Statistics.png')
    _plot_mae_brackets(b0_data,  p_b0,  pw_b0,
                       'B0 MAE (T-test)',  'B0 MAE (Wilcoxon signed-rank)',
                       'B0_MAE_Statistics.png')

def plot_and_save_ssim_comparison(ssim_synb0_vdm, ssim_vdm,
                                   ssim_synb0_b0,  ssim_b0, run_dir):
    """Compare per-subject VDM and b0 SSIM of Synb0-DisCo and 3D-VDMNet (statistics and box plots)."""
    methods  = ['Synb0 vs TOPUP', 'Ours vs TOPUP']
    vdm_data = [ssim_synb0_vdm, ssim_vdm]
    b0_data  = [ssim_synb0_b0,  ssim_b0]

    with open(os.path.join(run_dir, 'SSIM_Comparison.txt'), 'w') as f:
        f.write(" SSIM Comparison, synb0 and ours vs topup \n\n")
        for name, vals in [
            ("VDM SSIM Synb0 vs TOPUP", ssim_synb0_vdm),
            ("VDM SSIM Ours vs TOPUP",  ssim_vdm),
            ("B0 SSIM Synb0 vs TOPUP",  ssim_synb0_b0),
            ("B0 SSIM Ours vs TOPUP",   ssim_b0),
        ]:
            f.write(f"{name}:\n  mean = {np.mean(vals):.6f}\n  std  = {np.std(vals):.6f}\n\n")

    t_vdm,  p_vdm  = ttest_rel(vdm_data[0], vdm_data[1], nan_policy='omit')
    try:    w_vdm, pw_vdm = wilcoxon(vdm_data[0], vdm_data[1])
    except ValueError: w_vdm, pw_vdm = np.nan, np.nan
    t_b0,   p_b0   = ttest_rel(b0_data[0],  b0_data[1],  nan_policy='omit')
    try:    w_b0,  pw_b0  = wilcoxon(b0_data[0],  b0_data[1])
    except ValueError: w_b0,  pw_b0  = np.nan, np.nan

    with open(os.path.join(run_dir, 'SSIM_Statistics.txt'), 'w') as f:
        f.write("T-test & Wilcoxon signed-rank on VDM SSIM\n")
        f.write(f"Synb0 vs Ours: T={t_vdm:.3f} p={p_vdm:.3e}  W={w_vdm:.3f} p={pw_vdm:.3e}  {_stars(p_vdm)}\n")
        f.write(f"VDM SSIM Synb0: mean={np.mean(ssim_synb0_vdm):.6f}, std={np.std(ssim_synb0_vdm):.6f}\n")
        f.write(f"VDM SSIM Ours : mean={np.mean(ssim_vdm):.6f}, std={np.std(ssim_vdm):.6f}\n\n")
        f.write("T-test & Wilcoxon signed-rank on B0 SSIM\n")
        f.write(f"Synb0 vs Ours: T={t_b0:.3f} p={p_b0:.3e}  W={w_b0:.3f} p={pw_b0:.3e}  {_stars(p_b0)}\n")
        f.write(f"B0 SSIM Synb0 : mean={np.mean(ssim_synb0_b0):.6f}, std={np.std(ssim_synb0_b0):.6f}\n")
        f.write(f"B0 SSIM Ours  : mean={np.mean(ssim_b0):.6f}, std={np.std(ssim_b0):.6f}\n")

    def _plot_ssim_brackets(data, p_t, p_w, title_t, title_w, fname):
        fig, (ax_t, ax_w) = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
        for ax, p, title in [(ax_t, p_t, title_t), (ax_w, p_w, title_w)]:
            ax.boxplot(data, tick_labels=methods, patch_artist=True)
            ax.set_ylabel('SSIM'); ax.set_title(title)
            ax.grid(axis='y', linestyle='--', alpha=0.5)
            y_lo, y_hi = ax.get_ylim()
            data_range = y_hi - y_lo
            h = 0.04 * data_range
            bracket_y = y_hi - h
            _add_sig_bracket(ax, 1, 2, bracket_y, h, _stars(p))
            ax.set_ylim(y_lo, bracket_y + h * 4)
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, fname), dpi=300); plt.close()

    _plot_ssim_brackets(vdm_data, p_vdm, pw_vdm,
                        'VDM SSIM (T-test)', 'VDM SSIM (Wilcoxon signed-rank)',
                        'VDM_SSIM_Statistics.png')
    _plot_ssim_brackets(b0_data,  p_b0,  pw_b0,
                        'B0 SSIM (T-test)',  'B0 SSIM (Wilcoxon signed-rank)',
                        'B0_SSIM_Statistics.png')

def save_stat_report(rows, dataset_name, out_dir):
    """Write paired statistical comparisons and descriptive statistics to ``stat_report.txt``."""
    comparisons = [
        ([r['mse_vdm_ours']  for r in rows], [r['mse_vdm_synb0']    for r in rows], 'VDM MSE',  'Ours', 'Synb0'),
        ([r['mae_vdm_ours']  for r in rows], [r['mae_vdm_synb0']    for r in rows], 'VDM MAE',  'Ours', 'Synb0'),
        ([r['ssim_vdm_ours'] for r in rows], [r['ssim_vdm_synb0']   for r in rows], 'VDM SSIM', 'Ours', 'Synb0'),
        ([r['mse_b0_ours']   for r in rows], [r['mse_b0_synb0']     for r in rows], 'B0 MSE',   'Ours', 'Synb0'),
        ([r['mse_b0_ours']   for r in rows], [r['mse_b0_distorted'] for r in rows], 'B0 MSE',   'Ours', 'Distorted'),
        ([r['mae_b0_ours']   for r in rows], [r['mae_b0_synb0']     for r in rows], 'B0 MAE',   'Ours', 'Synb0'),
        ([r['ssim_b0_ours']  for r in rows], [r['ssim_b0_synb0']    for r in rows], 'B0 SSIM',  'Ours', 'Synb0'),
        ([r['mi_b0_ours']    for r in rows], [r['mi_b0_synb0']      for r in rows], 'B0 MI',    'Ours', 'Synb0'),
        ([r['mi_b0_ours']    for r in rows], [r['mi_b0_distorted']  for r in rows], 'B0 MI',    'Ours', 'Distorted'),
    ]
    path = os.path.join(out_dir, 'stat_report.txt')
    with open(path, 'w') as f:
        f.write(f"Statistical comparison  dataset: {dataset_name}\n{'='*70}\n\n")
        hdr = (f"{'Metric':<12} {'Comparison':<22} "
               f"{'T-stat':>8} {'T-p':>10} {'W-stat':>8} {'W-p':>10} {'sig':>5}\n")
        f.write(hdr + '-' * len(hdr) + '\n')
        for a, b, metric, la, lb in comparisons:
            s = stat_compare(a, b, la, lb)
            f.write(
                f"{metric:<12} {s['label']:<22} "
                f"{s['t_stat']:>8.3f} {s['t_p']:>10.3e} "
                f"{s['w_stat']:>8.3f} {s['w_p']:>10.3e} {s['stars']:>5}\n"
            )
        f.write('\n\nDescriptive statistics (mean ± std)\n' + '-'*50 + '\n')
        for key, label in [
            ('mse_vdm_ours',     'VDM MSE Ours'),
            ('mse_vdm_synb0',    'VDM MSE Synb0'),
            ('mae_vdm_ours',     'VDM MAE Ours'),
            ('mae_vdm_synb0',    'VDM MAE Synb0'),
            ('ssim_vdm_ours',    'VDM SSIM Ours'),
            ('ssim_vdm_synb0',   'VDM SSIM Synb0'),
            ('mse_b0_ours',      'B0 MSE Ours'),
            ('mse_b0_synb0',     'B0 MSE Synb0'),
            ('mse_b0_distorted', 'B0 MSE Distorted'),
            ('mae_b0_ours',      'B0 MAE Ours'),
            ('mae_b0_synb0',     'B0 MAE Synb0'),
            ('ssim_b0_ours',     'B0 SSIM Ours'),
            ('ssim_b0_synb0',    'B0 SSIM Synb0'),
            ('mi_b0_ours',       'B0 MI Ours'),
            ('mi_b0_synb0',      'B0 MI Synb0'),
            ('mi_b0_distorted',  'B0 MI Distorted'),
        ]:
            v = np.array([r[key] for r in rows], float)
            f.write(f"  {label:<25}: {np.nanmean(v):.{DP}f} ± {np.nanstd(v):.{DP}f}\n")
    print(f"    stat_report.txt saved")

# Cross-cohort summary figures

def plot_cross_dataset_grouped_bars(summary_df, out_dir):
    """Grouped bar chart of cohort-mean metrics (one panel per metric)."""
    ds_names = [n for n in summary_df.index
                if n not in ('overall_mean', 'overall_std')]
    ds_df = summary_df.loc[ds_names]

    panels = [
        ('mse_vdm_ours',  'mse_vdm_synb0',  'VDM MSE',    'MSE (normalised)',   False),
        ('mae_vdm_ours',  'mae_vdm_synb0',  'VDM MAE',    'MAE (normalised)',   False),
        ('ssim_vdm_ours', 'ssim_vdm_synb0', 'VDM SSIM',   'SSIM',               True),
        (None,             None,             '',            '',                   None),
        ('mse_b0_ours',   'mse_b0_synb0',   'B0 MSE',     'MSE (normalised)',   False),
        ('mae_b0_ours',   'mae_b0_synb0',   'B0 MAE',     'MAE (normalised)',   False),
        ('ssim_b0_ours',  'ssim_b0_synb0',  'B0 SSIM',    'SSIM',               True),
        ('mi_t1_ours',    'mi_t1_synb0',    'B0 MI (T1)', 'Mutual Information', True),
    ]

    width = 0.25
    fig, axes = plt.subplots(2, 4, figsize=(22, 10))
    for idx, (col_o, col_s, title, ylabel, higher) in enumerate(panels):
        row, col = divmod(idx, 4)
        ax = axes[row, col]
        if col_o is None:
            ax.set_visible(False)
            continue
        is_mi = (col_o == 'mi_t1_ours')
        for fi, (ds, fc) in enumerate(zip(ds_names, FOLD_COLOURS)):
            if is_mi:
                val_topup = float(ds_df.loc[ds, 'mi_t1_topup']) if 'mi_t1_topup' in ds_df.columns else 0.0
                val_o     = float(ds_df.loc[ds, col_o])         if col_o in ds_df.columns         else 0.0
                val_s     = float(ds_df.loc[ds, col_s])         if col_s in ds_df.columns         else 0.0
                ax.bar(fi - width,     val_topup, width, color=fc, alpha=0.55, hatch='..')
                ax.bar(fi,             val_o,     width, color=fc, alpha=0.85)
                ax.bar(fi + width,     val_s,     width, color=fc, alpha=0.40, hatch='//')
            else:
                val_o = float(ds_df.loc[ds, col_o]) if col_o in ds_df.columns else 0.0
                ax.bar(fi - width / 2, val_o, width, color=fc, alpha=0.85)
                if col_s and col_s in ds_df.columns:
                    val_s = float(ds_df.loc[ds, col_s])
                    ax.bar(fi + width / 2, val_s, width, color=fc, alpha=0.40, hatch='//')
        ax.set_xticks(range(len(ds_names)))
        ax.set_xticklabels(ds_names, rotation=20, ha='right')
        ax.set_title(title, fontsize=11); ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        direction = '↑ higher better' if higher else '↓ lower better'
        ax.text(0.98, 0.97, direction, transform=ax.transAxes,
                fontsize=7, ha='right', va='top', color='gray')

    fig.text(0.01, 0.73, 'VDM metrics', fontsize=12, fontweight='bold',
             va='center', rotation='vertical')
    fig.text(0.01, 0.27, 'B0 metrics',  fontsize=12, fontweight='bold',
             va='center', rotation='vertical')

    legend_elements = (
        [Patch(facecolor=c, alpha=0.85, label=n) for c, n in zip(FOLD_COLOURS, ds_names)] +
        [Patch(facecolor='gray', alpha=0.85,              label='Solid   = ours'),
         Patch(facecolor='gray', alpha=0.40, hatch='//',  label='Hatched = synb0'),
         Patch(facecolor='gray', alpha=0.55, hatch='..', label='Dotted  = topup')]
    )
    fig.legend(handles=legend_elements, loc='lower center', ncol=len(legend_elements),
               fontsize=9, framealpha=0.7, bbox_to_anchor=(0.5, -0.02))
    plt.suptitle('All-datasets model — per-dataset test summary\n'
                 '(trained on all 4 datasets combined)',
                 fontsize=13, y=1.01)
    plt.tight_layout()
    path = os.path.join(out_dir, 'all_datasets_grouped_bars.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  all_datasets_grouped_bars.png saved")

def plot_cross_dataset_boxplot(all_subject_rows, out_dir):
    """Box plots of per-subject metrics pooled over all evaluated cohorts."""
    panels = [
        ('mse_vdm_ours',  'mse_vdm_synb0',  None,               'VDM MSE ↓',   'MSE (normalised)',  False),
        ('mae_vdm_ours',  'mae_vdm_synb0',  None,               'VDM MAE ↓',   'MAE (normalised)',  False),
        ('ssim_vdm_ours', 'ssim_vdm_synb0', None,               'VDM SSIM ↑',  'SSIM',              True),
        (None,             None,             None,               '',             '',                  None),
        ('mse_b0_ours',   'mse_b0_synb0',   'mse_b0_distorted', 'B0 MSE ↓',    'MSE (normalised)',  False),
        ('mae_b0_ours',   'mae_b0_synb0',   None,               'B0 MAE ↓',    'MAE (normalised)',  False),
        ('ssim_b0_ours',  'ssim_b0_synb0',  None,               'B0 SSIM ↑',   'SSIM',              True),
        ('mi_t1_ours',    'mi_t1_synb0',    'mi_t1_topup',      'B0 MI (T1) ↑','Mutual Information',True),
    ]
    ours_colour  = FOLD_COLOURS[0]
    synb0_colour = FOLD_COLOURS[1]
    extra_colour = FOLD_COLOURS[3]

    fig, axes = plt.subplots(2, 4, figsize=(22, 10))
    fig.suptitle(f'All-datasets model — box plots  ({len(all_subject_rows)} test subjects)',
                 fontsize=13, y=1.01)

    for idx, (col_o, col_s, col_e, title, ylabel, higher) in enumerate(panels):
        row, col = divmod(idx, 4)
        ax = axes[row, col]
        if col_o is None:
            ax.set_visible(False); continue

        def _get(key):
            if key is None: return []
            vals = np.array([r[key] for r in all_subject_rows], dtype=float)
            return vals[np.isfinite(vals)].tolist()

        series, labels, colours = [], [], []
        series.append(_get(col_o));  labels.append('Ours');  colours.append(ours_colour)
        series.append(_get(col_s));  labels.append('Synb0'); colours.append(synb0_colour)
        if col_e is not None:
            extra_label = 'Distorted' if 'distorted' in col_e else 'TOPUP'
            series.append(_get(col_e)); labels.append(extra_label); colours.append(extra_colour)

        positions = range(1, len(series) + 1)
        bp = ax.boxplot(series, positions=list(positions), patch_artist=True,
                        widths=0.5, medianprops=dict(color='black', linewidth=1.5))
        for patch, c in zip(bp['boxes'], colours):
            patch.set_facecolor(c); patch.set_alpha(0.7)
        for whisker in bp['whiskers']: whisker.set(color='gray', linewidth=1)
        for cap     in bp['caps']:     cap.set(color='gray',     linewidth=1)
        for flier   in bp['fliers']:   flier.set(marker='o', markerfacecolor='gray',
                                                  markersize=3, alpha=0.5)
        for pos, vals, clr in zip(positions, series, colours):
            if len(vals) > 0:
                ax.plot(pos, np.mean(vals), marker='D', color=clr,
                        markeredgecolor='black', markeredgewidth=0.8,
                        markersize=7, zorder=5)

        ax.set_xticks(list(positions)); ax.set_xticklabels(labels)
        ax.set_title(title, fontsize=11); ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        direction = '↑ higher better' if higher else '↓ lower better'
        ax.text(0.98, 0.97, direction, transform=ax.transAxes,
                fontsize=7, ha='right', va='top', color='gray')

    fig.text(0.01, 0.73, 'VDM metrics', fontsize=12, fontweight='bold',
             va='center', rotation='vertical')
    fig.text(0.01, 0.27, 'B0 metrics',  fontsize=12, fontweight='bold',
             va='center', rotation='vertical')

    from matplotlib.lines import Line2D
    legend_elements = [
        Patch(facecolor=ours_colour,  alpha=0.7, label='Ours'),
        Patch(facecolor=synb0_colour, alpha=0.7, label='Synb0'),
        Patch(facecolor=extra_colour, alpha=0.7, label='Distorted / TOPUP'),
        Line2D([0], [0], marker='D', color='w', markerfacecolor='gray',
               markeredgecolor='black', markersize=7, label='Mean'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4,
               fontsize=10, framealpha=0.7, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout()
    path = os.path.join(out_dir, 'all_datasets_boxplot.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  all_datasets_boxplot.png saved")

def plot_cross_dataset_boxviolin(all_subject_rows, out_dir):
    """Combined box and violin plots of per-subject metrics pooled over all evaluated cohorts."""
    panels = [
        ('mse_vdm_ours',  'mse_vdm_synb0',  None,               'VDM MSE ↓',   'MSE (normalised)',  False),
        ('mae_vdm_ours',  'mae_vdm_synb0',  None,               'VDM MAE ↓',   'MAE (normalised)',  False),
        ('ssim_vdm_ours', 'ssim_vdm_synb0', None,               'VDM SSIM ↑',  'SSIM',              True),
        (None,             None,             None,               '',             '',                  None),
        ('mse_b0_ours',   'mse_b0_synb0',   'mse_b0_distorted', 'B0 MSE ↓',    'MSE (normalised)',  False),
        ('mae_b0_ours',   'mae_b0_synb0',   None,               'B0 MAE ↓',    'MAE (normalised)',  False),
        ('ssim_b0_ours',  'ssim_b0_synb0',  None,               'B0 SSIM ↑',   'SSIM',              True),
        ('mi_t1_ours',    'mi_t1_synb0',    'mi_t1_topup',      'B0 MI (T1) ↑','Mutual Information',True),
    ]
    ours_colour  = FOLD_COLOURS[0]
    synb0_colour = FOLD_COLOURS[1]
    extra_colour = FOLD_COLOURS[3]

    fig, axes = plt.subplots(2, 4, figsize=(24, 11))
    fig.suptitle(f'All-datasets model — box + violin  ({len(all_subject_rows)} test subjects)',
                 fontsize=13, y=1.01)

    for idx, (col_o, col_s, col_e, title, ylabel, higher) in enumerate(panels):
        row, col = divmod(idx, 4)
        ax = axes[row, col]
        if col_o is None:
            ax.set_visible(False); continue

        def _get(key):
            if key is None: return np.array([])
            vals = np.array([r[key] for r in all_subject_rows], dtype=float)
            return vals[np.isfinite(vals)]

        series_data    = [_get(col_o), _get(col_s)]
        series_labels  = ['Ours', 'Synb0']
        series_colours = [ours_colour, synb0_colour]
        if col_e is not None:
            extra_label = 'Distorted' if 'distorted' in col_e else 'TOPUP'
            series_data.append(_get(col_e))
            series_labels.append(extra_label)
            series_colours.append(extra_colour)

        n        = len(series_data)
        v_offset = -0.18
        b_offset = +0.18
        gap      = 1.0

        for i, (arr, lbl, clr) in enumerate(zip(series_data, series_labels, series_colours)):
            xc = (i + 1) * gap
            xv = xc + v_offset
            xb = xc + b_offset
            if arr.size < 2: continue
            vp = ax.violinplot([arr], positions=[xv], widths=0.32,
                               showmedians=False, showextrema=False)
            for body in vp['bodies']:
                body.set_facecolor(clr); body.set_alpha(0.45)
                body.set_edgecolor(clr); body.set_linewidth(0.8)
            bp = ax.boxplot([arr], positions=[xb], widths=0.22,
                            patch_artist=True, manage_ticks=False,
                            medianprops=dict(color='black', linewidth=1.8),
                            whiskerprops=dict(color='gray', linewidth=1),
                            capprops=dict(color='gray',     linewidth=1),
                            flierprops=dict(marker='o', markersize=2.5,
                                            markerfacecolor='gray', alpha=0.5))
            bp['boxes'][0].set_facecolor(clr); bp['boxes'][0].set_alpha(0.8)

        ax.set_xticks([(i + 1) * gap for i in range(n)])
        ax.set_xticklabels(series_labels)
        ax.set_xlim(0.3, n * gap + 0.7)
        ax.set_title(title, fontsize=11); ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        direction = '↑ higher better' if higher else '↓ lower better'
        ax.text(0.98, 0.97, direction, transform=ax.transAxes,
                fontsize=7, ha='right', va='top', color='gray')

    fig.text(0.01, 0.73, 'VDM metrics', fontsize=12, fontweight='bold',
             va='center', rotation='vertical')
    fig.text(0.01, 0.27, 'B0 metrics',  fontsize=12, fontweight='bold',
             va='center', rotation='vertical')
    legend_elements = [
        Patch(facecolor=ours_colour,  alpha=0.7, label='Ours'),
        Patch(facecolor=synb0_colour, alpha=0.7, label='Synb0'),
        Patch(facecolor=extra_colour, alpha=0.7, label='Distorted / TOPUP'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4,
               fontsize=9, framealpha=0.7, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout()
    path = os.path.join(out_dir, 'all_datasets_boxandviolin.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  all_datasets_boxandviolin.png saved")

def plot_violin_all_subjects(all_rows, out_dir):
    """Violin plots of per-subject VDM and b0 metrics pooled over all evaluated cohorts."""
    keys = ['mse_vdm_ours', 'mse_vdm_synb0',
            'mae_vdm_ours', 'mae_vdm_synb0',
            'ssim_vdm_ours', 'ssim_vdm_synb0',
            'mse_b0_ours',  'mse_b0_synb0',  'mse_b0_distorted',
            'mae_b0_ours',  'mae_b0_synb0',
            'ssim_b0_ours', 'ssim_b0_synb0',
            'mi_t1_topup',  'mi_t1_ours',    'mi_t1_synb0']
    data = {k: [r[k] for r in all_rows] for k in keys}

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f'All-datasets model — violin plots  ({len(all_rows)} test subjects)',
                 fontsize=13)

    def _violin(ax, datasets, labels, colours, title, ylabel):
        clean = [np.array(d, float) for d in datasets]
        clean = [c[np.isfinite(c)] for c in clean]
        parts = ax.violinplot(clean, showmedians=True, showextrema=True)
        for pc, c in zip(parts['bodies'], colours):
            pc.set_facecolor(c); pc.set_alpha(0.7)
        for part in ['cmedians', 'cmaxes', 'cmins', 'cbars']:
            parts[part].set_color('black')
        ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels)
        ax.set_title(title); ax.set_ylabel(ylabel)
        ax.grid(axis='y', linestyle='--', alpha=0.4)

    _violin(axes[0, 0], [data['mse_vdm_ours'], data['mse_vdm_synb0']],
            ['Ours', 'Synb0'], FOLD_COLOURS[:2], 'VDM MSE ↓', 'MSE (normalised)')
    _violin(axes[0, 1], [data['mae_vdm_ours'], data['mae_vdm_synb0']],
            ['Ours', 'Synb0'], FOLD_COLOURS[:2], 'VDM MAE ↓', 'MAE (normalised)')
    _violin(axes[0, 2], [data['ssim_vdm_ours'], data['ssim_vdm_synb0']],
            ['Ours', 'Synb0'], FOLD_COLOURS[:2], 'VDM SSIM ↑', 'SSIM')
    _violin(axes[1, 0],
            [data['mse_b0_ours'], data['mse_b0_synb0'], data['mse_b0_distorted']],
            ['Ours', 'Synb0', 'Distorted'],
            [FOLD_COLOURS[0], FOLD_COLOURS[1], FOLD_COLOURS[3]],
            'B0 MSE ↓', 'MSE (normalised)')
    _violin(axes[1, 1], [data['mae_b0_ours'], data['mae_b0_synb0']],
            ['Ours', 'Synb0'], FOLD_COLOURS[:2], 'B0 MAE ↓', 'MAE (normalised)')
    _violin(axes[1, 2], [data['ssim_b0_ours'], data['ssim_b0_synb0']],
            ['Ours', 'Synb0'], FOLD_COLOURS[:2], 'B0 SSIM ↑', 'SSIM')

    plt.tight_layout()
    path = os.path.join(out_dir, 'all_datasets_violin.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  all_datasets_violin.png saved")

# Full-volume inference dataset
class InferenceH5Dataset(Dataset):
    def __init__(self, h5_path, subject_indices):
        self.h5_path         = h5_path
        self.subject_indices = subject_indices

    def __len__(self):
        return len(self.subject_indices)

    def __getitem__(self, index):
        h5i = self.subject_indices[index]
        with h5py.File(self.h5_path, 'r') as hf:
            b0          = hf['b0_volume'][h5i].astype(np.float32)[None]
            t1          = hf['t1_volume'][h5i].astype(np.float32)[None]
            ref_b0      = hf['b0_TU_ref'][h5i].astype(np.float32)[None]
            vdm         = hf['vdm_volume'][h5i].astype(np.float32)[None]
            mask        = hf['d_t1mask'][h5i].astype(np.float32)[None]
            nond_mask   = hf['nond_t1mask'][h5i].astype(np.float32)[None]
            b0_norm     = hf['norm_b0'][h5i].astype(np.float32)[None]
            t1_norm     = hf['norm_t1'][h5i].astype(np.float32)[None]
            ref_b0_norm = hf['norm_refb0'][h5i].astype(np.float32)[None]
            subject_id  = hf['subject_ids'][h5i].decode('utf-8')
        return (torch.from_numpy(b0),      torch.from_numpy(t1),
                torch.from_numpy(ref_b0),  torch.from_numpy(vdm),
                torch.from_numpy(mask),    torch.from_numpy(nond_mask),
                subject_id,
                torch.from_numpy(b0_norm), torch.from_numpy(t1_norm),
                torch.from_numpy(ref_b0_norm))

# Checkpoint loading
def load_best_model(train_run_dir, device):
    """Load ``<train_run_dir>/checkpoints/best_model.pth`` into a ``UNetSimple`` model."""
    ckpt = os.path.join(train_run_dir, 'checkpoints', 'best_model.pth')
    if not os.path.exists(ckpt):
        ckpt_dir = os.path.dirname(ckpt)
        files = os.listdir(ckpt_dir) if os.path.isdir(ckpt_dir) else 'directory missing'
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}\nFiles present: {files}")
    model = UNetSimple(in_channels=1, out_channels=1).to(device)  # Ablation: single-channel (b0) input
    state = torch.load(ckpt, map_location=device, weights_only=True)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    elif isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    model.load_state_dict(state)
    model.eval()
    print(f"  Loaded: {ckpt}")
    return model

# Full-volume inference and evaluation
def run_inference_test(model, test_loader, device, out_dir, dataset_name, folders):
    """Full-volume inference and evaluation of one cohort against TOPUP and Synb0-DisCo.

    Synb0-DisCo field maps (Hz) are converted to VDMs (mm) with the NIMH readout time
    and PE voxel size. Missing Synb0-DisCo results are replaced by zeros in the metrics.
    """
    mi_fn = GlobalMutualInformationLoss(kernel_type='gaussian',
                                        num_bins=MI_BINS, sigma_ratio=MI_SIGMA,
                                        reduction=MI_RED)
    pat = dataset_filename_patterns(dataset_name)

    pred_dir  = os.path.join(out_dir, 'test_predictions')
    synb0_dir = os.path.join(out_dir, 'synb0_predictions')
    os.makedirs(pred_dir,  exist_ok=True)
    os.makedirs(synb0_dir, exist_ok=True)

    subject_preds = {}
    affine_cache  = {}

    model.eval()
    with torch.no_grad():
        for (b0, t1, ref_b0, ref_vdm, mask, nond_mask,
             subject_ids, b0_norm, t1_norm, _) in tqdm(test_loader,
                                                        desc=f'  [{dataset_name}]'):
            b0        = b0.to(device);      t1        = t1.to(device)
            ref_b0    = ref_b0.to(device);  ref_vdm   = ref_vdm.to(device)
            mask      = mask.to(device);    nond_mask = nond_mask.to(device)
            b0_norm   = b0_norm.to(device); t1_norm   = t1_norm.to(device)

            pred_vdm = model(b0_norm) * mask  # Ablation: b0-only network input

            def _align(src, ref, mode):
                if src.shape[-3:] == ref.shape[-3:]: return src
                if mode == 'trilinear':
                    return F.interpolate(src, size=ref.shape[-3:], mode=mode, align_corners=False)
                return F.interpolate(src, size=ref.shape[-3:], mode=mode)

            pred_vdm  = _align(pred_vdm,  ref_vdm,  'trilinear')
            mask      = _align(mask,       ref_vdm,  'nearest')
            b0        = _align(b0,         pred_vdm, 'trilinear')
            nond_mask = _align(nond_mask,  pred_vdm, 'nearest')

            corr_b0    = apply_vdm_to_volume(b0, pred_vdm, VOXEL_SIZE_Y, device)
            jac        = compute_jacobian_field(pred_vdm, VOXEL_SIZE_Y)
            final_corr = jac * corr_b0 * (nond_mask > 0.5).float()

            for i in range(b0.shape[0]):
                subj = subject_ids[i]
                if isinstance(subj, bytes): subj = subj.decode()
                if subj not in affine_cache:
                    vi = nib.load(os.path.join(folders['vdm'],
                                               pat['vdm_tmpl'].format(sid=subj)))
                    affine_cache[subj] = {'affine': vi.affine,
                                          'qform':  vi.get_qform(coded=True),
                                          'sform':  vi.get_sform(coded=True)}
                subject_preds[subj] = {
                    'pred_vdm':  pred_vdm[i].cpu().squeeze().numpy(),
                    'pred_b0':   final_corr[i].cpu().squeeze().numpy(),
                    'ref_vdm':   ref_vdm[i].cpu().squeeze().numpy(),
                    'ref_b0':    ref_b0[i].cpu().squeeze().numpy(),
                    'orig_b0':   b0[i].cpu().squeeze().numpy(),
                    'mask':      mask[i].cpu().squeeze().numpy(),
                    'nond_mask': nond_mask[i].cpu().squeeze().numpy(),
                    't1':        t1[i].cpu().squeeze().numpy(),
                }

    synb0_cache = {}
    for subj, preds in subject_preds.items():
        sf = os.path.join(folders['synb0'], f'sub-{subj}', 'synb0_topup_FM_Hz.nii.gz')
        if not os.path.exists(sf):
            print(f"  [WARNING] No synb0 for {subj}"); synb0_cache[subj] = None; continue
        fm = nib.load(sf).get_fdata().astype(np.float32)
        fm = np.rot90(fm, k=-3, axes=(0, 1)).copy()
        fm = np.ascontiguousarray(np.transpose(fm, (2, 0, 1)))
        if fm.shape != preds['mask'].shape:
            print(f"  [WARNING] synb0 shape mismatch {subj}"); synb0_cache[subj] = None; continue
        fm    *= preds['mask']
        vdm_mm = fm * READ_OUT_TIME * VOXEL_SIZE_Y
        svdm   = torch.from_numpy(vdm_mm[None, None]).float().to(device)
        sb0c   = torch.from_numpy(preds['orig_b0'][None, None]).float().to(device)
        sb0    = apply_vdm_to_volume(sb0c, svdm, VOXEL_SIZE_Y, device)
        sjac   = compute_jacobian_field(svdm, VOXEL_SIZE_Y)
        fsyn   = (sjac * sb0).cpu().squeeze().numpy() * preds['nond_mask']
        synb0_cache[subj] = {'b0': fsyn, 'vdm': vdm_mm}

    for subj, preds in subject_preds.items():
        geom = affine_cache[subj]
        for tag, vol in [('predicted_vdm', preds['pred_vdm']),
                         ('b0_corrected',  preds['pred_b0'])]:
            ni = nib.Nifti1Image(_to_nifti_vol(vol), geom['affine'])
            _apply_geometry(ni, geom)
            nib.save(ni, os.path.join(pred_dir, f'sub_{subj}_{tag}.nii.gz'))

    for subj in subject_preds:
        syn = synb0_cache.get(subj)
        if syn is None: continue
        geom = affine_cache[subj]
        for tag, vol in [('synb0_b0', syn['b0']), ('synb0_vdm', syn['vdm'])]:
            ni = nib.Nifti1Image(_to_nifti_vol(vol), geom['affine'])
            _apply_geometry(ni, geom)
            nib.save(ni, os.path.join(synb0_dir, f'sub_{subj}_{tag}.nii.gz'))

    save_difference_niftis(subject_preds, synb0_cache, affine_cache, out_dir, dataset_name)

    rows = []
    for subj, preds in subject_preds.items():
        syn  = synb0_cache.get(subj)
        sb0  = syn['b0']  if syn else np.zeros_like(preds['pred_b0'])
        svdm = syn['vdm'] if syn else np.zeros_like(preds['pred_vdm'])

        nd_mask    = preds['nond_mask']
        d_mask     = preds['mask']
        ref_b0_n   = normalize_for_eval(preds['ref_b0'],  nd_mask)
        pred_b0_n  = normalize_for_eval(preds['pred_b0'], nd_mask)
        synb0_b0_n = normalize_for_eval(sb0,              nd_mask)
        orig_b0_n  = normalize_for_eval(preds['orig_b0'], nd_mask)

        mse_vdm       = compute_masked_mse_vdm_infer(preds['ref_vdm'], preds['pred_vdm'], d_mask)
        mse_synb0_vdm = compute_masked_mse_vdm_infer(preds['ref_vdm'], svdm,              d_mask)
        mse_b0        = compute_masked_mse_normalized(ref_b0_n, pred_b0_n,  nd_mask)
        mse_dist      = compute_masked_mse_normalized(ref_b0_n, orig_b0_n,  nd_mask)
        mse_synb0_b0  = compute_masked_mse_normalized(ref_b0_n, synb0_b0_n, nd_mask)

        mae_vdm       = compute_masked_mae_vdm(preds['ref_vdm'], preds['pred_vdm'], d_mask)
        mae_synb0_vdm = compute_masked_mae_vdm(preds['ref_vdm'], svdm,              d_mask)
        mae_b0        = compute_masked_mae_normalized(ref_b0_n, pred_b0_n,  nd_mask)
        mae_synb0_b0  = compute_masked_mae_normalized(ref_b0_n, synb0_b0_n, nd_mask)

        ssim_vdm       = compute_ssim_vdm(preds['ref_vdm'], preds['pred_vdm'], d_mask)
        ssim_synb0_vdm = compute_ssim_vdm(preds['ref_vdm'], svdm,              d_mask)
        ssim_b0        = compute_ssim_b0(preds['ref_b0'], preds['pred_b0'],    nd_mask)
        ssim_synb0_b0  = compute_ssim_b0(preds['ref_b0'], sb0,                nd_mask)

        mi_b0_ours  = mi_value_on_masked_voxels(preds['ref_b0'], preds['pred_b0'], mi_fn, nd_mask)
        mi_b0_synb0 = mi_value_on_masked_voxels(preds['ref_b0'], sb0,              mi_fn, nd_mask)
        mi_b0_dist  = mi_value_on_masked_voxels(preds['ref_b0'], preds['orig_b0'], mi_fn, nd_mask)
        mi_t1_topup = mi_value_on_masked_voxels(preds['t1'],     preds['ref_b0'],  mi_fn, nd_mask)
        mi_t1_ours  = mi_value_on_masked_voxels(preds['t1'],     preds['pred_b0'], mi_fn, nd_mask)
        mi_t1_synb0 = mi_value_on_masked_voxels(preds['t1'],     sb0,              mi_fn, nd_mask)
        mi_t1_orig  = mi_value_on_masked_voxels(preds['t1'],     preds['orig_b0'], mi_fn, nd_mask)

        pct_vdm      = compute_masked_percentage_diff(preds['ref_vdm'], preds['pred_vdm'], d_mask)
        pct_b0       = compute_masked_percentage_diff(ref_b0_n, pred_b0_n,  nd_mask)
        pct_synb0_b0 = compute_masked_percentage_diff(ref_b0_n, synb0_b0_n, nd_mask)
        pct_dist     = compute_masked_percentage_diff(ref_b0_n, orig_b0_n,  nd_mask)

        rows.append({
            'subject':          subj,
            'mse_vdm_ours':     mse_vdm,     'mse_vdm_synb0':    mse_synb0_vdm,
            'mae_vdm_ours':     mae_vdm,     'mae_vdm_synb0':    mae_synb0_vdm,
            'ssim_vdm_ours':    ssim_vdm,    'ssim_vdm_synb0':   ssim_synb0_vdm,
            'mse_b0_ours':      mse_b0,      'mse_b0_synb0':     mse_synb0_b0,
            'mse_b0_distorted': mse_dist,
            'mae_b0_ours':      mae_b0,      'mae_b0_synb0':     mae_synb0_b0,
            'ssim_b0_ours':     ssim_b0,     'ssim_b0_synb0':    ssim_synb0_b0,
            'mi_b0_ours':       mi_b0_ours,  'mi_b0_synb0':      mi_b0_synb0,
            'mi_b0_distorted':  mi_b0_dist,
            'mi_t1_topup':      mi_t1_topup, 'mi_t1_ours':       mi_t1_ours,
            'mi_t1_synb0':      mi_t1_synb0, 'mi_t1_orig':       mi_t1_orig,
            'pct_vdm_ours':     pct_vdm,     'pct_b0_ours':      pct_b0,
            'pct_b0_synb0':     pct_synb0_b0,'pct_b0_distorted': pct_dist,
        })

    df_csv = pd.DataFrame([{k: r[k] for k in CSV_COLS} for r in rows])
    df_csv.loc['mean'] = df_csv.select_dtypes(np.number).mean()
    df_csv.loc['std']  = df_csv.select_dtypes(np.number).std()
    float_cols = df_csv.select_dtypes(np.number).columns
    df_csv[float_cols] = df_csv[float_cols].round(DP)
    csv_path = os.path.join(out_dir, f'test_metrics_{dataset_name}.csv')
    df_csv.to_csv(csv_path, float_format=f'%.{DP}f')
    print(f"    CSV saved  ({csv_path})")

    subject_ids_list      = [r['subject']          for r in rows]
    subject_mse_vdm       = [r['mse_vdm_ours']     for r in rows]
    subject_mse_b0        = [r['mse_b0_ours']       for r in rows]
    subject_mse_synb0     = [r['mse_b0_synb0']      for r in rows]
    subject_mse_dist      = [r['mse_b0_distorted']  for r in rows]
    subject_mse_synb0_vdm = [r['mse_vdm_synb0']    for r in rows]
    subject_mae_vdm       = [r['mae_vdm_ours']      for r in rows]
    subject_mae_synb0_vdm = [r['mae_vdm_synb0']     for r in rows]
    subject_mae_b0        = [r['mae_b0_ours']        for r in rows]
    subject_mae_synb0_b0  = [r['mae_b0_synb0']      for r in rows]
    subject_ssim_vdm      = [r['ssim_vdm_ours']     for r in rows]
    subject_ssim_synb0_vdm= [r['ssim_vdm_synb0']   for r in rows]
    subject_ssim_b0       = [r['ssim_b0_ours']       for r in rows]
    subject_ssim_synb0_b0 = [r['ssim_b0_synb0']     for r in rows]
    subject_mi_b0         = [r['mi_b0_ours']         for r in rows]
    subject_mi_synb0      = [r['mi_b0_synb0']        for r in rows]
    subject_mi_dist       = [r['mi_b0_distorted']    for r in rows]
    subject_mi_t1_topup   = [r['mi_t1_topup']        for r in rows]
    subject_mi_t1_ours    = [r['mi_t1_ours']         for r in rows]
    subject_mi_t1_synb0   = [r['mi_t1_synb0']        for r in rows]
    subject_pctdiff_vdm   = [r['pct_vdm_ours']      for r in rows]
    subject_pctdiff_b0    = [r['pct_b0_ours']        for r in rows]
    subject_pctdiff_synb0 = [r['pct_b0_synb0']      for r in rows]
    subject_pctdiff_dist  = [r['pct_b0_distorted']  for r in rows]

    subject_mean_ref_vdm  = [compute_masked_mean(subject_preds[s]['ref_vdm'],  subject_preds[s]['mask'])      for s in subject_ids_list]
    subject_mean_pred_vdm = [compute_masked_mean(subject_preds[s]['pred_vdm'], subject_preds[s]['mask'])      for s in subject_ids_list]
    subject_mean_ref_b0   = [compute_masked_mean(subject_preds[s]['ref_b0'],   subject_preds[s]['nond_mask']) for s in subject_ids_list]
    subject_mean_pred_b0  = [compute_masked_mean(subject_preds[s]['pred_b0'],  subject_preds[s]['nond_mask']) for s in subject_ids_list]

    subject_pctdiff_synb0_vdm = [
        compute_masked_percentage_diff(
            subject_preds[s]['ref_vdm'],
            synb0_cache[s]['vdm'] if synb0_cache.get(s) else np.zeros_like(subject_preds[s]['ref_vdm']),
            subject_preds[s]['mask'])
        for s in subject_ids_list]

    save_metrics_summary(
        subject_ids_list,
        subject_mse_vdm, subject_mse_b0,
        [], subject_mi_b0,
        subject_mse_synb0, subject_mi_synb0,
        subject_mse_dist,  subject_mi_dist,
        float(np.mean(subject_mse_vdm)),   float(np.mean(subject_mse_b0)),
        float(np.nanmean(subject_mi_b0)),
        float(np.mean(subject_mse_synb0)), float(np.nanmean(subject_mi_synb0)),
        float(np.mean(subject_mse_dist)),  float(np.nanmean(subject_mi_dist)),
        subject_mean_ref_vdm,  subject_mean_pred_vdm,
        subject_mean_ref_b0,   subject_mean_pred_b0,
        subject_pctdiff_vdm, subject_pctdiff_synb0_vdm, subject_pctdiff_b0,
        subject_pctdiff_synb0, subject_pctdiff_dist,
        output_file=os.path.join(out_dir,
                                 f'test_subject_metrics_summary_{dataset_name}.txt'))

    save_rmse_comparison(subject_mse_vdm, subject_mse_synb0_vdm,
                         subject_mse_b0,  subject_mse_synb0, out_dir)

    plot_and_save_mse_comparison(subject_mse_synb0_vdm, subject_mse_vdm,
                                 subject_mse_synb0,     subject_mse_b0, out_dir)

    plot_and_save_mae_comparison(subject_mae_synb0_vdm, subject_mae_vdm,
                                 subject_mae_synb0_b0,  subject_mae_b0, out_dir)

    plot_and_save_ssim_comparison(subject_ssim_synb0_vdm, subject_ssim_vdm,
                                  subject_ssim_synb0_b0,  subject_ssim_b0, out_dir)

    plot_and_save_mi_comparison(subject_mi_t1_topup, subject_mi_t1_synb0,
                                subject_mi_t1_ours, out_dir)

    plot_and_save_vdm_histogram(subject_preds, synb0_cache, out_dir, dataset_name)

    save_stat_report(rows, dataset_name, out_dir)

    return df_csv, rows

# Main workflow: train on the development cohorts and evaluate each test split
if __name__ == '__main__':
    import json

    os.makedirs(BASE_PATH,    exist_ok=True)
    os.makedirs(SHARED_H5_ROOT, exist_ok=True)
    os.makedirs(INFER_ROOT,   exist_ok=True)

    logging.basicConfig(level=logging.INFO,
                        filename=os.path.join(BASE_PATH, 'run.log'),
                        filemode='w', format='%(asctime)s %(levelname)s %(message)s')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    print(f"Device      : {device}")
    print(f"Output root : {BASE_PATH}\n")

    base_lr    = 1e-3
    num_epochs = 300

    # Step 1: HDF5 file and fixed split per cohort
    # HDF5 and split files are stored in SHARED_H5_ROOT and reused when present.
    print("===== STEP 1: Building / loading HDF5 files =====")
    h5_paths = {}
    splits   = {}
    for ds_name in DATASET_NAMES:
        h5_path    = os.path.join(SHARED_H5_ROOT, f'{ds_name}.h5')
        split_path = os.path.join(SHARED_H5_ROOT, f'{ds_name}_split.json')
        h5_paths[ds_name] = h5_path
        splits[ds_name]   = build_h5_if_needed(ds_name, h5_path, split_path)

    print("\nSplit summary (train | val | test per dataset):")
    for ds_name in DATASET_NAMES:
        sp = splits[ds_name]
        print(f"  {ds_name:12s}  train={len(sp['train'])}  "
              f"val={len(sp['val'])}  test={len(sp['test'])}")

    # Step 2: combined training and validation loaders
    # All four development cohorts contribute to the training and validation
    # loaders. Training uses only the stored training indices; validation and
    # test indices remain separate for model selection and final evaluation.
    print("\n===== STEP 2: Building all-datasets train / val loaders =====")

    run_dir = os.path.join(BASE_PATH, 'train_results')
    os.makedirs(run_dir, exist_ok=True)

    train_datasets = []
    val_datasets   = []

    for ds_name in DATASET_NAMES:
        sp  = splits[ds_name]
        h5p = h5_paths[ds_name]

        # Training set: use only the training indices from the stored split.
        all_train_indices = sp['train']

        tr_ds = AugmentedH5Dataset(
            h5p, all_train_indices,
            allowed_mix_indices=all_train_indices,
            n_augmented=3, k_chain=2, max_shift=10, augment=True,
            patch_size=(80, 64, 64), patches_per_volume=8)

        # Validation set: stored validation split (model selection and early stopping).
        va_ds = AugmentedH5Dataset(
            h5p, sp['val'],
            augment=False,
            patch_size=(80, 64, 64),
            patches_per_volume=8)

        train_datasets.append(tr_ds)
        val_datasets.append(va_ds)

    combined_train = ConcatDataset(train_datasets)
    combined_val   = ConcatDataset(val_datasets)

    train_loader = DataLoader(combined_train, batch_size=2, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(combined_val,   batch_size=2, shuffle=False,
                              num_workers=4, pin_memory=True)

    print(f"  Total train items  : {len(combined_train)}")
    print(f"  Total val   items  : {len(combined_val)}")

    subject_list_data = {
        'train_sources': {ds: splits[ds]['train_sids']
                          for ds in DATASET_NAMES},
        'val_sources':   {ds: splits[ds]['val_sids']
                          for ds in DATASET_NAMES},
        'test_sources':  {ds: splits[ds]['test_sids']
                          for ds in DATASET_NAMES},
    }
    with open(os.path.join(run_dir, 'subject_lists.json'), 'w') as f:
        json.dump(subject_list_data, f, indent=2)

    print("\n  Subject split (all-datasets mode):")
    for ds in DATASET_NAMES:
        sp = splits[ds]
        tr_sids = sp['train_sids']
        print(f"    TRAIN {ds} ({len(tr_sids)}): {tr_sids}")
        print(f"    VAL   {ds} ({len(sp['val_sids'])}): {sp['val_sids']}")
        print(f"    TEST  {ds} ({len(sp['test_sids'])}): {sp['test_sids']}")

    # Step 3: training
    print("\n===== STEP 3: Training all-datasets model =====")
    model = UNetSimple(in_channels=1, out_channels=1).to(device)  # Ablation: single-channel (b0) input
    model, epochs_trained = train_model(
        model, train_loader, val_loader,
        num_epochs, device, base_lr, run_dir)
    print(f"  Training complete: {epochs_trained}/{num_epochs} epochs"
          f"{'  (early stop)' if epochs_trained < num_epochs else ''}")

    for ds_name in DATASET_NAMES:
        sp_v  = splits[ds_name]
        h5p_v = h5_paths[ds_name]
        v_ds  = AugmentedH5Dataset(h5p_v, sp_v['val'], augment=False)
        v_ldr = DataLoader(v_ds, batch_size=1, shuffle=False,
                           num_workers=2, pin_memory=True)
        vdm_dir = os.path.join(run_dir, 'validation_prediction_nifti', ds_name, 'val_vdm')
        b0_dir  = os.path.join(run_dir, 'validation_prediction_nifti', ds_name, 'val_b0')
        save_predictions_nifti(model, v_ldr, device, vdm_dir, b0_dir,
                               dataset_folders(ds_name),
                               dataset_filename_patterns(ds_name))
        print(f"  Val NIfTIs saved for {ds_name}")

    del model
    torch.cuda.empty_cache()

    # Step 4: test-set inference with the best checkpoint
    # Test subjects belong to the development cohorts but were held out from
    # training and model selection.
    print("\n===== STEP 4: Inference on test splits =====")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = load_best_model(run_dir, device)

    all_test_results = {}
    all_subject_rows = []
    error_log_path   = os.path.join(INFER_ROOT, 'inference_errors.txt')

    for ds_name in DATASET_NAMES:
        print(f"\n{'─'*60}")
        print(f"  Testing on [{ds_name}]")

        ds_out_dir = os.path.join(INFER_ROOT, f'test_on_{ds_name}')
        os.makedirs(ds_out_dir, exist_ok=True)

        try:
            ds_obj = InferenceH5Dataset(h5_paths[ds_name], splits[ds_name]['test'])
            ds_ldr = DataLoader(ds_obj, batch_size=1, shuffle=False, num_workers=2)
            print(f"    Subjects : {len(ds_obj)}")

            result_df, subject_rows = run_inference_test(
                model, ds_ldr, device,
                ds_out_dir, ds_name, dataset_folders(ds_name))

            all_test_results[ds_name] = result_df
            all_subject_rows.extend(subject_rows)

        except Exception:
            tb_str = traceback.format_exc()
            print(f"\n    *** FAILED [{ds_name}] ***\n{tb_str}")
            with open(error_log_path, 'a') as ef:
                ef.write(f"TEST [{ds_name}]:\n{tb_str}\n{'='*70}\n")
            continue

    del model
    torch.cuda.empty_cache()

    if not all_test_results:
        raise RuntimeError(f"All dataset tests failed. See: {error_log_path}")

    # Step 5: cohort summary table
    print("\n===== STEP 5: Aggregating results =====")
    summary_rows = []
    for ds_name, df in all_test_results.items():
        mean_row = (df.select_dtypes(np.number)
                      .drop(index=['mean', 'std'], errors='ignore')
                      .mean())
        mean_row.name = ds_name
        summary_rows.append(mean_row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.loc['overall_mean'] = summary_df.select_dtypes(np.number).mean()
    summary_df.loc['overall_std']  = summary_df.select_dtypes(np.number).std()

    csv_path = os.path.join(INFER_ROOT, 'all_datasets_summary.csv')
    summary_df.to_csv(csv_path, float_format=f'%.{DP}f')
    print(f"\n  Summary CSV saved  ({csv_path})")
    print(summary_df.round(DP).to_string())

    # Step 6: summary figures
    print("\n===== STEP 6: Saving global figures =====")

    plot_cross_dataset_grouped_bars(summary_df, INFER_ROOT)

    if all_subject_rows:
        plot_violin_all_subjects(all_subject_rows, INFER_ROOT)
        plot_cross_dataset_boxplot(all_subject_rows, INFER_ROOT)
        plot_cross_dataset_boxviolin(all_subject_rows, INFER_ROOT)
    else:
        print("  No subject rows collected — skipping violin/box plots.")

    print(f"\n===== Done =====\nAll outputs in: {BASE_PATH}")
