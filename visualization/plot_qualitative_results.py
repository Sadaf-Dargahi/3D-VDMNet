#!/usr/bin/env python3
"""Create a publication-ready qualitative B0/VDM comparison figure."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "qualitative-results-matplotlib")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy import ndimage

@dataclass(frozen=True)
class DatasetSpec:
    key: str
    label: str
    split: str
    source_dir: Path
    inference_dir: Path
    candidates: Tuple[str, ...]
    t1_template: str
    distorted_template: str
    topup_b0_template: str
    topup_vdm_template: str

@dataclass
class Case:
    spec: DatasetSpec
    subject: str
    images: Dict[str, np.ndarray]
    # Distorted-space mask used by the saved VDMs and VDM evaluation.
    mask: np.ndarray
    # Undistorted-space mask used for the corrected b0 evaluation (TOPUP, Synb0-DisCo, 3D-VDMNet).
    b0_mask: np.ndarray
    zooms: Tuple[float, float, float]
    shape: Tuple[int, int, int]
    paths: Dict[str, Path]
    resampled: Dict[str, bool]
    view: str = ""
    axis: int = -1
    slice_index: int = -1
    selection_score: float = float("nan")
    improvement_roi: Optional[Dict[str, float]] = None

VIEW_AXES = {"sagittal": 0, "axial": 2}
DEFAULT_VIEWS = {
    "NIMH": "axial",
    "hearingloss": "sagittal",
    "twins": "axial",
    "upperlimb": "sagittal",
    "CS-DSI": "sagittal",
    "age-ility": "axial",
    "MASSIVE": "axial",
}
# Replace the participant placeholders with subjects from your data.
# MASSIVE values are session numbers of its single participant.
DEFAULT_SUBJECT_OVERRIDES = {
    "hearingloss": "HEARINGLOSS_SUBJECT_ID_2",
    "twins": "QTAB_SUBJECT_ID_2",
    "age-ility": "AGEILITY_SUBJECT_ID_1",
}
DEFAULT_SLICE_OVERRIDES: Dict[str, int] = {
    "hearingloss": 61,
    "twins": 34,
    "age-ility": 38,
}
IMAGE_KEYS = (
    "t1",
    "distorted_b0",
    "synb0_b0",
    "topup_b0",
    "ours_b0",
    "synb0_vdm",
    "topup_vdm",
    "ours_vdm",
)
COLUMN_TITLES = (
    "T1w",
    "Distorted b0",
    "Synb0",
    "TOPUP",
    "3D-VDMNet",
)

def build_specs(repo_root: Path, project_root: Path) -> Tuple[DatasetSpec, ...]:
    train_root = project_root / "train_data"
    external_root = project_root / "external_data"

    return (
        DatasetSpec(
            key="NIMH", label="NIMH", split="Internal",
            source_dir=train_root / "NIMH",
            inference_dir=repo_root / "indomain_inference" / "test_on_NIMH",
            candidates=("NIMH_SUBJECT_ID_1", "NIMH_SUBJECT_ID_2"),
            t1_template="AP_sub-{sid}_T1_masked.nii.gz",
            distorted_template="AP_sub-{sid}_b0_masked.nii.gz",
            topup_b0_template="Intensity_geometric_sub-{sid}_AP_corrected_allvolumes.nii.gz",
            topup_vdm_template="sub-{sid}_VDM.nii.gz",
        ),
        DatasetSpec(
            key="hearingloss", label="Hearing loss", split="Internal",
            source_dir=train_root / "hearingloss",
            inference_dir=repo_root / "indomain_inference" / "test_on_hearingloss",
            candidates=("HEARINGLOSS_SUBJECT_ID_1", "HEARINGLOSS_SUBJECT_ID_2"),
            t1_template="AP_sub-{sid}_T1_masked.nii.gz",
            distorted_template="AP_sub-{sid}_b0_masked.nii.gz",
            topup_b0_template="Intensity_geometric_sub-{sid}_hearingloss_TU_AP_corrected.nii.gz",
            topup_vdm_template="sub-{sid}_hearingloss_TU_VDM.nii.gz",
        ),
        DatasetSpec(
            key="twins", label="QTAB", split="Internal",
            source_dir=train_root / "twins",
            inference_dir=repo_root / "indomain_inference" / "test_on_twins",
            candidates=("QTAB_SUBJECT_ID_1", "QTAB_SUBJECT_ID_2"),
            t1_template="AP_sub-{sid}_T1_masked.nii.gz",
            distorted_template="AP_sub-{sid}_b0_masked.nii.gz",
            topup_b0_template="Intensity_geometric_sub-{sid}_twins_TU_AP_corrected.nii.gz",
            topup_vdm_template="sub-{sid}_twins_TU_VDM.nii.gz",
        ),
        DatasetSpec(
            key="upperlimb", label="Upper limb", split="Internal",
            source_dir=train_root / "upperlimb",
            inference_dir=repo_root / "indomain_inference" / "test_on_upperlimb",
            candidates=("UPPERLIMB_SUBJECT_ID_1", "UPPERLIMB_SUBJECT_ID_2"),
            t1_template="AP_sub-{sid}_T1_masked.nii.gz",
            distorted_template="AP_sub-{sid}_b0_masked.nii.gz",
            topup_b0_template="Intensity_geometric_sub-{sid}_upperlimb_TU_AP_corrected.nii.gz",
            topup_vdm_template="sub-{sid}_upperlimb_TU_VDM.nii.gz",
        ),
        DatasetSpec(
            key="CS-DSI", label="CS-DSI", split="External",
            source_dir=external_root / "CS-DSI",
            inference_dir=repo_root / "external_inference" / "CS-DSI" / "inference_csdsi",
            candidates=("CSDSI_SUBJECT_ID_1", "CSDSI_SUBJECT_ID_2", "CSDSI_SUBJECT_ID_3"),
            t1_template="AP_sub-{sid}_T1_masked.nii.gz",
            distorted_template="AP_sub-{sid}_b0_masked.nii.gz",
            topup_b0_template="Intensity_geometric_sub-{sid}_AP_corrected.nii.gz",
            topup_vdm_template="sub-{sid}_VDM.nii.gz",
        ),
        DatasetSpec(
            key="age-ility", label="Age-ility", split="External",
            source_dir=external_root / "age-ility",
            inference_dir=repo_root / "external_inference" / "age-ility" / "inference_ageility",
            candidates=("AGEILITY_SUBJECT_ID_1", "AGEILITY_SUBJECT_ID_2", "AGEILITY_SUBJECT_ID_3"),
            t1_template="AP_{sid}_T1_masked.nii.gz",
            distorted_template="AP_{sid}_b0_masked.nii.gz",
            topup_b0_template="Intensity_geometric_{sid}_ageility_TU_AP_corrected.nii.gz",
            topup_vdm_template="{sid}_ageility_TU_VDM.nii.gz",
        ),
        DatasetSpec(
            key="MASSIVE", label="MASSIVE", split="External",
            source_dir=external_root / "MASSIVE",
            inference_dir=repo_root / "external_inference" / "MASSIVE" / "inference_massive",
            candidates=("2", "16"),
            t1_template="AP_ses_{sid}_T1_masked.nii.gz",
            distorted_template="AP_ses_{sid}_b0_masked.nii.gz",
            topup_b0_template="Intensity_geometric_ses_{sid}_MASSIVE_TU_AP_corrected.nii.gz",
            topup_vdm_template="ses_{sid}_MASSIVE_TU_VDM.nii.gz",
        ),
    )

def case_paths(spec: DatasetSpec, sid: str) -> Dict[str, Path]:
    preprocessing = spec.source_dir / "data_preprocessing_AP"
    topup = spec.source_dir / "TOPUP" / "TOPUP_VDM_B0"
    t1_name = spec.t1_template.format(sid=sid)
    distorted_mask_name = t1_name.replace("T1_masked", "d_t1mask_b0space_t1fs")
    nondistorted_mask_name = t1_name.replace("T1_masked", "t1mask_b0space_t1fs")
    return {
        "t1": preprocessing / "T1_masked" / t1_name,
        "distorted_b0": (
            preprocessing / "b0_masked" / spec.distorted_template.format(sid=sid)
        ),
        "synb0_b0": spec.inference_dir / "synb0_predictions" / f"sub_{sid}_synb0_b0.nii.gz",
        "topup_b0": (
            topup / "TOPUP_intensity_correction" / spec.topup_b0_template.format(sid=sid)
        ),
        "ours_b0": spec.inference_dir / "test_predictions" / f"sub_{sid}_b0_corrected.nii.gz",
        "synb0_vdm": spec.inference_dir / "synb0_predictions" / f"sub_{sid}_synb0_vdm.nii.gz",
        "topup_vdm": topup / "VDM" / spec.topup_vdm_template.format(sid=sid),
        "ours_vdm": spec.inference_dir / "test_predictions" / f"sub_{sid}_predicted_vdm.nii.gz",
        "distorted_mask": (
            preprocessing / "d_t1mask_b0space_t1fs" / distorted_mask_name
        ),
        "nondistorted_mask": (
            preprocessing / "t1mask_b0space_t1fs" / nondistorted_mask_name
        ),
    }

def load_3d_canonical(path: Path) -> nib.Nifti1Image:
    """Load one 3-D volume and reorient its array/affine to closest RAS+."""
    if not path.is_file():
        raise FileNotFoundError(path)
    img = nib.load(str(path))
    if len(img.shape) < 3:
        raise ValueError(f"Expected a 3-D/4-D NIfTI, got {img.shape}: {path}")

    # TOPUP NIMH files contain all diffusion volumes; B0 is volume 0.
    if len(img.shape) > 3:
        selection = (slice(None), slice(None), slice(None)) + (0,) * (len(img.shape) - 3)
        data = np.asarray(img.dataobj[selection], dtype=np.float32)
        img = nib.Nifti1Image(data, img.affine)

    canonical = nib.as_closest_canonical(img)
    data = np.asarray(canonical.dataobj, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(f"Could not reduce NIfTI to 3-D, got {data.shape}: {path}")
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return nib.Nifti1Image(data, canonical.affine)

def same_grid(a: nib.Nifti1Image, b: nib.Nifti1Image) -> bool:
    return a.shape == b.shape and np.allclose(a.affine, b.affine, atol=1e-3, rtol=1e-5)

def resample_array(
    img: nib.Nifti1Image, target: nib.Nifti1Image, order: int = 1
) -> Tuple[np.ndarray, bool]:
    changed = not same_grid(img, target)
    if changed:
        img = resample_from_to(img, (target.shape, target.affine), order=order)
    data = np.asarray(img.dataobj, dtype=np.float32)
    return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0), changed

def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(mask)
    if count == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))

def brain_mask(distorted: np.ndarray) -> np.ndarray:
    """Brain mask from the distorted b0 for display cropping."""
    finite_abs = np.abs(distorted[np.isfinite(distorted)])
    nonzero = finite_abs[finite_abs > 0]
    if nonzero.size == 0:
        raise ValueError("Distorted B0 is empty")
    threshold = max(float(np.percentile(nonzero, 1.0)) * 0.05, 1e-7)
    mask = np.abs(distorted) > threshold
    mask = largest_component(mask)
    mask = ndimage.binary_closing(mask, iterations=1)
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_dilation(mask, iterations=1)
    fraction = float(mask.mean())
    if not 0.005 <= fraction <= 0.75:
        raise ValueError(f"Implausible B0 brain-mask fraction: {fraction:.4f}")
    return mask.astype(bool)

def nonzero_coverage(image: np.ndarray, mask: np.ndarray) -> float:
    values = np.abs(image[mask])
    if values.size == 0:
        return 0.0
    scale = max(float(np.percentile(values, 99.0)), 1e-7)
    return float(np.mean(values > scale * 1e-5))

def prepare_case(spec: DatasetSpec, sid: str) -> Case:
    paths = case_paths(spec, sid)
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing inputs:\n  " + "\n  ".join(missing))

    loaded = {key: load_3d_canonical(path) for key, path in paths.items()}
    target = loaded["distorted_b0"]
    arrays: Dict[str, np.ndarray] = {}
    resampled: Dict[str, bool] = {}
    for key in IMAGE_KEYS:
        arrays[key], resampled[key] = resample_array(loaded[key], target, order=1)

    distorted_mask_array, resampled["distorted_mask"] = resample_array(
        loaded["distorted_mask"], target, order=0
    )
    nondistorted_mask_array, resampled["nondistorted_mask"] = resample_array(
        loaded["nondistorted_mask"], target, order=0
    )
    mask = distorted_mask_array > 0.5
    b0_mask = nondistorted_mask_array > 0.5
    for name, candidate_mask in (("distorted", mask), ("nondistorted", b0_mask)):
        fraction = float(candidate_mask.mean())
        if not 0.005 <= fraction <= 0.75:
            raise ValueError(
                f"{spec.key} {sid}: implausible {name}-mask fraction {fraction:.4f}"
            )

    # Abort plotting when mask coverage is insufficient to avoid potentially
    # misleading visualizations.
    support_by_image = {
        "t1": mask,
        "distorted_b0": mask,
        "synb0_b0": b0_mask,
        "topup_b0": b0_mask,
        "ours_b0": b0_mask,
    }
    for key, support in support_by_image.items():
        coverage = nonzero_coverage(arrays[key], support)
        if coverage < 0.60:
            raise ValueError(
                f"{spec.key} {sid}: {key} covers only {coverage:.1%} of the "
                "expected evaluation mask after physical-space alignment"
            )

    zooms = tuple(float(v) for v in target.header.get_zooms()[:3])
    return Case(
        spec=spec,
        subject=sid,
        images=arrays,
        mask=mask,
        b0_mask=b0_mask,
        zooms=zooms,
        shape=tuple(int(v) for v in target.shape),
        paths=paths,
        resampled=resampled,
    )

def robust_normalize(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Scale an image to [0, 1] between the 1st and 99.5th percentiles inside a mask."""
    values = image[mask & np.isfinite(image)]
    if values.size < 20:
        raise ValueError("Too few foreground values for display normalization")
    lo, hi = np.percentile(values, (1.0, 99.5))
    if not np.isfinite(lo + hi) or hi <= lo:
        lo = float(np.min(values))
        hi = float(np.max(values))
    scale = max(float(hi - lo), 1e-7)
    return np.clip((image - float(lo)) / scale, 0.0, 1.0)

def masked_min_max(
    image: np.ndarray, mask: np.ndarray, description: str
) -> Tuple[float, float]:
    """Return the exact finite masked minimum and maximum for display."""
    values = image[mask & np.isfinite(image)]
    if values.size < 20:
        raise ValueError(f"Too few foreground values for {description}")
    lo = float(np.min(values))
    hi = float(np.max(values))
    if not np.isfinite(lo + hi) or hi <= lo:
        raise ValueError(f"Invalid {description} limits: {lo}, {hi}")
    return lo, hi

def topup_display_limits(case: Case) -> Dict[str, Tuple[float, float]]:
    """Use this subject's TOPUP outputs as the B0 and VDM display references."""
    return {
        "b0": masked_min_max(
            case.images["topup_b0"], case.b0_mask,
            f"{case.spec.key} {case.subject} TOPUP B0",
        ),
        "vdm": masked_min_max(
            case.images["topup_vdm"], case.mask,
            f"{case.spec.key} {case.subject} TOPUP VDM",
        ),
    }

def normalize_to_limits(
    image: np.ndarray, limits: Tuple[float, float]
) -> np.ndarray:
    """Normalize only for ROI calculations; rendered B0 panels remain raw."""
    lo, hi = limits
    return np.clip((image - lo) / (hi - lo), 0.0, 1.0)

def slice_array(array: np.ndarray, axis: int, index: int) -> np.ndarray:
    """Extract and rotate so RAS+ volumes display in neurological convention."""
    return np.rot90(np.take(array, index, axis=axis))

def candidate_slice_features(case: Case) -> List[MutableMapping[str, float]]:
    """Compute method-independent features for candidate axial/sagittal slices."""
    distorted = robust_normalize(case.images["distorted_b0"], case.mask)
    topup = robust_normalize(case.images["topup_b0"], case.b0_mask)
    correction = np.abs(distorted - topup)
    displacement = np.abs(case.images["topup_vdm"])
    records: List[MutableMapping[str, float]] = []

    for view, axis in VIEW_AXES.items():
        reduce_axes = tuple(i for i in range(3) if i != axis)
        # Slice choice focuses on the brain support shared by all corrected B0
        # panels; TOPUP VDM provides the method-independent distortion signal.
        areas = np.sum(case.b0_mask, axis=reduce_axes).astype(float)
        if areas.max(initial=0.0) <= 0:
            continue
        eligible = np.flatnonzero(areas >= 0.42 * areas.max())
        if eligible.size == 0:
            continue
        first, last = int(eligible[0]), int(eligible[-1])
        centre = 0.5 * (first + last)
        half_span = max(0.5 * (last - first), 1.0)

        for index in eligible:
            centrality = float(max(0.0, 1.0 - abs(index - centre) / half_span))
            # Exclude inferior/superior and far-lateral slices. This retains the
            # central 40% of the brain extent, where anatomy and susceptibility
            # correction can be compared more clearly.
            if centrality < 0.60:
                continue
            slicemask = np.take(case.b0_mask, int(index), axis=axis)
            if int(slicemask.sum()) < 100:
                continue
            disp_slice = np.take(displacement, int(index), axis=axis)[slicemask]
            corr_slice = np.take(correction, int(index), axis=axis)[slicemask]
            records.append({
                "subject": case.subject,
                "view": view,
                "axis": float(axis),
                "index": float(index),
                "displacement": float(np.percentile(disp_slice, 75.0)),
                "correction": float(np.percentile(corr_slice, 75.0)),
                "area": float(areas[index] / areas.max()),
                "centrality": centrality,
            })
    return records

def select_case_and_slice(
    cases: Sequence[Case], forced_view: Optional[str], forced_slice: Optional[int]
) -> Case:
    """Select subject and slice from TOPUP VDM magnitude, distorted-to-TOPUP b0 change,
    brain area, and centrality; the 3D-VDMNet and Synb0-DisCo outputs are not used.
    """
    if not cases:
        raise ValueError("No candidate cases")

    records: List[MutableMapping[str, float]] = []
    for case in cases:
        records.extend(candidate_slice_features(case))
    if forced_view is not None:
        records = [r for r in records if r["view"] == forced_view]
    if not records:
        raise ValueError("No valid slices after applying view constraint")

    disp_denom = max(float(np.percentile([r["displacement"] for r in records], 95)), 1e-7)
    corr_denom = max(float(np.percentile([r["correction"] for r in records], 95)), 1e-7)
    for record in records:
        record["score"] = (
            0.45 * min(record["displacement"] / disp_denom, 1.5)
            + 0.35 * min(record["correction"] / corr_denom, 1.5)
            + 0.15 * record["area"]
            + 0.05 * record["centrality"]
        )

    if forced_slice is not None:
        subject_set = {case.subject for case in cases}
        records = [
            r for r in records
            if int(r["index"]) == forced_slice and r["subject"] in subject_set
        ]
        if not records:
            shape_text = ", ".join(f"{c.subject}: {c.shape}" for c in cases)
            raise ValueError(
                f"Requested slice {forced_slice} is not a valid brain slice ({shape_text})"
            )

    best = max(records, key=lambda r: (r["score"], r["subject"], r["view"], r["index"]))
    chosen = next(case for case in cases if case.subject == best["subject"])
    chosen.view = str(best["view"])
    chosen.axis = int(best["axis"])
    chosen.slice_index = int(best["index"])
    chosen.selection_score = float(best["score"])
    return chosen

def parse_overrides(
    values: Iterable[str], specs: Sequence[DatasetSpec], kind: str
) -> Dict[str, str]:
    aliases = {spec.key.lower(): spec.key for spec in specs}
    aliases.update({spec.label.lower(): spec.key for spec in specs})
    parsed: Dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--{kind} expects DATASET=VALUE, got: {value}")
        raw_key, raw_choice = value.split("=", 1)
        key = aliases.get(raw_key.strip().lower())
        if key is None:
            raise ValueError(f"Unknown dataset in --{kind}: {raw_key}")
        parsed[key] = raw_choice.strip()
    return parsed

def crop_bounds(mask: np.ndarray, axis: int, padding_fraction: float = 0.11) -> Tuple[slice, slice]:
    projection = np.any(mask, axis=axis)
    display_projection = np.rot90(projection)
    rows, cols = np.where(display_projection)
    if rows.size == 0:
        return slice(0, display_projection.shape[0]), slice(0, display_projection.shape[1])
    pad_r = max(2, int(round(display_projection.shape[0] * padding_fraction)))
    pad_c = max(2, int(round(display_projection.shape[1] * padding_fraction)))
    r0 = max(0, int(rows.min()) - pad_r)
    r1 = min(display_projection.shape[0], int(rows.max()) + pad_r + 1)
    c0 = max(0, int(cols.min()) - pad_c)
    c1 = min(display_projection.shape[1], int(cols.max()) + pad_c + 1)
    return slice(r0, r1), slice(c0, c1)

def display_pixel_sizes(case: Case) -> Tuple[float, float]:
    if case.axis == 2:  # axial after rot90: rows=y, columns=x
        return case.zooms[1], case.zooms[0]
    if case.axis == 0:  # sagittal after rot90: rows=z, columns=y
        return case.zooms[2], case.zooms[1]
    raise ValueError(f"Unsupported axis: {case.axis}")

def display_subject_id(case: Case) -> str:
    """Use explicit subject/session prefixes in the rendered row labels."""
    prefix = "session" if case.spec.key == "MASSIVE" else "sub"
    return f"{prefix}_{case.subject}"

def find_b0_improvement_roi(
    case: Case,
    normalized: Mapping[str, np.ndarray],
    row_slice: slice,
    col_slice: slice,
) -> Optional[Dict[str, float]]:
    """Select a visible anterior boundary distortion, following Synb0 Fig. 3."""
    panels = {
        key: slice_array(normalized[key], case.axis, case.slice_index)[row_slice, col_slice]
        for key in ("distorted_b0", "synb0_b0", "topup_b0", "ours_b0")
    }
    foreground = (
        slice_array(case.b0_mask, case.axis, case.slice_index)[row_slice, col_slice].astype(bool)
        & (panels["topup_b0"] > 0.08)
    )
    if int(foreground.sum()) < 100:
        return None

    foreground_y, foreground_x = np.where(foreground)
    y_min, y_max = int(foreground_y.min()), int(foreground_y.max())
    x_min, x_max = int(foreground_x.min()), int(foreground_x.max())
    height = max(y_max - y_min, 1)
    width = max(x_max - x_min, 1)

    # Keep the outline primarily outside the brain so it encloses, rather than
    # obscures, the signal distortion.  Axial anterior is at the top; sagittal
    # anterior is at the right in the displayed neurological orientation.
    if case.view == "axial":
        x = 0.5 * (x_min + x_max)
        y = y_min + 0.05 * height
        ellipse_width = max(36.0, 0.76 * width)
        ellipse_height = max(30.0, 0.54 * height)
    else:
        x = x_max + 0.02 * width
        y = y_min + 0.50 * height
        ellipse_width = max(28.0, 0.34 * width)
        ellipse_height = max(42.0, 0.82 * height)
    # CS-DSI needs a larger sagittal callout around the inspected anterior
    # frontal protrusion. Its centre is shifted into the background so the red
    # stroke does not run through the distorted signal being compared.
    if case.spec.key == "CS-DSI" and case.subject == "CSDSI_SUBJECT_ID_2" and case.view == "sagittal":
        x = x_max - 0.02 * width
        y = y_min + 0.47 * height
        ellipse_width = max(34.0, 0.40 * width)
        ellipse_height = max(50.0, 0.80 * height)

    # Keep the complete stroke inside every image panel.  This preserves the
    # selected anatomical ROI while preventing Matplotlib from clipping the
    # ellipse at the top/right frame boundary.
    frame_margin = 1.5
    panel_height, panel_width = foreground.shape
    half_width = 0.5 * ellipse_width
    half_height = 0.5 * ellipse_height
    x = float(np.clip(
        x,
        half_width + frame_margin,
        panel_width - 1.0 - half_width - frame_margin,
    ))
    y = float(np.clip(
        y,
        half_height + frame_margin,
        panel_height - 1.0 - half_height - frame_margin,
    ))

    yy, xx = np.indices(foreground.shape)
    ours_error = np.abs(panels["ours_b0"] - panels["topup_b0"])
    synb0_error = np.abs(panels["synb0_b0"] - panels["topup_b0"])
    distorted_error = np.abs(panels["distorted_b0"] - panels["topup_b0"])
    patch = (
        ((xx - x) / (ellipse_width / 2.0)) ** 2
        + ((yy - y) / (ellipse_height / 2.0)) ** 2
    ) <= 1.0
    ours_mae = float(np.mean(ours_error[patch]))
    synb0_mae = float(np.mean(synb0_error[patch]))
    distorted_mae = float(np.mean(distorted_error[patch]))
    gain = min(synb0_mae, distorted_mae) - ours_mae

    return {
        "display_x": float(x),
        "display_y": float(y),
        "ellipse_width_pixels": float(ellipse_width),
        "ellipse_height_pixels": float(ellipse_height),
        "anatomical_region": "anterior_frontal_boundary",
        "mean_normalized_gain_min_vs_synb0_and_distorted": gain,
        "ours_mae_to_topup": ours_mae,
        "synb0_mae_to_topup": synb0_mae,
        "distorted_mae_to_topup": distorted_mae,
    }

def add_roi_circle(ax: plt.Axes, roi: Mapping[str, float]) -> None:
    """Draw a thin red ellipse around a boundary distortion."""
    x = float(roi["display_x"])
    y = float(roi["display_y"])
    ellipse = Ellipse(
        (x, y), width=float(roi["ellipse_width_pixels"]),
        height=float(roi["ellipse_height_pixels"]), angle=0.0,
        fill=False, edgecolor="#E31A1C", linewidth=0.9, zorder=8,
    )
    ax.add_patch(ellipse)

def plot_figure(cases: Sequence[Case], output: Path, dpi: int) -> None:
    if not cases:
        raise ValueError("At least one dataset is required")
    b0_cmap = plt.get_cmap("gray").copy()
    b0_cmap.set_bad("black")
    vdm_cmap = plt.get_cmap("gray").copy()
    vdm_cmap.set_bad("black")

    # Two rows per dataset: corrected B0 on top and the corresponding VDM
    # immediately below it. T1w/distorted have no VDM, so those lower cells are
    # intentionally left empty.
    nrows = 2 * len(cases)

    # Size each row from the physical height/width ratio of its cropped view.
    # Sagittal panels are wide, so giving them the same row height as axial
    # panels leaves a large blank band before the next dataset.
    row_height_ratios: List[float] = []
    for case in cases:
        row_slice, col_slice = crop_bounds(case.b0_mask, case.axis)
        panel_rows = int(row_slice.stop - row_slice.start)
        panel_cols = int(col_slice.stop - col_slice.start)
        row_spacing, col_spacing = display_pixel_sizes(case)
        physical_aspect = (
            panel_rows * row_spacing / max(panel_cols * col_spacing, 1e-6)
        )
        row_scale = float(np.clip(physical_aspect, 0.45, 1.0))
        row_height_ratios.extend((row_scale, row_scale))

    fig_height = 0.55 + 1.125 * sum(row_height_ratios)
    fig, axes = plt.subplots(
        nrows, 5, figsize=(7.4, fig_height), facecolor="white", squeeze=False,
        gridspec_kw={"height_ratios": row_height_ratios},
    )
    fig.subplots_adjust(left=0.155, right=0.875, bottom=0.025, top=0.958,
                        wspace=0.022, hspace=0.030)

    for col, title in enumerate(COLUMN_TITLES):
        axes[0, col].set_title(title, fontsize=9, fontweight="semibold", pad=5)

    colorbar_records = []
    b0_keys = ("t1", "distorted_b0", "synb0_b0", "topup_b0", "ours_b0")
    vdm_keys = ("synb0_vdm", "topup_vdm", "ours_vdm")

    for dataset_index, case in enumerate(cases):
        b0_row = 2 * dataset_index
        vdm_row = b0_row + 1
        display_limits = topup_display_limits(case)
        b0_norm = Normalize(*display_limits["b0"], clip=True)
        vdm_norm = Normalize(*display_limits["vdm"], clip=True)
        t1_normalized = robust_normalize(case.images["t1"], case.mask)
        roi_normalized = {
            key: normalize_to_limits(case.images[key], display_limits["b0"])
            for key in ("distorted_b0", "synb0_b0", "topup_b0", "ours_b0")
        }
        for key in ("synb0_b0", "topup_b0", "ours_b0"):
            roi_normalized[key] = np.where(
                case.b0_mask, roi_normalized[key], 0.0
            )
        row_slice, col_slice = crop_bounds(case.b0_mask, case.axis)
        row_spacing, col_spacing = display_pixel_sizes(case)
        aspect = row_spacing / col_spacing
        case.improvement_roi = find_b0_improvement_roi(
            case, roi_normalized, row_slice, col_slice
        )
        case_b0_artist = None
        for col, key in enumerate(b0_keys):
            ax = axes[b0_row, col]
            ax.set_facecolor("black")
            if key == "t1":
                panel = slice_array(
                    t1_normalized, case.axis, case.slice_index
                )[row_slice, col_slice]
                artist = ax.imshow(
                    panel, cmap="gray", vmin=0.0, vmax=1.0,
                    interpolation="nearest", origin="upper", aspect=aspect,
                )
            else:
                panel = slice_array(
                    case.images[key], case.axis, case.slice_index
                )[row_slice, col_slice]
                source_mask = case.mask if key == "distorted_b0" else case.b0_mask
                panel_mask = slice_array(
                    source_mask, case.axis, case.slice_index
                )[row_slice, col_slice]
                panel = np.where(panel_mask, panel, np.nan)
                artist = ax.imshow(
                    panel, cmap=b0_cmap, norm=b0_norm,
                    interpolation="nearest", origin="upper", aspect=aspect,
                )
                case_b0_artist = artist
            if case.view == "sagittal":
                # Wide sagittal panels otherwise float in the middle of their
                # subplot row. Anchor B0 panels to the lower edge so they sit
                # directly above the corresponding VDM panels.
                ax.set_anchor("S")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

        if case.improvement_roi is not None:
            for col in range(1, 5):
                add_roi_circle(axes[b0_row, col], case.improvement_roi)
            print(
                f"  ROI {case.spec.key} {display_subject_id(case)} "
                f"({case.improvement_roi['anatomical_region']}): local gain "
                f"{case.improvement_roi['mean_normalized_gain_min_vs_synb0_and_distorted']:.4f}"
            )
        else:
            print(
                f"  ROI {case.spec.key} {display_subject_id(case)}: omitted "
                "(no robust local improvement on selected slice)"
            )

        for col in (0, 1):
            axes[vdm_row, col].axis("off")
        panel_mask = slice_array(case.mask, case.axis, case.slice_index)[row_slice, col_slice]
        case_vdm_artist = None
        for col, key in enumerate(vdm_keys, start=2):
            ax = axes[vdm_row, col]
            ax.set_facecolor("black")
            panel = slice_array(
                case.images[key], case.axis, case.slice_index
            )[row_slice, col_slice]
            panel = np.where(panel_mask, panel, np.nan)
            case_vdm_artist = ax.imshow(
                panel, cmap=vdm_cmap, norm=vdm_norm, interpolation="nearest",
                origin="upper", aspect=aspect,
            )
            if case.view == "sagittal":
                ax.set_anchor("N")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

        axes[vdm_row, 2].set_ylabel(
            "VDM", rotation=0, ha="right", va="center", fontsize=7,
            color="0.35", labelpad=5,
        )
        axes[b0_row, 0].set_ylabel(
            f"{case.spec.label}\n{display_subject_id(case)}",
            rotation=0, ha="right", va="center", fontsize=7.5,
            fontweight="semibold", labelpad=7,
        )
        if case_b0_artist is None or case_vdm_artist is None:
            raise RuntimeError(f"{case.spec.key}: B0 or VDM panels were not plotted")
        colorbar_records.append((
            b0_row, vdm_row, case_b0_artist, case_vdm_artist, display_limits,
        ))

    fig.canvas.draw()
    for b0_row, vdm_row, b0_artist, vdm_artist, display_limits in colorbar_records:
        b0_position = axes[b0_row, 4].get_position()
        b0_cax = fig.add_axes([
            0.888,
            b0_position.y0 + 0.09 * b0_position.height,
            0.009,
            0.82 * b0_position.height,
        ])
        b0_colorbar = fig.colorbar(
            b0_artist, cax=b0_cax, orientation="vertical"
        )
        b0_colorbar.set_ticks(list(display_limits["b0"]))
        b0_colorbar.set_label("b0", fontsize=5.5, labelpad=2)
        b0_colorbar.ax.tick_params(labelsize=4.5, length=2, pad=1)

        vdm_position = axes[vdm_row, 4].get_position()
        vdm_cax = fig.add_axes([
            0.888,
            vdm_position.y0 + 0.09 * vdm_position.height,
            0.009,
            0.82 * vdm_position.height,
        ])
        vdm_colorbar = fig.colorbar(
            vdm_artist, cax=vdm_cax, orientation="vertical"
        )
        vdm_colorbar.set_ticks(list(display_limits["vdm"]))
        vdm_colorbar.set_label("VDM (mm)", fontsize=5.5, labelpad=2)
        vdm_colorbar.ax.tick_params(labelsize=4.5, length=2, pad=1)

    for dataset_index in range(len(cases) - 1):
        upper_bottom = axes[2 * dataset_index + 1, 0].get_position().y0
        lower_top = axes[2 * dataset_index + 2, 0].get_position().y1
        y_separator = 0.5 * (upper_bottom + lower_top)
        fig.add_artist(Line2D(
            [0.155, 0.875], [y_separator, y_separator],
            transform=fig.transFigure,
            color="0.80", linewidth=0.7,
        ))

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor="white")
    plt.close(fig)

def write_manifest(cases: Sequence[Case], output: Path) -> Path:
    manifest_path = output.with_name(f"{output.stem}_manifest.json")
    payload = {
        "figure": str(output.resolve()),
        "selection_policy": (
            "Within the central brain band and configured view, subject/slice "
            "maximize TOPUP VDM magnitude, distorted-to-TOPUP B0 change, brain "
            "area, and centrality; proposed/Synb0 outputs are not used for selection."
        ),
        "annotation_policy": (
            "B0 panels are plain grayscale without anatomical contour or map "
            "overlays. The same thin red ellipse appears on distorted, Synb0, "
            "TOPUP, and our B0 image at an observable anterior frontal-boundary "
            "distortion/pile-up. The outlines are shifted toward the background "
            "to avoid obscuring the signal. CS-DSI uses a larger sagittal ellipse "
            "around the inspected anterior frontal protrusion. ROI errors to TOPUP "
            "are reported for transparency, not used to move the callout."
        ),
        "orientation": "Closest canonical RAS+; axial panels use neurological L-left display.",
        "b0_display": (
            "For each subject, distorted/Synb0/TOPUP/ours use the exact masked "
            "minimum and maximum of that subject's TOPUP B0. Raw B0 intensity "
            "values are rendered without 0-1 normalization. T1w is windowed "
            "separately."
        ),
        "vdm_display": (
            "For each subject, Synb0/TOPUP/ours VDMs use the exact masked minimum "
            "and maximum of that subject's TOPUP VDM in millimetres."
        ),
        "datasets": [],
    }
    for case in cases:
        display_limits = topup_display_limits(case)
        payload["datasets"].append({
            "dataset": case.spec.key,
            "label": case.spec.label,
            "split": case.spec.split,
            "subject": case.subject,
            "view": case.view,
            "canonical_voxel_axis": case.axis,
            "canonical_voxel_slice": case.slice_index,
            "shape": list(case.shape),
            "voxel_sizes_mm": list(case.zooms),
            "selection_score": case.selection_score,
            "topup_reference_display_limits": {
                "b0": list(display_limits["b0"]),
                "vdm_mm": list(display_limits["vdm"]),
            },
            "improvement_annotation": case.improvement_roi,
            "resampled_to_distorted_b0_grid": case.resampled,
            "paths": {key: str(path.resolve()) for key, path in case.paths.items()},
        })
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest_path

def split_output_paths(output: Path) -> Tuple[Path, Path]:
    """Derive concise internal/external filenames from the requested base."""
    stem = output.stem
    if stem.endswith("_comparison"):
        stem = stem[:-len("_comparison")]
    suffix = output.suffix or ".png"
    return (
        output.with_name(f"{stem}_internal{suffix}"),
        output.with_name(f"{stem}_external{suffix}"),
    )

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--repo-root", type=Path, default=Path("/path/to/your/project_root/results"),
        help="Results root containing indomain_inference and external_inference.",
    )
    parser.add_argument(
        "--project-root", type=Path, default=None,
        help="Project root containing train_data and external_data. "
             "Default: inferred from --repo-root.",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("/path/to/your/project_root/results") / "qualitative_results" / "qualitative_b0_vdm_comparison.png",
        help="Base PNG path. The script writes separate _internal and _external PNGs.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution (default: 300).")
    parser.add_argument(
        "--subject", action="append", default=[], metavar="DATASET=ID",
        help="Force a listed subject instead of selecting among candidates; repeatable.",
    )
    parser.add_argument(
        "--view", action="append", default=[], metavar="DATASET=VIEW",
        help="Force axial or sagittal view for a dataset; repeatable.",
    )
    parser.add_argument(
        "--slice", action="append", default=[], metavar="DATASET=INDEX",
        help="Force a canonical voxel slice (normally use with --view); repeatable.",
    )
    args = parser.parse_args()

    if args.dpi < 72:
        parser.error("--dpi must be at least 72")
    repo_root = args.repo_root.expanduser().resolve()
    project_root = (
        args.project_root.expanduser().resolve()
        if args.project_root is not None
        else repo_root.parent
    )
    specs = build_specs(repo_root, project_root)

    try:
        subject_overrides = parse_overrides(args.subject, specs, "subject")
        view_overrides = parse_overrides(args.view, specs, "view")
        slice_text = parse_overrides(args.slice, specs, "slice")
        slice_overrides = {key: int(value) for key, value in slice_text.items()}
    except ValueError as exc:
        parser.error(str(exc))

    for key, view in view_overrides.items():
        if view.lower() not in VIEW_AXES:
            parser.error(f"--view {key} must be axial or sagittal, got {view}")
        view_overrides[key] = view.lower()

    selected: List[Case] = []
    print("Loading, validating, and selecting cases:")
    for spec in specs:
        chosen_subject = subject_overrides.get(
            spec.key, DEFAULT_SUBJECT_OVERRIDES.get(spec.key)
        )
        if chosen_subject is not None:
            candidates = (chosen_subject,)
            if candidates[0] not in spec.candidates:
                parser.error(
                    f"{spec.key} subject must be one of {spec.candidates}, got {candidates[0]}"
                )
        else:
            candidates = spec.candidates

        cases = []
        for sid in candidates:
            print(f"  {spec.key:12s} candidate {sid} ...", end="", flush=True)
            case = prepare_case(spec, sid)
            cases.append(case)
            print(f" grid={case.shape}, zooms={tuple(round(v, 3) for v in case.zooms)}")
        chosen = select_case_and_slice(
            cases,
            forced_view=view_overrides.get(spec.key, DEFAULT_VIEWS[spec.key]),
            forced_slice=slice_overrides.get(
                spec.key, DEFAULT_SLICE_OVERRIDES.get(spec.key)
            ),
        )
        selected.append(chosen)
        print(
            f"    selected {chosen.subject}, {chosen.view} slice {chosen.slice_index} "
            f"(score={chosen.selection_score:.3f})"
        )

    output_base = args.output.expanduser().resolve()
    internal_output, external_output = split_output_paths(output_base)
    internal_cases = [case for case in selected if case.spec.split == "Internal"]
    external_cases = [case for case in selected if case.spec.split == "External"]
    products = (
        ("internal", internal_cases, internal_output),
        ("external", external_cases, external_output),
    )
    for split_name, split_cases, split_output in products:
        print(f"Rendering {split_name}: {split_output} at {args.dpi} dpi ...")
        plot_figure(split_cases, split_output, args.dpi)
        manifest = write_manifest(split_cases, split_output)
        print(f"Saved figure:   {split_output}")
        print(f"Saved manifest: {manifest}")

if __name__ == "__main__":
    main()
