#!/usr/bin/env python3
"""Mutual information between the masked T1 image and each method's FA map."""
import argparse
import re
from pathlib import Path

import numpy as np
import nibabel as nib
import pandas as pd
from nibabel.funcs import squeeze_image
from nibabel.processing import resample_from_to
from scipy.stats import wilcoxon
import torch
from monai.losses import GlobalMutualInformationLoss

DATA_ROOT = Path("/path/to/your/project_root")
EDDY_ROOT = DATA_ROOT / "results/EDDY"

SPLIT_TO_SRC = {"indomain": "train_data", "external": "external_data"}
METHODS = {"ours": "our_VDM_EDDY", "synb0": "synb0_VDM_EDDY", "topup": "topup_VDM_EDDY"}
T1_SUBDIR = Path("data_preprocessing_AP") / "T1_masked"
ND_MASK_SUBDIR = Path("data_preprocessing_AP") / "t1mask_b0space_t1fs"

MI_BINS  = 32
MI_SIGMA = 0.4
MI_RED   = "mean"

# Subject and file discovery
def norm(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())

def find_child(parent, name):
    """Case/punctuation-insensitive subfolder lookup (NIMH == nimh, age-ility == age_ility)."""
    if not parent.is_dir():
        return None
    target = norm(name)
    for c in parent.iterdir():
        if c.is_dir() and norm(c.name) == target:
            return c
    return None

def nii_glob(root, pattern):
    return sorted(p for p in root.rglob(pattern) if p.is_file())

def extract(regex, text):
    m = re.search(regex, text)
    if not m:
        return None
    return m.group(1) if m.groups() else m.group(0)

def subject_key(fa_path, method_dir, regex):
    rel = fa_path.relative_to(method_dir)
    if regex:
        return extract(regex, str(rel))
    if len(rel.parts) > 1:
        return rel.parts[0]
    stem = re.sub(r"(_?dti)?_?FA\.nii(\.gz)?$", "", rel.name, flags=re.I)
    return stem or None

def match_t1(key, t1_files, t1_root, regex):
    if regex:
        return [t for t in t1_files if extract(regex, str(t.relative_to(t1_root))) == key]
    tok = re.compile(rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])")
    hits = [t for t in t1_files if tok.search(str(t.relative_to(t1_root)))]
    if not hits and re.match(r"sub[_-]", key):   # MASSIVE: EDDY sub_N <-> AP_ses_N_T1_masked
        return match_t1("ses" + key[3:], t1_files, t1_root, regex)
    return hits

def collect(args):
    jobs, problems = [], []
    for split_dir in sorted(p for p in args.eddy_root.iterdir() if p.is_dir()):
        split = norm(split_dir.name)
        if split not in SPLIT_TO_SRC:
            continue
        src_root = args.data_root / SPLIT_TO_SRC[split]
        for ds_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            if norm(ds_dir.name) in {norm(x) for x in args.exclude}:
                continue
            tag = f"[{split}/{ds_dir.name}]"
            src_ds = find_child(src_root, ds_dir.name)
            if src_ds is None or not (src_ds / T1_SUBDIR).is_dir():
                problems.append(f"{tag} no {T1_SUBDIR} found under {src_root}")
                continue
            t1_root = src_ds / T1_SUBDIR
            t1_files = nii_glob(t1_root, args.t1_glob)

            per_sub = {}
            for m, folder in METHODS.items():
                mdir = find_child(ds_dir, folder)
                if mdir is None:
                    problems.append(f"{tag} missing {folder}")
                    continue
                for fa in nii_glob(mdir, args.fa_glob):
                    key = subject_key(fa, mdir, args.subject_regex)
                    if key is None:
                        problems.append(f"{tag} no subject id in {fa}")
                        continue
                    slot = per_sub.setdefault(key, {})
                    if m in slot:
                        problems.append(f"{tag} {key}/{m}: several FA files match "
                                        f"--fa-glob ({fa.name}); subject skipped for {m}")
                        slot[m] = None
                    else:
                        slot[m] = fa

            for key, fas in sorted(per_sub.items()):
                fas = {m: p for m, p in fas.items() if p is not None}
                if not fas:
                    continue
                hits = match_t1(key, t1_files, t1_root, args.subject_regex)
                if len(hits) != 1:
                    names = ", ".join(h.name for h in hits[:4])
                    problems.append(f"{tag} {key}: {len(hits)} T1 matches {names}".rstrip())
                    continue
                nd = (src_ds / ND_MASK_SUBDIR / hits[0].relative_to(t1_root)).with_name(
                    hits[0].name.replace("_T1_masked", "_t1mask_b0space_t1fs"))
                if not nd.is_file():
                    problems.append(f"{tag} {key}: non-dilated mask not found ({nd})")
                    continue
                if len(fas) < len(METHODS):
                    problems.append(f"{tag} {key}: only {sorted(fas)} available")
                jobs.append(dict(split=split, dataset=ds_dir.name, subject=key,
                                 t1=hits[0], nd_mask=nd, fa=fas))
    return jobs, problems

# Mutual information
def same_grid(a, b):
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, atol=1e-3)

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

@torch.no_grad()
def mi_fa_fixed_range(x, y, mi_loss_fn, mask=None, eps=1e-8):
    """--fa-clip: as mi_value_on_masked_voxels, but y (FA) is clipped to [0, 1] instead of min-max scaled, so one FA > 1 voxel cannot rescale a method's whole FA histogram."""
    x = torch.from_numpy(x).float().flatten(); y = torch.from_numpy(y).float().flatten()
    m = (torch.from_numpy(mask).float().flatten() > 0.5)
    x = x[m]; y = y[m]
    if x.numel() < 10: return float('nan')
    x = (x-x.min())/(x.max()-x.min()+eps)
    y = y.clamp(0, 1)
    return (-mi_loss_fn(x.view(1,1,1,-1), y.view(1,1,1,-1))).item()

def t1_on_grid(t1_img, grid_img, order=1):
    """T1 (or mask, order=0) on the FA grid."""
    if same_grid(t1_img, grid_img):
        return np.nan_to_num(t1_img.get_fdata(dtype=np.float32)), False
    r = resample_from_to(t1_img, (grid_img.shape[:3], grid_img.affine), order=order)
    return np.nan_to_num(r.get_fdata(dtype=np.float32)), True

def compute_subject(job, mi_fn, min_vox, fa_clip=False, fa_nonzero=False):
    """T1-FA mutual information of one subject for every method."""
    t1_img = squeeze_image(nib.load(str(job["t1"])))
    nd_img = squeeze_image(nib.load(str(job["nd_mask"])))
    fa_img = {m: squeeze_image(nib.load(str(p))) for m, p in job["fa"].items()}
    fa = {m: np.nan_to_num(im.get_fdata(dtype=np.float32)) for m, im in fa_img.items()}
    if fa_nonzero:                                         # FA > 0 in every method
        fa_ok = np.logical_and.reduce([v > 0 for v in fa.values()])
    mi_func = mi_fa_fixed_range if fa_clip else mi_value_on_masked_voxels

    rows = []
    for m, im in fa_img.items():
        t1, res = t1_on_grid(t1_img, im)
        nd_mask, _ = t1_on_grid(nd_img, im, order=0)      # nearest for the mask
        zero_frac = float((fa[m][nd_mask > 0.5] <= 0).mean()) if (nd_mask > 0.5).any() else np.nan
        if fa_nonzero:
            nd_mask = nd_mask * fa_ok
        msk = nd_mask > 0.5
        n = int(msk.sum())
        row = dict(split=job["split"], dataset=job["dataset"], subject=job["subject"],
                   method=m, MI=np.nan, n_vox=n, fa_zero_frac=zero_frac,
                   t1_resampled=res, t1_path=str(job["t1"]), fa_path=str(job["fa"][m]))
        if n >= min_vox:
            row["MI"] = mi_func(t1, fa[m], mi_fn, mask=nd_mask)
        rows.append(row)
    return rows

# Statistics
def wilcoxon_p(a, b):
    if len(a) < 2 or np.allclose(a, b):
        return np.nan
    try:
        return float(wilcoxon(a, b).pvalue)
    except ValueError:
        return np.nan

def summarize(df):
    """Per-cohort and pooled MI statistics, with paired Wilcoxon tests of each method against 3D-VDMNet."""
    df = df.dropna(subset=["MI"])
    groups = [((s, d), g) for (s, d), g in df.groupby(["split", "dataset"])]
    groups += [((s, "ALL"), g) for s, g in df.groupby("split")]
    rows = []
    for (split, ds), g in groups:
        wide = (g.assign(key=g["dataset"] + "/" + g["subject"])
                 .pivot(index="key", columns="method", values="MI"))
        for m in METHODS:
            gm = g[g["method"] == m]
            if gm.empty:
                continue
            r = dict(split=split, dataset=ds, method=m, n=len(gm),
                     MI_mean=gm["MI"].mean(), MI_std=gm["MI"].std(),
                     MI_median=gm["MI"].median())
            if m != "ours" and {"ours", m} <= set(wide.columns):
                pair = wide[["ours", m]].dropna()
                r["n_paired"] = len(pair)
                r["median_diff_ours_minus_this"] = (pair["ours"] - pair[m]).median()
                r["wilcoxon_p_vs_ours"] = wilcoxon_p(pair["ours"].values, pair[m].values)
            rows.append(r)
    return pd.DataFrame(rows)

# Main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--eddy-root", type=Path, default=EDDY_ROOT)
    ap.add_argument("--out", type=Path, default=None, help="default: EDDY_ROOT/mi_t1_fa")
    ap.add_argument("--bins", type=int, default=MI_BINS)
    ap.add_argument("--fa-glob", default="*FA.nii*", help="FA filename pattern (recursive)")
    ap.add_argument("--t1-glob", default="*.nii*", help="T1 filename pattern inside T1_masked")
    ap.add_argument("--subject-regex", default=None,
                    help=r"regex extracting the subject id from both FA and T1 paths, "
                         r"e.g. '(sub-[A-Za-z0-9]+)' if folder/file names differ")
    ap.add_argument("--min-voxels", type=int, default=1000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fa-clip", action="store_true", help="FA clipped to [0,1], not min-max")
    ap.add_argument("--fa-nonzero", action="store_true", help="mask also needs FA>0 in all methods")
    ap.add_argument("--exclude", nargs="*", default=["CS-DSI"], help="datasets to skip")
    args, _ = ap.parse_known_args()             # parse_known_args tolerates extra arguments from interactive sessions
    out = args.out or args.eddy_root / ("mi_t1_fa" + "_faclip" * args.fa_clip
                                         + "_fanonzero" * args.fa_nonzero)

    jobs, problems = collect(args)
    print(f"{len(jobs)} subjects paired with a T1")
    if jobs:
        counts = pd.DataFrame([(j["split"], j["dataset"], m) for j in jobs for m in j["fa"]],
                              columns=["split", "dataset", "method"])
        print(counts.value_counts().unstack(fill_value=0), "\n")

    if args.dry_run:
        for j in jobs:
            fas = "  ".join(f"{m}={p.relative_to(args.eddy_root)}" for m, p in j["fa"].items())
            print(f"{j['split']}/{j['dataset']}/{j['subject']}: T1={j['t1'].name}  "
                  f"mask={j['nd_mask'].name}  {fas}")
    else:
        mi_fn = GlobalMutualInformationLoss(kernel_type="gaussian", num_bins=args.bins,
                                            sigma_ratio=MI_SIGMA, reduction=MI_RED)
        rows = []
        for i, j in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {j['split']}/{j['dataset']}/{j['subject']}", flush=True)
            try:
                rows += compute_subject(j, mi_fn, args.min_voxels, args.fa_clip, args.fa_nonzero)
            except Exception as e:
                problems.append(f"[{j['split']}/{j['dataset']}] {j['subject']}: "
                                f"{type(e).__name__}: {e}")
        out.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(out / "mi_t1_fa_per_subject.csv", index=False)
        if not df.empty:
            if df["t1_resampled"].any():
                print("\nNOTE: T1 and FA grids differ for some subjects; T1 was resampled "
                      "with header affines (see t1_resampled column).")
            summ = summarize(df)
            summ.to_csv(out / "mi_t1_fa_summary.csv", index=False)
            with pd.option_context("display.width", 200, "display.max_columns", 20,
                                   "display.float_format", "{:.4g}".format):
                print("\n", summ)
        (out / "mi_t1_fa_problems.txt").write_text("\n".join(problems) + "\n")
        print(f"\nWrote results to {out}")

    if problems:
        print(f"\n{len(problems)} problem(s):")
        print("\n".join("  " + p for p in problems))

if __name__ == "__main__":
    main()