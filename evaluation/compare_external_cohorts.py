#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare 3D-VDMNet and Synb0-DisCo on the external cohorts."""

import os
import re
import warnings
import itertools
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from scipy.stats import ttest_rel, ttest_ind, wilcoxon, mannwhitneyu
import csv
warnings.filterwarnings('ignore')

# Configuration
BASE_PATH = "/path/to/your/project_root/results"

EXTERNAL_ROOT = os.path.join(BASE_PATH, 'external_inference')

EXTERNAL_INFERENCE_DIRS = {
    'CS-DSI':    os.path.join(EXTERNAL_ROOT, 'CS-DSI', 'inference_csdsi'),
    'MASSIVE':   os.path.join(EXTERNAL_ROOT, 'MASSIVE', 'inference_massive'),
    'age-ility': os.path.join(EXTERNAL_ROOT, 'age-ility', 'inference_ageility'),
}

INFERENCE_SUBDIR = 'inference'
OUTPUT_PDF = os.path.join(EXTERNAL_ROOT, 'external_datasets_comparison.pdf')

METHOD_COLORS = {
    'Ours':      '#2196F3',
    'Synb0':     '#FF9800',
    'Distorted': '#9E9E9E',
    'TOPUP':     '#4CAF50',
}
DPI = 150

# Subject identifiers
_SID_PATTERNS = [
    r'(?:^|[/_-])sub-([A-Za-z0-9]+)',
    r'(?:^|[/_-])ses-([A-Za-z0-9]+)',
    r'(?:^|[/_-])(\d{3,6})(?:[._-]|$)',
    r'([A-Za-z0-9]{4,12})(?:_predicted|_b0|_synb0|_MASSIVE|_TU)',
]

def extract_sid(filename):
    base = os.path.basename(filename)
    for pat in _SID_PATTERNS:
        m = re.search(pat, base)
        if m:
            return m.group(1)
    return None

def sids_from_folder(folder, suffix='.nii.gz'):
    sids = set()
    if not os.path.isdir(folder):
        return []
    for fn in os.listdir(folder):
        if fn.endswith(suffix):
            sid = extract_sid(fn)
            if sid:
                sids.add(sid)
    return sorted(sids)

def glob_for_sid(directory, sid, suffix='.nii.gz'):
    if not os.path.isdir(directory):
        return None
    for fn in sorted(os.listdir(directory)):
        if sid in fn and fn.endswith(suffix):
            return os.path.join(directory, fn)
    return None

# Metric file parsers
def _f(s):
    try:
        return float(s.strip())
    except Exception:
        return np.nan

def parse_subject_metrics(path):
    if not os.path.isfile(path):
        return {}
    subjects = {}
    current = None
    global_block = {}
    with open(path) as fh:
        for raw in fh:
            line = raw.strip()
            m = re.match(r'^Subject\s+(\S+)\s*:', line)
            if m:
                current = m.group(1)
                subjects[current] = {}
                continue
            if 'Global Average' in line:
                current = '__global__'
                continue
            if current is None:
                continue
            def _grab(pattern, key, target):
                mm = re.search(pattern, line)
                if mm:
                    target[key] = _f(mm.group(1))
            tgt = global_block if current == '__global__' else subjects[current]
            _grab(r'VDM MSE Ours vs TOPUP\s*:\s*([\d.eE+\-]+)',           'vdm_mse_ours',  tgt)
            _grab(r'B0 MSE Ours vs TOPUP\s*:\s*([\d.eE+\-]+)',            'b0_mse_ours',   tgt)
            _grab(r'B0 MSE Synb0 vs TOPUP\s*:\s*([\d.eE+\-]+)',           'b0_mse_synb0',  tgt)
            _grab(r'B0 MSE distorted vs TOPUP\s*:\s*([\d.eE+\-]+)',       'b0_mse_dist',   tgt)
            _grab(r'B0 ours vs TOPUP\s*:\s*MI=([\d.eE+\-]+)',             'mi_b0_ours',    tgt)
            _grab(r'B0 synb0 vs TOPUP\s*:\s*MI=([\d.eE+\-]+)',            'mi_b0_synb0',   tgt)
            _grab(r'B0 distorted vs TOPUP\s*:\s*MI=([\d.eE+\-]+)',        'mi_b0_dist',    tgt)
    subjects['__global__'] = global_block
    return subjects

def parse_mi_comparison(path):
    result = {}
    if not os.path.isfile(path):
        return result
    with open(path) as fh:
        for line in fh:
            for key, pattern in [
                ('mi_t1_topup', r'T1.Topup MI\s*:\s*mean=([\d.eE+\-]+)'),
                ('mi_t1_synb0', r'T1.Synb0 MI\s*:\s*mean=([\d.eE+\-]+)'),
                ('mi_t1_ours',  r'T1.Ours\s*MI\s*:\s*mean=([\d.eE+\-]+)'),
            ]:
                m = re.search(pattern, line)
                if m:
                    result[key] = _f(m.group(1))
    return result

def parse_mse_statistics(path):
    result = {}
    if not os.path.isfile(path):
        return result
    with open(path) as fh:
        for line in fh:
            for key, pattern in [
                ('vdm_mse_synb0_mean', r'VDM MSE Synb0 vs TOPUP\s*:\s*mean=([\d.eE+\-]+)'),
                ('vdm_mse_synb0_std',  r'VDM MSE Synb0 vs TOPUP\s*:.*std=([\d.eE+\-]+)'),
                ('vdm_mse_ours_mean',  r'VDM MSE Ours\s*vs TOPUP\s*:\s*mean=([\d.eE+\-]+)'),
                ('vdm_mse_ours_std',   r'VDM MSE Ours\s*vs TOPUP\s*:.*std=([\d.eE+\-]+)'),
                ('b0_mse_synb0_mean',  r'B0 MSE Synb0 vs TOPUP\s*:\s*mean=([\d.eE+\-]+)'),
                ('b0_mse_synb0_std',   r'B0 MSE Synb0 vs TOPUP\s*:.*std=([\d.eE+\-]+)'),
                ('b0_mse_ours_mean',   r'B0 MSE Ours vs TOPUP\s*:\s*mean=([\d.eE+\-]+)'),
                ('b0_mse_ours_std',    r'B0 MSE Ours vs TOPUP\s*:.*std=([\d.eE+\-]+)'),
            ]:
                m = re.search(pattern, line)
                if m:
                    result[key] = _f(m.group(1))
    return result

# Cohort discovery
def find_inference_dir(dset_path, inf_subdir):
    dset_name = os.path.basename(dset_path)

    # 1) Exact external inference folder mapping
    if dset_name in EXTERNAL_INFERENCE_DIRS:
        p = EXTERNAL_INFERENCE_DIRS[dset_name]
        if os.path.isdir(p):
            return p
        else:
            print(f"  [WARNING] Mapped inference folder not found for {dset_name}: {p}")

    # 2) Direct folder named "inference"
    direct = os.path.join(dset_path, inf_subdir)
    if os.path.isdir(direct):
        return direct

    # 3) Direct folder named inference_* inside the dataset folder
    for sub in sorted(os.listdir(dset_path)):
        candidate = os.path.join(dset_path, sub)
        if os.path.isdir(candidate) and sub.startswith('inference'):
            return candidate

    # 4) Nested layout: <folder>/inference
    for sub in sorted(os.listdir(dset_path)):
        candidate = os.path.join(dset_path, sub, inf_subdir)
        if os.path.isdir(candidate):
            return candidate

    return None

def locate_synb0_root(dset_path, inf_path):
    candidates = [
        os.path.join(dset_path, 'synb0', 'synb0_outputs'),
        os.path.join(dset_path, 'synb0', 'Synb0_TOPUP_FM'),
        os.path.join(inf_path,  'synb0_outputs'),
        os.path.join(dset_path, 'synb0_outputs'),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    synb0_parent = os.path.join(dset_path, 'synb0')
    if os.path.isdir(synb0_parent):
        for sub in sorted(os.listdir(synb0_parent)):
            p = os.path.join(synb0_parent, sub)
            if os.path.isdir(p):
                contents = os.listdir(p)
                if any(f.endswith('.nii.gz') for f in contents):
                    return p
                for sub2 in contents:
                    if os.path.isdir(os.path.join(p, sub2)):
                        return p
    return None

def locate_topup_dirs(dset_path):
    base = os.path.join(dset_path, 'TOPUP', 'TOPUP_VDM_B0')
    vdm_dir = os.path.join(base, 'VDM')
    b0_dir  = os.path.join(base, 'TOPUP_intensity_correction')
    return (
        vdm_dir if os.path.isdir(vdm_dir) else None,
        b0_dir  if os.path.isdir(b0_dir)  else None,
    )

def collect_datasets(root, inf_subdir):
    datasets = []
    if not os.path.isdir(root):
        print(f"[ERROR] EXTERNAL_ROOT not found: {root}")
        return datasets
    for dset_name in sorted(os.listdir(root)):
        dset_path = os.path.join(root, dset_name)
        if not os.path.isdir(dset_path):
            continue
        inf_path = find_inference_dir(dset_path, inf_subdir)
        if inf_path is None:
            print(f"  [skip] {dset_name} — no '{inf_subdir}' folder found")
            continue
        synb0_root = locate_synb0_root(dset_path, inf_path)
        topup_vdm_dir, topup_b0_dir = locate_topup_dirs(dset_path)
        rec = {
            'name':          dset_name,
            'dset_path':     dset_path,
            'inf_path':      inf_path,
            'synb0_root':    synb0_root,
            'topup_vdm_dir': topup_vdm_dir,
            'topup_b0_dir':  topup_b0_dir,
            'subj_metrics':  {},
            'mse_stats':     {},
            'mi_stats':      {},
        }
        def find_first_existing(inf_path, candidates):
            for fname in candidates:
                p = os.path.join(inf_path, fname)
                if os.path.isfile(p):
                    return p
            return None

        subject_metric_file = find_first_existing(inf_path, [
            'test_subject_metrics_summary.txt',
            f'test_subject_metrics_summary_{dset_name}.txt',
            f'test_subject_metrics_summary_{dset_name.replace("-", "_")}.txt',
            f'test_subject_metrics_summary_{dset_name.lower()}.txt',
            f'test_subject_metrics_summary_{dset_name.upper()}.txt',
            'test_subject_metrics_summary_ageility.txt',
            'test_subject_metrics_summary_MASSIVE.txt',
            'test_subject_metrics_summary_NIMH.txt',
            'test_subject_metrics_summary_CS-DSI.txt',
        ])

        mse_file = find_first_existing(inf_path, [
            'MSE_Statistics.txt',
            'MSE_Comparison.txt',
        ])

        mi_file = find_first_existing(inf_path, [
            'MI_Comparison.txt',
        ])

        text_subj_metrics = parse_subject_metrics(subject_metric_file) if subject_metric_file else {}
        rec['mse_stats']  = parse_mse_statistics(mse_file) if mse_file else {}
        rec['mi_stats']   = parse_mi_comparison(mi_file) if mi_file else {}

        # Then parse the CSV, which is the reliable source for per-subject Ours/Synb0
        metrics_csv = find_metrics_csv(inf_path, dset_name)
        csv_subj_metrics, csv_global_metrics = parse_metrics_csv(metrics_csv)

        # CSV values should override text values because CSV has all columns
        rec['subj_metrics'] = merge_metric_dicts(csv_subj_metrics, text_subj_metrics)

        if '__global__' not in rec['subj_metrics']:
            rec['subj_metrics']['__global__'] = {}
        rec['subj_metrics']['__global__'].update(csv_global_metrics)

        print(f"    metrics CSV: {metrics_csv if metrics_csv else 'NOT FOUND'}")
        if not rec['subj_metrics'] and not rec['mse_stats']:
            print(f"  [skip] {dset_name} — no metric files found")
            continue
        n_subj = len([k for k in rec['subj_metrics'] if k != '__global__'])
        print(f"  [ok]   {dset_name}  ({n_subj} subjects | "
              f"synb0={'yes' if synb0_root else 'NO'} | "
              f"TOPUP={'yes' if topup_vdm_dir else 'NO'})")
        datasets.append(rec)
    return datasets

def find_metrics_csv(inf_path, dset_name):
    """Find the per-subject metrics CSV produced by the inference scripts."""
    candidates = [
        f'test_metrics_{dset_name}.csv',
        f'test_metrics_{dset_name.replace("-", "_")}.csv',
        f'test_metrics_{dset_name.lower()}.csv',
        f'test_metrics_{dset_name.upper()}.csv',
        'test_metrics_MASSIVE.csv',
        'test_metrics_ageility.csv',
        'test_metrics_CS-DSI.csv',
        'massive_summary.csv',
        'ageility_summary.csv',
        'csdsi_summary.csv',
    ]

    for fname in candidates:
        p = os.path.join(inf_path, fname)
        if os.path.isfile(p):
            return p

    for fname in sorted(os.listdir(inf_path)):
        if fname.endswith('.csv') and ('metrics' in fname.lower() or 'summary' in fname.lower()):
            return os.path.join(inf_path, fname)

    return None

def parse_metrics_csv(path):
    """Parse inference CSV and convert its columns into the names used by this comparison script."""
    if path is None or not os.path.isfile(path):
        return {}, {}

    col_map = {
        'mse_vdm_ours':      'vdm_mse_ours',
        'mse_vdm_synb0':     'vdm_mse_synb0',

        'mse_b0_ours':       'b0_mse_ours',
        'mse_b0_synb0':      'b0_mse_synb0',
        'mse_b0_distorted':  'b0_mse_dist',

        'mae_vdm_ours':      'vdm_mae_ours',
        'mae_vdm_synb0':     'vdm_mae_synb0',
        'mae_b0_ours':       'b0_mae_ours',
        'mae_b0_synb0':      'b0_mae_synb0',

        'ssim_vdm_ours':     'vdm_ssim_ours',
        'ssim_vdm_synb0':    'vdm_ssim_synb0',
        'ssim_b0_ours':      'b0_ssim_ours',
        'ssim_b0_synb0':     'b0_ssim_synb0',

        'mi_t1_topup':       'mi_t1_topup',
        'mi_t1_ours':        'mi_t1_ours',
        'mi_t1_synb0':       'mi_t1_synb0',
    }

    subjects = {}
    global_block = {}

    with open(path, newline='') as fh:
        reader = csv.DictReader(fh)

        for row in reader:
            # Pandas usually writes an unnamed index column as ''
            idx = str(row.get('', '')).strip()
            sid = str(row.get('subject', '')).strip()

            row_name = idx if idx else sid
            row_name_lower = row_name.lower()

            target = {}
            for csv_col, internal_key in col_map.items():
                if csv_col in row:
                    target[internal_key] = _f(row[csv_col])

            if row_name_lower == 'mean':
                global_block.update(target)
                continue

            if row_name_lower == 'std':
                continue

            if sid and sid.lower() not in ('nan', 'none'):
                subjects[sid] = target

    subjects['__global__'] = global_block
    return subjects, global_block

def merge_metric_dicts(primary, secondary):
    """Merge nested subject metric dictionaries. Values from primary overwrite secondary when available."""
    out = dict(secondary) if secondary else {}

    for sid, metrics in primary.items():
        if sid not in out:
            out[sid] = {}
        out[sid].update(metrics)

    return out
# Per-subject arrays
def per_subject_array(rec, metric_key):
    """Return a 1-D np.array of finite per-subject values for one dataset."""
    vals = [m.get(metric_key, np.nan)
            for sid, m in rec['subj_metrics'].items()
            if sid != '__global__']
    return np.array([v for v in vals if np.isfinite(v)])

# Cohort mean table
_METRICS_DEF = [
    ('VDM MSE - Ours vs TOPUP',        'vdm_mse_ours',   'global'),
    ('VDM MSE - Synb0 vs TOPUP',       'vdm_mse_synb0',  'global'),

    ('B0 MSE - Ours vs TOPUP',         'b0_mse_ours',    'global'),
    ('B0 MSE - Synb0 vs TOPUP',        'b0_mse_synb0',   'global'),
    ('B0 MSE - Distorted vs TOPUP',    'b0_mse_dist',    'global'),

    ('T1-B0 MI - TOPUP reference',     'mi_t1_topup',    'global'),
    ('T1-B0 MI - Synb0',               'mi_t1_synb0',    'global'),
    ('T1-B0 MI - Ours',                'mi_t1_ours',     'global'),
]

def _get_global(rec, key, src='global'):
    v = rec['subj_metrics'].get('__global__', {}).get(key, np.nan)
    if np.isfinite(v):
        return v

    arr = per_subject_array(rec, key)
    if len(arr) > 0:
        return float(np.nanmean(arr))

    if src == 'mi_stats':
        return rec['mi_stats'].get(key, np.nan)
    if src == 'mse_stats':
        return rec['mse_stats'].get(key, np.nan)

    return np.nan

def make_global_table(pdf, datasets):
    """One column per dataset, rows = metrics, cells = global mean only."""
    col_labels = [r['name'] for r in datasets]
    row_labels = [m[0] for m in _METRICS_DEF]
    cells = []
    for _, key, src in _METRICS_DEF:
        row = []
        for rec in datasets:
            v = _get_global(rec, key, src)
            row.append(f'{v:.4f}' if np.isfinite(v) else 'N/A')
        cells.append(row)

    n_rows = len(row_labels); n_cols = len(col_labels)
    fig_h  = max(6, 0.50 * n_rows + 2)
    fig_w  = max(10, 1.9 * n_cols + 3)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis('off')
    ax.set_title('Global Mean per Dataset', fontsize=13, fontweight='bold', pad=12)
    tbl = ax.table(cellText=cells, rowLabels=row_labels,
                   colLabels=col_labels, cellLoc='center', loc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.1, 1.8)
    for j in range(n_cols):
        tbl[(0, j)].set_facecolor('#1a237e')
        tbl[(0, j)].set_text_props(color='white', fontweight='bold')
    for i in range(1, n_rows + 1):
        tbl[(i, -1)].set_facecolor('#e8eaf6')
        tbl[(i, -1)].set_text_props(fontweight='bold', fontsize=8)
        for j in range(n_cols):
            if i % 2 == 0:
                tbl[(i, j)].set_facecolor('#f5f5f5')
    plt.tight_layout()
    pdf.savefig(fig, dpi=DPI, bbox_inches='tight')
    plt.close(fig)

# MSE and MI bar charts
def _val_label(ax, bars):
    for bar in bars:
        h = bar.get_height()
        if np.isfinite(h) and h > 0:
            ax.text(bar.get_x() + bar.get_width()/2, h * 1.01,
                    f'{h:.4f}', ha='center', va='bottom', fontsize=7)

def bar_two_methods(ax, datasets, key_ours, key_synb0, title, ylabel):
    names, ours_v, synb0_v = [], [], []

    for rec in datasets:
        names.append(rec['name'])
        ours_v.append(_get_global(rec, key_ours))
        synb0_v.append(_get_global(rec, key_synb0))

    x = np.arange(len(names))
    w = 0.35

    b1 = ax.bar(x - w/2, synb0_v, w, label='Synb0 vs TOPUP',
                color=METHOD_COLORS['Synb0'], alpha=0.85)
    b2 = ax.bar(x + w/2, ours_v, w, label='Ours vs TOPUP',
                color=METHOD_COLORS['Ours'], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha='right', fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(axis='y', linestyle='--', alpha=0.4)

    _val_label(ax, list(b1) + list(b2))
def bar_mi(ax, datasets, title):
    names   = [r['name'] for r in datasets]
    topup_v = [r['mi_stats'].get('mi_t1_topup', np.nan) for r in datasets]
    synb0_v = [r['mi_stats'].get('mi_t1_synb0', np.nan) for r in datasets]
    ours_v  = [r['mi_stats'].get('mi_t1_ours',  np.nan) for r in datasets]
    x = np.arange(len(names)); w = 0.25
    b1 = ax.bar(x - w, topup_v, w, label='TOPUP (ref)', color=METHOD_COLORS['TOPUP'],  alpha=0.85)
    b2 = ax.bar(x,     synb0_v, w, label='Synb0',       color=METHOD_COLORS['Synb0'],  alpha=0.85)
    b3 = ax.bar(x + w, ours_v,  w, label='Ours',        color=METHOD_COLORS['Ours'],   alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha='right', fontsize=9)
    ax.set_ylabel('T1–B0 Mutual Information', fontsize=9)
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.legend(fontsize=8); ax.grid(axis='y', linestyle='--', alpha=0.4)
    _val_label(ax, list(b1) + list(b2) + list(b3))

def make_bar_pages(pdf, datasets):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('MSE Comparison Across External Datasets',
                 fontsize=13, fontweight='bold')

    bar_two_methods(
        axes[0], datasets,
        'vdm_mse_ours', 'vdm_mse_synb0',
        'VDM MSE: Ours vs Synb0',
        'Normalised MSE vs TOPUP'
    )

    bar_two_methods(
        axes[1], datasets,
        'b0_mse_ours', 'b0_mse_synb0',
        'B0 MSE: Ours vs Synb0',
        'Normalised MSE vs TOPUP'
    )

    plt.tight_layout()
    pdf.savefig(fig, dpi=DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle('T1-B0 Mutual Information Across External Datasets',
                 fontsize=13, fontweight='bold')
    bar_mi(ax, datasets, 'T1-B0 MI: Ours vs Synb0 vs TOPUP Reference')
    plt.tight_layout()
    pdf.savefig(fig, dpi=DPI)
    plt.close(fig)
# Statistical tests
def _stars(p):
    if not np.isfinite(p): return '-'
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return 'ns'

def run_pairwise_tests(datasets, metric_key):
    """For every dataset pair, run t-test and Wilcoxon on per-subject values."""
    results = []
    for i, j in itertools.combinations(range(len(datasets)), 2):
        a = per_subject_array(datasets[i], metric_key)
        b = per_subject_array(datasets[j], metric_key)
        entry = {
            'dsetA': datasets[i]['name'],
            'dsetB': datasets[j]['name'],
            't_stat': np.nan, 't_p': np.nan,
            'w_stat': np.nan, 'w_p': np.nan,
            'note': '',
        }
        if len(a) < 2 or len(b) < 2:
            entry['note'] = 'insufficient data'
            results.append(entry)
            continue
        if len(a) == len(b):
            try: entry['t_stat'], entry['t_p'] = ttest_rel(a, b)
            except Exception: pass
            try: entry['w_stat'], entry['w_p'] = wilcoxon(a, b)
            except Exception: pass
            entry['note'] = 'paired'
        else:
            try: entry['t_stat'], entry['t_p'] = ttest_ind(a, b)
            except Exception: pass
            try: entry['w_stat'], entry['w_p'] = mannwhitneyu(a, b, alternative='two-sided')
            except Exception: pass
            entry['note'] = f'independent (n={len(a)} vs {len(b)})'
        results.append(entry)
    return results

def _draw_combined_stat_bar(ax, datasets, key_ours, key_synb0, label_ours, label_synb0,
                            color_ours, color_synb0, synb0_mse_stats_key=None):
    """Draw a combined bar chart with Ours and Synb0 side-by-side per dataset, mean ± std, with significance brackets (stars) between dataset pairs for each method separately."""
    names = [r['name'] for r in datasets]
    arrays_ours  = [per_subject_array(r, key_ours)  for r in datasets]
    arrays_synb0 = [per_subject_array(r, key_synb0) for r in datasets]
    means_ours  = [np.nanmean(a) if len(a) > 0 else np.nan for a in arrays_ours]
    stds_ours   = [np.nanstd(a)  if len(a) > 0 else np.nan for a in arrays_ours]

    # For VDM Synb0: no per-subject data exists → fall back to global mean from mse_stats
    if synb0_mse_stats_key is not None:
        means_synb0 = [r['mse_stats'].get(synb0_mse_stats_key, np.nan) for r in datasets]
        stds_synb0  = [r['mse_stats'].get(synb0_mse_stats_key.replace('_mean', '_std'), np.nan)
                       for r in datasets]
    else:
        means_synb0 = [np.nanmean(a) if len(a) > 0 else np.nan for a in arrays_synb0]
        stds_synb0  = [np.nanstd(a)  if len(a) > 0 else np.nan for a in arrays_synb0]

    x = np.arange(len(names)); w = 0.32
    bars_synb0 = ax.bar(x - w/2, means_synb0, w, yerr=stds_synb0, capsize=4,
                        label=label_synb0, color=color_synb0, alpha=0.85,
                        error_kw=dict(elinewidth=1.2, ecolor='#444'))
    bars_ours  = ax.bar(x + w/2, means_ours,  w, yerr=stds_ours,  capsize=4,
                        label=label_ours,  color=color_ours,  alpha=0.85,
                        error_kw=dict(elinewidth=1.2, ecolor='#444'))

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha='right', fontsize=9)
    ax.set_ylabel('Mean ± Std', fontsize=9)
    ax.set_title('Mean per dataset', fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.legend(fontsize=8)

    for bars, means, stds in [(bars_synb0, means_synb0, stds_synb0),
                               (bars_ours,  means_ours,  stds_ours)]:
        for bar, mu, sd in zip(bars, means, stds):
            if np.isfinite(mu):
                ax.text(bar.get_x() + bar.get_width()/2,
                        (mu + (sd if np.isfinite(sd) else 0)) * 1.01,
                        f'{mu:.4f}', ha='center', va='bottom', fontsize=7)

    results_ours  = run_pairwise_tests(datasets, key_ours)
    results_synb0 = run_pairwise_tests(datasets, key_synb0)
    name_idx = {n: i for i, n in enumerate(names)}

    all_tops = []
    for means, stds in [(means_ours, stds_ours), (means_synb0, stds_synb0)]:
        for m, s in zip(means, stds):
            if np.isfinite(m):
                all_tops.append(m + (s if np.isfinite(s) else 0))
    y_top = max(all_tops, default=0)
    h = y_top * 0.06 if y_top > 0 else 0.002
    bracket_y = y_top + h

    for results, x_offset in [(results_synb0, -w/2), (results_ours, +w/2)]:
        for r in results:
            i_idx = name_idx.get(r['dsetA'])
            j_idx = name_idx.get(r['dsetB'])
            if i_idx is None or j_idx is None:
                continue
            p = r['t_p']
            if not np.isfinite(p) or p >= 0.05:
                continue
            xi = i_idx + x_offset
            xj = j_idx + x_offset
            ax.plot([xi, xi, xj, xj],
                    [bracket_y, bracket_y + h*0.4, bracket_y + h*0.4, bracket_y],
                    c='k', lw=0.9)
            ax.text((xi + xj) / 2, bracket_y + h*0.45,
                    _stars(p), ha='center', va='bottom', fontsize=8)
            bracket_y += h * 1.2

def paired_method_test(rec, key_ours, key_synb0):
    """Paired test within one dataset: subject-wise Ours vs subject-wise Synb0."""
    pairs_ours = []
    pairs_synb0 = []

    for sid, metrics in rec['subj_metrics'].items():
        if sid == '__global__':
            continue

        o = metrics.get(key_ours, np.nan)
        s = metrics.get(key_synb0, np.nan)

        if np.isfinite(o) and np.isfinite(s):
            pairs_ours.append(o)
            pairs_synb0.append(s)

    ours = np.asarray(pairs_ours, dtype=float)
    synb0 = np.asarray(pairs_synb0, dtype=float)

    result = {
        'n': len(ours),
        'ours_mean': np.nan,
        'ours_std': np.nan,
        'synb0_mean': np.nan,
        'synb0_std': np.nan,
        't_p': np.nan,
        'w_p': np.nan,
    }

    if len(ours) == 0:
        return result

    result['ours_mean'] = float(np.nanmean(ours))
    result['ours_std'] = float(np.nanstd(ours))
    result['synb0_mean'] = float(np.nanmean(synb0))
    result['synb0_std'] = float(np.nanstd(synb0))

    if len(ours) >= 3:
        try:
            _, result['t_p'] = ttest_rel(ours, synb0, nan_policy='omit')
        except Exception:
            pass

        try:
            _, result['w_p'] = wilcoxon(ours, synb0)
        except Exception:
            pass

    return result

def draw_within_dataset_method_comparison(ax, datasets, key_ours, key_synb0, title):
    """Plot Ours vs Synb0 within each dataset. Significance stars are paired tests within the same dataset."""
    names = [r['name'] for r in datasets]
    stats = [paired_method_test(r, key_ours, key_synb0) for r in datasets]

    syn_means = [s['synb0_mean'] for s in stats]
    syn_stds  = [s['synb0_std'] for s in stats]
    our_means = [s['ours_mean'] for s in stats]
    our_stds  = [s['ours_std'] for s in stats]

    x = np.arange(len(names))
    w = 0.35

    b1 = ax.bar(
        x - w/2, syn_means, w, yerr=syn_stds, capsize=4,
        label='Synb0 vs TOPUP', color=METHOD_COLORS['Synb0'], alpha=0.85
    )
    b2 = ax.bar(
        x + w/2, our_means, w, yerr=our_stds, capsize=4,
        label='Ours vs TOPUP', color=METHOD_COLORS['Ours'], alpha=0.85
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha='right', fontsize=9)
    ax.set_ylabel('Mean ± std')
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.legend(fontsize=8)

    _val_label(ax, list(b1) + list(b2))

    y_values = []
    for mu, sd in zip(syn_means + our_means, syn_stds + our_stds):
        if np.isfinite(mu):
            y_values.append(mu + (sd if np.isfinite(sd) else 0))

    y_top = max(y_values, default=0.01)
    h = 0.06 * y_top if y_top > 0 else 0.002

    for i, st in enumerate(stats):
        p = st['t_p']
        if not np.isfinite(p):
            label = 'n/a'
        else:
            label = _stars(p)

        y = max(
            syn_means[i] + (syn_stds[i] if np.isfinite(syn_stds[i]) else 0),
            our_means[i] + (our_stds[i] if np.isfinite(our_stds[i]) else 0),
        )

        if not np.isfinite(y):
            continue

        y = y + h
        x1 = i - w/2
        x2 = i + w/2

        ax.plot([x1, x1, x2, x2], [y, y + h*0.4, y + h*0.4, y], c='k', lw=0.9)
        ax.text((x1 + x2) / 2, y + h*0.45, label,
                ha='center', va='bottom', fontsize=8)

    ax.set_ylim(top=y_top + 4*h)
def make_stats_tables(pdf, datasets):
    """Compare Synb0-DisCo and 3D-VDMNet subject by subject within each external cohort."""

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle(
        'Statistical Comparison: VDM MSE - Ours vs Synb0 within each dataset',
        fontsize=13, fontweight='bold', y=1.01
    )
    draw_within_dataset_method_comparison(
        ax, datasets,
        key_ours='vdm_mse_ours',
        key_synb0='vdm_mse_synb0',
        title='VDM MSE: paired subject-wise comparison'
    )
    plt.tight_layout()
    pdf.savefig(fig, dpi=DPI, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle(
        'Statistical Comparison: B0 MSE - Ours vs Synb0 within each dataset',
        fontsize=13, fontweight='bold', y=1.01
    )
    draw_within_dataset_method_comparison(
        ax, datasets,
        key_ours='b0_mse_ours',
        key_synb0='b0_mse_synb0',
        title='B0 MSE: paired subject-wise comparison'
    )
    plt.tight_layout()
    pdf.savefig(fig, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
# Cover page
def make_cover(pdf, datasets):
    fig = plt.figure(figsize=(12, 8))
    fig.patch.set_facecolor('#f0f4f8')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')
    ax.set_facecolor('#f0f4f8')
    ax.text(0.5, 0.90, 'External Dataset Comparison Report',
            transform=ax.transAxes, ha='center', fontsize=22,
            fontweight='bold', color='#1a237e')
    ax.text(0.5, 0.72, f'Datasets ({len(datasets)}):',
            transform=ax.transAxes, ha='center', fontsize=12, color='#263238')
    for i, rec in enumerate(datasets):
        n_subj   = len([k for k in rec['subj_metrics'] if k != '__global__'])
        synb0_ok = 'synb0 OK' if rec['synb0_root']    else 'synb0 NOT FOUND'
        topup_ok = 'TOPUP OK' if rec['topup_vdm_dir'] else 'TOPUP NOT FOUND'
        ax.text(0.5, 0.63 - i * 0.07,
                f'• {rec["name"]}   [{n_subj} subjects]',
                transform=ax.transAxes, ha='center', fontsize=11, color='#455a64')
    legend_elements = [
        Patch(facecolor=METHOD_COLORS['Ours'],      label='Ours'),
        Patch(facecolor=METHOD_COLORS['Synb0'],     label='Synb0'),
        Patch(facecolor=METHOD_COLORS['Distorted'], label='Distorted B0'),
        Patch(facecolor=METHOD_COLORS['TOPUP'],     label='TOPUP (reference)'),
    ]
    ax.legend(handles=legend_elements, loc='lower center', ncol=4,
              fontsize=10, framealpha=0.7,
              bbox_to_anchor=(0.5, 0.04), bbox_transform=ax.transAxes)
    pdf.savefig(fig, dpi=DPI)
    plt.close(fig)

# Main
def main():
    print(f"\nScanning: {EXTERNAL_ROOT}\n")
    datasets = collect_datasets(EXTERNAL_ROOT, INFERENCE_SUBDIR)
    if not datasets:
        print("[ERROR] No valid datasets found.")
        return

    print(f"\n{len(datasets)} dataset(s) loaded.  Writing PDF → {OUTPUT_PDF}\n")
    os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_PDF)), exist_ok=True)

    with PdfPages(OUTPUT_PDF) as pdf:
        make_cover(pdf, datasets)
        make_global_table(pdf, datasets)
        make_bar_pages(pdf, datasets)
        make_stats_tables(pdf, datasets)

        d = pdf.infodict()
        d['Title']   = 'External Dataset Comparison Report'
        d['Subject'] = 'VDM / B0 correction comparison'

    print(f"\nDone.  PDF → {OUTPUT_PDF}")

if __name__ == '__main__':
    main()
