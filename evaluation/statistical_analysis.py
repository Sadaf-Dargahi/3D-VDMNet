#!/usr/bin/env python3
"""Statistical analysis for Tables II and III."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

try:
    from statsmodels.stats.multitest import multipletests
except ImportError as exc:  # pragma: no cover - exercised only in incomplete environments
    raise SystemExit(
        "statsmodels is required for Holm correction. Install it with "
        "`python -m pip install statsmodels`."
    ) from exc


ALPHA = 0.05
METHOD_OURS = "3D-VDMNet"
METHOD_SYNB0 = "Synb0-DisCo"
METHOD_TOPUP = "topup"


class AnalysisError(RuntimeError):
    """Raised when an input or pairing invariant is violated."""


@dataclass(frozen=True)
class Cohort:
    group: str
    dataset: str
    display: str
    subject_metrics: Path


COHORTS = (
    Cohort(
        "Internal",
        "nimh",
        "NIMH",
        Path("indomain_inference/test_on_NIMH/test_metrics_NIMH.csv"),
    ),
    Cohort(
        "Internal",
        "qtab",
        "QTAB",
        Path("indomain_inference/test_on_twins/test_metrics_twins.csv"),
    ),
    Cohort(
        "Internal",
        "hearing_loss",
        "Hearing Loss",
        Path("indomain_inference/test_on_hearingloss/test_metrics_hearingloss.csv"),
    ),
    Cohort(
        "Internal",
        "upper_limb",
        "Upper Limb",
        Path("indomain_inference/test_on_upperlimb/test_metrics_upperlimb.csv"),
    ),
    Cohort(
        "External",
        "cs_dsi",
        "CS-DSI",
        Path("externaldata/CS-DSI/inference_csdsi/test_metrics_NIMH.csv"),
    ),
    Cohort(
        "External",
        "ageility",
        "Age-ility",
        Path("externaldata/age-ility/inference_ageility/test_metrics_ageility.csv"),
    ),
    Cohort(
        "External",
        "massive",
        "MASSIVE",
        Path("externaldata/MASSIVE/inference_massive/test_metrics_MASSIVE.csv"),
    ),
)

COHORT_BY_DATASET = {cohort.dataset: cohort for cohort in COHORTS}
EXPECTED_COUNTS = {
    "nimh": 10,
    "qtab": 10,
    "hearing_loss": 10,
    "upper_limb": 10,
    "cs_dsi": 20,
    "ageility": 131,
    "massive": 18,
}

DATASET_ALIASES = {
    "nimh": "nimh",
    "twins": "qtab",
    "qtab": "qtab",
    "hearingloss": "hearing_loss",
    "upperlimb": "upper_limb",
    "csdsi": "cs_dsi",
    "ageility": "ageility",
    "massive": "massive",
}

SPLIT_FILES = {
    "nimh": "NIMH_split.json",
    "qtab": "twins_split.json",
    "hearing_loss": "hearingloss_split.json",
    "upper_limb": "upperlimb_split.json",
}

RAW_VDM_PATH = Path("raw_vdm_mse_results/table_ii_subject_level_raw_vdm_mse.csv")
BC_INTERNAL_PATH = Path("bhattacharyya_results/bhattacharyya_coefficient_internal.csv")
BC_EXTERNAL_PATH = Path("bhattacharyya_results/bhattacharyya_coefficient_external.csv")
FA_MI_PATH = Path("EDDY/mi_t1_fa/mi_t1_fa_per_subject.csv")

OUTPUT_NAMES = (
    "table_ii_statistics.csv",
    "table_iii_statistics.csv",
    "statistical_sensitivity_massive.csv",
    "STATISTICAL_ANALYSIS_REPORT.md",
)


def compact_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def canonical_dataset(value: str) -> str:
    key = compact_name(value)
    if key not in DATASET_ALIASES:
        raise AnalysisError(f"Unrecognized dataset name: {value!r}")
    return DATASET_ALIASES[key]


def canonical_subject(value: str) -> str:
    subject = str(value).strip()
    if not subject:
        raise AnalysisError("Empty subject/session identifier in an observation row")
    subject = re.sub(r"^(?:sub|ses)[_-]", "", subject, flags=re.IGNORECASE)
    return subject


def display_dataset(dataset: str) -> str:
    return COHORT_BY_DATASET[dataset].display


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise AnalysisError(f"Required input file is missing: {path}")
    return path


def read_text_csv(path: Path, required_columns: Iterable[str]) -> pd.DataFrame:
    require_file(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.columns = [str(column).lstrip("\ufeff") for column in frame.columns]
    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        raise AnalysisError(f"{path} is missing required columns: {missing}")
    return frame


def convert_numeric(
    frame: pd.DataFrame,
    columns: Sequence[str],
    label: str,
    key_columns: Sequence[str] = ("dataset", "subject"),
) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        values = pd.to_numeric(result[column], errors="coerce")
        bad = ~np.isfinite(values.to_numpy(dtype=float))
        if bad.any():
            keys = result.loc[bad, list(key_columns)].head(10).to_dict("records")
            raise AnalysisError(
                f"{label}: missing or non-finite values in {column!r}; "
                f"affected keys (first 10): {keys}"
            )
        result[column] = values.astype(float)
    return result


def add_pair_key(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    result = frame.copy()
    result["subject"] = result["subject"].map(canonical_subject)
    result["pair_key"] = result["dataset"] + "::" + result["subject"]
    duplicated = result.duplicated("pair_key", keep=False)
    if duplicated.any():
        rows = result.loc[duplicated, ["dataset", "subject"]].to_dict("records")
        raise AnalysisError(f"{label}: duplicate dataset/subject keys: {rows[:20]}")
    return result


def load_raw_vdm(input_root: Path) -> pd.DataFrame:
    path = input_root / RAW_VDM_PATH
    columns = (
        "group",
        "dataset",
        "subject",
        "vdm_mse_ours_mm2",
        "vdm_mse_synb0_mm2",
    )
    frame = read_text_csv(path, columns)
    frame["group"] = frame["group"].str.strip().str.title()
    frame["dataset"] = frame["dataset"].map(canonical_dataset)
    frame = add_pair_key(frame, "raw physical VDM MSE")
    frame = convert_numeric(
        frame,
        ("vdm_mse_ours_mm2", "vdm_mse_synb0_mm2"),
        "raw physical VDM MSE",
    )
    return frame


def load_bhattacharyya(input_root: Path) -> pd.DataFrame:
    columns = (
        "data_group",
        "dataset",
        "subject",
        "bhattacharyya_coefficient_tu_vs_ours",
        "bhattacharyya_coefficient_tu_vs_synb0",
    )
    parts = []
    for relative in (BC_INTERNAL_PATH, BC_EXTERNAL_PATH):
        frame = read_text_csv(input_root / relative, columns)
        frame["group"] = frame["data_group"].str.strip().str.title()
        frame["dataset"] = frame["dataset"].map(canonical_dataset)
        parts.append(frame)
    combined = pd.concat(parts, ignore_index=True)
    combined = add_pair_key(combined, "Bhattacharyya coefficient")
    combined = convert_numeric(
        combined,
        (
            "bhattacharyya_coefficient_tu_vs_ours",
            "bhattacharyya_coefficient_tu_vs_synb0",
        ),
        "Bhattacharyya coefficient",
    )
    return combined


def load_subject_metrics(input_root: Path) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    required = (
        "subject",
        "mse_b0_ours",
        "mse_b0_synb0",
        "mse_b0_distorted",
        "mi_t1_topup",
        "mi_t1_ours",
        "mi_t1_synb0",
    )
    numeric_columns = required[1:]
    parts = []
    exclusions: list[dict[str, object]] = []
    for cohort in COHORTS:
        path = input_root / cohort.subject_metrics
        frame = read_text_csv(path, required)
        observation = frame["subject"].str.strip() != ""
        excluded = frame.loc[~observation]
        exclusions.append(
            {
                "file": str(cohort.subject_metrics),
                "excluded_summary_rows": int(len(excluded)),
                "summary_labels": ", ".join(
                    str(value)
                    for value in excluded.get("Unnamed: 0", pd.Series(dtype=str)).tolist()
                    if str(value).strip()
                ),
            }
        )
        frame = frame.loc[observation].copy()
        frame["group"] = cohort.group
        frame["dataset"] = cohort.dataset
        frame = add_pair_key(frame, f"subject metrics ({cohort.display})")
        frame = convert_numeric(frame, numeric_columns, f"subject metrics ({cohort.display})")
        parts.append(frame)
    combined = pd.concat(parts, ignore_index=True)
    duplicated = combined.duplicated("pair_key", keep=False)
    if duplicated.any():
        raise AnalysisError("Subject-metric files overlap on a dataset/subject key")
    return combined, exclusions


def load_fa_mi(input_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = input_root / FA_MI_PATH
    required = ("split", "dataset", "subject", "method", "MI")
    long = read_text_csv(path, required)
    split_map = {"indomain": "Internal", "external": "External"}
    unknown_splits = sorted(set(long["split"]) - set(split_map))
    if unknown_splits:
        raise AnalysisError(f"T1-to-FA MI has unknown split values: {unknown_splits}")
    long["group"] = long["split"].map(split_map)
    long["dataset"] = long["dataset"].map(canonical_dataset)
    long["subject"] = long["subject"].map(canonical_subject)
    long["method"] = long["method"].str.strip().str.lower()
    expected_methods = {"ours", "synb0", "topup"}
    unknown_methods = sorted(set(long["method"]) - expected_methods)
    if unknown_methods:
        raise AnalysisError(f"T1-to-FA MI has unknown methods: {unknown_methods}")
    long["pair_key"] = long["dataset"] + "::" + long["subject"]
    duplicated = long.duplicated(["pair_key", "method"], keep=False)
    if duplicated.any():
        rows = long.loc[duplicated, ["dataset", "subject", "method"]].to_dict("records")
        raise AnalysisError(f"T1-to-FA MI duplicate method observations: {rows[:20]}")
    long = convert_numeric(
        long,
        ("MI",),
        "T1-to-FA MI",
        key_columns=("dataset", "subject", "method"),
    )

    method_sets = long.groupby("pair_key")["method"].agg(lambda values: set(values))
    incomplete = method_sets[method_sets != expected_methods]
    if not incomplete.empty:
        raise AnalysisError(
            "T1-to-FA MI contains incomplete method triplets: "
            f"{incomplete.head(20).to_dict()}"
        )
    wide = long.pivot(index="pair_key", columns="method", values="MI").reset_index()
    identity = long.drop_duplicates("pair_key").set_index("pair_key")
    wide["group"] = wide["pair_key"].map(identity["group"])
    wide["dataset"] = wide["pair_key"].map(identity["dataset"])
    wide["subject"] = wide["pair_key"].map(identity["subject"])
    return wide, long


def keys_for(frame: pd.DataFrame, dataset: str) -> set[str]:
    return set(frame.loc[frame["dataset"] == dataset, "subject"])


def validate_expected_counts(frame: pd.DataFrame, label: str) -> None:
    observed = frame.groupby("dataset").size().to_dict()
    if observed != EXPECTED_COUNTS:
        raise AnalysisError(
            f"{label}: cohort counts do not match expected subject/session counts; "
            f"observed={observed}, expected={EXPECTED_COUNTS}"
        )


def validate_pairing_sources(
    raw: pd.DataFrame,
    bc: pd.DataFrame,
    subject_metrics: pd.DataFrame,
    fa: pd.DataFrame,
) -> dict[str, object]:
    for label, frame in (
        ("raw physical VDM MSE", raw),
        ("Bhattacharyya coefficient", bc),
        ("corrected-b0/T1-b0 metrics", subject_metrics),
        ("T1-to-FA MI", fa),
    ):
        expected_groups = frame["dataset"].map(
            lambda dataset: COHORT_BY_DATASET[dataset].group
        )
        bad = frame["group"] != expected_groups
        if bad.any():
            rows = frame.loc[bad, ["group", "dataset", "subject"]].head(20)
            raise AnalysisError(
                f"{label}: evaluation-group labels disagree with dataset identities: "
                f"{rows.to_dict('records')}"
            )

    validate_expected_counts(raw, "raw physical VDM MSE")
    validate_expected_counts(bc, "Bhattacharyya coefficient")
    validate_expected_counts(subject_metrics, "corrected-b0/T1-b0 metrics")

    for dataset in EXPECTED_COUNTS:
        reference = keys_for(raw, dataset)
        for label, frame in (
            ("Bhattacharyya coefficient", bc),
            ("corrected-b0/T1-b0 metrics", subject_metrics),
        ):
            actual = keys_for(frame, dataset)
            if actual != reference:
                raise AnalysisError(
                    f"{label}: keys differ from raw VDM keys for {dataset}; "
                    f"missing={sorted(reference-actual)}, unexpected={sorted(actual-reference)}"
                )

    for dataset in ("nimh", "qtab", "hearing_loss", "upper_limb"):
        actual = keys_for(fa, dataset)
        reference = keys_for(raw, dataset)
        if actual != reference:
            raise AnalysisError(
                f"T1-to-FA MI internal keys differ for {dataset}; "
                f"missing={sorted(reference-actual)}, unexpected={sorted(actual-reference)}"
            )

    age_reference = keys_for(raw, "ageility")
    age_fa = keys_for(fa, "ageility")
    missing_age = sorted(age_reference - age_fa)
    unexpected_age = sorted(age_fa - age_reference)
    if unexpected_age or len(missing_age) != 1:
        raise AnalysisError(
            "Age-ility T1-to-FA discrepancy is not the expected single missing acquisition; "
            f"missing={missing_age}, unexpected={unexpected_age}"
        )

    massive_reference = keys_for(raw, "massive")
    massive_fa = keys_for(fa, "massive")
    expected_massive_fa = {str(number) for number in range(1, 9)}
    if massive_fa != expected_massive_fa or not massive_fa <= massive_reference:
        raise AnalysisError(
            "MASSIVE T1-to-FA observations are not exactly sessions 1-8; "
            f"observed={sorted(massive_fa)}"
        )
    if keys_for(fa, "cs_dsi"):
        raise AnalysisError("CS-DSI unexpectedly contains T1-to-FA observations")

    return {
        "missing_ageility_fa": missing_age,
        "ageility_b0_count": len(age_reference),
        "ageility_fa_count": len(age_fa),
        "massive_b0_count": len(massive_reference),
        "massive_fa_count": len(massive_fa),
        "external_fa_count": len(age_fa) + len(massive_fa),
    }


def load_split_subjects(path: Path) -> dict[str, set[str]]:
    require_file(path)
    with path.open() as stream:
        data = json.load(stream)
    result = {}
    for split in ("train", "val", "test"):
        key = f"{split}_sids"
        if key not in data:
            raise AnalysisError(f"{path} is missing {key}")
        result[split] = {canonical_subject(value) for value in data[key]}
    return result


def validate_internal_splits(raw: pd.DataFrame, split_root: Path) -> list[dict[str, object]]:
    rows = []
    for dataset, filename in SPLIT_FILES.items():
        split = load_split_subjects(split_root / filename)
        observed = keys_for(raw, dataset)
        if observed != split["test"]:
            raise AnalysisError(
                f"Internal observations do not equal the held-out test set for {dataset}; "
                f"missing={sorted(split['test']-observed)}, "
                f"unexpected={sorted(observed-split['test'])}"
            )
        train_overlap = observed & split["train"]
        val_overlap = observed & split["val"]
        if train_overlap or val_overlap:
            raise AnalysisError(
                f"Training/validation leakage for {dataset}: "
                f"train={sorted(train_overlap)}, val={sorted(val_overlap)}"
            )
        rows.append(
            {
                "dataset": display_dataset(dataset),
                "n_test": len(observed),
                "train_overlap": 0,
                "validation_overlap": 0,
                "split_file": filename,
            }
        )
    return rows


def manual_holm(p_values: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Independent Holm step-down implementation used only for verification."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or p.size == 0 or not np.isfinite(p).all():
        raise AnalysisError("Holm correction received invalid p-values")
    order = np.argsort(p, kind="mergesort")
    adjusted = np.empty_like(p)
    running = 0.0
    count = len(p)
    for rank, index in enumerate(order):
        running = max(running, (count - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted, adjusted < ALPHA


def apply_holm(frame: pd.DataFrame, family_name: str) -> pd.DataFrame:
    result = frame.copy()
    p_values = result["raw_p_value"].to_numpy(dtype=float)
    reject, adjusted, _, _ = multipletests(p_values, alpha=ALPHA, method="holm")
    manual_adjusted, manual_reject = manual_holm(p_values)
    if not np.allclose(adjusted, manual_adjusted, rtol=0.0, atol=1e-15):
        raise AnalysisError(
            f"Independent Holm verification failed for {family_name}: "
            f"statsmodels={adjusted}, manual={manual_adjusted}"
        )
    if not np.array_equal(reject, manual_reject):
        raise AnalysisError(f"Independent Holm decisions differ for {family_name}")
    result["holm_adjusted_p_value"] = adjusted
    result["holm_adjusted_p_value_independent"] = manual_adjusted
    result["holm_verification_match"] = True
    result["significant_holm_0_05"] = reject
    result["alpha"] = ALPHA
    return result


def direction_text(mean_difference: float, method_a: str, method_b: str) -> str:
    if mean_difference < 0:
        return f"{method_a} lower than {method_b}"
    if mean_difference > 0:
        return f"{method_a} higher than {method_b}"
    return "no mean difference"


def table_ii_metric_frames(
    raw: pd.DataFrame,
    bc: pd.DataFrame,
    subject_metrics: pd.DataFrame,
) -> list[dict[str, object]]:
    return [
        {
            "metric": "Raw VDM MSE (mm^2)",
            "frame": raw,
            "ours": "vdm_mse_ours_mm2",
            "other": "vdm_mse_synb0_mm2",
            "better": "lower",
        },
        {
            "metric": "Bhattacharyya coefficient",
            "frame": bc,
            "ours": "bhattacharyya_coefficient_tu_vs_ours",
            "other": "bhattacharyya_coefficient_tu_vs_synb0",
            "better": "higher",
        },
        {
            "metric": "Corrected-b0 MSE",
            "frame": subject_metrics,
            "ours": "mse_b0_ours",
            "other": "mse_b0_synb0",
            "better": "lower",
        },
    ]


def better_method(mean_difference: float, preferred_direction: str) -> str:
    if mean_difference == 0:
        return "Tie"
    ours_better = (preferred_direction == "lower" and mean_difference < 0) or (
        preferred_direction == "higher" and mean_difference > 0
    )
    return METHOD_OURS if ours_better else METHOD_SYNB0


def run_table_ii(
    raw: pd.DataFrame,
    bc: pd.DataFrame,
    subject_metrics: pd.DataFrame,
    exclude_massive: bool = False,
) -> pd.DataFrame:
    rows = []
    for group in ("Internal", "External"):
        for specification in table_ii_metric_frames(raw, bc, subject_metrics):
            selected = specification["frame"].loc[
                specification["frame"]["group"] == group
            ].copy()
            if exclude_massive and group == "External":
                selected = selected.loc[selected["dataset"] != "massive"]
            x = selected[str(specification["ours"])].to_numpy(dtype=float)
            y = selected[str(specification["other"])].to_numpy(dtype=float)
            if len(x) != len(y) or len(x) < 2:
                raise AnalysisError(
                    f"Invalid Table II pairing for {group}/{specification['metric']}"
                )
            test = wilcoxon(
                x,
                y,
                zero_method="wilcox",
                correction=False,
                alternative="two-sided",
                method="auto",
            )
            differences = x - y
            mean_difference = float(np.mean(differences))
            median_difference = float(np.median(differences))
            rows.append(
                {
                    "family": "Table II",
                    "evaluation_group": group,
                    "metric": specification["metric"],
                    "method_a": METHOD_OURS,
                    "method_b": METHOD_SYNB0,
                    "n_pairs": len(x),
                    "test": "Wilcoxon signed-rank",
                    "alternative": "two-sided",
                    "statistic": float(test.statistic),
                    "raw_p_value": float(test.pvalue),
                    "difference_definition": f"{METHOD_OURS} - {METHOD_SYNB0}",
                    "mean_paired_difference": mean_difference,
                    "median_paired_difference": median_difference,
                    "direction": direction_text(
                        mean_difference, METHOD_OURS, METHOD_SYNB0
                    ),
                    "better_descriptive_method": better_method(
                        mean_difference, str(specification["better"])
                    ),
                    "preferred_metric_direction": specification["better"],
                    "datasets_included": ";".join(
                        display_dataset(dataset)
                        for dataset in sorted(
                            selected["dataset"].unique(),
                            key=lambda value: list(COHORT_BY_DATASET).index(value),
                        )
                    ),
                }
            )
    result = apply_holm(pd.DataFrame(rows), "Table II six-test family")
    result["manuscript_marker"] = np.where(result["significant_holm_0_05"], "*", "")
    return result


def run_table_iii(
    subject_metrics: pd.DataFrame,
    fa: pd.DataFrame,
    exclude_massive: bool = False,
) -> pd.DataFrame:
    rows = []
    outcomes = (
        (
            "T1-to-corrected-b0 MI",
            subject_metrics,
            {"ours": "mi_t1_ours", "synb0": "mi_t1_synb0", "topup": "mi_t1_topup"},
        ),
        (
            "T1-to-FA MI",
            fa,
            {"ours": "ours", "synb0": "synb0", "topup": "topup"},
        ),
    )
    comparisons = (
        ("ours", METHOD_OURS, "*"),
        ("synb0", METHOD_SYNB0, "+"),
    )
    for group in ("Internal", "External"):
        for metric, frame, columns in outcomes:
            selected = frame.loc[frame["group"] == group].copy()
            if exclude_massive and group == "External":
                selected = selected.loc[selected["dataset"] != "massive"]
            for method_key, method_display, marker in comparisons:
                x = selected[columns[method_key]].to_numpy(dtype=float)
                y = selected[columns["topup"]].to_numpy(dtype=float)
                if len(x) != len(y) or len(x) < 2:
                    raise AnalysisError(f"Invalid Table III pairing for {group}/{metric}")
                test = ttest_rel(x, y, nan_policy="raise", alternative="two-sided")
                differences = x - y
                mean_difference = float(np.mean(differences))
                rows.append(
                    {
                        "family": "Table III",
                        "evaluation_group": group,
                        "metric": metric,
                        "method_a": method_display,
                        "method_b": METHOD_TOPUP,
                        "n_pairs": len(x),
                        "test": "paired t-test",
                        "alternative": "two-sided",
                        "statistic": float(test.statistic),
                        "raw_p_value": float(test.pvalue),
                        "difference_definition": f"{method_display} - {METHOD_TOPUP}",
                        "mean_paired_difference": mean_difference,
                        "median_paired_difference": float(np.median(differences)),
                        "direction": direction_text(
                            mean_difference, method_display, METHOD_TOPUP
                        ),
                        "marker_if_significant": marker,
                        "datasets_included": ";".join(
                            display_dataset(dataset)
                            for dataset in sorted(
                                selected["dataset"].unique(),
                                key=lambda value: list(COHORT_BY_DATASET).index(value),
                            )
                        ),
                    }
                )
    result = apply_holm(pd.DataFrame(rows), "Table III eight-test family")
    result["manuscript_marker"] = np.where(
        result["significant_holm_0_05"], result["marker_if_significant"], ""
    )
    return result


def cohort_descriptives(
    frame: pd.DataFrame,
    value_columns: dict[str, str],
) -> pd.DataFrame:
    rows = []
    for (group, dataset), selected in frame.groupby(["group", "dataset"], sort=False):
        row: dict[str, object] = {
            "group": group,
            "dataset": dataset,
            "display": display_dataset(dataset),
            "n": len(selected),
        }
        for label, column in value_columns.items():
            values = selected[column].to_numpy(dtype=float)
            row[f"{label}_mean"] = float(np.mean(values))
            row[f"{label}_sd"] = float(np.std(values, ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def group_average_descriptives(
    cohort_summary: pd.DataFrame,
    value_labels: Sequence[str],
) -> pd.DataFrame:
    rows = []
    for group, selected in cohort_summary.groupby("group", sort=False):
        row: dict[str, object] = {
            "group": group,
            "dataset": "average",
            "display": "Average",
            "n": int(selected["n"].sum()),
            "cohort_count": len(selected),
        }
        for label in value_labels:
            cohort_means = selected[f"{label}_mean"].to_numpy(dtype=float)
            row[f"{label}_mean"] = float(np.mean(cohort_means))
            row[f"{label}_sd"] = float(np.std(cohort_means, ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def format_mean_sd(mean: float, sd: float, scale: float = 1.0, digits: int = 2) -> str:
    return f"{mean * scale:.{digits}f} $\\pm$ {sd * scale:.{digits}f}"


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    def clean(value: object) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(clean(value) for value in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend(
        "| " + " | ".join(clean(value) for value in row) + " |" for row in rows
    )
    return "\n".join(lines)


def result_table(frame: pd.DataFrame) -> str:
    rows = []
    for row in frame.itertuples(index=False):
        rows.append(
            (
                row.evaluation_group,
                row.metric,
                f"{row.method_a} vs {row.method_b}",
                row.n_pairs,
                f"{row.statistic:.10g}",
                f"{row.raw_p_value:.12g}",
                f"{row.holm_adjusted_p_value:.12g}",
                "yes" if row.significant_holm_0_05 else "no",
                f"{row.mean_paired_difference:.10g}",
                f"{row.median_paired_difference:.10g}",
                row.direction,
                row.manuscript_marker or "--",
            )
        )
    return markdown_table(
        (
            "Group",
            "Metric",
            "Comparison",
            "n",
            "Statistic",
            "Raw p",
            "Holm p",
            "Significant",
            "Mean difference",
            "Median difference",
            "Direction",
            "Marker",
        ),
        rows,
    )


def input_summary_table(frames: dict[str, pd.DataFrame]) -> str:
    entries = (
        (
            RAW_VDM_PATH,
            "group, dataset, subject, vdm_mse_ours_mm2, vdm_mse_synb0_mm2",
            frames["raw"],
        ),
        (
            BC_INTERNAL_PATH,
            "data_group, dataset, subject, bhattacharyya_coefficient_tu_vs_ours, bhattacharyya_coefficient_tu_vs_synb0",
            frames["bc"].loc[frames["bc"]["group"] == "Internal"],
        ),
        (
            BC_EXTERNAL_PATH,
            "data_group, dataset, subject, bhattacharyya_coefficient_tu_vs_ours, bhattacharyya_coefficient_tu_vs_synb0",
            frames["bc"].loc[frames["bc"]["group"] == "External"],
        ),
        (
            Path("seven cohort-specific test_metrics_*.csv files"),
            "subject, mse_b0_ours, mse_b0_synb0, mse_b0_distorted, mi_t1_topup, mi_t1_ours, mi_t1_synb0",
            frames["subject_metrics"],
        ),
        (
            FA_MI_PATH,
            "split, dataset, subject, method, MI",
            frames["fa"],
        ),
    )
    rows = []
    for relative, columns, frame in entries:
        coverage = "; ".join(
            f"{display_dataset(dataset)}={count}"
            for dataset, count in frame.groupby("dataset").size().items()
        )
        rows.append((f"`INPUT_ROOT/{relative}`", columns, coverage, len(frame)))
    return markdown_table(("Input", "Relevant columns", "Cohort coverage", "Rows/pairs"), rows)


def build_table_ii_descriptives(
    raw: pd.DataFrame,
    bc: pd.DataFrame,
    subject_metrics: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_summary = cohort_descriptives(
        raw, {"vdm_ours": "vdm_mse_ours_mm2", "vdm_synb0": "vdm_mse_synb0_mm2"}
    )
    bc_summary = cohort_descriptives(
        bc,
        {
            "bc_ours": "bhattacharyya_coefficient_tu_vs_ours",
            "bc_synb0": "bhattacharyya_coefficient_tu_vs_synb0",
        },
    )
    b0_summary = cohort_descriptives(
        subject_metrics,
        {
            "b0_ours": "mse_b0_ours",
            "b0_synb0": "mse_b0_synb0",
            "b0_distorted": "mse_b0_distorted",
        },
    )
    keys = ["group", "dataset", "display", "n"]
    cohort = raw_summary.merge(bc_summary, on=keys).merge(b0_summary, on=keys)
    labels = (
        "vdm_ours",
        "vdm_synb0",
        "bc_ours",
        "bc_synb0",
        "b0_ours",
        "b0_synb0",
        "b0_distorted",
    )
    average = group_average_descriptives(cohort, labels)
    return cohort, average


def build_table_iii_descriptives(
    subject_metrics: pd.DataFrame,
    fa: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    b0_cohort = cohort_descriptives(
        subject_metrics,
        {"ours": "mi_t1_ours", "synb0": "mi_t1_synb0", "topup": "mi_t1_topup"},
    )
    fa_cohort = cohort_descriptives(
        fa, {"ours": "ours", "synb0": "synb0", "topup": "topup"}
    )
    labels = ("ours", "synb0", "topup")
    b0_average = group_average_descriptives(b0_cohort, labels)
    fa_average = group_average_descriptives(fa_cohort, labels)
    return b0_cohort, b0_average, fa_cohort, fa_average


def descriptive_markdown(
    cohort: pd.DataFrame,
    average: pd.DataFrame,
    labels: Sequence[str],
    scales: dict[str, float] | None = None,
) -> str:
    scales = scales or {}
    rows = []
    combined = pd.concat([cohort, average], ignore_index=True)
    group_order = {"Internal": 0, "External": 1}
    dataset_order = {cohort.dataset: index for index, cohort in enumerate(COHORTS)}
    combined = combined.assign(
        _group=combined["group"].map(group_order),
        _dataset=combined["dataset"].map(lambda value: 99 if value == "average" else dataset_order[value]),
    ).sort_values(["_group", "_dataset"])
    for row in combined.itertuples(index=False):
        cells = [row.group, row.display, row.n]
        for label in labels:
            cells.append(
                format_mean_sd(
                    getattr(row, f"{label}_mean"),
                    getattr(row, f"{label}_sd"),
                    scale=scales.get(label, 1.0),
                )
            )
        rows.append(cells)
    return markdown_table(("Group", "Dataset", "n", *labels), rows)


def sensitivity_material(primary: pd.DataFrame, sensitivity: pd.DataFrame) -> tuple[bool, list[str]]:
    primary_keyed = primary.set_index(
        ["family", "evaluation_group", "metric", "method_a", "method_b"]
    )
    sensitivity_keyed = sensitivity.set_index(
        ["family", "evaluation_group", "metric", "method_a", "method_b"]
    )
    messages = []
    material = False
    for key in primary_keyed.index:
        before = bool(primary_keyed.loc[key, "significant_holm_0_05"])
        after = bool(sensitivity_keyed.loc[key, "significant_holm_0_05"])
        if before != after:
            material = True
            messages.append(f"{key}: significance changed from {before} to {after}")
    if not messages:
        messages.append("No Holm-adjusted significance decision changed.")
    return material, messages


def make_report(
    frames: dict[str, pd.DataFrame],
    summary_exclusions: list[dict[str, object]],
    pairing_audit: dict[str, object],
    split_audit: list[dict[str, object]],
    table_ii: pd.DataFrame,
    table_iii: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> str:
    table_ii_cohort, table_ii_average = build_table_ii_descriptives(
        frames["raw"], frames["bc"], frames["subject_metrics"]
    )
    b0_cohort, b0_average, fa_cohort, fa_average = build_table_iii_descriptives(
        frames["subject_metrics"], frames["fa"]
    )
    combined_primary = pd.concat([table_ii, table_iii], ignore_index=True)
    sensitivity_is_material, sensitivity_messages = sensitivity_material(
        combined_primary, sensitivity
    )
    raw_group_counts = frames["raw"].groupby("group").size().to_dict()
    fa_group_counts = frames["fa"].groupby("group").size().to_dict()
    missing_ageility_fa_count = len(pairing_audit["missing_ageility_fa"])
    sensitivity_external = sensitivity.loc[
        sensitivity["evaluation_group"] == "External"
    ]

    lines = [
        "# Statistical analysis report",
        "",
        "## Methods",
        "",
        "Table II uses six pooled two-sided paired Wilcoxon signed-rank tests comparing "
        "3D-VDMNet with Synb0-DisCo: three metrics for each of the internal and external "
        "groups. Table III uses eight two-sided paired t-tests comparing 3D-VDMNet and "
        "Synb0-DisCo separately with topup: two metrics for each group. Holm correction "
        "is applied separately to the six Table II tests and the eight Table III tests.",
        "",
        "Pairing uses the canonical dataset name and subject or session identifier. "
        "All tested pairs must be complete, finite, and unique.",
        "",
        "## Input validation",
        "",
        input_summary_table(frames),
        "",
        markdown_table(
            ("Dataset", "Held-out n", "Train overlap", "Validation overlap", "Split file"),
            [
                (
                    row["dataset"],
                    row["n_test"],
                    row["train_overlap"],
                    row["validation_overlap"],
                    row["split_file"],
                )
                for row in split_audit
            ],
        ),
        "",
        f"Raw VDM, Bhattacharyya, and corrected-b0/T1-b0 inputs contain "
        f"{raw_group_counts['Internal']} internal and {raw_group_counts['External']} "
        "external paired observations with matching keys. T1-to-FA inputs contain "
        f"{fa_group_counts['Internal']} internal and "
        f"{pairing_audit['external_fa_count']} external paired observations.",
        "",
        "Non-observation summary rows excluded from testing:",
        "",
        markdown_table(
            ("File", "Excluded rows", "Labels"),
            [
                (row["file"], row["excluded_summary_rows"], row["summary_labels"])
                for row in summary_exclusions
            ],
        ),
        "",
        "## Table II",
        "",
        result_table(table_ii),
        "",
        "### Descriptive summaries",
        "",
        descriptive_markdown(
            table_ii_cohort,
            table_ii_average,
            (
                "vdm_ours",
                "vdm_synb0",
                "bc_ours",
                "bc_synb0",
                "b0_ours",
                "b0_synb0",
                "b0_distorted",
            ),
            scales={
                "bc_ours": 100,
                "bc_synb0": 100,
                "b0_ours": 1000,
                "b0_synb0": 1000,
                "b0_distorted": 1000,
            },
        ),
        "",
        "VDM MSE is reported in mm². Bhattacharyya coefficients are scaled by "
        "100 and corrected-b0 MSE values by 1000 in this descriptive table.",
        "",
        "## Table III",
        "",
        result_table(table_iii),
        "",
        "### T1-to-corrected-b0 descriptive summaries",
        "",
        descriptive_markdown(b0_cohort, b0_average, ("ours", "synb0", "topup")),
        "",
        "### T1-to-FA descriptive summaries",
        "",
        descriptive_markdown(fa_cohort, fa_average, ("ours", "synb0", "topup")),
        "",
        "## Sample counts",
        "",
        f"Age-ility contributes {pairing_audit['ageility_b0_count']} observations to "
        "b0-based analyses and "
        f"{pairing_audit['ageility_fa_count']} complete T1-to-FA method triplets. "
        f"The validated number of missing Age-ility FA observations is "
        f"{missing_ageility_fa_count}.",
        "",
        f"MASSIVE contributes {pairing_audit['massive_b0_count']} observations to "
        "b0-based analyses and "
        f"{pairing_audit['massive_fa_count']} T1-to-FA sessions (sessions 1-8). "
        f"The resulting external T1-to-FA sample count is "
        f"{pairing_audit['external_fa_count']}.",
        "",
        "## MASSIVE sensitivity analysis",
        "",
        "The sensitivity analysis excludes MASSIVE from the external pools and "
        "reconstructs both Holm families; internal results are unchanged.",
        "",
        result_table(sensitivity_external),
        "",
        " ".join(sensitivity_messages),
        "",
        "This sensitivity analysis "
        + (
            "changes at least one Holm-adjusted significance decision."
            if sensitivity_is_material
            else "does not change any Holm-adjusted significance decision."
        ),
        "",
        "## Validation and limitations",
        "",
        "Holm-adjusted p-values and rejection decisions were verified against an "
        "independent step-down implementation.",
        "",
        "MASSIVE observations are repeated sessions from one participant, so the "
        "usual independence assumption does not hold for that cohort. The paired "
        "t-tests also assume approximately normal paired differences.",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        required=True,
        help="Root containing saved subject/session-level result CSVs",
    )
    parser.add_argument(
        "--split-root",
        type=Path,
        required=True,
        help="Directory containing NIMH/twins/hearingloss/upperlimb split JSON files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for the four generated analysis outputs",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace outputs previously generated by this standalone script",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_root = args.input_root.resolve()
    split_root = args.split_root.resolve()
    output_dir = args.output_dir.resolve()

    if not input_root.is_dir():
        raise AnalysisError(f"Input root is not a directory: {input_root}")
    if not split_root.is_dir():
        raise AnalysisError(f"Split root is not a directory: {split_root}")
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = {name: output_dir / name for name in OUTPUT_NAMES}
    existing = [str(path) for path in outputs.values() if path.exists()]
    if existing and not args.overwrite:
        raise AnalysisError(
            "Refusing to overwrite existing generated outputs. Use --overwrite only for outputs "
            f"created by this script: {existing}"
        )

    raw = load_raw_vdm(input_root)
    bc = load_bhattacharyya(input_root)
    subject_metrics, summary_exclusions = load_subject_metrics(input_root)
    fa, _fa_long = load_fa_mi(input_root)
    pairing_audit = validate_pairing_sources(raw, bc, subject_metrics, fa)
    split_audit = validate_internal_splits(raw, split_root)

    table_ii = run_table_ii(raw, bc, subject_metrics)
    table_iii = run_table_iii(subject_metrics, fa)
    sensitivity_ii = run_table_ii(raw, bc, subject_metrics, exclude_massive=True)
    sensitivity_iii = run_table_iii(subject_metrics, fa, exclude_massive=True)
    sensitivity = pd.concat([sensitivity_ii, sensitivity_iii], ignore_index=True)
    sensitivity.insert(0, "analysis", "sensitivity_excluding_massive")

    table_ii.to_csv(outputs["table_ii_statistics.csv"], index=False)
    table_iii.to_csv(outputs["table_iii_statistics.csv"], index=False)
    sensitivity.to_csv(outputs["statistical_sensitivity_massive.csv"], index=False)

    frames = {
        "raw": raw,
        "bc": bc,
        "subject_metrics": subject_metrics,
        "fa": fa,
    }
    report = make_report(
        frames,
        summary_exclusions,
        pairing_audit,
        split_audit,
        table_ii,
        table_iii,
        sensitivity,
    )
    outputs["STATISTICAL_ANALYSIS_REPORT.md"].write_text(report)

    print("Statistical analysis completed successfully.")
    print(f"Table II tests: {len(table_ii)}")
    print(f"Table III tests: {len(table_iii)}")
    print(f"Sensitivity rows: {len(sensitivity)}")
    for path in outputs.values():
        print(path)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AnalysisError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
