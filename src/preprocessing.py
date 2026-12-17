"""Stage 2 - Cleaning, feature engineering, feature sets and leakage-free splitting.

The module exposes pure functions so that every downstream script (benchmark,
ablation, calibration, ...) builds exactly the same design matrix.

Feature sets (nested, used for the ablation study):
  S1_base     : raw admissible fields only (identifiers / constants dropped)
  S2_util     : S1 + utilisation & complexity engineered features
  S3_icd      : S2 + ICD-9 chapter mapping (raw diagnosis codes replaced)
  S4_full     : S3 + medication-class aggregation + lab testing flags (final)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    RAW_CSV, EXCLUDED_DISCHARGE_IDS, ICD9_CHAPTERS, RANDOM_STATE, TARGET, TABLES,
)

# ---------------------------------------------------------------------------
# Column groups
# ---------------------------------------------------------------------------
ID_COLS = ["encounter_id", "patient_nbr"]
CONST_COLS = ["examide", "citoglipton"]                    # 100% "No"
NEAR_CONST_COLS = [                                        # >= 99.95% one value
    "acetohexamide", "tolbutamide", "miglitol", "troglitazone", "tolazamide",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]
DROP_COLS = ["weight"]  # 96.9% missing, carry no signal (see audit_missing_informative)

NUMERIC_RAW = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]
CAT_RAW = [
    "race", "gender", "age", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "max_glu_serum", "A1Cresult", "change", "diabetesMed",
    "insulin", "medical_specialty", "payer_code",
]
DIAG_RAW = ["diag_1", "diag_2", "diag_3"]

# drug columns that are actually prescribed (non-"No" in >= 0.1% of encounters)
DRUG_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "glipizide", "glyburide", "pioglitazone", "rosiglitazone", "acarbose", "insulin",
    "glyburide-metformin",
]
DRUG_CLASSES = {
    "metformin": ["metformin", "glyburide-metformin"],
    "sulfonylurea": ["glimepiride", "glipizide", "glyburide", "chlorpropamide"],
    "meglitinide": ["repaglinide", "nateglinide"],
    "tzd": ["pioglitazone", "rosiglitazone"],
    "alpha_glucosidase": ["acarbose"],
    "insulin": ["insulin"],
}

NUMERIC_ENG = [
    "total_prior_visits", "log_total_prior_visits", "prior_inpatient_ratio",
    "prior_emergency_ratio", "med_per_day", "lab_per_day", "proc_per_day",
    "polypharmacy", "log_medications", "had_prior_inpatient", "repeat_ed_user",
]
ICD_FEATS = ["diag1_chapter", "diag2_chapter", "diag3_chapter", "n_distinct_chapters",
             "diabetes_diag_count", "has_diabetes_diag"]
MED_FEATS_NUM = ["n_active_diabetes_drugs", "n_drugs_up", "n_drugs_down", "n_drug_classes",
                 "on_sulfonylurea", "on_tzd", "on_metformin", "insulin_dose_changed"]
MED_FEATS_CAT = ["lab_test_pattern"]
MED_LABELS_NUM = ["a1c_ordinal", "glu_ordinal"]

SENSITIVE = ["race", "gender", "age"]


def load_clean(path: Path = RAW_CSV) -> pd.DataFrame:
    """Load, drop invalid records, build the binary label and the sensitive fields."""
    df = pd.read_csv(path, na_values="?", keep_default_na=False, low_memory=False)
    # drop: died / hospice discharges (readmission impossible) and invalid gender
    keep = (~df["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_IDS)) & (df["gender"] != "Unknown/Invalid")
    df = df.loc[keep].reset_index(drop=True)
    df["y"] = (df[TARGET] == "<30").astype(int)
    return df


def icd9_chapter(code) -> str:
    """Map an ICD-9-CM diagnosis code to its first-level clinical chapter."""
    if pd.isna(code):
        return "missing"
    s = str(code).strip().upper()
    if s in ("", "?"):
        return "missing"
    if s[0] in ("V", "E"):
        return "supplementary"
    try:
        n = int(float(s))
    except ValueError:
        return "other"
    for (lo, hi), name in ICD9_CHAPTERS:
        if lo <= n <= hi:
            return name
    return "other"


def _is_diabetes(code) -> int:
    if pd.isna(code):
        return 0
    return int(str(code).strip().startswith("250"))


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add all engineered columns to a cleaned dataframe (returns a copy)."""
    d = df.copy()
    # ---------- S2: utilisation & complexity ---------------------------------
    d["total_prior_visits"] = d["number_outpatient"] + d["number_emergency"] + d["number_inpatient"]
    d["log_total_prior_visits"] = np.log1p(d["total_prior_visits"])
    d["prior_inpatient_ratio"] = d["number_inpatient"] / (d["total_prior_visits"] + 1)
    d["prior_emergency_ratio"] = d["number_emergency"] / (d["total_prior_visits"] + 1)
    d["med_per_day"] = d["num_medications"] / d["time_in_hospital"]
    d["lab_per_day"] = d["num_lab_procedures"] / d["time_in_hospital"]
    d["proc_per_day"] = d["num_procedures"] / d["time_in_hospital"]
    d["polypharmacy"] = (d["num_medications"] >= 15).astype(int)
    d["log_medications"] = np.log1p(d["num_medications"])
    d["had_prior_inpatient"] = (d["number_inpatient"] > 0).astype(int)
    d["repeat_ed_user"] = (d["number_emergency"] > 1).astype(int)

    # ---------- S3: ICD-9 chapter features -------------------------------------
    for i, c in enumerate(DIAG_RAW, start=1):
        d[f"diag{i}_chapter"] = d[c].map(icd9_chapter)
    ch = d[[f"diag{i}_chapter" for i in (1, 2, 3)]]
    d["n_distinct_chapters"] = ch.replace("missing", np.nan).nunique(axis=1).fillna(0).astype(int)
    d["diabetes_diag_count"] = d[DIAG_RAW].apply(lambda col: col.map(_is_diabetes)).sum(axis=1).astype(int)
    d["has_diabetes_diag"] = (d["diabetes_diag_count"] > 0).astype(int)

    # ---------- S4: medication classes + lab testing ----------------------------
    active = {c: (d[c] != "No") for c in DRUG_COLS}
    act_mat = pd.DataFrame(active)
    d["n_active_diabetes_drugs"] = act_mat.sum(axis=1).astype(int)
    d["n_drugs_up"] = (d[DRUG_COLS] == "Up").sum(axis=1).astype(int)
    d["n_drugs_down"] = (d[DRUG_COLS] == "Down").sum(axis=1).astype(int)
    cls_mat = pd.DataFrame({k: act_mat[v].any(axis=1) for k, v in DRUG_CLASSES.items()})
    d["n_drug_classes"] = cls_mat.sum(axis=1).astype(int)
    d["on_sulfonylurea"] = cls_mat["sulfonylurea"].astype(int)
    d["on_tzd"] = cls_mat["tzd"].astype(int)
    d["on_metformin"] = cls_mat["metformin"].astype(int)
    d["insulin_dose_changed"] = d["insulin"].isin(["Up", "Down"]).astype(int)

    a1c = d["A1Cresult"].map({"None": 0, "Norm": 1, ">7": 2, ">8": 3}).astype(float)
    glu = d["max_glu_serum"].map({"None": 0, "Norm": 1, ">200": 2, ">300": 3}).astype(float)
    d["a1c_ordinal"] = a1c
    d["glu_ordinal"] = glu
    tested_a1c = d["A1Cresult"] != "None"
    tested_glu = d["max_glu_serum"] != "None"
    d["lab_test_pattern"] = np.select(
        [tested_a1c & tested_glu, tested_a1c & ~tested_glu, ~tested_a1c & tested_glu],
        ["both", "a1c_only", "glu_only"], default="none",
    )
    return d


def feature_columns(stage: str, d: pd.DataFrame):
    """Return (numeric_cols, categorical_cols) for a feature-set stage."""
    assert stage in ("S1_base", "S2_util", "S3_icd", "S4_full")
    num = list(NUMERIC_RAW)
    cat = list(CAT_RAW)
    if stage == "S1_base":
        cat = cat + DIAG_RAW
        return num, cat
    num = num + NUMERIC_ENG
    if stage == "S2_util":
        cat = cat + DIAG_RAW
        return num, cat
    # S3 and S4 replace the raw codes by chapters
    cat = cat + ["diag1_chapter", "diag2_chapter", "diag3_chapter"]
    num = num + ["n_distinct_chapters", "diabetes_diag_count", "has_diabetes_diag"]
    if stage == "S3_icd":
        return num, cat
    num = num + ["n_active_diabetes_drugs", "n_drugs_up", "n_drugs_down", "n_drug_classes",
                 "on_sulfonylurea", "on_tzd", "on_metformin", "insulin_dose_changed",
                 "a1c_ordinal", "glu_ordinal"]
    cat = cat + ["lab_test_pattern"]
    return num, cat


def get_design(stage: str = "S4_full"):
    """Returns X (DataFrame), y (Series), meta (DataFrame with ids/sensitive/fold)."""
    d = engineer(load_clean())
    num, cat = feature_columns(stage, d)
    X = d[num + cat].copy()
    for c in cat:
        X[c] = X[c].fillna("Missing").astype(str).astype("category")
    y = d["y"].astype(int)
    meta = d[["encounter_id", "patient_nbr", "y", "race", "gender", "age"]].copy()
    meta = meta.join(d[["admission_type_id", "discharge_disposition_id", "time_in_hospital"]])
    return X, y, meta


def add_patient_folds(meta: pd.DataFrame, n_splits: int = 5, seed: int = RANDOM_STATE) -> pd.Series:
    """Assign each encounter to a fold so that all encounters of a patient share the fold.

    Patient-level stratification label: whether the patient ever had a <30 readmission.
    Returns a Series aligned to meta.index with integer fold ids; fold 0 is the held-out test fold.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    pat = meta.groupby("patient_nbr")["y"].max().reset_index()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pat_fold = pd.Series(-1, index=pat["patient_nbr"].values, dtype=int)
    for k, (_, te) in enumerate(sgkf.split(pat[["patient_nbr"]], pat["y"], groups=pat["patient_nbr"])):
        pat_fold.iloc[te] = k
    fold = meta["patient_nbr"].map(pat_fold).astype(int).values
    return pd.Series(fold, index=meta.index, name="fold")


if __name__ == "__main__":
    X, y, meta = get_design("S4_full")
    meta["fold"] = add_patient_folds(meta)
    meta.to_csv(TABLES / "design_meta_with_folds.csv", index=False, encoding="utf-8-sig")
    print("design matrix:", X.shape, "| positives:", int(y.sum()), f"({y.mean():.4f})")
    print("fold sizes:\n", meta["fold"].value_counts().sort_index())
    print("dtypes:\n", X.dtypes.value_counts())
    # leakage check: no patient appears in more than one fold
    n_folds_per_patient = meta.groupby("patient_nbr")["fold"].nunique()
    print("max folds per patient:", int(n_folds_per_patient.max()))
    print(meta.groupby("fold")["y"].agg(["size", "mean"]))