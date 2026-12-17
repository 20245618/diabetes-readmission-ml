"""Project-wide configuration: paths, constants and plot style."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
PREDS = RESULTS / "predictions"
for _p in (TABLES, FIGURES, PREDS):
    _p.mkdir(parents=True, exist_ok=True)

RAW_CSV = DATA_RAW / "diabetic_data.csv"
IDS_MAPPING = DATA_RAW / "IDs_mapping.csv"
# SHA-256 of the official UCI archive member (checked in download_data.py)
RAW_SHA256 = "0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97"

RANDOM_STATE = 42
TARGET = "readmitted"

# Final (headline) model used in the trustworthy-decision analyses.
# Chosen on development-set CV only, before looking at the test fold:
# 'catboost' -> default CatBoost (see results/tables/bench_model_comparison.csv),
# or 'tuned_lgbm' / 'tuned_xgb' if a tuned model wins on dev CV PR-AUC.
FINAL_MODEL = "catboost"

# --- Clinical cleaning constants -------------------------------------------------
# Discharge dispositions meaning the patient died or was discharged to hospice:
# readmission is then impossible / ill-defined (standard exclusion in the literature).
EXCLUDED_DISCHARGE_IDS = {11, 13, 14, 19, 20, 21}
# Discharge / admission ids documented as "Not Mapped" / "Unknown/Invalid" / "NULL".
UNKNOWN_DISCHARGE_IDS = {18, 25, 26}
UNKNOWN_ADMISSION_SOURCE_IDS = {9, 15, 17, 20, 21}
UNKNOWN_ADMISSION_TYPE_IDS = {5, 6, 8}

# ICD-9 chapter mapping (first-level range -> chapter name).
# Follows the CDC/NCHS ICD-9-CM tabular list of diseases (diagnosis codes only).
ICD9_CHAPTERS = [
    ((1, 139), "infectious"),
    ((140, 239), "neoplasms"),
    ((240, 279), "endocrine_metabolic"),   # includes diabetes 250.xx
    ((280, 289), "blood_immune"),
    ((290, 319), "mental"),
    ((320, 389), "nervous_sense"),
    ((390, 459), "circulatory"),
    ((460, 519), "respiratory"),
    ((520, 579), "digestive"),
    ((580, 629), "genitourinary"),
    ((630, 679), "pregnancy"),
    ((680, 709), "skin_subcutaneous"),
    ((710, 739), "musculoskeletal"),
    ((740, 759), "congenital"),
    ((780, 799), "symptoms_illdefined"),
    ((800, 999), "injury_poisoning"),
]

MODEL_COLORS = {
    "LogisticRegression": "#7f7f7f",
    "RandomForest": "#2ca02c",
    "LightGBM": "#1f77b4",
    "XGBoost": "#ff7f0e",
    "CatBoost": "#9467bd",
    "MLP": "#d62728",
}


def setup_matplotlib():
    """Use a CJK-capable font so Chinese labels render on Windows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["font.size"] = 10
    return plt