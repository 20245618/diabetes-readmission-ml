"""Loads every result table/JSON once and exposes a small context object so that
all numbers quoted in the report are read directly from the saved results."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
RAW = ROOT / "data" / "raw"


def rj(name):
    with open(TABLES / name, encoding="utf-8") as f:
        return json.load(f)


def rc(name):
    return pd.read_csv(TABLES / name)


class Ctx:
    def __init__(self):
        self.audit = rj("audit_summary.json")
        self.overview = rc("audit_overview.csv")
        self.exclusions = rc("audit_exclusions.csv")
        self.missing_inf = rc("audit_missing_informative.csv")
        self.univariate = rc("audit_univariate_signal.csv")
        self.bench = rc("bench_model_comparison.csv").set_index("model")
        self.bench_rules = rc("bench_baseline_rules.csv").set_index("model")
        self.bench_folds = rc("bench_fold_metrics.csv")
        self.ablation = rc("ablation_feature_sets.csv").set_index("stage")
        self.leak_folds = rc("leakage_experiment_folds.csv")
        self.leak = rc("leakage_experiment_summary.csv").set_index("scheme")
        self.imbalance = rc("imbalance_strategies.csv").set_index("strategy")
        self.tuned = rc("tuned_model_test_metrics.csv").set_index("model") \
            if (TABLES / "tuned_model_test_metrics.csv").exists() else pd.DataFrame()
        self.tuning_lgbm = rj("tuning_lgbm_best_params.json")
        self.tuning_xgb = rj("tuning_xgb_best_params.json") \
            if (TABLES / "tuning_xgb_best_params.json").exists() else None
        self.tuning_lgbm_trials = rc("tuning_lgbm_trials.csv")
        self.tuning_xgb_trials = rc("tuning_xgb_trials.csv") \
            if (TABLES / "tuning_xgb_trials.csv").exists() else None
        self.cal = rc("calibration_metrics.csv").set_index("method")
        self.murphy = rc("calibration_murphy_decomposition.csv").set_index("method")
        self.cal_dec = rc("calibration_deciles.csv")
        self.conf = rc("conformal_summary.csv")
        self.conf_curve = rc("conformal_coverage_curve.csv")
        self.capacity = rc("selective_referral_capacity.csv")
        self.triage = rc("selective_triage_band.csv").set_index("decision")
        self.decision = rc("decision_curve.csv")
        self.cost = rc("cost_sensitive_table.csv").set_index("cost_ratio_FN_FP")
        self.shap = rc("shap_global_importance.csv")
        self.perm = rc("permutation_importance.csv")
        self.agree = rj("importance_agreement.json")
        self.shap_case = rj("shap_case_summary.json")
        self.fair = rc("fairness_by_group.csv")
        self.gaps = rc("fairness_gaps_bootstrap.csv")
        self.bootstrap = rc("bootstrap_ci.csv").set_index("metric")
        self.bootstrap_delta = rc("bootstrap_delta_vs_baselines.csv") \
            if (TABLES / "bootstrap_delta_vs_baselines.csv").exists() else pd.DataFrame()
        self.mcnemar = rc("mcnemar_tests.csv") \
            if (TABLES / "mcnemar_tests.csv").exists() else pd.DataFrame()
        self.inj = rc("robustness_missing_injection.csv") \
            if (TABLES / "robustness_missing_injection.csv").exists() else pd.DataFrame()
        self.shift = rc("robustness_age_shift.csv") \
            if (TABLES / "robustness_age_shift.csv").exists() else pd.DataFrame()
        self.single = rc("robustness_single_encounter.csv") \
            if (TABLES / "robustness_single_encounter.csv").exists() else pd.DataFrame()
        self.meta = rc("split_meta.csv")

    @staticmethod
    def f(x, nd=4):
        try:
            if x is None:
                return "-"
            return f"{float(x):.{nd}f}"
        except Exception:
            return str(x)

    @staticmethod
    def pct(x, nd=1):
        return f"{100 * float(x):.{nd}f}%"


if __name__ == "__main__":
    c = Ctx()
    print("bench models:", list(c.bench.index))
    print("tuned models:", list(getattr(c.tuned, "index", [])))
    print("ok")