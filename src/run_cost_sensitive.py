"""Stage 4b - Cost-sensitive decision analysis and decision-curve analysis (Protocol A).

Outputs
  decision_curve.csv          - net benefit vs threshold probability on the test fold
  cost_sensitive_table.csv    - expected cost across cost ratios C_FN:C_FP for several strategies
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES, PREDS, FINAL_MODEL  # noqa: E402
from models import final_pred_files  # noqa: E402


def cost(y, pred, r):
    """Expected misclassification cost with C_FN = r, C_FP = 1."""
    y = y.astype(int); pred = pred.astype(int)
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    return (r * fn + fp) / len(y), fn, fp


def main():
    y_dev = np.load(PREDS / "bench_y_dev.npy")
    y_te = np.load(PREDS / "bench_y_test.npy")
    oof_name, test_name = final_pred_files(FINAL_MODEL)
    oof = np.load(PREDS / oof_name)
    p_te = np.load(PREDS / test_name)
    pi = float(y_te.mean())
    print("final model:", FINAL_MODEL, "| test prevalence:", round(pi, 4))

    # ---------- decision curve ------------------------------------------------
    from preprocessing import get_design
    meta = pd.read_csv(TABLES / "split_meta.csv").reset_index(drop=True)  # same row order as design
    test_rows = np.where(meta["fold"].values == 0)[0]
    X, _, _ = get_design("S4_full")
    rule_score = (X["number_inpatient"].values[test_rows] >= 1).astype(float)  # prior-inpatient rule
    assert len(rule_score) == len(y_te)

    pts = np.round(np.arange(0.01, 0.61, 0.01), 3)
    rows = []
    for pt in pts:
        w = pt / (1 - pt)
        nb_model = (p_te >= pt).astype(int)
        tp = ((nb_model == 1) & (y_te == 1)).sum() / len(y_te)
        fp = ((nb_model == 1) & (y_te == 0)).sum() / len(y_te)
        nb = tp - fp * w
        # rule
        tpr_r = ((rule_score == 1) & (y_te == 1)).sum() / max((y_te == 1).sum(), 1)
        fpr_r = ((rule_score == 1) & (y_te == 0)).sum() / max((y_te == 0).sum(), 1)
        rows.append({"threshold_prob": pt, "net_benefit_model": nb,
                     "net_benefit_treat_all": pi - (1 - pi) * w,
                     "net_benefit_treat_none": 0.0,
                     "net_benefit_rule_prior_inpatient": tpr_r * pi - fpr_r * (1 - pi) * w})
    dc = pd.DataFrame(rows)
    dc.to_csv(TABLES / "decision_curve.csv", index=False, encoding="utf-8-sig")
    print(dc.iloc[::10].round(4).to_string())

    # ---------- expected-cost table across cost ratios ---------------------------
    models = {k: np.load(PREDS / f"bench_{k}_test.npy") for k in ("lr", "lgbm", "xgb", "catboost", "mlp")}
    rows = []
    for r in (1, 2, 5, 10, 20):
        # thresholds chosen on dev OOF only
        ths = np.unique(np.quantile(oof, np.linspace(0.05, 0.95, 200)))
        dev_costs = [cost(y_dev, oof >= t, r)[0] for t in ths]
        thr_dev = float(ths[int(np.argmin(dev_costs))])
        # expected cost per patient: (C_FN * FN + C_FP * FP) / N, with C_FP = 1, C_FN = r
        c_none = r * pi           # predict all negative: every positive is a false negative
        c_all = 1.0 - pi          # predict all positive: every negative is a false positive
        c_rule, fn_r, fp_r = cost(y_te, rule_score, r)
        c_lgbm_05, fn1, fp1 = cost(y_te, p_te >= 0.5, r)
        c_lgbm_bayes, fn2, fp2 = cost(y_te, p_te >= 1 / (1 + r), r)
        c_lgbm_dev, fn3, fp3 = cost(y_te, p_te >= thr_dev, r)
        c_best_const = min(c_none, c_all)
        row = {
            "cost_ratio_FN_FP": r,
            "thr_bayes": 1 / (1 + r), "thr_cost_opt_dev": thr_dev,
            "cost_treat_none": c_none, "cost_treat_all": c_all,
            "cost_rule_prior_inpatient": c_rule,
            "cost_final_at_0.5": c_lgbm_05,
            "cost_final_at_bayes_thr": c_lgbm_bayes,
            "cost_final_at_dev_opt_thr": c_lgbm_dev,
            "fn_at_dev_opt": fn3, "fp_at_dev_opt": fp3,
            "saving_vs_best_constant_pct": 100 * (1 - c_lgbm_dev / c_best_const),
            "saving_vs_treat_none_pct": 100 * (1 - c_lgbm_dev / c_none),
            "saving_vs_treat_all_pct": 100 * (1 - c_lgbm_dev / c_all),
            "saving_vs_default_05_pct": 100 * (1 - c_lgbm_dev / c_lgbm_05) if c_lgbm_05 > 0 else np.nan,
            "saving_vs_rule_pct": 100 * (1 - c_lgbm_dev / c_rule) if c_rule > 0 else np.nan,
        }
        for k, pm in models.items():
            row[f"cost_{k}_at_0.5"] = cost(y_te, pm >= 0.5, r)[0]
        rows.append(row)
    ct = pd.DataFrame(rows)
    ct.to_csv(TABLES / "cost_sensitive_table.csv", index=False, encoding="utf-8-sig")
    print(ct[["cost_ratio_FN_FP", "thr_cost_opt_dev", "cost_treat_all", "cost_final_at_0.5",
              "cost_final_at_dev_opt_thr", "saving_vs_treat_all_pct",
              "saving_vs_default_05_pct"]].round(4).to_string())


if __name__ == "__main__":
    main()