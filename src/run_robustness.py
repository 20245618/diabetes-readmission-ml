"""Stage 4e - Robustness, uncertainty of metrics and significance tests (Protocol A).

Outputs
  bootstrap_ci.csv                 - 95% bootstrap CI of the final model's test metrics
  bootstrap_delta_vs_baselines.csv - paired bootstrap CI of metric differences
  mcnemar_tests.csv                - McNemar tests (final model vs baselines at dev-F1 thresholds)
  robustness_missing_injection.csv - MCAR feature masking 10/30/50% repeated 3x: final model vs LR
  robustness_age_shift.csv         - train on >=65 / <65 and evaluate in-domain vs shifted
  robustness_single_encounter.csv  - test subset of patients with exactly one encounter
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES, PREDS, RANDOM_STATE, FINAL_MODEL  # noqa: E402
from models import build_final_model, build_model, compute_metrics, final_pred_files  # noqa: E402
from preprocessing import get_design, add_patient_folds  # noqa: E402

AGE_MID = {"[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35, "[40-50)": 45, "[50-60)": 55,
           "[60-70)": 65, "[70-80)": 75, "[80-90)": 85, "[90-100)": 95}
B = 1000


def metric_bundle(y, p, thr):
    pred = (p >= thr).astype(int)
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "f1": f1_score(y, pred, zero_division=0),
    }


def get_threshold(key: str) -> float:
    if key.startswith("tuned_"):
        t = pd.read_csv(TABLES / "tuned_model_test_metrics.csv").set_index("model")
        return float(t.loc[key, "thr_f1_dev"])
    b = pd.read_csv(TABLES / "bench_model_comparison.csv").set_index("model")
    return float(b.loc[key, "thr_f1_dev"])


def main():
    X, y, meta = get_design("S4_full")
    fold = add_patient_folds(meta).values
    yv = y.values
    dev, test = fold != 0, fold == 0
    X_dev, y_dev = X[dev], yv[dev]
    X_test, y_test = X[test], yv[test]
    rng = np.random.RandomState(RANDOM_STATE)
    print("final model:", FINAL_MODEL)

    oof_file, test_file = final_pred_files(FINAL_MODEL)
    p_final = np.load(PREDS / test_file)
    thr_final = get_threshold(FINAL_MODEL)

    baseline_keys = ["lgbm", "xgb", "lr", "rf", "mlp"]
    if (TABLES / "tuned_model_test_metrics.csv").exists():
        tuned_models = pd.read_csv(TABLES / "tuned_model_test_metrics.csv")["model"].tolist()
        baseline_keys += [m for m in tuned_models if m != FINAL_MODEL]
    baselines = {k: np.load(PREDS / final_pred_files(k)[1]) for k in baseline_keys if k != FINAL_MODEL}

    # ---------------- 1. bootstrap CI -------------------------------------------
    rows, drows = [], []
    point = metric_bundle(y_test, p_final, thr_final)
    boots = {k: [] for k in point}
    dboots = {b: {k: [] for k in ("roc_auc", "pr_auc")} for b in baselines}
    n = len(y_test)
    for _ in range(B):
        idx = rng.randint(0, n, n)
        r = metric_bundle(y_test[idx], p_final[idx], thr_final)
        for k in point:
            boots[k].append(r[k])
        for b, pb in baselines.items():
            rb = metric_bundle(y_test[idx], pb[idx], get_threshold(b))
            dboots[b]["roc_auc"].append(r["roc_auc"] - rb["roc_auc"])
            dboots[b]["pr_auc"].append(r["pr_auc"] - rb["pr_auc"])
    for k, v in point.items():
        lo, hi = np.percentile(boots[k], [2.5, 97.5])
        rows.append({"metric": k, "point": v, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(rows).to_csv(TABLES / "bootstrap_ci.csv", index=False, encoding="utf-8-sig")
    for b in baselines:
        for k in ("roc_auc", "pr_auc"):
            lo, hi = np.percentile(dboots[b][k], [2.5, 97.5])
            d = point[k] - (roc_auc_score(y_test, baselines[b]) if k == "roc_auc"
                            else average_precision_score(y_test, baselines[b]))
            drows.append({"baseline": b, "metric": k, "delta_point": d, "ci_lo": lo, "ci_hi": hi,
                          "significant": bool(lo > 0 or hi < 0)})
    pd.DataFrame(drows).to_csv(TABLES / "bootstrap_delta_vs_baselines.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).round(4).to_string())
    print(pd.DataFrame(drows).round(4).to_string())

    # ---------------- 2. McNemar tests -------------------------------------------
    mrows = []
    pred_t = (p_final >= thr_final).astype(int)
    correct_t = (pred_t == y_test)
    for b, pb in baselines.items():
        thr_b = get_threshold(b)
        pred_b = (pb >= thr_b).astype(int)
        correct_b = (pred_b == y_test)
        n01 = int((~correct_t & correct_b).sum())
        n10 = int((correct_t & ~correct_b).sum())
        if n01 + n10 == 0:
            stat, p = 0.0, 1.0
        else:
            stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
            p = float(chi2.sf(stat, 1))
        mrows.append({"comparison": f"{FINAL_MODEL} vs {b}", "thr_final": thr_final, "thr_baseline": thr_b,
                      "final_wrong_base_right": n01, "final_right_base_wrong": n10,
                      "mcnemar_stat": float(stat), "p_value": p, "significant_0.05": bool(p < 0.05)})
    pd.DataFrame(mrows).to_csv(TABLES / "mcnemar_tests.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(mrows).round(4).to_string())

    # ---------------- 3. Missing-value injection -----------------------------------
    m_final = build_final_model(FINAL_MODEL, X_dev, seed=RANDOM_STATE).fit(X_dev, y_dev)
    m_lr = build_model("lr", X_dev, seed=RANDOM_STATE).fit(X_dev, y_dev)
    inj_rows = []
    for rate in (0.0, 0.1, 0.3, 0.5):
        reps = 1 if rate == 0 else 3
        for rep in range(reps):
            Xm = X_test.copy()
            if rate > 0:
                g = np.random.RandomState(RANDOM_STATE + 100 * rep + int(rate * 100))
                mask = g.rand(*Xm.shape) < rate
                for j, c in enumerate(Xm.columns):
                    col_mask = mask[:, j]
                    if col_mask.any():
                        Xm.loc[col_mask, c] = np.nan
            for name, model in [("final", m_final), ("lr", m_lr)]:
                p = model.predict_proba(Xm)[:, 1]
                inj_rows.append({"mask_rate": rate, "repeat": rep, "model": name,
                                 "roc_auc": roc_auc_score(y_test, p), "pr_auc": average_precision_score(y_test, p)})
    inj = pd.DataFrame(inj_rows).groupby(["model", "mask_rate"]).agg(
        roc_mean=("roc_auc", "mean"), roc_std=("roc_auc", "std"),
        pr_mean=("pr_auc", "mean"), pr_std=("pr_auc", "std")).reset_index()
    inj.to_csv(TABLES / "robustness_missing_injection.csv", index=False, encoding="utf-8-sig")
    print(inj.round(4).to_string())

    # ---------------- 4. Age-shift transportability ---------------------------------
    age_dev = meta[dev]["age"].map(AGE_MID).values
    age_test = meta[test]["age"].map(AGE_MID).values
    sh_rows = []
    for train_group, mask_tr in [("age>=65", age_dev >= 65), ("age<65", age_dev < 65)]:
        model = build_final_model(FINAL_MODEL, X_dev[mask_tr], seed=RANDOM_STATE).fit(X_dev[mask_tr], y_dev[mask_tr])
        p = model.predict_proba(X_test)[:, 1]
        for eval_group, mask_ev in [("age>=65", age_test >= 65), ("age<65", age_test < 65)]:
            mt = compute_metrics(y_test[mask_ev], p[mask_ev])
            sh_rows.append({"train_group": train_group, "eval_group": eval_group,
                            "domain": "in_domain" if train_group == eval_group else "shifted",
                            "n_eval": int(mask_ev.sum()), "prev_eval": float(y_test[mask_ev].mean()),
                            "roc_auc": mt["roc_auc"], "pr_auc": mt["pr_auc"],
                            "brier": mt["brier"], "ece": mt["ece"]})
    shift = pd.DataFrame(sh_rows)
    shift.to_csv(TABLES / "robustness_age_shift.csv", index=False, encoding="utf-8-sig")
    print(shift.round(4).to_string())

    # ---------------- 5. Single-encounter patients subset ---------------------------
    enc_counts = meta["patient_nbr"].map(meta["patient_nbr"].value_counts())
    single = (enc_counts[test].values == 1)
    srows = []
    for label, mask in [("all_test_encounters", np.ones(len(y_test), bool)),
                        ("single_encounter_patients", single)]:
        mt = compute_metrics(y_test[mask], p_final[mask], threshold=thr_final)
        srows.append({"subset": label, "n": int(mask.sum()), "prevalence": float(y_test[mask].mean()),
                      "roc_auc": mt["roc_auc"], "pr_auc": mt["pr_auc"], "brier": mt["brier"],
                      "f1": mt["f1"], "recall": mt["recall"], "precision": mt["precision"]})
    single_df = pd.DataFrame(srows)
    single_df.to_csv(TABLES / "robustness_single_encounter.csv", index=False, encoding="utf-8-sig")
    print(single_df.round(4).to_string())
    print("Robustness done.")


if __name__ == "__main__":
    main()