"""Stage 4a - Trustworthy decision analysis (Protocol B: train folds 2-4, calibration fold 1, test fold 0).

Because calibration and conformal prediction require data that was neither used
for fitting the model nor for hyper-parameter selection, this protocol trains the
tuned LightGBM on folds 2-4 (60%), uses fold 1 (20%) as calibration set and
fold 0 (20%) as untouched test set.

Outputs
  calibration_metrics.csv            - Brier/ECE/AECE/log-loss/slope for raw, Platt, Isotonic
  calibration_murphy_decomposition.csv
  calibration_deciles.csv            - reliability-diagram bins
  conformal_summary.csv              - split vs Mondrian conformal at alpha=0.05/0.1/0.2
  conformal_coverage_curve.csv       - empirical coverage vs nominal level (alpha grid)
  selective_prediction_curve.csv     - risk-coverage trade-off of selective referral
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES, PREDS, RANDOM_STATE, FINAL_MODEL  # noqa: E402
from models import build_final_model, brier_decomposition, expected_calibration_error, adaptive_ece  # noqa: E402
from preprocessing import get_design, add_patient_folds  # noqa: E402


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def compute_calibration(y, p) -> dict:
    slope_terms = LogisticRegression(alpha=1e-6, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "ece": expected_calibration_error(y, p),
        "aece": adaptive_ece(y, p),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "calibration_slope": float(slope_terms.coef_[0][0]),
        "calibration_intercept": float(slope_terms.intercept_[0]),
        "mean_pred": float(p.mean()), "observed": float(y.mean()),
    }


def reliability_bins(y, p, n_bins=10) -> pd.DataFrame:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1], right=False), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append({"bin": b, "bin_lo": bins[b], "bin_hi": bins[b + 1], "n": int(m.sum()),
                     "mean_pred": float(p[m].mean()) if m.any() else np.nan,
                     "observed": float(y[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    k = min(k, n)
    return float(np.sort(scores)[k - 1])


def eval_sets(p: np.ndarray, y: np.ndarray, inc_pos: np.ndarray, inc_neg: np.ndarray) -> dict:
    """inc_pos / inc_neg: boolean arrays whether class 1 / 0 is included in the prediction set."""
    y = y.astype(bool)
    cov = np.where(y, inc_pos, inc_neg).mean()
    cov_pos = inc_pos[y].mean()
    cov_neg = inc_neg[~y].mean()
    size = inc_pos.astype(int) + inc_neg.astype(int)
    return {
        "coverage": float(cov), "cov_pos": float(cov_pos), "cov_neg": float(cov_neg),
        "avg_size": float(size.mean()),
        "pct_singleton": float((size == 1).mean()),
        "pct_ambiguous": float((size == 2).mean()), "pct_empty": float((size == 0).mean()),
    }


def main():
    X, y, meta = get_design("S4_full")
    fold = add_patient_folds(meta).values
    yv = y.values
    tr, cal, te = fold >= 2, fold == 1, fold == 0
    print("final model:", FINAL_MODEL, "| train/cal/test sizes:", tr.sum(), cal.sum(), te.sum())
    model = build_final_model(FINAL_MODEL, X[tr], seed=RANDOM_STATE)
    model.fit(X[tr], yv[tr])
    p_cal = model.predict_proba(X[cal])[:, 1]
    p_te = model.predict_proba(X[te])[:, 1]
    y_cal, y_te = yv[cal], yv[te]
    np.save(PREDS / "trust_p_cal.npy", p_cal)
    np.save(PREDS / "trust_p_test.npy", p_te)
    np.save(PREDS / "trust_y_cal.npy", y_cal)
    np.save(PREDS / "trust_y_test.npy", y_te)
    m_cal = meta[cal].reset_index(drop=True)
    m_te = meta[te].reset_index(drop=True)
    m_cal.to_csv(TABLES / "trust_meta_cal.csv", index=False, encoding="utf-8-sig")
    m_te.to_csv(TABLES / "trust_meta_test.csv", index=False, encoding="utf-8-sig")

    # ===================== A. Calibration =====================================
    platt = LogisticRegression(alpha=1e-6, max_iter=1000).fit(logit(p_cal).reshape(-1, 1), y_cal)
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_cal, y_cal)
    p_platt = platt.predict_proba(logit(p_te).reshape(-1, 1))[:, 1]
    p_iso = iso.predict(p_te)

    cal_rows, dec_rows, murphy_rows = [], [], []
    for name, p in [("raw", p_te), ("platt", p_platt), ("isotonic", p_iso)]:
        row = {"method": name, **compute_calibration(y_te, p)}
        cal_rows.append(row)
        d = reliability_bins(y_te, p)
        d["method"] = name
        dec_rows.append(d)
        mb = brier_decomposition(y_te, p)
        mb["method"] = name
        murphy_rows.append(mb)
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(TABLES / "calibration_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat(dec_rows).to_csv(TABLES / "calibration_deciles.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(murphy_rows).to_csv(TABLES / "calibration_murphy_decomposition.csv", index=False, encoding="utf-8-sig")
    print(cal_df.round(4).to_string())

    # ===================== C. Conformal prediction ============================
    alpha_grid = np.round(np.arange(0.01, 0.301, 0.01), 2)
    curve_rows = []
    for alpha in alpha_grid:
        # --- split (marginal) conformal
        s_cal = 1.0 - np.where(y_cal == 1, p_cal, 1 - p_cal)
        q = conformal_quantile(s_cal, alpha)
        r = eval_sets(p_te, y_te, p_te >= 1 - q, p_te <= q)
        curve_rows.append({"method": "split_marginal", "alpha": alpha, "q": q, **r})
        # --- Mondrian (class-conditional) conformal
        q1 = conformal_quantile(1 - p_cal[y_cal == 1], alpha)
        q0 = conformal_quantile(p_cal[y_cal == 0], alpha)
        r = eval_sets(p_te, y_te, p_te >= 1 - q1, p_te <= q0)
        curve_rows.append({"method": "mondrian_class_conditional", "alpha": alpha, "q_pos": q1, "q_neg": q0, **r})
    curve = pd.DataFrame(curve_rows)
    curve.to_csv(TABLES / "conformal_coverage_curve.csv", index=False, encoding="utf-8-sig")
    rep = curve[curve["alpha"].isin([0.05, 0.10, 0.20])].copy()
    rep.to_csv(TABLES / "conformal_summary.csv", index=False, encoding="utf-8-sig")
    print(rep[["method", "alpha", "coverage", "cov_pos", "cov_neg", "avg_size",
               "pct_singleton", "pct_ambiguous", "pct_empty"]].round(4).to_string())

    # ===================== D. Selective prediction / triage ====================
    # (D1) If care managers can review the top-x% highest-risk patients, how many
    #      true readmissions are captured and how precise is the list?
    order = np.argsort(-p_te)
    n, n_pos = len(y_te), int(y_te.sum())
    cap_rows = []
    for cov in np.round(np.arange(0.01, 1.0001, 0.01), 2):
        k = max(int(round(cov * n)), 1)
        idx = order[:k]
        tp = int(y_te[idx].sum())
        cap_rows.append({"coverage": cov, "n_reviewed": k, "n_true_positive": tp,
                         "capture_rate": tp / n_pos, "precision_ppv": tp / k,
                         "missed_positives_outside": n_pos - tp})
    cap = pd.DataFrame(cap_rows)
    cap.to_csv(TABLES / "selective_referral_capacity.csv", index=False, encoding="utf-8-sig")
    print(cap[cap["coverage"].isin([0.05, 0.10, 0.20, 0.30, 0.50])].round(4).to_string())

    # (D2) Three-way triage implied by the Mondrian conformal sets at alpha=0.10:
    #      p < 1 - q_neg   -> confidently negative (routine discharge, no referral)
    #      p > 1 - q_pos   -> confidently positive (automatic preventive referral)
    #      otherwise       -> ambiguous set {0,1} -> defer to human review
    alpha = 0.10
    q1 = conformal_quantile(1 - p_cal[y_cal == 1], alpha)
    q0 = conformal_quantile(p_cal[y_cal == 0], alpha)
    t_pos, t_neg = 1 - q1, q0
    inc_pos = p_te >= t_pos          # positive class included in the prediction set
    inc_neg = p_te <= t_neg          # negative class included
    grp = np.where(inc_pos & ~inc_neg, "auto_positive",
                   np.where(inc_neg & ~inc_pos, "auto_negative",
                            np.where(inc_pos & inc_neg, "human_review", "empty_set")))
    tri_rows = []
    for g in ("auto_negative", "human_review", "auto_positive", "empty_set"):
        m = grp == g
        if m.sum() == 0:
            continue
        tri_rows.append({
            "decision": g, "n": int(m.sum()), "share": float(m.mean()),
            "share_of_all_positives": float(y_te[m].sum() / n_pos),
            "observed_readmit_rate": float(y_te[m].mean()),
            "fn_rate_inside_group": float((1 - y_te[m]).mean()),
            "tp_inside_group": int(y_te[m].sum()),
        })
    tri = pd.DataFrame(tri_rows)
    tri.to_csv(TABLES / "selective_triage_band.csv", index=False, encoding="utf-8-sig")
    print("triage thresholds (alpha=0.10): auto_pos >%.4f, auto_neg <%.4f" % (t_pos, t_neg))
    print(tri.round(4).to_string())
    print("base error rate @0.5:", round(float(((p_te >= 0.5).astype(int) != y_te).mean()), 4))


if __name__ == "__main__":
    main()