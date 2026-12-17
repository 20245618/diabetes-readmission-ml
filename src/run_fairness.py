"""Stage 4d - Subgroup fairness audit of the final model on the untouched test fold.

Groups: race (Caucasian / AfricanAmerican / Hispanic / Asian / Other),
gender (Female / Male), age bands (<50 / 50-64 / 65-79 / 80+, by band midpoint).
Operating threshold: F1-optimal threshold chosen on dev OOF (Protocol A).

Outputs
  fairness_by_group.csv          - per-group n, prevalence, ROC-AUC, PR-AUC, TPR, FPR, precision, ECE, O/E
  fairness_gaps_bootstrap.csv    - gaps between groups with bootstrap 95% CI (1000 resamples)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES, PREDS, FIGURES, RANDOM_STATE, FINAL_MODEL, setup_matplotlib  # noqa: E402
from models import expected_calibration_error, final_pred_files  # noqa: E402
from preprocessing import get_design, add_patient_folds  # noqa: E402

plt = setup_matplotlib()

AGE_MID = {"[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35, "[40-50)": 45, "[50-60)": 55,
           "[60-70)": 65, "[70-80)": 75, "[80-90)": 85, "[90-100)": 95}


def age_band(a: str) -> str:
    m = AGE_MID[a]
    if m < 50:
        return "<50"
    if m <= 65:
        return "50-64"
    if m <= 75:
        return "65-79"
    return "80+"


def group_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    tpr = tp / max(tp + fn, 1); fpr = fp / max(fp + tn, 1)
    prec = tp / max(tp + fp, 1)
    return {
        "n": int(len(y)), "events": int(y.sum()), "prevalence": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan,
        "pr_auc": float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else np.nan,
        "tpr_recall": float(tpr), "fpr": float(fpr), "precision": float(prec),
        "selection_rate": float(pred.mean()),
        "ece": expected_calibration_error(y, p),
        "mean_pred": float(p.mean()), "oe_ratio": float(y.mean() / max(p.mean(), 1e-9)),
    }


def main():
    meta = pd.read_csv(TABLES / "split_meta.csv").reset_index(drop=True)
    fold = meta["fold"].values
    te = fold == 0
    m_te = meta[te].reset_index(drop=True)
    y_te = np.load(PREDS / "bench_y_test.npy")
    _, test_file = final_pred_files(FINAL_MODEL)
    p_te = np.load(PREDS / test_file)
    bench = pd.read_csv(TABLES / "bench_model_comparison.csv").set_index("model")
    tuned = pd.read_csv(TABLES / "tuned_model_test_metrics.csv").set_index("model") \
        if (TABLES / "tuned_model_test_metrics.csv").exists() else pd.DataFrame()
    if FINAL_MODEL.startswith("tuned_"):
        thr = float(tuned.loc[FINAL_MODEL, "thr_f1_dev"])
    else:
        thr = float(bench.loc[FINAL_MODEL, "thr_f1_dev"])
    print("final model:", FINAL_MODEL, "| operating threshold:", round(thr, 4))

    m_te["race_g"] = m_te["race"].fillna("Missing")
    m_te["age_g"] = m_te["age"].map(age_band)
    attrs = {"race": ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"],
             "gender": ["Female", "Male"],
             "age": ["<50", "50-64", "65-79", "80+"]}

    rows = []
    for attr, levels in attrs.items():
        col = f"{attr}_g" if attr in ("race", "age") else attr
        for lv in levels:
            mask = (m_te[col] == lv).values
            if attr == "race" and lv == "Missing":
                continue
            r = {"attribute": attr, "group": lv, **group_metrics(y_te[mask], p_te[mask], thr)}
            rows.append(r)
    fg = pd.DataFrame(rows)
    fg.to_csv(TABLES / "fairness_by_group.csv", index=False, encoding="utf-8-sig")
    print(fg.round(3).to_string())

    # ---------- gaps with bootstrap CIs -------------------------------------------
    rng = np.random.RandomState(RANDOM_STATE)
    B = 1000
    gap_rows = []

    def group_stats(yv, pv, gv, lv, thr):
        mk = gv == lv
        pred = (pv[mk] >= thr).astype(int); yy = yv[mk]
        tp = ((pred == 1) & (yy == 1)).sum(); fn = ((pred == 0) & (yy == 1)).sum()
        fp = ((pred == 1) & (yy == 0)).sum(); tn = ((pred == 0) & (yy == 0)).sum()
        return (tp / max(tp + fn, 1), fp / max(fp + tn, 1), pred.mean())

    for attr, levels in attrs.items():
        col = f"{attr}_g" if attr in ("race", "age") else attr
        g = m_te[col].values
        stats_g = {lv: group_stats(y_te, p_te, g, lv, thr) for lv in levels}
        for mi, (gname, label) in enumerate([("tpr_gap", "TPR"), ("fpr_gap", "FPR"),
                                              ("selection_rate_gap", "selection_rate")]):
            vals = {lv: stats_g[lv][mi] for lv in levels}
            hi_g = max(vals, key=vals.get); lo_g = min(vals, key=vals.get)
            point_gap = vals[hi_g] - vals[lo_g]
            boots = []
            for _ in range(B):
                idx = rng.randint(0, len(y_te), len(y_te))
                sv = group_stats(y_te[idx], p_te[idx], g[idx], hi_g, thr)[mi] - \
                     group_stats(y_te[idx], p_te[idx], g[idx], lo_g, thr)[mi]
                boots.append(sv)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            gap_rows.append({"attribute": attr, "gap": gname, "pair": f"{hi_g} - {lo_g}",
                             "value": point_gap, "ci_lo": lo, "ci_hi": hi})
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(TABLES / "fairness_gaps_bootstrap.csv", index=False, encoding="utf-8-sig")
    print(gaps.round(4).to_string())

    # ---------- figure: subgroup TPR/FPR and calibration by race ---------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    # (a) race TPR / FPR
    for ax, attr, title in [(axes[0], "race", "(a) 种族分组 TPR / FPR"),
                            (axes[1], "gender", "(b) 性别分组 TPR / FPR"),
                            (axes[2], "age", "(c) 年龄分组 TPR / FPR")]:
        sub = fg[fg["attribute"] == attr]
        x = np.arange(len(sub))
        ax.bar(x - 0.18, sub["tpr_recall"], width=0.36, label="TPR (召回率)", color="#3182bd")
        ax.bar(x + 0.18, sub["fpr"], width=0.36, label="FPR", color="#fdae6b")
        ax.set_xticks(x); ax.set_xticklabels(sub["group"], rotation=20, fontsize=8.5)
        ax.set_title(title); ax.set_ylim(0, max(sub["tpr_recall"].max(), 0.5) * 1.25)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_fairness_subgroups.png")
    plt.close(fig)

    # calibration curves by race
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    bins = np.linspace(0, 1, 11)
    for lv, color in zip(attrs["race"], ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b"]):
        mask = (m_te["race_g"] == lv).values
        idx = np.clip(np.digitize(p_te[mask], bins[1:-1]), 0, 9)
        xs, ys = [], []
        for b in range(10):
            mb = idx == b
            if mb.sum() >= 30:
                xs.append(p_te[mask][mb].mean()); ys.append(y_te[mask][mb].mean())
        ax.plot(xs, ys, marker="o", label=f"{lv} (n={mask.sum()})", color=color, lw=1.5)
    ax.plot([0, 0.6], [0, 0.6], "k--", lw=1, label="完美校准")
    ax.set_xlabel("预测风险"); ax.set_ylabel("实际再入院率"); ax.set_title("按种族的校准曲线（测试集）")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_fairness_calibration.png")
    plt.close(fig)


if __name__ == "__main__":
    main()