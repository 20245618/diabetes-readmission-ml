"""Stage 4c - Explainability: SHAP and permutation importance for the final model.

Protocol A: the final model (config.FINAL_MODEL) is fitted on the development
folds; we verify that its test predictions reproduce the saved predictions
bit-for-bit. Then:
  - global mean|SHAP| ranking + top-k table
  - permutation importance (ROC-AUC drop) and rank agreement with SHAP
  - dependence of the top-3 features
  - a local (single-patient) explanation for the highest-risk true positive
All figures are drawn with matplotlib from the SHAP value matrix directly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES, FIGURES, PREDS, RANDOM_STATE, FINAL_MODEL, setup_matplotlib  # noqa: E402
from models import build_final_model, final_pred_files  # noqa: E402
from preprocessing import get_design, add_patient_folds  # noqa: E402

plt = setup_matplotlib()

FEATURE_CN = {
    "time_in_hospital": "住院天数", "num_lab_procedures": "实验室检查次数", "num_procedures": "操作次数",
    "num_medications": "用药数量", "number_outpatient": "既往门诊次数", "number_emergency": "既往急诊次数",
    "number_inpatient": "既往住院次数", "number_diagnoses": "诊断个数", "race": "种族", "gender": "性别",
    "age": "年龄段", "admission_type_id": "入院类型", "discharge_disposition_id": "出院去向",
    "admission_source_id": "入院来源", "max_glu_serum": "血糖检测结果", "A1Cresult": "糖化血红蛋白",
    "change": "降糖药调量", "diabetesMed": "是否用降糖药", "insulin": "胰岛素用量",
    "medical_specialty": "主治专科", "payer_code": "支付方式",
    "total_prior_visits": "既往就诊总次数", "log_total_prior_visits": "既往就诊总次数(log)",
    "prior_inpatient_ratio": "既往住院占比", "prior_emergency_ratio": "既往急诊占比",
    "med_per_day": "日均用药数", "lab_per_day": "日均检查数", "proc_per_day": "日均操作数",
    "polypharmacy": "多重用药(≥15)", "log_medications": "用药数(log)",
    "had_prior_inpatient": "有既往住院", "repeat_ed_user": "反复急诊",
    "diag1_chapter": "主诊断章节", "diag2_chapter": "次诊断章节", "diag3_chapter": "第三诊断章节",
    "n_distinct_chapters": "诊断章节数", "diabetes_diag_count": "糖尿病诊断数",
    "has_diabetes_diag": "有糖尿病诊断", "n_active_diabetes_drugs": "降糖药种数",
    "n_drugs_up": "加量药数", "n_drugs_down": "减量药数", "n_drug_classes": "降糖药类别数",
    "on_sulfonylurea": "用磺脲类", "on_tzd": "用噻唑烷二酮", "on_metformin": "用二甲双胍",
    "insulin_dose_changed": "胰岛素调量", "a1c_ordinal": "HbA1c等级", "glu_ordinal": "血糖等级",
    "lab_test_pattern": "检测组合",
}


def cn(col: str) -> str:
    return FEATURE_CN.get(col, col)


def compute_shap(model, X_sample: pd.DataFrame):
    """Return (shap matrix n x f, base value) in log-odds space for either model family."""
    if hasattr(model, "model") and hasattr(model, "cat_cols"):  # CatBoost wrapper
        from catboost import Pool
        Xp = model._prep(X_sample)
        pool = Pool(Xp, cat_features=model.cat_cols)
        vals = model.model.get_feature_importance(pool, type="ShapValues")
        return np.asarray(vals[:, :-1]), float(vals[0, -1])
    import shap
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_sample)
    if isinstance(sv, list):
        sv = sv[1]
    return np.asarray(sv), float(np.ravel(explainer.expected_value)[-1])


def main():
    X, y, meta = get_design("S4_full")
    fold = add_patient_folds(meta).values
    dev, test = fold != 0, fold == 0
    X_dev, y_dev = X[dev], y[dev].values
    X_test, y_test = X[test], y[test].values

    model = build_final_model(FINAL_MODEL, X_dev, seed=RANDOM_STATE)
    model.fit(X_dev, y_dev)
    p_test = model.predict_proba(X_test)[:, 1]
    _, test_file = final_pred_files(FINAL_MODEL)
    saved = np.load(PREDS / test_file)
    diff = float(np.max(np.abs(p_test - saved)))
    print(f"final model: {FINAL_MODEL} | max |p_reproduced - p_saved| = {diff:.2e}")
    assert diff < 1e-5, "reproducibility check failed"

    # ---------------- SHAP -------------------------------------------------------
    rng = np.random.RandomState(RANDOM_STATE)
    samp_idx = rng.choice(len(X_test), size=3000, replace=False)
    X_s = X_test.iloc[samp_idx].reset_index(drop=True)
    y_s = y_test[samp_idx]
    sv, base_value = compute_shap(model, X_s)
    print("shap matrix:", sv.shape, "base:", round(base_value, 4))

    mean_abs = np.abs(sv).mean(axis=0)
    imp = pd.DataFrame({"feature": X_s.columns, "feature_cn": [cn(c) for c in X_s.columns],
                        "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False)
    imp["rank_shap"] = np.arange(1, len(imp) + 1)
    imp.to_csv(TABLES / "shap_global_importance.csv", index=False, encoding="utf-8-sig")

    # ---------------- permutation importance -------------------------------------
    perm = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=3,
                                  random_state=RANDOM_STATE, n_jobs=1)  # n_jobs>1 fails to pickle the wrapper
    pimp = pd.DataFrame({"feature": X_test.columns, "perm_mean": perm.importances_mean,
                         "perm_std": perm.importances_std}).sort_values("perm_mean", ascending=False)
    pimp["rank_perm"] = np.arange(1, len(pimp) + 1)
    pimp.to_csv(TABLES / "permutation_importance.csv", index=False, encoding="utf-8-sig")
    merged = imp.merge(pimp, on="feature")
    rho, pval = spearmanr(merged["mean_abs_shap"], merged["perm_mean"])
    top10_overlap = len(set(merged.nsmallest(10, "rank_shap")["feature"]) &
                        set(merged.nsmallest(10, "rank_perm")["feature"]))
    with open(TABLES / "importance_agreement.json", "w", encoding="utf-8") as f:
        json.dump({"spearman_rho": float(rho), "p_value": float(pval),
                   "top10_overlap": int(top10_overlap)}, f, ensure_ascii=False, indent=2)
    print(f"SHAP vs permutation: rho={rho:.3f}, top10 overlap={top10_overlap}")
    print(imp.head(12).to_string())

    # ---------------- figure: bar + beeswarm -------------------------------------
    top_n = 15
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    sub = imp.head(top_n).iloc[::-1]
    ax.barh(sub["feature_cn"], sub["mean_abs_shap"], color="#3182bd")
    ax.set_xlabel("平均 |SHAP| (log-odds)")
    ax.set_title(f"(a) 全局特征重要性 Top-{top_n}")
    for i, v in enumerate(sub["mean_abs_shap"]):
        ax.text(v + sub["mean_abs_shap"].max() * 0.01, i, f"{v:.3f}", va="center", fontsize=7.5)
    ax.set_xlim(0, sub["mean_abs_shap"].max() * 1.18)

    ax = axes[1]
    top_k = 12
    feats = imp.head(top_k)["feature"].tolist()
    for row, feat in enumerate(feats[::-1]):
        j = list(X_s.columns).index(feat)
        v = sv[:, j]
        if str(X_s[feat].dtype) == "category":
            codes = X_s[feat].cat.codes.values.astype(float)
            color_val = codes / max(codes.max(), 1)
        else:
            fv = X_s[feat].astype(float).values
            lo, hi = np.nanpercentile(fv, [5, 95])
            color_val = np.clip((fv - lo) / (hi - lo + 1e-9), 0, 1)
        jitter = rng.normal(0, 0.09, size=len(v))
        ax.scatter(v, np.full_like(v, row) + jitter, c=color_val, cmap="coolwarm", s=5, alpha=0.55, linewidths=0)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([cn(f) for f in feats[::-1]], fontsize=8.5)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("SHAP 值（对 30 天再入院 log-odds 的贡献）")
    ax.set_title("(b) 局部解释分布（颜色：特征值低→蓝，高→红）")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_shap_global.png")
    plt.close(fig)

    # ---------------- dependence of top-3 features --------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, feat in zip(axes, imp.head(3)["feature"]):
        j = list(X_s.columns).index(feat)
        v = sv[:, j]
        if str(X_s[feat].dtype) == "category":
            cats = X_s[feat].astype(str).values
            vc = pd.Series(cats).value_counts()
            keep = vc[vc >= 30].index.tolist()
            means = [v[cats == c].mean() for c in keep]
            order = np.argsort(means)
            ax.bar(range(len(keep)), [means[i] for i in order], color="#9ecae1")
            ax.set_xticks(range(len(keep)))
            ax.set_xticklabels([keep[i][:14] for i in order], rotation=40, ha="right", fontsize=7.5)
        else:
            fv = X_s[feat].astype(float).values
            ax.scatter(fv, v, s=5, alpha=0.25, color="#3182bd", linewidths=0)
            q = pd.qcut(pd.Series(fv), 12, duplicates="drop")
            gm = pd.DataFrame({"fv": fv, "sv": v, "q": q}).groupby("q", observed=True).mean(numeric_only=True)
            ax.plot(gm["fv"], gm["sv"], color="#e6550d", lw=2.2, marker="o", ms=4)
        ax.axhline(0, color="k", lw=0.6, ls="--")
        ax.set_xlabel(cn(feat))
        ax.set_ylabel("SHAP 值")
        ax.set_title(f"{cn(feat)}")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_shap_dependence.png")
    plt.close(fig)

    # ---------------- local explanation: highest-risk true positive ----------------
    pos_idx = np.where(y_s == 1)[0]
    case = int(pos_idx[np.argmax(p_test[samp_idx][pos_idx])])
    sv_case = sv[case]
    order = np.argsort(-np.abs(sv_case))[:10]
    labels = [f"{cn(X_s.columns[j])} = {str(X_s.iloc[case, j])[:14]}" for j in order]
    vals = sv_case[order]
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#d62728" if v > 0 else "#3182bd" for v in vals][::-1]
    ax.barh(labels[::-1], vals[::-1], color=colors)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + (0.01 if v >= 0 else -0.01), i, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("SHAP 值（log-odds）")
    ax.set_title(f"典型个案解释：预测风险={p_test[samp_idx][case]:.3f}，实际=再入院，基准值={base_value:.3f}")
    ax.set_xlim(min(vals.min() * 1.25, -0.05), max(vals.max() * 1.25, 0.05))
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_shap_case.png")
    plt.close(fig)
    with open(TABLES / "shap_case_summary.json", "w", encoding="utf-8") as f:
        json.dump({"model": FINAL_MODEL, "expected_value": base_value,
                   "predicted_risk": float(p_test[samp_idx][case]),
                   "age": str(X_s.iloc[case]["age"]), "gender": str(X_s.iloc[case]["gender"]),
                   "race": str(X_s.iloc[case]["race"]),
                   "top_contributions": [{"feature": str(X_s.columns[j]), "cn": cn(X_s.columns[j]),
                                          "value": str(X_s.iloc[case, j]), "shap": float(sv_case[j])}
                                         for j in order]}, f, ensure_ascii=False, indent=2)
    print("Explain done. Case predicted risk:", p_test[samp_idx][case])


if __name__ == "__main__":
    main()