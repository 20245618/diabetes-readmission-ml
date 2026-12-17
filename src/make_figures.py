"""Stage 5 - Result figures built from the saved tables and prediction files."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES, FIGURES, PREDS, setup_matplotlib  # noqa: E402

plt = setup_matplotlib()

MODEL_LABEL = {"lr": "逻辑回归", "rf": "随机森林", "lgbm": "LightGBM", "xgb": "XGBoost",
               "catboost": "CatBoost", "mlp": "MLP", "tuned_lgbm": "LightGBM(调参)",
               "tuned_xgb": "XGBoost(调参)"}


def fig_benchmark():
    df = pd.read_csv(TABLES / "bench_model_comparison.csv")
    if (TABLES / "tuned_model_test_metrics.csv").exists():
        td = pd.read_csv(TABLES / "tuned_model_test_metrics.csv")
        cols = ["model", "test_roc_auc", "test_pr_auc"]
        df = pd.concat([df[cols], td[cols]], ignore_index=True)
    df["label"] = df["model"].map(lambda m: MODEL_LABEL.get(m, m))
    df = df.sort_values("test_roc_auc")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, col, title, c in [(axes[0], "test_roc_auc", "(a) 测试集 ROC-AUC", "#3182bd"),
                              (axes[1], "test_pr_auc", "(b) 测试集 PR-AUC", "#e6550d")]:
        ax.barh(df["label"], df[col], color=c)
        for i, v in enumerate(df[col]):
            ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=8)
        ax.set_xlim(max(0.5, df[col].min() - 0.05), df[col].max() + 0.025)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_bench_models.png")
    plt.close(fig)


def fig_ablation():
    df = pd.read_csv(TABLES / "ablation_feature_sets.csv")
    labels = {"S1_base": "S1 原始字段", "S2_util": "S2 +利用率工程", "S3_icd": "S3 +ICD-9章节", "S4_full": "S4 +用药/检验(完整)"}
    x = np.arange(len(df))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, col, std, title, c in [
        (axes[0], "cv_roc_mean", "cv_roc_std", "(a) 4折分组CV ROC-AUC", "#3182bd"),
        (axes[1], "cv_pr_mean", "cv_pr_std", "(b) 4折分组CV PR-AUC", "#e6550d")]:
        ax.bar(x, df[col], yerr=df[std], capsize=4, color=c)
        for i, v in enumerate(df[col]):
            ax.text(i, v + df[std].iloc[i] + 0.0015, f"{v:.4f}", ha="center", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels([labels[s] for s in df["stage"]], fontsize=8.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        lo = df[col].min() - 0.03
        ax.set_ylim(lo, df[col].max() + 0.02)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_ablation.png")
    plt.close(fig)


def fig_calibration():
    dec = pd.read_csv(TABLES / "calibration_deciles.csv")
    names = {"raw": "原始输出", "platt": "Platt(Sigmoid)校准", "isotonic": "Isotonic 校准"}
    colors = {"raw": "#d62728", "platt": "#3182bd", "isotonic": "#2ca02c"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    for m in ["raw", "platt", "isotonic"]:
        s = dec[(dec["method"] == m)].dropna(subset=["mean_pred", "observed"])
        s = s[s["n"] >= 50]
        ax.plot(s["mean_pred"], s["observed"], marker="o", ms=3.5, lw=1.6, color=colors[m], label=names[m])
    ax.plot([0, 0.45], [0, 0.45], "k--", lw=1, label="完美校准")
    ax.set_xlim(0, 0.45); ax.set_ylim(0, 0.45)
    ax.set_xlabel("预测风险（十分位分箱均值）"); ax.set_ylabel("实际再入院率")
    ax.set_title("(a) 测试集可靠性曲线"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    p_cal = np.load(PREDS / "trust_p_cal.npy"); p_te = np.load(PREDS / "trust_p_test.npy")
    ax.hist(p_te, bins=60, color="#9ecae1", edgecolor="white")
    ax.set_yscale("log")
    ax.set_xlabel("预测风险 p"); ax.set_ylabel("患者数（对数刻度）")
    ax.set_title("(b) 原始预测概率分布（测试集）")
    ax.axvline(0.5, color="red", ls="--", lw=1)
    ax.text(0.51, ax.get_ylim()[1] * 0.4, "阈值 0.5", color="red", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_calibration.png")
    plt.close(fig)


def fig_decision_curve():
    dc = pd.read_csv(TABLES / "decision_curve.csv")
    fig, ax = plt.subplots(figsize=(7.2, 5))
    ax.plot(dc["threshold_prob"], dc["net_benefit_model"], color="#3182bd", lw=2, label="最终模型 (CatBoost)")
    ax.plot(dc["threshold_prob"], dc["net_benefit_treat_all"], color="#969696", lw=1.4, ls="--", label="全部干预")
    ax.plot(dc["threshold_prob"], dc["net_benefit_rule_prior_inpatient"], color="#e6550d", lw=1.4, ls=":", label="规则：既往住院≥1次")
    ax.axhline(0, color="k", lw=0.8, label="全部不干预")
    ax.set_xlim(0, 0.6)
    ax.set_ylim(-0.02, 0.13)
    ax.set_xlabel("阈值概率 $p_t$（$p_t/(1-p_t)$ 为“漏诊/误报”代价比）")
    ax.set_ylabel("净收益 Net Benefit")
    ax.set_title("决策曲线分析（测试集）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_decision_curve.png")
    plt.close(fig)


def fig_cost():
    ct = pd.read_csv(TABLES / "cost_sensitive_table.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    x = ct["cost_ratio_FN_FP"].astype(str)
    ax.plot(ct["cost_ratio_FN_FP"], ct["cost_treat_none"], marker="v", ls="--", color="#bdbdbd", label="全部不干预")
    ax.plot(ct["cost_ratio_FN_FP"], ct["cost_treat_all"], marker="s", ls="--", color="#969696", label="全部干预")
    ax.plot(ct["cost_ratio_FN_FP"], ct["cost_rule_prior_inpatient"], marker="^", ls=":", color="#e6550d", label="规则：既往住院≥1")
    ax.plot(ct["cost_ratio_FN_FP"], ct["cost_final_at_0.5"], marker="o", color="#9ecae1", label="模型@阈值0.5")
    ax.plot(ct["cost_ratio_FN_FP"], ct["cost_final_at_bayes_thr"], marker="o", color="#08519c", label="模型@贝叶斯阈值 1/(1+r)")
    ax.plot(ct["cost_ratio_FN_FP"], ct["cost_final_at_dev_opt_thr"], marker="x", ls="-.", color="#3182bd", label="模型@dev代价最优阈值")
    ax.set_xscale("log"); ax.set_xticks(ct["cost_ratio_FN_FP"]); ax.set_xticklabels(x)
    ax.set_xlabel("代价比 $C_{FN}:C_{FP}$"); ax.set_ylabel("测试集人均期望代价")
    ax.set_title("(a) 不同代价比下的期望代价"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

    ax = axes[1]
    w = 0.36
    xx = np.arange(len(ct))
    ax.bar(xx - w / 2, ct["saving_vs_best_constant_pct"], width=w, color="#3182bd", label="相对最优常数策略(全部干预/不干预)节省%")
    ax.bar(xx + w / 2, ct["saving_vs_default_05_pct"], width=w, color="#fdae6b", label="相对阈值0.5节省%")
    for i in range(len(ct)):
        ax.text(xx[i] - w / 2, ct["saving_vs_best_constant_pct"].iloc[i] + 0.8, f"{ct['saving_vs_best_constant_pct'].iloc[i]:.1f}", ha="center", fontsize=7.5)
        ax.text(xx[i] + w / 2, ct["saving_vs_default_05_pct"].iloc[i] + 0.8, f"{ct['saving_vs_default_05_pct'].iloc[i]:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(xx); ax.set_xticklabels(x)
    ax.set_xlabel("代价比 $C_{FN}:C_{FP}$"); ax.set_ylabel("期望代价节省 (%)")
    ax.set_title("(b) 代价敏感阈值相对基线的节省"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_cost_sensitive.png")
    plt.close(fig)


def fig_conformal():
    c = pd.read_csv(TABLES / "conformal_coverage_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    sp = c[c["method"] == "split_marginal"]; mo = c[c["method"] == "mondrian_class_conditional"]
    nominal = 1 - c["alpha"].unique()
    ax.plot([0.68, 1], [0.68, 1], "k--", lw=1)
    ax.plot(1 - sp["alpha"], sp["coverage"], color="#3182bd", lw=2, label="Split 边际覆盖")
    ax.plot(1 - mo["alpha"], mo["coverage"], color="#2ca02c", lw=2, label="Mondrian 边际覆盖")
    ax.plot(1 - sp["alpha"], sp["cov_pos"], color="#3182bd", lw=1.4, ls=":", label="Split 正类条件覆盖")
    ax.plot(1 - mo["alpha"], mo["cov_pos"], color="#2ca02c", lw=1.4, ls=":", label="Mondrian 正类条件覆盖")
    ax.set_xlabel("名义置信水平 $1-\\alpha$"); ax.set_ylabel("测试集经验覆盖率")
    ax.set_title("(a) 覆盖率随名义水平的变化"); ax.legend(fontsize=7.5, loc="upper left"); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(1 - sp["alpha"], sp["avg_size"], color="#3182bd", lw=2, label="Split 平均集合大小")
    ax.plot(1 - mo["alpha"], mo["avg_size"], color="#2ca02c", lw=2, label="Mondrian 平均集合大小")
    ax.plot(1 - sp["alpha"], sp["pct_singleton"], color="#3182bd", lw=1.4, ls="--", label="Split 单例比例")
    ax.plot(1 - mo["alpha"], mo["pct_singleton"], color="#2ca02c", lw=1.4, ls="--", label="Mondrian 单例比例")
    ax.set_xlabel("名义置信水平 $1-\\alpha$"); ax.set_ylabel("比例 / 集合大小")
    ax.set_title("(b) 效率：平均集合大小与单例比例"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_conformal.png")
    plt.close(fig)


def fig_selective():
    s = pd.read_csv(TABLES / "selective_referral_capacity.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(s["coverage"], s["capture_rate"], color="#3182bd", lw=2, label="阳性捕获率 (Recall)")
    ax.plot(s["coverage"], s["precision_ppv"], color="#e6550d", lw=2, label="转介人群的阳性率 (PPV)")
    ax.plot(s["coverage"], s["coverage"], "k--", lw=1, label="随机转介 (y=x)")
    for cov in (0.10, 0.20, 0.30):
        r = s[np.isclose(s["coverage"], cov)].iloc[0]
        ax.scatter([cov], [r["capture_rate"]], color="#3182bd", s=18, zorder=5)
        ax.annotate(f"容量 {cov:.0%}：捕获 {r['capture_rate']:.1%}\nPPV {r['precision_ppv']:.1%}",
                    xy=(cov, r["capture_rate"]), xytext=(cov + 0.10, r["capture_rate"] + 0.10),
                    fontsize=7.5, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("转介容量（按预测风险从高到低转介的患者比例）")
    ax.set_ylabel("比例")
    ax.set_title("按风险排序的转介容量曲线（测试集）")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_selective_prediction.png")
    plt.close(fig)


def fig_robustness():
    inj = pd.read_csv(TABLES / "robustness_missing_injection.csv")
    shift = pd.read_csv(TABLES / "robustness_age_shift.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    for name, c, lab in [("final", "#3182bd", "最终模型(CatBoost)"), ("lr", "#e6550d", "逻辑回归(中位数插补)")]:
        s = inj[inj["model"] == name]
        ax.errorbar(s["mask_rate"] * 100, s["roc_mean"], yerr=s["roc_std"], marker="o", capsize=3, color=c, label=lab)
    ax.set_xlabel("测试特征被随机置空的比例 (%)"); ax.set_ylabel("ROC-AUC")
    ax.set_title("(a) 随机缺失注入下的性能衰减"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    labels, vals, colors = [], [], []
    for _, r in shift.iterrows():
        labels.append(f"训练{r['train_group']}\n测试{r['eval_group']}")
        vals.append(r["roc_auc"])
        colors.append("#3182bd" if r["domain"] == "in_domain" else "#e6550d")
    ax.bar(range(len(vals)), vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.003, f"{v:.4f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(min(vals) - 0.06, max(vals) + 0.03)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("(b) 年龄域迁移：蓝=同域，橙=跨域")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_robustness.png")
    plt.close(fig)


def fig_leakage():
    df = pd.read_csv(TABLES / "leakage_experiment_folds.csv")
    summ = pd.read_csv(TABLES / "leakage_experiment_summary.csv").set_index("scheme")
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    g = df.groupby("scheme")["roc_auc"]
    means = g.mean().reindex(["random_encounter_level", "patient_grouped"])
    stds = g.std().reindex(["random_encounter_level", "patient_grouped"])
    ax.bar(["按住院记录随机划分\n(同一患者可跨折)", "患者级分组划分\n(本文采用)"], means,
           yerr=stds, capsize=5, color=["#e6550d", "#3182bd"], width=0.55)
    rng = np.random.RandomState(0)
    for i, sch in enumerate(["random_encounter_level", "patient_grouped"]):
        vals = df[df["scheme"] == sch]["roc_auc"].values
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, color="k", s=14, zorder=5)
    for i, m in enumerate(means):
        ax.text(i, m + stds.iloc[i] + 0.002, f"{m:.4f}±{stds.iloc[i]:.4f}", ha="center", fontsize=8.5)
    leak_share = summ.loc["random_encounter_level", "leaked_val_share_mean"]
    delta = summ.loc["random_encounter_level", "roc_mean"] - summ.loc["patient_grouped", "roc_mean"]
    ax.text(0.02, 0.97, f"随机划分下 {leak_share*100:.1f}% 的验证记录来自训练集中出现过的患者\n"
                        f"ΔROC-AUC = {delta:+.4f}（点估计差异很小，误差棒为 1 标准差）",
            transform=ax.transAxes, va="top", fontsize=8)
    lo = min(df["roc_auc"]) - 0.004
    hi = max(df["roc_auc"]) + (max(df["roc_auc"]) - lo) * 0.45
    ax.set_ylim(lo, hi)
    ax.set_ylabel("5折交叉验证 ROC-AUC")
    ax.set_title("患者级泄漏对照实验：随机划分 vs 患者分组划分")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_leakage.png")
    plt.close(fig)


if __name__ == "__main__":
    for fn in (fig_benchmark, fig_ablation, fig_calibration, fig_decision_curve, fig_cost,
               fig_conformal, fig_selective, fig_robustness, fig_leakage):
        try:
            fn()
            print("ok", fn.__name__)
        except Exception as e:  # keep going so a missing table doesn't block the rest
            print("FAIL", fn.__name__, repr(e))