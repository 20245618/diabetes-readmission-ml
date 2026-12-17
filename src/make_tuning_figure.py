"""Optuna tuning history figure (fig_tuning.png)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES, FIGURES, setup_matplotlib  # noqa: E402

setup_matplotlib()


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    bench = pd.read_csv(TABLES / "bench_model_comparison.csv").set_index("model")
    for ax, key, zh in zip(axes, ["lgbm", "xgb"], ["LightGBM（40 轮）", "XGBoost（25 轮）"]):
        t = pd.read_csv(TABLES / f"tuning_{key}_trials.csv")
        x = t["number"].values
        y = t["value"].values
        ax.scatter(x, y, s=16, color="#9ecae1", edgecolor="#3182bd", linewidth=0.5, label="单轮 CV PR-AUC", zorder=3)
        ax.plot(x, t["value"].cummax().values, color="#08519c", lw=1.8, label="历史最优（best-so-far）")
        ax.axhline(bench.loc[key, "cv_pr_mean"], color="#666666", ls="--", lw=1.0,
                   label=f"{key.upper()} 默认 {bench.loc[key,'cv_pr_mean']:.4f}")
        ax.axhline(bench.loc["catboost", "cv_pr_mean"], color="#9467bd", ls=":", lw=1.2,
                   label=f"CatBoost 默认 {bench.loc['catboost','cv_pr_mean']:.4f}")
        ax.set_title(zh)
        ax.set_xlabel("Optuna 试验编号")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower right")
    axes[0].set_ylabel("4 折患者级分组 CV PR-AUC")
    fig.suptitle("超参搜索历史：Optuna（目标 = 开发集平均 PR-AUC，测试折未参与）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_tuning.png", dpi=200)
    plt.close(fig)
    print("ok fig_tuning")


if __name__ == "__main__":
    main()