"""Run the whole pipeline end-to-end (order matters).

Usage:
    python scripts/run_all.py            # everything
    python scripts/run_all.py --quick    # skip the slow tuning/benchmark stages
Each stage prints its own log; results land in results/tables, results/figures,
results/predictions.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LOGS = ROOT / "results" / "logs"
LOGS.mkdir(parents=True, exist_ok=True)

STAGES_FULL = [
    ("download_data.py", "数据下载与校验"),
    ("data_audit.py", "数据审计与EDA"),
    ("preprocessing.py", "预处理自检（患者级分折）"),
    ("run_benchmark.py", "六模型主基准（Protocol A）"),
    ("run_tuning.py", "Optuna 超参搜索（LGBM/XGB）"),
    ("run_ablation.py", "特征工程消融 S1→S4"),
    ("run_leakage_experiment.py", "患者级泄漏对照实验"),
    ("run_imbalance.py", "类别不平衡策略对比"),
    ("run_trust_analysis.py", "校准/共形/选择性预测（Protocol B）"),
    ("run_cost_sensitive.py", "代价敏感决策曲线"),
    ("run_explain.py", "SHAP 与排列重要性"),
    ("run_fairness.py", "亚组公平性审计"),
    ("run_robustness.py", "稳健性与显著性检验"),
    ("make_figures.py", "结果图表"),
    ("make_tuning_figure.py", "Optuna 调参历史图（图 5-3）"),
]
STAGES_QUICK = [s for s in STAGES_FULL if s[0] not in ("run_benchmark.py", "run_tuning.py")]


def main():
    quick = "--quick" in sys.argv
    stages = STAGES_QUICK if quick else STAGES_FULL
    for script, desc in stages:
        t0 = time.time()
        print(f"\n=== [{desc}] {script} ===", flush=True)
        with open(LOGS / f"{script.replace('.py', '')}.log", "w", encoding="utf-8") as log:
            proc = subprocess.run([sys.executable, str(SRC / script)], stdout=log,
                                  stderr=subprocess.STDOUT)
        print(f"    exit={proc.returncode}  {time.time() - t0:.1f}s", flush=True)
        if proc.returncode != 0:
            print(f"    !! see {LOGS / (script.replace('.py', '') + '.log')}")
            sys.exit(proc.returncode)


if __name__ == "__main__":
    main()