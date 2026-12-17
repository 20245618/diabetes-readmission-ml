# 30 天再入院风险预测：数据审计、可解释建模与不确定性决策

机器学习课程项目：以 UCI **Diabetes 130-US Hospitals (1999–2008)** 数据集为对象，完成“数据层 → 方法层 → 分析层 → 验证层”的端到端研究。
所有表格与图中的数字均由 `results/tables/` 下保存的真实运行结果自动读入生成，代码、结果表与图全部公开，可一键复现。

- 报告（Word）：`报告_基于机器学习的30天再入院风险预测.docx`
- 报告（PDF）：`报告_基于机器学习的30天再入院风险预测.pdf`

## 主要结果（测试折 fold 0，19,919 条记录，未参与任何模型选择）

| 指标 | CatBoost（最终模型） | 95% bootstrap CI |
|---|---|---|
| ROC-AUC | 0.6799 | [0.6676, 0.6915] |
| PR-AUC | 0.2416 | [0.2249, 0.2582] |
| Brier | 0.0952 | [0.0921, 0.0983] |
| F1（dev 阈值 0.133） | 0.2890 | [0.2757, 0.3015] |

- 6 类模型（LR / RF / LightGBM / XGBoost / CatBoost / MLP）全部落在 ROC-AUC 0.664–0.680 的窄带内；相对单一模型基线 PR-AUC 提升显著，对 LightGBM 的 ROC-AUC 差异不显著。
- 原生概率已良好校准（协议 B：ECE 0.0040，校准斜率 0.980），Platt / 等渗回归等事后校准无实质收益。
- 代价敏感（r = C_FN : C_FP = 10）时较“全部不干预”降低人均期望代价 34.9%，理论贝叶斯阈值 1/(1+r) 全区间不劣于 dev 经验阈值。
- 边际共形在 11% 正类下正类条件覆盖仅 0.127；Mondrian 类条件共形修复到 0.911（α = 0.10），代价是 66% 的样本落入不确定集合。
- 阴性结果如实报告：患者级泄漏对照 ΔROC = −0.0002；S3→S4 特征增益 +0.0006 PR-AUC；缺失注入下 CatBoost 比 LR 更敏感。

## 仓库结构

```
├─ data/raw/                 原始 CSV（由脚本下载，不入库）
├─ src/                      全部实验代码
│  ├─ config.py              路径、随机种子、排除代码表、ICD-9 章节映射
│  ├─ download_data.py       下载 UCI 数据并校验 SHA-256
│  ├─ data_audit.py          数据审计与 EDA（表/图 2-x）
│  ├─ preprocessing.py       清洗、特征工程 S1–S4、患者级 5 折划分
│  ├─ models.py              6 类模型封装、指标、阈值、校准工具
│  ├─ run_benchmark.py       主基准（协议 A：dev 4 折 CV + test）
│  ├─ run_tuning.py          Optuna 超参搜索（LGBM 40 轮 / XGB 25 轮）
│  ├─ run_ablation.py        特征集消融 S1→S4
│  ├─ run_leakage_experiment.py  患者级泄漏对照实验
│  ├─ run_imbalance.py       类别权重 / 欠采样对比
│  ├─ run_trust_analysis.py  校准、共形预测、选择性转介（协议 B）
│  ├─ run_cost_sensitive.py  代价敏感阈值与决策曲线
│  ├─ run_explain.py         SHAP、排列重要性、个案瀑布
│  ├─ run_fairness.py        亚组公平性审计（bootstrap CI）
│  ├─ run_robustness.py      缺失注入、年龄域迁移、单次住院子集、配对 bootstrap、McNemar
│  ├─ make_figures.py        结果图（9 张）
│  └─ make_tuning_figure.py  Optuna 调参历史图（图 5-3）
├─ scripts/
│  ├─ run_all.py             一键全流程（--quick 跳过基准与调参）
│  └─ smoke_models.py        环境冒烟测试
├─ results/
│  ├─ tables/                全部 CSV/JSON 结果表（报告数字的唯一来源）
│  ├─ figures/               18 张 PNG 图
│  ├─ predictions/           测试折/开发集预测概率（.npy）
│  └─ logs/                  运行日志
├─ report/                   报告生成代码（python-docx，逐章读取 results/tables）
│  ├─ build_report.py        装配 Word 报告
│  ├─ data_ctx.py, docx_helpers.py
│  └─ sec_front.py, sec_data.py, sec_method.py, sec_results.py, sec_back.py
├─ requirements.txt
└─ LICENSE (MIT)
```

## 数据与校验

原始数据不随仓库提交，运行 `python src/download_data.py` 自动从 UCI 下载：

- URL: `https://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip`
- `diabetic_data.csv`（19,159,383 bytes）
  SHA-256 = `0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97`
- `IDs_mapping.csv`（2,547 bytes）
  SHA-256 = `f1bb82b471cb34649352597572c9b1fb00bd27f77b9f5a22a03dc3eb1039749e`
- 101,766 条住院记录、50 个字段；临床排除（死亡/临终关怀出院 2,423 条、性别无效 3 条）后保留 **99,340 条**（69,987 名患者，阳性率 11.39%）。
- 划分：患者级分层分组 5 折（`results/tables/split_meta.csv`，与 `design_meta_with_folds.csv` 相同）；折 0 为测试折（19,919 条），协议 A 用折 1–4 做 4 折 dev 交叉验证，协议 B 用折 2–4 训练、折 1 校准、折 0 测试。

## 快速开始

```bash
# Python 3.12；依赖固定版本见 requirements.txt
pip install -r requirements.txt

python scripts/smoke_models.py        # 冒烟测试（几十秒）
python scripts/run_all.py             # 全流程（单机约 40–60 分钟）
python scripts/run_all.py --quick     # 跳过基准与调参两个最耗时阶段（数分钟）
python report/build_report.py         # 重新生成 Word 报告（可选）
```

用 Word 打开生成的 `.docx` 后更新目录域（`Ctrl+A` → `F9`）即可刷新页码；
PDF 版本由 Word “另存为 PDF”导出。

复现细节：

- 全部随机性由 `RANDOM_STATE = 42` 固定（划分、模型、Optuna 采样器、bootstrap、SHAP 抽样）。
- 树模型线程数 `n_jobs = 16`（16 GB 内存约束），未使用 GPU。
- 实测耗时（i9-14900HX 32 线程 / 16 GB）：主基准约 17 分钟（CatBoost 5 折 806 s）；Optuna 40+25 轮约 13 分钟（511 s + 267 s）；其余实验合计约 15 分钟。
- 报告的每一个数字都在 `report/*.py` 中以 `c.f(c.xxx.loc[...])` 形式从 `results/tables/` 直接读取，无手工抄写。

## 结果表索引（节选）

| 文件 | 内容 |
|---|---|
| `audit_summary.json`, `audit_*.csv` | 数据审计：规模、排除、缺失信息性、单变量信号 |
| `split_meta.csv` | 每条记录的折号、患者号、标签与公平性属性 |
| `bench_model_comparison.csv`, `bench_baseline_rules.csv` | 六模型与规则基线（表 5-1、5-2） |
| `ablation_feature_sets.csv` | S1–S4 消融（表 5-3） |
| `leakage_experiment_summary.csv` | 患者级泄漏对照（表 2-8 与 5.3 节；`fig_leakage.png`） |
| `imbalance_strategies.csv` | 类别权重 / 欠采样（表 5-4） |
| `tuning_*_trials.csv`, `tuned_model_test_metrics.csv` | Optuna 逐轮记录与调参后测试指标（表 5-5、图 5-3） |
| `calibration_metrics.csv`, `calibration_murphy_decomposition.csv` | 校准与 Murphy 分解（表 5-6、5-7） |
| `cost_sensitive_table.csv`, `decision_curve.csv` | 代价敏感阈值与决策曲线（表 5-8、图 5-5/5-6） |
| `conformal_summary.csv`, `conformal_coverage_curve.csv` | Split / Mondrian 共形（表 5-9、图 5-7） |
| `selective_referral_capacity.csv`, `selective_triage_band.csv` | 容量曲线与三区制分诊（表 5-10、5-11） |
| `shap_global_importance.csv`, `permutation_importance.csv`, `importance_agreement.json` | SHAP / 排列重要性与一致性（表 5-12、5-13） |
| `fairness_by_group.csv`, `fairness_gaps_bootstrap.csv` | 亚组公平性与差距 CI（表 5-14、5-15） |
| `bootstrap_ci.csv`, `bootstrap_delta_vs_baselines.csv`, `mcnemar_tests.csv` | 显著性检验（表 5-16、5-17） |
| `robustness_*.csv` | 缺失注入、年龄域迁移、单次住院（表 5-18–5-20） |

## 引用

若使用本仓库内容，请引用数据集原文：

> Strack B, DeShazo J P, Gennings C, et al. Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records. *BioMed Research International*, 2014: 781670.

## 许可

代码以 MIT License 发布（见 `LICENSE`）；原始数据集版权归 UCI Machine Learning Repository 及原作者所有。