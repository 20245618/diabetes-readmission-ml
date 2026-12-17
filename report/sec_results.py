"""Chapter 5: Results and analysis."""
from __future__ import annotations

from docx_helpers import (add_bullets, add_figure, add_heading, add_para, add_table, page_break)
from data_ctx import FIGURES, rc

MODEL_CN = {"lr": "LR 逻辑回归", "rf": "RF 随机森林", "lgbm": "LightGBM", "xgb": "XGBoost",
            "catboost": "CatBoost", "mlp": "MLP"}
RULE_CN = {"majority_all_negative": "多数类（全判负）", "rule_prior_inpatient>=1": "规则：既往住院≥1",
           "rule_prior_inpatient>=2": "规则：既往住院≥2"}
STRAT_CN = {"none": "不处理 (none)", "class_weight": "类别加权 (class_weight)", "undersample_1to2": "欠采样 1:2",
            "undersample_1to3": "欠采样 1:3", "undersample_1to1": "欠采样 1:1"}
CONF_CN = {"split_marginal": "Split 边际共形", "mondrian_class_conditional": "Mondrian 类条件共形"}
DEC_CN = {"auto_negative": "自动阴性（集合 {0}）", "human_review": "人工复核（集合 {0,1}）",
          "auto_positive": "自动阳性（集合 {1}）"}


def chapter5(doc, ctx):
    c = ctx
    b = c.bench
    r = c.bench_rules

    add_heading(doc, "5　分析层：结果与讨论", 1)
    add_para(doc,
             "本章按“主基准 → 特征与训练策略 → 概率与不确定性 → 决策 → 解释与公平性 → 稳健性”的顺序展开。"
             "除特别注明外，所有数值均直接取自 results/tables/ 下的结果文件；测试折（折 0，19,919 条，正例率 11.38%）"
             "在模型选择与调参中从未被使用。")

    # ------------------------------------------------------------------ 5.1
    add_heading(doc, "5.1　主基准：六类模型与规则基线的对比", 2)
    add_para(doc,
             "表 5-1 与表 5-2 分别给出各模型的排序/概率指标与阈值决策指标，图 5-1 用四个子图展示同一结果的直观对比"
             "（ROC 曲线、PR 曲线、测试折 ROC-AUC/PR-AUC 柱状图、Recall@FPR≤10% 柱状图）。")
    order = ["lr", "rf", "lgbm", "xgb", "catboost", "mlp"]
    rows = [("模型", "开发集 CV\nROC-AUC", "开发集 CV\nPR-AUC", "测试折\nROC-AUC", "测试折\nPR-AUC",
             "测试折\nBrier", "测试折\nECE", "Recall@\nFPR≤10%")]
    for k in order:
        m = b.loc[k]
        rows.append((MODEL_CN[k], f"{c.f(m['cv_roc_mean'])}±{c.f(m['cv_roc_std'])}", c.f(m["cv_pr_mean"]),
                     c.f(m["test_roc_auc"]), c.f(m["test_pr_auc"]), c.f(m["test_brier"]), c.f(m["test_ece"]),
                     c.f(m["recall_at_fpr10"])))
    add_table(doc, rows, "表 5-1　主基准：开发集 4 折 CV 与测试折上的排序/概率指标（S4_full，协议 A）",
              col_widths=[1.5, 1.95, 1.5, 1.45, 1.45, 1.35, 1.35, 1.35], font_size=8.0,
              note="注：CV 为开发集（折 1–4）患者级分组 4 折的均值±标准差；测试折 19,919 条只评估一次。"
                   "规则基线无 CV：多数类规则 ROC=0.5000、PR=0.1138；规则“既往住院≥1”ROC=0.5944、PR=0.1425；"
                   "规则“既往住院≥2”ROC=0.5708、PR=0.1407（详见 bench_baseline_rules.csv）。")

    rows = [("模型 / 规则", "F1@0.5", "召回@0.5", "开发集 F1\n最优阈值", "F1@thr", "召回@thr", "精确率@thr", "预测阳性率\n@thr")]
    for k in order:
        m = b.loc[k]
        rows.append((MODEL_CN[k], c.f(m["f1_at_05"], 3), c.f(m["recall_at_05"], 3), c.f(m["thr_f1_dev"], 3),
                     c.f(m["f1_at_thr"], 3), c.f(m["recall_at_thr"], 3), c.f(m["precision_at_thr"], 3),
                     c.f(m["pos_rate_pred_thr"], 3)))
    for k in ["majority_all_negative", "rule_prior_inpatient>=1", "rule_prior_inpatient>=2"]:
        m = r.loc[k]
        rows.append((RULE_CN[k], c.f(m["f1"], 3), c.f(m["recall"], 3), "—", c.f(m["f1"], 3),
                     c.f(m["recall"], 3), c.f(m["precision"], 3), c.f(m["pos_rate_pred"], 3)))
    add_table(doc, rows, "表 5-2　主基准：阈值后的决策指标（默认阈值 0.5 与开发集 F1 最优阈值）",
              col_widths=[1.9, 1.05, 1.1, 1.35, 1.05, 1.1, 1.25, 1.35], font_size=8.0, first_col_left=True,
              note="注：thr 为开发集 OOF 预测上使 F1 最大的阈值（对规则基线与多数类规则即其自身决策规则，故 thr 列记“—”）。"
                   "F1@0.5 对模型无意义地低，因为校准良好的概率很少超过 0.5；模型间应以 thr 或 Recall@FPR≤10% 比较。")
    add_figure(doc, FIGURES / "fig_bench_models.png", "图 5-1　六类模型的测试折 ROC / PR 曲线与指标对比（虚线为随机猜测 PR-AUC=0.1138）", width_cm=15.4)
    add_para(doc,
             f"**排序能力。**按预先设定的开发集 CV PR-AUC，排序为 CatBoost（{c.f(b.loc['catboost','cv_pr_mean'])}）> LightGBM"
             f"（{c.f(b.loc['lgbm','cv_pr_mean'])}）> XGBoost（{c.f(b.loc['xgb','cv_pr_mean'])}）> RF（{c.f(b.loc['rf','cv_pr_mean'])}）"
             f"> LR（{c.f(b.loc['lr','cv_pr_mean'])}）> MLP（{c.f(b.loc['mlp','cv_pr_mean'])}）。在从未参与选择的测试折上，这一排序除"
             f"LR 与 MLP 的末两位互换外完全保持：CatBoost 取得最高的测试 ROC-AUC {c.f(b.loc['catboost','test_roc_auc'])} 与"
             f" PR-AUC {c.f(b.loc['catboost','test_pr_auc'])}（相对逻辑回归的 {c.f(b.loc['lr','test_roc_auc'])}/{c.f(b.loc['lr','test_pr_auc'])} "
             "分别高 1.0 与 2.7 个百分点，PR-AUC 相对提升约 12.6%）；LightGBM 紧随其后（"
             f"{c.f(b.loc['lgbm','test_roc_auc'])}/{c.f(b.loc['lgbm','test_pr_auc'])}）。MLP 与 XGBoost 的默认配置在本数据上"
             f"表现偏弱（测试 ROC-AUC {c.f(b.loc['mlp','test_roc_auc'])}、{c.f(b.loc['xgb','test_roc_auc'])}），后者在调参后"
             "显著回升（5.5 节）。CV 与测试的绝对差普遍小于 0.005，说明患者级划分下模型选择是稳定的，不存在“CV 好、测试崩”的过拟合。")
    add_para(doc,
             f"**概率质量与临床可用的召回点。**校准良好的模型其 Brier 不应超过“恒预测患病率”的 Brier（π(1−π)="
             f"{c.f(0.1138*0.8862,4)}）：六模型 Brier 在 {c.f(b['test_brier'].min())}–{c.f(b['test_brier'].max())} 之间，"
             f"均略低于该无信息基线（约低 4%–6%）——这与弱信号任务的本质一致，Brier 的大约 94% 来自不可约的不确定性项（见 5.6 节"
             f"Murphy 分解）。ECE 最小的是 CatBoost（{c.f(b.loc['catboost','test_ece'])}）与 RF（{c.f(b.loc['rf','test_ece'])}），"
             f"最大的是 XGBoost 默认（{c.f(b.loc['xgb','test_ece'])}）——注意后者排序并不差，说明排序与校准确实是两件事。"
             f"在假阳性率不超过 10% 的约束下，CatBoost 可召回 {c.pct(b.loc['catboost','recall_at_fpr10'])} 的真实再入院患者"
             f"（LightGBM {c.pct(b.loc['lgbm','recall_at_fpr10'])}，MLP 最低 {c.pct(b.loc['mlp','recall_at_fpr10'])}），"
             "这正是出院随访资源极其有限时的实际工作点。")
    add_para(doc,
             f"**决策阈值与规则基线。**在默认阈值 0.5 下，所有模型的 F1 都低于 0.06——校准良好的概率极少超过 0.5，"
             "直接把 0.5 当作临床阈值是错误用法。改用开发集 F1 最优阈值（0.133–0.150）后，F1 升至 0.276–0.295，"
             f"模型间差距缩小到 0.02 以内（LightGBM {c.f(b.loc['lgbm','f1_at_thr'],3)} 最高，CatBoost {c.f(b.loc['catboost','f1_at_thr'],3)}，"
             f"LR {c.f(b.loc['lr','f1_at_thr'],3)}），此时 CatBoost 的召回为 {c.f(b.loc['catboost','recall_at_thr'],3)}、精确率为 "
             f"{c.f(b.loc['catboost','precision_at_thr'],3)}（对 {c.pct(b.loc['catboost','pos_rate_pred_thr'])} 的患者发出预警）。"
             f"规则“既往住院≥1”用 {c.pct(r.loc['rule_prior_inpatient>=1','pos_rate_pred'])} 的预警率（约为 CatBoost 的 1.3 倍）"
             f"取得了召回 {c.f(r.loc['rule_prior_inpatient>=1','recall'],3)}、精确率 {c.f(r.loc['rule_prior_inpatient>=1','precision'],3)}、"
             f"F1 {c.f(r.loc['rule_prior_inpatient>=1','f1'],3)}——**仅用一列 number_inpatient 的裸规则就逼近了六类模型的 F1**。"
             "这并非模型无用，而是提示两件事：其一，F1 是阈值敏感且粗略的指标，模型相对规则的真正优势在排序（PR-AUC 0.2416 对 0.1425）"
             "与风险分层的细腻程度（5.9 节的能力曲线）；其二，任何复杂模型都应把“既往住院≥1 即转介”作为必须显著超越的强基线，"
             "而 LR 相对该规则在 F1 上仅高 0.027。")
    add_para(doc,
             f"**代价与时间的权衡。**单次在 79,421 条开发集上重训的耗时分别为：LightGBM {c.f(b.loc['lgbm','fit_seconds'],0)} s、"
             f"LR {c.f(b.loc['lr','fit_seconds'],0)} s、XGBoost {c.f(b.loc['xgb','fit_seconds'],0)} s、RF {c.f(b.loc['rf','fit_seconds'],0)} s、"
             f"MLP {c.f(b.loc['mlp','fit_seconds'],0)} s、CatBoost {c.f(b.loc['catboost','fit_seconds'],0)} s（≈13 分钟，是 LightGBM 的"
             "约 50 倍）。CatBoost 的优势（PR-AUC +0.008 对 LightGBM）是否值得 50 倍的训练时间，是不容忽视的工程问题；"
             "在批处理每日更新一次的场景下尚可接受，在需要频繁重训的场景下 LightGBM 是更务实的选择。")

    # ------------------------------------------------------------------ 5.2
    add_heading(doc, "5.2　特征集消融：增益究竟来自哪里", 2)
    add_para(doc,
             "为回答“哪些特征工程真正有用”，固定 LightGBM 默认参数与协议 A，只改变特征集 S1→S4（表 2-6），结果见表 5-3 与图 5-2。")
    ab = c.ablation
    rows = [("特征集", "特征数", "CV ROC-AUC", "CV PR-AUC", "测试 ROC-AUC", "测试 PR-AUC", "测试 Brier", "测试 ECE", "F1@thr")]
    for s, name in [("S1_base", "S1_base（原始字段）"), ("S2_util", "S2_util（+利用率）"),
                    ("S3_icd", "S3_icd（+ICD-9 章节）"), ("S4_full", "S4_full（+用药/检验）")]:
        m = ab.loc[s]
        rows.append((name, str(int(m["n_features"])), f"{c.f(m['cv_roc_mean'])}±{c.f(m['cv_roc_std'])}",
                     c.f(m["cv_pr_mean"]), c.f(m["test_roc_auc"]), c.f(m["test_pr_auc"]), c.f(m["test_brier"]),
                     c.f(m["test_ece"]), c.f(m["f1_at_thr"], 3)))
    add_table(doc, rows, "表 5-3　特征集消融（LightGBM 默认参数，协议 A，S1 ⊂ S2 ⊂ S3 ⊂ S4）",
              col_widths=[2.4, 0.75, 1.7, 1.0, 1.4, 1.4, 1.35, 1.15, 1.15], font_size=8.0, first_col_left=True,
              note="注：消融只改变特征集，模型（LightGBM，表 3-1 默认参数）与划分固定；逐层差值见正文。")
    add_figure(doc, FIGURES / "fig_ablation.png", "图 5-2　四层特征集的 CV 与测试指标对比", width_cm=14.6)
    s1, s2, s3, s4 = ab.loc["S1_base"], ab.loc["S2_util"], ab.loc["S3_icd"], ab.loc["S4_full"]
    add_para(doc,
             f"**S1→S2（利用率与复杂度特征，+11 个）：几乎没有增益。**CV ROC-AUC 仅从 {c.f(s1['cv_roc_mean'])} 变为 "
             f"{c.f(s2['cv_roc_mean'])}（+{c.f(s2['cv_roc_mean']-s1['cv_roc_mean'])}），CV PR-AUC +{c.f(s2['cv_pr_mean']-s1['cv_pr_mean'])}；"
             f"测试折 PR-AUC 甚至略降（{c.f(s1['test_pr_auc'])}→{c.f(s2['test_pr_auc'])}）。这一结果与 2.3.3 节的相关性分析一致："
             "比率型特征（每日检查次数等）基本是原始计数的确定性变换，原始计数已经在树上，树本身就能学到它们的交互与阈值；"
             "换言之，这 11 个特征携带的是“被重新计算了一遍的信息”，而非新信息。**如果只追求最少特征，S2 可以直接去掉。**")
    add_para(doc,
             f"**S2→S3（ICD-9 章节映射）：增益的全部来源。**把 700 余水平的原始诊断码替换为 15 个临床章节（并加 3 个章节/糖尿病"
             f"诊断特征）后，CV ROC-AUC 从 {c.f(s2['cv_roc_mean'])} 跃升至 {c.f(s3['cv_roc_mean'])}（+{c.f(s3['cv_roc_mean']-s2['cv_roc_mean'])}），"
             f"CV PR-AUC 从 {c.f(s2['cv_pr_mean'])} 升至 {c.f(s3['cv_pr_mean'])}（+{c.f(s3['cv_pr_mean']-s2['cv_pr_mean'])}，相对提升约 "
             f"{c.pct((s3['cv_pr_mean']-s2['cv_pr_mean'])/s2['cv_pr_mean'],0)}）；测试折 ROC-AUC {c.f(s2['test_roc_auc'])}→{c.f(s3['test_roc_auc'])}，"
             f"PR-AUC {c.f(s2['test_pr_auc'])}→{c.f(s3['test_pr_auc'])}。更值得注意的是校准：测试 ECE 从 {c.f(s2['test_ece'])} 降到 "
             f"{c.f(s3['test_ece'])}（改善约 4 倍），说明高基数稀疏的原始诊断码不仅没有带来排序收益，还让模型输出的概率变得不可靠。"
             "为何章节映射如此有效？其一，原始诊断码中有数百个只出现几次的水平，LightGBM 对低频类别的分裂本质上是在拟合噪声；"
             "其二，章节级类别提供了可共享的临床结构——“循环系统”“呼吸系统”“内分泌代谢”下的不同具体编码可以共享统计强度；"
             "其三，糖尿病 250.xx 是出现最多的编码（糖尿病队列），仅靠它区分“是否有糖尿病诊断”信息量与章节重叠，需由 "
             "diabetes_diag_count 单独补充。")
    add_para(doc,
             f"**S3→S4（用药类别聚合与检验组合，+11 个）：同样没有可测的增益。**CV ROC-AUC {c.f(s3['cv_roc_mean'])}→{c.f(s4['cv_roc_mean'])}，"
             f"CV PR-AUC {c.f(s3['cv_pr_mean'])}→{c.f(s4['cv_pr_mean'])}（均基本不变，差异在折间标准差 ±{c.f(s3['cv_roc_std'])} 之内）；"
             f"测试折 ROC-AUC {c.f(s3['test_roc_auc'])}→{c.f(s4['test_roc_auc'])}（+{c.f(s4['test_roc_auc']-s3['test_roc_auc'])}），"
             f"PR-AUC {c.f(s3['test_pr_auc'])}→{c.f(s4['test_pr_auc'])}（+{c.f(s4['test_pr_auc']-s3['test_pr_auc'])}）。最终模型仍采用 S4，"
             "原因并不是它“更好”（消融并不支持这一点），而是它在测试折上与 S3 持平、F1@thr 略好（"
             f"{c.f(s4['f1_at_thr'],3)} 对 {c.f(s3['f1_at_thr'],3)}），且保留了临床可解读的用药类别；若以奥卡姆剃刀为准，S3 是更经济的等价选择。"
             "**如实报告这一“阴性”的消融结果是本节的核心：在强基线（ICD 章节）之上继续堆叠领域特征，收益远小于把原始诊断码"
             "整理成临床结构带来的收益。**")

    # ------------------------------------------------------------------ 5.3
    add_heading(doc, "5.3　患者级泄漏对照实验（复核）", 2)
    add_para(doc,
             "泄漏对照的数值已在第 2.5.2 节表 2-8 与图 2-4 给出：随机记录级划分与患者级划分的 5 折 ROC-AUC 分别为 "
             f"{c.f(c.leak.loc['random_encounter_level','roc_mean'])}±{c.f(c.leak.loc['random_encounter_level','roc_std'])} 与 "
             f"{c.f(c.leak.loc['patient_grouped','roc_mean'])}±{c.f(c.leak.loc['patient_grouped','roc_std'])}，差值为 "
             f"{c.f(c.leak.loc['random_encounter_level','delta_roc'])}（PR-AUC 差值 {c.f(c.leak.loc['random_encounter_level','delta_pr'])}），"
             "尽管随机划分下 41.5% 的验证记录来自训练集中出现过的患者。解读：在本数据上，患者级泄漏不抬高排序指标，但把折间"
             "标准差扩大了约 3 倍；因此本文所有后续分析均使用患者级划分。这个阴性结果本身是方法层的贡献之一——它阻止了把"
             "“0.68 的 AUC 都是泄漏抬高的”当作不经检验的口头结论。")

    # ------------------------------------------------------------------ 5.4
    add_heading(doc, "5.4　类别不平衡策略：重采样 vs 调阈值", 2)
    add_para(doc,
             "表 5-4 比较四种处理策略（LightGBM 默认参数、S4_full、协议 A；欠采样重复 3 次取均值）。")
    imb = c.imbalance
    rows = [("策略", "OOF\nROC-AUC", "OOF\nPR-AUC", "测试\nROC-AUC", "测试\nPR-AUC", "测试\nBrier", "测试\nECE",
             "F1@0.5", "召回@0.5", "thr_f1_dev", "F1@thr")]
    for s in ["none", "class_weight", "undersample_1to2", "undersample_1to1"]:
        m = imb.loc[s]
        rows.append((STRAT_CN[s], c.f(m["oof_roc_auc"]), c.f(m["oof_pr_auc"]), c.f(m["test_roc_auc"]), c.f(m["test_pr_auc"]),
                     c.f(m["test_brier"]), c.f(m["test_ece"]), c.f(m["f1_at_05"], 3), c.f(m["recall_at_05"], 3),
                     c.f(m["thr_f1_dev"], 3), c.f(m["f1_at_thr"], 3)))
    add_table(doc, rows, "表 5-4　类别不平衡处理策略对比（LightGBM 默认，S4_full，协议 A）",
              col_widths=[1.9, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 1.0, 1.05, 0.95], font_size=8.0, first_col_left=True,
              note="注：OOF 为开发集 4 折外推预测；thr_f1_dev 为各策略自身在开发集 OOF 上使 F1 最大的阈值；"
                   "欠采样 strategy 的数值为 3 次随机抽样的均值（见 imbalance_strategies.csv）。")
    n0, n1, n2, n3 = imb.loc["none"], imb.loc["class_weight"], imb.loc["undersample_1to2"], imb.loc["undersample_1to1"]
    add_para(doc,
             f"**结论一：重采样/重加权会降低排序质量，且越激进降得越多。**测试 PR-AUC 沿 none（{c.f(n0['test_pr_auc'])}）→ "
             f"class_weight（{c.f(n1['test_pr_auc'])}）→ 欠采样 1:2（{c.f(n2['test_pr_auc'])}）→ 欠采样 1:1（{c.f(n3['test_pr_auc'])}）"
             f"单调下降；ROC-AUC 从 {c.f(n0['test_roc_auc'])} 降到 {c.f(n3['test_roc_auc'])}。原因并不神秘：重加权后模型为降低"
             "加权损失，把决策边界推向负类更深处，牺牲了高概率端的排序分辨率；欠采样更直接丢弃了约 74%–87% 的负类样本"
             "（保留全部正例、只抽 1–2 倍数量的负例），而负类正是“什么样的患者不会再入院”的对照信息。")
    add_para(doc,
             f"**结论二：重采样破坏概率校准，而概率校准恰恰是下游决策的基础。**测试 ECE 从 none 的 {c.f(n0['test_ece'])} "
             f"暴涨到 class_weight 的 {c.f(n1['test_ece'])}、欠采样 1:2 的 {c.f(n2['test_ece'])} 与 1:1 的 {c.f(n3['test_ece'])}；"
             f"Brier 从 {c.f(n0['test_brier'])} 恶化到 {c.f(n3['test_brier'])}（后者是无信息基线 π(1−π)=0.1009 的两倍多）。"
             f"class_weight 下预测阳性率在阈值 0.5 处达到 {c.pct(n1['pred_pos_rate_05'])}，而真实患病率仅 11.38%——"
             "它把“输出概率”改成了“加权后的分数”，不再是可解释的风险。")
    add_para(doc,
             f"**结论三：不平衡问题在决策层用阈值就能解决，无需在训练层动样本。**none 策略在阈值 0.5 处召回仅 {c.pct(n0['recall_at_05'])}，"
             f"但把阈值换成开发集 F1 最优的 {c.f(n0['thr_f1_dev'],3)} 后，F1 从 {c.f(n0['f1_at_05'],3)} 升至 {c.f(n0['f1_at_thr'],3)}、"
             f"召回升至 {c.pct(n0['recall_at_thr'])}；而 class_weight/欠采样的 F1@0.5 虽然升到 0.26–0.28，其自身调阈值后的"
             f" F1@thr 也只有 {c.f(n1['f1_at_thr'],3)}/{c.f(n2['f1_at_thr'],3)}/{c.f(n3['f1_at_thr'],3)}，全部低于 none 的 "
             f"{c.f(n0['f1_at_thr'],3)}。**“换阈值”全面优于“改样本分布”**——这一结论与 5.6 节原始概率的良好校准互相印证，"
             "也是本文把后续所有分析建立在未做重采样的 CatBoost 原始概率之上的原因。")

    # ------------------------------------------------------------------ 5.5
    add_heading(doc, "5.5　Optuna 超参数搜索", 2)
    add_para(doc,
             "在开发集（折 1–4）上以 4 折患者级分组的平均 PR-AUC 为目标，用 Optuna TPE（种子 42）搜索 LightGBM 40 轮、"
             "XGBoost 25 轮。图 5-3 给出逐轮 CV PR-AUC 与历史最优曲线（虚线为默认参数水平，点线为 CatBoost 默认水平），"
             "表 5-5 比较调参后的 LightGBM/XGBoost 与默认配置、CatBoost 的 CV/测试指标（含 OOF 指标 from "
             "tuned_model_oof_summary.csv）。")
    add_figure(doc, FIGURES / "fig_tuning.png", "图 5-3　Optuna 超参搜索历史（左：LightGBM 40 轮；右：XGBoost 25 轮）", width_cm=15.2)
    tl, tx = c.tuned.loc["tuned_lgbm"], c.tuned.loc["tuned_xgb"]
    toof = rc("tuned_model_oof_summary.csv").set_index("model") if hasattr(c, "tuned") and len(c.tuned) else None
    rows = [("模型", "CV PR-AUC\n（4 折均值）", "OOF\nROC-AUC", "OOF\nPR-AUC", "测试\nROC-AUC", "测试\nPR-AUC", "测试\nBrier", "测试\nECE",
             "Recall@\nFPR≤10%", "F1@thr\n（thr）")]
    rows.append(("LightGBM 默认", c.f(b.loc["lgbm", "cv_pr_mean"]), c.f(c.imbalance.loc["none", "oof_roc_auc"]),
                 c.f(c.imbalance.loc["none", "oof_pr_auc"]),
                 c.f(b.loc["lgbm", "test_roc_auc"]), c.f(b.loc["lgbm", "test_pr_auc"]), c.f(b.loc["lgbm", "test_brier"]),
                 c.f(b.loc["lgbm", "test_ece"]), c.f(b.loc["lgbm", "recall_at_fpr10"]),
                 f"{c.f(b.loc['lgbm','f1_at_thr'],3)}（{c.f(b.loc['lgbm','thr_f1_dev'],3)}）"))
    rows.append(("LightGBM 调参（40 轮）", c.f(c.tuning_lgbm["best_cv_pr_auc"]), c.f(toof.loc["tuned_lgbm", "oof_roc_auc"]),
                 c.f(toof.loc["tuned_lgbm", "oof_pr_auc"]),
                 c.f(tl["test_roc_auc"]), c.f(tl["test_pr_auc"]), c.f(tl["test_brier"]), c.f(tl["test_ece"]),
                 c.f(tl["recall_at_fpr10"]), f"{c.f(tl['f1_at_thr'],3)}（{c.f(tl['thr_f1_dev'],3)}）"))
    rows.append(("XGBoost 默认", c.f(b.loc["xgb", "cv_pr_mean"]), c.f(b.loc["xgb", "cv_roc_mean"]), "—",
                 c.f(b.loc["xgb", "test_roc_auc"]), c.f(b.loc["xgb", "test_pr_auc"]), c.f(b.loc["xgb", "test_brier"]),
                 c.f(b.loc["xgb", "test_ece"]), c.f(b.loc["xgb", "recall_at_fpr10"]),
                 f"{c.f(b.loc['xgb','f1_at_thr'],3)}（{c.f(b.loc['xgb','thr_f1_dev'],3)}）"))
    rows.append(("XGBoost 调参（25 轮）", c.f(c.tuning_xgb["best_cv_pr_auc"]), c.f(toof.loc["tuned_xgb", "oof_roc_auc"]),
                 c.f(toof.loc["tuned_xgb", "oof_pr_auc"]),
                 c.f(tx["test_roc_auc"]), c.f(tx["test_pr_auc"]), c.f(tx["test_brier"]), c.f(tx["test_ece"]),
                 c.f(tx["recall_at_fpr10"]), f"{c.f(tx['f1_at_thr'],3)}（{c.f(tx['thr_f1_dev'],3)}）"))
    rows.append(("CatBoost 默认（最终模型）", c.f(b.loc["catboost", "cv_pr_mean"]), c.f(b.loc["catboost", "cv_roc_mean"]), "—",
                 c.f(b.loc["catboost", "test_roc_auc"]), c.f(b.loc["catboost", "test_pr_auc"]), c.f(b.loc["catboost", "test_brier"]),
                 c.f(b.loc["catboost", "test_ece"]), c.f(b.loc["catboost", "recall_at_fpr10"]),
                 f"{c.f(b.loc['catboost','f1_at_thr'],3)}（{c.f(b.loc['catboost','thr_f1_dev'],3)}）"))
    add_table(doc, rows, "表 5-5　Optuna 调参结果与默认配置的对比（S4_full，协议 A）",
              col_widths=[2.1, 1.3, 0.95, 0.95, 0.95, 0.95, 0.95, 0.85, 1.05, 1.5], font_size=7.8, first_col_left=True,
              note="注：OOF 列为开发集 4 折外推预测合并后计算的指标（调参模型来自 tuned_model_oof_summary.csv；LightGBM 默认来自"
                   "表 5-4 的 none OOF）。XGBoost 默认与 CatBoost 的 OOF 指标未单独重算，故记“—”（其 CV 均值已在第 2 列给出）。"
                   "“CV PR-AUC”为最优试验的 4 折平均（LightGBM 0.2375、XGBoost 0.2400），因是 40/25 次试验的最大值，"
                   "带选择偏差，应视为偏乐观。")
    add_para(doc,
             f"**调参带来了什么。**LightGBM 的 CV PR-AUC 从 {c.f(b.loc['lgbm','cv_pr_mean'])} 升至 {c.f(c.tuning_lgbm['best_cv_pr_auc'])}"
             f"（+{c.f(c.tuning_lgbm['best_cv_pr_auc']-b.loc['lgbm','cv_pr_mean'])}），测试 ROC-AUC 从 {c.f(b.loc['lgbm','test_roc_auc'])} "
             f"升至 {c.f(tl['test_roc_auc'])}（+{c.f(tl['test_roc_auc']-b.loc['lgbm','test_roc_auc'])}），测试 PR-AUC 从 "
             f"{c.f(b.loc['lgbm','test_pr_auc'])} 升至 {c.f(tl['test_pr_auc'])}（+{c.f(tl['test_pr_auc']-b.loc['lgbm','test_pr_auc'])}）。"
             f"XGBoost 的改善更大：测试 ROC-AUC 从 {c.f(b.loc['xgb','test_roc_auc'])} 升至 {c.f(tx['test_roc_auc'])}"
             f"（+{c.f(tx['test_roc_auc']-b.loc['xgb','test_roc_auc'])}），PR-AUC 从 {c.f(b.loc['xgb','test_pr_auc'])} 升至 "
             f"{c.f(tx['test_pr_auc'])}（+{c.f(tx['test_pr_auc']-b.loc['xgb','test_pr_auc'])}），补上了默认配置“欠佳”的短板。"
             "两个模型的最优参数呈现同一种模式：**低学习率（0.0109/0.0103）+ 多轮（1200/600）+ 强列采样（0.51/0.61）**，"
             "即用“慢而多”的强正则化逼近弱信号——在噪声大、有效信号稀疏的表格数据上，复杂模型靠“降方差”而非“提拟合”获益。")
    add_para(doc,
             "**为什么最终模型仍是 CatBoost。**在测试折上，调参后的两个模型 ROC-AUC（0.6840、0.6836）略高于 CatBoost 默认"
             "（0.6799），但 PR-AUC（0.2405、0.2385）略低于 CatBoost（0.2416）。三者的差距是否显著？第 5.12 节的配对 bootstrap 给出："
             "CatBoost 与 tuned_lgbm 的 ΔROC-AUC = −0.0040，95% CI [−0.0084, 0.0000]；与 tuned_xgb 的 ΔROC-AUC = −0.0037，"
             "95% CI [−0.0085, 0.0005]；ΔPR-AUC 分别为 +0.0011 [−0.0053, 0.0075] 与 +0.0031 [−0.0041, 0.0104]——**四个区间全部包含 0**，"
             "不能认为调参模型与 CatBoost 存在显著差异。按预先写定在 src/config.py 的规则（仅凭开发集 CV PR-AUC 选最终模型，"
             "不看测试折），CatBoost 的 0.2435 高于 tuned_lgbm 的 0.2375 与 tuned_xgb 的 0.2400，因此最终模型仍为 CatBoost。"
             "这里必须诚实指出该规则的不对称之处：CatBoost 用的是单次默认配置的 CV 分数，而调参模型用的是 40/25 次搜索的最优 CV 分数，"
             "后者因选择偏差而偏乐观，**扣除偏差后的真实实力更可能对调参模型有利**；也就是说，“CatBoost 胜出”只在“事先写定的选择规则”"
             "意义下成立，若以测试折 ROC-AUC 为准，调参 LightGBM 略占上风。这一细微差别不影响后续结论的方向，但应被明确记录。")

    # ------------------------------------------------------------------ 5.6
    add_heading(doc, "5.6　概率校准：原始概率已接近完美", 2)
    add_para(doc,
             "在协议 B（训练折 2–4 = 59,504 条；校准折 1 = 19,917 条；测试折 0 = 19,919 条）下，用 CatBoost 训练后的原始概率、"
             "校准折上拟合的 Platt 缩放与等渗回归，在测试折上评估校准（表 5-6、表 5-7、图 5-4）。")
    cm = c.cal
    rows = [("方法", "Brier", "ECE", "AECE", "log-loss", "校准斜率", "校准截距", "平均预测", "观测患病率")]
    for name, lab in [("raw", "原始输出（raw）"), ("platt", "Platt 缩放"), ("isotonic", "等渗回归")]:
        m = cm.loc[name]
        rows.append((lab, c.f(m["brier"]), c.f(m["ece"]), c.f(m["aece"]), c.f(m["log_loss"]), c.f(m["calibration_slope"], 3),
                     c.f(m["calibration_intercept"], 3), c.f(m["mean_pred"]), c.f(m["observed"])))
    add_table(doc, rows, "表 5-6　测试折上的概率校准指标（协议 B，CatBoost，S4_full）",
              col_widths=[1.85, 1.15, 1.1, 1.1, 1.2, 1.25, 1.3, 1.2, 1.3], font_size=8.0, first_col_left=True,
              note="注：校准斜率/截距由 logit P(y=1|p) = a + b·logit(p) 的逻辑回归估计（对每个方法分别拟合），完美校准为 a=0、b=1；"
                   "ECE 为等宽 10 箱，AECE 为等频 10 箱。")
    mm = c.murphy
    rows = [("方法", "Reliability（可靠性，越低越好）", "Resolution（分辨力，越高越好）", "Uncertainty（不确定性，固定）", "Brier = Rel − Res + Unc")]
    for name, lab in [("raw", "原始输出"), ("platt", "Platt 缩放"), ("isotonic", "等渗回归")]:
        m = mm.loc[name]
        rows.append((lab, f"{m['reliability']:.6f}", f"{m['resolution']:.5f}", f"{m['uncertainty']:.5f}",
                     f"{m['reliability'] - m['resolution'] + m['uncertainty']:.5f}"))
    add_table(doc, rows, "表 5-7　Brier 分数的 Murphy 分解（测试折）", col_widths=[1.3, 2.9, 2.9, 3.0, 2.6],
              font_size=8.0, first_col_left=True,
              note="注：Uncertainty = π(1−π) = 0.1009 与预测无关；Brier 计算值与表 5-6 的微小差异来自分箱近似（表 5-6 为精确值）。")
    add_figure(doc, FIGURES / "fig_calibration.png", "图 5-4　校准曲线（可靠性图）与预测概率分布（协议 B 测试折，CatBoost）", width_cm=15.2)
    add_para(doc,
             f"**原始输出已经校准得近乎完美。**测试折观测患病率 {c.f(cm.loc['raw','observed'])}，模型平均预测 {c.f(cm.loc['raw','mean_pred'])}；"
             f"ECE 仅 {c.f(cm.loc['raw','ece'])}（0.40 个百分点），AECE {c.f(cm.loc['raw','aece'])}，校准斜率 {c.f(cm.loc['raw','calibration_slope'],3)}"
             f"（理想 1），截距 {c.f(cm.loc['raw','calibration_intercept'],3)}（理想 0），log-loss {c.f(cm.loc['raw','log_loss'])}。"
             f"Murphy 分解中可靠性项仅 {mm.loc['raw','reliability']:.5f}，占 Brier（0.0952）的约 0.1%；分辨力项 {mm.loc['raw','resolution']:.4f} "
             "虽然也不大，但相对于可靠性项高出近 44 倍——**模型的 Brier 误差几乎全部来自“数据本身的可预测性有限（resolution 小）”，"
             "而不是“概率没校准（reliability 大）”**。这解释了为什么下一段的两种事后校准都几乎无效。")
    add_para(doc,
             f"**事后校准无实质收益，甚至略有代价。**Platt 缩放把斜率从 {c.f(cm.loc['raw','calibration_slope'],3)} 调至 "
             f"{c.f(cm.loc['platt','calibration_slope'],3)}、截距从 {c.f(cm.loc['raw','calibration_intercept'],3)} 调至 "
             f"{c.f(cm.loc['platt','calibration_intercept'],3)}，但 ECE 反而从 {c.f(cm.loc['raw','ece'])} 升至 {c.f(cm.loc['platt','ece'])}，"
             f"log-loss 几乎不变（{c.f(cm.loc['raw','log_loss'])} vs {c.f(cm.loc['platt','log_loss'])}）；等渗回归把等宽 ECE 压到最低"
             f"（{c.f(cm.loc['isotonic','ece'])}），但这是以“等频 AECE 变差”（{c.f(cm.loc['raw','aece'])}→{c.f(cm.loc['isotonic','aece'])}）、"
             f"log-loss 变差（→{c.f(cm.loc['isotonic','log_loss'])}）和校准斜率变差（→{c.f(cm.loc['isotonic','calibration_slope'],3)}）"
             "为代价换来的：等渗回归产生阶梯状常数段，在低概率区把一系列不同预测压缩成同一个值，等宽分箱的 ECE 因此在某些箱内显得"
             "“恰好平均”，但整体的概率精细度下降。**结论：对已经原生校准良好的 CatBoost，事后校准（无论 Platt 还是等渗）都不必要；"
             "把校准集换成“可选步骤”而非默认流程，是本文对实践的一个具体建议。**")

    # ------------------------------------------------------------------ 5.7
    add_heading(doc, "5.7　代价敏感阈值与决策曲线", 2)
    add_para(doc,
             "按式（3-10）—（3-12），在协议 A 下的最终模型（CatBoost）测试预测上计算 5 种代价比 r = C_FN : C_FP 的人均期望代价、"
             "开发集经验最优阈值与各类策略的节省比例（表 5-8），并绘制决策曲线与代价-阈值曲线（图 5-5、图 5-6）。")
    cs = c.cost
    rows = [("代价比 r", "贝叶斯阈值\n1/(1+r)", "经验最优\n阈值(dev)", "全部不干预\n(全判负)", "全部干预\n(全判正)",
             "规则\nprior≥1", "模型@0.5", "模型@贝叶斯\n阈值", "模型@经验\n最优阈值", "较最优常数\n策略节省", "较默认\n0.5 节省", "较规则\n节省")]
    for rr in [1, 2, 5, 10, 20]:
        m = cs.loc[rr]
        rows.append((str(rr), c.f(m["thr_bayes"], 3), c.f(m["thr_cost_opt_dev"], 4), c.f(m["cost_treat_none"], 4),
                     c.f(m["cost_treat_all"], 4), c.f(m["cost_rule_prior_inpatient"], 4), c.f(m["cost_final_at_0.5"], 4),
                     c.f(m["cost_final_at_bayes_thr"], 4), c.f(m["cost_final_at_dev_opt_thr"], 4),
                     f"{m['saving_vs_best_constant_pct']:+.2f}%", f"{m['saving_vs_default_05_pct']:+.2f}%",
                     f"{m['saving_vs_rule_pct']:+.2f}%"))
    add_table(doc, rows, "表 5-8　不同代价比下的人均期望代价（归一化 C_FP=1，C_FN=r）与阈值节省",
              col_widths=[0.55, 1.0, 1.0, 1.05, 1.05, 0.95, 0.85, 1.0, 1.0, 1.15, 0.95, 0.9], font_size=7.3,
              first_col_left=False,
              note="注：期望代价 = [r·FN + FP] / N（式 3-10），在测试折（π=0.1138）上计算；“全部不干预”= r·π（所有阳性均漏诊），"
                   "“全部干预”= 1−π（所有阴性均误报）；“最优常数策略”取两者中较小者（r≤2 时为全部不干预，r≥5 时为全部干预），"
                   "“较最优常数策略节省”由开发集经验最优阈值对应的代价计算。经验最优阈值由开发集 OOF 预测在 200 个分位阈值上"
                   "扫描得到，测试折只用于评估；负值表示比参照更差。")
    add_figure(doc, FIGURES / "fig_decision_curve.png", "图 5-5　决策曲线分析（DCA）：模型、全部干预、全部不干预与 prior_inpatient 规则的净获益", width_cm=13.6)
    add_figure(doc, FIGURES / "fig_cost_sensitive.png", "图 5-6　不同代价比下的期望代价与节省：(a) 各策略的期望代价随代价比变化；(b) 开发集代价最优阈值相对最优常数策略与默认阈值 0.5 的节省", width_cm=15.4)
    add_para(doc,
             "**两个平凡策略的代价。**在 [r·FN + FP]/N 的代价口径下，“全部不干预”的代价为 r·π（r=1/2/5/10/20 时分别为 0.1138/0.2276/"
             "0.5691/1.1381/2.2762），随 r 线性增长；“全部干预”的代价恒为 1−π=0.8862，与 r 无关。因此当 r≤2 时最优的“不模型”策略是"
             "全部不干预，当 r≥5 时最优常数策略变成全部干预——**随着漏诊代价变大，连“所有患者都干预”都比“谁都不干预”更合理，"
             "模型的对手也随之改变**。下文所有节省率都以二者中的较优者为参照（“最优常数策略”），这是比只与“全部干预”比较更严格的基准。")
    add_para(doc,
             f"**r≥5 时，模型阈值相对最优常数策略节省 1.4%–16.4%，节省幅度在 r=10 附近达到峰值。**r=5 时开发集经验最优阈值 0.1730"
             f"（贝叶斯阈值 1/6=0.1667）把人均代价降到 {c.f(cs.loc[5,'cost_final_at_dev_opt_thr'],4)}，较最优常数策略（全部不干预 "
             f"{c.f(cs.loc[5,'cost_treat_none'],4)}）节省 {c.f(cs.loc[5,'saving_vs_best_constant_pct'],1)}%、较默认 0.5（{c.f(cs.loc[5,'cost_final_at_0.5'],4)}）"
             f"节省 {c.f(cs.loc[5,'saving_vs_default_05_pct'],1)}%、较规则节省 {c.f(cs.loc[5,'saving_vs_rule_pct'],1)}%；r=10 时经验阈值 0.0910 与"
             f"贝叶斯阈值 0.0909 几乎重合，代价降到 {c.f(cs.loc[10,'cost_final_at_dev_opt_thr'],4)}，较“全部干预”（0.8862）节省 "
             f"{c.f(cs.loc[10,'saving_vs_treat_all_pct'],1)}%、较“全部不干预”（1.1381）节省 {c.f(cs.loc[10,'saving_vs_treat_none_pct'],1)}%、"
             f"较默认 0.5 节省 {c.f(cs.loc[10,'saving_vs_default_05_pct'],1)}%、较规则（0.8452）节省 {c.f(cs.loc[10,'saving_vs_rule_pct'],1)}%；"
             f"r=20 时经验阈值 0.0432（贝叶斯 0.0476）把代价降到 {c.f(cs.loc[20,'cost_final_at_dev_opt_thr'],4)}，相对最优常数策略"
             f"（全部干预 0.8862）只节省 {c.f(cs.loc[20,'saving_vs_best_constant_pct'],1)}%——虽然相对“全部不干预”的节省高达 "
             f"{c.f(cs.loc[20,'saving_vs_treat_none_pct'],1)}%，但那已不是公平的比较对象。**r 越大，“全部干预”这个无脑策略越强，"
             "模型能改进的空间反而越小（从 r=10 的 16.4% 缩到 r=20 的 1.4%）**，这是一个容易被“较全不干预节省 61.6%”这类数字掩盖的事实。")
    add_para(doc,
             f"**r≤2 时经验阈值过拟合，理论贝叶斯阈值反而更好。**r=1 时开发集经验最优阈值为 0.2476，测试代价 {c.f(cs.loc[1,'cost_final_at_dev_opt_thr'],4)}，"
             f"比最优常数策略（全部不干预 0.1138）还差 {abs(cs.loc[1,'saving_vs_best_constant_pct']):.1f}%，也比默认阈值 0.5（0.1125）差 14.1%；"
             f"r=2 时经验阈值同为 0.2476，代价 {c.f(cs.loc[2,'cost_final_at_dev_opt_thr'],4)}，仅比全部不干预好 {c.f(cs.loc[2,'saving_vs_best_constant_pct'],1)}%，"
             f"却比默认 0.5（{c.f(cs.loc[2,'cost_final_at_0.5'],4)}）与贝叶斯阈值 0.3333（{c.f(cs.loc[2,'cost_final_at_bayes_thr'],4)}）都差。"
             "原因在于：当 r 接近 1–2 时最优阈值落在 0.5 附近，代价曲线在最优阈值两侧非常平坦，在开发集 OOF 的 200 个候选阈值上取最小值"
             "等于在平坦的噪声底里挑了一个开发集特有的“低点”，换到测试折就暴露为过拟合。反观**贝叶斯阈值 τ*=1/(1+r)**：r=1/2/5/10/20 时"
             f"对应测试代价 {c.f(cs.loc[1,'cost_final_at_bayes_thr'],4)}/{c.f(cs.loc[2,'cost_final_at_bayes_thr'],4)}/{c.f(cs.loc[5,'cost_final_at_bayes_thr'],4)}/"
             f"{c.f(cs.loc[10,'cost_final_at_bayes_thr'],4)}/{c.f(cs.loc[20,'cost_final_at_bayes_thr'],4)}，除 r=5 时比经验阈值高 0.0004 外，"
             "其余四档均不劣于甚至优于经验阈值（r=1 时 0.1125 对 0.1284，r=2 时 0.2214 对 0.2252）。**实践建议：代价比明确时直接使用"
             "理论阈值 1/(1+r)（或在开发集上验证其与经验最优接近），不要迷信在验证集上搜出来的经验最优阈值——它只在大 r 的陡峭区才稳定。**")
    add_para(doc,
             "**决策曲线（图 5-5）。**在阈概率 p_t∈[0.01, 0.60] 的 60 个点上，模型净获益全部不低于“全部干预”，在 p_t≥0.10 之后高于"
             "“全部不干预”与 prior_inpatient 规则：例如 p_t=0.10 时模型净获益 0.0355、全部干预 0.0153、规则 0.0262；p_t=0.15 时 "
             "0.0181、−0.0426、0.0083；p_t=0.20 时 0.0101、−0.1077、−0.0119；p_t=0.30 时 0.0043、−0.2660、−0.0609。也就是说，"
             "只要临床上愿意接受的阈概率高于约 10%（对应 C_FN:C_FP ≥ 9:1），使用模型进行分层干预比“全部干预”“全不干预”或“只按"
             "既往住院史规则”都更划算；而阈概率偏低（≤5%）时模型与全部干预几乎无差别——此时所有人都有超过阈值的风险，模型无法再筛选。")

    # ------------------------------------------------------------------ 5.8
    add_heading(doc, "5.8　共形预测：边际覆盖的陷阱与类条件修正", 2)
    add_para(doc,
             "在协议 B 下，用折 2–4 训练、折 1 校准分位数、折 0 测试，比较 Split 边际共形与 Mondrian 类条件共形（式 3-13—3-16）"
             "在 α∈{0.05, 0.10, 0.20} 下的覆盖率与集合大小（表 5-9），并在 α∈[0.01, 0.30] 的网格上给出覆盖-α 曲线（图 5-7）。")
    cf = c.conf
    rows = [("α", "名义覆盖", "方法", "经验\n边际覆盖", "正类条件\n覆盖 cov_pos", "负类条件\n覆盖 cov_neg", "平均\n集合大小",
             "单元素\n比例", "双元素\n(模糊)比例", "空集\n比例")]
    for a in [0.05, 0.10, 0.20]:
        for meth in ["split_marginal", "mondrian_class_conditional"]:
            m = cf[(cf["alpha"].round(2) == a) & (cf["method"] == meth)].iloc[0]
            rows.append((f"{a:.2f}", f"{1-a:.2f}", CONF_CN[meth], c.f(m["coverage"]), c.f(m["cov_pos"]), c.f(m["cov_neg"]),
                         c.f(m["avg_size"], 3), c.f(m["pct_singleton"], 3), c.f(m["pct_ambiguous"], 3), c.f(m["pct_empty"], 3)))
    add_table(doc, rows, "表 5-9　Split 边际共形与 Mondrian 类条件共形的覆盖率与集合大小（测试折 19,919 条）",
              col_widths=[0.55, 0.9, 1.75, 0.95, 0.95, 0.95, 0.85, 0.8, 0.9, 0.75], font_size=7.8, first_col_left=False,
              note="注：Split 共形的校准分位数 q 与 Mondrian 的 q_pos、q_neg 存于 conformal_coverage_curve.csv；"
                   "单元素集合（只含一个类）意味着模型可以“拍板”，双元素集合 {0,1} 意味着该样本无法排除任何一类。")
    add_figure(doc, FIGURES / "fig_conformal.png", "图 5-7　共形预测的覆盖率-α 曲线与集合大小（左：边际覆盖与正类覆盖；右：平均集合大小与模糊比例）", width_cm=15.0)
    add_para(doc,
             f"**边际共形在不平衡数据上会“表面达标、实质失效”。**α=0.10 时，Split 边际共形的校准分位数 q=0.7245，经验边际覆盖为 "
             f"{c.f(cf[(cf.alpha.round(2)==0.10)&(cf.method=='split_marginal')].iloc[0]['coverage'])}，略高于名义值 0.90，看似完美；"
             "但按式（3-14）它只对 p≥1−q=0.2755 的少数高概率样本把类 1 放入集合，而对几乎所有样本（p≤0.7245）都包含类 0。"
             "拆开来看，**负类条件覆盖约为 1.00，正类条件覆盖却只有 0.127**——真实再入院患者十次里有近九次被排除在预测集合之外"
             "（即预测集合等同于断言“不会在 30 天内再入院”）。当正类只占 11% 时，“永远包含负类、只给概率最高的少数人加一个正类标签”"
             "的策略就能把边际覆盖率顶到 90%。α=0.05 时 q=0.8825，边际覆盖 94.9% 而 cov_pos 仅 55.3%；α=0.20 时 q=0.1840，"
             "边际覆盖 80.2% 而 cov_pos 只有 0.18%，并且因为 0.184<p<0.816 的样本两类都被排除而出现了 11.6% 的空集——"
             "**边际共形在 α 偏小（正类被牺牲）和偏大（空集出现）两端都退化。**")
    add_para(doc,
             "**Mondrian 类条件共形修复了这一点。**分别对正、负类校准分位数后（α=0.10 时 q_pos=0.9375、q_neg=0.1833），"
             "α=0.05/0.10/0.20 下正类条件覆盖分别为 0.9493/0.9109/0.7944、负类 0.9506/0.9036/0.8038，都达到或略高于名义值 1−α"
             "（有限样本分位数的保守性），且**任何 α 下空集比例均为 0**。代价是集合变大：α=0.10 时平均集合大小从边际共形的 1.037 "
             "增至 1.664，单元素（可拍板）比例从 96.3% 降至 33.6%，模糊比例从 3.7% 升至 66.4%——**要让模型对正类也给出有效保证，"
             "必须接受约三分之二的样本需要人工复核**。这不是方法缺陷，而是诚实的不确定性度量：在弱信号数据上，模型对多数病例确实"
             "无法以 90% 的置信度排除任一类。α=0.05 时 Mondrian 的平均集合 1.807、模糊 80.7%；α=0.20 时平均集合 1.380、模糊 38.0%。")

    # ------------------------------------------------------------------ 5.9
    add_heading(doc, "5.9　选择性转介：有限资源下的容量曲线与三区制分诊", 2)
    add_para(doc,
             "共形集合的大小天然给出“该不该把病例交给人工”的准则。表 5-10 先回答容量问题：若医护团队每天只能复核风险最高的前 q%"
             "患者，能覆盖多少真实再入院？表 5-11 给出 Mondrian 共形（α=0.10，自动阳性阈值 p>0.0625、自动阴性阈值 p<0.1833）导出的"
             "三区制分诊在测试折上的实际表现，图 5-8 为容量曲线。")
    cap = c.capacity
    rows = [("复核容量\n(前 q%)", "转介人数", "其中真阳性", "捕获率\n(TP/全部阳性)", "被转介者阳性率\n(PPV)", "未转介的\n漏诊数")]
    for q in [0.01, 0.05, 0.10, 0.20, 0.30, 0.50]:
        m = cap[np_isclose(cap["coverage"], q)].iloc[0]
        rows.append((f"{q*100:.0f}%", str(int(m["n_reviewed"])), str(int(m["n_true_positive"])),
                     c.pct(m["capture_rate"], 2), c.pct(m["precision_ppv"], 2), str(int(m["missed_positives_outside"]))))
    add_table(doc, rows, "表 5-10　选择性转介容量曲线（测试折预测概率降序取前 q%）",
              col_widths=[1.3, 1.2, 1.25, 1.5, 1.75, 1.35], font_size=8.2,
              note="注：测试折阳性总数 2,267、患病率 11.38%；全部转介的 PPV 为 11.38%。完整 1%–100% 曲线见 selective_referral_capacity.csv。")
    tri = c.triage
    rows = [("决策区", "规则（α=0.10）", "人数", "占测试集", "占全部\n阳性", "区内实测\n再入院率", "区内漏诊率\n(1−召回)")]
    for d in ["auto_negative", "human_review", "auto_positive"]:
        m = tri.loc[d]
        rows.append((DEC_CN[d], f"p > 0.0625 / 中间 / p < 0.1833", str(int(m["n"])), c.pct(m["share"]),
                     c.pct(m["share_of_all_positives"]), c.pct(m["observed_readmit_rate"]), c.pct(m["fn_rate_inside_group"])))
    add_table(doc, rows, "表 5-11　Mondrian 共形（α=0.10）导出的三区制分诊在测试折上的表现",
              col_widths=[1.65, 2.1, 0.75, 0.95, 0.9, 1.15, 1.25], font_size=8.0, first_col_left=True,
              note="注：自动阳性规则为 p ≥ 1−q_pos = 0.0625，自动阴性规则为 p ≤ q_neg = 0.1833（q_pos、q_neg 来自 conformal_coverage_curve.csv）；"
                   "人的复核区占 66.4% 的病例，与表 5-9 的“双元素集合比例”一致。作为对照，默认阈值 0.5 的整体误分类率为 11.29%。")
    add_figure(doc, FIGURES / "fig_selective_prediction.png", "图 5-8　选择性转介容量曲线（左：捕获率与 PPV 随复核容量的变化；右：分诊区构成）", width_cm=15.0)
    add_para(doc,
             "**容量曲线的现实含义。**若只复核风险最高的 1% 患者（199 人），其中 103 人真的在 30 天内再入院（PPV "
             f"{c.pct(cap[np_isclose(cap['coverage'],0.01)].iloc[0]['precision_ppv'])}），但仅捕获全部再入院的 "
             f"{c.pct(cap[np_isclose(cap['coverage'],0.01)].iloc[0]['capture_rate'])}；把容量扩大到 5%（996 人）时，捕获率升到 "
             f"{c.pct(cap[np_isclose(cap['coverage'],0.05)].iloc[0]['capture_rate'])}、PPV {c.pct(cap[np_isclose(cap['coverage'],0.05)].iloc[0]['precision_ppv'])}；"
             f"10% 容量（1,992 人）→ 捕获 {c.pct(cap[np_isclose(cap['coverage'],0.10)].iloc[0]['capture_rate'])}、PPV {c.pct(cap[np_isclose(cap['coverage'],0.10)].iloc[0]['precision_ppv'])}；"
             f"20% 容量 → {c.pct(cap[np_isclose(cap['coverage'],0.20)].iloc[0]['capture_rate'])}/{c.pct(cap[np_isclose(cap['coverage'],0.20)].iloc[0]['precision_ppv'])}；"
             f"30% → {c.pct(cap[np_isclose(cap['coverage'],0.30)].iloc[0]['capture_rate'])}/{c.pct(cap[np_isclose(cap['coverage'],0.30)].iloc[0]['precision_ppv'])}；"
             f"50% → {c.pct(cap[np_isclose(cap['coverage'],0.50)].iloc[0]['capture_rate'])}/{c.pct(cap[np_isclose(cap['coverage'],0.50)].iloc[0]['precision_ppv'])}。"
             "曲线在前 5%–10% 区间最陡（边际收益高），此后边际捕获率下降而 PPV 持续走低——典型的“先捡最确定的、再逐步赔本”的收益递减。"
             "决策者可以根据人手在曲线上直接读取自己的位置。")
    add_para(doc,
             "**三区制分诊的构成。**在 α=0.10 的 Mondrian 集合下：自动阴性区 4,361 人（占 21.9%），其中真实再入院率仅 4.63%"
             "（模型对这部分人有 90% 把握判为阴性，实测风险约为总体的一半以下），占了全部阳性患者的 8.91%；自动阳性区 2,335 人"
             "（占 11.7%），区内实测再入院率高达 27.11%，却只占全部阳性患者的 27.92%——**自动阳性阈值 0.0625 定得很低，"
             "为什么只捞到 27.9% 的阳性？**原因是自动阳性区定义为“只包含类 1 的单元素集合”，即 p ≥ 1−q_pos = 0.0625；而处于 0.0625–0.1833 之间的"
             " 13,223 人（66.4%）的集合是 {0,1}，被归入人工复核区（区内实测 10.83%，占全部阳性的 63.2%）。这再次表明弱信号数据上"
             "“自动拍板”的比例有限：真正可以自动决策的只有约三分之一病例（21.9% + 11.7%），其余三分之二必须由人介入；"
             "但自动区内的判断是可靠的（自动阴性漏诊率 4.63% 远低于总体的 11.38%，自动阳性命中率 27.11% 高于总体 2.4 倍以上），"
             "可以据此把有限的人力集中到复核区。")
    add_para(doc,
             "**与默认阈值 0.5 对照。**默认阈值 0.5 的总体误分类率 11.29%（误报/漏报合计），而三区制方案把 21.9% 的人“自动化地判为低危”"
             "（其中仍有 4.63% 的漏诊）、11.7% 的人自动转介（命中率 27.1%），其余交给人——它不是更高的“准确率”，而是把不确定性显式化并"
             "分配了处理方式。这正是共形预测相对于单一概率阈值最实际的增量价值。")

    # ------------------------------------------------------------------ 5.10
    add_heading(doc, "5.10　可解释性：SHAP 全局重要性、依赖关系与个案", 2)
    add_para(doc,
             "对最终模型（CatBoost，S4_full）的测试折 3,000 个随机样本计算 TreeSHAP，全局重要性（前 15 位）见表 5-12 与"
             "图 5-9，依赖图（前 6 个特征的 SHAP 值与取值关系）见图 5-10，最高危真阳性个案的瀑布分解见图 5-11；"
             "TreeSHAP 复算的预测与保存的测试预测差值 0.00e+00，确认解释与模型完全对齐。")
    sh = c.shap.head(15)
    tot_shap = float(c.shap["mean_abs_shap"].sum())
    rows = [("排名", "特征（英文）", "含义", "平均 |SHAP|", "占总重要性的比例")]
    for _, m in sh.iterrows():
        rows.append((str(int(m["rank_shap"])), str(m["feature"]), str(m["feature_cn"]), c.f(m["mean_abs_shap"]),
                     f"{100*float(m['mean_abs_shap'])/tot_shap:.1f}%"))
    add_table(doc, rows, "表 5-12　SHAP 全局重要性前 15 位（CatBoost，S4_full，测试折 3,000 样本）",
              col_widths=[0.7, 3.1, 2.3, 1.5, 2.0], font_size=8.2, first_col_left=False,
              note="注：平均 |SHAP| 是对数优势（log-odds）尺度上的平均绝对贡献；占总重要性比例为该特征平均 |SHAP| 除以全部 49 个特征之和。"
                   "完整 49 个特征见附录表 C-1 与 shap_global_importance.csv。")
    add_figure(doc, FIGURES / "fig_shap_global.png", "图 5-9　SHAP 全局重要性（top 15）", width_cm=14.0)
    sh_rank = dict(zip(c.shap["feature"], c.shap["rank_shap"]))
    rows = [("排列重要性\n排名", "特征（排列重要性口径）", "含义", "AP 下降量（均值±标准差）", "该特征的\nSHAP 排名")]
    for _, m in c.perm.head(10).iterrows():
        feat = m["feature"]
        cn = c.shap.loc[c.shap["feature"] == feat, "feature_cn"]
        cn = str(cn.iloc[0]) if len(cn) else feat
        rows.append((str(int(m["rank_perm"])), str(feat), cn, f"{c.f(m['perm_mean'])}±{c.f(m['perm_std'])}", str(int(sh_rank.get(feat, -1)))))
    add_table(doc, rows, "表 5-13　排列重要性前 10 位及与 SHAP 排名的一致性（CatBoost，测试折 3,000 样本）",
              col_widths=[0.95, 2.9, 2.0, 1.9, 1.1], font_size=8.0, first_col_left=False,
              note=f"注：排列重要性为打乱单个特征后平均精度（AP）的下降量；“该特征的 SHAP 排名”取自表 5-12 的完整 49 特征排名。"
                   f"两种解释方法的全局排名 Spearman ρ={c.f(c.agree['spearman_rho'],3)}（p={c.agree['p_value']:.2e}），"
                   f"top-10 重合 {c.agree['top10_overlap']}/10 —— 前 5 位完全一致，差异主要出现在第 6–15 位（如 medical_specialty、"
                   "diag2_chapter 在排列重要性中更靠前），反映两种方法对“高基数类别特征”的敏感度不同。")
    add_figure(doc, FIGURES / "fig_shap_dependence.png", "图 5-10　SHAP 依赖图：top 6 特征的取值与 SHAP 值", width_cm=15.2)
    case = c.shap_case
    top3 = case["top_contributions"][:3]
    top3_txt = "；".join(f"{d['cn']}={d['value']}（SHAP {d['shap']:+.3f}）" for d in top3)
    add_figure(doc, FIGURES / "fig_shap_case.png", "图 5-11　最高危真阳性个案的 SHAP 瀑布分解（base value −2.217 → 预测风险 0.843）", width_cm=14.2)
    add_para(doc,
             f"**谁在推动预测。**排名前三的特征是出院去向 discharge_disposition_id（平均 |SHAP| {c.f(sh.loc[sh.feature=='discharge_disposition_id'].iloc[0]['mean_abs_shap'],3)}）、"
             f"既往住院占比 prior_inpatient_ratio（{c.f(sh.loc[sh.feature=='prior_inpatient_ratio'].iloc[0]['mean_abs_shap'],3)}）与既往住院次数 number_inpatient"
             f"（{c.f(sh.loc[sh.feature=='number_inpatient'].iloc[0]['mean_abs_shap'],3)}），合计约占总重要性的 "
             f"{100*(sh.loc[sh.feature=='discharge_disposition_id'].iloc[0]['mean_abs_shap']+sh.loc[sh.feature=='prior_inpatient_ratio'].iloc[0]['mean_abs_shap']+sh.loc[sh.feature=='number_inpatient'].iloc[0]['mean_abs_shap'])/c.shap['mean_abs_shap'].sum():.0f}%。"
             "紧随其后的是主诊断章节 diag1_chapter（0.0759，第 4 位）与 payer_code（0.0595）——这直接验证了 5.2 节消融的结论："
             "ICD 章节信息是模型真正在使用的特征。值得注意的是，S2 的 prior_inpatient_ratio、had_prior_inpatient、log_total_prior_visits 虽然"
             "在消融中没有提高 CV 指标，却占据了重要性的第 2、6、8 位——它们是原特征的非线性重表达，让模型以更简洁的方式利用同一条信息，"
             "（这与消融的“无增益”不矛盾：树模型本可以从原始计数中学到等价的分裂）。年龄（第 18 位）与性别（第 42 位，0.0055）重要性很低，"
             "与单变量分析一致。作为稳健性检查，表 5-13 给出排列重要性（打乱单特征后 AP 的下降量）：其前 5 位与 SHAP 前 5 位完全一致，"
             f"全局排名 Spearman ρ={c.f(c.agree['spearman_rho'],3)}（p={c.agree['p_value']:.1e}），top-10 重合 {c.agree['top10_overlap']}/10，"
             "说明“出院去向、既往住院占比、既往住院次数、主诊断章节、支付方式”是模型决策的主干，并不依赖某一种解释口径。")
    add_para(doc,
             f"**个案：为什么这位患者被预测为 84.3% 的高危？**测试折中预测风险最高（且真实再入院）的个案是一位 40–50 岁男性，"
             f"其 SHAP 分解的主要驱动因素是：{top3_txt}；其余较小贡献来自入院来源、胰岛素状态、既往住院占比、诊断个数等。"
             "出院去向与支付方式/专科缺失是“结构性”特征（反映出院时去向为需要后续照护的机构、编码缺失本身代表信息不完整），"
             "提示该病例的高危判断既包含临床因素，也包含就医流程因素。SHAP 个案分析的价值在于把这类“结构性风险”显式暴露给临床复核者，"
             "而不是让 0.843 这个数字凭空出现。")

    # ------------------------------------------------------------------ 5.11
    add_heading(doc, "5.11　亚组公平性审计", 2)
    add_para(doc,
             "在测试折（阈值 = 开发集 F1 最优阈值 0.1330）上按种族、性别与年龄组分组的指标见表 5-14，三类差距及其 bootstrap 95% CI 见表 5-15，"
             "图 5-12 与图 5-13 分别为亚组 TPR/FPR/选择率对比与亚组校准图。")
    fr = c.fair
    rows = [("属性", "组别", "n", "患病率", "ROC-AUC", "PR-AUC", "TPR", "FPR", "精确率", "选择率", "ECE", "O/E")]
    for _, m in fr.iterrows():
        rows.append((str(m["attribute"]), str(m["group"]), str(int(m["n"])), c.f(m["prevalence"], 3), c.f(m["roc_auc"], 3),
                     c.f(m["pr_auc"], 3), c.f(m["tpr_recall"], 3), c.f(m["fpr"], 3), c.f(m["precision"], 3),
                     c.f(m["selection_rate"], 3), c.f(m["ece"], 3), c.f(m["oe_ratio"], 2)))
    add_table(doc, rows, "表 5-14　亚组公平性审计（CatBoost，协议 A 测试折，阈值 thr = 0.1330）",
              col_widths=[0.85, 1.45, 0.7, 0.7, 0.85, 0.75, 0.65, 0.65, 0.7, 0.7, 0.65, 0.6], font_size=7.6, first_col_left=False,
              note="注：TPR=recall（灵敏度）、FPR=假阳性率、选择率=预测为高危的比例、O/E=观测患病率/平均预测概率。"
                   "亚组样本量差异大（如 Asian 仅 138 条、7 个事件），小样本组的指标波动大，应结合表 5-15 的置信区间解读。")
    gp = c.gaps
    rows = [("属性", "差距类型", "组对（高 − 低）", "点估计", "95% CI 下限", "95% CI 上限", "CI 是否\n包含 0")]
    for _, m in gp.iterrows():
        inc = "是" if (m["ci_lo"] <= 0 <= m["ci_hi"]) else "否"
        rows.append((str(m["attribute"]), str(m["gap"]), str(m["pair"]), c.f(m["value"], 4), c.f(m["ci_lo"], 4),
                     c.f(m["ci_hi"], 4), inc))
    add_table(doc, rows, "表 5-15　组间差距及 95% bootstrap 置信区间（1,000 次重采样，固定极值组对）",
              col_widths=[0.9, 1.9, 2.1, 1.1, 1.2, 1.2, 0.95], font_size=8.2, first_col_left=False,
              note="注：TPR gap 越小组间“机会均等”越好；FPR gap 越小组间“误报负担”越均衡；选择率差距反映人口学均等。"
                   "bootstrap 固定表 5-14 点估计中差距最大与最小的组对（pair 列），在其上重采样 1,000 次。")
    add_figure(doc, FIGURES / "fig_fairness_subgroups.png", "图 5-12　亚组 TPR、FPR、选择率与患病率对比（左：种族；中：性别；右：年龄）", width_cm=15.2)
    add_figure(doc, FIGURES / "fig_fairness_calibration.png", "图 5-13　亚组校准曲线（每个点为一组，横轴平均预测，纵轴观测患病率，虚线为 y=x）", width_cm=13.0)
    add_para(doc,
             "**总体校准很好，但亚组间并不完全均衡。**从表 5-14 看：大多数组的 ECE 在 0.004–0.010 之间，但亚洲组（ECE 0.037，"
             "患病率仅 5.1%、n=138）与 Other 组（0.025）校准明显偏差，O/E 分别为 0.59 与 0.81——模型**低估**了这两组的风险；"
             "高龄组（80+）的 ECE 0.005 很好。排序能力方面，年龄组 ROC-AUC 从 <50 的 0.727 单调降到 80+ 的 0.628，"
             "高龄组既患病率最高（12.4%）又最难区分（AUC 最低），是最需要审慎使用模型的群体。")
    add_para(doc,
             "**差距的显著性与临床含义。**表 5-15 显示：（1）性别：Female 的 TPR 比 Male 高 7.44 pp（95% CI [3.35, 11.45]）、"
             "FPR 高 3.25 pp、选择率高 3.80 pp，三项 CI 均不含 0——在同一个全局阈值 0.1330 下，女性被更频繁地标记为高危，"
             "灵敏度更高，但也承受更高的误报负担；（2）年龄：<50 组 TPR 比 50–64 组高 9.71 pp（[3.51, 16.01]），80+ 组 FPR 比 <50 组高"
             " 10.20 pp（[8.03, 12.34]）、选择率高 8.99 pp（[7.27, 10.65]）——高龄组被更激进地标记，但由于其 AUC 更低，误报也更多；"
             "（3）种族：FPR 差距 11.78 pp（AfricanAmerican − Asian，[6.07, 17.14]）、选择率差距 12.76 pp（[6.67, 18.39]）均显著，"
             "但 TPR 差距 4.87 pp（Hispanic − Asian）的 CI 宽达 [−39.21, 48.45]，包含 0——这主要因为 Asian 组只有 138 人、7 个阳性，"
             "点估计极不稳定，**不能据此断言种族间存在显著的 TPR 差异**。")
    add_para(doc,
             "**为什么会有这些差距？**一个直觉解释是：单一全局阈值在患病率不同的组上必然产生不同的 TPR/FPR；例如 <50 组患病率 11.2%"
             "但 ROC-AUC 更高（0.727，模型在该组排序更好），因此在同一阈值下容易取得更高 TPR。此外，AUC 的组间差异（0.628–0.794）"
             "提示模型对某些群体（80+、AfricanAmerican）的区分能力本身较弱，这是阈值调整无法弥补的“模型偏差”。本文不做再校准或"
             "阈值分组化处理，而把结果如实呈现为审计信号：**若临床部署，应把“80+ 组 TPR 与 FPR 的独立监测”“Asian/Other 组的校准复核”"
             "写入上线后的监控指标，并谨慎对待小样本组的点估计。**")

    # ------------------------------------------------------------------ 5.12
    add_heading(doc, "5.12　指标的统计不确定性与基线显著性检验", 2)
    add_para(doc,
             "表 5-16 给出最终模型测试指标的 bootstrap 95% 置信区间（1,000 次重采样），表 5-17 给出与各基线的配对差值及 McNemar 检验，"
             "用于回答“0.6799 与 0.6772 的差别是不是噪声”。")
    bs = c.bootstrap
    rows = [("指标", "点估计", "95% CI 下限", "95% CI 上限", "区间宽度")]
    for met, lab in [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("brier", "Brier"), ("f1", "F1@thr")]:
        m = bs.loc[met]
        rows.append((lab, c.f(m["point"]), c.f(m["ci_lo"]), c.f(m["ci_hi"]), c.f(m["ci_hi"] - m["ci_lo"])))
    add_table(doc, rows, "表 5-16　最终模型测试指标的 bootstrap 95% 置信区间（B=1,000）",
              col_widths=[1.4, 1.3, 1.4, 1.4, 1.4], font_size=8.5, first_col_left=False,
              note="注：在 19,919 条测试记录上有放回重采样 1,000 次（种子 42），取 2.5%/97.5% 分位数。Brier 的 CI 很窄（±0.003），"
                   "而 ROC-AUC 的 CI 约 ±0.012——比较模型时应以区间宽度为尺度，而非小数第四位。")
    dd = c.bootstrap_delta
    mc = c.mcnemar
    rows = [("基线", "ΔROC-AUC\n(最终−基线)", "ΔROC 95% CI", "显著?", "ΔPR-AUC\n(最终−基线)", "ΔPR 95% CI", "显著?", "McNemar χ²", "p 值")]
    for base in ["lgbm", "xgb", "lr", "rf", "mlp", "tuned_lgbm", "tuned_xgb"]:
        r_roc = dd[(dd["baseline"] == base) & (dd["metric"] == "roc_auc")].iloc[0]
        r_pr = dd[(dd["baseline"] == base) & (dd["metric"] == "pr_auc")].iloc[0]
        row_mc = mc[mc["comparison"] == f"catboost vs {base}"].iloc[0]
        p = row_mc["p_value"]
        ptxt = "<0.001" if p < 0.001 else f"{p:.4f}"
        rows.append((base, f"{r_roc['delta_point']:+.4f}", f"[{r_roc['ci_lo']:+.4f}, {r_roc['ci_hi']:+.4f}]",
                     "是" if r_roc["significant"] else "否", f"{r_pr['delta_point']:+.4f}",
                     f"[{r_pr['ci_lo']:+.4f}, {r_pr['ci_hi']:+.4f}]", "是" if r_pr["significant"] else "否",
                     c.f(row_mc["mcnemar_stat"], 2), ptxt))
    add_table(doc, rows, "表 5-17　最终模型与各基线的配对 bootstrap 差值与 McNemar 检验（测试折）",
              col_widths=[1.05, 0.95, 1.65, 0.5, 0.95, 1.65, 0.5, 0.95, 0.75], font_size=7.8, first_col_left=False,
              note="注：差值为正表示 CatBoost 更好；配对 bootstrap 以同一下标同时重采样两模型预测（B=1,000）；"
                   "McNemar 在各自开发集 F1 最优阈值下（CatBoost thr=0.1330，基线阈值见表 5-2 与表 5-5）带连续性校正计算。"
                   "ΔROC 对 tuned_lgbm 的 CI 上界恰为 −0.0000（四舍五入），记为不显著（区间含 0 边界）。")
    add_para(doc,
             "**如何读这两张表。**（1）最终模型的 95% CI 宽度：ROC-AUC ±0.012、PR-AUC ±0.017、Brier ±0.003——**任何小于约 0.01 的"
             "ROC-AUC 差异在 19,919 条测试记录上都不具备统计分辨力**，因此表 5-1 中 CatBoost（0.6799）与 LightGBM（0.6772）的"
             f"差距并不显著：配对 ΔROC = {dd[(dd.baseline=='lgbm')&(dd.metric=='roc_auc')].iloc[0]['delta_point']:+.4f}，"
             f"95% CI [{dd[(dd.baseline=='lgbm')&(dd.metric=='roc_auc')].iloc[0]['ci_lo']:+.4f}, {dd[(dd.baseline=='lgbm')&(dd.metric=='roc_auc')].iloc[0]['ci_hi']:+.4f}]；"
             f"但 PR-AUC 的差值 {dd[(dd.baseline=='lgbm')&(dd.metric=='pr_auc')].iloc[0]['delta_point']:+.4f} "
             f"[{dd[(dd.baseline=='lgbm')&(dd.metric=='pr_auc')].iloc[0]['ci_lo']:+.4f}, {dd[(dd.baseline=='lgbm')&(dd.metric=='pr_auc')].iloc[0]['ci_hi']:+.4f}] "
             "不含 0，差异显著。也就是说，**CatBoost 相对 LightGBM 的优势在 ROC-AUC 上不可分辨、在 PR-AUC 上可分辨**。"
             "（2）相对 lr、rf、xgb、mlp 四个默认模型的 ROC-AUC 与 PR-AUC 差值全部显著为正（CI 均不含 0）。"
             "（3）相对 tuned_lgbm 与 tuned_xgb，ΔROC 的点估计为负（CatBoost 略低）但 CI 含 0，ΔPR 为正且 CI 含 0，均不显著。"
             "（4）McNemar 检验在所有 7 个对比中均 p<0.05（包括 vs rf 的 χ²=4.08，p=0.0435），但要注意其样本量极大（n=19,919），"
             "微小差异也会显著，且基线阈值的选择会影响结论——McNemar 更适合回答“错误模式是否不同”，而不是“谁更好”；"
             "配对 bootstrap 的差值区间更直接。")

    # ------------------------------------------------------------------ 5.13
    add_heading(doc, "5.13　稳健性：缺失注入、年龄域迁移与单次住院子集", 2)
    add_para(doc,
             "最后检验模型在三种“现实扰动”下的表现：测试时随机缺失特征（MCARD 注入）、按年龄域迁移、以及只保留住院经历简单的"
             "单次住院患者子集。表 5-18—表 5-20 与图 5-14 给出结果。")
    inj = c.inj
    rows = [("缺失比例", "模型", "ROC-AUC（均值±标准差）", "ΔROC（相对 0%）", "PR-AUC（均值±标准差）", "ΔPR（相对 0%）")]
    base_f = inj[(inj["model"] == "final") & (inj["mask_rate"] == 0)].iloc[0]
    base_l = inj[(inj["model"] == "lr") & (inj["mask_rate"] == 0)].iloc[0]
    for rate in [0.0, 0.1, 0.3, 0.5]:
        for mdl, lab, base in [("final", "CatBoost（最终）", base_f), ("lr", "LR（中位数插补）", base_l)]:
            m = inj[(inj["model"] == mdl) & (inj["mask_rate"] == rate)].iloc[0]
            std = "—" if rate == 0 else f"±{c.f(m['roc_std'])}"
            stdp = "—" if rate == 0 else f"±{c.f(m['pr_std'])}"
            rows.append((f"{int(rate*100)}%", lab, f"{c.f(m['roc_mean'])}{std}", f"{m['roc_mean']-base['roc_mean']:+.4f}",
                         f"{c.f(m['pr_mean'])}{stdp}", f"{m['pr_mean']-base['pr_mean']:+.4f}"))
    add_table(doc, rows, "表 5-18　缺失注入实验：测试集特征随机置缺失（MCAR，每个比例重复 3 次，0% 为基线）",
              col_widths=[0.8, 1.8, 2.1, 1.3, 2.1, 1.3], font_size=8.0, first_col_left=True,
              note="注：对测试矩阵的每个特征单元独立以概率 rate 置 NaN；树模型原生处理缺失，LR 用训练折中位数插补且类别缺失被视为"
                   "未见类别（One-hot 全 0）。")
    add_figure(doc, FIGURES / "fig_robustness.png", "图 5-14　稳健性检验（a：缺失注入；(b：年龄域迁移；(c：单次住院子集）", width_cm=15.2)
    add_para(doc,
             f"**缺失注入：树模型并不比插补线性模型更抗缺失。**这是又一个与直觉相反的阳性/阴性发现：当 10% 的特征被随机置缺失时，"
             f"CatBoost 的测试 ROC-AUC 从 {c.f(base_f['roc_mean'])} 降到 {c.f(inj[(inj.model=='final')&(inj.mask_rate==0.1)].iloc[0]['roc_mean'])}"
             f"（−{abs(inj[(inj.model=='final')&(inj.mask_rate==0.1)].iloc[0]['roc_mean']-base_f['roc_mean']):.4f}），降幅大于 LR 的 "
             f"{c.f(base_l['roc_mean'])}→{c.f(inj[(inj.model=='lr')&(inj.mask_rate==0.1)].iloc[0]['roc_mean'])}"
             f"（−{abs(inj[(inj.model=='lr')&(inj.mask_rate==0.1)].iloc[0]['roc_mean']-base_l['roc_mean']):.4f}）；30% 缺失时 CatBoost 降至 "
             f"{c.f(inj[(inj.model=='final')&(inj.mask_rate==0.3)].iloc[0]['roc_mean'])}（−0.110），LR 降至 "
             f"{c.f(inj[(inj.model=='lr')&(inj.mask_rate==0.3)].iloc[0]['roc_mean'])}（−0.057）；50% 缺失时 CatBoost "
             f"{c.f(inj[(inj.model=='final')&(inj.mask_rate==0.5)].iloc[0]['roc_mean'])}，LR {c.f(inj[(inj.model=='lr')&(inj.mask_rate==0.5)].iloc[0]['roc_mean'])}。"
             "原因可能是：CatBoost 训练时数据几乎无缺失（真缺失只占少数列），缺失对其是分布外输入，且“把 NaN 送到默认分支”在 10%"
             "单元的随机缺失下会系统性地改变分裂路径；而 LR 的中位数插补把缺失拉回中心、提供了更温和的降级。**实践提醒：若部署环境"
             "会出现比训练时更高的缺失率，应事先在训练时做缺失增强（missing augmentation），或在预处理阶段统一插补，而不是假设"
             "“树模型天然处理缺失”。**")
    sh = c.shift
    rows = [("训练群体", "评估群体", "域类型", "评估 n", "评估患病率", "ROC-AUC", "PR-AUC", "Brier", "ECE")]
    for _, m in sh.iterrows():
        rows.append((str(m["train_group"]), str(m["eval_group"]), "同域（in-domain）" if m["domain"] == "in_domain" else "迁移（shifted）",
                     str(int(m["n_eval"])), c.f(m["prev_eval"], 3), c.f(m["roc_auc"]), c.f(m["pr_auc"]), c.f(m["brier"]), c.f(m["ece"])))
    add_table(doc, rows, "表 5-19　年龄域迁移：仅在 ≥65 岁或 <65 岁开发集上训练，在同域/异域测试集上评估",
              col_widths=[1.05, 1.05, 1.75, 0.8, 1.1, 0.95, 0.95, 0.95, 0.85], font_size=8.0, first_col_left=False,
              note="注：训练集为开发集（折 1–4）中对应年龄段的记录（以 10 岁档中点 ≥65 界定）；测试集为折 0 中对应年龄段。"
                   "模型为 CatBoost，S4_full，测试时使用统一阈值与全部特征。")
    sg = c.single
    rows = [("子集", "n", "患病率", "ROC-AUC", "PR-AUC", "Brier", "F1@thr", "召回@thr", "精确率@thr")]
    for _, m in sg.iterrows():
        rows.append(("全部测试记录" if m["subset"] == "all_test_encounters" else "单次住院患者子集",
                     str(int(m["n"])), c.f(m["prevalence"], 3), c.f(m["roc_auc"]), c.f(m["pr_auc"]), c.f(m["brier"]),
                     c.f(m["f1"], 3), c.f(m["recall"], 3), c.f(m["precision"], 3)))
    add_table(doc, rows, "表 5-20　单次住院患者子集 vs 全部测试记录（CatBoost，阈值 0.1330）",
              col_widths=[1.6, 0.8, 0.8, 0.95, 0.95, 0.95, 0.9, 0.95, 1.0], font_size=8.2, first_col_left=True,
              note="注：单次住院患者子集指在整个数据集中只出现过一次的患者的测试记录（n=10,712）。")
    add_para(doc,
             f"**年龄域迁移：跨域可迁移性存在但有限。**用 ≥65 岁人群训练的模型在同域（≥65 岁测试集）上 ROC-AUC "
             f"{c.f(sh.iloc[0]['roc_auc'])}、PR-AUC {c.f(sh.iloc[0]['pr_auc'])}、ECE {c.f(sh.iloc[0]['ece'])}；迁移到 <65 岁人群时 ROC-AUC "
             f"{c.f(sh.iloc[1]['roc_auc'])}（反而更高）、但 ECE 从 {c.f(sh.iloc[0]['ece'])} 恶化到 {c.f(sh.iloc[1]['ece'])}（约 5.7 倍）。"
             f"反向：用 <65 岁人群训练，同域 ROC-AUC {c.f(sh.iloc[3]['roc_auc'])}、ECE {c.f(sh.iloc[3]['ece'])}，迁移到 ≥65 岁人群 ROC-AUC 降到 "
             f"{c.f(sh.iloc[2]['roc_auc'])}、PR-AUC 从 {c.f(sh.iloc[3]['pr_auc'])} 降到 {c.f(sh.iloc[2]['pr_auc'])}、ECE 升到 {c.f(sh.iloc[2]['ece'])}。"
             "模式很清楚：**排序指标（AUC）在跨域时大体保持，但概率校准会显著恶化（ECE 放大 4–6 倍），且以年轻群体训练的模型"
             "迁移到老年群体时排序也变差**——老年群体的异质性（合并症、衰弱）使年轻群体的数据无法代表它。这提示若改变服务人群"
             "（例如从综合医院转到老年病院），必须重新做校准。")
    add_para(doc,
             f"**单次住院患者子集：患病率更低、排序更好、但 PR-AUC 低。**只出现一次的患者（n=10,712，占测试折 53.8%）"
             f"患病率仅 {c.f(sg.iloc[1]['prevalence'],3)}（全体 {c.f(sg.iloc[0]['prevalence'],3)}）——他们大多是低风险人群；"
             f"在该子集上模型 ROC-AUC 高达 {c.f(sg.iloc[1]['roc_auc'])}（全体 {c.f(sg.iloc[0]['roc_auc'])}），Brier 仅 {c.f(sg.iloc[1]['brier'])}；"
             f"但由于患病率低，PR-AUC 只有 {c.f(sg.iloc[1]['pr_auc'])}（全体 {c.f(sg.iloc[0]['pr_auc'])}），F1@0.1330 为 {c.f(sg.iloc[1]['f1'],3)}"
             "（召回 40.0%、精确率 14.3%）。换言之，模型对“住院经历简单”的患者区分得很好，但预警阈值较高时精确率低——"
             "这符合直觉：单次住院者的正例本来就少，任何阈值都会产生较多误报。")
    page_break(doc)


def np_isclose(series, value):
    return abs(series - value) < 1e-9