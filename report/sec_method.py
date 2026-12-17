"""Chapter 3 (Methods) and Chapter 4 (Experimental setup)."""
from __future__ import annotations

from docx_helpers import add_bullets, add_heading, add_para, add_table, page_break


def formula(doc, text, num=None):
    """Centred, italic-free formula paragraph with an optional right-aligned number."""
    p = add_para(doc, text + (f"　　({num})" if num else ""), indent=False, align="center", size=11.5,
                 cn="Times New Roman", line_spacing=1.3)
    return p


# ---------------------------------------------------------------------------
def chapter3(doc, ctx):
    add_heading(doc, "3　方法层：评价指标、模型与可信决策组件", 1)
    add_para(doc,
             "本章给出全部方法的数学定义与超参数配置。为避免“只报 AUC”的常见问题，3.1 节把评价指标分为排序、概率、"
             "决策与不确定性四组；3.2—3.4 节给出基线、六类模型、不平衡策略与 Optuna 搜索；3.5 节为可信决策分析的五"
             "个组件（校准、代价敏感与决策曲线、共形预测、选择性转介、可解释性与公平性）；3.6 节为显著性检验与稳健性设计。")

    add_heading(doc, "3.1　评价指标", 2)
    add_para(doc,
             "给定测试集 {(x_i, y_i)}_{i=1}^{N} 与模型输出的概率 p_i = f(x_i)∈(0,1)，以及阈值 τ 下的二元决策 ŷ_i = 1{p_i ≥ τ}。"
             "真正例、假正例、假负例、真负例记为 TP、FP、FN、TN，正例率（患病率）π = P(y=1)。")
    add_para(doc, "**（1）排序类指标。**ROC-AUC 度量“随机正例得分高于随机负例”的概率：", indent=True)
    formula(doc, "ROC-AUC = P(s(x⁺) > s(x⁻)) = ∫₀¹ TPR(FPR) d(FPR)", "3-1")
    add_para(doc,
             "它在类别不平衡下不敏感（FPR 以全部负例为分母），因此常显得“虚高”。为此同时报告 PR-AUC（平均精度 AP），"
             "即以召回率为权重对精确率求平均：", indent=True)
    formula(doc, "PR-AUC = Σₙ (Rₙ − Rₙ₋₁) · Pₙ", "3-2")
    add_para(doc,
             "以及临床场景更有意义的 Recall@FPR≤10%：在假阳性率不超过 10% 的约束下，模型至多能召回多少比例的真实再入院"
             "患者（由 ROC 曲线在 FPR≤0.10 区间的最大 TPR 给出）。它把“预警名额”与“误报噪音”的预算固定下来，便于跨模型比较。",
             indent=True)
    add_para(doc, "**（2）概率类指标。**排序好不代表概率准。Brier 分数是对概率误差的均方：", indent=True)
    formula(doc, "Brier = (1/N) Σᵢ (pᵢ − yᵢ)²", "3-3")
    add_para(doc, "期望校准误差（ECE）把概率分箱后度量置信度与实测频率的平均偏差（等宽 10 箱）：", indent=True)
    formula(doc, "ECE = Σ_b (n_b / N) · | acc(b) − conf(b) |", "3-4")
    add_para(doc,
             "由于不平衡数据中绝大多数样本集中在低概率区间，等宽分箱的高概率箱样本极少，因此同时报告等频分箱的 "
             "AECE（adaptive ECE）与 log-loss：", indent=True)
    formula(doc, "log-loss = − (1/N) Σᵢ [ yᵢ ln pᵢ + (1 − yᵢ) ln(1 − pᵢ) ]", "3-5")
    add_para(doc, "校准斜率（calibration slope）与截距由对 logit(p) 的逻辑回归拟合得到：", indent=True)
    formula(doc, "logit P(y = 1 | p) = a + b · logit(p)，　完美校准：a = 0，b = 1", "3-6")
    add_para(doc,
             "斜率 b<1 表示预测过于极端（over-confident），b>1 表示欠自信；截距 a 反映整体偏移。进一步用 Murphy 分解把 Brier "
             "拆成可靠性、分辨力与不确定性三项：", indent=True)
    formula(doc, "Brier = Reliability − Resolution + Uncertainty", "3-7")
    add_para(doc,
             "其中 Uncertainty = π(1−π) 只取决于数据，Resolution 衡量模型把不同风险的人群分开的能力，Reliability 衡量"
             "同一预测值下实测频率的离散度——后两者正是校准分析的两个独立维度。", indent=True)
    add_para(doc,
             "**（3）决策类指标。**在阈值 τ 下报告精确率 PPV、召回率（灵敏度）TPR 与 F1 = 2·P·R/(P+R)。除默认阈值 0.5 外，"
             "所有模型还使用**开发集 OOF 上使 F1 最大的阈值**（记为 thr_f1_dev）在测试集评估一次，以模拟“阈值只能在开发集上选”"
             "的现实约束。**（4）不确定性指标**见 3.5.3 节的覆盖率与集合大小。")

    add_heading(doc, "3.2　基线规则与候选模型", 2)
    add_para(doc,
             "两条平凡基线用于标定“什么都不学”的下界：多数类规则（全部判为负）与 prior_inpatient 规则（既往住院次数 ≥ 1 "
             "或 ≥ 2 则判为高风险）。六类候选模型覆盖了从线性到深度非线性、从 bagging 到提升的谱系：逻辑回归（LR，可解释的"
             "线性基准）、随机森林（RF，bagging 树集成）、LightGBM（GBDT，leaf-wise）、XGBoost（GBDT，level-wise，原生类别特征）、"
             "CatBoost（GBDT，有序目标统计处理类别特征，对高基数类别友好）与多层感知机（MLP，两层隐藏层，线性预处理）。"
             "表 3-1 给出各模型的默认配置与缺失/类别处理方式。")
    rows = [("模型", "关键超参数（基准配置）", "缺失值处理", "类别特征处理"),
            ("多数类 / prior_inpatient 规则", "—", "—", "仅用 number_inpatient"),
            ("LR 逻辑回归", "L2，alpha=1.0，lbfgs，max_iter=2000", "中位数插补 + 标准化", "One-hot（最小频次 30）"),
            ("MLP 多层感知机", "hidden=(128,64)，alpha=1e-3，batch 512，早停", "中位数插补 + 标准化", "One-hot（最小频次 30）"),
            ("RF 随机森林", "n_estimators=500，min_samples_leaf=5，max_features=sqrt", "中位数插补 + 标准化", "One-hot（最小频次 30）"),
            ("LightGBM", "500 轮，lr=0.05，num_leaves=31，min_child_samples=20，\nsubsample=0.8（freq=1），colsample=0.8，reg_lambda=1",
             "原生（缺失走默认分支）", "原生 category 类型"),
            ("XGBoost", "600 轮，lr=0.05，max_depth=6，min_child_weight=5，\nsubsample=0.8，colsample=0.8，reg_lambda=1，hist",
             "原生（缺失走默认分支）", "enable_categorical=True"),
            ("CatBoost", "800 轮，lr=0.06，depth=6，l2_leaf_reg=3，有序目标统计", "原生（缺失走默认分支）", "cat_features 原生类别"),
            ]
    add_table(doc, rows, "表 3-1　基线规则与六类候选模型的默认配置", col_widths=[1.8, 5.2, 2.0, 2.5],
              font_size=8.0, first_col_left=True,
              note="注：线性模型族（LR/MLP/RF）的预处理器（插补→标准化、低频合并→One-hot、handle_unknown=ignore）在 Pipeline 内只在"
                   "训练折上拟合；树模型族直接使用 category 或字符串类别，缺失值由模型原生处理。所有模型统一 random_state=42。")

    add_heading(doc, "3.3　类别不平衡处理策略", 2)
    add_para(doc,
             "正例率仅 11.39%，不平衡处理是常见“套路”，但它究竟改变了什么需要分开看：改变样本分布（重加权、欠采样）"
             "会改变输出的概率口径，而改变决策阈值只改变决策、不改变概率。本文用 LightGBM（S4_full，协议 A）比较四种策略："
             "不处理、class_weight=balanced、随机欠采样至正负比 1:2 与 1:1（每次重复 3 次取平均）。评价同时看排序（ROC/PR-AUC）、"
             "概率（Brier、ECE）以及“阈值后移”的能力（F1@0.5 与 F1@thr_dev），以检验一个假设：**对不平衡问题，先保留良好校准的"
             "概率输出、再在决策层调阈值，是否优于在训练层重采样？**")
    rows = [("策略", "训练集正负比", "原理", "对概率输出的影响"),
            ("none", "1 : 7.78（原始）", "不做处理", "概率近似真实患病率，校准好"),
            ("class_weight", "1 : 7.78（加权）", "正类样本权重 × (N₋/N₊) = 6.78，损失函数按加权误分类", "概率整体放大，通常过度自信"),
            ("undersample_1to2", "1 : 2", "保留全部正例，随机抽负例使 N₋ = 2N₊", "概率放大，需再校准"),
            ("undersample_1to1", "1 : 1", "保留全部正例，随机抽等量负例", "概率大幅放大，校准最差"),
            ]
    add_table(doc, rows, "表 3-2　四种类别不平衡处理策略", col_widths=[1.8, 1.7, 5.4, 2.6], font_size=8.5, first_col_left=True)

    add_heading(doc, "3.4　超参数搜索（Optuna）", 2)
    add_para(doc,
             "超参搜索只使用开发集（折 1–4），测试折 0 不参与。目标函数为 4 个患者级分组的平均 PR-AUC（式 3-2），"
             "即以 AP 为目标的均值——选择 PR-AUC 而非 ROC-AUC 是因为本文关心稀有正例的排序质量，PR-AUC 对假阳性更敏感。"
             "使用 Optuna 的 TPE（Tree-structured Parzen Estimator）采样器，random_state=42，LightGBM 搜索 40 轮、XGBoost 搜索 25 轮；"
             "搜索空间如表 3-3。CatBoost 未参与调参（保持默认配置），这是本文的一个局限（第 6 章），也使 CatBoost 与调参后的"
             "LGBM/XGB 的对比成为“默认的强模型 vs 调参后的强模型”的对照。")
    rows = [("超参数", "LightGBM 搜索空间", "XGBoost 搜索空间"),
            ("n_estimators", "300–1200，步长 100", "300–1200，步长 100"),
            ("learning_rate", "[0.01, 0.1]，对数均匀", "[0.01, 0.1]，对数均匀"),
            ("树复杂度", "num_leaves ∈ [15, 127]", "max_depth ∈ [3, 10]"),
            ("叶子最小样本", "min_child_samples ∈ [10, 120]", "min_child_weight ∈ [1, 20]"),
            ("行/列采样", "subsample ∈ [0.6, 1.0]（freq=1）；colsample_bytree ∈ [0.5, 1.0]", "subsample ∈ [0.6, 1.0]；colsample_bytree ∈ [0.5, 1.0]"),
            ("正则化", "reg_lambda, reg_alpha ∈ [1e-3, 10] 对数；min_split_gain ∈ [0, 1]", "reg_lambda, reg_alpha ∈ [1e-3, 10] 对数；gamma ∈ [1e-4, 1] 对数"),
            ]
    add_table(doc, rows, "表 3-3　Optuna 搜索空间", col_widths=[1.8, 5.2, 5.2], font_size=8.5, first_col_left=True,
              note="注：LightGBM 的 subsample_freq 固定为 1（启用行采样）；其余参数与表 3-1 默认值一致。最佳参数与逐轮记录保存于"
                   "results/tables/tuning_*_best_params.json 与 tuning_*_trials.csv（附录 C 列出最佳参数取值）。")

    add_heading(doc, "3.5　可信决策组件", 2)
    add_heading(doc, "3.5.1　概率校准：Platt 与等渗回归", 2)
    add_para(doc,
             "在协议 B 下，用折 2–4 训练最终模型（CatBoost，S4_full），用折 1（19,917 条）拟合校准映射，在折 0 测试集上"
             "比较三种概率：①原始输出 p；②Platt 缩放：", indent=True)
    formula(doc, "p_platt = σ( a · logit(p) + b )", "3-8")
    add_para(doc, "③等渗回归（isotonic regression）：在 [0,1] 上求单调不减的分段常数函数 g 以最小化平方误差：", indent=True)
    formula(doc, "ĝ = argmin_g Σᵢ ( yᵢ − g(pᵢ) )²，　g 单调不减", "3-9")
    add_para(doc,
             "两者都只用校准集的标签拟合，测试集仅用于评估 ECE、AECE、Brier、log-loss、校准斜率/截距与 Murphy 分解。"
             "如果原始概率已经校准（斜率≈1、截距≈0），任何事后校准都应在测试集上无显著改进——这是一个可以被证伪、也可以"
             "被“阴性结果”证实的问题。", indent=True)

    add_heading(doc, "3.5.2　代价敏感阈值与决策曲线分析", 2)
    add_para(doc,
             "在阈值 τ 下，把假阳性（误报，额外干预成本 C_FP，记基准为 1）与假阴性（漏诊，错过需要再入院干预的患者，成本 "
             "C_FN，令代价比 r = C_FN / C_FP）计入期望代价，人均期望代价为：", indent=True)
    formula(doc, "C(τ) = π · (1 − TPR(τ)) · C_FN + (1 − π) · FPR(τ) · C_FP", "3-10")
    add_para(doc, "对可校准的概率 p，最小化期望代价的贝叶斯最优阈值为：", indent=True)
    formula(doc, "τ* = C_FP / (C_FP + C_FN) = 1 / (1 + r)", "3-11")
    add_para(doc,
             "由于模型概率未必完美校准，τ* 只是理论参考。实际做法是在开发集 OOF 预测上对 r ∈ {1, 2, 5, 10, 20} 扫描 τ "
             "使经验代价最小（记为 thr_cost_opt_dev），把该阈值用于测试集计算式（3-10）的人均代价，与“全部干预”（τ=0）、"
             "“全部不干预”、默认阈值 0.5 与 prior_inpatient 规则比较。决策曲线（decision curve analysis, DCA）则把阈概率 "
             "p_t 下的净获益写为：", indent=True)
    formula(doc, "NB(p_t) = π · TPR − (1 − π) · FPR · p_t / (1 − p_t)", "3-12")
    add_para(doc, "并以“全部干预”和“全部不干预”的净获益为参照，观察模型在广泛的 p_t 区间是否高于两者。", indent=True)

    add_heading(doc, "3.5.3　共形预测：Split 共形与 Mondrian 类条件共形", 2)
    add_para(doc,
             "共形预测把点概率输出变成有覆盖保证的预测集合。采用 Split conformal：模型在折 2–4 训练，校准分数在折 1 上"
             "计算。对每个校准样本取不符合度分数 s_i = 1 − p̂(y_i | x_i)（真实类别的预测概率的补），其实等价于：正例分数 s = 1 − p，"
             "负例分数 s = p。取校准分数的 ⌈(n+1)(1−α)⌉/n 经验分位数 q̂：", indent=True)
    formula(doc, "q̂ = Quantile( {sᵢ}ᵢ₌₁ⁿ，⌈(n+1)(1−α)⌉ / n )", "3-13")
    add_para(doc, "对测试样本 x 构造预测集合：", indent=True)
    formula(doc, "C(x) = { y ∈ {0,1} : 1 − p̂(y | x) ≤ q̂ }", "3-14")
    add_para(doc,
             "在可交换性（交换性）假设下，它满足边际覆盖保证 P(Y ∈ C(X)) ≥ 1 − α。但在不平衡数据上，边际覆盖可能几乎全部"
             "由多数类（负类）贡献：当 α 较小、正类只占 11% 时，一个“总是包含负类、很少包含正类”的集合就能达到 90% 的"
             "边际覆盖。为此实现 **Mondrian（类条件）共形**——对正、负类分别取分位数：", indent=True)
    formula(doc, "q₁ = Quantile( {1 − pᵢ : yᵢ = 1}，⌈(n₁+1)(1−α)⌉/n₁ )，　q₀ = Quantile( {pᵢ : yᵢ = 0}，⌈(n₀+1)(1−α)⌉/n₀ )", "3-15")
    formula(doc, "C(x) = { 1 : p̂(x) ≥ 1 − q₁ } ∪ { 0 : p̂(x) ≤ q₀ }", "3-16")
    add_para(doc,
             "它保证**类条件覆盖** P(Y ∈ C(X) | Y = y) ≥ 1 − α（对 y=0,1 分别成立）。在 α 网格 0.01–0.30 上报告：边际覆盖率、"
             "正类条件覆盖率 cov_pos、负类条件覆盖率 cov_neg、平均集合大小、单元素集合比例（模型可“拍板”的比例）、"
             "双元素模糊集合比例与空集比例。", indent=True)

    add_heading(doc, "3.5.4　选择性转介：容量曲线与三区制分诊", 2)
    add_para(doc,
             "实际资源有限时，问题不是“阈值多少”，而是“如果只能人工干预前 q% 的高危患者，能覆盖多少真实再入院、被干预者中"
             "有多少真的会再入院”。按测试集预测概率降序排序，取前 q% 的患者（q ∈ {1%, 5%, 10%, 20%, 30%, 50%}）为转介对象，"
             "报告：捕获率 capture = TP/(TP+FN)、被转介者阳性率 PPV = TP/(TP+FP)、转介人数与真阳性数。另一方面，Mondrian "
             "共形（α=0.10）的预测集合天然给出三区制分诊规则（式 3-16 的三种集合形态）：", indent=True)
    bullets = [
        "**自动阴性（集合 {0}）**：p < 1 − q₀，模型有 90% 把握该患者 30 天内不会再次入院 → 常规出院，不占干预资源；",
        "**人工复核（集合 {0,1}）**：1 − q₀ ≤ p ≤ 1 − q₁，模型无法排除任何一类 → 转介个案管理员人工评估；",
        "**自动阳性（集合 {1}）**：p > 1 − q₁，模型有 90% 把握会再入院 → 自动进入预防性干预流程。",
    ]
    add_bullets(doc, bullets, size=12)
    add_para(doc,
             "报告三个区域的人数占比、占全部阳性（再入院）患者的比例、各区实测再入院率与负类漏判率（auto_negative 区中真实"
             "再入院的比例），并与默认阈值 0.5 的误分类率对照。", indent=True)

    add_heading(doc, "3.5.5　可解释性：SHAP、排列重要性与个案分析", 2)
    add_para(doc,
             "对最终模型（CatBoost，S4_full）在测试折抽取 3,000 个样本（随机种子 42），用 TreeSHAP 精确计算每个特征对每个"
             "预测的 Shapley 值：", indent=True)
    formula(doc, "φⱼ(x) = Σ_{S ⊆ F\\{j}} |S|! (|F|−|S|−1)! / |F|! · [ f_{S∪{j}}(x) − f_S(x) ]", "3-17")
    add_para(doc,
             "汇总得全局重要性（平均 |φⱼ|，表 5-12）与依赖图（特征取值与 SHAP 值的散点），并给出单个最高危真阳性患者的"
             "SHAP 个案分解（瀑布图）。为检验解释的稳健性，另用**排列重要性**（permutation importance，打乱单个特征后"
             "AP/ROC 的下降量，重复若干次，在测试集上对 CatBoost 与调参 LightGBM 同时计算），比较两种解释方法的排名一致性"
             "（Spearman ρ 与 top-10 重合数）。TreeSHAP 计算后已复算模型预测并核对与保存的预测完全一致（差值为 0），"
             "以排除解释阶段的数值错位。", indent=True)

    add_heading(doc, "3.5.6　亚组公平性审计", 2)
    add_para(doc,
             "在测试折（协议 A，最终模型 CatBoost，阈值 = 开发集 F1 最优阈值 thr_f1_dev）上按 race（Caucasian、AfricanAmerican、"
             "Hispanic、Asian、Other）、gender（Female、Male）与年龄组（<50、50–64、65–79、80+）分组，计算样本量、患病率、"
             "ROC-AUC、PR-AUC、TPR（召回）、FPR、精确率、选择率（阳性预测比例）、ECE 与观测/期望比 O/E。定义三类差距：", indent=True)
    formula(doc, "TPR gap = max_g TPR_g − min_g TPR_g（机会均等）", "3-18")
    formula(doc, "FPR gap = max_g FPR_g − min_g FPR_g", "3-19")
    formula(doc, "Selection-rate gap = max_g SR_g − min_g SR_g（人口学均等）", "3-20")
    add_para(doc,
             "差距的 95% 置信区间通过 1,000 次 bootstrap 重采样测试集得到；为避免“每次重采样极值组发生变化”导致区间偏离"
             "点估计，bootstrap 时固定取点估计中差距最大与最小的那一对组（代码输出中 pair 列给出组对名），对这对组在每次"
             "重采样中重算差距。这是对初版“全组极值法”的修正——初版因极值不稳定导致部分区间的 [lo, hi] 不包含点估计，"
             "修正后的结果见表 5-15。需要强调：公平性审计只做“描述性差异度量”，不做“算法歧视”的因果判断，也不依据"
             "敏感属性调整模型（本文的模型甚至不输入 race/gender/age 的派生交互项）。", indent=True)

    add_heading(doc, "3.6　显著性检验与稳健性设计", 2)
    add_para(doc, "**（1）Bootstrap 置信区间。**在测试折上做 1,000 次有放回重采样（n=19,919，种子 42），报告最终模型 ROC-AUC、"
                   "PR-AUC、Brier 与 F1@thr 的 95% 百分位区间；以及最终模型与各基线在 ROC-AUC 与 PR-AUC 上差值的配对"
                   "bootstrap 区间（同一重采样下标同时计算两个模型，利用配对结构降低方差），若区间不含 0 则记为显著。", indent=True)
    add_para(doc, "**（2）McNemar 检验。**在同一测试折上，最终模型与每个基线均在各自的开发集 F1 最优阈值下二值化，"
                   "比较两个分类器的错误模式。设 n₀₁ 为“最终模型错、基线对”的样本数，n₁₀ 为“最终模型对、基线错”的样本数，"
                   "统计量为（带连续性校正）：", indent=True)
    formula(doc, "χ² = ( |n₀₁ − n₁₀| − 1 )² / ( n₀₁ + n₁₀ )，　自由度 1", "3-21")
    add_para(doc, "**（3）缺失注入。**在测试集上以 MCAR 的方式随机把 10%、30%、50% 的特征单元置为缺失（每个比例重复 3 次，"
                   "缺失位置的随机种子固定），比较最终模型与逻辑回归的 ROC-AUC 与 PR-AUC 降幅，检验模型对缺失的容忍度"
                   "（CatBoost 原生支持缺失，而逻辑回归使用训练集中位数插补）。", indent=True)
    add_para(doc, "**（4）年龄域迁移。**分别只用开发集中 ≥65 岁与 <65 岁的患者训练模型，在测试集的同年龄段（in-domain）与"
                   "另一年龄段（shifted）上评估 ROC-AUC、PR-AUC、Brier 与 ECE，检验模型对“不同年龄人群”这一域偏移的"
                   "可迁移性。**（5）单次住院患者子集**：测试折中只出现一次的患者记录子集（相对全测试集），比较两集合上的"
                   "ROC-AUC、PR-AUC、Brier、F1，检验模型是否对“住院经历简单”的患者同样有效。", indent=True)
    page_break(doc)


# ---------------------------------------------------------------------------
def chapter4(doc, ctx):
    add_heading(doc, "4　实验设置与可复现性", 1)
    add_heading(doc, "4.1　软硬件环境", 2)
    rows = [("项目", "配置"),
            ("操作系统", "Windows 11 家庭版 中文版（版本 10.0.26200）"),
            ("CPU / 内存", "Intel Core i9-14900HX（24 核 32 线程） / 16 GB（可用 15.6 GB）"),
            ("GPU", "NVIDIA GeForce RTX 4070 Laptop GPU（未使用；全部模型在 CPU 上训练）"),
            ("Python", "3.12.10"),
            ("核心依赖", "numpy 2.5.4，pandas 3.1.0，scipy 1.18.1，scikit-learn 1.10.0，lightgbm 4.7.0，"
                         "xgboost 3.4.1，catboost 1.2.10，shap 0.54.1，optuna 5.1.0，statsmodels 0.15.0，"
                         "matplotlib 3.11.2，python-docx 1.2.0"),
            ("随机种子", "全局 RANDOM_STATE=42（划分、模型、Optuna 采样器、bootstrap、SHAP 抽样全部一致）"),
            ]
    add_table(doc, rows, "表 4-1　实验软硬件环境", col_widths=[1.7, 10.6], font_size=8.5, first_col_left=True,
              note="注：依赖版本固定于 requirements.txt；树模型线程数 n_jobs=16，随机森林 n_jobs=16（受 16 GB 内存约束，"
                   "未使用 GPU）。完整环境导出为 docs/environment.md。")

    add_heading(doc, "4.2　代码组织与一键复现", 2)
    add_para(doc,
             "仓库按“数据获取→审计→划分/特征→建模→可信决策分析→图表→报告”的流水线组织：src/ 存放各阶段编号脚本与可复用模块"
             "（config.py、preprocessing.py、models.py），scripts/run_all.py 串联全部阶段（--quick 选项跳过耗时较长的建模与调参），"
             "results/ 存放全部 CSV/JSON 结果表、npy 预测文件、PNG 图与日志，report/ 存放报告生成脚本（本文的 Word 与 PDF 由"
             "该目录下的 python-docx 脚本直接读取 results/ 下数值后自动排版生成）。表 4-2 列出主要阶段与对应产出文件，"
             "使读者可以把报告中任意一张表或图追溯到具体脚本。")
    rows = [("阶段", "脚本", "主要产出（results/ 下）"),
            ("0 下载与校验", "src/download_data.py", "data/raw/diabetic_data.csv（SHA-256 核对）"),
            ("1 数据审计", "src/data_audit.py", "audit_*.csv/json，fig01–fig03.png"),
            ("2 预处理与划分", "src/preprocessing.py", "设计矩阵（运行时构建），split_meta.csv"),
            ("3a 主基准对比", "src/run_benchmark.py", "bench_model_comparison.csv，bench_fold_metrics.csv，bench_baseline_rules.csv"),
            ("3b 超参搜索", "src/run_tuning.py", "tuning_*_trials.csv，tuning_*_best_params.json，tuned_model_test_metrics.csv"),
            ("3c 特征消融", "src/run_ablation.py", "ablation_feature_sets.csv"),
            ("3d 泄漏对照", "src/run_leakage_experiment.py", "leakage_experiment_folds.csv，leakage_experiment_summary.csv"),
            ("3e 不平衡策略", "src/run_imbalance.py", "imbalance_strategies.csv"),
            ("4a 校准/共形/转介", "src/run_trust_analysis.py", "calibration_*.csv，conformal_*.csv，selective_*.csv"),
            ("4b 代价敏感与决策曲线", "src/run_cost_sensitive.py", "decision_curve.csv，cost_sensitive_table.csv"),
            ("4c 可解释性", "src/run_explain.py", "shap_global_importance.csv，permutation_importance.csv，fig_shap_*.png"),
            ("4d 公平性审计", "src/run_fairness.py", "fairness_by_group.csv，fairness_gaps_bootstrap.csv，fig_fairness_*.png"),
            ("4e 稳健性与显著性", "src/run_robustness.py", "bootstrap_ci.csv，bootstrap_delta_vs_baselines.csv，mcnemar_tests.csv，"
                                       "robustness_*.csv"),
            ("5 图表汇总", "src/make_figures.py", "fig_bench_models.png，fig_ablation.png 等 12 张图"),
            ("6 报告生成", "report/build_report.py", "报告_基于机器学习的30天再入院风险预测.docx / .pdf"),
            ]
    add_table(doc, rows, "表 4-2　实验流水线与脚本—产出对照", col_widths=[1.9, 2.6, 7.8], font_size=8.0, first_col_left=True)
    add_para(doc,
             "复现步骤：① pip install -r requirements.txt（或直接使用已固定版本的环境）；② python scripts/run_all.py "
             "——脚本首先调用 download_data.py 校验 diabetic_data.csv 与 IDs_mapping.csv 的 SHA-256，任一不符立即中止；"
             "③ 全部随机性由 RANDOM_STATE=42 唯一确定，重复运行数值结果逐位一致（除浮点求和顺序差异）；④ 图形与表格"
             "生成不依赖任何手工输入。GitHub 仓库地址见文末及封面。", indent=True)

    add_heading(doc, "4.3　实验清单与协议对应", 2)
    add_para(doc,
             "表 4-3 汇总第 5 章每一节所用协议、数据切分与主要结果文件，便于审阅时核对“哪个数字由哪次运行产生”。"
             "所有分析共享同一个最终模型（CatBoost，S4_full，协议 A 或 B），除非另有说明（如 5.2 消融使用 LightGBM 默认，"
             "5.4 不平衡使用 LightGBM 默认，5.5 调参与 5.11 的基线比较涉及 tuned_lgbm/tuned_xgb）。")
    rows = [("报告小节", "协议", "模型/数据", "对应结果表"),
            ("5.1 主基准对比", "A", "6 模型 + 2 规则（S4_full）", "bench_model_comparison.csv, bench_baseline_rules.csv"),
            ("5.2 特征集消融", "A", "LightGBM 默认 × S1–S4", "ablation_feature_sets.csv"),
            ("5.3 泄漏对照", "A（5 折）", "LightGBM 默认 × 2 种划分", "leakage_experiment_summary.csv"),
            ("5.4 不平衡策略", "A", "LightGBM 默认 × 4 策略", "imbalance_strategies.csv"),
            ("5.5 Optuna 调参", "A", "tuned_lgbm（40 轮）、tuned_xgb（25 轮）", "tuned_model_test_metrics.csv, tuning_*_*.csv/json"),
            ("5.6 概率校准", "B", "CatBoost（train 2–4 / cal 1 / test 0）", "calibration_metrics.csv, calibration_murphy_decomposition.csv"),
            ("5.7 决策曲线与代价敏感", "A", "CatBoost（S4_full）", "decision_curve.csv, cost_sensitive_table.csv"),
            ("5.8 共形预测", "B", "CatBoost，split vs Mondrian", "conformal_summary.csv, conformal_coverage_curve.csv"),
            ("5.9 选择性转介与分诊", "B（转介容量）/ A（阈值）", "CatBoost，Mondrian α=0.10", "selective_referral_capacity.csv, selective_triage_band.csv"),
            ("5.10 SHAP 与排列重要性", "A", "CatBoost（3000 测试样本）+ tuned_lgbm", "shap_global_importance.csv, permutation_importance.csv, importance_agreement.json"),
            ("5.11 亚组公平性", "A", "CatBoost，阈值 thr_f1_dev", "fairness_by_group.csv, fairness_gaps_bootstrap.csv"),
            ("5.12 稳健性与显著性", "A", "CatBoost vs 各基线", "bootstrap_ci.csv, bootstrap_delta_vs_baselines.csv, mcnemar_tests.csv, robustness_*.csv"),
            ]
    add_table(doc, rows, "表 4-3　第 5 章实验清单与数据来源", col_widths=[1.9, 1.1, 3.6, 6.2], font_size=8.0, first_col_left=True)
    page_break(doc)