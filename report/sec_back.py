# -*- coding: utf-8 -*-
"""第 6 章（讨论与局限）、第 7 章（结论）、参考文献与附录。"""
from __future__ import annotations

from docx.shared import Pt

from docx_helpers import add_heading, add_para, add_table, add_bullets, page_break, add_caption


# ---------------------------------------------------------------------------
# 第 6 章
# ---------------------------------------------------------------------------
def chapter6(doc, c):
    add_heading(doc, "6　讨论：整合结果、方法学启示与局限", 1)
    add_para(doc,
             "本章不再引入新的实验，而是把第 5 章 13 组结果放在一起解释：哪些结论是稳健的、哪些是阴性的、哪些只是特定条件下的产物，"
             "以及这项工作距离“可以进入临床流程的预测器”还差多远。")

    add_heading(doc, "6.1　主要发现的整合解释", 2)
    add_para(doc,
             f"**第一，性能天花板由数据而非模型容量决定。**6 类模型中最好的 CatBoost 在测试折上 ROC-AUC {c.f(c.bench.loc['catboost','test_roc_auc'])}、"
             f"PR-AUC {c.f(c.bench.loc['catboost','test_pr_auc'])}、Brier {c.f(c.bench.loc['catboost','test_brier'])}，六个模型"
             "全部落在 ROC-AUC 0.664–0.680 的窄带内（表 5-1），与 Strack 等（2014）在原数据集上的报告处于同一水平。"
             "在协议 A 下以 LightGBM 为固定模型做特征集消融，把特征从 24 个（S1）扩到 38 个（S3）、49 个（S4），主要增益来自 S1→S3 的 ICD-9 章节编码（测试 PR-AUC +0.042），"
             "而 S3→S4 的用药聚合仅带来 +0.0006 的 PR 变化（表 5-3）；对 LightGBM 与 XGBoost 做 Optuna 搜索 40/25 轮后，"
             "交叉验证 PR-AUC 也只从默认值提高到 0.2375/0.2399，仍未超过未调参的 CatBoost（0.2435，表 5-5）。这些结果都指向同一个解释："
             "**数据中与 30 天再入院相关的可用信号本身就很弱**——出院时的行政与临床摘要字段不包含院外依从性、社会支持与随访安排，"
             "而标签又把“31–180 天内再入院”和“未再入院”合并成负类，必然引入标签噪声。继续在模型侧做加法的边际收益很低。")
    add_para(doc,
             "**第二，模型学到的东西有一部分是“流程”而不是“病情”。**SHAP 全局归因（表 5-12、图 5-9）显示：出院去向 discharge_disposition_id 高居第一"
             "（约占总重要性的 11.6%），其后是既往住院占比、既往住院次数与主诊断章节，前三位合计约占 27.5%。出院去向（回家、转护理机构、转院等）是出院时的处置决定，它与再入院之间存在"
             "**反向的因果关联**——高危患者更可能被转入护理机构或短期医院，从而降低了 30 天内回到原院再入院的概率。因此不能把“出院去向为回家 → 再入院风险升高”"
             "读成“让患者回家导致再入院”，更不能把它作为干预依据。SHAP 个案（图 5-11）中高危患者的首位推手恰是“出院去向 = 28（转入其他短期医院）”"
             "（SHAP +1.72），这提示模型很大程度上在为“被转走的患者”与“直接回家的患者”排序。把这类流程变量单独剔除后性能会下降多少，"
             "属于应该报告但本研究尚未做的敏感性分析（见 6.3 节）。")
    add_para(doc,
             "**第三，可信决策组件的价值随问题难度而异。**校准（5.6 节）、代价敏感阈值（5.7 节）、共形预测（5.8 节）与选择性转介（5.9 节）四项分析给出了"
             "一个共同的图景：**在弱信号、低基率的问题上，模型输出的是“温和的风险倾斜”，而不是“确定性的判断”**。因此，概率本身的绝对水平"
             "（CatBoost 原生 ECE 0.0031，无需事后校准）是可信的；但任何“把概率变成二元决策”的阈值都带有不可消除的不确定性——"
             "本研究给出的诚实做法是：报告贝叶斯阈值 1/(1+r) 的代价敏感口径下的净收益（r=10 时较“全部不干预”的代价下降 34.9%），"
             "同时用共形集合（Mondrian，α=0.10）明确告诉使用者：三分之二的病例无法以 90% 的置信度排除任何一类。")

    add_heading(doc, "6.2　方法学层面可复用的几点启示", 2)
    add_para(doc,
             "除主结果外，本研究刻意保留了几组“阴性对照”实验，它们对后续同类项目可能比主结果更有参考价值：")
    add_bullets(doc, [
        "**特征工程的收益来自“编码知识”而非“统计量数量”。**ICD-9-CM 诊断码从数百个原始类别（S1）映射到 15 个章节（S3）带来的增益"
        "（测试 PR-AUC +0.042）远大于再叠加 11 个交互/用药特征（S4）的增益（+0.0006）。这与“先做领域驱动的编码，再谈堆特征”的经验一致。",
        "**患者级分组划分在本数据上是“正确的但无差别的”。**泄漏对照实验（5.3 节）显示：随机按住院记录划分时测试折中 41.5% 的样本在训练集中出现过同一患者，"
        "但 ROC-AUC 仅从 0.6748 变为 0.6746（Δ=−0.0002）。原因是患者身份本身不是捷径，跨住院的“信息通道”主要是历史住院次数等字段，"
        "而这些字段在测试时可合法获得。这并不说明分组划分不必要，而是说明“用分组划分必然显著拉低分数”的直觉在本数据上不成立。",
        "**不平衡学习的正确落点是阈值，不是重采样。**在同一 LightGBM 上，类别权重与 1:2、1:1 欠采样均未提高测试 PR-AUC（0.2339→0.2244/0.2198/0.2107），"
        "还把概率校准显著弄差（ECE 0.0073→0.19–0.34）；而不重采样、仅把决策阈值从 0.5 移到 dev 最优阈值，F1 就从 0.042 提高到 0.295（表 5-4）。"
        "在基率约 11% 的问题上，从不平衡处理中期待 AUC 型指标的大幅提升是一种误置。",
        "**校准是“诊断题”，不是“必做题”。**协议 B 下 CatBoost 的原生概率校准斜率 0.980、截距 −0.027、ECE 0.0040（AECE 0.0032），已接近理想；"
        "Platt 缩放与等渗回归对 Brier 与 log-loss 几乎没有改善（Brier 0.09529→0.09528/0.09528），等渗回归虽把等宽 ECE 压到 0.0018，"
        "但 AECE 反升至 0.0051、校准斜率降至 0.965、log-loss 变差（表 5-6）。同一分布内的校准集上没有系统性的失校准可修，事后校准的收益纯属噪声。",
        "**边际共形覆盖在类别不平衡下会“表面达标、实质失效”。**α=0.10 时边际覆盖 90.0%，但正类条件覆盖只有 0.127；Mondrian 共形修正了这一点，"
        "代价是 66% 的样本集合为 {0,1}（表 5-9）。这提醒我们：报告共形覆盖率时必须同时报告类别条件覆盖率，否则一个“覆盖 90%”的结论可能对高风险人群毫无意义。",
        "**代价敏感决策中，仿真得到的阈值比公式阈值更“脆”。**用 dev 集 F1 最大化选出的阈值在 r=1 时甚至使总代价比“全不干预”高 12.8%（0.1284 对 0.1138）；"
        "而解析的贝叶斯阈值 1/(1+r) 在全部 5 个代价比下都不劣于经验阈值，在 r=10 时把总代价从“全不干预”的 1.138 降到 0.741（表 5-8）。如果代价比可以估计，"
        "直接用 1/(1+r) 并对其做敏感性分析，比在单次交叉验证中“挑一个最好看”的阈值更可取。",
        "**“树模型天然抗缺失”在真实缺失模式上要打折扣。**在随机注入缺失的扰动实验（表 5-18）中，CatBoost 在 10%–50% 的缺失率下 ROC-AUC "
        "下降幅度全部大于逻辑回归（50% 缺失时 0.543 对 0.595）。一个合理的解释是：训练时缺失本身带有信息（例如 medical_specialty 缺失对应特定科室/年代），"
        "模型学会了利用“缺省类别”，一旦缺失被随机改写，这套依赖反而成了伤害；LR 的均值/众数插补则对随机缺失更鲁棒。这并不意味着应改用 LR，"
        "而是意味着部署时若缺失机制与训练不同，必须重新校准或重新训练。",
    ], size=11)

    add_heading(doc, "6.3　局限性", 2)
    add_para(doc, "如实列出以下局限，其中前四条是数据与标签层面的，后四条是方法层面的：")
    add_bullets(doc, [
        "**数据年代与地域局限。**数据来自 1999–2008 年美国 130 家医院，ICD 编码体系（ICD-9）、用药与检查习惯、出院去向代码与当今（尤其是国内）医院差异巨大；"
        "本研究没有外部数据，无法评估时间或地域上的迁移性能。任何“0.68 的 AUC”只在同分布测试折上成立。",
        "**标签定义的妥协。**标签“30 天内再入院”由 UCI 的 READMITTED 字段给出，其中“>30”与“NO”都被视为负类；这意味着 31–180 天再入院的患者"
        "与真正不再入院的患者被同等对待，标签噪声不可忽略。更严谨的做法是把出院到再入院的时间间隔作为生存时间做竞争风险或 Cox 类建模，"
        "但这需要重新从原始数据推导时间戳，而 UCI 版本不提供日期。",
        "**缺少关键临床变量。**数据中没有生命体征、实验室结果（除 3 个检验计数与 lab_test_pattern 外）、用药剂量与依从性、社会支持与随访计划；"
        "这些变量恰是临床上估计再入院风险的核心。本研究能做的只是在这份“行政摘要”之上逼近它的信息上限。",
        "**流程性特征的主导地位。**SHAP 与消融都显示 discharge_disposition_id 与 payer_code / medical_specialty 的缺失指示承担了很大权重。"
        "这些变量部分是“病情严重度”的代理，部分则是“行政流程”的代理。本研究没有做“剔除流程变量后的性能”这一稳健性检验（已列入 6.4 节）。",
        "**选择偏差与调参协议不完全对称。**最终模型按“dev 交叉验证 PR-AUC 最高”从 6 个模型中选定，这一选择是在同一折上比较 8 个候选（含调参后的模型）后作出的，"
        "存在赢者诅咒；而 Optuna 只在 dev 折内做交叉验证，模型选择与超参搜索共享了同一数据，未做嵌套交叉验证（nested CV）。"
        "因此测试折上的 0.6799 可能对真实泛化性能略偏乐观（尽管我们另外报告了调参模型在测试折的结果，两者差距 ≤0.004）。",
        "**CatBoost 未调参、其余模型未充分调参。**受时间限制，只对 LightGBM 与 XGBoost 做了 Optuna 搜索（40/25 轮，且搜索空间与轮数是人为设定）；"
        "CatBoost 使用的是默认超参（除迭代数/早停外），RF 与 MLP 也未调参。调参后的 LightGBM/XGBoost 仍未超过默认 CatBoost，"
        "提示“默认 CatBoost 强于调参后的竞品”这一结论部分可能来自 CatBoost 的先验（有序提升与类别特征处理）本身，而不只是运气。",
        "**统计不确定性的处理仍不完整。**bootstrap 置信区间按测试折记录重采样，未按患者聚类（全队列 46.0% 的住院记录来自多次住院患者——"
        "16,341 名患者有 2 次及以上住院，占 69,987 名患者的 23.3%；测试折内这一比例为 46.2%），"
        "因此区间可能略窄；McNemar 检验也只比较了单一阈值下的正确/错误，未对不同阈值做多重比较校正。公平性审计只做“测量与置信区间”，"
        "没有做任何去偏（如分组阈值、重加权或公平性约束），因此 5.11 节的组间差距是“现状描述”而非“方法比较”。",
        "**决策分析的代价参数未经实测验证。**代价比 r（FN 代价 / FP 代价）是假设值（1、2、5、10、20），未用医院真实成本数据估计；"
        "决策曲线（图 5-5）中的“模型净获益”也只是在测试折上的频率估计，未做阈值选择偏差的校正。",
    ], size=11)

    add_heading(doc, "6.4　下一步工作", 2)
    add_bullets(doc, [
        "**外部与时间验证。**用同一家医院不同年份数据或另一公开再入院数据集（如 MIMIC-IV 的 30 天再入院、或 Diabetes 130 的其它年份版本）做外部验证；"
        "若性能明显下降，再做针对性的域适配（如只保留跨院可得的字段、重新校准截距）。",
        "**把出院去向拆开。**做一组“剔除/替换流程性变量”的敏感性实验：①剔除 discharge_disposition_id；②剔除所有缺失指示特征；③只保留临床字段"
        "（诊断章节、住院次数、住院天数、检验计数等）。比较三组模型在同一阈值口径下的增益与公平性差距，从而区分“临床风险”与“行政流程”各自贡献。",
        "**生存/竞争风险视角。**把“出院到再入院的天数”作为时间变量，采用离散时间生存模型（如 LightGBM 的 objective=survival:cox 或 Poisson 损失）"
        "输出 30 天累积再入院风险，而不是把 >30 天压成负类；同时能直接给出随时间变化的校准曲线。",
        "**嵌套交叉验证与学习曲线。**用 nested CV 重新估计模型选择与调参的乐观偏差，并画出“训练样本量-性能”学习曲线，判断继续收集数据是否还有收益。",
        "**公平性纠正的代价评估。**在 5.11 节审计的基础上尝试分组阈值或 equalized-odds 后处理，并在同一代价敏感框架下比较“纠正公平性”带来的总代价变化，"
        "给出显式的权衡曲线，而不是只报告差距。",
        "**交互式可解释报告。**把 SHAP 瀑布图与共形集合、三区制分诊输出整合成给个案管理师的一页摘要，在小规模前瞻性研究里评估其可用性（可用性而非性能）。",
    ], size=11)


# ---------------------------------------------------------------------------
# 第 7 章
# ---------------------------------------------------------------------------
def chapter7(doc, c):
    page_break(doc)
    add_heading(doc, "7　结论", 1)
    add_para(doc,
             "本文以 UCI “Diabetes 130-US hospitals (1999–2008)”数据集为对象，完成了一个从数据审计到可信决策分析的端到端机器学习项目，"
             "所有数字均来自 results/tables/ 下保存的真实运行结果，所有图与表的生成代码与结果文件一并公开发布。主要结论如下：")
    add_bullets(doc, [
        "**数据层。**原始 101,766 条住院记录经重复、常量列、死亡/临终关怀出院等临床排除后得到 99,340 条分析样本（69,987 名患者，"
        "阳性率 11.39%），按患者分组做 5 折划分：折 0 为测试折（19,919 条），其余四折（19,917/19,706/19,942/19,856 条）"
        "在协议 A 中作为 dev 做 4 折交叉验证，在协议 B 中折 1 为校准折、折 2–4 为训练折。"
        "数据质量审计发现缺失并非随机（payer_code、medical_specialty 的缺失与科室/年代相关）、部分字段缺失编码为“None”而非空值、"
        "以及数百个原始诊断码需要做 ICD-9-CM 章节映射。划分与全部预处理均严格在折内拟合，不存在特征泄漏。",
        "**方法层。**建立了统一的评价协议（协议 A 的 4 折 dev 交叉验证 + 测试折；协议 B 的固定训练/校准/测试划分），实现了 6 类候选模型"
        "（逻辑回归、随机森林、LightGBM、XGBoost、CatBoost、MLP）与 2 条规则基线，围绕“特征集（4 级消融）—不平衡处理（类别权重与两种欠采样）—超参（Optuna）—"
        "概率校准（Platt/等温）—代价敏感阈值—共形预测—选择性转介—可解释性（SHAP/排列重要性）—公平性审计—统计检验与稳健性（缺失注入/年龄迁移/单次住院）”"
        "十个环节设计了相互衔接、可复核的实验。",
        f"**分析层与验证层。**最终 CatBoost 在测试折上 ROC-AUC {c.f(c.bench.loc['catboost','test_roc_auc'])}（bootstrap 95% CI "
        f"[{c.f(c.bootstrap.loc['roc_auc','ci_lo'])}, {c.f(c.bootstrap.loc['roc_auc','ci_hi'])}]）、PR-AUC {c.f(c.bench.loc['catboost','test_pr_auc'])}"
        f"（[{c.f(c.bootstrap.loc['pr_auc','ci_lo'])}, {c.f(c.bootstrap.loc['pr_auc','ci_hi'])}]）、Brier {c.f(c.bench.loc['catboost','test_brier'])}、"
        f"ECE {c.f(c.bench.loc['catboost','test_ece'])}，在 dev 调出的阈值 0.133 下 F1 {c.f(c.bench.loc['catboost','f1_at_thr'])}、召回 {c.f(c.bench.loc['catboost','recall_at_thr'])}；"
        "相对 5 个单一模型的基线其 PR-AUC 提升均显著（配对 bootstrap CI 不含 0），但对 LightGBM 的 ROC-AUC 差异不显著；"
        "患者级泄漏对照、消融、校准、调参等实验如实报告了阴性结果。",
        "**可信决策层。**① 原生概率已良好校准，事后校准无增益；② 代价敏感分析按正确口径重算后，r=10 时模型较“全部不干预”总代价下降 34.9%，"
        "贝叶斯阈值 1/(1+r) 在所有 r 下均不劣于经验阈值；③ 边际共形在 11% 正类下正类条件覆盖仅 0.127，Mondrian 类条件共形修复了覆盖率，"
        "但 α=0.10 时 66% 的样本落入模糊集合——这是该数据信号强度的诚实体现；④ 有限复核容量下的三区制分诊可把人工复核量从 100% 压到约 30% 且保留绝大多数真阳性；"
        "⑤ SHAP 与排列重要性一致（ρ=0.725），出院去向、既往住院占比与次数主导预测，提示特征中含大量“流程代理”；"
        "⑥ 亚组公平性审计发现种族/年龄/性别在 FPR 与选择率上存在 3–13 个百分点的差距（bootstrap CI 多不含 0），仅作审计、未做纠正。",
        "**实践建议。**在现有公开字段下，30 天再入院的判别能力上限约为 ROC-AUC 0.68 / PR-AUC 0.24，模型输出适合用于“风险排序与有限资源分配”"
        "（如把前 10%–20% 的高风险患者交给个案管理师），**不适合**直接用于对个体做“是否会被再入院”的二元断言；若要落地，"
        "必须补充生命体征、实验室与外院随访数据，并完成外部验证、流程变量敏感性分析与公平性纠正的代价评估。",
    ], size=11)


# ---------------------------------------------------------------------------
# 参考文献
# ---------------------------------------------------------------------------
def references(doc):
    page_break(doc)
    add_heading(doc, "参考文献", 1)
    refs = [
        "[1] Strack B, DeShazo J P, Gennings C, et al. Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records[J]. BioMed Research International, 2014, 2014: 781670.",
        "[2] Centers for Medicare & Medicaid Services. Hospital Readmissions Reduction Program (HRRP)[EB/OL]. https://www.cms.gov/medicare/payment/prospective-payment-systems/acute-inpatient-pps/hospital-readmissions-reduction-program-hrrp.",
        "[3] Van Calster B, McLernon D J, van Smeden M, et al. Calibration: the Achilles heel of predictive analytics[J]. BMC Medicine, 2019, 17: 230.",
        "[4] Murphy A H. A new vector partition of the probability score[J]. Journal of Applied Meteorology, 1973, 12(4): 595–600.",
        "[5] Niculescu-Mizil A, Caruana R. Predicting good probabilities with supervised learning[C]//Proceedings of the 22nd International Conference on Machine Learning (ICML). 2005: 625–632.",
        "[6] Platt J. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods[M]//Advances in Large Margin Classifiers. MIT Press, 1999: 61–74.",
        "[7] Zadrozny B, Elkan C. Transforming classifier scores into accurate multiclass probability estimates[C]//Proceedings of the 8th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD). 2002: 694–699.",
        "[8] Vovk V, Gammerman A, Shafer G. Algorithmic Learning in a Random World[M]. New York: Springer, 2005.",
        "[9] Lei J, G'Sell M, Rinaldo A, et al. Distribution-free predictive inference for regression[J]. Journal of the American Statistical Association, 2018, 113(523): 1094–1111.",
        "[10] Angelopoulos A N, Bates S. A gentle introduction to conformal prediction and distribution-free uncertainty quantification[J]. arXiv preprint arXiv:2107.07511, 2021.",
        "[11] Romano Y, Sesia M, Candès E J. Classification with valid and adaptive coverage[C]//Advances in Neural Information Processing Systems (NeurIPS). 2020.",
        "[12] Vickers A J, Elkin E B. Decision curve analysis: a novel method for evaluating prediction models[J]. Medical Decision Making, 2006, 26(6): 565–574.",
        "[13] Elkan C. The foundations of cost-sensitive learning[C]//Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI). 2001: 973–978.",
        "[14] Lundberg S M, Lee S I. A unified approach to interpreting model predictions[C]//Advances in Neural Information Processing Systems (NeurIPS). 2017.",
        "[15] Lundberg S M, Erion G, Chen H, et al. From local explanations to global understanding with explainable AI for trees[J]. Nature Machine Intelligence, 2020, 2(1): 56–67.",
        "[16] Breiman L. Random forests[J]. Machine Learning, 2001, 45(1): 5–32.",
        "[17] Ke G, Meng Q, Finley T, et al. LightGBM: A highly efficient gradient boosting decision tree[C]//Advances in Neural Information Processing Systems (NeurIPS). 2017.",
        "[18] Chen T, Guestrin C. XGBoost: A scalable tree boosting system[C]//Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD). 2016: 785–794.",
        "[19] Prokhorenkova L, Gusev G, Vorobev A, et al. CatBoost: unbiased boosting with categorical features[C]//Advances in Neural Information Processing Systems (NeurIPS). 2018.",
        "[20] Akiba T, Sano S, Yanase T, et al. Optuna: A next-generation hyperparameter optimization framework[C]//Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD). 2019: 2623–2631.",
        "[21] Chouldechova A. Fair prediction with disparate impact: a study of bias in recidivism prediction instruments[J]. Big Data, 2017, 5(2): 153–163.",
        "[22] Hardt M, Price E, Srebro N. Equality of opportunity in supervised learning[C]//Advances in Neural Information Processing Systems (NeurIPS). 2016.",
        "[23] Obermeyer Z, Powers B, Vogeli C, et al. Dissecting racial bias in an algorithm used to manage the health of populations[J]. Science, 2019, 366(6464): 447–453.",
        "[24] Dietterich T G. Approximate statistical tests for comparing supervised classification learning algorithms[J]. Neural Computation, 1998, 10(7): 1895–1923.",
        "[25] Efron B, Tibshirani R J. An Introduction to the Bootstrap[M]. New York: Chapman & Hall, 1993.",
        "[26] Kaufman S, Rosset S, Perlich C, et al. Leakage in data mining: formulation, detection, and avoidance[J]. ACM Transactions on Knowledge Discovery from Data (TKDD), 2012, 6(4): 1–21.",
        "[27] Davis J, Goadrich M. The relationship between Precision-Recall and ROC curves[C]//Proceedings of the 23rd International Conference on Machine Learning (ICML). 2006: 233–240.",
        "[28] Grinsztajn L, Oyallon E, Varoquaux G. Why do tree-based models still outperform deep learning on typical tabular data?[C]//NeurIPS Datasets and Benchmarks Track. 2022.",
        "[29] Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: machine learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825–2830.",
    ]
    for r in refs:
        p = add_para(doc, r, indent=False, size=10.5, align="left", line_spacing=1.25, space_after=3)
        p.paragraph_format.left_indent = Pt(24)
        p.paragraph_format.first_line_indent = Pt(-24)


# ---------------------------------------------------------------------------
# 附录
# ---------------------------------------------------------------------------
def appendix(doc, c):
    page_break(doc)
    add_heading(doc, "附录 A　代码仓库、复现指南与运行时间", 1)
    add_para(doc,
             "全部代码、数据下载脚本、结果表（results/tables）、图（results/figures）与本报告的生成脚本均已公开在 GitHub 仓库：")
    add_para(doc, f"　　{c.repo_url}", indent=False, size=11, align="left", bold=True)
    add_para(doc,
             "仓库结构：data/raw/ 存放 UCI 原始 CSV（由 src/download_data.py 自动下载并校验 SHA256，不随仓库提交）；src/ 为全部实验代码；"
             "scripts/ 为入口脚本；results/ 为全部运行产物；report/ 为报告生成代码（python-docx）。复现步骤：")
    add_bullets(doc, [
        "① 安装依赖：pip install -r requirements.txt（Python 3.12；scikit-learn 1.10、LightGBM 4.7、XGBoost 3.4.1、CatBoost 1.2.10、"
        "SHAP 0.54.1、Optuna 5.1.0、statsmodels 0.15.0、numpy 2.5.4、pandas 3.1.0、matplotlib 3.11.2）。",
        "② 快速验证：python scripts/smoke_models.py（几十秒，确认依赖与数据可读）。",
        "③ 全流程：python scripts/run_all.py 会依次执行下载、审计、预处理、基准、调参、消融、泄漏对照、不平衡、"
        "可信分析、代价敏感、可解释、公平性、稳健性与绘图（单机约 40–60 分钟，其中 CatBoost 各折训练约 13 分钟、Optuna 调参约 13 分钟；"
        "本机为 i9-14900HX 32 线程 CPU / 16 GB 内存，未使用 GPU，其他机器耗时会有差异）。"
        "python scripts/run_all.py --quick 跳过基准与调参两个最耗时阶段，仅重跑其余实验（数分钟）。",
        "④ 重绘单张图：python src/make_figures.py；重算调参图：python src/make_tuning_figure.py；重新生成本报告：python report/build_report.py。",
        "⑤ 所有实验固定 RANDOM_STATE=42，所有交叉验证折、阈值、bootstrap 重采样均可由该种子复现。",
    ], size=10.5)

    rows = [("文件", "大小（bytes）", "SHA256（前 16 位）", "行数", "说明")]
    rows.append(("diabetic_data.csv", "19,159,383", "0689e7ec031237dc", "101,766", "主表：住院记录"))
    rows.append(("IDs_mapping.csv", "2,547", "f1bb82b471cb3464", "—", "admission_type / discharge_disposition / admission_source 的 ID→文本映射"))
    add_table(doc, rows, "表 A-1　原始数据文件与校验值", col_widths=[2.3, 1.5, 2.5, 1.3, 5.4], font_size=8.5, first_col_left=True,
              note="注：完整 SHA256 记录于 README.md 与 results/tables/audit_summary.json；原始文件不入库，由脚本下载后校验。")

    # ----------------------------------------------------------------- B
    page_break(doc)
    add_heading(doc, "附录 B　Optuna 超参数搜索结果", 1)
    lp = c.tuning_lgbm["best_params"]
    xp = c.tuning_xgb["best_params"]
    keys = [
        ("n_estimators", "树的数量", "n_estimators"),
        ("learning_rate", "学习率", "learning_rate"),
        ("num_leaves", "叶子数（LGBM）", None),
        ("max_depth", "最大深度（XGB）", "max_depth"),
        ("min_child_samples", "叶最小样本（LGBM）", None),
        ("min_child_weight", "叶最小权重和（XGB）", None),
        ("subsample", "行采样比例", "subsample"),
        ("colsample_bytree", "列采样比例", "colsample_bytree"),
        ("reg_lambda", "L2 正则", "reg_lambda"),
        ("reg_alpha", "L1 正则", "reg_alpha"),
        ("min_split_gain", "最小分裂增益（LGBM）", None),
        ("gamma", "最小分裂损失下降（XGB）", None),
    ]
    rows = [("参数", "含义", "LightGBM 最优值", "XGBoost 最优值")]
    for lk, cn, xk in keys:
        lv = lp.get(lk, "—")
        xv = xp.get(xk) if xk else "—"
        if isinstance(lv, float):
            lv = f"{lv:.4g}"
        if isinstance(xv, float):
            xv = f"{xv:.4g}"
        rows.append((lk, cn, str(lv), str(xv)))
    add_table(doc, rows, "表 B-1　Optuna 搜索得到的最优超参数（目标：dev 4 折交叉验证 PR-AUC）",
              col_widths=[2.5, 3.6, 2.1, 2.1], font_size=8.5, first_col_left=True,
              note=f"注：LightGBM 共 {c.tuning_lgbm['n_trials']} 轮（{c.tuning_lgbm['best_cv_pr_auc']:.4f}，耗时 511 s），"
                   f"XGBoost 共 {c.tuning_xgb['n_trials']} 轮（{c.tuning_xgb['best_cv_pr_auc']:.4f}，耗时 267 s）；"
                   "搜索空间与每轮训练配置见 src/run_tuning.py，逐轮记录见 results/tables/tuning_*_trials.csv 与图 5-3。")

    # ----------------------------------------------------------------- C
    page_break(doc)
    add_heading(doc, "附录 C　最终特征集（S4_full，49 个特征）清单", 1)
    add_para(doc,
             "最终模型使用 49 个特征：32 个数值特征（8 个原始数值 + 11 个住院利用率/复杂度特征 + 3 个 ICD-9 章节展开 + 10 个 MED 分组计数）"
             "与 17 个类别特征（13 个原始类别 + 3 个诊断章节类别 + 1 个 lab_test_pattern 类别）。下表按 SHAP 全局重要性排名（表 5-12）列出全部特征：",
             size=10.5)
    sh = c.shap.sort_values("rank_shap").reset_index(drop=True)
    half = (len(sh) + 1) // 2
    rows = [("排名", "特征（代码）", "中文含义", "排名", "特征（代码）", "中文含义")]
    for i in range(half):
        l = sh.iloc[i]
        lr = (str(int(l["rank_shap"])), str(l["feature"]), str(l["feature_cn"]))
        if i + half < len(sh):
            r = sh.iloc[i + half]
            rr = (str(int(r["rank_shap"])), str(r["feature"]), str(r["feature_cn"]))
        else:
            rr = ("", "", "")
        rows.append(lr + rr)
    add_table(doc, rows, "表 C-1　最终特征清单（按 SHAP 排名排列，左右两栏各 25/24 个）",
              col_widths=[0.6, 2.55, 1.75, 0.6, 2.55, 1.75], font_size=7.2, first_col_left=False,
              note="注：特征工程定义见 2.4 节与 src/preprocessing.py；数值特征 32 个、类别特征 17 个，合计 49 个。"
                   "“Missing”为类别缺失指示类，“No”为无该检验/用药的合并类别。")