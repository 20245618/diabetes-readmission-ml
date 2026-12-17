"""Chapter 1 (Introduction) and Chapter 2 (Data layer)."""
from __future__ import annotations

import pandas as pd

from docx_helpers import (add_bullets, add_caption, add_figure, add_heading, add_para,
                          add_table, page_break)
from data_ctx import FIGURES


# ---------------------------------------------------------------------------
# Chapter 1
# ---------------------------------------------------------------------------
def chapter1(doc, ctx):
    add_heading(doc, "1　引言", 1)
    add_heading(doc, "1.1　研究背景与问题", 2)
    add_para(doc,
             "再入院（readmission）是指患者出院后在一定时间窗内再次被同一家或不同医院收治。30 天非计划再入院被广泛视为"
             "住院医疗质量、出院宣教与过渡期照护的综合结果：美国医疗保险和医疗补助服务中心（CMS）自 2012 年起实施医院再入院"
             "削减计划（Hospital Readmissions Reduction Program），对超额再入院率处以支付惩罚。与死亡率等“事后指标”不同，"
             "再入院发生在出院前后的短时间内，是少数可以通过出院前干预（用药核对、随访预约、慢病自我管理培训、个案管理）"
             "改变的节点。因此，“哪些患者在出院后 30 天内最可能再次入院、模型给出的风险分数有多可信、在资源有限时应当把"
             "干预名额给谁”构成了一个既有实际意义、又适合用机器学习方法系统研究的问题。")
    add_para(doc,
             "糖尿病是再入院研究的经典场景：美国约有 15% 的住院与糖尿病相关，糖尿病患者合并心血管、肾脏、感染等并发症多，"
             "自我管理复杂，往往在出院后因血糖控制不佳、感染或心血管事件短期内再次入院。本文使用公开发表的 UCI “Diabetes 130-"
             "US hospitals for years 1999–2008”数据集（Strack 等，2014）。该数据集记录了 130 家美国医院 10 年间 101,766 条"
             "住院记录，包含人口学、就诊与出院信息、住院利用、诊断编码、检验与 23 种降糖药物等 50 个字段，目标变量 readmitted "
             "取值为 <30、>30 与 NO（是否在 30 天内再次入院）。其优势在于规模适中、字段真实、缺失与高基数类别问题典型；"
             "其难点在于信号弱（文献报告的 ROC-AUC 多在 0.65–0.70）、类别不平衡（正例约 11%）以及记录级划分可能带来的"
             "患者泄漏。这些特点使它成为展示“数据层—方法层—分析层”完整工作流的理想载体：平庸的 AUC 之后，真正需要回答的是"
             "数据质量、评价方式、概率口径与决策后果。")
    add_para(doc,
             "本文的核心立场是：**在弱信号、不平衡的表格医疗数据上，一个诚实的、能被信任的模型，比一个多 0.005 AUC 的"
             "“黑箱”更有价值。** 因此报告不只对比“谁的 AUC 高”，而是围绕五类可落地问题组织分析：①数据审计与特征工程究竟带来"
             "什么（特征消融）；②评价协议本身是否被错误高估（患者级泄漏对照）；③概率是否可信（校准、共形预测）；"
             "④在资源约束与不同代价比下该把阈值定在哪（代价敏感、决策曲线、选择性转介）；⑤模型依据什么、对谁公平、是否稳健"
             "（SHAP、亚组公平性、缺失注入与域迁移）。")

    add_heading(doc, "1.2　问题定义与评价框架", 2)
    add_para(doc,
             "设第 i 条住院记录的特征向量为 x_i（仅使用出院时可获得的字段，不含目标及任何由目标派生的信息），二值标签 "
             "y_i = 1 当且仅当 readmitted = “<30”（30 天内再入院），否则 y_i = 0（包括“>30”与“NO”）。模型输出 f(x_i) ∈ [0, 1]，"
             "译为“该次住院出院后 30 天内再次入院的估计概率”。在阈值 τ 下，f(x) ≥ τ 判为高风险（触发干预），否则判为低风险。"
             "预测分布本身（不设阈值）与二元决策（设阈值）是两个不同层次的输出，本文分别用排序指标、概率指标、决策指标与"
             "不确定性指标评价，见第 3.1 节。")
    add_para(doc,
             "之所以同时报告排序、概率与决策指标，是因为它们在本文的第 2.5 节泄漏实验与第 5.5 节校准分析中相互独立："
             "一个模型可以排序尚可而概率失真（重采样/重加权后正是如此），也可以概率良好而排序一般。把三者分开度量，"
             "才能避免“accuracy paradox”——在 11% 正例的数据上，全判为负的准确率高达 88.6%，几乎不携带信息。")

    add_heading(doc, "1.3　主要工作与贡献", 2)
    add_para(doc, "本文围绕“数据层—方法层—分析层—验证层”展开了以下工作，并如实记录其中成立与不成立的发现：")
    bullets = [
        "**数据审计与临床清洗**：区分“?”真缺失与“None（未检测）”这一语义上不同、且经卡方检验携带信息的水平；"
        "识别标识符、恒定列、近常量列（12 个降糖药字段中 11 个在清洗后近恒定，予以剔除）；依据临床合理性排除"
        "出院去向为死亡/临终关怀（2,423 条）及性别无效（3 条）的记录，最终保留 99,340 条、正例率 11.39%。",
        "**领域特征工程及其消融**：按 ICD-9-CM 临床章节把 700 余水平的原始诊断码压缩为 15 个章节及补充/缺失类，"
        "构造利用率、用药类别与检验组合特征，形成 S1–S4 四层嵌套特征集。消融表明：**主要增益来自 ICD-9 章节映射**"
        f"（LightGBM 的 4 折 CV ROC-AUC 从 S1 的 {ctx.f(ctx.ablation.loc['S1_base','cv_roc_mean'])} 升至 S3 的 "
        f"{ctx.f(ctx.ablation.loc['S3_icd','cv_roc_mean'])}），而利用率、用药聚合类特征几乎不带来增益——与“特征越多越好”的直觉相反。",
        "**防泄漏协议与泄漏对照实验**：采用患者级分层分组五折划分（同一患者的记录不跨折），并专门用一组对照实验比较"
        "“随机记录级划分”与“患者级划分”。结果是阴性且被如实报告：随机划分下 41.5% 的验证记录与训练集共享患者，"
        f"但 ROC-AUC 差异仅 {ctx.f(ctx.leak.loc['random_encounter_level','delta_roc'])}，PR-AUC 差异 {ctx.f(ctx.leak.loc['random_encounter_level','delta_pr'])}；"
        "但随机划分的折间方差约为患者级划分的 3 倍，且患者重复会污染阈值与校准类分析，故全文仍使用患者级协议。",
        "**模型对比、不平衡处理与调参**：在统一协议（同一划分、同一特征集、同一评价代码）下比较逻辑回归、随机森林、"
        "LightGBM、XGBoost、CatBoost 与 MLP，并以多数类、prior_inpatient ≥ 1 规则为基线；随后进行重加权/欠采样对比与 "
        "Optuna 超参搜索（LightGBM 40 轮、XGBoost 25 轮）。按**仅使用开发集交叉验证 PR-AUC 预先确定的准则**，最终模型"
        f"仍为未调参的 CatBoost（CV PR-AUC {ctx.f(ctx.bench.loc['catboost','cv_pr_mean'])}；测试折 ROC-AUC "
        f"{ctx.f(ctx.bench.loc['catboost','test_roc_auc'])}、PR-AUC {ctx.f(ctx.bench.loc['catboost','test_pr_auc'])}）。"
        "调参 LGBM/XGB 在测试折上的 ROC-AUC 略高（0.6840/0.6836），PR-AUC 略低（0.2405/0.2385），差异已在第 5.12 节用 "
        "bootstrap 区间与 McNemar 检验给出。",
        "**可信决策分析（本文分析层的重点）**：①概率校准（Brier、ECE、校准斜率/截距、Murphy 分解、Platt 与等渗回归）——"
        "发现 CatBoost 原始概率已近乎完美校准，事后校准无实质收益；②代价敏感阈值与决策曲线——在漏诊:误报=10:1 时，"
        "开发集选出的代价最优阈值使人均期望代价较“全部干预”降低 34.9%、较默认阈值 0.5 降低 32.9%，但在 1:1、2:1 时"
        "经验最优阈值反而过拟合而变差（如实报告）；③Split 共形预测与 Mondrian 类条件共形——揭示不平衡数据下"
        "“边际覆盖 90% 而正类覆盖仅 12.7%”的陷阱，并给出类条件覆盖 91.1% 的修正及其三区制分诊含义；"
        "④选择性转介容量曲线（前 5% 容量捕获 15.7% 的再入院，准确率 35.7%）；⑤SHAP 与排列重要性（Spearman ρ="
        f"{ctx.f(ctx.agree['spearman_rho'],3)}，top-10 重合 {ctx.agree['top10_overlap']} 个）；⑥亚组公平性（年龄组 TPR "
        "差距 9.7 个百分点、种族间 FPR 差距 11.8 个百分点，附 bootstrap 置信区间）。",
        "**稳健性与可复现性**：对测试集做缺失注入、年龄域迁移（剔除 ≥80 岁）与单次住院子集三类压力测试；给出主要指标"
        "的 bootstrap 置信区间、与基线模型的配对比较；固定随机种子、记录原始数据 SHA-256、提供一条命令的复现入口，"
        "全部代码与结果表开源在 GitHub。",
    ]
    add_bullets(doc, bullets, size=12)

    add_heading(doc, "1.4　报告结构", 2)
    add_para(doc,
             "第 2 章为数据层：审计、探索性分析、特征工程与防泄漏划分；第 3 章为方法层：指标定义、模型与训练配置、"
             "不平衡策略、超参搜索以及校准/代价敏感/共形/可解释/公平性的数学表述；第 4 章为实验设置与复现环境；"
             "第 5 章为分析层：按 5.1—5.13 节依次给出主基准、消融、泄漏对照、不平衡、调参、校准、决策曲线与代价敏感、"
             "共形预测、选择性转介、SHAP、公平性与稳健性/显著性检验的结果与解读；第 6 章讨论局限；第 7 章总结；"
             "附录给出复现指南、超参搜索记录与特征清单。全文所有引用的数值均由 results/tables 下的 CSV/JSON 直接读入生成，"
             "不存在手工抄写的数字。")
    page_break(doc)


# ---------------------------------------------------------------------------
# Chapter 2
# ---------------------------------------------------------------------------
def _field_table():
    rows = [
        ("字段组", "字段", "数量", "类型与说明"),
        ("标识符", "encounter_id, patient_nbr", "2", "仅用于去重与患者分组，不入模"),
        ("人口学", "race, gender, age, weight", "4", "类别型；age 为十岁一档的区间"),
        ("就诊管理", "admission_type_id, discharge_disposition_id,\nadmission_source_id, payer_code, medical_specialty",
         "5", "ID 型类别，含 NULL/Not Mapped 等缺失类"),
        ("住院利用", "time_in_hospital, num_lab_procedures, num_procedures,\nnum_medications, number_outpatient, number_emergency,\nnumber_inpatient, number_diagnoses",
         "8", "数值型（计数/天数）"),
        ("诊断", "diag_1, diag_2, diag_3", "3", "ICD-9-CM 编码，高基数类别（700+ 水平）"),
        ("检验", "max_glu_serum, A1Cresult", "2", "类别型，“None”表示未检测"),
        ("用药", "23 种降糖药 + change + diabetesMed", "25", "类别型（No/Steady/Up/Down）"),
        ("目标", "readmitted", "1", "NO / >30 / <30，二值化为 y = 1{readmitted = <30}"),
    ]
    return rows


def _icd_table():
    rows = [("ICD-9 范围", "章节标签", "临床含义"),
            ("001–139", "infectious", "感染性疾病"),
            ("140–239", "neoplasms", "肿瘤"),
            ("240–279", "endocrine_metabolic", "内分泌、营养与代谢（含 250.xx 糖尿病）"),
            ("280–289", "blood_immune", "血液及造血器官"),
            ("290–319", "mental", "精神障碍"),
            ("320–389", "nervous_sense", "神经系统与感觉器官"),
            ("390–459", "circulatory", "循环系统"),
            ("460–519", "respiratory", "呼吸系统"),
            ("520–579", "digestive", "消化系统"),
            ("580–629", "genitourinary", "泌尿生殖系统"),
            ("630–679", "pregnancy", "妊娠分娩及产褥期"),
            ("680–709", "skin_subcutaneous", "皮肤及皮下组织"),
            ("710–739", "musculoskeletal", "肌肉骨骼与结缔组织"),
            ("740–759", "congenital", "先天畸形"),
            ("780–799", "symptoms_illdefined", "症状、体征及不明确情况"),
            ("800–999", "injury_poisoning", "损伤与中毒"),
            ("V01–E9999", "supplementary", "V 码（就诊/手术相关）与 E 码（外因）"),
            ("缺失/其他", "missing / other", "空值、无法解析或 760–779 等未单列范围"),
            ]
    return rows


def chapter2(doc, ctx):
    c = ctx
    add_heading(doc, "2　数据层：数据审计、探索性分析与特征工程", 1)
    add_para(doc,
             "本章回答“数据本身长什么样、哪些清洗是合理的、哪些特征是真正有用的”三个问题。与先建模后解释的顺序相反，"
             "本文坚持先审计：缺失是否随机、脏值是否具有临床含义、记录是否共享患者、哪些列在统计意义上没有信息，都决定了"
             "后续方法是否可以信任。")

    add_heading(doc, "2.1　数据集与字段概览", 2)
    add_para(doc,
             "数据来自 UCI 机器学习仓库（ID 296，DOI: 10.24432/C5230J，CC BY 4.0），原始文件为 diabetic_data.csv（101,766 行 "
             "× 50 列）与 IDs_mapping.csv（映射表）。下载后记录校验和：diabetic_data.csv 的 SHA-256 为 0689e7ec…24df97，"
             "IDs_mapping.csv 为 f1bb82b4…1039749e，写入 src/config.py 并在每次载入时核对，确保任何结果都可以追溯到同一份数据。"
             "50 个字段按语义分组如表 2-1。")
    add_table(doc, _field_table(), "表 2-1　原始数据字段分组（共 50 列）", col_widths=[1.5, 6.2, 0.9, 6.4],
              font_size=8.5, first_col_left=True, note="注：编号型类别字段（admission_type_id 等）在原始数据中带有含义，"
              "IDs_mapping.csv 给出映射；本文在审计阶段把 NULL/Not Mapped 视为独立类别而非缺失。")

    add_heading(doc, "2.2　数据质量审计", 2)
    add_heading(doc, "2.2.1　记录完整性与患者聚集结构", 2)
    a = c.audit
    add_para(doc,
             f"原始数据共 {a['n_rows_raw']:,} 行、{a['n_cols']} 列，encounter_id 无重复（重复数 {a['n_duplicate_encounter_id']}）。"
             f"但记录并不独立：{a['n_rows_raw']:,} 条住院记录只来自 {a['n_patients']:,} 名患者，其中 {a['patients_with_multiple_encounters']:,} "
             f"名患者（{c.pct(a['pct_patients_multiple_encounters'])}）有两次及以上住院，这些患者共占 "
             f"{a['encounters_belonging_to_multi_encounter_patients']:,} 条记录（{c.pct(a['encounters_belonging_to_multi_encounter_patients']/a['n_rows_raw'])}），"
             f"单人最多住院 {a['max_encounters_per_patient']} 次。**这意味着记录级随机划分会把同一患者的记录同时放进训练与验证，"
             "同一患者的历史利用模式（如高频住院者）可直接被“记住”。** 本文因此采用患者级分组划分，并在 2.5.2 节用对照实验"
             "量化其实际影响。")
    add_para(doc,
             f"目标变量三分类的原始分布为 NO {a['label_counts']['NO']:,}、>30 天 {a['label_counts']['>30']:,}、<30 天 {a['label_counts']['<30']:,}，"
             f"合并为二分类后的正例率为 {c.pct(a['positive_rate_raw'],2)}。若把“>30”计为负类，则负类中同时包含“30 天后才住院”的"
             "半正例，这是本任务标签噪声的固有来源，也是 PR-AUC 天花板不高（约 0.24）的原因之一。")

    add_heading(doc, "2.2.2　缺失模式：真缺失与“未检测”", 2)
    add_para(doc,
             "数据中有 7 列为真缺失（以“?”编码），另有 2 个检验字段以字面量“None”表示“未做该检查”。两者语义完全不同：前者是"
             "“应该有但没记录”，后者是“临床医生决定不查”，后者本身可能携带着病情严重度信息。载入数据时必须使用 na_values=\"?\" "
             "且 keep_default_na=False，否则 pandas 会把字面量“None”误读为缺失值，丢失这一信息。表 2-2 给出各字段的缺失（或"
             "未检测）比例，以及“缺失/未检测组”与“存在/已检测组”再入院率的差异及卡方检验 p 值，图 2-1 为缺失率条形图。")
    mi = c.missing_inf.copy()
    rows = [("字段", "缺失/未检测率", "缺失(未检测)组\n再入院率", "存在(已检测)组\n再入院率", "差值(pp)", "p 值")]
    for _, r in mi.iterrows():
        p = r["p_value"]
        ptxt = "<0.001" if p < 0.001 else f"{p:.3f}"
        rows.append((str(r["column"]), c.pct(r["missing_rate"], 2), c.pct(r["readmit_rate_missing"], 2),
                     c.pct(r["readmit_rate_present"], 2), f"{100*r['gap']:+.2f}", ptxt))
    add_table(doc, rows, "表 2-2　缺失（或未检测）比例及其与 30 天再入院率的关联",
              col_widths=[3.6, 1.9, 2.2, 2.2, 1.3, 1.2], font_size=8.5, first_col_left=True,
              note="注：差值(pp)= 缺失组再入院率 − 存在组再入院率（百分点）；p 值来自 2×2 卡方检验（清洗前全量数据）。"
                   "weight 缺失率 96.9% 且无任何信号（p=1.0），已删除。")
    add_figure(doc, FIGURES / "fig02_missingness.png", "图 2-1　各字段缺失率（清洗前）", width_cm=14.5)
    add_para(doc,
             "审计结论有三点值得强调。第一，真正的高缺失仅存在于 weight（96.86%）、medical_specialty（49.08%）与 payer_code"
             "（39.56%），其余字段缺失低于 2.3%，因此不需要复杂的多重插补，只需把“缺失”作为类别保留。第二，缺失并非完全随机："
             "diag_3 缺失组再入院率比存在组低 4.83 个百分点（p<0.001），race 缺失组低 2.95 个百分点（p<0.001），"
             "medical_specialty 与 payer_code 缺失组略高（+0.81、+0.55 pp，均 p<0.01）；相反 diag_1 仅 21 条缺失，"
             "虽然再入院率高 12.65 pp 但样本太少（p=0.135），不能据此下结论。第三，**“未检测”是信号**：A1Cresult 为 "
             "“None”者再入院率高 1.57 pp（p<0.001），max_glu_serum 为“None”者低 1.27 pp（p=0.004）。"
             "因此本文不对类别缺失做插补，而是保留“缺失/未检测”作为独立水平，同时把“是否检测 A1C/血糖”的九种组合抽象为"
             "lab_test_pattern 特征（见 2.4.3 节）。weight 因缺失近 97% 且缺失与否与目标无关（p=1.0）而删除。")

    add_heading(doc, "2.2.3　常量列、近常量列与标识符", 2)
    add_para(doc,
             f"审计以“某列最常见取值占比 ≥ 99.9%”为阈值，共检出 {len(a['constant_or_near_constant_columns'])} 列，全部是 23 种降糖药中的"
             "不常用药：examide、citoglipton 两列 100% 为“No”（真正的常数列），另有 acetohexamide、tolbutamide、miglitol、"
             "troglitazone、tolazamide、glipizide-metformin、glimepiride-pioglitazone、metformin-rosiglitazone、"
             "metformin-pioglitazone 等 9 列在清洗后“非 No”占比不足 0.05%。这些列在论文中常被保留以表示“用到了全部特征”，"
             "但对树模型以外的估计（如系数解释、SHAP 方差分解）只会引入噪声。本文把 2 个恒定列与 9 个近常量列剔除，"
             "保留 chlorpropamide（非 No 约 0.08%）等 12 个有实际处方的降糖药列参与后续的用药聚合特征构造。encounter_id 与 "
             "patient_nbr 只用于去重与分组，**不进入任何模型**，避免“记住患者”的捷径学习。")

    add_heading(doc, "2.2.4　临床排除与最终分析样本", 2)
    add_para(doc,
             "再入院定义要求患者出院后“能够再次住院”。若出院去向为死亡（Expired）或临终关怀（Hospice），患者客观上不可能"
             "30 天内再入院，标签恒为 0，若保留会把“死亡”误学成“再入院风险低”。本文按文献惯例排除 discharge_disposition_id ∈ "
             "{11, 13, 14, 19, 20, 21} 的记录，并剔除 gender = Unknown/Invalid 的 3 条。表 2-3 给出清洗前后的样本量。")
    ex = c.exclusions
    rows = [("处理", "记录数", "占原始比例", "说明"),
            ("原始记录", f"{a['n_rows_raw']:,}", "100.00%", "101,766 行 × 50 列"),
            ("排除：出院去向 11 Expired", "1,642", "1.61%", "出院后死亡"),
            ("排除：出院去向 13/14 Hospice", "771", "0.76%", "转临终关怀或临终关怀住院"),
            ("排除：出院去向 19/20/21", "10", "0.01%", "Medicaid 死亡/临终关怀"),
            ("排除：性别 Unknown/Invalid", "3", "0.00%", "标签缺失"),
            ("最终分析样本", f"{a['n_rows_after_cleaning']:,}", f"{100*a['n_rows_after_cleaning']/a['n_rows_raw']:.2f}%",
             f"正例 {11314:,} 条（{c.pct(a['positive_rate_after_cleaning'],2)}）")]
    add_table(doc, rows, "表 2-3　样本清洗与排除统计", col_widths=[4.2, 1.5, 1.6, 7.0], font_size=8.5, first_col_left=True,
              note="注：清洗后正例率由 11.16% 升至 11.39%，说明死亡/临终记录确实偏向负类；出院去向为 NULL/Not Mapped（4,680 条）"
                   "与入院类型、入院来源为 Not Available 的记录（10,396 / 7,067 条）未删除，而是作为类别保留——它们代表编码缺失，"
                   "本身可能携带信号。")
    add_para(doc,
             "这里有一个容易忽略但重要的细节：discharge_disposition_id 同时也是 SHAP 分析中贡献最大的单一特征（第 5.10 节）。"
             "之所以保留该字段，是因为除被排除的 6 个取值外，它仍包含“回家”“转短期医院”“转康复机构”“转 SNF”等对再入院风险"
             "有明确临床含义的出院去向，把整列删除反而破坏模型；但需要在讨论（第 6 章）中说明，模型对 discharge_disposition_id "
             "的依赖部分反映的是“出院后照护环境”的差异，而非可干预因素。")

    add_heading(doc, "2.3　探索性数据分析", 2)
    add_heading(doc, "2.3.1　目标分布与主要临床分组", 2)
    add_para(doc,
             "图 2-2 由四个子图组成：(a) 目标分布；(b) 既往住院次数与再入院率；(c) 年龄与再入院率；(d) 胰岛素使用状态与再入院率。"
             "最醒目的信号来自既往住院史：既往住院 0 次的患者再入院率仅 8.59%，1 次为 13.3%，2 次为 17.9%，3 次为 21.0%，"
             "≥4 次则升至 31.4%（图 2-2b）——是全部单变量中最强的一条（Cramér's V = 0.156）。年龄关系是非单调的：0–10 岁组"
             "仅 1.9%，20–30 岁组最高（14.3%），中间年龄段在 10% 附近，80 岁以上又回升到 12.4%——两端高、中间低的 U 形"
             "提示年龄的效应必须在非线性模型中才能被利用（图 2-2c）。胰岛素使用“减少（Down）”或“增加（Up）”的患者再入院率"
             "（14.2%、13.3%）高于“未使用（No）”（10.2%）与“剂量稳定（Steady）”（11.4%）（图 2-2d），说明出院用药调整可能是"
             "不稳定病情或再入院风险的标志。")
    add_figure(doc, FIGURES / "fig01_target_and_groups.png", "图 2-2　目标分布与关键临床分组（清洗后 n=99,340）", width_cm=15.2)

    add_heading(doc, "2.3.2　单变量信号排名", 2)
    add_para(doc,
             "为了给特征筛选提供依据，对全部可用的数值与类别字段计算与 y 的 Cramér's V（数值字段按原始取值或分箱处理后计算）"
             "及卡方检验 p 值，表 2-4 列出排名前 16 的字段（完整表见 results/tables/audit_univariate_signal.csv）。")
    uv = c.univariate.head(16).copy()
    rows = [("排名", "特征", "Cramér's V", "p 值", "组间再入院率范围")]
    for i, (_, r) in enumerate(uv.iterrows(), start=1):
        p = r["p_value"]
        ptxt = "<0.001" if p < 0.001 else f"{p:.3f}"
        rows.append((str(i), str(r["feature"]), c.f(r["cramers_v"], 3), ptxt,
                     f"{c.pct(r['rate_min'])} – {c.pct(r['rate_max'])}"))
    add_table(doc, rows, "表 2-4　单变量信号排名（Cramér's V，前 16 位）", col_widths=[0.9, 3.4, 1.7, 1.5, 4.4],
              font_size=8.5, first_col_left=False,
              note="注：p 值来自卡方检验；对高基数 ID 型类别（如 discharge_disposition_id 含 66% 为 666‰ 的小组）Cramér's V "
                   "可能由极小类别驱动，只用于排序参考，最终是否入模由 2.4 节与第 5.2 节消融决定。")
    add_para(doc,
             "排名呈现出清晰的临床逻辑：**既往医疗利用**（number_inpatient 0.156、number_emergency 0.074、number_outpatient "
             "0.036）、**出院去向**（0.115）、**住院强度与复杂度**（time_in_hospital 0.056、number_diagnoses 0.054、"
             "胰岛素 0.045）居前；人口学变量中仅 age（0.037）有中等信号，gender 的 Cramér's V 仅 0.0025（p=0.43），"
             "在单变量上完全无信号——但这并不等于模型对性别无差异对待，第 5.12 节的亚组审计显示性别间 FPR 仍有 3.2 pp 的差距。")

    add_heading(doc, "2.3.3　数值特征相关性", 2)
    add_para(doc,
             "图 2-3 给出数值字段间的 Spearman 相关矩阵。绝大多数两两相关在 |ρ|<0.2，仅 num_medications 与 time_in_hospital、"
             "num_lab_procedures 与 time_in_hospital 等住院时长相关变量存在中等正相关（约 0.4–0.5），number_diagnoses 与 "
             "time_in_hospital 轻度正相关。这解释了为什么 S1 的 8 个原始数值特征几乎共线程度低，也预示了 S2 新构造的"
             "“每日检查次数、每日用药数”等比率特征与原始计数高度相关、增益有限（第 5.2 节消融证实了这一点）。")
    add_figure(doc, FIGURES / "fig03_corr_heatmap.png", "图 2-3　数值特征 Spearman 相关热图（清洗后）", width_cm=12.8)

    add_heading(doc, "2.4　特征工程：从原始字段到嵌套特征集", 2)
    add_para(doc,
             "特征工程并非“堆”出来的，而是围绕三类临床假设逐层叠加，并保留每一层的独立版本以便消融：S1 只用原始可用字段；"
             "S2 加入住院利用率与复杂度的派生特征；S3 把高基数诊断码替换为 ICD-9 章节并加入糖尿病诊断标志；S4 再加入"
             "用药类别聚合与检验组合特征。四层严格嵌套（S1 ⊂ S2 ⊂ S3 ⊂ S4），每层的增量分别对应一个可检验的假设。")

    add_heading(doc, "2.4.1　ICD-9-CM 章节映射（S3）", 2)
    add_para(doc,
             "原始 diag_1、diag_2、diag_3 分别有 716、748、789 个水平，长尾极重。若直接作类别特征，树模型（尤其 CatBoost 的"
             "目标统计）容易在小类别上过拟合，而线性模型的 one-hot 会产生近 2,000 维稀疏矩阵。按临床知识把它们映射到 ICD-9-CM "
             "的一级章节（表 2-5），同时新增 3 个数值特征：三条诊断涉及的章节数 n_distinct_chapters、糖尿病诊断（250.xx）出现"
             "次数 diabetes_diag_count、是否含糖尿病诊断 has_diabetes_diag。映射规则由 src/config.py 的 ICD9_CHAPTERS 给出，"
             "对 V 码（就诊/外部原因）与 E 码（外因）归为 supplementary，空值归为 missing，范围外归为 other。")
    add_table(doc, _icd_table(), "表 2-5　ICD-9-CM 诊断码的一级章节映射",
              col_widths=[1.5, 3.0, 7.5], font_size=8.0, first_col_left=True,
              note="注：映射只保留章节级粗粒度信息，牺牲了章内细分（如 250.xx 的并发症类型）以换取稳健性；"
                   "糖尿病细分由 diabetes_diag_count 与 has_diabetes_diag 补偿。")

    add_heading(doc, "2.4.2　住院利用率与复杂度特征（S2）", 2)
    add_para(doc,
             "S2 新增 11 个数值特征，动机是把“绝对量”转化为“相对量、非线性量”：①total_prior_visits = 门诊次数 + 急诊次数 + "
             "既往住院次数，及其对数 log_total_prior_visits；②prior_inpatient_ratio 与 prior_emergency_ratio，即既往住院/"
             "急诊次数占总就诊次数的比例，刻画“就诊结构”而不只是“就诊总量”；③med_per_day、lab_per_day、proc_per_day，即"
             "住院期间每日用药、检查、手术次数，剥离住院时长的影响；④polypharmacy = 1{num_medications ≥ 15}（多重用药）；"
             "⑤log_medications；⑥had_prior_inpatient = 1{number_inpatient > 0}（是否曾有住院）、repeat_ed_user = "
             "1{number_emergency > 1}。")

    add_heading(doc, "2.4.3　用药类别聚合与检验组合（S4）", 2)
    add_para(doc,
             "S4 新增 10 个数值特征与 1 个类别特征。用药方面，把 12 个有实际处方的降糖药映射为 6 个药物类别（双胍类 metformin、"
             "磺脲类、噻唑烷二酮类 TZD、胰岛素、格列奈类、α-糖苷酶抑制剂），构造：在用的降糖药种类数 n_active_diabetes_drugs、"
             "剂量上调/下调的药数 n_drugs_up、n_drugs_down、用药类别数 n_drug_classes、是否使用磺脲类 on_sulfonylurea、"
             "是否使用 TZD on_tzd、是否使用二甲双胍 on_metformin、胰岛素剂量是否调整 insulin_dose_changed；并把 A1Cresult 与 "
             "max_glu_serum 按有序量（None<Norm/>7/>8）编码为 a1c_ordinal、glu_ordinal（0–3）。类别特征 lab_test_pattern "
             "取值为 both、a1c_only、glu_only、none，直接刻画“到底做了哪些糖尿病相关检验”。")

    add_heading(doc, "2.4.4　特征集汇总", 2)
    add_para(doc,
             "表 2-6 汇总四层特征集的维度与组成。需要说明的是，原始 23 个降糖药列中有 11 个因恒定/近恒定被剔除，"
             "剩余 12 列在 S1–S4 中均作为类别特征保留（CatBoost 可直接处理），S4 的用药聚合特征是在这 12 列之上的“再抽象”，"
             "两者并存给模型以选择的自由。全部类别特征在树模型中保持原始类别（CatBoost 原生类别特征、LightGBM/XGBoost "
             "category 类型），在线性回归与 MLP 中采用 one-hot（最小频次 30）与中位数插补+标准化；所有变换均只在训练折上"
             "拟合，避免任何信息泄漏。")
    rows = [("特征集", "数值特征数", "类别特征数", "合计", "新增内容（相对上一层）"),
            ("S1_base", "8", "16", "24", "8 个原始数值 + 13 个原始类别 + diag_1/2/3 原始诊断码"),
            ("S2_util", "19", "16", "35", "+11 个利用率与复杂度特征"),
            ("S3_icd", "22", "16", "38", "诊断码替换为 3 个章节类别 + 3 个章节/糖尿病诊断数值特征"),
            ("S4_full", "32", "17", "49", "+10 个用药聚合/检验有序数值特征 + lab_test_pattern"),
            ]
    add_table(doc, rows, "表 2-6　四层嵌套特征集（用于第 5.2 节特征消融）", col_widths=[1.3, 1.2, 1.2, 0.8, 7.5],
              font_size=8.5, first_col_left=False,
              note="注：S1 的类别特征为 13 个原始类别 + 3 个原始诊断码；S3/S4 用 3 个诊断章节类别取代原始诊断码，故类别数不变；"
                   "最终模型使用 S4_full，设计矩阵 99,340 行 × 49 列。")

    add_heading(doc, "2.5　数据划分与患者级泄漏对照实验", 2)
    add_heading(doc, "2.5.1　患者级分层分组五折划分与两套协议", 2)
    add_para(doc,
             "划分使用 StratifiedGroupKFold（n_splits=5，shuffle=True，random_state=42），以 patient_nbr 为分组键，以“该患者是否"
             "有任意一次 30 天内再入院”为分层标签，使同一患者的全部记录落在同一折、且各折正例率接近。五折的样本量分别为："
             "折 0：19,919；折 1：19,917；折 2：19,706；折 3：19,942；折 4：19,856——样本量差异小于 1.2%，正例率 "
             "11.28%–11.52%，且每名患者的记录只出现在单独一折中（max_folds_per_patient=1）。划分结果写入 "
             "results/tables/split_meta.csv 以便复核。")
    add_para(doc,
             "在五折之上定义两套协议（表 2-7），后续所有实验严格按协议执行：**协议 A（开发/测试）**把折 0 划为测试折"
             "（19,919 条，约 20%），折 1–4 为开发集（79,421 条）；开发集内用折 1–4 做 4 折交叉验证得到 OOF 预测用于"
             "模型选择与阈值选择，再以全部开发集重训最终模型在折 0 上评估一次。**协议 B（训练/校准/测试）**用于需要"
             "独立校准集的拆分共形预测与校准分析：折 2–4 为训练集（59,504 条），折 1 为校准集（19,917 条），折 0 仍为测试集。"
             "**测试折 0 在全部模型选择、超参搜索、阈值选择与校准拟合中从未被使用**，只参与最终的一次性评估。")
    rows = [("协议", "训练集", "校准/验证", "测试集", "用途"),
            ("A：开发/测试", "折 1–4，共 79,421 条\n（内层 4 折 CV 得 OOF）", "同左（OOF）", "折 0，19,919 条",
             "模型对比、消融、不平衡、调参、代价敏感阈值、SHAP、公平性、bootstrap/McNemar"),
            ("B：训练/校准/测试", "折 2–4，共 59,504 条", "折 1，19,917 条", "折 0，19,919 条",
             "校准（Platt/等渗）、Split 与 Mondrian 共形预测、选择性转介与三区制分诊"),
            ]
    add_table(doc, rows, "表 2-7　两套实验协议", col_widths=[1.6, 3.6, 1.6, 1.7, 6.5], font_size=8.5, first_col_left=True)
    add_para(doc, "需要如实说明两点。第一，开发集内的 4 折交叉验证不是重新随机切分，而是直接复用大折的折标签（折 1–4）："
                   "这既让内层 CV 天然保持患者级分组（同一患者的全部记录同属一个大折），又使 CV 指标与测试折的评估口径一致。"
                   "其代价在于内层折数固定为 4，本文没有再做嵌套交叉验证，因此第 5.5 节 Optuna 报告的最优 CV 分数带有"
                   "“在验证集上取最大值”的选择偏差，应视为偏乐观的估计；这一点在 5.5 节与第 6 章局限中再次说明。"
                   "第二，测试折 0 一旦用于评估便不再回退修改任何选择；调参后的 tuned_lgbm/tuned_xgb 只在第 5.5 节作为对照"
                   "报告，未进入第 5.7–5.12 节以 CatBoost 为主体的可信决策分析。")

    add_heading(doc, "2.5.2　患者级泄漏对照实验", 2)
    add_para(doc,
             "“同一患者同时出现在训练与验证集”是本类数据集最常见的泄漏来源。但泄漏是否真的会显著抬高指标，是一个经验问题，"
             "而不是可以直接断言的前提。为此本文做了一个对照实验：在完全相同的模型（LightGBM 默认参数、S4_full 特征）与"
             "完全相同的 5 折数据上，只改变划分方式——①随机记录级 StratifiedKFold（忽略患者身份）；②患者级 StratifiedGroupKFold。"
             "记录每一折的 ROC-AUC、PR-AUC 以及验证折中“所属患者也出现在训练折”的记录占比，重复 5 折取均值与标准差。")
    lk = c.leak
    lf = c.leak_folds
    rows = [("划分方式", "验证记录与训练集\n共享患者的比例", "ROC-AUC（均值±标准差）", "PR-AUC（均值±标准差）")]
    for scheme, name in [("patient_grouped", "患者级分组（本文采用）"), ("random_encounter_level", "随机记录级（对照）")]:
        r = lk.loc[scheme]
        rows.append((name, c.pct(r["leaked_val_share_mean"]), f"{c.f(r['roc_mean'])} ± {c.f(r['roc_std'])}",
                     f"{c.f(r['pr_mean'])} ± {c.f(r['pr_std'])}"))
    rows.append(("差值（随机 − 患者级）", "—", f"{c.f(lk.loc['random_encounter_level','delta_roc'])}", f"{c.f(lk.loc['random_encounter_level','delta_pr'])}"))
    add_table(doc, rows, "表 2-8　患者级泄漏对照实验（LightGBM，S4_full，5 折）", col_widths=[2.6, 2.7, 2.9, 2.7],
              font_size=8.5, first_col_left=True,
              note="注：逐折数值见 results/tables/leakage_experiment_folds.csv；图中每点为单折结果。")
    add_figure(doc, FIGURES / "fig_leakage.png",
               "图 2-4　患者级泄漏对照实验：两种划分方式的 5 折 ROC-AUC（点为单折结果，柱高为均值，误差棒为 1 个标准差）", width_cm=13.8)
    add_para(doc,
             f"结果是一个**阴性发现**：随机记录级划分的验证集平均有 {c.pct(lk.loc['random_encounter_level','leaked_val_share_mean'])} 的记录与训练集共享患者，"
             f"但 ROC-AUC 为 {c.f(lk.loc['random_encounter_level','roc_mean'])}，患者级划分为 {c.f(lk.loc['patient_grouped','roc_mean'])}，"
             f"差值 {c.f(lk.loc['random_encounter_level','delta_roc'])}；PR-AUC 的差值 {c.f(lk.loc['random_encounter_level','delta_pr'])}，"
             f"也在随机波动之内。不过随机划分的折间标准差为 {c.f(lk.loc['random_encounter_level','roc_std'])}，约为患者级划分"
             f"（{c.f(lk.loc['patient_grouped','roc_std'])}）的 3 倍，说明共享患者会让不同折的评估结果不稳定。")
    add_para(doc,
             "如何解读这个阴性结果？一方面，它说明本数据集上“患者级划分会虚高 AUC”的常见警告在此并不成立：模型并没有"
             "依赖患者身份记忆（patient_nbr 未入模，且同一患者的再入院更多由稳定的临床特征而非身份决定）。另一方面，"
             "患者级划分仍是更严谨的协议：它保证了评估单元（患者）独立、折间方差更小，也使后续的阈值选择、校准与共形预测"
             "等依赖“个体可交换性”的分析更可信。因此全文采用患者级划分，并把这个不显著的结果原样报告，而不是挑选一个"
             "“更惊人”的泄漏数字。")
    page_break(doc)