"""Cover page, Chinese/English abstracts and table of contents."""
from __future__ import annotations

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

from docx_helpers import (add_caption, add_heading, add_para, add_toc, page_break,
                          set_run_font)

TITLE_CN = "基于机器学习的30天再入院风险预测：数据审计、可解释建模与不确定性决策的端到端研究"
TITLE_EN = ("End-to-End Machine Learning for 30-Day Hospital Readmission Prediction: "
            "Data Audit, Explainable Modeling and Uncertainty-Aware Decision Making")


def cover(doc, ctx):
    for _ in range(2):
        add_para(doc, "", indent=False, align="center")
    p = add_para(doc, "东北大学 · 计算机科学与工程学院", indent=False, align="center", size=14, bold=True, cn="黑体")
    add_para(doc, "机器学习课程项目报告", indent=False, align="center", size=14, bold=True, cn="黑体")
    for _ in range(3):
        add_para(doc, "", indent=False, align="center")
    add_para(doc, "基于机器学习的 30 天再入院风险预测：\n数据审计、可解释建模与不确定性决策的端到端研究",
             indent=False, align="center", size=18, bold=True, cn="黑体", line_spacing=1.35)
    add_para(doc, "", indent=False, align="center")
    add_para(doc, TITLE_EN, indent=False, align="center", size=12.5, bold=False, cn="Times New Roman",
             color=(70, 70, 70), line_spacing=1.3)
    for _ in range(5):
        add_para(doc, "", indent=False, align="center")
    for line in [
        "姓　　名：杨佳润",
        "学　　号：20245618",
        "专业班级：人工智能 2402 班",
        "学　　院：计算机科学与工程学院",
        "完成日期：2026 年 12 月",
    ]:
        add_para(doc, line, indent=False, align="center", size=14, cn="宋体", line_spacing=1.6)
    for _ in range(2):
        add_para(doc, "", indent=False, align="center")
    code_url = ctx.repo_url if getattr(ctx, "repo_url", None) else "（见文末 GitHub 链接）"
    add_para(doc, f"代码与结果开源：{code_url}", indent=False, align="center", size=10.5,
             cn="宋体", color=(90, 90, 90))


def abstract_cn(doc, ctx):
    c = ctx
    gap_age_tpr = c.gaps.query("attribute=='age' and gap=='tpr_gap'")["value"].iloc[0]
    gap_race_fpr = c.gaps.query("attribute=='race' and gap=='fpr_gap'")["value"].iloc[0]
    p = add_para(doc, "摘　要", indent=False, align="center", size=16, bold=True, cn="黑体")
    p.paragraph_format.space_after = Pt(10)
    text = (
        "30天非计划再入院是衡量医疗质量与出院管理的关键指标，也是少数可以通过出院前干预的节点。本文以 UCI "
        "“糖尿病130家美国医院再入院”数据集（101,766条住院记录、50个字段）为对象，构建了覆盖"
        "“数据层—方法层—分析层—验证层”的端到端机器学习研究。数据层：系统审计缺失（区分“?”真缺失与“None”未检测）、"
        "常量与近常量列、标识符以及出院死亡/临终关怀等不合法记录，剔除2,426条后保留99,340条住院记录（正例率11.39%）；"
        "通过缺失信息性卡方检验与单变量Cramér's V筛选信号；依据ICD-9-CM临床章节把700余水平的原始诊断码压缩为15个章节，"
        "并构造利用率、用药类别与检验组合特征，形成S1—S4四层嵌套特征集；采用患者级分层分组五折划分，并用对照实验量化"
        "患者级泄漏的实际影响（随机划分下41.5%的验证记录与训练集共享患者，但ROC-AUC差异仅−0.0002，本文如实报告这一阴性结果）。"
        "方法层：在统一协议下对比逻辑回归、随机森林、LightGBM、XGBoost、CatBoost与MLP六类模型，开展特征消融、"
        "类别不平衡策略（重加权、欠采样）与Optuna超参搜索（LightGBM 40轮、XGBoost 25轮）。最终模型CatBoost在"
        f"未参与任何选择的测试折上取得ROC-AUC {c.f(c.bench.loc['catboost','test_roc_auc'])}、PR-AUC "
        f"{c.f(c.bench.loc['catboost','test_pr_auc'])}、Brier {c.f(c.bench.loc['catboost','test_brier'])}，"
        f"优于逻辑回归（{c.f(c.bench.loc['lr','test_roc_auc'])}/{c.f(c.bench.loc['lr','test_pr_auc'])}）。"
        "分析层围绕“可信决策”展开五项实证：其一，原始CatBoost概率已近乎完美校准（ECE "
        f"{c.f(c.cal.loc['raw','ece'])}，校准斜率{c.f(c.cal.loc['raw','calibration_slope'],3)}），Platt与等渗回归等事后校准并"
        "未带来实质收益；其二，ICD-9章节映射是特征工程的主要增益来源（CV ROC-AUC由S1的"
        f"{c.f(c.ablation.loc['S1_base','cv_roc_mean'])}升至S3的{c.f(c.ablation.loc['S3_icd','cv_roc_mean'])}），"
        "而利用率与用药聚合特征贡献甚微；其三，重加权/欠采样虽提高召回，却使ECE恶化到0.29—0.34，说明“换阈值”优于“改样本分布”；"
        f"其四，在漏诊代价为误报10倍的设定下，基于开发集OOF选取的代价最优阈值较“全部不干预”和默认阈值0.5分别降低人均期望代价"
        f"{c.f(c.cost.loc[10,'saving_vs_treat_none_pct'],1)}%与{c.f(c.cost.loc[10,'saving_vs_default_05_pct'],1)}%，"
        f"较“全部干预”降低{c.f(c.cost.loc[10,'saving_vs_treat_all_pct'],1)}%，且理论贝叶斯阈值1/(1+r)在全区间不劣于经验阈值；"
        "其五，边际Split共形预测在名义覆盖率90%时对正类的条件覆盖率仅12.7%，而Mondrian类条件共形将其恢复到91.1%"
        "（平均集合大小1.66），并能导出“自动阴性—人工复核—自动阳性”的三区制分诊方案。"
        "此外，SHAP与排列重要性排名显著相关（Spearman ρ="
        f"{c.f(c.agree['spearman_rho'],3)}），亚组公平性审计发现年龄组间TPR差距{c.pct(gap_age_tpr)}、"
        f"种族间FPR差距{c.pct(gap_race_fpr)}，稳健性检验（缺失注入、年龄域迁移、单次住院子集）"
        "与假设检验（bootstrap置信区间、McNemar检验）一并给出。全部代码、数据校验和、随机种子与结果表已开源并可一键复现。"
    )
    add_para(doc, text, size=12, line_spacing=1.55)
    add_para(doc, "", indent=False)
    add_para(doc, "关键词：30天再入院；表格数据机器学习；概率校准；共形预测；代价敏感决策；SHAP；公平性审计；可复现性",
             size=12, indent=False)


def abstract_en(doc, ctx):
    p = add_para(doc, "Abstract", indent=False, align="center", size=16, bold=True, cn="Times New Roman")
    p.paragraph_format.space_after = Pt(10)
    text = (
        "Thirty-day unplanned readmission is a core quality indicator and one of the few actionable "
        "touchpoints in discharge care. Using the UCI Diabetes 130-US Hospitals dataset (101,766 encounters, "
        "50 fields), we build an end-to-end study spanning the data, method, analysis and validation layers. "
        "On the data layer we audit missingness (distinguishing true '?' missing from the 'None' = test-not-done "
        "level), constant columns, identifiers and clinically invalid records, removing 2,426 death/hospice "
        "discharges and retaining 99,340 encounters (11.39% positive); we map 700+-level ICD-9-CM diagnosis codes "
        "into 15 clinical chapters, engineer utilisation/medication features into four nested feature sets "
        "(S1-S4), and adopt a patient-grouped stratified 5-fold split together with a leakage control experiment "
        "(41.5% of validation encounters share a patient with training under random splitting, yet the ROC-AUC "
        "difference is only -0.0002, a negative result we report as found). On the method layer we compare six "
        "model families under one protocol, run feature ablations, imbalance strategies and Optuna search "
        "(40 LightGBM trials, 25 XGBoost trials). CatBoost achieves ROC-AUC 0.6799, PR-AUC 0.2416 and Brier "
        "0.0952 on the untouched test fold. The analysis layer studies trustworthy decisions: raw CatBoost is "
        "already well calibrated (ECE 0.0040); ICD-9 chapter mapping is the main source of feature-engineering "
        "gain (+0.035 CV ROC-AUC); class weighting/undersampling hurts calibration (ECE 0.29-0.34); a "
        "cost-optimal threshold at a 10:1 cost ratio reduces expected cost by 34.9% versus treat-none, 32.9% "
        "versus the default 0.5 threshold and 16.4% versus treat-all (the Bayes threshold 1/(1+r) matches or "
        "beats the dev-tuned threshold throughout); marginal split conformal achieves 90% marginal but only 12.7% positive-class coverage, whereas Mondrian conformal "
        "restores 91.1% class-conditional coverage and yields a three-zone triage rule; SHAP and permutation "
        "rankings agree (Spearman rho = 0.725); subgroup audits expose a 9.7 pp TPR gap across age bands and an "
        "11.8 pp FPR gap across race groups. Code, checksums, seeds and result tables are released for full "
        "reproduction."
    )
    add_para(doc, text, size=11.5, line_spacing=1.4, cn="Times New Roman")
    add_para(doc, "", indent=False)
    add_para(doc, "Keywords: 30-day readmission; tabular machine learning; probability calibration; conformal "
                   "prediction; cost-sensitive decision making; SHAP; fairness audit; reproducibility",
             size=11.5, indent=False, cn="Times New Roman")


def toc(doc, ctx):
    p = add_para(doc, "目　录", indent=False, align="center", size=16, bold=True, cn="黑体")
    p.paragraph_format.space_after = Pt(12)
    add_toc(doc)