"""Stage 1 - Data audit and exploratory analysis (EDA).

Outputs (all real, computed from data/raw/diabetic_data.csv):
  results/tables/audit_overview.csv
  results/tables/audit_exclusions.csv
  results/tables/audit_missing_informative.csv
  results/tables/audit_univariate_signal.csv
  results/tables/audit_summary.json
  results/figures/fig01_target_and_groups.png
  results/figures/fig02_missingness.png
  results/figures/fig03_corr_heatmap.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    RAW_CSV, TABLES, FIGURES, RANDOM_STATE, EXCLUDED_DISCHARGE_IDS, setup_matplotlib,
)

plt = setup_matplotlib()


def load_raw() -> pd.DataFrame:
    """Load with ONLY '?' as missing so that literal 'None' (lab not measured) stays a level."""
    return pd.read_csv(RAW_CSV, na_values="?", keep_default_na=False, low_memory=False)


def chi2_cramers_v(x: pd.Series, y: pd.Series):
    tab = pd.crosstab(x, y)
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    n = tab.values.sum()
    v = np.sqrt(chi2 / (n * (min(tab.shape) - 1))) if min(tab.shape) > 1 else np.nan
    return chi2, p, v


def main() -> None:
    df = load_raw()
    n_rows, n_cols = df.shape
    y = (df["readmitted"] == "<30").astype(int)

    # ---------- 1. per-column overview ----------------------------------------
    rows = []
    for c in df.columns:
        s = df[c]
        vc = s.value_counts(dropna=True)
        top = vc.index[0] if len(vc) else ""
        rows.append({
            "column": c,
            "dtype": str(s.dtype),
            "n_missing": int(s.isna().sum()),
            "missing_rate": float(s.isna().mean()),
            "n_unique": int(s.nunique(dropna=True)),
            "top_value": str(top),
            "top_share": float(vc.iloc[0] / len(s)) if len(vc) else np.nan,
        })
    overview = pd.DataFrame(rows)
    overview.to_csv(TABLES / "audit_overview.csv", index=False, encoding="utf-8-sig")

    # near-constant / constant columns (share of the dominant value >= 99.9%)
    near_const = overview.loc[overview["top_share"] >= 0.999, ["column", "top_value", "top_share"]]

    # ---------- 2. integrity checks -------------------------------------------
    n_dup_enc = int(df["encounter_id"].duplicated().sum())
    enc_per_patient = df.groupby("patient_nbr").size()
    n_patients = int(df["patient_nbr"].nunique())
    patients_multi = int((enc_per_patient > 1).sum())
    encounters_multi = int(enc_per_patient[enc_per_patient > 1].sum())
    label_counts = df["readmitted"].value_counts().to_dict()

    # ---------- 3. exclusion audit ----------------------------------------------
    excl = []
    mask_expired = df["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_IDS)
    excl.append(("出院去向为死亡/临终关怀 (11,13,14,19,20,21)", int(mask_expired.sum())))
    excl.append(("  其中 11=Expired", int((df["discharge_disposition_id"] == 11).sum())))
    excl.append(("  其中 13/14=Hospice", int(df["discharge_disposition_id"].isin([13, 14]).sum())))
    excl.append(("  其中 19/20/21=Expired/Hospice(Medicaid)", int(df["discharge_disposition_id"].isin([19, 20, 21]).sum())))
    mask_gender = df["gender"] == "Unknown/Invalid"
    excl.append(("性别为 Unknown/Invalid", int(mask_gender.sum())))
    excl.append(("出院去向为 NULL/Not Mapped (18,25,26)", int(df["discharge_disposition_id"].isin([18, 25, 26]).sum())))
    excl.append(("入院类型为 Not Available/NULL/Not Mapped (5,6,8)", int(df["admission_type_id"].isin([5, 6, 8]).sum())))
    excl.append(("入院来源为 Not Available/NULL/Not Mapped", int(df["admission_source_id"].isin([9, 15, 17, 20, 21]).sum())))
    excl.append(("weight 缺失 (体重字段)", int(df["weight"].isna().sum())))
    exclusions = pd.DataFrame(excl, columns=["item", "count"])
    exclusions.to_csv(TABLES / "audit_exclusions.csv", index=False, encoding="utf-8-sig")

    # records remaining after the two hard exclusions
    keep_mask = (~mask_expired) & (~mask_gender)
    n_keep = int(keep_mask.sum())
    pos_rate_raw = float(y.mean())
    pos_rate_keep = float(y[keep_mask].mean())

    # ---------- 4. missingness informativeness ---------------------------------
    miss_rows = []
    miss_cols = overview.loc[overview["missing_rate"] > 0, "column"].tolist()
    for c in miss_cols:
        m = df[c].isna()
        tab = pd.crosstab(m, y)
        chi2, p, dof, _ = stats.chi2_contingency(tab)
        miss_rows.append({
            "column": c, "missing_rate": float(m.mean()),
            "readmit_rate_missing": float(y[m].mean()), "readmit_rate_present": float(y[~m].mean()),
            "gap": float(y[m].mean() - y[~m].mean()), "chi2": float(chi2), "p_value": float(p),
        })
    # lab "not measured" is encoded as the literal 'None' level, treat separately
    for c in ["max_glu_serum", "A1Cresult"]:
        m = df[c] == "None"
        tab = pd.crosstab(m, y)
        chi2, p, dof, _ = stats.chi2_contingency(tab)
        miss_rows.append({
            "column": f"{c}=='None'(未检测)", "missing_rate": float(m.mean()),
            "readmit_rate_missing": float(y[m].mean()), "readmit_rate_present": float(y[~m].mean()),
            "gap": float(y[m].mean() - y[~m].mean()), "chi2": float(chi2), "p_value": float(p),
        })
    miss_inf = pd.DataFrame(miss_rows).sort_values("gap", key=lambda s: s.abs(), ascending=False)
    miss_inf.to_csv(TABLES / "audit_missing_informative.csv", index=False, encoding="utf-8-sig")

    # ---------- 5. univariate signal on cleaned subset --------------------------
    d = df[keep_mask].copy()
    yk = y[keep_mask]
    uni = []

    def add_signal(name: str, x: pd.Series):
        x2 = x.astype(str)
        chi2, p, v = chi2_cramers_v(x2, yk)
        g = yk.groupby(x2).agg(["mean", "size"])
        uni.append({"feature": name, "cramers_v": float(v), "chi2": float(chi2), "p_value": float(p),
                    "rate_min": float(g["mean"].min()), "rate_max": float(g["mean"].max())})

    add_signal("race", d["race"].fillna("Missing"))
    add_signal("gender", d["gender"])
    add_signal("age", d["age"])
    add_signal("number_inpatient", np.minimum(d["number_inpatient"], 3))
    add_signal("number_emergency", np.minimum(d["number_emergency"], 3))
    add_signal("number_outpatient", np.minimum(d["number_outpatient"], 3))
    add_signal("number_diagnoses", d["number_diagnoses"])
    add_signal("time_in_hospital", d["time_in_hospital"])
    add_signal("insulin", d["insulin"])
    add_signal("A1Cresult", d["A1Cresult"])
    add_signal("max_glu_serum", d["max_glu_serum"])
    add_signal("diabetesMed", d["diabetesMed"])
    add_signal("change", d["change"])
    add_signal("discharge_disposition_id", d["discharge_disposition_id"].astype(str))
    add_signal("admission_type_id", d["admission_type_id"].astype(str))
    add_signal("medical_specialty_missing", d["medical_specialty"].isna().astype(str))
    add_signal("payer_code_missing", d["payer_code"].isna().astype(str))
    uni_df = pd.DataFrame(uni).sort_values("cramers_v", ascending=False)
    uni_df.to_csv(TABLES / "audit_univariate_signal.csv", index=False, encoding="utf-8-sig")

    summary = {
        "n_rows_raw": int(n_rows), "n_cols": int(n_cols),
        "n_duplicate_encounter_id": n_dup_enc,
        "n_patients": n_patients,
        "patients_with_multiple_encounters": patients_multi,
        "pct_patients_multiple_encounters": float(patients_multi / n_patients),
        "encounters_belonging_to_multi_encounter_patients": encounters_multi,
        "max_encounters_per_patient": int(enc_per_patient.max()),
        "label_counts": {k: int(v) for k, v in label_counts.items()},
        "positive_rate_raw": pos_rate_raw,
        "n_excluded_death_hospice": int(mask_expired.sum()),
        "n_excluded_gender_unknown": int(mask_gender.sum()),
        "n_rows_after_cleaning": n_keep,
        "positive_rate_after_cleaning": pos_rate_keep,
        "constant_or_near_constant_columns": near_const.to_dict("records"),
        "n_missing_columns": len(miss_cols),
    }
    with open(TABLES / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # ============================== FIGURES =====================================
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    # (a) target distribution
    ax = axes[0, 0]
    order = ["NO", ">30", "<30"]
    vals = [label_counts[o] for o in order]
    bars = ax.bar(["未再入院\n(NO)", "30天后再入院\n(>30)", "30天内再入院\n(<30)"], vals,
                  color=["#9ecae1", "#fdae6b", "#e6550d"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 600, f"{v}\n({v/n_rows:.1%})", ha="center", fontsize=9)
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_title("(a) 目标变量 readmitted 分布 (n=%d)" % n_rows)
    ax.set_ylabel("住院人次")

    # (b) readmission rate by number_inpatient
    ax = axes[0, 1]
    grp = yk.groupby(np.minimum(d["number_inpatient"], 4)).mean()
    ax.bar([str(i) if i < 4 else "4+" for i in grp.index], grp.values, color="#3182bd")
    for i, v in enumerate(grp.values):
        ax.text(i, v + 0.004, f"{v:.1%}", ha="center", fontsize=8)
    ax.set_xlabel("既往住院次数 number_inpatient")
    ax.set_ylabel("30天内再入院率")
    ax.set_title("(b) 既往住院次数与再入院率")
    ax.set_ylim(0, max(grp.values) * 1.2)

    # (c) by age band
    ax = axes[1, 0]
    order_age = [a for a in ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)", "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]]
    ga = yk.groupby(d["age"]).mean().reindex(order_age)
    ax.plot(range(len(ga)), ga.values, marker="o", color="#e6550d")
    ax.set_xticks(range(len(ga)))
    ax.set_xticklabels([a.replace("[", "").replace(")", "").replace(",", "-") for a in order_age], rotation=45, fontsize=8)
    ax.set_ylabel("30天内再入院率")
    ax.set_title("(c) 年龄段与再入院率")
    ax.grid(alpha=0.3)

    # (d) by insulin / A1C / diabetesMed
    ax = axes[1, 1]
    cats = []
    rates = []
    for col, order_c in [("insulin", ["No", "Steady", "Down", "Up"]),
                         ("A1Cresult", ["None", "Norm", ">7", ">8"]),
                         ("change", ["No", "Ch"])]:
        g = yk.groupby(d[col]).mean()
        for oc in order_c:
            if oc in g.index:
                cats.append(f"{col}={oc}")
                rates.append(g[oc])
    cols = ["#bdbdbd"] * 4 + ["#74c476"] * 4 + ["#9e9ac8"] * 2
    ax.barh(range(len(rates))[::-1], rates, color=cols)
    ax.set_yticks(range(len(rates))[::-1])
    ax.set_yticklabels(cats, fontsize=8)
    for i, v in enumerate(rates):
        ax.text(v + 0.002, len(rates) - 1 - i, f"{v:.1%}", va="center", fontsize=8)
    ax.set_xlim(0, max(rates) * 1.25)
    ax.set_xlabel("30天内再入院率")
    ax.axvline(yk.mean(), color="red", ls="--", lw=1, label=f"总体 {yk.mean():.1%}")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("(d) 用药/糖化血红蛋白分组再入院率")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig01_target_and_groups.png")
    plt.close(fig)

    # ---------- fig02 missingness ------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    mm = overview[overview["missing_rate"] > 0].sort_values("missing_rate")
    ax.barh(mm["column"], mm["missing_rate"] * 100, color="#756bb1")
    for i, (_, r) in enumerate(mm.iterrows()):
        ax.text(r["missing_rate"] * 100 + 0.6, i, f"{r['missing_rate']*100:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, 112)
    ax.set_xlabel("缺失率 (%)")
    ax.set_title("(a) 各字段缺失率（仅 '?' 计为缺失）")

    ax = axes[1]
    mi = miss_inf.iloc[::-1]
    yy = np.arange(len(mi))
    ax.barh(yy + 0.18, mi["readmit_rate_missing"] * 100, height=0.36, label="缺失/未检测", color="#e6550d")
    ax.barh(yy - 0.18, mi["readmit_rate_present"] * 100, height=0.36, label="存在/已检测", color="#3182bd")
    ax.set_yticks(yy)
    ax.set_yticklabels([c.replace("=='None'(未检测)", "*") for c in mi["column"]], fontsize=8)
    ax.set_xlabel("30天内再入院率 (%)")
    ax.legend(fontsize=8)
    ax.set_title("(b) 缺失是否携带信息（* 为检验未做的 'None' 水平）")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig02_missingness.png")
    plt.close(fig)

    # ---------- fig03 correlation heatmap ------------------------------------------
    num_cols = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
                "admission_type_id", "discharge_disposition_id", "admission_source_id"]
    corr_df = d[num_cols].astype(float).copy()
    corr_df["readmitted_<30"] = yk.values
    corr = corr_df.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr.values[i, j]) > 0.55 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("数值特征 Spearman 相关系数（清洗后样本）")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig03_corr_heatmap.png")
    plt.close(fig)
    print("Audit done.")


if __name__ == "__main__":
    main()