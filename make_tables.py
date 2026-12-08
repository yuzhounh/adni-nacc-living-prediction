"""Programmatically generate zero-overfull booktabs/longtable LaTeX tables from prediction pipeline CSVs."""
from __future__ import annotations

import argparse
import os
import numpy as np
import pandas as pd


TASK_LABELS = {
    "ADNI_T1_mci_dem_24m": r"ADNI: 24m MCI$\to$Dem",
    "ADNI_T2_mci_dem_36m": r"ADNI: 36m MCI$\to$Dem",
    "ADNI_T3_cdrsb_24m": "ADNI: 24m CDR-SB",
    "ADNI_T4_faq_24m": "ADNI: 24m FAQ",
    "NACC_T1_mci_dem_24m": r"NACC: 24m MCI$\to$Dem",
    "NACC_T2_mci_dem_36m": r"NACC: 36m MCI$\to$Dem",
    "NACC_T3_cn_imp_36m": r"NACC: 36m CN$\to$Imp",
    "NACC_T4_cdrsb_24m": "NACC: 24m CDR-SB",
}


def _fmt(v, dec=4):
    if pd.isna(v) or not np.isfinite(v):
        return "--"
    if v < 0:
        return f"$-${abs(v):.{dec}f}"
    return f"{v:.{dec}f}"


def _fmt_signed(v, dec=2):
    if pd.isna(v) or not np.isfinite(v):
        return "--"
    formatted = f"{abs(v):.{dec}f}"
    if float(formatted) == 0.0:
        return formatted
    sign = "$-$" if v < 0 else "$+$"
    return f"{sign}{formatted}"


def make_table1_cohort_tasks(res_dir: str, tab_dir: str) -> None:
    """Table 1: Dual-cohort fixed-horizon task overview & fixed holdout vs rolling prospective summary."""
    df_a = pd.read_csv(os.path.join(res_dir, "trajectory_a_calendar_cutoff.csv"))
    df_r = pd.read_csv(os.path.join(res_dir, "rolling_prospective_recalibration.csv"))

    order = [
        ("ADNI_T1_mci_dem_24m", "ADNI: 24m MCI$\\to$Dem", "Binary"),
        ("ADNI_T2_mci_dem_36m", "ADNI: 36m MCI$\\to$Dem", "Binary"),
        ("ADNI_T3_cdrsb_24m", "ADNI: 24m CDR-SB", "Cont."),
        ("ADNI_T4_faq_24m", "ADNI: 24m FAQ", "Cont."),
        ("NACC_T1_mci_dem_24m", "NACC: 24m MCI$\\to$Dem", "Binary"),
        ("NACC_T2_mci_dem_36m", "NACC: 36m MCI$\\to$Dem", "Binary"),
        ("NACC_T3_cn_imp_36m", "NACC: 36m CN$\\to$Imp", "Binary"),
        ("NACC_T4_cdrsb_24m", "NACC: 24m CDR-SB", "Cont."),
    ]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{\textbf{Fixed-horizon prediction in the holdout and retrospective rolling comparisons}}",
        r"\label{tab:lc03_overview}",
        r"\ManuscriptTableSize{7.8}{9.6}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"\ManuscriptHeader{Task} & \ManuscriptHeader{Type} & \ManuscriptHeader{Dev $N$} & \ManuscriptHeader{Eval $N$} & \ManuscriptHeader{Final Err.$^{\text{a}}$} & \ManuscriptHeader{Final E/O} & \ManuscriptHeader{Worst E/O} & \ManuscriptHeader{Max $|$Bias$|^{\text{b}}$} \\",
        r"\midrule",
    ]
    for tid, lbl, ttype in order:
        sa = df_a[(df_a["task_id"] == tid) & (df_a["model_family"] == "linear_l2") & (df_a["cutoff_label"] == "2026_final")].iloc[0]
        sr = df_r[(df_r["task_id"] == tid) & (df_r["model_family"] == "linear_l2") & (df_r["strategy"] == "static_expanding")]
        err_col = "brier" if ttype == "Binary" else "mae"
        dec = 4 if ttype == "Binary" else 3
        worst_idx = (sr["oe_ratio"] - 1.0).abs().idxmax()
        worst_oe = sr.loc[worst_idx, "oe_ratio"]
        max_b = sr["bias_pct_or_unit"].abs().max()
        lines.append(
            f"{lbl} & {ttype} & {int(sa['train_n']):,} & {int(sa['n_eval']):,} & "
            f"{_fmt(sa[err_col], dec)} & {_fmt(sa['oe_ratio'], 3)} & "
            f"{_fmt(worst_oe, 3)} & {_fmt(max_b, 2)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}\begin{minipage}{\linewidth}\ManuscriptNoteStyle\noindent \textbf{Note:} Linear models used $L_2$ regularization. Training outcomes qualified only if the full observation window closed by the cutoff. Final performance uses the fixed 30\% holdout. $^{\text{a}}$Final error is the Brier score for binary outcomes and MAE in score points for continuous outcomes. $^{\text{b}}$Maximum absolute bias covers expanding-window deployment in 2011--2022, in percentage points for binary outcomes and score points for continuous outcomes.",
        r"\par\noindent\textbf{Abbreviations:} ADNI, Alzheimer's Disease Neuroimaging Initiative. NACC, National Alzheimer's Coordinating Center. CN, cognitively normal. Dem, dementia. Imp, cognitive impairment. MCI, mild cognitive impairment. CDR-SB, Clinical Dementia Rating Sum of Boxes. FAQ, Functional Activities Questionnaire. MAE, mean absolute error. E/O, expected-to-observed ratio.\par\end{minipage}",
        r"\end{table}",
    ]
    with open(os.path.join(tab_dir, "table1_overview.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def make_table2_adni_multimodal(res_dir: str, tab_dir: str) -> None:
    """Table 2: ADNI multimodal generational ladder & MRI calibration anchoring."""
    mm = pd.read_csv(os.path.join(res_dir, "adni_multimodal_pipeline_shift.csv"))
    lin = mm[mm["model_family"] == "linear_l2"]
    fmap = {
        "M0_Clinical": "Clinical only",
        "M2_Clin_FS7": "Clin + FS7 (Unified)",
        "M3_Clin_FSHist": "Clin + FS Hist",
        "M4_Clin_FS7_AmyPET": "+ Amyloid PET",
        "M5_Clin_FS7_CSF": "+ CSF Elecsys",
        "M6_Clin_FS7_TauPET": "+ Tau PET",
        "M7_Clin_FS7_Plasma": "+ Plasma pT217/NfL/GFAP",
    }
    smap = {
        "prospective_ADNI1_to_GO23": "ADNI1$\\to$GO/2/3/4",
        "prospective_ADNI1GO2_to_ADNI34": "ADNI1/GO/2$\\to$3/4",
        "molecular_era_GO2_to_ADNI34": "GO/2$\\to$ADNI3/4",
        "molecular_era_GO23_holdout": "GO/2/3 Holdout",
        "modern_ADNI34_holdout": "ADNI3/4 Holdout",
    }
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{\textbf{Prediction with successive ADNI multimodal feature sets}}",
        r"\label{tab:lc03_adni_multimodal}",
        r"\ManuscriptTableSize{7.5}{9.3}",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"\ManuscriptHeader{Task \& Scenario} & \ManuscriptHeader{Feature Set} & \ManuscriptHeader{Cov.$^{\text{a}}$} & \ManuscriptHeader{Brier / MAE} & \ManuscriptHeader{AUROC / $R^2$} & \ManuscriptHeader{E/O} & \ManuscriptHeader{Bias$^{\text{b}}$} \\",
        r"\midrule",
    ]
    blocks = [
        ("ADNI_T1_mci_dem_24m", "prospective_ADNI1_to_GO23", "24m MCI$\\to$Dem"),
        ("ADNI_T1_mci_dem_24m", "prospective_ADNI1GO2_to_ADNI34", "24m MCI$\\to$Dem"),
        ("ADNI_T2_mci_dem_36m", "molecular_era_GO2_to_ADNI34", "36m MCI$\\to$Dem"),
        ("ADNI_T2_mci_dem_36m", "molecular_era_GO23_holdout", "36m MCI$\\to$Dem"),
        ("ADNI_T3_cdrsb_24m", "modern_ADNI34_holdout", "24m CDR-SB"),
    ]
    for bi, (tid, scen, tlbl) in enumerate(blocks):
        sub = lin[(lin["task_id"] == tid) & (lin["scenario"] == scen)]
        if bi > 0:
            lines.append(r"\midrule")
        for ri, (_, r) in enumerate(sub.iterrows()):
            is_bin = r["task_type"] == "binary"
            sc_str = f"{tlbl} ({smap[scen]})" if ri == 0 else ""
            err_s = _fmt(r["brier"], 4) if is_bin else _fmt(r["mae"], 3)
            sec_s = _fmt(r["auroc"], 3) if is_bin else _fmt(r["r2"], 3)
            lines.append(
                f"{sc_str} & {fmap.get(r['feature_set'], r['feature_set'])} & "
                f"{r['test_last_mod_cov_pct']:.1f}\\% & {err_s} & {sec_s} & "
                f"{_fmt(r['oe_ratio'], 3)} & {_fmt_signed(r['bias_pct_or_unit'], 2)} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}\begin{minipage}{\linewidth}\ManuscriptNoteStyle\noindent \textbf{Note:} Linear models used $L_2$ regularization and were evaluated across enrollment phases or in stratified holdout. $^{\text{a}}$Coverage is the fraction of the evaluation set with an observed value for the last predictor in the feature set. $^{\text{b}}$Bias is in percentage points for binary endpoints and score points for 24-month CDR-SB.",
        r"\par\noindent\textbf{Abbreviations:} CDR-SB, Clinical Dementia Rating Sum of Boxes. MCI, mild cognitive impairment. MAE, mean absolute error. AUROC, area under the receiver operating characteristic curve. E/O, expected-to-observed ratio. FS7, unified FreeSurfer 7.x. FS Hist, phase-native FreeSurfer 4.3, 5.1, 6.0 or 7.x. CSF, cerebrospinal fluid. PET, positron emission tomography.\par\end{minipage}",
        r"\end{table}",
    ]
    with open(os.path.join(tab_dir, "table2_adni_multimodal.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def make_table3_nacc_uds(res_dir: str, tab_dir: str) -> None:
    """Table 3: NACC UDS 1/2 -> UDS 3 hard battery replacement vs Monsell (2016) crosswalk."""
    uds = pd.read_csv(os.path.join(res_dir, "nacc_uds_switch_crosswalk.csv"))
    sub = uds[uds["scenario"] == "cross_era_UDS12_to_UDS3"].copy()
    fmap = {
        "NACC_F0_Stable_Core": "Stable Core (no switch)",
        "NACC_F1_Naive_MMSE_MoCA": "Naive MMSE + MoCA",
        "NACC_F2_Naive_Full_UDS_Switch": "Naive Full UDS Switch",
        "NACC_F3_Crosswalk_Harmonized": "Monsell (2016) Crosswalk",
    }
    tmap = [
        ("NACC_T1_mci_dem_24m", "24m MCI$\\to$Dem"),
        ("NACC_T2_mci_dem_36m", "36m MCI$\\to$Dem"),
        ("NACC_T3_cn_imp_36m", "36m CN$\\to$Imp"),
        ("NACC_T4_cdrsb_24m", "24m CDR-SB"),
    ]
    lines = [
        r"\begin{table}[!htb]",
        r"\centering",
        r"\caption{\textbf{Prediction across the NACC cognitive test transition}}",
        r"\label{tab:lc03_nacc_uds}",
        r"\ManuscriptTableSize{7.6}{9.4}",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{@{}lllrrrr@{}}",
        r"\toprule",
        r"\ManuscriptHeader{Task (UDS3 Test $N$)} & \ManuscriptHeader{Feature Strategy} & \ManuscriptHeader{Model} & \ManuscriptHeader{Brier / MAE} & \ManuscriptHeader{AUROC / $R^2$} & \ManuscriptHeader{E/O} & \ManuscriptHeader{Bias} \\",
        r"\midrule",
    ]
    for ti, (tid, tlbl) in enumerate(tmap):
        if ti > 0:
            lines.append(r"\midrule")
        st = sub[sub["task_id"] == tid]
        test_n = f"{int(st['test_n'].iloc[0]):,}".replace(",", "{,}")
        ri = 0
        for fkey in ("NACC_F0_Stable_Core", "NACC_F1_Naive_MMSE_MoCA", "NACC_F2_Naive_Full_UDS_Switch", "NACC_F3_Crosswalk_Harmonized"):
            for fam, flbl in (("linear_l2", "Linear L2"), ("hgb", "HGB")):
                r = st[(st["feature_set"] == fkey) & (st["model_family"] == fam)].iloc[0]
                is_bin = r["task_type"] == "binary"
                t_str = f"{tlbl} ($n={test_n}$)" if ri == 0 else ""
                err_s = _fmt(r["brier"], 4) if is_bin else _fmt(r["mae"], 3)
                sec_s = _fmt(r["auroc"], 3) if is_bin else _fmt(r["r2"], 3)
                lines.append(
                    f"{t_str} & {fmap[fkey]} & {flbl} & {err_s} & {sec_s} & "
                    f"{_fmt(r['oe_ratio'], 3)} & {_fmt_signed(r['bias_pct_or_unit'], 2)} \\\\"
                )
                ri += 1
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}\begin{minipage}{\linewidth}\ManuscriptNoteStyle\noindent \textbf{Note:} Models were trained on participants whose first visits used UDS 1/2 and evaluated on those whose first visits used UDS 3. Feature strategies include direct test replacement and the Monsell equipercentile crosswalk. Bias is expressed in percentage points for binary outcomes and CDR-SB points for continuous outcomes.",
        r"\par\noindent\textbf{Abbreviations:} NACC, National Alzheimer's Coordinating Center. UDS, Uniform Data Set. HGB, histogram-based gradient boosting with native missing-value handling. CDR-SB, Clinical Dementia Rating Sum of Boxes. MCI, mild cognitive impairment. MAE, mean absolute error. AUROC, area under the receiver operating characteristic curve. E/O, expected-to-observed ratio.\par\end{minipage}",
        r"\end{table}",
    ]
    with open(os.path.join(tab_dir, "table3_nacc_uds.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def make_supp_tables(res_dir: str, tab_dir: str) -> None:
    """Supplementary Tables S1 (Rolling Prospective Recalibration) & S2 (ADNI Real Snapshot Fidelity)."""
    roll = pd.read_csv(os.path.join(res_dir, "rolling_prospective_recalibration.csv"))
    lin = roll[(roll["model_family"] == "linear_l2") & (roll["strategy"].isin(["static_expanding_post_sentinel", "intercept_recalibrated"]))]
    lines = [
        r"{\ManuscriptTableSize{7.8}{9.6}\setlength{\tabcolsep}{3.0pt}",
        r"\begin{longtable}{@{}llrrrrrr@{}}",
        r"\caption{\textbf{Paired post-sentinel prediction errors with and without recalibration}}\label{tab:lc03_s1_recal}\\",
        r"\toprule",
        r"\ManuscriptHeader{Task} & \ManuscriptHeader{Year} & \ManuscriptHeader{Raw Err.} & \ManuscriptHeader{Recal.\ Err.} & \ManuscriptHeader{$\Delta$Err.} & \ManuscriptHeader{Raw E/O} & \ManuscriptHeader{Recal.\ E/O} & \ManuscriptHeader{Eval $N$} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"\ManuscriptHeader{Task} & \ManuscriptHeader{Year} & \ManuscriptHeader{Raw Err.} & \ManuscriptHeader{Recal.\ Err.} & \ManuscriptHeader{$\Delta$Err.} & \ManuscriptHeader{Raw E/O} & \ManuscriptHeader{Recal.\ E/O} & \ManuscriptHeader{Eval $N$} \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    for tid in TASK_LABELS:
        st = lin[lin["task_id"] == tid]
        for yr in sorted(st["deploy_year"].unique()):
            r_raw = st[(st["deploy_year"] == yr) & (st["strategy"] == "static_expanding_post_sentinel")]
            r_rec = st[(st["deploy_year"] == yr) & (st["strategy"] == "intercept_recalibrated")]
            if len(r_raw) == 0 or len(r_rec) == 0:
                continue
            a, b = r_raw.iloc[0], r_rec.iloc[0]
            is_bin = a["task_type"] == "binary"
            ec = "brier" if is_bin else "mae"
            dec = 4 if is_bin else 3
            diff = b[ec] - a[ec]
            task_label = TASK_LABELS[tid]
            lines.append(
                f"{task_label} & {int(yr)} & {_fmt(a[ec], dec)} & {_fmt(b[ec], dec)} & "
                f"{_fmt_signed(diff, dec)} & {_fmt(a['oe_ratio'], 3)} & {_fmt(b['oe_ratio'], 3)} & {int(a['n_eval']):,} \\\\"
            )
    lines += [
        r"\end{longtable}}",
        r"\par\noindent{\ManuscriptNoteStyle \textbf{Note:} Each row pairs raw expanding-window predictions with intercept-recalibrated predictions from the same $L_2$ model, evaluated in the same participants after the sentinel subset. $\Delta$Err.\ is recalibrated minus raw error. Error is the Brier score for binary outcomes and MAE in score points for continuous outcomes.",
        r"\par\noindent\textbf{Abbreviations:} ADNI, Alzheimer's Disease Neuroimaging Initiative. NACC, National Alzheimer's Coordinating Center. CN, cognitively normal. Dem, dementia. Imp, cognitive impairment. MCI, mild cognitive impairment. CDR-SB, Clinical Dementia Rating Sum of Boxes. FAQ, Functional Activities Questionnaire. MAE, mean absolute error. E/O, expected-to-observed ratio.\par}",
    ]
    with open(os.path.join(tab_dir, "tableS1_recalibration.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # Table S2: Real snapshot fidelity
    fid = pd.read_csv(os.path.join(res_dir, "adni_real_snapshot_fidelity.csv"))
    lines2 = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{\textbf{Prediction agreement between archived and date-truncated ADNI releases}}",
        r"\label{tab:lc03_s2_fidelity}",
        r"\ManuscriptTableSize{7.8}{9.6}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{@{}lllrrrrr@{}}",
        r"\toprule",
        r"\ManuscriptHeader{Task} & \ManuscriptHeader{Model} & \ManuscriptHeader{Source Release} & \ManuscriptHeader{Train $N$} & \ManuscriptHeader{Brier / MAE} & \ManuscriptHeader{AUROC / $R^2$} & \ManuscriptHeader{E/O} & \ManuscriptHeader{$|\Delta$Err.$|$} \\",
        r"\midrule",
    ]
    for tid in ["ADNI_T1_mci_dem_24m", "ADNI_T2_mci_dem_36m", "ADNI_T3_cdrsb_24m"]:
        for fam in ("linear_l2", "hgb"):
            s = fid[(fid["task_id"] == tid) & (fid["model_family"] == fam)]
            r1 = s[s["source_tag"] == "real_adnimerge_2023_09"].iloc[0]
            r2 = s[s["source_tag"] == "trunc_adnimerge_2025_07"].iloc[0]
            is_bin = r1["task_type"] == "binary"
            ec = "brier" if is_bin else "mae"
            sc = "auroc" if is_bin else "r2"
            d_err = abs(r2[ec] - r1[ec])
            task_label = TASK_LABELS[tid]
            flbl = "Linear L2" if fam == "linear_l2" else "HGB"
            lines2.append(f"{task_label} & {flbl} & Real 2023-09 & {int(r1['train_n']):,} & {_fmt(r1[ec], 4)} & {_fmt(r1[sc], 4)} & {_fmt(r1['oe_ratio'], 4)} & -- \\\\")
            lines2.append(f" &  & Trunc.\\ 2025-07 & {int(r2['train_n']):,} & {_fmt(r2[ec], 4)} & {_fmt(r2[sc], 4)} & {_fmt(r2['oe_ratio'], 4)} & {_fmt(d_err, 4)} \\\\")
    lines2 += [
        r"\bottomrule",
        r"\end{tabular}",
        "",
        r"\par\vspace{2pt}\begin{minipage}{\linewidth}\ManuscriptNoteStyle\noindent \textbf{Note:} Models trained using the archived September 2023 ADNIMERGE release were compared with models trained on the July 2025 release truncated through 31 August 2023. $|\Delta\mathrm{Err.}|$ is the absolute error difference within each release pair.",
        r"\par\noindent\textbf{Abbreviations:} ADNI, Alzheimer's Disease Neuroimaging Initiative. Dem, dementia. MCI, mild cognitive impairment. CDR-SB, Clinical Dementia Rating Sum of Boxes. MAE, mean absolute error. AUROC, area under the receiver operating characteristic curve. E/O, expected-to-observed ratio. HGB, histogram-based gradient boosting.\par\end{minipage}",
        r"\end{table}",
    ]
    with open(os.path.join(tab_dir, "tableS2_fidelity.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--res-dir", default="outputs/prediction_full")
    parser.add_argument("--tab-dir", default="outputs/tables")
    args = parser.parse_args()
    os.makedirs(args.tab_dir, exist_ok=True)
    make_table1_cohort_tasks(args.res_dir, args.tab_dir)
    make_table2_adni_multimodal(args.res_dir, args.tab_dir)
    make_table3_nacc_uds(args.res_dir, args.tab_dir)
    make_supp_tables(args.res_dir, args.tab_dir)
    print(f"Generated 5 prediction LaTeX tables in {args.tab_dir}")


if __name__ == "__main__":
    main()
