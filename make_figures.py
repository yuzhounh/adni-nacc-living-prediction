"""Generate 6 publication-grade PDF/PNG figures from prediction pipeline CSV summaries."""
from __future__ import annotations

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#D95F02",
    "purple": "#7570B3",
    "gold": "#E6AB02",
    "crimson": "#B2182B",
    "slate": "#4D4D4D",
    "blue": "#2166AC",
    "green": "#1B7837",
    "gray": "#878787",
}


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
    })


def _save(fig: plt.Figure, out_dir: str, stem: str) -> None:
    fig.savefig(os.path.join(out_dir, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, f"{stem}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1(res_dir: str, fig_dir: str) -> None:
    """Figure 1: Fixed holdout vs Rolling Prospective Calibration & Brier across ADNI & NACC."""
    df_a = pd.read_csv(os.path.join(res_dir, "trajectory_a_calendar_cutoff.csv"))
    df_r = pd.read_csv(os.path.join(res_dir, "rolling_prospective_recalibration.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8))
    specs = [
        ("ADNI_T1_mci_dem_24m", "A. ADNI 24m MCI-to-Dementia (Calibration E/O)", "oe_ratio"),
        ("ADNI_T2_mci_dem_36m", "B. ADNI 36m MCI-to-Dementia (Calibration E/O)", "oe_ratio"),
        ("NACC_T1_mci_dem_24m", "C. NACC 24m MCI-to-Dementia (Calibration E/O)", "oe_ratio"),
        ("NACC_T3_cn_imp_36m", "D. NACC 36m Normal-to-MCI/Dementia (Calibration E/O)", "oe_ratio"),
    ]
    for ax, (tid, title, metric) in zip(axes.flat, specs):
        sub_a = df_a[(df_a["task_id"] == tid) & (df_a["model_family"] == "linear_l2")].copy()
        sub_a["yr"] = sub_a["cutoff_label"].replace("2026_final", "2026").astype(int)
        sub_a = sub_a.sort_values("yr")

        sub_r = df_r[(df_r["task_id"] == tid) & (df_r["model_family"] == "linear_l2")]
        s_exp = sub_r[sub_r["strategy"] == "static_expanding"].sort_values("deploy_year")
        s_sli = sub_r[sub_r["strategy"] == "sliding_5y"].sort_values("deploy_year")
        s_rec = sub_r[sub_r["strategy"] == "intercept_recalibrated"].sort_values("deploy_year")

        ax.axhline(1.0, color="black", lw=1.0, ls=":", alpha=0.7, label="Ideal calibration (E/O = 1.0)")
        ax.plot(sub_a["yr"], sub_a[metric], color=PALETTE["slate"], lw=2.0, marker="o", ms=3.5, label="Fixed 30% holdout (Traj. A)")
        if len(s_exp) > 0:
            ax.plot(s_exp["deploy_year"], s_exp[metric], color=PALETTE["crimson"], lw=2.2, marker="s", ms=4.5, label="Rolling prospective: Expanding")
        if len(s_sli) > 0:
            ax.plot(s_sli["deploy_year"], s_sli[metric], color=PALETTE["coral"], lw=1.8, ls="--", marker="^", ms=4.0, label="Rolling prospective: 5y Sliding")
        if len(s_rec) > 0:
            ax.plot(s_rec["deploy_year"], s_rec[metric], color=PALETTE["teal"], lw=2.0, marker="D", ms=4.0, label="Rolling + Sentinel recalibration")

        # Annotate key protocol transitions with clean headroom
        lo_y, hi_y = ax.get_ylim()
        span_y = hi_y - lo_y
        ax.set_ylim(lo_y, hi_y + span_y * 0.14)
        top_txt_y = hi_y + span_y * 0.10
        if tid.startswith("ADNI"):
            ax.axvline(2011.5, color=PALETTE["blue"], lw=0.9, ls="-.", alpha=0.55)
            ax.axvline(2017.0, color=PALETTE["purple"], lw=0.9, ls="-.", alpha=0.55)
            ax.text(2011.7, top_txt_y, "ADNI2/EMCI", fontsize=7.8, color=PALETTE["blue"], va="top",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0))
            ax.text(2017.2, top_txt_y, "ADNI3", fontsize=7.8, color=PALETTE["purple"], va="top",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0))
        else:
            ax.axvline(2015.0, color=PALETTE["blue"], lw=0.9, ls="-.", alpha=0.55)
            ax.axvline(2020.0, color=PALETTE["purple"], lw=0.9, ls="-.", alpha=0.55)
            ax.text(2015.2, top_txt_y, "UDS 3.0", fontsize=7.8, color=PALETTE["blue"], va="top",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0))
            ax.text(2020.2, top_txt_y, "COVID", fontsize=7.8, color=PALETTE["purple"], va="top",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0))

        ax.set_title(title)
        ax.set_xlabel("Calendar Cutoff / Prospective Deployment Year")
        ax.set_ylabel("Expected / Observed Risk Ratio (E/O)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    _save(fig, fig_dir, "fig1_fixed_vs_rolling_calibration")


def make_fig2(res_dir: str, fig_dir: str) -> None:
    """Figure 2: ADNI Multimodal Generational Ladder & Structural MRI Calibration Anchoring."""
    mm = pd.read_csv(os.path.join(res_dir, "adni_multimodal_pipeline_shift.csv"))
    lin = mm[mm["model_family"] == "linear_l2"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

    # Panel A: Prospective ADNI1 -> GO/2/3/4 and ADNI1/GO/2 -> ADNI3/4 E/O anchoring on 24m MCI->Dem
    ax = axes[0]
    f_order = ["M0_Clinical", "M1_Clin_APOE", "M2_Clin_APOE_FS7", "M3_Clin_APOE_FSHist"]
    f_labels = ["Clinical", "+APOE", "+FS7\n(Unified)", "+FS Hist\n(4.3-7.x)"]
    x = np.arange(len(f_order))
    w = 0.35
    s1 = lin[(lin["task_id"] == "ADNI_T1_mci_dem_24m") & (lin["scenario"] == "prospective_ADNI1_to_GO23")].set_index("feature_set")
    s2 = lin[(lin["task_id"] == "ADNI_T1_mci_dem_24m") & (lin["scenario"] == "prospective_ADNI1GO2_to_ADNI34")].set_index("feature_set")
    v1 = [s1.loc[f, "oe_ratio"] if f in s1.index else np.nan for f in f_order]
    v2 = [s2.loc[f, "oe_ratio"] if f in s2.index else np.nan for f in f_order]
    b1 = ax.bar(x - w / 2, v1, width=w, color=PALETTE["teal"], label="ADNI1 -> GO/2/3/4 (n=601)")
    b2 = ax.bar(x + w / 2, v2, width=w, color=PALETTE["coral"], label="ADNI1/GO/2 -> ADNI3/4 (n=199)")
    ax.axhline(1.0, color="black", lw=1.0, ls=":")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.04, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(f_labels)
    ax.set_ylabel("Prospective E/O Risk Ratio (24m MCI->Dem)")
    ax.set_ylim(0, max(np.nanmax(v2) + 0.45, 2.8))
    ax.set_title("A. Structural MRI Calibration Anchoring")
    ax.legend(frameon=True, loc="upper right")

    # Panel B: Molecular Era (GO/2 -> ADNI3/4 & GO/2/3 Holdout) AUROC & Brier on 36m MCI->Dem
    ax = axes[1]
    m_order = ["M1_Clin_APOE", "M2_Clin_APOE_FS7", "M4_Clin_APOE_FS7_AmyPET", "M5_Clin_APOE_FS7_CSF"]
    m_labels = ["Clin+APOE", "+FS7", "+Amyloid\nPET", "+CSF\nElecsys"]
    xm = np.arange(len(m_order))
    s_pro = lin[(lin["task_id"] == "ADNI_T2_mci_dem_36m") & (lin["scenario"] == "molecular_era_GO2_to_ADNI34")].set_index("feature_set")
    s_hol = lin[(lin["task_id"] == "ADNI_T2_mci_dem_36m") & (lin["scenario"] == "molecular_era_GO23_holdout")].set_index("feature_set")
    au_pro = [s_pro.loc[f, "auroc"] if f in s_pro.index else np.nan for f in m_order]
    au_hol = [s_hol.loc[f, "auroc"] if f in s_hol.index else np.nan for f in m_order]
    ax.plot(xm, au_hol, color=PALETTE["navy"], lw=2.2, marker="o", ms=6, label="GO/2/3 Holdout AUROC")
    ax.plot(xm, au_pro, color=PALETTE["crimson"], lw=2.2, ls="--", marker="s", ms=6, label="Prospective GO/2 -> ADNI3/4 AUROC")
    for i, (yh, yp) in enumerate(zip(au_hol, au_pro)):
        if np.isfinite(yh):
            ax.text(i, yh + 0.008, f"{yh:.3f}", ha="center", fontsize=7.5, color=PALETTE["navy"])
        if np.isfinite(yp):
            ax.text(i, yp - 0.015, f"{yp:.3f}", ha="center", fontsize=7.5, color=PALETTE["crimson"])
    ax.set_xticks(xm)
    ax.set_xticklabels(m_labels)
    ax.set_ylim(0.78, 0.95)
    ax.set_ylabel("36m MCI-to-Dementia AUROC")
    ax.set_title("B. Molecular Era (ADNIGO/2 -> ADNI3/4)")
    ax.legend(frameon=True, loc="lower right")

    # Panel C: Modern ADNI3/4 Holdout (Tau PET & Plasma) on 24m CDR-SB MAE and 36m AUROC
    ax = axes[2]
    mod_ord = ["M1_Clin_APOE", "M2_Clin_APOE_FS7", "M4_Clin_APOE_FS7_AmyPET", "M6_Clin_APOE_FS7_TauPET", "M7_Clin_APOE_FS7_Plasma"]
    mod_lbl = ["Clin+\nAPOE", "+FS7", "+Amy\nPET", "+Tau\nPET", "+Plasma\npT217"]
    x3 = np.arange(len(mod_ord))
    s_cdr = lin[(lin["task_id"] == "ADNI_T3_cdrsb_24m") & (lin["scenario"] == "modern_ADNI34_holdout")].set_index("feature_set")
    maes = [s_cdr.loc[f, "mae"] if f in s_cdr.index else np.nan for f in mod_ord]
    covs = [s_cdr.loc[f, "test_last_mod_cov_pct"] if f in s_cdr.index else np.nan for f in mod_ord]
    colors = [PALETTE["slate"], PALETTE["blue"], PALETTE["teal"], PALETTE["green"], PALETTE["purple"]]
    bars = ax.bar(x3, maes, width=0.58, color=colors)
    for bar, mval, cv in zip(bars, maes, covs):
        if np.isfinite(mval):
            ax.text(bar.get_x() + bar.get_width() / 2, mval + 0.015, f"{mval:.3f}\n({cv:.0f}%)", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(x3)
    ax.set_xticklabels(mod_lbl)
    ax.set_ylim(0.60, max(np.nanmax(maes) + 0.13, 1.05))
    ax.set_ylabel("24m CDR-SB MAE (Lower is Better)")
    ax.set_title("C. Modern ADNI3/4 (Tau PET & Plasma)")

    fig.tight_layout()
    _save(fig, fig_dir, "fig2_adni_multimodal_pipeline_shift")


def make_fig3(res_dir: str, fig_dir: str) -> None:
    """Figure 3: NACC UDS 1/2 -> UDS 3 Hard Battery Replacement Collapse vs Monsell Crosswalk Rescue."""
    uds = pd.read_csv(os.path.join(res_dir, "nacc_uds_switch_crosswalk.csv"))
    sub = uds[uds["scenario"] == "cross_era_UDS12_to_UDS3"].copy()

    f_order = [
        "NACC_F0_Stable_Core",
        "NACC_F1_Naive_MMSE_MoCA",
        "NACC_F2_Naive_Full_UDS_Switch",
        "NACC_F3_Crosswalk_Harmonized",
    ]
    f_labels = ["Stable Core\n(No Switch)", "Naive\nMMSE+MoCA", "Naive Full\nUDS Switch", "Monsell (2016)\nCrosswalk"]
    x = np.arange(len(f_order))
    w = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    panels = [
        (axes[0, 0], "NACC_T1_mci_dem_24m", "brier", "A. NACC 24m MCI->Dem: Brier Score (UDS1/2 -> UDS3)", "Brier Score (Lower is Better)"),
        (axes[0, 1], "NACC_T1_mci_dem_24m", "oe_ratio", "B. NACC 24m MCI->Dem: Calibration E/O (UDS1/2 -> UDS3)", "Expected / Observed Ratio (E/O)"),
        (axes[1, 0], "NACC_T2_mci_dem_36m", "brier", "C. NACC 36m MCI->Dem: Brier Score (UDS1/2 -> UDS3)", "Brier Score (Lower is Better)"),
        (axes[1, 1], "NACC_T4_cdrsb_24m", "mae", "D. NACC 24m CDR-SB: MAE (n=9,312 UDS3 Test)", "MAE (CDR-SB Points, Lower is Better)"),
    ]

    for ax, tid, mcol, title, ylabel in panels:
        st = sub[sub["task_id"] == tid]
        s_lin = st[st["model_family"] == "linear_l2"].set_index("feature_set")
        s_hgb = st[st["model_family"] == "hgb"].set_index("feature_set")
        v_lin = [s_lin.loc[f, mcol] if f in s_lin.index else np.nan for f in f_order]
        v_hgb = [s_hgb.loc[f, mcol] if f in s_hgb.index else np.nan for f in f_order]

        b1 = ax.bar(x - w / 2, v_lin, width=w, color=PALETTE["navy"], label="Linear L2 (Logistic / Ridge)")
        b2 = ax.bar(x + w / 2, v_hgb, width=w, color=PALETTE["teal"], label="HistGradientBoosting (Native NaN)")
        if mcol == "oe_ratio":
            ax.axhline(1.0, color="black", lw=1.0, ls=":")
            ax.set_ylim(0.85, max(np.nanmax(v_lin + v_hgb) + 0.12, 1.40))
        elif mcol == "brier":
            lo = min(np.nanmin(v_lin + v_hgb) - 0.012, 0.135)
            hi = max(np.nanmax(v_lin + v_hgb) + 0.012, 0.175)
            ax.set_ylim(lo, hi)
        else:
            ax.set_ylim(0.80, max(np.nanmax(v_lin + v_hgb) + 0.08, 1.25))

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if np.isfinite(h):
                    ax.text(bar.get_x() + bar.get_width() / 2, h + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.015,
                            f"{h:.4f}" if mcol == "brier" else f"{h:.3f}", ha="center", va="bottom", fontsize=7.3,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.6))

        ax.set_xticks(x)
        ax.set_xticklabels(f_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _save(fig, fig_dir, "fig3_nacc_uds_switch_crosswalk")


def make_supp_figures(res_dir: str, fig_dir: str) -> None:
    """Supplementary Figures S1 (Trajectory B), S2 (Continuous Rolling), S3 (ADNI Real Snapshot Fidelity)."""
    # Fig S1: Trajectory B learning curves across all 8 tasks
    df_b = pd.read_csv(os.path.join(res_dir, "trajectory_b_chronological_doubling.csv"))
    tasks_ord = [
        ("ADNI_T1_mci_dem_24m", "ADNI 24m MCI->Dem", "brier", "Brier"),
        ("ADNI_T2_mci_dem_36m", "ADNI 36m MCI->Dem", "brier", "Brier"),
        ("ADNI_T3_cdrsb_24m", "ADNI 24m CDR-SB", "mae", "MAE"),
        ("ADNI_T4_faq_24m", "ADNI 24m FAQ", "mae", "MAE"),
        ("NACC_T1_mci_dem_24m", "NACC 24m MCI->Dem", "brier", "Brier"),
        ("NACC_T2_mci_dem_36m", "NACC 36m MCI->Dem", "brier", "Brier"),
        ("NACC_T3_cn_imp_36m", "NACC 36m CN->Imp", "brier", "Brier"),
        ("NACC_T4_cdrsb_24m", "NACC 24m CDR-SB", "mae", "MAE"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 6.4))
    for ax, (tid, title, mcol, ylbl) in zip(axes.flat, tasks_ord):
        sub = df_b[df_b["task_id"] == tid]
        for fam, col, lbl in [("linear_l2", PALETTE["navy"], "Linear L2"), ("hgb", PALETTE["coral"], "HGB")]:
            s = sub[sub["model_family"] == fam].sort_values("train_n")
            ax.plot(s["train_n"], s[mcol], color=col, lw=2.0, marker="o", ms=4, label=lbl)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        xmin, xmax = sub["train_n"].min(), sub["train_n"].max()
        cand_ticks = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
        use_ticks = [t for t in cand_ticks if xmin * 0.8 <= t <= xmax * 1.2]
        if len(use_ticks) > 5:
            use_ticks = use_ticks[::2]
        ax.set_xticks(use_ticks)
        ax.set_xticklabels([f"{t:,}" if t >= 1000 else str(t) for t in use_ticks], fontsize=8.0)
        ax.set_title(title)
        ax.set_xlabel("Chronological Train N (log)")
        ax.set_ylabel(ylbl)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _save(fig, fig_dir, "figS1_trajectory_b_learning_curves")

    # Fig S2: Continuous rolling prospective MAE & Mean Bias
    df_r = pd.read_csv(os.path.join(res_dir, "rolling_prospective_recalibration.csv"))
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 6.8))
    ctasks = [
        ("ADNI_T3_cdrsb_24m", "ADNI 24m CDR-SB"),
        ("ADNI_T4_faq_24m", "ADNI 24m FAQ"),
        ("NACC_T4_cdrsb_24m", "NACC 24m CDR-SB"),
    ]
    for col_i, (tid, title) in enumerate(ctasks):
        sub = df_r[(df_r["task_id"] == tid) & (df_r["model_family"] == "linear_l2")]
        for row_i, (mcol, ylbl) in enumerate([("mae", "Prospective MAE"), ("bias_pct_or_unit", "Mean Prediction Bias")]):
            ax = axes[row_i, col_i]
            if row_i == 1:
                ax.axhline(0.0, color="black", lw=1.0, ls=":")
            for strat, clr, ls, lbl in [
                ("static_expanding", PALETTE["crimson"], "-", "Expanding"),
                ("sliding_5y", PALETTE["coral"], "--", "5y Sliding"),
                ("intercept_recalibrated", PALETTE["teal"], "-", "Sentinel Recalibrated"),
            ]:
                s = sub[sub["strategy"] == strat].sort_values("deploy_year")
                if len(s) > 0:
                    ax.plot(s["deploy_year"], s[mcol], color=clr, ls=ls, lw=2.0, marker="o", ms=4, label=lbl)
            ax.set_title(f"{title} ({'MAE' if row_i == 0 else 'Bias'})")
            ax.set_xlabel("Deployment Year")
            ax.set_ylabel(ylbl)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    _save(fig, fig_dir, "figS2_continuous_rolling_calibration")

    # Fig S3: ADNI Route A Real Snapshot Fidelity Audit
    fid = pd.read_csv(os.path.join(res_dir, "adni_real_snapshot_fidelity.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    specs = [
        ("ADNI_T1_mci_dem_24m", "brier", "A. 24m MCI->Dem (Brier)"),
        ("ADNI_T2_mci_dem_36m", "brier", "B. 36m MCI->Dem (Brier)"),
        ("ADNI_T3_cdrsb_24m", "mae", "C. 24m CDR-SB (MAE)"),
    ]
    for ax, (tid, mcol, title) in zip(axes, specs):
        s = fid[fid["task_id"] == tid]
        x = np.arange(2)
        w = 0.34
        r23 = [s[(s["model_family"] == f) & (s["source_tag"] == "real_adnimerge_2023_09")][mcol].iloc[0] for f in ("linear_l2", "hgb")]
        t25 = [s[(s["model_family"] == f) & (s["source_tag"] == "trunc_adnimerge_2025_07")][mcol].iloc[0] for f in ("linear_l2", "hgb")]
        b1 = ax.bar(x - w / 2, r23, width=w, color=PALETTE["navy"], label="Real ADNIMERGE 2023-09")
        b2 = ax.bar(x + w / 2, t25, width=w, color=PALETTE["gold"], label="Truncated 2025-07 (<=2023-08-31)")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + h * 0.015, f"{h:.4f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["Linear L2", "HGB"])
        ax.set_ylim(0, max(r23 + t25) * 1.18)
        ax.set_title(title)
        ax.set_ylabel(mcol.upper())
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    _save(fig, fig_dir, "figS3_adni_real_snapshot_fidelity")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--res-dir", default="outputs/prediction_full")
    parser.add_argument("--fig-dir", default="outputs/figures")
    args = parser.parse_args()
    os.makedirs(args.fig_dir, exist_ok=True)
    _setup_style()
    make_fig1(args.res_dir, args.fig_dir)
    make_fig2(args.res_dir, args.fig_dir)
    make_fig3(args.res_dir, args.fig_dir)
    make_supp_figures(args.res_dir, args.fig_dir)
    print(f"Generated 6 prediction figures in {args.fig_dir}")


if __name__ == "__main__":
    main()
