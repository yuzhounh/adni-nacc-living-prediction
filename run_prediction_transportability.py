"""End-to-end dual-cohort fixed-horizon prediction, multimodal generational shift, UDS crosswalk, and rolling prospective pipeline."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import glob
import json
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from build_prediction_cohorts import (
    ADNI_FEATURE_SETS,
    ADNI_FSH_COLS,
    ADNI_FS7_COLS,
    NACC_FEATURE_SETS,
    TaskBundle,
    build_adni_tasks,
    build_nacc_tasks,
)
from prediction_engine import (
    apply_intercept_recalibration,
    evaluate_predictions,
    fit_prediction_model,
    predict_values,
)


ANNUAL_CUTOFF_YEARS = list(range(2010, 2026))
ROLLING_DEPLOY_YEARS = list(range(2011, 2023))
MODEL_FAMILIES = ("linear_l2", "hgb")


def make_doubling_grid(n_full: int, min_target: int) -> List[int]:
    sizes = [n_full]
    k = 1
    while True:
        val = int(np.floor(n_full / (2 ** k) + 0.5))
        if val < max(40, int(min_target * 0.7)):
            break
        if val not in sizes:
            sizes.append(val)
        k += 1
    return sorted(sizes)


def _mature_train_mask(df: pd.DataFrame, cutoff_dt: pd.Timestamp, win_hi_m: float) -> np.ndarray:
    """Strict administrative window closure: bl_dt + win_hi_m <= cutoff_dt."""
    return ((df["bl_dt"] + pd.to_timedelta(win_hi_m * 30.4375, unit="D")) <= cutoff_dt).to_numpy()


def run_axis1_trajectories_and_rolling(
    tasks: List[TaskBundle], n_reps_b: int, *, start_task_index: int = 0
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Axis 1: Fixed-holdout Trajectories A/B + Rolling Prospective (Expanding vs 5y Sliding vs Intercept Recalibration)."""
    rows_a, rows_b, rows_roll = [], [], []

    for t_idx, tb in enumerate(tasks, start=start_task_index):
        base_fset_name = "M0_Clinical" if tb.cohort == "ADNI" else "NACC_F0_Stable_Core"
        feat_cols = ADNI_FEATURE_SETS[base_fset_name] if tb.cohort == "ADNI" else NACC_FEATURE_SETS[base_fset_name]

        dev_full = tb.df[~tb.df["is_eval"]].copy().sort_values("subj_id").reset_index(drop=True)
        ev_full = tb.df[tb.df["is_eval"]].copy().sort_values("subj_id").reset_index(drop=True)
        assert len(set(dev_full["subj_id"]).intersection(set(ev_full["subj_id"]))) == 0

        X_ev = ev_full[feat_cols].to_numpy(dtype=np.float64)
        y_ev = ev_full["y"].to_numpy(dtype=np.float64)

        # Trajectory A: annual calendar cutoffs with strict window closure
        cutoffs = [pd.Timestamp(f"{yr}-12-31") for yr in ANNUAL_CUTOFF_YEARS] + [tb.final_cutoff]
        cut_labels = [str(yr) for yr in ANNUAL_CUTOFF_YEARS] + ["2026_final"]
        for cut_dt, cut_lbl in zip(cutoffs, cut_labels):
            mask = _mature_train_mask(dev_full, cut_dt, tb.win_hi_m)
            tr = dev_full.loc[mask]
            if len(tr) < 40:
                continue
            X_tr = tr[feat_cols].to_numpy(dtype=np.float64)
            y_tr = tr["y"].to_numpy(dtype=np.float64)
            for fam in MODEL_FAMILIES:
                m = fit_prediction_model(X_tr, y_tr, tb.task_type, fam, seed=20261123 + t_idx)
                if not m.valid_fit:
                    continue
                pred = predict_values(m, X_ev)
                met = evaluate_predictions(y_ev, pred, tb.task_type)
                row = {
                    "cohort": tb.cohort,
                    "task_id": tb.task_id,
                    "task_type": tb.task_type,
                    "feature_set": base_fset_name,
                    "model_family": fam,
                    "cutoff_label": cut_lbl,
                    "cutoff_date": str(cut_dt.date()),
                    "train_n": int(len(tr)),
                    "train_pos": int(np.sum(y_tr)) if tb.task_type == "binary" else 0,
                    "train_rate_or_mean": float(np.mean(y_tr)),
                }
                row.update(met)
                rows_a.append(row)

        # Trajectory B: chronological doubling on exact bl_dt
        min_target = 60 if tb.cohort == "ADNI" else 150
        sizes = make_doubling_grid(len(dev_full), min_target=min_target)
        dev_dt = dev_full.sort_values(["bl_dt", "subj_id"]).reset_index(drop=True)
        date_vals = dev_dt["bl_dt"].to_numpy()
        X_dt = dev_dt[feat_cols].to_numpy(dtype=np.float64)
        y_dt = dev_dt["y"].to_numpy(dtype=np.float64)
        _, first_idx, counts = np.unique(date_vals, return_index=True, return_counts=True)
        tie_groups = [(int(s), int(s + c)) for s, c in zip(first_idx, counts) if c > 1]
        rng = np.random.default_rng(20261123 + t_idx * 41)

        for sz in sizes:
            is_full = (sz == len(dev_dt))
            boundary_in_tie = False if is_full else (date_vals[sz - 1] == date_vals[sz])
            reps_here = 1 if (is_full or not boundary_in_tie) else (min(n_reps_b, 20) if sz >= 3000 else n_reps_b)

            for fam in MODEL_FAMILIES:
                reps_out = []
                for _ in range(reps_here):
                    if is_full:
                        X_sub, y_sub = dev_full[feat_cols].to_numpy(dtype=np.float64), dev_full["y"].to_numpy(dtype=np.float64)
                    else:
                        if not boundary_in_tie:
                            idx_sub = np.arange(sz)
                        else:
                            perm = np.arange(len(dev_dt))
                            for s_g, e_g in tie_groups:
                                if s_g < sz < e_g:
                                    perm[s_g:e_g] = rng.permutation(perm[s_g:e_g])
                            idx_sub = np.sort(perm[:sz])
                        sub_ids = dev_dt["subj_id"].iloc[idx_sub].to_numpy()
                        idx_ord = idx_sub[np.argsort(sub_ids)]
                        X_sub, y_sub = X_dt[idx_ord], y_dt[idx_ord]
                    m = fit_prediction_model(X_sub, y_sub, tb.task_type, fam, seed=20261123 + t_idx)
                    if not m.valid_fit:
                        continue
                    pred = predict_values(m, X_ev)
                    reps_out.append(evaluate_predictions(y_ev, pred, tb.task_type))
                if not reps_out:
                    continue
                dfr = pd.DataFrame(reps_out)
                row_b = {
                    "cohort": tb.cohort,
                    "task_id": tb.task_id,
                    "task_type": tb.task_type,
                    "feature_set": base_fset_name,
                    "model_family": fam,
                    "train_n": int(sz),
                    "n_reps_run": int(len(reps_out)),
                    "max_bl_date": str(pd.Timestamp(date_vals[sz - 1]).date()),
                }
                for col in dfr.columns:
                    v = dfr[col].to_numpy(dtype=np.float64)
                    v = v[np.isfinite(v)]
                    row_b[col] = float(np.mean(v)) if len(v) > 0 else float("nan")
                rows_b.append(row_b)

        # Verify zero-drift anchor B(N_full) == A(2026_final)
        for fam in MODEL_FAMILIES:
            a_f = [r for r in rows_a if r["task_id"] == tb.task_id and r["model_family"] == fam and r["cutoff_label"] == "2026_final"][0]
            b_f = [r for r in rows_b if r["task_id"] == tb.task_id and r["model_family"] == fam and r["train_n"] == len(dev_full)][0]
            key_m = "brier" if tb.task_type == "binary" else "mae"
            assert abs(a_f[key_m] - b_f[key_m]) < 1e-12, f"Zero-drift violated for {tb.task_id} {fam}"

        # Rolling Prospective Deployment: Expanding vs 5y Sliding vs Sentinel Intercept Recalibration
        all_df = tb.df.sort_values(["bl_dt", "subj_id"]).reset_index(drop=True)
        for yr in ROLLING_DEPLOY_YEARS:
            cut_dt = pd.Timestamp(f"{yr}-12-31")
            tr_mask = _mature_train_mask(all_df, cut_dt, tb.win_hi_m)
            tr_exp = all_df.loc[tr_mask].sort_values("subj_id")
            fut_all = all_df[all_df["bl_dt"] > cut_dt].sort_values(["bl_dt", "subj_id"]).reset_index(drop=True)
            if len(tr_exp) < 50 or len(fut_all) < 60:
                continue
            if tb.task_type == "binary" and (tr_exp["y"].sum() < 15 or fut_all["y"].sum() < 15):
                continue

            # Verify strict zero temporal overlap
            assert (tr_exp["bl_dt"] + pd.to_timedelta(tb.win_hi_m * 30.4375, unit="D") <= cut_dt).all()
            assert (fut_all["bl_dt"] > cut_dt).all()

            slide_start = pd.Timestamp(f"{yr - 5}-12-31")
            tr_slide = tr_exp[tr_exp["bl_dt"] > slide_start]

            # Sentinel recalibration split: earliest 20% (min 40, max 200) of future enrollees calibrate intercept,
            # evaluated on the strictly disjoint remaining future enrollees!
            n_sent = min(200, max(40, int(len(fut_all) * 0.20)))
            has_sentinel = (len(fut_all) - n_sent >= 40)
            if tb.task_type == "binary" and has_sentinel:
                if fut_all["y"].iloc[:n_sent].sum() < 5 or fut_all["y"].iloc[n_sent:].sum() < 10:
                    has_sentinel = False

            X_fut = fut_all[feat_cols].to_numpy(dtype=np.float64)
            y_fut = fut_all["y"].to_numpy(dtype=np.float64)

            for fam in MODEL_FAMILIES:
                m_exp = fit_prediction_model(tr_exp[feat_cols].to_numpy(float), tr_exp["y"].to_numpy(float), tb.task_type, fam, seed=20261123 + yr)
                if not m_exp.valid_fit:
                    continue
                p_exp = predict_values(m_exp, X_fut)
                met_exp = evaluate_predictions(y_fut, p_exp, tb.task_type)
                rows_roll.append({
                    "cohort": tb.cohort, "task_id": tb.task_id, "task_type": tb.task_type,
                    "deploy_year": yr, "strategy": "static_expanding", "model_family": fam,
                    "train_n": int(len(tr_exp)), "train_rate_or_mean": float(tr_exp["y"].mean()),
                    "eval_subset": "all_future", **met_exp,
                })

                # Also evaluate static_expanding & recalibrated on the EXACT same post-sentinel disjoint test set
                if has_sentinel:
                    p_sent, y_sent = p_exp[:n_sent], y_fut[:n_sent]
                    p_rem, y_rem = p_exp[n_sent:], y_fut[n_sent:]
                    p_rec = apply_intercept_recalibration(y_sent, p_sent, p_rem, tb.task_type)
                    met_rem_raw = evaluate_predictions(y_rem, p_rem, tb.task_type)
                    met_rem_rec = evaluate_predictions(y_rem, p_rec, tb.task_type)
                    rows_roll.append({
                        "cohort": tb.cohort, "task_id": tb.task_id, "task_type": tb.task_type,
                        "deploy_year": yr, "strategy": "static_expanding_post_sentinel", "model_family": fam,
                        "train_n": int(len(tr_exp)), "train_rate_or_mean": float(tr_exp["y"].mean()),
                        "eval_subset": f"post_sentinel(n_cal={n_sent})", **met_rem_raw,
                    })
                    rows_roll.append({
                        "cohort": tb.cohort, "task_id": tb.task_id, "task_type": tb.task_type,
                        "deploy_year": yr, "strategy": "intercept_recalibrated", "model_family": fam,
                        "train_n": int(len(tr_exp)), "train_rate_or_mean": float(tr_exp["y"].mean()),
                        "eval_subset": f"post_sentinel(n_cal={n_sent})", **met_rem_rec,
                    })

                if len(tr_slide) >= 50 and (tb.task_type == "continuous" or tr_slide["y"].sum() >= 15):
                    m_sl = fit_prediction_model(tr_slide[feat_cols].to_numpy(float), tr_slide["y"].to_numpy(float), tb.task_type, fam, seed=20261123 + yr)
                    if m_sl.valid_fit:
                        p_sl = predict_values(m_sl, X_fut)
                        met_sl = evaluate_predictions(y_fut, p_sl, tb.task_type)
                        rows_roll.append({
                            "cohort": tb.cohort, "task_id": tb.task_id, "task_type": tb.task_type,
                            "deploy_year": yr, "strategy": "sliding_5y", "model_family": fam,
                            "train_n": int(len(tr_slide)), "train_rate_or_mean": float(tr_slide["y"].mean()),
                            "eval_subset": "all_future", **met_sl,
                        })

    return rows_a, rows_b, rows_roll


def run_axis2_adni_multimodal_and_pipeline(adni_tasks: List[TaskBundle]) -> List[Dict]:
    """Axis 2: ADNI multimodal generational ladder (20y FS7 vs Historical FS; ADNIGO/2->ADNI3 Amyloid PET & CSF; ADNI3->late Tau/Plasma)."""
    rows: List[Dict] = []

    for tb in adni_tasks:
        df = tb.df.copy()

        # Stratum 1 (Full 20y): ADNI1 -> ADNIGO/2/3/4 AND fixed 30% holdout across all phases
        # Comparing the clinical baseline with unified and historical FreeSurfer panels
        scenarios = [
            ("full_20y_holdout", df[~df["is_eval"]], df[df["is_eval"]],
             ["M0_Clinical", "M2_Clin_FS7", "M3_Clin_FSHist"]),
            ("prospective_ADNI1_to_GO23", df[df["phase_ver"] == "ADNI1"], df[df["phase_ver"].isin(["ADNIGO", "ADNI2", "ADNI3", "ADNI4"])],
             ["M0_Clinical", "M2_Clin_FS7", "M3_Clin_FSHist"]),
            ("prospective_ADNI1GO2_to_ADNI34", df[df["phase_ver"].isin(["ADNI1", "ADNIGO", "ADNI2"])], df[df["phase_ver"].isin(["ADNI3", "ADNI4"])],
             ["M0_Clinical", "M2_Clin_FS7", "M3_Clin_FSHist"]),
            # Stratum 2 (Molecular era: ADNIGO/2 -> ADNI3/4 where Amyloid PET & CSF are active)
            ("molecular_era_GO2_to_ADNI34", df[df["phase_ver"].isin(["ADNIGO", "ADNI2"])], df[df["phase_ver"].isin(["ADNI3", "ADNI4"])],
             ["M0_Clinical", "M2_Clin_FS7", "M4_Clin_FS7_AmyPET", "M5_Clin_FS7_CSF"]),
            ("molecular_era_GO23_holdout", df[df["phase_ver"].isin(["ADNIGO", "ADNI2", "ADNI3"]) & (~df["is_eval"])],
             df[df["phase_ver"].isin(["ADNIGO", "ADNI2", "ADNI3"]) & (df["is_eval"])],
             ["M0_Clinical", "M2_Clin_FS7", "M4_Clin_FS7_AmyPET", "M5_Clin_FS7_CSF"]),
            # Stratum 3 (Modern Tau PET & Plasma era: ADNI3/4 internal holdout)
            ("modern_ADNI34_holdout", df[df["phase_ver"].isin(["ADNI3", "ADNI4"]) & (~df["is_eval"])],
             df[df["phase_ver"].isin(["ADNI3", "ADNI4"]) & (df["is_eval"])],
             ["M0_Clinical", "M2_Clin_FS7", "M4_Clin_FS7_AmyPET", "M6_Clin_FS7_TauPET", "M7_Clin_FS7_Plasma"]),
        ]

        for scen_name, tr_df, te_df, fset_list in scenarios:
            if len(tr_df) < 40 or len(te_df) < 30:
                continue
            if tb.task_type == "binary" and (tr_df["y"].sum() < 10 or te_df["y"].sum() < 8):
                continue
            for fset_name in fset_list:
                fcols = ADNI_FEATURE_SETS[fset_name]
                # Record modality availability in train and test
                tr_avail = float(tr_df[fcols].notna().mean().mean() * 100.0)
                te_avail = float(te_df[fcols].notna().mean().mean() * 100.0)
                # Last modality column coverage specifically
                last_col = fcols[-1]
                tr_mod_cov = float(tr_df[last_col].notna().mean() * 100.0)
                te_mod_cov = float(te_df[last_col].notna().mean() * 100.0)

                mri_cols = [col for col in fcols if col in ADNI_FS7_COLS or col in ADNI_FSH_COLS]
                train_mri_n = int(tr_df[mri_cols].notna().any(axis=1).sum()) if mri_cols else None
                test_mri_n = int(te_df[mri_cols].notna().any(axis=1).sum()) if mri_cols else None
                # An MRI panel cannot be evaluated if this modality is absent throughout either split.
                supported = train_mri_n != 0 and test_mri_n != 0
                for fam in MODEL_FAMILIES:
                    met = {}
                    if supported:
                        m = fit_prediction_model(tr_df[fcols].to_numpy(float), tr_df["y"].to_numpy(float), tb.task_type, fam, seed=20261123)
                        if not m.valid_fit:
                            continue
                        pred = predict_values(m, te_df[fcols].to_numpy(float))
                        met = evaluate_predictions(te_df["y"].to_numpy(float), pred, tb.task_type)
                    rows.append({
                        "task_id": tb.task_id, "task_type": tb.task_type,
                        "scenario": scen_name, "feature_set": fset_name, "model_family": fam,
                        "train_n": int(len(tr_df)), "test_n": int(len(te_df)),
                        "train_mri_any_n": train_mri_n, "test_mri_any_n": test_mri_n,
                        "evaluation_status": "evaluated" if supported else "mri_unavailable",
                        "train_last_mod_cov_pct": round(tr_mod_cov, 1),
                        "test_last_mod_cov_pct": round(te_mod_cov, 1),
                        "train_overall_cov_pct": round(tr_avail, 1),
                        "test_overall_cov_pct": round(te_avail, 1),
                        **met,
                    })
    return rows


def run_axis3_nacc_uds_switch(nacc_tasks: List[TaskBundle]) -> List[Dict]:
    """Axis 3: NACC UDS 1/2 (2005-2014) -> UDS 3 (2015-2023) hard battery replacement vs Monsell (2016) crosswalk."""
    rows: List[Dict] = []
    for tb in nacc_tasks:
        df = tb.df
        scenarios = [
            ("within_UDS12_holdout", df[df["phase_ver"].isin(["UDS1", "UDS2"]) & (~df["is_eval"])],
             df[df["phase_ver"].isin(["UDS1", "UDS2"]) & (df["is_eval"])]),
            ("cross_era_UDS12_to_UDS3", df[df["phase_ver"].isin(["UDS1", "UDS2"])],
             df[df["phase_ver"] == "UDS3"]),
            ("pooled_all_UDS_holdout", df[~df["is_eval"]], df[df["is_eval"]]),
        ]
        for scen_name, tr_df, te_df in scenarios:
            if len(tr_df) < 100 or len(te_df) < 100:
                continue
            for fset_name, fcols in NACC_FEATURE_SETS.items():
                for fam in MODEL_FAMILIES:
                    m = fit_prediction_model(tr_df[fcols].to_numpy(float), tr_df["y"].to_numpy(float), tb.task_type, fam, seed=20261123)
                    if not m.valid_fit:
                        continue
                    pred = predict_values(m, te_df[fcols].to_numpy(float))
                    met = evaluate_predictions(te_df["y"].to_numpy(float), pred, tb.task_type)
                    rows.append({
                        "task_id": tb.task_id, "task_type": tb.task_type,
                        "scenario": scen_name, "feature_set": fset_name, "model_family": fam,
                        "train_n": int(len(tr_df)), "test_n": int(len(te_df)),
                        **met,
                    })
    return rows


def run_axis4_adni_snapshot_fidelity(adni_raw_dir: str, adni_extract_dir: str, adni_tasks: List[TaskBundle]) -> List[Dict]:
    """Axis 4: Real ADNI historical snapshots (ADNIMERGE 2023-09 vs truncated 2025-07) fixed-horizon prediction audit."""
    am23_candidates = sorted(glob.glob(os.path.join(adni_raw_dir, "ADNIMERGE*.csv")))
    if not am23_candidates:
        raise FileNotFoundError(f"No ADNIMERGE*.csv found under {adni_raw_dir}")
    am23 = pd.read_csv(am23_candidates[-1], low_memory=False)
    am25 = pd.read_csv(os.path.join(adni_extract_dir, "v2025_07", "csv", "adnimerge.csv"), low_memory=False).rename(
        columns={"DX.bl": "DX_bl", "CDRSB.bl": "CDRSB_bl", "FAQ.bl": "FAQ_bl", "MMSE.bl": "MMSE_bl"}
    )
    cut1 = pd.Timestamp("2023-08-31")
    t_map = {t.task_id: t for t in adni_tasks}
    rows: List[Dict] = []

    def _prep_am(df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["RID"] = pd.to_numeric(d["RID"], errors="coerce")
        d["visit_dt"] = pd.to_datetime(d["EXAMDATE"], errors="coerce")
        d = d.dropna(subset=["RID", "visit_dt"]).copy()
        d["subj_id"] = d["RID"].astype(int).map(lambda r: f"ADNI_{r:05d}")
        d["dx_num"] = d["DX"].astype(str).str.strip().map({"CN": 1, "MCI": 2, "Dementia": 3})
        d["cdrsb_v"] = pd.to_numeric(d["CDRSB"], errors="coerce")
        d["faq_v"] = pd.to_numeric(d["FAQ"], errors="coerce")
        return d[d["visit_dt"] <= cut1]

    p23 = _prep_am(am23)
    p25 = _prep_am(am25)
    fcols = ADNI_FEATURE_SETS["M0_Clinical"]

    for tid in ("ADNI_T1_mci_dem_24m", "ADNI_T2_mci_dem_36m", "ADNI_T3_cdrsb_24m"):
        tb = t_map[tid]
        ev_df = tb.df[tb.df["is_eval"]].copy()
        dev_base = tb.df[~tb.df["is_eval"]].copy()
        # Only subjects whose window closed <= 2023-08-31
        dev_base = dev_base[_mature_train_mask(dev_base, cut1, tb.win_hi_m)].copy()

        for tag, snap in [("real_adnimerge_2023_09", p23), ("trunc_adnimerge_2025_07", p25)]:
            m_df = snap.merge(dev_base[["subj_id", "bl_dt"]], on="subj_id", how="inner")
            m_df["fu_m"] = (m_df["visit_dt"] - m_df["bl_dt"]).dt.days / 30.4375
            if tb.task_type == "binary":
                pos = m_df[m_df["fu_m"] > 0]
                ev_t = pos[pos["dx_num"] == 3].groupby("subj_id")["fu_m"].min()
                mf = pos.groupby("subj_id")["fu_m"].max()
                tr = dev_base.set_index("subj_id").copy()
                tr["_ev"] = ev_t
                tr["_mf"] = mf
                tr["y_snap"] = np.where(tr["_ev"] <= tb.win_hi_m, 1.0, np.where(tr["_mf"] >= tb.win_lo_m, 0.0, np.nan))
                tr = tr.dropna(subset=["y_snap"]).reset_index()
            else:
                w = m_df[(m_df["fu_m"] >= 21.0) & (m_df["fu_m"] <= 27.0)].dropna(subset=["cdrsb_v"]).copy()
                w["dist"] = (w["fu_m"] - 24.0).abs()
                y_s = w.sort_values(["subj_id", "dist", "fu_m"]).groupby("subj_id")["cdrsb_v"].first()
                tr = dev_base.set_index("subj_id").copy()
                tr["y_snap"] = y_s
                tr = tr.dropna(subset=["y_snap"]).reset_index()

            for fam in MODEL_FAMILIES:
                m = fit_prediction_model(tr[fcols].to_numpy(float), tr["y_snap"].to_numpy(float), tb.task_type, fam, seed=20261123)
                if not m.valid_fit:
                    continue
                pred = predict_values(m, ev_df[fcols].to_numpy(float))
                met = evaluate_predictions(ev_df["y"].to_numpy(float), pred, tb.task_type)
                rows.append({
                    "task_id": tid, "task_type": tb.task_type, "source_tag": tag, "model_family": fam,
                    "cutoff_date": "2023-08-31", "train_n": int(len(tr)),
                    "train_rate_or_mean": float(tr["y_snap"].mean()), **met,
                })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-Cohort ADNI and NACC Fixed-Horizon Prediction and Generational Transportability Pipeline")
    parser.add_argument("--adni-raw-dir", default=os.environ.get("ADNI_RAW_DIR", "data/raw/adni_route_a"))
    parser.add_argument("--adni-extract-dir", default=os.environ.get("ADNI_EXTRACT_DIR", "data/raw/adni_extract"))
    parser.add_argument("--nacc-parquet", default=os.environ.get("NACC_PARQUET", "data/raw/nacc/investigator_nacc75.parquet"))
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--n-reps", type=int, default=50)
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    n_reps = 5 if args.pilot else args.n_reps
    mode_tag = "pilot" if args.pilot else "full"
    print(f"=== Dual-Cohort Prediction Pipeline ({mode_tag}, n_reps_B={n_reps}) ===", flush=True)

    adni_tasks, adni_meta = build_adni_tasks(args.adni_raw_dir, args.adni_extract_dir)
    nacc_tasks, nacc_meta = build_nacc_tasks(args.nacc_parquet)
    print(f"Built ADNI & NACC tasks in {time.time() - t0:.1f}s.", flush=True)
    print("  ADNI tasks:", adni_meta, flush=True)
    print("  NACC tasks:", nacc_meta, flush=True)

    t1 = time.time()
    rows_a, rows_b, rows_roll = run_axis1_trajectories_and_rolling(adni_tasks + nacc_tasks, n_reps_b=n_reps)
    print(f"Axis 1 (Trajectories A/B + Rolling + Recalibration) done in {time.time() - t1:.1f}s (A={len(rows_a)}, B={len(rows_b)}, Roll={len(rows_roll)})", flush=True)

    t2 = time.time()
    rows_mm = run_axis2_adni_multimodal_and_pipeline(adni_tasks)
    print(f"Axis 2 (ADNI Multimodal & FS7 vs FSHist) done in {time.time() - t2:.1f}s ({len(rows_mm)} rows)", flush=True)

    t3 = time.time()
    rows_uds = run_axis3_nacc_uds_switch(nacc_tasks)
    print(f"Axis 3 (NACC UDS 2->3 Switch vs Crosswalk) done in {time.time() - t3:.1f}s ({len(rows_uds)} rows)", flush=True)

    t4 = time.time()
    rows_fid = run_axis4_adni_snapshot_fidelity(args.adni_raw_dir, args.adni_extract_dir, adni_tasks)
    print(f"Axis 4 (ADNI Real Snapshot Fidelity) done in {time.time() - t4:.1f}s ({len(rows_fid)} rows)", flush=True)

    sub_dir = os.path.join(args.out_dir, f"prediction_{mode_tag}")
    os.makedirs(sub_dir, exist_ok=True)
    pd.DataFrame(rows_a).to_csv(os.path.join(sub_dir, "trajectory_a_calendar_cutoff.csv"), index=False)
    pd.DataFrame(rows_b).to_csv(os.path.join(sub_dir, "trajectory_b_chronological_doubling.csv"), index=False)
    pd.DataFrame(rows_roll).to_csv(os.path.join(sub_dir, "rolling_prospective_recalibration.csv"), index=False)
    pd.DataFrame(rows_mm).to_csv(os.path.join(sub_dir, "adni_multimodal_pipeline_shift.csv"), index=False)
    pd.DataFrame(rows_uds).to_csv(os.path.join(sub_dir, "nacc_uds_switch_crosswalk.csv"), index=False)
    pd.DataFrame(rows_fid).to_csv(os.path.join(sub_dir, "adni_real_snapshot_fidelity.csv"), index=False)

    meta = {
        "mode": mode_tag,
        "n_reps_b": n_reps,
        "elapsed_seconds": round(time.time() - t0, 2),
        "adni_meta": adni_meta,
        "nacc_meta": nacc_meta,
    }
    with open(os.path.join(sub_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\n=== Prediction Pipeline ({mode_tag}) FINISHED in {time.time() - t0:.1f}s -> {sub_dir} ===", flush=True)


if __name__ == "__main__":
    main()
