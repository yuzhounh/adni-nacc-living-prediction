"""Read-only dual-cohort builder with strict administrative window closure for dual-cohort ADNI/NACC fixed-horizon prediction."""
from __future__ import annotations

import glob
import hashlib
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from prediction_engine import apply_monsell_moca_to_mmse


ADNI_PHASES = ("ADNI1", "ADNIGO", "ADNI2", "ADNI3", "ADNI4")
FAQ_ITEMS_NACC = [
    "BILLS", "TAXES", "SHOPPING", "GAMES", "STOVE",
    "MEALPREP", "EVENTS", "PAYATTN", "REMDATES", "TRAVEL",
]

ADNI_M0_CLIN = ["age", "sex_male", "educ", "cdrsb", "faq", "mmse", "ldel", "traila", "trailb", "animals"]
ADNI_M1_APOE = ADNI_M0_CLIN + ["apoe4_count"]
ADNI_FS7_COLS = ["fs7_hipp_icv", "fs7_ent_icv", "fs7_ent_thick", "fs7_vent_icv", "fs7_midtemp_thick"]
ADNI_FSH_COLS = ["fsh_hipp_icv", "fsh_ent_icv", "fsh_ent_thick", "fsh_vent_icv", "fsh_midtemp_thick"]
ADNI_AMY_COLS = ["amy_centiloids", "amy_suvr"]
ADNI_CSF_COLS = ["csf_abeta42", "csf_ptau", "csf_tau", "csf_ptau_ab42"]
ADNI_TAU_COLS = ["tau_meta_suvr", "tau_ent_suvr"]
ADNI_PLASMA_COLS = ["pl_pt217_ab42", "pl_ab42_ab40", "pl_nfl", "pl_gfap"]

ADNI_FEATURE_SETS = {
    "M0_Clinical": ADNI_M0_CLIN,
    "M1_Clin_APOE": ADNI_M1_APOE,
    "M2_Clin_APOE_FS7": ADNI_M1_APOE + ADNI_FS7_COLS,
    "M3_Clin_APOE_FSHist": ADNI_M1_APOE + ADNI_FSH_COLS,
    "M4_Clin_APOE_FS7_AmyPET": ADNI_M1_APOE + ADNI_FS7_COLS + ADNI_AMY_COLS,
    "M5_Clin_APOE_FS7_CSF": ADNI_M1_APOE + ADNI_FS7_COLS + ADNI_CSF_COLS,
    "M6_Clin_APOE_FS7_TauPET": ADNI_M1_APOE + ADNI_FS7_COLS + ADNI_TAU_COLS,
    "M7_Clin_APOE_FS7_Plasma": ADNI_M1_APOE + ADNI_FS7_COLS + ADNI_PLASMA_COLS,
}

NACC_STABLE_CORE = [
    "age", "sex_male", "educ", "apoe4_count", "cdrsb", "faq", "gds", "traila", "trailb", "animals", "veg"
]
NACC_FEATURE_SETS = {
    "NACC_F0_Stable_Core": NACC_STABLE_CORE,
    "NACC_F1_Naive_MMSE_MoCA": NACC_STABLE_CORE + ["mmse", "moca"],
    "NACC_F2_Naive_Full_UDS_Switch": NACC_STABLE_CORE + ["mmse", "moca", "memunits", "craftdre"],
    "NACC_F3_Crosswalk_Harmonized": NACC_STABLE_CORE + ["mmse_crosswalk"],
}


@dataclass
class TaskBundle:
    cohort: str
    task_id: str
    label: str
    task_type: str  # "binary" or "continuous"
    horizon_months: float
    win_lo_m: float
    win_hi_m: float
    final_cutoff: pd.Timestamp
    df: pd.DataFrame  # subjects with bl_dt + win_hi <= final_cutoff and valid outcome y; has subj_id, bl_dt, phase_ver, is_eval, y, + features


def _clean_range(s: pd.Series, lo: float, hi: float) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    return v.where((v >= lo) & (v <= hi), np.nan)


def _parse_apoe4(s: pd.Series) -> pd.Series:
    def _one(val):
        if pd.isna(val):
            return np.nan
        t = str(val).strip()
        return np.nan if t in ("", "nan", "None") else float(t.count("4"))
    return s.map(_one)


def _deterministic_holdout(ids: pd.Series, strata: pd.Series, seed_tag: str, frac: float = 0.30) -> np.ndarray:
    df = pd.DataFrame({"id": ids.astype(str).values, "s": strata.astype(str).values})
    df["_h"] = [hashlib.sha256(f"{seed_tag}|{x}".encode("utf-8")).hexdigest() for x in df["id"]]
    is_eval = np.zeros(len(df), dtype=bool)
    for _, grp in df.groupby("s", sort=True):
        ord_idx = grp.sort_values(["_h", "id"]).index.values
        n_ev = int(np.floor(len(ord_idx) * frac + 0.5))
        if len(ord_idx) >= 2 and n_ev == 0:
            n_ev = 1
        is_eval[ord_idx[:n_ev]] = True
    return is_eval


def _load_fs(csv_path: str, base_bl: pd.DataFrame, prefix: str) -> pd.DataFrame:
    cols = [
        "RID", "EXAMDATE", "ST10CV", "ST29SV", "ST88SV", "ST24CV", "ST83CV",
        "ST24TA", "ST83TA", "ST37SV", "ST96SV", "ST30SV", "ST89SV", "ST40TA", "ST99TA",
    ]
    fs = pd.read_csv(csv_path, usecols=cols, low_memory=False)
    fs["RID"] = pd.to_numeric(fs["RID"], errors="coerce")
    fs["visit_dt"] = pd.to_datetime(fs["EXAMDATE"], errors="coerce")
    fs = fs.dropna(subset=["RID", "visit_dt"]).copy()
    fs["RID"] = fs["RID"].astype(int)
    fs = fs.merge(base_bl[["RID", "bl_dt"]], on="RID", how="inner")
    fs["diff"] = (fs["visit_dt"] - fs["bl_dt"]).dt.days.abs()
    fs = fs[fs["diff"] <= 180].sort_values(["RID", "diff"])

    icv = _clean_range(fs["ST10CV"], 5e5, 3e6)
    hipp = _clean_range(fs["ST29SV"], 500, 15000) + _clean_range(fs["ST88SV"], 500, 15000)
    ent_v = _clean_range(fs["ST24CV"], 200, 10000) + _clean_range(fs["ST83CV"], 200, 10000)
    ent_t = 0.5 * (_clean_range(fs["ST24TA"], 0.5, 6.0) + _clean_range(fs["ST83TA"], 0.5, 6.0))
    vent = (
        _clean_range(fs["ST37SV"], 100, 200000) + _clean_range(fs["ST96SV"], 100, 200000)
        + _clean_range(fs["ST30SV"], 0, 50000) + _clean_range(fs["ST89SV"], 0, 50000)
    )
    mid_t = 0.5 * (_clean_range(fs["ST40TA"], 0.5, 6.0) + _clean_range(fs["ST99TA"], 0.5, 6.0))

    fs[f"{prefix}_hipp_icv"] = (hipp / icv) * 1000.0
    fs[f"{prefix}_ent_icv"] = (ent_v / icv) * 1000.0
    fs[f"{prefix}_ent_thick"] = ent_t
    fs[f"{prefix}_vent_icv"] = (vent / icv) * 1000.0
    fs[f"{prefix}_midtemp_thick"] = mid_t
    out_cols = [f"{prefix}_hipp_icv", f"{prefix}_ent_icv", f"{prefix}_ent_thick", f"{prefix}_vent_icv", f"{prefix}_midtemp_thick"]
    fs["_ok"] = fs[f"{prefix}_hipp_icv"].notna().astype(int)
    fs = fs.sort_values(["RID", "_ok", "diff"], ascending=[True, False, True])
    return fs.groupby("RID", as_index=False).first()[["RID"] + out_cols]


def _nearest_bl_table(csv_path: str, base_bl: pd.DataFrame, dcol: str, col_map: Dict[str, Tuple[str, float, float]], max_days: int = 180) -> pd.DataFrame:
    use = ["RID", dcol] + list(col_map.keys())
    df = pd.read_csv(csv_path, usecols=use, low_memory=False)
    df["RID"] = pd.to_numeric(df["RID"], errors="coerce")
    df["visit_dt"] = pd.to_datetime(df[dcol], errors="coerce")
    df = df.dropna(subset=["RID", "visit_dt"]).copy()
    df["RID"] = df["RID"].astype(int)
    df = df.merge(base_bl[["RID", "bl_dt"]], on="RID", how="inner")
    df["diff"] = (df["visit_dt"] - df["bl_dt"]).dt.days.abs()
    df = df[df["diff"] <= max_days].sort_values(["RID", "diff"])
    out_cols = []
    for raw_c, (new_c, lo, hi) in col_map.items():
        df[new_c] = _clean_range(df[raw_c], lo, hi)
        out_cols.append(new_c)
    df["_has"] = df[out_cols[0]].notna().astype(int)
    df = df.sort_values(["RID", "_has", "diff"], ascending=[True, False, True])
    return df.groupby("RID", as_index=False).first()[["RID"] + out_cols]


def build_adni_tasks(adni_raw_dir: str, adni_extract_dir: str) -> Tuple[List[TaskBundle], Dict]:
    """Build 4 strict window-closed ADNI fixed-horizon tasks with clinical, APOE, FS7, historical FS, Amyloid/Tau PET, CSF, and Plasma."""
    v26 = os.path.join(adni_extract_dir, "v2026_10", "csv")
    adsl = pd.read_csv(os.path.join(v26, "ADSL.csv"), low_memory=False)
    adsl["RID"] = pd.to_numeric(adsl["SUBJID"], errors="coerce")
    enrl = adsl[(adsl["ENRLFL"] == "Y") & (adsl["ORIGPROT"].isin(ADNI_PHASES))].dropna(subset=["RID"]).drop_duplicates("RID").copy()
    enrl["RID"] = enrl["RID"].astype(int)

    dx_candidates = sorted(glob.glob(os.path.join(adni_raw_dir, "DXSUM*.csv")))
    if not dx_candidates:
        raise FileNotFoundError(f"No DXSUM*.csv found under {adni_raw_dir}")
    dx = pd.read_csv(dx_candidates[-1], low_memory=False)
    dx["RID"] = pd.to_numeric(dx["RID"], errors="coerce")
    dx["visit_dt"] = pd.to_datetime(dx["EXAMDATE"], errors="coerce")
    dx["dx"] = pd.to_numeric(dx["DIAGNOSIS"], errors="coerce")
    dx = dx[dx["RID"].isin(enrl["RID"]) & dx["visit_dt"].notna() & dx["dx"].isin([1, 2, 3])].copy()
    dx["RID"] = dx["RID"].astype(int)
    dx = dx.sort_values(["RID", "visit_dt"])

    bl_dx = dx.groupby("RID", as_index=False).first().rename(columns={"visit_dt": "bl_dt", "dx": "bl_dx"})
    base = enrl[["RID", "ORIGPROT", "AGE", "SEX", "EDUC", "APOE"]].merge(bl_dx[["RID", "bl_dt", "bl_dx"]], on="RID", how="inner")

    demog = pd.read_csv(os.path.join(v26, "PTDEMOG.csv"), usecols=["RID", "VISDATE", "PTEDUCAT"], low_memory=False)
    demog = demog.sort_values(["RID", "VISDATE"]).groupby("RID", as_index=False).first()
    apoe_tab = pd.read_csv(os.path.join(v26, "APOERES.csv"), usecols=["RID", "GENOTYPE"], low_memory=False).dropna(subset=["GENOTYPE"]).drop_duplicates("RID")
    base = base.merge(demog[["RID", "PTEDUCAT"]], on="RID", how="left").merge(apoe_tab, on="RID", how="left")

    base["age"] = _clean_range(base["AGE"], 40, 110)
    base["sex_male"] = np.where(base["SEX"] == "Male", 1.0, np.where(base["SEX"] == "Female", 0.0, np.nan))
    base["educ"] = _clean_range(base["EDUC"], 0, 30).fillna(_clean_range(base["PTEDUCAT"], 0, 30))
    base["apoe4_count"] = _parse_apoe4(base["APOE"]).fillna(_parse_apoe4(base["GENOTYPE"]))

    adqs = pd.read_csv(os.path.join(v26, "ADQS.csv"), usecols=["SUBJID", "PARAMCD", "AVAL", "ADT", "ABLFL"], low_memory=False)
    adqs["RID"] = pd.to_numeric(adqs["SUBJID"], errors="coerce")
    adqs = adqs[adqs["RID"].isin(base["RID"]) & adqs["PARAMCD"].isin(["CDRSB", "FAQTOTAL", "MMSCORE", "LDELTOTL", "TRABSCOR"])].copy()
    adqs["RID"] = adqs["RID"].astype(int)
    adqs["visit_dt"] = pd.to_datetime(adqs["ADT"], errors="coerce")
    adqs["AVAL"] = pd.to_numeric(adqs["AVAL"], errors="coerce")
    adqs = adqs.dropna(subset=["AVAL", "visit_dt"])

    base = base.set_index("RID")
    for pcd, cname, lo, hi in [
        ("CDRSB", "cdrsb", 0.0, 18.0),
        ("FAQTOTAL", "faq", 0.0, 30.0),
        ("MMSCORE", "mmse", 0.0, 30.0),
        ("LDELTOTL", "ldel", 0.0, 25.0),
        ("TRABSCOR", "trailb", 0.0, 300.0),
    ]:
        sub = adqs[adqs["PARAMCD"] == pcd].copy()
        sub["val"] = _clean_range(sub["AVAL"], lo, hi)
        sub = sub.dropna(subset=["val"]).merge(base[["bl_dt"]].reset_index(), on="RID", how="inner")
        sub["diff"] = (sub["visit_dt"] - sub["bl_dt"]).dt.days.abs()
        sub["is_abl"] = (sub["ABLFL"] == "Y").astype(int)
        sub = sub[(sub["is_abl"] == 1) | (sub["diff"] <= 180)].sort_values(["RID", "is_abl", "diff"], ascending=[True, False, True])
        base[cname] = sub.groupby("RID")["val"].first()

    nb = pd.read_csv(os.path.join(v26, "NEUROBAT.csv"), usecols=["RID", "VISDATE", "TRAASCOR", "TRABSCOR", "CATANIMSC"], low_memory=False)
    nb["RID"] = pd.to_numeric(nb["RID"], errors="coerce")
    nb = nb[nb["RID"].isin(base.index)].copy()
    nb["RID"] = nb["RID"].astype(int)
    nb["visit_dt"] = pd.to_datetime(nb["VISDATE"], errors="coerce")
    nb = nb.dropna(subset=["visit_dt"]).merge(base[["bl_dt"]].reset_index(), on="RID", how="inner")
    nb["diff"] = (nb["visit_dt"] - nb["bl_dt"]).dt.days.abs()
    nb = nb[nb["diff"] <= 180].sort_values(["RID", "diff"])
    for raw_c, out_c, lo, hi in [("TRAASCOR", "traila", 0.0, 150.0), ("CATANIMSC", "animals", 0.0, 77.0), ("TRABSCOR", "trailb_nb", 0.0, 300.0)]:
        tmp = nb.assign(_v=_clean_range(nb[raw_c], lo, hi)).dropna(subset=["_v"]).groupby("RID")["_v"].first()
        if out_c == "trailb_nb":
            base["trailb"] = base["trailb"].fillna(tmp)
        else:
            base[out_c] = tmp

    base = base.reset_index()

    # Structural MRI (Unified FS7 + Historical phase-native FS)
    base = base.merge(_load_fs(os.path.join(v26, "UCSFFSX7.csv"), base[["RID", "bl_dt"]], "fs7"), on="RID", how="left")
    fs_h = pd.concat([
        _load_fs(os.path.join(v26, "UCSFFSX.csv"), base[base["ORIGPROT"] == "ADNI1"][["RID", "bl_dt"]], "fsh"),
        _load_fs(os.path.join(v26, "UCSFFSX51.csv"), base[base["ORIGPROT"].isin(["ADNIGO", "ADNI2"])][["RID", "bl_dt"]], "fsh"),
        _load_fs(os.path.join(v26, "UCSFFSX6.csv"), base[base["ORIGPROT"] == "ADNI3"][["RID", "bl_dt"]], "fsh"),
        _load_fs(os.path.join(v26, "UCSFFSX7.csv"), base[base["ORIGPROT"] == "ADNI4"][["RID", "bl_dt"]], "fsh"),
    ], ignore_index=True).drop_duplicates("RID")
    base = base.merge(fs_h, on="RID", how="left")

    # Molecular modalities (baseline <= 180d)
    amy_df = _nearest_bl_table(
        os.path.join(v26, "UCBERKELEY_AMY_6MM.csv"), base[["RID", "bl_dt"]], "SCANDATE",
        {"CENTILOIDS": ("amy_centiloids", -100.0, 300.0), "SUMMARY_SUVR": ("amy_suvr", 0.5, 4.0)},
    )
    tau_df = _nearest_bl_table(
        os.path.join(v26, "UCBERKELEY_TAU_6MM.csv"), base[["RID", "bl_dt"]], "SCANDATE",
        {"META_TEMPORAL_SUVR": ("tau_meta_suvr", 0.5, 5.0), "CTX_ENTORHINAL_SUVR": ("tau_ent_suvr", 0.5, 5.0)},
    )
    csf_df = _nearest_bl_table(
        os.path.join(v26, "UPENNBIOMK_ROCHE_ELECSYS.csv"), base[["RID", "bl_dt"]], "EXAMDATE",
        {"ABETA42": ("csf_abeta42", 50.0, 5000.0), "PTAU": ("csf_ptau", 1.0, 300.0), "TAU": ("csf_tau", 20.0, 3000.0)},
    )
    csf_df["csf_ptau_ab42"] = csf_df["csf_ptau"] / np.maximum(csf_df["csf_abeta42"], 1.0)
    pl_df = _nearest_bl_table(
        os.path.join(v26, "UPENN_PLASMA_FUJIREBIO_QUANTERIX.csv"), base[["RID", "bl_dt"]], "EXAMDATE",
        {"pT217_AB42_F": ("pl_pt217_ab42", 0.0, 50.0), "AB42_AB40_F": ("pl_ab42_ab40", 0.0, 2.0), "NfL_Q": ("pl_nfl", 0.5, 500.0), "GFAP_Q": ("pl_gfap", 5.0, 2000.0)},
    )
    for mdf in (amy_df, tau_df, csf_df, pl_df):
        base = base.merge(mdf, on="RID", how="left")

    base["subj_id"] = base["RID"].map(lambda r: f"ADNI_{int(r):05d}")
    base["phase_ver"] = base["ORIGPROT"].astype(str)
    base["bl_year"] = base["bl_dt"].dt.year.astype(int)
    base["stratum"] = base["phase_ver"] + "_" + base["bl_dx"].astype(int).astype(str)
    base["is_eval"] = _deterministic_holdout(base["subj_id"], base["stratum"], "LC03-adni-pred-eval-20261123", frac=0.30)

    final_cut = pd.Timestamp("2026-11-20")

    # Build strict window-closed longitudinal outcomes
    dx_m = dx.merge(base[["RID", "bl_dt", "bl_dx"]], on="RID", how="inner")
    dx_m["fu_m"] = (dx_m["visit_dt"] - dx_m["bl_dt"]).dt.days / 30.4375
    dx_pos = dx_m[dx_m["fu_m"] > 0]
    ev_dem = dx_pos[dx_pos["dx"] == 3].groupby("RID")["fu_m"].min()
    max_fu = dx_pos.groupby("RID")["fu_m"].max()

    def _make_dx_task(tid: str, lbl: str, h_m: float, lo: float, hi: float) -> TaskBundle:
        b = base[base["bl_dx"] == 2].copy().set_index("RID")
        # STRICT administrative window closure
        closed = (b["bl_dt"] + pd.to_timedelta(hi * 30.4375, unit="D")) <= final_cut
        b = b[closed].copy()
        b["_ev"] = ev_dem
        b["_mf"] = max_fu
        b["y"] = np.where(b["_ev"] <= hi, 1.0, np.where(b["_mf"] >= lo, 0.0, np.nan))
        b = b.dropna(subset=["y"]).reset_index().sort_values("subj_id").reset_index(drop=True)
        return TaskBundle("ADNI", tid, lbl, "binary", h_m, lo, hi, final_cut, b)

    def _make_cont_task(tid: str, lbl: str, fname: str, dcol: str, scol: str, pcd: str, lo_v: float, hi_v: float) -> TaskBundle:
        r_t = pd.read_csv(os.path.join(v26, fname), usecols=["RID", dcol, scol], low_memory=False)
        r_t["RID"] = pd.to_numeric(r_t["RID"], errors="coerce")
        r_t["visit_dt"] = pd.to_datetime(r_t[dcol], errors="coerce")
        r_t["val"] = _clean_range(r_t[scol], lo_v, hi_v)
        a_t = adqs[adqs["PARAMCD"] == pcd][["RID", "visit_dt", "AVAL"]].rename(columns={"AVAL": "val"})
        comb = pd.concat([r_t[["RID", "visit_dt", "val"]], a_t], ignore_index=True).dropna()
        comb["RID"] = comb["RID"].astype(int)
        comb = comb.merge(base[["RID", "bl_dt"]], on="RID", how="inner")
        comb["fu_m"] = (comb["visit_dt"] - comb["bl_dt"]).dt.days / 30.4375
        w = comb[(comb["fu_m"] >= 21.0) & (comb["fu_m"] <= 27.0)].copy()
        w["dist"] = (w["fu_m"] - 24.0).abs()
        y24 = w.sort_values(["RID", "dist", "fu_m"]).groupby("RID")["val"].first()

        b = base.copy().set_index("RID")
        closed = (b["bl_dt"] + pd.to_timedelta(27.0 * 30.4375, unit="D")) <= final_cut
        b = b[closed].copy()
        b["y"] = y24
        b = b.dropna(subset=["y"]).reset_index().sort_values("subj_id").reset_index(drop=True)
        return TaskBundle("ADNI", tid, lbl, "continuous", 24.0, 21.0, 27.0, final_cut, b)

    tasks = [
        _make_dx_task("ADNI_T1_mci_dem_24m", "ADNI: 24m MCI->Dementia", 24.0, 21.0, 27.0),
        _make_dx_task("ADNI_T2_mci_dem_36m", "ADNI: 36m MCI->Dementia", 36.0, 33.0, 39.0),
        _make_cont_task("ADNI_T3_cdrsb_24m", "ADNI: 24m CDR-SB", "CDR.csv", "VISDATE", "CDRSB", "CDRSB", 0.0, 18.0),
        _make_cont_task("ADNI_T4_faq_24m", "ADNI: 24m FAQ", "FAQ.csv", "VISDATE", "FAQTOTAL", "FAQTOTAL", 0.0, 30.0),
    ]
    meta = {t.task_id: {"n": int(len(t.df)), "eval_n": int(t.df["is_eval"].sum()), "pos": int(t.df["y"].sum()) if t.task_type == "binary" else None} for t in tasks}
    return tasks, meta


def build_nacc_tasks(nacc_parquet: str) -> Tuple[List[TaskBundle], Dict]:
    """Build 4 strict window-closed NACC Freeze 75 fixed-horizon tasks with UDS switch & Monsell crosswalk features."""
    cols = [
        "NACCID", "NACCVNUM", "VISITDATE", "FORMVER", "NACCAGE", "NACCSEX", "EDUC", "NACCNE4S",
        "NACCUDSD", "CDRSUM", "NACCGDS", "TRAILA", "TRAILB", "ANIMALS", "VEG",
        "NACCMMSE", "NACCMOCA", "MEMUNITS", "CRAFTDRE",
    ] + FAQ_ITEMS_NACC
    df = pd.read_parquet(nacc_parquet, columns=cols)
    df["visit_dt"] = pd.to_datetime(df["VISITDATE"], errors="coerce")
    df = df.dropna(subset=["NACCID", "visit_dt"]).sort_values(["NACCID", "NACCVNUM"])

    df["cdrsb"] = _clean_range(df["CDRSUM"], 0.0, 18.0)
    faq_mat = np.column_stack([_clean_range(df[c], 0.0, 3.0).to_numpy(dtype=np.float64) for c in FAQ_ITEMS_NACC])
    faq_cnt = np.sum(np.isfinite(faq_mat), axis=1)
    with np.errstate(invalid="ignore"):
        df["faq"] = np.where(faq_cnt >= 8, (np.nansum(faq_mat, axis=1) / np.maximum(faq_cnt, 1)) * 10.0, np.nan)

    # Keep the recorded first visit as a row, including its missing measurements.
    bl = df.loc[df["NACCVNUM"].eq(1)].copy()
    bl["subj_id"] = bl["NACCID"].astype(str)
    bl["bl_dt"] = bl["visit_dt"]
    bl["bl_year"] = bl["bl_dt"].dt.year.astype(int)
    bl["phase_ver"] = "UDS" + bl["FORMVER"].fillna(0).astype(int).astype(str)
    bl["bl_dx"] = pd.to_numeric(bl["NACCUDSD"], errors="coerce").fillna(-1).astype(int)

    bl["age"] = _clean_range(bl["NACCAGE"], 18, 120)
    sex_n = pd.to_numeric(bl["NACCSEX"], errors="coerce")
    bl["sex_male"] = np.where(sex_n == 1, 1.0, np.where(sex_n == 2, 0.0, np.nan))
    bl["educ"] = _clean_range(bl["EDUC"], 0, 36)
    bl["apoe4_count"] = _clean_range(bl["NACCNE4S"], 0, 2)
    bl["gds"] = _clean_range(bl["NACCGDS"], 0, 15)
    bl["traila"] = _clean_range(bl["TRAILA"], 0, 150)
    bl["trailb"] = _clean_range(bl["TRAILB"], 0, 300)
    bl["animals"] = _clean_range(bl["ANIMALS"], 0, 77)
    bl["veg"] = _clean_range(bl["VEG"], 0, 77)
    bl["mmse"] = _clean_range(bl["NACCMMSE"], 0, 30)
    bl["moca"] = _clean_range(bl["NACCMOCA"], 0, 30)
    bl["memunits"] = _clean_range(bl["MEMUNITS"], 0, 25)
    bl["craftdre"] = _clean_range(bl["CRAFTDRE"], 0, 44)
    moca_eq = apply_monsell_moca_to_mmse(bl["moca"].to_numpy(dtype=np.float64), already_adj=True)
    bl["mmse_crosswalk"] = np.where(np.isfinite(bl["mmse"]), bl["mmse"], moca_eq)

    bl["stratum"] = bl["phase_ver"] + "_" + bl["bl_dx"].astype(str)
    bl["is_eval"] = _deterministic_holdout(bl["subj_id"], bl["stratum"], "LC03-nacc-pred-eval-20261123", frac=0.30)

    final_cut = pd.Timestamp("2026-08-20")
    sub_l = df[["NACCID", "visit_dt", "NACCUDSD", "cdrsb"]].merge(bl[["NACCID", "bl_dt"]], on="NACCID", how="inner")
    sub_l["fu_m"] = (sub_l["visit_dt"] - sub_l["bl_dt"]).dt.days / 30.4375
    pos_l = sub_l[sub_l["fu_m"] > 0]
    ev_dem = pos_l[pos_l["NACCUDSD"] == 4].groupby("NACCID")["fu_m"].min()
    ev_imp = pos_l[pos_l["NACCUDSD"].isin([3, 4])].groupby("NACCID")["fu_m"].min()
    max_fu = pos_l.groupby("NACCID")["fu_m"].max()

    def _make_nacc_bin(tid: str, lbl: str, bl_dx_val: int, ev_ser: pd.Series, h_m: float, lo: float, hi: float) -> TaskBundle:
        b = bl[bl["bl_dx"] == bl_dx_val].copy().set_index("NACCID")
        closed = (b["bl_dt"] + pd.to_timedelta(hi * 30.4375, unit="D")) <= final_cut
        b = b[closed].copy()
        b["_ev"] = ev_ser
        b["_mf"] = max_fu
        b["y"] = np.where(b["_ev"] <= hi, 1.0, np.where(b["_mf"] >= lo, 0.0, np.nan))
        b = b.dropna(subset=["y"]).reset_index().sort_values("subj_id").reset_index(drop=True)
        return TaskBundle("NACC", tid, lbl, "binary", h_m, lo, hi, final_cut, b)

    w = sub_l[(sub_l["fu_m"] >= 18.0) & (sub_l["fu_m"] <= 30.0)].dropna(subset=["cdrsb"]).copy()
    w["dist"] = (w["fu_m"] - 24.0).abs()
    y_cdr24 = w.sort_values(["NACCID", "dist", "fu_m"]).groupby("NACCID")["cdrsb"].first()
    b_cdr = bl.copy().set_index("NACCID")
    b_cdr = b_cdr[(b_cdr["bl_dt"] + pd.to_timedelta(30.0 * 30.4375, unit="D")) <= final_cut].copy()
    b_cdr["y"] = y_cdr24
    b_cdr = b_cdr.dropna(subset=["y"]).reset_index().sort_values("subj_id").reset_index(drop=True)

    tasks = [
        _make_nacc_bin("NACC_T1_mci_dem_24m", "NACC: 24m MCI->Dementia", 3, ev_dem, 24.0, 21.0, 27.0),
        _make_nacc_bin("NACC_T2_mci_dem_36m", "NACC: 36m MCI->Dementia", 3, ev_dem, 36.0, 33.0, 39.0),
        _make_nacc_bin("NACC_T3_cn_imp_36m", "NACC: 36m Normal->MCI/Dem", 1, ev_imp, 36.0, 33.0, 39.0),
        TaskBundle("NACC", "NACC_T4_cdrsb_24m", "NACC: 24m CDR-SB", "continuous", 24.0, 18.0, 30.0, final_cut, b_cdr),
    ]
    meta = {t.task_id: {"n": int(len(t.df)), "eval_n": int(t.df["is_eval"].sum()), "pos": int(t.df["y"].sum()) if t.task_type == "binary" else None} for t in tasks}
    return tasks, meta
