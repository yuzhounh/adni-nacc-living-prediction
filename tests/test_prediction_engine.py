"""Pure synthetic unit tests for the fixed-horizon prediction and recalibration engine (zero private data required)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from build_prediction_cohorts import ADNI_AMY_COLS, FAQ_ITEMS_NACC, _nearest_bl_table, build_nacc_tasks
from prediction_engine import (
    apply_intercept_recalibration,
    apply_monsell_moca_to_mmse,
    evaluate_predictions,
    fit_prediction_model,
    predict_values,
)


def test_binary_linear_and_hgb_with_missing_and_recalibration():
    rng = np.random.default_rng(42)
    n_tr, n_cal, n_te, p = 400, 100, 300, 6
    X_tr = rng.normal(0, 1, (n_tr, p))
    X_cal = rng.normal(0, 1, (n_cal, p))
    X_te = rng.normal(0, 1, (n_te, p))
    # Inject missing values
    X_tr[rng.random(X_tr.shape) < 0.1] = np.nan
    X_te[rng.random(X_te.shape) < 0.1] = np.nan

    b = np.array([0.8, -0.6, 0.5, 0.3, -0.4, 0.2])
    # Training cohort has higher base rate (intercept = +0.5); future cohort has lower base rate (intercept = -1.2)
    p_tr = 1.0 / (1.0 + np.exp(-(0.5 + np.nan_to_num(X_tr) @ b)))
    y_tr = rng.binomial(1, p_tr)
    p_cal = 1.0 / (1.0 + np.exp(-(-1.2 + np.nan_to_num(X_cal) @ b)))
    y_cal = rng.binomial(1, p_cal)
    p_te = 1.0 / (1.0 + np.exp(-(-1.2 + np.nan_to_num(X_te) @ b)))
    y_te = rng.binomial(1, p_te)

    for fam in ("linear_l2", "hgb"):
        m = fit_prediction_model(X_tr, y_tr, task_type="binary", model_family=fam)
        assert m.valid_fit
        pred_te = predict_values(m, X_te)
        pred_cal = predict_values(m, X_cal)
        ev_raw = evaluate_predictions(y_te, pred_te, "binary")
        # Expect systematic overprediction before recalibration
        assert ev_raw["oe_ratio"] > 1.3
        pred_rec = apply_intercept_recalibration(y_cal, pred_cal, pred_te, "binary")
        ev_rec = evaluate_predictions(y_te, pred_rec, "binary")
        assert ev_rec["brier"] < ev_raw["brier"], f"{fam}: recalibration should improve Brier under base-rate shift"
        assert abs(ev_rec["oe_ratio"] - 1.0) < abs(ev_raw["oe_ratio"] - 1.0)


def test_continuous_linear_and_hgb_recalibration():
    rng = np.random.default_rng(99)
    X_tr = rng.normal(0, 1, (300, 5))
    X_cal = rng.normal(0, 1, (80, 5))
    X_te = rng.normal(0, 1, (200, 5))
    b = np.array([1.2, -0.7, 0.4, 0.5, -0.3])
    y_tr = 5.0 + X_tr @ b + rng.normal(0, 0.5, 300)
    y_cal = 3.0 + X_cal @ b + rng.normal(0, 0.5, 80)  # -2.0 shift
    y_te = 3.0 + X_te @ b + rng.normal(0, 0.5, 200)

    for fam in ("linear_l2", "hgb"):
        m = fit_prediction_model(X_tr, y_tr, task_type="continuous", model_family=fam)
        p_te = predict_values(m, X_te)
        p_cal = predict_values(m, X_cal)
        ev_raw = evaluate_predictions(y_te, p_te, "continuous")
        p_rec = apply_intercept_recalibration(y_cal, p_cal, p_te, "continuous")
        ev_rec = evaluate_predictions(y_te, p_rec, "continuous")
        assert ev_rec["mae"] < ev_raw["mae"]


def test_monsell_lookup():
    eq = apply_monsell_moca_to_mmse(np.array([0, 15, 20, 26, 30, np.nan]))
    assert eq[0] == 6 and eq[1] == 21 and eq[2] == 26 and eq[3] == 29 and eq[4] == 30 and np.isnan(eq[5])


def test_nacc_prediction_separates_first_visit_from_two_year_outcome():
    visits = pd.DataFrame({
        "NACCID": ["missing", "missing", "no_first", "no_first"],
        "NACCVNUM": [2, 1, 3, 2],
        "VISITDATE": ["2020-01-01", "2018-01-01", "2020-01-01", "2018-01-01"],
        "FORMVER": [4, 3, 4, 3],
        "NACCAGE": [72, 70, 72, 70],
        "NACCSEX": 1,
        "EDUC": 16,
        "NACCNE4S": 0,
        "NACCUDSD": [4, 3, 4, 3],
        "CDRSUM": [5, np.nan, 5, 1],
        "NACCGDS": 2,
        "TRAILA": 35,
        "TRAILB": 85,
        "ANIMALS": 17,
        "VEG": 12,
        "NACCMMSE": [np.nan, 25, np.nan, 25],
        "NACCMOCA": [22, np.nan, 22, np.nan],
        "MEMUNITS": 8,
        "CRAFTDRE": 12,
        **{item: [1, np.nan, 1, 0] for item in FAQ_ITEMS_NACC},
    })
    with patch.object(pd, "read_parquet", return_value=visits):
        tasks, _ = build_nacc_tasks("synthetic.parquet")

    by_task = {task.task_id: task.df.set_index("subj_id") for task in tasks}
    cdr = by_task["NACC_T4_cdrsb_24m"]
    assert cdr.loc["missing", ["cdrsb", "faq", "moca"]].isna().all()
    assert cdr.index.tolist() == ["missing"]
    assert cdr.loc["missing", "bl_dt"] == pd.Timestamp("2018-01-01")
    assert cdr.loc["missing", "mmse_crosswalk"] == 25.0
    assert cdr.loc["missing", "y"] == 5.0
    assert by_task["NACC_T1_mci_dem_24m"].loc["missing", "y"] == 1.0


def test_pet_tracer_and_qc_filtering():
    assert ADNI_AMY_COLS == ["amy_centiloids"]
    base_bl = pd.DataFrame({
        "RID": [1, 2, 3, 4],
        "ORIGPROT": ["ADNI3", "ADNI4", "ADNI4", "ADNI4"],
        "bl_dt": pd.to_datetime(["2022-06-01", "2024-06-01", "2024-06-01", "2024-06-01"]),
    })
    tau_rows = pd.DataFrame({
        "RID": [1, 2, 3, 4],
        "ORIGPROT": ["ADNI3", "ADNI4", "ADNI4", "ADNI4"],
        "COLPROT": ["ADNI3", "ADNI4", "ADNI4", "ADNI4"],
        "VISCODE": ["bl", "4_bl", "4_bl", "4_bl"],
        "SCANDATE": ["2022-05-15", "2024-05-15", "2024-05-15", "2024-05-15"],
        "TRACER": ["FTP", "PI2620", "FTP", "FTP"],
        "qc_flag": [2, 2, 0, -1],
        "META_TEMPORAL_SUVR": [1.35, 2.10, 1.80, 1.45],
        "CTX_ENTORHINAL_SUVR": [1.25, 1.90, 1.60, 1.30],
    })
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "UCBERKELEY_TAU_6MM.csv"
        tau_rows.to_csv(csv_path, index=False)
        sel = _nearest_bl_table(
            str(csv_path), base_bl, "SCANDATE",
            {"META_TEMPORAL_SUVR": ("tau_meta_suvr", 0.5, 5.0), "CTX_ENTORHINAL_SUVR": ("tau_ent_suvr", 0.5, 5.0)},
            tracer_filter="FTP",
            exclude_qc_flags=(0, -2),
        )
    assert sorted(sel["RID"].astype(int).tolist()) == [1, 4]


def run_all() -> None:
    tests = [
        test_nacc_prediction_separates_first_visit_from_two_year_outcome,
        test_pet_tracer_and_qc_filtering,
        test_binary_linear_and_hgb_with_missing_and_recalibration,
        test_continuous_linear_and_hgb_recalibration,
        test_monsell_lookup,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"All {len(tests)}/{len(tests)} prediction synthetic unit tests passed.")


if __name__ == "__main__":
    run_all()
