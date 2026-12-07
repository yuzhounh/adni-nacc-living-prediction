# ADNI + NACC Twenty-Year Fixed-Horizon Multimodal Prediction and Rolling Prospective Transportability

Standalone, pure-Python analytical pipeline for **Fixed-horizon Alzheimer's disease prediction, multimodal generational shifts and rolling prospective transportability across twenty years of ADNI and NACC**.

## Overview

This repository evaluates eight strictly window-closed 24- and 36-month Alzheimer's disease prediction tasks (binary conversion and continuous CDR-SB/FAQ progression) across ADNI (`ADNI1`--`ADNI4`, `N = 2,920`) and NACC Freeze 75 (`UDS 1.0`--`4.0`, `N = 57,272`), comparing L2-regularized linear models (logistic/Ridge with missingness indicators) against native-missingness HistGradientBoosting (HGB) across four axes:

1. **Fixed 30% holdout vs. rolling prospective deployment (2011--2022)**: Contrasts expanding windows, 5-year sliding windows, and disjoint sentinel intercept recalibration.
2. **ADNI five-phase multimodal ladder and FreeSurfer pipeline shift**: Era-stratified evaluation of Clinical, APOE, unified FreeSurfer 7.x vs. historical FreeSurfer 4.3--7.x, Amyloid PET, CSF Elecsys, Tau PET, and Plasma pTau217/NfL/GFAP.
3. **NACC UDS 1/2 to UDS 3 hard battery replacement vs. Monsell (2016) crosswalk**: Direct prospective comparison of stable core, naive MMSE+MoCA / full UDS switching, and static Monsell Table 3 crosswalk harmonization.
4. **ADNI real historical snapshot fidelity audit**: Real `ADNIMERGE 2023-09` vs. calendar-truncated `ADNIMERGE 2025-07`.

For NACC, the baseline record is the first visit (`NACCVNUM = 1`). Measurements come from that visit, with its missing values retained.

## Repository Structure

- `prediction_engine.py`: Leakage-free L2 linear and native-missingness HGB pipelines, calibration-in-the-large intercept/slope solvers, sentinel recalibration, and Monsell (2016) Table 3 lookup.
- `build_prediction_cohorts.py`: Strict administrative window-closed (`bl_dt + win_hi <= cutoff_dt`) task builder for ADNI and NACC.
- `adni_baseline.py`: ADNI enrollment, diagnostic form timing, dated baseline measurement selection, and age at the index date.
- `run_prediction_transportability.py`: End-to-end four-axis CLI with zero-drift anchor audits.
- `make_figures.py` / `make_tables.py`: Generate data-driven figures and LaTeX tables from aggregate CSV outputs.
- `tests/test_prediction_engine.py`: Four synthetic tests covering the engine and NACC first-visit selection.

## Quickstart

```bash
pip install -r requirements.txt

# Run pure-synthetic unit tests (no restricted data required)
python tests/test_prediction_engine.py

# Run pilot or full four-axis pipeline against local ADNI/NACC data
python run_prediction_transportability.py --pilot --out-dir outputs
python run_prediction_transportability.py --n-reps 100 --out-dir outputs
```
