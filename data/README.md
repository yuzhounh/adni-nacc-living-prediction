# Data Directory

This repository contains **no raw ADNI or NACC data**, participant-level derived tables, fitted model checkpoints, or individual-level predictions.

## Required External Inputs (Under Approved Data Use Agreements)

1. **ADNI (Alzheimer's Disease Neuroimaging Initiative)** via the [LONI Image and Data Archive](https://ida.loni.usc.edu):
   - Place the September 2023 `ADNIMERGE*.csv` archive and the live `DXSUM*.csv` diagnostic summary in `data/raw/adni_route_a/`. The reported analysis used the diagnostic summary downloaded on 22 November 2026. Set `ADNI_RAW_DIR` or `--adni-raw-dir` to use a different directory.
   - Export `adnimerge.csv` from the July 2025 package to `data/raw/adni_extract/v2025_07/csv/` for the historical release comparison.
   - Export October 2026 `ADNIMERGE2` tables `ADSL`, `DM`, `REGISTRY`, `ADQS`, `PTDEMOG`, `APOERES`, `CDR`, `FAQ`, `NEUROBAT`, `UCSFFSX`, `UCSFFSX51`, `UCSFFSX6`, `UCSFFSX7`, `UCBERKELEY_AMY_6MM`, `UCBERKELEY_TAU_6MM`, `UPENNBIOMK_ROCHE_ELECSYS`, and `UPENN_PLASMA_FUJIREBIO_QUANTERIX` to `data/raw/adni_extract/v2026_10/csv/`. The `DM` table supplies `SESTDTC`, the first screening date used to align age to the index date.
   - Preserve the table names and case when exporting the R package tables to CSV. Set `ADNI_EXTRACT_DIR` or `--adni-extract-dir` to point to the directory containing the dated extract folders.

2. **NACC Uniform Data Set (Freeze 75)** via the [National Alzheimer's Coordinating Center](https://naccdata.org):
   - Investigator longitudinal file converted to Parquet at `data/raw/nacc/investigator_nacc75.parquet` (or configured via `NACC_PARQUET` / `--nacc-parquet`).

All files under `data/raw/`, `data/derived/`, and `outputs/` are excluded by `.gitignore`.

## ADNI Index Date

The ADNI index date is the later of verified formal enrollment and baseline diagnostic form completion. Completion delays exceeding 180 days are excluded. Age starts at the first screening date in `DM`, and dated clinical, imaging, and molecular measurements are aligned to the index date.
