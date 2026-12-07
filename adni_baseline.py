"""ADNI time zero at diagnosis-record availability and baseline measurements."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASELINE_VISIT = {"ADNI1": "bl", "ADNIGO": "bl", "ADNI2": "v03", "ADNI3": "bl", "ADNI4": "4_bl"}
SCREEN_VISITS = {
    "ADNI1": {"sc"}, "ADNIGO": {"sc", "scmri"}, "ADNI2": {"v01", "v02"},
    "ADNI3": {"sc", "scmri"}, "ADNI4": {"4_sc"},
}
LOOKBACK_DAYS = 180
MAX_DIAGNOSIS_FORM_DELAY_DAYS = 180
TIMING_FIELDS = {"COLPROT", "ORIGPROT", "VISCODE", "VISCODE2", "VISIT", "ABLFL"}


def _labels(series):
    return series.astype("string").str.strip().str.lower()


def _dates(series):
    return pd.to_datetime(series, format="mixed", errors="coerce").dt.normalize()


def _read(directory, filename, columns, optional=()):
    wanted = set(columns) | set(optional)
    frame = pd.read_csv(Path(directory) / filename, usecols=lambda name: name in wanted, low_memory=False)
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{filename} is missing required fields: {sorted(missing)}")
    for name in optional:
        if name not in frame:
            frame[name] = pd.NA
    return frame


def _resolve_index(enrolled, registry, diagnosis):
    same_phase = registry["COLPROT"].eq(registry["ORIGPROT"])
    baseline_visit = registry["VISCODE"].eq(registry["COLPROT"].map(BASELINE_VISIT))
    reported = registry.loc[same_phase & baseline_visit].merge(
        enrolled[["RID", "ORIGPROT"]], on=["RID", "ORIGPROT"], how="inner"
    )
    adni1 = reported["COLPROT"].eq("ADNI1")
    complete = (adni1 & _labels(reported["RGCONDCT"]).eq("yes")) | (
        ~adni1 & reported["VISTYPE"].notna() & _labels(reported["VISTYPE"]).ne("not done")
    )
    dates = reported.loc[complete, ["RID", "visit_dt"]].dropna().drop_duplicates()
    counts = dates.groupby("RID")["visit_dt"].nunique()
    single = dates.loc[dates["RID"].map(counts).eq(1)].set_index("RID")["visit_dt"]

    out = enrolled.copy()
    out["bl_dt"] = out["RID"].map(single)
    consistent = out["enrl_dt"].isna() | out["enrl_dt"].eq(out["bl_dt"])
    out["bl_dt"] = out["bl_dt"].where(consistent)
    out["bl_source"] = np.where(out["bl_dt"].notna(), "registry", "unresolved")

    # If the registry lacks the baseline entry, require two agreeing baseline sources.
    formal = diagnosis.merge(out[["RID", "ORIGPROT", "enrl_dt"]], on="RID", how="inner")
    formal = formal.loc[formal["PHASE"].eq(formal["ORIGPROT"]) & formal["is_formal_baseline"]]
    corroborated = formal.loc[formal["visit_dt"].eq(formal["enrl_dt"]), "RID"]
    use_fallback = (
        out["bl_dt"].isna() & ~out["RID"].isin(reported["RID"])
        & out["RID"].isin(corroborated)
    )
    out.loc[use_fallback, "bl_dt"] = out.loc[use_fallback, "enrl_dt"]
    out.loc[use_fallback, "bl_source"] = "enrollment_date_confirmed_by_baseline_diagnosis"

    # DXSUM.EXAMDATE records when the form was completed. Use it to establish
    # diagnosis-record availability, preserving the separately verified enrollment date.
    out["enrollment_bl_dt"] = out["bl_dt"]
    forms = formal[["RID", "visit_dt", "dx"]].drop_duplicates()
    chosen = forms.loc[~forms["RID"].duplicated(keep=False)].set_index("RID")
    out["diagnosis_form_dt"] = out["RID"].map(chosen["visit_dt"]).where(out["enrollment_bl_dt"].notna())
    delay = out["diagnosis_form_dt"] - out["enrollment_bl_dt"]
    out["pending_late_diagnosis"] = delay.gt(pd.Timedelta(days=MAX_DIAGNOSIS_FORM_DELAY_DAYS))

    # Keep enrollment as time zero when the formal diagnosis is unavailable.
    # A pending late form leaves the participant without an analysis time zero.
    pending = out["pending_late_diagnosis"]
    out["bl_dt"] = out["enrollment_bl_dt"].where(~delay.gt(pd.Timedelta(0)), out["diagnosis_form_dt"]).mask(pending)
    out["bl_dx_dt"] = out["diagnosis_form_dt"].mask(pending)
    out["bl_dx"] = out["RID"].map(chosen["dx"]).where(out["bl_dx_dt"].notna())
    dated = formal.merge(out[["RID", "bl_dt"]], on="RID", how="inner")
    out["formal_dx_after_index"] = out["RID"].isin(dated.loc[dated["visit_dt"].gt(dated["bl_dt"]), "RID"])
    return out


def load_adni_index(adni_raw_dir, directory):
    enrolled = _read(directory, "ADSL.csv", ["SUBJID", "ENRLFL", "ORIGPROT", "ENRLDT", "AGE", "SEX"])
    enrolled = enrolled.loc[enrolled["ENRLFL"].eq("Y") & enrolled["ORIGPROT"].isin(BASELINE_VISIT)].copy()
    enrolled["RID"] = pd.to_numeric(enrolled["SUBJID"], errors="coerce").astype("Int64")
    enrolled = enrolled.dropna(subset=["RID"]).drop_duplicates("RID")
    enrolled["enrl_dt"] = _dates(enrolled["ENRLDT"])

    reg_fields = ["RID", "ORIGPROT", "COLPROT", "VISCODE", "EXAMDATE", "VISTYPE", "RGCONDCT"]
    registry = _read(directory, "REGISTRY.csv", reg_fields)
    registry["RID"] = pd.to_numeric(registry["RID"], errors="coerce").astype("Int64")
    registry = registry.loc[registry["RID"].isin(enrolled["RID"])].copy()
    registry["VISCODE"] = _labels(registry["VISCODE"])
    registry["visit_dt"] = _dates(registry["EXAMDATE"])

    paths = sorted(Path(adni_raw_dir).glob("DXSUM*.csv"))
    if not paths:
        raise FileNotFoundError(f"No DXSUM*.csv found under {adni_raw_dir}")
    diagnosis = _read(paths[-1].parent, paths[-1].name, ["RID", "DIAGNOSIS", "EXAMDATE", "PHASE", "VISCODE"], ["VISCODE2"])
    diagnosis["RID"] = pd.to_numeric(diagnosis["RID"], errors="coerce").astype("Int64")
    diagnosis["visit_dt"] = _dates(diagnosis["EXAMDATE"])
    diagnosis["dx"] = pd.to_numeric(diagnosis["DIAGNOSIS"], errors="coerce")
    diagnosis = diagnosis.loc[
        diagnosis["RID"].isin(enrolled["RID"]) & diagnosis["visit_dt"].notna() & diagnosis["dx"].isin([1, 2, 3])
    ].copy().sort_values(["RID", "visit_dt"])
    code = _labels(diagnosis["VISCODE"])
    diagnosis["is_formal_baseline"] = (
        code.eq(diagnosis["PHASE"].map(BASELINE_VISIT))
        | (code.isna() & _labels(diagnosis["VISCODE2"]).eq("bl"))
    )
    return _resolve_index(enrolled, registry, diagnosis), diagnosis, registry


def read_adni_measurements(directory, filename, date, columns, *, id_column="RID"):
    data = _read(directory, filename, [id_column, date, *columns], TIMING_FIELDS)
    data["RID"] = pd.to_numeric(data[id_column], errors="coerce").astype("Int64")
    data["visit_dt"] = _dates(data[date])
    return data.dropna(subset=["RID", "visit_dt"]).copy()


def prebaseline_rows(rows, base, *, max_days=LOOKBACK_DAYS):
    index = base.reset_index() if "RID" not in base.columns else base
    index = index[["RID", "ORIGPROT", "bl_dt"]].rename(columns={"ORIGPROT": "_entry_phase"})
    rows = rows.merge(index, on="RID", how="inner")
    elapsed = (rows["bl_dt"] - rows["visit_dt"]).dt.days
    rows = rows.loc[elapsed.between(0, max_days)].copy()

    phase = rows["COLPROT"].fillna(rows["_entry_phase"])
    code = _labels(rows["VISCODE"]).fillna(_labels(rows["VISCODE2"]))
    official = code.eq(phase.map(BASELINE_VISIT)) | code.eq("bl")
    screen = code.isin({"sc", "scmri"}) | pd.Series(
        [v in SCREEN_VISITS.get(p, ()) for p, v in zip(phase, code)], index=rows.index
    )
    same_phase = phase.eq(rows["_entry_phase"])
    linked_screen = screen & rows["ORIGPROT"].eq(rows["_entry_phase"])
    visit = _labels(rows["VISIT"])
    visit_phase = visit.str.split(n=1).str[0]
    visit_name = visit.str.split(n=1).str[1]
    labelled_entry = visit_phase.eq(rows["_entry_phase"].str.lower()) & visit_name.str.match(
        r"^(?:screening|baseline)(?:$|[\s-])", na=False
    )

    eligible = (same_phase & (official | screen)) | linked_screen | labelled_entry
    rows = rows.loc[eligible].assign(_abl=_labels(rows.loc[eligible, "ABLFL"]).eq("y"))
    return rows.sort_values(["RID", "visit_dt", "_abl"], ascending=[True, False, False], kind="stable")


def clean_values(series, low, high):
    value = pd.to_numeric(series, errors="coerce")
    return value.where(value.between(low, high))


def add_scales(base, candidates, specs, *, fill=False):
    for col, name, low, high in specs:
        cleaned = clean_values(candidates[col], low, high)
        choice = candidates[["RID", "visit_dt"]].assign(value=cleaned).dropna(subset=["value"]).drop_duplicates("RID").set_index("RID")
        values, dates = choice["value"], choice["visit_dt"]
        if fill:
            missing = base[name].isna()
            base[name] = base[name].fillna(values)
            base[f"_date_{name}"] = base[f"_date_{name}"].where(~missing, dates)
        else:
            base[name] = values
            base[f"_date_{name}"] = dates


def add_demographics(base, directory, registry, parse_apoe):
    # For the core ADNI phases, ADSL age refers to the first screening date in DM.
    screening = _read(directory, "DM.csv", ["SUBJID", "ORIGPROT", "SESTDTC"])
    screening["RID"] = pd.to_numeric(screening["SUBJID"], errors="coerce").astype("Int64")
    screening["screen_dt"] = _dates(screening["SESTDTC"])
    keys = ["RID", "ORIGPROT"]
    dates = screening[keys + ["screen_dt"]].dropna().drop_duplicates()
    dates = dates.loc[~dates.duplicated(keys, keep=False)]
    reference = base[["ORIGPROT"]].reset_index().merge(dates, on=keys, how="left").set_index("RID")["screen_dt"]
    days = (base["bl_dt"] - reference).dt.days
    screening_age = clean_values(base["AGE"], 40, 110)
    base["age"] = clean_values(screening_age + days.where(days.ge(0)) / 365.25, 40, 110)
    base["_date_age"] = reference.where(base["age"].notna())
    base["sex_male"] = base["SEX"].map({"Male": 1.0, "Female": 0.0})

    education = read_adni_measurements(directory, "PTDEMOG.csv", "VISDATE", ["PTEDUCAT"])
    add_scales(base, prebaseline_rows(education, base), [("PTEDUCAT", "educ", 0.0, 30.0)])

    # APOERES dates are verifiable only through an identifiable registry visit.
    apoe = _read(directory, "APOERES.csv", ["RID", "ORIGPROT", "COLPROT", "VISCODE", "GENOTYPE"])
    apoe["RID"] = pd.to_numeric(apoe["RID"], errors="coerce").astype("Int64")
    apoe["VISCODE"] = _labels(apoe["VISCODE"])
    keys = ["RID", "ORIGPROT", "COLPROT", "VISCODE"]
    dates = registry[keys + ["visit_dt"]].dropna(subset=keys + ["visit_dt"]).drop_duplicates()
    dates = dates.loc[~dates.duplicated(keys, keep=False)]
    apoe = apoe.dropna(subset=keys).merge(dates, on=keys, how="inner")
    apoe = apoe.assign(APOE_COUNT=parse_apoe(apoe["GENOTYPE"]), VISCODE2=pd.NA, VISIT=pd.NA, ABLFL=pd.NA)
    add_scales(base, prebaseline_rows(apoe, base), [("APOE_COUNT", "apoe4_count", 0.0, 2.0)])


def select_feature_row(rows, fields):
    preferred = rows[fields[0]].notna()
    ordered = rows.assign(_preferred=preferred).sort_values(
        ["RID", "_preferred", "visit_dt", "_abl"], ascending=[True, False, False, False], kind="stable"
    )
    selected = ordered.drop_duplicates("RID")[["RID", "visit_dt", *fields]].copy()
    for col in fields:
        selected[f"_date_{col}"] = selected["visit_dt"].where(selected[col].notna())
    return selected.drop(columns="visit_dt")


def record_adni_audit(audit, enrollment, base):
    if audit is not None:
        audit["enrollment"] = enrollment.copy()
        pending = enrollment["pending_late_diagnosis"]
        audit["pending_late_diagnosis"] = enrollment.loc[pending, ["RID", "enrollment_bl_dt", "diagnosis_form_dt"]].copy()
        audit["baseline"] = base.copy()


def drop_source_dates(base):
    return base.drop(columns=[c for c in base if c.startswith("_date_")])


def clinical_scores(raw_scores, adqs, raw_col, param, low, high):
    raw = raw_scores[["RID", "visit_dt"]].assign(val=clean_values(raw_scores[raw_col], low, high))
    q = adqs.loc[adqs["PARAMCD"].eq(param), ["RID", "visit_dt", "AVAL"]].rename(columns={"AVAL": "val"})
    q["val"] = clean_values(q["val"], low, high)
    return pd.concat([raw, q], ignore_index=True).dropna(subset=["val"])
