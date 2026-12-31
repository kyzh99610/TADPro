"""The results database: every trial the app has analysed, in one place, kept up to date by itself.

Stored in <database folder>\\tadpole_results.sqlite (default: the project's 'database' folder).
- After each run of 'Analyse videos' its trials are added. A trial analysed again replaces its
  earlier record: the newest analysis counts. Results folders made earlier, or by the expert tabs
  or the command line, can be added too ('Add a results folder').
- Each trial keeps its test (LvD / GvL), every measure from summary.csv, where its results are,
  when it was analysed, and its FACTORS: what may matter for the preference.
- Factors come from four places, and the first one found counts:
    you    typed in the app ('Set a factor') or in Excel ('Edit factors in Excel'); never
           overwritten by a later analysis
    lab    the lab's scoring workbook, read with read_social_workbook (an Excel
           file: one sheet per social group, a block per tadpole headed 'TAD 419'); the
           database remembers the workbook and reads it again whenever trials are added
    sheet  the trial sheet used in the analysis (condition, clutch, stage...)
    name   read from the trial's name: tadpole number, recording date, drug and before/after,
           social group (single / sparse / dense), mating (IVF / naturally mated) and IVF source
           (LabA / LabB: the lab's LabA and LabB tadpoles are IVF, every other one naturally mated), trial
           number. Age (dpf) and stage are not factors: all tadpoles are stage 48.
  The lab workbook's social groups are for the lab's own tadpoles: IVF trials never get them.
- Reports, as web pages + Excel in <database folder>\\reports\\:
    standard_report  the lab's two standing comparisons: social groups (single vs sparse vs dense)
                     and IVF vs naturally mated, each for one test; untreated tadpoles, one test per
                     tadpole (its first)
    compare_report   two or more groups of any factor, every key measure: mean ± SEM and the lab's
                     tests (compare_groups.py); one test per tadpole in each group, treated trials kept
    factors_report   'What goes with the preference': every measure and factor against the time in
                     the ROI, with the false-discovery-rate correction for testing many at once;
                     untreated tadpoles, one test per tadpole (a selection: its first test, treated kept)
  A tadpole is its source and number (the lab's tadpole 420 and LabA's 420 are two animals). Its first test
  is chosen before exclude = yes is applied: a tadpole whose first test is excluded is left out.
- Every trial also gets 'extreme' from its PI: extreme avoider, extreme preferrer, or no. The limits
  are per test (EXTREME, below): outside the central 95% of the PIs of untreated single tadpoles in
  Barrus et al. 2026. It is a result like any other, IVF and naturally mated tadpoles alike; the
  standing comparisons give each group's share of extreme tadpoles (Fisher's exact test).
Nothing here needs the internet: the app's 'Results database' tab does it all.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from . import tablekit
from . import xlsx_style
from .frozen import left_out

DB_FILE = "tadpole_results.sqlite"
REPORTS = "reports"
SOURCES = ("you", "lab", "whiteboard", "inferred", "video", "sheet", "name")  # first one found counts; whiteboard: read off
# the whiteboard at the start of the video, inferred: worked out from another trial (e.g. the age a day later),
# video: seen in the video by the analysis (exclude = yes where the camera's picture froze)
# Extreme PI, per test: outside the central 95% of untreated single tadpoles in Barrus et al. 2026 (Table 1,
# Day 1 and Day 2): light/dark SD 0.20 / 0.18, CV 51.8% / 45.3% -> mean 0.39, SD 0.19; green/light SD 0.14 / 0.15,
# CV 47.3% / 52.7% -> mean 0.29, SD 0.15. A beta distribution with that mean and SD (the PI lies between 0 and
# 1 and is skewed) has its 2.5th and 97.5th percentiles at 0.074 and 0.781 (LvD) and 0.060 and 0.609 (GvL).
# These limits recover the paper's own unusual tadpoles: the 0.94 light preferrer and the green PIs up to 1.0
# it flagged as outliers. A single 0.10 / 0.90 for both tests would miss strong green preferrers: the green
# preference is weaker (mean 0.29 vs 0.39). Other tests: 0.10 / 0.90.
EXTREME = {"LvD": (0.07, 0.78), "GvL": (0.06, 0.61)}
EXTREME_OTHER = (0.10, 0.90)

SCHEMA = """
CREATE TABLE IF NOT EXISTS trials (
    key TEXT PRIMARY KEY,        -- '<test>|<trial>'
    trial TEXT NOT NULL,
    test TEXT,                   -- LvD / GvL / Other
    analysed TEXT,               -- when its summary.csv was written
    added TEXT,                  -- when it came into the database
    results_folder TEXT,
    model TEXT,
    measures TEXT                -- the trial's row of summary.csv, as JSON
);
CREATE TABLE IF NOT EXISTS factors (
    key TEXT NOT NULL,
    name TEXT NOT NULL,
    value TEXT,
    source TEXT NOT NULL,        -- you / lab / whiteboard / inferred / video / sheet / name
    PRIMARY KEY (key, name, source)
);
CREATE TABLE IF NOT EXISTS settings (
    name TEXT PRIMARY KEY,       -- e.g. social_workbook: read again whenever trials are added
    value TEXT
);
"""

# text columns of summary.csv that are measures or bookkeeping, not factors
TEXT_MEASURES = {"trial", "status", "roi_zone", "initial_zone", "preference_pair", "analysis_scope", "tracking_model",
                 "detected_test", "qc_eye_label_convention", "body_length_note", "video", "video_tag", "note",
                 "include", "label", "assay",  # assay: the test (LvD / GvL), already the 'test' column
                 "notes", "files", "source_folder", "folder", "path", "video_path", "clock_time"}
TEXT_PREFIXES = ("qc_", "how_")  # text measures (e.g. how_most_rest_quarter) and checks
# numeric trial-sheet columns that are factors (everything else numeric is a measure)
SHEET_NUMERIC = {"temperature_c", "test_day", "clutch", "trial_no"}  # trial_no: e.g. tad346_T2 names no "trial"
# sheet columns that are neither factors nor behaviour: all tadpoles are stage 48, so age and stage are
# not compared
NOT_FACTORS = {"dpf", "age_dpf", "stage_nf", "stage", "age", "eye_check",  # eye_check: a note, not a factor
               "camera_recording"}  # the GoPro's name for a trial named for its tadpole (GH2165): not a factor
SOCIAL = ("single", "sparse", "dense")  # social groups (how the tadpoles were housed), by density
MATING = ("naturally mated", "IVF")
# hand-score columns (the validation sheets): not behaviour measures of the program
HAND = {"pi_manual", "total_roi_s", "n_visits", "has_enter_exit"}


def default_dir() -> Path:
    from .sleap_ops import project_root

    return project_root() / "database"


def connect(db_dir: str | Path | None = None) -> sqlite3.Connection:
    d = Path(db_dir) if db_dir else default_dir()
    d.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(d / DB_FILE)
    con.executescript(SCHEMA)
    return con


# ----------------------------------------------------------------------------- factors from names
_DATE = re.compile(r"(?<!\d)(\d{1,2})([-_])(\d{1,2})\2(\d{2}|\d{4})(?!\d)")  # m-d-yy, or m_d_yy (tad7gvl1_2_23)
_TRIAL_NO = re.compile(r"(?:trial|(?<=_)t)\s*_?(\d+)")  # Trial2, trial_2, _T2 (tad346_T2_lvd)
# the tadpole number: 'tad5', 'LvDtad417', 'Tad479' first; then a number right after a group, source or drug
# ('Ind460', 'single465', 'LABAivf_476', 'PostCPA451'); then any 2-3 digit number before _ or -
_TAD = re.compile(r"tad[_\-\s]?(\d{1,3})(?!\d)")
_TAD_AFTER = re.compile(r"(?:individual|indv|ind|single|dense|sparse|ivf|labb|laba|cpa|flx)[_\-\s]?(\d{2,3})(?!\d)")
_TAD_ANY = re.compile(r"(?<!\d)(\d{2,3})(?=[_\-\s]|$)")
# single housing: Ind / Indv / Individual / single as a word of its own or right before a number, '_' or 'LvD'
# ('Ind_LvDtad417', 'IndvLvDtad415', 'Individual LvD', 'single465', 'Ind460'), never inside a word (Index, Indoor)
_SINGLE = re.compile(r"(?:^|[_\-\s])(?:individual|indv|ind|single)(?=$|[\d_\-\s]|lvd)")
# IVF sources: the lab's LabA and LabB tadpoles are IVF; every other tadpole of the lab is naturally mated
_ORIGINS = (("laba", "LabA IVF"), ("labb", "LabB IVF"))


def factors_from_name(trial: str) -> dict[str, str]:
    """What the lab's trial names say (e.g. 'tad394_LvD_PreFLX_5-18-24', 'LABAivf_476_11-2-24',
    'dense467_Trial2_10-6-24'). Only what is found is returned."""
    t = str(trial)
    low = t.lower()
    out: dict[str, str] = {}
    date, trial_no = _DATE.search(low), _TRIAL_NO.search(low)
    # the tadpole number is never part of the date or the trial number (tad5_LvD_10-2-24 is tadpole 5, not 10)
    masked = low
    for m in (date, trial_no):
        if m:
            masked = masked[:m.start()] + "#" * (m.end() - m.start()) + masked[m.end():]
    m = _TAD.search(masked) or _TAD_AFTER.search(masked) or _TAD_ANY.search(masked)
    if m:
        out["tadpole"] = m.group(1)
    if date:
        mo, da, yr = int(date.group(1)), int(date.group(3)), int(date.group(4))
        yr = yr + 2000 if yr < 100 else yr
        if 1 <= mo <= 12 and 1 <= da <= 31:
            out["recorded"] = f"{yr:04d}-{mo:02d}-{da:02d}"
    # pCPA: pCPA, PostCPA, PrepCPA, PreCPA, Pre-CPA
    drug = "pCPA" if re.search(r"p?cpa", low) else "FLX" if "flx" in low else ""
    if drug:
        out["drug"] = drug
        out["drug_phase"] = "before" if "pre" in low else "after"
    social = _social(low)
    if social:
        out["social_group"] = social
    if trial_no:
        out["trial_no"] = trial_no.group(1)
    origin = next((o for k, o in _ORIGINS if k in low), "")
    out["mating"] = "IVF" if ("ivf" in low or origin) else "naturally mated"
    if origin:
        out["origin"] = origin
    return out


def _social(text: str) -> str:
    """single / sparse / dense from a trial name or a scoring-sheet name ('' if none)."""
    low = str(text).lower()
    if "dense" in low:
        return "dense"
    if "sparse" in low:
        return "sparse"
    if _SINGLE.search(low):
        return "single"
    return ""


def _test_of(row: pd.Series) -> str:
    from .assays import find

    for c in ("detected_test", "assay"):
        a = find(row.get(c)) if c in row and isinstance(row.get(c), str) else None
        if a:
            return a.short
    roi = str(row.get("roi_zone", "")).lower()
    return "LvD" if roi == "light" else "GvL" if roi == "green" else "Other"


def _jsonable(v):
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else float(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    return v if isinstance(v, (int, str)) else str(v)


def _sheet_factors(row: pd.Series) -> dict[str, str]:
    out = {}
    for c, v in row.items():
        lc = str(c).lower()
        if lc in TEXT_MEASURES or lc in HAND or lc in NOT_FACTORS or lc.startswith(TEXT_PREFIXES):
            continue
        if isinstance(v, str):
            if v.strip() and lc not in ("trial",):
                out[c] = v.strip()
        elif lc in SHEET_NUMERIC and v is not None and not (isinstance(v, float) and math.isnan(v)):
            out[c] = f"{v:g}" if isinstance(v, float) else str(v)
    return out


# ----------------------------------------------------------------------------- adding results
def recommended_models() -> dict[str, str]:
    """{test: the tracking model recommended for it} (LvD / GvL), from tracking/runs/recommended_model.txt."""
    from .assays import ASSAYS
    from .sleap_ops import model_per_test

    try:
        per = model_per_test(installed_only=False)
    except Exception:  # noqa: BLE001 - no project folder: no preference
        return {}
    return {a.short: per[k] for k, a in ASSAYS.items() if k in per}


def add_results(folder: str | Path, db_dir: str | Path | None = None, log=print,
                only: set[str] | None = None) -> dict:
    """Add (or update) every trial of a results folder (one with summary.csv), or only the trials named in `only`
    (e.g. the trials just analysed again; the folder's other rows are not touched). Returns counts.
    A trial analysed again replaces its record, except that a record from the model recommended for its
    test (recommended_models) is not replaced by one from another model: e.g. the validation trials
    analysed with both tadpole_v3 and tadpole_v10 keep v3 for light/dark and v10 for green/light."""
    from .metrics import upgrade_columns
    from .runs import summary_file

    folder = Path(folder)
    f = summary_file(folder)
    if not f.exists():
        raise FileNotFoundError(f"No results (summary.csv) in {folder}")
    s = upgrade_columns(pd.read_csv(f))
    analysed = datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds")
    now = datetime.now().isoformat(timespec="seconds")
    counts = {"added": 0, "updated": 0, "skipped": 0, "kept": 0}
    best = recommended_models()
    con = connect(db_dir)
    with con:
        for _, row in s.iterrows():
            if str(row.get("status", "ok")) != "ok":
                counts["skipped"] += 1
                continue
            trial = str(row["trial"])
            if only is not None and trial not in only:
                continue
            test = _test_of(row)
            key = f"{test}|{trial}"
            measures = {str(k): _jsonable(v) for k, v in row.items()}
            model = row.get("tracking_model", "")
            model = "" if model is None or (isinstance(model, float) and math.isnan(model)) else str(model).strip()
            if not model and folder.parent.name.lower().startswith("tadpole_"):
                model = folder.parent.name  # e.g. experiments\...\runs\tadpole_v3\analysis
            old = con.execute("SELECT added, model FROM trials WHERE key=?", (key,)).fetchone()
            if old and best.get(test) and old[1] == best[test] and model != best[test]:
                counts["kept"] += 1  # already there from the recommended model
                continue
            cam = row.get("camera_recording")
            if isinstance(cam, str) and cam.strip() and cam.strip() != trial:
                # named for its tadpole from the video folder (pipeline.names_from_folders): the record this
                # recording had under the camera's name (GH2165), from the same results, gives way to it, and
                # factors a person typed for it move along
                was = f"{test}|{cam.strip()}"
                gone = con.execute("SELECT added FROM trials WHERE key=? AND results_folder=?",
                                   (was, str(folder.resolve()))).fetchone()
                if gone:
                    old = old or (gone[0], "")
                    con.execute("UPDATE OR IGNORE factors SET key=? WHERE key=? AND source NOT IN ('sheet','name')",
                                (key, was))
                    con.execute("DELETE FROM factors WHERE key=?", (was,))
                    con.execute("DELETE FROM trials WHERE key=?", (was,))
                    counts["renamed"] = counts.get("renamed", 0) + 1  # only when one was
            con.execute("INSERT OR REPLACE INTO trials VALUES (?,?,?,?,?,?,?,?)",
                        (key, trial, test, analysed, old[0] if old else now, str(folder.resolve()),
                         model, json.dumps(measures)))
            counts["updated" if old else "added"] += 1
            con.execute("DELETE FROM factors WHERE key=? AND source IN ('sheet','name','video')", (key,))
            # lost footage is left out (the lab's rule); your own exclude = no wins (SOURCES)
            if left_out(row.get("qc_picture_froze_s"), row.get("qc_not_filmed_s")):
                con.execute("INSERT OR REPLACE INTO factors VALUES (?,'exclude','yes','video')", (key,))
            sheet_f = _sheet_factors(row)
            name_f = factors_from_name(trial)
            if "social_group" not in name_f and _social(row.get("sheet", "")):  # e.g. PostCPA451 on "Dense LvD"
                sheet_f["social_group"] = _social(row.get("sheet", ""))
            for src, fac in (("name", name_f), ("sheet", sheet_f)):
                con.executemany("INSERT OR REPLACE INTO factors VALUES (?,?,?,?)",
                                [(key, n, str(v), src) for n, v in fac.items()])
    con.close()
    wb = get_setting("social_workbook", db_dir)
    if wb and Path(wb).exists():
        try:
            read_social_workbook(wb, db_dir)
        except Exception as e:  # noqa: BLE001 - the workbook is open or changed: the trials are still added
            log(f"Could not read the social groups from {Path(wb).name} ({e}).")
    log(f"Database: {counts['added']} trial{'s' * (counts['added'] != 1)} added, {counts['updated']} updated"
        + (f", {counts['kept']} kept from the model recommended for their test" if counts["kept"] else "")
        + (f", {counts.get('renamed')} now named for their tadpole (no longer the camera's name)"
           if counts.get("renamed") else "")
        + (f", {counts['skipped']} failed trial{'s' * (counts['skipped'] != 1)} left out" if counts["skipped"] else "") + f" ({folder.name}).")
    _changed(db_dir)
    return counts


def _changed(db_dir) -> None:
    """The database changed: the reports' start page says again which reports are up to date (if there is one)."""
    try:
        if ((Path(db_dir) if db_dir else default_dir()) / REPORTS / INDEX_PAGE).exists():
            reports_index(db_dir)
    except Exception:  # noqa: BLE001 - a start page open or locked never stops the change itself
        pass


def merge_measures(updates: dict[str, dict], db_dir: str | Path | None = None) -> int:
    """Add or replace measures of trials already in the database (key -> {measure: value}): measures added to
    the analysis after the trials were analysed (their summary.csv files get them too). Other measures and the
    factors are kept. Returns how many trials changed."""
    con = connect(db_dir)
    n = 0
    with con:
        for key, vals in updates.items():
            row = con.execute("SELECT measures FROM trials WHERE key=?", (key,)).fetchone()
            if not row:
                continue
            m = json.loads(row[0]) if row[0] else {}
            m.update({str(k): _jsonable(v) for k, v in vals.items()})
            con.execute("UPDATE trials SET measures=? WHERE key=?", (json.dumps(m), key))
            n += 1
    con.close()
    if n:
        _changed(db_dir)
    return n


def remove(keys: list[str], db_dir: str | Path | None = None) -> int:
    con = connect(db_dir)
    with con:
        n = sum(con.execute("DELETE FROM trials WHERE key=?", (k,)).rowcount for k in keys)
        con.executemany("DELETE FROM factors WHERE key=?", [(k,) for k in keys])
    con.close()
    _changed(db_dir)
    return n


def snapshot(keys: list[str], db_dir: str | Path | None = None) -> dict:
    """These trials' rows and factors as they are now (for undo after remove)."""
    con = connect(db_dir)
    out = {}
    for table in ("trials", "factors"):
        cols, rows = None, []
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            cur = con.execute(f"SELECT * FROM {table} WHERE key IN ({','.join('?' * len(part))})", part)
            cols = [c[0] for c in cur.description]
            rows += cur.fetchall()
        out[table] = (cols, rows)
    con.close()
    return out


def restore(snap: dict, db_dir: str | Path | None = None) -> int:
    """Put back what snapshot() kept; returns the number of trials."""
    con = connect(db_dir)
    with con:
        for table in ("trials", "factors"):
            cols, rows = snap[table]
            if rows:
                con.executemany(f"INSERT OR REPLACE INTO {table} ({','.join(cols)}) "
                                f"VALUES ({','.join('?' * len(cols))})", rows)
    con.close()
    _changed(db_dir)
    return len(snap["trials"][1])


BUILT_IN = ("key", "trial", "test", "analysed", "added", "results_folder", "tracking_model")
NOTE = "note"  # your note on a trial (trial_notes.py): a column of its own, not a factor


def bad_factor_names(names, db_dir: str | Path | None = None) -> list[str]:
    """Of these column names, the ones a factor cannot have: the table's own columns, and the measures (a
    factor would replace the measured values, e.g. the PI, in every view and report)."""
    df, facs = table(db_dir)
    taken = {c.lower() for c in BUILT_IN} | ({str(c).lower() for c in df.columns} - {f.lower() for f in facs})
    taken.discard(NOTE)
    return [n for n in names if str(n).strip().lower() in taken]


class FactorNameError(ValueError):
    pass


def set_factor(keys: list[str], name: str, value: str, db_dir: str | Path | None = None) -> None:
    """Your value of one factor for these trials (empty value = remove yours; a value from the trial's
    name or sheet then shows again)."""
    name = name.strip()
    if not name:
        raise FactorNameError("Type a column name (e.g. group, clutch, stage).")
    if str(value).strip() and bad_factor_names([name], db_dir):
        raise FactorNameError(f"'{name}' is already a column of the results (a measure or the table's own), so it "
                              f"cannot be typed in. Use another name, e.g. '{name}_note'.")
    con = connect(db_dir)
    with con:
        for k in keys:
            if str(value).strip():
                con.execute("INSERT OR REPLACE INTO factors VALUES (?,?,?,'you')", (k, name, str(value).strip()))
            else:
                con.execute("DELETE FROM factors WHERE key=? AND name=? AND source='you'", (k, name))
    con.close()
    if name != NOTE:  # a note does not make a report old (report pages show notes as they are)
        _changed(db_dir)


# ----------------------------------------------------------------------------- reading
def table(db_dir: str | Path | None = None, test: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """One row per trial: key, trial, test, analysed, results_folder, every measure, every factor
    (factors win over measures with the same name). Returns (table, factor names)."""
    con = connect(db_dir)
    q = "SELECT key, trial, test, analysed, added, results_folder, model, measures FROM trials"
    rows = con.execute(q + (" WHERE test=?" if test else "") + " ORDER BY test, trial",
                       (test,) if test else ()).fetchall()
    fac = pd.read_sql_query("SELECT key, name, value, source FROM factors", con)
    con.close()
    recs = []
    for key, trial, t, analysed, added, folder, model, meas in rows:
        r = json.loads(meas) if meas else {}
        r.update(key=key, trial=trial, test=t, analysed=analysed, added=added, results_folder=folder,
                 tracking_model=model)
        recs.append(r)
    df = pd.DataFrame(recs)
    names: list[str] = []
    if len(fac) and len(df):
        fac["rank"] = fac["source"].map({s: i for i, s in enumerate(SOURCES)}).fillna(9)
        fac = fac.sort_values("rank").drop_duplicates(["key", "name"], keep="first")
        wide = fac.pivot(index="key", columns="name", values="value")
        names = sorted(wide.columns, key=str.lower)
        df = df.drop(columns=[c for c in names if c in df.columns]).merge(wide, left_on="key", right_index=True,
                                                                         how="left")
        names = [n for n in names if n != NOTE]  # your notes: in the table, never a factor of any analysis
    if len(df) and _number_repeat_tests(df) and "trial_no" not in names:
        names = sorted(names + ["trial_no"], key=str.lower)
    df = df.copy()  # one block again after the columns added one by one (pandas PerformanceWarning)
    # first_tests: a tadpole whose Trial 1 was of the other test
    other = _numbered_over_both(df if test is None else table(db_dir)[0]) if len(df) and "trial_no" in df else {}
    if len(df):  # every body-length measure also in mm and mm/s (stored in earlier versions: from mm_per_bl)
        from .metrics import add_mm_twin_columns

        df = add_mm_twin_columns(df)
    if len(df) and "roi_frac_time" in df:
        df["extreme"] =[extreme_of(v, t) for v, t in zip(pd.to_numeric(df["roi_frac_time"], errors="coerce"),
                                                          df["test"])]
    if len(df) and "roi_frac_time" in df:  # the five fixed classes (profiles.py)
        from .profiles import preference_class

        df["preference"] = [preference_class(v, t) for v, t in zip(pd.to_numeric(df["roi_frac_time"], errors="coerce"),
                                                                    df["test"])]
    first = ["key", "trial", "test", "preference", "extreme"] + names + ["analysed", "results_folder"]
    if len(df):
        df = df[[c for c in first if c in df.columns] + [c for c in df.columns if c not in first]]
    df.attrs[OTHER_TEST_FIRST] = other  # (last: joining tables loses it)
    return df, names


OTHER_TEST_FIRST = "numbered over both tests"


def _numbered_over_both(df: pd.DataFrame) -> dict[str, str]:
    """{key: the other test} of the trials labeled Trial 2 or later whose tadpole has no Trial 1 of that test but one
    of another test: its numbers may count both tests (a Trial 2 that is the tadpole's first light/dark test)."""
    no, animal = pd.to_numeric(df["trial_no"], errors="coerce"), animal_of(df)
    first = df[~(no >= 2)].groupby([animal[~(no >= 2)], "test"]).size()
    out = {}
    for i in df.index[no >= 2]:
        tests = set(first.loc[animal[i]].index) if animal[i] in first.index.get_level_values(0) else set()
        if tests and df.at[i, "test"] not in tests:
            out[str(df.at[i, "key"])] = sorted(tests)[0]
    return out


def _number_repeat_tests(df: pd.DataFrame) -> int:
    """Trial numbers the names leave out: a tadpole tested more than once in one test, whose
    first test's name says no 'trial1' (tad331_lvd_11-20-23, then tad331_lvd-trial2_11-21-23), or none of whose names
    say a trial (tad336_lvd_11-23-23, tad336_lvd_11-24-23). Its tests without a number are numbered by recording
    date, following the numbers that are there (tad311GvL_9-26-23 -> 1 before trial2, trial3, trial4). Left as they
    are: tests before or after a drug (labelled by their drug phase; a drug test is never a repeat test), a tadpole
    with a test whose date is not known, two unnumbered tests on one day, and a number that would clash with one in a
    name. Only empty trial numbers are filled; a name, the trial sheet or your own value always counts first.
    Changes df in place; returns how many trial numbers were filled."""
    phase = df.get("drug_phase", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
    when = pd.to_datetime(df.get("recorded", pd.Series(pd.NaT, index=df.index)), errors="coerce")
    no = pd.to_numeric(df.get("trial_no", pd.Series(np.nan, index=df.index)), errors="coerce")
    sel = phase.eq("")
    if not sel.any():
        return 0
    animal = animal_of(df)
    filled: dict = {}
    for _, g in df[sel].groupby([df.loc[sel, "test"], animal[sel]]):
        if len(g) < 2 or when[g.index].isna().any():
            continue
        order = sorted(g.index, key=lambda i: (when[i], no[i] if np.isfinite(no[i]) else 0, str(df.at[i, "trial"])))
        named = {int(v) for v in no[g.index] if np.isfinite(v)}
        blank_days = when[[i for i in g.index if not np.isfinite(no[i])]].value_counts()
        prev = 0
        for i in order:
            if np.isfinite(no[i]):
                prev = int(no[i])
                continue
            if blank_days.get(when[i], 0) > 1 or prev + 1 in named:
                continue  # two unnumbered tests on one day, or the number is in another test's name: not guessed
            prev += 1
            filled[i] = str(prev)
    if filled:
        if "trial_no" not in df:
            df["trial_no"] = np.nan
        df["trial_no"] = df["trial_no"].astype(object)
        for i, v in filled.items():
            df.at[i, "trial_no"] = v
    return len(filled)


def extreme_limits(test: str) -> tuple[float, float]:
    """(extreme avoider at or below, extreme preferrer at or above) for a test (LvD / GvL)."""
    return EXTREME.get(str(test), EXTREME_OTHER)


def extreme_of(pi: float, test: str = "LvD") -> str:
    """'extreme avoider', 'extreme preferrer' or 'no' ('' without a PI), with the test's limits."""
    if pi is None or not np.isfinite(pi):
        return ""
    lo, hi = extreme_limits(test)
    return "extreme avoider" if pi <= lo else "extreme preferrer" if pi >= hi else "no"


def get_setting(name: str, db_dir: str | Path | None = None) -> str:
    con = connect(db_dir)
    r = con.execute("SELECT value FROM settings WHERE name=?", (name,)).fetchone()
    con.close()
    return r[0] if r else ""


def set_setting(name: str, value: str, db_dir: str | Path | None = None) -> None:
    con = connect(db_dir)
    with con:
        con.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (name, str(value)))
    con.close()


def social_groups_from_workbook(path: str | Path) -> tuple[dict[str, str], list[str]]:
    """{tadpole number: single / sparse / dense} from a scoring workbook with one sheet per social group
    ('Dense LvD', 'Sparse LvD', 'Individual LvD'), each tadpole's block headed 'TAD 419'. Sheets that are
    not a social group (e.g. IVF sheets) are skipped and named in the notes; a tadpole whose own label
    names another group is assigned by its sheet and named in the notes."""
    xl = pd.ExcelFile(path)
    groups: dict[str, str] = {}
    notes: list[str] = []
    for sh in xl.sheet_names:
        d = pd.read_excel(xl, sheet_name=sh, header=None, dtype=str)
        tads = []
        for r in range(min(len(d), 15)):
            for c, v in d.iloc[r].items():
                m = re.match(r"\s*TAD\s*(\d+)\s*$", str(v), re.I)
                if m:
                    label = " ".join(str(d.iat[rr, c]) for rr in range(r + 1, min(r + 3, len(d)))
                                     if pd.notna(d.iat[rr, c]))
                    tads.append((m.group(1), label))
        if not tads:
            continue
        g = _social(sh)
        if not g:
            if "ivf" not in sh.lower():
                notes.append(f"Sheet '{sh}' ({len(tads)} tadpoles: {', '.join(t for t, _ in tads)}) is not single, sparse "
                             "or dense: no social group given. They are left out of the social-group comparison only "
                             "and count in every other report (e.g. as naturally mated).")
            continue
        for t, label in tads:
            own = _social(label)
            if own and own != g:
                notes.append(f"TAD {t} is on the '{sh}' sheet but its label says '{label.split()[-1]}': taken as {g}.")
            if t in groups and groups[t] != g:
                notes.append(f"TAD {t} is on two sheets ({groups[t]} and {g}): taken as {g}.")
            groups[t] = g
    return groups, notes


def read_social_workbook(path: str | Path, db_dir: str | Path | None = None) -> dict:
    """Give every trial of a tadpole in the workbook its social group (source 'lab': above the trial
    name and sheet, below your own values), and remember the workbook so later additions get it too.
    The workbook's groups are for the lab's own tadpoles: IVF tadpoles (LabA, LabB) with the same number are
    other animals and get none. Returns {'tadpoles', 'trials', 'differs_from_name', 'notes'}."""
    groups, notes = social_groups_from_workbook(path)
    if not groups:  # a wrong file: the groups read from the right one stay (they were deleted in earlier versions)
        raise ValueError(f"No tadpoles with a social group were found in {Path(path).name}. Nothing was changed. Choose the "
                         "lab's scoring workbook, the one with a sheet for each social group (for example 'Dense LvD', "
                         "'Sparse LvD' and 'Individual LvD').")
    set_setting("social_workbook", str(Path(path).resolve()), db_dir)
    df, _ = table(db_dir)
    out = {"tadpoles": len(groups), "trials": 0, "differs_from_name": [], "notes": notes}
    if not len(df) or "tadpole" not in df:
        return out
    fs = factor_sources(db_dir)
    from_name = {k: v for k, n, v, s in fs[["key", "name", "value", "source"]].itertuples(index=False)
                 if n == "social_group" and s in ("name", "sheet")} if len(fs) else {}
    blank = pd.Series("", index=df.index)
    ivf = (df.get("origin", blank).fillna("").astype(str).str.strip().ne("")
           | df.get("mating", blank).fillna("").astype(str).str.strip().str.lower().eq("ivf"))
    other = []
    con = connect(db_dir)
    with con:
        con.execute("DELETE FROM factors WHERE name='social_group' AND source='lab'")
        for key, tad, is_ivf in zip(df["key"], df["tadpole"].fillna("").astype(str).str.strip(), ivf):
            g = groups.get(tad.lstrip("0"))
            if not g:
                continue
            if is_ivf:
                other.append(key.split("|", 1)[1])
                continue
            con.execute("INSERT OR REPLACE INTO factors VALUES (?,?,?,'lab')", (key, "social_group", g))
            out["trials"] += 1
            if key in from_name and from_name[key] != g:
                out["differs_from_name"].append(f"{key.split('|', 1)[1]}: name or sheet says {from_name[key]}, "
                                                f"the workbook {g}")
    con.close()
    if other:
        notes.append(f"{len(other)} IVF trial{'s share' if len(other) != 1 else ' shares'} a tadpole number with the workbook but "
                     f"{'are other animals' if len(other) != 1 else 'is another animal'} (the "
                     f"workbook is the lab's own tadpoles): no social group given ({', '.join(sorted(other)[:12])}"
                     + (", ..." if len(other) > 12 else "") + ").")
    _changed(db_dir)
    return out


def factor_sources(db_dir: str | Path | None = None) -> pd.DataFrame:
    con = connect(db_dir)
    out = pd.read_sql_query("SELECT key, name, value, source FROM factors", con)
    con.close()
    return out


def tests_in(db_dir: str | Path | None = None) -> list[str]:
    con = connect(db_dir)
    out = [r[0] for r in con.execute("SELECT DISTINCT test FROM trials ORDER BY test")]
    con.close()
    return out


# ----------------------------------------------------------------------------- Excel
EXPORTED = "_exported"  # hidden sheet: the factors as they were when the file was made
FACTORS_READ = "factors_read"  # setting: the factors workbook as it was when it was last read back


def export_factors(path: str | Path, db_dir: str | Path | None = None) -> Path:
    """An Excel sheet of every trial's factors, to fill in and read back with import_factors. A hidden sheet
    keeps the values as they were at export, so that only the cells changed in Excel are read back."""
    df, names = table(db_dir)
    cols = ["key", "trial", "test"] + names + (["group"] if "group" not in names else []) + [NOTE]
    out = df.reindex(columns=cols) if len(df) else pd.DataFrame(columns=cols)
    how = [("EDIT FACTORS", ""),
           ("What", "One row per trial in the database. Change or fill in any factor column; add a new column for a "
                    "new factor (e.g. clutch, stage, group). Do not change the 'key' column."),
           ("Then", "Save, close Excel, and click 'Read it back from Excel' on TADPro's Results database page."),
           ("Note", "An emptied cell removes your value; a value read from the trial's name or trial sheet then "
                    "shows again."),
           ("Only changes", "Only the cells you change here are read back: values set in the app since this file was "
                            "made are kept. Do not delete or change the hidden sheet '_exported'.")]
    path = Path(path)
    set_setting(FACTORS_READ, "", db_dir)  # a new sheet: nothing of it has been read back yet
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        out.to_excel(xw, sheet_name="Factors", index=False)
        pd.DataFrame(how, columns=["", " "]).to_excel(xw, sheet_name="How to", index=False, header=False)
        out.to_excel(xw, sheet_name=EXPORTED, index=False)
        xw.book[EXPORTED].sheet_state = "hidden"
        ws = xw.book["Factors"]
        for i, c in enumerate(out.columns, 1):
            ws.column_dimensions[ws.cell(1, i).column_letter].width = 34 if c in ("key", "trial") else 14
        ws.freeze_panes = "D2"
        xw.book["How to"].column_dimensions["B"].width = 110
        xlsx_style.tidy_book(xw.book)  # filters, frozen headings, number formats, meanings
    return path


def _cell(v) -> str:
    return "" if (v is None or (isinstance(v, float) and math.isnan(v))) else str(v).strip()


def _factor_sheet(path: str | Path, sheet: str) -> pd.DataFrame:
    """A sheet of the factors workbook as text. 'NA' or 'None' typed in a cell is a value; an empty cell is ''."""
    return pd.read_excel(path, sheet_name=sheet, dtype=str, keep_default_na=False, na_values=[""]).fillna("")


def _as_last_read(path: str | Path, db_dir: str | Path | None) -> tuple[pd.DataFrame | None, str]:
    """The factors workbook as it was when it was last read back, else as it was made (the hidden sheet; None in a
    file of an older version), and a mark for that file. Without the last reading, reading a file a second time
    would put its older values back over what was typed in the app since."""
    try:
        snap = _factor_sheet(path, EXPORTED)
    except ValueError:  # no such sheet: an older file
        return None, ""
    mark = hashlib.sha1(snap.to_csv(index=False).encode("utf-8")).hexdigest()
    try:
        last = json.loads(get_setting(FACTORS_READ, db_dir) or "{}")
        if last.get("of") == mark:
            return pd.DataFrame(last["rows"], columns=last["columns"], dtype=str), mark
    except (ValueError, KeyError, TypeError):
        pass
    return snap, mark


def excel_has_changes(path: str | Path, db_dir: str | Path | None = None) -> bool:
    """Does the factors workbook hold changes made in Excel that were not read back (its 'Factors' sheet differs
    from the last reading, or from the hidden copy made with it)? A file without that copy counts as changed."""
    try:
        new = _factor_sheet(path, "Factors")
    except ValueError:
        return True
    snap, _ = _as_last_read(path, db_dir)
    if snap is None:
        return True
    norm = lambda d: d.apply(lambda c: c.map(_cell)).reset_index(drop=True)  # noqa: E731
    return list(new.columns) != list(snap.columns) or not norm(new).equals(norm(snap))


def import_factors(path: str | Path, db_dir: str | Path | None = None) -> int:
    """Read the 'Factors' sheet back: every cell changed in Excel becomes your value (an emptied cell removes
    your value). Changed means: not as it was when the file was made (the hidden '_exported' sheet) or last read
    back, so values set in the app since then are kept. A file without that sheet (made by an older version) is
    compared with the database as it is now. Returns how many changed."""
    new = _factor_sheet(path, "Factors")
    if "key" not in new:
        raise FactorNameError("The sheet has no 'key' column (make a new sheet with 'Edit all of it in Excel').")
    bad = bad_factor_names([c for c in new.columns if c not in ("key", "trial", "test")
                            and not str(c).startswith("Unnamed")], db_dir)
    if bad:
        raise FactorNameError("These column names are already columns of the results (a measure or the table's "
                              f"own): {', '.join(map(str, bad))}. Rename them in Excel (e.g. add '_note'), save, and "
                              "read it back again. Nothing was changed.")
    snap, mark = _as_last_read(path, db_dir)
    if snap is not None and "key" in snap:
        snap = snap.assign(key=snap["key"].str.strip()).drop_duplicates("key").set_index("key")
    else:
        snap = None
    cur, _ = table(db_dir)
    cur = cur.set_index("key") if len(cur) else pd.DataFrame()
    fs = factor_sources(db_dir)
    you = fs[fs.source == "you"] if len(fs) else fs
    yours = {(k, n): v for k, n, v in zip(you["key"], you["name"], you["value"])} if len(you) else {}
    changed = 0
    con = connect(db_dir)
    with con:
        for _, r in new.iterrows():
            k = r["key"].strip()
            if not k or k not in cur.index:
                continue
            for c in new.columns:
                if c in ("key", "trial", "test") or str(c).startswith("Unnamed"):
                    continue
                v = str(r[c]).strip()
                if snap is not None:
                    was = _cell(snap.at[k, c]) if (k in snap.index and c in snap.columns) else ""
                    if v == was:
                        continue  # not changed in Excel: whatever the database holds now stays
                    if v:
                        if yours.get((k, c)) == v:
                            continue
                        con.execute("INSERT OR REPLACE INTO factors VALUES (?,?,?,'you')", (k, c, v))
                    elif (k, c) in yours:  # emptied: only your own value goes
                        con.execute("DELETE FROM factors WHERE key=? AND name=? AND source='you'", (k, c))
                    else:
                        continue
                    changed += 1
                    continue
                old = _cell(cur.at[k, c]) if c in cur.columns else ""
                if v == old:
                    continue
                if v:
                    con.execute("INSERT OR REPLACE INTO factors VALUES (?,?,?,'you')", (k, c, v))
                elif (k, c) in yours:
                    con.execute("DELETE FROM factors WHERE key=? AND name=? AND source='you'", (k, c))
                else:
                    continue
                changed += 1
    con.close()
    if mark:
        set_setting(FACTORS_READ, json.dumps({"of": mark, "columns": [str(c) for c in new.columns],
                                              "rows": new.astype(str).to_numpy().tolist()}), db_dir)
    if changed:
        _changed(db_dir)
    return changed


def export_table(path: str | Path, db_dir: str | Path | None = None) -> Path:
    """The whole database for Excel: per test, the key results with the factors, and every measure."""
    from .results_book import key_table

    df, names = table(db_dir)
    path = Path(path)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        if not len(df):
            pd.DataFrame({"": ["The database is empty."]}).to_excel(xw, sheet_name="Empty", index=False)
        for t, d in df.groupby("test"):
            key, _ = key_table(d.reset_index(drop=True))
            key.insert(1, "test", t)
            for i, n in enumerate(names):
                key.insert(2 + i, n, d[n].to_numpy())
            key.to_excel(xw, sheet_name=f"{t} key results"[:31], index=False)
            d.dropna(axis=1, how="all").to_excel(xw, sheet_name=f"{t} all measures"[:31], index=False)
        xlsx_style.tidy_book(xw.book)  # filters, frozen headings, number formats, meanings
    return path


# ----------------------------------------------------------------------------- reports
TEST_FOLDERS = {"LvD": "LvD - light vs dark", "GvL": "GvL - green vs light"}
OWN_FOLDER = "Your own selections"
INDEX_PAGE = "Reports - start here.html"
REPORT_NAMES = {  # '<test> <title>' -> the report's folder name inside its test's folder, and what it shows
    "Social groups": ("Social groups", "Single vs sparse vs dense tadpoles (untreated, first test)."),
    "IVF vs naturally mated": ("IVF vs naturally mated", "IVF tadpoles against naturally mated ones."),
    "pCPA before vs after": ("pCPA before vs after", "The same naturally mated tadpoles before and after pCPA."),
    "FLX before vs after": ("FLX before vs after", "The same naturally mated tadpoles before and after FLX."),
    "IVF pCPA before vs after": ("IVF pCPA before vs after", "The same IVF tadpoles before and after pCPA."),
    "IVF FLX before vs after": ("IVF FLX before vs after", "The same IVF tadpoles before and after FLX."),
    "Repeatability day 1 vs day 2": ("Day 1 vs day 2 (repeatability)",
                                     "Control tadpoles tested twice: does each keep its own behavior (ICC)?"),
    "Age (dpf)": ("Age", "Does the age at testing go with the behavior?"),
    "what goes with the preference": ("What goes with the preference",
                                      "The atlas: which behaviors go with a high or low PI in the control tadpoles."),
    "Each tadpole - how it prefers or avoids": ("Each tadpole",
                                                "Every tadpole read against the controls: how it prefers or avoids."),
}


def report_folder(db_dir, title: str, keys: list[str] | None = None) -> Path:
    """Where a report goes: reports/<test folder>/<report> for the standing reports (e.g. 'LvD - light vs
    dark/Social groups'); reports/Your own selections/<title> for reports on selected trials and comparisons of a
    column of your choice."""
    from .runs import _clean

    base = (Path(db_dir) if db_dir else default_dir()) / REPORTS
    test, _, rest = title.partition(" ")
    if keys or rest.startswith("by ") or rest not in REPORT_NAMES:
        return base / OWN_FOLDER / _clean(f"{title} - selected trials" if keys else title, 80)
    return base / TEST_FOLDERS.get(test, f"{test} - other test") / REPORT_NAMES[rest][0]


def reports_index(db_dir=None) -> Path:
    """'Reports - start here.html' in the reports folder: every report, by test, with what it shows, when it was
    made and a link to its page. Made again after each report."""
    import html as _h
    from datetime import datetime as _dt

    from . import refresh

    base = (Path(db_dir) if db_dir else default_dir()) / REPORTS
    base.mkdir(parents=True, exist_ok=True)
    what = {v[0]: v[1] for v in REPORT_NAMES.values()}
    what["Time course over the 15 minutes"] = "Time in the ROI minute by minute: naturally mated vs LabA IVF."
    what[refresh.PER_TADPOLE] = "Excel: one row per tadpole, every measure in its own column."
    try:
        states = {s["folder"]: s["state"] for s in refresh.status(db_dir)}
    except Exception:  # noqa: BLE001 - the start page is made even if the check cannot run
        states = {}
    words = {"current": "<span class='ok'>yes</span>",
             "old": "<span class='old'>no: the database changed after it was made</span>",
             "unknown": "<span class='unk'>not known (made in earlier versions)</span>"}
    sections = []
    groups = [base / f for f in TEST_FOLDERS.values()] + sorted(
        p for p in base.iterdir() if p.is_dir() and p.name not in TEST_FOLDERS.values() and p.name != OWN_FOLDER) \
        + [base / OWN_FOLDER]
    for g in groups:
        if not g.is_dir():
            continue
        rows = []
        for d in sorted(p for p in g.iterdir() if p.is_dir()):
            pages = sorted(d.glob("*.html")) or sorted(d.glob("*.xlsx"))
            if not pages:
                continue
            made = refresh.made_time(d) or _dt.fromtimestamp(pages[0].stat().st_mtime)
            link = quote((pages[0] if pages[0].suffix == ".html" else d).relative_to(base).as_posix())
            state = words.get(states.get(d, ""), "")
            rows.append(f"<tr><td><a href='{_h.escape(link)}'>{_h.escape(d.name)}</a></td>"
                        f"<td>{_h.escape(what.get(d.name, ''))}</td><td>{made:%b} {made.day}, {made:%Y %H:%M}</td><td>{state}</td></tr>")
        if rows:
            sections.append(f"<h2>{_h.escape(g.name)}</h2><table><tr><th>Report</th><th>What it shows</th>"
                            f"<th>Made</th><th>Up to date?</th></tr>{''.join(rows)}</table>")
    n_old = sum(v == "old" for v in states.values())
    n_unk = sum(v == "unknown" for v in states.values())
    if n_old or n_unk:
        banner = ("<p class='banner'><b>" + (f"{n_old} report{'s were' if n_old != 1 else ' was'} made before the database last changed" if n_old
                  else f"{n_unk} report{'s were' if n_unk != 1 else ' was'} made before TADPro checked this")
                  + ".</b> TADPro makes every such report again by "
                  "itself while it is open (or click <b>Remake all reports</b>: Results database, Reports). "
                  "Your own selections are not checked: they show the trials you chose then.</p>")
    elif states:
        banner = (f"<p class='banner good'>All {len(states)} standing reports were made from the database as it "
                  "is now.</p>")
    else:
        banner = ""
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Reports</title><style>body{font-family:Segoe UI,"
            "Arial,sans-serif;margin:24px auto;max-width:1100px;padding:0 16px;color:#222;line-height:1.45}"
            "h2{margin-top:28px;border-bottom:1px solid #ddd}table{border-collapse:collapse;font-size:14px}"
            "td,th{padding:6px 12px;border-bottom:1px solid #eee;text-align:left}th{background:#f2f2f2}"
            "a{color:#1F4E79;font-weight:600}.ok{color:#2E7D32;font-weight:600}.old{color:#B45309;font-weight:600}"
            ".unk{color:#666}.banner{background:#FFF4E5;border:1px solid #F5C07A;border-radius:8px;padding:8px 14px}"
            ".banner.good{background:#EEF7EE;border-color:#A5D6A7}</style></head><body><h1>Reports: start here</h1>"
            "<p>Every report made from the results database, by test. Click a report to open its page; its Excel file "
            "is in the same folder. TADPro keeps them up to date by itself (Results database, Reports).</p>"
            f"<p class='unk'>'Up to date?' as checked on {_dt.now():%b} {_dt.now().day}, {_dt.now():%Y %H:%M}. TADPro writes this page again "
            "whenever the database changes and whenever a report is made.</p>"
            + banner + "".join(sections) + "</body></html>")
    p = base / INDEX_PAGE
    p.write_text(tablekit.add(page), encoding="utf-8")
    return p


class NoData(ValueError):
    """The database has no trial of the kind a report is about (e.g. no IVF tadpole was given pCPA)."""


def _report_dir(db_dir, title: str, keys: list[str] | None = None) -> Path:
    """The folder for one report (report_folder): made again, it REPLACES the earlier copy, so the reports folder
    holds one up-to-date copy of each report (each page says when it was made)."""
    from . import refresh

    d = report_folder(db_dir, title, keys)
    if d.exists():
        try:
            refresh.make_room(d, db_dir)
        except PermissionError as e:
            raise ValueError(f"The earlier '{d.name}' report is open (e.g. its Excel file): close it and make "
                             f"the report again ({e}).") from e
    d.mkdir(parents=True)
    if not keys:  # the stamp says which database the report was made from (refresh.status: up to date or not)
        refresh.stamp(d, title.partition(" ")[0], db_dir)
    return d


def _ok_rows(db_dir, test: str) -> tuple[pd.DataFrame, list[str]]:
    """The trials of one test, all of them: exclude = yes is applied with the choice of each tadpole's first
    test (first_tests), so that a later test never stands in for an excluded first one."""
    df, names = table(db_dir, test)
    if not len(df):
        raise NoData(f"No {test} trials in the database yet.")
    return df, names


def _excluded(df: pd.DataFrame) -> pd.Series:
    """True for the trials you marked exclude = yes."""
    if "exclude" not in df:
        return pd.Series(False, index=df.index)
    return df["exclude"].fillna("").astype(str).str.strip().str.lower().isin(["yes", "y", "true", "1", "x"])


def animal_of(df: pd.DataFrame) -> pd.Series:
    """Which tadpole each trial is of: its source (origin: LabA IVF, LabB IVF, or '' for the lab's own) and its
    number, so that the lab's tadpole 420 and LabA's 420 are two animals; the trial name when no number is known."""
    blank = pd.Series("", index=df.index)
    tad = df.get("tadpole", blank).fillna("").astype(str).str.strip()
    short = tad.str.lstrip("0")
    tad = tad.where(short == "", short)
    org = df.get("origin", blank).fillna("").astype(str).str.strip()
    return pd.Series(np.where(tad != "", org + "|" + tad, "trial|" + df["trial"].astype(str)), index=df.index)


def first_tests(df: pd.DataFrame, within: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """One test per tadpole: its first (earliest recording, then the lowest trial number), so that no tadpole
    counts twice. within: a factor whose groups are compared; each tadpole then counts once in each group (e.g.
    before and after a drug), with its first test there. The first test is chosen before exclude = yes is
    applied: a tadpole whose first test is excluded is left out, and its later tests are not used instead.
    Returns (trials, notes)."""
    notes: list[str] = []
    if not len(df):
        return df, notes
    later_with_first = 0  # Trial 2+ of tadpoles whose Trial 1 is there: counted with the repeat tests below
    if within != "trial_no" and "trial_no" in df:
        # a test labelled Trial 2 or later is a repeat exposure of that tadpole to the test, also when its
        # Trial 1 is not in the database: it never stands in for a first test
        no = pd.to_numeric(df["trial_no"], errors="coerce")
        later = no >= 2
        animal = animal_of(df)
        orphan = later & ~animal.isin(animal[no.isna() | (no < 2)])
        if orphan.any():
            names = df.loc[orphan].set_index("key")["trial"].astype(str) if "key" in df else df.loc[orphan, "trial"]
            both = {k: t for k, t in (df.attrs.get(OTHER_TEST_FIRST) or {}).items() if k in names.index}
            notes.append(f"{int(orphan.sum())} test{'s' if orphan.sum() != 1 else ''} labeled Trial 2 or later left out as repeat tests, although no "
                         f"Trial 1 of that tadpole in this test is in the database: {', '.join(sorted(names))}."
                         + (f" For {len(both)} of them the Trial 1 is a {'/'.join(sorted(set(both.values())))} test: if "
                            "the numbers count both tests, theirs was a first test after all. To count them, type "
                            f"trial_no 1 for them in the trial information ({', '.join(sorted(names[k] for k in both))})."
                            if both else ""))
        later_with_first = int((later & ~orphan).sum())
        df = df[~later]
    order = df.assign(_animal=animal_of(df).to_numpy(),
                      _rec=pd.to_datetime(df["recorded"], errors="coerce") if "recorded" in df else pd.NaT,
                      _no=pd.to_numeric(df["trial_no"], errors="coerce") if "trial_no" in df else np.nan)
    by = ["_animal"] if within is None else [within, "_animal"]
    order = order.sort_values(by + ["_rec", "_no", "trial"], na_position="last")
    first = order.drop_duplicates(by, keep="first")
    n_rep = len(order) - len(first) + later_with_first
    if n_rep and within is None:
        notes.append(f"{n_rep} repeat test{'s' if n_rep != 1 else ''} of the same tadpole left out: each tadpole counts once, with its first "
                     "test (e.g. Trial 1, or the first day).")
    elif n_rep:
        notes.append(f"{n_rep} repeat test{'s' if n_rep != 1 else ''} of the same tadpole within a {within.replace('_', ' ')} group left out: "
                     "each tadpole counts once in each group, with its first test there.")
    excl = _excluded(first)
    if excl.any():
        notes.append(f"{int(excl.sum())} tadpole{'s' if excl.sum() != 1 else ''} whose first test is marked exclude = yes left out (their "
                     "later tests are not used instead).")
        first = first[~excl]
    return first.drop(columns=["_animal", "_rec", "_no"]), notes


def untreated_first_tests(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Untreated tadpoles (trials after pCPA or FLX left out), and one test per tadpole: its first (earliest
    recording, then the lowest trial number), so that no tadpole counts twice; a tadpole whose first test is
    marked exclude = yes is left out (first_tests). Returns (trials, notes)."""
    notes = []
    phase = df.get("drug_phase", pd.Series("", index=df.index)).fillna("").astype(str).str.lower()
    after = phase.eq("after")
    if after.any():
        notes.append(f"{int(after.sum())} trial{'s' if after.sum() != 1 else ''} after a drug (pCPA, FLX) left out: untreated tadpoles only "
                     "(the tests before the drug are kept).")
        df = df[~after]
    df, more = first_tests(df)
    return df, notes + more


def control_first_tests(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The control tadpoles: untreated (trials after pCPA or FLX left out), naturally mated
    (IVF tadpoles left out: they are kept only in the IVF comparison, like treated tadpoles in their drug
    comparison), one test per tadpole (its first; Trial 2 or later is a repeat test). The reference ('atlas') for
    what goes with the preference, and for placing any other tadpole (percentiles). Returns (trials, notes)."""
    df, notes = untreated_first_tests(df)
    ivf = _is_ivf(df)
    if ivf.any():
        notes.append(f"{int(ivf.sum())} IVF tadpole{'s' if ivf.sum() != 1 else ''} left out: controls are naturally mated (IVF tadpoles are "
                     "only in the IVF vs naturally mated comparison).")
    return df[~ivf], notes


def controls_for(test: str, db_dir: str | Path | None = None) -> pd.DataFrame:
    """The control tadpoles of one test (control_first_tests), or an empty table."""
    try:
        df, _ = _ok_rows(db_dir, test)
    except ValueError:
        return pd.DataFrame()
    df, _ = control_first_tests(df)
    return df[~_excluded(df)] if len(df) else df


STANDARD = {  # the lab's standing comparisons: (factor, title, groups in order)
    "social": ("social_group", "Social groups: single vs sparse vs dense", SOCIAL),
    "mating": ("mating", "IVF vs naturally mated", MATING),
}


def standard_report(kind: str, test: str, db_dir: str | Path | None = None, keys: list[str] | None = None) -> Path:
    """One of the lab's standing comparisons ('social' or 'mating') for one test (LvD / GvL): every key
    measure, mean ± SEM, Mann-Whitney U (2 groups) or Kruskal-Wallis with pairwise Mann-Whitney (3), and the
    PI of each group against chance (25%). Untreated tadpoles, one test per tadpole. Returns the web page."""
    from .compare_groups import write_comparison

    factor, title, levels = STANDARD[kind]
    df, _ = _ok_rows(db_dir, test)
    if keys:
        df = df[df["key"].isin(keys)]
    if factor not in df:
        raise NoData(f"No {test} trial has a {factor.replace('_', ' ')} yet.")
    df, notes = untreated_first_tests(df)
    g = df[factor].fillna("").astype(str).str.strip()
    canon = {lv.lower(): lv for lv in levels}
    inside = g.str.lower().isin(canon)
    if (~inside).any():  # e.g. the 'Same Batch' tadpoles: how they were raised is not known
        other = sorted(df.loc[~inside, "trial"].astype(str))
        notes.append(f"{len(other)} {test} tadpole{'s' if len(other) != 1 else ''} without a {factor.replace('_', ' ')} left out of this comparison "
                     "only; they count in every other report"
                     + (f": {', '.join(other)}." if len(other) <= 12 else "."))
    df = df[inside].copy()
    df[factor] = g[inside].str.lower().map(canon)  # 'Single' typed in Excel is the group 'single'
    counts = df[factor].value_counts()
    if (counts >= 2).sum() < 2:
        have = ", ".join(f"{k}: {v}" for k, v in counts.items()) or "none"
        raise ValueError(f"{title}: fewer than 2 groups with at least 2 {test} tadpoles ({have}).")
    notes.insert(0, f"Included: {len(df)} {test} tadpoles with a {factor.replace('_', ' ')} "
                    f"({', '.join(f'{lv} {int(counts.get(lv, 0))}' for lv in levels)}). Trials marked exclude = yes in "
                    "the database are left out.")
    few = [lv for lv in levels if 0 < int(counts.get(lv, 0)) < 2]
    if few:
        notes.insert(1, f"{', '.join(few)}: fewer than 2 tadpoles, shown but not tested.")
    findings = [_extreme_shares(df, factor, levels)]
    out = _report_dir(db_dir, f"{test} {title.split(':')[0]}", keys)
    df.assign(status="ok").to_csv(out / "data.csv", index=False)
    return write_comparison(out / "data.csv", factor, None, out_dir=out, notes_first=notes, title=f"{test} - {title}",
                            test=test, reference=controls_for(test, db_dir), findings=findings)


DRUGS = ("pCPA", "FLX")
DRUG_MATINGS = ("naturally mated", "IVF")  # each drug's pairs are reported apart by mating


def _is_ivf(df: pd.DataFrame) -> pd.Series:
    """True for IVF tadpoles (mating = IVF), as control_first_tests reads it."""
    if "mating" not in df:
        return pd.Series(False, index=df.index)
    return df["mating"].fillna("").astype(str).str.strip().str.lower().eq("ivf")


def drug_report(drug: str, test: str = "LvD", db_dir: str | Path | None = None,
                keys: list[str] | None = None, mating: str = "naturally mated") -> Path:
    """The lab's drug comparison: the same tadpoles before vs after a drug (pCPA or FLX), for one test. Each
    tadpole's first test before and its first test after the drug, paired by tadpole: on every key measure the
    mean ± SEM on each day and Shapiro-Wilk on each day, then a two-tailed paired t-test if both are normal,
    otherwise the Wilcoxon signed-rank test (Barrus et al. 2026); the PI on each day against chance (25%).
    Tadpoles with only one of the two tests are left out (named on the page).
    mating: 'naturally mated' (the lab's drug comparison, report '<drug> before vs after') or 'IVF' (its own
    report, 'IVF <drug> before vs after'): IVF tadpoles never enter the naturally mated pairs, as they never enter
    the controls. Returns the web page."""
    from .compare_groups import write_comparison

    ivf_only = mating.strip().lower() == "ivf"
    if not ivf_only and mating.strip().lower() != "naturally mated":
        raise ValueError(f"mating must be one of {', '.join(DRUG_MATINGS)} (got {mating!r}).")
    group = "IVF" if ivf_only else "naturally mated"
    df, _ = _ok_rows(db_dir, test)
    if keys:
        df = df[df["key"].isin(keys)]
    if "drug" not in df or "drug_phase" not in df:
        raise NoData(f"No {test} trial has a drug yet.")
    d = df[df["drug"].fillna("").astype(str).str.strip().str.lower() == drug.lower()].copy()
    d["drug_phase"] = d["drug_phase"].fillna("").astype(str).str.strip().str.lower()
    d = d[d["drug_phase"].isin(["before", "after"])]
    ivf = _is_ivf(d)
    other = d[ivf != ivf_only]
    d = d[ivf == ivf_only]
    if not len(d):
        raise NoData(f"No {test} trials of {group} tadpoles with {drug} in the database.")
    d, notes = first_tests(d, within="drug_phase")  # each tadpole's first test before and its first after
    if len(other):
        n_other = animal_of(other).nunique()
        notes.append(f"{n_other} {'naturally mated' if ivf_only else 'IVF'} tadpole{'s' if n_other != 1 else ''} given {drug} left out: "
                     + ("they are the lab's drug comparison, report '" + drug + " before vs after'."
                        if ivf_only else
                        f"IVF tadpoles are in their own report, 'IVF {drug} before vs after', and never in this "
                        "one (as they are never controls)."))
    d["animal"] = animal_of(d).to_numpy()
    n_phase = d.groupby("animal")["drug_phase"].nunique()
    paired = set(n_phase[n_phase == 2].index)
    alone = d[~d["animal"].isin(paired)]
    if len(alone):
        notes.append(f"{alone['animal'].nunique()} tadpole{'s' if alone['animal'].nunique() != 1 else ''} tested only before or only after {drug} left out (no "
                     f"pair): {', '.join(sorted(alone['trial'].astype(str)))}.")
    d = d[d["animal"].isin(paired)].copy()
    if len(paired) < 3:
        raise ValueError(f"{drug} ({test}, {group}): fewer than 3 tadpoles tested both before and after "
                         f"({len(paired)}).")
    notes.insert(0, f"Included: {len(paired)} {group} {test} tadpoles tested before and after {drug}, paired by "
                    "tadpole (each tadpole's first test before and first test after). Trials marked exclude = yes in "
                    "the database are left out.")
    lo, hi = extreme_limits(test)
    ext = pd.Series([extreme_of(v, test) for v in pd.to_numeric(d["roi_frac_time"], errors="coerce")], index=d.index)
    parts = []
    for ph in ("before", "after"):
        sel = d["drug_phase"] == ph
        parts.append(f"{ph} {int((sel & (ext == 'extreme avoider')).sum())} / "
                     f"{int((sel & (ext == 'extreme preferrer')).sum())} of {int(sel.sum())}")
    notes.append(f"Extreme avoiders (PI <= {lo:.2f}) / extreme preferrers (PI >= {hi:.2f}): " + "; ".join(parts)
                 + " (the same tadpoles on both days, so not tested as independent groups).")
    notes.append(f"Before is also the first day and after the second: a change can come from the second test as well as "
                 f"from {drug}. Untreated tadpoles tested on two days are in the report 'Day 1 vs day 2 "
                 "(repeatability)'; untreated ones tested on the same two days as these would tell the two apart.")
    prefix = "IVF " if ivf_only else ""
    out = _report_dir(db_dir, f"{test} {prefix}{drug} before vs after", keys)
    d.assign(status="ok").to_csv(out / "data.csv", index=False)
    return write_comparison(out / "data.csv", "drug_phase", "animal", out_dir=out, notes_first=notes,
                            title=f"{test} - {prefix}{drug}: before vs after (same {group} tadpoles)", test=test,
                            reference=controls_for(test, db_dir))


AGE_BINS = {"LvD": [0, 11.5, 12.5, 13.5, 14.5, 99], "GvL": [0, 13.5, 16.5, 99]}


def _age_labels(dpf: pd.Series, bins: list) -> list[str]:
    """'10-11 dpf', '12 dpf', ... '15-20 dpf': the ages that are really in each group (in earlier versions the names
    were fixed)."""
    out = []
    for a, b in zip(bins, bins[1:]):
        here = dpf[(dpf > a) & (dpf <= b)]
        lo, hi = (here.min(), here.max()) if len(here) else (math.floor(a) + 1, math.floor(b))
        out.append(f"{lo:.0f} dpf" if round(lo) == round(hi) else f"{lo:.0f}-{hi:.0f} dpf")
    return out if len(set(out)) == len(out) else [f"{x} ({k})" for k, x in enumerate(out, 1)]


AGE_TREND = [("roi_frac_time", "PI"), ("roi_frac_time_part1", "PI, first third (first 5 min)"),
             ("roi_frac_time_part3", "PI, last third (last 5 min)"),
             ("roi_frac_change_last_vs_first", "Change in PI, last - first third (build-up or loss)"),
             ("roi_frac_slope_per_min", "Slope of the per-minute ROI share"), ("roi_n_visits", "Swimming bouts"),
             ("roi_mean_visit_s", "Mean bout duration"), ("roi_median_time_outside_s", "Time outside between bouts"),
             ("roi_uturns_per_approach", "U-turns at the ROI border (per approach)"), ("mean_speed_mm_s", "Speed (mm/s)"),
             ("frac_time_swimming", "Time swimming"), ("frac_time_stalled", "Time still"),
             ("swim_starts_per_min", "Swim starts per minute"), ("body_length_mm", "Body length"),
             ("eye_distance_mm", "Distance between the eyes"),
             ("body_length_video_mm", "Body length to the fin tip (video)")]


def age_report(test: str = "LvD", db_dir: str | Path | None = None, keys: list[str] | None = None) -> Path:
    """Age in days post fertilisation (dpf) at testing: every tadpole is tested at stage 48, so this asks whether
    the age in days still goes with the preference, its build-up or loss over the trial, or how it is shown.
    Untreated, naturally mated tadpoles, one test per tadpole (as the standing reports); age from the trial sheet
    (age_dpf) or a factor 'dpf' / 'age_dpf' you set. Groups by age (mean ± SEM, Kruskal-Wallis and Holm-corrected
    pairs, as every comparison page) and the Spearman correlation of each measure with dpf (false-discovery-rate
    q across the measures), on the page and in spearman_vs_dpf.csv. Returns the web page."""
    from scipy import stats

    from .compare_groups import fmt_p, write_comparison

    df, _ = _ok_rows(db_dir, test)
    if keys:
        df = df[df["key"].isin(keys)]
    age = None
    for col in ("dpf", "age_dpf"):
        if col in df:
            v = pd.to_numeric(df[col], errors="coerce")
            age = v if age is None else age.fillna(v)
    if age is None or age.notna().sum() == 0:
        raise NoData(f"No {test} trial has an age (age_dpf in the trial sheet, or a factor 'dpf').")
    df = df.assign(dpf=age)
    df, notes = control_first_tests(df)
    no_age = df["dpf"].isna()
    if no_age.any():
        notes.append(f"{int(no_age.sum())} tadpole{'s' if no_age.sum() != 1 else ''} without a recorded age left out.")
    df = df[~no_age].copy()
    if len(df) < 6:
        raise ValueError(f"Age ({test}): fewer than 6 tadpoles with a recorded age ({len(df)}).")
    if test in AGE_BINS:
        bins = AGE_BINS[test]
        labels = _age_labels(df["dpf"], bins)
    else:  # other tests: three groups of about equal size
        qs = np.unique(np.quantile(df["dpf"], [0, 1 / 3, 2 / 3, 1]))
        bins = [0, *qs[1:-1], 99]
        labels = _age_labels(df["dpf"], bins)
    df["age_group"] = pd.cut(df["dpf"], bins=bins, labels=labels).astype(str)
    rows = []
    for col, name in AGE_TREND:
        if col not in df:
            continue
        y = pd.to_numeric(df[col], errors="coerce")
        ok = y.notna()
        if ok.sum() < 6 or y[ok].nunique() < 3:
            continue
        rho, p = stats.spearmanr(df.loc[ok, "dpf"], y[ok])
        rows.append({"measure": name, "column": col, "n": int(ok.sum()), "spearman_rho": float(rho), "p": float(p)})
    sp = pd.DataFrame(rows)
    if len(sp):
        sp["q"] = _bh(sp["p"].tolist())
    counts = df["age_group"].value_counts()
    notes.insert(0, f"Included: {len(df)} untreated, naturally mated {test} tadpoles with a recorded age "
                    f"({df['dpf'].min():.0f}-{df['dpf'].max():.0f} dpf; "
                    + ", ".join(f"{lb} {int(counts.get(lb, 0))}" for lb in labels) + "). All were tested at stage 48: "
                    "a tadpole older at stage 48 took longer to reach it.")
    for _, r in sp.iterrows():
        notes.append(f"Spearman with dpf, {r['measure']}: rho = {r['spearman_rho']:+.2f}, {fmt_p(r['p'])} "
                     f"({fmt_p(r['q'], 'q')}, n = {int(r['n'])}).")
    notes.append("Caution: age can go with the batch and the recording day; look at which days each age group "
                 "comes from (data.csv) before reading an age effect.")
    out = _report_dir(db_dir, f"{test} Age (dpf)", keys)
    sp.round(4).to_csv(out / "spearman_vs_dpf.csv", index=False)
    df.assign(status="ok").to_csv(out / "data.csv", index=False)
    return write_comparison(out / "data.csv", "age_group", None, out_dir=out, notes_first=notes,
                            title=f"{test} - Age (dpf) at stage 48")


def _extreme_shares(df: pd.DataFrame, factor: str, levels) -> str:
    """Each group's share of extreme avoiders and extreme preferrers (the test's limits, EXTREME), each tested
    between the groups with Fisher's exact test (Holm-corrected pairs for 3 groups). The two ends are tested
    apart: pooled, a group of avoiders and a group of preferrers would look alike."""
    from scipy import stats

    from .compare_groups import fmt_p, holm

    test = str(df["test"].iloc[0]) if "test" in df and len(df) else "Other"
    lo, hi = extreme_limits(test)
    ext = pd.Series([extreme_of(v, test) for v in pd.to_numeric(df["roi_frac_time"], errors="coerce")], index=df.index)
    keep = ext != ""
    df, ext = df[keep], ext[keep]
    present = [lv for lv in levels if (df[factor] == lv).any()]
    counts = {lv: (int(((df[factor] == lv) & (ext == "extreme avoider")).sum()),
                   int(((df[factor] == lv) & (ext == "extreme preferrer")).sum()),
                   int((df[factor] == lv).sum())) for lv in present}
    src = ("outside the central 95% of untreated single tadpoles in Barrus et al. 2026" if test in EXTREME
           else "fixed limits")
    out = [f"Extreme tadpoles (extreme avoider: PI {lo:.2f} or less; extreme preferrer: PI {hi:.2f} or more; "
           f"{src}): " + "; ".join(f"{lv} {av} extreme avoider{'s' if av != 1 else ''} and {pr} extreme "
                                   f"preferrer{'s' if pr != 1 else ''} of {n}" for lv, (av, pr, n) in counts.items())
           + "."]
    pairs = [(a, b) for i, a in enumerate(present) for b in present[i + 1:]]
    for k, end in ((0, "avoiders"), (1, "preferrers")):
        if not pairs:
            break
        ps = [float(stats.fisher_exact([[counts[a][k], counts[a][2] - counts[a][k]],
                                         [counts[b][k], counts[b][2] - counts[b][k]]]).pvalue) for a, b in pairs]
        ps = ps if len(pairs) == 1 else holm(ps)
        how = "Fisher's exact test" + ("" if len(pairs) == 1 else ", Holm-corrected")
        diff = [f"{a} vs {b} {fmt_p(p)}" for (a, b), p in zip(pairs, ps) if p < 0.05]
        if diff:
            out.append(f"Share of extreme {end}: the groups differ ({how}): " + "; ".join(diff) + ".")
        else:
            out.append(f"Share of extreme {end}: no clear difference between the groups ({how}, "
                       + (fmt_p(ps[0]) if len(ps) == 1 else f"smallest {fmt_p(min(ps))}") + ").")
    return " ".join(out)


def compare_report(test: str, factor: str, pair: str | None = None, db_dir: str | Path | None = None,
                   keys: list[str] | None = None) -> Path:
    """Compare the groups of one factor (e.g. drug_phase: before / after) for one test, on
    every key measure (mean ± SEM, the lab's tests). keys: only these trials. Each tadpole counts once in each
    group (its first test there); trials after a drug are kept. Two groups with the same tadpoles in both are compared
    paired by tadpole. Before / after a drug: one drug, and IVF and naturally mated tadpoles apart. Returns the web page."""
    from .compare_groups import write_comparison

    df, _ = _ok_rows(db_dir, test)
    if keys:
        df = df[df["key"].isin(keys)]
    if factor not in df:
        raise ValueError(f"No factor '{factor}' for the {test} trials.")
    df = df[df[factor].fillna("").astype(str).str.strip() != ""].copy()  # trials without a value are in no group
    df[factor] = df[factor].astype(str).str.strip()
    if factor == "drug_phase" and "drug" in df:
        kinds = df["drug"].fillna("").astype(str).str.strip() + np.where(_is_ivf(df), " (IVF)", " (naturally mated)")
        if kinds.nunique() > 1:
            raise ValueError("These trials are of more than one drug, or of IVF and naturally mated tadpoles: "
                             + ", ".join(sorted(kinds.unique())) + ". Each has its own before vs after report (under "
                             "'Before vs after a drug'); or select the trials of one of them first")
    df, notes = first_tests(df, within=factor)
    if df[factor].nunique() < 2:
        raise ValueError(f"The {test} trials have fewer than 2 groups of '{factor}'.")
    df["animal"] = animal_of(df).to_numpy()
    n_in = df.groupby("animal")[factor].nunique()
    both = set(n_in[n_in > 1].index)
    if both and not pair:
        if df[factor].nunique() == 2 and len(both) >= 3:
            alone = df[~df["animal"].isin(both)]
            df, pair = df[df["animal"].isin(both)].copy(), "animal"
            notes.append(f"The same {len(both)} tadpoles are in both groups, so they are compared paired by tadpole."
                         + (f" {len(alone)} trial{'s' if len(alone) != 1 else ''} of tadpoles in only one group left out: "
                            f"{', '.join(sorted(alone['trial'].astype(str)))}." if len(alone) else ""))
        else:
            notes.append(f"CAUTION: {len(both)} tadpole{'s are' if len(both) != 1 else ' is'} in more than one group. The tests take every value for "
                         "a different tadpole, so their p values are only a guide here.")
    notes.insert(0, f"Included: {len(df)} {test} trial{'s' if len(df) != 1 else ''} with a {factor.replace('_', ' ')}, one per tadpole in each "
                    "group (trials after a drug are kept).")
    out = _report_dir(db_dir, f"{test} by {factor}", keys)
    data = df.assign(status="ok")
    data.to_csv(out / "data.csv", index=False)
    page = write_comparison(out / "data.csv", factor, pair or None, out_dir=out, notes_first=notes, test=test,
                            title=f"{test} - {factor_label(factor)}: the groups compared",
                            reference=controls_for(test, db_dir))
    return page


def repeat_report(test: str = "LvD", db_dir: str | Path | None = None, by: str = "social_group") -> Path:
    """Repeatability: the same control tadpoles (untreated, naturally mated) tested twice in one test, day 1 vs
    day 2 (their first two tests, by date then trial number). ICC(2,1) (as the lab's ICC script), the variability
    on each day (CV), each tadpole's two days side by side; and the ICC within each group of `by` (e.g. the social
    groups) as its own sheet. ICC is only computed here, across days for the same tadpoles. Returns the web page."""
    from .compare_groups import label, measures_of, write_comparison
    from .profiles import icc_a1

    df, _ = _ok_rows(db_dir, test)
    phase = df.get("drug_phase", pd.Series("", index=df.index)).fillna("").astype(str).str.lower()
    df = df[~phase.eq("after")]
    if "mating" in df:
        df = df[~df["mating"].fillna("").astype(str).str.lower().eq("ivf")]
    df = df[~_excluded(df)].copy()
    df["animal"] = animal_of(df).to_numpy()
    df["_rec"] = pd.to_datetime(df.get("recorded"), errors="coerce")
    df["_no"] = pd.to_numeric(df.get("trial_no"), errors="coerce")
    df = df.sort_values(["animal", "_rec", "_no", "trial"], na_position="last")
    df["_k"] = df.groupby("animal").cumcount()
    twice = df.groupby("animal")["_k"].transform("max") >= 1
    d = df[twice & (df["_k"] <= 1)].copy()
    if d["animal"].nunique() < 3:
        raise ValueError(f"{test}: fewer than 3 control tadpoles tested twice ({d['animal'].nunique()}).")
    d["day"] = np.where(d["_k"] == 0, "Day 1", "Day 2")
    notes = [f"Included: {d['animal'].nunique()} {test} control tadpoles (untreated, naturally mated) tested twice: "
             "their first two tests (Day 1 = the earlier). Trials marked exclude = yes are left out."]
    sheets, findings = {}, []
    by_name = {"social_group": "Social group"}.get(by, by.replace("_", " ").capitalize())
    if by in d:
        rows = []
        grp = d.groupby("animal")[by].first().fillna("").astype(str).str.strip()
        for g in sorted(v for v in grp.unique() if v):
            ids = set(grp[grp == g].index)
            sub = d[d["animal"].isin(ids)]
            for col, name, unit, *_ in measures_of(d):
                if col not in sub:
                    continue
                w = sub.assign(_v=pd.to_numeric(sub[col], errors="coerce")).pivot_table(
                    index="animal", columns="day", values="_v", aggfunc="first")
                if not {"Day 1", "Day 2"} <= set(w.columns):
                    continue
                r = icc_a1(w["Day 1"], w["Day 2"])
                rows.append({by_name: g, "Behavior": "PI" if col == "roi_frac_time" else label(col, name, unit),
                             "Tadpoles": r["n"], "ICC": r["icc"],
                             "95% low": r["low"], "95% high": r["high"], "p": r["p"], "Reading": r["reading"]})
        if rows:
            t = pd.DataFrame(rows)
            sheets[f"ICC per {by_name.lower()}"[:31]] = (
                t, f"The repeatability (ICC, day 1 vs day 2) within each {by_name.lower()} separately.")
            pi = t[t["Behavior"] == "PI"]
            if len(pi):
                findings.append(f"Does each tadpole keep its PI, within each {by_name.lower()}: " + "; ".join(
                    f"{r[by_name]} ICC {r['ICC']:.2f} ({r['95% low']:.2f} to {r['95% high']:.2f}, n {r['Tadpoles']})"
                    if pd.notna(r["ICC"]) else f"{r[by_name]} too few (n {r['Tadpoles']})" for _, r in pi.iterrows()))
    out = _report_dir(db_dir, f"{test} Repeatability day 1 vs day 2", None)
    d.drop(columns=["_rec", "_no", "_k"]).assign(status="ok").to_csv(out / "data.csv", index=False)
    return write_comparison(out / "data.csv", "day", "animal", out_dir=out, notes_first=notes,
                            title=f"{test} - Repeatability: the same tadpoles on day 1 and day 2", test=test,
                            reference=controls_for(test, db_dir), extra_sheets=sheets, findings=findings)


def _bh(p: list[float]) -> list[float]:
    """Benjamini-Hochberg q-values (false discovery rate)."""
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q.tolist()
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    qq = np.empty(len(pv))
    qq[order] = np.clip(ranked, 0, 1)
    q[ok] = qq
    return q.tolist()


# measures that are the preference itself (or the hand score): not "what goes with" it
_SAME_AS_PI = re.compile(r"^(roi_frac_time|frac_time_(light|dark|green)$|time_s_|preference_index|pref_ratio_|"
                         r"area_frac_|roi_area_frac|roi_sampled_frac|roi_n_samples|how_roi_pct_of|control_frac_time$)")
_SKIP = re.compile(r"^(qc_|window_start|duration_s$|tracked_s$|fps$|nyquist_hz$|scene_start_s$|body_length_px$|"
                   r"n_times_to_check$|seconds_to_check$|n_decisions_applied$|seconds_decided_by_person$|"
                   r"visible_time_s$|edge_band_bl$)")
# counts and totals over the time the tadpole was seen (light/dark: grow with the time in the light = the PI)
_AMOUNT = re.compile(r"^(n_|total_|roi_n_stalls$|roi_stall_s$|distance_bl_|roi_head_dips$|roi_peeks$|"
                     r"roi_quick_reentries$|roi_quick_excursions$|roi_border_uturns$|roi_border_turnbacks$|"
                     r"roi_border_approaches|roi_visits_(pass_through|turned_back|unclear)$|wall_laps)")
# measures that ARE how a preference shows (visits, bout time, first entry): reported apart
_HOW = re.compile(r"^(roi_n_visits|roi_mean_visit_s|roi_median_visit_s|roi_entries_per_min|n_entries_|mean_visit_s_|"
                  r"latency_s_|n_zone_transitions|roi_visits_|roi_frac_visits|roi_quick|roi_peeks|roi_head_dip|roi_stall_share$)")


NAMES = {  # readable names for measures that are not in the comparison or key tables
    "mean_visit_s_dark": "Mean time per visit to the dark (s)", "mean_visit_s_light": "Mean bout duration in the light (s)",
    "mean_visit_s_green": "Mean bout duration in the green (s)", "roi_median_visit_s": "Median bout duration (s)",
    "roi_median_time_outside_s": "Median time outside the ROI between bouts (s)",
    "roi_entries_per_min": "ROI entries per minute", "frac_time_stalled": "Share of the time still (stalled)",
    "frac_time_swimming": "Share of the time swimming", "frac_time_hovering": "Share of the time hovering",
    "mean_stall_s": "Mean stall duration (s)", "max_stall_s": "Longest stall (s)",
    "mean_speed_bl_s": "Average speed (body lengths/s)", "mean_swim_speed_mm_s": "Swimming speed while swimming (mm/s)",
    "mean_swim_speed_bl_s": "Swimming speed while swimming (body lengths/s)",
    "mean_speed_bl_s_light": "Average speed in the light (body lengths/s)",
    "mean_speed_bl_s_green": "Average speed in the green (body lengths/s)",
    "swim_starts_per_min": "Swim starts per minute", "swim_starts_per_min_light": "Swim starts per minute in the light",
    "mean_swim_episode_s": "Mean swim episode (s)", "frac_time_edge_light": "Time near the wall in the light (share)",
    "mean_dist_wall_mm": "Mean distance from the wall (mm)", "turn_laterality_index": "Turning bias (+ left)",
    "head_scans_per_stalled_min": "Head scans per minute still", "frac_time_head_tilted": "Share of the time head tilted",
    "latency_s_dark": "Latency to the first dark entry (s)", "n_entries_light": "Entries into the light",
    "n_entries_dark": "Entries into the dark", "roi_frac_time_near_border": "Share of ROI time near the border",
    "roi_frac_time_wall": "Share of ROI time at the wall", "body_length_mm": "Body length (mm)",
    "eye_distance_mm": "Distance between the eyes (mm)", "body_length_eye_ratio": "Body length in eye distances",
    "body_length_video_mm": "Body length to the fin tip (video, mm)",
    "body_length_video_eye_ratio": "Body length to the fin tip in eye distances (video)",
}


def _plain(col: str) -> str:
    from .compare_groups import MEASURES
    from .results_book import KEY

    from .glossary import plain_name

    for c, name, unit, *_ in MEASURES:
        if c == col:
            return f"{name} ({unit})" if unit and f"({unit}" not in name else name
    for c, head, _ in KEY:
        if c == col:
            return head
    return NAMES.get(col) or plain_name(col)


FACTOR_LABELS = {"social_group": "Social group", "sheet": "Sheet of the scoring workbook",
                 "drug": "Drug (given before or after this test)", "drug_phase": "Before/after drug", "mating": "Mating",
                 "origin": "IVF from", "trial_no": "Trial number", "recorded": "Recording date",
                 "ivf_batch": "IVF batch", "exclude": "Left out"}


def factor_label(c: str) -> str:
    """A trial-information column in words ('social_group' -> 'Social group')."""
    return FACTOR_LABELS.get(c, str(c).replace("_", " ").capitalize())


class _SameNumber:
    """|Spearman's rho| between columns, each pair over the rows where both have a value (0 for fewer than 8). The
    ranks of a column over the same rows are kept: every measure is compared with every other, 12,000 pairs in
    green/light."""

    def __init__(self):
        self.x, self.ok, self.ranks = {}, {}, {}

    def add(self, name, x: np.ndarray) -> None:
        self.x[name], self.ok[name] = x, np.isfinite(x)

    def _rank(self, name, rows: np.ndarray, key: bytes) -> np.ndarray:
        if (name, key) not in self.ranks:
            from scipy.stats import rankdata

            r = rankdata(self.x[name][rows])
            r = r - r.mean()
            size = math.sqrt(float(r @ r))
            self.ranks[name, key] = r / size if size > 0 else np.zeros(len(r))
        return self.ranks[name, key]

    def rho(self, a, b) -> float:
        rows = self.ok[a] & self.ok[b]
        if rows.sum() < 8:
            return 0.0
        key = rows.tobytes()
        return abs(float(self._rank(a, rows, key) @ self._rank(b, rows, key)))


def pi_links(df: pd.DataFrame, names: list[str], outcome: str = "roi_frac_time"):
    """Every measure and numeric piece of trial information against the PI (Spearman; Benjamini-Hochberg q),
    strongest first, with measures that are the same number under two names shown once ('same as').
    Light/dark: movement measured only in the light, so counts and totals that grow with the PI itself are left
    out (their rates and shares are used). Returns (df with too-short-seen movement blanked, PI, per_seen,
    links table, same_as). Used by the atlas ('what goes with the preference') and the tadpole profiles."""
    from scipy import stats

    from .compare_groups import blank_unreliable
    from .metrics import is_bl_unit

    df = df.copy()
    y = pd.to_numeric(df.get(outcome), errors="coerce")
    # light/dark trials seen for under a minute, and turning bias from few turns (as in compare_groups)
    blank_unreliable(df)
    # light/dark: movement is measured only while the tadpole is seen, i.e. in the light, so counts and totals
    # (number of stalls, distance...) grow with the PI itself; their rates and shares are tested instead
    hidden = df.get("analysis_scope", pd.Series("", index=df.index)).astype(str).str.startswith("visible area only")
    per_seen = bool(hidden.mean() > 0.5)

    # numeric: measures + numeric factors
    num_rows = []
    fac_set = set(names)
    for c in df.columns:
        if c in ("key", "trial", "test", "analysed", "added", "results_folder", "tracking_model", outcome) or \
                c.lower() in HAND or c.lower() in NOT_FACTORS or _SAME_AS_PI.match(c) or _SKIP.match(c) or \
                is_bl_unit(c):  # tadpoles are compared in mm and mm/s (their twins), not body lengths
            continue
        if c in fac_set and c in ("tadpole",):
            continue  # an ID, not an amount
        if per_seen and c not in fac_set and _AMOUNT.match(c) and not _HOW.match(c):
            continue
        x = pd.to_numeric(df[c], errors="coerce")
        if c in fac_set and c == "recorded":
            x = pd.to_datetime(df[c], errors="coerce")
            x = (x - x.min()).dt.days.astype(float)
        if c in fac_set and x.notna().sum() < 0.8 * df[c].replace("", np.nan).notna().sum():
            continue  # a text factor: tested as groups below
        ok = x.notna() & y.notna()
        if ok.sum() < 8 or x[ok].nunique() < 3:
            continue
        rho, p = stats.spearmanr(x[ok], y[ok])
        kind = "trial information" if c in fac_set else "how the preference shows" if _HOW.match(c) else "behavior"
        num_rows.append({"what": _plain(c) if c not in fac_set else factor_label(c), "column": c, "kind": kind,
                         "n": int(ok.sum()), "rho": float(rho), "p": float(p)})
    num = pd.DataFrame(num_rows)
    same_as = {}
    if len(num):
        num["q"] = _bh(num["p"].tolist())
        from .compare_groups import MEASURES as _M

        lab = {m[0] for m in _M}
        num = num.assign(_lab=~num["column"].isin(lab)).sort_values(["p", "_lab"]).drop(columns="_lab")
        # the same measure under two names (e.g. light/dark: the mean bout duration and the mean visit to the
        # light are one number): keep the first, name the other in the table
        kept = []
        same = _SameNumber()
        for i, r in num.iterrows():
            same.add(i, pd.to_numeric(df[r["column"]], errors="coerce").to_numpy(float))
            twin = next((j for j in kept if same.rho(i, j) > 0.995), None)
            if twin is None:
                kept.append(i)
            else:
                same_as[num.at[twin, "column"]] = same_as.get(num.at[twin, "column"], []) + [r["what"]]
        num = num.loc[kept].reset_index(drop=True)
        num["same as"] = [", ".join(same_as.get(c, [])) for c in num["column"]]

    return df, y, per_seen, num, same_as


def factors_report(test: str, db_dir: str | Path | None = None, keys: list[str] | None = None,
                   outcome: str = "roi_frac_time") -> Path:
    """'What goes with the preference' for one test: every measure and factor against the time in
    the ROI (Spearman; groups: Mann-Whitney / Kruskal-Wallis), false-discovery-rate corrected.
    Each tadpole counts once: untreated tadpoles, their first test (as the standing comparisons); with keys (your
    selection), the first test of each selected tadpole, treated trials kept. Returns the web page."""
    import base64

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    from .compare_groups import CHANCE, _html_table, _sig4, _tidy_sheet, fmt_p
    from .labstats import mean_sem

    df, names = _ok_rows(db_dir, test)
    if keys:
        df = df[df["key"].isin(keys)]
        df, picked = first_tests(df)
        picked.insert(0, f"Your selection: {len(df)} {test} tadpole{'s' if len(df) != 1 else ''}, one test per tadpole (its first); trials "
                         "after a drug are kept.")
    else:
        df, picked = control_first_tests(df)
        picked.insert(0, f"Control tadpoles: untreated and naturally mated, one test per tadpole (its first): "
                         f"{len(df)} {test} tadpole{'s' if len(df) != 1 else ''}. Treated and IVF tadpoles are compared in their own reports. "
                         "Select trials to choose others.")
    df = df.copy()
    y = pd.to_numeric(df.get(outcome), errors="coerce")
    if y.notna().sum() < 5:
        raise ValueError(f"Too few {test} trials with a preference index ({int(y.notna().sum())}; 5 needed).")
    df, y, per_seen, num, same_as = pi_links(df, names, outcome)
    chance = CHANCE

    # groups: text factors with 2-12 levels, at least 2 levels with >= 3 trials
    grp_rows, grp_levels = [], []
    for c in names:
        if c in ("tadpole", "recorded"):
            continue
        g = df[c].fillna("").astype(str).str.strip()
        if pd.to_numeric(g.replace("", np.nan), errors="coerce").notna().sum() >= 0.8 * (g != "").sum() and \
                g.replace("", np.nan).nunique() > 12:
            continue
        levels = [lv for lv, n in g[(g != "") & y.notna()].value_counts().items() if n >= 3]
        if not 2 <= len(levels) <= 12:
            continue
        vals = {lv: y[(g == lv) & y.notna()].to_numpy(float) for lv in sorted(levels)}
        if len(levels) == 2:
            a, b = vals.values()
            p = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
            testn = "Mann-Whitney U"
        else:
            p = float(stats.kruskal(*vals.values()).pvalue)
            testn = "Kruskal-Wallis"
        grp_rows.append({"factor": c, "groups": len(levels), "test": testn, "p": p,
                         "n": int(sum(len(v) for v in vals.values()))})
        for lv, v in vals.items():
            m, se, n = mean_sem(v)
            grp_levels.append({"factor": c, "group": lv, "n": n, "mean": m, "sem": se})
    grp = pd.DataFrame(grp_rows)
    if len(grp):
        grp["q"] = _bh(grp["p"].tolist())
        grp = grp.sort_values("p").reset_index(drop=True)
    lev = pd.DataFrame(grp_levels)

    out = _report_dir(db_dir, f"{test} what goes with the preference", keys)
    # figures
    figs = []
    if len(num):
        top = num.head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(top) + 1.4))
        col = ["#C0504D" if q < 0.05 else "#9BBBD9" for q in top["q"]]
        ax.barh(range(len(top)), top["rho"], color=col)
        ax.set_yticks(range(len(top)), [w[:58] for w in top["what"]], fontsize=8)
        ax.axvline(0, color="#555", lw=0.8)
        ax.set_xlabel(f"Spearman rho with the preference index (PI) ({test})")
        ax.set_title(f"The {len(top)} strongest links (red = still clear after the correction for testing many, q < 0.05)",
                     fontsize=9)
        fig.tight_layout()
        figs.append(out / "links.png")
        fig.savefig(figs[-1], dpi=130)
        plt.close(fig)
        best = num[num["kind"] != "trial information"].head(6)
        if len(best):
            fig, axs = plt.subplots(2, 3, figsize=(11, 6.6))
            for ax, (_, r) in zip(axs.ravel(), best.iterrows()):
                x = pd.to_numeric(df[r["column"]], errors="coerce")
                ok = x.notna() & y.notna()
                ax.scatter(x[ok], y[ok], s=16, color="#4F81BD", alpha=0.8)
                ax.axhline(chance, color="#999", lw=0.8, ls="--")
                ax.set_xlabel(r["what"][:50], fontsize=8)
                ax.set_ylabel("Preference index (PI)", fontsize=8)
                ax.set_title(f"rho {r['rho']:+.2f}, {fmt_p(r['q'], 'q')}, n {r['n']}", fontsize=8)
            for ax in axs.ravel()[len(best):]:
                ax.axis("off")
            fig.tight_layout()
            figs.append(out / "scatter.png")
            fig.savefig(figs[-1], dpi=110)
            plt.close(fig)
    if len(grp):
        k = min(len(grp), 6)
        fig, axs = plt.subplots(1, k, figsize=(3.2 * k, 3.6), squeeze=False)
        for ax, (_, r) in zip(axs[0], grp.head(k).iterrows()):
            lv = lev[lev["factor"] == r["factor"]]
            g = df[r["factor"]].fillna("").astype(str).str.strip()
            for i, row in enumerate(lv.itertuples()):
                v = y[(g == row.group) & y.notna()]
                ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v, s=12,
                           color="#4F81BD", alpha=0.7)
                ax.errorbar(i, row.mean, yerr=row.sem if np.isfinite(row.sem) else 0, color="k", capsize=4,
                            marker="_", ms=16)
            ax.axhline(chance, color="#999", lw=0.8, ls="--")
            ax.set_xticks(range(len(lv)), [str(s)[:12] for s in lv["group"]], fontsize=8, rotation=20)
            ax.set_title(f"{factor_label(r['factor'])}: {fmt_p(r['p'])}", fontsize=9)
            ax.set_ylabel("Preference index (PI)", fontsize=8)
        fig.tight_layout()
        figs.append(out / "groups.png")
        fig.savefig(figs[-1], dpi=110)
        plt.close(fig)

    # tables + text
    e = html.escape
    m, se, n = mean_sem(y)
    p_ch = float(stats.wilcoxon(y.dropna() - chance).pvalue) if n >= 5 and (y.dropna() != chance).any() else np.nan
    roi = {"LvD": "the light quarter", "GvL": "the green quarter"}.get(test, "the ROI")
    where = ("" if not np.isfinite(p_ch) else f": they prefer {roi} (more than chance, {fmt_p(p_ch)})"
             if p_ch < 0.05 and m > chance else f": they avoid {roi} (less than chance, {fmt_p(p_ch)})"
             if p_ch < 0.05 else f": not different from chance ({fmt_p(p_ch)})")
    short = [f"{n} tadpoles, PI {m:.2f} ± {se:.2f} (mean ± SEM; 0.25 = no preference){where}."]
    if len(num):
        strong = num[num["q"] < 0.05]
        short.append(f"{len(strong)} of the {len(num)} behaviors and trial details tested go clearly with the PI "
                     "(q below 0.05, allowing for testing so many). A link is not a cause.")
        up = [f"{r['what']} (rho {r['rho']:+.2f})" for _, r in strong[strong["rho"] > 0].head(8).iterrows()]
        down = [f"{r['what']} (rho {r['rho']:+.2f})" for _, r in strong[strong["rho"] < 0].head(8).iterrows()]
        if up:
            short.append("Tadpoles with a higher PI have more / higher: " + "; ".join(up) + ".")
        if down:
            short.append("Tadpoles with a higher PI have less / lower: " + "; ".join(down) + ".")
    for _, r in grp.iterrows():
        lv = lev[lev["factor"] == r["factor"]]
        parts = ", ".join(f"{g} {mm:.2f} ± {s_:.2f} (n {nn})" for g, mm, s_, nn in
                          zip(lv["group"], lv["mean"], lv["sem"], lv["n"]))
        said = ("differs clearly" if r["q"] < 0.05 else "may differ (only before allowing for testing many)"
                if r["p"] < 0.05 else "no clear difference")
        short.append(f"PI by {factor_label(r['factor']).lower()}: {said} ({r['test']}, {fmt_p(r['p'])}); mean ± SEM: {parts}.")
    who = list(picked)
    if per_seen:
        who.append("Light vs dark: the tadpole can only be followed in the light, so counts and totals (number of "
                   "stalls, distance, U-turns...) grow with the PI by themselves; they are left out here, and their "
                   "per-minute rates and shares are used instead. Swimming bouts are kept: they are part of how the "
                   "PI is made (Hunt et al. 2020).")
    if same_as:
        who.append("Measures that are the same number under two names are shown once (the other name is in the "
                   "table's 'Same as' column).")
    readme = [("WHAT GOES WITH THE PREFERENCE", ""), ("Test", test), ("Made", f"{datetime.now():%b} {datetime.now().day}, {datetime.now():%Y %H:%M}"),
              ("Tadpoles", str(n))] + [("Who is included" if i == 0 else "", w) for i, w in enumerate(who)] + [
              ("", ""), ("IN SHORT", "")] + [("", x) for x in short] + [
              ("", ""), ("THE SHEETS IN THIS FILE", ""),
              ("Links", "Every behavior and trial detail set against the PI, strongest first: rho, p, q."),
              ("PI by group", "For trial information in groups (e.g. social group): whether the PI differs."),
              ("PI per group", "The mean ± SEM PI of each of those groups."),
              ("Tadpoles", "Every tadpole used, with all its numbers (the column names are explained in the Help "
                           "tab)."), ("", ""), ("HOW TO READ IT", ""),
              ("rho", "Spearman rank correlation with the PI: +1 = always higher together, -1 = always opposite, "
                      "0 = no link."),
              ("p, q", "q is p corrected for testing many at once (Benjamini-Hochberg false discovery rate): trust a "
                       "link most when q is below 0.05. A link is not a cause."),
              ("Groups", "Mann-Whitney U (2 groups) or Kruskal-Wallis (3 or more), as in the papers on this assay; "
                         "mean ± SEM."),
              ("Kind", "'how the preference shows' = swimming bouts, bout duration and latency to the first entry "
                       "(bouts x mean bout duration = the time in the ROI); 'behavior' = everything else measured; 'trial "
                       "information' = from the names, the scoring workbook or typed in.")]
    links = (num.assign(higher=["more / higher" if v > 0 else "less / lower" for v in num["rho"]])[
        ["what", "kind", "higher", "rho", "n", "p", "q", "same as", "column"]].rename(columns={
            "what": "Behavior or trial detail", "kind": "Kind", "higher": "A higher PI goes with", "rho": "rho",
            "n": "Tadpoles", "q": "q (corrected)", "same as": "Same as", "column": "Measure code"})
             if len(num) else pd.DataFrame())
    grp_x = (grp.assign(factor=[factor_label(f) for f in grp["factor"]]).rename(columns={
        "factor": "Trial information", "groups": "Groups", "test": "Test", "n": "Tadpoles", "q": "q (corrected)"})
             if len(grp) else pd.DataFrame())
    lev_x = (lev.assign(factor=[factor_label(f) for f in lev["factor"]]).rename(columns={
        "factor": "Trial information", "group": "Group", "n": "Tadpoles", "mean": "Mean PI", "sem": "SEM"})
             if len(lev) else pd.DataFrame())
    try:
        with pd.ExcelWriter(out / "what_goes_with_the_preference.xlsx", engine="openpyxl") as xw:
            pd.DataFrame(readme, columns=["", " "]).to_excel(xw, sheet_name="Read me", index=False, header=False)
            for name, t, fr in (("Links", links, "B2"), ("PI by group", grp_x, "B2"), ("PI per group", lev_x, "C2"),
                                ("Tadpoles", df.dropna(axis=1, how="all"), "C2")):
                if len(t):
                    _sig4(t).to_excel(xw, sheet_name=name, index=False)
                    _tidy_sheet(xw.book[name], fr, widest=60)
            from openpyxl.styles import Alignment, Font

            ws = xw.book["Read me"]
            ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 22, 110
            for row in ws.iter_rows():
                row[0].font = Font(bold=True)
                for c in row:
                    c.alignment = Alignment(wrap_text=True, vertical="top")
            xlsx_style.tidy_book(xw.book)  # filters, frozen headings, number formats, meanings
    except PermissionError:
        who.append("what_goes_with_the_preference.xlsx is open in Excel and was not updated: close it and make the "
                   "report again.")

    def img(p):
        return f"<img src='data:image/png;base64,{base64.b64encode(Path(p).read_bytes()).decode()}' style='max-width:100%'>"

    tab = (links.drop(columns=["Measure code"]).assign(
        rho=[f"{v:+.2f}" for v in links["rho"]], p=[fmt_p(v).replace("p ", "").replace("= ", "") for v in links["p"]],
        **{"q (corrected)": [fmt_p(v, "q").replace("q ", "").replace("= ", "") for v in links["q (corrected)"]]})
           .head(80) if len(links) else pd.DataFrame())
    titles = {"links.png": ("The strongest links", "Each bar: how strongly a behavior goes with the PI (Spearman "
                                                   "rho). Red = still clear after allowing for testing many (q < 0.05)."),
              "scatter.png": ("The six strongest behaviors", "Each dot is one tadpole; dashed line = chance (0.25)."),
              "groups.png": ("PI by group", "Each dot is one tadpole; bar = mean ± SEM; dashed line = chance.")}
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>{e(test)}: what goes with the preference</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:24px auto;color:#222;max-width:1250px;padding:0 16px;
line-height:1.45}}h1{{margin-bottom:4px}}h2{{margin-top:32px;border-bottom:1px solid #ddd;padding-bottom:4px}}
li{{margin:5px 0}}.sub{{color:#555;margin-top:0}}.short{{background:#F3F7FB;border:1px solid #C9D8EA;border-radius:8px;
padding:6px 22px 8px}}.short h2{{border:0;margin-top:10px}}.lead{{color:#444;max-width:950px}}
table.t{{border-collapse:collapse;font-size:13.5px}}table.t td:nth-child(n+4){{white-space:nowrap}}table.t td,table.t th{{padding:5px 10px;border-bottom:1px solid
#e6e6e6;text-align:left;vertical-align:top}}table.t tr:first-child th{{background:#F2F2F2;border-bottom:2px solid #ccc}}
details{{margin:14px 0}}summary{{cursor:pointer;font-weight:600;color:#1F4E79}}</style></head><body>
<h1>{e(test)}: what goes with the preference</h1>
<p class='sub'>Every behavior and trial detail set against the preference index (PI). Made {datetime.now():%b} {datetime.now().day}, {datetime.now():%Y %H:%M}
from the results database. Numbers: what_goes_with_the_preference.xlsx.</p>
<div class='short'><h2>In short</h2><ul>{''.join(f'<li>{e(x)}</li>' for x in short)}</ul></div>
<h2>Who is included</h2><ul>{''.join(f'<li>{e(x)}</li>' for x in who)}</ul>
{''.join(f"<h2>{titles[Path(f).name][0]}</h2><p class='lead'>{e(titles[Path(f).name][1])}</p>{img(f)}" for f in figs)}
<h2>Everything tested (strongest first)</h2>
<p class='lead'>rho: +1 = always higher together, -1 = always opposite, 0 = no link. q is p corrected for testing many
at once: trust a link most when q is below 0.05.</p>{_html_table(tab) if len(tab) else '<p>None.</p>'}
<details><summary>How it was done</summary><p class='lead'>Numbers: Spearman rank correlation with the PI. Groups:
Mann-Whitney U (2 groups) or Kruskal-Wallis (3 or more), as in the papers on this assay. q: Benjamini-Hochberg false discovery
rate over everything tested. Each tadpole counts once (its first test).</p></details>
</body></html>"""
    p = out / "what_goes_with_the_preference.html"
    p.write_text(tablekit.add(page), encoding="utf-8")
    return p
