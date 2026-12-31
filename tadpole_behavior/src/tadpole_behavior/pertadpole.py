"""One row per tadpole, every measure in its own column: Excel tables of the control tadpoles, of the IVF
tadpoles (each test, LvD and GvL, on pages of its own) and of the social groups (LvD, a page per group).

    uv run --project tadpole_behavior python -m tadpole_behavior.pertadpole            (every workbook below)
    uv run --project tadpole_behavior python -m tadpole_behavior.pertadpole --group ivf --tests LvD GvL -o out.xlsx
TADPro remakes the standing workbooks with every other report (refresh.remake_all; Results database > Reports >
"Remake all reports").

One row per tadpole, every measure in its own column.

Which tadpoles:
- control (database.control_first_tests): naturally mated (IVF tadpoles left out);
- ivf: the IVF tadpoles (mating = IVF), the same rule otherwise (database.untreated_first_tests);
- social: the tadpoles with a social group (individual = single, sparse, dense; LvD only), as the lab's Social
  groups report picks them (build_social);
and in all:
- untreated: tests after pCPA or FLX are left out. A test made before the drug was given is untreated and is kept;
  the column "Drug given after this test" names the drug for those tadpoles, so they can be filtered out;
- one test per tadpole, its first (a test labeled Trial 2 or later is a repeat test);
- trials marked exclude = yes are left out.
The later (repeat) tests of the same tadpoles are on the test's page "<test> repeat tests", with the same columns.

Writes, in <database>\\reports (lab data, not kept in git):
- LvD - light vs dark\\All data per tadpole\\LvD control tadpoles - all data per tadpole.xlsx: LvD and GvL pages;
- LvD - light vs dark\\All data per tadpole\\IVF tadpoles - all data per tadpole.xlsx: LvD and GvL pages;
- GvL - green vs light\\All data per tadpole\\GvL control tadpoles - all data per tadpole.xlsx: GvL pages only;
- LvD - light vs dark\\All data per tadpole\\LvD social groups (individual, sparse, dense) - all data per
  tadpole.xlsx: a table and a repeat-test page per social group, mean ± SEM by group, columns, Read me.
Pages per test: the table, repeat tests, mean ± SEM, columns (what each column is); then one Read me.
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from tadpole_behavior import database as D
from tadpole_behavior.compare_groups import MEASURES, blank_unreliable
from tadpole_behavior.results_book import KEY

TEST_WORDS = {"LvD": ("light vs dark", "light"), "GvL": ("green vs light", "green")}

# trial information first (internal name, heading)
INFO = [
    ("tadpole", "Tadpole #"),
    ("trial", "Trial (video name)"),
    ("recorded", "Recording date"),
    ("age_at_test", "Age (dpf)"),  # the database factor 'dpf', else the trial sheet's age_dpf (as database.age_report)
    ("social_group", "Social group"),
    ("mating", "Mating"),
    ("ivf_batch", "IVF batch"),  # blank for naturally mated tadpoles, so not a column of the control tables
    ("trial_no", "Trial number"),
    ("drug", "Drug given after this test (this test was before it)"),
    ("sheet", "Sheet of the scoring workbook"),
    ("preference", "Preference class"),
    ("extreme", "Extreme PI (Barrus et al. 2026 limits)"),
    ("eye_check", "Checked by eye (note)"),
]
# the lab's own measures next, with the hand scores beside them ({roi} = light or green)
LAB = [
    ("roi_frac_time", "Preference index (PI)"),
    ("pi_manual", "Hand-scored PI"),
    ("time_s_{roi}", "Time in ROI (s)"),
    ("total_roi_s", "Hand-scored time in ROI (s)"),
    ("roi_n_visits", "Swimming bouts"),
    ("n_visits", "Hand-scored swimming bouts"),
    ("roi_mean_visit_s", "Mean bout duration (s)"),
    ("roi_median_visit_s", "Median bout duration (s)"),
    ("latency_s_{roi}", "Latency to first entry (s)"),
    ("roi_frac_time_part1", "PI, first 5 min"),
    ("roi_frac_time_part2", "PI, middle 5 min"),
    ("roi_frac_time_part3", "PI, last 5 min"),
    ("roi_frac_change_last_vs_first", "Change in PI, last vs first 5 min"),
    ("roi_frac_slope_per_min", "Trend of the PI over the trial (per minute)"),
    ("roi_sampled_frac", "PI sampled once a minute"),
    ("preference_index", "Area-corrected preference index (-1 to +1, 0 = chance)"),
]
# clearer headings where the automatic ones read badly
HEADINGS = {
    "time_s_dark": "Time in the dark (s)", "time_s_light": "Time in the light (s)", "time_s_green": "Time in the green (s)",
    "area_frac_light": "Light area, share of the dish", "area_frac_dark": "Dark area, share of the dish",
    "area_frac_green": "Green area, share of the dish",
    "pref_ratio_light": "Time share / area share, light (1 = chance)",
    "pref_ratio_dark": "Time share / area share, dark (1 = chance)",
    "pref_ratio_green": "Time share / area share, green (1 = chance)",
    "preference_index_raw": "Raw preference index ((ROI - rest) / total, no area correction)",
    "preference_index_raw_chance": "Raw preference index expected by chance",
    "roi_area_frac": "ROI area, share of the dish",
    "roi_frac_time_min": "PI if all unassigned time were outside the ROI",
    "roi_frac_time_max": "PI if all unassigned time were inside the ROI",
    "roi_n_samples": "Number of once-a-minute samples",
    "roi_frac_time_swimming": "Share of ROI time swimming",
    "initial_zone": "Zone at the start of the analyzed part",
    "n_post_entry_roi": "ROI entries used for the speed after entry",
    "total_distance_bl": "Distance swum (body lengths)",
    "qc_flicker_spot_frac": "Check: share of detections at a flickering spot",
    "qc_flicker_spot_frac_dropped": "Check: share of detections dropped at a flickering spot",
    "qc_max_instances_in_frame": "Check: most detections in one frame",
    "seconds_decided_by_person": "Seconds decided by eye",
    "seconds_to_check": "Unsure time listed to check (s)",
    "n_decisions_applied": "Stretches decided by eye",
    "analysis_scope": "What was measured where",
    "visible_time_s": "Time the tadpole could be seen (s)",
    "tracking_model": "Tracking model",
    "video": "Video file",
    "results_folder": "Results folder",
    "analysed": "Analyzed on",
}
# left out: bookkeeping or the same information as another column
DROP = {"key", "test", "status", "assay", "added", "label", "video_tag", "preference_pair", "detected_test", "age_dpf",
        "dpf", "date", "roi", "origin", "exclude", "drug_phase", "has_enter_exit", "window_start_frame"}
# at the end: how well the trial could be measured, and where its files are
LAST = ["n_times_to_check", "seconds_to_check", "n_decisions_applied", "seconds_decided_by_person", "window_start_s",
        "scene_start_s", "analysis_scope", "visible_time_s", "edge_band_bl", "nyquist_hz"]
TAIL = ["tracking_model", "video", "results_folder", "analysed"]


INFO_HELP = {
    "tadpole": "The tadpole's number (from the trial name or the trial sheet).",
    "trial": "The video's name: one video per tadpole and test.",
    "recorded": "The day the video was filmed.",
    "age_at_test": "Days post fertilization when tested (all tadpoles were tested at stage 48). From the database "
                   "(dpf), else the trial sheet; blank = not recorded.",
    "social_group": "How the tadpole was raised: single, sparse or dense (a social-group study); blank = "
                    "not part of it.",
    "mating": "Naturally mated or IVF (the same for every tadpole of a table).",
    "ivf_batch": "The IVF batch as written in the database (where the eggs came from and when they were "
                 "fertilized); blank = not recorded.",
    "trial_no": "The test number written in the trial name (Trial 1, 2); blank = not written.",
    "drug": "pCPA or FLX = the tadpole was given that drug after this test (this test itself was untreated); "
            "blank = never given a drug.",
    "sheet": "The sheet of the lab's scoring workbook that has this trial's hand score.",
    "preference": "Fixed classes from the PI: extreme avoider / avoider (below 0.20) / indifferent (0.20-0.30, "
                  "chance plus measurement error) / preferrer (above 0.30) / extreme preferrer; the extremes are "
                  "outside the central 95% of untreated single tadpoles in Barrus et al. 2026 (light/dark 0.07 or "
                  "less, 0.78 or more; green/light 0.06 / 0.61).",
    "extreme": "'extreme avoider' / 'extreme preferrer' by the Barrus et al. 2026 limits, else 'no'.",
    "eye_check": "A note from checking this trial on the video by eye; blank = no note.",
    "pi_manual": "The lab's hand-scored PI of the same video (scoring workbook); blank = not hand-scored.",
    "total_roi_s": "The lab's hand-scored time in the ROI (s).",
    "n_visits": "The lab's hand-scored number of swimming bouts.",
    "roi_frac_time_part1": "PI in the first third of the analyzed part (video time 1:00-6:00).",
    "roi_frac_time_part2": "PI in the middle third (6:00-11:00).",
    "roi_frac_time_part3": "PI in the last third (11:00-16:00).",
    "roi_frac_slope_per_min": "Slope of the minute-by-minute PI over the trial (share per minute); negative = the "
                              "preference fades.",
    "roi_sampled_frac": "PI from one look per minute, as in per-minute hand scoring.",
    "preference_index": "Area-corrected preference index: -1 = never in the ROI, 0 = chance, +1 = always in it.",
    "roi_median_visit_s": "The middle swimming bout's duration (s).",
}


# (Read me of both workbooks)
BLANKS = ["Blank cells: the measure could not be taken. In light/dark also the speeds, rates and shares of the seen time",
          "of a tadpole seen for less than a minute (3 swim starts in 4 s would read as 45 per minute), and the turning",
          "bias of one with fewer than 10 turns: the same tadpoles are left out of the means in the reports.", ""]


KEPT_BY = "TADPro keeps this file up to date by itself (Results database, Reports, All data per tadpole)."


def explanations() -> dict[str, str]:
    out = dict(INFO_HELP)
    for col, _head, expl in KEY:
        out[col] = expl
    for col, name, unit, more, *_ in MEASURES:
        out.setdefault(col, f"{name}{f' ({unit})' if unit else ''}; a higher value means {more}.")
    return out


def columns(df: pd.DataFrame, names: list[str], roi: str) -> list[tuple[str, str]]:
    """(internal name, heading) in the order of the sheet; only columns with a value for some tadpole."""
    from .metrics import is_bl_unit

    filled = {c for c in df.columns if df[c].notna().any() and not (df[c].astype(str).str.strip() == "").all()}
    used: set[str] = set()
    out: list[tuple[str, str]] = []

    def add(col: str, head: str) -> None:
        col = col.format(roi=roi)
        if col in filled and col not in used and col not in DROP and not is_bl_unit(col):  # compared in mm, mm/s
            used.add(col)
            out.append((col, head))

    late = [c for c in df.columns if c.startswith("qc_")] + LAST + TAIL
    for col, head in INFO + LAB:
        add(col, head)
    for col, head, _ in KEY:
        if col not in late:
            add(col, HEADINGS.get(col, head))
    for col in df.columns:
        if col in late:
            continue
        add(col, HEADINGS.get(col) or (D.factor_label(col) if col in names else D._plain(col)))
    for col in late:
        add(col, HEADINGS.get(col) or D._plain(col))
    # headings must be unique for Excel's filter and for graphing programs
    seen: dict[str, int] = {}
    uniq = []
    for col, head in out:
        if head in seen:
            head = f"{head} [{col}]"
        seen[head] = 1
        uniq.append((col, head))
    return uniq


def sheet_table(df: pd.DataFrame, cols: list[tuple[str, str]]) -> pd.DataFrame:
    t = pd.DataFrame({head: df[col].to_numpy() for col, head in cols})
    if "Drug given after this test (this test was before it)" in t:
        drug_col = "Drug given after this test (this test was before it)"
        phase = df["drug_phase"].fillna("").astype(str).str.lower().to_numpy() if "drug_phase" in df else ""
        t[drug_col] = np.where(phase == "before", t[drug_col].fillna(""), "")
    for head in t.columns:
        if head in ("Recording date",):
            t[head] = pd.to_datetime(t[head], errors="coerce").dt.date
        elif t[head].dtype == object:
            num = pd.to_numeric(t[head], errors="coerce")
            if num.notna().sum() == t[head].notna().sum() and t[head].notna().any():
                t[head] = num
    if "Tadpole #" in t:
        t["Tadpole #"] = pd.to_numeric(t["Tadpole #"], errors="coerce").astype("Int64")
    return t


def sort_rows(df: pd.DataFrame) -> pd.DataFrame:
    order = df.assign(_n=pd.to_numeric(df["tadpole"], errors="coerce"),
                      _d=pd.to_datetime(df.get("recorded"), errors="coerce"))
    return order.sort_values(["_n", "_d", "trial"]).drop(columns=["_n", "_d"])


def mean_sem(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for head in t.columns:
        if head in ("Tadpole #", "Trial number") or not pd.api.types.is_numeric_dtype(t[head]) \
                or pd.api.types.is_bool_dtype(t[head]):
            continue
        v = pd.to_numeric(t[head], errors="coerce").dropna()
        if len(v) == 0:
            continue
        rows.append({"Measure": head, "n": len(v), "Mean": v.mean(),
                     "SEM": v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan,
                     "Median": v.median(), "Min": v.min(), "Max": v.max()})
    return pd.DataFrame(rows, columns=["Measure", "n", "Mean", "SEM", "Median", "Min", "Max"])


def style(ws, t: pd.DataFrame, freeze: str = "C2", wide: dict[str, int] | None = None) -> None:
    head_fill = PatternFill("solid", fgColor="DDE6F0")
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = head_fill
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[1].height = 75
    ws.freeze_panes = freeze
    if len(t):
        ws.auto_filter.ref = f"A1:{get_column_letter(t.shape[1])}{len(t) + 1}"
    wide = wide or {}
    for j, head in enumerate(t.columns, start=1):
        letter = get_column_letter(j)
        ws.column_dimensions[letter].width = wide.get(head, 13)
        s = t[head]
        if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            if head == "Recording date":
                for r in range(2, len(t) + 2):
                    ws.cell(r, j).number_format = "yyyy-mm-dd"
            continue
        v = pd.to_numeric(s, errors="coerce").dropna()
        if len(v) and (v == v.round()).all():
            fmt = "0"
        elif len(v) and v.abs().max() <= 1.5:
            fmt = "0.000"
        else:
            fmt = "0.00"
        for r in range(2, len(t) + 2):
            ws.cell(r, j).number_format = fmt


GROUP_WORDS = {"control": "control", "ivf": "IVF", "social": "social groups"}
OTHER_BOOK = {"control": "IVF tadpoles - all data per tadpole.xlsx",
              "ivf": "LvD control tadpoles - all data per tadpole.xlsx"}
# the standing workbooks (group, tests): the first test's folder holds the file (default_path)
STANDARD_BOOKS = [("control", ("LvD", "GvL")), ("ivf", ("LvD", "GvL")), ("control", ("GvL",)), ("social", ("LvD",))]
# the social-group study's groups (database.SOCIAL), as the pages name them; "single" = raised alone
SOCIAL_WORDS = {"single": "individual", "sparse": "sparse", "dense": "dense"}
DRUG_HEAD = "Drug given after this test (this test was before it)"


def _trials(test: str, db_dir=None) -> tuple[pd.DataFrame, list[str]]:
    """The trials of one test as the comparison pages use them, each with its age at the test."""
    df, names = D.table(db_dir, test=test)
    if not len(df):
        raise D.NoData(f"There is no {test} trial in the results database.")
    df = blank_unreliable(df)  # as the comparison pages: the same means here and there
    blank = pd.Series(np.nan, index=df.index)
    df["age_at_test"] = pd.to_numeric(df.get("dpf", blank), errors="coerce").fillna(
        pd.to_numeric(df.get("age_dpf", blank), errors="coerce"))
    if "tadpole" not in df:  # no trial's name holds a tadpole number
        df["tadpole"] = blank
    return df, names


def build(test: str, group: str, db_dir=None) -> dict:
    """The pages of one test for one group: 'control' (naturally mated, database.control_first_tests) or 'ivf'
    (mating = IVF, database.untreated_first_tests). Untreated, first test per tadpole, exclude = yes left out; the
    later untreated tests of the same tadpoles are the repeat tests."""
    words, roi = TEST_WORDS[test]
    df, names = _trials(test, db_dir)
    ivf = D._is_ivf(df)
    if group == "control":
        first, notes = D.control_first_tests(df)
        pool = df[~ivf]
    else:
        pool = df[ivf]
        first, notes = D.untreated_first_tests(pool)
    first = sort_rows(first[~D._excluded(first)])
    if not len(first):
        raise D.NoData(f"There is no {test} trial of the {GROUP_WORDS[group]} tadpoles in the results database.")
    # the repeat tests of the same tadpoles: untreated, same group, not their first test
    phase = pool.get("drug_phase", pd.Series("", index=pool.index)).fillna("").astype(str).str.lower()
    rest = pool[(phase != "after") & ~pool["key"].isin(first["key"]) & ~D._excluded(pool)]
    repeats = sort_rows(rest[D.animal_of(rest).isin(set(D.animal_of(first)))])

    cols = columns(pd.concat([first, repeats]), names, roi)
    table = sheet_table(first, cols)
    rep = sheet_table(repeats, cols) if len(repeats) else pd.DataFrame(columns=table.columns)
    expl = explanations()
    col_rows = pd.DataFrame([{"Column": head, "Internal name": col.format(roi=roi),
                              "What it is": expl.get(col) or expl.get(col.replace(roi, "{roi}")) or ""}
                             for col, head in cols])
    drugged = int((table[DRUG_HEAD].astype(str).str.strip() != "").sum()) if DRUG_HEAD in table else 0
    label = GROUP_WORDS[group]
    return {"test": test, "words": words, "table": table, "rep": rep, "summary": mean_sem(table),
            "col_rows": col_rows, "notes": notes, "drugged": drugged, "n_cols": len(cols),
            "sheets": (f"{test} {label} tadpoles"[:31], f"{test} repeat tests", f"{test} mean ± SEM",
                       f"{test} columns")}


def build_social(test: str = "LvD", db_dir=None) -> dict:
    """The social-group study, one page per social group (individual = single, sparse, dense), chosen as the
    lab's Social groups report chooses them (database.standard_report): untreated, one test per tadpole (its first;
    Trial 2 or later is a repeat test), exclude = yes left out, then the tadpoles with a social group. Every group's
    page has the same columns. The later untreated tests of the same tadpoles are the repeat tests."""
    words, roi = TEST_WORDS[test]
    df, names = _trials(test, db_dir)
    first, notes = D.untreated_first_tests(df)
    soc = first.get("social_group", pd.Series("", index=first.index)).fillna("").astype(str).str.strip().str.lower()
    inside = soc.isin(D.SOCIAL)
    if not inside.any():
        raise D.NoData(f"No {test} trial in the results database has a social group.")
    if (~inside).any():
        notes.append(f"{int((~inside).sum())} {test} tadpole{'s' if (~inside).sum() != 1 else ''} without a social group left out (not in the "
                     "social-group study, e.g. the IVF tadpoles and the 'Same Batch'); they are in the control "
                     "and IVF workbooks.")
    first = first[inside].assign(social_group=soc[inside])
    # trials whose video name says another group than the lab's workbook (the database uses the workbook's)
    with D.connect(db_dir) as con:
        src: dict[str, dict[str, str]] = {}
        for tr, v, s in con.execute("SELECT t.trial, f.value, f.source FROM factors f JOIN trials t ON t.key = f.key "
                                    "WHERE f.name = 'social_group' AND t.test = ?", (test,)):
            src.setdefault(tr, {})[s] = str(v).strip().lower()
    for tr, d in sorted(src.items()):
        if "name" in d and "lab" in d and d["name"] != d["lab"]:
            notes.append(f"{tr}: the video's name says {SOCIAL_WORDS.get(d['name'], d['name'])}, the scoring "
                         f"workbook says {SOCIAL_WORDS.get(d['lab'], d['lab'])}; it is on the "
                         f"{SOCIAL_WORDS.get(d['lab'], d['lab'])} pages, as in the database and the Social groups report.")
    if D._is_ivf(first).any():  # the lab's workbook gives social groups to its own tadpoles only
        raise ValueError(f"IVF tadpoles with a social group: {', '.join(first.loc[D._is_ivf(first), 'trial'])}")
    phase = df.get("drug_phase", pd.Series("", index=df.index)).fillna("").astype(str).str.lower()
    rest = df[(phase != "after") & ~df["key"].isin(first["key"]) & ~D._excluded(df)]
    rest = rest[D.animal_of(rest).isin(set(D.animal_of(first)))]
    cols = columns(pd.concat([first, rest]), names, roi)
    expl = explanations()
    col_rows = pd.DataFrame([{"Column": head, "Internal name": col.format(roi=roi),
                              "What it is": expl.get(col) or expl.get(col.replace(roi, "{roi}")) or ""}
                             for col, head in cols])
    groups = []
    for lv in D.SOCIAL:
        f = sort_rows(first[first["social_group"] == lv])
        r = sort_rows(rest[D.animal_of(rest).isin(set(D.animal_of(f)))])
        table = sheet_table(f, cols)
        rep = sheet_table(r, cols) if len(r) else pd.DataFrame(columns=table.columns)
        drugged = int((table[DRUG_HEAD].astype(str).str.strip() != "").sum()) if DRUG_HEAD in table else 0
        name = SOCIAL_WORDS[lv]
        groups.append({"level": lv, "name": name, "table": table, "rep": rep, "drugged": drugged,
                       "sheets": (f"{test} {name}", f"{test} {name} repeat tests")})
    # mean ± SEM of every numeric column, the groups side by side
    stats = {g["name"]: mean_sem(g["table"]).set_index("Measure") for g in groups}
    order = [m for g in groups for m in stats[g["name"]].index]
    summary = pd.DataFrame({"Measure": list(dict.fromkeys(order))})
    for g in groups:
        s = stats[g["name"]]
        for k in ("n", "Mean", "SEM"):
            summary[f"{g['name'].capitalize()} {k}"] = summary["Measure"].map(s[k])
    return {"test": test, "words": words, "groups": groups, "summary": summary, "col_rows": col_rows,
            "notes": notes, "n_cols": len(cols)}


def readme_social(p: dict) -> list[str]:
    lines = [f"{p['test']} ({p['words']}), the social-group study: one row per tadpole, every measure in its own "
             "column; each social group on pages of its own.",
             f"Made {date.today():%b} {date.today().day}, {date.today().year} from the results database (TADPro).", "",
             "Social groups (how the tadpoles were raised, from the scoring workbook):",
             "- individual = raised alone ('single' in the database and in the 'Social group' column);",
             "- sparse and dense = raised in a group at low or high density.",
             "",
             "Which tadpoles (as in the lab's 'Social groups' report):",
             "- untreated: tests after pCPA or FLX are left out. A test made before the drug was given is untreated and is",
             "  kept; its drug is named in 'Drug given after this test'. To keep only tadpoles never given a drug, filter",
             "  that column to (Blanks);",
             "- one test per tadpole, its first (a test labeled Trial 2 or later is a repeat test);",
             "- trials marked exclude = yes are left out;",
             "- naturally mated, the lab's own tadpoles (IVF tadpoles have no social group).", ""]
    for g in p["groups"]:
        t = g["table"]
        lines.append(f"{g['name'].capitalize()}: {len(t)} tadpoles"
                     + (f" ({g['drugged']} given a drug after this test)" if g["drugged"] else "")
                     + f", {len(g['rep'])} repeat tests. Pages: '{g['sheets'][0]}', '{g['sheets'][1]}'.")
    models = sorted({m for g in p["groups"] if "Tracking model" in g["table"]
                     for m in g["table"]["Tracking model"].dropna().astype(str)})
    lines += [f"Every group's page has the same {p['n_cols']} columns. Tracking model: {', '.join(models) or '-'}.",
              "Left out when the database picked the tadpoles:", *([f"- {n}" for n in p["notes"]] or ["- none"]), "",
              "Other pages:",
              f"- '{p['test']} mean ± SEM by group': each numeric column, the three groups side by side (n, mean, SEM, as "
              "in the papers on this assay);",
              f"- '{p['test']} columns': what each column is, and its name in TADPro's own tables.",
              "The statistics (Kruskal-Wallis, pairwise Mann-Whitney, each group against chance) are in the report",
              f"'{p['test']} - light vs dark\\Social groups'." if p["test"] == "LvD" else "", "",
              "PI = preference index = time in the ROI / time with a known position (25% = chance); swimming bout = one",
              "ROI visit, entry to exit; mean bout duration = time in the ROI / swimming bouts (Hunt et al. 2020; Udoh et al.",
              "2023; Barrus et al. 2026). Analyzed part: video time 1:00-16:00 (900 s), unless a trial has its own window.",
              "", *BLANKS,
              KEPT_BY]
    return lines


def write_social_book(out: Path, p: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    wide = {"Trial (video name)": 32, "Checked by eye (note)": 40, "Sheet of the scoring workbook": 20,
            "Video file": 60, "Results folder": 60, "What was measured where": 40}
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        for k in (0, 1):  # the three tables first, then the three repeat-test pages
            for g in p["groups"]:
                t = g["table"] if k == 0 else g["rep"]
                t.to_excel(xw, sheet_name=g["sheets"][k], index=False)
                style(xw.sheets[g["sheets"][k]], t, wide=wide)
        name = f"{p['test']} mean ± SEM by group"
        p["summary"].to_excel(xw, sheet_name=name, index=False)
        style(xw.sheets[name], p["summary"], freeze="B2", wide={"Measure": 45})
        name = f"{p['test']} columns"
        p["col_rows"].to_excel(xw, sheet_name=name, index=False)
        style(xw.sheets[name], p["col_rows"], freeze="A2", wide={"Column": 45, "Internal name": 34, "What it is": 110})
        pd.DataFrame({"Read me": readme_social(p)}).to_excel(xw, sheet_name="Read me", index=False)
        ws = xw.sheets["Read me"]
        ws.column_dimensions["A"].width = 120
        ws["A1"].font = Font(bold=True)


def readme(group: str, parts: list[dict]) -> list[str]:
    tests = " and ".join(f"{p['test']} ({p['words']})" for p in parts)
    who = {"control": "the control tadpoles", "ivf": "the IVF tadpoles"}[group]
    lines = [f"{tests}: {who}, one row per tadpole, every measure in its own column"
             + ("; each test on pages of its own." if len(parts) > 1 else "."),
             f"Made {date.today():%b} {date.today().day}, {date.today().year} from the results database (TADPro).", "",
             "Which tadpoles:"]
    if group == "control":
        lines.append("- naturally mated (IVF tadpoles left out: they are in '" + OTHER_BOOK["control"]
                     + "'), the lab's control rule;")
    else:
        lines.append("- IVF tadpoles (mating = IVF in the database); the naturally mated controls are in '"
                     + OTHER_BOOK["ivf"] + "';")
    lines += [
        "- untreated: tests after pCPA or FLX are left out. A test made before the drug was given is untreated and is",
        "  kept; its drug is named in 'Drug given after this test'. To keep only tadpoles never given a drug, filter",
        "  that column to (Blanks);",
        "- one test per tadpole, its first (a test labeled Trial 2 or later is a repeat test);",
        "- trials marked exclude = yes are left out.",
    ]
    for p in parts:
        t = p["table"]
        models = ", ".join(sorted(t["Tracking model"].dropna().astype(str).unique())) if "Tracking model" in t else ""
        lines += ["", f"{p['test']} ({p['words']}): {len(t)} tadpoles, {p['n_cols']} columns"
                  + (f"; {p['drugged']} of the tadpoles were given a drug after this test" if p["drugged"] else "")
                  + f"; {len(p['rep'])} repeat tests. Tracking model: {models or '-'}.",
                  "  Pages: " + ", ".join(f"'{s}'" for s in p["sheets"]) + ".",
                  "  Left out when the database picked the tadpoles:",
                  *([f"  - {n}" for n in p["notes"]] or ["  - none"])]
    lines += [
        "",
        "Pages of each test:",
        "- '<test> ... tadpoles': the table, one row per tadpole;",
        "- '<test> repeat tests': the later tests of these same tadpoles (untreated), same columns;",
        "- '<test> mean ± SEM': each numeric column over the tadpoles of the table (mean ± SEM, as in the papers on this assay);",
        "- '<test> columns': what each column is, and its name in TADPro's own tables.",
        "",
        "PI = preference index = time in the ROI / time with a known position (25% = chance); swimming bout = one",
        "ROI visit, entry to exit; mean bout duration = time in the ROI / swimming bouts (Hunt et al. 2020; Udoh et al.",
        "2023; Barrus et al. 2026). Analyzed part: video time 1:00-16:00 (900 s), unless a trial has its own window.",
        "", *BLANKS,
        KEPT_BY,
    ]
    return lines


def write_book(out: Path, group: str, parts: list[dict]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    wide = {"Trial (video name)": 32, "Checked by eye (note)": 40, "Sheet of the scoring workbook": 20,
            "IVF batch": 24, "Video file": 60, "Results folder": 60, "What was measured where": 40}
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        # the tables first (one page per test), then each test's repeat tests, mean ± SEM, columns
        for k in range(4):
            for p in parts:
                name = p["sheets"][k]
                if k == 0:
                    p["table"].to_excel(xw, sheet_name=name, index=False)
                    style(xw.sheets[name], p["table"], wide=wide)
                elif k == 1:
                    p["rep"].to_excel(xw, sheet_name=name, index=False)
                    style(xw.sheets[name], p["rep"], wide=wide)
                elif k == 2:
                    p["summary"].to_excel(xw, sheet_name=name, index=False)
                    style(xw.sheets[name], p["summary"], freeze="B2", wide={"Measure": 45})
                else:
                    p["col_rows"].to_excel(xw, sheet_name=name, index=False)
                    style(xw.sheets[name], p["col_rows"], freeze="A2",
                          wide={"Column": 45, "Internal name": 34, "What it is": 110})
        pd.DataFrame({"Read me": readme(group, parts)}).to_excel(xw, sheet_name="Read me", index=False)
        ws = xw.sheets["Read me"]
        ws.column_dimensions["A"].width = 120
        ws["A1"].font = Font(bold=True)


def default_path(base: Path, group: str, tests: tuple[str, ...]) -> Path:
    name = (f"{tests[0]} control tadpoles" if group == "control"
            else f"{tests[0]} social groups (individual, sparse, dense)" if group == "social"
            else "IVF tadpoles" if len(tests) > 1 else f"{tests[0]} IVF tadpoles")
    return base / D.TEST_FOLDERS[tests[0]] / "All data per tadpole" / f"{name} - all data per tadpole.xlsx"


def write(books, base: Path, output: Path | None = None, db_dir=None, log=print) -> tuple[list[Path], list[Path]]:
    """Write the workbooks (group, tests) into the reports folder base (or one workbook to output). A workbook
    open in Excel can't be written: it is listed in the second list and the others go on. A test without a trial of the
    group has no pages, a workbook without any page is not written; database.NoData when that leaves none at all."""
    built: dict[tuple[str, str], dict | None] = {}
    written, failed, missing = [], [], []
    for group, tests in books:
        if group == "social":  # one test (LvD: the only test with social groups), a page per social group
            out = output if output and len(books) == 1 else default_path(base, group, tests[:1])
            try:
                p = build_social(tests[0], db_dir)
            except D.NoData as e:
                missing.append(str(e))
                continue
            try:
                write_social_book(out, p)
            except PermissionError:
                failed.append(out)
                log(f"NOT WRITTEN (open in Excel? close it and run again): {out}")
                continue
            written.append(out)
            log(str(out))
            for g in p["groups"]:
                log(f"  {g['sheets'][0]}: {len(g['table'])} tadpoles, {len(g['rep'])} repeat tests")
            for n in p["notes"]:
                log(f"   - {n}")
            continue
        for t in tests:
            if (t, group) not in built:
                try:
                    built[(t, group)] = build(t, group, db_dir)
                except D.NoData as e:
                    built[(t, group)] = None
                    missing.append(str(e))
        parts = [built[(t, group)] for t in tests if built[(t, group)] is not None]
        if not parts:
            continue
        out = output if output and len(books) == 1 else default_path(base, group, tests)
        try:
            write_book(out, group, parts)
        except PermissionError:
            failed.append(out)
            log(f"NOT WRITTEN (open in Excel? close it and run again): {out}")
            continue
        written.append(out)
        log(str(out))
        for p in parts:
            log(f"  {p['sheets'][0]}: {len(p['table'])} tadpoles, {len(p['rep'])} repeat tests, {p['n_cols']} columns")
            for n in p["notes"]:
                log(f"   - {n}")
    if missing and not written and not failed:
        raise D.NoData(missing[0])
    from . import refresh  # a standing folder whose workbooks were all written is up to date

    for folder in {Path(f).parent for f in written} - {Path(f).parent for f in failed}:
        refresh.stamp(folder, None, db_dir)
    return written, failed


def make_standard(db_dir=None, log=print) -> tuple[list[Path], list[Path]]:
    """Every standing workbook (STANDARD_BOOKS) in the database's reports folder: (written, open in Excel)."""
    base = (Path(db_dir) if db_dir else D.default_dir()) / D.REPORTS
    return write(STANDARD_BOOKS, base, None, db_dir, log)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--group", choices=sorted(GROUP_WORDS), help="one workbook for this group (default: all the "
                    "standing workbooks)")
    ap.add_argument("--tests", nargs="+", choices=sorted(TEST_WORDS), help="the tests of that workbook "
                    "(default LvD GvL)")
    ap.add_argument("--test", choices=sorted(TEST_WORDS), help="one test only (the same as --tests <test>)")
    ap.add_argument("-o", "--output", help="Excel file of that one workbook (default: in the reports folder)")
    ap.add_argument("--reports", help="reports folder to write into (default: the database's)")
    a = ap.parse_args()
    base = Path(a.reports) if a.reports else D.default_dir() / D.REPORTS
    if a.group or a.tests or a.test or a.output:
        tests = (a.test,) if a.test else tuple(a.tests or ("LvD", "GvL"))
        books = [(a.group or "control", tests)]
    else:
        books = STANDARD_BOOKS
    _, failed = write(books, base, Path(a.output) if a.output else None)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
