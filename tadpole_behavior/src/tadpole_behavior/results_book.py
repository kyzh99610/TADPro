"""Results for people, not programs: an Excel workbook and an overview web page.

Every batch analysis writes, next to summary.csv:
  results.xlsx   - "Read me" (what everything means), "Key results" (one row per trial with
                   the main numbers under plain-English headings, and a "Check?" column),
                   "All measures" (every number), "Per minute" (time course).
  overview.html  - the same key table in the browser, problems highlighted, each trial name
                   linking to its full report.
summary.csv stays exactly as before (for R, Prism, scripts).
"""

from __future__ import annotations

import html
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from . import tablekit
from . import xlsx_style
from .video_health import COLOR_CHANGE, LIGHT_CHANGE, SHIFT_MM

# (column in summary.csv, heading, what it means). "{roi}" = the ROI's colour (light / green).
KEY = [
    ("roi_zone", "ROI color", "The stimulus quarter of the dish: light (light vs dark test) or green "
     "(green vs light test)."),
    ("time_s_{roi}", "Time in ROI (s)", "Total time spent in the ROI: the sum of all bout durations (Hunt et al. "
     "2020), with the tadpole's head (between the eyes) as the position. With the lab protocol the trial is 900 s "
     "(video time 1:00 to 16:00)."),
    ("roi_frac_time", "Preference index (PI)", "Total time spent in the ROI / total trial time (Udoh et al. 2023; "
     "Barrus et al. 2026); here the trial time is the time with a known position (frames where tracking was lost "
     "are left out): the light preference index in the light/dark test, the green preference index in the "
     "green/light test. Chance = 0.25 (the ROI is one quadrant, 25% of the test dish); above = preference, below = "
     "avoidance."),
    ("roi_n_visits", "Swimming bouts", "Number of swimming bouts in the ROI. One swimming bout = from the moment the "
     "tadpole enters the ROI to the moment it exits (Hunt et al. 2020; Udoh et al. 2023), as in hand scoring."),
    ("roi_mean_visit_s", "Mean bout duration (s)", "Mean duration of the swimming bouts (exit time - entry time; "
     "Hunt et al. 2020): time in the ROI divided by the number of swimming bouts."),
    ("latency_s_{roi}", "Latency to first entry (s)", "Seconds from the start of the trial to the first entry into "
     "the ROI (0 = it was already in the ROI)."),
    ("roi_frac_visits_turned_back", "Visits that turned around", "Share of visits that left by the same edge they "
     "came in by (the tadpole turned around inside), instead of swimming straight through."),
    ("roi_border_uturns", "U-turns at the ROI border", "Times the tadpole swam up to the ROI border from inside and "
     "turned around (90 degrees or more) without leaving: the U-turns at the border between the light and dark "
     "regions that make swimming bouts in the light longer (Bruno et al. 2022)."),
    ("roi_head_dips", "Head dips", "Times only the head went over the ROI edge and came back within 1 s."),
    ("roi_quick_excursions", "Quick trips out", "Times the tadpole left the ROI and came back 1 to 5 s later."),
    ("roi_peeks", "Peeks", "Visits of 2 s or less that left by the edge they came in by: a look in, then out."),
    ("roi_stall_s", "Time still in ROI (s)", "Seconds the tadpole stayed still (for at least 1 s at a time) inside "
     "the ROI."),
    ("how_roi_pct_of_moving_time", "ROI share of its moving time (%)", "Of the time the tadpole was moving, the share "
     "spent in the ROI quarter (25% = chance). Shows a preference while swimming."),
    ("how_roi_pct_of_resting_time", "ROI share of resting time (%)", "Of the time it sat still, the share spent in "
     "the ROI quarter (25% = chance). Shows where it chose to rest."),
    ("how_roi_swim_speed_mm_s", "Swimming speed in ROI (mm/s)", "Swimming speed (distance / time) while swimming inside "
     "the ROI quadrant. Slower than in the other quadrants = it slows down in the ROI, as in the green "
     "preference (Hunt et al. 2020)."),
    ("how_ctrl_swim_speed_mm_s", "Swimming speed elsewhere (mm/s)", "Swimming speed in the other three quadrants "
     "(same size and shape as the ROI quadrant). In the green/light test these are the light quadrants."),
    ("how_ctrl_minus_roi_swim_speed_mm_s", "Speed elsewhere minus in ROI (mm/s)", "Swimming speed in the other three "
     "quadrants minus in the ROI quadrant, in the same test: + = faster outside the ROI."),
    ("how_exit_swim_speed_after_mm_s", "Swimming speed after leaving ROI (mm/s)", "Swimming speed in the first 10 s "
     "back outside after each time it left the ROI (swimming only)."),
    ("how_roi_pass_through_s", "Time to swim through ROI (s)", "Median time to swim through the ROI quadrant (in by "
     "one border, out by the other)."),
    ("how_ctrl_pass_through_s", "Time to swim through others (s)", "The same for the other three quadrants."),
    ("total_distance_mm", "Distance swum (mm)", "Total path length. Light vs dark: only where the tadpole can be "
     "seen (in the light, unless the video shows it in the dark too)."),
    ("mean_speed_mm_s", "Average speed (mm/s)", "Average over all the time the tadpole was seen, sitting still "
     "included. Light vs dark: in the light only, unless the video shows it in the dark too."),
    ("frac_time_edge", "Time near the wall (share)", "Share of the time it was seen that it spent in the outer ring of the dish (the ring and the "
     "middle have equal areas, so 0.5 = no preference). High = wall-hugging (thigmotaxis)."),
    ("seconds_to_check", "Unsure (s)", "Seconds where the computer had to guess (tadpole lost, lying across the ROI "
     "edge, ...). Each stretch is listed with its video time in times_to_check.xlsx, where you can correct it."),
    ("n_decisions_applied", "Decided by you", "How many stretches were decided by a person in times_to_check.xlsx "
     "and used instead of the computer's result (0 = none)."),
]

CHECK_HEADING = "Check?"
CHECK_HELP = ("Empty or 'OK' = nothing unusual. Otherwise: what to look at. Open the trial's report (overview page, "
              "trial name) to see the pictures.")


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def trial_checks(row: pd.Series, max_unassigned: float = 0.1) -> str:
    """Plain-language list of things to check for one trial ('' = nothing)."""
    out = []
    status = str(row.get("status", "ok"))
    # the run was stopped before this trial (pipeline.analyze_batch); runs in earlier versions spelled it "analysed"
    if status.startswith(("not analyzed", "not analysed")):
        return ("Not analyzed: the run was stopped before this trial." if "stopped" in status else
                "Not analyzed: it was not among the trials chosen.") + " Analyze the folder again to include it."
    if status != "ok":
        return "Analysis FAILED: " + status.replace("error: ", "") + f" (the details are in {row.get('trial')}.error.txt in the results folder)"
    if not isinstance(row.get("roi_zone"), str) or not row.get("roi_zone"):
        out.append("No stimulus zone found - check the dish picture in the report")
    if isinstance(row.get("qc_layout_problem"), str) and row.get("qc_layout_problem"):
        out.append(f"CHECK THE DISH OUTLINE: {row['qc_layout_problem']} - look at the dish picture in the report")
    un = _num(row.get("qc_frac_time_unassigned"))
    if un > max_unassigned:
        lo, hi = _num(row.get("roi_frac_time_min")), _num(row.get("roi_frac_time_max"))
        out.append(f"ROI time uncertain: tadpole lost for {un:.0%} of the trial (true share between {lo:.2f} "
                   f"and {hi:.2f})")
    short = _num(row.get("qc_window_short_s"))
    froze = _num(row.get("qc_picture_froze_s"))
    if froze >= 0:
        out.append(f"THE CAMERA'S PICTURE FROZE at {int(froze // 60)}:{int(froze % 60):02d}: {short:.0f} s of the trial "
                   "were not filmed. Left out of group comparisons")
    elif short > 0:
        out.append(f"Video ends early: {short:.0f} s of the trial missing")
    vis = _num(row.get("visible_time_s"))
    if np.isfinite(vis) and vis < 60:
        out.append(("Never seen in the light" if vis < 1 else f"Seen for only {vis:.0f} s")
                   + ": the rest counts as time in the dark, where it cannot be seen. Look at the light quarter in the "
                     "video, in case the tadpole was missed there. Movement numbers are unreliable")
    fl = _num(row.get("qc_flicker_spot_frac"))
    if fl > 0 and str(row.get("qc_flicker_spot_dropped", "")).lower() != "true":
        out.append(f"Possible look-alike: {fl:.0%} of detections flicker at one fixed spot (a mark on the dish?) "
                   "- check the report's path picture")
    drop = _num(row.get("qc_frac_detections_dropped_low_confidence"))
    if drop > 0.05:
        out.append(f"{drop:.0%} of detections removed as look-alikes (marks on the dish?)")
    fail = _num(row.get("qc_tracking_failure_s"))
    if fail > 30:
        out.append(f"Tadpole lost in the visible area for {fail:.0f} s")
    if str(row.get("qc_long_immobility", "")).lower() == "true":
        out.append("Did not move for 10 min or more")
    # video_health.py: the recording and the track against one picture per second of the video
    hung = _num(row.get("qc_not_filmed_s"))
    if hung > 0:
        from .frozen import MAX_LOST_S

        out.append(f"The camera hung for {hung:.0f} s in all: not filmed, counted in no zone"
                   + (". Left out of group comparisons" if hung > MAX_LOST_S else ""))
    moved = _num(row.get("qc_dish_moved_mm"))
    if moved > SHIFT_MM and str(row.get("qc_camera_followed", "")).lower() != "true":
        out.append(f"THE DISH OR THE CAMERA MOVED by {moved:.1f} mm during the trial: the ROI border fits only a part of it")
    if _num(row.get("qc_light_changed")) > LIGHT_CHANGE or _num(row.get("qc_color_changed")) > COLOR_CHANGE:
        out.append("THE LIGHT OR THE COLOR UNDER THE DISH CHANGED during the trial - look at the video")
    wrong = _num(row.get("qc_not_on_tadpole_s"))
    if wrong >= 5:
        out.append(f"For {wrong:.0f} s the track lies where the video shows no tadpole-like shape")
    two = _num(row.get("qc_two_shapes_s"))
    if two >= 10:
        out.append(f"For {two:.0f} s a second tadpole-like shape was in the dish (a bubble?) - check which one was tracked")
    missed = _num(row.get("qc_seen_elsewhere_s"))
    if missed >= 10:
        out.append(f"For {missed:.0f} s the video shows a tadpole-like shape in a different zone than the one counted")
    # scene_check.py: nothing is corrected for these, so a person has to look
    if _num(row.get("qc_scene_changes")) > 0:
        out.append(f"A large part of the picture changed for {_num(row.get('qc_scene_changed_s')):.0f} s (hands, the "
                   "dish moved, the lights?) - look at the video at the times listed in times_to_check.xlsx")
    return "; ".join(out)


def key_table(summary: pd.DataFrame, info_cols: list[str] | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    """One row per trial: trial info, the key numbers under plain headings, and 'Check?'.
    Returns the table and {heading: explanation}."""
    info_cols = [c for c in (info_cols or []) if c in summary.columns and c not in ("trial", "status")]
    out = pd.DataFrame({"Trial": summary["trial"].astype(str)})
    for c in info_cols:
        out[c] = summary[c]
    helptext = {"Trial": "Video name (GoPro recordings in parts are joined, e.g. GH2105)."}
    for c in info_cols:
        helptext[c] = "From your trial sheet."
    roi = summary.get("roi_zone", pd.Series([""] * len(summary))).fillna("").astype(str)
    for col, head, expl in KEY:
        if "{roi}" in col:
            vals = [summary.at[i, col.format(roi=r)] if r and col.format(roi=r) in summary.columns else np.nan
                    for i, r in zip(summary.index, roi)]
            out[head] = pd.to_numeric(pd.Series(vals, index=summary.index), errors="coerce").to_numpy()
        elif col in summary.columns:
            out[head] = summary[col].to_numpy()
        else:
            continue
        helptext[head] = expl
    out[CHECK_HEADING] = [trial_checks(r) for _, r in summary.iterrows()]
    helptext[CHECK_HEADING] = CHECK_HELP
    return out, helptext


def _window_text(summary: pd.DataFrame) -> str:
    if "window_start_s" not in summary or "duration_s" not in summary or not len(summary):
        return ""
    s, d = pd.to_numeric(summary["window_start_s"], errors="coerce"), pd.to_numeric(summary["duration_s"],
                                                                                     errors="coerce")
    if s.notna().any() and d.notna().any():
        a, b = round(float(s.median())), round(float((s + d).median()))
        return f"Video time {a // 60}:{a % 60:02d} to {b // 60}:{b % 60:02d} ({d.median():.0f} s)"
    return ""


def plain_headers(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """The table with plain column names (the Key results heading, else glossary.plain_name), each name used once;
    and the (plain name, code) pairs for a 'Column codes' sheet."""
    from .glossary import plain_name

    heads = {c: h for c, h, _ in KEY}
    used, pairs, names = set(), [], []
    for c in df.columns:
        n = heads.get(c) or plain_name(str(c))
        if n in used:
            n = f"{n} [{c}]"
        used.add(n)
        names.append(n)
        pairs.append((n, str(c)))
    return df.set_axis(names, axis=1), pairs


def write_workbook(summary: pd.DataFrame, path: str | Path, bins: pd.DataFrame | None = None,
                   info_cols: list[str] | None = None) -> Path:
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    path = Path(path)
    key, helptext = key_table(summary, info_cols)
    readme = [
        ("RESULTS OF THE TADPOLE ANALYSIS", ""),
        ("Made", f"{datetime.now():%b} {datetime.now().day}, {datetime.now():%Y %H:%M}"),
        ("Trials", f"{len(summary)} ({int((summary.get('status', pd.Series(dtype=str)) == 'ok').sum())} analyzed)"),
        ("Part of each video analyzed", _window_text(summary)),
        ("", ""),
        ("SHEETS", ""),
        ("Key results", "One row per trial with the main numbers. Rest the mouse on a column heading to see what "
                        "it means (also listed below)."),
        ("All measures", "Every number the analysis computes (as summary.csv, with plain column names). Explained "
                         "in the app's Help tab, 'What the main measures mean'."),
        ("Column codes", "The short code of each column (as in summary.csv and the Help tab), next to its plain "
                         "name."),
        ("Key to abbreviations", "What the short forms (ROI, PI, BL, BL/s, ...) and the parts of the technical "
                                 "column names (roi_, how_, qc_, _s, _mm_s, ...) mean."),
        ("Per minute", "Each trial minute by minute (time course): share of time in each zone, swimming, "
                       "stalling, and per minute the ROI entries, head dips, quick trips out, U-turns at the ROI border "
                       "and seconds still in the ROI. 'Minute starts at' is counted from the start of the "
                       "analyzed part (0 = video time 1:00 with the lab protocol)."),
        ("", ""),
        ("GOOD TO KNOW", ""),
        ("Light vs dark", "The tadpole cannot be seen over the dark part. Time in the dark is still counted "
                          "correctly (it went in and came out at the ROI edge), but speed, distance and stalling "
                          "are measured only in the light."),
        ("In the ROI", "The tadpole is 'in' when its head (the point between the eyes) is in the ROI. This matches the "
                       "lab's hand-scoring rule (at least one eye and most of the head in the ROI; Barrus et al. 2026)."),
        ("Check?", CHECK_HELP),
        ("", ""),
        ("KEY RESULTS COLUMNS", ""),
    ] + [(h, t) for h, t in helptext.items()]
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(readme, columns=["", " "]).to_excel(xw, sheet_name="Read me", index=False, header=False)
        key.to_excel(xw, sheet_name="Key results", index=False)
        plain, codes = plain_headers(summary)
        plain.to_excel(xw, sheet_name="All measures", index=False)
        if bins is not None and len(bins):
            pb, more = plain_headers(bins)
            pb.to_excel(xw, sheet_name="Per minute", index=False)
            codes += [c for c in more if c not in codes]
        pd.DataFrame(codes, columns=["Plain name", "Column code"]).to_excel(xw, sheet_name="Column codes",
                                                                            index=False)
        from .glossary import TITLE, key_rows

        pd.DataFrame([(TITLE.upper(), "")] + key_rows(), columns=["", " "]).to_excel(
            xw, sheet_name="Key to abbreviations", index=False, header=False)
        wb = xw.book
        ws = wb["Key to abbreviations"]
        ws.column_dimensions["A"].width = 26
        ws.column_dimensions["B"].width = 110
        for r in ws.iter_rows():
            r[1].alignment = Alignment(wrap_text=True, vertical="top")
            r[0].alignment = Alignment(vertical="top")
            if r[0].value:
                r[0].font = Font(bold=True, size=12 if r[0].row == 1 else 11,
                                 color="1F4E79" if r[1].value in (None, "") else None)
        ws = wb["Read me"]
        ws.column_dimensions["A"].width = 30
        ws.column_dimensions["B"].width = 110
        for r in ws.iter_rows():
            a, b = r[0], r[1]
            b.alignment = Alignment(wrap_text=True, vertical="top")
            a.alignment = Alignment(vertical="top")
            if a.value and (b.value in (None, "") or a.row == 1):
                a.font = Font(bold=True, size=12 if a.row == 1 else 11, color="1F4E79")
            elif a.value:
                a.font = Font(bold=True)
        ws = wb["Key results"]
        ws.freeze_panes = "B2"
        head_fill = PatternFill("solid", fgColor="DDEBF7")
        warn_fill = PatternFill("solid", fgColor="FFF2CC")
        check_col = None
        for j, cell in enumerate(ws[1], 1):
            cell.font = Font(bold=True)
            cell.fill = head_fill
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if cell.value in helptext:
                cell.comment = Comment(helptext[cell.value], "TADPro", width=320, height=120)
            width = 46 if cell.value == CHECK_HEADING else max(11, min(22, len(str(cell.value)) + 2))
            ws.column_dimensions[get_column_letter(j)].width = width
            if cell.value == CHECK_HEADING:
                check_col = j
        ws.row_dimensions[1].height = 45
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, float) and cell.value != int(cell.value):
                    cell.number_format = "0.000" if abs(cell.value) < 1 else "0.0"
            if check_col and row[check_col - 1].value:
                for cell in row:
                    cell.fill = warn_fill
                row[check_col - 1].alignment = Alignment(wrap_text=True, vertical="top")
        for name in ("All measures", "Per minute", "Column codes"):
            if name in wb.sheetnames:
                ws = wb[name]
                ws.freeze_panes = "B2"
                for j, cell in enumerate(ws[1], 1):
                    cell.font = Font(bold=True)
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
                    w = 50 if name == "Column codes" else max(11, min(24, len(str(cell.value)) + 2))
                    ws.column_dimensions[get_column_letter(j)].width = w
                if name != "Column codes":
                    ws.row_dimensions[1].height = 45
        xlsx_style.tidy_book(xw.book)  # filters, frozen headings, number formats, meanings
    return path


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if isinstance(v, (float, np.floating)):
        if v == int(v) and abs(v) < 1e6:
            return str(int(v))
        return f"{v:.3f}" if abs(v) < 1 else f"{v:.1f}"
    return html.escape(str(v))


def write_overview(summary: pd.DataFrame, out_dir: str | Path, info_cols: list[str] | None = None) -> Path:
    """overview.html: the key table, trials to check highlighted, names linking to the reports."""
    out_dir = Path(out_dir)
    key, helptext = key_table(summary, info_cols)
    n_ok = int((summary.get("status", pd.Series(dtype=str)) == "ok").sum()) if len(summary) else 0
    n_check = int((key[CHECK_HEADING] != "").sum()) if len(key) else 0
    from .runs import read_run_info, trial_dir, trial_link

    rows = []
    for _, r in key.iterrows():
        name = r["Trial"]
        rep = trial_dir(out_dir, name) / f"{name}.report.html"
        link = f"<a href='{html.escape(trial_link(out_dir, name))}'>{html.escape(name)}</a>" \
            if rep.exists() else html.escape(name)
        cells = [f"<td class='t'>{link}</td>"] + [f"<td>{_fmt(r[c])}</td>" for c in key.columns[1:-1]]
        chk = r[CHECK_HEADING]
        cells.append(f"<td class='chk'>{html.escape(chk) if chk else 'OK'}</td>")
        rows.append(f"<tr class='{'warn' if chk else ''}'>" + "".join(cells) + "</tr>")
    heads = "".join(f"<th title='{html.escape(helptext.get(c, ''))}'>{html.escape(c)}</th>" for c in key.columns)
    legend = "".join(f"<dt>{html.escape(h)}</dt><dd>{html.escape(t)}</dd>" for h, t in helptext.items())
    from .assays import find
    from .glossary import key_html

    from .trial_notes import snippet

    notes_snippet = snippet(out_dir / "overview.html")  # your notes, read from notes.js when the page opens
    tests = [t for t in summary.get("detected_test", pd.Series(dtype=str)).dropna().astype(str).unique() if t]
    names = [find(t).name if find(t) else t for t in tests]
    title = (" and ".join(names) + " results") if names else "Tadpole results overview"
    run = read_run_info(out_dir)
    sub = f"{html.escape(out_dir.name)}" + (f" · videos from {html.escape(str(run['source']))}" if run.get("source") else "")
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:24px;color:#222}}h1{{font-size:22px}}
table{{border-collapse:collapse;font-size:13px}}th{{background:#DDEBF7;padding:6px 8px;text-align:left;
vertical-align:bottom;cursor:help;border-bottom:2px solid #9BC2E6}}td{{padding:4px 8px;border-bottom:1px solid #eee;
white-space:nowrap}}tr.warn td{{background:#FFF2CC}}td.chk{{white-space:normal;min-width:260px}}td.t{{font-weight:600}}
.note{{background:#F3F6FA;padding:10px 14px;border-left:4px solid #5B9BD5;margin:12px 0;max-width:1000px}}
dt{{font-weight:600;margin-top:8px}}dd{{margin-left:16px;max-width:900px}}</style></head><body>
<h1>{html.escape(title)}</h1><p style='color:#555'>{sub}</p>
<p>{len(summary)} trial{"s" if len(summary) != 1 else ""}, {n_ok} analyzed{f", <b>{n_check} to check</b> (yellow)" if n_check else ""}.
{html.escape(_window_text(summary))}. Made {datetime.now():%b} {datetime.now().day}, {datetime.now():%Y %H:%M}.</p>
<div class='note'>Click a trial name to open its full report (pictures of the path, the timeline and every
measure). Rest the mouse on a column heading to see what it means; the meanings are also listed below
the table. The same table is in <b>results.xlsx</b> (sheet "Key results"), for Excel.</div>
<table><tr>{heads}</tr>{''.join(rows)}</table>
<h2>What the columns mean</h2><dl>{legend}</dl>{key_html()}{notes_snippet}</body></html>"""
    p = out_dir / "overview.html"
    p.write_text(tablekit.add(page), encoding="utf-8")
    return p
