"""Self-contained HTML report for one trial."""

from __future__ import annotations

import base64
import html
import math
from pathlib import Path
from . import tablekit

GROUPS = [
    ("Times to check / decided by a person", ("n_times_to_check", "seconds_to_check", "n_decisions_applied",
                                              "seconds_decided_by_person")),
    ("How the preference showed in swimming (ROI quarter vs the 3 control quarters)", ("how_",)),
    ("Preference over time", ("roi_frac_time_part", "roi_frac_change", "roi_frac_slope")),
    ("Circling & exploration", ("wall_laps", "circling_index", "arena_coverage", "spatial_evenness")),
    ("Quality control", ("qc_",)),
    ("ROI (stimulus) behavior", ("roi_", "post_entry", "control_", "n_post_entry")),
    ("Preference", ("preference", "frac_time_light", "frac_time_dark", "frac_time_green", "time_s_",
                    "latency_s_", "n_entries_", "mean_visit_s_", "area_frac_", "pref_ratio_",
                    "initial_zone", "n_zone_transitions", "distance_bl_", "mean_speed_bl_s_", "distance_mm_",
                    "mean_speed_mm_s_",
                    "swim_starts_per_min_")),
    ("Head movements (from the eyes)", ("head_", "eye_sep")),
    ("Thigmotaxis", ("edge", "dist_wall")),
    ("Stalling / hovering", ("stall", "hovering", "quiescent")),
    ("Swim starts & episodes (swimming between stops) & turning", ("swim_starts", "swim_episode", "pause_between",
                                                                     "turn", "ang_vel")),
    ("Locomotion", ("distance", "speed", "swimming")),
    ("Head / tail kinematics", ("bend", "yaw", "nyquist")),
    ("Recording", ("tracked_s", "duration_s", "fps", "body_length", "window_start")),
]


def _fmt(v) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return "–"
        return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"  # never 2.38e+03 for 2377
    return html.escape(str(v))


def _group(metrics: dict) -> list[tuple[str, list[tuple[str, object]]]]:
    used = set()
    out = []
    for title, keys in GROUPS:
        rows = []
        for k, v in metrics.items():
            if k in used:
                continue
            if any(k.startswith(p) or p in k for p in keys):
                rows.append((k, v))
                used.add(k)
        out.append((title, rows))
    rest = [(k, v) for k, v in metrics.items() if k not in used]
    if rest:
        out.append(("Other", rest))
    return out


def _img(path: Path) -> str:
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(Path(path).stem)}">'


def _checks_html(checks, metrics: dict, limit: int = 25) -> list[str]:
    """'Times to check' section: the stretches the automatic scoring was unsure about."""
    n = len(checks) if checks is not None else 0
    dec = int(metrics.get("n_decisions_applied", 0) or 0)
    out = ["<h2>Times to check</h2>"]
    if not n:
        out.append("<p>None: the computer was sure about the whole analyzed part of the video.</p>")
    else:
        tot = float(checks["seconds"].sum())
        out.append(f"<p>{n} stretch{'es' if n != 1 else ''}, {tot:.1f} s in all, where the computer had to guess. Find them in the "
                   "video by their video time. To correct one, type your decision in <b>times_to_check.xlsx</b> "
                   "(in the results folder) and analyze the folder again.</p><table class='main'>"
                   "<tr><td class='k'><b>Video time</b></td><td class='k'><b>Seconds</b></td>"
                   "<td class='k'><b>What happened</b></td><td class='k'><b>Counted as</b></td>"
                   "<td class='k'><b>Details</b></td></tr>")
        top = checks.sort_values("seconds", ascending=False).head(limit).sort_values("video_frame_from")
        for r in top.itertuples():
            out.append(f"<tr><td>{html.escape(r.video_from)} - {html.escape(r.video_to)}</td><td>{r.seconds:.{1 if r.seconds >= 0.95 else 2}f}</td>"
                       f"<td>{html.escape(r.what)}</td><td>{html.escape(str(r.counted_as))}</td>"
                       f"<td class='x'>{html.escape(str(r.details))}</td></tr>")
        out.append("</table>")
        if n > limit:
            out.append(f"<p>(the {limit} longest are shown; all {n} are in this trial's times_to_check.csv)</p>")
    if dec:
        out.append(f"<p><b>{dec} stretch{'es' if dec != 1 else ''} ({float(metrics.get('seconds_decided_by_person', 0)):.1f} s) {'were' if dec != 1 else 'was'} "
                   "decided by a person</b> and used instead of the computer's result.</p>")
    return out


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip())


def write_report(path: Path, title: str, metrics: dict, figures: list[Path], warnings: list[str],
                 meta: dict | None = None, main: list[tuple[str, object, str]] | None = None,
                 checks=None, scope: str = "", extra_html: str = "") -> Path:
    """main: (plain heading, value, explanation) rows shown first as 'Main results'.
    checks: the trial's uncertain times (review.uncertain_times).
    scope: which test this is and what it leaves out (assays.scope_note). Measures without a value
    for this trial are not listed (they are blank in summary.csv)."""
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<title>{html.escape(title)}</title>",
        "<style>body{font-family:Segoe UI,Arial,sans-serif;margin:24px;color:#222;max-width:1400px}"
        "h1{font-size:22px}h2{font-size:16px;margin-top:22px;border-bottom:1px solid #ddd}"
        "table{border-collapse:collapse;font-size:13px}td{padding:2px 10px;border-bottom:1px solid #f0f0f0}"
        "td.k{color:#555}.grid{display:flex;flex-wrap:wrap;gap:18px}.card{flex:1 1 300px}"
        ".warn{background:#fff4e5;border-left:4px solid #f0ad4e;padding:8px 12px;margin:6px 0;font-size:13px}"
        "img{max-width:100%;border:1px solid #eee;margin:8px 0}"
        "table.main td{padding:4px 10px;vertical-align:top}table.main td.x{color:#666;max-width:640px}"
        ".scope{background:#F3F6FA;border-left:4px solid #5B9BD5;padding:8px 12px;font-size:13px;max-width:1000px}"
        ".small{color:#666;font-size:12px}"
        "</style></head><body>",
        f"<h1>{html.escape(title)}</h1>",
    ]
    if meta:
        parts.append("<p>" + " · ".join(f"<b>{html.escape(str(k))}</b>: {html.escape(str(v))}" for k, v in meta.items()
                                       if not _blank(v)) + "</p>")
    if scope:
        parts.append(f"<p class='scope'>{html.escape(scope)}</p>")
    for w in warnings:
        parts.append(f"<div class='warn'>{html.escape(w)}</div>")
    if main:
        parts.append("<h2>Main results</h2><table class='main'>")
        for head, val, expl in main:
            if head == "Check?":
                val = val or "OK - nothing unusual"
            parts.append(f"<tr><td class='k'><b>{html.escape(str(head))}</b></td><td>{_fmt(val)}</td>"
                         f"<td class='x'>{html.escape(str(expl))}</td></tr>")
        parts.append("</table>")
    if extra_html:  # e.g. how this tadpole shows its preference (prefprofile.trial_block)
        parts.append(extra_html)
    if checks is not None:
        parts += _checks_html(checks, metrics)
    if main:  # the figures before the long table of technical names (they stood under it in earlier versions)
        parts.append("<h2>Figures</h2>")
        parts += [_img(f) for f in figures if Path(f).exists()]
        parts.append("<h2>All measures (technical names: the key at the bottom of this page explains their parts; "
                     "each measure is explained in the app's Help)</h2>")
    parts.append("<div class='grid'>")
    n_blank = 0
    for gtitle, rows in _group(metrics):
        shown = [(k, v) for k, v in rows if not _blank(v)]
        n_blank += len(rows) - len(shown)
        if not shown:
            continue
        parts.append(f"<div class='card'><h2>{gtitle}</h2><table>")
        parts += [f"<tr><td class='k'>{html.escape(k)}</td><td>{_fmt(v)}</td></tr>" for k, v in shown]
        parts.append("</table></div>")
    parts.append("</div>")
    if n_blank:
        parts.append(f"<p class='small'>Not listed (blank in summary.csv): {n_blank} measure{'s' if n_blank != 1 else ''} without a value for this "
                     "trial, for example no head scans, or too little time seen.</p>")
    if not main:
        parts.append("<h2>Figures</h2>")
        parts += [_img(f) for f in figures if Path(f).exists()]
    from .glossary import key_html

    parts.append(key_html())
    from .trial_notes import snippet

    parts.append(snippet(Path(path)))  # your note on this trial, read from the run's notes.js when opened
    parts.append("</body></html>")
    Path(path).write_text(tablekit.add("\n".join(parts)), encoding="utf-8")
    return Path(path)
