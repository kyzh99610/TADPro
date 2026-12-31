"""TADPro's window: a web-style page (web/index.html) in a desktop window (pywebview, the Edge
WebView2 engine that comes with Windows 11). Everything stays on this computer: the page is served from the package
folder and talks only to the Api below. The work itself is in app_core.py, database.py and review_book.py, shared
with the classic window (gui.py), which still opens for the expert tools (label, train, track, arena, analyze).

Long work runs as a job in a thread: the page starts it, then asks poll(job) a few times a second for the new log
lines, the status line and the progress, and the result when it is done.
"""

from __future__ import annotations

import base64
import ctypes
import io
import itertools
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

from . import app_core as core
from . import gui_help as H
from . import runs
from . import sleap_ops as ops
from .hidden import NO_WINDOW, hide_consoles
from .review import DECISION_LABELS
from .trial_notes import QUICK as QUICK_NOTES

WEB = Path(__file__).resolve().parent / "web"
VIDEO_FILES = ("Videos (*.mp4;*.avi;*.mov;*.mkv;*.m4v)", "All files (*.*)")


# ============================================================================ plain values for the page
def plain(v):
    """A value the page can read (JSON): numbers that are not finite become None, dates and others text."""
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, (int,)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    try:
        import numpy as np

        if isinstance(v, np.generic):
            return plain(v.item())
    except ImportError:
        pass
    return str(v)


def text_value(v) -> str:
    """A text cell for the page: empty for a missing value (None, NaN: a trial without a note), else the text."""
    if v is None:
        return ""
    try:
        import pandas as pd

        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v)


# the measures shown in the results database's trial panel: (column, label, unit, decimals; None = text)
PANEL_MEASURES = [("roi_frac_time", "PI", "", 3), ("preference", "Preference", "", None),
                  ("roi_n_visits", "Swimming bouts", "", 0), ("roi_mean_visit_s", "Mean bout duration", "s", 1),
                  ("body_length_mm", "Body length", "mm", 2), ("eye_distance_mm", "Eye distance", "mm", 2),
                  ("body_length_video_mm", "Body length to the fin tip", "mm", 2),
                  ("body_length_video_eye_ratio", "Fin-tip length in eye distances", "", 2)]


PANEL_HELP = {"preference": "Preference class from the PI: avoider below 0.20, indifferent 0.20 to 0.30 (chance, 0.25, "
                            "and its measuring error), preferrer above 0.30; the extreme limits differ by test "
                            "(Barrus 2026)"}


def panel_measures(r) -> list[dict]:
    """The trial panel's measures, as text ('' = not measured: left out), each with its meaning for a tooltip."""
    from .glossary import COLUMN_NAMES

    out = []
    for col, label, unit, dec in PANEL_MEASURES:
        v = r.get(col)
        if dec is None:
            txt = text_value(v).strip()
        else:
            try:
                x = float(v)
            except (TypeError, ValueError):
                continue
            txt = f"{x:.{dec}f}" + (f" {unit}" if unit else "") if math.isfinite(x) else ""
        if txt:
            out.append({"label": label, "value": txt, "help": COLUMN_NAMES.get(col) or PANEL_HELP.get(col, "")})
    return out


# the measures the results database's table can show as columns: the report measures (compare_groups.MEASURES)
# first, in four groups, then every other number of the results; short headers for the report measures
TABLE_HEADS = {
    "roi_frac_time": "PI", "roi_n_visits": "Bouts", "roi_mean_visit_s": "Mean bout (s)",
    "latency_roi": "Latency (s)", "roi_frac_change_last_vs_first": "PI change, last vs first 5 min",
    "roi_frac_visits_turned_back": "Visits turned back", "roi_border_uturns": "U-turns at the border",
    "roi_head_dips": "Head dips", "roi_quick_excursions": "Quick trips out", "roi_stall_s": "Still in ROI (s)",
    "how_roi_pct_of_moving_time": "ROI % of moving", "how_roi_pct_of_resting_time": "ROI % of resting",
    "how_roi_swim_speed_mm_s": "Speed in ROI (mm/s)", "how_roi_pass_through_s": "Swim through ROI (s)",
    "how_ctrl_swim_speed_mm_s": "Speed outside ROI (mm/s)", "how_ctrl_minus_roi_swim_speed_mm_s": "Outside minus ROI speed",
    "how_entry_speed_after_mm_s": "Speed after entry (mm/s)", "how_exit_swim_speed_after_mm_s": "Speed after leaving (mm/s)",
    "frac_time_edge": "Near the wall",
    "total_distance_mm": "Distance (mm)", "mean_speed_mm_s": "Speed (mm/s)", "frac_time_stalled": "Still",
    "swim_starts_per_min": "Swim starts / min", "wall_laps": "Wall laps", "circling_index": "Circling",
    "arena_coverage": "Dish visited", "turn_laterality_index": "Turning bias", "body_length_mm": "Body (mm)",
    "eye_distance_mm": "Eyes (mm)", "body_length_eye_ratio": "Body / eyes", "body_length_video_mm": "Body to fin tip (mm)",
    "body_length_video_eye_ratio": "Fin-tip body / eyes"}


def table_name(col: str) -> str:
    """glossary.plain_name for the table's column chooser, read more easily: a unit before the zone is found too
    ('time_s_green' -> 'Time in the green (s)'), and 'share of' / 'number of' at the end lose their 'of'."""
    from .glossary import COLUMN_NAMES, plain_name

    if col in COLUMN_NAMES:
        return COLUMN_NAMES[col]
    for z in ("light", "dark", "green", "roi", "control"):
        if col.endswith("_" + z) and len(col) > len(z) + 1:
            base = plain_name(col[: -len(z) - 1])
            unit = ""
            m = re.match(r"(.*) \(([^()]*)\)$", base)
            if m:
                base, unit = m.group(1), m.group(2)
            base = re.sub(r" (share|number) of$", r" \1", base)
            name = f"{base} in the {'ROI' if z == 'roi' else z}"
            return f"{name} ({unit})" if unit else name
    return re.sub(r" (share|number) of( \(|$)", r" \1\2", plain_name(col))


def table_measures(df, names) -> list[dict]:
    """The number columns of the database table the page can show: id 'm:<column>', short header, full label, group,
    meaning (for the tooltip) and decimals. Trial-information columns (names) are offered apart."""
    import numpy as np
    import pandas as pd

    from .compare_groups import LIGHT_ONLY, LIGHT_ONLY_LABEL, MEASURES, SIZE_MEASURES
    from .glossary import COLUMN_NAMES

    def group(c: str, main: bool) -> str:
        if main:
            return ("Body size" if c in SIZE_MEASURES else "How the preference showed" if c.startswith("how_")
                    else "PI and swimming bouts" if c.startswith(("roi_", "latency")) else "Swimming")
        return ("More: ROI and bouts" if c.startswith(("roi_", "latency")) else "More: how the preference showed"
                if c.startswith("how_") else "More: checks" if c.startswith("qc_") else "More: other numbers")

    labels = {m[0]: (m[1], m[2]) for m in MEASURES}
    skip = set(names) | {"key"}
    main = [c for c in labels if c in df.columns]
    rest = sorted(c for c in df.columns if c not in skip and c not in labels and pd.api.types.is_numeric_dtype(df[c])
                  and df[c].notna().any())
    out = []
    for c in main + rest:
        x = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if not len(x) and c not in labels:
            continue
        med = float(np.median(np.abs(x))) if len(x) else 0.0
        dec = 0 if len(x) and np.all(np.equal(np.mod(x, 1), 0)) else 0 if med >= 100 else 1 if med >= 10 else \
            2 if med >= 1 else 3
        label, unit = labels.get(c, (table_name(c), ""))
        meaning = [label + (f" ({unit})" if unit and f"({unit})" not in label else "")]
        if COLUMN_NAMES.get(c) and COLUMN_NAMES[c].split(" (")[0].lower() not in label.lower():
            meaning.append(COLUMN_NAMES[c])
        if c in LIGHT_ONLY:
            meaning.append("Light/dark: " + LIGHT_ONLY_LABEL.strip(" ()"))
        meaning.append(f"Column: {c}")
        out.append({"id": "m:" + c, "col": c, "head": TABLE_HEADS.get(c, label), "label": label,
                    "unit": unit, "group": group(c, c in labels), "main": c in labels, "dec": dec,
                    "help": "\n".join(meaning)})
    return out


def problem(e: BaseException) -> dict:
    """An error the page shows: a title and a plain message."""
    if isinstance(e, (core.UserError,)) or hasattr(e, "title") and hasattr(e, "message"):
        return {"error": {"title": e.title, "message": e.message}}
    known = core.file_trouble(e)
    if known:
        return {"error": {"title": known[0], "message": known[1]}}
    text = str(e).strip()
    if type(e) is ValueError and text[:1].isupper() and text.endswith(".") and " " in text:
        return {"error": {"title": "That did not work", "message": text}}  # a sentence TADPro wrote for this case
    return {"error": {"title": "Something went wrong", "message": "TADPro could not do this. Try again; if it happens "
                      f"again, close TADPro and start it again.\n\nFor whoever looks after TADPro: {type(e).__name__}: {e}"}}


def image_url(rgb_or_path, max_side: int | None = None, fmt: str = "jpeg") -> str:
    """An image as a data: URL for the page (an RGB array, or a picture file shrunk to max_side)."""
    from PIL import Image

    im = Image.fromarray(rgb_or_path) if not isinstance(rgb_or_path, (str, Path)) else Image.open(rgb_or_path)
    if max_side:
        im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    if fmt == "jpeg":
        im.convert("RGB").save(buf, "JPEG", quality=85)
    else:
        im.save(buf, "PNG", optimize=True)
    return f"data:image/{fmt};base64," + base64.b64encode(buf.getvalue()).decode()


_KEEP_CASE = {w.upper(): w for w in ("TADPro", "ROI", "PI", "LvD", "GvL", "SLEAP", "IVF", "VLC", "Excel", "GoPro", "GPU",
                                      "NVIDIA", "FLX", "pCPA", "ICC", "CSV", "HTML", "SD", "mm", "HOW-TO", "Xenopus")}


def _caps(s: str) -> bool:
    """An ALL-CAPS heading line; a note in brackets after it may be in small letters ("SWIMMING (all tests)")."""
    bare = re.sub(r"\([^)]*\)", "", s).strip()
    return len(s) < 130 and sum(c.isalpha() for c in bare) >= 3 and bare.upper() == bare and not s.startswith("-")


def _heading(s: str) -> str:
    """An ALL-CAPS help heading in sentence case (its note in brackets as written), names and abbreviations kept."""
    m = re.match(r"^(.*?)(\s*\(.*)?$", s)
    head, note = m.group(1), m.group(2) or ""
    if note.upper() == note:  # "(FIXED)" -> "(fixed)"
        note = re.sub(r"[A-Za-z][A-Za-z-]*", lambda m: _KEEP_CASE.get(m.group(0).upper(), m.group(0).lower()), note)
    head = re.sub(r"[A-Za-z][A-Za-z-]*", lambda m: _KEEP_CASE.get(m.group(0).upper(), m.group(0)), head.capitalize())
    return head + note


_ITEM = re.compile(r"^(\s*)(\d+\.\s+|-\s+|\d+ - |Step \d+\.\s+)")
_TERM = re.compile(r"^\s{1,6}(\S.*?)(?:\s*\.{3,}\s*|\s\.{1,2}\s|\s{2,})(\S.*)$")  # "  name ..... meaning", "  name  meaning"


def help_blocks(text: str) -> list[dict]:
    """Help text (gui_help) as blocks for the page: headings (ALL-CAPS lines), list items with their depth,
    terms with their meaning ("  roi_frac_time ...... share of ..."), and paragraphs (wrapped lines joined)."""
    out, para = [], []

    def flush():
        if para:
            out.append({"t": "p", "text": " ".join(s.strip() for s in para)})
            para.clear()

    for line in text.split("\n"):
        s = line.strip()
        m = _ITEM.match(line)
        t = None if m else _TERM.match(line)
        if len(s) > 3 and set(s) <= set("=-"):  # a title's underline: the line above is the title
            if para:
                out.append({"t": "h", "text": " ".join(x.strip() for x in para)})
                para.clear()
            continue
        if not s:
            flush()
        elif m:
            flush()
            out.append({"t": "li", "depth": len(m.group(1)) // 2, "mark": m.group(2).strip(),
                        "text": line[m.end():].strip()})
        elif _caps(s):
            flush()
            out.append({"t": "h", "text": _heading(s)})
        elif out and out[-1]["t"] in ("li", "dt") and not para and line.startswith(" ") and (
                out[-1]["t"] == "li" or len(line) - len(line.lstrip()) >= 10):
            out[-1]["text"] += " " + s  # a wrapped line of a list item or of a term's meaning
        elif t and (not para or para[-1].rstrip().endswith(":")):  # terms (after "Abbreviations:" too)
            flush()
            out.append({"t": "dt", "term": t.group(1).strip(), "text": t.group(2).strip()})
        else:
            para.append(line)
    flush()
    return out


def help_topics() -> dict:
    """The Help's topics (help_topics.py) with their 'More detail' text as blocks."""
    from . import help_topics as T

    topics = []
    for t in T.TOPICS:
        more = [{"title": T.title_case(head) if head else "", "blocks": help_blocks(T.section(T.source_text(src), head))}
                for src, head in t.get("more", [])]
        topics.append({**{k: v for k, v in t.items() if k != "more"}, "more": more,
                       "go": list(t["go"]) if t.get("go") else None})
    return {"groups": [{"id": g, "title": x} for g, x in T.GROUPS], "topics": topics, "page": T.PAGE_TOPIC}


# ============================================================================ jobs
def awake(on: bool) -> None:
    """While work runs, Windows does not go to sleep (the screen may still turn off). Per thread: each job
    asks for itself, and the request ends with the job."""
    if sys.platform == "win32":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def gives_way(on: bool) -> None:
    """This thread steps back behind everything else on the computer (processor and drives), or no longer does."""
    if sys.platform == "win32":
        k = ctypes.windll.kernel32
        k.GetCurrentThread.restype = ctypes.c_void_p
        k.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        k.SetThreadPriority(k.GetCurrentThread(), 0x00010000 if on else 0x00020000)  # THREAD_MODE_BACKGROUND_BEGIN, END


def tell_page(api: "Api", name: str, what: dict) -> None:
    """Call window.<name>(what) on the page (app.js)."""
    try:
        if api._window is not None:
            api._window.evaluate_js(f"window.{name} && window.{name}({json.dumps(plain(what))})")
    except Exception:  # noqa: BLE001 - the window is closing
        pass


def own_windows() -> list[int]:
    """This program's visible top-level windows (Windows handles)."""
    if sys.platform != "win32":
        return []
    import ctypes.wintypes as wt

    u, found, me = ctypes.windll.user32, [], os.getpid()

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def each(h, _):
        pid = wt.DWORD()
        u.GetWindowThreadProcessId(h, ctypes.byref(pid))
        if pid.value == me and u.IsWindowVisible(h) and u.GetWindowTextLengthW(h):
            found.append(h)
        return True

    u.EnumWindows(each, 0)
    return found


class Job:
    def __init__(self):
        self.lines: list[str] = []
        self.dropped = 0  # lines let go from the start (a very long run); poll counts from the very first
        self.status = ""
        self.fraction: float | None = None
        self.done = False
        self.result = None
        self.error = None
        self.quiet = False
        self.t0 = time.monotonic()
        self.info: dict = {}  # what else the page shows: the time left, the steps
        self.items: dict[str, dict] = {}  # one row per video: {field: (value, when it changed)}
        self.changes = 0
        self.stop = threading.Event()
        self.lock = threading.Lock()

    def log(self, s) -> None:
        with self.lock:
            self.lines.extend(str(s).split("\n") if s is not None else [""])
            if len(self.lines) > 20000:  # a very long run: keep the end
                del self.lines[:5000]
                self.dropped += 5000

    def report(self, status=None, fraction=None, item=None, **info) -> None:
        """What the page shows while this runs: a sentence, the bar (0 to 1), item=(row, {field: value}) of one video,
        and more by name (left='About 5 min left...', steps=[...], step=1)."""
        if status is not None:
            self.status = status
        if fraction is not None:
            self.fraction = float(fraction)
        if info:
            self.info = {**self.info, **info}
        if item is not None:
            key, fields = item
            with self.lock:
                self.changes += 1
                row = self.items.setdefault(str(key), {})
                row.update({k: (v, self.changes) for k, v in fields.items()})

    def news(self, seen: int) -> tuple[list[dict], int]:
        """The rows' fields that changed since `seen`."""
        with self.lock:
            rows = []
            for key, row in self.items.items():
                new = {k: v for k, (v, when) in row.items() if when > seen}
                if new:
                    rows.append({"id": key, **new})
            return rows, self.changes


class Jobs:
    def __init__(self):
        self._jobs: dict[int, Job] = {}
        self._ids = itertools.count(1)

    def start(self, work, after=None, quiet: bool = False) -> int:
        """Run work(job) in a thread; after(result) turns the result into what the page gets. quiet: closing the
        window neither asks about it nor stops it (reports: a program of their own makes them)."""
        jid = next(self._ids)
        job = self._jobs[jid] = Job()
        job.quiet = quiet
        done = [k for k, j in self._jobs.items() if j.done]
        for k in done[:-30]:  # keep the last finished jobs only (their messages can be long)
            del self._jobs[k]

        def run():
            awake(True)
            try:
                res = work(job)
                job.result = plain(after(res) if after else res)
            except (Exception, SystemExit) as e:  # noqa: BLE001 - shown on the page, never a silent end
                if isinstance(e, SystemExit):
                    e = RuntimeError(e.code if isinstance(e.code, str) else f"stopped (exit code {e.code})")
                job.log("ERROR: " + "".join(traceback.format_exception_only(type(e), e)).strip())
                job.log(traceback.format_exc())
                job.error = problem(e)["error"]
            finally:
                job.done = True
                awake(False)

        threading.Thread(target=run, daemon=True).start()
        return jid

    def poll(self, jid: int, since: int = 0, seen: int = 0) -> dict:
        job = self._jobs.get(int(jid))
        if job is None:
            return {"done": True, "error": {"title": "Not running any more", "message": "TADPro no longer follows this work. Start it again."}, "lines": [], "next": since,
                    "items": [], "seen": seen, "info": {}}
        done = job.done  # read first: what is reported until then goes out with it
        with job.lock:
            lines = job.lines[max(0, int(since) - job.dropped):]
            nxt = job.dropped + len(job.lines)
        items, seen = job.news(int(seen or 0))
        return {"lines": lines, "next": nxt, "status": job.status, "fraction": job.fraction, "done": done,
                "items": plain(items), "seen": seen, "info": job.info, "seconds": round(time.monotonic() - job.t0),
                "result": job.result if done else None, "error": job.error}

    def stop(self, jid: int) -> None:
        job = self._jobs.get(int(jid))
        if job is not None:
            job.stop.set()

    def running(self) -> list[Job]:
        return [j for j in list(self._jobs.values()) if not j.done and not j.quiet]


def _open_again() -> dict:
    return {"error": {"title": "Join", "message": "Choose the folder again: its recordings are not loaded."}}


# ============================================================================ the page's api
def check_of(row) -> dict:
    """What to look at in one trial (`check`: the reasons, '' = nothing unusual) and whether its lost time leaves it out
    of the group comparisons (`left`)."""
    from .frozen import left_out
    from .results_book import trial_checks

    return {"check": trial_checks(row), "left": bool(left_out(row.get("qc_picture_froze_s"), row.get("qc_not_filmed_s")))}


class Api:
    """What the page can ask for (window.pywebview.api.<name>). Every call answers plain values; a failed check
    answers {"error": {"title", "message"}}. Names starting with _ are not offered to the page."""

    def __init__(self):
        self._window = None
        self._jobs = Jobs()
        self._plans: dict[int, core.AnalysisPlan] = {}
        self._plan_ids = itertools.count(1)
        self._join: dict[str, core.JoinSession] = {}
        self._sessions: dict[str, list] = {}  # core.find_sessions: folder -> [(recording, its joined video)]
        self._reviews: dict[str, object] = {}
        self._made: list[Path] = []
        self._thumbs: dict = {}
        self._facts: dict = {}  # (summary.csv, its time) -> _run_facts
        self._undo: tuple | None = None  # (database folder, the trials last taken out)
        self._locks: dict[str, threading.Lock] = {}
        self._locks_lock = threading.Lock()
        self._busy_runs: dict[int, tuple] = {}  # job id -> ("run", folder) or ("dest", folder, label)
        self._needs: dict[int, tuple[str, set]] = {}  # job id -> ("analysis", its videos) or ("join", pieces it deletes)
        self._table_cache: tuple = (None, None)
        self._remaking: int | None = None  # the job that makes the reports again
        self._backing: int | None = None  # the job that makes the backup
        self._new_results = False  # an analysis was finished since the last backup began

    def _lock(self, name: str) -> threading.Lock:
        """One lock per name (e.g. per review workbook): page calls run in threads of their own."""
        with self._locks_lock:
            return self._locks.setdefault(name, threading.Lock())

    def _needed(self, files: list, by: str) -> bool:
        """Does an analysis ('analysis') or a joining that deletes pieces ('join') that is running need these files?"""
        mine = {os.path.normcase(p) for p in files}
        for jid, (what, theirs) in list(self._needs.items()):
            job = self._jobs._jobs.get(jid)
            if job is None or job.done:
                self._needs.pop(jid, None)
            elif what == by and mine & theirs:
                return True
        return False

    def _run_busy(self, run: str) -> bool:
        """Is an analysis writing this run folder now (its times_to_check.xlsx is rewritten at the end)?"""
        p = Path(run)
        for jid, what in list(self._busy_runs.items()):
            job = self._jobs._jobs.get(jid)
            if job is None or job.done:
                self._busy_runs.pop(jid, None)
                continue
            if what[0] == "run" and runs._same_path(what[1], p):
                return True
            if what[0] == "dest" and runs._same_path(p.parent, what[1]) and \
                    re.fullmatch(r".* - " + re.escape(what[2]) + r"( \(\d+\))?", p.name):
                return True
        return False

    # ---------------------------------------------------------------- general
    def init(self) -> dict:

        st = core.load_settings()
        logo = ops.project_root() / "launcher" / "tadpole.png"
        rd = str(st.get("results_dir") or "")
        st = {**st, "results_dir": rd if rd and Path(rd).is_dir() else ""}
        return plain({"project": str(ops.project_root()), "settings": st,
                      "db_dir": str(database_dir()), "db_missing": "" if database_there() else str(database_dir()),
                      "models": core.model_options(), "model": core.default_model_choice(),
                      "results": str(ops.default_destination()),
                      "logo": image_url(logo, 96, "png") if logo.exists() else "",
                      "labels": DECISION_LABELS,
                      "note_quick": list(QUICK_NOTES),
                      "reports": [{"id": i, "title": t, "text": x, "help": H.FIELDS.get(k, ""), "whole": i in core.WHOLE_TEST,
                                   "buttons": [{"label": b, "kind": kind, "args": list(a),
                                                "folder": core.report_folder_name(kind, a)} for b, kind, a in bs]}
                                  for i, t, x, bs, k in core.REPORTS],
                      "fields": H.FIELDS})

    def poll(self, jid: int, since: int = 0, seen: int = 0) -> dict:
        return self._jobs.poll(jid, since, seen)

    def stop(self, jid: int) -> None:
        self._jobs.stop(jid)

    def set_setting(self, key: str, value) -> None:
        core.save_setting(key, value)

    def attention(self) -> None:
        """Flash the taskbar button (until the window is looked at): long work finished while away."""
        if sys.platform != "win32":
            return
        import ctypes.wintypes as wt

        class FLASHWINFO(ctypes.Structure):
            _fields_ = [("cbSize", wt.UINT), ("hwnd", wt.HWND), ("dwFlags", wt.DWORD), ("uCount", wt.UINT),
                        ("dwTimeout", wt.DWORD)]

        for h in own_windows():
            fi = FLASHWINFO(ctypes.sizeof(FLASHWINFO), h, 0x3 | 0xC, 0, 0)  # caption + tray, until in front
            ctypes.windll.user32.FlashWindowEx(ctypes.byref(fi))

    def set_title(self, text: str = "") -> None:
        """The window's title (shows the progress of a long run in the taskbar); '' = TADPro's own title."""
        if self._window is not None:
            self._window.set_title(f"{text} - TADPro" if text else H.APP_TITLE)

    def _may_close(self) -> bool:
        """Asked when the window is closed: while something runs, close only if the user says so (and stop it)."""
        busy = self._jobs.running()
        if not busy:
            self._end_backup()
            self._remember_size()
            return True
        if sys.platform == "win32":
            import ctypes

            yes = ctypes.windll.user32.MessageBoxW(
                None, "TADPro is still working (analyzing, joining, backing up or making a report).\n\nClose anyway? "
                "The work stops; what is finished is kept, and starting it again goes on where it stopped.",
                "Close TADPro?", 0x04 | 0x30 | 0x100 | 0x10000) == 6  # yes/no, warning, 'No' first, on top
            if not yes:
                return False
        for j in busy:
            j.stop.set()
        t_end = time.monotonic() + 8  # a moment for the work to end its programs and delete half-made files
        while time.monotonic() < t_end and any(not j.done for j in busy):
            time.sleep(0.1)
        self._end_backup()
        self._remember_size()
        return True

    def _end_backup(self) -> None:
        """The window closes: a backup that TADPro began by itself ends between two files (the next goes on there)."""
        job = self._jobs._jobs.get(self._backing)
        if job is None or job.done:
            return
        job.stop.set()
        t_end = time.monotonic() + 3
        while time.monotonic() < t_end and not job.done:
            time.sleep(0.05)

    def _remember_size(self) -> None:
        """Keep the window's size (and whether it was maximized) for the next start."""
        w = self._window
        try:
            if getattr(self, "_maximized", False):
                core.save_setting("window", {**(core.load_settings().get("window") or {}), "maximized": True})
            elif w is not None and w.width > 600 and w.height > 400:
                core.save_setting("window", {"width": int(w.width), "height": int(w.height), "maximized": False})
        except Exception:  # noqa: BLE001 - only a comfort
            pass

    def open(self, path: str) -> dict:
        try:
            core.open_path(path)
            return {"ok": True}
        except Exception as e:  # noqa: BLE001
            return problem(e)

    def pick(self, kind: str = "file", title: str = "", start: str = "", types: list | None = None,
             save_name: str = "") -> str:
        """A Windows file dialog: kind = file, folder or save. '' when cancelled."""
        import webview

        start_dir = ""
        if start:
            p = Path(start)
            start_dir = str(p if p.is_dir() else p.parent) if p.exists() or p.parent.exists() else ""
        dialog = {"file": webview.FileDialog.OPEN, "folder": webview.FileDialog.FOLDER,
                  "save": webview.FileDialog.SAVE}[kind]
        kw = {"directory": start_dir or str(ops.project_root())}
        if kind != "folder":
            kw["file_types"] = tuple(types) if types else ("All files (*.*)",)
        if kind == "save" and save_name:
            kw["save_filename"] = save_name
        res = self._window.create_file_dialog(dialog, **kw)
        if not res:
            return ""
        return str(Path(res if isinstance(res, str) else res[0]))

    def help(self) -> dict:
        return help_topics()

    def open_classic(self) -> dict:
        """The classic window with the expert tabs (label, train, track, arena, analyze step by step)."""
        try:
            subprocess.Popen([sys.executable, "-m", "tadpole_behavior.gui", "--classic", "--expert"],
                             cwd=str(ops.project_root()), creationflags=ops._no_window())
            return {"ok": True}
        except Exception as e:  # noqa: BLE001
            return problem(e)

    # ---------------------------------------------------------------- home
    def env_check(self) -> list:
        try:
            return plain([{"name": n, "ok": bool(ok), "detail": d} for n, ok, d in ops.check_environment()])
        except Exception as e:  # noqa: BLE001
            return [{"name": "This computer could not be checked", "ok": False, "detail": f"Click 'Check again'. ({e})"}]

    def home(self, db_dir: str = "") -> dict:
        from .database import DB_FILE, table

        d = Path(db_dir) if db_dir else None
        by_test, n, reports = {}, 0, None
        try:
            if d is not None and (d / DB_FILE).exists():
                df, _ = table(d)
                n = len(df)
                by_test = {str(k): int(v) for k, v in df["test"].value_counts().items()}
                from . import refresh

                # are the reports made from the database as it is now?
                reports = {**refresh.summary(d), "auto": auto_reports(), "remaking": self._remake_running()}
        except Exception:  # noqa: BLE001 - the home page shows what it can
            pass
        recent, places = [], [ops.default_destination()]
        chosen = core.load_settings().get("results_dir")
        if chosen and Path(chosen).is_dir() and not runs._same_path(chosen, places[0]):
            places.append(Path(chosen))  # the results folder chosen on the Analyze page too
        found = [r for d in places for r in runs.list_runs(d)]
        for r in sorted(found, key=runs.made_time, reverse=True)[:6]:  # newest made first (not re-analyzed)
            recent.append({"name": r.name, "path": str(r), "page": str(r / "overview.html"), **self._run_facts(r)})
        return plain({"trials": n, "by_test": by_test, "recent": recent, "reports": reports})

    def _run_facts(self, run: Path) -> dict:
        """How many tadpoles a run holds, and which of them ask for a look or could not be analyzed."""
        import pandas as pd

        from .results_book import trial_checks

        try:
            f = runs.summary_file(run)
            key = (str(f), f.stat().st_mtime_ns)
            if key not in self._facts:
                s = pd.read_csv(f)
                ok = s.get("status", pd.Series("ok", index=s.index)).astype(str) == "ok"
                why = {str(r["trial"]): trial_checks(r) for _, r in s.iterrows()}
                self._facts[key] = {
                    "n": len(s), "check": sum(1 for t in s.loc[ok, "trial"].astype(str) if why[t]), "failed": int((~ok).sum()),
                    "why": "\n".join(f"{t}: {why[t]}" for t in s.loc[ok, "trial"].astype(str) if why[t]),
                    "why_failed": "\n".join(f"{t}: {why[t]}" for t in s.loc[~ok, "trial"].astype(str))}
            return self._facts[key]
        except Exception:  # noqa: BLE001 - the run is listed all the same
            return {"n": 0, "check": 0, "failed": 0, "why": "", "why_failed": ""}

    def db_there(self, db_dir: str = "") -> str:
        """'' when the results database's folder can be reached, else that folder."""
        return "" if database_there() else str(database_dir())

    def demo(self) -> int:
        out = ops.project_root() / "demo_output"

        def work(job):
            job.report(status="Simulating 16 min of a tadpole, then analyzing...")
            page = core.run_demo(out)
            core.open_path(page)
            return str(page)

        return self._jobs.start(work)

    def backup_status(self) -> dict:
        """The Home page's card: when the last backup was made, where, and whether its drive is there. A call of its
        own: a drive that sleeps takes seconds to answer."""
        from . import backup as bk

        try:
            st = bk.status()
        except Exception as e:  # noqa: BLE001
            return problem(e)
        return plain({**st, "auto": auto_backup(), "job": self._backing if self._backup_running() else None})

    def backup(self, new: bool = False) -> int | dict:
        """Back up now (a job). new: also when the earlier backup is not on the drive (asked first: another drive, e.g.
        the camera's card, can have the same letter)."""
        from . import backup as bk

        if self._backup_running():
            return self._backing
        try:
            st = bk.status()
        except Exception as e:  # noqa: BLE001
            return problem(e)
        if not st["connected"]:
            return problem(core.UserError("Backup drive not connected", f"The backup goes to {st['to']}, but the drive "
                           f"{st['drive']} is not connected. Plug it in and click 'Back up now' again, or choose another "
                           "place with 'Change place…'."))
        if st["when"] and not st["there"] and not new:
            return {"ask": f"The earlier backup is not in {st['to']}. This may be another drive with the same letter "
                           f"({st['drive']}).\n\nMake a new, complete backup there? The first one takes a while."}
        return self._back_up()

    def backup_to(self, folder: str, sure: bool = False) -> dict:
        """Choose where backups go; answers the card's new state, or a question first."""
        from . import backup as bk
        from .joining import on_camera_card

        root = ops.project_root()
        try:
            if on_camera_card(folder):
                raise core.UserError("Choose another drive", f"{folder} is on the camera's memory card or a drive that is "
                                     "taken out often. Choose a folder on an external hard drive.")
            if Path(folder).stat().st_dev == root.stat().st_dev and not sure:
                return {"ask": f"{folder} is on the same drive as the project ({root.anchor}). If that drive breaks, the "
                               "backup is lost with it. An external drive is safer.\n\nUse this folder anyway?"}
            bk.set_target(folder)
        except RuntimeError as e:
            return problem(core.UserError("Choose another place", str(e)))
        except Exception as e:  # noqa: BLE001
            return problem(e)
        return self.backup_status()

    def _backup_running(self) -> bool:
        job = self._jobs._jobs.get(self._backing)
        return job is not None and not job.done

    def _back_up(self, quiet: bool = False) -> int:
        """Start a backup, or the number of the one that is running. quiet: TADPro began it by itself (KeepBackup), so
        it steps back behind everything else and waits while an analysis, joining or report runs."""
        from . import backup as bk

        with self._lock("backup"):
            if self._backup_running():
                return self._backing

            def make_room() -> bool:
                return bool(self._jobs.running()) or self._remake_running()

            def work(job):
                new, self._new_results = self._new_results, False
                if quiet:
                    gives_way(True)
                try:
                    done = bk.backup(log=job.log, report=job.report, stop=job.stop, wait=make_room if quiet else None)
                except (FileNotFoundError, bk.Busy, RuntimeError) as e:
                    self._new_results = new
                    title = "Backup drive not connected" if isinstance(e, FileNotFoundError) else "Not backed up"
                    raise core.UserError(title, str(e)) from e
                finally:
                    if quiet:
                        gives_way(False)
                self._new_results = self._new_results or (new and done.stopped)
                return {"text": done.text(), "stopped": done.stopped, "damaged": done.damaged, "files": done.files}

            self._backing = self._jobs.start(work, quiet=quiet)
            return self._backing

    def import_model(self, path: str, force: bool = False) -> dict:
        from .models import import_model
        from .sleap_ops import TESTS, model_per_test, recommended_model

        try:
            name = import_model(path, recommend=None, force=force)
        except FileExistsError:
            return {"exists": True}
        except (zipfile.BadZipFile, ValueError) as e:
            why = "" if isinstance(e, zipfile.BadZipFile) else f"\n\n({e})"
            return {"error": {"title": "Not a model file", "message": f"{Path(path).name} is not a TADPro tracking "
                              f"model. Choose a file whose name ends in .model.zip.{why}"}}
        except Exception as e:  # noqa: BLE001
            return problem(e)
        uses = [TESTS[t] for t, n in model_per_test().items() if n == name]
        role = ("used for the " + " and ".join(uses) + " test") if uses else "not chosen for any test"
        if recommended_model() == name:
            role += "; the default model"
        return {"message": f"Installed tracking model '{name}' ({role}).", "models": core.model_options(),
                "model": core.default_model_choice()}

    def open_guide(self) -> dict:
        return self.open(str(H.export_txt(ops.project_root() / "HOW TO USE - TADPro.txt")))

    # ---------------------------------------------------------------- join video pieces
    def join_sessions(self) -> int:
        """The folders with camera pieces there are (rows of the job), beside the sessions opened before."""
        def work(job):
            self._sessions = core.find_sessions(lambda k, **what: job.report(item=(k, what)), job.stop)
            return len(self._sessions)

        return self._jobs.start(work, quiet=True)

    def join_open(self, folder: str) -> dict:
        """The recordings of a session, at once; join_look finds out the rest."""
        try:
            f = Path(folder)
            s = core.open_session(f.parent if f.is_file() else f)  # a video of the session was dropped
        except PermissionError as e:
            return problem(e)
        except OSError:
            return {"error": {"title": "Folder not found", "message": core.missing_path_message(folder)}}
        self._join[str(s.folder)] = s
        return self._session(s)

    def _session(self, s) -> dict:
        names, warning = s.names()
        return {"folder": str(s.folder), "session": s.name, "card": s.card, "warning": warning, "extra": s.extra_note(),
                "out_free": str(s.place(True)), "out_keep": str(s.place(False)),
                "recordings": [{"id": str(k), "name": n, "note": core.recording_note(r, n, s.folder), "bytes": r.size,
                                "problem": s.problem(k), "doubt": s.doubt(k), "test": s.tests[k] or "",
                                "joined": str(s.joined[k] or "")}
                               for k, (r, n) in enumerate(zip(s.recs, names))]}

    def join_look(self, folder: str) -> int | dict:
        """Look at each recording: its whiteboard, its test (so its name), and whether it is joined already."""
        s = self._join.get(str(Path(folder)))
        if s is None:
            return _open_again()

        def work(job):
            def item(k: int, picture=None, **what):
                if picture is not None:
                    what["picture"] = "data:image/jpeg;base64," + base64.b64encode(picture).decode() if picture else ""
                if "joined" in what:
                    what["joined_name"] = Path(what["joined"]).stem if what["joined"] else ""
                job.report(item=(k, what))
                if "test" in what:  # the names follow the tests
                    for j, n in enumerate(s.names()[0]):
                        job.report(item=(j, {"name": n}))

            core.look_at_session(s, item, job.stop)
            return self._session(s)

        return self._jobs.start(work, quiet=True)

    def join_moments(self, folder: str, k: int) -> list | dict:
        """The moments the whiteboard of recording k is held up, to read what one picture does not show."""
        import cv2

        from .joining import whiteboards

        s = self._join.get(str(Path(folder)))
        if s is None:
            return _open_again()
        jpegs = [cv2.imencode(".jpg", p, core.BOARD_JPEG)[1] for p in whiteboards(s.recs[int(k)])[0]]
        return ["data:image/jpeg;base64," + base64.b64encode(j.tobytes()).decode() for j in jpegs]

    def join_rename(self, folder: str, session: str) -> dict:
        """Name the recordings of the camera's card after this session."""
        s = self._join.get(str(Path(folder)))
        if s is None:
            return _open_again()
        session = session.strip()
        if not session or re.search(r'[\\/:*?"<>|]', session):
            return {"error": {"title": "Session name", "message": "Give the session a name, without \\ / : * ? \" < > |."}}
        s.name = session
        return self._session(s)

    def join_check(self, names: list) -> str | None:
        return core.join_name_problem([str(n) for n in names])

    def _join_items(self, folder: str, rows: list, out: str) -> list:
        s = self._join.get(str(Path(folder)))
        if s is None or any(int(r["id"]) >= len(s.recs) for r in rows):
            raise core.UserError(**_open_again()["error"])
        items = []
        for r in rows:
            k = int(r["id"])
            if s.problem(k):
                raise core.UserError("Not readable", s.problem(k))
            target = None if s.joined[k] else Path(out) / f"{str(r['name']).strip()}.mp4"
            items.append(core.JoinItem(str(k), s.recs[k], target, s.joined[k], s.tests[k]))
        return items

    def _on_card(self, folder: str) -> bool:
        s = self._join.get(str(Path(folder)))
        return bool(s is not None and s.card)

    def _join_question(self, items: list, free: bool) -> dict:
        """core.join_plan; and pieces that a running analysis has yet to read are not deleted under it."""
        if free and self._needed([p for x in items for p in x.rec.parts], "analysis"):
            raise core.UserError("Being analyzed", "The analysis that is running now still needs these camera pieces. "
                                 "Wait until it is finished" + (", or uncheck 'Delete the camera pieces' to keep them."
                                                                if any(x.joined is None for x in items) else "."))
        return core.join_plan(items, free)

    def join_plan(self, folder: str, rows: list, out: str, free: bool) -> dict:
        """rows = [{'id', 'name'}]. What joining will do, in words, or why it cannot."""
        try:
            return self._join_question(self._join_items(folder, rows, out), bool(free))
        except core.UserError as e:
            return problem(e)

    def join_run(self, folder: str, rows: list, out: str, free: bool = False, db_dir: str = "") -> int | dict:
        try:
            items = self._join_items(folder, rows, out)
            self._join_question(items, bool(free))
        except core.UserError as e:
            return problem(e)
        if not self._on_card(folder):  # pieces on the camera's card are never deleted: that says nothing about others
            core.save_setting("join_free", bool(free))
        return self._join_start(items, bool(free), out, db_dir)

    def _join_start(self, items: list, free: bool, out: str = "", db_dir: str = "") -> int:
        def work(job):
            for pics in list(self._reviews.values()):  # 'Check unsure times' may still have a piece open
                pics.close()
            r = core.join_run(items, free, job.log, job.stop, job.report)
            new = core.not_analyzed(r["made"], Path(db_dir) if db_dir else None) if r["made"] else []
            return {**r, "made": [str(p) for p in r["made"]], "videos": [str(p) for p in r["videos"]], "out": out,
                    "new": [str(p) for p in new]}

        jid = self._jobs.start(work)
        if free:
            self._needs[jid] = ("join", {os.path.normcase(p) for x in items for p in x.rec.parts})
        return jid

    def _joined_before(self, folders: list) -> list:
        """The recordings of these session folders that have a joined video already."""
        return [core.JoinItem(f"{f}|{k}", rec, None, whole) for f in folders
                for k, (rec, whole) in enumerate(self._sessions.get(f, [])) if whole is not None]

    def join_free_plan(self, folders: list) -> dict:
        try:
            return self._join_question(self._joined_before(folders), True)
        except core.UserError as e:
            return problem(e)

    def join_free(self, folders: list) -> int | dict:
        """Check the joined videos of these sessions and delete their pieces."""
        items = self._joined_before(folders)
        if not items:
            return _open_again()
        try:
            self._join_question(items, True)
        except core.UserError as e:
            return problem(e)
        return self._join_start(items, True)

    # ---------------------------------------------------------------- analyze videos
    def where(self, src: str, out: str) -> str:
        return core.where_note(src or "", out or "", short=True)

    def runs(self, out: str = "") -> list:
        return [{"label": lab, "path": str(p)} for lab, p in core.list_run_folders(out or "", self._made)]

    def plan(self, src: str, out: str, diam: str, model: str, only: list | None = None) -> dict:
        try:
            if not database_there():
                raise core.UserError("Database not found", f"The results database folder is not there:\n{database_dir()}"
                                     "\n\nIs its drive connected? Plug it in, or choose another folder on the Results "
                                     "database page (Change...). Nothing was started, because the results would not "
                                     "have been added to it.")
            p = core.plan_analysis(src, out, diam, model, only)
            if self._needed(p.vids, "join"):
                raise core.UserError("Being joined", "These camera pieces are being joined right now, and are deleted "
                                     "after that. Wait until the joining is finished, then analyze the joined videos.")
        except core.UserError as e:
            return problem(e)
        pid = next(self._plan_ids)
        self._plans[pid] = p
        return {"plan": pid, "question": p.question(), "note": p.start_note(), "n": len(p.vids), "todo": len(p.todo)}

    def analyze(self, pid: int, db_dir: str) -> int:
        plan = self._plans.pop(int(pid))
        jid = self._jobs.start(lambda job: core.analyze_videos(plan, Path(db_dir) if db_dir else None, job.log,
                                                               job.stop, job.report), self._finished)
        self._busy_runs[jid] = ("dest", plan.dest, runs.label_for(plan.src))
        self._needs[jid] = ("analysis", {os.path.normcase(p) for p in plan.vids})
        return jid

    def reanalysis_plan(self, run: str) -> dict:
        """Which tadpoles of a run have decisions its results do not use yet, and how long measuring takes."""
        try:
            return plain(core.reanalysis_plan(Path(run)))
        except Exception as e:  # noqa: BLE001
            return problem(e)

    def reanalyse(self, run: str, diam: str, db_dir: str, only: list | None = None) -> int:
        """Measure a run again with the decisions (only: just these trials)."""
        def work(job):
            job.report(status=f"Measuring {Path(run).name} again with your decisions (the tracking is not "
                              "repeated)...")
            return core.reanalyse_run(Path(run), diam, Path(db_dir) if db_dir else None, job.log, job.stop, job.report,
                                      list(only) if only else None)

        jid = self._jobs.start(work, self._finished)
        self._busy_runs[jid] = ("run", Path(run))
        return jid

    def _finished(self, result) -> dict:
        note, made, stopped = core.result_note(result)
        self._new_results = self._new_results or bool(made)  # (KeepBackup copies them soon)
        self._made = made + [r for r in self._made if r not in made]
        if not stopped:
            for r in made:
                if (r / "overview.html").exists():
                    core.open_path(r / "overview.html")
        # (the page lists the run folders themselves under Results)
        ok = not stopped and any((s["status"] == "ok").any() for _, s in result if len(s))
        return {"note": note.split(" Results: ")[0], "runs": [str(r) for r in made], "stopped": stopped, "ok": ok}

    def run_cards(self, run: str, db_dir: str = "") -> dict:
        """The tadpoles of a run folder: name, test, PI, preference, ROI visits, heatmap, report page, and your
        note with the trial's database key (to type one)."""
        import pandas as pd

        from .trial_notes import all_notes

        r = Path(run)
        keys: dict[str, str] = {}
        notes: dict[str, str] = {}
        if db_dir:
            try:
                df, _ = self._table(db_dir)
                keys = {t: k for t, k, f in zip(df["trial"], df["key"], df["results_folder"])
                        if runs._same_path(str(f), r)}
                for t, k in zip(df["trial"], df["key"]):
                    keys.setdefault(t, k)
                notes = all_notes(db_dir)
            except Exception:  # noqa: BLE001 - cards without notes
                pass
        f = runs.summary_file(r)
        if not f.exists():
            return {"cards": [], "has_review": False}
        from .profiles import preference_class
        from .results_book import trial_checks

        s = pd.read_csv(f)
        cards = []
        for _, row in s.iterrows():
            trial = str(row.get("trial"))
            d = runs.trial_dir(r, trial)
            hm = d / f"{trial}.heatmap.png"
            test = str(row.get("detected_test", "") or "")
            pi = pd.to_numeric(row.get("roi_frac_time"), errors="coerce")
            cards.append({"trial": trial, "ok": str(row.get("status", "ok")) == "ok", "test": test, "pi": pi,
                          "pref": preference_class(pi, test) if pd.notna(pi) else "", "visits": row.get("roi_n_visits"),
                          "status": str(row.get("status", "")), "key": keys.get(trial) or f"{test or 'Other'}|{trial}",
                          "note": notes.get(keys.get(trial, ""), ""), "check": trial_checks(row),
                          "heatmap": self._thumb(hm, 260), "report": str(d / f"{trial}.report.html")})
        from .review import REVIEW_FILE

        return plain({"cards": cards, "has_review": (r / REVIEW_FILE).exists()})

    def _thumb(self, path: Path, side: int) -> str:
        try:
            key = (str(path), path.stat().st_mtime, side)
        except OSError:
            return ""
        if key not in self._thumbs:
            try:
                self._thumbs[key] = image_url(path, side, "jpeg")
            except Exception:  # noqa: BLE001
                return ""
        return self._thumbs[key]

    def plain_report_options(self, run: str) -> dict:
        import pandas as pd

        from .plain_report import MAX_TADPOLES

        r = Path(run)
        if not runs.is_results_folder(r):
            return {"error": {"title": "No results yet", "message": f"No results (summary.csv) in\n{r}\n\nRun the "
                              "analysis first."}}
        summ = pd.read_csv(runs.summary_file(r))
        if "status" in summ:
            summ = summ[summ["status"].astype(str) == "ok"]
        trials = summ["trial"].astype(str).tolist()
        if not trials:
            return {"error": {"title": "No results yet", "message": "No trial was analyzed successfully here."}}
        lab = summ.set_index(summ["trial"].astype(str))
        text = pd.api.types.is_string_dtype
        cols = [c for c in summ.columns if (text(summ[c]) or summ[c].dtype == object)
                and c not in ("status", "trial")][:30]
        return plain({"max": MAX_TADPOLES, "columns": [""] + cols + (["tadpole"] if "tadpole" in summ.columns else []),
                      "label": "tadpole" if "tadpole" in summ.columns else "",
                      "trials": [{"trial": t, "tadpole": lab.at[t, "tadpole"] if "tadpole" in lab else None}
                                 for t in trials]})

    def plain_report(self, run: str, trials: list, label: str) -> int:
        from .plain_report import write_plain_report

        def work(job):
            job.report(status="Making the plain-language report...")
            page = write_plain_report(Path(run), list(trials), label_column=label.strip() or "trial")
            core.notes_on_page(page)
            core.open_path(page)
            return str(page)

        return self._jobs.start(work)

    # ---------------------------------------------------------------- results database
    def db(self, db_dir: str) -> dict:
        """The table of every trial: rows with the measures and the shown trial information."""
        from .database import DB_FILE, get_setting

        d = Path(db_dir)
        if not (d / DB_FILE).exists():
            if not d.is_dir() and not database_there():
                return {"exists": False, "message": f"The folder {d} cannot be reached. Is its drive connected?",
                        "rows": [], "factors": [], "names": []}
            return {"exists": False, "message": f"No database in {d} yet: it is made when the first results are added "
                    "(after 'Analyze videos', or with 'Add a results folder').", "rows": [], "factors": [], "names": []}
        try:
            df, names = self._table(db_dir)
        except Exception as e:  # noqa: BLE001
            return problem(e)
        from .trial_notes import NOTE

        import pandas as pd

        facs = core.shown_factors(df, names)
        order = core.made_order(df)
        ranks = {k: i for i, k in enumerate(sorted(df["key"], key=order))} if order else {}
        measures = table_measures(df, names)
        vals = df[[m["col"] for m in measures]].apply(pd.to_numeric, errors="coerce").round(6).to_numpy().tolist()
        rows = []
        for (_, r), v in zip(df.iterrows(), vals):
            rows.append({"key": r["key"], "trial": r["trial"], "test": r["test"], "pi": r.get("roi_frac_time"),
                         "pref": r.get("preference"), "visits": r.get("roi_n_visits"),
                         "bout": r.get("roi_mean_visit_s"), "analysed": str(r.get("analysed", ""))[:16].replace("T", " "),
                         "made": ranks.get(r["key"], 0), "note": text_value(r.get(NOTE)), **check_of(r),
                         "f": {n: r.get(n) for n in names}, "v": v})
        wb = get_setting("social_workbook", d)
        heads = {n: core.FACTOR_HEADS.get(n, (n.replace("_", " "), 0))[0] for n in names}
        return plain({"exists": True, "rows": rows, "names": names, "measures": measures,
                      "factors": [{"name": n, "head": heads[n]} for n in facs],
                      "all_factors": [{"name": n, "head": heads[n], "shown": n in facs} for n in names],
                      "workbook": Path(wb).name if wb else ""})

    def _table(self, db_dir: str):
        """The database table, read again only when the database file changed: its time and size, and SQLite's
        own change counter (taking trials out may change neither time nor size at once)."""
        from .database import DB_FILE, table

        f = Path(db_dir) / DB_FILE
        with open(f, "rb") as fh:
            counter = fh.read(100)[24:28]
        stamp = (str(f), f.stat().st_mtime_ns, f.stat().st_size, counter)
        if self._table_cache[0] != stamp:
            self._table_cache = (stamp, table(Path(db_dir)))
        return self._table_cache[1]

    def db_trial(self, key: str, db_dir: str) -> dict:
        """One trial for the side panel: its pictures and where its report is."""
        try:
            df, names = self._table(db_dir)
            r = df.set_index("key").loc[key]
        except KeyError:
            return {"error": {"title": "Not in the database", "message": "This trial is no longer in the database. "
                              "Click Refresh."}}
        except Exception as e:  # noqa: BLE001
            return problem(e)
        from .trial_notes import NOTE

        d = runs.trial_dir(Path(str(r["results_folder"])), r["trial"])
        t = r["trial"]
        return plain({"trial": t, "key": key, "note": text_value(r.get(NOTE)), "folder": str(d),
                      "test": text_value(r.get("test")), "measures": panel_measures(r), **check_of(r),
                      "report": str(d / f"{t}.report.html"),
                      "heatmap": self._thumb(d / f"{t}.heatmap.png", 420),
                      "path": self._thumb(d / f"{t}.trajectory.png", 420),
                      "info": {n: r.get(n) for n in names if str(r.get(n, "") or "").strip() not in ("", "nan")}})

    def db_open_trial(self, key: str, db_dir: str) -> dict:
        info = self.db_trial(key, db_dir)
        return info if "error" in info else self.open(info["report"])

    def db_note(self, keys: list, text: str, db_dir: str, run: str = "", add: bool = False) -> dict:
        """Your note for these trials (empty = none); add=True adds it under each trial's own note. The run
        folders' notes.js are brought up to date, so report pages show it when opened."""
        from . import trial_notes as tn

        keys = [str(k) for k in keys]
        try:
            df, _ = self._table(db_dir)
            missing = [k for k in keys if k not in set(df["key"])]
            if missing:
                return {"error": {"title": "Not in the database", "message": "Notes are kept in the results "
                                  "database, and this trial is not in it. Add its results folder to the database "
                                  "first (Results database, 'Add a results folder')."}}
            old = tn.all_notes(db_dir)
            runs_ = [run] if run else []
            if add and str(text).strip():
                for k in keys:
                    new = tn.clean(text) if not old.get(k) else f"{old[k]}\n{tn.clean(text)}"
                    tn.set_note([k], new, db_dir, runs_)
            else:
                tn.set_note(keys, text, db_dir, runs_)
            now = tn.all_notes(db_dir)
        except Exception as e:  # noqa: BLE001
            return problem(e)
        n = len(keys)
        said = ("Note saved" if str(text).strip() else "Note removed") + (f" for {n} trials" if n > 1 else "")
        return {"message": said + ". Report pages show it when opened (a page already open: press F5).",
                "notes": {k: now.get(k, "") for k in keys}}

    def db_set_factor(self, keys: list, name: str, value: str, db_dir: str) -> dict:
        from .database import set_factor

        from .database import FactorNameError

        from . import trial_notes as tn

        if name.strip().lower() == tn.NOTE:
            r = self.db_note(keys, value, db_dir)
            return r if "error" in r else {"message": r["message"]}
        try:
            set_factor(list(keys), name, value, Path(db_dir))
        except FactorNameError as e:
            return {"error": {"title": "Column name", "message": str(e)}}
        except Exception as e:  # noqa: BLE001
            return problem(e)
        return {"message": (f"{name} = {value}" if value else f"What you typed in '{name}' was removed")
                + f" for {core._n(len(keys), 'trial')}."}

    def db_edit_excel(self, db_dir: str, fresh: bool = False) -> dict:
        from .database import excel_has_changes, export_factors

        p = Path(db_dir) / "factors.xlsx"
        try:
            if p.exists() and not fresh and excel_has_changes(p, Path(db_dir)):
                return {"unread": True}
            export_factors(p, Path(db_dir))
            core.open_path(p)
        except Exception as e:  # noqa: BLE001
            return problem(e)
        return {"message": f"Fill in {p.name} in Excel (add a column for something new, e.g. clutch), save and close "
                           "Excel, then click 'Read it back from Excel'."}

    def db_read_excel(self, db_dir: str, path: str = "") -> dict:
        from .database import import_factors

        p = Path(path) if path else Path(db_dir) / "factors.xlsx"
        if not p.exists():
            return {"need_file": True}
        from .database import FactorNameError

        from . import trial_notes as tn

        try:
            n = import_factors(p, Path(db_dir))
            tn.sync(Path(db_dir))  # notes typed in Excel show on the report pages too
        except FactorNameError as e:
            return {"error": {"title": "Cannot read it back", "message": str(e)}}
        except Exception as e:  # noqa: BLE001
            return problem(e)
        return {"message": f"{core._n(n, 'value')} changed from {p.name}."}

    def db_workbook_start(self, db_dir: str) -> str:
        from .database import DB_FILE, get_setting

        d = Path(db_dir)
        return (get_setting("social_workbook", d) or "") if (d / DB_FILE).exists() else ""

    def db_read_workbook(self, db_dir: str, path: str) -> dict:
        from .database import read_social_workbook

        try:
            res = read_social_workbook(path, Path(db_dir))
        except Exception as e:  # noqa: BLE001
            return problem(e)
        lines = [f"{res['tadpoles']} tadpoles in {Path(path).name}; {core._n(res['trials'], 'trial')} in the database got their "
                 "social group. The workbook is read again whenever trials are added."] + list(res["notes"])
        if res["differs_from_name"]:
            lines.append("The workbook differs from the trial name for: " + "; ".join(res["differs_from_name"])
                         + " (the workbook counts).")
        return {"message": lines[0], "details": lines}

    def db_add_folder(self, db_dir: str, folder: str) -> dict:
        from .database import add_results

        f = Path(folder)
        found = [f] if runs.is_results_folder(f) else runs.list_runs(f)
        if not found:
            return {"error": {"title": "No results here", "message": f"There are no TADPro results in\n{f}\nor in the folders "
                              "directly inside it. Choose a run folder (e.g. '2024-11-19 LvD - ...') or the folder "
                              "that holds your run folders."}}
        lines = []
        for r in found:
            try:
                add_results(r, Path(db_dir), lines.append)
            except Exception as e:  # noqa: BLE001
                lines.append(f"{r.name}: {e}")
        return {"message": " ".join(lines[-4:])}

    def db_remove(self, keys: list, db_dir: str) -> dict:
        from .database import remove, snapshot

        from . import trial_notes as tn

        try:
            snap = snapshot(list(keys), Path(db_dir))
            n = remove(list(keys), Path(db_dir))
            cols, rows = snap["trials"]
            tn.sync(Path(db_dir), keys=[], runs=[r[cols.index("results_folder")] for r in rows])
        except Exception as e:  # noqa: BLE001
            return problem(e)
        self._undo = (str(db_dir), snap) if n else None
        return {"message": f"{core._n(n, 'trial')} taken out of the database.", "undo": bool(n)}

    def db_undo_remove(self, db_dir: str) -> dict:
        """Put back the trials just taken out, with the information typed for them."""
        from .database import restore

        if not self._undo or self._undo[0] != str(db_dir):
            return {"error": {"title": "Nothing to undo", "message": "There is nothing to put back."}}
        from . import trial_notes as tn

        try:
            n = restore(self._undo[1], Path(db_dir))
            tn.sync(Path(db_dir), keys=[r[0] for r in self._undo[1]["trials"][1]])
        except Exception as e:  # noqa: BLE001
            return problem(e)
        self._undo = None
        return {"message": f"{core._n(n, 'trial')} put back, with the information you typed for them."}

    def db_export(self, db_dir: str, path: str) -> dict:
        from .database import export_table

        try:
            export_table(path, Path(db_dir))
            core.open_path(path)
        except Exception as e:  # noqa: BLE001
            return problem(e)
        return {"message": f"Saved {Path(path).name}."}

    def db_report(self, kind: str, args: list, test: str, db_dir: str, keys: list | None) -> int:
        def work(job):
            job.report(status=f"Making the report ({core.report_name(kind, tuple(args), test)})...")
            page = core.make_report(kind, tuple(args), test, Path(db_dir), list(keys) if keys else None)
            core.open_path(page)
            return str(page)

        return self._jobs.start(work)

    def db_reports_status(self, db_dir: str) -> dict:
        """Are the standing reports made from the database as it is now? (refresh.summary)"""
        from . import refresh

        try:
            return {**refresh.summary(Path(db_dir) if db_dir else None), "auto": auto_reports(),
                    "remaking": self._remake_running()}
        except Exception as e:  # noqa: BLE001
            return {"n": 0, "old": [], "unknown": [], "up_to_date": False, "message": f"Could not check the reports ({e})."}

    def _remake_running(self) -> bool:
        job = self._jobs._jobs.get(self._remaking)
        return job is not None and not job.done

    def _remake(self, db_dir: str | Path, only_old: bool) -> int:
        """Make the reports again in a program of their own (refresh.main), one at a time: when they are being
        made already, that job."""
        with self._lock("remake reports"):
            if self._remake_running():
                return self._remaking

            def work(job):
                cmd = [sys.executable, "-m", "tadpole_behavior.refresh", "--db", str(db_dir)]
                p = subprocess.Popen(cmd + (["--old"] if only_old else []), stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                     errors="replace", env={**os.environ, "MPLBACKEND": "Agg"},
                                     creationflags=NO_WINDOW | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
                result, other = None, []
                for line in p.stdout:
                    try:
                        m = json.loads(line)
                        job.report(status=m.get("status"), fraction=m.get("fraction"))
                        result = m.get("result") or result
                        if m.get("busy"):
                            raise core.UserError("Reports not remade", m["busy"])
                    except (ValueError, AttributeError):
                        other.append(line.rstrip())
                if p.wait() or result is None:
                    job.log("\n".join(other[-40:]))
                    raise core.UserError("Reports not remade", "The reports could not be made again "
                                         f"({other[-1].strip() if other else 'no reason given'}). The earlier ones "
                                         "are still there.")
                return result

            self._remaking = self._jobs.start(work, quiet=True)
            return self._remaking

    def db_remake_reports(self, db_dir: str) -> int:
        """Make every standing report again (a job: progress in the status bar)."""
        return self._remake(db_dir or database_dir(), False)

    def db_open_reports(self, db_dir: str) -> dict:
        from .database import reports_index

        try:
            return self.open(str(reports_index(Path(db_dir))))
        except Exception as e:  # noqa: BLE001
            return problem(e)

    # ---------------------------------------------------------------- check unsure times
    def _review(self, run: str):
        from . import review_book as rb

        r = str(Path(run))
        if r not in self._reviews:
            self._reviews[r] = rb.Pictures(Path(run))
        return self._reviews[r]

    def review_rows(self, run: str) -> dict:
        from . import review_book as rb

        p = Path(run) / rb.REVIEW_FILE
        if not p.exists():
            return {"error": {"title": "Nothing to check", "message": f"There is no list of unsure times "
                              f"({rb.REVIEW_FILE}) in\n{run}\n\nRun the analysis first. If it has run, the computer "
                              "was sure about every trial."}}
        try:
            rows = rb.load_rows(p)
        except Exception as e:  # noqa: BLE001
            return problem(e)
        return plain({"rows": rows, "file": str(p), "busy": self._run_busy(run)})

    def review_pictures(self, run: str, row: dict) -> dict:
        try:
            pics = self._review(run).stretch(row, size=260, dish_size=240)
        except Exception as e:  # noqa: BLE001
            return problem(e)
        return {"pictures": [{"img": image_url(rgb) if rgb is not None else "", "caption": cap} for rgb, cap in pics]}

    def review_decide(self, run: str, row: dict, label: str) -> dict:
        from . import review_book as rb

        if self._run_busy(run):
            return {"error": {"title": "Being analyzed", "message": "This run is being analyzed right now, so your "
                              "decision was not saved (the analysis rewrites the list at its end). Decide again "
                              "when it is finished."}}
        try:
            with self._lock("decide:" + str(Path(run).resolve())):
                rb.save_decision(Path(run) / rb.REVIEW_FILE, row, label)
        except Exception as e:  # noqa: BLE001
            return problem(e)
        return self.review_rows(run)

    def review_play(self, run: str, row: dict) -> dict:
        try:
            at = self._review(run).play(row)
        except Exception as e:  # noqa: BLE001
            return problem(e)
        return {"message": f"VLC (free video player) is not installed, so the video opens in your usual player: go "
                           f"to {at}."} if at else {"ok": True}


# ============================================================================ reports kept up to date
def database_dir() -> Path:
    """The results database chosen in the app (else the project's)."""
    from .database import default_dir

    d = core.load_settings().get("db_dir")
    return Path(d) if d else default_dir()


def database_there() -> bool:
    """False when the chosen database folder cannot be reached (its drive is unplugged, it was moved). The project's
    own database is not used in its place: results and reports would go to the wrong one without a word."""
    from .database import default_dir

    d = database_dir()
    return d.is_dir() or d == default_dir()  # (the project's own is made with the first results)


def auto_reports() -> bool:
    return core.load_settings().get("auto_reports", True) is not False


def auto_backup() -> bool:
    return core.load_settings().get("auto_backup", True) is not False


class KeepReports:
    """Makes the reports that are not up to date again by itself.

    tick() is called every few seconds: when the database has changed (an analysis, a trial taken out, information
    typed in, also by another program) and then stayed the same for QUIET_S, and no analysis or other work is
    running, the reports that are older than it are made again (Api._remake). A report that could not be made is
    not tried again until the database changes; one with a file open in Excel is, once the file is closed."""
    QUIET_S = 20  # typing information for several trials: once, at the end
    AFTER_WORK_S = 4

    def __init__(self, api: Api):
        self.api = api
        self.seen = self.done = None  # the database (folder, time, size) last seen, and last dealt with
        self.not_before = 0.0
        self.worked = False  # an analysis or other work has just been running
        self.waiting: list[Path] = []  # reports with a file open in Excel
        self.job: int | None = None  # making them again

    def _database(self) -> tuple | None:
        from .database import DB_FILE

        d = database_dir()
        try:
            s = [(f.stat().st_mtime_ns, f.stat().st_size) for f in (d / DB_FILE, d / f"{DB_FILE}-wal") if f.exists()]
        except OSError:
            return None
        return (str(d), *s) if s else None

    def tick(self, now: float | None = None) -> int | None:
        """Look once; the job's number when the reports are being made again now."""
        from . import refresh

        now = time.monotonic() if now is None else now
        if self.job is not None and not self.api._remake_running():
            self._finished()
        db = self._database() if auto_reports() else None
        if db is None or self.api._remake_running():
            return None
        if self.api._jobs.running():
            self.worked, self.not_before = True, now + self.AFTER_WORK_S
            return None
        if db != self.seen:
            if not self.worked:
                self.not_before = now + self.QUIET_S
            self.seen, self.worked = db, False
            return None
        closed = bool(self.waiting) and not any(refresh.in_use(f) for f in self.waiting)
        if now < self.not_before or (self.done == db and not closed):
            return None
        self.done, self.waiting = db, []
        behind = [s["folder"] for s in refresh.status(db[0]) if s["state"] != "current"]
        if not behind:
            return None
        self.waiting = [f for f in behind if refresh.in_use(f)]
        if len(self.waiting) == len(behind):
            self._tell(state="done", made=0, open=self._names(self.waiting), kept=[])
            return None
        self._tell(state="start", n=len(behind))
        self.job = self.api._remake(db[0], True)
        return self.job

    @staticmethod
    def _names(folders) -> list[str]:
        return [f"{Path(f).parent.name.partition(' - ')[0]} {Path(f).name}" for f in folders]

    def _finished(self) -> None:
        job, self.job = self.api._jobs._jobs.get(self.job), None
        if job is None or job.error or not job.result:
            self._tell(state="done", made=0, open=[], kept=[], error=(job and job.error or {}).get("message", ""))
            return
        r = job.result
        self.waiting = [Path(f) for f in r["open"]]
        self._tell(state="done", made=len(r["made"]), open=self._names(r["open"]), kept=[Path(f).name for f in r["kept"]])

    def _tell(self, **what) -> None:
        """Say it on the page (app.js, tadproReports)."""
        tell_page(self.api, "tadproReports", what)

    def run(self) -> None:
        time.sleep(15)  # the window first
        while True:
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - looked at again in a moment
                traceback.print_exc()
            time.sleep(3)


class KeepBackup:
    """Backs the project up by itself, once a day and after new results (by-eye decisions exist nowhere else).

    tick() is called every few seconds. A backup is made when the last one is EVERY_H hours old, or when an analysis has
    been finished since and it is AFTER_NEW_H old. Only onto a drive that holds this project's backup already: a drive
    letter can belong to another drive (the camera's card), so the first backup is always the user's own click. It never
    begins while TADPro works, and waits between two files when work begins (Api._back_up). The drive is looked at only
    when a backup is due, so a drive that sleeps is not kept awake."""
    EVERY_H, AFTER_NEW_H = 20, 1
    FIRST_S = 120  # after the window opens
    AFTER_WORK_S = 60  # (the reports are made again first)
    AGAIN_S, FAILED_S = 600, 4 * 3600  # not due or no drive: look again; it could not be made: try again

    def __init__(self, api: Api):
        self.api = api
        self.not_before: float | None = None
        self.job: int | None = None

    def tick(self, now: float | None = None) -> int | None:
        """Look once; the job's number when a backup has begun now."""
        from . import backup as bk

        now = time.monotonic() if now is None else now
        if self.not_before is None:
            self.not_before = now + self.FIRST_S
        if self.job is not None and not self.api._backup_running():
            self._finished(now)
        if not auto_backup() or self.api._backup_running():
            return None
        if self.api._jobs.running() or self.api._remake_running():
            self.not_before = max(self.not_before, now + self.AFTER_WORK_S)
            return None
        if now < self.not_before:
            return None
        self.not_before = now + self.AGAIN_S
        last = bk.last()
        old = timedelta(hours=self.AFTER_NEW_H if self.api._new_results else self.EVERY_H)
        if (last is not None and datetime.now() - last < old) or not bk.status()["there"]:
            return None
        self.job = self.api._back_up(quiet=True)
        tell_page(self.api, "tadproBackup", {"state": "start"})
        return self.job

    def _finished(self, now: float) -> None:
        job, self.job = self.api._jobs._jobs.get(self.job), None
        error = (job.error or {}).get("message", "") if job is not None else ""
        if error:
            self.not_before = max(self.not_before or 0.0, now + self.FAILED_S)
        done = (job.result or {}) if job is not None and not error else {}
        tell_page(self.api, "tadproBackup", {"state": "done", "error": error, "damaged": done.get("damaged") or [],
                                             "text": done.get("text", "")})

    def run(self) -> None:
        while True:
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - looked at again in a moment
                traceback.print_exc()
            time.sleep(3)


# ============================================================================ window
def on_drop(api: Api, e) -> None:
    """Videos or a folder dropped on the window: their full paths go to the page (Analyze videos)."""
    try:
        files = (e.get("dataTransfer") or {}).get("files") or []
        paths = [f.get("pywebviewFullPath") for f in files if f.get("pywebviewFullPath")]
    except AttributeError:
        paths = []
    if paths and api._window is not None:
        api._window.evaluate_js(f"window.tadproDropped && window.tadproDropped({json.dumps(paths)})")


def main() -> None:
    import webview
    from webview.dom import DOMEventHandler

    core.set_windows_app_id()  # the taskbar shows TADPro's own icon, not Python's
    hide_consoles()  # ffmpeg, ffprobe, robocopy...: no black console windows popping up
    api = Api()
    size = core.load_settings().get("window") or {}
    w = webview.create_window(H.APP_TITLE, str(WEB / "index.html"), js_api=api,
                              width=max(1040, int(size.get("width") or 1320)), height=max(660, int(size.get("height") or 860)),
                              maximized=bool(size.get("maximized")), min_size=(1040, 660), background_color="#FAF9F5",
                              text_select=True)
    api._window = w
    api._maximized = bool(size.get("maximized"))
    w.events.maximized += lambda: setattr(api, "_maximized", True)
    w.events.restored += lambda: setattr(api, "_maximized", False)
    w.events.closing += api._may_close  # returning False keeps the window open

    def learn_videos():
        try:
            time.sleep(5)  # the window first
            core.learn_videos()
        except Exception:  # noqa: BLE001 - the videos are found by their names then
            traceback.print_exc()

    def ready():
        threading.Thread(target=learn_videos, daemon=True).start()
        threading.Thread(target=KeepReports(api).run, daemon=True).start()
        threading.Thread(target=KeepBackup(api).run, daemon=True).start()
        # the taskbar button: TADPro's tadpole, not Python's icon (once the window is on the screen)
        t_end = time.monotonic() + 15
        while time.monotonic() < t_end:
            hs = own_windows()
            if hs:
                for h in hs:
                    core.set_taskbar_identity(h, ops.project_root() / "launcher" / "tadpole.ico",
                                              ops.project_root() / "TADPro.exe")
                break
            time.sleep(0.2)
        try:
            w.dom.document.events.dragover += DOMEventHandler(lambda e: None, True, True)
            w.dom.document.events.drop += DOMEventHandler(lambda e: on_drop(api, e), True, True)
        except Exception:  # noqa: BLE001 - without drag and drop, the File/Folder buttons still work
            traceback.print_exc()

    icon = ops.project_root() / "launcher" / "tadpole.ico"
    webview.start(ready, private_mode=False, storage_path=str(ops.project_root() / ".app_cache"),
                  icon=str(icon) if icon.exists() else None)


if __name__ == "__main__":
    main()
