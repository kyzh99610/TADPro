"""What the TADPro app does, without any window: both windows (the web-style one in webapp.py and the classic
Tkinter one in gui.py) call these, so they run exactly the same steps.

Nothing here shows a message: checks raise UserError (a title and a plain message), long work reports through
log(text) and report(status=..., fraction=...) callbacks and stops when a threading.Event is set.
"""

from __future__ import annotations

import errno
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from . import runs
from . import sleap_ops as ops
from .hidden import NO_WINDOW

if TYPE_CHECKING:
    import pandas as pd

SETTINGS_FILE = "app_settings.json"  # in the project folder: show_expert, show_help, db_dir
VIDEO_TYPES = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


class UserError(Exception):
    """A check that failed, in words for the person using the app (title, message)."""

    def __init__(self, title: str, message: str):
        super().__init__(message)
        self.title, self.message = title, message


# ============================================================================ settings and files
def _read_settings() -> dict:
    """The settings file; OSError while it cannot be read. One that is damaged (written half by an earlier version, or
    edited) is set aside under another name, so that nothing in it is lost."""
    p = ops.project_root() / SETTINGS_FILE
    for wait in (0.05, 0.2, 0.5, None):  # another TADPro may be saving at this moment
        try:
            text = p.read_text(encoding="utf-8")
            break
        except FileNotFoundError:
            return {}
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)
    try:
        st = json.loads(text)
        if isinstance(st, dict):
            return st
    except ValueError:
        pass
    os.replace(p, p.with_name(f"{p.stem} (unreadable, {time.strftime('%Y-%m-%d %H%M%S')}){p.suffix}"))
    return {}


def load_settings() -> dict:
    try:
        return _read_settings()
    except OSError:
        return {}


_SAVING = threading.Lock()  # in this program; between programs: the lock on a file


def save_setting(key: str, value) -> None:
    """Remember one setting. Two windows saving at the same time do not undo each other's, and what is
    there is kept when it cannot be read just now."""
    from .alone import Busy, alone, write_whole
    from .videofind import memory_file

    try:
        with _SAVING, alone(memory_file().with_name("settings.lock"), "The settings are being saved.", wait=3):
            st = _read_settings()
            st[key] = value
            write_whole(ops.project_root() / SETTINGS_FILE, json.dumps(st, indent=1))
    except (OSError, Busy):
        pass


def open_path(p: str | Path) -> None:
    """Open a file or folder with its usual program; FileNotFoundError if it does not exist (yet)."""
    p = str(p)
    if not os.path.exists(p):
        raise FileNotFoundError(errno.ENOENT, "not found", p)
    if sys.platform == "win32":
        os.startfile(p)  # noqa: S606
    else:
        subprocess.Popen(["xdg-open", p], creationflags=NO_WINDOW)


APP_ID = "TADPro.TadpoleAutomatedDetectionProfiler"


def set_windows_app_id() -> None:
    """Tell Windows this program is TADPro, not Python: its taskbar button then shows the window's own icon
    (the tadpole) and is not grouped with other Python programs. Call before the first window opens."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except Exception:  # noqa: BLE001 - only the icon
            pass


def set_taskbar_identity(hwnd: int, icon: Path | None = None, relaunch: Path | None = None) -> bool:
    """Give one window TADPro's taskbar identity: the app id, the tadpole icon for its taskbar button, and (when
    the launcher exists) what 'Pin to taskbar' starts. Windows otherwise shows the icon of python.exe, which
    runs the window. Plain ctypes (IPropertyStore of the window). True when it was set."""
    if sys.platform != "win32" or not hwnd:
        return False
    import ctypes
    from ctypes import wintypes as wt

    class GUID(ctypes.Structure):
        _fields_ = [("d1", ctypes.c_ulong), ("d2", ctypes.c_ushort), ("d3", ctypes.c_ushort), ("d4", ctypes.c_ubyte * 8)]

        def __init__(self, text):
            import uuid

            u = uuid.UUID(text)
            super().__init__(u.time_low, u.time_mid, u.time_hi_version, (ctypes.c_ubyte * 8)(*u.bytes[8:]))

    class PROPERTYKEY(ctypes.Structure):
        _fields_ = [("fmtid", GUID), ("pid", wt.DWORD)]

    class PROPVARIANT(ctypes.Structure):  # only the VT_LPWSTR case
        _fields_ = [("vt", ctypes.c_ushort), ("r1", ctypes.c_ushort), ("r2", ctypes.c_ushort), ("r3", ctypes.c_ushort),
                    ("pwsz", ctypes.c_wchar_p), ("pad", ctypes.c_void_p)]

    fmt = "9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"  # System.AppUserModel.*
    values = [(5, APP_ID)]
    if icon is not None and Path(icon).exists():
        values.append((3, f"{Path(icon).resolve()},0"))  # RelaunchIconResource: the taskbar button's icon
    if relaunch is not None and Path(relaunch).exists():
        values += [(2, f'"{Path(relaunch).resolve()}"'), (4, "TADPro")]  # RelaunchCommand + its display name
    try:
        store = ctypes.c_void_p()
        iid = GUID("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99")  # IID_IPropertyStore
        shell32 = ctypes.windll.shell32
        shell32.SHGetPropertyStoreForWindow.argtypes = [wt.HWND, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
        if shell32.SHGetPropertyStoreForWindow(hwnd, ctypes.byref(iid), ctypes.byref(store)) != 0 or not store:
            return False
        vtbl = ctypes.cast(ctypes.cast(store, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        set_value = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(PROPERTYKEY),
                                       ctypes.POINTER(PROPVARIANT))(vtbl[6])
        commit = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vtbl[7])
        release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])
        ok = True
        for pid, text in values:
            key = PROPERTYKEY(GUID(fmt), pid)
            pv = PROPVARIANT(31, 0, 0, 0, text, None)  # VT_LPWSTR
            ok &= set_value(store, ctypes.byref(key), ctypes.byref(pv)) == 0
        ok &= commit(store) == 0
        release(store)
        return bool(ok)
    except Exception:  # noqa: BLE001 - only the icon
        return False


def file_trouble(e: BaseException, path: str | Path | None = None) -> tuple[str, str] | None:
    """(title, plain message) for an error Windows gave about a file or a drive, or None when it is something else.
    `path`: what was being written or read, when the error does not say it. The causes a person can do something about
    are told apart: an unplugged or a full drive was reported as 'open in Excel?' or as a code."""
    if not isinstance(e, OSError):
        return None
    name = str(e.filename or path or "")
    drive = Path(name).drive if name else ""
    where = f"drive {drive}" if drive else "drive"
    win, no = getattr(e, "winerror", None), e.errno
    gone = bool(drive) and not Path(drive + "\\").exists()
    if win in (39, 112) or no == errno.ENOSPC:
        return "The drive is full", (f"There is no space left on the {where}. Free some space there (or choose a folder "
                                     "on another drive), then try again.")
    if gone and isinstance(e, FileNotFoundError):
        return "Drive not connected", missing_path_message(name)
    if gone or win in (21, 55, 433, 1167, 1617) or no in (errno.ENODEV, errno.ENXIO):
        return "Drive not connected", (f"The {where} is not connected, or it stopped answering. Check its cable and "
                                       "plug it in again, then try again.")
    if win in (23, 483, 1117) or no == errno.EIO:
        return "Trouble with a drive", (f"The {where} reports that it cannot read or write"
                                        + (f" {Path(name).name}" if name else "") + ". Plug it in again and try once "
                                        "more; if it happens again, copy what is on it to another drive soon.")
    if win == 19 or no == errno.EROFS:
        return "Write-protected", f"The {where} is write-protected: nothing can be saved or changed on it."
    if isinstance(e, PermissionError) and not name and len(e.args) == 1 and isinstance(e.args[0], str):
        return "File in use", e.args[0]  # said by TADPro itself, with what to do
    if isinstance(e, PermissionError):
        f = Path(name) if name else None
        if f is not None and f.is_file() and not os.access(f, os.W_OK):
            return "Write-protected", (f"{f} is write-protected. Right-click it, choose Properties, clear 'Read-only', "
                                       "then try again.")
        if f is not None and f.is_dir():
            return "Not allowed there", (f"Windows does not let TADPro save files in {f}. Choose another folder (for "
                                         "example in Documents).")
        excel = " (Excel?)" if f is None or f.suffix.lower() in (".xlsx", ".xlsm", ".csv") else ""
        return "File in use", (f"{name or 'The file'} is open in another program{excel}: save and close it there, then "
                               "try again.")
    if isinstance(e, FileNotFoundError):
        return "Not found", missing_path_message(name) if name else str(e)
    return None


def plainly(e: BaseException, path: str | Path | None = None) -> str:
    """Any error in one plain sentence (file_trouble), else its own words."""
    known = file_trouble(e, path)
    return known[1] if known else str(e) or type(e).__name__


def missing_path_message(p: str) -> str:
    drive = Path(p).drive
    msg = f"This does not exist:\n{p}"
    if drive and not Path(drive + "\\").exists():
        msg += (f"\n\nThe drive {drive} is not connected. If the videos are on an external drive (e.g. the "
                "external drive), plug it in and try again.")
    return msg


# ============================================================================ models and settings of a run
def lab_protocol():
    """The lab's standard settings (15-min quadrant test, video 1:00-16:00)."""
    from importlib import resources

    from .config import AnalysisParams

    p = resources.files("tadpole_behavior").joinpath("presets/quadrant_roi_15min.yaml")
    return AnalysisParams.load(str(p))


def model_options() -> list[str]:
    """Tracking-model choices: 'automatic (best for each test)' when recommended_model.txt names a
    model per test, then every installed model that is not retired (a 'retired:' line there)."""
    return ([ops.AUTO_MODEL] if ops.model_per_test() else []) + ops.usable_models()


def default_model_choice() -> str:
    """The Analyze videos model when nothing else was chosen: 'automatic (best for each test)' when
    recommended_model.txt names a model per test, else the default model ('' = none installed)."""
    return ops.AUTO_MODEL if ops.model_per_test() else (ops.recommended_model() or "")


def is_tracking_step(title: str) -> bool:
    """True for a job step that tracks a video ('[2/5] Tracking X.mp4', maybe '(model m)'), False for the
    steps around it ('[2/5] X.mp4: saving', '...: already tracked, skipped'). The progress bar advances
    on tracking steps only: the saving step names the same video and would count it twice."""
    return (re.match(r"^\[\d+/\d+\] Tracking ", title) is not None
            and re.search(r": (saving|already tracked, skipped)$", title) is None)


# ============================================================================ results tables
def table_sort_key(v) -> tuple:
    """Sort key for a table cell: numbers by value, then text (dates, names) alphabetically, ignoring case."""
    s = str(v).strip()
    try:
        return (0, float(s), "")
    except ValueError:
        return (1, 0.0, s.lower())


def sort_table_rows(rows: list[tuple], descending: bool = False, then=None) -> list:
    """[(cell value, row id)] -> row ids sorted by the value (table_sort_key); empty cells always last. then: row id
    -> a key for rows with the same value, kept in both directions (e.g. a tadpole's tests in the order they were
    made, pre before post, whichever way the tadpole numbers run)."""
    filled = [(v, k) for v, k in rows if str(v).strip() != ""]
    blank = [k for v, k in rows if str(v).strip() == ""]
    if then is not None:
        filled.sort(key=lambda t: then(t[1]))
        blank.sort(key=then)
    filled.sort(key=lambda t: table_sort_key(t[0]), reverse=descending)  # a stable sort: ties keep that order
    return [k for _, k in filled] + blank


def made_order(df):
    """Row key -> (recording date, before/after a drug, trial number, name): rows with the same value in a sorted
    column follow the order the tests were made in (e.g. sorted by tadpole: tad376 pre-pCPA, then post-pCPA; by
    name alone 'post' would come first). None for an empty table."""
    import numpy as np
    import pandas as pd

    if df is None or not len(df):
        return None
    d = df
    when = pd.to_datetime(d.get("recorded", pd.Series(pd.NaT, index=d.index)), errors="coerce")
    phase = d.get("drug_phase", pd.Series("", index=d.index)).fillna("").astype(str).str.lower()
    no = pd.to_numeric(d.get("trial_no", pd.Series(np.nan, index=d.index)), errors="coerce")
    keys = {k: (w.value if pd.notna(w) else np.iinfo(np.int64).max, {"before": 0, "after": 2}.get(p, 1),
                n if np.isfinite(n) else 0.0, str(t))
            for k, w, p, n, t in zip(d["key"], when, phase, no, d["trial"])}
    last = (np.iinfo(np.int64).max, 9, 0.0, "")
    return lambda k: keys.get(k, last)


def add_to_database(results: Path, db_dir: Path | None, log) -> None:
    """Add a results folder's trials to the results database; never fails the analysis."""
    try:
        from .database import add_results

        add_results(results, db_dir, log)
    except Exception as e:  # noqa: BLE001
        log(f"Could not add the trials to the results database ({e}). Add them yourself: Results database, 'Add a "
            "results folder'.")
    try:  # the run's notes.js: notes typed earlier for these trials show on the new pages
        from . import trial_notes

        trial_notes.sync(db_dir, keys=[], runs=[results])
    except Exception as e:  # noqa: BLE001
        log(f"Could not bring the notes up to date ({e}).")
    try:
        runs.results_index(Path(results).parent)  # 'Results - start here.html' lists every run folder
    except OSError:
        pass


def last_run_note(summary) -> str:
    """For 'About this run.txt': how the last analysis of a run folder ended (pipeline.analyze_batch attrs)."""
    a = getattr(summary, "attrs", {}) or {}
    if a.get("stopped"):
        return (f"stopped after {a.get('n_analysed', 0)} of {a.get('n_trials', 0)} trials; the others keep their "
                "earlier results")
    return "complete"


def not_started(run: Path):
    """An empty summary for a run folder the analysis did not reach because it was stopped."""
    import pandas as pd

    from .pipeline import collect_inputs, group_trials

    s = pd.DataFrame()
    s.attrs.update(stopped=True, n_analysed=0,
                   n_trials=len(group_trials(collect_inputs([str(run / runs.TRACKING)]))))
    return s


# ============================================================================ how far a long job is
def speed(kind: str, usual: float) -> float:
    """How long this kind of work takes on this computer (seconds per frame, GB or trial), learned from the runs
    before (learn_speeds); `usual` until there is one."""
    try:
        return float(load_settings().get("speeds", {}).get(kind) or usual)
    except (AttributeError, TypeError, ValueError):
        return usual


def learn_speeds(seen: dict[str, list[float]]) -> None:
    """Remember how long each kind of work took in this run: {kind: [seconds per frame / GB / trial, ...]}."""
    new = {k: sorted(v)[len(v) // 2] for k, v in seen.items() if v}
    if new:
        old = load_settings().get("speeds")
        old = old if isinstance(old, dict) else {}
        save_setting("speeds", {**old, **{k: round((v + old[k]) / 2 if k in old else v, 6) for k, v in new.items()}})


_drives: dict[str, tuple[float, float]] = {}  # drive: (seconds per GB to read, when it was measured)


def read_speed(video: Path) -> float:
    """Seconds per GB to read from the drive a large video is on, measured on a bit of it (0 = not known): 8 to 14 for
    the lab's external hard drives, so there it is the drive that says how long looking through a video takes."""
    drive = Path(video).anchor.lower()
    if drive not in _drives or time.monotonic() - _drives[drive][1] > 900:
        took = 0.0
        try:
            with open(video, "rb", buffering=0) as f:
                size = f.seek(0, 2)
                if size > 5e8:
                    f.seek(int(size * random.uniform(0.2, 0.5)))  # not what was read a moment ago
                    f.read(1 << 20)  # (wakes a sleeping drive)
                    f.seek(int(size * random.uniform(0.5, 0.8)))
                    t = time.monotonic()
                    got = sum(len(f.read(1 << 22)) for _ in range(12))
                    took = (time.monotonic() - t) / (got / 1e9)
        except (OSError, ZeroDivisionError):
            pass
        _drives[drive] = (took, time.monotonic())
    return _drives[drive][0]


def time_text(seconds: float) -> str:
    """'less than a minute', '7 min', '1 h 5 min'."""
    if seconds < 50:
        return "less than a minute"
    m = max(1, round(seconds / 60))
    if m >= 60:
        m = 5 * round(m / 5)
        return f"{m // 60} h" + (f" {m % 60} min" if m % 60 else "")
    return f"{m} min"


def left_text(seconds: float) -> str:
    """'About 1 h 5 min left, done at about 5:25 PM'."""
    from datetime import datetime, timedelta

    if seconds < 50:
        return "Less than a minute left"
    end = datetime.now() + timedelta(seconds=seconds)
    step = 5 if seconds >= 600 else 1
    end += timedelta(minutes=(-end.minute) % step)
    return f"About {time_text(seconds)} left, done at about {end:%I:%M %p}".replace("at about 0", "at about ")


class Progress:
    """How far a long job is and how long it still takes: one row per video, one bar for all of it, the time left.

    work = {(kind, row): usual seconds} is everything there is to do, e.g. ('track', 'tad1'); row None: not for one
    video. at() says how far one piece of it is. What is left counts with the real speed of its kind so far, so the
    time is right even when this computer is slower or faster than usual. A kind that cannot say how far it is
    (`timed`) fills up as its usual time passes. The bar is the share of the whole time and never goes back.
    tick(): called every second, before the page is told. report: see webapp.Job.report."""

    def __init__(self, report, work: dict, timed: tuple = (), tick=None):
        self.report, self.work, self.timed, self.tick = report, dict(work), timed, tick
        self.share = dict.fromkeys(self.work, 0.0)
        self.began: dict = {}
        self.ended: dict = {}
        self.shown, self.rows = 0.0, {}
        self.lock = threading.RLock()
        self.over = threading.Event()

    def __enter__(self):
        def run():
            while not self.over.wait(1.0):
                try:
                    if self.tick is not None:
                        self.tick()
                    self.show()
                except Exception as e:  # noqa: BLE001 - a slip here must not leave the page without news
                    print(f"progress: {e}", file=sys.stderr)

        threading.Thread(target=run, daemon=True).start()
        self.show()
        return self

    def __exit__(self, *a) -> None:
        self.over.set()

    def at(self, kind: str, row, share: float = 0.0) -> None:
        """This piece of work has begun and is `share` done (1 = finished)."""
        k = (kind, row)
        with self.lock:
            if k in self.work:
                now = time.monotonic()
                self.began.setdefault(k, now)
                self.share[k] = max(self.share[k], min(1.0, float(share)))
                if share >= 1:
                    self.ended.setdefault(k, now)
        if share >= 1:
            self.show()

    def drop(self, row) -> None:
        """No more work for this video: it failed, or was left out."""
        with self.lock:
            for k in [k for k in self.work if k[1] == row and self.share[k] < 1]:
                del self.work[k], self.share[k]
                self.began.pop(k, None)

    def seconds(self, kind: str, row) -> float | None:
        """How long a finished piece of work took."""
        k = (kind, row)
        return self.ended[k] - self.began[k] if k in self.ended else None

    def _pace(self, kind: str, now: float) -> float:
        """Real time / usual time of this kind of work so far (starts at 1; the first moments count little)."""
        mine = [k for k in self.work if k[0] == kind]
        real = usual = 0.0
        for k in mine:
            if k in self.began and (k in self.ended or (kind not in self.timed and self.share[k] > 0.02)):
                real += self.ended.get(k, now) - self.began[k]
                usual += self.work[k] * self.share[k]
        some = 0.2 * sum(self.work[k] for k in mine) / len(mine)
        return (real + some) / (usual + some) if usual + some > 0 else 1.0

    def show(self) -> None:
        with self.lock:
            now = time.monotonic()
            pace = {kind: self._pace(kind, now) for kind in {k[0] for k in self.work}}
            done, left, rows, moved = 0.0, 0.0, {}, []
            for (kind, row), usual in self.work.items():
                t = max(1e-6, usual * pace[kind])
                k = (kind, row)
                if kind in self.timed and k in self.began and self.share[k] < 1:
                    self.share[k] = max(self.share[k], min(0.95, (now - self.began[k]) / t))
                done, left = done + t * self.share[k], left + t * (1 - self.share[k])
                if row is not None:
                    d, whole = rows.get(row, (0.0, 0.0))
                    rows[row] = d + t * self.share[k], whole + t
            if done + left > 0:
                self.shown = max(self.shown, min(0.999, done / (done + left)))
            for row, (d, whole) in rows.items():
                f = max(self.rows.get(row, 0.0), d / whole)
                if row not in self.rows or f - self.rows[row] >= 0.002 or f >= 1 > self.rows[row]:
                    self.rows[row] = f
                    moved.append((row, round(f, 4)))
            fraction = self.shown
        for row, f in moved:
            self.report(item=(row, {"fraction": f}))
        self.report(fraction=fraction, left=left_text(left))


# ============================================================================ analyze videos
@dataclass
class AnalysisPlan:
    """What 'Analyze videos' will do, worked out before it starts (plan_analysis)."""
    src: str
    dest: Path
    diam: float
    model: str
    vids: list[Path]
    todo: list[Path]
    frames_each: dict = field(default_factory=dict)
    left_out: list[Path] = field(default_factory=list)  # camera pieces: their joined video is among the videos
    lone: list[Path] = field(default_factory=list)  # those of them with no joined video there (without_joined_pieces)

    @property
    def minutes(self) -> float:
        return sum(self.frames_each.values()) * speed("track", 1 / ops.TRACK_FPS) / 60 if self.todo else 0.0

    def question(self) -> str | None:
        """The 'this will take a while' question for long runs (more than 30 min of tracking), or for a camera piece
        left out that may be a test of its own, else None."""
        m = self.minutes
        if m <= 30:
            return self._pieces_note("") + "\n\nStart with the others?" if self.lone else None
        n, done = len(self.todo), len(self.vids) - len(self.todo)
        return (f"{n} video{'s' * (n != 1)} to track" + (f" ({done} done already)" if done else "")
                + f": about {time_text(60 * m)} on this computer." + self._pieces_note(" ")
                + " You can keep using the computer, but leave this app open and the video drive connected. Start now?")

    def _pieces_note(self, before: str) -> str:
        n, k = len(self.left_out) - len(self.lone), len(self.lone)
        text = (f"{n} camera piece{'s are' if n > 1 else ' is'} left out, because the joined videos are in the same "
                "folder." if n else "")
        if k:
            text += (" " if text else "") + (
                f"{', '.join(p.name for p in self.lone)} {'are' if k > 1 else 'is'} left out too: a camera piece on its "
                "own, beside joined videos, usually was a false start. If it is a whole test, give it a name such as "
                "tad9_LvD_12-23-24 and it is analyzed.")
        return before + text if text else ""

    def start_note(self) -> str:
        return (f"{_n(len(self.vids), 'video')} from {self.src}\nResults: one run folder per test in {self.dest}\n"
                f"Tracking model: {self.model}. Settings: the lab protocol (video 1:00 to 16:00), dish {self.diam:g} mm."
                + self._pieces_note("\n"))


def destination(out: str) -> Path:
    """Where run folders go: the chosen folder, else the project's results folder."""
    return Path(out.strip()) if out and out.strip() else ops.default_destination()


def check_destination(dest: Path, need_mb: float = 500, src: str | None = None) -> None:
    """UserError when results cannot be written to dest: a missing drive, a file, the videos' own folder (never
    written to), no permission, a full disk. Writes (and removes) one empty test file in the nearest folder
    that exists; creates nothing else."""
    import shutil
    import tempfile

    if src:
        vdir = Path(src) if Path(src).is_dir() else Path(src).parent
        try:  # (TADPro's own results folder is fine also when the video lies on the Desktop, above TADPro's folder)
            inside = (dest.resolve().is_relative_to(vdir.resolve())
                      and not dest.resolve().is_relative_to(ops.default_destination().resolve()))
        except OSError:
            inside = False
        if inside:
            raise UserError("Results folder", f"Results do not go into the videos' own folder:\n{dest}\n\nVideo "
                            "folders stay untouched. Choose another results folder, or 'Use the default'.")

    drive = dest.drive
    if drive and not Path(drive + "\\").exists():
        raise UserError("Results folder not reachable", f"The results folder is on drive {drive}, which is not "
                        f"connected:\n{dest}\n\nPlug the drive in, or choose another results folder.")
    if dest.exists() and not dest.is_dir():
        raise UserError("Results folder", f"This is a file, not a folder:\n{dest}\n\nChoose a folder for the results.")
    base = dest
    while not base.exists() and base.parent != base:
        base = base.parent
    try:
        with tempfile.TemporaryFile(dir=base):
            pass
    except OSError:
        raise UserError("Cannot write there", f"TADPro is not allowed to save files in:\n{base}\n\n"
                        "Choose another results folder (for example in Documents or on the data drive).") from None
    free_mb = shutil.disk_usage(base).free / 1e6
    if free_mb < need_mb:
        raise UserError("Disk almost full", f"Only {free_mb:.0f} MB free on {drive or base}. Free some space (at "
                        f"least {need_mb:.0f} MB) or choose a results folder on another drive.")


def legacy_tracking(src: str) -> list[Path]:
    """Where the app put the tracking before run folders (so it is not repeated)."""
    return [ops.default_results_dir(src) / "tracking"] if src else []


def where_note(src: str, out: str, short: bool = False) -> str:
    """Where the results will be, in words. short: without the folder (the page shows it just above)."""
    dest = destination(out)
    if src.strip():
        name = runs.run_name("<test>", runs.label_for(src.strip()))
        if short:
            return f"In a new folder there: \"{name}\" (<test> = LvD or GvL, recognized from each video's dish)."
        return (f"Results go into a new folder in {dest}:  \"{name}\"  (<test> = LvD or GvL, recognized from each "
                "video's dish).")
    if short:
        return "One folder per run there, named by date, test and videos."
    return f"Results go into {dest}, one folder per run named by date, test and videos."


def list_run_folders(out: str, made: list[Path] = ()) -> list[tuple[str, Path]]:
    """(name to show, folder) for each run folder in the destination; runs made in this session first."""
    dest = destination(out)
    found = list(made) + [r for r in runs.list_runs(dest) if r not in made]
    if runs.is_results_folder(dest):
        found.append(dest)
    return [(r.name if r != dest else f"{r.name}  (results in this folder itself)", r) for r in found]


def plan_analysis(src: str, out: str, diam_text: str, model: str, only: list | None = None) -> AnalysisPlan:
    """The checks before 'Analyze videos' (UserError when something is missing) and what it will do. only: just these
    videos of the folder src (the ones that were joined just now)."""
    src = (src or "").strip()
    if not src:
        raise UserError("No videos chosen", "Choose a video file or a folder of videos first.")
    if not Path(src).exists():
        raise UserError("Videos not found", missing_path_message(src))
    vids = ops.list_videos(src)
    if only:
        chosen = {str(Path(p)).lower() for p in only}
        vids = [v for v in vids if str(v).lower() in chosen]
    if not vids:
        raise UserError("No videos found", f"No video files (.mp4, .avi, .mov, .mkv, .m4v) in:\n{src}")
    try:
        diam = float(str(diam_text).replace(",", "."))
        if not 20 <= diam <= 400:
            raise ValueError
    except ValueError:
        raise UserError("Dish diameter", "Enter the dish's inside diameter in millimeters, e.g. 138.") from None
    if not model:
        raise UserError("No tracking model", "No tracking model is installed yet. If you have one (a .model.zip file, usually in "
                        "the shared_models folder of the project folder), click 'Import a tracking model' on the Home "
                        "page. If not, train one first: Help, 'Train a tracking model'.")
    if not ops.find_sleap().sleap_track:
        raise UserError("SLEAP missing", "The tracking program (SLEAP) was not found on this computer. Double-click "
                        "\"Set up this computer.bat\" in the project folder, then start TADPro again.")
    dest = destination(out)
    check_destination(dest, src=src)
    vids, pieces = without_joined_pieces(vids)
    legacy = legacy_tracking(src)
    todo = [v for v in vids if runs.find_tracked(v, dest, legacy, model=by_name(model)) is None]
    return AnalysisPlan(src, dest, diam, model, vids, todo, {v: ops.count_frames([v]) for v in todo}, list(pieces),
                        [p for p, joined in pieces.items() if not joined])


def close_first(run: Path) -> None:
    """Said before the work begins, not after an hour of it: files of this run folder that are open in Excel."""
    open_now = runs.files_in_use(run)
    if open_now:
        raise UserError("Close these files first", f"{' and '.join(open_now)} of\n{run}\n"
                        f"{'are' if len(open_now) > 1 else 'is'} open in another program (Excel?). Save and close "
                        f"{'them' if len(open_now) > 1 else 'it'} there, then start again.")


def by_name(model: str) -> str | None:
    """The model when it was chosen by its name; None for 'automatic', which also takes earlier trackings."""
    return None if model == ops.AUTO_MODEL else model


def models_used(summary: pd.DataFrame, test: str | None, log) -> str:
    """'tadpole_v3' or 'tadpole_v3 (4), tadpole_v1 (2)': what the analyzed trials were tracked with. Says so when that
    is not the model in use for this test (an earlier tracking was taken over)."""
    if "tracking_model" not in summary:
        return ""
    used = summary["tracking_model"].dropna().astype(str)
    used = used[used != ""].value_counts()
    now = ops.model_per_test().get(test or "")
    for m, n in used.items():
        if now and m != now:
            log(f"NOTE: {_n(n, 'trial')} {'uses' if n == 1 else 'use'} an earlier tracking made with {m}; for this test {now} is in use now. To track "
                f"them again, choose {now} by its name (Analyze videos, More options, Tracking model).")
    return ", ".join(f"{m} ({n})" if len(used) > 1 else m for m, n in used.items())


def without_joined_pieces(vids: list[Path]) -> tuple[list[Path], dict[Path, bool]]:
    """(the videos, {camera piece left out of them: is its joined video there?}): a recording's pieces when their
    joined video is in the same folder, so no tadpole is analyzed twice; and beside joined videos a single piece, which
    is hardly ever a whole test (AnalysisPlan says so before it starts)."""
    from .joining import GOPRO, find_recordings, joined_video

    pieces: dict[Path, bool] = {}
    for folder in {v.parent for v in vids if GOPRO.match(v.stem)}:
        recs = find_recordings(folder, with_probe=False)
        if any(not GOPRO.match(v.stem) for v in vids if v.parent == folder):
            whole = {p for r in recs for p in r.parts}
            pieces.update((v, False) for v in vids if v.parent == folder and GOPRO.match(v.stem) and v not in whole)
        for rec in recs:
            if all(GOPRO.match(p.stem) and p in vids for p in rec.parts):
                whole, _ = joined_video(rec, (folder,), only_here=True)
                if whole is not None:
                    pieces.update(dict.fromkeys(rec.parts, True))
    return [v for v in vids if v not in pieces], dict(sorted(pieces.items()))


LOAD_S = 25.0  # of each video's tracking: loading the model and saving, without a word from the tracker
STEPS = ("Look at each dish", "Find the tadpole", "Measure the behavior")


def trials_of(vids: list[Path]) -> dict[str, list[Path]]:
    """{trial: its videos}: a recording still in camera pieces is one trial, like the analysis names it (GH2165)."""
    from .pipeline import group_trials

    file_of = {v.with_name(v.stem): v for v in vids}
    out = {name: [file_of[f] for f in files] for name, files in group_trials(list(file_of))}
    for v in vids:  # the same name twice (tad1.mp4 and tad1.mov)
        if not any(v in x for x in out.values()):
            out[v.name] = [v]
    return out


def result_line(row: dict, warn: str, page: Path) -> dict:
    """What a finished trial's row on the page says: its PI and preference, whether something is to be checked, and
    its report page."""
    from .profiles import preference_class

    if str(row.get("status", "ok")) != "ok":
        return {"state": "fail", "text": "Not measured: " + str(row.get("status")).replace("error: ", ""), "fraction": 1}
    pi, test = row.get("roi_frac_time"), str(row.get("detected_test") or "")
    known = isinstance(pi, (int, float)) and pi == pi
    return {"state": "done", "fraction": 1, "test": test or None, "warn": warn, "page": str(page) if page.exists() else "",
            "text": f"PI {pi:.3f}" if known else "Done", "pref": preference_class(pi, test) if known else ""}


def measured_rows(prog: Progress, report, rows: dict[str, str], times: dict[str, list[float]]):
    """on_trial(run folder, ...) for pipeline.analyze_batch: shows each trial's row while it is measured and its
    result after. rows: {trial or camera name: its row on the page}; times: gets the seconds each trial took."""
    from .results_book import trial_checks

    n = {"at": 0}

    def on_trial(run: Path, name: str, camera: str | None, result=None) -> None:
        import pandas as pd

        key = rows.get(name) or rows.get(camera or "") or name
        if result is None:
            n["at"] += 1
            prog.at("measure", key)
            report(status=f"Measuring {name}" + (f" ({n['at']} of {len(rows)})" if 1 < len(rows) >= n["at"] else ""),
                   item=(key, {"name": name, "state": "work", "text": "Measuring the behavior"}))
            return
        prog.at("measure", key, 1)
        took = prog.seconds("measure", key)
        if took and took > 10 and str(result.get("status")) == "ok":
            times.setdefault("measure_" + str(result.get("detected_test") or "x"), []).append(took)
        page = runs.trial_dir(run, name) / f"{name}.report.html"
        report(item=(key, {"name": name, **result_line(result, trial_checks(pd.Series(result)), page)}))

    return on_trial


def analyze_videos(plan: AnalysisPlan, db_dir: Path | None, log, stop: threading.Event, report) -> list:
    """Track and measure the plan's videos: one run folder per test (runs.py), the trials added to the results
    database. report(...) follows it (Progress, webapp.Job.report): a sentence, the bar, the time left, and one row
    per video. Returns [(run folder, summary)]."""
    from .assays import ASSAYS
    from .pipeline import analyze_batch

    params = lab_protocol()
    params.arena_diameter_mm = plan.diam
    src, dest, model, vids = plan.src, plan.dest, plan.model, plan.vids
    label, legacy = runs.label_for(src), legacy_tracking(src)
    trials = trials_of(vids)
    row_of = {v: name for name, vs in trials.items() for v in vs}

    def short_of(test: str | None) -> str:
        return ASSAYS[test].short if test in ASSAYS else "Other"

    per_frame = speed("track", 1 / ops.TRACK_FPS)
    need = {v: LOAD_S + plan.frames_each.get(v, 0) * per_frame for v in plan.todo}  # seconds of tracking
    work: dict = {("look", None): 1.0 * len(vids)}
    for name, vs in trials.items():
        if any(v in need for v in vs):
            work["track", name] = sum(need.get(v, 0.0) for v in vs)
        work["measure", name] = 45.0
        report(item=(name, {"name": name, "state": "wait", "text": "Waiting", "fraction": 0}))
    # The tracker says how many frames it has done about every 2 s, after loading the model. When it says nothing for
    # 10 s, the time that passed stands in for it.
    now_at = {"video": None, "t0": 0.0, "done": 0, "said": 0.0, "first": None, "rate": 1 / per_frame}
    times: dict[str, list[float]] = {"track": []}
    begun: dict[str, bool] = {}  # the trials in the order they are tracked (one test after the other)

    def track_share() -> None:
        v, now = now_at["video"], time.monotonic()
        if v is None:
            return
        frames, done = plan.frames_each.get(v, 0), now_at["done"]
        if not done:
            spent = min(LOAD_S * 0.8, now - now_at["t0"])
        else:
            if now - now_at["said"] > 10:
                done = min(frames * 0.98, done + (now - now_at["said"]) * now_at["rate"])
            spent = LOAD_S * 0.8 + done * per_frame
        before = sum(need.get(x, 0.0) for x in trials[row_of[v]][:trials[row_of[v]].index(v)])
        prog.at("track", row_of[v], min(0.999, (before + spent) / max(1e-6, work["track", row_of[v]])))

    def on_progress(done: int, total: int) -> None:
        now = time.monotonic()
        if done > 0:  # the speed counts from the first word on (not the loading of the model)
            if now_at["first"] is None:
                now_at["first"] = (now, done)
            elif now - now_at["first"][0] > 1 and done > now_at["first"][1]:
                now_at["rate"] = (done - now_at["first"][1]) / (now - now_at["first"][0])
        now_at.update(done=done, said=now)

    def tracked(next_video: Path | None) -> None:
        """The video before this one is finished; the next one begins (None: that was the last)."""
        v = now_at["video"]
        if v in need:
            took, frames = time.monotonic() - now_at["t0"], plan.frames_each.get(v, 0)
            if frames > 20000:  # a whole recording, not a test clip
                times["track"].append((took - LOAD_S) / frames)
            row = row_of[v]
            if next_video is None or row_of[next_video] != row:
                prog.at("track", row, 1)
                report(item=(row, {"state": "wait", "text": "Tadpole found, waits to be measured"}))
        now_at.update(video=next_video if next_video in need else None, t0=time.monotonic(), done=0, said=0.0, first=None)
        if next_video in need:
            row = row_of[next_video]
            begun[row] = True
            n = sum(any(x in need for x in vs) for vs in trials.values())
            report(status=f"Finding the tadpole in {row}" + (f" (video {len(begun)} of {n})" if n > 1 else ""),
                   item=(row, {"state": "work", "text": "Finding the tadpole"}))
            prog.at("track", row)

    with Progress(report, work, timed=("measure",), tick=track_share) as prog:
        report(status="Looking at each video's dish to tell the test (light/dark or green/light)", steps=list(STEPS), step=0)
        looked = []

        def found(v: Path, test: str | None) -> None:
            looked.append(v)
            prog.at("look", None, len(looked) / len(vids))
            report(item=(row_of[v], {"test": short_of(test)}))

        prog.at("look", None)
        tests = ops.video_tests(vids, log, found=found, stop=stop)
        groups: dict[str, list[Path]] = {}
        key_of: dict[str, str | None] = {}
        for v in vids:
            t = tests.get(v)
            groups.setdefault(short_of(t), []).append(v)
            key_of[short_of(t)] = t
            if v == trials[row_of[v]][0]:
                usual = speed("measure_" + short_of(t), 50.0 if t == "green_light" else 40.0)
                prog.work["measure", row_of[v]] = usual
        made, job = [], ops.Job()
        for short, gv in groups.items():
            # a same-day folder made for videos from elsewhere (another '100GOPRO' card) gets ' (2)', ...
            # ... and so does one for the same card reader path but a same-named video of another size
            run = runs.run_folder_for(dest, short, label, src, videos=gv)
            close_first(run)
            tdir = run / runs.TRACKING
            tdir.mkdir(parents=True, exist_ok=True)
            runs.write_run_info(run, {"test": short, "source": src})  # recorded now, before the tracking
            for v in gv:
                runs.take_over(v, run, dest, legacy, log, by_name(model))
            runs.add_fingerprints(run, gv)  # each video's name and size, recorded before tracking too
            # each video's test, so the automatic model choice does not look at the videos again
            cache = tdir / "tests.json"
            try:
                known = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
            except (OSError, ValueError):
                known = {}
            known.update({str(Path(v).resolve()): tests.get(v) for v in gv})
            cache.write_text(json.dumps(known, indent=1), encoding="utf-8")
            j, _ = ops.track_job(gv, model, tdir, skip_existing=True, log=log)
            job.steps += j.steps
            made.append((run, short, key_of[short], gv))
        if len(made) > 1:
            log("These videos show " + " and ".join(sh for _, sh, _, _ in made) + ": one run folder for each test.")
        for name, vs in trials.items():
            if not any(v in need for v in vs):
                report(item=(name, {"text": "Tadpole found before, waits to be measured"}))
        if need:
            report(step=1)

        def tlog(line):  # follow the tracking steps
            s = str(line)
            title = s.split(": ", 1)[-1]
            if s.startswith("\n=== Step ") and is_tracking_step(title):  # (not its "saving" step, which names it again)
                name = re.sub(r"^\[\d+/\d+\] Tracking | \(model [^()]*\)$", "", title)
                tracked(next((v for v in vids if v.name == name), None))
            log(s)

        ok = ops.run_job(job, tlog, stop, progress=on_progress)
        if ok:
            tracked(None)
            for name in trials:  # also those whose tracking was found in an earlier run after all
                prog.at("track", name, 1)
        for run, _, _, gv in made:  # note which video each new tracking file was made from (its size)
            for v in gv:
                pred = run / runs.TRACKING / f"{Path(v).stem}.predictions.slp"
                if pred.exists() and not Path(str(pred) + runs.SOURCE_SUFFIX).exists():
                    runs.record_source(pred, v)
        if not ok and stop.is_set():
            raise UserError("Stopped", "Stopped. Videos that were finished are kept: analyze the same videos again to "
                            "continue where it stopped.")
        lost = {row_of[v] for v in job.failed}  # a recording in pieces without one of them is not a whole test
        for name in lost:
            report(item=(name, {"state": "fail", "text": "Finding the tadpole failed: the video may be damaged or cut "
                                "off (the red lines in the full messages say more)", "fraction": 1}))
            prog.drop(name)
        if not ok and (not job.went_through or len(lost) == len(trials)):
            raise UserError("Tracking did not finish", "Finding the tadpole failed (the red lines in the full messages "
                            "say why). Videos that were finished are kept: analyze the same videos again to continue.")
        now_at["video"] = None
        report(step=2)
        rows = {name: name for name in trials}
        on_trial = measured_rows(prog, report, rows, times)
        out = []
        for run, short, key, gv in made:
            if stop.is_set():  # stopped before this test's run: it keeps what it had
                out.append((run, not_started(run)))
                continue
            here = {row_of[v] for v in gv}
            runs.merge_decisions(run, dest, log)
            summary = analyze_batch([str(run / runs.TRACKING)], run, params, log=log, should_stop=stop.is_set,
                                    trial_subdir=runs.TRIALS, on_trial=partial(on_trial, run),
                                    only=here - lost if here & lost else None)
            summary.attrs["untracked"] = sorted(here & lost)
            runs.write_run_info(run, {"test": short, "test_name": ASSAYS[key].name if key in ASSAYS else
                                      "not recognized", "source": src, "videos": [str(v) for v in gv],
                                      "model": model, "tracked_with": models_used(summary, key, log),
                                      "settings": "lab protocol (video 1:00 to 16:00)",
                                      "dish_mm": plan.diam, "last_run": last_run_note(summary)})
            report(status="Adding the results to the database")
            add_to_database(run, db_dir, log)
            out.append((run, summary))
    learn_speeds(times)
    return out


def reanalysis_plan(run: Path) -> dict:
    """Before a run is measured again with the decisions: which tadpoles have new ones, and about how long it takes
    for those and for all of them."""
    from .review import new_decisions

    changed, everyone = new_decisions(run, runs.TRIALS)
    each = speed("measure_" + str(runs.read_run_info(run).get("test") or "x"), 45.0)
    took = {k: time_text(each * max(1, len(v))) for k, v in (("time_changed", changed), ("time_all", everyone))}
    return {"changed": changed, "n": len(everyone),
            **{k: t if t.startswith("less") else f"about {t}" for k, t in took.items()}}


def reanalyse_run(run: Path, diam_fallback: str, db_dir: Path | None, log, stop: threading.Event,
                  report=lambda **k: None, only: list[str] | None = None) -> list:
    """Measure a run folder again (after decisions on unsure times); the tracking is not repeated. only: just these
    trials, the others keep their results."""
    from .pipeline import analyze_batch, collect_inputs, group_trials

    close_first(run)
    info = runs.read_run_info(run)
    params = lab_protocol()
    try:
        params.arena_diameter_mm = float(info.get("dish_mm") or str(diam_fallback).replace(",", ".") or 138)
    except ValueError:
        params.arena_diameter_mm = 138.0
    sub = runs.TRIALS if (info or (run / runs.TRIALS).is_dir()) else None
    rows = {name: name for name, _ in group_trials(collect_inputs([str(run / runs.TRACKING)]))}
    if only is not None:
        rows = {name: name for name in only}
    usual = speed("measure_" + str(info.get("test") or "x"), 45.0)
    for name in rows:
        report(item=(name, {"name": name, "state": "wait", "text": "Waiting", "fraction": 0, "test": info.get("test")}))
    with Progress(report, {("measure", name): usual for name in rows}, timed=("measure",)) as prog:
        s = analyze_batch([str(run / runs.TRACKING)], run, params, log=log, should_stop=stop.is_set, trial_subdir=sub,
                          on_trial=partial(measured_rows(prog, report, rows, {}), run),
                          only=set(only) if only is not None else None)
        s.attrs["only"] = only is not None
        if info:
            runs.write_run_info(run, {"last_run": last_run_note(s)})
        add_to_database(run, db_dir, log)
    return [(run, s)]


def result_note(result: list) -> tuple[str, list[Path], bool]:
    """After analyze_videos / reanalyse_run: (the sentence to show, the run folders, stopped early?)."""
    from .results_book import trial_checks

    made = [r for r, _ in result]
    n = n_ok = n_check = 0
    for _, summary in result:
        n += len(summary)
        if len(summary):
            n_ok += int((summary["status"] == "ok").sum())
            n_check += sum(1 for _, r in summary.iterrows() if r["status"] == "ok" and trial_checks(r))
    stopped = any(s.attrs.get("stopped") for _, s in result)
    lost = [t for _, s in result for t in s.attrs.get("untracked", [])]
    if lost:
        n += sum(1 for _, s in result for t in s.attrs.get("untracked", []) if t not in set(s.get("trial", [])))
    if stopped:  # pipeline.analyze_batch: the trials not reached keep their earlier results
        k = sum(int(s.attrs.get("n_analysed", 0)) for _, s in result)
        n_all = sum(int(s.attrs.get("n_trials", len(s))) for _, s in result)
        new = sum(int(s["status"].astype(str).str.startswith("not analy").sum()) for _, s in result if "status" in s)
        rest = ("the others are not measured yet" if new >= n_all - k else "the others keep their earlier results" if not new
                else f"{_n(new, 'other')} {'is' if new == 1 else 'are'} not measured yet, the rest keep their earlier results")
        return (f"Stopped: {k} of {n_all} trials analyzed; {rest}. Results: "
                + ", ".join(r.name for r in made) + ".", made, True)
    if result and all(len(s) and s.attrs.get("n_analysed") == 0 for _, s in result):  # no tracking files in the folder
        return ("Nothing was measured: no tracking files were found. The earlier results stay as they are. Results: "
                + ", ".join(r.name for r in made) + ".", made, False)
    if all(s.attrs.get("only") for _, s in result) and n_ok:
        k = sum(int(s.attrs.get("n_analysed", 0)) for _, s in result)
        note = f"Done: {_n(k, 'tadpole')} measured again with your decisions"
        if n > k:
            note += "; the other one keeps its results" if n - k == 1 else f"; the other {n - k} keep their results"
        note += f". {n - n_ok} could not be measured" if n_ok < n else ""
    elif n_ok:
        note = "Done: " + (_n(n, "trial") if n_ok == n else f"{n_ok} of {n} trials") + " analyzed"
        note += f", {n_check} to check (yellow on the results page)" if n_check else ""
        note += f". {n - n_ok} could not be measured" if n_ok < n else ""
        note += f" (the tadpole could not be found in {', '.join(lost)})" if lost else ""
    else:
        note = "The trial could not be measured" if n == 1 else f"None of the {n} trials could be measured"
    return f"{note}. Results: {', '.join(r.name for r in made)}.", made, False


def run_demo(out: Path) -> Path:
    """A simulated tadpole in a light/dark dish, analyzed with the whole pipeline; returns its report page."""
    from .arena import auto_zones, detect_arena, render_layout
    from .config import AnalysisParams
    from .pipeline import analyze_pose
    from .synthetic import simulate

    t = simulate(duration_s=960, roi="quadrant", assay="light_dark", seed=1)
    out.mkdir(parents=True, exist_ok=True)
    layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    render_layout(t.background, layout, out / "demo.arena.png")
    analyze_pose(t.pose, layout, AnalysisParams(arena_diameter_mm=t.arena.diameter_mm), "demo", out,
                 t.background, metadata={"data": "SYNTHETIC demo", "assay": "25% light ROI on dark"})
    return out / "demo.report.html"


# ============================================================================ join video pieces
SHORT_TESTS = {"light_dark": "LvD", "green_light": "GvL"}
# bytes: the camera begins a new piece here (full pieces: 4.000 to 4.010 GB; last pieces are smaller)
FULL_PIECE = 3.995e9


@dataclass
class JoinSession:
    """A folder with the camera's pieces, opened to join them."""
    folder: Path
    name: str  # what the videos are named after: the folder's name, or one typed for the camera's card
    recs: list
    card: bool = False  # on the camera's memory card: nothing is deleted there
    extra: list[Path] = field(default_factory=list)  # pieces that belong to no recording with 2 or more
    tests: list[str | None] = field(default_factory=list)  # 'LvD' / 'GvL' as each video shows it
    joined: list[Path | None] = field(default_factory=list)  # the joined video there is already
    away: list[str] = field(default_factory=list)  # joined already, but its drive is not connected

    def names(self) -> tuple[list[str], str]:
        from .joining import guess_names

        return guess_names(self.name, self.recs, self.tests)

    def problem(self, k: int) -> str:
        """Why this recording cannot be joined now ('' = it can): a piece that cannot be read, e.g. half copied."""
        bad = [p.name for p, d in zip(self.recs[k].parts, self.recs[k].durations) if d != d]
        if not bad:
            return ""
        return f"{', '.join(bad)} cannot be read. Is it still being copied? Then open this folder again later."

    def doubt(self, k: int) -> str:
        """Why a piece of this recording may be missing here ('' = it looks complete): the last one is a full one."""
        from .joining import GOPRO

        last = self.recs[k].parts[-1]
        if not GOPRO.match(last.stem) or last.stat().st_size < FULL_PIECE:
            return ""
        return (f"{last.name} is a full piece of 4 GB, so this recording probably goes on in another piece that is not "
                "here. Is it still being copied, or left on the card? Check it only if you are sure it is complete.")

    def extra_note(self) -> str:
        """What the pieces are that belong to no recording here ('' = there are none)."""
        from .videofind import joined_from

        over = [p for p in self.extra if joined_from(p) is not None]
        full = [p.name for p in self.extra if p not in over and p.stat().st_size >= FULL_PIECE]
        rest = [p.name for p in self.extra if p not in over and p.name not in full]
        out = []
        if over:
            out.append(f"{', '.join(p.name for p in over)}: left over from a recording that is joined, so you can "
                       "delete it.")
        if full:
            out.append(f"{', '.join(full)}: a full piece, so its recording goes on in another piece that is not in this "
                       "folder. Copy the missing piece from the camera's card.")
        if rest:
            out.append(f"{', '.join(rest)}: a single piece (a recording that was stopped early), so there is nothing to "
                       "join.")
        return " ".join(out)

    def place(self, free: bool) -> Path:
        """Where the joined videos go unless another folder is chosen: with the pieces deleted, their own folder
        takes their place; otherwise joined_videos, so pieces and joined videos are never mixed."""
        if self.card:
            return next(iter(join_places()), ops.project_root() / "joined_videos") / self.name
        return self.folder if free else ops.project_root() / "joined_videos" / self.name


def open_session(folder: Path) -> JoinSession:
    """The recordings split into pieces in a folder (quick: look_at_session finds out the rest)."""
    from .joining import find_recordings, left_out, on_camera_card, tadpoles_in

    folder = Path(folder)
    recs = find_recordings(folder)
    name = folder.name
    if not tadpoles_in(name)[0] and tadpoles_in(folder.parent.name)[0]:  # <session>/100GOPRO
        name = f"{folder.parent.name}_{folder.name}"
    card = on_camera_card(folder)
    s = JoinSession(folder, name, recs, card, left_out(folder, recs), [None] * len(recs), [None] * len(recs),
                    [""] * len(recs))
    if card:
        s.name = next_session_name(s)
    elif recs:
        remember_place(folder.parent)
    return s


BOARD_JPEG = [1, 80]  # cv2.IMWRITE_JPEG_QUALITY


def look_at_session(s: JoinSession, item=lambda k, **what: None, stop: threading.Event | None = None,
                    pictures: bool = True) -> None:
    """What takes a moment: each recording's whiteboard, the test its video shows, and whether a joined video of it
    exists. item(k, picture=, test=, joined=, away=) tells it as it is found."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor

    from .joining import joined_video, whiteboard

    def stopped() -> bool:
        return stop is not None and stop.is_set()

    def one(k: int) -> None:
        if stopped():
            return
        rec = s.recs[k]
        s.joined[k], s.away[k] = joined_video(rec, (s.folder, s.place(True), s.place(False)))
        item(k, joined=str(s.joined[k] or ""), away=s.away[k])
        if pictures and not stopped():
            img = whiteboard(rec)
            ok, buf = cv2.imencode(".jpg", img, BOARD_JPEG) if img is not None else (False, None)
            item(k, picture=buf.tobytes() if ok else b"")

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, range(len(s.recs))))
    first = {rec.parts[0]: k for k, rec in enumerate(s.recs)}

    def found(video: Path, test: str | None) -> None:
        k = first[video]
        s.tests[k] = SHORT_TESTS.get(test or "")
        item(k, test=s.tests[k] or "?")

    ops.video_tests(list(first), lambda t: None, found=found, stop=stop)


def find_join(folder: Path):
    """The recordings split into pieces in a folder: (recordings, guessed names, warning, whiteboards as PNG bytes)."""
    from concurrent.futures import ThreadPoolExecutor

    from .joining import thumbnail_png

    s = open_session(folder)
    look_at_session(s, pictures=False)
    with ThreadPoolExecutor(4) as ex:
        thumbs = list(ex.map(thumbnail_png, s.recs))
    return s.recs, *s.names(), thumbs


# ---------------------------------------------------------------- the sessions with pieces there are
def join_places() -> list[Path]:
    """The folders whose sessions are listed: those that sessions were opened from, the latest first."""
    st = load_settings()
    last = str(st.get("last_join") or "")
    known = [str(p) for p in st.get("join_places") or []] + ([str(Path(last).parent)] if last else [])
    out: list[Path] = []
    for p in map(Path, known):
        if p not in out and p.parent != p and p.is_dir() and not any(x.upper() == "DCIM" for x in p.parts):
            out.append(p)
    return out[:4]


def remember_place(p: Path) -> None:
    if p.parent != p and p != ops.project_root() / "joined_videos":  # not a whole drive
        old = [str(x) for x in load_settings().get("join_places") or []]
        new = [str(p)] + [x for x in old if x != str(p)]
        if new[:4] != old:
            save_setting("join_places", new[:4])


def camera_cards() -> list[Path]:
    """The folders with videos on a camera's memory card that is in the computer now."""
    from . import videofind as V
    from .joining import on_camera_card

    out = []
    for root in V.places():
        try:
            if on_camera_card(root) and (root / "DCIM").is_dir():
                out += [d for d in sorted((root / "DCIM").iterdir()) if d.is_dir()]
        except OSError:
            continue
    return out


def find_sessions(item, stop: threading.Event | None = None) -> dict[str, list[tuple]]:
    """Every folder with camera pieces beside the sessions opened before, and the camera's card: item(folder, name=,
    n=, bytes=, card=) at once, then item(folder, joined=, bytes_joined=, copied=, ready=True) for each. Returns
    {folder: [(recording, its joined video or None), ...]}."""
    from concurrent.futures import ThreadPoolExecutor

    from .joining import dates_in, find_recordings, joined_video

    def size_of(p: Path) -> int:
        try:
            return p.stat().st_size
        except OSError:  # taken away since the folder was listed
            return -1

    found: list[tuple[Path, list, bool]] = []
    for d, card in [(d, True) for d in camera_cards()] + [(d, False) for p in join_places() for d in _folders(p)]:
        try:
            recs = find_recordings(d, with_probe=False)
        except OSError:
            continue
        if recs:
            found.append((d, recs, card))
    oldest = "0000"
    found.sort(key=lambda x: (x[2], max((f"{t:%Y%m%d}" for t in dates_in(x[0].name)), default=oldest)), reverse=True)
    for d, recs, card in found:
        item(str(d), name=f"Camera card ({d.drive})" if card else d.name, n=len(recs), bytes=sum(r.size for r in recs),
             card=card)
    here = {(p.name.lower(), size_of(p)): d for d, recs, card in found if not card for r in recs for p in r.parts}
    half = _half_joined([d for d, _, card in found if not card])
    result: dict[str, list[tuple]] = {}

    def one(x) -> None:
        try:
            look(*x)
        except OSError as e:  # one folder's trouble (a piece or its drive went away) does not empty the list
            item(str(x[0]), ready=True, trouble=plainly(e, x[0]))

    def look(d: Path, recs: list, card: bool) -> None:
        if stop is not None and stop.is_set():
            return
        there = [joined_video(r, (d,)) for r in recs]
        result[str(d)] = [(r, p) for r, (p, _) in zip(recs, there)]
        done = [r for r, (p, away) in zip(recs, there) if p is not None]
        copied = {str(here[k]) for r in recs for k in [(r.parts[0].name.lower(), size_of(r.parts[0]))] if k in here}
        cut = [] if card else half.get(d, [])
        item(str(d), joined=len(done), bytes_joined=sum(r.size for r in done), ready=True,
             half=cut[0].name if cut else "", half_bytes=max(0, size_of(cut[0])) if cut else 0,
             away=sum(bool(a) for _, a in there), copied=Path(copied.pop()).name if card and len(copied) == 1 else "")

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, found))
    return result


def _half_joined(sessions: list[Path]) -> dict[Path, list[Path]]:
    """What a joining that was cut off (a power cut, the window closed by force) left of the sessions' videos; nothing
    while videos are being joined now."""
    from . import joining as J

    out: dict[Path, list[Path]] = {}
    try:
        with J.joining_alone:
            for s in sessions:
                for d in (s, ops.project_root() / "joined_videos" / s.name):
                    out.setdefault(s, []).extend(f for f in (d.iterdir() if d.is_dir() else ())
                                                 if J.unfinished(f) and f.suffix.lower() in J.VIDEO_EXT)
    except (J.Busy, OSError):
        return {}
    return out


def _folders(p: Path) -> list[Path]:
    try:
        return [d for d in p.iterdir() if d.is_dir()]
    except OSError:
        return []


def next_session_name(s: JoinSession) -> str:
    """A name for the recordings on the camera's card: that of the folder they were copied to already, else the next
    tadpole numbers after the newest session: 'LabA-IVF549-554_GvL+LvD_12-22-24' -> 'LabA-IVF555-560_12-23-24'."""
    from .joining import dates_in, filmed_at, find_recordings, tadpoles_in

    if not s.recs:
        return s.folder.name
    first = (s.recs[0].parts[0].name.lower(), s.recs[0].parts[0].stat().st_size)
    sessions = [d for p in join_places() for d in _folders(p) if tadpoles_in(d.name)[0]]
    for d in sessions:
        try:
            pieces = [p for r in find_recordings(d, with_probe=False) for p in r.parts]
            if any((p.name.lower(), p.stat().st_size) == first for p in pieces):
                return d.name
        except OSError:
            continue
    when = filmed_at(s.recs[0])[0]
    if when and time.time() - when.timestamp() > 365 * 86400:  # a camera whose clock was never set
        when = None
    day = f"_{when.month}-{when.day}-{when:%y}" if when else ""
    if not sessions:
        return f"Tad1-{len(s.recs)}{day}"
    newest = max(sessions, key=lambda d: (max((f"{t:%Y%m%d}" for t in dates_in(d.name)), default=""),
                                          tadpoles_in(d.name)[0][-1][1]))
    group = re.split(r"\d", newest.name)[0]
    n = tadpoles_in(newest.name)[0][-1][1] + 1
    return f"{group}{n}" + (f"-{n + len(s.recs) - 1}" if len(s.recs) > 1 else "") + day


def recording_note(rec, name: str, folder: Path) -> str:
    """'2 pieces (GH01..., ...), 17.3 minutes, 7.8 GB, filmed on Fri Jan 6, 2023 at 10:15 AM'."""
    from .joining import filmed_at

    when, note = filmed_at(rec, name, folder.name, folder.parent.name)
    day = f", filmed on {when:%a} {when:%b} {when.day}, {when:%Y} at {when:%I:%M %p}".replace("at 0", "at ") if when else ""
    if note:
        day += f" ({note})"
    long = f"{rec.duration / 60:.1f} minutes, " if math.isfinite(rec.duration) else ""
    return f"{len(rec.parts)} pieces ({', '.join(p.name for p in rec.parts)}), {long}{gb(rec.size)}{day}"


def gb(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 9.5e7 else f"{n / 1e6:.0f} MB"


def learn_videos(db_dir: Path | None = None, stop: threading.Event | None = None) -> dict:
    """Remember every video of the database's trials that is not yet (videofind.py), so the app finds it again
    wherever it is moved to. Quick when there is nothing new; run in the background when the app starts."""
    from . import database as D
    from .videofind import learn

    videos = {}
    for r in D.table(db_dir)[0].itertuples():
        try:
            f = Path(runs.trial_dir(Path(r.results_folder), r.trial)) / f"{r.trial}.videos.json"
            for v in json.loads(f.read_text(encoding="utf-8")):
                if v.get("path"):
                    videos[v["path"]] = int(v.get("n_frames") or 0) or None
        except (OSError, ValueError, TypeError, AttributeError):  # e.g. a results folder that was removed
            continue
    return learn(videos.items(), stop)


def join_name_problem(names: list[str]) -> str | None:
    """Why these names cannot be used for the joined videos (None = they can)."""
    names = [n.strip() for n in names]
    if not names:
        return "No recordings to join."
    if any(not n or re.search(r'[\\/:*?"<>|]', n) for n in names):
        return "Every recording needs a name, without \\ / : * ? \" < > |."
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        return f"Two recordings have the same name ({', '.join(sorted(dup))}): give each its own."
    return None


@dataclass
class JoinItem:
    """One recording of a join run: `target` is made from it, or `joined` is its joined video already."""
    key: str  # its row on the page
    rec: object
    target: Path | None = None
    joined: Path | None = None
    test: str | None = None

    @property
    def name(self) -> str:
        return (self.joined or self.target).stem


def compare_speed(x: JoinItem) -> float:
    """Seconds per GB to compare a joined video with its pieces: this computer's speed, or that of a slower drive."""
    return max(speed("check", 2.0), read_speed(x.rec.parts[0]), read_speed(x.joined) if x.joined else 0.0)


def join_plan(items: list[JoinItem], free: bool) -> dict:
    """The checks before joining (UserError when something is in the way), and what it will do, in words:
    {'title', 'text', 'yes'}."""
    import shutil

    from .joining import on_camera_card

    card = [x for x in items if on_camera_card(x.rec.parts[0])]
    new, old = [x for x in items if x.joined is None], [x for x in items if x.joined and free and x not in card]
    if not new and not old:
        raise UserError("Nothing to do", "Every recording chosen is joined already" + (
            "." if free else ", and its pieces are to be kept."))
    bad = join_name_problem([x.target.stem for x in new]) if new else None
    if bad:
        raise UserError("Names", bad)
    for x in new:
        if x.target.exists():
            raise UserError("Name used already", f"There is already another video called {x.target.name} in\n"
                            f"{x.target.parent}\n\nGive this recording another name, or choose another folder.")
    gone = [x for x in new + old if free and x not in card]
    if new:
        out = new[0].target.parent
        if on_camera_card(out):
            raise UserError("Not on the card", "Joined videos are not saved on the camera's card. Choose a folder on "
                            "this computer or on an external drive.")
        base = out
        while not base.exists() and base.parent != base:
            base = base.parent
        if not base.exists():
            raise UserError("Folder not reachable", f"This folder is on a drive that is not connected:\n{out}")
        room = shutil.disk_usage(base).free
        back = [x for x in gone if Path(x.rec.parts[0]).anchor.lower() == base.anchor.lower()]
        need = max((x.rec.size for x in new), default=0) if {id(x) for x in new} <= {id(x) for x in back} else \
            sum(x.rec.size for x in new)
        if room < need + 1e9:
            raise UserError("Not enough space", f"Joining needs {gb(need + 1e9)} free on {base.anchor}, and there are "
                            f"{gb(room)}." + ("" if back or card else " Let TADPro delete each recording's pieces once it is "
                                               "joined and checked: then it needs room for one recording at a time.")
                            + " Or choose a folder on another drive.")
    text = []
    if new:
        text.append(f"Join {_n(len(new), 'recording')} into\n{new[0].target.parent}:\n"
                    + "\n".join(f"  {x.name}.mp4" for x in new))
    if old:
        on: dict[str, int] = {}
        for x in old:
            on[x.joined.drive or x.joined.anchor] = on.get(x.joined.drive or x.joined.anchor, 0) + 1
        drives = [f"{d} ({n})" for d, n in sorted(on.items())]
        text.append(f"{_n(len(old), 'recording')} {'was' if len(old) == 1 else 'were'} joined before: the joined "
                    f"video{'s are' if len(old) > 1 else ' is'} on "
                    + " and ".join([", ".join(drives[:-1])] * (len(drives) > 1) + drives[-1:]) + ".")
    if gone:
        n = sum(len(x.rec.parts) for x in gone)
        text.append(f"{'Then delete' if new else 'Delete'} the {n} camera pieces and free "
                    f"{gb(sum(x.rec.size for x in gone))}. A recording's pieces go only after all of its joined video "
                    "was compared with them and every video frame and all the sound are the same. This cannot be undone: they do "
                    "not go to the Recycle Bin, and the joined video is then the only copy, unless you have another. "
                    "(The camera's motion-sensor data, which only the pieces hold, goes with them; TADPro does not "
                    "use it.)")
    if card:
        text.append("The camera's card is left as it is.")
    seconds = (sum(x.rec.size for x in new) * speed("join", 2.5)
               + sum(x.rec.size * compare_speed(x) for x in new + old)) / 1e9
    if seconds > 90:
        text.append(f"This takes about {time_text(seconds)}. You can keep using the computer.")
    yes = ("Join and delete the pieces" if new else "Check and delete the pieces") if gone else "Join"
    return {"title": "Join the videos" if new else "Delete joined camera pieces", "text": "\n\n".join(text), "yes": yes}


def _n(n: int, what: str) -> str:
    return f"{n} {what}{'s' * (n != 1)}"


def join_run(items: list[JoinItem], free: bool, log, stop: threading.Event, report) -> dict:
    """Join each recording, check it against its pieces, and (free) delete them; one that is joined already is only
    checked. A recording that fails is said and the others go on. Returns {'made', 'videos', 'freed', 'kept',
    'failed', 'note'}: kept and failed are [(name, why)]. One TADPro at a time does this (joining.joining_alone)."""
    from . import joining as J

    try:
        with J.joining_alone:
            return _join_run(items, free, log, stop, report)
    except J.Busy as e:
        raise UserError("Another TADPro is joining", str(e)) from None


def _join_run(items: list[JoinItem], free: bool, log, stop: threading.Event, report) -> dict:
    from . import joining as J
    from .video_health import camera_faults
    from .videofind import remember

    work, size = {}, {}
    freeing = {x.key for x in items if free and not J.on_camera_card(x.rec.parts[0])}
    todo = [x for x in items if x.joined is None or x.key in freeing]
    for x in todo:
        size[x.key] = x.rec.size / 1e9
        if x.joined is None:
            work["join", x.key] = max(0.5, size[x.key] * speed("join", 2.5))
        work["check", x.key] = max(0.5, size[x.key] * compare_speed(x))
        report(item=(x.key, {"name": x.name, "test": x.test, "state": "wait", "text": "Waiting", "fraction": 0}))
    times: dict[str, list[float]] = {}
    made, videos, kept, failed, freed = [], [x.joined for x in items if x.joined is not None], [], [], 0
    frozen: list[tuple[str, str]] = []  # (name, when) of the videos whose picture stands still from there on
    hung: list[tuple[str, float]] = []  # (name, seconds not filmed) of those where the camera hung and came back
    with Progress(report, work) as prog:
        for k, x in enumerate(todo, 1):
            of = f" ({k} of {len(todo)})" if len(todo) > 1 else ""

            def row(**what):
                report(item=(x.key, what))

            def step(kind: str, share: float) -> None:
                if kind == "check" and ("join", x.key) in work:
                    prog.at("join", x.key, 1)
                if (kind, x.key) not in prog.began:
                    row(state="work", text={"join": "Putting the pieces together",
                                            "check": "Comparing the joined video with its pieces"}[kind])
                prog.at(kind, x.key, min(share, 0.999))

            if stop.is_set():
                raise UserError("Stopped", "Joining stopped. " + _join_note(made, freed, kept, failed, log=None))
            what = "Joining" if x.joined is None else "Checking the pieces of"
            report(status=f"{what} {x.name}{of}")
            log(f"{what} {x.name}: {', '.join(p.name for p in x.rec.parts)}")
            there = x.joined is not None  # from here on: the joined video is there, whatever happens to its pieces
            try:
                state = None
                if x.joined is None:
                    state = J.piece_state(x.rec)
                    step("join", 0.0)
                    J.join(x.rec, x.target, log=lambda s: log("  " + s), stop=stop, progress=step)
                    there = True
                    made.append(x.target)
                    videos.append(x.target)
                    remember(x.target, fresh=True)  # found again wherever it is moved to
                    if x.test:
                        key = next((t for t, short in SHORT_TESTS.items() if short == x.test), None)
                        try:
                            ops.video_tests([], log, like={x.target: key})  # the analysis need not look again
                        except Exception as e:  # noqa: BLE001 - then it looks again
                            log(f"  (the test of {x.name} was not noted: {e})")
                text, why = "Joined and checked" if x.joined is None else "Checked: the joined video is complete", ""
                if x.key in freeing:
                    try:
                        n = J.free_pieces(x.rec, x.joined or x.target, state, log=lambda s: log("  " + s), stop=stop,
                                          progress=lambda share: step("check", share))
                        freed += n
                        text += f", {gb(n)} freed"
                        log(f"  pieces deleted, {gb(n)} freed")
                    except J.NotFreed as e:
                        kept.append((x.name, str(e)))
                        text, why = "Joined, its pieces are kept" if x.joined is None else "Its pieces are kept", str(e)
                        log(f"  pieces kept: {e}")
                froze, holes = camera_faults(x.joined or x.target)
                if holes and froze is None:
                    lost = sum(s for _, s in holes)
                    hung.append((x.name, lost))
                    at = ", ".join(f"{int(t // 60)}:{int(t % 60):02d}" for t, _ in holes[:6])
                    log(f"  THE CAMERA HUNG for {lost:.0f} s in all (at {at}): one still image there")
                    why = " ".join([why.rstrip(".") + "." if why else "", f"The camera hung for {lost:.0f} s in all (at {at}): "
                                    "that time was not filmed."]).strip()
                if froze is not None:
                    when = f"{int(froze // 60)}:{int(froze % 60):02d}"
                    frozen.append((x.name, when))
                    log(f"  THE CAMERA'S PICTURE FROZE at {when}: from there on the video shows one still image")
                    why = " ".join([why.rstrip(".") + "." if why else "", f"The camera's picture froze at {when}: what "
                                    "the tadpole did after that was not filmed. Test it again if you can."]).strip()
                for kind in ("join", "check"):
                    prog.at(kind, x.key, 1)
                    took = prog.seconds(kind, x.key)
                    if took and size[x.key] > 1 and not (kind == "check" and compare_speed(x) > speed("check", 2.0)):
                        times.setdefault(kind, []).append(took / size[x.key])
                row(state="done", text=text, fraction=1, note=why)
            except Exception as e:  # noqa: BLE001 - one recording's trouble never hides what was done before it
                if stop.is_set():
                    row(state="wait", text="Stopped")
                    raise UserError("Stopped", "Joining stopped. "
                                    + _join_note(made, freed, kept, failed, log=None)) from None
                why = plainly(e, x.target).rstrip('.')
                log(f"ERROR: {x.name}: {why}")
                prog.drop(x.key)
                if there:
                    kept.append((x.name, why))
                    row(state="fail", text="Not checked, its pieces are kept: " + why if x.joined is not None else
                        "Joined, its pieces are kept: " + why, fraction=1)
                else:
                    failed.append((x.name, why))
                    row(state="fail", text=f"Not joined: {why}", fraction=1)
    learn_speeds(times)
    return {"made": made, "videos": videos, "freed": freed, "kept": kept, "failed": failed,
            "frozen": frozen, "hung": hung,
            "note": _join_note(made, freed, kept, failed, log, frozen, hung)}


def not_analyzed(videos: list[Path], db_dir: Path | None) -> list[Path]:
    """Those of the joined videos whose trial is not in the results database yet: one that was analyzed from its
    pieces is there already, under the same name."""
    from .database import table

    try:
        known = {str(t).lower() for t in table(db_dir)[0]["trial"]}
    except Exception:  # noqa: BLE001 - no database yet, or it cannot be read now: then all are offered
        known = set()
    return [v for v in videos if v.stem.lower() not in known]


def _join_note(made: list, freed: float, kept: list, failed: list, log, frozen: list | tuple = (),
               hung: list | tuple = ()) -> str:
    out = []
    if made:
        out.append(f"{_n(len(made), 'video')} joined, {'each ' * (len(made) > 1)}exactly the same as its pieces.")
    if freed:
        out.append(f"{gb(freed)} freed: the camera pieces were deleted.")
    def by_reason(those: list) -> list[tuple[str, str]]:
        why: dict[str, list[str]] = {}
        for n, reason in those:
            why.setdefault(str(reason).rstrip("."), []).append(n)
        return [(", ".join(names), reason) for reason, names in why.items()]

    out += [f"The pieces of {names} were kept: {reason}." for names, reason in by_reason(kept)]
    out += [f"Not done: {names} ({reason})." for names, reason in by_reason(failed)]
    if hung:
        from .frozen import MAX_LOST_S

        out.append("THE CAMERA HUNG in " + ", ".join(f"{n} ({s:.0f} s)" for n, s in hung) + f" and came back. A trial that "
                   f"lost more than {MAX_LOST_S:.0f} s between 1:00 and 16:00 is left out of group comparisons.")
    if frozen:
        out.append("THE CAMERA'S PICTURE FROZE in " + ", ".join(f"{n} (at {t})" for n, t in frozen) + ": from there on "
                   "the video shows one still image, so the rest of the test was not filmed. Test "
                   + ("this tadpole" if len(frozen) == 1 else "these tadpoles") + " again if you can, and check the camera.")
    if not out:
        out.append("Nothing was changed.")
    if log is not None:
        log(" ".join(out))
    return " ".join(out)


def join_videos(recs, names: list[str], out_dir: Path, log, stop: threading.Event | None = None) -> list[Path]:
    """Join each recording into out_dir/<name>.mp4 (copied as it is), checked against its pieces; the pieces stay. stop:
    ends the joining (the video being made is deleted; finished ones are kept)."""
    items = []
    for k, (rec, name) in enumerate(zip(recs, names)):
        target = out_dir / f"{name.strip()}.mp4"
        if target.exists():
            log(f"Already there, left as it is: {target.name}")
        else:
            items.append(JoinItem(str(k), rec, target))
    res = join_run(items, False, log, stop or threading.Event(), lambda **k: None)
    if res["failed"]:
        raise UserError("Not joined", res["note"])
    return res["made"]


# ============================================================================ results database
SHOW_FACTORS = 8  # factor columns shown in the table (all are in Excel)
FIRST_FACTORS = ("social_group", "mating", "drug", "drug_phase", "tadpole", "origin", "trial_no", "recorded")
FACTOR_HEADS = {"social_group": ("Social group", 100), "mating": ("Mating", 115), "drug": ("Drug", 55),
                "drug_phase": ("Before/after drug", 125), "tadpole": ("Tadpole", 60), "origin": ("IVF from", 70),
                "trial_no": ("Trial no.", 65), "recorded": ("Date", 90), "exclude": ("Left out?", 70),
                "ivf_batch": ("IVF batch", 110), "dpf": ("Age (days)", 80)}


def shown_factors(df, names: list[str]) -> list[str]:
    """The trial-information columns the table shows: the usual ones first, then the most filled-in."""
    import numpy as np

    if df is None or not names:
        return []
    names = [n for n in names if not (n == "date" and "recorded" in names)]  # the same date twice
    first = [n for n in FIRST_FACTORS if n in names]
    rest = sorted((n for n in names if n not in first),
                  key=lambda n: -int(df[n].replace("", np.nan).notna().sum()) if n in df else 0)
    return (first + rest)[:SHOW_FACTORS]


# The reports of the results database: (id, title, what it shows, [(button, kind, args)], help key). kind and args
# go to make_report.
REPORTS = (
    ("social", "Social groups", "Single vs sparse vs dense tadpoles: does how they were raised change their behavior?",
     [("Make report", "standard", ("social",))], "db_social"),
    ("mating", "IVF vs naturally mated", "Tadpoles from IVF compared with naturally mated tadpoles.",
     [("Make report", "standard", ("mating",))], "db_mating"),
    ("drug", "Drug: before vs after", "The same tadpoles tested before and after the drug: naturally mated "
                                      "tadpoles, or IVF tadpoles in their own report.",
     [("pCPA", "drug", ("pCPA", "naturally mated")), ("FLX", "drug", ("FLX", "naturally mated")),
      ("pCPA, IVF", "drug", ("pCPA", "IVF")), ("FLX, IVF", "drug", ("FLX", "IVF"))], "db_drug"),
    ("repeat", "Day 1 vs day 2", "Control tadpoles tested twice: does each tadpole keep its own behavior? "
                                 "(repeatability, ICC)", [("Make report", "repeat", ())], "db_repeat"),
    ("age", "Age", "Does the age at testing (days after fertilization; all tested at stage 48) go with behavior?",
     [("Make report", "age", ())], "db_age"),
    ("factors", "What goes with the preference", "In the control tadpoles: which behaviors and trial information go "
                                                 "with a high or a low PI.", [("Make report", "factors", ())],
     "db_factors"),
    ("profiles", "Each tadpole", "Every tadpole read against the control tadpoles: how its PI is made (many or long "
                                 "visits) and which of its behaviors are like those of preferring or avoiding tadpoles.",
     [("Make report", "profiles", ())], "db_profiles"),
    ("timecourse", "Time course", "Time in the ROI minute by minute over the 15 minutes: naturally mated and LabA IVF "
                                  "tadpoles.", [("Make report", "timecourse", ())], "db_timecourse"),
    ("pertadpole", "All data per tadpole", "Excel files with one row per tadpole and every measure in its own column "
                                           "(controls, IVF tadpoles and, for LvD, the social groups), for your own graphs.",
     [("Make files", "pertadpole", ())], "db_pertadpole"),
)
WHOLE_TEST = ("repeat", "timecourse", "pertadpole")  # reports that are always made from every trial


def report_folder_name(kind: str, args: tuple) -> str:
    """The folder of a standing report inside its test's folder (database.REPORT_NAMES); '' for other reports."""
    from . import refresh, timecourse
    from .database import REPORT_NAMES

    title = {"standard": {"social": "Social groups", "mating": "IVF vs naturally mated"}.get(args[0] if args else ""),
             "drug": f"{'IVF ' if args[1:2] == ('IVF',) else ''}{args[0] if args else ''} before vs after",
             "repeat": "Repeatability day 1 vs day 2", "age": "Age (dpf)", "factors": "what goes with the preference",
             "profiles": "Each tadpole - how it prefers or avoids"}.get(kind)
    if kind in ("timecourse", "pertadpole"):
        return {"timecourse": timecourse.FOLDER, "pertadpole": refresh.PER_TADPOLE}[kind]
    return REPORT_NAMES[title][0] if title in REPORT_NAMES else ""


def report_name(kind: str, args: tuple, test: str) -> str:
    """What a report is about, in a few words ('LvD: IVF FLX before vs after')."""
    from .database import STANDARD

    if kind == "standard":
        return f"{test}: {STANDARD[args[0]][1]}"
    if kind == "drug":
        return f"{test}: {'IVF ' if args[1] == 'IVF' else ''}{args[0]} before vs after"
    if kind == "compare":
        return f"{test} by {args[0]}"
    return f"{test}: " + {"repeat": "day 1 vs day 2", "age": "age (dpf)", "factors": "what goes with the preference",
                          "profiles": "each tadpole", "timecourse": "time course over the 15 minutes",
                          "pertadpole": "all data per tadpole"}[kind]


def make_report(kind: str, args: tuple, test: str, db_dir: Path, keys: list[str] | None) -> Path:
    """Write one report of the results database (keys: only these trials; None = all); the reports' start page
    lists it. Returns the report's web page. UserError when the data cannot make it (e.g. too few trials)."""
    from . import database as db
    from . import refresh

    if keys and kind in WHOLE_TEST:
        raise UserError("Not for a selection", f"The report '{report_name(kind, args, test).partition(': ')[2]}' is always "
                        "made from every trial of the test. Uncheck 'Use only the trials I selected' to make it.")
    if kind in ("timecourse", "pertadpole"):  # made aside and put in place, as when all reports are made again
        name = report_folder_name(kind, args)
        r = refresh.remake(db_dir, log=lambda *_: None, which={(test, name)})
        if r["failed"] or r["open"] or not r["made"]:
            why = "\n".join(r["failed"]) or ("One of its files is open in Excel. Close it there, then try again."
                                             if r["open"] else f"There is no {test} trial for it.")
            raise UserError("Cannot make this report", why)
        return refresh.page_of(refresh._base(db_dir) / db.TEST_FOLDERS.get(test, test) / name)
    try:
        with refresh.replacing(db_dir):
            page = _report_page(kind, args, test, db_dir, keys)
    except ValueError as e:  # the report's own checks: say it plainly, not as a crash
        if str(e).startswith("unknown report"):
            raise
        raise UserError("Cannot make this report", f"{e}\n\nNothing was changed. Add more trials of this test to "
                        "the database, choose another test, or uncheck 'Use only the trials I selected'.") from e
    notes_on_page(page, db_dir)
    refresh.sign(page.parent)
    try:
        db.reports_index(db_dir)  # the start page lists the new report
    except OSError:
        pass
    return page


def notes_on_page(page: Path, db_dir: Path | None = None) -> None:
    """List your notes on the trials a report made on request names (never fails the report)."""
    from . import trial_notes

    try:
        trial_notes.add_section(Path(page), trial_notes.all_notes(db_dir if db_dir else current_db_dir()))
    except Exception:  # noqa: BLE001
        pass


def current_db_dir() -> Path:
    """The results database the app uses now (chosen on its page, else the project's)."""
    from .database import default_dir

    d = load_settings().get("db_dir")
    return Path(d) if d else default_dir()


def _report_page(kind: str, args: tuple, test: str, db_dir: Path, keys: list[str] | None) -> Path:
    from . import database as db

    if kind == "standard":
        page = db.standard_report(args[0], test, db_dir, keys)
    elif kind == "drug":
        page = db.drug_report(args[0], test, db_dir, keys, mating=args[1])
    elif kind == "repeat":
        page = db.repeat_report(test, db_dir)
    elif kind == "age":
        page = db.age_report(test, db_dir, keys)
    elif kind == "factors":
        page = db.factors_report(test, db_dir, keys)
    elif kind == "profiles":
        from .prefprofile import profiles_report

        page = profiles_report(test, db_dir, keys)
    elif kind == "compare":
        factor, pair = args
        if not str(factor).strip():
            raise UserError("Which column?", "Choose the column whose groups are compared (e.g. drug_phase, or a "
                            "column of your own).")
        page = db.compare_report(test, factor.strip(), (pair or "").strip() or None, db_dir, keys)
    else:
        raise ValueError(f"unknown report: {kind}")
    return page
