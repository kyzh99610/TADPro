"""'Check unsure times' without a window: the list in times_to_check.xlsx, saving a decision into it, and the
video pictures of a stretch. Used by both app windows (webapp.py, review_gui.py).

The workbook is read from disk again before every save, so what a person typed in Excel meanwhile is kept;
nothing is saved from an old copy in memory. Pictures come from the exact frame (io.FrameSeeker): OpenCV's own
seek can land up to half a second away on videos that dropped frames.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np

from .hidden import NO_WINDOW
from .review import DECISION_LABELS, REVIEW_FILE, SHEET, parse_decision  # noqa: F401 - DECISION_LABELS for the windows

THUMB = 215
CAPTIONS = ("just before", "start", "middle", "just after")


class ReviewError(Exception):
    """Why a decision could not be saved, in plain words (title, message)."""

    def __init__(self, title: str, message: str):
        super().__init__(message)
        self.title, self.message = title, message


# ============================================================================ the list
def load_rows(path: Path) -> list[dict]:
    """The stretches in times_to_check.xlsx (one dict per row, '_row' = its sheet row), longest first."""
    import openpyxl

    wb = openpyxl.load_workbook(path)
    ws = wb[SHEET]
    col = {c.value: i for i, c in enumerate(ws[1])}
    rows = []
    for r in ws.iter_rows(min_row=2):
        v = {h: r[i].value for h, i in col.items() if i < len(r)}
        if not v.get("Trial"):
            continue
        v["_row"] = r[0].row
        rows.append(v)
    rows.sort(key=lambda v: -float(v.get("Seconds") or 0))
    return rows


def same_frame(a, b) -> bool:
    try:
        return int(float(a)) == int(float(b))
    except (TypeError, ValueError):
        return str(a) == str(b)


def matches(v: dict, w: dict) -> bool:
    """The same stretch: same trial and first video frame (and what happened, when both say)."""
    if str(v.get("Trial")) != str(w.get("Trial")) or not same_frame(v.get("video_frame_from"), w.get("video_frame_from")):
        return False
    a, b = v.get("What happened"), w.get("What happened")
    return a is None or b is None or str(a) == str(b)


def find_row(ws, col: dict, v: dict) -> int | None:
    """The sheet row of stretch v in the workbook as it is on disk now."""
    hits = []
    for r in ws.iter_rows(min_row=2):
        w = {h: r[i].value for h, i in col.items() if i < len(r)}
        if w.get("Trial") and matches(v, w):
            hits.append(r[0].row)
    if not hits:
        return None
    return v.get("_row") if v.get("_row") in hits else hits[0]


def save_decision(path: Path, v: dict, label: str) -> None:
    """Write `label` (one of DECISION_LABELS, or '' = keep the computer's result) into stretch v's row of the
    workbook as it is on disk now. ReviewError when the file is open in Excel or the row is gone."""
    import openpyxl

    parse_decision(label)  # validates
    try:
        wb = openpyxl.load_workbook(path)
        ws = wb[SHEET]
    except PermissionError:
        raise ReviewError("Cannot save", f"{REVIEW_FILE} is open in Excel. Close it there, then click again.") from None
    except Exception as e:  # noqa: BLE001
        raise ReviewError("Cannot read", f"Could not read {REVIEW_FILE} ({e}).") from e
    col = {h: i for i, h in enumerate(c.value for c in ws[1])}
    if not {"Trial", "video_frame_from", "Your decision"} <= set(col):
        raise ReviewError("Cannot save", f"{REVIEW_FILE} has lost its 'Trial', 'video_frame_from' or 'Your decision' "
                          "column. Put the heading back; or analyze the folder again: that makes a new list and "
                          "keeps this one under another name.")
    r = find_row(ws, col, v)
    if r is None:
        raise ReviewError("Not found", f"This stretch is no longer in {REVIEW_FILE} (it was changed or deleted there). "
                          "The list is read again.")
    ws.cell(row=r, column=col["Your decision"] + 1).value = label or None  # cell(value=None) would not clear it
    _save_whole(wb, Path(path))


def _save_whole(wb, path: Path, tries: int = 20) -> None:
    """Save into a new file next to it, then swap it in: anyone reading the list at that moment gets the old
    or the new file, never a half-written one (on Linux and macOS a reader could otherwise catch it mid-write).
    On Windows the swap waits while another reader has the file open for a moment; a file that stays locked
    is open in Excel."""
    import os
    import tempfile
    import time

    fd, tmp = tempfile.mkstemp(prefix=".saving-", suffix=".xlsx", dir=path.parent)
    os.close(fd)
    try:
        wb.save(tmp)
        for i in range(tries):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if i == tries - 1:
                    raise ReviewError("Cannot save", f"{REVIEW_FILE} is open in Excel. Close it there, then click "
                                      "again.") from None
                time.sleep(0.1)
    finally:
        Path(tmp).unlink(missing_ok=True)


# ============================================================================ the videos
def chapter_frame(videos: list[dict], frame: int) -> tuple[str, float, float] | None:
    """Absolute frame of a (possibly joined) trial -> (video file, seconds into that file, fps)."""
    where = chapter_index(videos, frame)
    return None if where is None else (where[0], where[1] / where[2], where[2])


def chapter_index(videos: list[dict], frame: int) -> tuple[str, int, float] | None:
    """Absolute frame of a (possibly joined) trial -> (video file, frame within that file, fps)."""
    for v in videos:
        n = int(v.get("n_frames") or 0)
        if frame < n or v is videos[-1]:  # offset: a piece that is now a part of the joined video starts there
            return v["path"], max(0, int(frame)) + int(v.get("offset") or 0), float(v.get("fps") or 30.0)
        frame -= n
    return None


def find_vlc() -> str | None:
    for p in (shutil.which("vlc"), r"C:\Program Files\VideoLAN\VLC\vlc.exe",
              r"C:\Program Files (x86)\VideoLAN\VLC\vlc.exe"):
        if p and Path(p).exists():
            return p
    return None


LET_GO_S = 20.0  # a video no picture was asked of for so long is closed: until then Windows does not let anyone move,
# rename or delete it, or take its drive out (before, it stayed open until TADPro was closed)


class Pictures:
    """Pictures of a results folder's unsure stretches; keeps each trial's videos and dish, and one exact-frame
    reader per video, between stretches."""

    def __init__(self, out_dir: Path):
        self.out = Path(out_dir)
        self._trials: dict = {}
        self._seekers: dict = {}
        self._lock = threading.Lock()  # one seek-then-read at a time (the new window asks from several threads)
        self._idle: threading.Timer | None = None  # lets go of the videos (LET_GO_S)

    def trial_info(self, trial: str):
        """(the trial's videos [{path, n_frames, fps}], its dish layout or None). A video moved since the analysis
        or renamed is found again by its content (videofind.py), also when that happens while the app is open; for a
        camera piece that was deleted after joining it is the joined video, with the piece's first frame as offset."""
        if trial not in self._trials:
            self._trials[trial] = self._load_trial(trial)
        vids, lay = self._trials[trial]
        for v in vids:
            if v.setdefault("stored", v.get("path")):
                from .videofind import locate_piece

                found, v["offset"] = locate_piece(v["stored"], n_frames=int(v.get("n_frames") or 0) or None)
                v["path"] = str(found or "")
        return vids, lay

    def _load_trial(self, trial: str):
        from .arena import ArenaLayout
        from .runs import trial_dir

        d = trial_dir(self.out, trial)
        vids, lay = [], None
        try:
            vids = json.loads((d / f"{trial}.videos.json").read_text())
        except Exception:  # noqa: BLE001
            pass
        try:
            lay = ArenaLayout.load(d / f"{trial}.arena.yaml")
        except Exception:  # noqa: BLE001
            pass
        return vids, lay

    def frame(self, vids: list[dict], frame: int):
        """The trial's frame (BGR) or (None, why)."""
        from .io import FrameSeeker

        where = chapter_index(vids, frame) if vids else None
        if where is None or not where[0] or not Path(where[0]).exists():
            return None, "video not found (drive not connected?)"
        fs = self._seekers.get(where[0])
        if fs is None:
            fs = self._seekers[where[0]] = FrameSeeker(where[0])
        img = fs.read(where[1])
        return (img, "") if img is not None else (None, "could not read the video")

    def picture(self, vids, lay, frame: int, look=None, size: int = THUMB, whole: bool = False):
        """One picture (RGB array): zoomed on `look` (x, y pixels) when given, else the whole dish; (None, why)."""
        import cv2

        img, err = self.frame(vids, frame)
        if img is None:
            return None, err
        h, w = img.shape[:2]
        if lay is not None:
            a = lay.arena
            roi = lay.roi_zone()
            for z in lay.zones:
                if z.name == roi:
                    cv2.polylines(img, [np.round(z.polygon).astype(np.int32)], True, (0, 230, 255),
                                  1 if not whole else max(2, int(a.r / 150)), cv2.LINE_AA)
            if whole or look is None or not np.all(np.isfinite(look)):
                if look is not None and np.all(np.isfinite(look)):
                    cv2.circle(img, (int(look[0]), int(look[1])), int(a.r * 0.12), (0, 0, 255), max(2, int(a.r / 120)))
                half = a.r * 1.12
                cx, cy = a.cx, a.cy
            else:
                half = a.r * 0.26  # about four tadpole lengths across
                cx, cy = look
        else:
            half, cx, cy = max(h, w) / 2, w / 2, h / 2
        x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
        x1, y1 = int(min(w, cx + half)), int(min(h, cy + half))
        img = img[y0:y1, x0:x1]
        s = size / max(img.shape[:2])
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), ""

    def stretch(self, v: dict, size: int = THUMB, dish_size: int = 200) -> list[tuple]:
        """The pictures of stretch v: just before, start, middle, just after (zoomed where the tadpole was last and
        next seen), then the whole dish at the middle. [(RGB array or None, caption or why)]."""
        with self._lock:
            try:
                return self._stretch(v, size, dish_size)
            finally:
                if self._idle is not None:
                    self._idle.cancel()
                self._idle = threading.Timer(LET_GO_S, self.close)
                self._idle.daemon = True
                self._idle.start()

    def _stretch(self, v: dict, size: int, dish_size: int) -> list[tuple]:
        vids, lay = self.trial_info(str(v["Trial"]))
        a, b = int(v["video_frame_from"]), int(v["video_frame_to"])
        fps = float(vids[0].get("fps") or 30.0) if vids else 30.0
        frames = [a - int(0.5 * fps), a, (a + b) // 2, b + int(0.5 * fps)]

        def pt(x, y):
            try:
                p = np.array([float(v[x]), float(v[y])])
            except (TypeError, ValueError, KeyError):
                return None
            return p if np.all(np.isfinite(p)) else None

        before, after = pt("x_before", "y_before"), pt("x_after", "y_after")
        before = before if before is not None else after
        after = after if after is not None else before
        mid = None if before is None else (before + after) / 2
        out = []
        for cap, f, look in zip(CAPTIONS, frames, (before, before, mid, after)):
            img, err = self.picture(vids, lay, f, look, size)
            t = f / fps
            out.append((img, f"{cap}  ({int(t // 60)}:{t % 60:04.1f})" if img is not None else f"{cap} ({err})"))
        img, err = self.picture(vids, lay, frames[2], mid, size=dish_size, whole=True)
        out.append((img, "whole dish (middle)" if img is not None else f"whole dish ({err})"))
        return out

    def play(self, v: dict) -> str | None:
        """Play the video from 2 s before the stretch: VLC at that time, else the usual player (returns the time to
        go to, m:ss.s). ReviewError when the video is not there."""
        vids, _ = self.trial_info(str(v["Trial"]))
        where = chapter_frame(vids, int(v["video_frame_from"]) - 60) if vids else None
        if where is None or not where[0] or not Path(where[0]).exists():
            from .videofind import explain_missing

            lost = next((x for x in vids if not x["path"]), {})
            raise ReviewError("Video", explain_missing(lost.get("stored"), int(lost.get("n_frames") or 0) or None))
        vlc = find_vlc()
        if vlc:
            subprocess.Popen([vlc, f"--start-time={where[1]:.1f}", where[0]], creationflags=NO_WINDOW)
            return None
        if os.name == "nt":
            os.startfile(where[0])  # noqa: S606
        t = where[1]
        return f"{int(t // 60)}:{t % 60:04.1f}"

    def close(self):
        """Let go of the videos (they are opened again when a picture is asked for)."""
        with self._lock:
            for fs in self._seekers.values():
                fs.release()
            self._seekers.clear()
