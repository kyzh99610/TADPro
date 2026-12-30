"""Find a video again after it was moved or renamed, by itself.

    locate_video(r"C:\\...\\old place\\tad484_labaIVF_11-5-24.mp4")  ->  E:\\Videos\\...\\tad484 (renamed).mp4

Every analyzed video is remembered (remember(), called by the analysis, by the app when it opens a video, and by
learn() when the app starts): its size, number of frames, a mark made from a few samples inside the file, and the
drive and folder it was last in. A video that is not where it was is then looked for
  1. where it was last found, also when its drive now has another letter;
  2. on every connected drive (system and program folders left out; about 1 s, a few s when the drives sleep).
A file counts as the video when its size and mark are the same, whatever its name. If there is none (a compressed
copy, one whose tags were changed, or a video that was never remembered), the same name with the same number of
frames counts. Cameras use names again (GX010001.MP4), and another recording must not be shown as the trial's: with
such a name, a remembered video must also have nearly the same size.

If it is nowhere, explain_missing() says which drive it was on. The memory is <project>\\database\\
video_memory.sqlite; without it only the search by name is left. Nothing is ever moved or written next to the videos.

The camera's pieces of a recording can be deleted once they are joined (joining.free_pieces).
remember_join() then notes which part of the joined video each piece became, and joined_from() / locate_piece() lead
from a piece that is gone to that video, so a trial that was analyzed from its pieces still has its pictures.
This file also works on its own (SLEAP's python loads it without the package): no imports from the package here.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import string
import sys
import threading
import time
from pathlib import Path

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
MIN_BYTES = 1_000_000  # also the short last piece of a recording
SKIP_DIRS = {"windows", "windows.old", "program files", "program files (x86)", "programdata", "appdata", "recovery",
             "perflogs", "msocache", "system volume information", "node_modules", "__pycache__", "site-packages"}
SAMPLES = (0.2, 0.4, 0.6, 0.8)  # inside the pictures and sound, not at the ends: changing a tag (e.g. the filming
SAMPLE_BYTES = 65536            # time) rewrites only the header, at the start or the end
SEARCH_S = 60  # longest search (a network drive that does not answer must not hold the app up)
RESCAN_S = 15  # not searched again within this time, or RESCAN_X times as long as the last search took, unless a
RESCAN_X = 10  # drive came or went
CAMERA_NAME = re.compile(r"^[a-z]{0,5}[ _-]?\d{1,8}$", re.I)  # GX010001, MVI_0012, 00003: used again and again
TAG_BYTES = 100_000  # a changed tag changes the size by less than this
ONLINE_ONLY = 0x1000 | 0x400000  # a cloud file that is not on this computer: reading it would download it

_index: dict[str, tuple[int, float]] | None = None  # path -> (size, changed)
_last_scan: tuple[float, float, tuple] | None = None  # (when, how long it took, the drives there were)
_lock = threading.Lock()  # one search at a time (the app asks from several threads)


# ---------------------------------------------------------------- drives
def places() -> list[Path]:
    """Where to look: every connected drive (Windows), else the home folder and the mounted drives."""
    if sys.platform != "win32":
        return [p for p in (Path.home(), Path("/Volumes"), Path("/media"), Path("/mnt")) if p.is_dir()]
    import ctypes

    k = ctypes.windll.kernel32
    bits = k.GetLogicalDrives()
    # 2 removable, 3 fixed, 4 network, 6 RAM disk (not 5, CD/DVD)
    return [Path(f"{d}:\\") for i, d in enumerate(string.ascii_uppercase)
            if bits >> i & 1 and k.GetDriveTypeW(f"{d}:\\") in (2, 3, 4, 6)]


def volume(path: str | Path) -> tuple[str, str]:
    """(serial number, a name for people such as 'MyDrive, 1.8 TB') of the drive a file is on; ("", "") if unknown."""
    root = Path(path).anchor
    if sys.platform != "win32" or not root:
        return "", ""
    import ctypes
    import shutil

    name, serial = ctypes.create_unicode_buffer(261), ctypes.c_uint32()
    if not ctypes.windll.kernel32.GetVolumeInformationW(root, name, 261, ctypes.byref(serial), None, None, None, 0):
        return "", ""
    try:
        gb = shutil.disk_usage(root).total / 1024**3
        size = f"{gb / 1024:.1f} TB" if gb >= 1000 else f"{gb:.0f} GB"
    except OSError:
        size = ""
    return f"{serial.value:08X}", ", ".join(x for x in (name.value, size) if x)


# ---------------------------------------------------------------- what a video looks like
def _frame_count(path: str | Path) -> int:
    """The number of frames in the file's header (fast: no decoding); 0 if it cannot be read."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    finally:
        cap.release()


def mark(path: str | Path) -> str:
    """A fingerprint of the video's content: its size and a few samples from inside it. "" if it cannot be read
    (or only by downloading it from the cloud)."""
    try:
        st = os.stat(path)
        if getattr(st, "st_file_attributes", 0) & ONLINE_ONLY:
            return ""
        h = hashlib.blake2b(str(st.st_size).encode(), digest_size=16)
        with open(path, "rb") as f:
            for s in SAMPLES:
                f.seek(int(st.st_size * s))
                h.update(f.read(SAMPLE_BYTES))
        return h.hexdigest()
    except OSError:
        return ""


# ---------------------------------------------------------------- the memory
COLUMNS = ("stored", "name", "n_frames", "size", "mark", "path", "serial", "drive", "seen")
JOIN_COLUMNS = ("piece", "name", "n_frames", "size", "mark", "joined", "first_frame", "joined_frames", "seen")


def memory_file() -> Path:
    if os.environ.get("TADPRO_VIDEO_MEMORY"):
        return Path(os.environ["TADPRO_VIDEO_MEMORY"])
    project = Path(__file__).resolve().parents[3]  # <project>/tadpole_behavior/src/tadpole_behavior/videofind.py
    if (project / "tadpole_behavior" / "src").is_dir():
        return project / "database" / "video_memory.sqlite"
    return Path.home() / ".cache" / "tadpole_behavior" / "video_memory.sqlite"


def _key(path: str | Path) -> str:
    return str(path).replace("\\", "/").lower()


def _sql(query: str, values: tuple = (), write: bool = False, columns: tuple = COLUMNS) -> list[dict]:
    """Rows of the memory; [] when it cannot be opened (finding by name still works then). The query must ask for
    all `columns` in their order."""
    f = memory_file()
    if not write and not f.exists():
        return []
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(f, timeout=10)
        try:
            con.execute("CREATE TABLE IF NOT EXISTS videos (stored TEXT PRIMARY KEY, name TEXT, n_frames INTEGER, "
                        "size INTEGER, mark TEXT, path TEXT, serial TEXT, drive TEXT, seen TEXT)")
            con.execute("CREATE TABLE IF NOT EXISTS joins (piece TEXT PRIMARY KEY, name TEXT, n_frames INTEGER, "
                        "size INTEGER, mark TEXT, joined TEXT, first_frame INTEGER, joined_frames INTEGER, seen TEXT)")
            rows = [dict(zip(columns, r)) for r in con.execute(query, values).fetchall()]
            con.commit()
            return rows
        finally:
            con.close()
    except (OSError, sqlite3.Error):
        return []


def _recall(path: str | Path, n_frames: int | None = None) -> dict | None:
    """What is remembered of the video stored under this path (or last found there); by its name and number of
    frames if only one such video is known (e.g. a results folder from another computer)."""
    cols = ", ".join(COLUMNS)
    hit = _sql(f"SELECT {cols} FROM videos WHERE stored = ?", (_key(path),))
    if hit:
        return hit[0]
    hit = _sql(f"SELECT {cols} FROM videos WHERE lower(replace(path, '\\', '/')) = ?", (_key(path),)) or [
        r for r in _sql(f"SELECT {cols} FROM videos WHERE name = ?", (Path(_key(path)).name,))
        if n_frames and r["n_frames"] == int(n_frames)]
    return hit[0] if len({r["mark"] for r in hit}) == 1 else None


def remember(stored: str | Path, path: str | Path | None = None, n_frames: int | None = None,
             fresh: bool = False) -> bool:
    """Remember the video `path` (default: stored) as the one stored under `stored`. What was known is kept and only
    its place updated, unless fresh (an analysis: the video it used is the one). True if it is remembered."""
    path = Path(path or stored)
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size < MIN_BYTES:
        return False
    old = None if fresh else next(iter(_sql(f"SELECT {', '.join(COLUMNS)} FROM videos WHERE stored = ?",
                                            (_key(stored),))), None)
    if old and _key(old["path"]) == _key(path):
        return True
    m = old["mark"] if old else mark(path)
    if not m:
        return False
    n = int(n_frames or 0) or (old or {}).get("n_frames") or _frame_count(path)
    serial, drive = volume(path)
    _sql("INSERT OR REPLACE INTO videos VALUES (?,?,?,?,?,?,?,?,?)",
         (_key(stored), Path(_key(stored)).name, n, old["size"] if old else size, m, str(path), serial, drive,
          time.strftime("%Y-%m-%dT%H:%M:%S")), write=True)
    return True


def known_videos() -> list[dict]:
    """Every remembered video (COLUMNS)."""
    return _sql(f"SELECT {', '.join(COLUMNS)} FROM videos")


# ---------------------------------------------------------------- pieces that were joined and deleted
def _joins(where: str, value: str) -> list[dict]:
    return _sql(f"SELECT {', '.join(JOIN_COLUMNS)} FROM joins WHERE {where} = ?", (value,), columns=JOIN_COLUMNS)


def remember_join(parts, joined: str | Path) -> bool:
    """Note, before a recording's pieces are deleted, which part of the joined video each became (by its place and by
    its content), and remember the joined video. True only when all of it is really written down."""
    frames, total = [_frame_count(p) for p in parts], _frame_count(joined)
    if not frames or not all(frames) or sum(frames) != total or not remember(joined, n_frames=total, fresh=True):
        return False
    first = 0
    for p, n in zip(parts, frames):
        m = mark(p)
        if not m:
            return False
        _sql("INSERT OR REPLACE INTO joins VALUES (?,?,?,?,?,?,?,?,?)",
             (_key(p), Path(_key(p)).name, n, os.stat(p).st_size, m, str(joined), first, total,
              time.strftime("%Y-%m-%dT%H:%M:%S")), write=True)
        got = _joins("piece", _key(p))
        if not got or (got[0]["mark"], got[0]["joined"], got[0]["first_frame"]) != (m, str(joined), first):
            return False
        first += n
    return True


def joined_from(path: str | Path) -> dict | None:
    """What a deleted piece became: a row of JOIN_COLUMNS ('joined': the joined video as it was stored, 'first_frame':
    where the piece starts in it), or None. `path`: where the piece was, also when it had been moved before it was
    joined (then it is known by its content)."""
    if not path:
        return None
    hit = _joins("piece", _key(path))
    if not hit:
        known = _recall(path)
        hit = _joins("mark", known["mark"]) if known else []
    return hit[0] if hit else None


def locate_piece(path: str | Path, n_frames: int | None = None) -> tuple[Path | None, int]:
    """(the video that holds what was stored as `path`, the frame it starts at in it): the file itself wherever it is
    now, or the joined video its piece became; (None, 0) if neither is connected."""
    if path and not Path(path).is_file():
        whole = joined_from(path)
        if whole and (not n_frames or whole["n_frames"] == int(n_frames)):
            found = locate_video(whole["joined"], n_frames=whole["joined_frames"])
            if found is not None:
                return found, int(whole["first_frame"])
    return locate_video(path, n_frames=n_frames), 0


def learn(videos, stop: threading.Event | None = None) -> dict:
    """Remember the videos [(stored path, number of frames), ...] that are not yet: {"known", "new", "missing"}."""
    have = {r["stored"] for r in _sql(f"SELECT {', '.join(COLUMNS)} FROM videos")}
    out = {"known": 0, "new": 0, "missing": []}
    for stored, n in videos:
        if stop is not None and stop.is_set():
            break
        if _key(stored) in have:
            out["known"] += 1
        elif locate_video(stored, n_frames=n) is not None:  # remembers it
            out["new"] += 1
        else:
            out["missing"].append(str(stored))
    return out


# ---------------------------------------------------------------- the search
def _scan(roots: list[Path], limit_s: float = SEARCH_S) -> dict[str, tuple[int, float]]:
    """Every video file (1 MB or more) under the roots, all drives at the same time."""
    t_end = time.monotonic() + limit_s
    found: list[dict[str, tuple[int, float]]] = [{} for _ in roots]

    def walk(root: Path, into: dict) -> None:
        for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: None):
            if time.monotonic() > t_end:
                return
            dirnames[:] = [d for d in dirnames if not d.startswith(("$", ".")) and d.lower() not in SKIP_DIRS]
            for fn in filenames:
                stem, ext = os.path.splitext(fn.lower())
                if ext not in VIDEO_EXT or fn.startswith("._") or stem.endswith(".partial"):  # (still being joined)
                    continue
                p = os.path.join(dirpath, fn)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                if st.st_size >= MIN_BYTES and not getattr(st, "st_file_attributes", 0) & ONLINE_ONLY:
                    into[p] = (st.st_size, st.st_mtime)

    threads = [threading.Thread(target=walk, args=x, daemon=True) for x in zip(roots, found)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(max(0.0, t_end + 1 - time.monotonic()))
    return {p: v for d in found for p, v in dict(d).items()}


def _files(search: bool) -> dict[str, tuple[int, float]]:
    """The video files found in the last search; with search=True after a new one (none when that was just done with
    the same drives connected)."""
    global _index, _last_scan
    with _lock:
        if not search and _index is not None:
            return _index
        roots = places()
        drives = tuple(map(str, roots))
        t = time.monotonic()
        if search and _last_scan and _last_scan[2] == drives and t - _last_scan[0] < max(RESCAN_S, RESCAN_X * _last_scan[1]):
            return {}
        _index = _scan(roots)
        _last_scan = (time.monotonic(), time.monotonic() - t, drives)
        return _index


def _reconnected(known: dict) -> Path | None:
    """Where the video would be if its drive only has another letter now."""
    p = Path(known["path"])
    if not known["serial"] or not p.anchor:
        return None
    for root in places():
        if _key(root) != _key(p.anchor) and volume(root)[0] == known["serial"]:
            return root / p.relative_to(p.anchor)
    return None


def _changed_copy(path: str | Path, size: int, known: dict, n_frames: int | None) -> bool:
    """The remembered video, but not byte for byte (its tags changed, or compressed)? By name and number of frames."""
    names = {known["name"], Path(_key(known["path"])).name}
    if Path(_key(path)).name not in names:
        return False
    if CAMERA_NAME.match(Path(path).stem) and abs(size - known["size"]) > TAG_BYTES:
        return False
    n = int(n_frames or known["n_frames"] or 0)
    return n > 0 and _frame_count(path) == n


def _pick(files: dict[str, tuple[int, float]], name: str, known: dict | None, n_frames: int | None,
          size: int | None) -> Path | None:
    """The video among these files, or None (see the top of this file)."""
    def order(p: str):  # the same name first, then the most recently changed
        return os.path.basename(p).lower() != name, -files[p][1]

    if known:
        for p in sorted((p for p, v in files.items() if v[0] == known["size"]), key=order):
            if mark(p) == known["mark"]:
                return Path(p)
        return next((Path(p) for p in sorted(files, key=order)
                     if os.path.exists(p) and _changed_copy(p, files[p][0], known, n_frames)), None)
    named = sorted((p for p in files if os.path.basename(p).lower() == name and os.path.exists(p)), key=order)
    if size:
        named = [p for p in named if files[p][0] == int(size)] or named
    if n_frames:
        named = [p for p in named if _frame_count(p) == int(n_frames)]
    return Path(named[0]) if named else None


def locate_video(path: str | Path, size: int | None = None, n_frames: int | None = None,
                 elsewhere: bool = False) -> Path | None:
    """The video stored as `path`: there, or wherever it is now (moved, renamed, other drive letter), else None.
    elsewhere: another recording is known to be at that place now, so the video with this size or number of frames is
    looked for in all the others."""
    p = Path(str(path).replace("\\", "/")) if path else None
    if p is None:
        return None
    known = _recall(p, n_frames)
    if elsewhere and known and known["size"] != size and known["n_frames"] != n_frames:
        known = None  # what is remembered under this name is the other recording as well

    def is_it(q: Path | None) -> bool:
        try:
            if q is None or not q.is_file():
                return False
            size_now = q.stat().st_size
            return not known or size_now == known["size"] or _changed_copy(q, size_now, known, n_frames)
        except OSError:
            return False

    found = p if not elsewhere and is_it(p) else None
    if found is None and known:
        found = next((q for q in (Path(known["path"]), _reconnected(known)) if is_it(q)), None)
    if found is None:
        name = p.name.lower()
        found = _pick(_files(False), name, known, n_frames, size) or _pick(_files(True), name, known, n_frames, size)
    # by its name alone it may be another recording: not remembered; nor when two recordings share this place
    if found is not None and not elsewhere and (known or n_frames):
        remember(p, found, n_frames)
    return found


def explain_missing(path: str | Path, n_frames: int | None = None) -> str:
    """For people: why the video cannot be opened, and what to do."""
    whole = joined_from(path) if path and not Path(path).is_file() else None
    if whole:  # a piece that was deleted after joining: the joined video is the one to look for
        path, n_frames = whole["joined"], whole["joined_frames"]
    known = _recall(path, n_frames) if path else None
    name = Path(str(path).replace("\\", "/")).name if path else ""
    what = f"The video {name}" if name else "The video"
    if known and Path(path).is_file():
        return (f"The file {name} in {Path(path).parent} is not the video that was analyzed (another length), and that "
                "one is on none of the connected drives. If you made the video again, analyze it again.")
    if known and known["serial"]:
        last = Path(known["path"])
        if known["serial"] not in {volume(r)[0] for r in places()}:
            return (f"{what} was last on a drive that is not connected now: {known['drive'] or 'no name'} (it was "
                    f"{last.drive}). Connect that drive and try again.")
        return (f"{what} is on none of the connected drives. It was last in {last.parent}. It may have been deleted "
                "(look in the Recycle Bin), or be on another drive: connect that one and try again.")
    return f"{what} is on none of the connected drives. Connect the drive it is on and try again."
