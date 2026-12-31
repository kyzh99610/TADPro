"""Join the pieces of one recording into one video.

A GoPro splits a long recording into pieces ("chapters") of about 4 GB: GX012121.MP4, GX022121.MP4, GX032121.MP4 are
parts 1, 2 and 3 of recording 2121 (GH... for older cameras). A 17-18 min trial is usually 2 or 3 pieces. Pieces
named by hand the same way are recognised too: "44_1.MP4" + "44_2.MP4", and "video1_tad310_9-22.MP4" +
"video2_tad310_9-22.MP4".

    recs = find_recordings(folder)                  # one Recording per recording, pieces in order
    names = numbered_names(recs, "NM_Tad{n}_LvD_11-24-24", first=501, skip=[503])
    sheet = whiteboard_sheet(recs, out_png, names)  # the whiteboard of each recording, to check who is who
    join(rec, out_dir / f"{name}.mp4")              # stream copy: no re-encoding, no quality loss
    free_pieces(rec, out_dir / f"{name}.mp4")       # delete the pieces, once the joined video is exactly them

Joining copies the video data (about 10 GB for a 17-min 2.7K trial), so join() checks the free space first. The
analysis does not need joined files: it joins a GoPro recording's tracked pieces by itself. Joining gives one named
file per trial, which is easier to keep, view and share; with the pieces deleted (free_pieces) it takes no extra
space. The joined video holds the pieces' pictures and sound, not the camera's own motion-sensor track.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .alone import Alone, Busy  # noqa: F401 - Busy: for those who join or delete
from .hidden import NO_WINDOW

VIDEO_EXT = {".mp4", ".mov"}
NO_FFMPEG = ("The program that joins videos (ffmpeg) is not installed on this computer. Double-click 'Set up this "
             "computer.bat' in the project folder: it installs what is missing. Then start TADPro again")
GOPRO = re.compile(r"^(G[HXLP])(\d{2})(\d{4})$", re.I)  # GX012121: camera prefix, piece 01, recording 2121
SUFFIX = re.compile(r"^(.+?)[_ ](\d)$")  # 44_1, 44_2 (not "..._01-14-24": a date)
PREFIX = re.compile(r"^video(\d{1,2})[_\- ](.+)$", re.I)  # video1_tad310_9-22, video2_tad310_9-22


def _lock_file() -> Path:
    from .videofind import memory_file

    return memory_file().with_name("joining.lock")


# One TADPro at a time joins videos or deletes pieces, also when two windows are open or the expert tools run beside the
# app: the second one could take the video the first is still making for the finished one, delete the
# pieces, and the first, missing a piece, would then delete the video as well.
joining_alone = Alone(_lock_file, "Another TADPro window is joining videos or checking camera pieces at the moment. Wait "
                                  "until it is done, then try again.")


@dataclass
class Recording:
    key: str  # e.g. "GX2121", "44", "tad310_9-22"
    parts: list[Path]  # in piece order
    durations: list[float] = field(default_factory=list)  # seconds per piece (ffprobe; NaN if unknown)
    start: str = ""  # the camera's creation time of the first piece (ISO), "" if unknown

    @property
    def size(self) -> int:
        return sum(p.stat().st_size for p in self.parts)

    @property
    def duration(self) -> float:
        return float(sum(self.durations)) if self.durations else float("nan")


def unfinished(f: str | Path) -> bool:
    """A video that is still being joined (NAME.partial.mp4), or that was cut off in the middle of it."""
    return Path(f).stem.lower().endswith(".partial")


def _real_video(f: Path) -> bool:
    """Not a hidden file: drives used on a Mac carry "._<video>.mp4" files (4 KB of Mac metadata) next to each
    video, and Windows hidden / system files are left out too; nor one that is still being joined."""
    if f.name.startswith(".") or unfinished(f):
        return False
    try:
        return not (getattr(f.stat(), "st_file_attributes", 0) & 0x6)
    except OSError:
        return False


def _piece(stem: str) -> tuple[str, int] | None:
    """(recording key, piece number) for a piece's file name, or None for a file that is not a piece."""
    m = GOPRO.match(stem)
    if m:
        return f"{m.group(1).upper()}{m.group(3)}", int(m.group(2))
    m = PREFIX.match(stem)
    if m:
        return m.group(2), int(m.group(1))
    m = SUFFIX.match(stem)
    if m:
        return m.group(1), int(m.group(2))
    return None


def _ffprobe() -> str | None:
    return shutil.which("ffprobe")


def probe(path: Path) -> tuple[float, str]:
    """(duration in s, creation time) from the file header (fast: no decoding). (nan, "") if unknown."""
    exe = _ffprobe()
    if not exe:
        return float("nan"), ""
    try:
        r = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration:format_tags=creation_time",
                            "-of", "json", str(path)], capture_output=True, text=True, timeout=60,
                           creationflags=NO_WINDOW)
        fmt = json.loads(r.stdout or "{}").get("format", {})
        return float(fmt.get("duration", "nan")), str((fmt.get("tags") or {}).get("creation_time", ""))
    except (OSError, ValueError, subprocess.SubprocessError):
        return float("nan"), ""


def find_recordings(folder: str | Path, recursive: bool = False, with_probe: bool = True) -> list[Recording]:
    """The recordings in a folder that consist of 2 or more pieces, pieces in order, recordings in the order they
    were filmed (creation time, then name). Single files are left out (nothing to join)."""
    folder = Path(folder)
    files = sorted(folder.rglob("*") if recursive else folder.iterdir())
    groups: dict[tuple[str, str], list[tuple[int, Path]]] = {}
    for f in files:
        if not f.is_file() or f.suffix.lower() not in VIDEO_EXT or not _real_video(f):
            continue
        p = _piece(f.stem)
        if p is None:
            continue
        groups.setdefault((str(f.parent), p[0]), []).append((p[1], f))
    recs = []
    for (_, key), items in groups.items():
        items.sort()
        nums = [n for n, _ in items]
        if len(items) < 2 or nums != list(range(1, len(nums) + 1)):
            continue  # one piece, a repeated piece number, a gap or no first piece: not joined automatically
        rec = Recording(key, [f for _, f in items])
        if with_probe:
            info = [probe(f) for f in rec.parts]
            rec.durations = [d for d, _ in info]
            rec.start = info[0][1]
        recs.append(rec)
    recs.sort(key=lambda r: (r.start or "~", r.key))
    return recs


def left_out(folder: str | Path, recs: list[Recording]) -> list[Path]:
    """The camera's pieces in a folder that belong to none of the recordings found there: a recording with a piece
    missing (not copied from the card?), or one that was short enough for a single piece."""
    used = {p for r in recs for p in r.parts}
    try:
        files = sorted(Path(folder).iterdir())
    except OSError:
        return []
    return [f for f in files if f.suffix.lower() in VIDEO_EXT and GOPRO.match(f.stem) and f not in used
            and f.is_file() and _real_video(f)]


def on_camera_card(path: str | Path) -> bool:
    """On the camera's memory card, or another drive that can be taken out: nothing is ever deleted there."""
    p = Path(path).resolve()
    if any(x.upper() == "DCIM" for x in p.parts):
        return True
    if sys.platform != "win32" or not p.anchor:
        return False
    import ctypes

    return ctypes.windll.kernel32.GetDriveTypeW(p.anchor) == 2


def numbered_names(recs: list[Recording], template: str, first: int, skip: list[int] | tuple = ()) -> list[str]:
    """Trial names in recording order: template with {n} = first, first+1, ... leaving out the numbers in skip
    (e.g. a tadpole taken out, whose recording is not in the folder)."""
    out, n = [], first
    for _ in recs:
        while n in set(skip):
            n += 1
        out.append(template.format(n=n))
        n += 1
    return out


# ---------------------------------------------------------------- the whiteboard
def _upside_down(scene) -> bool:
    """Is the writing on the board upside down in the picture? The lab's dish always lies the same way to the person
    who holds the board, so the one quarter of the dish unlike the other three (the light or the green one) tells how
    the camera was turned: at the top right it was held the other way round."""
    import numpy as np

    h, w = scene.shape[:2]
    quarter = {}
    for name, (sx, sy) in {"tl": (-1, -1), "tr": (1, -1), "bl": (-1, 1), "br": (1, 1)}.items():
        x, y = int(w * (0.5 + sx * 0.09)), int(h * (0.5 + sy * 0.16))
        quarter[name] = np.median(scene[max(0, y - 4):y + 5, max(0, x - 4):x + 5].reshape(-1, 3), axis=0)
    unlike = {n: min(np.abs(quarter[n] - quarter[m]).max() for m in quarter if m != n) for n in quarter}
    odd = max(unlike, key=unlike.get)
    return odd == "tr" and unlike[odd] > 20


def whiteboard(rec: Recording):
    """The picture that shows the recording's whiteboard best (whiteboards); None if the video cannot be read."""
    pics, best = whiteboards(rec)
    return pics[best] if pics else None


def whiteboards(rec: Recording, seconds: float = 36.0) -> tuple[list, int]:
    """The moments of the recording's first seconds with the whiteboard, the right way up (BGR pictures, 960 wide), and
    which of them shows it best: the board is what covers the dish, and of the moments it covers most, the sharpest is
    taken. If the board goes on above that picture, its first line, the tadpole's number, can be cut off: then the
    sharpest moment with the board's upper edge in view, if there is one. Without a board the first picture; ([], 0)
    if the video cannot be read."""
    import cv2
    import numpy as np

    from .io import keyframes

    pics = keyframes(rec.parts[0], 0.0, seconds)
    if not pics:
        cap = cv2.VideoCapture(str(rec.parts[0]))
        ok, img = cap.read()
        cap.release()
        if not ok:
            return [], 0
        pics = [cv2.resize(img, (960, max(2, int(img.shape[0] * 960 / img.shape[1]))), interpolation=cv2.INTER_AREA)]
    small = np.stack([cv2.blur(cv2.resize(p, (160, 90), interpolation=cv2.INTER_AREA), (3, 3)) for p in pics]).astype(int)
    light = small.mean((1, 2, 3))
    lit = light > 0.6 * np.median(light[:max(5, len(pics) // 2)])  # not the seconds with the room light off
    if not lit.any():
        lit[:] = True
    scene = np.median(small[lit], axis=0)
    turned = _upside_down(scene)
    other = np.abs(small - scene).max(3) > 45
    cover = np.where(lit, other.mean((1, 2)), 0.0)
    first = last = best = 0
    if cover.max() >= 0.12:
        def sharp(k: int) -> float:
            g = cv2.cvtColor(pics[k], cv2.COLOR_BGR2GRAY)
            m = cv2.resize(other[k].astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            edges = np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.2), cv2.CV_32F))
            return edges[m].mean() * cover[k] ** 0.5

        first = last = best = max(np.flatnonzero(cover >= 0.7 * cover.max()).tolist(), key=sharp)
        color = np.median(small[best][other[best]], axis=0)
        while first > 0 and cover[first - 1] >= 0.25 * cover[best]:
            first -= 1
        while last + 1 < len(pics) and cover[last + 1] >= 0.25 * cover[best]:
            last += 1
        rows = other.mean(2)[:, ::-1] if turned else other.mean(2)
        cut = rows[:, :4].mean(1) > 0.5 * np.median(rows, axis=1)  # the board goes on above the picture
        whole = [k for k in range(first, last + 1) if not cut[k] and cover[k] >= 0.55 * cover[best]
                 and np.abs(np.median(small[k][other[k]], axis=0) - color).max() < 40]
        if cut[best] and whole:
            best = max(whole, key=sharp)
    held = range(max(first, best - 6), min(last, best + 6) + 1)
    return [cv2.rotate(pics[k], cv2.ROTATE_180) if turned else pics[k] for k in held], held.index(best)


def whiteboard_sheet(recs: list[Recording], out_png: str | Path, names: list[str] | None = None,
                     width: int = 720) -> Path:
    """A picture of each recording's whiteboard, labeled with the recording and the proposed name, to check that the
    names are in the right order."""
    import cv2
    import numpy as np

    rows = []
    for i, rec in enumerate(recs):
        img = whiteboard(rec)
        if img is None:
            img = np.full((9 * width // 16, width, 3), 255, np.uint8)
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
        label = f"{rec.key}: {len(rec.parts)} pieces, {rec.duration / 60:.1f} min"
        if names:
            label += f"  ->  {names[i]}"
        bar = np.full((34, width, 3), 255, np.uint8)
        cv2.putText(bar, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)
        rows.append(np.vstack([bar, img]))
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    from .arena import write_image

    write_image(out_png, np.vstack(rows))  # also non-ASCII paths
    return out_png


def _clock_errors():
    # How far behind the clock of your own camera is, e.g. [timedelta(days=3650, hours=5)]: found by comparing the
    # start times on the whiteboards with the camera's. Used only when it gives the date in the trial's name.
    return []


CLOCK_ERRORS = _clock_errors()
_NAME_DATE = re.compile(r"(?<!\d)(\d{1,2})[-_.](\d{1,2})[-_.](\d{2}|\d{4})(?!\d)")  # the lab's month-day-year


def dates_in(name: str) -> list:
    """The dates written in a folder or trial name, month-day-year as the lab writes them (11-24-24, 4.17.24,
    02_09_24, 11-24-2024)."""
    from datetime import date

    out = []
    for mo, da, yr in _NAME_DATE.findall(name):
        y = int(yr) + (2000 if len(yr) == 2 else 0)
        try:
            out.append(date(y, int(mo), int(da)))
        except ValueError:
            pass
    return out


def filmed_at(rec: Recording, *names: str):
    """When the recording was filmed (local time, as a datetime), and a plain note ("" when nothing was changed).

    The camera writes its own clock into every piece. A GoPro whose clock was never set, or was reset when its
    battery ran flat, counts from a default date instead (some years back). So the date in the trial
    or folder name wins: when the camera's date is more than 2 days from it, the camera date is replaced by the
    name's date: by a known clock error (CLOCK_ERRORS) when that lands on it, which also fixes the time of day;
    otherwise by whole days (the time of day stays the camera's). The first name with exactly
    one date is used; None when the camera time is unknown and no name has a date."""
    from datetime import datetime, timedelta

    cam = None
    if rec.start:
        try:
            cam = datetime.fromisoformat(rec.start.replace("Z", "")[:19])  # GoPro writes local time
        except ValueError:
            cam = None
    for n in names:
        d = dates_in(n or "")
        if len(d) != 1:
            continue
        if cam is None:
            return datetime(d[0].year, d[0].month, d[0].day, 12, 0), "no camera time: noon on the date in the name"
        if abs((cam.date() - d[0]).days) <= 2:
            return cam, ""
        for off in CLOCK_ERRORS:  # a known camera clock error that lands on the name's date: exact time too
            if (cam + off).date() == d[0]:
                return cam + off, (f"the camera's clock said {cam:%b} {cam.day}, {cam:%Y %H:%M}; corrected by its "
                                   "known error")
        fixed = cam + timedelta(days=(d[0] - cam.date()).days)
        return fixed, (f"the camera's clock said {cam:%b} {cam.day}, {cam:%Y}, so the date in the name is used (the time "
                       "of day is the camera's)")
    return cam, ""


def _really_on_the_drive(path: Path) -> None:
    """Wait until a video is written to its drive and let go of what the computer's memory still holds of it, so that
    what is read next comes from the drive itself: a copy in memory would look fine on a failing drive.
    OSError when the drive reports a problem, PermissionError while another program has the video open."""
    with open(path, "r+b") as h:
        os.fsync(h.fileno())
    if sys.platform == "win32":  # opening a file without buffering drops it from Windows' memory
        import ctypes
        from ctypes import wintypes

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateFileW.restype = wintypes.HANDLE
        k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                  wintypes.DWORD, wintypes.HANDLE]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        read, share_all, open_existing, no_buffering = 0x80000000, 7, 3, 0x20000000
        h = k.CreateFileW(str(path), read, share_all, None, open_existing, no_buffering, None)
        if h not in (None, wintypes.HANDLE(-1).value):
            k.CloseHandle(h)


def join(rec: Recording, out: str | Path, overwrite: bool = False, filmed=None, check: bool = True,
         log=None, stop=None, progress=None) -> Path:
    """_join, by one TADPro at a time (Busy while another one joins or deletes)."""
    with joining_alone:
        return _join(rec, out, overwrite, filmed, check, log, stop, progress)


def _join(rec: Recording, out: str | Path, overwrite: bool, filmed, check: bool, log, stop, progress) -> Path:
    """Join a recording's pieces into one file by stream copy (ffmpeg concat: no re-encoding). Checks the free
    space first, writes <out>.partial.mp4 and renames it when done, and checks the joined length against the
    pieces' total. Never touches the pieces. filmed (a local datetime, see filmed_at; by default from the joined
    file's name, then the pieces' folder name) is written into the joined video, so Windows shows when it was
    filmed ("Media created"), and its 'Date modified' is set to the end of the recording, as the camera does.
    check (default): before the file gets its name, every video and sound packet is compared
    with the pieces' (check_join); a file that is not exactly its pieces is deleted and an error raised. The pieces
    are read for the check while they are copied (once from the disk or card, not twice), the joined file from its
    drive, not from the computer's memory. log(text) receives the
    check's result, progress(step, share) how far it is: step 'join' (copying), then 'check'. stop (a
    threading.Event): ends ffmpeg and deletes the part made."""
    from datetime import timedelta, timezone

    out = Path(out)
    tell = progress or (lambda step, share: None)
    if filmed is None:
        filmed, _ = filmed_at(rec, out.stem, rec.parts[0].parent.name)
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} already exists")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(NO_FFMPEG)
    out.parent.mkdir(parents=True, exist_ok=True)
    need = rec.size * 1.02 + 200e6
    free = shutil.disk_usage(out.parent).free
    if free < need:
        raise OSError(f"not enough free space on {out.anchor or out.parent}: {free / 1e9:.1f} GB free, "
                      f"{need / 1e9:.1f} GB needed for {out.name}")
    if any(out.resolve().parent == p.resolve().parent and out.name.lower() == p.name.lower() for p in rec.parts):
        raise ValueError("the joined file would replace one of its pieces")
    lst = out.with_name(out.name + ".pieces.txt")
    # ffmpeg's list: a ' in a folder name (Lab's GoPro) is written '\'' (close, escaped quote, open again)
    lst.write_text("".join("file '" + p.resolve().as_posix().replace("'", "'\\''") + "'\n" for p in rec.parts),
                   encoding="utf-8")
    tmp = out.with_name(out.stem + ".partial" + out.suffix)
    meta = []
    if filmed is not None:  # MP4 times are UTC: convert the local filming time, so Windows shows it back as local
        meta = ["-metadata", "creation_time=" + filmed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000000Z")]
    given_up = threading.Event()  # the copying failed or was stopped: the pieces need not be read any further
    reader = ThreadPoolExecutor(1)
    try:
        if stop is not None and stop.is_set():
            raise RuntimeError("joining stopped")
        proc = subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                                 "-i", str(lst), "-map", "0:v:0", "-map", "0:a?", "-c", "copy", *meta, str(tmp)],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                creationflags=NO_WINDOW)
        pieces = reader.submit(lambda: [_packets(p, stop=given_up) for p in rec.parts]) if check else None
        while True:
            try:
                _, err = proc.communicate(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                if stop is not None and stop.is_set():
                    proc.kill()
                    proc.communicate()
                    raise RuntimeError("joining stopped") from None
                try:
                    tell("join", min(1.0, os.stat(tmp).st_size / max(1, rec.size)))
                except OSError:  # not there yet
                    pass
        if proc.returncode:
            raise RuntimeError(f"ffmpeg failed: {(err or '').strip()[-500:]}")
        got, _ = probe(tmp)
        want = rec.duration
        if want == want and got == got and abs(got - want) > 1.5:  # both known (not NaN)
            raise RuntimeError(f"joined length {got:.1f} s differs from the pieces' {want:.1f} s")
        if check:
            tell("check", 0.0)
            _patiently(lambda: _really_on_the_drive(tmp))
            c = check_join(rec, tmp, progress=lambda share: tell("check", share), stop=stop, pieces=pieces.result())
            if log:
                log(f"{out.name}: {c['message']}")
            if not c["ok"]:
                raise RuntimeError(f"{out.name} was not exactly the same as its pieces ({c['message']}), so it was deleted. The "
                                   "pieces are still there: join them again")
        if filmed is not None:
            end = (filmed + timedelta(seconds=got if got == got else 0)).timestamp()
            os.utime(tmp, (end, end))
        tmp.replace(out)
    finally:
        given_up.set()
        reader.shutdown(wait=True)
        lst.unlink(missing_ok=True)
        if tmp.exists():
            tmp.unlink()
    return out


# What a session folder's name says about every trial in it, which the trial names must keep: the drug and when
# (preFLX, postpCPA, Pre_pCPA, pre-pcpa, ... or just FLX / pCPA) and the test number (Trial2, trial 2).
_DRUG_TAG = re.compile(r"(pre|post)?[\s_\-]*(p?cpa|flx)", re.I)
_TRIAL_TAG = re.compile(r"trial[\s_\-]*(\d+)", re.I)


def name_tags(folder_name: str) -> list[str]:
    """The tags a session folder's name gives every trial in it, written the way the results database reads them
    (database.factors_from_name): the drug and when ('preFLX', 'postFLX', 'prepCPA', 'postpCPA', or 'FLX' / 'pCPA'
    alone) and the test number ('Trial2'). [] when the name has none."""
    tags = []
    m = _DRUG_TAG.search(folder_name)
    if m:
        tags.append((m.group(1) or "").lower() + ("FLX" if m.group(2).lower() == "flx" else "pCPA"))
    m = _TRIAL_TAG.search(folder_name)
    if m:
        tags.append(f"Trial{int(m.group(1))}")
    return tags


def _packets(path: Path, progress=None, stop=None) -> dict:
    """{'video': [(size, keyframe, md5, place in the file), ...], 'audio': [...], 'codec': 'h264'} for the first video
    and audio stream of a file (one pass, no decoding). progress(bytes read so far); stop (an Event) ends it."""
    exe = _ffprobe()
    if not exe:
        raise RuntimeError(NO_FFMPEG)
    r = subprocess.run([exe, "-v", "error", "-show_entries", "stream=index,codec_type,codec_name", "-of", "json",
                        str(path)], stdin=subprocess.DEVNULL, capture_output=True, text=True, creationflags=NO_WINDOW)
    out: dict = {"video": [], "audio": [], "codec": ""}
    rows: dict[str, list] = {}  # stream number -> its list in out
    for st in json.loads(r.stdout or "{}").get("streams", []):
        kind = st.get("codec_type")
        if kind in ("video", "audio") and not any(x is out[kind] for x in rows.values()):
            rows[str(st.get("index"))] = out[kind]
            if kind == "video":
                out["codec"] = st.get("codec_name", "")
    proc = subprocess.Popen([exe, "-v", "error", "-show_entries", "packet=stream_index,size,pos,flags,data_hash",
                             "-show_data_hash", "MD5", "-of", "compact=p=0", str(path)], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                            creationflags=NO_WINDOW)
    read, other = 0, []
    try:
        for k, line in enumerate(proc.stdout):
            d = dict(x.split("=", 1) for x in line.strip().split("|") if "=" in x)
            if not d.get("stream_index", "").isdigit():
                other += [line.strip()] if line.strip() else []
                continue
            size = int(d.get("size") or 0)
            read += size
            if d["stream_index"] in rows:
                pos = d.get("pos", "")
                rows[d["stream_index"]].append((size, "K" in d.get("flags", ""), d.get("data_hash", ""),
                                                int(pos) if pos.isdigit() else -1))
            if k % 1000 == 0:
                if stop is not None and stop.is_set():
                    raise RuntimeError("joining stopped")
                if progress is not None:
                    progress(read)
    finally:
        if proc.poll() is None and sys.exc_info()[0] is not None:
            proc.kill()
        proc.stdout.close()
        proc.wait()
    if proc.returncode:
        raise RuntimeError(f"ffprobe could not read {Path(path).name}: {' '.join(other)[-300:]}")
    return out


def _inserted_header(big: bytes, small: bytes, codec: str) -> bytes | None:
    """What joining put into a keyframe: `big` is `small` byte for byte with one block added, and that block holds
    nothing but the stream's own header units (H.264: sequence and picture parameter sets; H.265 also the video
    parameter set). None when that is not so."""
    import numpy as np

    n = len(big) - len(small)
    if n <= 0:
        return None
    a, b = np.frombuffer(big, np.uint8, len(small)), np.frombuffer(small, np.uint8)
    differ = np.flatnonzero(a != b)
    k = int(differ[0]) if len(differ) else len(small)
    for at in range(k, max(-1, k - 5), -1):  # the block may start with the same bytes as what follows it
        if big[at + n:] != small[at:]:
            return None
        block, i, units = big[at:at + n], 0, 0
        while i + 5 <= n:
            size, first = int.from_bytes(block[i:i + 4], "big"), block[i + 4]
            header = (first >> 1) & 0x3F in (32, 33, 34) if codec == "hevc" else first & 0x1F in (7, 8, 13)
            if size < 1 or not header:
                break
            i, units = i + 4 + size, units + 1
        if i == n and units:
            return block
    return None


def _byte_stream(packet: bytes) -> bytes | None:
    """An MP4 video packet as the plain H.264 / H.265 byte stream a decoder reads: a start code before each unit instead
    of its length. Two packets with the same byte stream are the same picture, however they are cut into units. None
    when the packet is not made of whole units."""
    out, i = bytearray(), 0
    while i + 4 <= len(packet):
        size = int.from_bytes(packet[i:i + 4], "big")
        if size < 1 or i + 4 + size > len(packet):
            return None
        out += b"\0\0\0\1" + packet[i + 4:i + 4 + size]
        i += 4 + size
    return bytes(out) if out and i == len(packet) else None


def _keyframe_images(path: Path) -> list[str]:
    """The md5 of every decoded keyframe of the first video stream (decodes keyframes only)."""
    exe = shutil.which("ffmpeg")
    r = subprocess.run([exe, "-v", "error", "-skip_frame", "nokey", "-i", str(path), "-map", "0:v:0", "-f", "framemd5",
                        "-"], capture_output=True, text=True, creationflags=NO_WINDOW)
    return [x.split(",")[-1].strip() for x in r.stdout.splitlines() if x and not x.startswith("#")]


def check_join(rec: Recording, joined: str | Path, progress=None, stop=None, pieces: list | None = None) -> dict:
    """Is the joined file exactly its pieces, in order? Every sound packet and every video packet must be byte-identical to the
    pieces', in the same order. Two differences are allowed. (1) The HERO9 ends a recording with an "end of stream" mark
    inside the last frame's unit; joining gives the mark a unit of its own: the same bytes, other lengths (_byte_stream; before, TADPro refused every HERO9 H.264 recording). (2) Joining H.264 adds the stream's header data to
    each keyframe (the same few bytes each time). That is read from the bytes themselves (the keyframe
    is the piece's with that one block added, and the block is only header units: _inserted_header), which takes
    seconds; a keyframe changed in another way is decoded, as before, and must give the identical picture.
    progress(share done), stop (an Event), pieces: the pieces' _packets when they were read already.
    Returns {'ok', 'video', 'identical', 'recut', 'keyframes_rewritten', 'extra_bytes', 'decoded', 'audio',
    'message'}."""
    joined = Path(joined)
    size = {p: p.stat().st_size for p in [joined] + ([] if pieces else list(rec.parts))}
    done = dict.fromkeys(size, 0)
    sides = [[joined], [p for p in size if p != joined]]

    def read(p: Path) -> dict:
        def so_far(n: int) -> None:
            done[p] = n
            if progress is not None:  # both are read at the same time, often from different drives: the slower counts
                progress(min(min(1.0, sum(done[q] for q in s) / max(1, sum(size[q] for q in s))) for s in sides if s))

        return _packets(p, so_far, stop)

    with ThreadPoolExecutor(1) as ex:  # the joined video and its pieces at the same time
        rest = ex.submit(lambda: pieces or [read(p) for p in rec.parts])
        big = read(joined)
        parts = rest.result()
    small = {"video": [(k, *x) for k, p in enumerate(parts) for x in p["video"]],
             "audio": [x for p in parts for x in p["audio"]]}
    res = {"ok": False, "video": len(big["video"]), "identical": 0, "recut": 0, "keyframes_rewritten": 0, "extra_bytes": [],
           "decoded": False, "audio": len(big["audio"])}
    if len(big["video"]) != len(small["video"]) or len(big["audio"]) != len(small["audio"]):
        res["message"] = (f"packet counts differ: video {len(big['video'])} vs {len(small['video'])} in the pieces, "
                          f"sound {len(big['audio'])} vs {len(small['audio'])}")
        return res
    if not big["video"]:
        res["message"] = "there is no video in it"
        return res
    if [x[2] for x in big["audio"]] != [x[2] for x in small["audio"]]:
        res["message"] = "the sound differs from the pieces'"
        return res
    extra, headers = set(), set()
    files = [open(p, "rb") for p in (joined, *rec.parts)]
    try:
        for (sb, kb, hb, at), (part, ss, ks, hs, was) in zip(big["video"], small["video"]):
            if hb == hs:
                res["identical"] += 1
            elif kb and ks:
                res["keyframes_rewritten"] += 1
                extra.add(sb - ss)
                if at < 0 or was < 0:
                    headers.add(None)
                    continue
                files[0].seek(at)
                files[1 + part].seek(was)
                headers.add(_inserted_header(files[0].read(sb), files[1 + part].read(ss), big["codec"]))
            else:
                mine = theirs = None
                if kb == ks and at >= 0 and was >= 0:
                    files[0].seek(at)
                    files[1 + part].seek(was)
                    mine, theirs = _byte_stream(files[0].read(sb)), _byte_stream(files[1 + part].read(ss))
                if mine is None or mine != theirs:
                    res["message"] = "a video packet that is not a keyframe differs from the pieces'"
                    return res
                res["recut"] += 1
    finally:
        for f in files:
            f.close()
    res["extra_bytes"] = sorted(extra)
    if len(extra) > 1:
        res["message"] = f"keyframes changed by different amounts ({sorted(extra)} bytes)"
        return res
    if None in headers or len(headers) > 1:  # not simply the header added: the pictures decide
        res["decoded"] = True
        mine = _keyframe_images(joined)
        theirs = [h for p in rec.parts for h in _keyframe_images(p)]
        if not mine or mine != theirs:
            res["message"] = "keyframes do not decode to the same pictures as the pieces'"
            return res
    res["ok"] = True
    res["message"] = (f"identical to its pieces: {res['video']} video packets"
                      + (f" ({res['keyframes_rewritten']} keyframes carry {res['extra_bytes'][0]} bytes of stream header "
                         + ("and decode to the same pictures)" if res["decoded"] else "more)")
                         if res["keyframes_rewritten"] else "") + f", {res['audio']} sound packets")
    return res


# ---------------------------------------------------------------- joined already? the pieces can go
def _first_packets(path: Path, n: int = 6) -> list[tuple[str, str]]:
    """The first video packets: [('K' or '', md5), ...] (reads only the start of the file)."""
    r = subprocess.run([_ffprobe() or "ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", f"%+#{n}",
                        "-show_entries", "packet=flags,data_hash", "-show_data_hash", "MD5", "-of", "json", str(path)],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, creationflags=NO_WINDOW)
    try:
        return [("K" if "K" in p.get("flags", "") else "", p.get("data_hash", ""))
                for p in json.loads(r.stdout or "{}").get("packets", [])]
    except ValueError:
        return []


def _starts_alike(piece: Path, video: Path) -> bool:
    """Do both begin with the same frames? (Two recordings never do: the pictures differ in their noise.)"""
    a, b = _first_packets(piece), _first_packets(video)
    same = [x[1] == y[1] for x, y in zip(a, b) if not x[0] and not y[0]]
    return len(a) == len(b) and len(same) >= 1 and all(same)


def joined_video(rec: Recording, folders: tuple | list = (), only_here: bool = False) -> tuple[Path | None, str]:
    """(the joined video there is of this recording already, or None; a note when it is on a drive that is not
    connected). Looked for among the videos TADPro remembers (every analyzed one, wherever it was moved to) and in
    `folders` (only_here: just in these): as long and as big as the pieces together, and beginning with the same
    frames. Quick, and enough to show it; before anything is deleted free_pieces() compares all of it."""
    from . import videofind as V

    try:
        total, n = rec.size, sum(V._frame_count(p) for p in rec.parts)
    except OSError:
        return None, ""
    mine = {V._key(p) for p in rec.parts}
    away = ""
    known = {}
    for v in ([] if only_here else V.known_videos()):
        if v["n_frames"] == n and abs(v["size"] / total - 1) < 0.005 and V._key(v["path"]) not in mine:
            known[V._key(v["path"])] = v
    drives = {V.volume(r)[0] for r in V.places()} if known else set()
    for v in known.values():
        p = Path(v["path"])
        if not p.is_file():
            if v["serial"] and drives and v["serial"] not in drives:
                away = f"joined already as {p.name}, on a drive that is not connected ({v['drive'] or p.anchor})"
                continue
            p = V.locate_video(v["path"], n_frames=n)
        if p is not None and p.is_file() and _starts_alike(rec.parts[0], p):
            return p, ""
    for d in folders:
        try:
            files = [f for f in Path(d).iterdir() if f.suffix.lower() in VIDEO_EXT and _real_video(f)]
        except OSError:
            continue
        for f in files:
            if V._key(f) not in mine and abs(f.stat().st_size / total - 1) < 0.005 and V._frame_count(f) == n \
                    and _starts_alike(rec.parts[0], f):
                return f, ""
    return None, away


class NotFreed(RuntimeError):
    """The camera's pieces were kept; the message says why."""


def _written(joined: Path) -> None:
    """NotFreed unless the joined video is certainly on its drive (a write-protected one was written long ago)."""
    if not os.access(joined, os.W_OK):
        return
    try:
        _patiently(lambda: _really_on_the_drive(joined))
    except PermissionError:
        raise NotFreed(f"{joined.name} is open in another program, or its drive is write-protected: close the program, "
                       "then try again") from None
    except OSError as e:
        raise NotFreed(f"the drive of {joined.name} reports a problem ({e.strerror or e}): look at that drive "
                       "first") from None


def piece_state(rec: Recording) -> list[tuple[int, int]]:
    """Each piece's size and time of change: the same later = nothing has touched them since."""
    return [(p.stat().st_size, p.stat().st_mtime_ns) for p in rec.parts]


def _patiently(do) -> None:
    """do(), again after a moment while Windows refuses it: a virus scanner or the search index may be reading the
    file. Raises when it is still refused after 5 s: then a program has it open."""
    for wait in (0.2, 0.6, 1.2, 3.0, 0.0):
        try:
            return do()
        except PermissionError:
            if not wait:
                raise
            time.sleep(wait)


def _note_deleted(p: Path, size: int, joined: Path) -> None:
    """One line per deleted piece in a plain text file next to the database, for people (videofind.remember_join keeps
    the same for the program)."""
    from .videofind import memory_file

    f = memory_file().with_name(DELETED_PIECES)
    try:
        new = not f.exists()
        with open(f, "a", encoding="utf-8") as h:
            if new:
                h.write("Camera pieces TADPro deleted after joining them. Each joined video was compared with its pieces "
                        "completely before.\nWhen, the piece and its size, the joined video that holds it now.\n\n")
            h.write(f"{time.strftime('%Y-%m-%d %H:%M')}  {p}  ({size / 1e9:.2f} GB)  ->  {joined}\n")
    except OSError:
        pass  # the memory of the program has it


DELETED_PIECES = "Deleted camera pieces.txt"


def free_pieces(rec: Recording, joined: str | Path, state: list | None = None, log=None, progress=None,
                stop=None) -> int:
    """_free_pieces, by one TADPro at a time (Busy while another one joins or deletes)."""
    with joining_alone:
        return _free_pieces(rec, joined, state, log, progress, stop)


def _free_pieces(rec: Recording, joined: str | Path, state: list | None, log, progress, stop) -> int:
    """Delete a recording's pieces now that they are joined, and return the bytes freed; the joined video stays.

    Only when the joined video is exactly its pieces: check_join compares all of it here, unless `state` (piece_state
    from before join()) says that join() has just done so on these very files. Kept (NotFreed, with the reason) when
    it is not, when a piece is open in another program (then none is deleted), and always on the camera's card. They
    are deleted for good: in the Recycle Bin they would still take the space. Which piece became which part of the
    joined video is remembered first (videofind.remember_join), so results measured from the pieces keep working."""
    from .videofind import remember_join

    joined = Path(joined)
    if unfinished(joined):  # another TADPro may still be making it, and deletes it when it cannot finish
        raise NotFreed(f"{joined.name} is an unfinished joined video: join the pieces again")
    if not all(GOPRO.match(p.stem) for p in rec.parts):  # tad_1.mp4 and tad_2.mp4 can be two trials
        raise NotFreed("only the camera's own files (named like GX010001) are deleted")
    if any(on_camera_card(p) for p in rec.parts):
        raise NotFreed("they are on the camera's card (or a USB stick), where TADPro deletes nothing")
    if not joined.is_file():
        raise NotFreed(f"the joined video {joined.name} is not there")
    if any(os.path.samefile(joined, p) for p in rec.parts):
        raise NotFreed("the joined video is one of the pieces")
    now = piece_state(rec)
    if state is None:
        if not rec.durations or any(d != d for d in rec.durations):
            rec.durations = [probe(p)[0] for p in rec.parts]
        got, want = probe(joined)[0], rec.duration
        if got == got and want == want and abs(got - want) > 1.5:
            raise NotFreed(f"the joined video is {got:.0f} s long, its pieces {want:.0f} s")
        _written(joined)  # it may have been copied or joined a moment ago
        c = check_join(rec, joined, progress=progress, stop=stop)
        if log is not None:
            log(f"{joined.name}: {c['message']}")
        if not c["ok"]:
            raise NotFreed(f"the joined video is not exactly its pieces ({c['message']})")
    if piece_state(rec) != (state or now):
        raise NotFreed("a piece was changed in the meantime")
    _written(joined)
    if not remember_join(rec.parts, joined):
        raise NotFreed("TADPro could not note which joined video they became (is the database folder writable?)")
    size, p = rec.size, rec.parts[0]
    try:
        for p in rec.parts:  # Windows refuses this for a file that is open somewhere: then none is deleted
            _patiently(lambda: os.rename(p, p))
        for p, (piece, _) in zip(rec.parts, now):
            if not os.access(p, os.W_OK):  # write-protected
                os.chmod(p, stat.S_IWRITE)
            _patiently(p.unlink)
            _note_deleted(p, piece, joined)
    except OSError:
        raise NotFreed(f"{p.name} is in use: close the program that has it open (or TADPro, and open it again), "
                       "then try again") from None
    return size


TESTS_IN_NAMES = {"lvd": "LvD", "gvl": "GvL"}
_DATE = re.compile(r"(?<!\d)(\d{1,2})[-_.](\d{1,2})[-_.](\d{2,4})(?!\d)")
_TEST = re.compile(r"LvD|GvL|light[\s_\-]*vs?[\s_\-]*dark|green[\s_\-]*vs?[\s_\-]*light", re.I)
_NOT_TADPOLES = re.compile(r"(?<![A-Za-z])(?:st|stage|day|batch|clutch|round|v)[\s_\-.]*\d{1,2}(?!\d)", re.I)
_NUMBERS = re.compile(r"(?<!\d)\d{1,4}(?:\s*[-+&,]\s*(?:\d{1,4}(?!\d)|[#?xX](?![A-Za-z0-9])))*(?![A-Za-z\d])")


def tadpoles_in(folder_name: str) -> tuple[list[tuple[str, int]], bool]:
    """The tadpoles a session folder's name gives, ([(group, number), ...] by number, is its range left open?):
    'LabAIVF511+515-516_NM513-514_GvL_11-25-24' -> 511 LabAIVF, 513 NM, 514 NM, 515 LabAIVF, 516 LabAIVF;
    'LabA-IVF_533-#_GvL_12-18-24' (the last number not known when the folder was named) -> 533 LabAIVF, open.
    ([], False) if it names none: dates, drugs, test numbers and stages are never read as tadpoles."""
    s = folder_name
    for other in (_DATE, _DRUG_TAG, _TRIAL_TAG, _TEST, _NOT_TADPOLES):
        s = other.sub(" ", s)
    found: dict[int, str] = {}
    open_end, group, end = False, "", 0
    for m in _NUMBERS.finditer(s):
        words = re.sub(r"tad(?:pole)?s?", "", s[end:m.start()], flags=re.I)
        group = re.sub(r"[^A-Za-z]", "", words) or group or "Tad"
        end, last, sign = m.end(), None, ""
        for part in re.findall(r"\d+|[-+&,]|[#?xX]", m.group()):
            if part in "-+&,":
                sign = part
            elif not part.isdigit():
                open_end = open_end or sign == "-"
            else:
                n = int(part)
                span = range(last + 1, n + 1) if sign == "-" and last is not None and last < n < last + 100 else [n]
                found.update({k: group for k in span})
                last = n
    return [(g, n) for n, g in sorted(found.items())], open_end


def folder_tadpoles(folder_name: str) -> tuple[int, int | None] | None:
    """The first and last tadpole number a session folder's name gives (tadpoles_in); the last is None for a range
    left open. None if it names no tadpoles."""
    known, open_end = tadpoles_in(folder_name)
    return (known[0][1], None if open_end else known[-1][1]) if known else None


def _said(numbers: list[int]) -> str:
    """[511, 513, 514, 515] -> '511, 513-515'."""
    out: list[list[int]] = []
    for n in numbers:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def guess_names(folder_name: str, recs: list, tests: list[str | None] | None = None) -> tuple[list[str], str]:
    """Names for the recordings (in filming order), guessed from a session folder name such as
    'LabA-IVF499-503_LvD_11-24-24', 'LabAIVF526+528_NM525+527_LvD_11-26-24' or 'LabA-IVF529-532_LvD_preFLX_11-30-24':
    (names, warning). Names are <group>_<tadpole>_<test>[_<tags>]_<date>; the tags are what the folder name says about
    the drug and the test number (name_tags: preFLX, postpCPA, Trial2), so that the results database reads them from
    each trial name.

    The tadpoles are tested in the order of their numbers, so with as many recordings as tadpoles in the folder name
    each gets its own, with its group (tadpoles_in; in earlier versions all got the first group, counting on from the
    first number). With fewer recordings, the camera's own numbers show which one is missing (GX2128 -> 501, GX2130 ->
    503: 502 was taken out). A range left open ('533-#') counts on in the same way. The warning (or
    "") asks a person to check the whiteboards whenever the recordings and the folder name do not agree.

    tests: 'LvD' / 'GvL' for each recording as its video shows it (None: not looked at, or not recognized). The video
    counts more than the folder name, which can name several tests of one day ('LabA-IVF549-554_GvL+LvD_12-22-24');
    a recording not recognized gets the folder's test only if it names just one."""
    s = folder_name
    named = {TESTS_IN_NAMES[t.lower()] for t in re.findall(r"LvD|GvL", s, re.I)}
    test = named.pop() if len(named) == 1 else ""
    shown = [t or test for t in (tests or [None] * len(recs))]
    dates = _DATE.findall(s)
    date = "-".join(dates[-1]) if dates else ""
    tags = name_tags(s)
    count = len(recs)
    gopro = [GOPRO.match(f"GX01{r.key[2:]}") and r.key[:2].upper() in ("GX", "GH", "GL", "GP") and r.key[2:].isdigit()
             for r in recs]
    at = [int(r.key[2:]) - int(recs[0].key[2:]) for r in recs] if recs and all(gopro) else list(range(count))
    skips = at != list(range(count))  # the camera's numbers leave one out
    known, open_end = tadpoles_in(s)
    warning = ""
    check = "Check each name against its whiteboard picture."
    if not known or open_end:
        if not known:
            plain = _TEST.sub(" ", _TRIAL_TAG.sub(" ", _DRUG_TAG.sub(" ", _DATE.sub(" ", s))))
            known = [(re.sub(r"[^A-Za-z]", "", re.sub(r"tad(?:pole)?s?(?![a-z])", "", re.split(r"\d", plain)[0],
                                                      flags=re.I)) or "Tad", 1)]
        group, last = known[-1]
        who = [known[k] if k < len(known) else (group, last + k - len(known) + 1) for k in at]
        if skips and open_end:
            warning = f"The camera's recording numbers skip one, so its tadpole number is left out here too. {check}"
    elif count == len(known):
        who = known
    elif count < len(known) and at[-1:] and at[-1] < len(known):
        who = [known[k] for k in at]
        none = [n for x, n in known if (x, n) not in who]
        warning = (f"No recording for tadpole{'s' * (len(none) != 1)} {_said(none)}" + (" (the camera's recording numbers skip one there). " if skips
                   else ": the folder name gives more tadpoles than there are recordings. ") + check)
    elif known[-1][1] - known[0][1] + 1 == count:  # every number from the first to the last has a recording
        who, extra = [], []
        for n in range(known[0][1], known[-1][1] + 1):
            group = dict((b, a) for a, b in known).get(n)
            extra += [n] if group is None else []
            who.append((group or who[-1][0], n))
        warning = (f"The folder name leaves out tadpole {_said(extra)}, but there is a recording for it: it is named "
                   f"like the tadpole before it. {check}")
    else:
        group, last = known[-1]
        who = [known[k] if k < len(known) else (group, last + k - len(known) + 1) for k in range(count)]
        warning = (f"The folder name gives {len(known)} tadpole{'s' * (len(known) != 1)} "
                   f"({_said([n for _, n in known])}), but there {'is' if count == 1 else 'are'} {count} "
                   f"recording{'s' * (count != 1)} here. {check}")
    names = ["_".join([g, str(n)] + ([t] if t else []) + tags + ([date] if date else []))
             for (g, n), t in zip(who, shown)]
    return names, warning


def thumbnail_png(rec: Recording, width: int = 260) -> bytes:
    """A small picture of the recording's whiteboard, as PNG bytes."""
    import cv2

    img = whiteboard(rec)
    if img is None:
        return b""
    img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""
