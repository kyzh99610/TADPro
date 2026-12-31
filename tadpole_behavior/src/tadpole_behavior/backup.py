"""Back up the project folder to another drive.

results\\ and the results database are lab data that git does not keep, and they exist only on this computer's C: drive,
with every by-eye decision in the runs' times_to_check.xlsx. A backup copies the whole project folder to
<target>\\TADPro: results, database, experiments, the trained models (tracking\\runs, shared_models), the code and
its git history (.git). A results or database folder chosen outside the project folder is copied too. Left out: the
Python environment (.venv: set up again by 'Set up this computer.bat'), caches, and video files (far too big for it:
each joined video exists once, on the drive it was joined to).

- Only new or changed files are copied, so a backup after the first is quick. Nothing is ever deleted in the backup: a
  file removed from the project stays there.
- A changed file is copied beside the earlier copy and then takes its place, so a pulled plug or a stop leaves the
  earlier copy, never half of one.
- A file that another program has open is left out and named; the next backup copies it.
- The database is copied by SQLite itself, so the copy is whole even while something is being written; a database that
  does not pass SQLite's own check is not copied over the earlier one.
- What people typed and decided (the database, the times_to_check.xlsx, the trial lists, TADPro's settings) also goes
  into a dated zip in <target>\\Dated copies whenever it has changed: about 2 MB each, never deleted, so a slip of
  weeks ago can still be undone.

Nothing leaves this computer: the target is a local or external drive, the first line of backup_target.txt in the
project folder (default D:\\TADPro backup). TADPro makes the backup by itself once a day while the drive is connected
(webapp.KeepBackup; Home page: "Once a day by itself").
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import stat
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from fnmatch import fnmatch
from pathlib import Path

from .alone import Busy, alone, write_whole

DEFAULT_TARGET = r"D:\TADPro backup"
TARGET_FILE = "backup_target.txt"
SKIP_DIRS = {".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".app_cache", "node_modules", "build", "dist",
             "~making", "~earlier"}
VIDEOS = ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.h264")
SKIP_FILES = (*VIDEOS, "*.partial", "*.partial.*", "~$*", "*.tmp", "last_backup.json")
LOCKS = ("reports.lock", "joining.lock", "settings.lock", "backup.lock")  # (uv.lock is a list of versions: copied)
DATED = "Dated copies"
TYPED = ("times_to_check.xlsx", "trials.csv", "app_settings.json")  # with the databases: what no program can work out
LOG = "backup_log.txt"
STATE = Path("database") / "last_backup.json"  # in the project folder: when, for the Home page
COPYING = ".~copying"
SAME_TIME_S = 2.0  # drives keep a file's time to 2 s (FAT) or better
FILE_COST = 400_000  # bytes a file costs beside its size (the bar and the time left): many small files take longest


def project_root() -> Path:
    from .sleap_ops import project_root as root

    return root()


def target(root: Path | None = None) -> Path:
    """Where backups go: the first line of backup_target.txt, else DEFAULT_TARGET."""
    root = root or project_root()
    f = root / TARGET_FILE
    if f.exists():
        line = next((x.strip() for x in f.read_text(encoding="utf-8").splitlines() if x.strip()
                     and not x.strip().startswith("#")), "")
        if line:
            return Path(line)
    return Path(DEFAULT_TARGET)


def set_target(folder: str | Path, root: Path | None = None) -> Path:
    """Back up to this folder from now on: the first line of backup_target.txt (its remarks stay). RuntimeError when it
    lies in the project folder itself."""
    root = root or project_root()
    p = Path(folder)
    if p == Path(p.anchor):
        p = p / "TADPro backup"  # a drive was chosen: a folder of its own on it
    if _inside(p, root) or _inside(root, p / root.name):
        raise RuntimeError(f"{p} is in the project folder itself: a backup there would be lost together with it.")
    f = root / TARGET_FILE
    try:
        notes = [x for x in f.read_text(encoding="utf-8").splitlines() if x.strip().startswith("#")]
    except OSError:
        notes = []
    write_whole(f, "\n".join([str(p), *(notes or [
        "# Where TADPro backs up the project folder: the first line that is not a remark (Home page, Last backup,",
        "# Change place). The project goes into <this folder>\\" + root.name + ". A local or external drive."])]) + "\n")
    return p


def connected(dest: Path) -> bool:
    try:
        return Path(dest.anchor or dest).exists()
    except OSError:
        return False


@dataclass
class Done:
    """What a backup did."""
    folder: Path
    files: int = 0  # copied
    bytes: int = 0
    same: int = 0  # there already
    seconds: float = 0.0
    dated: Path | None = None
    open_files: list[str] = field(default_factory=list)  # could not be read or written: the next backup copies them
    damaged: list[str] = field(default_factory=list)  # databases that did not pass SQLite's check: not copied
    stopped: bool = False

    def text(self) -> str:
        what = (f"{self.files:,} new or changed {'file' if self.files == 1 else 'files'} copied ({size(self.bytes)})"
                if self.files else "nothing had changed")
        s = f"{'Stopped' if self.stopped else 'Backed up'} to {self.folder} in {took(self.seconds)}: {what}."
        if self.stopped:
            s += " The next backup goes on from here."
        if self.damaged:
            s += (f" CAUTION: {', '.join(self.damaged)} looks damaged (it does not pass SQLite's check), so the backup "
                  f"keeps its earlier copy. Earlier states are in {self.folder.parent / DATED}.")
        if self.open_files:
            n = len(self.open_files)
            s += (f" {n} {'file was' if n == 1 else 'files were'} open in another program or could not be read, and "
                  f"{'is' if n == 1 else 'are'} copied the next time: " + ", ".join(self.open_files[:4])
                  + (f" and {n - 4} more" if n > 4 else "") + ".")
        return s


def size(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 9.5e8 else f"{n / 1e6:.1f} MB" if n >= 9.5e4 else f"{n / 1e3:.0f} KB"


def took(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min"


def _long(p: str) -> str:
    """Windows opens a path beyond 259 characters only when it is written this way."""
    if sys.platform != "win32" or len(p) < 240 or p.startswith("\\\\"):
        return p
    return "\\\\?\\" + os.path.abspath(p)


def _skipped(name: str) -> bool:
    low = name.lower()
    return low.endswith(COPYING) or low in LOCKS or any(fnmatch(low, s) for s in SKIP_FILES)


def _files_in(folder: str) -> tuple[list[str], dict[str, tuple[int, float]]]:
    """(folders, {file: (size, time)}) of one folder; empty when it is not there."""
    dirs, files = [], {}
    try:
        with os.scandir(_long(folder)) as it:
            for e in it:
                try:
                    if e.is_dir(follow_symlinks=False):
                        if e.name not in SKIP_DIRS and not getattr(e, "is_junction", lambda: False)():
                            dirs.append(e.name)
                    elif e.is_file(follow_symlinks=False) and not _skipped(e.name):
                        st = e.stat(follow_symlinks=False)
                        files[e.name] = (st.st_size, st.st_mtime)
                except OSError:
                    continue
    except OSError:
        pass
    return dirs, files


def outside(root: Path) -> list[tuple[Path, str]]:
    """A database or results folder chosen in TADPro that is not inside the project folder: (folder, its name in the
    backup)."""
    import zlib

    try:
        chosen = json.loads((root / "app_settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for key, what in (("db_dir", "Results database"), ("results_dir", "Results")):
        p = Path(str(chosen.get(key) or ""))
        if chosen.get(key) and p.is_absolute() and p.is_dir() and not _inside(p, root):
            place = f"{zlib.crc32(os.path.normcase(str(p)).encode()):08x}"[:4]  # two folders can have the same name
            out.append((p, f"{what} - {p.name or 'drive'} ({p.drive.rstrip(':') or 'network'}, {place})"))
    return out


def _inside(p: Path, folder: Path) -> bool:
    a, b = (os.path.normcase(os.path.abspath(x)) for x in (p, folder))
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)


def _database_time(f: str) -> float:
    """A database's last change, also one that still lies in the file beside it."""
    t = os.stat(f).st_mtime
    try:
        return max(t, os.stat(f + "-wal").st_mtime)
    except OSError:
        return t


def _copy_database(src: str, dst: str) -> str:
    """Copy a database through SQLite. Returns what is wrong with it ('' = fine; then nothing is copied)."""
    a = sqlite3.connect(f"file:{Path(src).as_posix().replace('%', '%25').replace('?', '%3f').replace('#', '%23')}?mode=ro",
                        uri=True, timeout=20)
    try:
        try:
            said = a.execute("PRAGMA quick_check").fetchone()[0]
        except sqlite3.DatabaseError as e:
            said = str(e)
        if said != "ok":
            return said.splitlines()[0][:200] or "damaged"
        b = sqlite3.connect(dst)
        try:
            a.backup(b)
        finally:
            b.close()
        return ""
    finally:
        a.close()


def _put(tmp: str, dst: str) -> None:
    try:
        os.replace(tmp, dst)
    except (PermissionError, FileExistsError):  # an earlier copy marked read-only (git does that); some external
        # drives answer "the file exists" to that (in earlier versions git's files were never renewed there)
        os.chmod(dst, stat.S_IWRITE)
        os.replace(tmp, dst)


def _copy(src: str, dst: str, there: bool) -> None:
    """Copy one file with its time. there: an earlier copy is in the backup and stays until the new one is whole."""
    s, d = _long(src), _long(dst)
    if not there:
        shutil.copy2(s, d)
        return
    tmp = _long(dst + COPYING)
    try:
        shutil.copy2(s, tmp)
        _put(tmp, d)
    finally:
        if os.path.exists(tmp):
            os.chmod(tmp, stat.S_IWRITE)
            os.remove(tmp)


def dated_copy(files: list[Path], root: Path, to: Path, databases: dict[Path, str]) -> Path | None:
    """A zip of what people typed and decided, when it is not the same as in the last one. databases: each database's
    copy made by SQLite (only a whole one goes in)."""
    import hashlib

    parts, sums = [], {}
    for f in sorted(files):
        use = Path(databases[f]) if f in databases else f
        try:
            data = use.read_bytes()
        except OSError:
            continue
        name = os.path.relpath(f, root).replace("\\", "/") if _inside(f, root) else f"outside/{f.parent.name}/{f.name}"
        parts.append((name, data))
        sums[name] = hashlib.sha256(data).hexdigest()
    if not parts:
        return None
    earlier = sorted(to.glob("20*.zip"))
    if earlier:
        try:
            with zipfile.ZipFile(earlier[-1]) as z:
                if json.loads(z.comment.decode("ascii")).get("sum") == _sum(sums):
                    return None
        except (OSError, ValueError, zipfile.BadZipFile):
            pass
    to.mkdir(parents=True, exist_ok=True)
    out = to / f"{datetime.now():%Y-%m-%d %H.%M.%S}.zip"
    tmp = out.with_suffix(".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in parts:
                z.writestr(name, data)
            z.comment = json.dumps({"sum": _sum(sums)}).encode("ascii")
        with zipfile.ZipFile(tmp) as z:
            bad = z.testzip()
        if bad:
            raise OSError(f"the zip could not be read back ({bad})")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def _sum(sums: dict[str, str]) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(sums, sort_keys=True).encode()).hexdigest()


def backup(dest: str | Path | None = None, root: str | Path | None = None, log=print, report=None, stop=None,
           wait=None) -> Done:
    """Copy the project folder to <dest>\\<project folder name>. report: see webapp.Job.report; stop: an event that ends
    it between two files; wait(): True while it should make room (an analysis is running). Raises FileNotFoundError
    (the drive is not connected), alone.Busy (another backup is running) or RuntimeError (the drive is full)."""
    root = Path(root) if root else project_root()
    dest = Path(dest) if dest else target(root)
    if not connected(dest):
        raise FileNotFoundError(f"The backup drive {dest.anchor or dest} is not connected.")
    if _inside(dest, root) or _inside(dest / root.name, root) or _inside(root, dest / root.name):
        raise RuntimeError(f"The backup folder {dest} is the project folder's own place. Choose a folder on another "
                           "drive with 'Change place…' on the Home page.")
    dest.mkdir(parents=True, exist_ok=True)
    with alone(dest / "backup.lock", "Another backup is running. It copies the same files, so this one is not needed."):
        return _backup(dest, root, log, report or (lambda **_: None), stop, wait)


STEPS = ["Look at what changed", "Copy", "Keep a dated copy of what was typed"]


def _backup(dest: Path, root: Path, log, report, stop, wait) -> Done:
    from .app_core import left_text

    t0, started = time.monotonic(), datetime.now()
    done = Done(dest / root.name)
    stopped = (lambda: stop is not None and stop.is_set())
    with open(dest / LOG, "a", encoding="utf-8") as lg:
        lg.write(f"\n=== {started:%Y-%m-%d %H:%M}: {root} -> {done.folder}\n")
    log(f"Backing up {root} to {done.folder} (only new or changed files; videos and the Python environment are left out)")
    report(status="Looking at what changed since the last backup...", steps=STEPS, step=0, left="")

    # 1. what is new or changed: every folder of the project beside the same folder of the backup
    todo: list[tuple[str, str, int, float, bool]] = []  # (file, its copy, size, time, an earlier copy is there)
    typed: list[Path] = []
    others = outside(root)
    homes = [root / "database", *(p for p, n in others if n.startswith("Results database"))]  # the databases in use
    stack = [(str(root), str(done.folder)), *((str(p), str(dest / n)) for p, n in others)]
    listed: list[tuple[str, str, dict]] = []
    while stack:
        a, b = stack.pop()
        dirs, files = _files_in(a)
        listed.append((a, b, files))
        stack.extend((os.path.join(a, d), os.path.join(b, d)) for d in dirs)
    for k, (a, b, files) in enumerate(listed):
        if stopped():
            break
        if k % 40 == 0:
            report(fraction=0.05 * k / len(listed))
        _, have = _files_in(b)
        own = any(Path(a) == h for h in homes)
        for name, st in files.items():
            src, dst, old = os.path.join(a, name), os.path.join(b, name), have.get(name)
            is_db = name.lower().endswith(".sqlite")
            try:
                when = _database_time(src) if is_db else st[1]
            except OSError:
                continue  # taken away this moment
            if (is_db and own) or (name.lower() in TYPED and "backup_before" not in a):
                typed.append(Path(src))
            if old is not None and abs(old[1] - when) <= SAME_TIME_S and (is_db or old[0] == st[0]):
                done.same += 1
            else:
                todo.append((src, dst, st[0], when, old is not None))
    need = sum(n for _, _, n, _, _ in todo)
    free = shutil.disk_usage(dest).free
    if need > free - 200e6:
        raise RuntimeError(f"The backup drive {dest.anchor} is full: {size(need)} to copy, {size(free)} free. Nothing was "
                           "copied. Make room there, or choose another drive with 'Change place…' on the Home page.")

    # 2. copy: first what people typed, then the results, the rest after them
    def first(t):
        rel = os.path.relpath(t[0], root).replace("\\", "/").lower()
        return (Path(t[0]) not in important, not rel.startswith(("database/", "results/", "app_settings")), rel)

    important = set(typed)
    todo.sort(key=first)
    all_cost, cost = sum(n + FILE_COST for _, _, n, _, _ in todo) or 1, 0
    made: set[str] = set()
    began, waited = time.monotonic(), 0.0
    copies = tempfile.mkdtemp(prefix="tadpro_backup_")
    whole: dict[Path, str] = {}  # database -> SQLite's copy of it ('' = there is none)

    def whole_copy(f: Path) -> str:
        if f not in whole:
            whole[f] = ""
            tmp = os.path.join(copies, f"{len(whole)}.sqlite")
            try:
                bad = _copy_database(str(f), tmp)
            except (sqlite3.Error, OSError):  # locked by a program that is writing for a long time
                done.open_files.append(_name(f, root))
                return ""
            if bad:
                done.damaged.append(_name(f, root))
                log(f"NOT copied: {f} does not pass SQLite's check ({bad})")
            else:
                whole[f] = tmp
        return whole[f]

    try:
        report(step=1)
        for k, (src, dst, n, when, there) in enumerate(todo):
            while wait is not None and wait() and not stopped():
                report(status="Waiting: the backup makes room while TADPro is working.", left="")
                time.sleep(1.0)
                waited += 1.0
            if stopped():
                break
            f = Path(src)
            if k % 20 == 0 or n > 2e7:
                spent = time.monotonic() - began - waited
                share = cost / all_cost
                report(status=f"Copying file {k + 1:,} of {len(todo):,} ({size(need)}): {_name(f, root)}",
                       fraction=0.05 + 0.93 * share,
                       left=left_text(spent * (1 - share) / share) if spent > 4 and share > 0.01 else "")
            cost += n + FILE_COST
            is_db = f.suffix.lower() == ".sqlite"
            if is_db and not (src := whole_copy(f)):
                continue
            try:
                folder = os.path.dirname(dst)
                if folder not in made:
                    os.makedirs(_long(folder), exist_ok=True)
                    made.add(folder)
                _copy(src, dst, there)
                if is_db:
                    os.utime(_long(dst), (when, when))
                done.files += 1
                done.bytes += n
            except OSError as e:
                if getattr(e, "winerror", None) in (112, 39) or e.errno == 28:
                    raise RuntimeError(f"The backup drive {dest.anchor} is full. {done.files:,} files were copied; make "
                                       "room there and back up again.") from e
                if not connected(dest):
                    raise FileNotFoundError(f"The backup drive {dest.anchor or dest} was disconnected. {done.files:,} "
                                            "files were copied; the next backup goes on from there.") from e
                if f.exists():
                    done.open_files.append(_name(f, root))
        # 3. the dated copy
        if not stopped():
            report(status="Keeping a dated copy of the database, the decisions and the settings...", step=2, fraction=0.985,
                   left="")
            keep = [f for f in typed if f.suffix.lower() != ".sqlite" or whole_copy(f)]
            done.dated = dated_copy(keep, root, dest / DATED, {f: c for f, c in whole.items() if c})
    finally:
        shutil.rmtree(copies, ignore_errors=True)
    done.stopped = stopped()
    done.seconds = time.monotonic() - t0
    _tell(dest, root, done, started)
    log(done.text())
    return done


def _name(f: Path, root: Path) -> str:
    return os.path.relpath(f, root) if _inside(f, root) else str(f)


def _tell(dest: Path, root: Path, done: Done, started: datetime) -> None:
    """Write down what was done: in the backup's log and read-me, and in the project folder for the Home page."""
    with open(dest / LOG, "a", encoding="utf-8") as lg:
        lg.write(f"=== {'stopped after' if done.stopped else 'finished in'} {done.seconds:.0f} s: {done.text()}\n")
    write_whole(done.folder / "BACKUP - read me.txt",
                f"A backup of {root}, made by TADPro (last: {started:%Y-%m-%d %H:%M}). Every backup adds new or changed "
                "files and deletes nothing.\n\n"
                "Not in it: video files (each joined video exists only on the drive it was joined to) and the Python "
                "environment (.venv: run 'Set up this computer.bat').\n\n"
                "To use it on another computer, copy this folder there and run 'Set up this computer.bat'. The git "
                "history is in .git.\n\n"
                f"One folder up, '{DATED}' holds a zip of the results database, the decisions on unsure times and the "
                "settings for each day they changed. To go back to an earlier state: close TADPro, open the zip of that "
                "day and copy the file from it to the same place in the project folder.\n")
    if not done.stopped:
        try:
            write_whole(root / STATE, json.dumps({"when": f"{started:%Y-%m-%d %H:%M}", "to": str(dest),
                                                  "files": done.files, "bytes": done.bytes, "damaged": done.damaged}))
        except OSError:
            pass


def last(root: Path | None = None, dest: Path | None = None) -> datetime | None:
    """When the last whole backup was started; None = never, as far as this computer knows."""
    root = root or project_root()
    try:
        return datetime.strptime(json.loads((root / STATE).read_text(encoding="utf-8"))["when"], "%Y-%m-%d %H:%M")
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:  # backups made before this file was kept: the log beside them
        with open((dest or target(root)) / LOG, "rb") as h:
            h.seek(max(0, os.path.getsize(h.name) - 200_000))
            lines = h.read().replace(b"\0", b"").decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    began = None
    for line in reversed(lines):
        if line.startswith("=== finished"):
            began = True
        elif began and (m := re.match(r"=== (\d{4}-\d\d-\d\d \d\d:\d\d): ", line)):
            return datetime.strptime(m[1], "%Y-%m-%d %H:%M")
        elif line.startswith("=== stopped"):
            began = None
    return None


def status(root: Path | None = None) -> dict:
    """For the Home page: when the last backup was made, how long ago, where, and whether the drive is there."""
    root = root or project_root()
    dest = target(root)
    here = connected(dest)
    when = last(root, dest)
    out = {"to": str(dest), "connected": here, "drive": dest.anchor or str(dest), "when": None, "hours": None, "text": "Never",
           "there": here and (dest / root.name).is_dir()}
    if when is not None:
        now = datetime.now()
        days = (now.date() - when.date()).days
        clock = f"{when:%I:%M %p}".lstrip("0")
        day = ("Today" if days <= 0 else "Yesterday" if days == 1 else f"{days} days ago" if days < 60
               else f"{when:%b} {when.day}, {when.year}")
        out.update(when=f"{when:%Y-%m-%d %H:%M}", hours=round((now - when).total_seconds() / 3600, 1),
                   text=f"{day}, {clock}" if days <= 1 else day, days=max(0, days))
    return out


__all__ = ["Busy", "Done", "backup", "last", "status", "target"]
