"""Keep the reports of the results database up to date.

Every report folder gets a stamp (made_from.json) when it is made: when, and a fingerprint of the database's trials
of its test(s) - each trial's measures and the information typed for it (social group, drug, exclude, ...). Your
notes on trials are left out of the fingerprint: report pages show them without being made again.

A report whose fingerprint is not the database's now was made before the database last changed (trials added,
removed or re-analyzed, or a factor typed in). The reports' start page and TADPro's Reports page say so, and
remake_all() makes every standing report again:
- for each test: IVF vs naturally mated, age, what goes with the preference, day 1 vs day 2, each tadpole, and the
  time course over the 15 minutes;
- for light/dark also the social groups and the drug reports, naturally mated and IVF pairs apart (never pooled);
- the Excel files 'All data per tadpole' (pertadpole.py);
- the start page.

The app does it by itself (webapp.KeepReports): after an analysis, or any other change of the database, it makes
the reports that are not up to date again, in the background. So nothing of the user's may get lost: a report with a
file open in Excel waits, and files the user changed or added are copied to 'Your edited copies' first.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import database as D
from .alone import Busy, alone

STAMP = "made_from.json"
PER_TADPOLE = "All data per tadpole"
MAKING = "~making"  # next to the reports folder (links in the pages stay right): made here, then moved. As long as
# 'reports': Windows stops at 260 characters in a path, and some tadpoles have long names
EARLIER = "~earlier"  # next to the reports folder: the copy a report made on request takes the place of (settle)
KEPT = "Your edited copies"  # in the reports folder
LOCK = "reports.lock"
_put_aside: set[Path] = set()  # by make_room in this program, until settle
# the tests a standing folder's numbers come from (the LvD workbooks of all data per tadpole have GvL pages too)
FOLDER_TESTS = {("LvD", PER_TADPOLE): ("LvD", "GvL")}


def _base(db_dir) -> Path:
    return (Path(db_dir) if db_dir else D.default_dir()) / D.REPORTS


def fingerprint(db_dir, tests) -> str:
    """A short hash of the database's trials of these tests: their measures and the information typed for them
    (notes left out). The same database gives the same fingerprint."""
    tests = (tests,) if isinstance(tests, str) else tuple(tests)
    h = hashlib.sha1()
    q = ",".join("?" * len(tests))
    con = D.connect(db_dir)
    try:
        for row in con.execute(f"SELECT key, measures FROM trials WHERE test IN ({q}) ORDER BY key", tests):
            h.update("\x1f".join(map(str, row)).encode("utf-8", "replace"))
            h.update(b"\x1e")
        h.update(b"factors")
        for row in con.execute(f"SELECT f.key, f.name, f.value, f.source FROM factors f JOIN trials t ON t.key = f.key "
                               f"WHERE t.test IN ({q}) AND f.name <> ? ORDER BY f.key, f.name, f.source",
                               (*tests, D.NOTE)):
            h.update("\x1f".join(map(str, row)).encode("utf-8", "replace"))
            h.update(b"\x1e")
    finally:
        con.close()
    return h.hexdigest()[:16]


def tests_of(folder: Path, db_dir=None) -> tuple[str, ...] | None:
    """The tests whose trials a standing report folder is made from (None: not a standing report)."""
    inv = {v: k for k, v in D.TEST_FOLDERS.items()}
    test = inv.get(folder.parent.name)
    if test is None or folder.parent.parent != _base(db_dir):
        return None
    return FOLDER_TESTS.get((test, folder.name), (test,))


def stamp(folder: str | Path, test: str | None = None, db_dir=None) -> None:
    """Write the folder's stamp: made now, from the database as it is now. Never fails the report."""
    folder = Path(folder)
    tests = tests_of(folder, db_dir) or ((test,) if test else ())
    if not tests:
        return
    try:
        con = D.connect(db_dir)
        q = ",".join("?" * len(tests))
        n = con.execute(f"SELECT COUNT(*) FROM trials WHERE test IN ({q})", tests).fetchone()[0]
        con.close()
        (folder / STAMP).write_text(json.dumps({
            "made": datetime.now().isoformat(timespec="seconds"), "tests": list(tests), "trials": n,
            "fingerprint": fingerprint(db_dir, tests),
            "what": "When this report was made and from which database (TADPro checks it to say whether the report "
                    "is up to date; see refresh.py)."}, indent=1), encoding="utf-8")
    except Exception:  # noqa: BLE001 - a report without a stamp is shown as 'not known', never lost
        pass


def made_time(folder: Path) -> datetime | None:
    """When the report in this folder was made: its stamp, else its page's file time."""
    try:
        return datetime.fromisoformat(json.loads((folder / STAMP).read_text(encoding="utf-8"))["made"])
    except Exception:  # noqa: BLE001
        pages = sorted(folder.glob("*.html")) or sorted(folder.glob("*.xlsx"))
        return datetime.fromtimestamp(pages[0].stat().st_mtime) if pages else None


def status(db_dir=None) -> list[dict]:
    """Every standing report folder: {'folder', 'test', 'name', 'made', 'state'}; state 'current' (made from the
    database as it is now), 'old' (the database changed after it was made) or 'unknown' (no stamp: made in earlier versions)."""
    base = _base(db_dir)
    out, prints = [], {}
    for test, sub in D.TEST_FOLDERS.items():
        g = base / sub
        if not g.is_dir():
            continue
        for d in sorted(p for p in g.iterdir() if p.is_dir()):
            if not (any(d.glob("*.html")) or any(d.glob("*.xlsx"))):
                continue
            tests = tests_of(d, db_dir) or (test,)
            try:
                st = json.loads((d / STAMP).read_text(encoding="utf-8"))
                if tests not in prints:
                    prints[tests] = fingerprint(db_dir, tests)
                state = "current" if st.get("fingerprint") == prints[tests] else "old"
            except (OSError, ValueError):
                state = "unknown"
            out.append({"folder": d, "test": test, "name": d.name, "made": made_time(d), "state": state})
    return out


def page_of(folder: Path) -> Path:
    """What opens a report: its web page; a folder of Excel files only opens as a folder."""
    pages = sorted(Path(folder).glob("*.html"))
    return pages[0] if pages else Path(folder)


def summary(db_dir=None) -> dict:
    """For the app: how many standing reports there are, which are old or not known, and each one (its test and
    name: when it was made, whether it is up to date, what opens it)."""
    st = status(db_dir)
    made = {f"{s['test']}|{s['name']}": {"when": f"{s['made']:%b} {s['made'].day}, {s['made']:%I:%M %p}".replace(" 0", " ")
                                         if s["made"] else "", "state": s["state"], "page": str(page_of(s["folder"]))}
            for s in st}
    old = [f"{s['test']} {s['name']}" for s in st if s["state"] == "old"]
    unknown = [f"{s['test']} {s['name']}" for s in st if s["state"] == "unknown"]
    if not st:
        msg = "No reports yet. 'Remake all reports' makes all of them."
    elif not old and not unknown:
        msg = f"All {len(st)} reports are up to date with the database."
    else:
        parts = []
        if old:
            parts.append(f"{len(old)} made before the database last changed")
        if unknown:
            parts.append(f"{len(unknown)} not known (made before TADPro checked this)")
        msg = f"{len(st)} reports: {' and '.join(parts)}. 'Remake all reports' brings them up to date."
    return {"n": len(st), "old": old, "unknown": unknown, "message": msg, "made": made,
            "up_to_date": bool(st) and not old and not unknown}


# ---------------------------------------------------------------- putting a new report in place of the earlier one
class InUse(PermissionError):
    """A file of the earlier report is open in another program (Excel): the report cannot be replaced now."""


def _files_in(folder: Path) -> list[Path]:
    """The report's files (not the stamp, nor what Excel and Windows put there by themselves)."""
    return [f for f in sorted(folder.rglob("*")) if f.is_file() and f.name != STAMP
            and not f.name.startswith("~$") and f.name.lower() not in ("desktop.ini", "thumbs.db")]


def in_use(folder: Path) -> list[str]:
    """The files of a report that another program holds open (Excel does not let anyone else write them)."""
    out = []
    for f in _files_in(folder) if folder.is_dir() else []:
        try:
            with open(f, "r+b"):
                pass
        except FileNotFoundError:
            continue
        except OSError:
            out.append(f.name)
    return out


def _read_stamp(folder: Path) -> dict:
    try:
        return json.loads((folder / STAMP).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def sign(folder: str | Path, made_from: str | None = None) -> None:
    """Add to the folder's stamp which files TADPro wrote, and when: a file changed or added later is the user's
    (keep_edited). made_from: the database's fingerprint from before the report was made."""
    folder = Path(folder)
    st = _read_stamp(folder)
    if not st:
        return
    st["files"] = {f.relative_to(folder).as_posix(): round(f.stat().st_mtime, 2) for f in _files_in(folder)}
    if made_from:
        st["fingerprint"] = made_from
    try:
        (folder / STAMP).write_text(json.dumps(st, indent=1), encoding="utf-8")
    except OSError:
        pass


def _edited(folder: Path) -> list[Path]:
    """The files in a report's folder that the user changed or added. A page TADPro wrote never counts: it adds the
    notes to it later. Without a list in the stamp (made in earlier versions): what is newer than the report."""
    known, made = _read_stamp(folder).get("files"), made_time(folder)
    late = made.timestamp() + 600 if made else 0

    def born(s) -> float:  # when the file came into the folder (an older file put there keeps its own time)
        return getattr(s, "st_birthtime", s.st_ctime)

    # the whole folder copied here later (e.g. the database moved to another drive): every file came then
    copied = all(born(f.stat()) > late for f in list(folder.glob("*.html")) or _files_in(folder))
    out = []
    for f in _files_in(folder):
        s, name = f.stat(), f.relative_to(folder).as_posix()
        if known is not None:
            mine = name not in known or (f.suffix != ".html" and abs(s.st_mtime - known[name]) > 2)
        else:
            mine = made is not None and f.suffix != ".html" and (
                s.st_mtime > late or (not copied and born(s) > late))
        if mine:
            out.append(f)
    return out


def keep_edited(folder: Path, db_dir=None) -> list[Path]:
    """Before a report is replaced: copy what the user changed or added to 'Your edited copies'. Returns the copies."""
    out: list[Path] = []
    into = _base(db_dir) / KEPT / f"{folder.parent.name.partition(' - ')[0]} {folder.name} {datetime.now():%b %d %Y %H.%M}"
    for f in _edited(folder) if folder.is_dir() else []:
        into.mkdir(parents=True, exist_ok=True)
        stem = f.stem[:max(20, 245 - len(str(into)) - len(f.suffix))]  # 260 characters at most in a path
        to, k = into / (stem + f.suffix), 2
        while to.exists():
            to, k = into / f"{stem} ({k}){f.suffix}", k + 1
        shutil.copy2(f, to)
        out.append(to)
    return out


def make_room(folder: Path, db_dir=None) -> None:
    """Empty a report's folder for a new copy: nothing is touched while one of its files is open, and the user's own
    changes are kept (keep_edited)."""
    busy = in_use(folder)
    if busy:
        raise InUse(f"{', '.join(busy)} {'is' if len(busy) == 1 else 'are'} open in another program (Excel?)")
    keep_edited(folder, db_dir)
    aside = _base(db_dir).parent / EARLIER / folder.parent.name / folder.name
    shutil.rmtree(aside, ignore_errors=True)
    aside.parent.mkdir(parents=True, exist_ok=True)
    _put_aside.add(aside)
    try:
        os.replace(folder, aside)
    except OSError:  # a window shows the folder: copied, then emptied
        shutil.copytree(folder, aside, dirs_exist_ok=True)
        shutil.rmtree(folder)


def settle(db_dir=None, made: bool = True) -> None:
    """After a report was made on request: the earlier copy (make_room put it aside) goes, or, when the new one could
    not be made, comes back (before, it was gone while the message said nothing was changed)."""
    base = _base(db_dir).parent / EARLIER
    for aside in list(base.glob("*/*")):
        final = _base(db_dir) / aside.parent.name / aside.name
        # (one that this program did not put there: TADPro was ended in the middle, before the new page was written)
        if made if aside in _put_aside else any(final.glob("*.html")):
            continue
        shutil.rmtree(final, ignore_errors=True)
        final.parent.mkdir(parents=True, exist_ok=True)
        if final.exists():
            shutil.copytree(aside, final, dirs_exist_ok=True)
        else:
            os.replace(aside, final)
    _put_aside.clear()
    shutil.rmtree(base, ignore_errors=True)


@contextmanager
def replacing(db_dir=None):
    """Around making one report on request: the earlier copy comes back when the new one could not be made."""
    made = False
    try:
        yield
        made = True
    finally:
        try:
            settle(db_dir, made)
        except OSError:
            pass


def _replace(src: Path, to: Path) -> None:
    for k in range(10):
        try:
            os.replace(src, to)
            return
        except PermissionError:  # e.g. a virus scanner looking at the new file for a moment
            if k == 9:
                raise
            time.sleep(0.2)


def _put(new: Path, final: Path, db_dir, made_from: str | None) -> list[Path]:
    """Put a finished report (made in the folder `new`) in place of the earlier one, file by file: the folder itself
    stays, so a window showing it does too. Returns the user's own copies that were kept."""
    busy = in_use(final)
    if busy:
        raise InUse(f"{', '.join(busy)} is open in another program (Excel?)")
    sign(new, made_from)
    kept = keep_edited(final, db_dir)
    final.mkdir(parents=True, exist_ok=True)
    (final / STAMP).unlink(missing_ok=True)  # until the last file is in place, the report is not up to date
    files = _files_in(new)
    names = {f.relative_to(new) for f in files}
    for f in sorted(files, key=lambda f: f.suffix == ".html"):  # the page last
        to = final / f.relative_to(new)
        to.parent.mkdir(parents=True, exist_ok=True)
        _replace(f, to)
    for f in _files_in(final):  # of the earlier report only
        if f.relative_to(final) not in names:
            f.unlink(missing_ok=True)
    if (new / STAMP).exists():
        _replace(new / STAMP, final / STAMP)
    return kept


def _one_at_a_time(db_dir):
    """Only one program makes the standing reports of a database at a time (the lock goes when it ends)."""
    return alone(_base(db_dir).parent / LOCK, "The reports are being made again already. Wait a minute and try again.")


# ---------------------------------------------------------------- the standing set
def jobs(db_dir=None) -> list[tuple[str, Callable[[], object], tuple[tuple[str, str], ...]]]:
    """The standing set, in the order it is made: (name, maker, the (test, folder name) it writes)."""
    from . import pertadpole, timecourse
    from .prefprofile import profiles_report

    out = []
    for test in ("LvD", "GvL"):
        out += [(f"{test} IVF vs naturally mated", lambda t=test: D.standard_report("mating", t, db_dir),
                 "IVF vs naturally mated"),
                (f"{test} age", lambda t=test: D.age_report(t, db_dir), "Age"),
                (f"{test} what goes with the preference", lambda t=test: D.factors_report(t, db_dir),
                 "What goes with the preference"),
                (f"{test} day 1 vs day 2", lambda t=test: D.repeat_report(t, db_dir),
                 "Day 1 vs day 2 (repeatability)"),
                (f"{test} each tadpole", lambda t=test: profiles_report(t, db_dir), "Each tadpole"),
                (f"{test} time course", lambda t=test: timecourse.make(t, db_dir, log=lambda *_: None),
                 timecourse.FOLDER)]
        if test == "LvD":
            out.append((f"{test} social groups", lambda t=test: D.standard_report("social", t, db_dir),
                        "Social groups"))
            for drug in D.DRUGS:
                for mating in D.DRUG_MATINGS:
                    out.append((f"{test} {drug} before vs after ({mating})",
                                lambda t=test, d=drug, m=mating: D.drug_report(d, t, db_dir, mating=m),
                                f"{'IVF ' if mating == 'IVF' else ''}{drug} before vs after"))
    out = [(name, maker, ((name.partition(" ")[0], folder),)) for name, maker, folder in out]

    def per_tadpole():
        written, failed = pertadpole.make_standard(db_dir, log=lambda *_: None)
        if failed:
            raise PermissionError("not written: " + "; ".join(Path(f).name for f in failed))
        return written[0].parent if written else None

    out.append(("All data per tadpole (Excel)", per_tadpole, (("LvD", PER_TADPOLE), ("GvL", PER_TADPOLE))))
    return out


def _behind(db_dir) -> tuple[set, set, set]:
    """((test, folder) of the reports not up to date, of all reports, the tests with a report that is not)."""
    st = status(db_dir)
    old = {(s["test"], s["name"]) for s in st if s["state"] != "current"}
    return old, {(s["test"], s["name"]) for s in st}, {t for t, _ in old}


def remake(db_dir=None, only_old: bool = False, log=print,
           progress: Callable[[float, str], None] | None = None, which: set[tuple[str, str]] | None = None) -> dict:
    """Make the standing reports again from the database as it is now; only_old: those that are not up to date (and
    those the data could not make before, for a test whose data changed); which: only these (test, folder name). A
    report about a kind of trial that is not in the database at all is passed over. Each report is made aside, in the folder
    MAKING next to the reports, and only when it is finished put in place of the earlier one: a report is never
    missing or half made, also when the program is closed. Returns {"made", "failed" (the data cannot make it),
    "open" (a file is open in Excel: left as it was), "kept" (the user's own copies, keep_edited)}."""
    from . import trial_notes

    out = {"made": [], "failed": [], "open": [], "kept": []}
    root = _base(db_dir).parent
    with _one_at_a_time(db_dir):
        todo = jobs(db_dir)
        if which is not None:
            todo = [j for j in todo if set(which) & set(j[2])]
        elif only_old:
            old, there, tests = _behind(db_dir)
            todo = [j for j in todo if old & set(j[2]) or (not there & set(j[2]) and j[2][0][0] in tests)]
        try:
            notes = trial_notes.all_notes(db_dir)
        except Exception:  # noqa: BLE001
            notes = {}
        final = {k: _base(db_dir) / D.TEST_FOLDERS[k[0]] / k[1] for j in todo for k in j[2]}
        for i, (name, job, keys) in enumerate(todo):
            if progress:
                progress(i / len(todo), f"Making {name} ({i + 1} of {len(todo)})...")
            busy = {k: in_use(final[k]) for k in keys}
            if all(busy.values()):  # nothing of it could be put in place: not worth making
                out["open"] += [str(final[k]) for k in keys]
                log(f"NOT MADE {name} - {', '.join(f for b in busy.values() for f in b)} is open (in Excel?)")
                continue
            prints = {k: fingerprint(db_dir, FOLDER_TESTS.get(k, (k[0],))) for k in keys}
            shutil.rmtree(root / MAKING, ignore_errors=True)
            real, D.REPORTS = D.REPORTS, MAKING
            try:
                page = job()
                if notes and page and Path(page).suffix == ".html":
                    try:
                        trial_notes.add_section(Path(page), notes)
                    except Exception:  # noqa: BLE001
                        pass
            except D.NoData as e:
                if which is not None or any(final[k].is_dir() for k in keys):  # asked for, or an earlier one is there
                    out["failed"].append(f"{name}: {e}")
                log(f"not made: {name} - {e}")
                continue
            except Exception as e:  # noqa: BLE001 - e.g. too few pairs: the other reports go on
                out["failed"].append(f"{name}: {e}")
                log(f"NOT MADE {name} - {e}")
                continue
            finally:
                D.REPORTS = real
            done = True
            for k in keys:
                new = root / MAKING / D.TEST_FOLDERS[k[0]] / k[1]
                if not new.is_dir():
                    continue
                try:
                    out["kept"] += [str(p) for p in _put(new, final[k], db_dir, prints[k])]
                except PermissionError as e:
                    done = False
                    out["open"].append(str(final[k]))
                    log(f"NOT MADE {name} - {e}")
                except OSError as e:  # e.g. the disk is full: the other reports go on
                    done = False
                    out["failed"].append(f"{name}: {e}")
                    log(f"NOT MADE {name} - {e}")
            if done:
                out["made"].append(name)
                log(f"made {name}")
        shutil.rmtree(root / MAKING, ignore_errors=True)
    D.reports_index(db_dir)
    if progress:
        progress(1.0, "Done.")
    return out


def remake_all(db_dir=None, log=print, progress: Callable[[float, str], None] | None = None) -> tuple[list, list]:
    """Make every standing report again from the database as it is now. A report the data cannot make (e.g. no
    IVF pairs for pCPA) or that is open in Excel is listed and the others go on. Returns (made, not made)."""
    r = remake(db_dir, False, log, progress)
    return r["made"], r["failed"] + [f"{Path(p).parent.name.partition(' - ')[0]} {Path(p).name}: open in another "
                                     "program (Excel?), left as it was" for p in r["open"]]


def main() -> None:
    """For the app: the reports are made by a program of their own (python -m tadpole_behavior.refresh), so the
    window stays quick and closing it does not stop them. Says what it does as one JSON object per line."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--db", required=True)
    ap.add_argument("--old", action="store_true", help="only the reports that are not up to date")
    a = ap.parse_args()

    def say(**what) -> None:
        try:
            print(json.dumps(what), flush=True)
        except (OSError, ValueError):  # the window was closed: go on without it
            sys.stdout = sys.stderr = open(os.devnull, "w")  # noqa: SIM115

    try:
        say(result=remake(a.db, a.old, lambda *_: None, lambda f, s: say(fraction=f, status=s)))
    except Busy as e:
        say(busy=str(e))


if __name__ == "__main__":
    from tadpole_behavior.refresh import main as run  # one copy of this module, not two

    run()
