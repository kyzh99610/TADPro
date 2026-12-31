"""Backup of the project folder (backup.py): what is copied and what is left out, that nothing is deleted or half-made
there, that the database's copy is whole, and the dated copies of what people typed."""
import json
import os
import sqlite3
import stat
import sys
import threading
import time
import zipfile
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from tadpole_behavior import backup as bk


def quiet(*_):
    pass


def rows(db) -> int:
    c = sqlite3.connect(db)
    try:
        return c.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
    finally:
        c.close()


def add_row(db, name="t") -> None:
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE IF NOT EXISTS trials (trial TEXT)")
    c.execute("INSERT INTO trials VALUES (?)", (name,))
    c.commit()
    c.close()


@pytest.fixture
def lab(tmp_path):
    """A small project folder and a backup drive."""
    src, dest = tmp_path / "TADPro", tmp_path / "drive" / "TADPro backup"
    run = src / "results" / "run1"
    run.mkdir(parents=True)
    dest.parent.mkdir()
    (run / "summary.csv").write_text("trial,pi\nt1,0.4\n")
    (run / "times_to_check.xlsx").write_bytes(b"decided by eye")
    (src / "app_settings.json").write_text("{}")
    (src / "tadpole_behavior").mkdir()
    (src / "tadpole_behavior" / "uv.lock").write_text("versions")
    for junk in ("tadpole_behavior/.venv/big.bin", "tadpole_behavior/__pycache__/x.pyc", ".app_cache/a", "joined_videos/tad1.mp4",
                 "joined_videos/tad2.partial.mp4", "database/reports.lock", "results/run1/~$times_to_check.xlsx",
                 "database/reports/~making/x.html"):
        f = src / junk
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 50)
    add_row(src / "database" / "tadpole_results.sqlite")
    return SimpleNamespace(src=src, dest=dest, out=dest / src.name, run=run, db=src / "database" / "tadpole_results.sqlite",
                           go=lambda **kw: bk.backup(dest, src, log=quiet, **kw))


def later(f, seconds=10):
    """As if the file had been changed after the backup."""
    t = f.stat().st_mtime + seconds
    os.utime(f, (t, t))


def test_target_from_file_or_default(tmp_path):
    assert str(bk.target(tmp_path)) == bk.DEFAULT_TARGET
    (tmp_path / bk.TARGET_FILE).write_text("# a comment\n\nD:\\Backups\n# more\n", encoding="utf-8")
    assert str(bk.target(tmp_path)) == "D:\\Backups"


def test_everything_but_videos_caches_and_locks_is_copied(lab):
    done = lab.go()
    have = sorted(f.relative_to(lab.out).as_posix() for f in lab.out.rglob("*") if f.is_file())
    assert have == ["BACKUP - read me.txt", "app_settings.json", "database/tadpole_results.sqlite",
                    "results/run1/summary.csv", "results/run1/times_to_check.xlsx", "tadpole_behavior/uv.lock"]
    assert done.files == 5 and not done.open_files and not done.damaged and rows(lab.out / "database/tadpole_results.sqlite") == 1
    assert abs((lab.out / "results/run1/summary.csv").stat().st_mtime - (lab.run / "summary.csv").stat().st_mtime) < 2


def test_only_changes_are_copied_and_nothing_is_deleted(lab):
    lab.go()
    assert lab.go().files == 0
    (lab.run / "summary.csv").unlink()  # removed from the project: stays in the backup
    (lab.src / "results" / "run2").mkdir()
    (lab.src / "results" / "run2" / "summary.csv").write_text("trial,pi\nt2,0.1\n")
    f = lab.src / "app_settings.json"
    f.write_text('{"a": 1}')
    later(f)
    os.chmod(lab.out / "app_settings.json", stat.S_IREAD)  # an earlier copy marked read-only (git's files are)
    assert lab.go().files == 2
    assert (lab.out / "results/run1/summary.csv").exists() and (lab.out / "results/run2/summary.csv").exists()
    assert (lab.out / "app_settings.json").read_text() == '{"a": 1}'
    assert not list(lab.out.rglob("*" + bk.COPYING))


def test_a_read_only_copy_on_an_exfat_drive_is_renewed(lab, monkeypatch):
    """An exFAT drive answers "the file exists" (not "no permission") when a read-only copy is to be replaced: git's
    files were never renewed there, and every backup named them again as open in another program."""
    lab.go()
    real = os.replace

    def exfat(a, b):
        if os.path.exists(b) and not os.stat(b).st_mode & stat.S_IWRITE:
            raise FileExistsError(17, "Cannot create a file when that file already exists", str(b))
        real(a, b)

    f = lab.src / "app_settings.json"
    f.write_text('{"a": 2}')
    later(f)
    os.chmod(lab.out / "app_settings.json", stat.S_IREAD)
    monkeypatch.setattr(bk.os, "replace", exfat)
    done = lab.go()
    assert done.files == 1 and not done.open_files
    assert (lab.out / "app_settings.json").read_text() == '{"a": 2}'
    assert not list(lab.out.rglob("*" + bk.COPYING))


def test_the_database_is_copied_whole_while_something_is_written(lab):
    c = sqlite3.connect(lab.db)
    c.execute("BEGIN IMMEDIATE")
    c.execute("INSERT INTO trials VALUES ('not finished')")
    try:
        lab.go()
    finally:
        c.rollback()
        c.close()
    assert rows(lab.out / "database/tadpole_results.sqlite") == 1


def test_a_damaged_database_does_not_replace_the_good_copy(lab):
    for k in range(300):
        add_row(lab.db, f"trial {k} " + "x" * 90)
    lab.go()
    data = bytearray(lab.db.read_bytes())
    data[4096:12288] = b"\xff" * 8192
    lab.db.write_bytes(data)
    later(lab.db)
    done = lab.go()
    assert done.damaged == [os.path.join("database", "tadpole_results.sqlite")] and "CAUTION" in done.text()
    assert rows(lab.out / "database/tadpole_results.sqlite") == 301
    assert done.dated is None or "database/tadpole_results.sqlite" not in zipfile.ZipFile(done.dated).namelist()


def test_a_dated_copy_when_something_typed_has_changed(lab):
    first = lab.go().dated
    assert first is not None and sorted(zipfile.ZipFile(first).namelist()) == [
        "app_settings.json", "database/tadpole_results.sqlite", "results/run1/times_to_check.xlsx"]
    (lab.run / "summary.csv").write_text("measured again")
    later(lab.run / "summary.csv")
    assert lab.go().dated is None  # nothing typed has changed
    (lab.run / "times_to_check.xlsx").write_bytes(b"decided otherwise")
    later(lab.run / "times_to_check.xlsx")
    time.sleep(1.1)  # the zip is named by the second
    second = lab.go().dated
    assert second is not None and second != first and first.exists()
    assert zipfile.ZipFile(first).read("results/run1/times_to_check.xlsx") == b"decided by eye"
    assert zipfile.ZipFile(second).read("results/run1/times_to_check.xlsx") == b"decided otherwise"


def test_a_stopped_backup_goes_on_the_next_time(lab):
    for k in range(6):
        (lab.src / "results" / f"f{k}.csv").write_text(str(k))
    stop, said = threading.Event(), []

    def report(status=None, **kw):
        said.append(status)
        if status and status.startswith("Copying file 1 "):
            stop.set()

    done = lab.go(stop=stop, report=report)
    assert done.stopped and done.files == 1 and "goes on from here" in done.text()
    assert bk.last(lab.src, lab.dest) is None  # not a whole backup
    again = lab.go()
    assert not again.stopped and again.files == 10
    assert bk.last(lab.src, lab.dest) is not None


def test_it_makes_room_while_an_analysis_runs(lab):
    busy, said = iter([True, True, False]), []
    done = lab.go(wait=lambda: next(busy, False), report=lambda status=None, **kw: said.append(status))
    assert done.files == 5 and any(s and s.startswith("Waiting") for s in said)


@pytest.mark.skipif(sys.platform != "win32", reason="files are locked like this on Windows only")
def test_a_file_open_elsewhere_is_named_and_copied_the_next_time(lab):
    import msvcrt

    f = lab.run / "times_to_check.xlsx"
    with open(f, "r+b") as h:
        msvcrt.locking(h.fileno(), msvcrt.LK_NBLCK, 1)
        done = lab.go()
        h.seek(0)
        msvcrt.locking(h.fileno(), msvcrt.LK_UNLCK, 1)
    assert done.open_files == [os.path.join("results", "run1", "times_to_check.xlsx")]
    assert "1 file was open in another program" in done.text()
    assert not (lab.out / "results/run1/times_to_check.xlsx").exists() or lab.go().files >= 1
    lab.go()
    assert (lab.out / "results/run1/times_to_check.xlsx").read_bytes() == b"decided by eye"


def test_folders_chosen_outside_the_project_are_copied_too(lab, tmp_path):
    db = tmp_path / "shared" / "lab database"
    db.mkdir(parents=True)
    add_row(db / "tadpole_results.sqlite")
    (lab.src / "app_settings.json").write_text(json.dumps({"db_dir": str(db), "results_dir": str(lab.src / "results")}))
    done = lab.go()
    copy = [d for d in lab.dest.iterdir() if d.name.startswith("Results database - ")]
    assert len(copy) == 1 and rows(copy[0] / "tadpole_results.sqlite") == 1
    assert "outside/lab database/tadpole_results.sqlite" in zipfile.ZipFile(done.dated).namelist()


def test_a_missing_or_full_drive_is_said_before_anything_is_copied(lab, monkeypatch):
    with pytest.raises(FileNotFoundError, match="not connected"):
        bk.backup("Q:\\no such drive", lab.src, log=quiet)
    monkeypatch.setattr(bk.shutil, "disk_usage", lambda p: SimpleNamespace(free=1000))
    with pytest.raises(RuntimeError, match="is full.*Nothing was copied"):
        lab.go()
    assert not lab.out.exists()


def test_not_onto_itself(lab):
    for dest in (lab.src.parent, lab.src / "backup"):
        with pytest.raises(RuntimeError, match="own place"):
            bk.backup(dest, lab.src, log=quiet)


def test_when_the_last_backup_was(lab, monkeypatch):
    monkeypatch.setattr(bk, "target", lambda root=None: lab.dest)
    assert bk.status(lab.src)["text"] == "Never"
    lab.go()
    s = bk.status(lab.src)
    assert s["text"].startswith("Today, ") and s["there"] and s["connected"] and s["hours"] < 1
    # an earlier TADPro (robocopy) told only the log beside the backup, partly in UTF-16
    (lab.src / bk.STATE).unlink()
    then = datetime.now() - timedelta(days=19)
    (lab.dest / bk.LOG).write_bytes(f"\n=== {then:%Y-%m-%d %H:%M}: a -> b\n".encode() + "robocopy \r\n".encode("utf-16")
                                    + b"\n=== finished in 509 s: new or changed files copied (robocopy code 3)\n")
    assert bk.status(lab.src)["text"] == "19 days ago"
