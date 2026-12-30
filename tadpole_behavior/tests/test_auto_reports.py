"""The reports are brought up to date by themselves. As nobody watches,
nothing may get lost: an earlier report stays until the new one is finished, a report open in Excel waits, and files
the user changed or added are kept."""
import os
import sys
import time

import pytest
from test_refresh import QUIET, _db

from tadpole_behavior import database, refresh, webapp

NAME = "IVF vs naturally mated"


@pytest.fixture
def db(tmp_path):
    """A database with one standing report, which is out of date."""
    d = _db(tmp_path)
    refresh.sign(database.standard_report("mating", "LvD", d).parent)
    change(d)
    assert state(d) == {NAME: "old"}
    return d


def change(d, value="yes"):
    database.set_factor(["LvD|single400_Trial1_10-1-24"], "exclude", value, d)


def folder(d):
    return d / database.REPORTS / database.TEST_FOLDERS["LvD"] / NAME


def state(d):
    return {s["name"]: s["state"] for s in refresh.status(d) if s["name"] == NAME}


def content(f):
    return {p.name: p.read_bytes() for p in f.iterdir()}


def test_only_what_is_out_of_date_is_made_and_nothing_is_left_over(db):
    r = refresh.remake(db, True, QUIET)
    assert "LvD IVF vs naturally mated" in r["made"] and not r["open"] and not r["kept"]
    assert not any(n.startswith("GvL") for n in r["made"])  # no green/light trial changed
    assert state(db) == {NAME: "current"} and not (db / refresh.MAKING).exists()
    assert database.REPORTS == "reports"
    page = next(folder(db).glob("*.html")).read_text(encoding="utf-8")
    assert refresh.MAKING not in page
    assert refresh.remake(db, True, QUIET)["made"] == []


def test_the_earlier_report_stays_when_making_the_new_one_fails(db, monkeypatch):
    before = content(folder(db))

    def half(what, test, d=None, keys=None):
        out = database._report_dir(d, f"{test} IVF vs naturally mated", keys)
        (out / "half.html").write_text("half")
        raise RuntimeError("stopped")

    monkeypatch.setattr(database, "standard_report", half)
    r = refresh.remake(db, True, QUIET)
    assert any("stopped" in f for f in r["failed"])
    assert content(folder(db)) == before and state(db) == {NAME: "old"}
    assert database.REPORTS == "reports"


def test_changed_and_added_files_are_kept(db):
    book = next(folder(db).glob("*.xlsx"))
    book.write_bytes(b"my own graphs")
    os.utime(book, (time.time() + 60, time.time() + 60))
    (folder(db) / "for the poster.prism").write_bytes(b"prism")
    page = next(folder(db).glob("*.html"))  # TADPro itself adds notes to its pages: not the user's change
    page.write_text(page.read_text(encoding="utf-8") + " ", encoding="utf-8")
    os.utime(page, (time.time() + 60, time.time() + 60))
    kept = [refresh.Path(p) for p in refresh.remake(db, True, QUIET)["kept"]]
    assert sorted(p.name for p in kept) == sorted([book.name, "for the poster.prism"])
    assert {p.read_bytes() for p in kept} == {b"my own graphs", b"prism"}
    assert all(refresh.KEPT in p.parts for p in kept)
    assert book.read_bytes() != b"my own graphs" and state(db) == {NAME: "current"}
    # the same when one report is made with its button
    book.write_bytes(b"again")
    os.utime(book, (time.time() + 60, time.time() + 60))
    database.standard_report("mating", "LvD", db)
    assert b"again" in {p.read_bytes() for p in (db / database.REPORTS / refresh.KEPT).rglob("*.xlsx")}


def test_kept_copies_fit_in_a_windows_path_and_a_failed_copy_changes_nothing(db, monkeypatch):
    long = folder(db) / ("t" * (250 - len(str(folder(db)))) + ".xlsx")
    long.write_bytes(b"x")
    (folder(db) / "sub").mkdir()
    (folder(db) / "sub" / "a.csv").write_bytes(b"1")
    (folder(db) / "a.csv").write_bytes(b"2")
    kept = refresh.keep_edited(folder(db), db)
    assert len(kept) == 3 and len({p.name for p in kept}) == 3 and all(len(str(p)) < 260 for p in kept)
    before = {p: p.read_bytes() for p in folder(db).rglob("*") if p.is_file()}

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(refresh.shutil, "copy2", full)
    r = refresh.remake(db, True, QUIET)
    assert any("No space left" in f for f in r["failed"])
    assert {p: p.read_bytes() for p in folder(db).rglob("*") if p.is_file()} == before


def test_a_report_without_a_list_of_its_files_goes_by_their_dates(db):
    st = folder(db) / refresh.STAMP
    st.write_text('{"made": "2024-12-22T11:52:00", "fingerprint": "x"}')
    t = refresh.datetime(2024, 12, 22, 11, 53).timestamp()
    for f in folder(db).iterdir():
        os.utime(f, (t, t))
    if sys.platform != "win32":
        pytest.skip("the creation time cannot be set here")
    book = next(folder(db).glob("*.xlsx"))
    os.utime(book, (t + 86400, t + 86400))
    assert book in refresh._edited(folder(db))


@pytest.mark.skipif(sys.platform != "win32", reason="Excel's way of holding a file open is a Windows thing")
def test_a_report_open_in_excel_waits_and_is_not_touched(db):
    import ctypes

    book, before = next(folder(db).glob("*.xlsx")), content(folder(db))
    k = ctypes.windll.kernel32
    k.CreateFileW.restype = ctypes.c_void_p
    h = k.CreateFileW(str(book), 0xC0000000, 1, None, 3, 0, None)  # read and write, others may only read: as Excel
    try:
        assert refresh.in_use(folder(db)) == [book.name]
        r = refresh.remake(db, True, QUIET)
        assert [refresh.Path(p) for p in r["open"]] == [folder(db)]
        with pytest.raises(ValueError, match="is open"):
            database.standard_report("mating", "LvD", db)  # its button: nothing half deleted either
        assert content(folder(db)) == before
    finally:
        k.CloseHandle(ctypes.c_void_p(h))
    assert "LvD IVF vs naturally mated" in refresh.remake(db, True, QUIET)["made"]


def test_one_at_a_time(db):
    with refresh._one_at_a_time(db):
        with pytest.raises(refresh.Busy):
            refresh.remake(db, True, QUIET)
    refresh.remake(db, True, QUIET)


# ---------------------------------------------------------------- when the app does it
@pytest.fixture
def keep(db, monkeypatch):
    st = {"db_dir": str(db)}
    monkeypatch.setattr(webapp.core, "load_settings", lambda: st)
    api = webapp.Api()
    k = webapp.KeepReports(api)
    k.settings, k.calls, k.told = st, [], []
    monkeypatch.setattr(api, "_remake", lambda d, old: k.calls.append((d, old)) or 99)
    monkeypatch.setattr(k, "_tell", lambda **w: k.told.append(w))
    return k


def test_after_the_database_changed_and_only_once(keep, db):
    keep.tick(0)
    keep.tick(10)
    assert not keep.calls
    change(db, "no")  # typed in: wait until it is quiet again
    keep.tick(19)
    keep.tick(30)
    assert not keep.calls
    assert keep.tick(40) == 99 and keep.calls == [(str(db), True)] and keep.told[0]["state"] == "start"
    for t in range(50, 200, 10):
        keep.tick(t)
    assert len(keep.calls) == 1  # a report the data cannot make is not tried over and over


def test_not_while_an_analysis_runs_and_soon_after_it(keep, db):
    keep.tick(0)
    stop = webapp.threading.Event()
    jid = keep.api._jobs.start(lambda job: stop.wait(20))
    for t in (30, 60, 90):
        keep.tick(t)
    change(db, "no")
    keep.tick(93)
    assert not keep.calls
    stop.set()
    while not keep.api._jobs._jobs[jid].done:
        time.sleep(0.01)
    keep.tick(96)
    assert keep.tick(99) == 99


def test_switched_off_or_no_reports_yet(keep, db, tmp_path):
    keep.settings["auto_reports"] = False
    keep.tick(0)
    keep.tick(100)
    assert not keep.calls
    keep.settings["auto_reports"] = True
    refresh.shutil.rmtree(db / database.REPORTS)
    keep.tick(200)
    keep.tick(300)
    assert not keep.calls


def test_a_report_open_in_excel_is_made_once_it_is_closed(keep, db, monkeypatch):
    opened = ["group_comparison_mating.xlsx"]
    monkeypatch.setattr(refresh, "in_use", lambda f: list(opened))
    keep.tick(0)
    keep.tick(30)
    keep.tick(60)
    assert not keep.calls and [t["open"] for t in keep.told] == [["LvD IVF vs naturally mated"]]  # said once
    opened.clear()
    assert keep.tick(90) == 99


def test_the_app_makes_them_in_a_program_of_their_own(db, monkeypatch):
    monkeypatch.setattr(webapp.core, "load_settings", lambda: {"db_dir": str(db)})
    api = webapp.Api()
    k = webapp.KeepReports(api)
    told = []
    monkeypatch.setattr(k, "_tell", lambda **w: told.append(w))
    k.tick(0)
    jid = k.tick(30)
    assert api._remake_running() and api._jobs.running() == []  # closing the window does not ask about it
    assert api.db_remake_reports(str(db)) == jid  # the button: the same work, not a second one
    t_end = time.monotonic() + 90
    while api._remake_running() and time.monotonic() < t_end:
        time.sleep(0.1)
    assert api._jobs._jobs[jid].error is None
    k.tick(120)
    assert told[-1]["state"] == "done" and told[-1]["made"] >= 1 and not told[-1]["open"]
    assert state(db) == {NAME: "current"}
