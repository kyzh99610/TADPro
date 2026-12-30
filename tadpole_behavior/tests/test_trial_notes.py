"""Your notes on trials: kept in the database, shown on report pages through each run's notes.js."""
import json
import os
from pathlib import Path

import pytest

from tadpole_behavior import app_core as core
from tadpole_behavior import database, webapp
from tadpole_behavior import trial_notes as tn
from test_webapp import QUIET, _results

TRIALS = ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24", "tad3_LvD_1-2-24"]


@pytest.fixture(autouse=True)
def _open_nothing(monkeypatch):
    monkeypatch.setattr(core, "open_path", lambda p: None)
    monkeypatch.setattr(os, "startfile", lambda *a, **k: None, raising=False)


def _run(tmp_path, pages=True) -> tuple[Path, Path, webapp.Api]:
    """A run folder (summary.csv, an old-style overview and report pages without notes) in a database."""
    run = _results(tmp_path / "results" / "2024-01-02 LvD - vids", TRIALS)
    if pages:
        (run / "overview.html").write_text("<html><body><h1>Results</h1><table>" + "".join(
            f"<tr><td class='t'><a href='x'>{t}</a></td></tr>" for t in TRIALS) + "</table></body></html>", encoding="utf-8")
        for t in TRIALS:
            d = run / "trials" / t
            d.mkdir(parents=True)
            (d / f"{t}.report.html").write_text(f"<html><body><h1>{t}</h1></body></html>", encoding="utf-8")
    db = tmp_path / "db"
    database.add_results(run, db, log=QUIET)
    return run, db, webapp.Api()


def _shown(run: Path) -> dict:
    text = (run / tn.NOTES_JS).read_text(encoding="utf-8")
    return json.loads(text.split("window.TADPRO_NOTES = ", 1)[1].rstrip().rstrip(";"))


def test_pages_know_where_their_notes_are(tmp_path):
    run = tmp_path / "run"
    assert tn.page_kind(run / "overview.html") == (None, run)
    assert tn.page_kind(run / "trials" / "tad1" / "tad1.report.html") == ("tad1", run)
    assert tn.page_kind(run / "tad1" / "tad1.report.html") == ("tad1", run)  # older results
    assert tn.page_kind(run / "summary.html") is None and tn.snippet(run / "summary.html") == ""
    assert 'src="notes.js"' in tn.snippet(run / "overview.html")
    assert 'src="../../notes.js"' in tn.snippet(run / "trials" / "tad1" / "tad1.report.html")
    assert '"tad1"' in tn.snippet(run / "trials" / "tad1" / "tad1.report.html")


def test_a_note_is_kept_and_shown_on_its_pages(tmp_path):
    run, db, api = _run(tmp_path)
    key = f"LvD|{TRIALS[1]}"
    r = api.db_note([key], "  Light leak (incubator door opened)\n\n\n\nat about 6 min  ", str(db))
    assert r["notes"][key] == "Light leak (incubator door opened)\n\nat about 6 min"
    assert _shown(run) == {TRIALS[1]: "Light leak (incubator door opened)\n\nat about 6 min"}
    page = run / "trials" / TRIALS[1] / f"{TRIALS[1]}.report.html"
    text = page.read_text(encoding="utf-8")
    assert text.count(tn.MARK) == 1 and text.index(tn.MARK) < text.index("</body>")
    assert tn.MARK in (run / "overview.html").read_text(encoding="utf-8")
    assert tn.MARK not in (run / "trials" / TRIALS[0] / f"{TRIALS[0]}.report.html").read_text(encoding="utf-8")
    # kept in the database: a new window (the app closed and opened again) sees it
    rows = {x["key"]: x for x in webapp.Api().db(str(db))["rows"]}
    assert rows[key]["note"].startswith("Light leak") and "note" not in rows[key]["f"]
    assert webapp.Api().db_trial(key, str(db))["note"].startswith("Light leak")
    # changed again: the page is not patched twice; removed: gone from notes.js
    api.db_note([key], "other", str(db))
    assert page.read_text(encoding="utf-8").count(tn.MARK) == 1 and _shown(run) == {TRIALS[1]: "other"}
    api.db_note([key], "", str(db))
    assert _shown(run) == {}


def test_a_note_for_several_trials_is_added_under_their_own(tmp_path):
    run, db, api = _run(tmp_path)
    k = [f"LvD|{t}" for t in TRIALS]
    api.db_note([k[0]], "Video cut off", str(db))
    r = api.db_note(k[:2], "Disturbed (noise, bump, vibration)", str(db), "", True)
    assert r["notes"] == {k[0]: "Video cut off\nDisturbed (noise, bump, vibration)",
                          k[1]: "Disturbed (noise, bump, vibration)"}
    assert set(_shown(run)) == {TRIALS[0], TRIALS[1]}
    assert api.db_note(["LvD|not_there"], "x", str(db))["error"]["title"] == "Not in the database"


def test_notes_are_never_a_factor_of_any_analysis(tmp_path):
    run, db, api = _run(tmp_path)
    api.db_note([f"LvD|{TRIALS[0]}"], "Tadpole looked unwell", str(db))
    df, names = database.table(db)
    assert "note" in df.columns and "note" not in names
    assert database.bad_factor_names(["note", "Note"], db) == []
    # typed as information ('Add information', column 'note'): the same as a note, with notes.js
    assert "message" in api.db_set_factor([f"LvD|{TRIALS[2]}"], "note", "Video cut off", str(db))
    assert set(_shown(run)) == {TRIALS[0], TRIALS[2]}
    # Excel: the note column is there, and a note typed in Excel reaches the pages
    import pandas as pd

    api.db_edit_excel(str(db))
    p = db / "factors.xlsx"
    with pd.ExcelFile(p) as xf:
        sheets = {s: pd.read_excel(xf, s, dtype=str) for s in xf.sheet_names}
    f = sheets["Factors"]
    assert "note" in f.columns
    f.loc[f["trial"] == TRIALS[1], "note"] = "Not the usual test conditions"
    with pd.ExcelWriter(p) as xw:
        for s, d in sheets.items():
            d.to_excel(xw, sheet_name=s, index=False, header=s != "How to")
    assert "message" in api.db_read_excel(str(db))
    assert _shown(run)[TRIALS[1]] == "Not the usual test conditions"


def test_take_out_and_undo_follow_the_notes(tmp_path):
    run, db, api = _run(tmp_path)
    key = f"LvD|{TRIALS[0]}"
    api.db_note([key], "Video cut off", str(db))
    api.db_remove([key], str(db))
    assert _shown(run) == {}
    api.db_undo_remove(str(db))
    assert _shown(run) == {TRIALS[0]: "Video cut off"}


def test_reports_made_on_request_list_the_notes_of_their_trials(tmp_path):
    run, db, api = _run(tmp_path, pages=False)
    api.db_note([f"LvD|{TRIALS[0]}"], "Light leak <b>bright</b>", str(db))
    api.db_note([f"LvD|{TRIALS[2]}"], "Video cut off", str(db))
    page = tmp_path / "report.html"
    page.write_text(f"<html><body><h1>Group report</h1><td>{TRIALS[0]}</td><td>{TRIALS[1]}</td></body></html>")
    assert tn.add_section(page, tn.all_notes(db)) == 1  # tad3 is not in this report
    text = page.read_text(encoding="utf-8")
    assert "Notes on trials in this report" in text and "&lt;b&gt;bright&lt;/b&gt;" in text and "Video cut off" not in text
    assert tn.add_section(page, tn.all_notes(db)) == 0  # once
    # a trial name inside a longer one does not count (tad1 vs tad310)
    p2 = tmp_path / "r2.html"
    p2.write_text(f"<html><body>{TRIALS[0]}0</body></html>")
    assert tn.add_section(p2, tn.all_notes(db)) == 0


def test_new_pages_read_the_notes_and_analysis_writes_them(tmp_path):
    from tadpole_behavior.report import write_report

    d = tmp_path / "run" / "trials" / "tad9"
    d.mkdir(parents=True)
    page = write_report(d / "tad9.report.html", "Tadpole behavior report: tad9", {}, [], [])
    assert 'src="../../notes.js"' in page.read_text(encoding="utf-8")
    run, db, api = _run(tmp_path, pages=False)
    api.db_note([f"LvD|{TRIALS[0]}"], "Video cut off", str(db))
    (run / tn.NOTES_JS).unlink()
    core.add_to_database(run, db, QUIET)  # (as after an analysis of this folder)
    assert _shown(run) == {TRIALS[0]: "Video cut off"}


def test_cards_carry_the_note_and_key(tmp_path):
    run, db, api = _run(tmp_path, pages=False)
    api.db_note([f"LvD|{TRIALS[2]}"], "Tadpole looked unwell", str(db))
    cards = {c["trial"]: c for c in api.run_cards(str(run), str(db))["cards"]}
    assert cards[TRIALS[2]]["note"] == "Tadpole looked unwell" and cards[TRIALS[2]]["key"] == f"LvD|{TRIALS[2]}"
    assert cards[TRIALS[0]]["note"] == ""
    # no database given (or the trial not in it): the key it would have; saving then says what to do
    assert [c["key"] for c in api.run_cards(str(run))["cards"]] == [f"LvD|{t}" for t in TRIALS]


def test_the_database_and_notes_agree_on_the_column():
    assert database.NOTE == tn.NOTE == "note"


def test_taskbar_identity_needs_a_window():
    assert core.set_taskbar_identity(0) is False
    assert core.APP_ID.startswith("TADPro")
    core.set_windows_app_id()  # (only names this test process; nothing else changes)
