"""The Reports page and the Home page's runs: each row knows its report's folder, says when it was made, opens it and makes
it again."""
import pandas as pd
import pytest
from test_auto_reports import change
from test_refresh import QUIET, _db

from tadpole_behavior import app_core as core
from tadpole_behavior import database, refresh, webapp


def test_every_row_knows_the_folder_of_its_report():
    """The names the page looks for are those the reports are saved under."""
    kept = {(t, f) for _, _, places in refresh.jobs() for t, f in places}
    names = {core.report_folder_name(kind, args) for *_, buttons, _ in core.REPORTS for _, kind, args in buttons}
    assert names == {f for _, f in kept} and "" not in names
    assert core.report_folder_name("compare", ("group", "")) == ""


@pytest.fixture
def db(tmp_path):
    return _db(tmp_path)


def test_made_when_and_what_opens_it(db):
    page = core.make_report("standard", ("mating",), "LvD", db, None)
    [(key, m)] = refresh.summary(db)["made"].items()
    assert key == "LvD|" + core.report_folder_name("standard", ("mating",)) and m["page"] == str(page)
    assert m["state"] == "current" and m["when"].endswith("M") and ", " in m["when"]
    change(db)
    assert refresh.summary(db)["made"][key]["state"] == "old"


def test_excel_files_open_as_a_folder(db):
    folder = core.make_report("pertadpole", (), "LvD", db, None)
    assert folder.is_dir() and folder.name == core.report_folder_name("pertadpole", ()) and list(folder.glob("*.xlsx"))
    assert refresh.summary(db)["made"][f"LvD|{folder.name}"]["page"] == str(folder)


def test_only_the_reports_asked_for_are_made(db):
    r = refresh.remake(db, log=QUIET, which={("LvD", "IVF vs naturally mated")})
    assert r["made"] == ["LvD IVF vs naturally mated"] and not r["failed"]
    assert {s["name"] for s in refresh.status(db)} == {"IVF vs naturally mated"}


def test_a_kind_of_trial_that_is_not_there_is_not_a_failure(db):
    """No GvL trials at all: making all reports does not list seven failures for them; asking for one says why."""
    r = refresh.remake(db, log=QUIET)
    assert not [f for f in r["failed"] if f.startswith("GvL")]
    with pytest.raises(core.UserError) as e:
        core.make_report("timecourse", (), "GvL", db, None)
    assert "GvL" in str(e.value) or "GvL" in e.value.message
    with pytest.raises(database.NoData):
        database.standard_report("mating", "GvL", db)


@pytest.mark.parametrize("kind", core.WHOLE_TEST)
def test_reports_of_every_trial_refuse_a_selection(db, kind):
    with pytest.raises(core.UserError) as e:
        core.make_report(kind, (), "LvD", db, ["LvD|single400_Trial1_10-1-24"])
    assert e.value.title == "Not for a selection"


def test_the_page_is_told_which_rows_need_every_trial():
    rows = {r["id"]: r for r in webapp.Api().init()["reports"]}
    assert {k for k, r in rows.items() if r["whole"]} == set(core.WHOLE_TEST)
    assert all(r["help"] for r in rows.values())  # each has its explanation


# ---------------------------------------------------------------- the runs on the Home page
def test_runs_say_what_needs_a_look(tmp_path, monkeypatch):
    run = tmp_path / "2024-12-22 LvD - session"
    run.mkdir()
    f = run / "summary.csv"
    pd.DataFrame({"trial": ["a", "b", "c"], "status": ["ok", "ok", "error: no video"], "roi_frac_time": [0.3, 0.4, None],
                  "roi_area_frac": 0.25}).to_csv(f, index=False)
    api = webapp.Api()
    monkeypatch.setattr("tadpole_behavior.results_book.trial_checks", lambda r: {"b": "look at it", "c": "no video"}.get(r["trial"], ""))
    facts = api._run_facts(run)
    assert (facts["n"], facts["check"], facts["failed"]) == (3, 1, 1)
    assert facts["why"] == "b: look at it" and facts["why_failed"] == "c: no video"
    f.write_text("not a table \x00", encoding="utf-8")
    assert api._run_facts(tmp_path / "gone")["n"] == 0  # listed all the same
