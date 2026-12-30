"""Reports kept up to date (refresh.py): each standing report is stamped with the database it was made from; the
start page, the app and the CLI say which are older than the database; remake_all makes the whole set again."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tadpole_behavior import database, refresh, webapp

QUIET = lambda *_: None  # noqa: E731


def _db(tmp_path: Path) -> Path:
    """20 light/dark control tadpoles and 2 IVF ones (the IVF vs naturally mated report can be made)."""
    rng = np.random.default_rng(5)
    trials = [f"single{400 + i}_Trial1_10-1-24" for i in range(20)] + ["LabAIVF_501_LvD_11-24-24",
                                                                       "LabAIVF_502_LvD_11-24-24"]
    n = len(trials)
    d = pd.DataFrame({"trial": trials, "status": "ok", "detected_test": "LvD", "roi_zone": "light",
                      "roi_area_frac": 0.25, "roi_frac_time": rng.uniform(0.05, 0.9, n),
                      "roi_n_visits": rng.integers(5, 40, n), "roi_mean_visit_s": rng.uniform(3, 60, n),
                      "mean_speed_mm_s": rng.uniform(3, 12, n), "tracking_model": "tadpole_v3"})
    run = tmp_path / "run"
    run.mkdir()
    d.to_csv(run / "summary.csv", index=False)
    db = tmp_path / "db"
    database.add_results(run, db, log=QUIET)
    database.set_factor([f"LvD|{t}" for t in trials[-2:]], "mating", "IVF", db)
    return db


def test_a_report_is_current_until_the_database_changes(tmp_path):
    db = _db(tmp_path)
    page = database.standard_report("mating", "LvD", db)
    stamp = json.loads((page.parent / refresh.STAMP).read_text(encoding="utf-8"))
    assert stamp["tests"] == ["LvD"] and stamp["trials"] == 22
    [s] = refresh.status(db)
    assert s["state"] == "current" and s["name"] == "IVF vs naturally mated"
    assert refresh.summary(db)["up_to_date"]

    # typed information counts (a factor), your notes do not (report pages show them without being made again)
    database.set_factor(["LvD|single400_Trial1_10-1-24"], database.NOTE, "door opened at 5 min", db)
    assert refresh.status(db)[0]["state"] == "current"
    database.set_factor(["LvD|single400_Trial1_10-1-24"], "exclude", "yes", db)
    assert refresh.status(db)[0]["state"] == "old"
    sm = refresh.summary(db)
    assert sm["old"] == ["LvD IVF vs naturally mated"] and not sm["up_to_date"] and "before the database" in sm["message"]

    # the start page says so, and points to Remake all reports
    text = database.reports_index(db).read_text(encoding="utf-8")
    assert "Up to date?" in text and "made before the database last changed" in text and "Remake all reports" in text

    # a GvL trial added does not make an LvD report old
    database.standard_report("mating", "LvD", db)
    gvl = tmp_path / "gvl"
    gvl.mkdir()
    pd.DataFrame({"trial": ["tad300_GvL_12-1-24"], "status": "ok", "detected_test": "GvL", "roi_zone": "green",
                  "roi_frac_time": [0.3], "tracking_model": "tadpole_v10"}).to_csv(gvl / "summary.csv", index=False)
    database.add_results(gvl, db, log=QUIET)
    assert refresh.status(db)[0]["state"] == "current"


def test_reports_without_a_stamp_are_not_known_and_own_selections_are_not_checked(tmp_path):
    db = _db(tmp_path)
    page = database.standard_report("mating", "LvD", db)
    (page.parent / refresh.STAMP).unlink()  # a report made in earlier versions
    database.standard_report("mating", "LvD", db, keys=["LvD|single401_Trial1_10-1-24", "LvD|single402_Trial1_10-1-24",
                                                         "LvD|LabAIVF_501_LvD_11-24-24", "LvD|LabAIVF_502_LvD_11-24-24",
                                                         "LvD|single403_Trial1_10-1-24"])
    st = refresh.status(db)
    assert [s["state"] for s in st] == ["unknown"]  # the selection is not a standing report
    assert refresh.made_time(page.parent) is not None
    assert "not known" in database.reports_index(db).read_text(encoding="utf-8")


def test_remake_all_makes_what_the_data_can_and_lists_the_rest(tmp_path):
    db = _db(tmp_path)
    steps = []
    made, failed = refresh.remake_all(db, QUIET, lambda f, s: steps.append(f))
    assert "LvD IVF vs naturally mated" in made and "LvD each tadpole" in made
    # what the data cannot make is listed, not a crash; but not the reports of a test without a single trial here
    assert any(f.startswith("LvD day 1 vs day 2") for f in failed) and not any(f.startswith("GvL") for f in failed)
    assert steps[0] == 0 and steps[-1] == 1.0
    st = refresh.status(db)
    assert st and all(s["state"] == "current" for s in st)
    # the 'All data per tadpole' workbooks are stamped with both tests (they hold GvL pages too)
    per = db / database.REPORTS / database.TEST_FOLDERS["LvD"] / refresh.PER_TADPOLE
    if (per / refresh.STAMP).exists():
        assert json.loads((per / refresh.STAMP).read_text(encoding="utf-8"))["tests"] == ["LvD", "GvL"]
    # the app: the status, and the Home page
    api = webapp.Api()
    assert api.db_reports_status(str(db))["up_to_date"]
    assert api.home(str(db))["reports"]["up_to_date"]


def test_the_start_page_is_written_again_when_the_database_changes(tmp_path):
    db = _db(tmp_path)
    database.standard_report("mating", "LvD", db)
    start = database.reports_index(db)
    assert "<span class='ok'>yes</span>" in start.read_text(encoding="utf-8")
    database.set_factor(["LvD|single401_Trial1_10-1-24"], "clutch", "B", db)  # typed in: the page says so at once
    text = start.read_text(encoding="utf-8")
    assert "<span class='old'>" in text and "as checked on" in text
    database.standard_report("mating", "LvD", db)
    database.reports_index(db)  # as the app and the CLI do after each report
    database.set_factor(["LvD|single401_Trial1_10-1-24"], database.NOTE, "a note", db)  # a note: still up to date
    assert "<span class='ok'>yes</span>" in start.read_text(encoding="utf-8")
