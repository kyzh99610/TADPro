"""The new window (webapp.py + web/): what the page asks Python for, and how TADPro starts (new window, the classic
one with --classic or when the new one cannot start). The page itself is checked by opening it (not here)."""
import math
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior import app_core as core
from tadpole_behavior import database, gui, webapp
from tadpole_behavior import gui_help as H
from test_review import frame_table, quadrant_layout

WEB = Path(webapp.__file__).parent / "web"
QUIET = lambda *_: None  # noqa: E731


def _results(folder: Path, trials: list[str], test="LvD", pi=None) -> Path:
    """A results folder with summary.csv (as in test_audit_db)."""
    folder.mkdir(parents=True, exist_ok=True)
    n = len(trials)
    pi = np.asarray(pi if pi is not None else np.linspace(0.1, 0.7, n))
    pd.DataFrame({"trial": trials, "status": "ok", "detected_test": test, "roi_zone": "light", "roi_area_frac": 0.25,
                  "roi_frac_time": pi, "roi_n_visits": np.arange(5, 5 + n), "roi_mean_visit_s": 900 * pi / 20,
                  "tracking_model": "tadpole_v3"}).to_csv(folder / "summary.csv", index=False)
    return folder


@pytest.fixture(autouse=True)
def _open_nothing(monkeypatch):
    """Nothing these tests make is opened in Excel, a browser or a player on the desktop."""
    opened = []
    monkeypatch.setattr(core, "open_path", lambda p: opened.append(str(p)))
    monkeypatch.setattr(os, "startfile", lambda *a, **k: opened.append(str(a[0])), raising=False)
    return opened


def _wait(api, jid, timeout=20.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = api.poll(jid, 0)
        if r["done"]:
            return r
        time.sleep(0.02)
    raise AssertionError("job did not finish")


# ---------------------------------------------------------------------------- plain values, errors, help text
def test_plain_values_for_the_page():
    v = webapp.plain({"a": float("nan"), 1: [np.int64(3), np.float32(0.5), Path("x"), None, True, math.inf]})
    assert v == {"a": None, "1": [3, 0.5, "x", None, True, None]}


def test_problems_have_a_title_and_a_plain_message():
    assert webapp.problem(core.UserError("Dish diameter", "Enter it."))["error"] == {"title": "Dish diameter",
                                                                                   "message": "Enter it."}
    assert "Excel" in webapp.problem(PermissionError(13, "denied", "a.xlsx"))["error"]["message"]
    assert webapp.problem(FileNotFoundError(2, "no", "b.csv"))["error"]["title"] == "Not found"
    odd = webapp.problem(ValueError("odd"))["error"]
    assert odd["title"] == "Something went wrong" and "Try again" in odd["message"] and "ValueError: odd" in odd["message"]
    own = webapp.problem(ValueError("No tadpoles were found. Nothing was changed."))["error"]
    assert own["message"] == "No tadpoles were found. Nothing was changed."  # written for the reader: shown as it is


def test_help_text_becomes_headings_items_and_paragraphs():
    text = ("Title of the guide\n=====\nIntro line one\nwrapped.\n\nWHAT TADPRO DOES WITH THE ROI\n"
            "  1. First step\n     goes on here.\n    - a sub point\nLast paragraph.")
    b = webapp.help_blocks(text)
    assert b[0] == {"t": "h", "text": "Title of the guide"}
    assert b[1] == {"t": "p", "text": "Intro line one wrapped."}
    assert b[2] == {"t": "h", "text": "What TADPro does with the ROI"}
    assert b[3]["t"] == "li" and b[3]["mark"] == "1." and b[3]["text"] == "First step goes on here."
    assert b[4]["t"] == "li" and b[4]["depth"] > b[3]["depth"]
    assert b[-1] == {"t": "p", "text": "Last paragraph."}


def test_help_terms_become_a_list_of_names_and_meanings():
    b = webapp.help_blocks("WORDS (in plain words)\n  ROI ........ the stimulus\n               quarter.\n"
                           "  PI . share of time\nAbbreviations:\n  BL       body length\n")
    assert b[0] == {"t": "h", "text": "Words (in plain words)"}
    assert b[1] == {"t": "dt", "term": "ROI", "text": "the stimulus quarter."}
    assert b[2] == {"t": "dt", "term": "PI", "text": "share of time"}
    assert b[-1] == {"t": "dt", "term": "BL", "text": "body length"}


def test_help_topics_are_complete_and_read_cleanly():
    from tadpole_behavior import help_topics as T

    assert T.check_topics() == []
    h = webapp.Api().help()
    assert {g["id"] for g in h["groups"]} == {t["group"] for t in h["topics"]}
    ids = [t["id"] for t in h["topics"]]
    assert len(ids) == len(set(ids)) >= 15
    for t in h["topics"]:
        assert t["summary"] and len(t["summary"]) < 400, t["id"]  # 'In short' stays short
        if t.get("go"):
            assert t["go"][0] in {"home", "join", "analyze", "database", "reports", "expert"}
    heads = [b["text"] for t in h["topics"] for m in t["more"] for b in m["blocks"] if b["t"] == "h"]
    texts = [b["text"] for t in h["topics"] for m in t["more"] for b in m["blocks"]]
    assert len(texts) > 100
    assert not [x for x in texts if re.fullmatch(r"[=\-]{4,}", x.strip())]
    assert not [x for x in heads if re.search(r"\b(tadpro|Tadpro|Roi|roi|Sleap|sleap|Lvd|Gvl|Ivf)\b", x)]
    # every page's Help button has a topic; the guide no longer describes only the classic window
    assert set(h["page"]) >= {"start", "join", "quick", "review", "database", "reports"}
    assert "Expert tools" in H.START
    # American spelling in what the user reads
    words = " ".join([H.START, *H.STEPS.values(), H.METRICS, H.GLOSSARY, H.TROUBLESHOOTING, *H.FIELDS.values(),
                      *(str(v) for t in T.TOPICS for v in t.values())])
    assert not re.findall(r"\b(behaviour\w*|colour\w*|analysed|analysing|labelled|labelling|centre\w*|grey)\b", words)


# ---------------------------------------------------------------------------- jobs
def test_jobs_report_lines_progress_and_errors():
    api = webapp.Api()

    def work(job):
        job.log("line 1\nline 2")
        job.report(status="half way", fraction=0.5)
        return {"value": np.float64(2.5)}

    r = _wait(api, api._jobs.start(work, after=lambda res: {**res, "after": True}))
    assert r["lines"] == ["line 1", "line 2"] and r["next"] == 2
    assert r["status"] == "half way" and r["fraction"] == 0.5
    assert r["result"] == {"value": 2.5, "after": True} and r["error"] is None
    assert api.poll(1, 2)["lines"] == []

    def bad(job):
        raise core.UserError("Not now", "Try later.")

    r = _wait(api, api._jobs.start(bad))
    assert r["error"] == {"title": "Not now", "message": "Try later."}
    assert any("ERROR" in s for s in r["lines"])

    def stops(job):
        while not job.stop.is_set():
            time.sleep(0.01)
        raise SystemExit(3)

    jid = api._jobs.start(stops)
    api.stop(jid)
    assert "exit code 3" in _wait(api, jid)["error"]["message"]
    assert api.poll(999)["error"]["title"] == "Not running any more"


# ---------------------------------------------------------------------------- join and analyze checks
def test_join_names_are_checked():
    api = webapp.Api()
    assert api.join_check(["tad1_LvD", "tad2_LvD"]) is None
    assert "same name" in api.join_check(["tad1", "tad1 "])
    assert "Every recording needs a name" in api.join_check(["tad1", "a/b"])
    assert api.join_run("C:/nowhere", [{"id": "0", "name": "a"}], "C:/out")["error"]["title"] == "Join"


def test_analysis_plan_checks_come_back_as_errors(tmp_path):
    api = webapp.Api()
    assert api.plan("", "", "138", "")["error"]["title"] == "No videos chosen"
    assert api.plan(str(tmp_path / "none.mp4"), "", "138", "")["error"]["title"] == "Videos not found"
    assert api.plan(str(tmp_path), "", "138", "")["error"]["title"] == "No videos found"


def test_run_cards_show_each_tadpole(tmp_path):
    run = _results(tmp_path / "run", ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24"], pi=[0.05, 0.5])
    (run / "times_to_check.xlsx").write_bytes(b"")
    c = webapp.Api().run_cards(str(run))
    assert c["has_review"] is True
    assert [x["trial"] for x in c["cards"]] == ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24"]
    assert c["cards"][0]["pref"] == "extreme avoider" and c["cards"][1]["pref"] == "preferrer"
    assert c["cards"][0]["heatmap"] == "" and c["cards"][0]["report"].endswith("tad1_LvD_1-2-24.report.html")
    assert webapp.Api().run_cards(str(tmp_path)) == {"cards": [], "has_review": False}


# ---------------------------------------------------------------------------- results database
def test_database_table_for_the_page(tmp_path):
    api = webapp.Api()
    db = tmp_path / "db"
    assert api.db(str(db))["exists"] is False
    trials = ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24", "tad3_LvD_PreFLX_1-2-24"]
    database.add_results(_results(tmp_path / "run", trials), db, log=QUIET)
    d = api.db(str(db))
    assert d["exists"] and len(d["rows"]) == 3
    r = {x["trial"]: x for x in d["rows"]}
    assert r["tad1_LvD_1-2-24"]["test"] == "LvD" and r["tad1_LvD_1-2-24"]["pi"] == pytest.approx(0.1)
    assert r["tad3_LvD_PreFLX_1-2-24"]["f"]["drug"] == "FLX"
    assert {f["name"] for f in d["factors"]} >= {"tadpole", "drug"}
    key = r["tad2_LvD_1-2-24"]["key"]
    assert "for 1 trial" in api.db_set_factor([key], "group", "control", str(db))["message"]
    assert {x["trial"]: x for x in api.db(str(db))["rows"]}["tad2_LvD_1-2-24"]["f"]["group"] == "control"
    t = api.db_trial(key, str(db))
    assert t["trial"] == "tad2_LvD_1-2-24" and t["info"]["group"] == "control" and t["heatmap"] == ""
    # no note: an empty box, never "nan" (typing would have saved "nan..." as the note)
    assert t["note"] == "" and r["tad2_LvD_1-2-24"]["note"] == ""
    m = {x["label"]: x["value"] for x in t["measures"]}
    assert m["PI"] == "0.400" and m["Swimming bouts"] == "6" and m["Mean bout duration"] == "18.0 s"
    assert "Body length" not in m  # not measured: left out, not shown as blank
    assert all(x["help"] for x in t["measures"])
    assert "1 trial" in api.db_remove([key], str(db))["message"]
    assert len(api.db(str(db))["rows"]) == 2


def test_the_table_says_what_to_check_and_what_is_left_out(tmp_path):
    """Each row and the side panel carry the reasons to look at a trial, and whether its lost time leaves it out."""
    import pandas as pd

    run = _results(tmp_path / "run", ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24", "tad3_LvD_1-2-24"])
    s = pd.read_csv(run / "summary.csv")
    s["roi_zone"] = "light"
    s["qc_not_filmed_s"] = [0.0, 31.0, 0.0]
    s["qc_dish_moved_mm"], s["qc_camera_followed"] = [0.2, 0.1, 4.0], False
    s.to_csv(run / "summary.csv", index=False)
    api, db = webapp.Api(), tmp_path / "db"
    database.add_results(run, db, log=QUIET)
    r = {x["trial"][:4]: x for x in api.db(str(db))["rows"]}
    assert (r["tad1"]["check"], r["tad1"]["left"]) == ("", False)
    assert r["tad2"]["left"] and "31 s" in r["tad2"]["check"] and "Left out of group comparisons" in r["tad2"]["check"]
    assert not r["tad3"]["left"] and "MOVED by 4.0 mm" in r["tad3"]["check"]
    p = api.db_trial(r["tad2"]["key"], str(db))
    assert p["left"] and p["check"] == r["tad2"]["check"]


def test_a_video_dropped_on_the_join_page_opens_its_folder(tmp_path):
    for k in (1, 2):
        (tmp_path / f"GH0{k}2105.MP4").write_bytes(b"x")
    a, b = webapp.Api().join_open(str(tmp_path / "GH012105.MP4")), webapp.Api().join_open(str(tmp_path))
    assert "error" not in a and a["folder"] == b["folder"] and len(a["recordings"]) == 1


def test_table_offers_every_measure_as_a_column(tmp_path):
    """The database table sends each number of the results with a header, group and meaning, its values in the
    same order in every row; trial information is offered apart."""
    api = webapp.Api()
    db = tmp_path / "db"
    database.add_results(_results(tmp_path / "run", ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24"]), db, log=QUIET)
    d = api.db(str(db))
    ms = {m["col"]: m for m in d["measures"]}
    assert ms["roi_frac_time"]["head"] == "PI" and ms["roi_frac_time"]["main"]
    assert ms["roi_frac_time"]["group"] == "PI and swimming bouts" and ms["roi_n_visits"]["dec"] == 0
    assert "Column: roi_mean_visit_s" in ms["roi_mean_visit_s"]["help"]
    assert not {"tadpole", "key"} & set(ms)  # trial information is not a measure
    assert {f["name"] for f in d["all_factors"]} >= {"tadpole"}
    order = [m["col"] for m in d["measures"]]
    row = {r["trial"]: r for r in d["rows"]}["tad2_LvD_1-2-24"]
    assert len(row["v"]) == len(order) and row["v"][order.index("roi_frac_time")] == pytest.approx(0.7)
    assert row["v"][order.index("roi_n_visits")] == 6
    assert webapp.table_name("time_s_green") == "Time in the green (s)"
    assert webapp.table_name("area_frac_dark") == "Area share in the dark"


def test_every_report_button_names_a_report_kind():
    api = webapp.Api()
    kinds = {b["kind"] for r in api.init()["reports"] for b in r["buttons"]}
    src = Path(core.__file__).read_text(encoding="utf-8")
    body = src[src.index("def make_report"):]
    for k in kinds:
        assert f'"{k}"' in body, k


# ---------------------------------------------------------------------------- check unsure times
def _review_run(tmp_path) -> Path:
    from tadpole_behavior.config import AnalysisParams
    from tadpole_behavior.review import uncertain_times, write_review

    df, z = frame_table()
    t = uncertain_times(df, quadrant_layout(), AnalysisParams(), z)
    t.insert(0, "trial", "T1")
    run = tmp_path / "run"
    run.mkdir()
    write_review(t, run / "times_to_check.xlsx")
    return run


def test_review_rows_and_decisions_are_saved(tmp_path):
    from tadpole_behavior.review import read_review

    api = webapp.Api()
    assert api.review_rows(str(tmp_path))["error"]["title"] == "Nothing to check"
    run = _review_run(tmp_path)
    rows = api.review_rows(str(run))["rows"]
    assert len(rows) >= 2 and all(not r.get("Your decision") for r in rows)
    secs = [r["Seconds"] for r in rows]
    assert secs == sorted(secs, reverse=True)  # longest first
    target = rows[1]
    after = api.review_decide(str(run), target, "in the ROI")["rows"]
    decided = [r for r in after if r.get("Your decision")]
    assert len(decided) == 1 and decided[0]["video_frame_from"] == target["video_frame_from"]
    _, dec = read_review(run / "times_to_check.xlsx")
    assert dec["T1"][0]["code"] == "roi"
    # '' = keep the computer's result: the decision is cleared
    after = api.review_decide(str(run), target, "")["rows"]
    assert not [r for r in after if r.get("Your decision")]


# ---------------------------------------------------------------------------- the page and the start-up
def test_page_asks_only_for_what_python_offers():
    js = (WEB / "app.js").read_text(encoding="utf-8")
    # append() writes the word "null" for a missing part; el() leaves it out (the trial's side panel)
    for call in re.findall(r"\n    d\.append\(el\(.*?\);\n", js, re.S):
        assert ": null," not in call and ": null)" not in call, call[:200]
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert 'src="app.js"' in html and 'href="app.css"' in html and (WEB / "app.css").exists()
    names = set(re.findall(r"\bapi\.(\w+)\(", js)) | set(re.findall(r'\bcall\("(\w+)"', js))
    assert len(names) > 30
    missing = [n for n in names if n.startswith("_") or not callable(getattr(webapp.Api, n, None))]
    assert not missing
    # data is put on the page as text: innerHTML only for the fixed icon drawings
    assert len(re.findall(r"innerHTML", js)) == 1 and "ICONS[name]" in js


def test_app_starts_the_new_window_and_falls_back_to_the_classic_one(monkeypatch):
    calls = []

    class FakeApp:
        def __init__(self):
            self.nb = type("NB", (), {"select": lambda _s, w: calls.append(("select", w))})()
            self.label = "label tab"

        def show_expert(self, on, save=True):
            calls.append(("expert", on, save))

        def mainloop(self):
            calls.append("classic")

    monkeypatch.setattr(gui, "App", FakeApp)
    monkeypatch.setattr(webapp, "main", lambda: calls.append("web"))
    gui.main([])
    assert calls == ["web"]

    calls.clear()

    def broken():
        raise RuntimeError("no WebView2")

    monkeypatch.setattr(webapp, "main", broken)
    gui.main([])
    assert calls == ["classic"]

    calls.clear()
    monkeypatch.setattr(webapp, "main", lambda: calls.append("web"))
    gui.main(["--classic", "--expert"])
    assert calls == [("expert", True, False), ("select", "label tab"), "classic"]


def test_cli_gui_passes_classic_and_expert(monkeypatch):
    from tadpole_behavior import cli

    got = []
    monkeypatch.setattr(gui, "main", lambda argv=None: got.append(argv))
    cli.main(["gui"])
    cli.main(["gui", "--classic", "--expert"])
    assert got == [[], ["--classic", "--expert"]]


# ---------------------------------------------------------------------------- refinements (second round)
def test_a_report_that_cannot_be_made_says_why_plainly(tmp_path):
    db = tmp_path / "db"
    database.add_results(_results(tmp_path / "run", ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24"]), db, log=QUIET)
    api = webapp.Api()
    for kind, args in [("standard", ["social"]), ("repeat", []), ("factors", []), ("profiles", [])]:
        r = _wait(api, api.db_report(kind, args, "LvD", str(db), None))
        assert r["error"]["title"] == "Cannot make this report", kind
        assert "Nothing was changed" in r["error"]["message"] and "Error" not in r["error"]["message"]
    with pytest.raises(ValueError, match="unknown report"):
        core.make_report("nonsense", (), "LvD", db, None)


def test_join_thumbnail_of_a_piece_shorter_than_two_seconds(tmp_path):
    import types

    import cv2

    from tadpole_behavior.joining import thumbnail_png

    p = tmp_path / "GX010001.MP4"
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    for _ in range(15):  # half a second
        vw.write(np.full((120, 160, 3), 200, np.uint8))
    vw.release()
    assert thumbnail_png(types.SimpleNamespace(parts=[p])).startswith(b"\x89PNG")


def test_trial_panel_for_a_trial_no_longer_there(tmp_path):
    db = tmp_path / "db"
    database.add_results(_results(tmp_path / "run", ["tad1_LvD_1-2-24"]), db, log=QUIET)
    assert webapp.Api().db_trial("not a key", str(db))["error"]["title"] == "Not in the database"
    assert "error" in webapp.Api().db_trial("x", str(tmp_path / "nowhere"))


def test_only_the_last_finished_jobs_are_kept():
    api = webapp.Api()
    ids = [api._jobs.start(lambda job: 1) for _ in range(45)]
    _wait(api, ids[-1])
    time.sleep(0.05)
    api._jobs.start(lambda job: 1)
    assert len(api._jobs._jobs) <= 32
    assert api.poll(ids[-1])["done"] and api.poll(ids[0])["error"]["title"] == "Not running any more"


def test_closing_keeps_the_window_size_and_stops_work(monkeypatch):
    saved = {}
    monkeypatch.setattr(core, "save_setting", lambda k, v: saved.update({k: v}))
    monkeypatch.setattr(core, "load_settings", lambda: {})
    api = webapp.Api()
    api._window = type("W", (), {"width": 1500, "height": 900})()
    assert api._may_close() is True and saved["window"] == {"width": 1500, "height": 900, "maximized": False}
    api._maximized = True
    api._may_close()
    assert saved["window"]["maximized"] is True
    # something running: (on Windows the user is asked first) the work is told to stop
    monkeypatch.setattr(webapp.sys, "platform", "linux")
    seen = {}

    def runs(job):
        while not job.stop.is_set():
            time.sleep(0.01)
        seen["stopped"] = True

    jid = api._jobs.start(runs)
    assert api._may_close() is True
    _wait(api, jid)
    assert seen["stopped"]


# ---------------------------------------------------------------------------- edge cases (third round)
def test_results_folder_is_checked_before_a_run(tmp_path, monkeypatch):
    from tadpole_behavior.app_core import UserError, check_destination

    f = tmp_path / "notes.txt"
    f.write_text("x")
    with pytest.raises(UserError, match="not a folder"):
        check_destination(f)
    check_destination(tmp_path / "new" / "deeper")  # a folder that will be made: fine
    assert not (tmp_path / "new").exists() and [p.name for p in tmp_path.iterdir()] == ["notes.txt"]
    with pytest.raises(UserError, match="MB free"):
        check_destination(tmp_path, need_mb=1e12)
    if sys.platform == "win32":
        import string

        free = next(d for d in reversed(string.ascii_uppercase) if not Path(d + ":\\").exists())
        with pytest.raises(UserError, match="not connected"):
            check_destination(Path(free + ":\\results"))


def test_a_file_that_is_not_a_model_is_said_plainly(tmp_path):
    f = tmp_path / "notes.zip"
    f.write_text("not a zip")
    r = webapp.Api().import_model(str(f))
    assert r["error"]["title"] == "Not a model file"


def test_missing_file_message_names_the_drive():
    if sys.platform == "win32":  # drive letters
        r = webapp.problem(FileNotFoundError(2, "x", r"Q:\nothing\here.html"))
        assert r["error"]["title"] == "Drive not connected"
        assert "here.html" in r["error"]["message"] and "drive Q: is not connected" in r["error"]["message"]
    r = webapp.problem(FileNotFoundError(2, "x", str(Path(__file__).with_name("not here.html"))))
    assert r["error"]["title"] == "Not found" and "not here.html" in r["error"]["message"]


def test_jobs_keep_windows_awake_only_while_running():
    if sys.platform != "win32":
        pytest.skip("Windows only")
    import ctypes

    def state():
        v = ctypes.c_ulong()
        ctypes.windll.powrprof.CallNtPowerInformation(16, None, 0, ctypes.byref(v), 4)
        return v.value & 1

    before = state()
    api = webapp.Api()
    go = threading.Event()
    jid = api._jobs.start(lambda job: go.wait(5))
    time.sleep(0.2)
    assert state() == 1
    go.set()
    _wait(api, jid)
    time.sleep(0.1)
    assert state() == before  # (other programs may keep it awake too)
    api.attention()  # no window here: does nothing, no error


def test_taking_trials_out_can_be_undone_with_typed_information(tmp_path):
    db = tmp_path / "db"
    database.add_results(_results(tmp_path / "run", ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24"]), db, log=QUIET)
    api = webapp.Api()
    rows = api.db(str(db))["rows"]
    key = rows[0]["key"]
    api.db_set_factor([key], "clutch", "B7", str(db))
    before = {r["key"]: r for r in api.db(str(db))["rows"]}
    r = api.db_remove([key], str(db))
    assert r["undo"] and len(api.db(str(db))["rows"]) == 1
    assert "error" in api.db_undo_remove(str(tmp_path / "other"))
    assert api.db_undo_remove(str(db))["message"].startswith("1 trial put back")
    after = {r["key"]: r for r in api.db(str(db))["rows"]}
    assert after == before
    assert "error" in api.db_undo_remove(str(db))  # only once
    assert api.db_remove(["no such key"], str(db))["undo"] is False


def test_results_never_go_into_the_video_folder(tmp_path):
    from tadpole_behavior.app_core import UserError, check_destination

    vids = tmp_path / "videos"
    vids.mkdir()
    (vids / "tad1_LvD_1-2-24.mp4").write_bytes(b"x")
    for dest in (vids, vids / "results"):
        with pytest.raises(UserError, match="videos' own folder"):
            check_destination(dest, src=str(vids))
    with pytest.raises(UserError, match="videos' own folder"):
        check_destination(vids, src=str(vids / "tad1_LvD_1-2-24.mp4"))
    check_destination(tmp_path / "results", src=str(vids))


def test_a_video_on_the_desktop_can_be_analyzed(tmp_path, monkeypatch):
    """TADPro's folder is on the Desktop too, so its results folder lies inside the video's folder there."""
    from tadpole_behavior import sleap_ops as ops
    from tadpole_behavior.app_core import UserError, check_destination

    video = tmp_path / "Desktop" / "tad1_LvD_1-2-24.mp4"
    video.parent.mkdir()
    video.write_bytes(b"x")
    own = tmp_path / "Desktop" / "TADPro" / "results"
    monkeypatch.setattr(ops, "default_destination", lambda: own)
    check_destination(own, src=str(video))
    with pytest.raises(UserError, match="videos' own folder"):
        check_destination(tmp_path / "Desktop" / "elsewhere", src=str(video))


def test_closing_the_classic_window_asks_while_something_runs(monkeypatch):
    """(a stand-in for the window: no test opens one)"""
    import threading
    from types import SimpleNamespace

    from tadpole_behavior import gui

    def window(running):
        tab = SimpleNamespace(stop_event=threading.Event())
        w = SimpleNamespace(_running=running, stop_all=threading.Event(), tab=tab, closed=[],
                            nb=SimpleNamespace(winfo_children=lambda: [tab, SimpleNamespace()]))
        w.update = lambda: setattr(w, "_running", 0)  # the work ends once it was told to
        w.destroy = lambda: w.closed.append(True)
        return w

    asked = []
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *a, **k: asked.append(a) or False)
    w = window(1)
    gui.App.close(w)
    assert asked and not w.closed and not w.stop_all.is_set()  # "No": nothing is stopped
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *a, **k: True)
    gui.App.close(w)
    assert w.closed and w.stop_all.is_set() and w.tab.stop_event.is_set()
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *a, **k: pytest.fail("nothing runs"))
    w = window(0)
    gui.App.close(w)
    assert w.closed


# ---------------------------------------------------------------------------- independent review
def test_decisions_saved_at_the_same_time_all_stay(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from tadpole_behavior.review import read_review

    api = webapp.Api()
    run = _review_run(tmp_path)
    rows = api.review_rows(str(run))["rows"]
    labels = ["in the ROI", "outside the ROI"]
    with ThreadPoolExecutor(8) as ex:  # keys pressed quickly: several saves at once
        res = list(ex.map(lambda i: api.review_decide(str(run), rows[i % len(rows)], labels[i % 2]), range(8)))
    assert all("rows" in r for r in res)
    _, dec = read_review(run / "times_to_check.xlsx")
    assert sum(len(v) for v in dec.values()) == len(rows)
    assert not list(run.glob(".saving-*"))  # each save went into a new file swapped in whole, none left over


def test_no_decisions_while_that_run_is_being_analyzed(tmp_path):
    api = webapp.Api()
    run = _review_run(tmp_path)
    row = api.review_rows(str(run))["rows"][0]
    go = threading.Event()
    jid = api._jobs.start(lambda job: go.wait(5))
    api._busy_runs[jid] = ("run", run)
    assert api.review_rows(str(run))["busy"] is True
    assert api.review_decide(str(run), row, "in the ROI")["error"]["title"] == "Being analyzed"
    other = tmp_path / "x" / run.name
    assert not api._run_busy(str(other))
    api._busy_runs[jid] = ("dest", tmp_path, "vids")  # new videos analyzed into tmp_path
    assert api._run_busy(str(tmp_path / "2024-12-11 LvD - vids")) and api._run_busy(str(tmp_path / "2024-12-11 GvL - vids (2)"))
    assert not api._run_busy(str(tmp_path / "2024-12-11 LvD - vids2")) and not api._run_busy(str(run))
    go.set()
    _wait(api, jid)
    assert "rows" in api.review_decide(str(run), row, "in the ROI")


def test_pieces_are_not_deleted_under_a_running_analysis_nor_analyzed_while_they_are_joined(tmp_path, monkeypatch):
    """The pieces of a video that waits for its turn are not open yet, so Windows would let them be deleted."""
    from types import SimpleNamespace

    api, go, done = webapp.Api(), threading.Event(), []
    parts = [tmp_path / "GH010001.MP4", tmp_path / "GH020001.MP4"]
    rec = SimpleNamespace(parts=parts, size=1e9)
    session = core.JoinSession(tmp_path, tmp_path.name, [rec], tests=["LvD"], joined=[None])
    monkeypatch.setattr(core.JoinSession, "problem", lambda s, k: "")
    monkeypatch.setattr(core, "join_plan", lambda items, free: {"title": "Join the videos"})
    monkeypatch.setattr(core, "join_run", lambda items, free, *a: done.append(free) or go.wait(5) and {"made": [], "videos": []})
    monkeypatch.setattr(core, "analyze_videos", lambda *a: go.wait(5))
    plan = SimpleNamespace(vids=parts, todo=parts, dest=tmp_path, src=str(tmp_path), question=lambda: None, start_note=str)
    monkeypatch.setattr(core, "plan_analysis", lambda *a: plan)
    monkeypatch.setattr(api, "_finished", lambda r: {})
    api._join[str(tmp_path)] = session
    api._sessions[str(tmp_path)] = [(rec, tmp_path / "joined.mp4")]
    row, out = [{"id": "0", "name": "NM_1_LvD_1-2-24"}], str(tmp_path)

    jid = api.analyze(api.plan("", "", "", "")["plan"], "")
    assert "uncheck" in api.join_run(str(tmp_path), row, out, True)["error"]["message"]
    assert api.join_plan(str(tmp_path), row, out, True)["error"]["title"] == "Being analyzed"
    assert api.join_free_plan([str(tmp_path)])["error"]["title"] == api.join_free([str(tmp_path)])["error"]["title"] == "Being analyzed"
    assert api.join_plan(str(tmp_path), row, out, False)["title"] == "Join the videos"  # kept: nothing in the way
    assert not done
    go.set()
    _wait(api, jid)

    go.clear()
    jid = api.join_free([str(tmp_path)])
    assert api.plan("", "", "", "")["error"]["title"] == "Being joined"
    go.set()
    _wait(api, jid)
    assert "plan" in api.plan("", "", "", "") and done == [True]


def test_join_refuses_rows_that_do_not_match_the_recordings(tmp_path):
    api = webapp.Api()
    api._join[str(tmp_path)] = core.JoinSession(tmp_path, tmp_path.name, ["rec A", "rec B"])
    row = {"id": "2", "name": "third_LvD_1-2-24"}
    assert api.join_run(str(tmp_path), [row], str(tmp_path / "out"))["error"]["title"] == "Join"
    assert api.join_plan(str(tmp_path), [row], str(tmp_path / "out"), True)["error"]["title"] == "Join"


def test_joining_can_be_stopped_and_leaves_no_half_made_video(tmp_path):
    import shutil as sh

    from tadpole_behavior import joining

    if not sh.which("ffmpeg"):
        pytest.skip("no ffmpeg")
    folder = tmp_path / "Lab's GoPro"  # an apostrophe in the folder name
    folder.mkdir()
    import subprocess as sp

    for i in (1, 2):
        sp.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=30", "-t", "2",
                "-c:v", "libx264", "-g", "30", str(folder / f"GX0{i}0001.MP4")], check=True)
    recs = joining.find_recordings(folder)
    assert len(recs) == 1
    out = tmp_path / "joined" / "tad1_LvD_1-2-24.mp4"
    joining.join(recs[0], out, check=False)  # the apostrophe no longer breaks ffmpeg's list
    assert out.exists() and out.stat().st_size > 1000
    stop = threading.Event()
    stop.set()
    out2 = tmp_path / "joined" / "tad2_LvD_1-2-24.mp4"
    with pytest.raises(RuntimeError, match="stopped"):
        joining.join(recs[0], out2, check=False, stop=stop)
    assert not out2.exists() and not list(out2.parent.glob("*.partial.*"))
    from tadpole_behavior.sleap_ops import is_video_file

    (tmp_path / "x.partial.mp4").write_bytes(b"0" * 200_000)
    assert not is_video_file(tmp_path / "x.partial.mp4")
    with pytest.raises(core.UserError, match="Joining stopped"):
        core.join_videos(recs, ["tad3_LvD_1-2-24"], tmp_path / "joined", QUIET, stop=stop)


def test_factor_names_that_would_break_the_table_are_refused(tmp_path):
    db = tmp_path / "db"
    database.add_results(_results(tmp_path / "run", ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24"]), db, log=QUIET)
    api = webapp.Api()
    rows = api.db(str(db))["rows"]
    k = rows[0]["key"]
    for name in ("test", "key", "Trial", "results_folder", "roi_frac_time"):
        r = api.db_set_factor([k], name, "x", str(db))
        assert r["error"]["title"] == "Column name", name
    assert "message" in api.db_set_factor([k], "test_note", "x", str(db))
    assert [r["test"] for r in api.db(str(db))["rows"]] == ["LvD", "LvD"]
    # the same from Excel: nothing is changed and the names are given
    api.db_edit_excel(str(db))
    p = db / "factors.xlsx"
    with pd.ExcelFile(p) as xf:
        sheets = {s: pd.read_excel(xf, s, dtype=str) for s in xf.sheet_names}
    sheets["Factors"]["results_folder"] = "elsewhere"
    with pd.ExcelWriter(p) as xw:
        for s, d in sheets.items():
            d.to_excel(xw, sheet_name=s, index=False, header=s != "How to")
    r = api.db_read_excel(str(db))
    assert r["error"]["title"] == "Cannot read it back" and "results_folder" in r["error"]["message"]


def test_edit_in_excel_does_not_wipe_changes_not_read_back(tmp_path):
    db = tmp_path / "db"
    database.add_results(_results(tmp_path / "run", ["tad1_LvD_1-2-24"]), db, log=QUIET)
    api = webapp.Api()
    assert "message" in api.db_edit_excel(str(db))
    assert "message" in api.db_edit_excel(str(db))  # unchanged: made again without asking
    p = db / "factors.xlsx"
    with pd.ExcelFile(p) as xf:
        sheets = {s: pd.read_excel(xf, s, dtype=str) for s in xf.sheet_names}
    sheets["Factors"]["clutch"] = "C3"
    with pd.ExcelWriter(p) as xw:
        for s, d in sheets.items():
            d.to_excel(xw, sheet_name=s, index=False, header=s != "How to")
    assert api.db_edit_excel(str(db)) == {"unread": True}
    assert api.db_read_excel(str(db))["message"].startswith("1 value")
    assert "message" in api.db_edit_excel(str(db), True)


def test_small_review_points(tmp_path):
    api = webapp.Api()
    assert "error" in api.db_open_trial("nothing", str(tmp_path / "nodb"))
    # a very long run: the page still gets every new line after the first ones are let go
    jid = api._jobs.start(lambda job: [job.log(f"line {i}") for i in range(25000)])
    _wait(api, jid)
    got = api.poll(jid, 24990)
    assert got["lines"] == [f"line {i}" for i in range(24990, 25000)] and got["next"] == 25000
