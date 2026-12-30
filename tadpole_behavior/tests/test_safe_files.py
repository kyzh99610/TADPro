"""What a person typed, tracked or joined is never lost: the decisions on unsure times, a batch
with a video that cannot be tracked, results open in Excel, leftovers of a joining that was cut off."""
import ctypes
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from tadpole_behavior import app_core as core
from tadpole_behavior import joining as J
from tadpole_behavior import pipeline, review, runs
from tadpole_behavior import sleap_ops as ops
from tadpole_behavior.alone import Busy, alone, write_whole
from tadpole_behavior.review import REVIEW_FILE, read_review, write_review
from tadpole_behavior.sleap_ops import Job, Step, run_job

windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")


class OpenInExcel:
    """The file held as Excel holds it: others may read it, not write or replace it."""

    def __init__(self, path):
        self.path = str(path)

    def __enter__(self):
        k = ctypes.windll.kernel32
        k.CreateFileW.restype = ctypes.c_void_p
        self.h = k.CreateFileW(self.path, 0xC0000000, 1, None, 3, 0, None)
        assert self.h not in (None, ctypes.c_void_p(-1).value)
        return self

    def __exit__(self, *a):
        ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(self.h))


def unsure(trial, start=600, **kw):
    return {"trial": trial, "what": "lost", "video_from": "1:10.0", "video_to": "1:20.0", "seconds": 10.0,
            "counted_as": "not counted", "details": "", "kind": "gap", "video_frame_from": start,
            "video_frame_to": start + 100, **kw}


# ---------------------------------------------------------------- the decisions on unsure times
@pytest.mark.parametrize("spoil", ["heading", "sheet", "cut off"])
def test_decisions_in_a_list_that_cannot_be_read_are_kept(tmp_path, spoil):
    f = write_review(pd.DataFrame([unsure("T1")]), tmp_path / REVIEW_FILE)
    if spoil == "cut off":
        f.write_bytes(f.read_bytes()[:2000])
    else:
        import openpyxl

        wb = openpyxl.load_workbook(f)
        if spoil == "sheet":
            wb[review.SHEET].title = "My list"
        else:
            ws = wb[review.SHEET]
            ws.cell(1, [c.value for c in ws[1]].index("Your decision") + 1).value = "Decision of Kay"
        wb.save(f)
    before, log = f.read_bytes(), []
    assert read_review(f, log=log.append)[1] == {} and f.exists()  # only read: left where it is
    tab, dec = read_review(f, log=log.append, put_aside=True)  # an analysis writes the list again
    assert not len(tab) and not dec and not f.exists()
    kept = list(tmp_path.glob("times_to_check (not read *).xlsx"))
    assert len(kept) == 1 and kept[0].read_bytes() == before and "NOT applied" in log[-1]


@windows
def test_a_list_open_in_excel_is_not_replaced(tmp_path):
    f = write_review(pd.DataFrame([unsure("T1")]), tmp_path / REVIEW_FILE)
    before = f.read_bytes()
    with OpenInExcel(f), pytest.raises(PermissionError):
        write_review(pd.DataFrame([unsure("T2")]), f)
    assert f.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == [REVIEW_FILE]  # nothing left over
    run = tmp_path / "run"
    run.mkdir()
    f.rename(run / REVIEW_FILE)
    with OpenInExcel(run / REVIEW_FILE), pytest.raises(core.UserError) as e:  # said before the work begins
        core.close_first(run)
    assert REVIEW_FILE in e.value.message
    core.close_first(run)


def track(run: Path, name: str, size: int):
    f = run / runs.TRACKING / f"{name}.predictions.slp"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(name.encode() * 5)
    Path(str(f) + runs.SOURCE_SUFFIX).write_text(f'{{"path": "D:/v/{name}.mp4", "name": "{name}.mp4", "size": {size}}}')


def test_decisions_come_from_every_earlier_run(tmp_path):
    dest = tmp_path / "results"
    a, b, new = (runs.run_folder(dest, "LvD", "videos", datetime(2024, 12, d)) for d in (1, 5, 23))
    for run, names in ((a, {"T1": 11, "T2": 22, "T4": 1}), (b, {"T1": 11, "T3": 33}), (new, {"T1": 11, "T2": 99, "T3": 33})):
        for n, size in names.items():
            track(run, n, size)
    for run, typed in ((a, {"T1": ("dark", ""), "T2": ("in the ROI", "")}), (b, {"T1": ("in the ROI", "seen well"), "T3": ("", "")})):
        rows = pd.DataFrame([unsure(t) for t in typed])
        write_review(rows, run / REVIEW_FILE, rows.assign(decision=[d for d, _ in typed.values()], note=[n for _, n in typed.values()]))
    old = time.time() - 9e5
    os.utime(a / REVIEW_FILE, (old, old))
    log = []
    assert runs.merge_decisions(new, dest, log.append) == 1
    tab, dec = read_review(new / REVIEW_FILE)
    assert list(dec) == ["T1"] and dec["T1"][0]["code"] == "roi"  # the later run's; T2 is another video now
    assert tab.loc[tab["trial"] == "T1", "note"].tolist() == ["seen well"] and b.name in log[0]
    assert runs.merge_decisions(new, dest, log.append) == 0  # its own decisions stay
    track(new, "T2", 22)  # (the video of the first run after all)
    assert runs.merge_decisions(new, dest, log.append) == 1
    assert sorted(read_review(new / REVIEW_FILE)[1]) == ["T1", "T2"]


# ---------------------------------------------------------------- one bad video, a file open in Excel
def test_one_video_that_cannot_be_tracked_does_not_stop_the_others():
    did, log = [], []

    def ok(v):
        return lambda _: did.append(v.name)

    def bad(_):
        raise RuntimeError("no frames")

    v = [Path(f"v{k}.mp4") for k in range(3)]
    job = Job([Step("track v0", func=ok(v[0]), of=v[0]), Step("track v1", func=bad, of=v[1]),
               Step("save v1", func=ok(v[1]), of=v[1]), Step("track v2", func=ok(v[2]), of=v[2])])
    assert not run_job(job, log.append)
    assert did == ["v0.mp4", "v2.mp4"] and job.failed == [v[1]] and job.went_through
    # the first two both fail: then it is not the video (the model, the graphics card, ...)
    job = Job([Step(f"track {x.name}", func=bad, of=x) for x in v])
    assert not run_job(job, log.append) and not job.went_through and len(job.failed) == 2
    # a step for no video in particular stops everything, as before
    job = Job([Step("prepare", func=bad), Step("track v0", func=ok(v[0]), of=v[0])])
    assert not run_job(job, log.append) and not job.went_through and did == ["v0.mp4", "v2.mp4"]


@windows
def test_results_open_in_excel_are_saved_beside_and_put_in_place_later(tmp_path):
    f, log = tmp_path / "summary.csv", []
    pd.DataFrame({"trial": ["old"]}).to_csv(f, index=False)
    with OpenInExcel(f):
        assert pipeline.save_table(pd.DataFrame({"trial": ["new"]}), f, log.append).name == runs.NEW_SUMMARY
        assert pd.read_csv(runs.summary_file(tmp_path))["trial"].tolist() == ["new"]  # read from there meanwhile
        assert "open in Excel" in log[0] and runs.is_results_folder(tmp_path)
    assert runs.summary_file(tmp_path) == f and pd.read_csv(f)["trial"].tolist() == ["new"]
    assert [p.name for p in tmp_path.iterdir()] == ["summary.csv"]


def test_a_tracking_made_with_another_model_is_not_used_when_one_is_chosen(tmp_path, monkeypatch):
    dest = tmp_path / "results"
    old, new = (runs.run_folder(dest, "LvD", "videos", datetime(2024, 12, d)) for d in (1, 23))
    track(old, "V1", 7)
    (new / runs.TRACKING).mkdir(parents=True)
    monkeypatch.setattr(runs, "tracked_with", lambda f: "tadpole_v1")
    monkeypatch.setattr(runs, "same_video", lambda f, v: ("same", str(v)))
    log, v = [], Path("D:/v/V1.mp4")
    assert runs.find_tracked(v, dest) and runs.find_tracked(v, dest, model="tadpole_v1")
    assert runs.find_tracked(v, dest, model="tadpole_v3", log=log.append) is None and "tadpole_v1" in log[0]
    assert not runs.take_over(v, new, dest, log=log.append, model="tadpole_v3")
    assert runs.take_over(v, new, dest, log=log.append) and "with tadpole_v1" in log[-1]  # automatic: used, and said
    # another model chosen later in the same run folder: tracked again, the earlier tracking kept beside it
    assert not runs.take_over(v, new, dest, log=log.append, model="tadpole_v3")
    assert not (new / runs.TRACKING / "V1.predictions.slp").exists() and "kept as" in log[-2]


def test_links_in_pages_work_for_every_name(tmp_path):
    name = "LabA-IVF_533-#_GvL_50%"
    (tmp_path / runs.TRIALS / name).mkdir(parents=True)
    link = runs.trial_link(tmp_path, name)
    assert "#" not in link and "%23" in link and link.endswith(".report.html")


# ---------------------------------------------------------------- two programs, a program that ends in the middle
def test_only_one_program_at_a_time(tmp_path):
    with alone(tmp_path / "x.lock", "busy here"):
        with pytest.raises(Busy, match="busy here"), alone(tmp_path / "x.lock", "busy here"):
            pass
    with alone(tmp_path / "x.lock", "busy here"):  # it goes with its holder
        pass


def test_settings_survive_two_writers_and_a_damaged_file(tmp_path, monkeypatch):
    f = tmp_path / "app_settings.json"
    monkeypatch.setattr(core, "SETTINGS_FILE", str(f))
    ts = [threading.Thread(target=core.save_setting, args=(f"k{k}", k)) for k in range(12)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert core.load_settings() == {f"k{k}": k for k in range(12)}
    f.write_text('{"db_dir": "D:/data', encoding="utf-8")  # cut off by a power failure
    assert core.load_settings() == {}
    core.save_setting("a", 1)
    kept = [p for p in tmp_path.iterdir() if p != f and "D:/data" in p.read_text(encoding="utf-8", errors="ignore")]
    assert core.load_settings() == {"a": 1} and len(kept) == 1
    write_whole(f, "{}")
    assert not list(tmp_path.glob("*.tmp"))


def test_a_joining_that_was_cut_off_never_counts_as_the_joined_video(tmp_path, monkeypatch):
    left = tmp_path / "tad1.partial.mp4"
    left.write_bytes(b"x" * 100)
    assert J.unfinished(left) and not J._real_video(left)
    rec = J.Recording("GH0001", [tmp_path / "GH010001.MP4", tmp_path / "GH020001.MP4"])
    for p in rec.parts:
        p.write_bytes(b"y" * 50)
    with pytest.raises(J.NotFreed):
        J.free_pieces(rec, left)
    assert all(p.exists() for p in rec.parts)


def test_pieces_stay_when_the_drive_reports_a_problem(tmp_path, monkeypatch):
    joined = tmp_path / "tad1.mp4"
    joined.write_bytes(b"x")

    def trouble(_):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(J, "_really_on_the_drive", trouble)
    with pytest.raises(J.NotFreed, match="reports a problem"):
        J._written(joined)


@pytest.mark.parametrize("e, title", [
    (OSError(28, "No space left on device"), "The drive is full"),
    (FileNotFoundError(2, "x", r"Q:\videos\a.mp4"), "Drive not connected"),
    (PermissionError("times_to_check.xlsx is open: close it"), "File in use"),
    (OSError(5, "Input/output error", str(Path(__file__))), "Trouble with a drive")])
def test_windows_errors_are_said_plainly(e, title):
    if sys.platform != "win32" and "Q:" in str(e):
        pytest.skip("Windows only")
    t, text = core.file_trouble(e)
    assert t == title and "Errno" not in text


def test_the_database_folder_that_is_gone_is_said(tmp_path, monkeypatch):
    from tadpole_behavior import webapp

    core.save_setting("db_dir", str(tmp_path / "unplugged"))
    assert not webapp.database_there() and webapp.database_dir() == tmp_path / "unplugged"
    r = webapp.Api().plan(str(tmp_path), "", "138", "tadpole_v3")
    assert r["error"]["title"] == "Database not found" and "unplugged" in r["error"]["message"]
    (tmp_path / "unplugged").mkdir()
    assert webapp.database_there()


def test_a_lone_camera_piece_is_named_before_the_start(tmp_path):
    plan = core.AnalysisPlan("x", tmp_path, 138, "m", [tmp_path / "a.mp4"], [], {}, [tmp_path / "GH012184.MP4"],
                             [tmp_path / "GH012184.MP4"])
    assert "GH012184.MP4" in plan.question() and "Start with the others?" in plan.question()
    plan.lone = []
    assert plan.question() is None and "1 camera piece is left out" in plan.start_note()
