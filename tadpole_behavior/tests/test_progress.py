"""How far a long job is, for people: one bar, the time left, and a row
per video with what is being done with it and its result."""
import json
import threading
import time
from types import SimpleNamespace

import pandas as pd
import pytest

from tadpole_behavior import app_core as core
from tadpole_behavior import pipeline, runs, webapp
from tadpole_behavior import sleap_ops as ops


@pytest.fixture
def clock(monkeypatch):
    c = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(core, "time", SimpleNamespace(monotonic=lambda: c.now, time=time.time, sleep=time.sleep))
    monkeypatch.setattr(core, "left_text", lambda seconds: seconds)  # the number itself
    return c


def test_time_left_follows_the_real_speed_and_the_bar_never_goes_back(clock):
    told = []
    work = {("track", "a"): 100.0, ("track", "b"): 100.0, ("measure", "a"): 20.0, ("measure", "b"): 20.0}
    p = core.Progress(lambda **k: told.append(k), work, timed=("measure",))
    p.show()
    assert told[-1]["left"] == pytest.approx(240)  # the usual time, before anything is known
    p.at("track", "a")
    for s in range(1, 51):  # this computer is half as fast today: 200 s for each video
        clock.now += 2
        p.at("track", "a", s / 100)
        p.show()
    assert told[-1]["left"] == pytest.approx(100 + 200 + 40, rel=0.15)
    bar = [k["fraction"] for k in told if "fraction" in k]
    assert bar == sorted(bar) and 0.15 < bar[-1] < 0.35
    rows = {k["item"][0]: k["item"][1]["fraction"] for k in told if "item" in k}
    assert 0.3 < rows["a"] < 0.5 and rows["b"] == 0
    p.at("track", "a", 1)
    p.drop("b")  # this video failed: nothing more to do for it
    p.show()
    assert told[-1]["left"] == pytest.approx(20)
    p.at("measure", "a")  # says nothing while it works: its bar fills with its usual time, never to the end
    clock.now += 10
    p.show()
    assert told[-1]["left"] == pytest.approx(10)
    clock.now += 60
    p.show()
    assert told[-1]["fraction"] < 1 and 0 < told[-1]["left"] < 1.01
    p.at("measure", "a", 1)
    assert told[-1]["left"] == 0 and p.seconds("measure", "a") == pytest.approx(70)


def test_the_speed_of_this_computer_is_remembered():
    assert core.speed("track", 0.02) == 0.02
    core.learn_speeds({"track": [0.01, 0.5, 0.03], "check": []})  # the middle one: one odd video does not count
    assert core.speed("track", 0.02) == 0.03 and core.speed("check", 2.0) == 2.0
    core.learn_speeds({"track": [0.05]})
    assert core.speed("track", 0.02) == pytest.approx(0.04)


def test_times_are_said_in_words():
    assert [core.time_text(s) for s in (10, 70, 1500, 3600, 3900, 7000)] == [
        "less than a minute", "1 min", "25 min", "1 h", "1 h 5 min", "1 h 55 min"]
    assert core.left_text(20) == "Less than a minute left"
    assert core.left_text(3900).startswith("About 1 h 5 min left, done at about ") and core.left_text(3900)[-2:] in ("AM", "PM")


def test_the_time_for_videos_on_a_slow_drive_is_said_right(tmp_path, monkeypatch):
    """The lab's joined videos on external hard drives (8 to 14 s per GB to read, the comparing itself takes 2)."""
    small = tmp_path / "small.mp4"
    small.write_bytes(b"0" * 1000)
    assert core.read_speed(small) == 0  # too small to tell
    monkeypatch.setattr(core, "read_speed", lambda p: 14.0 if "external" in str(p) else 0.3)
    rec = SimpleNamespace(parts=[tmp_path / "GH012126.MP4", tmp_path / "GH022126.MP4"], size=100e9)
    said = [core.join_plan([core.JoinItem("0", rec, None, tmp_path / d / "a.mp4")], True)["text"] for d in ("here", "external")]
    assert "This takes about 3 min" in said[0] and "This takes about 23 min" in said[1]


def test_the_page_gets_only_what_changed():
    api, go, on = webapp.Api(), threading.Event(), threading.Event()

    def work(job):
        job.report(status="Finding the tadpole in a", fraction=0.1, left="About 9 min left", steps=["one", "two"], step=0)
        job.report(item=("a", {"name": "a", "state": "work", "fraction": 0.2}))
        job.report(item=("b", {"name": "b", "state": "wait"}))
        on.set()
        go.wait(10)
        job.report(item=("a", {"fraction": 0.3}), step=1)

    jid = api._jobs.start(work)
    assert on.wait(10)
    r = api.poll(jid, 0, 0)
    assert r["items"] == [{"id": "a", "name": "a", "state": "work", "fraction": 0.2}, {"id": "b", "name": "b", "state": "wait"}]
    assert r["info"] == {"left": "About 9 min left", "steps": ["one", "two"], "step": 0} and not r["done"]
    assert api.poll(jid, 0, r["seen"])["items"] == []
    go.set()
    for _ in range(200):
        last = api.poll(jid, 0, r["seen"])
        if last["done"]:
            break
        time.sleep(0.02)
    assert last["items"] == [{"id": "a", "fraction": 0.3}] and last["info"]["step"] == 1 and last["info"]["left"]


# ---------------------------------------------------------------- an analysis, video by video
@pytest.fixture
def analysis(tmp_path, monkeypatch):
    """Three videos of one day, two tests; the tracking and the measuring are played."""
    src = tmp_path / "LabA-IVF549-551_GvL+LvD_12-22-24"
    src.mkdir()
    vids = []
    for n, t in ((549, "GvL"), (550, "LvD"), (551, "GvL")):
        vids.append(src / f"LabAIVF_{n}_{t}_12-22-24.mp4")
        vids[-1].write_bytes(b"\0" * 1000)
    shows = {v: "light_dark" if "LvD" in v.stem else "green_light" for v in vids}

    def look(videos, log, found=None, stop=None, like=None):
        for v in videos:
            found(v, shows[v])
        return dict(shows)

    def job(videos, model, out, skip_existing=True, log=print):
        return ops.Job(steps=[ops.Step(f"[{k}/{len(videos)}] Tracking {v.name} (model x)", of=v)
                              for k, v in enumerate(videos, 1)]), None

    def play(job, log, stop, progress=None):
        for k, s in enumerate(job.steps, 1):
            log(f"\n=== Step {k}: {s.title}")
            progress(500, 1000)
        return True

    def measure(inputs, out, params, log=print, should_stop=None, trial_subdir=None, on_trial=None, only=None):
        rows = []
        for v in vids:
            test = "LvD" if "LvD" in v.stem else "GvL"
            if f" {test} " not in f" {out.name} " or (only is not None and v.stem not in only):
                continue
            on_trial(v.stem, None, None)
            page = runs.trial_dir(out, v.stem) / f"{v.stem}.report.html"
            page.parent.mkdir(parents=True, exist_ok=True)
            page.write_text("report")
            failed = v.stem.startswith("LabAIVF_551")
            rows.append({"trial": v.stem, "status": "error: no dish found" if failed else "ok", "detected_test": test,
                         "roi_frac_time": float("nan") if failed else 0.5, "window_s": 900.0})
            on_trial(v.stem, None, dict(rows[-1]))
        s = pd.DataFrame(rows)
        return s

    monkeypatch.setattr(ops, "video_tests", look)
    monkeypatch.setattr(ops, "track_job", job)
    monkeypatch.setattr(ops, "run_job", play)
    monkeypatch.setattr(pipeline, "analyze_batch", measure)
    monkeypatch.setattr(core, "add_to_database", lambda *a: None)
    return core.AnalysisPlan(str(src), tmp_path / "results", 138.0, "x", vids, list(vids), dict.fromkeys(vids, 1000), [])


def test_an_analysis_shows_each_video_from_waiting_to_its_result(analysis):
    said, rows, steps = [], {}, []

    def report(status=None, fraction=None, item=None, **info):
        if status:
            said.append(status)
        if item:
            rows.setdefault(item[0], []).append(item[1])
        if "step" in info:
            steps.append(info["step"])

    core.analyze_videos(analysis, None, lambda s: None, threading.Event(), report)
    assert steps == [0, 1, 2]
    assert [s for s in said if s.startswith("Finding")] == [  # one test after the other, counted as they are done
        "Finding the tadpole in LabAIVF_549_GvL_12-22-24 (video 1 of 3)",
        "Finding the tadpole in LabAIVF_551_GvL_12-22-24 (video 2 of 3)",
        "Finding the tadpole in LabAIVF_550_LvD_12-22-24 (video 3 of 3)"]
    assert "Measuring LabAIVF_550_LvD_12-22-24 (3 of 3)" in said
    a = rows["LabAIVF_549_GvL_12-22-24"]
    assert [r["state"] for r in a if "state" in r] == ["wait", "work", "wait", "work", "done"]
    assert {"test": "GvL"} in a and a[-1]["text"] == "PI 0.500" and a[-1]["pref"] == "preferrer"
    assert a[-1]["page"].endswith("LabAIVF_549_GvL_12-22-24.report.html")
    assert rows["LabAIVF_551_GvL_12-22-24"][-1]["state"] == "fail"
    assert "no dish found" in rows["LabAIVF_551_GvL_12-22-24"][-1]["text"]


def test_the_end_says_what_could_not_be_measured(tmp_path):
    def run(*status):
        s = pd.DataFrame({"trial": [f"t{k}" for k in range(len(status))], "status": status, "roi_zone": "light"})
        return core.result_note([(tmp_path / "run", s)])[0].split(" Results: ")[0]

    assert run("ok", "ok") == "Done: 2 trials analyzed."
    assert run("ok", "error: no dish found") == "Done: 1 of 2 trials analyzed. 1 could not be measured."
    assert run("error: x") == "The trial could not be measured."
    assert run("error: x", "error: y") == "None of the 2 trials could be measured."


def test_a_tracking_that_fails_says_which_video_and_the_others_go_on(analysis, monkeypatch):
    def breaks(job, log, stop, progress=None):
        """run_job with one bad video: noted, the others tracked."""
        for k, s in enumerate(job.steps, 1):
            log(f"\n=== Step {k}: {s.title}")
            if "549" in s.title:
                job.failed.append(s.of)
        job.went_through = True
        return False

    monkeypatch.setattr(ops, "run_job", breaks)
    rows = {}
    done = core.analyze_videos(analysis, None, lambda s: None, threading.Event(),
                               lambda item=None, **k: rows.setdefault(item[0], {}).update(item[1]) if item else None)
    assert rows["LabAIVF_549_GvL_12-22-24"]["state"] == "fail"
    assert "may be damaged" in rows["LabAIVF_549_GvL_12-22-24"]["text"]
    assert rows["LabAIVF_550_LvD_12-22-24"]["state"] == "done"
    assert "could not be found in LabAIVF_549_GvL_12-22-24" in core.result_note(done)[0]

    def stops(job, log, stop, progress=None):
        """run_job when the first two fail: not the videos' fault, nothing more is tried."""
        job.failed += [s.of for s in job.steps[:2]]
        return False

    monkeypatch.setattr(ops, "run_job", stops)
    with pytest.raises(core.UserError, match="Finding the tadpole failed"):
        core.analyze_videos(analysis, None, lambda s: None, threading.Event(), lambda **k: None)


def test_videos_joined_just_now_can_be_analyzed_alone(tmp_path, monkeypatch):
    src = tmp_path / "s"
    src.mkdir()
    for n in ("tad1_LvD_1-2-24", "tad2_LvD_1-2-24", "tad3_LvD_1-2-24"):
        (src / f"{n}.mp4").write_bytes(b"\0" * 1000)
    monkeypatch.setattr(ops, "find_sleap", lambda: SimpleNamespace(sleap_track="x"))
    monkeypatch.setattr(ops, "count_frames", lambda vids: 100)
    two = [str(src / "tad1_LvD_1-2-24.mp4"), str(src / "tad3_LvD_1-2-24.mp4")]
    p = core.plan_analysis(str(src), str(tmp_path / "out"), "138", "x", two)
    assert [str(v) for v in p.vids] == two
    assert len(core.plan_analysis(str(src), str(tmp_path / "out"), "138", "x").vids) == 3


def test_only_new_trials_are_offered_for_analysis(tmp_path, monkeypatch):
    from tadpole_behavior import database

    monkeypatch.setattr(database, "table", lambda d: (pd.DataFrame({"trial": ["LabAIVF_533_GvL_12-18-24"]}), None))
    a, b = tmp_path / "LabAIVF_533_GvL_12-18-24.mp4", tmp_path / "LabAIVF_555_GvL_12-23-24.mp4"
    assert core.not_analyzed([a, b], tmp_path) == [b]
    monkeypatch.setattr(database, "table", lambda d: json.loads("no database"))
    assert core.not_analyzed([a, b], tmp_path) == [a, b]
