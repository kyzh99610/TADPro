"""Fixes from the pipeline / run-folder / review-window audit."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior import pipeline, runs
from tadpole_behavior.pipeline import collect_inputs, group_trials, trial_name


# ----------------------------------------------------------------------------- helpers
def _slp(path: Path, video: str | None) -> Path:
    """A minimal .slp (HDF5) that stores a video path the way SLEAP does (videos_json)."""
    import h5py

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        if video is not None:
            d = {"filename": video, "backend": {"type": "MediaVideo", "filename": video}}
            f.create_dataset("videos_json", data=np.array([json.dumps(d).encode()], dtype=object),
                             dtype=h5py.string_dtype())
    return path


def _video(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _fake_result(name: str, value: float, n_checks: int = 1):
    bins = pd.DataFrame({"bin_start_s": [60.0, 120.0], "roi_frac_time": [value, value]})
    checks = pd.DataFrame([{"what": "Tadpole lost", "video_from": "1:00.0", "video_to": "1:02.0", "seconds": 2.0,
                            "counted_as": "x", "details": "x", "kind": "lost", "video_frame_from": 3600 + k,
                            "video_frame_to": 3720 + k, "x_before": 1.0, "y_before": 1.0, "x_after": 2.0,
                            "y_after": 2.0} for k in range(n_checks)])
    return SimpleNamespace(metrics={"roi_frac_time": value, "n_times_to_check": n_checks}, bins=bins,
                           checks=checks, warnings=[])


def _trials_folder(tmp_path: Path, names) -> Path:
    d = tmp_path / "preds"
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        (d / f"{n}.predictions.slp").write_bytes(b"")
    return d


# ----------------------------------------------------------------------------- 1. reuse of earlier tracking
def test_stored_video_and_same_video(tmp_path):
    v1 = _video(tmp_path / "card1" / "GH010045.MP4", b"one")
    v2 = _video(tmp_path / "card2" / "GH010045.MP4", b"two-two")
    slp = _slp(tmp_path / "t" / "GH010045.predictions.slp", str(v1).replace("\\", "/"))
    assert Path(runs.stored_video(slp)) == v1
    assert runs.same_video(slp, v1)[0] == "same"
    assert runs.same_video(slp, v2)[0] == "different"
    gone = _slp(tmp_path / "u" / "GH010045.predictions.slp", str(tmp_path / "gone" / "GH010045.MP4"))
    assert runs.same_video(gone, v1)[0] == "missing"
    junk = tmp_path / "junk.predictions.slp"
    junk.write_bytes(b"x")  # not an .slp: cannot be checked, used as before
    assert runs.stored_video(junk) is None and runs.same_video(junk, v1)[0] == "unknown"


def test_tracking_of_a_same_named_video_from_another_card_is_not_taken_over(tmp_path):
    from tadpole_behavior.review import REVIEW_FILE, read_review, write_review

    v1 = _video(tmp_path / "card1" / "100GOPRO" / "GH010045.MP4", b"card one")
    v2 = _video(tmp_path / "card2" / "100GOPRO" / "GH010045.MP4", b"card two!")
    dest = tmp_path / "results"
    old = dest / "2024-11-13 LvD - 100GOPRO"
    _slp(old / runs.TRACKING / "GH010045.predictions.slp", str(v1))
    runs.record_source(old / runs.TRACKING / "GH010045.predictions.slp", v1)
    one = pd.DataFrame([{"trial": "GH0045", "what": "lost", "video_from": "1:10.0", "video_to": "1:20.0", "seconds": 10,
                         "counted_as": "", "details": "", "kind": "gap", "video_frame_from": 600, "video_frame_to": 700}])
    write_review(one, old / REVIEW_FILE, one.assign(decision="outside the ROI", note="card one"))
    new = dest / "2024-11-19 LvD - 100GOPRO (2)"
    logs = []
    assert runs.find_tracked(v2, dest, log=logs.append) is None
    assert any("another video" in s for s in logs)
    assert not runs.take_over(v2, new, dest, log=logs.append)
    assert not (new / runs.TRACKING / "GH010045.predictions.slp").exists()
    runs.record_source(_slp(new / runs.TRACKING / "GH010045.predictions.slp", str(v2)), v2)  # tracked anew
    assert runs.merge_decisions(new, dest, logs.append) == 0  # card one's decisions are not taken over either
    assert not (new / REVIEW_FILE).exists()
    # the same video is taken over, with its decisions
    again = dest / "2024-11-20 LvD - 100GOPRO"
    assert runs.take_over(v1, again, dest, log=logs.append)
    assert runs.merge_decisions(again, dest, logs.append) == 1
    assert read_review(again / REVIEW_FILE)[1]["GH0045"][0]["code"] == "out"


def test_tracking_whose_video_is_gone_is_tracked_again(tmp_path):
    v = _video(tmp_path / "vids" / "tad1.mp4", b"v")
    dest = tmp_path / "results"
    _slp(dest / "2024-11-13 LvD - vids" / runs.TRACKING / "tad1.predictions.slp", str(tmp_path / "old" / "tad1.mp4"))
    logs = []
    assert not runs.take_over(v, dest / "2024-11-19 LvD - vids", dest, log=logs.append)
    assert any("no longer exists" in s and "tracked again" in s for s in logs)


def test_same_named_tracking_already_in_the_run_folder_from_another_video(tmp_path):
    v1 = _video(tmp_path / "a" / "tad1.mp4", b"a")
    v2 = _video(tmp_path / "b" / "tad1.mp4", b"bb")
    dest = tmp_path / "results"
    run = dest / "2024-11-19 LvD - x"
    dst = _slp(run / runs.TRACKING / "tad1.predictions.slp", str(v1))
    assert runs.take_over(v1, run, dest, log=lambda *_: None)  # its own video: kept
    logs = []
    assert not runs.take_over(v2, run, dest, log=logs.append)  # another video: moved aside, tracked again
    assert not dst.exists() and (run / runs.TRACKING / "tad1.predictions.slp.replaced").exists()
    assert not collect_inputs([str(run / runs.TRACKING)])  # the moved file is never read as a trial
    assert any("another video" in s for s in logs)


def test_windows_paths_compare_the_same_on_any_system():
    assert runs._same_path("E:\\DCIM\\100GOPRO\\", "e:/dcim/100GOPRO")
    assert runs._same_path("\\\\server\\share\\x", "\\\\SERVER\\share\\x\\")
    assert not runs._same_path("E:/DCIM/100GOPRO", "F:/DCIM/100GOPRO")


def test_run_folder_for_another_source_gets_a_number(tmp_path):
    from datetime import datetime

    day = datetime(2024, 11, 19)
    dest = tmp_path / "results"
    base = runs.run_folder(dest, "LvD", "100GOPRO", day)
    assert runs.run_folder_for(dest, "LvD", "100GOPRO", "E:/DCIM/100GOPRO", day) == base  # nothing there yet
    runs.write_run_info(base, {"source": "E:/DCIM/100GOPRO"})
    assert runs.run_folder_for(dest, "LvD", "100GOPRO", "E:\\DCIM\\100GOPRO\\", day) == base  # same source
    second = runs.run_folder_for(dest, "LvD", "100GOPRO", "F:/DCIM/100GOPRO", day)
    assert second.name == base.name + " (2)"
    runs.write_run_info(second, {"source": "F:/DCIM/100GOPRO"})
    assert runs.run_folder_for(dest, "LvD", "100GOPRO", "G:/DCIM/100GOPRO", day).name == base.name + " (3)"
    assert runs.run_folder_for(dest, "LvD", "100GOPRO", "F:/DCIM/100GOPRO", day) == second
    legacy = runs.run_folder(dest, "GvL", "100GOPRO", day)
    legacy.mkdir(parents=True)  # made before sources were recorded: used as before
    assert runs.run_folder_for(dest, "GvL", "100GOPRO", "F:/x", day) == legacy


def test_second_card_through_the_same_reader_is_told_apart_by_size(tmp_path):
    """Card A's GH010045 is tracked from F:/DCIM/100GOPRO; card B is later read through the same reader, so its
    GH010045 has the same path: the size noted with the tracking (and in the run folder) tells them apart."""
    from datetime import datetime

    day = datetime(2024, 11, 19)
    reader = tmp_path / "F" / "DCIM" / "100GOPRO"
    v = _video(reader / "GH010045.MP4", b"card A video")
    dest = tmp_path / "results"
    run_a = runs.run_folder_for(dest, "LvD", "100GOPRO", reader, day, videos=[v])
    runs.write_run_info(run_a, {"source": str(reader)})
    runs.add_fingerprints(run_a, [v])
    pred = _slp(run_a / runs.TRACKING / "GH010045.predictions.slp", str(v))
    runs.record_source(pred, v)
    assert runs.same_video(pred, v)[0] == "same"
    assert runs.run_folder_for(dest, "LvD", "100GOPRO", reader, day, videos=[v]) == run_a  # same card again
    v.write_bytes(b"card B video, a different recording")  # card B in the same reader: same path, other size
    assert runs.same_video(pred, v)[0] == "different"
    run_b = runs.run_folder_for(dest, "LvD", "100GOPRO", reader, day, videos=[v])
    assert run_b.name == run_a.name + " (2)"
    logs = []
    assert not runs.take_over(v, run_b, dest, log=logs.append)  # card A's tracking is not reused
    assert any("another video" in s for s in logs)


def test_run_info_videos_accumulate(tmp_path):
    run = tmp_path / "run"
    runs.write_run_info(run, {"videos": ["a.mp4", "b.mp4"]})
    runs.write_run_info(run, {"videos": ["b.mp4", "c.mp4"], "last_run": "complete"})
    info = runs.read_run_info(run)
    assert info["videos"] == ["a.mp4", "b.mp4", "c.mp4"]
    about = (run / runs.ABOUT).read_text(encoding="utf-8")
    assert "Number of videos: 3" in about and "Last run: complete" in about


# ----------------------------------------------------------------------------- 2./7. the trial sheet
def test_trial_sheet_matching_include_and_own_columns(tmp_path, monkeypatch):
    preds = _trials_folder(tmp_path, ["tad1", "Tad2", "tad3"])
    sheet = tmp_path / "sheet.csv"
    pd.DataFrame({"name": [" TAD1 ", "tad2", "tad3", "tad9", "tad310"], "Include": ["yes", "no", "", "yes", "yes"],
                  "status": ["fresh", "fresh", "old", "x", "x"], "trial": ["t1", "t2", "t3", "t9", "t10"],
                  "group": ["A", "B", "A", "B", "B"]}).to_csv(sheet, index=False)
    seen = {}

    def fake(parts, name=None, metadata=None, **kw):
        seen[name] = metadata
        return _fake_result(name, 0.3)

    monkeypatch.setattr(pipeline, "analyze_trial", fake)
    logs = []
    s = pipeline.analyze_batch([str(preds)], tmp_path / "out", metadata_csv=sheet, log=logs.append)
    assert s["trial"].tolist() == ["tad1", "tad3"]  # Tad2: include = no (column 'Include'), matched ignoring case
    assert (s["status"] == "ok").all()  # a sheet column named 'status' never replaces the real one
    assert s["sheet_status"].tolist() == ["fresh", "old"] and s["sheet_trial"].tolist() == ["t1", "t3"]
    assert s["group"].tolist() == ["A", "A"]  # every sheet column is kept
    assert seen["tad1"]["group"] == "A" and "status" not in seen["tad1"]
    assert any("2 rows of the trial sheet match no trial here: tad9, tad310" in m for m in logs)
    assert any("skip   Tad2" in m for m in logs)


def test_per_trial_summary_keeps_the_real_trial_name(tmp_path):
    from tadpole_behavior.arena import auto_zones, detect_arena
    from tadpole_behavior.config import AnalysisParams
    from tadpole_behavior.synthetic import simulate

    t = simulate(duration_s=30, seed=5, roi="quadrant", assay="green_light")
    lay = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    pipeline.analyze_pose(t.pose, lay, AnalysisParams(), "real", tmp_path, make_plots=False,
                          metadata={"trial": "from sheet", "status": "planned", "group": "A"})
    row = pd.read_csv(tmp_path / "real.summary.csv").iloc[0]
    assert row["trial"] == "real" and row["sheet_trial"] == "from sheet" and row["sheet_status"] == "planned"


# ----------------------------------------------------------------------------- 3./4. names and grouping
def test_trial_name_strips_every_suffix():
    assert trial_name("X.predictions.analysis.h5") == "X"
    assert trial_name("X.mp4.predictions.slp") == "X"
    assert trial_name("X.predictions.slp") == "X" and trial_name("X.analysis.h5") == "X"
    assert trial_name("GH012105.predictions.slp") == "GH012105"
    assert trial_name("tad1_LvD_1-2-24.slp") == "tad1_LvD_1-2-24"


def test_slp_and_its_h5_export_are_one_tracking(tmp_path):
    for n in ("tad1.predictions.slp", "tad1.analysis.h5", "tad2.analysis.h5"):
        (tmp_path / n).write_bytes(b"")
    files = collect_inputs([str(tmp_path)])
    assert [f.name for f in files] == ["tad1.predictions.slp", "tad2.analysis.h5"]
    assert [n for n, _ in group_trials(files)] == ["tad1", "tad2"]
    # the same file given twice counts once
    assert len(collect_inputs([str(tmp_path), str(tmp_path / "tad1.predictions.slp")])) == 2


def test_same_name_and_chapter_from_two_folders_are_separate_trials(tmp_path, monkeypatch):
    for d in ("cardA", "cardB"):
        for n in ("GH010045", "tad1"):
            (tmp_path / d).mkdir(exist_ok=True)
            (tmp_path / d / f"{n}.predictions.slp").write_bytes(b"")
    (tmp_path / "cardA" / "GH020045.predictions.slp").write_bytes(b"")
    clashes = []
    g = dict(group_trials(collect_inputs([str(tmp_path / "cardA"), str(tmp_path / "cardB")]), clashes))
    assert [p.name for p in g["GH0045_cardA"]] == ["GH010045.predictions.slp", "GH020045.predictions.slp"]
    assert [p.name for p in g["GH0045_cardB"]] == ["GH010045.predictions.slp"]
    assert "tad1_cardA" in g and "tad1_cardB" in g and "tad1" not in g and "GH0045" not in g
    assert ("tad1", ["tad1_cardA", "tad1_cardB"]) in clashes
    # different chapters of one recording are still joined
    chap = [Path("x/GH010046.slp"), Path("x/GH020046.slp")]
    assert group_trials(chap) == [("GH0046", chap)]
    monkeypatch.setattr(pipeline, "analyze_trial", lambda parts, name=None, **kw: _fake_result(name, 0.2))
    logs = []
    s = pipeline.analyze_batch([str(tmp_path / "cardA"), str(tmp_path / "cardB")], tmp_path / "out", log=logs.append)
    assert sorted(s["trial"]) == ["GH0045_cardA", "GH0045_cardB", "tad1_cardA", "tad1_cardB"]
    assert any("WARNING" in m and "tad1_cardA, tad1_cardB" in m for m in logs)


def test_literal_path_with_brackets(tmp_path):
    d = tmp_path / "run [2]"
    d.mkdir()
    f = d / "tad[1].predictions.slp"
    f.write_bytes(b"")
    assert collect_inputs([str(f)]) == [f]
    assert collect_inputs([str(d)]) == [f]


# ----------------------------------------------------------------------------- 6. stop mid-run
def test_stop_keeps_earlier_results_of_trials_not_reached(tmp_path, monkeypatch):
    from tadpole_behavior.review import REVIEW_FILE, read_review

    preds = _trials_folder(tmp_path, ["t1", "t2", "t3"])
    out = tmp_path / "out"
    value = {"v": 0.3}
    monkeypatch.setattr(pipeline, "analyze_trial", lambda parts, name=None, **kw: _fake_result(name, value["v"]))
    s1 = pipeline.analyze_batch([str(preds)], out, log=lambda *_: None)
    assert s1.attrs == {"stopped": False, "n_analysed": 3, "n_trials": 3}
    assert len(read_review(out / REVIEW_FILE)[0]) == 3
    value["v"] = 0.6
    calls = {"n": 0}

    def stop_after_one():
        calls["n"] += 1
        return calls["n"] > 1

    logs = []
    s2 = pipeline.analyze_batch([str(preds)], out, should_stop=stop_after_one, log=logs.append)
    assert s2.attrs == {"stopped": True, "n_analysed": 1, "n_trials": 3}
    on_disk = pd.read_csv(out / "summary.csv")
    assert on_disk["trial"].tolist() == ["t1", "t2", "t3"]
    assert on_disk["roi_frac_time"].tolist() == [0.6, 0.3, 0.3]  # t2, t3: the earlier results
    assert (on_disk["status"] == "ok").all()
    bins = pd.read_csv(out / "timebins_all.csv")
    assert sorted(bins["trial"].unique()) == ["t1", "t2", "t3"]
    assert sorted(read_review(out / REVIEW_FILE)[0]["trial"].unique()) == ["t1", "t2", "t3"]
    assert any(m.startswith("Stopped: 1 of 3") for m in logs)


def test_stop_without_earlier_results_marks_the_rest(tmp_path, monkeypatch):
    preds = _trials_folder(tmp_path, ["t1", "t2", "t3"])
    monkeypatch.setattr(pipeline, "analyze_trial", lambda parts, name=None, **kw: _fake_result(name, 0.3))
    calls = {"n": 0}

    def stop_after_two():
        calls["n"] += 1
        return calls["n"] > 2

    s = pipeline.analyze_batch([str(preds)], tmp_path / "out", should_stop=stop_after_two, log=lambda *_: None)
    assert s["status"].tolist() == ["ok", "ok", "not analyzed (stopped)"]
    assert s.attrs["stopped"] and s.attrs["n_analysed"] == 2


def test_only_some_trials_the_rest_keep_their_results_in_order(tmp_path, monkeypatch):
    """only={...}: e.g. after the video check of look-alikes changed a few trials of a folder."""
    from tadpole_behavior.review import REVIEW_FILE, read_review

    preds = _trials_folder(tmp_path, ["t1", "t2", "t3"])
    out = tmp_path / "out"
    value = {"v": 0.3}
    called = []

    def fake(parts, name=None, **kw):
        called.append(name)
        return _fake_result(name, value["v"])

    monkeypatch.setattr(pipeline, "analyze_trial", fake)
    pipeline.analyze_batch([str(preds)], out, log=lambda *_: None)
    value["v"], called[:] = 0.6, []
    logs = []
    s = pipeline.analyze_batch([str(preds)], out, only={"t2", "t9"}, log=logs.append)
    assert called == ["t2"]
    assert s.attrs == {"stopped": False, "n_analysed": 1, "n_trials": 1}
    on_disk = pd.read_csv(out / "summary.csv")
    assert on_disk["trial"].tolist() == ["t1", "t2", "t3"]  # the folder's order kept
    assert on_disk["roi_frac_time"].tolist() == [0.3, 0.6, 0.3]
    assert (on_disk["status"] == "ok").all()
    assert sorted(pd.read_csv(out / "timebins_all.csv")["trial"].unique()) == ["t1", "t2", "t3"]
    assert sorted(read_review(out / REVIEW_FILE)[0]["trial"].unique()) == ["t1", "t2", "t3"]
    assert any("not here: t9" in m for m in logs)
    # a trial with no earlier result is marked, not dropped
    s = pipeline.analyze_batch([str(preds)], tmp_path / "fresh", only={"t1"}, log=lambda *_: None)
    assert s["status"].tolist() == ["ok"] + ["not analyzed (not in the trials asked for)"] * 2


def test_no_tracking_files_never_empty_the_earlier_results(tmp_path, monkeypatch):
    """Dec 30, 2024: measuring a folder whose tracking files lie elsewhere wrote an empty table over the good one."""
    preds, out = _trials_folder(tmp_path, ["t1", "t2", "t3"]), tmp_path / "out"
    monkeypatch.setattr(pipeline, "analyze_trial", lambda parts, name=None, **kw: _fake_result(name, 0.3))
    pipeline.analyze_batch([str(preds)], out, log=lambda *_: None)
    files = {f: f.read_bytes() for f in out.iterdir() if f.is_file()}
    logs = []
    for only in (None, {"t2"}):
        s = pipeline.analyze_batch([str(tmp_path / "elsewhere")], out, only=only, log=logs.append)
        assert s["trial"].tolist() == ["t1", "t2", "t3"] and s.attrs["n_analysed"] == 0
        assert {f: f.read_bytes() for f in out.iterdir() if f.is_file()} == files
    assert any("Nothing was changed" in m for m in logs)
    from tadpole_behavior.app_core import result_note

    assert result_note([(out, s)])[0].startswith("Nothing was measured: no tracking files were found.")
    # one tracking file is gone: its row stays when only others are measured, and is named when all are
    next(preds.glob("t3*")).unlink()
    s = pipeline.analyze_batch([str(preds)], out, only={"t1"}, log=lambda *_: None)
    assert s["trial"].tolist() == ["t1", "t2", "t3"] and s.set_index("trial").at["t3", "roi_frac_time"] == 0.3
    logs.clear()
    s = pipeline.analyze_batch([str(preds)], out, log=logs.append)
    assert s["trial"].tolist() == ["t1", "t2"] and any("t3" in m and "WARNING" in m for m in logs)


# ----------------------------------------------------------------------------- 8. clean-up and caches
def test_old_error_report_is_removed_and_stale_report_deleted(tmp_path, monkeypatch):
    preds = _trials_folder(tmp_path, ["t1"])
    out = tmp_path / "out"
    mode = {"fail": True}

    def fake(parts, name=None, out_dir=None, **kw):
        if mode["fail"]:
            raise RuntimeError("broken")
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / f"{name}.report.html").write_text("new report")
        return _fake_result(name, 0.3)

    monkeypatch.setattr(pipeline, "analyze_trial", fake)
    (out / "t1").mkdir(parents=True)
    (out / "t1" / "t1.report.html").write_text("old report")
    s = pipeline.analyze_batch([str(preds)], out, log=lambda *_: None)
    assert s.loc[0, "status"] == "error: broken"
    assert (out / "t1.error.txt").exists() and not (out / "t1" / "t1.report.html").exists()
    mode["fail"] = False
    s = pipeline.analyze_batch([str(preds)], out, log=lambda *_: None)
    assert s.loc[0, "status"] == "ok" and not (out / "t1.error.txt").exists()


def test_images_on_non_ascii_paths(tmp_path):
    d = tmp_path / "Kaulquappe_ä_蝌蚪"
    d.mkdir()
    img = np.zeros((20, 30, 3), np.uint8)
    img[5:10, 5:10] = (10, 200, 30)
    pipeline._imwrite(d / "bg.png", img)
    assert np.array_equal(pipeline._imread(d / "bg.png"), img)
    assert pipeline._imread(d / "missing.png") is None


def test_background_cache_belongs_to_its_video(tmp_path, monkeypatch):
    from tadpole_behavior.arena import auto_zones, detect_arena
    from tadpole_behavior.config import AnalysisParams
    from tadpole_behavior.synthetic import simulate

    t = simulate(duration_s=20, seed=4, roi="quadrant", assay="green_light")
    lay = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    lay.save(tmp_path / "T.arena.yaml")
    pose = t.pose
    pose.fps = pose.fps or 30.0
    monkeypatch.setattr(pipeline, "load_predictions", lambda p: pose)
    monkeypatch.setattr(pipeline, "_frame_times", lambda *a, **k: None)
    made = []

    def bg(video):
        made.append(Path(video).name)
        return t.background

    monkeypatch.setattr(pipeline, "compute_background", bg)
    v1 = _video(tmp_path / "a" / "T.mp4", b"first video")
    v2 = _video(tmp_path / "b" / "T.mp4", b"another video, other size")
    out = tmp_path / "out"
    p = AnalysisParams()
    for v in (v1, v1, v2, v2):
        pipeline.analyze_trial(tmp_path / "T.predictions.slp", video=v, layout=tmp_path / "T.arena.yaml", params=p,
                               out_dir=out, name="T", make_plots=False)
    assert len(made) == 2  # once per video, not reused across videos of the same trial name
    meta = json.loads((out / "T.background.json").read_text())
    assert meta == {"video": "T.mp4", "video_size": v2.stat().st_size}
    # a cache from before videos were recorded with it is trusted (earlier results stay as they were)
    (out / "T.background.json").unlink()
    pipeline.analyze_trial(tmp_path / "T.predictions.slp", video=v1, layout=tmp_path / "T.arena.yaml", params=p,
                           out_dir=out, name="T", make_plots=False)
    assert len(made) == 2
    assert pipeline._cache_matches({"scene_start_s": 3.0}, v1)
    assert not pipeline._cache_matches({"scene_start_s": 3.0, "video": "T.mp4", "video_size": 1}, v1)


# ----------------------------------------------------------------------------- 9. hidden zone and dish size
def test_light_dark_without_hidden_zone_defaults_to_dark(tmp_path):
    from tadpole_behavior.arena import ArenaLayout, auto_zones, detect_arena, halves
    from tadpole_behavior.config import AnalysisParams
    from tadpole_behavior.synthetic import simulate

    t = simulate(duration_s=30, seed=6, roi="quadrant", assay="light_dark")
    lay = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    assert set(lay.zone_names) == {"light", "dark"} and lay.roi_zone() == "light"
    p = AnalysisParams()
    res = pipeline.analyze_pose(t.pose, lay, p, "lvd", tmp_path, make_plots=False)
    assert any("name no hidden zone" in w for w in res.warnings)
    assert p.zones.hidden_zone is None  # the caller's settings are not changed
    from tadpole_behavior.config import AnalysisParams as AP

    # 'dark' was considered as the hidden zone (hidden_zone_auto then found this synthetic tadpole visible there)
    assert res.metrics["qc_frac_detections_in_hidden_zone"] > 0
    assert res.metrics["qc_hidden_zone_seen"] or AP.load(tmp_path / "lvd.params.yaml").zones.hidden_zone == "dark"
    # hidden zone set by the settings: nothing changes, no note
    p2 = AnalysisParams()
    p2.zones.hidden_zone = "dark"
    res2 = pipeline.analyze_pose(t.pose, lay, p2, "lvd2", None, make_plots=False)
    assert not any("name no hidden zone" in w for w in res2.warnings)
    assert res2.metrics["roi_frac_time"] == res.metrics["roi_frac_time"]
    # 'none' (or off / false in the settings) = explicitly no hidden zone: no default, saved as 'none'
    for off in ("none", "off", False):
        p3 = AnalysisParams()
        p3.zones.hidden_zone = off
        r = pipeline.analyze_pose(t.pose, lay, p3, "off", tmp_path, make_plots=False)
        assert not any("name no hidden zone" in w for w in r.warnings)
        assert r.metrics.get("analysis_scope", "") == "" or "visible area only" not in r.metrics["analysis_scope"]
        assert AP.load(tmp_path / "off.params.yaml").zones.hidden_zone == "none"
    # equal light and dark halves have no ROI (no PI): left as they were
    half = ArenaLayout(t.arena, halves(t.arena, 180.0, ("light", "dark")))
    res3 = pipeline.analyze_pose(t.pose, half, AnalysisParams(), "half", None, make_plots=False)
    assert not any("name no hidden zone" in w for w in res3.warnings)


def test_typed_dish_diameter_differing_from_the_layout_is_reported(tmp_path):
    from tadpole_behavior.arena import auto_zones, detect_arena
    from tadpole_behavior.config import AnalysisParams
    from tadpole_behavior.synthetic import simulate

    t = simulate(duration_s=20, seed=8, roi="quadrant", assay="green_light")
    lay = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    d = lay.arena.diameter_mm
    res = pipeline.analyze_pose(t.pose, lay, AnalysisParams(arena_diameter_mm=d * 1.1), "x", None, make_plots=False)
    note = [w for w in res.warnings if "dish diameter" in w]
    assert note and f"{d * 1.1:g} mm" in note[0] and f"{d:g} mm" in note[0]
    assert res.layout.arena.diameter_mm == d  # the layout's value is still the one used
    same = pipeline.analyze_pose(t.pose, lay, AnalysisParams(arena_diameter_mm=d * 1.005), "y", None,
                                 make_plots=False)
    assert not [w for w in same.warnings if "dish diameter" in w]
    assert same.metrics["body_length_mm"] == res.metrics["body_length_mm"]


# ----------------------------------------------------------------------------- 5. the review window
def test_review_window_keeps_decisions_typed_in_excel(tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    import openpyxl

    from tadpole_behavior import review_gui
    from tadpole_behavior.review import REVIEW_FILE, SHEET, read_review, write_review

    checks = pd.DataFrame([{"trial": "t1", "what": "Tadpole lost", "video_from": "1:00.0", "video_to": "1:10.0",
                            "seconds": s, "counted_as": "x", "details": "x", "kind": "lost",
                            "video_frame_from": f, "video_frame_to": f + 300} for f, s in ((1800, 10.0), (5400, 5.0))])
    write_review(checks, tmp_path / REVIEW_FILE)
    for fn in ("showerror", "showinfo", "showwarning"):
        monkeypatch.setattr(review_gui.messagebox, fn, lambda *a, **k: None)
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    try:
        win = review_gui.ReviewWindow(root, tmp_path)
        win.withdraw()
        win.update()
        # meanwhile, in Excel: a decision on the second stretch, and a row inserted at the top
        wb = openpyxl.load_workbook(tmp_path / REVIEW_FILE)
        ws = wb[SHEET]
        head = [c.value for c in ws[1]]
        ws.insert_rows(2)
        for r in range(3, ws.max_row + 1):
            if ws.cell(r, head.index("video_frame_from") + 1).value == 5400:
                ws.cell(r, head.index("Your decision") + 1, value="outside the ROI")
        wb.save(tmp_path / REVIEW_FILE)
        k = next(i for i, v in enumerate(win.rows) if v["video_frame_from"] == 1800)
        win.tree.selection_set(str(k))
        win.update()
        win._decide("in the ROI")
        _, dec = read_review(tmp_path / REVIEW_FILE)
        got = {d["video_frame_from"]: d["code"] for d in dec["t1"]}
        assert got == {1800: "roi", 5400: "out"}  # the Excel decision was not overwritten
        assert {v["video_frame_from"]: v.get("Your decision") for v in win.rows} == {1800: "in the ROI",
                                                                                     5400: "outside the ROI"}
        win.destroy()
    finally:
        root.destroy()
