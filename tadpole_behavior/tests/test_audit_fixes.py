"""Fixes from the 2024-11-12 code audit."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior.compare_groups import compare, order_groups
from tadpole_behavior.pipeline import collect_inputs
from tadpole_behavior.review import read_review, write_review


def test_order_groups_puts_before_first():
    assert order_groups(["after", "before"]) == ["before", "after"]
    assert order_groups(["post-pCPA", "pre-pCPA"]) == ["pre-pCPA", "post-pCPA"]
    assert order_groups(["treated", "untreated"]) == ["untreated", "treated"]
    assert order_groups(["Sparse", "Dense", "Individual"]) == ["Individual", "Sparse", "Dense"]  # by density


def test_paired_change_reads_before_to_after():
    rows = []
    for k in range(8):
        rows += [{"trial": f"b{k}", "status": "ok", "phase": "before", "tadpole": f"t{k}", "roi_frac_time": 0.6 + 0.01 * k},
                 {"trial": f"a{k}", "status": "ok", "phase": "after", "tadpole": f"t{k}", "roi_frac_time": 0.3 + 0.012 * k}]
    res, _, _ = compare(pd.DataFrame(rows), "phase", pair="tadpole")
    r = res.set_index("column").loc["roi_frac_time"]
    assert r["effect_name"] == "mean change before -> after" and r["effect"] < 0


def test_partial_tracking_files_are_not_trials(tmp_path):
    for n in ("a.predictions.slp", "b.partial.slp", "c.predictions.slp"):
        (tmp_path / n).write_bytes(b"")
    assert [p.name for p in collect_inputs([str(tmp_path)])] == ["a.predictions.slp", "c.predictions.slp"]


def test_review_row_without_frames_is_skipped(tmp_path):
    checks = pd.DataFrame([{"trial": "t1", "what": "Tadpole lost", "video_from": "1:00.0", "video_to": "1:02.0",
                            "seconds": 2.0, "counted_as": "", "details": "", "kind": "lost",
                            "video_frame_from": 1800, "video_frame_to": 1860}])
    p = write_review(checks, tmp_path / "times_to_check.xlsx")
    tab = pd.read_excel(p, sheet_name="Times to check", dtype={"Your decision": object, "Trial": object})
    tab.loc[0, "Your decision"] = "outside the ROI"
    tab.loc[1] = {c: np.nan for c in tab.columns} | {"Trial": "t1", "Your decision": "in the ROI"}  # frames emptied
    with pd.ExcelWriter(p, engine="openpyxl") as xw:
        tab.to_excel(xw, sheet_name="Times to check", index=False)
    msgs = []
    _, dec = read_review(p, log=msgs.append)
    assert dec == {"t1": [{"video_frame_from": 1800, "video_frame_to": 1860, "code": "out"}]}
    assert any("no video frames" in m for m in msgs)


def test_never_entered_roi_counts_zero_bouts():
    from tadpole_behavior.arena import auto_zones, border_signed_distance, detect_arena
    from tadpole_behavior.config import AnalysisParams
    from tadpole_behavior.pipeline import analyze_pose
    from tadpole_behavior.synthetic import simulate

    t = simulate(duration_s=120, seed=7, roi="quadrant", assay="light_dark")
    layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    roi_obj = next(z for z in layout.zones if z.name == layout.roi_zone())
    pose = t.pose
    near = np.zeros(pose.n_frames, bool)
    for k in range(pose.points.shape[1]):  # drop every frame with any body part in or near the ROI
        sd = border_signed_distance(pose.points[:, k], roi_obj, layout.arena)
        near |= np.nan_to_num(sd, nan=-1e9) > -2 * t.bl_px
    pose.points[near] = np.nan
    pose.scores[near] = np.nan
    res = analyze_pose(pose, layout, AnalysisParams(), "never_in", None)
    assert res.metrics["roi_frac_time"] == 0
    assert res.metrics["roi_n_visits"] == 0
    assert np.isnan(res.metrics["roi_mean_visit_s"])


def test_default_results_dir_is_in_the_project(tmp_path, monkeypatch):
    from tadpole_behavior import sleap_ops

    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(tmp_path / "proj"))
    vids = tmp_path / "lab drive" / "2024-11-10"
    vids.mkdir(parents=True)
    assert sleap_ops.default_results_dir(vids) == tmp_path / "proj" / "results" / "2024-11-10"
    assert sleap_ops.default_results_dir(vids / "tad1.mp4") == tmp_path / "proj" / "results" / "tad1"


def test_model_export_import_round_trip(tmp_path, monkeypatch):
    import zipfile

    from tadpole_behavior import models, sleap_ops

    src = tmp_path / "src"
    for part in ("centroid", "centered_instance"):
        d = src / "tracking" / "runs" / f"m1_{part}"
        d.mkdir(parents=True)
        (d / "best.ckpt").write_bytes(b"weights-" + part.encode())
        (d / "training_config.yaml").write_text("x: 1\n")
        (d / "labels_gt.train.0.slp").write_bytes(b"lab frames")  # must not be exported
    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(src))
    z = models.export_model("m1", tmp_path / "m1.model.zip")
    names = zipfile.ZipFile(z).namelist()
    assert "m1_centroid/best.ckpt" in names and not any("labels_" in n for n in names)

    dst = tmp_path / "dst"
    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(dst))
    assert models.import_model(z, recommend=True) == "m1"
    assert sleap_ops.list_models() == ["m1"] and sleap_ops.recommended_model() == "m1"
    with pytest.raises(FileExistsError):
        models.import_model(z)

    bad = tmp_path / "bad.model.zip"  # a damaged file is refused
    with zipfile.ZipFile(z) as zin, zipfile.ZipFile(bad, "w") as zout:
        for n in zin.namelist():
            data = zin.read(n)
            zout.writestr(n, data + b"!" if n.endswith("best.ckpt") else data)
    with pytest.raises(ValueError, match="damaged"):
        models.import_model(bad, force=True)


def _fake_models(root, names):
    for n in names:
        for part in ("centroid", "centered_instance"):
            d = root / "tracking" / "runs" / f"{n}_{part}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "best.ckpt").write_bytes(b"x")


def test_model_per_test(tmp_path, monkeypatch):
    from tadpole_behavior import sleap_ops as o

    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(tmp_path))
    _fake_models(tmp_path, ["m3", "m4"])
    (tmp_path / "tracking" / "runs" / o.RECOMMENDED_FILE).write_text(
        "m3\nlight_dark: m3\ngreen_light: m4\n# comment: m4\nblue_light: m4\ngreen_light_typo m9\n", encoding="utf-8")
    assert o.recommended_model() == "m3"
    assert o.model_per_test() == {"light_dark": "m3", "green_light": "m4"}
    assert o.recommended_model("green_light") == "m4" and o.recommended_model(None) == "m3"
    assert o.recommended_model("unknown_test") == "m3"
    # a per-test model that is not installed is ignored
    (tmp_path / "tracking" / "runs" / o.RECOMMENDED_FILE).write_text("m3\ngreen_light: m9\n", encoding="utf-8")
    assert o.model_per_test() == {} and o.recommended_model("green_light") == "m3"


def test_models_named_and_doctor_row(tmp_path, monkeypatch):
    """The doctor flags a test's model that is named but not installed (the per-test choice would
    silently fall back to the default model)."""
    from tadpole_behavior import sleap_ops as o

    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(tmp_path))
    _fake_models(tmp_path, ["m3"])
    (tmp_path / "tracking" / "runs" / o.RECOMMENDED_FILE).write_text(
        "m3\nlight_dark: m3\ngreen_light: m4\n# m9\n", encoding="utf-8")
    assert o.models_named() == ["m3", "m4"]
    assert o.model_per_test(installed_only=False) == {"light_dark": "m3", "green_light": "m4"}
    row = next(r for r in o.check_environment() if r[0].startswith("The model chosen for each test"))
    assert row[1] is False and "m4" in row[2]
    _fake_models(tmp_path, ["m4"])
    row = next(r for r in o.check_environment() if r[0].startswith("The model chosen for each test"))
    assert row[1] is True


def test_import_keeps_the_default_model(tmp_path, monkeypatch):
    """The app's import (recommend=None) sets the default only when the named default is missing."""
    from tadpole_behavior import models, sleap_ops as o

    src = tmp_path / "src"
    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(src))
    _fake_models(src, ["m3", "m4"])
    z3, z4 = models.export_model("m3", tmp_path / "m3.model.zip"), models.export_model("m4", tmp_path / "m4.model.zip")
    dst = tmp_path / "dst"
    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(dst))
    (dst / "tracking" / "runs").mkdir(parents=True)
    rec = dst / "tracking" / "runs" / o.RECOMMENDED_FILE
    rec.write_text("m3\nlight_dark: m3\ngreen_light: m4\n", encoding="utf-8")
    models.import_model(z4, recommend=None)  # the default m3 is not installed yet: m4 stands in, the file keeps m3
    assert rec.read_text(encoding="utf-8").splitlines() == ["m3", "light_dark: m3", "green_light: m4"]
    from tadpole_behavior import sleap_ops
    assert sleap_ops.recommended_model() == "m4"  # until m3 is installed
    rec.write_text("m3\nlight_dark: m3\ngreen_light: m4\n", encoding="utf-8")
    models.import_model(z3, recommend=None)  # m3 named and now installed: stays the default
    models.import_model(z4, recommend=None, force=True)
    assert rec.read_text(encoding="utf-8").splitlines() == ["m3", "light_dark: m3", "green_light: m4"]


def test_tracking_progress_lines_feed_the_bar_not_the_log():
    """fast_track.py prints 'PROGRESS <done> <total>' (TADPOLE_PROGRESS=1, set by run_job): run_job hands
    those to the progress callback and keeps them out of the log."""
    import sys

    from tadpole_behavior import sleap_ops as o

    code = ("import os; assert os.environ.get('TADPOLE_PROGRESS') == '1'; "
            "print('loading'); print('PROGRESS 100 400'); print('PROGRESS 400 400'); print('saved')")
    logged, seen = [], []
    ok = o.run_job(o.Job(steps=[o.Step("track", argv=[sys.executable, "-c", code])]), logged.append,
                   progress=lambda d, t: seen.append((d, t)))
    assert ok and seen == [(100, 400), (400, 400)]
    assert "loading" in logged and "saved" in logged and not any("PROGRESS" in str(x) for x in logged)


def test_retired_models_are_not_offered(tmp_path, monkeypatch):
    from tadpole_behavior import gui, sleap_ops as o

    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(tmp_path))
    _fake_models(tmp_path, ["m2", "m3", "m4"])
    (tmp_path / "tracking" / "runs" / o.RECOMMENDED_FILE).write_text(
        "m3\nlight_dark: m3\ngreen_light: m4\nretired: m2\n", encoding="utf-8")
    assert o.retired_models() == {"m2"} and o.usable_models() == ["m3", "m4"]
    assert gui.model_options() == [o.AUTO_MODEL, "m3", "m4"]
    assert o.models_named() == ["m3", "m4"] and o.recommended_model() == "m3"  # the retired line is no model name


def test_latest_labels_and_next_model_name(tmp_path, monkeypatch):
    """The app pre-fills the highest labelling version, never a training/test set; the next model
    name is one above the highest used (results folders count, gaps are not refilled)."""
    import os
    import time

    from tadpole_behavior import sleap_ops as o

    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(tmp_path))
    lab = tmp_path / "experiments" / "exp" / "labels"
    lab.mkdir(parents=True)
    for n in ("proj.v008.slp", "proj.v009.slp", "proj.auto_v002.slp", "train_tadpole_v4.slp", "test_tadpole_v4.slp"):
        (lab / n).write_bytes(b"x")
    later = time.time() + 100  # the test set was saved last
    os.utime(lab / "test_tadpole_v4.slp", (later, later))
    assert o.latest_labels().name == "proj.v009.slp"
    _fake_models(tmp_path, ["tadpole_v3", "tadpole_auto_v2"])
    (tmp_path / "experiments" / "exp" / "runs" / "tadpole_v4").mkdir(parents=True)  # results of a deleted model
    assert o.suggest_model_name() == "tadpole_v5"


def test_choose_models_uses_cached_test(tmp_path, monkeypatch):
    import json

    from tadpole_behavior import sleap_ops as o

    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(tmp_path))
    _fake_models(tmp_path, ["m3", "m4"])
    (tmp_path / "tracking" / "runs" / o.RECOMMENDED_FILE).write_text("m3\ngreen_light: m4\n", encoding="utf-8")
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "tests.json").write_text(json.dumps({str(a.resolve()): "green_light",
                                                              str(b.resolve()): "light_dark"}))
    msgs = []
    assert o.choose_models([a, b], tmp_path / "out", msgs.append) == {a: "m4", b: "m3"}
    assert "green vs light -> model m4" in msgs[0]


def test_model_name_from_provenance():
    from types import SimpleNamespace

    from tadpole_behavior.io import _model_name

    lab = SimpleNamespace(provenance={"model_paths": "['C:/x/runs/tadpole_v4_centroid', 'C:/x/runs/tadpole_v4_centered_instance']"})
    assert _model_name(lab) == "tadpole_v4"
    assert _model_name(SimpleNamespace(provenance={})) == ""


def test_video_clock_follows_dropped_frames(tmp_path):
    """A video can drop frames: frame / fps then drifts from the player's time.
    The clock reads the video's own timestamps (ffprobe) and falls back to frame / fps."""
    import shutil
    import subprocess

    from tadpole_behavior.io import VideoClock, frame_times, video_time

    clock = VideoClock(None, 60.0, 10.0)  # no timestamps: window start + frame / fps
    assert clock(5) == 60.5
    clock = VideoClock(np.array([60.0, 60.1, 60.7, 60.8]), 60.0, 10.0)  # a drop after frame 1
    assert clock(2) == pytest.approx(60.7) and clock(4) == pytest.approx(60.9)  # past the end: steady rate
    df = pd.DataFrame({"x": range(4)})
    df.attrs.update(fps=10.0, window_start_s=60.0, clock=clock)
    assert video_time(df.copy(), 3) == pytest.approx(60.8)  # survives a copy (shared, not deep-copied)
    del df.attrs["clock"]
    assert video_time(df, 3) == pytest.approx(60.3)
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("ffmpeg not installed")
    v = tmp_path / "drop.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10", "-t", "3",
                    "-vf", r"select='not(between(n\,10\,14))'", "-fps_mode", "passthrough", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(v)], check=True)
    t = frame_times(v)
    assert len(t) == 25 and t[0] == 0.0
    assert t[10] - t[9] == pytest.approx(0.6, abs=0.01)  # five frames missing
    assert t[-1] == pytest.approx(2.9, abs=0.01)  # frame / fps would say 2.4
    assert frame_times(tmp_path / "missing.mp4") is None


def test_lying_across_the_dark_edge_stays_listed():
    """The tadpole lay across the light/dark edge, one eye on each side and its gut
    and tail in the light. When the eye midpoint fell a fraction of a pixel over the dark, the
    hidden-zone step cleared its 'straddle' flag, so the stretch was counted dark without being listed
    in times_to_check (when the midpoint fell on the light side it was listed)."""
    from tadpole_behavior.arena import auto_zones, detect_arena
    from tadpole_behavior.config import AnalysisParams
    from tadpole_behavior.metrics import apply_hidden_zone
    from tadpole_behavior.synthetic import simulate

    t = simulate(duration_s=10, seed=3, roi="quadrant", assay="light_dark")
    layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    roi = layout.roi_zone()
    hz = next(z for z in layout.zone_names if z != roi)
    p = AnalysisParams()
    p.zones.hidden_zone = hz
    df = pd.DataFrame({"zone": [roi, hz, hz, roi], "zone_pt_x_px": [1.0] * 4, "zone_pt_y_px": [1.0] * 4,
                       "straddle": [True, True, False, False], "valid": [True] * 4, "in_edge": [False] * 4,
                       "speed_bl_s": [1.0] * 4})
    df.attrs.update(fps=10.0, body_length_px=60.0)
    out, _ = apply_hidden_zone(df, layout, p)
    assert out["straddle"].tolist() == [True, True, False, False]  # across the edge: still flagged
    assert out["valid"].tolist() == [True, False, False, True]  # but no movement data over the dark
    assert np.isnan(out["speed_bl_s"].iloc[1]) and np.isnan(out["speed_bl_s"].iloc[2])
