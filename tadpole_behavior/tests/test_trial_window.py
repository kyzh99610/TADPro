"""A trial's own analysis window (<trial>.window.yaml): for a tadpole put into the dish late,
analysed e.g. 2:33-17:33 instead of 1:00-16:00."""
import pytest

from tadpole_behavior.arena import ArenaLayout, halves
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.pipeline import _clock, analyze_pose, find_window, read_window
from tadpole_behavior.synthetic import simulate


def test_read_window(tmp_path):
    f = tmp_path / "LabAIVF_515_GvL_11-25-24.window.yaml"
    f.write_text("start_s: 153\nend_s: 1053\nwhy: put in at 1:33\n", encoding="utf-8")
    assert read_window(f) == (153.0, 1053.0, "put in at 1:33")
    f.write_text("start_s: 90\n", encoding="utf-8")
    assert read_window(f) == (90.0, None, "")
    for bad in ("end_s: 100\n", "start_s: 200\nend_s: 100\n", "start_s: -5\n"):
        f.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            read_window(f)


def test_find_window_order(tmp_path):
    video = tmp_path / "videos" / "tad515.mp4"
    pred = tmp_path / "tracking" / "tad515.predictions.slp"
    layouts = tmp_path / "layouts"
    for d in (video.parent, pred.parent, layouts):
        d.mkdir()
    assert find_window("tad515", pred, layouts, video) is None
    (video.parent / "tad515.window.yaml").write_text("start_s: 1\n")
    assert find_window("tad515", pred, layouts, video) == video.parent / "tad515.window.yaml"
    (pred.parent / "tad515.window.yaml").write_text("start_s: 2\n")
    assert find_window("tad515", pred, layouts, video) == pred.parent / "tad515.window.yaml"
    (layouts / "tad515.window.yaml").write_text("start_s: 3\n")
    assert find_window("tad515", pred, layouts, video) == layouts / "tad515.window.yaml"
    assert find_window("tad516", pred, None, None) is None


def test_clock():
    assert _clock(153) == "2:33" and _clock(1053) == "17:33" and _clock(None) == "the end"


def test_shifted_window_measures_that_part():
    trial = simulate(duration_s=240, seed=3)
    layout = ArenaLayout(trial.arena, halves(trial.arena, 180.0, ("light", "dark")))
    p = AnalysisParams(arena_diameter_mm=trial.arena.diameter_mm, start_s=60, end_s=180)
    res = analyze_pose(trial.pose, layout, p, "syn", None, trial.background, make_plots=False)
    assert res.metrics["window_start_s"] == pytest.approx(60, abs=0.1)
    assert res.metrics["tracked_s"] == pytest.approx(120, abs=1)
