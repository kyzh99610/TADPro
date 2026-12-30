import numpy as np
import pandas as pd
import pytest

from tadpole_behavior.arena import ArenaLayout, auto_zones, detect_arena, halves
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.events import runs
from tadpole_behavior.pipeline import analyze_pose
from tadpole_behavior.synthetic import simulate


@pytest.fixture(scope="module")
def trial():
    return simulate(duration_s=240, seed=3)


@pytest.fixture(scope="module")
def result(trial, tmp_path_factory):
    layout = ArenaLayout(trial.arena, halves(trial.arena, 180.0, ("light", "dark")))
    params = AnalysisParams(arena_diameter_mm=trial.arena.diameter_mm)
    out = tmp_path_factory.mktemp("out")
    return analyze_pose(trial.pose, layout, params, "syn", out, trial.background), out


def test_outputs_written(result):
    res, out = result
    for suffix in ("frames.csv", "swim_episodes.csv", "stalls.csv", "visits.csv", "timebins.csv", "summary.csv",
                   "report.html", "trajectory.png", "timeline.png", "arena.yaml"):
        assert (out / f"syn.{suffix}").exists(), suffix
    assert len(pd.read_csv(out / "syn.summary.csv")) == 1


def test_body_length_recovered(trial, result):
    res, _ = result
    assert res.metrics["body_length_px"] == pytest.approx(trial.bl_px, rel=0.1)
    assert res.metrics["body_length_mm"] == pytest.approx(trial.bl_px / 10, rel=0.1)


def test_preference_matches_truth(trial, result):
    res, _ = result
    true_light = (trial.true_position[:, 0] < trial.split_x).mean()
    assert res.metrics["frac_time_light"] == pytest.approx(true_light, abs=0.03)
    assert res.metrics["preference_pair"] == "light_vs_dark"
    assert res.metrics["preference_index"] > 0  # simulated animal prefers the light side


def test_swim_episode_detection_matches_truth(trial, result):
    res, _ = result
    true_episodes = runs(trial.true_swimming)
    assert res.metrics["n_swim_starts"] == pytest.approx(len(true_episodes), rel=0.15)
    assert len(res.swim_episodes) == res.metrics["n_swim_starts"]
    assert "swim_episode" in res.swim_episodes and "pause_to_next_s" in res.swim_episodes
    det = res.frames["swimming"].to_numpy()
    agree = (det == trial.true_swimming).mean()
    assert agree > 0.9


def test_thigmotaxis(result):
    res, _ = result
    m = res.metrics
    assert 0 <= m["frac_time_edge"] <= 1
    assert m["frac_time_edge"] > 0.5  # wall-following simulation


@pytest.mark.parametrize("p_left,sign", [(0.9, 1), (0.1, -1)])
def test_turn_direction_convention(p_left, sign):
    """A tadpole that mostly turns left (counter-clockwise seen from above) must get
    more left than right turns and a positive laterality index (and vice versa)."""
    t = simulate(duration_s=240, seed=5, p_left_turn=p_left, p_pref=0.0)
    layout = ArenaLayout(t.arena, [])
    m = analyze_pose(t.pose, layout, AnalysisParams(), "lat", None).metrics
    assert np.sign(m["turn_laterality_index"]) == sign
    assert abs(m["turn_laterality_index"]) > 0.3


def test_eye_convention_and_swaps(result):
    res, _ = result
    assert res.metrics["qc_eye_label_convention"] == "anatomical"


def test_mirrored_eye_labels_detected(trial):
    pose = trial.pose
    pts = pose.points.copy()
    pts[:, [0, 1]] = pts[:, [1, 0]]  # labels follow image side instead of anatomy
    from tadpole_behavior.io import PoseData

    mirrored = PoseData(pts, pose.scores, pose.node_names, pose.fps, None, pose.frame_shape)
    layout = ArenaLayout(trial.arena, halves(trial.arena, 180.0, ("light", "dark")))
    res = analyze_pose(mirrored, layout, AnalysisParams(), "m", None)
    assert res.metrics["qc_eye_label_convention"] == "mirrored"


def test_auto_layout_end_to_end(trial):
    arena = detect_arena(trial.background, trial.arena.diameter_mm)
    layout = auto_zones(trial.background, arena)
    res = analyze_pose(trial.pose, layout, AnalysisParams(), "auto", None)
    true_light = (trial.true_position[:, 0] < trial.split_x).mean()
    assert res.metrics["frac_time_light"] == pytest.approx(true_light, abs=0.05)


def test_time_window(trial):
    layout = ArenaLayout(trial.arena, halves(trial.arena, 180.0, ("light", "dark")))
    res = analyze_pose(trial.pose, layout, AnalysisParams(start_s=60, end_s=120), "w", None)
    assert res.metrics["duration_s"] == pytest.approx(60, abs=0.1)
    assert res.metrics["window_start_frame"] == 1800
    assert res.metrics["qc_window_short_s"] == 0
    assert not any("video ends" in w for w in res.warnings)


def test_a_video_that_ends_before_the_trial_starts_says_so(trial):
    """A recording stopped by accident."""
    layout = ArenaLayout(trial.arena, halves(trial.arena, 180.0, ("light", "dark")))
    with pytest.raises(ValueError, match="only 4:00 long, and the trial starts at 5:00"):
        analyze_pose(trial.pose, layout, AnalysisParams(start_s=300, end_s=1200), "stopped", None)


def test_window_longer_than_video_is_flagged(trial):
    """Lab rule 1:00-16:00 = 900 s: a video that stops early must be flagged, not silently scored
    out of fewer seconds."""
    layout = ArenaLayout(trial.arena, halves(trial.arena, 180.0, ("light", "dark")))
    res = analyze_pose(trial.pose, layout, AnalysisParams(start_s=60, end_s=960), "short", None)  # video is 240 s
    assert res.metrics["duration_s"] == pytest.approx(180, abs=0.1)
    assert res.metrics["qc_window_short_s"] == pytest.approx(720, abs=0.1)
    assert any("video ends at 4:00" in w and "out of 180.0 s" in w for w in res.warnings)
