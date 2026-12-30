"""Light/dark trials where the tadpole is invisible over the dark area; GoPro chapters; slates."""

from pathlib import Path

import numpy as np
import pytest

from tadpole_behavior.arena import auto_zones, detect_arena
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.events import runs
from tadpole_behavior.io import PoseData, concat_pose
from tadpole_behavior.pipeline import analyze_pose, group_trials
from tadpole_behavior.synthetic import roi_mask, simulate


def test_group_trials_gopro_chapters():
    files = [Path(p) for p in ("GH022105.predictions.slp", "GH012105.predictions.slp", "GH012106.predictions.slp",
                               "LABAivf_476_11-2-24.predictions.slp")]
    g = dict(group_trials(files))
    assert [p.name for p in g["GH2105"]] == ["GH012105.predictions.slp", "GH022105.predictions.slp"]
    assert [p.name for p in g["GH2106"]] == ["GH012106.predictions.slp"]
    assert "LABAivf_476_11-2-24" in g


def test_concat_pose():
    a = PoseData(np.zeros((10, 2, 2)), np.ones((10, 2)), ["a", "b"], 60.0)
    b = PoseData(np.ones((5, 2, 2)), np.ones((5, 2)), ["a", "b"], 60.0)
    c = concat_pose([a, b])
    assert c.n_frames == 15 and c.points[12, 0, 0] == 1


@pytest.fixture(scope="module")
def lvd():
    """Quadrant light-ROI trial where every frame with the head over the dark area is lost,
    exactly like the real light/dark videos."""
    t = simulate(duration_s=300, seed=21, roi="quadrant", assay="light_dark", p_pref=0.3)
    th = np.radians(t.true_heading)
    head = t.true_position + np.column_stack([np.cos(th), -np.sin(th)]) * 0.15 * t.bl_px
    in_light = roi_mask(head[:, 0], head[:, 1], t.arena, "quadrant")
    pts = t.pose.points.copy()
    sc = t.pose.scores.copy()
    pts[~in_light] = np.nan
    sc[~in_light] = np.nan
    # a 120-frame (4 s at 30 fps) tracking failure deep inside the light quadrant (not a dark visit)
    deep = np.flatnonzero(in_light & (np.abs(head[:, 0] - t.arena.cx) > 120) & (np.abs(head[:, 1] - t.arena.cy) > 120))
    runs_deep = [r for r in runs(np.isin(np.arange(len(head)), deep)) if r[1] - r[0] > 150]
    s0 = runs_deep[0][0] + 20 if runs_deep else None
    if s0 is not None:
        pts[s0:s0 + 120] = np.nan
        sc[s0:s0 + 120] = np.nan
    pose = PoseData(pts, sc, t.pose.node_names, t.pose.fps, None, t.pose.frame_shape)
    layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    return t, pose, layout, in_light, s0


def test_hidden_zone_recovers_roi_time(lvd):
    t, pose, layout, in_light, s0 = lvd
    assert set(layout.zone_names) == {"light", "dark"} and layout.roi_zone() == "light"
    p = AnalysisParams()
    p.zones.hidden_zone = "dark"
    res = analyze_pose(pose, layout, p, "lvd", None)
    m = res.metrics
    truth = in_light.mean()
    assert m["roi_frac_time"] == pytest.approx(truth, abs=0.03)
    assert m["frac_time_light"] == pytest.approx(truth, abs=0.03)
    # visits match the true number of light visits (debounced like the analysis)
    true_visits = len([r for r in runs(in_light) if r[1] - r[0] >= 12])
    assert m["roi_n_visits"] == pytest.approx(true_visits, abs=max(2, 0.15 * true_visits))
    # the deep-inside gap is a tracking failure, not dark time
    if s0 is not None:
        assert m["qc_tracking_failure_s"] == pytest.approx(120 / t.pose.fps, abs=0.4)
    # no movement data in the dark: all positions in 'dark' frames are blanked
    f = res.frames
    assert f.loc[f["zone"] == "dark", "x_px"].isna().all()
    assert "analysis_scope" in m
    # from-outside border behaviour is unobservable -> not reported
    assert "roi_border_rejection_frac" not in m and "roi_border_return_frac" in m
    assert len(res.frames) > 0 and any("cannot be seen" in w for w in res.warnings)


def test_light_dark_leaves_out_what_cannot_be_measured(lvd, tmp_path):
    """Light/dark with the dark unseen: no circling or exploration of the whole dish and no movement
    inside the dark (they used to come out as 0 = 'did not move'); the report says why (assays.py)."""
    t, pose, layout, in_light, _ = lvd
    p = AnalysisParams()
    p.zones.hidden_zone = "dark"
    m = analyze_pose(pose, layout, p, "lvd", tmp_path).metrics
    assert m["detected_test"] == "LvD"
    for k in ("wall_laps", "circling_index", "arena_coverage", "spatial_evenness", "distance_bl_dark",
              "mean_speed_bl_s_dark", "swim_starts_per_min_dark", "frac_time_edge_dark", "frac_time_stalled_dark"):
        assert k not in m, k
    assert "distance_bl_light" in m and "frac_time_dark" in m  # movement in the light and the dark's time stay
    assert "qc_hidden_zone_seen" in m  # light/dark keeps its hidden-zone checks
    page = (tmp_path / "lvd.report.html").read_text(encoding="utf-8")
    assert "Light/dark test (LvD)" in page and "cannot be seen over the dark" in page
    assert "Circling &amp; exploration" not in page and "Circling & exploration" not in page


def test_without_hidden_mode_dark_is_just_missing(lvd):
    t, pose, layout, in_light, _ = lvd
    p = AnalysisParams()
    p.zones.hidden_zone = "none"  # explicitly no hidden zone (unset would default to dark on this dish)
    m = analyze_pose(pose, layout, p, "plain", None).metrics
    assert m["roi_frac_time"] > 0.9  # only visible frames count -> meaningless; hence hidden mode


def test_scene_start_detection(tmp_path):
    import cv2

    from tadpole_behavior.arena import compute_background, detect_scene_start

    t = simulate(duration_s=5, seed=2, size=320, bl_px=20, roi="quadrant")
    v = tmp_path / "slate.mp4"
    vw = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 320))
    slate = np.full((320, 320, 3), 240, np.uint8)
    cv2.putText(slate, "7 Tad", (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (120, 120, 0), 4)
    for i in range(400):  # 40 s at 10 fps: 12 s slate, then the dish
        vw.write(slate if i < 120 else t.background)
    vw.release()
    bg = compute_background(v)
    start, corrs = detect_scene_start(v, bg, step_s=1.0)
    assert start == pytest.approx(12, abs=1.01)
