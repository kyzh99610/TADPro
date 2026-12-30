"""Guards against false detections: objects / reflections outside the dish, lines drawn
across the dish to a look-alike, and a tadpole resting unseen next to the dark border."""

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior.arena import auto_zones, detect_arena
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.events import runs
from tadpole_behavior.io import PoseData
from tadpole_behavior.metrics import bridge_stayed_put
from tadpole_behavior.pipeline import analyze_pose
from tadpole_behavior.preprocess import interpolate_gaps, outside_dish
from tadpole_behavior.synthetic import roi_mask, simulate


def test_gaps_not_filled_across_impossible_jumps():
    x = np.column_stack([np.arange(20.0), np.zeros(20)])
    x[8:11] = np.nan  # 3-frame gap, ends 4 px apart: fillable
    f, m = interpolate_gaps(x, 5, max_step=2.0, min_dist=1.0)
    assert m[8:11].all()
    y = x.copy()
    y[11:] += [500, 0]  # the track jumps 500 px across the gap: a look-alike, not swimming
    f, m = interpolate_gaps(y, 5, max_step=2.0, min_dist=1.0)
    assert not m.any() and np.isnan(f[8:11]).all()
    f, m = interpolate_gaps(y, 5)  # without a limit the old behaviour is kept
    assert m[8:11].all()


@pytest.fixture(scope="module")
def lvd():
    t = simulate(duration_s=120, seed=5, roi="quadrant", assay="light_dark", p_pref=0.3)
    layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    return t, layout


def _hidden_params():
    p = AnalysisParams()
    p.zones.hidden_zone = "dark"
    return p


def _pose(t, pts, sc):
    return PoseData(pts, sc, t.pose.node_names, t.pose.fps, None, t.pose.frame_shape)


def test_outside_dish_flags_only_far_detections(lvd):
    t, layout = lvd
    a, bl = layout.arena, t.bl_px
    pts = t.pose.points.copy()
    p = AnalysisParams()
    base = outside_dish(t.pose, pts, p, a)
    assert not base.any()  # the real tadpole is always inside
    ang = np.radians(225)
    u = np.array([np.cos(ang), np.sin(ang)])
    for k, out_bl in ((10, 0.5), (11, 3.0), (12, 14.0)):
        shift = (a.r + out_bl * bl) * u + [a.cx, a.cy] - pts[k, 2]  # move the gut to out_bl outside the edge
        pts[k] = pts[k] + shift
    flags = outside_dish(t.pose, pts, p, a)
    assert not flags[10] and flags[11] and flags[12]
    p.cleaning.max_outside_dish_bl = 0
    assert not outside_dish(t.pose, pts, p, a).any()


def test_lvd_all_dark_with_object_beside_dish(lvd):
    """The tadpole stayed in the dark all trial; the model found an object 14 BL
    outside the dish, then one frame just outside the light quadrant. Gap filling drew a line
    across the light ROI between them and ROI time came out 1.00 instead of 0."""
    t, layout = lvd
    a, bl = layout.arena, t.bl_px
    n = t.pose.n_frames
    pts = np.full_like(t.pose.points, np.nan)
    sc = np.full_like(t.pose.scores, np.nan)
    shape = t.pose.points[0] - t.pose.points[0, 2]  # a tadpole-shaped detection around its gut
    far = np.array([a.cx - a.r - 14 * bl, a.cy])
    pts[:300] = far + shape
    sc[:300] = 0.7
    edge = np.array([a.cx, a.cy]) + (a.r + 1.1 * bl) * np.array([np.cos(np.radians(-45)), np.sin(np.radians(-45))])
    pts[306] = edge + shape
    sc[306] = 0.65
    res = analyze_pose(_pose(t, pts, sc), layout, _hidden_params(), "all_dark", None)
    m = res.metrics
    assert m["roi_frac_time"] == pytest.approx(0.0, abs=1e-6)
    assert m["qc_frac_detections_outside_dish"] > 0.99
    assert m["frac_time_dark"] == pytest.approx(1.0, abs=1e-6)
    assert any("outside the dish" in w for w in res.warnings)
    assert n == len(res.frames)


def _resting_in_light(t, layout, turn_deg: float):
    """Tadpole visible in the light quadrant, lost for 40 s next to the dark border, then seen
    again at the same spot facing turn_deg further round."""
    fps = t.pose.fps
    pts = t.pose.points.copy()
    sc = t.pose.scores.copy()
    th = np.radians(t.true_heading)
    head = t.true_position + np.column_stack([np.cos(th), -np.sin(th)]) * 0.15 * t.bl_px
    light = roi_mask(head[:, 0], head[:, 1], t.arena, "quadrant")
    pts[~light] = np.nan
    sc[~light] = np.nan
    s, e = max(runs(light), key=lambda r: r[1] - r[0])
    k = s + (e - s) // 2
    g0, g1 = k, k + int(40 * fps)
    pts[g0:g1] = np.nan
    sc[g0:g1] = np.nan
    # after the gap: same spot, posture rotated by turn_deg around the gut, still for 2 s
    c = pts[g0 - 1, 2].copy()
    r = np.radians(turn_deg)
    rot = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    still = (pts[g0 - 1] - c) @ rot.T + c
    pts[g1:g1 + int(2 * fps)] = still
    sc[g1:g1 + int(2 * fps)] = 0.95
    pts[g0 - int(2 * fps):g0] = pts[g0 - 1]  # resting before the gap too
    sc[g0 - int(2 * fps):g0] = 0.95
    after = g1 + int(2 * fps)
    pts[after:after + int(1 * fps)] = np.nan  # then it goes off (e.g. into the dark)
    sc[after:after + int(1 * fps)] = np.nan
    return _pose(t, pts, sc), (g0, g1)


def test_resting_unseen_counts_in_place(lvd):
    t, layout = lvd
    pose, (g0, g1) = _resting_in_light(t, layout, turn_deg=10)
    res = analyze_pose(pose, layout, _hidden_params(), "rest", None)
    f = res.frames
    assert (f["zone"].iloc[g0:g1] == "light").all()
    assert f["zone_stayed"].iloc[g0:g1].all()
    assert res.metrics["qc_resting_unseen_s"] == pytest.approx(40, abs=0.5)
    assert (res.checks["kind"] == "stayed").sum() == 1
    p = _hidden_params()
    p.zones.stay_put_bl = 0
    off = analyze_pose(pose, layout, p, "rest_off", None)
    assert off.metrics["roi_frac_time"] < res.metrics["roi_frac_time"]


def test_resting_right_at_the_border_is_left_alone(lvd):
    """Eyes within stay_put_min_border_bl of the ROI border: the head may have gone over without
    turning around, so the gap is not counted as resting."""
    t, layout = lvd
    pose, (g0, g1) = _resting_in_light(t, layout, turn_deg=10)
    p = _hidden_params()
    p.zones.stay_put_min_border_bl = 1e6  # every spot counts as "at the border"
    res = analyze_pose(pose, layout, p, "border", None)
    assert not res.frames["zone_stayed"].iloc[g0:g1].any()


def test_turned_round_is_not_resting(lvd):
    t, layout = lvd
    pose, (g0, g1) = _resting_in_light(t, layout, turn_deg=170)  # came back facing the other way
    res = analyze_pose(pose, layout, _hidden_params(), "turned", None)
    assert not res.frames["zone_stayed"].iloc[g0:g1].any()


def test_bridge_stayed_put_needs_both_ends():
    df = pd.DataFrame({"zone": ["light"] * 5 + [""] * 10 + ["light"] * 5,
                       "zone_pt_x_px": [10.0] * 5 + [np.nan] * 10 + [10.5] * 5,
                       "zone_pt_y_px": [10.0] * 20, "heading_deg": [30.0] * 5 + [np.nan] * 10 + [35.0] * 5})
    df.attrs.update(fps=10.0, body_length_px=20.0)
    out, info = bridge_stayed_put(df.copy(), AnalysisParams())
    assert info["stayed_gaps"] == 1 and (out["zone"] == "light").all()
    far = df.copy()
    far.loc[15:, "zone_pt_x_px"] = 40.0  # 1.5 BL away: it moved
    out, info = bridge_stayed_put(far, AnalysisParams())
    assert info["stayed_gaps"] == 0 and (out["zone"].iloc[5:15] == "").all()
    # a look-alike flickering at one spot cannot anchor it
    weak = df.copy()
    weak["mean_score"] = [0.35] * 5 + [np.nan] * 10 + [0.33] * 5
    out, info = bridge_stayed_put(weak, AnalysisParams())
    assert info["stayed_gaps"] == 0
    weak["mean_score"] = [0.8] * 5 + [np.nan] * 10 + [0.7] * 5
    out, info = bridge_stayed_put(weak, AnalysisParams())
    assert info["stayed_gaps"] == 1


def test_flicker_satellites_drop_short_runs_at_the_spot_only():
    """The look-alike detected with a shifted pose (or with only its head left) beside a flicker
    spot is dropped; a tadpole swimming in from elsewhere, or resting there for > 0.5 s, is kept."""
    from tadpole_behavior.preprocess import flicker_satellites

    n, bl, fps = 400, 80.0, 60.0
    head = np.full((n, 2), np.nan)
    body = np.full((n, 2), np.nan)
    spot = {"x": 500.0, "y": 500.0}
    head[10:12] = [540, 500]  # 2 frames, head 0.5 BL off the spot, no body point
    body[50:53] = [560, 520]  # 3 frames, body 0.8 BL off
    head[50:53] = [530, 505]
    for k in range(100, 160):  # swims in from 5 BL away and stops at the spot: kept
        x = 900 - (k - 100) * 7 if k < 157 else 510
        head[k] = body[k] = [max(x, 510), 500]
    head[200:300] = body[200:300] = [505, 505]  # rests at the spot for 1.7 s: kept
    head[350:352] = body[350:352] = [900, 900]  # short run far away: not this rule's business
    out = flicker_satellites(head, body, spot, bl, fps, np.zeros(n, bool))
    assert out[10:12].all() and out[50:53].all()
    assert not out[100:160].any() and not out[200:300].any() and not out[350:352].any()
