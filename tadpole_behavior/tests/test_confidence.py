"""Low-confidence look-alikes (a mark on the dish rim) and the ROI-time uncertainty range.

A model can detect a scratch on the dish rim inside the light quadrant on and off at low confidence while the
tadpole is in the dark the whole trial.
"""

import numpy as np
import pytest

from tadpole_behavior.arena import auto_zones, detect_arena
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.io import PoseData, concat_pose
from tadpole_behavior.pipeline import analyze_pose
from tadpole_behavior.preprocess import low_confidence_runs
from tadpole_behavior.synthetic import roi_mask, simulate


def test_low_confidence_runs():
    s = np.full(100, np.nan)
    s[0:30] = 0.95
    s[35] = 0.2  # one bad frame inside a good run is kept
    s[31:40] = 0.95
    s[60:90:2] = 0.35  # flickering look-alike (gaps of 1 frame are bridged)
    s[70] = 0.9  # its occasional high-confidence frame goes with it
    drop = low_confidence_runs(s, max_gap=3, min_median=0.6)
    assert not drop[:40].any()
    assert drop[60:90:2].all() and drop[70]
    assert drop.sum() == np.isfinite(s[60:90]).sum()
    # the rescue changes none of this: the look-alike's high frame is a single frame, not a stretch
    assert (low_confidence_runs(s, 3, 0.6, keep_min_len=30, keep_score=0.85) == drop).all()


def test_tadpole_visit_inside_a_lookalike_run_is_kept():
    """A mark at the dish edge flickers at 0.2-0.4 every few frames for minutes and
    chains one long low-median run; the tadpole's own visits (0.98, continuous) sit inside it."""
    s = np.full(1000, np.nan)
    s[0:1000:3] = 0.3  # look-alike every 3rd frame (gap 2: one run)
    s[400:460] = 0.98  # a 1-s visit of the real tadpole
    s[400] = 0.7  # entering at the edge: lower score, still part of the visit
    s[398] = 0.3  # a look-alike frame right before it
    s[700:705] = 0.95  # too short to be trusted (5 frames)
    old = low_confidence_runs(s, max_gap=21, min_median=0.6)
    assert old[400:460].all()  # the old rule dropped the visit with the look-alike
    new = low_confidence_runs(s, max_gap=21, min_median=0.6, keep_min_len=30, keep_score=0.85)
    assert not new[400:460].any()  # the visit is kept, entry frame included
    assert new[398] and new[700:705].all()  # the look-alike frame next to it and the short burst are not
    assert new[0:390:3].all() and new[471::3].all()  # the look-alike's own frames (every 3rd) still go


def test_short_excursions():
    from tadpole_behavior.preprocess import short_excursions

    n = 200
    xy = np.column_stack([np.linspace(100, 160, n), np.full(n, 300.0)])  # slow swim
    xy[50:54] = [700, 900]  # look-alike wins for 4 frames, track comes back
    xy[120] = [np.nan, np.nan]
    xy[150:] += [400, 0]  # a real relocation after... (no return) must stay
    bad = short_excursions(xy, max_jump=60, max_len=30, max_gap=20)
    assert bad[50:54].all() and bad.sum() == 4


def test_flickering_lookalike_does_not_take_the_tadpole_with_it():
    """A look-alike wins single frames again and again while the tadpole rests. Only
    the look-alike's frames go; the tadpole's short stretches between two flips stay."""
    from tadpole_behavior.preprocess import short_excursions

    n = 600
    xy = np.tile([[1328.0, 1200.0]], (n, 1)) + np.random.default_rng(1).normal(0, 0.5, (n, 2))  # resting
    flips = [30, 52, 64, 70, 72, 74, 90, 140, 141, 300, 318, 320, 322, 330, 450]  # stretches of 1-150 frames between
    xy[flips] = [1649.0, 1346.0]
    bad = short_excursions(xy, max_jump=60, max_len=30, max_gap=20)
    assert bad[flips].all()
    assert bad.sum() == len(flips)  # every tadpole frame is kept, also the 1-frame stretches between flips


def test_one_tadpole_frame_between_two_lookalike_stretches_protects_neither():
    """At 60 fps: tadpole 97 frames, wall spot 13, tadpole 1, wall spot 3, tadpole
    36. Both wall-spot stretches go and the single tadpole frame stays (a rule choosing the shorter
    stretch kept both look-alike stretches here)."""
    from tadpole_behavior.preprocess import short_excursions

    tad, spot = [1105.0, 800.0], [1639.0, 1344.0]
    runs = [(tad, 97), (spot, 13), (tad, 1), (spot, 3), (tad, 36)]
    xy = np.concatenate([np.tile([pos], (k, 1)) for pos, k in runs]) + np.random.default_rng(2).normal(0, 1, (150, 2))
    bad = short_excursions(xy, max_jump=114, max_len=30, max_gap=21)
    assert bad[97:110].all() and bad[111:114].all()
    assert bad.sum() == 16 and not bad[110]


def test_nothing_is_given_back_when_the_two_sides_disagree():
    """Tadpole at A, then a look-alike at B that stays longer than an excursion (a trusted stretch on
    the far side). The short stretches in between cannot be told apart: both stay dropped, as with
    the plain jump-and-return rule."""
    from tadpole_behavior.preprocess import short_excursions

    a, b = [500.0, 500.0], [900.0, 900.0]
    runs = [(a, 50), (b, 2), (a, 2), (b, 40)]
    xy = np.concatenate([np.tile([pos], (k, 1)) for pos, k in runs])
    bad = short_excursions(xy, max_jump=60, max_len=30, max_gap=20)
    assert bad[50:54].all() and bad.sum() == 4


def test_instance_scores_follow_slicing_and_chapters():
    a = PoseData(np.zeros((10, 2, 2)), np.ones((10, 2)), ["a", "b"], 60.0, instance_scores=np.full(10, 0.9))
    b = PoseData(np.ones((5, 2, 2)), np.ones((5, 2)), ["a", "b"], 60.0)  # e.g. an .h5 export: no scores
    c = concat_pose([a, b])
    assert c.instance_scores.shape == (15,) and np.isnan(c.instance_scores[12])
    assert c.sliced(8, 12).instance_scores.tolist()[:2] == [0.9, 0.9]


@pytest.fixture(scope="module")
def dark_stayer():
    """Light/dark trial: tadpole never enters the light; a static look-alike on the rim inside
    the light quadrant is detected on and off at low confidence."""
    t = simulate(duration_s=120, seed=5, roi="quadrant", assay="light_dark", p_pref=0.3)
    layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    n = t.pose.n_frames
    pts = np.full_like(t.pose.points, np.nan)
    sc = np.full_like(t.pose.scores, np.nan)
    inst = np.full(n, np.nan)
    # a spot inside the light quadrant near the wall
    ang = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    r = 0.9 * t.arena.r
    cand = np.column_stack([t.arena.cx + r * np.cos(ang), t.arena.cy + r * np.sin(ang)])
    spot = cand[np.flatnonzero(roi_mask(cand[:, 0], cand[:, 1], t.arena, "quadrant"))[len(cand) // 8]]
    shape = t.pose.points[0] - np.nanmean(t.pose.points[0], axis=0)  # a tadpole-shaped point set
    rng = np.random.default_rng(0)
    on = rng.random(n) < 0.5  # flickers
    pts[on] = spot + shape
    sc[on] = 0.8
    inst[on] = np.clip(rng.normal(0.45, 0.12, on.sum()), 0.1, 0.95)
    pose = PoseData(pts, sc, t.pose.node_names, t.pose.fps, None, t.pose.frame_shape, instance_scores=inst)
    return pose, layout


def test_look_alike_is_dropped_and_roi_time_is_zero(dark_stayer):
    pose, layout = dark_stayer
    p = AnalysisParams()
    p.zones.hidden_zone = "dark"
    res = analyze_pose(pose, layout, p, "dark_stayer", None)
    m = res.metrics
    assert m["qc_frac_detections_dropped_low_confidence"] > 0.95
    assert m["roi_frac_time"] == pytest.approx(0.0, abs=0.01)
    assert any("No confident detection" in w for w in res.warnings)
    # without the run filter the look-alike makes the tadpole "prefer" the light
    p.cleaning.min_run_score = 0
    assert analyze_pose(pose, layout, p, "off", None).metrics["roi_frac_time"] > 0.9


def test_nothing_visible_with_skeleton_v2(dark_stayer):
    """Skeleton v2 (no melanocyte to fall back on): a trial where every detection is dropped
    must still be analysed (ROI time 0), not fail as if the skeleton were wrong."""
    pose, layout = dark_stayer
    names = pose.node_names
    take = [names.index(n) for n in ("left eye", "right eye", "gut")]
    end = names.index("tail end")
    pts = np.concatenate([pose.points[:, take], (pose.points[:, [names.index("gut")]] + pose.points[:, [end]]) / 2,
                          pose.points[:, [end]]], axis=1)
    sc = np.concatenate([pose.scores[:, take], pose.scores[:, [end]], pose.scores[:, [end]]], axis=1)
    v2 = PoseData(pts, sc, ["left eye", "right eye", "gut", "tail mid", "tail end"], pose.fps, None,
                  pose.frame_shape, instance_scores=pose.instance_scores)
    p = AnalysisParams()
    p.zones.hidden_zone = "dark"
    res = analyze_pose(v2, layout, p, "dark_stayer_v2", None)
    assert res.metrics["roi_frac_time"] == pytest.approx(0.0, abs=0.01)
    # no detection at all in the window (a better model no longer sees the look-alike): body
    # length from the dish scale, still analysed
    empty = PoseData(np.full_like(pts, np.nan), np.full_like(sc, np.nan), v2.node_names, pose.fps, None,
                     pose.frame_shape, instance_scores=np.full(len(pts), np.nan))
    res = analyze_pose(empty, layout, p, "never_seen_v2", None)
    assert res.metrics["roi_frac_time"] == pytest.approx(0.0, abs=0.01)
    assert "nominal" in res.metrics.get("qc_body_length_note", "")


def test_roi_time_range_flags_lost_tracking():
    """Tracking lost for long stretches INSIDE the light quadrant: roi_frac_time leaves those
    frames out, the min/max range shows how much it could be off, and a warning is raised."""
    from tadpole_behavior.arena import border_signed_distance

    t = simulate(duration_s=300, seed=21, roi="quadrant", assay="light_dark", p_pref=0.0)
    th = np.radians(t.true_heading)
    head = t.true_position + np.column_stack([np.cos(th), -np.sin(th)]) * 0.15 * t.bl_px
    in_light = roi_mask(head[:, 0], head[:, 1], t.arena, "quadrant")
    layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    pts, sc = t.pose.points.copy(), t.pose.scores.copy()
    pts[~in_light] = np.nan
    sc[~in_light] = np.nan
    # lose the tadpole whenever it is deep inside the light (> 2.5 BL from the light/dark
    # border): those gaps start and end far from the border, so they cannot be dark visits
    roi = next(z for z in layout.zones if z.name == "light")
    deep = in_light & (np.abs(border_signed_distance(head, roi, layout.arena)) > 2.5 * t.bl_px)
    assert deep.mean() > 0.04  # enough to matter
    pts[deep] = np.nan
    sc[deep] = np.nan
    pose = PoseData(pts, sc, t.pose.node_names, t.pose.fps, None, t.pose.frame_shape)
    p = AnalysisParams()
    p.zones.hidden_zone = "dark"
    p.zones.max_unassigned_frac = 0.03
    p.zones.bridge_gap_s = 0  # this test is about the unassigned frames themselves
    p.zones.bridge_roi_gap_s = 0  # (the old value: gaps between two ROI sightings would get the ROI)
    res = analyze_pose(pose, layout, p, "lossy", None)
    m = res.metrics
    truth = in_light.mean()
    assert m["roi_frac_time"] < truth - 0.03  # biased: the lost light time is left out
    assert m["roi_frac_time_min"] <= truth + 0.01 and m["roi_frac_time_max"] >= truth - 0.01
    assert m["qc_frac_time_unassigned"] > 0.03
    assert any("UNCERTAIN" in w for w in res.warnings)


def test_short_dropouts_do_not_split_visits():
    """Green/light trial (tadpole visible everywhere) with brief tracking dropouts: each ROI
    visit must still count once, as when scoring by hand."""
    t = simulate(duration_s=600, seed=8, roi="quadrant", assay="green_light", p_pref=0.0)
    layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    p = AnalysisParams()
    res = analyze_pose(t.pose, layout, p, "clean", None)
    clean = res.metrics
    roi = layout.roi_zone()
    in_roi = (res.frames["zone"] == roi).to_numpy()
    pts, sc = t.pose.points.copy(), t.pose.scores.copy()
    rng = np.random.default_rng(3)
    fps = t.pose.fps
    w = int(1.5 * fps)
    inside = np.flatnonzero([in_roi[i:i + w + 2].all() for i in range(len(in_roi) - w - 2)])
    assert len(inside) > 100
    last, n_drop = -10**9, 0
    for s in np.sort(rng.choice(inside, 200, replace=False)):  # separate dropouts of 0.4-1.5 s inside visits
        if s - last < 4 * fps:
            continue
        e = s + 1 + int(rng.uniform(0.4, 1.5) * fps)
        pts[s + 1:e] = np.nan
        sc[s + 1:e] = np.nan
        last, n_drop = s, n_drop + 1
    assert n_drop >= 12
    pose = PoseData(pts, sc, t.pose.node_names, fps, None, t.pose.frame_shape)
    gappy = analyze_pose(pose, layout, p, "gappy", None).metrics
    assert gappy["roi_n_visits"] == pytest.approx(clean["roi_n_visits"], abs=max(2, 0.15 * clean["roi_n_visits"]))
    assert gappy["roi_frac_time"] == pytest.approx(clean["roi_frac_time"], abs=0.03)
    assert gappy["qc_zone_gaps_bridged_s"] > 10
    p.zones.bridge_gap_s = 0  # without bridging the dropouts split visits
    p.zones.bridge_roi_gap_s = 0  # (the old value; else the ROI-to-ROI rule bridges them)
    split = analyze_pose(pose, layout, p, "split", None).metrics
    assert split["roi_n_visits"] >= gappy["roi_n_visits"] + 10
