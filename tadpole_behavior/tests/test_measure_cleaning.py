"""Measurement fixes of 2024-11-19 in the pose cleaning (preprocess.py, io.py, pipeline._crop).

Each fix sits behind a cleaning setting; its old value (config.OLD_CLEANING) gives exactly the
results made before. The old code is kept at the bottom of this file (a frozen copy of the
functions as they were at commit 388e303) and compared with the new code on synthetic trials.
"""

from __future__ import annotations

import numpy as np
import pytest

from tadpole_behavior.config import OLD_CLEANING, AnalysisParams, CleaningParams
from tadpole_behavior.io import PoseData, load_predictions
from tadpole_behavior.pipeline import _crop
from tadpole_behavior.preprocess import (FLICKER_SHORT_RUN_S, KEEP_DENSE_GAP_S, CleanPose, _cross,  # noqa: F401
                                         _mean_nodes, _path_length, _position, _quiet, clean_pose,
                                         flicker_satellites, frames_for, interpolate_gaps, low_confidence_runs,
                                         outside_dish, remove_jumps, short_excursions, smooth)
from tadpole_behavior.synthetic import simulate

NODES = ["left eye", "right eye", "gut", "tail end", "melanocyte"]


def _old(**cleaning) -> AnalysisParams:
    p = AnalysisParams.from_dict({"cleaning": dict(OLD_CLEANING)})
    for k, v in cleaning.items():
        setattr(p.cleaning, k, v)
    return p


def _new(**cleaning) -> AnalysisParams:
    p = AnalysisParams()
    for k, v in cleaning.items():
        setattr(p.cleaning, k, v)
    return p


def _tadpole(mid, fps: float, inst=None, seed: int = 0) -> PoseData:
    """A tadpole facing +x with its head-gut midpoint at mid (n, 2): eyes 9 px ahead of it (8 px
    apart), gut point 9 px behind, tail end 50 px behind (body length ~59 px)."""
    mid = np.asarray(mid, float)
    off = np.array([[9, -4], [9, 4], [-9, 0], [-50, 0], [6, 0]], float)
    pts = mid[:, None, :] + off[None] + np.random.default_rng(seed).normal(0, 0.3, (len(mid), 5, 2))
    sc = np.where(np.isfinite(pts).all(axis=-1), 0.95, np.nan)
    return PoseData(pts, sc, list(NODES), fps=fps, frame_shape=(1000, 1000), instance_scores=inst)


def _blank(pose: PoseData, frames, nodes=slice(None)) -> None:
    f = np.asarray(frames)
    if isinstance(nodes, slice):
        pose.points[f] = np.nan
        pose.scores[f] = np.nan
    else:
        pose.points[np.ix_(f, nodes)] = np.nan
        pose.scores[np.ix_(f, nodes)] = np.nan


# ------------------------------------------------------------------ the switch itself
def test_old_values_switch_every_fix_back():
    defaults = CleaningParams()
    for k, v in OLD_CLEANING.items():
        assert hasattr(defaults, k) and getattr(defaults, k) != v, k
    p = AnalysisParams.from_dict({"cleaning": OLD_CLEANING})
    assert all(getattr(p.cleaning, k) == v for k, v in OLD_CLEANING.items())
    from importlib import resources

    text = resources.files("tadpole_behavior").joinpath("default_config.yaml").read_text(encoding="utf-8")
    for k in OLD_CLEANING:  # each one documented in the settings template
        line = next(ln for ln in text.splitlines() if ln.strip().startswith(f"{k}:"))
        assert "#" in line and "old" in line.split("#", 1)[1]


def test_unknown_values_are_refused():
    pose = _tadpole(np.tile([300.0, 500.0], (50, 1)), 30.0)
    with pytest.raises(ValueError):
        clean_pose(pose, _new(excursion_points="gut"))
    with pytest.raises(ValueError):
        clean_pose(pose, _new(position_fallback="nearest"))


# ------------------------------------------------------------------ 1. excursion check on every detection
def test_excursion_check_sees_lookalike_without_gut_point():
    """A look-alike that keeps the eyes but loses the gut point wins 5 frames: the gut-only check
    never saw it and its eyes decided where the head was."""
    n = 300
    pose = _tadpole(np.tile([300.0, 500.0], (n, 1)), 30.0)
    f = np.arange(150, 155)
    _blank(pose, f)
    pose.points[f, 0], pose.points[f, 1] = [705.0, 496.0], [705.0, 504.0]
    pose.scores[f, :2] = 0.95
    old = clean_pose(pose, _old())
    new = clean_pose(pose, _new())
    assert old.qc["frac_frames_excursions_removed"] == 0
    assert old.head[152, 0] > 500  # the look-alike's eyes
    assert new.qc["frac_frames_excursions_removed"] == pytest.approx(5 / n)
    assert abs(new.head[152, 0] - 309) < 3  # filled from the tadpole either side
    assert clean_pose(pose, _old(excursion_points="visible")).qc["frac_frames_excursions_removed"] > 0


# ------------------------------------------------------------------ 2. frame rules in seconds
def test_frame_rules_keep_their_time_at_any_frame_rate():
    for fps in (59.94, 59.88):  # the frame rates they were set at: unchanged
        assert frames_for(KEEP_DENSE_GAP_S, fps) == 2 and frames_for(FLICKER_SHORT_RUN_S, fps) == 3
    assert frames_for(KEEP_DENSE_GAP_S, 120.0) == 4 and frames_for(FLICKER_SHORT_RUN_S, 120.0) == 6
    assert frames_for(KEEP_DENSE_GAP_S, 23.98) == 1 and frames_for(FLICKER_SHORT_RUN_S, 23.98) == 1


def _chained_lookalike(n: int = 1200):
    s = np.full(n, np.nan)
    s[::3] = 0.3  # a look-alike flickering on and off chains one long low-confidence run
    conf = np.arange(300, 420, 4)  # the tadpole every 4th frame (3 missing between), 1 s at 120 fps
    s[conf] = 0.95
    return s, conf


def test_kept_confident_stretch_gap_in_seconds():
    s, conf = _chained_lookalike()
    old = low_confidence_runs(s, 42, 0.6, 60, 0.85)  # default: gaps of up to 2 frames
    new = low_confidence_runs(s, 42, 0.6, 60, 0.85, frames_for(KEEP_DENSE_GAP_S, 120.0))
    assert old[conf].all()  # 0.025 s gaps broke the stretch into single frames: dropped
    assert not new[conf].any()  # 0.025 s is shorter than the 0.033 s allowed at 59.94 fps: kept
    # through clean_pose at 120 fps
    mid = np.where(np.isfinite(s)[:, None], [700.0, 500.0], np.nan)
    mid[conf] = [300.0, 500.0]
    pose = _tadpole(mid, 120.0, inst=s)
    q_old = clean_pose(pose, _old()).qc["frac_detections_dropped_low_confidence"]
    q_new = clean_pose(pose, _new()).qc["frac_detections_dropped_low_confidence"]
    assert q_old == 1.0 and q_new < q_old


def test_flicker_run_length_in_seconds():
    """At 120 fps a mark winning 5 frames (0.04 s) at a time flickers as fast as one winning 2-3
    frames at 59.94 fps."""
    n, fps = 12000, 120.0
    t = np.arange(n)
    mid = np.column_stack([500 + 250 * np.cos(2 * np.pi * t / 1200), 500 + 250 * np.sin(2 * np.pi * t / 1200)])
    inst = np.full(n, 0.95)
    blip = (t % 40) < 5
    mid[blip] = [150.0, 500.0]
    inst[blip] = 0.5
    pose = _tadpole(mid, fps, inst)
    assert clean_pose(pose, _old()).qc["flicker_spot_frac"] == 0  # runs of 5 frames > 3 frames
    assert clean_pose(pose, _new()).qc["flicker_spot_frac"] == pytest.approx(blip.mean(), abs=0.01)


# ------------------------------------------------------------------ 3. position when head or gut is lost
def test_position_fallback_rule():
    n = 12
    head = np.tile([10.0, 0.0], (n, 1))
    body = np.zeros((n, 2))
    head[3:6] = np.nan  # head lost
    body[8:10] = np.nan  # gut point lost
    pts = np.full((n, 5, 2), np.nan)
    assert np.allclose(_position(head, body, pts, "head_body_mid", "offset", 2), [5.0, 0.0])
    old = _position(head, body, pts, "head_body_mid", "jump")
    assert np.allclose(old[3:6], [0, 0]) and np.allclose(old[8:10], [10, 0])
    assert np.array_equal(old, _orig_position(head, body, pts, "head_body_mid"), equal_nan=True)
    # the nearest frame with both gives the pose (the earlier one on a tie)
    head = np.array([[10, 0]] * 3 + [[np.nan, np.nan]] * 3 + [[0, 10]] * 3, float)
    body = np.zeros((9, 2))
    pos = _position(head, body, np.full((9, 5, 2), np.nan), "head_body_mid", "offset", 2)
    assert np.allclose(pos[3], [5, 0]) and np.allclose(pos[4], [5, 0]) and np.allclose(pos[5], [0, 5])
    # only from the same run of sightings: a pose seen before a long gap is not borrowed
    head = np.full((30, 2), np.nan)
    body = np.full((30, 2), np.nan)
    head[:5], body[:5] = [10, 0], [0, 0]
    body[15:21] = [100, 0]
    pts = np.full((30, 5, 2), np.nan)
    assert np.allclose(_position(head, body, pts, "head_body_mid", "offset", 3)[15:21], [100, 0])
    assert np.allclose(_position(head, body, pts, "head_body_mid", "offset", 12)[15:21], [105, 0])


def test_position_does_not_jump_when_the_eyes_are_lost():
    """Eyes lost for 40 frames while the tadpole rests (e.g. head over the dark): the old position
    jumped to the gut point and back, half a body length each way (false swim starts)."""
    n = 300
    pose = _tadpole(np.tile([300.0, 500.0], (n, 1)), 30.0)
    _blank(pose, np.arange(100, 140), [0, 1, 4])
    old = clean_pose(pose, _old())
    new = clean_pose(pose, _new())
    assert abs(old.position[120, 0] - 291) < 1
    assert abs(new.position[120, 0] - 300) < 1
    assert np.nanmax(np.abs(np.diff(old.position[:, 0]))) > 1.5
    assert np.nanmax(np.abs(np.diff(new.position[:, 0]))) < 0.5


# ------------------------------------------------------------------ 4. isolated jumps only among close sightings
def test_isolated_sighting_between_long_gaps_is_kept():
    xy = np.full((2200, 2), np.nan)
    xy[:100] = xy[2100:] = [300.0, 500.0]
    xy[1100] = [600.0, 500.0]  # seen once, 33 s after and before the other sightings
    assert np.isnan(remove_jumps(xy, 88.0)[1100]).all()
    assert np.isfinite(remove_jumps(xy, 88.0, max_gap=10)[1100]).all()
    assert np.array_equal(remove_jumps(xy, 88.0), _orig_remove_jumps(xy, 88.0), equal_nan=True)
    glitch = np.tile([300.0, 500.0], (50, 1))
    glitch[25] = [600.0, 500.0]  # a one-frame glitch among close sightings still goes
    assert np.isnan(remove_jumps(glitch, 88.0, max_gap=10)[25]).all()
    glitch[26:30] = np.nan  # ...but not if one neighbour is far in time
    assert np.isfinite(remove_jumps(glitch, 88.0, max_gap=2)[25]).all()
    mid = np.where(np.isfinite(xy), xy, np.nan)
    pose = _tadpole(mid, 30.0)
    assert not clean_pose(pose, _old()).raw_valid[1100]
    assert clean_pose(pose, _new()).raw_valid[1100]


# ------------------------------------------------------------------ 5. the window from the video's timestamps
def _long_pose(n: int, fps: float, ft) -> PoseData:
    return PoseData(np.zeros((n, 1, 2)), np.ones((n, 1)), ["gut"], fps=fps, frame_times=ft)


def _window(pose, params, t0=0.0):
    w, s = _crop(pose, params, t0)
    return s, w.n_frames


def test_window_by_timestamps_with_dropped_frames():
    fps, n = 60.0, 60000
    k = np.arange(n, dtype=float)
    ft = np.where(k < 31860, k, k + 60) / fps  # ~1 s of frames missing at 8:51
    pose = _long_pose(n, fps, ft)
    p_new, p_old = _new(), _old()
    for p in (p_new, p_old):
        p.start_s, p.end_s = 60.0, 960.0
    w, s = _crop(pose, p_new)
    assert s == 3600 and w.frame_times[0] == pytest.approx(60.0)
    assert w.frame_times[-1] < 960.0 <= w.frame_times[-1] + 1.5 / fps  # ends at 16:00
    w_old, s_old = _crop(pose, p_old)
    assert s_old == 3600 and w_old.frame_times[-1] == pytest.approx(961.0 - 1 / fps)  # ran on to ~16:01
    assert _window(pose, p_old) == _window_orig(pose, p_old)


def test_window_length_by_timestamps_not_short_with_dropped_frames():
    from tadpole_behavior.pipeline import window_length_s

    fps, n = 60.0, 60000
    k = np.arange(n, dtype=float)
    ft = np.where(k < 31860, k, k + 60) / fps  # ~1 s of frames missing at 8:51
    pose = _long_pose(n, fps, ft)
    p_new, p_old = _new(), _old()
    for p in (p_new, p_old):
        p.start_s, p.end_s = 60.0, 960.0
    w, _ = _crop(pose, p_new)
    assert window_length_s(w, p_new, fps) == pytest.approx(900.0, abs=1.5 / fps)  # the full 15 min: no warning
    assert w.n_frames / fps < 899.5  # frame count alone would have said ~1 s short
    w_old, _ = _crop(pose, p_old)
    assert window_length_s(w_old, p_old, fps) == w_old.n_frames / fps  # old setting: frames / fps, as before


def _window_orig(pose, params, t0=0.0):
    w, s = _orig_crop(pose, params, t0)
    return s, w.n_frames


def test_window_by_timestamps_steady_rate_same_frames():
    fps, n = 60000 / 1001, 60000
    ft = np.arange(n) * 1001 / 60000
    for start, end, t0 in [(60.0, 960.0, 0.0), (0.0, 900.0, 0.0), (61.3, None, 0.0), (10.0, 1100.0, 0.0),
                           (60.0, 960.0, 7.42)]:
        p_new, p_old = _new(), _old()
        for p in (p_new, p_old):
            p.start_s, p.end_s = start, end
        assert _window(_long_pose(n, fps, ft), p_new, t0) == _window_orig(_long_pose(n, fps, ft), p_old, t0)
        # no timestamps, or not one per frame: frame = time x fps, as before
        assert _window(_long_pose(n, fps, None), p_new, t0) == _window_orig(_long_pose(n, fps, None), p_old, t0)
        assert _window(_long_pose(n, fps, ft[:-5]), p_new, t0) == _window_orig(_long_pose(n, fps, ft[:-5]), p_old, t0)


# ------------------------------------------------------------------ 6. give-back rule: dead branches removed
def test_excursion_give_back_unchanged():
    spots = np.array([[100.0, 100.0], [900.0, 200.0]])
    n_marked = 0
    for seed in range(80):
        rng = np.random.default_rng(seed)
        n = 400
        xy = np.cumsum(rng.normal(0, 3, (n, 2)), axis=0) + 500
        for s in rng.choice(n, 40, replace=False):  # look-alikes winning 1-5 frames, flipping back and forth
            xy[s:s + rng.integers(1, 6)] = spots[rng.integers(2)] + rng.normal(0, 2, 2)
        for s in rng.choice(n, 10, replace=False):
            xy[s:s + rng.integers(1, 30)] = np.nan
        new, old = short_excursions(xy, 60, 15, 10), _orig_short_excursions(xy, 60, 15, 10)
        assert np.array_equal(new, old), seed
        n_marked += int(old.sum())
    assert n_marked > 0


# ------------------------------------------------------------------ 7. instance scores from the loaders
def test_h5_reads_the_chosen_instances_score(tmp_path):
    h5py = pytest.importorskip("h5py")
    n_nodes, n_frames = 4, 3
    tracks = np.full((2, 2, n_nodes, n_frames), np.nan)  # (n_tracks, xy, n_nodes, n_frames)
    tracks[0, :, :3, 0] = 1.0  # frame 0: track 0 has 3 points (score 0.95), track 1 all 4 (0.5) -> track 1
    tracks[1, :, :, 0] = 2.0
    tracks[0, :, :, 1] = 3.0  # frame 1: track 0 only (0.8); frame 2: nothing
    pscores = np.where(np.isfinite(tracks[:, 0]), 0.9, np.nan)
    iscores = np.full((2, n_frames), np.nan)
    iscores[0, :2] = [0.95, 0.8]
    iscores[1, 0] = 0.5
    names = np.array([b"left eye", b"right eye", b"gut", b"tail end"])
    path, plain = tmp_path / "t.analysis.h5", tmp_path / "plain.analysis.h5"
    with h5py.File(path, "w") as f:
        f["tracks"], f["point_scores"], f["instance_scores"], f["node_names"] = tracks, pscores, iscores, names
    with h5py.File(plain, "w") as f:
        f["tracks"], f["point_scores"], f["node_names"] = tracks, pscores, names
    pose = load_predictions(path)
    assert np.allclose(pose.points[0], 2.0) and pose.n_candidates_max == 2
    assert pose.instance_scores[0] == 0.5 and pose.instance_scores[1] == pytest.approx(0.8)
    assert np.isnan(pose.instance_scores[2])
    assert load_predictions(plain).instance_scores is None  # no dataset: no whole-detection scores


def _slp(path, frames, sio):
    sk = sio.Skeleton(["left eye", "right eye", "gut", "tail end"])
    video = sio.Video(filename=str(path.with_name("missing.mp4")))
    lfs = [sio.LabeledFrame(video=video, frame_idx=k, instances=[
        sio.PredictedInstance.from_numpy(np.array(xy, float), skeleton=sk, point_scores=np.full(4, 0.9), score=s)
        for xy, s in insts]) for k, insts in frames]
    sio.save_slp(sio.Labels(labeled_frames=lfs, videos=[video], skeletons=[sk]), str(path))


def test_slp_score_belongs_to_the_chosen_instance(tmp_path):
    """The whole-detection score is the chosen detection's own (in earlier versions the highest in the frame, even
    when it was the other detection's). A predictions file with two detections in a frame takes the
    one with the higher score first (what tracking with -n 1 keeps), not the one with more points; the other is kept as the second detection."""
    sio = pytest.importorskip("sleap_io")
    nan = np.nan
    path = tmp_path / "two.predictions.slp"
    _slp(path, [(0, [([[1, 1], [2, 2], [nan, nan], [nan, nan]], 0.95), ([[5, 5], [6, 6], [7, 7], [nan, nan]], 0.5)]),
                (2, [([[1, 1], [2, 2], [3, 3], [4, 4]], 0.8)])], sio)
    pose = load_predictions(path)
    assert np.allclose(pose.points[0, :2], [[1, 1], [2, 2]]) and np.isnan(pose.points[0, 2:]).all()
    assert pose.instance_scores[0] == pytest.approx(0.95)
    assert np.allclose(pose.alt_points[0, :3], [[5, 5], [6, 6], [7, 7]])
    assert pose.alt_instance_scores[0] == pytest.approx(0.5)
    assert np.isnan(pose.instance_scores[1]) and pose.instance_scores[2] == pytest.approx(0.8)


def test_slp_one_instance_per_frame_unchanged(tmp_path):
    """Every existing result was tracked with -n 1 (one instance per frame): scores as before."""
    sio = pytest.importorskip("sleap_io")
    rng = np.random.default_rng(3)
    path = tmp_path / "one.predictions.slp"
    frames = []
    for k in range(0, 40, 2):
        xy = rng.uniform(0, 100, (4, 2))
        xy[rng.random(4) < 0.2] = np.nan
        frames.append((k, [(xy, float(rng.uniform(0.2, 1.0)))]))
    _slp(path, frames, sio)
    pose = load_predictions(path)
    labels = sio.load_slp(str(path))
    old = _orig_slp_instance_scores(labels, labels.videos[0], pose.n_frames)
    assert np.array_equal(pose.instance_scores, old, equal_nan=True)


# ------------------------------------------------------------------ old values = the code before
def _messy(seed: int, fps: float):
    """A synthetic trial with every problem the fixes are about: eyes-only look-alike excursions, the
    head or the gut point lost for a while, one displaced sighting between long gaps, a flickering
    low-confidence look-alike with a confident stretch of the tadpole chained into its run, and
    dropped frames in the timestamps."""
    t = simulate(duration_s=90, fps=fps, seed=seed, assay="light_dark", roi="quadrant")
    pts, sc = t.pose.points.copy(), t.pose.scores.copy()
    n, bl = len(pts), t.bl_px
    rng = np.random.default_rng(seed + 1000)
    inst = rng.uniform(0.85, 0.99, n)
    spot = t.arena.center + np.array([-0.5, 0.5]) * t.arena.r
    shape = pts[np.flatnonzero(np.isfinite(pts).all(axis=(1, 2)))[0]]
    shape = shape - shape.mean(axis=0)  # a tadpole-shaped look-alike
    for s in rng.choice(np.arange(10, n - 20), size=n // 300, replace=False):  # eyes-only look-alike
        f = np.arange(s, s + rng.integers(2, 9))
        pts[f], sc[f] = np.nan, np.nan
        pts[f, :2], sc[f, :2] = spot + shape[:2], 0.9
    for nodes in ([0, 1, 4], [2]):  # head lost / gut point lost
        for s in rng.choice(np.arange(n - 40), size=n // 250, replace=False):
            f = np.arange(s, s + rng.integers(2, 40))
            pts[np.ix_(f, nodes)] = np.nan
    a, L = n // 4, int(20 * fps)  # one sighting, displaced, between two 10 s gaps
    keep = pts[a + L // 2] + 3 * bl
    pts[a:a + L] = np.nan
    pts[a + L // 2] = keep
    b, L2 = n // 2, int(15 * fps)  # the tadpole out of sight while a mark flickers at the spot...
    pts[b:b + L2] = np.nan
    blip = b + int(fps) + np.flatnonzero(rng.random(L2 - 2 * int(fps)) < 0.3)  # 1 s apart from the tadpole
    pts[blip] = spot + shape
    inst[blip] = rng.uniform(0.3, 0.6, len(blip))
    c = b + L2 // 2 + np.cumsum(rng.integers(1, 4, int(0.8 * fps)))  # ...and a confident stretch of the tadpole
    pts[c] = t.pose.points[c]
    inst[c] = 0.95
    sc[~np.isfinite(pts).all(axis=-1)] = np.nan
    sc[np.isfinite(pts).all(axis=-1) & ~np.isfinite(sc)] = 0.9
    inst[~np.isfinite(pts).any(axis=(1, 2))] = np.nan
    ft = np.arange(n) / fps
    ft[n // 3:] += 0.5  # half a second of frames dropped
    pose = PoseData(pts, sc, list(t.pose.node_names), fps=fps, frame_shape=t.pose.frame_shape,
                    instance_scores=inst, frame_times=ft)
    return pose, t.arena


def _same_clean(a: CleanPose, b: CleanPose) -> None:
    for name in ("head", "body", "tail", "position", "left_eye", "right_eye", "tail_mid", "interpolated",
                 "raw_valid", "mean_score"):
        x, y = getattr(a, name), getattr(b, name)
        assert (x is None) == (y is None), name
        if x is not None:
            assert np.array_equal(x, y, equal_nan=True), name
    assert (a.fps, a.body_length_px, a.eye_sign) == (b.fps, b.body_length_px, b.eye_sign)
    assert a.qc.keys() == b.qc.keys()
    for k in a.qc:
        x, y = a.qc[k], b.qc[k]
        assert x == y or (isinstance(x, float) and np.isnan(x) and np.isnan(y)), k


@pytest.mark.parametrize("seed,fps,drop_flicker", [(1, 30.0, True), (2, 59.94, False), (3, 59.94, True),
                                                   (4, 120.0, True), (5, 23.98, False)])
def test_old_values_reproduce_the_earlier_cleaning(seed, fps, drop_flicker):
    pose, arena = _messy(seed, fps)
    p = _old(drop_flicker_spots=drop_flicker)
    old = clean_pose(pose, p, arena=arena)
    _same_clean(old, _orig_clean_pose(pose, p, arena=arena))
    p.start_s, p.end_s = 5.0, 80.0
    assert _window(pose, p) == _window_orig(pose, p)
    # the new values do change such a trial
    new = clean_pose(pose, _new(drop_flicker_spots=drop_flicker), arena=arena)
    assert not np.array_equal(new.position, old.position, equal_nan=True)


# ==================================================================================================
# Frozen copy of the code before the 2024-11-19 fixes (preprocess.py, pipeline._crop and io._load_slp's
# per-frame score at commit 388e303), only renamed. Helpers that did not change are imported above.
# ==================================================================================================

KEEP_DENSE_GAP = 2
FLICKER_MIN_FRAC = 0.05
FLICKER_SHORT_RUN = 3
FLICKER_MIN_SHORT = 0.25
FLICKER_MAX_SCORE = 0.8
FLICKER_TOP_SPOTS = 5



def _orig_low_confidence_runs(instance_scores: np.ndarray, max_gap: int, min_median: float,
                        keep_min_len: int = 0, keep_score: float = 1.0) -> np.ndarray:
    """Frames belonging to runs of detections whose median whole-detection score is low.

    A run is a stretch of frames with a detection; gaps of up to `max_gap` frames do not end
    it. A real tadpole is detected with high confidence most of the time, so even its worst
    runs have a high median. A static look-alike (scratch, bubble, reflection on the dish rim)
    is detected on and off at low confidence, so its runs have a low median and are dropped
    as a whole, including the occasional frame that scored high.

    keep_min_len > 0: inside a dropped run, a continuous stretch of detections scoring >= min_median
    (gaps <= KEEP_DENSE_GAP frames, the look-alike's low frames do not link or count), at least
    keep_min_len frames long, with a median score >= keep_score, is kept: that is the real tadpole,
    which a look-alike flickering nearby in time had chained into its run."""
    s = np.asarray(instance_scores, float)
    det = np.isfinite(s)
    drop = np.zeros(len(s), bool)
    idx = np.flatnonzero(det)
    if not len(idx):
        return drop
    brk = np.flatnonzero(np.diff(idx) > max_gap + 1)
    for a, b in zip(np.r_[idx[0], idx[brk + 1]], np.r_[idx[brk], idx[-1]]):
        seg = slice(a, b + 1)
        if np.median(s[seg][det[seg]]) < min_median:
            drop[seg] = det[seg]
    if keep_min_len <= 0:
        return drop
    with np.errstate(invalid="ignore"):
        di = np.flatnonzero(drop & (s >= min_median))
    if not len(di):
        return drop
    brk = np.flatnonzero(np.diff(di) > KEEP_DENSE_GAP + 1)
    for a, b in zip(np.r_[0, brk + 1], np.r_[brk, len(di) - 1]):
        f0, f1 = di[a], di[b]
        if f1 - f0 + 1 >= keep_min_len and np.median(s[di[a:b + 1]]) >= keep_score:
            drop[f0:f1 + 1] = False
    return drop


def _orig_remove_jumps(xy: np.ndarray, max_jump: float) -> np.ndarray:
    """NaN-out isolated points that jump further than max_jump from both neighbours."""
    xy = np.array(xy, float)
    valid = np.isfinite(xy).all(axis=1)
    idx = np.where(valid)[0]
    if len(idx) < 3:
        return xy
    p = xy[idx]
    d_prev = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1)]
    d_next = np.r_[np.linalg.norm(np.diff(p, axis=0), axis=1), 0.0]
    # an outlier is far from both neighbours, while the neighbours are close to each other
    d_skip = np.r_[0.0, np.linalg.norm(p[2:] - p[:-2], axis=1), 0.0]
    bad = (d_prev > max_jump) & (d_next > max_jump) & (d_skip < max_jump)
    xy[idx[bad]] = np.nan
    return xy


def _orig_short_excursions(xy: np.ndarray, max_jump: float, max_len: int, max_gap: int) -> np.ndarray:
    """Frames where the track briefly teleports somewhere else and comes back.

    With one tadpole per video, SLEAP keeps the single best detection in each frame. When the
    real tadpole is hard to see (e.g. pressed against the wall over green), a look-alike
    elsewhere (a reflection on the dish rim) can win for a few frames. The track then jumps
    away by more than `max_jump`, stays there for at most `max_len` frames and jumps back to
    where it left. A swimming tadpole cannot do that, so those frames are marked.
    Jumps across tracking gaps longer than `max_gap` frames are not counted.

    When the track flips back and forth between the tadpole and a look-alike, every short stretch
    sits between two jumps, the tadpole's own stretches included. So within each block of marked frames, the stretches that
    carry on from the trusted track on BOTH sides (each starting within `max_jump` of where the
    tadpole was last seen, walking forward from the frame before the block and backward from the
    frame after it) are the tadpole and are kept. Where the two sides disagree, nothing is given
    back, so this never keeps a frame the plain jump-and-return rule drops, except the tadpole's.
    (Choosing by stretch length or by the spot held most often instead kept look-alikes: a single
    tadpole frame between two look-alike stretches protected both.)"""
    xy = np.asarray(xy, float)
    bad = np.zeros(len(xy), bool)
    idx = np.flatnonzero(np.isfinite(xy).all(axis=1))
    if len(idx) < 3:
        return bad
    p = xy[idx]
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    close_in_time = np.diff(idx) <= max_gap + 1
    jump = (step > max_jump) & close_in_time  # jump[k]: between valid frames k and k+1
    cuts = np.flatnonzero(jump)
    # jump and return: segments between consecutive jumps, valid-index ranges [a, b]
    for i in range(len(cuts) - 1):
        a, b = cuts[i] + 1, cuts[i + 1]  # segment after jump i, before jump i+1
        if idx[b] - idx[a] + 1 > max_len:
            continue
        before, after = p[cuts[i]], p[b + 1]
        if np.linalg.norm(after - before) < 0.5 * min(step[cuts[i]], step[b]):
            bad[idx[a]:idx[b] + 1] = True
    # give back the tadpole's own stretches inside each block of marked frames
    m = bad[idx]
    edges = np.flatnonzero(np.diff(np.r_[0, m.astype(np.int8), 0]))
    for a, b in zip(edges[::2], edges[1::2] - 1):  # block = valid indices a..b, all marked
        left = a - 1 if a > 0 and close_in_time[a - 1] else None
        right = b + 1 if b + 1 < len(idx) and close_in_time[b] else None
        if left is None and right is None:
            continue
        inner = [k for k in range(a, b) if jump[k]]
        segs = list(zip([a] + [k + 1 for k in inner], inner + [b]))
        fwd, bwd = set(), set()
        if left is not None:
            here = p[left]
            for s, e in segs:
                if np.linalg.norm(p[s] - here) <= max_jump:
                    fwd.add((s, e))
                    here = p[e]
        if right is not None:
            here = p[right]
            for s, e in reversed(segs):
                if np.linalg.norm(p[e] - here) <= max_jump:
                    bwd.add((s, e))
                    here = p[s]
        keep = (fwd & bwd) if (left is not None and right is not None) else (fwd | bwd)
        for s, e in keep:
            bad[idx[s]:idx[e] + 1] = False
    return bad


def _orig_flicker_spot(body: np.ndarray, scores: np.ndarray | None, bl: float) -> dict | None:
    """A fixed spot where detections flicker on and off: a mark on the dish that the model
    sometimes takes for a tadpole. A real tadpole resting in one
    place is detected continuously (no flicker), so this does not fire on resting tadpoles.
    Returns {frac, flicker, score, x, y, mask} or None."""
    from tadpole_behavior.events import runs

    ok = np.isfinite(body).all(axis=1)
    if ok.sum() < 100 or not np.isfinite(bl) or bl <= 0:
        return None
    cell = 0.25 * bl
    cx = np.full(len(body), -10**9)
    cy = np.full(len(body), -10**9)
    cx[ok] = np.floor(body[ok, 0] / cell).astype(int)
    cy[ok] = np.floor(body[ok, 1] / cell).astype(int)
    keys = cx[ok] * 1_000_003 + cy[ok]
    vals, counts = np.unique(keys, return_counts=True)
    # the busiest spots, not only the busiest one: a tadpole resting for minutes can outnumber a
    # look-alike
    for k in vals[np.argsort(counts)[::-1][:FLICKER_TOP_SPOTS]]:
        kx, ky = k // 1_000_003, k % 1_000_003
        if ky > 500_000:  # negative y cell wrapped by the modulo
            kx, ky = kx + 1, ky - 1_000_003
        mask = ok & (np.abs(cx - kx) <= 1) & (np.abs(cy - ky) <= 1)
        frac = float(mask.sum() / ok.sum())
        lens = np.array([e - s for s, e in runs(mask)])
        flicker = float(lens[lens <= FLICKER_SHORT_RUN].sum() / lens.sum()) if len(lens) else 0.0
        score = float(np.nanmedian(scores[mask])) if scores is not None and np.isfinite(scores[mask]).any() else np.nan
        if frac < FLICKER_MIN_FRAC or flicker < FLICKER_MIN_SHORT or not (score < FLICKER_MAX_SCORE):
            continue
        x, y = np.median(body[mask], axis=0)
        return {"frac": frac, "flicker": flicker, "score": score, "x": float(x), "y": float(y), "mask": mask}
    return None


def _orig_clean_pose(pose: PoseData, params: AnalysisParams, fallback_bl: float = float("nan"),
               arena=None) -> CleanPose:
    """fallback_bl: body length in px to use when the detections don't give one (the tadpole
    is almost never seen in the window), e.g. nominal_body_length_mm x the dish's px per mm.
    arena: the dish (layout.arena); detections far outside it are dropped (see
    cleaning.max_outside_dish_bl)."""
    roles, cp = params.nodes, params.cleaning
    fps = params.fps or pose.fps
    if not fps:
        raise ValueError("Frame rate unknown: video not found. Set `fps:` in the analysis config.")
    pts = pose.points.copy()
    sc = pose.scores.copy()
    low = ~(sc >= cp.min_point_score)
    pts[low] = np.nan
    sc[low] = np.nan
    qc: dict = {}

    # ---- detections outside the dish (objects beside it, rim glare, mirror images in the wall)
    det = np.isfinite(pts).any(axis=(1, 2))
    off_dish = outside_dish(pose, pts, params, arena, fallback_bl)
    if off_dish.any():
        pts[off_dish] = np.nan
        sc[off_dish] = np.nan
    qc["frac_detections_outside_dish"] = float(off_dish.sum() / det.sum()) if det.any() else 0.0
    pts_before_runs = pts.copy()  # body-length fallback if nothing trustworthy is left
    body_all = _mean_nodes(pose, roles.body, pts)  # every in-dish detection, for the flicker-spot check

    # ---- whole runs of low-confidence detections (dish marks, bubbles, reflections)
    if pose.instance_scores is not None and cp.min_run_score > 0:
        inst = np.where(off_dish, np.nan, pose.instance_scores)
        drop = _orig_low_confidence_runs(inst, int(round(cp.max_gap_s * fps)), cp.min_run_score,
                                   int(round(cp.keep_confident_s * fps)), cp.keep_confident_score)
        n_det = int(np.isfinite(inst).sum())
        pts[drop] = np.nan
        sc[drop] = np.nan
        qc["frac_detections_dropped_low_confidence"] = float(drop.sum() / n_det) if n_det else 0.0

    # ---- eye swaps: enforce one consistent left/right convention
    le = pose.node_names.index(roles.left_eye) if roles.left_eye in pose.node_names else None
    re = pose.node_names.index(roles.right_eye) if roles.right_eye in pose.node_names else None
    body0 = _mean_nodes(pose, roles.body, pts)
    eye_sign = 1
    n_swaps = 0
    if le is not None and re is not None and body0 is not None:
        mid = (pts[:, le] + pts[:, re]) / 2
        fwd = (mid - body0) * [1, -1]  # math orientation (y up)
        lvec = (pts[:, le] - mid) * [1, -1]
        s = np.sign(_cross(fwd, lvec))
        ok = np.isfinite(s) & (s != 0)
        if ok.any():
            # dorsal view: the anatomical left eye is counter-clockwise of the heading
            expected = 1 if params.view == "dorsal" else -1
            majority = 1 if (s[ok] > 0).sum() >= (s[ok] < 0).sum() else -1
            eye_sign = majority * expected  # -1 => labels follow image-left, not anatomy
            if cp.fix_eye_swaps:
                swap = ok & (s != majority)
                n_swaps = int(swap.sum())
                pts[swap, le], pts[swap, re] = pts[swap, re].copy(), pts[swap, le].copy()
    qc["eye_swaps_fixed"] = n_swaps
    qc["eye_label_convention"] = "anatomical" if eye_sign == 1 else "mirrored"

    # ---- landmarks
    head = _mean_nodes(pose, roles.head, pts)
    if head is None or np.isfinite(head).all(axis=1).sum() == 0:
        # no head point anywhere (e.g. the tadpole is never visible, or every detection was
        # dropped as low-confidence): try the fallback nodes, but keep an all-missing head when
        # the skeleton has none (skeleton v2 has no melanocyte) - the trial is still analysed
        # (nothing visible), it must not fail as if the skeleton were wrong
        fb = _mean_nodes(pose, roles.head_fallback, pts)
        if fb is not None:
            head = fb
    elif roles.head_fallback:
        fb = _mean_nodes(pose, roles.head_fallback, pts)
        if fb is not None:
            miss = ~np.isfinite(head).all(axis=1)
            head[miss] = fb[miss]
    body = _mean_nodes(pose, roles.body, pts)
    tail = _mean_nodes(pose, roles.tail, pts)
    if head is None or body is None:
        raise ValueError(
            f"Skeleton nodes {pose.node_names} do not match the configured head/body roles; "
            "edit `nodes:` in the analysis config."
        )
    if tail is None:
        tail = np.full_like(body, np.nan)
    tail_mid = _mean_nodes(pose, roles.tail_mid, pts) if roles.tail_mid else None
    if tail_mid is not None and not np.isfinite(tail_mid).any():
        tail_mid = None  # node exists but was never placed (e.g. not predicted)

    # ---- body length (path length head->body->tail; robust to bending)
    def _body_length(h: np.ndarray, b: np.ndarray, t: np.ndarray) -> tuple[float, str | None]:
        return _path_length(h, b, t, cp.body_length_percentile)

    bl, note = _body_length(head, body, tail)
    if not np.isfinite(bl):
        # e.g. a light/dark trial where the tadpole never entered the visible area and the only
        # detections were dropped as low-confidence: their shape still gives a usable scale
        h0 = _mean_nodes(pose, roles.head, pts_before_runs)
        if h0 is None or not np.isfinite(h0).all(axis=1).any():
            h0 = _mean_nodes(pose, roles.head_fallback, pts_before_runs)
        b0 = _mean_nodes(pose, roles.body, pts_before_runs)
        t0 = _mean_nodes(pose, roles.tail, pts_before_runs)
        if h0 is not None and b0 is not None:
            bl, _ = _body_length(h0, b0, np.full_like(b0, np.nan) if t0 is None else t0)
            note = "too few confident detections: BL estimated from all detections"
    if not np.isfinite(bl) and np.isfinite(fallback_bl) and fallback_bl > 0:
        # e.g. a light/dark trial spent entirely in the dark with a model that (rightly) finds
        # nothing: still analysed (ROI time 0), with movement measures empty
        bl = float(fallback_bl)
        note = (f"tadpole (almost) never detected: BL set to a nominal {cp.nominal_body_length_mm:g} mm "
                "from the dish scale")
    if not np.isfinite(bl):
        raise ValueError("Too few tracked frames to estimate body length (and no dish scale for a nominal one: "
                         "set arena_diameter_mm)")
    if note:
        qc["body_length_note"] = note

    # ---- outliers, gaps, smoothing
    max_gap = int(round(cp.max_gap_s * fps))
    win = int(round(cp.smooth_window_s * fps))
    # brief teleports to a look-alike and back: drop the whole detection in those frames
    exc = _orig_short_excursions(body, cp.max_jump_bl * bl, max(1, int(round(cp.max_excursion_s * fps))), max_gap)
    if exc.any():
        pts[exc] = np.nan
        sc[exc] = np.nan
        head, body, tail = head.copy(), body.copy(), tail.copy()
        head[exc] = body[exc] = tail[exc] = np.nan
        if tail_mid is not None:
            tail_mid = tail_mid.copy()
            tail_mid[exc] = np.nan
    qc["frac_frames_excursions_removed"] = float(exc.mean()) if len(exc) else 0.0
    # a fixed spot where detections flicker on and off (a mark on the dish): reported, and
    # left out if cleaning.drop_flicker_spots
    # checked on all in-dish detections: the low-confidence step has often already removed most of a
    # look-alike's frames, hiding how often it flickers
    fs = _orig_flicker_spot(body_all if body_all is not None else body, pose.instance_scores, bl)
    qc["flicker_spot_frac"] = fs["frac"] if fs else 0.0
    if fs:
        qc["flicker_spot_x"], qc["flicker_spot_y"] = round(fs["x"]), round(fs["y"])
        qc["flicker_spot_dropped"] = bool(cp.drop_flicker_spots)
        if cp.drop_flicker_spots:
            m = fs["mask"] | flicker_satellites(head, body, fs, bl, fps, fs["mask"])
            qc["flicker_spot_frac_dropped"] = float(m.sum() / max(1, np.isfinite(body_all).all(axis=1).sum()))
            pts[m] = np.nan
            sc[m] = np.nan
            head, body, tail = head.copy(), body.copy(), tail.copy()
            head[m] = body[m] = tail[m] = np.nan
            if tail_mid is not None:
                tail_mid = tail_mid.copy()
                tail_mid[m] = np.nan
    out = {}
    parts = [("head", head), ("body", body), ("tail", tail)] + ([("tail_mid", tail_mid)] if tail_mid is not None else [])
    for name, arr in parts:
        arr = _orig_remove_jumps(arr, cp.max_jump_bl * bl)
        out[name] = arr
    eyes = {}
    for name, idx in (("left_eye", le), ("right_eye", re)):
        eyes[name] = _orig_remove_jumps(pts[:, idx], cp.max_jump_bl * bl) if idx is not None else None

    position = _orig_position(out["head"], out["body"], pts, roles.position)
    raw_valid = np.isfinite(position).all(axis=1)

    # gaps are filled only where the tadpole could have swum the distance in the time
    step = cp.max_speed_bl_s * bl / fps if cp.max_speed_bl_s > 0 else 0.0
    near = cp.max_jump_bl * bl
    for name in out:
        out[name], _ = interpolate_gaps(out[name], max_gap, step, near)
        out[name] = smooth(out[name], win)
    for name in eyes:
        if eyes[name] is not None:
            eyes[name], _ = interpolate_gaps(eyes[name], max_gap, step, near)
            eyes[name] = smooth(eyes[name], win)
    position, interp = interpolate_gaps(position, max_gap, step, near)
    position = smooth(position, win)

    with np.errstate(invalid="ignore"), _quiet():
        mean_score = np.nanmean(sc, axis=1)

    qc.update(
        frac_frames_tracked=float(raw_valid.mean()) if len(raw_valid) else 0.0,
        frac_frames_interpolated=float(interp.mean()) if len(interp) else 0.0,
        frac_frames_missing=float((~np.isfinite(position).all(axis=1)).mean()) if len(position) else 1.0,
        mean_point_score=float(np.nanmean(mean_score)) if np.isfinite(mean_score).any() else float("nan"),
        body_length_px=bl,
        max_instances_in_frame=pose.n_candidates_max,
    )
    return CleanPose(
        fps=float(fps), head=out["head"], body=out["body"], tail=out["tail"], position=position,
        left_eye=eyes["left_eye"], right_eye=eyes["right_eye"], body_length_px=bl,
        interpolated=interp, raw_valid=raw_valid, mean_score=mean_score, qc=qc, eye_sign=eye_sign,
        tail_mid=out.get("tail_mid"),
    )


def _orig_position(head: np.ndarray, body: np.ndarray, pts: np.ndarray, mode: str) -> np.ndarray:
    if mode == "head":
        return head.copy()
    if mode == "body":
        return body.copy()
    if mode == "all_nodes":
        with np.errstate(invalid="ignore"), _quiet():
            return np.nanmean(pts, axis=1)
    if mode == "head_body_mid":
        pos = (head + body) / 2
        # fall back to whichever landmark is available
        miss = ~np.isfinite(pos).all(axis=1)
        pos[miss] = np.where(np.isfinite(head[miss]).all(axis=1, keepdims=True), head[miss], body[miss])
        return pos
    raise ValueError(f"Unknown position mode: {mode}")


def _orig_crop(pose: PoseData, params: AnalysisParams, t0: float = 0.0) -> tuple[PoseData, int]:
    """Cut the analysis window [t0 + start_s, t0 + end_s] (t0 = scene start if aligned)."""
    fps = params.fps or pose.fps
    if not fps or (params.start_s == 0 and params.end_s is None and t0 == 0):
        return pose, 0
    s = int(round((t0 + params.start_s) * fps))
    e = pose.n_frames if params.end_s is None else min(pose.n_frames, int(round((t0 + params.end_s) * fps)))
    return pose.sliced(s, e), s


def _orig_slp_instance_scores(labels, video, n):
    """io._load_slp's per-frame score in earlier versions."""
    inst = np.full(n, np.nan)
    for lf in labels.labeled_frames:
        if lf.video is video and lf.instances and 0 <= lf.frame_idx < len(inst):
            inst[lf.frame_idx] = max(1.0 if getattr(i, "score", None) is None else float(i.score)
                                     for i in lf.instances)
    return inst


def test_slp_two_detections_per_frame_keeps_the_second(tmp_path):
    """Tracked with -n 2: the first detection is the one with the highest whole-detection score (what -n 1 keeps,
    even when the other has more points), the second is kept apart (PoseData.alt_*); frames with one have none."""
    sio = pytest.importorskip("sleap_io")
    nan = np.nan
    path = tmp_path / "n2.predictions.slp"
    _slp(path, [(0, [([[5, 5], [6, 6], [7, 7], [nan, nan]], 0.5), ([[1, 1], [2, 2], [nan, nan], [nan, nan]], 0.95)]),
                (2, [([[1, 1], [2, 2], [3, 3], [4, 4]], 0.8)])], sio)
    pose = load_predictions(path)
    assert np.allclose(pose.points[0, :2], [[1, 1], [2, 2]]) and pose.instance_scores[0] == pytest.approx(0.95)
    assert np.allclose(pose.alt_points[0, :3], [[5, 5], [6, 6], [7, 7]])
    assert pose.alt_instance_scores[0] == pytest.approx(0.5) and pose.n_candidates_max == 2
    assert np.isnan(pose.alt_points[2]).all() and np.isnan(pose.alt_instance_scores[2])
    assert np.allclose(pose.points[2], [[1, 1], [2, 2], [3, 3], [4, 4]])
    assert pose.sliced(0, 2).alt_points.shape[0] == 2
