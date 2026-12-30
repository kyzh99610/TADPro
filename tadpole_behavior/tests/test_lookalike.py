"""The video check of spots the track sat on (lookalike.py): a fixed mark is found, a resting tadpole is not."""
import numpy as np
import pandas as pd

from tadpole_behavior import lookalike as L

FPS, BL, N = 10.0, 20.0, 600
SPOT = (50.0, 50.0)


def _track(rest_frames: int = 200):
    """Head at SPOT for the first rest_frames frames, then swimming around a circle about (140, 140)."""
    t = np.arange(N)
    ang = 2 * np.pi * (t - rest_frames) / (10 * FPS)
    hx = np.where(t < rest_frames, SPOT[0], 140 + 30 * np.cos(ang))
    hy = np.where(t < rest_frames, SPOT[1], 140 + 30 * np.sin(ang))
    speed = np.where(t < rest_frames, 0.0, 2 * np.pi * 30 / 10 / BL)
    df = pd.DataFrame({"frame": t, "head_x_px": hx, "head_y_px": hy, "raw_valid": True, "valid": True,
                       "speed_bl_s": speed})
    df.attrs.update(fps=FPS, body_length_px=BL)
    return df


def _blob(im, x, y, r, value):
    yy, xx = np.mgrid[0:im.shape[0], 0:im.shape[1]]
    im[(xx - x) ** 2 + (yy - y) ** 2 <= r * r] = value


def _video(df, mark: bool, tadpole_at_spot: bool):
    """Frame i: grey dish with noise; a fixed speck at SPOT if mark; the tadpole drawn where it really is
    (at SPOT while resting only if tadpole_at_spot; hidden otherwise, as over the dark)."""
    rng = np.random.default_rng(0)
    hx, hy = df["head_x_px"].to_numpy(), df["head_y_px"].to_numpy()

    def frame(i):
        im = np.clip(128 + rng.normal(0, 3, (200, 200)), 0, 255).astype(np.uint8)
        if mark:
            _blob(im, *SPOT, 4, 60)
        resting = (hx[i], hy[i]) == SPOT
        if not resting or tadpole_at_spot:
            _blob(im, hx[i], hy[i], 6, 40)
        return im

    return frame


def _bg(read):
    return np.median(np.stack([read(i) for i in np.linspace(0, N - 1, 60).astype(int)]), axis=0).astype(np.uint8)


def test_fixed_mark_is_found():
    df = _track()
    read = _video(df, mark=True, tadpole_at_spot=False)
    log = []
    found = L.video_look_alikes(df, read, 0, _bg(read), log=log)
    assert len(found) == 1
    s = found[0]
    assert abs(s["x"] - SPOT[0]) < 1 and abs(s["y"] - SPOT[1]) < 1
    assert s["mask"].sum() == 200 and s["q"] < L.Q_MAX and s["q_bg"] < L.Q_BG_MAX
    assert "found in the video" in s["reasons"][0]
    assert any(e["look_alike"] for e in log)


def test_resting_tadpole_is_kept():
    df = _track()
    read = _video(df, mark=False, tadpole_at_spot=True)
    log = []
    assert L.video_look_alikes(df, read, 0, _bg(read), log=log) == []
    rest = [e for e in log if abs(e["x"] - SPOT[0]) < 1]
    assert rest and rest[0]["q"] > 2 and rest[0]["q_bg"] > 2


def test_resting_tadpole_beside_a_mark_is_kept():
    """A real tadpole resting on a spot that also has a mark: when it swims off the spot changes."""
    df = _track()
    read = _video(df, mark=True, tadpole_at_spot=True)
    assert L.video_look_alikes(df, read, 0, _bg(read)) == []


def test_tadpole_resting_on_the_mark_is_kept_and_jitter_is_dropped():
    """Frames 0-299: the mark holds the track (tadpole hidden), its points jittering up to 0.45 BL off; 300-349: the
    real tadpole rests on the mark (5 s, kept); then it swims."""
    df = _track(rest_frames=350)
    rng = np.random.default_rng(1)
    jit = np.zeros(N)
    jit[:300:7] = 0.45 * BL  # every 7th mark frame 9 px off: outside the spot radius, inside DROP_R_BL
    df.loc[:, "head_x_px"] = df["head_x_px"] + np.where(np.arange(N) < 300, jit, 0) + rng.normal(0, 0.2, N) * (
        np.arange(N) < 350)
    hx, hy = df["head_x_px"].to_numpy(), df["head_y_px"].to_numpy()
    noise = np.random.default_rng(0)

    def read(i):
        im = np.clip(128 + noise.normal(0, 3, (200, 200)), 0, 255).astype(np.uint8)
        _blob(im, *SPOT, 4, 60)
        if i >= 300:
            _blob(im, hx[i], hy[i], 6, 40)
        return im

    found = L.video_look_alikes(df, read, 0, _bg(read))
    assert len(found) == 1
    m = found[0]["mask"]
    assert m[:280].all()  # the mark frames (the jittered ones too), up to about 1 s before the rest
    assert m[300:].sum() <= FPS and not m[310:].any()  # the real rest on the mark is kept (to within 1 s)
    assert 4.0 <= found[0]["kept_as_tadpole_s"] <= 7.0


def test_tadpole_resting_beside_the_mark_with_the_head_point_on_it_is_kept():
    """The tadpole rests about a body length from a rim mark for minutes and the head point sits on the
    mark. Frames 0-199: the mark alone holds the track (tadpole hidden); 200-349: the tadpole rests 1.2 BL beside
    the mark (outside the 0.8 BL square of Q, inside NEAR_BL) while the track stays on the mark; then it swims."""
    df = _track(rest_frames=350)
    side = (SPOT[0] + 1.2 * BL, SPOT[1])
    noise = np.random.default_rng(0)
    hx, hy = df["head_x_px"].to_numpy(), df["head_y_px"].to_numpy()

    def read(i):
        im = np.clip(128 + noise.normal(0, 3, (200, 200)), 0, 255).astype(np.uint8)
        _blob(im, *SPOT, 4, 60)
        if 200 <= i < 350:
            _blob(im, *side, 6, 40)
        elif i >= 350:
            _blob(im, hx[i], hy[i], 6, 40)
        return im

    found = L.video_look_alikes(df, read, 0, _bg(read))
    assert len(found) == 1
    m = found[0]["mask"]
    assert m[:180].all()  # the mark alone: dropped
    assert m[200:350].sum() <= FPS and not m[220:350].any()  # the tadpole beside it: kept (to within 1 s)
    assert found[0]["kept_as_tadpole_s"] >= 13


def test_without_frames_elsewhere_it_is_only_listed():
    """The tadpole is never seen elsewhere (e.g. always in the dark): only Q_bg can be measured, which cannot tell a
    mark from a tadpole lying still all along, so the spot is listed as possible, not dropped."""
    for tadpole in (False, True):
        df = _track(rest_frames=N)
        read = _video(df, mark=not tadpole, tadpole_at_spot=tadpole)
        log = []
        assert L.video_look_alikes(df, read, 0, _bg(read), log=log) == []
        assert len(log) == 1 and not np.isfinite(log[0]["q"]) and log[0]["possible"]


def test_taken_frames_and_short_spots_are_skipped():
    df = _track()
    read = _video(df, mark=True, tadpole_at_spot=False)
    taken = np.zeros(N, bool)
    taken[:200] = True  # already found (e.g. marked by hand in the layout)
    assert L.video_look_alikes(df, read, 0, _bg(read), taken) == []
    short = _track(rest_frames=int(0.5 * L.SPOT_MIN_S * FPS))
    assert not any(abs(s["x"] - SPOT[0]) < 1 for s in L.candidate_spots(short))


def test_is_look_alike_needs_q_low():
    """Q decides; Q_bg only lists a spot as possible when Q cannot be measured (a tadpole that rested for most of
    the video is in the background picture too, so Q_bg low is no proof of a mark)."""
    nan = float("nan")
    assert L.is_look_alike({"q": 1.0, "q_bg": 1.0})
    assert L.is_look_alike({"q": 1.5, "q_bg": nan})
    assert L.is_look_alike({"q": 1.5, "q_bg": 1.5})  # a rim mark (Q_bg no longer a second condition)
    assert not L.is_look_alike({"q": 3.0, "q_bg": 0.02})  # a tadpole resting most of the video
    assert not L.is_look_alike({"q": nan, "q_bg": 1.0}) and L.is_possible_look_alike({"q": nan, "q_bg": 1.0})
    assert not L.is_possible_look_alike({"q": nan, "q_bg": 3.0})
    assert not L.is_look_alike({"q": nan, "q_bg": nan}) and not L.is_possible_look_alike({"q": nan, "q_bg": nan})


def _two_detection_pose(n=10, bl=20.0):
    """A pose whose first detection sits on SPOT in every frame and whose second is at (130, 50) in frames
    0-4 (the tadpole, 4 BL away), 0.3 BL from SPOT in frames 5-6 (the mark again), and missing in 7-9."""
    from tadpole_behavior.io import PoseData

    names = ["left eye", "right eye", "gut", "tail end"]
    off = np.array([[-3, -2], [3, -2], [0, 10], [0, 30]], float)
    pts = np.broadcast_to(np.array(SPOT) + off, (n, 4, 2)).copy()
    alt = np.full((n, 4, 2), np.nan)
    alt[:5] = np.array([130.0, 50.0]) + off
    alt[5:7] = np.array([SPOT[0] + 0.3 * bl, SPOT[1]]) + off
    sc = np.full((n, 4), 0.9)
    alt_sc = np.where(np.isfinite(alt[..., 0]), 0.8, np.nan)
    return PoseData(pts, sc, names, fps=FPS, instance_scores=np.full(n, 0.9), alt_points=alt, alt_scores=alt_sc,
                    alt_instance_scores=np.where(np.isfinite(alt[:, 0, 0]), 0.6, np.nan))


def test_second_detection_away_from_the_mark_is_used():
    pose = _two_detection_pose()
    held = np.ones(10, bool)
    held[9] = False
    spot = [{"x": SPOT[0], "y": SPOT[1] - 2, "mask": held}]
    use = L.second_detection(pose, held, spot, BL, ["left eye", "right eye"], [], 0.2)
    assert use[:5].all() and not use[5:].any()  # the mark again (0.3 BL) and no second detection: not used
    # a hand mark's own radius counts when it is larger
    big = [{"x": SPOT[0], "y": SPOT[1], "r_px": 90.0, "mask": held}]
    assert not L.second_detection(pose, held, big, BL, ["left eye", "right eye"], [], 0.2).any()
    # tracked with one detection per frame: nothing to use
    from dataclasses import replace
    assert not L.second_detection(replace(pose, alt_points=None), held, spot, BL, ["left eye"], [], 0.2).any()


def test_without_frames_takes_the_second_detection():
    from tadpole_behavior.pipeline import _without_frames

    pose = _two_detection_pose()
    held = np.ones(10, bool)
    use = np.zeros(10, bool)
    use[:5] = True
    out = _without_frames(pose, held, use)
    assert np.allclose(out.points[:5], pose.alt_points[:5]) and np.isnan(out.points[5:]).all()
    assert np.allclose(out.instance_scores[:5], 0.6) and np.isnan(out.instance_scores[5:]).all()


# ---- leftovers at the ends of a look-alike's stretches
def _leftover_case(n=600, fps=60.0):
    """A mark at (100, 100); the raw detection sits on it in frames 200-399, but the mask (found from the smoothed
    head) missed the first 3 and last 4 of them, and 2 single frames in the middle."""
    raw = np.full((n, 2), 400.0)  # the tadpole elsewhere
    raw[200:400] = [100.0, 100.0]
    raw[200:400] += np.random.default_rng(0).normal(0, 2, (200, 2))  # the mark's points jitter
    mask = np.zeros(n, bool)
    mask[203:396] = True
    mask[[250, 300]] = False
    return raw, mask, fps


def test_leftovers_next_to_a_marks_frames_are_dropped():
    raw, mask, fps = _leftover_case()
    spots = [{"x": 100.0, "y": 100.0, "mask": mask.copy()}]
    added = L.add_raw_leftovers(spots, raw, bl_px=40.0, fps=fps)
    m = spots[0]["mask"]
    assert m[200:400].all() and not m[:200].any() and not m[400:].any()  # the tadpole elsewhere is untouched
    assert abs(added - 9 / fps) < 1e-9 and spots[0]["leftover_frames"] == 9


def test_a_long_stretch_on_the_mark_is_left_alone():
    # 1 s or more on the mark next to its dropped frames: the video check may have kept it as the real tadpole
    raw, mask, fps = _leftover_case()
    raw[400:470] = [100.0, 100.0]  # 70 frames (1.2 s) on the mark right after the dropped ones
    mask[396:400] = True
    spots = [{"x": 100.0, "y": 100.0, "mask": mask.copy()}]
    L.add_raw_leftovers(spots, raw, bl_px=40.0, fps=fps)
    assert not spots[0]["mask"][400:470].any()


def test_a_visit_to_the_mark_far_from_its_frames_is_left_alone():
    # a short run on the spot more than LEFTOVER_GAP_S from any dropped frame is not a leftover
    raw, mask, fps = _leftover_case()
    raw[550:555] = [100.0, 100.0]
    spots = [{"x": 100.0, "y": 100.0, "mask": mask.copy()}]
    L.add_raw_leftovers(spots, raw, bl_px=40.0, fps=fps)
    assert not spots[0]["mask"][550:555].any()


def test_no_spots_or_no_body_length_changes_nothing():
    raw, mask, fps = _leftover_case()
    assert L.add_raw_leftovers([], raw, 40.0, fps) == 0.0
    spots = [{"x": 100.0, "y": 100.0, "mask": mask.copy()}]
    assert L.add_raw_leftovers(spots, raw, float("nan"), fps) == 0.0
    assert (spots[0]["mask"] == mask).all()


def _short_runs_case():
    """A mark at (50, 50) with three dropped runs: 100-120 (0.35 s; the video shows the tadpole beside the mark),
    300-320 (0.35 s; nothing there but the mark) and 400-500 (1.7 s; the tadpole there, but a stretch is
    drop_mask's to look at)."""
    fps, n, h = 60.0, 600, 10
    df = pd.DataFrame({"frame": np.arange(n)})
    df.attrs["fps"] = fps
    mask = np.zeros(n, bool)
    mask[100:121] = mask[300:321] = mask[400:501] = True
    near = {"_empty": np.zeros((2 * h + 1, 2 * h + 1), np.float32),
            "_sigma": np.full((2 * h + 1, 2 * h + 1), 2.0, np.float32), "_ref": 1.0}
    shown = set(range(100, 121)) | set(range(400, 501))

    def read(i):
        im = np.full((100, 100), 120, np.uint8)
        if i in shown:
            im[49:53, 50:56] = 20  # the tadpole's dark head on the mark
        return im

    return df, mask, near, h, read


def test_short_runs_where_the_video_shows_the_tadpole_are_given_back():
    df, mask, near, h, read = _short_runs_case()
    spots = [{"x": 50.0, "y": 50.0, "mask": mask.copy(), "_check": (near, h)}]
    back = L.keep_seen_short_runs(spots, df, L.SpotLooks(spots, df, read, 0))
    m = spots[0]["mask"]
    assert not m[100:121].any()  # the tadpole swam past its mark: real frames again
    assert m[300:321].all()  # only the mark there: still dropped
    assert m[400:501].all()  # a stretch: left to drop_mask's own check
    assert abs(back - 21 / 60.0) < 1e-9


def test_a_spot_found_by_returns_gets_its_look_from_the_video():
    # review.stuck_spots keeps no look: it is read here
    df, mask, near, h, read = _short_runs_case()
    df["head_x_px"] = np.where(mask, 50.0, 90.0)  # elsewhere: 5.7 body lengths off, outside the looked-at square
    df["head_y_px"] = np.where(mask, 50.0, 90.0)
    df["raw_valid"] = True
    df.attrs["body_length_px"] = 10.0
    spots = [{"x": 50.0, "y": 50.0, "mask": mask.copy()}]
    back = L.keep_seen_short_runs(spots, df, L.SpotLooks(spots, df, read, 0))
    m = spots[0]["mask"]
    assert not m[100:121].any() and m[300:321].all() and m[400:501].all()
    assert abs(back - 21 / 60.0) < 1e-9


def test_islands_and_no_video_leave_short_runs_alone():
    df, mask, near, h, read = _short_runs_case()
    spots = [{"x": 50.0, "y": 50.0, "mask": mask.copy(), "island": True, "_check": (near, h)}]
    assert L.keep_seen_short_runs(spots, df, L.SpotLooks(spots, df, read, 0)) == 0.0
    assert (spots[0]["mask"] == mask).all()
    spots = [{"x": 50.0, "y": 50.0, "mask": mask.copy(), "_check": (near, h)}]
    assert L.keep_seen_short_runs(spots, df, L.SpotLooks(spots, df, None, 0)) == 0.0
    assert (spots[0]["mask"] == mask).all()


def test_a_leftover_run_where_the_video_shows_the_tadpole_is_not_added():
    # the tadpole swims past its rim mark inside a stretch the mark held; its frames on the
    # spot are not leftovers of the mark
    raw, mask, fps = _leftover_case()  # leftovers: 200-202, 250, 300, 396-399
    h = 10
    near = {"_empty": np.zeros((2 * h + 1, 2 * h + 1), np.float32),
            "_sigma": np.full((2 * h + 1, 2 * h + 1), 2.0, np.float32), "_ref": 1.0}

    def read(i):
        im = np.full((200, 200), 120, np.uint8)
        if 396 <= i <= 399:
            im[99:103, 100:106] = 20  # the tadpole on the mark
        return im

    df = pd.DataFrame({"frame": np.arange(len(raw))})
    df.attrs["fps"] = fps
    spots = [{"x": 100.0, "y": 100.0, "mask": mask.copy(), "_check": (near, h)}]
    added = L.add_raw_leftovers(spots, raw, bl_px=40.0, fps=fps, looks=L.SpotLooks(spots, df, read, 0))
    m = spots[0]["mask"]
    assert m[200:396].all() and not m[396:400].any()
    assert abs(added - 5 / fps) < 1e-9


def test_a_weakly_detected_run_stays_dropped_even_with_the_tadpole_beside_the_spot():
    # the tadpole swims beside its rim speck while the model detects the speck weakly in its place; kept, those
    # detections joined the tadpole's runs, and the low-confidence rule (cleaning.min_run_score) dropped the whole runs
    df, mask, near, h, read = _short_runs_case()
    conf = np.full(len(df), 0.9)
    conf[100:121] = 0.4  # the short run the video shows the tadpole in, detected weakly
    spots = [{"x": 50.0, "y": 50.0, "mask": mask.copy(), "_check": (near, h)}]
    looks = L.SpotLooks(spots, df, read, 0, confidence=conf, min_confidence=0.6)
    assert L.keep_seen_short_runs(spots, df, looks) == 0.0 and spots[0]["mask"][100:121].all()
    conf[100:121] = 0.8  # detected confidently: the tadpole
    spots = [{"x": 50.0, "y": 50.0, "mask": mask.copy(), "_check": (near, h)}]
    looks = L.SpotLooks(spots, df, read, 0, confidence=conf, min_confidence=0.6)
    assert L.keep_seen_short_runs(spots, df, looks) > 0 and not spots[0]["mask"][100:121].any()
