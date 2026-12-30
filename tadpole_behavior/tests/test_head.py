"""Head movements from the eyes: head direction, head turns / scans, head tilt."""

import numpy as np

from tadpole_behavior.arena import Arena, ArenaLayout
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.io import PoseData
from tadpole_behavior.metrics import zigzag
from tadpole_behavior.pipeline import analyze_pose

NODES = ["left eye", "right eye", "gut", "tail end", "melanocyte"]


def still_tadpole_turning_head(fps=30.0, dur=60.0, seed=0, noise_px=0.15, turns=True):
    """A tadpole that stays in place (body axis fixed, facing image +x) and only moves its head:
    a quick 30 deg LEFT head turn at 10 s, a quick 30 deg RIGHT turn back at 20 s, a slow 30 deg
    drift over 10 s (30-40 s, not a turn), and a tilted head (eyes 70% as far apart) at 45-50 s."""
    rng = np.random.default_rng(seed)
    n = int(dur * fps)
    t = np.arange(n) / fps
    theta = np.zeros(n)
    if turns:
        theta += 30 * np.clip((t - 10) / 0.3, 0, 1)  # left (counter-clockwise, y up)
        theta -= 30 * np.clip((t - 20) / 0.3, 0, 1)  # back = right
        theta += 30 * np.clip((t - 30) / 10, 0, 1)   # slow drift
    th = np.radians(theta)
    d = np.where((t >= 45) & (t < 50), 0.7 * 14.0, 14.0)  # eye distance (px)
    hx, hy = 300.0, 300.0
    # image coordinates (y down); the anatomical left eye is counter-clockwise of the head direction
    left = np.column_stack([hx - d / 2 * np.sin(th), hy - d / 2 * np.cos(th)])
    right = np.column_stack([hx + d / 2 * np.sin(th), hy + d / 2 * np.cos(th)])
    gut = np.tile([hx - 12.0, hy], (n, 1))
    tail = np.tile([hx - 45.0, hy], (n, 1))
    mel = np.tile([hx - 3.0, hy], (n, 1))
    pts = np.stack([left, right, gut, tail, mel], axis=1) + rng.normal(0, noise_px, (n, 5, 2))
    return PoseData(pts, np.full((n, 5), 0.9), NODES, fps, None, (600, 600))


def test_zigzag_ignores_small_wiggles():
    x = np.r_[np.zeros(10), np.linspace(0, 30, 10), np.full(10, 30) + [0, 4, 0, -4, 0, 4, 0, -4, 0, 0],
              np.linspace(30, 0, 10)]
    piv = zigzag(x, 10.0)
    assert len(piv) == 3
    assert x[piv[1]] >= 29


def test_head_direction_turns_and_tilt():
    pose = still_tadpole_turning_head()
    layout = ArenaLayout(Arena(300, 300, 280), [])
    res = analyze_pose(pose, layout, AnalysisParams(), "head", None)
    df, m = res.frames, res.metrics
    # head direction follows the eyes while the body axis stays put
    assert abs(np.nanmedian(df["head_dir_deg"][(df.time_s > 13) & (df.time_s < 19)]) - 30) < 3
    assert abs(np.nanmedian(df["head_dir_deg"][(df.time_s > 2) & (df.time_s < 9)])) < 3
    # head yaw (relative to the body; its trial median is removed as the anatomical offset) changes by 30
    yaw_turned = np.nanmedian(df["head_yaw_deg"][(df.time_s > 13) & (df.time_s < 19)])
    yaw_straight = np.nanmedian(df["head_yaw_deg"][(df.time_s > 2) & (df.time_s < 9)])
    assert abs(yaw_turned - yaw_straight - 30) < 3
    # exactly the two quick turns count; the slow drift does not
    assert m["n_head_turns"] == 2
    assert m["n_head_scans"] == 2  # the body is stalled throughout
    assert m["head_scan_laterality_index"] == 0
    assert m["frac_head_turns_head_only"] == 1.0
    assert 25 < m["mean_head_scan_deg"] < 35
    # tilted head: eyes 70% of their usual distance apart for 5 of 60 s
    assert abs(m["frac_time_head_tilted"] - 5 / 60) < 0.02
    assert abs(m["median_eye_sep_bl"] * df.attrs["body_length_px"] - 14.0) < 0.5


def test_eye_jitter_is_not_counted_as_head_turns():
    # a still head, eye points jittering by 0.8 px with the eyes 14 px apart (~5 deg per frame)
    pose = still_tadpole_turning_head(noise_px=0.8, turns=False, seed=4)
    res = analyze_pose(pose, ArenaLayout(Arena(300, 300, 280), []), AnalysisParams(), "jit", None)
    assert res.metrics["n_head_turns"] == 0
    assert 0 < res.metrics["qc_head_dir_noise_deg"] < 5


def test_head_turn_table_directions():
    from tadpole_behavior.metrics import head_turn_table

    pose = still_tadpole_turning_head()
    res = analyze_pose(pose, ArenaLayout(Arena(300, 300, 280), []), AnalysisParams(), "head", None)
    tab = head_turn_table(res.frames, AnalysisParams())
    assert list(tab["direction"]) == ["left", "right"]
    assert abs(tab["start_s"].iloc[0] - 10.0) < 0.3 and abs(tab["start_s"].iloc[1] - 20.0) < 0.3
    assert (tab["duration_s"] < 0.5).all()
    assert tab["during_stall"].all() and tab["head_only"].all()
