"""The movement measures: the tail beat, swim starts (only those seen), pauses,
head turns (only those that last), and the quarter of the dish of frames that were filled in."""
import numpy as np
import pandas as pd
import pytest
from test_head import still_tadpole_turning_head
from test_measure_bouts import REST, ROI, _frames

from tadpole_behavior.arena import Arena, ArenaLayout
from tadpole_behavior.config import AnalysisParams, with_old_measures
from tadpole_behavior.metrics import swim_episode_table, tail_beat_hz
from tadpole_behavior.pipeline import analyze_pose
from tadpole_behavior.preference import _place_known


# ---------------------------------------------------------------------------- how often the tail beats
def beating(hz, fps, seconds, amp=15.0, seed=0, phase=0.3):
    """A body bend that swings at hz, on top of slow turns and the points' jitter."""
    t = np.arange(int(seconds * fps)) / fps
    return (amp * np.sin(2 * np.pi * hz * t + phase) + 25 * np.sin(2 * np.pi * 0.4 * t)
            + np.random.default_rng(seed).normal(0, 3, len(t)))


@pytest.mark.parametrize("fps", [60, 59.94, 30])
def test_the_tail_beat_is_found_at_the_lab_s_frame_rates(fps):
    bends = [beating(10.5, fps, s, seed=k, phase=k) for k, s in enumerate((3, 1.2, 4, 0.5, 5))]
    assert tail_beat_hz(bends, fps) == pytest.approx(10.5, abs=0.5)


def test_no_tail_beat_is_made_up():
    fps = 60
    slow = [25 * np.sin(2 * np.pi * 0.5 * np.arange(900) / fps) + np.random.default_rng(1).normal(0, 0.3, 900)]
    assert np.isnan(tail_beat_hz(slow, fps))  # slow turns only
    assert np.isnan(tail_beat_hz([np.random.default_rng(2).normal(0, 3, 3600)], fps))  # jitter only
    assert np.isnan(tail_beat_hz([beating(10, fps, 4)], fps))  # too little swimming to tell
    assert np.isnan(tail_beat_hz([beating(10, fps, 0.8, seed=k) for k in range(30)], fps))  # no stretch of 1 s


# ---------------------------------------------------------------------------- swim starts and pauses
def episodes(state: str, params=None, rest=None):
    """'.' still, 's' swimming, '?' not seen; 1 s each at 10 frames per second."""
    each = np.repeat(list(state), 10)
    n = len(each)
    df = _frames([ROI] * n)
    swim, seen = each == "s", each != "?"
    df["speed_bl_s"] = np.where(seen, np.where(swim, 3.0, 0.0), np.nan)
    df["swimming"], df["bend_deg"] = swim, 0.0
    if rest is not None:
        df["rest_unseen"] = np.repeat([c == "r" for c in rest], 10)
    return swim_episode_table(df, params or AnalysisParams())


def test_a_swim_first_seen_under_way_is_not_a_start():
    t = episodes("s..ss?ss..ss")
    assert t["start_seen"].tolist() == [False, True, False, True]  # at 1:00, after rest, back in view, after rest
    assert t["pause_to_next_s"].iloc[0] == 2.0 and np.isnan(t["pause_to_next_s"].iloc[1]) and t["pause_to_next_s"].iloc[2] == 2.0
    old = episodes("s..ss?ss..ss", with_old_measures())
    assert old["pause_to_next_s"].iloc[1] == 1.0  # before, the second out of sight counted as a pause


def test_a_start_after_resting_unseen_is_seen():
    t = episodes("ss??ss", rest="..rr..")
    assert t["start_seen"].tolist() == [False, True] and t["pause_to_next_s"].iloc[0] == 2.0


# ---------------------------------------------------------------------------- head turns
def head_metrics(change):
    pose = still_tadpole_turning_head()
    change(pose.points, pose.fps)
    return analyze_pose(pose, ArenaLayout(Arena(300, 300, 280), []), AnalysisParams(), "head", None)


def turn_eyes(points, a, b, deg):
    """Turn both eye points by deg around their middle in frames a..b-1."""
    mid = points[a:b, :2].mean(axis=1, keepdims=True)
    r = np.radians(deg)
    points[a:b, :2] = mid + (points[a:b, :2] - mid) @ np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])


def test_eyes_that_jump_there_and_back_are_no_head_turn():
    def jump(points, fps):
        for s in (3.0, 5.0, 7.0):  # each there and back within a tenth of a second
            turn_eyes(points, int(s * fps), int(s * fps) + 3, 40)

    assert head_metrics(jump).metrics["n_head_turns"] == 2  # still the two turns that last
    pose = still_tadpole_turning_head()
    jump(pose.points, pose.fps)  # the same with the old measures: each jump was two "head turns"
    old = analyze_pose(pose, ArenaLayout(Arena(300, 300, 280), []), with_old_measures(), "head", None)
    assert old.metrics["n_head_turns"] > 2


def test_a_head_cannot_point_sideways():
    def swap(points, fps):
        turn_eyes(points, int(25 * fps), int(27 * fps), 120)

    r = head_metrics(swap)
    t = r.frames["time_s"]
    assert r.frames.loc[(t > 25.2) & (t < 26.8), "head_dir_deg"].isna().all()
    assert r.metrics["n_head_turns"] == 2


# ---------------------------------------------------------------------------- the quarter of filled frames
def test_filled_frames_get_the_quarter_they_are_in():
    z = np.array([ROI] * 6 + [REST] * 9 + [""] * 2, dtype=object)
    #            in the ROI, not seen for 2 | outside: quarter 1, not seen, 1 again, not seen, 3 | no zone at all
    q = np.array([2, 2, -1, -1, 2, 2, 1, 1, -1, 1, 1, -1, -1, 3, 3, -1, -1])
    got = _place_known(q, z, ROI, 2, None)
    assert got.tolist() == [2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, -1, -1, 3, 3, -1, -1]
    rest = np.zeros(len(q), bool)
    rest[11:13] = True  # it rested there unseen: where it was last seen
    assert _place_known(q, z, ROI, 2, rest).tolist()[11:13] == [1, 1]
    assert q[2] == -1  # the table given is not changed
