"""Held-out test frames in merge_training_labels.py (round 2)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import sleap_io as sio

SCRIPTS = Path(__file__).resolve().parents[2] / "tracking" / "scripts"
NODES = ["left eye", "right eye", "gut", "tail mid", "tail end"]
PTS = np.array([[95, 80], [105, 80], [100, 90], [100, 115], [100, 140]], float)


@pytest.fixture(scope="module")
def merge():
    spec = importlib.util.spec_from_file_location("merge_training_labels", SCRIPTS / "merge_training_labels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _project(path: Path, frames: list[int]) -> None:
    skel = sio.Skeleton(nodes=NODES, edges=[("left eye", "gut"), ("right eye", "gut"), ("gut", "tail mid"),
                                            ("tail mid", "tail end")])
    v = sio.Video(filename="C:/videos/tad999_GvL.mp4", open_backend=False)
    lfs = [sio.LabeledFrame(video=v, frame_idx=f, instances=[sio.Instance.from_numpy(PTS, skeleton=skel)])
           for f in frames]
    sio.save_slp(sio.Labels(labeled_frames=lfs, videos=[v], skeletons=[skel]), str(path))


def test_holdout_is_stable_and_about_one_in_n(merge):
    picks = [f for f in range(6000) if merge.is_holdout("D:/x/Tad1.MP4", f, 6)]
    assert 0.12 < len(picks) / 6000 < 0.21
    # only the file name counts (drive letter, folder and case don't), so every round agrees
    assert picks == [f for f in range(6000) if merge.is_holdout("E:/other/tad1.mp4", f, 6)]


def test_merge_holds_out_frames_and_their_neighbours(merge, tmp_path):
    hand = list(range(0, 6000, 100))  # 60 hand frames, 100 apart
    auto = [f + 10 for f in hand] + list(range(50, 6000, 100))  # 10 frames after each, and in between
    _project(tmp_path / "hand.slp", hand)
    _project(tmp_path / "auto.slp", auto)
    out, test = tmp_path / "train.slp", tmp_path / "test.slp"
    assert merge.main(["--corrected", str(tmp_path / "hand.slp"), "--auto", str(tmp_path / "auto.slp"),
                       "--out", str(out), "--min-labels", "10", "--holdout", "4", "--holdout-out", str(test)]) == 0
    held = {lf.frame_idx for lf in sio.load_slp(str(test), open_videos=False).labeled_frames}
    expect = {f for f in hand if merge.is_holdout("tad999_GvL.mp4", f, 4)}
    assert held == expect and 0 < len(held) < len(hand)
    train = {lf.frame_idx for lf in sio.load_slp(str(out), open_videos=False).labeled_frames}
    assert not held & train
    assert set(hand) - held <= train
    # no automatic label next to ANY hand frame, held out or not; the ones in between are used
    assert not {f + 10 for f in hand} & train
    assert set(range(50, 6000, 100)) <= train


def test_no_holdout_by_default(merge, tmp_path):
    _project(tmp_path / "hand.slp", list(range(0, 3000, 100)))
    out = tmp_path / "train.slp"
    assert merge.main(["--corrected", str(tmp_path / "hand.slp"), "--out", str(out), "--min-labels", "10"]) == 0
    assert len(sio.load_slp(str(out), open_videos=False).labeled_frames) == 30
