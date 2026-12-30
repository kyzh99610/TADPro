"""Nothing is measured on another recording than the tracked one: cameras use their file names
again, a piece can be missing, and a saved dish outline can be of another recording."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tadpole_behavior import pipeline, runs, videofind
from tadpole_behavior.arena import Arena, ArenaLayout, Zone, auto_zones, detect_arena
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.io import PoseData


def film(path: Path, n: int, shade: int = 128) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for k in range(n):
        out.write(np.full((48, 64, 3), (shade + k) % 256, np.uint8))
    out.release()
    return path


def track(video: Path, folder: Path, n: int, stored: int | None) -> PoseData:
    source = folder / f"{video.stem}.predictions.slp"
    folder.mkdir(parents=True, exist_ok=True)
    pose = PoseData(np.zeros((n, 2, 2)), np.ones((n, 2)), ["left eye", "right eye"], 30.0, str(video), (48, 64), str(source))
    pose.stored_frames = stored
    return pose


def test_another_recording_with_the_same_name_is_noticed(tmp_path):
    v = film(tmp_path / "card" / "GX010001.MP4", 40)
    pose = track(v, tmp_path / "run", 40, 40)
    runs.record_source(pose.source, v)
    assert pipeline.is_tracked_video(pose, v)
    film(v, 25)  # the next session, recorded over it
    assert not pipeline.is_tracked_video(pose, v)
    film(v, 40, shade=20)  # the same length, other bytes: a copy with other tags has that too
    assert pipeline.is_tracked_video(pose, v)


def test_without_a_stored_length_it_must_be_long_enough(tmp_path):
    v = film(tmp_path / "GX010001.MP4", 40)
    pose = track(v, tmp_path / "run", 33, None)  # the tracking ends where the tadpole was last seen
    assert pipeline.is_tracked_video(pose, v)  # nothing was noted: nothing to go by
    runs.record_source(pose.source, v)
    film(v, 25)
    assert not pipeline.is_tracked_video(pose, v)


@pytest.mark.parametrize("remembered", ["nothing", "the other one"])
def test_the_right_one_is_looked_for_and_else_said(tmp_path, monkeypatch, remembered):
    monkeypatch.setattr(videofind, "MIN_BYTES", 0)  # these films are tiny
    v = film(tmp_path / "card" / "GX010001.MP4", 40)
    pose = track(v, tmp_path / "run", 40, 40)
    runs.record_source(pose.source, v)
    moved = tmp_path / "archive" / "GX010001.MP4"
    moved.parent.mkdir()
    v.rename(moved)
    film(v, 25)
    if remembered == "the other one":  # the next session was analyzed from the same place
        assert videofind.remember(v)
    monkeypatch.setattr(videofind, "places", lambda: [tmp_path / "archive", tmp_path / "card"])
    assert pipeline._the_right_one(pose).samefile(moved)
    moved.unlink()
    videofind._index = videofind._last_scan = None
    with pytest.raises(ValueError, match="another recording than the one this trial was tracked from"):
        pipeline._the_right_one(pose)


def test_a_missing_piece_is_said():
    p = lambda *names: [Path(f"x/{n}.predictions.slp") for n in names]  # noqa: E731
    assert pipeline.missing_pieces(p("GH010045", "GH020045", "GH030045")) is None
    assert pipeline.missing_pieces(p("tad5_LvD_12-1-24")) is None
    middle = pipeline.missing_pieces(p("GH010045", "GH030045"))
    assert "GH020045" in middle and "too early" in middle
    first = pipeline.missing_pieces(p("GH020045"))
    assert "GH010045" in first and "window is wrong" in first


def test_a_tracking_without_a_length_is_filled_up_to_the_video(tmp_path):
    pose = track(tmp_path / "a.mp4", tmp_path, 30, None)
    longer = pose.padded(50)
    assert longer.n_frames == 50 and np.isnan(longer.points[30:]).all() and (longer.points[:30] == 0).all()
    assert pose.padded(10) is pose  # never cut
    assert longer.sliced(10, 20).video_path == pose.video_path


# ---------------------------------------------------------------------------- the dish outline
@pytest.fixture(scope="module")
def dish():
    from tadpole_behavior.synthetic import simulate

    t = simulate(duration_s=5, seed=5, roi="quadrant", assay="green_light")
    return t.background, auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))


def test_a_fitting_outline_is_used_without_a_word(dish):
    bg, lay = dish
    assert pipeline.layout_mismatch(lay, bg, AnalysisParams()) is None


def test_an_outline_of_another_recording_is_noticed(dish, tmp_path):
    bg, lay = dish
    lay.save(tmp_path / "a.arena.yaml")
    other = ArenaLayout.load(tmp_path / "a.arena.yaml")
    other.frame_size = (320, 200)
    assert "it was made on a picture of 320 x 200" in pipeline.layout_mismatch(other, bg, AnalysisParams())
    # the camera was moved: the same dish, a third of a radius further to the left
    moved = ArenaLayout.load(tmp_path / "a.arena.yaml")
    d = moved.arena.r / 3
    moved.arena = Arena(moved.arena.cx - d, moved.arena.cy, moved.arena.r, moved.arena.diameter_mm)
    moved.zones = [Zone(z.name, np.asarray(z.polygon) - [d, 0], rest=z.rest) for z in moved.zones]
    assert pipeline.layout_mismatch(moved, bg, AnalysisParams())


def test_an_empty_list_of_sizes_is_not_used_again(tmp_path):
    import pandas as pd

    from tadpole_behavior import size_video as sv

    f = tmp_path / "t.size_video.csv"
    pd.DataFrame(columns=sv.CACHE_COLUMNS).to_csv(f, index=False)
    assert sv.cached(f, pd.DataFrame({"head_x_px": np.zeros(10)})) is None  # the video could not be read that time
