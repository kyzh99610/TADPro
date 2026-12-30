"""A video moved or renamed after the analysis is found again by itself."""
import json
import os
import shutil

import cv2
import numpy as np
import pytest

from tadpole_behavior import review_book as rb
from tadpole_behavior import videofind as F


def make_video(path, n, seed=0):
    """A small video of n frames of noise (each seed another recording)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for _ in range(n):
        w.write(rng.integers(0, 255, (48, 64, 3), np.uint8))
    w.release()
    return path


@pytest.fixture
def drives(tmp_path, monkeypatch):
    """Two 'drives' (folders) to search, small test videos allowed, and always a new search."""
    d = [tmp_path / "driveE", tmp_path / "driveI"]
    for x in d:
        x.mkdir()
    monkeypatch.setattr(F, "places", lambda: [x for x in d if x.exists()])
    monkeypatch.setattr(F, "volume", lambda p: next(((x.name, f"MyDrive {x.name}") for x in d if x.name in str(p)),
                                                    ("C", "Windows")))
    monkeypatch.setattr(F, "MIN_BYTES", 1)
    monkeypatch.setattr(F, "RESCAN_S", 0)
    monkeypatch.setattr(F, "RESCAN_X", 0)
    return d


def test_moved_and_renamed_video_is_found_by_its_content(drives, tmp_path):
    old = make_video(tmp_path / "joined" / "LabAIVF_1.mp4", 20, seed=1)
    assert F.remember(old, n_frames=20)
    make_video(drives[0] / "a" / "LabAIVF_1.mp4", 25, seed=2)  # same name, another recording
    new = drives[1] / "sessions" / "Dec 18" / "tad 1 (light vs dark).mp4"
    new.parent.mkdir(parents=True)
    shutil.move(old, new)
    assert F.locate_video(old, n_frames=20) == new
    again = drives[0] / "tad1.mp4"  # and moved and renamed a second time, asked for by either old place
    shutil.move(new, again)
    assert F.locate_video(new) == again
    assert F.locate_video(old, n_frames=20) == again


def test_another_recording_with_the_cameras_name_is_never_taken(drives, tmp_path):
    old = make_video(tmp_path / "card" / "GX010001.MP4", 20, seed=1)
    F.remember(old, n_frames=20)
    other = make_video(drives[0] / "GX010001.MP4", 20, seed=2)  # as long, same name: only the content differs
    with open(other, "ab") as f:
        f.write(b"\0" * 3 * F.TAG_BYTES)
    old.unlink()
    assert F.locate_video(old, n_frames=20) is None
    make_video(old, 31, seed=3)  # the card was used again: another recording at the very same place
    with open(old, "ab") as f:
        f.write(b"\0" * 3 * F.TAG_BYTES)
    assert F.locate_video(old, n_frames=20) is None
    assert "not the video that was analyzed" in F.explain_missing(old, 20)


def test_compressed_or_retagged_copy_counts_with_its_name_and_length(drives, tmp_path):
    old = make_video(tmp_path / "tad484_labaIVF_11-5-24.mp4", 20, seed=1)
    F.remember(old, n_frames=20)
    copy = make_video(drives[0] / "tad484_labaIVF_11-5-24.mp4", 20, seed=9)  # other bytes, same name and length
    old.unlink()
    assert F.locate_video(old, n_frames=20) == copy


def test_never_remembered_video_is_found_by_name_and_length(drives, tmp_path):
    old = tmp_path / "old" / "GX010001.MP4"
    make_video(drives[0] / "GX010001.MP4", 12)
    assert F.locate_video(old, n_frames=20) is None
    right = make_video(drives[1] / "GX010001.MP4", 20)
    assert F.locate_video(old, n_frames=20) == right


def test_drive_with_a_new_letter_is_known_again_without_a_search(drives, tmp_path, monkeypatch):
    v = make_video(drives[0] / "IVF" / "tad5.mp4", 20)
    F.remember(v, n_frames=20)
    known = F._recall(v)
    drives[0].rename(tmp_path / "driveX")  # the same drive under another letter
    root = tmp_path / "driveX"
    monkeypatch.setattr(F, "places", lambda: [drives[1], root])
    monkeypatch.setattr(F, "volume", lambda p: ("driveE", "MyDrive") if "driveX" in str(p) else ("driveI", "Red"))
    monkeypatch.setattr(F, "_scan", lambda *a: pytest.fail("searched"))
    # on Windows the part after the letter stays the same; here the 'letter' is the folder of the test drive
    monkeypatch.setattr(F, "_reconnected", lambda k: root / os.path.relpath(k["path"], drives[0]) if k == known else None)
    assert F.locate_video(v, n_frames=20) == root / "IVF" / "tad5.mp4"


def test_drives_are_not_searched_again_for_every_picture(drives, tmp_path, monkeypatch):
    monkeypatch.setattr(F, "RESCAN_S", 60)
    scans, scan = [], F._scan
    monkeypatch.setattr(F, "_scan", lambda r: scans.append(1) or scan(r))
    for _ in range(5):
        assert F.locate_video(tmp_path / "gone.mp4") is None
    assert len(scans) == 1
    drives[1].rmdir()  # a drive went (or came): look again
    assert F.locate_video(tmp_path / "gone.mp4") is None
    assert len(scans) == 2


def test_message_names_the_drive_to_connect(drives, tmp_path):
    v = make_video(drives[0] / "IVF" / "tad5.mp4", 20)
    F.remember(v, n_frames=20)
    v.unlink()
    assert "none of the connected drives" in F.explain_missing(v) and "IVF" in F.explain_missing(v)
    (drives[0] / "IVF").rmdir()
    drives[0].rmdir()
    assert "drive that is not connected now: MyDrive driveE" in F.explain_missing(v)
    assert "none of the connected drives" in F.explain_missing(tmp_path / "never seen.mp4")


def test_learn_remembers_what_is_new_and_reports_what_is_missing(drives, tmp_path):
    a, b = make_video(tmp_path / "a.mp4", 10), tmp_path / "old" / "b.mp4"
    make_video(drives[0] / "b.mp4", 12)  # moved before it was ever remembered
    vids = [(a, 10), (b, 12), (tmp_path / "c.mp4", 9)]
    assert F.learn(vids) == {"known": 0, "new": 2, "missing": [str(tmp_path / "c.mp4")]}
    assert F.learn(vids)["known"] == 2


def test_without_the_memory_the_name_still_works(drives, tmp_path, monkeypatch):
    broken = tmp_path / "broken.sqlite"
    broken.write_text("not a database")
    monkeypatch.setenv("TADPRO_VIDEO_MEMORY", str(broken))
    v = make_video(drives[0] / "tad5.mp4", 20)
    assert F.locate_video(tmp_path / "tad5.mp4", n_frames=20) == v


def results(tmp_path, video, n):
    trial = tmp_path / "run" / "trials" / "LabAIVF_1"
    trial.mkdir(parents=True)
    f = trial / "LabAIVF_1.videos.json"
    f.write_text(json.dumps([{"path": str(video), "n_frames": n, "fps": 30.0}]))
    return f


def test_check_unsure_times_opens_a_video_moved_twice_while_the_app_is_open(drives, tmp_path):
    first = make_video(tmp_path / "joined" / "LabAIVF_1.mp4", 20)
    stored = results(tmp_path, first, 20)
    text = stored.read_text()
    pics = rb.Pictures(tmp_path / "run")
    assert pics.trial_info("LabAIVF_1")[0][0]["path"] == str(first)
    place = first
    for new in (drives[0] / "renamed.mp4", drives[1] / "LabAIVF_1.mp4"):
        shutil.move(place, new)
        place = new
        vids, _ = pics.trial_info("LabAIVF_1")
        assert vids[0]["path"] == str(new)
        img, why = pics.frame(vids, 3)
        pics.close()
        assert img is not None, why
    assert stored.read_text() == text  # the results folder is not changed


def test_video_that_is_nowhere_says_so(drives, tmp_path):
    results(tmp_path, tmp_path / "t.mp4", 20)
    pics = rb.Pictures(tmp_path / "run")
    with pytest.raises(rb.ReviewError) as e:
        pics.play({"Trial": "LabAIVF_1", "video_frame_from": 5})
    assert "t.mp4 is on none of the connected drives" in str(e.value)
    assert pics.frame(pics.trial_info("LabAIVF_1")[0], 3)[0] is None
