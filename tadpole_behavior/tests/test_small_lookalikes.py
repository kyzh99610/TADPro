"""Detections far too small to be the tadpole (lookalike.small_look_alikes; drifting water
bubbles), and trials named for their tadpole from the video folder (pipeline.names_from_folders)."""
import json

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior import lookalike as L
from tadpole_behavior.config import AnalysisParams

FPS, BL = 30.0, 40.0


def _trial(enter_jump=True, small_len=True, score=0.45):
    """40 s. The tadpole swims along y = 400 (normal size, confident) for 0-15 s and 25-40 s; in 15-25 s the track
    sits on a speck at (300, 300), 5 BL or more away: a third of the tadpole's size, low confidence, still. The track
    gets there by a jump in one frame (enter_jump) or the tadpole swims there in 1 s (not a jump)."""
    n = int(40 * FPS)
    t = np.arange(n) / FPS
    hx, hy = 50 + 4 * t, np.full(n, 100.0)
    eye, gut, tail, sc = np.ones(n), np.ones(n), np.ones(n), np.full(n, 0.85)
    on = (t >= 15) & (t < 25)
    hx[on], hy[on] = 300.0 + np.sin(t[on]), 300.0
    eye[on], gut[on], tail[on], sc[on] = 0.3, 0.3 if small_len else 1.0, 0.45 if small_len else 0.95, score
    if not enter_jump:  # swims there over the second before
        sw = (t >= 14) & (t < 15)
        k = (t[sw] - 14)
        hx[sw], hy[sw] = (50 + 4 * 14) + k * (300 - 106), 100 + k * 200
    df = pd.DataFrame({"frame": np.arange(n), "valid": True, "interpolated": False, "head_x_px": hx,
                       "head_y_px": hy, "eye_sep_rel": eye, "head_len_rel": gut, "body_path_rel": tail,
                       "mean_score": sc})
    df.attrs.update(fps=FPS, body_length_px=BL)
    return df, on


def test_a_speck_reached_by_a_jump_is_not_the_tadpole():
    df, on = _trial()
    log = []
    found = L.small_look_alikes(df, AnalysisParams(), log=log)
    assert len(found) == 1 and found[0]["small"] and found[0]["island"]
    assert np.array_equal(found[0]["mask"], on)
    assert "far too small" in found[0]["reasons"][0] and "jump" in found[0]["reasons"][0]
    assert sum(x["look_alike"] for x in log) == 1
    # frames another check already took are not looked at again
    assert L.small_look_alikes(df, AnalysisParams(), taken=on) == []


def test_the_tadpole_itself_is_kept():
    # swum to, not jumped to: the tadpole seen small (side-on, in the rim) is still the tadpole
    assert L.small_look_alikes(_trial(enter_jump=False)[0], AnalysisParams()) == []
    # confident detections are kept
    assert L.small_look_alikes(_trial(score=0.8)[0], AnalysisParams()) == []
    # small eye distance but a normal length: the tadpole tilted, not a speck
    assert L.small_look_alikes(_trial(small_len=False)[0], AnalysisParams()) == []


def test_folder_tadpole_numbers():
    from tadpole_behavior.joining import folder_tadpoles

    assert folder_tadpoles("LabA-IVF_537-540_GvL_12-18-24") == (537, 540)
    assert folder_tadpoles("LabA-IVF_533-#_GvL_12-18-24") == (533, None)
    assert folder_tadpoles("PreFLX_5-18-24") is None
    assert folder_tadpoles("12-18-24 GvL") is None


def test_gopro_trials_named_from_the_folder(tmp_path):
    from tadpole_behavior.database import factors_from_name
    from tadpole_behavior.pipeline import group_trials, names_from_folders

    vids = tmp_path / "LabA-IVF_533-#_GvL_12-18-24"
    vids.mkdir()
    for v in ("GH012165", "GH022165", "GH012166", "GH022166", "GH012167", "GH022167", "GH012168", "GH022168"):
        (vids / f"{v}.MP4").write_bytes(b"")
    trk = tmp_path / "tracking"
    trk.mkdir()
    files = []
    for v in ("GH012165", "GH022165", "GH012167", "GH012168"):  # 2166 not tracked: the numbers still follow the camera
        f = trk / f"{v}.predictions.slp"
        f.write_bytes(b"")
        (trk / f"{v}.predictions.slp.source.json").write_text(json.dumps({"path": str(vids / f"{v}.MP4")}))
        files.append(f)
    trials, camera_of = names_from_folders(group_trials(files))
    assert [n for n, _ in trials] == ["LabAIVF_533_GvL_12-18-24", "LabAIVF_535_GvL_12-18-24",
                                      "LabAIVF_536_GvL_12-18-24"]
    assert camera_of["LabAIVF_533_GvL_12-18-24"] == "GH2165" and len(trials[0][1]) == 2
    f = factors_from_name("LabAIVF_533_GvL_12-18-24")
    assert (f["tadpole"], f["mating"], f["recorded"]) == ("533", "IVF", "2024-12-18")
    # the names are kept with the tracking: still the same once the videos have moved
    for v in vids.iterdir():
        v.unlink()
    vids.rmdir()
    assert [n for n, _ in names_from_folders(group_trials(files))[0]] == [n for n, _ in trials]
    # a folder whose name gives no tadpole numbers leaves the camera's names
    other = tmp_path / "GvL 12-18-24"
    other.mkdir()
    (other / "GH012170.MP4").write_bytes(b"")
    g = trk / "GH012170.predictions.slp"
    g.write_bytes(b"")
    (trk / "GH012170.predictions.slp.source.json").write_text(json.dumps({"path": str(other / "GH012170.MP4")}))
    assert names_from_folders(group_trials([g]))[0][0][0] == "GH2170"


@pytest.mark.parametrize("folder,names", [
    # 7 recordings for 6 tadpoles: 2184, a single piece, was cut short
    ("LabA-IVF549-554_LvD_12-22-24", ["549", "550", "551", "GH2184", "552", "553", "554"]),
    # 7 for 7: 2184 is tadpole 552, its second piece is lost
    ("LabA-IVF549-555_LvD_12-22-24", ["549", "550", "551", "552", "553", "554", "555"]),
    # an open end cannot tell: the single piece keeps the camera's name, the numbers follow the camera's
    ("LabA-IVF549-#_LvD_12-22-24", ["549", "550", "551", "GH2184", "553", "554", "555"]),
])
def test_a_single_piece_is_named_only_when_it_must_be_a_tadpole(tmp_path, folder, names):
    from tadpole_behavior.pipeline import group_trials, names_from_folders

    vids, trk = tmp_path / folder, tmp_path / "tracking"
    vids.mkdir()
    trk.mkdir()
    files = []
    for k in range(2181, 2188):
        for piece in (1,) if k == 2184 else (1, 2):
            v = vids / f"GH0{piece}{k}.MP4"
            v.write_bytes(b"")
            files.append(trk / f"{v.stem}.predictions.slp")
            files[-1].write_bytes(b"")
            (trk / f"{v.stem}.predictions.slp.source.json").write_text(json.dumps({"path": str(v)}))
    said = []
    trials, _ = names_from_folders(group_trials(files), said.append)
    assert [n for n, _ in trials] == [n if n.startswith("GH") else f"LabAIVF_{n}_LvD_12-22-24" for n in names]
    asked = any("whiteboard" in s for s in said)  # a person is asked to check the whiteboards only with an open end
    assert asked == folder.startswith("LabA-IVF549-#")


def _jump_trial(kind="jump", burst_s=0.1, drift_bl=0.0):
    """30 s, the tadpole swimming along y = 400 except while unseen 10.5-12 s. A burst at (300, 300), 5 BL or more
    away, at 10.4 s: reached by a jump from the tadpole in the next frame (kind "jump") or with the tadpole unseen
    0.5 s before it too (kind "island"); it lasts burst_s and drifts drift_bl body lengths."""
    n = int(30 * FPS)
    t = np.arange(n) / FPS
    hx, hy = 50 + 4 * t, np.full(n, 100.0)
    valid = np.ones(n, bool)
    a = int(10.4 * FPS)
    b = a + max(1, int(round(burst_s * FPS)))
    valid[b:int(12 * FPS)] = False
    if kind == "island":
        valid[int(9.9 * FPS):a] = False
    hx[a:b] = 300 + np.linspace(0, drift_bl * BL, b - a)
    hy[a:b] = 300.0
    hx[~valid], hy[~valid] = np.nan, np.nan
    df = pd.DataFrame({"frame": np.arange(n), "valid": valid, "raw_valid": valid, "interpolated": False,
                       "head_x_px": hx, "head_y_px": hy})
    df.attrs.update(fps=FPS, body_length_px=BL)
    burst = np.zeros(n, bool)
    burst[a:b] = True
    return df, burst


def test_a_short_burst_jumped_to_is_a_mark():
    df, burst = _jump_trial()
    log = []
    found = L.jump_look_alikes(df, AnalysisParams(), log=log)
    assert len(found) == 1 and found[0]["jumped"] and found[0]["island"]
    assert np.array_equal(found[0]["mask"], burst)
    assert log[0]["came_by_jump"] and not log[0]["left_by_jump"] and log[0]["look_alike"]


def test_jump_rule_leaves_the_tadpole_alone():
    p = AnalysisParams()
    # out of nowhere (unseen before and after): the tadpole poking into the light; the islands' video check's
    assert L.jump_look_alikes(_jump_trial(kind="island")[0], p) == []
    # longer than 0.5 s, or moving: kept
    assert L.jump_look_alikes(_jump_trial(burst_s=0.8)[0], p) == []
    assert L.jump_look_alikes(_jump_trial(drift_bl=2.0)[0], p) == []
    # the swimming track itself never jumps
    df, _ = _jump_trial()
    df.loc[df.index[int(10.4 * FPS):int(10.5 * FPS)], ["head_x_px", "head_y_px"]] = np.nan
    assert L.jump_look_alikes(df, p) == []


def test_second_detection_inside_the_dish_replaces_one_outside():
    """Tracked with two per frame: where the stronger detection is outside the dish and the second inside it,
    they swap (preprocess.second_inside_dish); elsewhere nothing changes."""
    from tadpole_behavior.arena import Arena
    from tadpole_behavior.io import PoseData
    from tadpole_behavior.preprocess import second_inside_dish

    n, k = 100, 5
    names = ["left eye", "right eye", "gut", "tail mid", "tail end"]
    shape = np.array([[0, 0], [6, 0], [3, 15], [3, 30], [3, 45]], float)
    inside = np.tile(shape + [500, 500], (n, 1, 1))
    outside = np.tile(shape + [1300, 500], (n, 1, 1))  # far outside a dish of radius 300 px
    main, alt = inside.copy(), outside.copy()
    main[20:40], alt[20:40] = outside[20:40], inside[20:40]  # the object beside the dish wins these frames
    alt[60:] = np.nan
    ones = np.ones((n, k))
    pose = PoseData(points=main, scores=ones, node_names=names, fps=FPS, instance_scores=np.full(n, 0.9),
                    alt_points=alt, alt_scores=ones.copy(), alt_instance_scores=np.full(n, 0.6))
    arena = Arena(cx=500, cy=500, r=300)
    p = AnalysisParams()
    new, swap = second_inside_dish(pose, p, arena)
    assert swap.sum() == 20 and swap[20:40].all()
    assert np.allclose(new.points[20:40], inside[20:40]) and np.allclose(new.alt_points[20:40], outside[20:40])
    assert np.allclose(new.instance_scores[20:40], 0.6) and np.allclose(new.points[:20], inside[:20])
    p.cleaning.second_inside_dish = False
    assert not second_inside_dish(pose, p, arena)[1].any()


def test_size_video_frames_pick_with_array_attrs():
    """The frames picked for the body-length measure on the video are joined with pd.concat, which compares the
    frames' attrs; the analysis keeps arrays there (look-alike masks), so candidates() drops them."""
    from tadpole_behavior import size_video as sv

    n = 400
    df = pd.DataFrame({"valid": True, "raw_valid": True, "interpolated": False, "mean_score": 0.95,
                       "speed_bl_s": np.r_[np.zeros(200), np.full(200, 1.0)], "dist_wall_bl": 3.0, "zone": "light",
                       "straddle": False, "head_x_px": 1.0, "body_x_px": 1.0, "tail_x_px": 1.0})
    df.attrs["held_spots"] = [{"mask": np.zeros(n, bool)}, {"mask": np.ones(n, bool)}]
    c = sv.candidates(df, ["light"], np.full(n, 9.0))
    assert len(c) == n and c.attrs == {}
    assert len(sv.pick_tiers(c, 20)) > 0
