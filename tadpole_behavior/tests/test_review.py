"""Times to check (uncertain stretches) and a person's decisions on them."""

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior.arena import ZONE_MARGIN, Arena, ArenaLayout, Zone, sector_polygon
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.review import (KIND_TEXT, apply_decisions, outside_zone, parse_decision, read_review,
                                     uncertain_times, write_review)

C, R, BL, FPS = 1000.0, 500.0, 50.0, 10.0


def quadrant_layout() -> ArenaLayout:
    a = Arena(C, C, R)
    light = Zone("light", sector_polygon(a, 90, 180))  # lower-left quadrant of the image
    return ArenaLayout(a, [light, Zone("dark", a.polygon(scale=ZONE_MARGIN), rest=True)])


def frame_table() -> tuple[pd.DataFrame, np.ndarray]:
    """200 frames (20 s at 10 fps), window starting at video time 60 s:
    0-49 dark, far from the border | 50-59 lost (zone ''), dark before / light after |
    60-99 light, deep inside | 100-114 bridged gap at the border (light both sides) |
    115-139 light, straddling the border | 140-199 light."""
    n = 200
    z = np.array(["dark"] * 50 + [""] * 10 + ["light"] * 140, dtype=object)
    x = np.full(n, C - 250.0)
    y = np.full(n, C + 250.0)  # deep in the lower-left quadrant
    x[:50], y[:50] = C + 250, C - 250  # upper right: dark
    bridged = np.zeros(n, bool)
    bridged[100:115] = True
    x[95:140], y[95:140] = C - 250, C + 5  # just below the 9 o'clock border (y = C)
    strad = np.zeros(n, bool)
    strad[115:140] = True
    xy = np.column_stack([x, y]).astype(float)
    xy[50:60] = np.nan
    xy[100:115] = np.nan
    df = pd.DataFrame({"frame": np.arange(n), "zone": z, "zone_bridged": bridged, "straddle": strad,
                       "x_px": xy[:, 0], "y_px": xy[:, 1], "zone_pt_x_px": xy[:, 0], "zone_pt_y_px": xy[:, 1]})
    df.attrs.update(fps=FPS, body_length_px=BL, window_start_s=60.0)
    return df, z.astype(str)


def test_parse_decision():
    assert parse_decision("in the ROI") == "roi" and parse_decision("  Outside the roi ") == "out"
    assert parse_decision("leave out") == "drop" and parse_decision("") is None and parse_decision(np.nan) is None
    assert parse_decision("in the dark") == "out" and parse_decision("in") == "roi"
    with pytest.raises(ValueError):
        parse_decision("maybe")


def test_uncertain_times_lists_each_kind_with_video_times():
    df, z = frame_table()
    t = uncertain_times(df, quadrant_layout(), AnalysisParams(), z)
    kinds = list(t["kind"])
    assert kinds == ["lost", "gap_at_edge", "on_edge"], t
    lost = t.iloc[0]
    assert lost["video_from"] == "1:05.0" and lost["video_to"] == "1:06.0" and lost["seconds"] == 1.0
    assert lost["video_frame_from"] == 650 and lost["video_frame_to"] == 660  # 60 s * 10 fps + 50
    assert "changed zone" in lost["details"] and lost["counted_as"] == "left out of the ROI share"
    # where it was last seen before / first seen after (for zooming in)
    assert (lost["x_before"], lost["y_before"]) == (C + 250, C - 250)
    assert (lost["x_after"], lost["y_after"]) == (C - 250, C + 250)
    assert t.iloc[1]["seconds"] == 1.5 and t.iloc[1]["what"] == KIND_TEXT["gap_at_edge"]
    assert t.iloc[2]["seconds"] == 2.5 and "100%" in t.iloc[2]["counted_as"]


def test_short_and_far_from_border_stretches_are_not_listed():
    df, z = frame_table()
    df.loc[100:114, ["zone_pt_x_px", "zone_pt_y_px"]] = np.nan
    df.loc[[99, 115], "zone_pt_y_px"] = C + 300  # gap ends far from the border -> not listed
    df["straddle"] = False
    z2 = z.copy()
    z2[50:60] = "dark"
    z2[55:58] = ""  # 0.3 s lost: too short
    t = uncertain_times(df, quadrant_layout(), AnalysisParams(), z2)
    assert len(t) == 0, t


def test_out_of_sight_after_lying_at_the_edge_is_listed():
    """Light/dark: still at the edge for 12 s, then 40 s out of sight (counted dark) -> listed;
    the same gap after swimming at the edge is not."""
    n = 700  # 70 s at 10 fps
    z = np.array(["light"] * 120 + ["dark"] * 400 + ["light"] * 180, dtype=object)
    x, y = np.full(n, C - 250.0), np.full(n, C + 5.0)  # at the 9 o'clock border
    inferred = np.zeros(n, bool)
    inferred[120:520] = True
    speed = np.full(n, 0.05)  # still
    df = pd.DataFrame({"frame": np.arange(n), "zone": z, "zone_inferred": inferred, "speed_bl_s": speed,
                       "x_px": x, "y_px": y, "zone_pt_x_px": x, "zone_pt_y_px": y})
    df.loc[120:519, ["x_px", "y_px", "zone_pt_x_px", "zone_pt_y_px", "speed_bl_s"]] = np.nan
    df.attrs.update(fps=FPS, body_length_px=BL, window_start_s=60.0)
    t = uncertain_times(df, quadrant_layout(), AnalysisParams(), z.astype(str))
    assert list(t["kind"]) == ["slipped_at_edge"], t
    assert t.iloc[0]["seconds"] == 40.0 and t.iloc[0]["counted_as"] == "in 'dark'"
    assert t.iloc[0]["video_from"] == "1:12.0"
    df.loc[:119, "speed_bl_s"] = 2.0  # swam into the dark
    assert len(uncertain_times(df, quadrant_layout(), AnalysisParams(), z.astype(str))) == 0


def test_apply_decisions_uses_video_frames():
    df, z = frame_table()
    lay, p = quadrant_layout(), AnalysisParams()
    p.zones.hidden_zone = "dark"
    assert outside_zone(lay, p) == "dark"
    dec = [{"video_frame_from": 650, "video_frame_to": 660, "code": "roi"},
           {"video_frame_from": 700, "video_frame_to": 710, "code": "drop"},
           {"video_frame_from": 5000, "video_frame_to": 5010, "code": "out"}]  # outside the window
    out, info = apply_decisions(df.copy(), dec, lay, p)
    assert (out["zone"].iloc[50:60] == "light").all() and (out["zone"].iloc[100:110] == "").all()
    assert info == {"n": 2, "seconds": 2.0, "skipped": 1}
    assert out["zone_by_person"].sum() == 20


def test_review_workbook_keeps_decisions(tmp_path):
    df, z = frame_table()
    t = uncertain_times(df, quadrant_layout(), AnalysisParams(), z)
    t.insert(0, "trial", "T1")
    p = tmp_path / "times_to_check.xlsx"
    write_review(t, p)
    import openpyxl

    wb = openpyxl.load_workbook(p)
    ws = wb["Times to check"]
    head = [c.value for c in ws[1]]
    ws.cell(row=2, column=head.index("Your decision") + 1, value="in the ROI")
    ws.cell(row=3, column=head.index("Your decision") + 1, value="nonsense")
    ws.cell(row=4, column=head.index("Your note") + 1, value="looked at it")
    wb.save(p)
    logs = []
    tab, dec = read_review(p, log=logs.append)
    assert dec == {"T1": [{"video_frame_from": 650, "video_frame_to": 660, "code": "roi"}]}
    assert any("not understood" in s for s in logs)
    # rewriting (a new analysis) keeps the decision and the note; a decided stretch that is no longer
    # listed is kept too
    write_review(t.iloc[1:], p, previous=tab)
    tab2, dec2 = read_review(p)
    assert dec2 == dec
    assert "looked at it" in set(tab2["note"].dropna())
    assert len(tab2) == 3


def _stuck_frames(n_s=900, fps=30.0, spot=(100.0, 500.0), at_spot=None, wall=-0.1, score=0.85, bend=4.0):
    """A synthetic trial: the head wanders, except in the frames `at_spot`, where it sits at `spot`."""
    n = int(n_s * fps)
    rng = np.random.default_rng(0)
    hx = 500 + 150 * np.sin(np.arange(n) / 97.0) + rng.normal(0, 2, n)
    hy = 500 + 150 * np.cos(np.arange(n) / 61.0) + rng.normal(0, 2, n)
    sc = np.full(n, 0.85)
    bd = np.full(n, 3.0)
    wl = np.full(n, 1.0)
    if at_spot is not None:
        hx[at_spot] = spot[0] + rng.normal(0, 1, at_spot.sum())
        hy[at_spot] = spot[1] + rng.normal(0, 1, at_spot.sum())
        sc[at_spot], bd[at_spot], wl[at_spot] = score, bend, wall
    df = pd.DataFrame({"head_x_px": hx, "head_y_px": hy, "mean_score": sc, "bend_deg": bd, "eye_sep_rel": 1.0,
                       "dist_wall_bl": wl})
    df.attrs.update(fps=fps, body_length_px=40.0)
    return df


def test_tracking_held_on_one_spot_is_found():
    """A mark on the rim holding the track: beyond the wall / low confidence and bent / returned to again and
    again; a tadpole resting at the wall for minutes (normal shape, few arrivals) is not flagged."""
    from tadpole_behavior.review import stuck_spots

    fps, n = 30.0, 27000
    long_rest = np.zeros(n, bool)
    long_rest[3000:9000] = True  # 200 s resting in one place, arrived at once
    assert stuck_spots(_stuck_frames(at_spot=long_rest)) == []
    beyond = stuck_spots(_stuck_frames(at_spot=long_rest, wall=-0.9))
    assert len(beyond) == 1 and "beyond the dish wall" in beyond[0]["reasons"][0] and beyond[0]["seconds"] == 200
    bent = stuck_spots(_stuck_frames(at_spot=long_rest, score=0.4, bend=120))
    assert len(bent) == 1 and "bent 120 deg" in bent[0]["reasons"][0]
    flicker = np.zeros(n, bool)
    for k in range(150):  # 150 returns of 1 s each: the mark picked up whenever the tadpole is out of sight
        flicker[k * 170: k * 170 + 30] = True
    many = stuck_spots(_stuck_frames(at_spot=flicker))
    assert len(many) == 1 and many[0]["returns"] >= 100 and "came back to this exact spot" in many[0]["reasons"][0]
    few = flicker.copy()
    few[60 * 170:] = False  # 60 returns, 60 s: below both limits
    assert stuck_spots(_stuck_frames(at_spot=few)) == []


def test_look_alike_marked_by_hand_is_not_the_tadpole():
    """A speck on the rim that held the track for minutes looks like a tadpole resting there (stuck_spots keeps
    it); marked by hand in the layout (look_alikes), its frames are the mark. The layout keeps the marks."""
    from tadpole_behavior.review import hand_marked_spots, stuck_spots

    n = 27000
    rest = np.zeros(n, bool)
    rest[6000:27000] = True  # 700 s at the speck
    df = _stuck_frames(at_spot=rest, spot=(516.0, 628.0))
    assert stuck_spots(df) == []
    marks = [{"x": 516.5, "y": 628.3, "r_px": 15.0, "note": "speck on the rim"}]
    spots = hand_marked_spots(df, marks)
    # all 700 s at the speck, plus the moments the wandering tadpole itself passes over it
    assert len(spots) == 1 and 700.0 <= spots[0]["seconds"] < 703.0 and spots[0]["mask"][rest].all()
    assert spots[0]["mask"][~rest].mean() < 0.01 and "speck" in spots[0]["reasons"][0]
    assert hand_marked_spots(df, []) == [] and hand_marked_spots(df, [{"x": 0.0, "y": 0.0, "r_px": 5.0}]) == []
    lay = quadrant_layout()
    lay.look_alikes = marks
    back = ArenaLayout.from_dict(lay.to_dict())
    assert back.look_alikes == [{"x": 516.5, "y": 628.3, "r_px": 15.0, "note": "speck on the rim"}]
    assert "look_alikes" not in quadrant_layout().to_dict()


def test_a_mark_found_twice_is_listed_once():
    """The computer's own rule and a mark written into the layout can both catch the same stretch: it is listed
    once, and the unsure seconds count every moment once, also when it is listed for two reasons."""
    from tadpole_behavior.review import seconds_listed

    df, z = frame_table()
    at = np.zeros(200, bool)
    at[140:195] = True  # 5.5 s at the mark
    spot = {"x": 500.0, "y": 600.0, "seconds": 5.5, "share": 0.3, "mask": at}
    later = np.zeros(200, bool)
    later[100:160] = True  # another mark, at the same time for 2 s, and during two other unsure stretches (4 s)
    df.attrs["held_spots"] = [{**spot, "reasons": ["the track came back to this exact spot 9 times"]},
                              {**spot, "reasons": ["marked by hand in the layout as a look-alike"]}]
    t = uncertain_times(df, quadrant_layout(), AnalysisParams(), z)
    assert list(t["kind"]).count("stuck") == 1 and "9 times" in t[t["kind"] == "stuck"].iloc[0]["details"]
    assert seconds_listed(t, FPS) == pytest.approx(t["seconds"].sum())
    df.attrs["held_spots"][1]["mask"] = later  # not the same stretch: both are listed, the seconds count once
    t = uncertain_times(df, quadrant_layout(), AnalysisParams(), z)
    assert list(t["kind"]).count("stuck") == 2
    assert seconds_listed(t, FPS) == pytest.approx(t["seconds"].sum() - 6.0) == pytest.approx(10.5)
    assert seconds_listed(t.iloc[:0], FPS) == 0
