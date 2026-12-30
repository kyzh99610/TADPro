"""ROI-preference behaviours: pass-through vs turned-back visits, turn-backs / U-turns at the
stimulus border, quick re-entries, and stalls in the ROI, on a hand-built path where every
event is known."""

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior.arena import ZONE_MARGIN, Arena, ArenaLayout, Zone, nearest_border, sector_polygon, stimulus_borders
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.events import detect_stalls
from tadpole_behavior.metrics import border_approach_table, roi_metrics, roi_visit_table, visit_table

C, R, BL, FPS = 1000.0, 500.0, 50.0, 10.0


def quadrant_layout() -> ArenaLayout:
    a = Arena(C, C, R)
    light = Zone("light", sector_polygon(a, 90, 180))  # lower-left quadrant of the image
    return ArenaLayout(a, [light, Zone("dark", a.polygon(scale=ZONE_MARGIN), rest=True)])


def test_video_clock_rounds_before_splitting_minutes():
    from tadpole_behavior.metrics import video_clock
    assert video_clock(119.97) == "2:00.0" and video_clock(61.84) == "1:01.8" and video_clock(np.nan) == ""


def test_stimulus_borders_of_a_quadrant():
    lay = quadrant_layout()
    borders = stimulus_borders(lay.zones[0], lay.arena)
    assert sorted(b[2] for b in borders) == ["6 o'clock", "9 o'clock"]
    idx, dist = nearest_border(np.array([[C - 200, C + 10], [C - 10, C + 200], [np.nan, np.nan]]), borders)
    assert borders[idx[0]][2] == "9 o'clock" and dist[0] == pytest.approx(10, abs=0.5)
    assert borders[idx[1]][2] == "6 o'clock" and dist[1] == pytest.approx(10, abs=0.5)
    assert idx[2] == -1 and np.isnan(dist[2])


# (x, y) relative to the dish centre (image coords: y down) and seconds to get there
PATH = [
    ((150, 350), 0),
    ((-350, 150), 5),   # dark -> light across the 6 o'clock border
    ((-350, -150), 3),  # ...and out across the 9 o'clock border: visit 1 = pass-through
    ((-300, -350), 3),  # wander in the dark (9 s outside in all)
    ((-350, -150), 3),
    ((-250, 250), 4),   # back in across 9 o'clock (visit 2)
    ((-15, 250), 3),    # swim up to the 6 o'clock border...
    ((-250, 250), 3),   # ...and turn back: a U-turn inside the ROI
    ((-250, -150), 4),  # out across 9 o'clock again: visit 2 = turned back
    ((-250, 150), 3),   # straight back in (3 s outside): quick re-entry, same border (visit 3)
    ((-250, 150), 3),   # stall for 3 s, away from the border
    ((150, 150), 5),    # out across 6 o'clock: visit 3 = pass-through
    ((15, 150), 3),     # from the dark: up to the border...
    ((200, 150), 3),    # ...and turn away (a U-turn outside the ROI)
]


def path_frames(layout: ArenaLayout, hidden: bool = False, path=PATH) -> pd.DataFrame:
    pts = [np.array(path[0][0], float)]
    for (xy, dur) in path[1:]:
        k = int(round(dur * FPS))
        pts += list(np.linspace(pts[-1], np.array(xy, float), k + 1)[1:])
    p = np.array(pts) + C
    v = np.gradient(p, axis=0) * FPS
    speed = np.linalg.norm(v, axis=1) / BL
    heading = np.where(speed > 0.01, np.degrees(np.arctan2(-v[:, 1], v[:, 0])), np.nan)
    zone = layout.assign(p)
    df = pd.DataFrame({
        "x_px": p[:, 0], "y_px": p[:, 1], "zone_pt_x_px": p[:, 0], "zone_pt_y_px": p[:, 1], "zone": zone,
        "heading_deg": heading, "speed_bl_s": speed, "stalled": detect_stalls(speed, FPS, 0.25, 1.0),
        "swimming": speed > 1,
        "in_edge": False, "valid": True,
    })
    if hidden:  # light/dark: nothing is seen over the dark
        dark = df["zone"] == "dark"
        df.loc[dark, ["x_px", "y_px", "zone_pt_x_px", "zone_pt_y_px", "heading_deg", "speed_bl_s"]] = np.nan
        df.loc[dark, ["valid", "stalled", "swimming"]] = False
    df.attrs.update(fps=FPS, body_length_px=BL, window_start_s=60.0)
    return df


def test_border_approaches_and_turns():
    lay = quadrant_layout()
    ap = border_approach_table(path_frames(lay), lay, AnalysisParams())
    ins, out = ap[ap["side"] == "inside"], ap[ap["side"] == "outside"]
    assert list(ins["outcome"]) == ["crossed", "turned back", "crossed", "crossed"]
    tb = ins[ins["outcome"] == "turned back"].iloc[0]
    assert tb["border"] == "6 o'clock" and tb["u_turn"] and abs(tb["turn_deg"]) == pytest.approx(180, abs=5)
    assert tb["min_dist_bl"] == pytest.approx(15 / BL, abs=0.05)
    assert tb["video_time"].startswith("1:")  # window starts at 1:00 of the video
    assert list(out["outcome"]) == ["crossed", "crossed", "crossed", "turned back"]
    assert out.iloc[-1]["u_turn"] and out.iloc[-1]["border"] == "6 o'clock"


def test_visit_types_reentries_and_stalls():
    lay = quadrant_layout()
    p = AnalysisParams()
    df = path_frames(lay)
    ap = border_approach_table(df, lay, p)
    rv = roi_visit_table(df, lay, p, ap)
    assert list(rv["visit_type"]) == ["pass-through", "turned back", "pass-through"]
    assert list(rv["border_in"]) == ["6 o'clock", "9 o'clock", "9 o'clock"]
    assert list(rv["border_out"]) == ["9 o'clock", "9 o'clock", "6 o'clock"]
    assert list(rv["n_uturns"]) == [0, 1, 0] and not rv["peek"].any()
    assert list(rv["quick_reentry"]) == [False, False, True] and rv["reentry_same_border"].iloc[2]
    assert rv["time_out_before_s"].iloc[1] == pytest.approx(9, abs=0.3)
    assert rv["time_out_before_s"].iloc[2] == pytest.approx(3, abs=0.3)
    assert rv["stall_s"].iloc[2] == pytest.approx(3, abs=0.3) and rv["n_stalls"].iloc[2] == 1
    assert rv["stall_at_border_s"].sum() == 0

    m = roi_metrics(df, visit_table(df), lay, p, rv, ap)
    assert (m["roi_visits_pass_through"], m["roi_visits_turned_back"], m["roi_peeks"]) == (2, 1, 0)
    assert m["roi_frac_visits_turned_back"] == pytest.approx(1 / 3)
    assert m["roi_quick_reentries"] == 1 and m["roi_quick_reentry_frac"] == pytest.approx(1 / 3)
    assert (m["roi_border_turnbacks"], m["roi_border_uturns"]) == (1, 1)
    assert m["roi_border_turnback_frac"] == pytest.approx(1 / 4)
    assert (m["roi_outside_turnaways"], m["roi_outside_uturns"]) == (1, 1)
    assert m["roi_outside_turnaway_frac"] == pytest.approx(1 / 4)
    assert m["roi_stall_s"] == pytest.approx(3, abs=0.3) and m["roi_stall_share"] == pytest.approx(1)
    assert m["roi_frac_stall_at_border"] == 0


# Head dips vs excursions, and peeks. All crossings are at the 9 o'clock border (y = 0).
DIP_PATH = [
    ((-250, -300), 0),
    ((-250, 40), 3.4),   # in (visit 1)...
    ((-250, -20), 0.6),  # ...head over the border after 0.8 s...
    ((-250, 40), 0.6),   # ...and back 0.4 s later: a head dip (visit 2)
    ((-250, -20), 0.6),  # out again after 0.6 s...
    ((-250, -150), 1.3),
    ((-250, 150), 3),    # ...back after 3 s: an excursion (visit 3)
    ((-250, -300), 4),   # out
    ((-250, -300), 5),   # 10.7 s outside
    ((-250, 40), 3.4),   # a real peek: in for 0.8 s (visit 4)...
    ((-250, -300), 3.4),  # ...and out for good
]


def test_head_dips_excursions_and_peeks():
    lay = quadrant_layout()
    p = AnalysisParams()
    df = path_frames(lay, path=DIP_PATH)
    ap = border_approach_table(df, lay, p)
    rv = roi_visit_table(df, lay, p, ap)
    assert list(rv["visit_type"]) == ["turned back"] * 4
    assert list(rv["reentry_kind"]) == ["", "head dip", "excursion", ""]
    assert rv["time_out_before_s"].iloc[1] == pytest.approx(0.4, abs=0.15)
    assert rv["time_out_before_s"].iloc[2] == pytest.approx(3.0, abs=0.15)
    # visits 1 and 2 are short and leave by the border they came in by, but they sit between
    # head dips (the head going back and forth across the border): not peeks
    assert list(rv["peek"]) == [False, False, False, True]
    m = roi_metrics(df, visit_table(df), lay, p, rv, ap)
    assert (m["roi_quick_reentries"], m["roi_head_dips"], m["roi_quick_excursions"], m["roi_peeks"]) == (2, 1, 1, 1)
    assert m["roi_head_dip_frac"] == pytest.approx(1 / 4) and m["roi_quick_excursion_frac"] == pytest.approx(1 / 4)
    assert m["roi_head_dips_per_min_in_roi"] > 0


def test_per_minute_counts():
    from tadpole_behavior.metrics import time_bins

    lay = quadrant_layout()
    p = AnalysisParams()
    p.time_bin_s = 20.0
    df = path_frames(lay, path=DIP_PATH)
    df["valid"], df["in_edge"] = True, False
    ap = border_approach_table(df, lay, p)
    rv = roi_visit_table(df, lay, p, ap)
    b = time_bins(df, pd.DataFrame(), ["light", "dark"], p, None, rv, ap, "light")
    assert b["roi_entries"].sum() == 4 and b["roi_head_dips"].sum() == 1 and b["roi_quick_excursions"].sum() == 1
    assert b["roi_border_uturns"].sum() == 0 and "roi_stall_s" in b
    # the head dip (at ~4.4 s) falls in the first 20 s bin
    assert b.loc[0, "roi_head_dips"] == 1


def test_hidden_dark_zone_reports_only_the_visible_side():
    lay = quadrant_layout()
    p = AnalysisParams()
    p.zones.hidden_zone = "dark"
    df = path_frames(lay, hidden=True)
    ap = border_approach_table(df, lay, p)
    assert set(ap["side"]) == {"inside"}
    rv = roi_visit_table(df, lay, p, ap)
    # entry / exit borders still come from the light side, so the visit types are unchanged
    assert list(rv["visit_type"]) == ["pass-through", "turned back", "pass-through"]
    m = roi_metrics(df, visit_table(df), lay, p, rv, ap)
    assert m["roi_border_uturns"] == 1 and m["roi_quick_reentries"] == 1
    assert "roi_outside_turnaways" not in m and "roi_stall_share" not in m  # dark side unobservable
