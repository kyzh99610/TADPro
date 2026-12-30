"""A dish partly outside the video: where the cut-off part holds both the ROI and
the hidden zone, the tadpole can cross between them unseen, so a gap from the visible border to that video edge (or
back) is hidden-zone time; a gap from that edge back to it is not (it was in the cut-off part of the ROI)."""
import numpy as np
import pandas as pd

from tadpole_behavior.arena import Arena, ArenaLayout, Zone
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.metrics import apply_hidden_zone, cut_off_roi

C, R, BL, FPS = 300.0, 200.0, 20.0, 30.0
FRAME = (600, 480)  # the dish floor reaches y = 500: its bottom 21 px lie below the picture


def layout(roi_x1: float = C) -> ArenaLayout:
    roi = np.array([[roi_x1, C], [C - R - 20, C], [C - R - 20, C + R + 20], [roi_x1, C + R + 20]])
    disc = np.column_stack([C + R * np.cos(np.linspace(0, 2 * np.pi, 120)), C + R * np.sin(np.linspace(0, 2 * np.pi, 120))])
    return ArenaLayout(Arena(C, C, R), zones=[Zone("light", roi), Zone("dark", disc, rest=True)])


def gap(before: tuple[float, float], after: tuple[float, float], frame_wh=FRAME) -> pd.DataFrame:
    """10 frames seen at `before`, 20 unseen, 10 seen at `after` (all in the light)."""
    xy = np.array([before] * 10 + [(np.nan, np.nan)] * 20 + [after] * 10)
    df = pd.DataFrame({"zone": ["light"] * 10 + [""] * 20 + ["light"] * 10,
                       "zone_pt_x_px": xy[:, 0], "zone_pt_y_px": xy[:, 1], "valid": [True] * 10 + [False] * 20 + [True] * 10})
    df.attrs.update(fps=FPS, body_length_px=BL, frame_wh=frame_wh)
    return df


def params() -> AnalysisParams:
    p = AnalysisParams()
    p.zones.hidden_zone = "dark"
    return p


def test_cut_off_part_found_only_when_it_meets_the_hidden_zone():
    lay = layout()
    roi = lay.zones[0]
    assert len(cut_off_roi(lay, roi, "dark", FRAME)) > 0  # the cut runs across the border at x = 300
    assert len(cut_off_roi(lay, roi, "dark", (600, 600))) == 0  # the whole dish in the picture
    assert len(cut_off_roi(lay, roi, "dark", None)) == 0
    # the ROI ends left of the cut-off part (x < 211): nothing of it is outside the picture
    assert len(cut_off_roi(layout(roi_x1=150.0), lay.zones[0].__class__("light", np.array(
        [[150, C], [80, C], [80, C + R + 20], [150, C + R + 20]])), "dark", FRAME)) == 0


def test_edge_to_border_gap_is_dark():
    # left the view at the lower edge 3 BL from the border, came back across the border: crossed unseen
    df, info = apply_hidden_zone(gap((240, 472), (296, 400)), layout(), params())
    assert (df["zone"].iloc[10:30] == "dark").all() and info["cut_gaps"] == 1
    # and the other way round
    df, info = apply_hidden_zone(gap((296, 400), (240, 472)), layout(), params())
    assert (df["zone"].iloc[10:30] == "dark").all() and info["cut_gaps"] == 1


def test_edge_to_edge_gap_is_not_dark():
    # left and came back at the lower edge, away from the border: it was in the cut-off part of the light
    df, info = apply_hidden_zone(gap((240, 472), (230, 474)), layout(), params())
    assert (df["zone"].iloc[10:30] == "").all() and info["cut_gaps"] == 0


def test_without_the_picture_size_or_turned_off_nothing_changes():
    df, info = apply_hidden_zone(gap((240, 472), (296, 400), frame_wh=None), layout(), params())
    assert (df["zone"].iloc[10:30] == "").all()
    p = params()
    p.zones.cut_edge_bl = 0.0
    df, info = apply_hidden_zone(gap((240, 472), (296, 400)), layout(), p)
    assert (df["zone"].iloc[10:30] == "").all()


def test_edge_to_edge_gap_near_the_border_is_not_dark():
    # left at the cut edge right beside the border, came back at the cut edge further along: not a crossing
    df, info = apply_hidden_zone(gap((290, 472), (250, 474)), layout(), params())
    assert (df["zone"].iloc[10:30] == "").all() and info["cut_gaps"] == 0


def test_gap_from_the_cut_edge_to_the_end_of_the_trial_is_not_dark():
    # gone from view at the cut edge and not seen again: it may lie in the cut-off part of the ROI
    df = gap((240, 472), (296, 400)).iloc[:30].copy()
    df.attrs.update(fps=FPS, body_length_px=BL, frame_wh=FRAME)
    out, info = apply_hidden_zone(df, layout(), params())
    assert (out["zone"].iloc[10:] == "").all() and info["cut_gaps"] == 0
