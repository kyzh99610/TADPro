"""Round-5 fixes: the checked dish detection (arena.detect_layout / layout_problem) and the stuck-spot
rule keeping a real resting tadpole (review._live_at_spot)."""
import numpy as np
import pandas as pd

from tadpole_behavior import review
from tadpole_behavior.arena import (Arena, ArenaLayout, Zone, auto_zones, detect_arena, detect_layout,
                                    layout_problem, wedge_polygon)
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.synthetic import simulate


def _quarter_layout(span_deg: float, apex_off=(0.0, 0.0)) -> ArenaLayout:
    a = Arena(500.0, 500.0, 300.0, 138.0)
    apex = np.array([500.0 + apex_off[0], 500.0 + apex_off[1]])
    roi = Zone("light", wedge_polygon(apex, 0.0, span_deg, 400.0))
    lay = ArenaLayout(a, [roi, Zone("dark", a.polygon(scale=1.08), rest=True)])
    lay.fit_apex = apex
    return lay


def test_layout_problem_flags_the_two_failure_kinds():
    assert layout_problem(_quarter_layout(90)) is None  # a quarter, corner at the centre
    assert "of the dish" in layout_problem(_quarter_layout(50))  # ~14%: circle too big
    assert "of the dish" in layout_problem(_quarter_layout(160))  # ~44%: circle too small
    # about a quarter of the dish (24.6%), but the quarter's corner 0.24 r off the dish centre
    assert "corner" in layout_problem(_quarter_layout(60, (-50.0, -50.0)))
    assert layout_problem(ArenaLayout(Arena(0, 0, 10))) == "no stimulus zones found"


def test_detect_layout_leaves_a_good_dish_alone():
    t = simulate(duration_s=5, assay="light_dark", seed=3, roi="quadrant")
    plain = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    checked = detect_layout(t.background, t.arena.diameter_mm)
    assert "re-fitted" not in checked.notes
    assert abs(checked.arena.r - plain.arena.r) < 1e-6 and abs(checked.arena.cx - plain.arena.cx) < 1e-6
    assert layout_problem(checked) is None


def test_arena_check_setting_defaults_on_and_round_trips(tmp_path):
    p = AnalysisParams()
    assert p.arena_check is True
    p.arena_check = False
    p.save(tmp_path / "p.yaml")
    assert AnalysisParams.load(tmp_path / "p.yaml").arena_check is False


def _spot_df(tail_step_px: float, score: float, n: int = 600, fps: float = 60.0, bl: float = 66.0):
    df = pd.DataFrame({"head_x_px": np.full(n, 100.0), "head_y_px": np.full(n, 100.0)})
    df.attrs.update(fps=fps, body_length_px=bl)
    rng = np.random.default_rng(0)
    ang = rng.uniform(0, 2 * np.pi, n)
    tail = np.column_stack([150 + np.cumsum(tail_step_px * np.cos(ang)) * 0 + tail_step_px * np.cos(ang),
                            150 + tail_step_px * np.sin(ang)])  # jumps of about tail_step_px between frames
    df.attrs["raw_tail_xy"] = tail
    df.attrs["raw_instance_score"] = np.full(n, score)
    return df


def test_resting_tadpole_with_moving_tail_is_not_a_mark():
    at = np.ones(600, bool)
    live = review._live_at_spot(_spot_df(2.0, 0.94), at, 60.0, 66.0)  # a rest: ~2 px/frame at 0.94
    assert live.all()


def test_static_or_low_confidence_spot_stays_a_mark():
    at = np.ones(600, bool)
    assert not review._live_at_spot(_spot_df(0.05, 0.93), at, 60.0, 66.0).any()  # fixed to 0.1 px: a mark
    assert not review._live_at_spot(_spot_df(2.0, 0.30), at, 60.0, 66.0).any()  # moving but low confidence
    df = _spot_df(2.0, 0.94)
    df.attrs.pop("raw_tail_xy")
    assert not review._live_at_spot(df, at, 60.0, 66.0).any()  # no raw points: no exemption (as before)
