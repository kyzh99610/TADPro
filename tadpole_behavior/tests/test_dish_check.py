"""The dish check tightened (arena.layout_problem / wall_support): an ROI of 17-22% of the dish, a
quarter's corner 0.17 r off the dish centre, or a circle the dish wall does not lie on is a wrong dish; the
analysed dishes that were right (ROI 23-30%, corner <= 0.11 r, wall on >= 5% of the rays) still pass."""
import cv2
import numpy as np

from tadpole_behavior.arena import Arena, ArenaLayout, Zone, layout_problem, wall_support, wedge_polygon
from tadpole_behavior.synthetic import simulate


def _quarter_layout(span_deg: float, apex_off=(0.0, 0.0), arena: Arena | None = None) -> ArenaLayout:
    a = arena or Arena(500.0, 500.0, 300.0, 138.0)
    apex = np.array([a.cx + apex_off[0], a.cy + apex_off[1]])
    roi = Zone("light", wedge_polygon(apex, 0.0, span_deg, 2 * a.r))
    lay = ArenaLayout(a, [roi, Zone("dark", a.polygon(scale=1.08), rest=True)])
    lay.fit_apex = apex
    return lay


def test_roi_limits_are_22_to_32_percent():
    assert layout_problem(_quarter_layout(90)) is None
    for span in (63, 76):  # 17.5% and 21% of the dish: the circle is too big
        assert "of the dish" in layout_problem(_quarter_layout(span))
    assert layout_problem(_quarter_layout(83)) is None  # 23%
    assert layout_problem(_quarter_layout(107)) is None  # 29.7%
    assert "of the dish" in layout_problem(_quarter_layout(120))  # 33%


def test_corner_limit_is_0_15_r():
    # a quarter whose corner sits 0.17 r from the dish centre, its ROI share still about a quarter
    lay = _quarter_layout(70, (-36.0, -36.0))
    f = lay.area_fractions()["light"]
    assert 0.22 <= f <= 0.32
    assert "corner" in layout_problem(lay)
    assert layout_problem(_quarter_layout(90, (-21.0, -21.0))) is None  # 0.10 r, 29%: right


def test_wall_check_catches_a_circle_past_the_dish_all_round():
    t = simulate(duration_s=5, assay="light_dark", seed=3, roi="quadrant")
    gray = cv2.cvtColor(t.background, cv2.COLOR_BGR2GRAY)
    a = t.arena
    assert wall_support(gray, a) > 0.3
    big = Arena(a.cx, a.cy, 1.25 * a.r, a.diameter_mm)  # centred, so the ROI share alone cannot see it
    assert wall_support(gray, big) < 0.03
    assert layout_problem(_quarter_layout(90, arena=big)) is None  # without the picture: passes
    assert "not on the wall" in layout_problem(_quarter_layout(90, arena=big), gray=gray)
    assert layout_problem(_quarter_layout(90, arena=a), gray=gray) is None
