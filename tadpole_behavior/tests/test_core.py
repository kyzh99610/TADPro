from importlib import resources

import numpy as np
import pytest
import yaml

from tadpole_behavior.arena import (
    Arena, ArenaLayout, auto_zones, detect_arena, fit_circle, halves, name_zones,
)
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.events import (
    debounce_labels, detect_swimming, detect_stalls, fill_short_gaps, hysteresis, runs,
)
from tadpole_behavior.kinematics import angle_of, wrap_deg
from tadpole_behavior.preprocess import interpolate_gaps, remove_jumps
from tadpole_behavior.synthetic import make_background


# ---------------------------------------------------------------- events
def test_runs():
    assert runs(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    assert runs(np.array([], bool)) == []


def test_hysteresis_and_gaps():
    x = np.array([0, 2, 0.8, 0.6, 0.3, 0, 2, np.nan, 2])
    m = hysteresis(x, on=1.0, off=0.5)
    assert m.tolist() == [False, True, True, True, False, False, True, False, True]
    filled = fill_short_gaps(np.array([1, 0, 0, 1], bool), 2)
    assert filled.all()
    not_filled = fill_short_gaps(np.array([1, 0, 0, 1], bool), 2, valid=np.array([1, 0, 1, 1], bool))
    assert not not_filled[1]


def test_bouts_and_stalls():
    fps = 30
    speed = np.zeros(300)
    speed[30:45] = 3.0  # 0.5 s bout
    speed[47:50] = 3.0  # merges with the first (gap 2 frames < 0.1 s)
    speed[200:202] = 3.0  # too short (< 0.1 s)
    b = detect_swimming(speed, fps, 1.0, 0.5, 0.1, 0.1)
    assert runs(b) == [(30, 50)]
    s = detect_stalls(speed, fps, 0.25, 1.0)
    assert (s[60:190]).all() and not s[35]


def test_debounce():
    lab = np.array(list("AAAABAAAABBBBB"), dtype=object)
    out = debounce_labels(lab, 3)
    assert "".join(out) == "AAAAAAAAABBBBB"


# ---------------------------------------------------------------- geometry
def test_fit_circle():
    t = np.linspace(0, 2 * np.pi, 50)
    pts = np.column_stack([100 + 40 * np.cos(t), 50 + 40 * np.sin(t)])
    cx, cy, r = fit_circle(pts)
    assert abs(cx - 100) < 1e-6 and abs(cy - 50) < 1e-6 and abs(r - 40) < 1e-6


def test_halves_partition_arena():
    from tadpole_behavior.arena import ZONE_MARGIN

    a = Arena(0, 0, 10)
    za, zb = halves(a, 30.0, ("a", "b"), offset_px=2.0)
    # zones reach slightly beyond the wall; together they cover the whole (enlarged) disc
    assert abs(za.area_px + zb.area_px - np.pi * (10 * ZONE_MARGIN) ** 2) < 0.6
    layout = ArenaLayout(a, [za, zb])
    af = layout.area_fractions()  # shares are measured inside the dish only
    assert abs(af["a"] + af["b"] - 1) < 1e-6
    # a point pressed against the wall (just outside the fitted circle) still gets a zone
    assert layout.assign(np.array([[10.3, 0.0]]))[0] != ""
    n = np.array([np.cos(np.radians(30)), np.sin(np.radians(30))])
    assert layout.assign(np.array([n * 6]))[0] == "a"
    assert layout.assign(np.array([-n * 6]))[0] == "b"
    assert layout.assign(np.array([[np.nan, np.nan]]))[0] == ""
    # beyond the zones' margin (a tadpole against the far wall, seen past the rim): the zone
    # straight in from the point
    assert layout.assign(np.array([n * 13, -n * 13])).tolist() == ["a", "b"]


def test_angle_convention():
    # image vector pointing up (y decreasing) = +90 deg
    assert angle_of(np.array([[0.0, -1.0]]))[0] == pytest.approx(90)
    assert wrap_deg(np.array([190.0]))[0] == pytest.approx(-170)


def test_layout_roundtrip(tmp_path):
    a = Arena(10, 20, 30, 90.0)
    lay = ArenaLayout(a, halves(a, 0, ("light", "dark")))
    lay.save(tmp_path / "l.yaml")
    back = ArenaLayout.load(tmp_path / "l.yaml")
    assert back.zone_names == ["light", "dark"] and back.arena.px_per_mm == pytest.approx(60 / 90)


def test_half_plane_shorthand():
    d = {"arena": {"cx": 0, "cy": 0, "r": 10}, "zones": [
        {"name": "light", "half_plane": {"angle_deg": 180}},
        {"name": "dark", "half_plane": {"angle_deg": 0}}]}
    lay = ArenaLayout.from_dict(d)
    assert lay.assign(np.array([[-5.0, 0.0], [5.0, 0.0]])).tolist() == ["light", "dark"]


@pytest.mark.parametrize("assay", ["light_dark", "green_light"])
def test_detect_arena_and_zones_halves(assay):
    from tadpole_behavior.synthetic import ASSAY_NAMES

    roi_name, rest_name = ASSAY_NAMES[assay]
    true = Arena(500, 500, 420)
    bg = make_background(1000, true, assay, "half")  # ROI colour on the left half
    arena = detect_arena(bg)
    assert abs(arena.cx - 500) < 8 and abs(arena.cy - 500) < 8
    assert abs(arena.r - 420) < 12
    layout = auto_zones(bg, arena)
    assert set(layout.zone_names) == {roi_name, rest_name}
    assert layout.assign(np.array([[300.0, 500.0], [700.0, 500.0]])).tolist() == [roi_name, rest_name]


@pytest.mark.parametrize("roi,kind", [("segment", "line"), ("quadrant", "sector"), ("square", "polygon")])
@pytest.mark.parametrize("assay,stim,rest", [("light_dark", "light", "dark"), ("green_light", "green", "light")])
def test_auto_zones_25pct_roi(roi, kind, assay, stim, rest):
    """The lab's assays: 25% light ROI on 75% dark, and 25% green ROI on 75% light.
    The right shape is chosen, the ROI covers ~25% of the arena, points are assigned
    correctly, and the ROI becomes preference 'a' (positive index = prefers the ROI)."""
    from tadpole_behavior.config import AnalysisParams
    from tadpole_behavior.metrics import preference_pair
    from tadpole_behavior.synthetic import roi_mask

    true = Arena(500, 500, 420)
    bg = make_background(1000, true, assay, roi)
    arena = detect_arena(bg)
    assert abs(arena.r - 420) < 12 and abs(arena.cx - 500) < 8
    layout = auto_zones(bg, arena)
    assert f"{kind} fit" in layout.notes, layout.notes
    assert set(layout.zone_names) == {stim, rest}
    af = layout.area_fractions()
    assert af[stim] == pytest.approx(0.25, abs=0.03), layout.notes
    assert af[rest] == pytest.approx(0.75, abs=0.03)
    assert layout.roi_zone() == stim
    assert preference_pair(layout.zone_names, AnalysisParams(), af) == (stim, rest)
    # assignment agrees with the true geometry on a grid of interior points
    g = np.linspace(500 - 380, 500 + 380, 41)
    X, Y = np.meshgrid(g, g)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    pts = pts[np.hypot(pts[:, 0] - 500, pts[:, 1] - 500) < 380]
    truth = np.where(roi_mask(pts[:, 0], pts[:, 1], true, roi), stim, rest)
    assert (layout.assign(pts) == truth).mean() > 0.97


def test_uniform_background_gives_no_zones():
    import cv2

    true = Arena(500, 500, 420)
    bg = make_background(1000, true, "light_dark", "half")
    yy, xx = np.mgrid[0:1000, 0:1000]
    inside = np.hypot(xx - 500, yy - 500) <= 420
    grad = (225 - 0.03 * (xx - 500)).clip(0, 255).astype(np.uint8)  # vignetting-like gradient
    bg[inside] = np.repeat(grad[inside][:, None], 3, axis=1)
    layout = auto_zones(bg, detect_arena(bg))
    assert layout.zones == [], layout.notes


def test_area_corrected_preference_index():
    from tadpole_behavior.metrics import _pi

    # 25% ROI, animal spends 25% of time there = chance -> area-corrected PI = 0
    assert _pi(25, 75, 0.25, 0.75) == pytest.approx(0)
    assert _pi(25, 75) == pytest.approx(-0.5)  # raw index is misleading for unequal zones
    assert _pi(50, 50, 0.25, 0.75) > 0  # 50% of time in a 25% ROI = preference


def test_rest_zone_roundtrip(tmp_path):
    from tadpole_behavior.arena import Zone, sector_polygon

    a = Arena(0, 0, 100)
    lay = ArenaLayout(a, [Zone("light", a.polygon(), rest=True), Zone("dark", sector_polygon(a, 0, 90))])
    # explicit zones win over 'rest' regardless of order
    assert lay.assign(np.array([[50.0, 50.0], [-50.0, -50.0]])).tolist() == ["dark", "light"]
    assert lay.area_fractions()["dark"] == pytest.approx(0.25, abs=0.01)
    lay.save(tmp_path / "r.yaml")
    back = ArenaLayout.load(tmp_path / "r.yaml")
    assert back.zones[0].rest and back.assign(np.array([[50.0, 50.0]]))[0] == "dark"


def test_name_zones_tinted_white():
    # bluish-white vs green: white must still be "light"
    white = np.array([235, 128 - 3, 128 - 12])
    green = np.array([170, 128 - 60, 128 + 50])
    assert name_zones([white, green]) == ["light", "green"]
    assert name_zones([np.array([230, 128, 128]), np.array([40, 128, 128])]) == ["light", "dark"]


# ---------------------------------------------------------------- cleaning
def test_interpolate_and_jumps():
    x = np.column_stack([np.arange(10.0), np.zeros(10)])
    x[3:5] = np.nan
    f, m = interpolate_gaps(x, 2)
    assert np.allclose(f[:, 0], np.arange(10)) and m[3:5].all() and m.sum() == 2
    x2 = np.column_stack([np.arange(10.0), np.zeros(10)])
    x2[5] = [100, 100]
    y = remove_jumps(x2, 5.0)
    assert np.isnan(y[5]).all() and np.isfinite(y[4]).all()


# ---------------------------------------------------------------- config
def test_default_yaml_matches_dataclass():
    text = resources.files("tadpole_behavior").joinpath("default_config.yaml").read_text(encoding="utf-8")
    assert AnalysisParams.from_dict(yaml.safe_load(text)) == AnalysisParams()


def test_config_rejects_typos():
    with pytest.raises(ValueError):
        AnalysisParams.from_dict({"swim_episodes": {"onset_speed": 1}})


def test_old_bout_names_still_read():
    """Settings and results from in earlier versions used 'bouts' for swim episodes (the lab's
    'bouts' are ROI visits, so the names changed)."""
    import pandas as pd

    from tadpole_behavior.metrics import upgrade_columns

    p = AnalysisParams.from_dict({"bouts": {"onset_speed_bl_s": 2.0}})
    assert p.swim_episodes.onset_speed_bl_s == 2.0
    old = pd.DataFrame({"n_bouts": [3], "bout_rate_per_min": [40.7], "bout_rate_per_min_light": [40.7],
                        "roi_n_visits": [2]})
    new = upgrade_columns(old)
    assert list(new.columns) == ["n_swim_starts", "swim_starts_per_min", "swim_starts_per_min_light", "roi_n_visits"]
    assert upgrade_columns(new) is new  # current names: unchanged
