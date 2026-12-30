"""Audit fixes in arena / assays / sleap_ops / models: a hand-drawn quadrant follows the dish wall,
`sector:` zones reach the wall-huggers, the report says what an unrecognised dish with a hidden zone
leaves out, the video-test caches never keep a failure, importing a model keeps the named default,
one neutral zone beside one coloured zone is named by its own brightness, and layouts remember the
video and frame size they were made from."""

import json
import os

import numpy as np
import pytest
import yaml

from tadpole_behavior import arena as A
from tadpole_behavior.arena import (NEUTRAL_LIGHT_L, WEDGE_REACH, ZONE_MARGIN, Arena, ArenaLayout, auto_zones,
                                    clicked_roi_polygon, halves, layout_from_clicks, name_zones)

CX, CY, R = 500.0, 500.0, 300.0


def quadrant_bg(lo: int = 20, hi: int = 230) -> np.ndarray:
    """A dark dish with a light lower-right quadrant (image coords: x right, y down)."""
    bg = np.full((1000, 1000, 3), lo, np.uint8)
    yy, xx = np.mgrid[0:1000, 0:1000]
    bg[(xx >= CX) & (yy >= CY) & (np.hypot(xx - CX, yy - CY) <= 1.2 * R)] = hi
    return bg


def at(r_frac: float, deg: float) -> np.ndarray:
    t = np.radians(deg)
    return np.array([CX + r_frac * R * np.cos(t), CY + r_frac * R * np.sin(t)])


def roi(lay: ArenaLayout):
    return next(z for z in lay.zones if not z.rest)


# ------------------------------------------------------------------ 1. hand-drawn quadrant
def test_clicked_quadrant_is_a_quarter_not_a_triangle():
    a = Arena(CX, CY, R)
    clicks = np.array([[CX, CY], at(1.02, 0), at(1.02, 90)])  # centre + 2 points just outside the wall
    lay = layout_from_clicks(quadrant_bg(), a, clicks)
    z = roi(lay)
    assert z.name == "light" and lay.zone_names == ["light", "dark"]
    assert lay.area_fractions()["light"] == pytest.approx(0.25, abs=0.01)  # a triangle gave ~17.5%
    # wall-huggers in the quadrant are in the ROI (inside the wall and in the zones' margin past it)
    pts = np.array([at(0.97, 45), at(1.03, 45), at(1.06, 10), at(0.5, 45), at(1.03, 200)])
    assert lay.assign(pts).tolist() == ["light", "light", "light", "light", "dark"]
    assert np.linalg.norm(z.polygon - a.center, axis=1).max() == pytest.approx(WEDGE_REACH * R, rel=1e-6)
    # clicked the other way round, or starting at a wall point: the same quarter
    for order in ([0, 2, 1], [1, 2, 0]):
        assert layout_from_clicks(quadrant_bg(), a, clicks[order]).area_fractions()["light"] == \
            pytest.approx(0.25, abs=0.01)


def test_clicked_wall_points_inside_the_rim_and_other_shapes():
    a = Arena(CX, CY, R)
    # wall points clicked a little inside the wall (>= 0.9 r) also follow the wall
    q = clicked_roi_polygon(a, np.array([[CX, CY], at(0.93, 90), at(0.93, 180)]))
    lay = ArenaLayout(a, [A.Zone("roi", q), A.Zone("rest", a.polygon(scale=ZONE_MARGIN), rest=True)])
    assert lay.area_fractions()["roi"] == pytest.approx(0.25, abs=0.01)
    assert lay.assign(at(1.03, 135)[None])[0] == "roi"
    # a half-disc drawn as three wall points: the flat side stays a straight border across the dish
    h = clicked_roi_polygon(a, np.array([at(1.0, 0), at(1.0, 90), at(1.0, 180)]))
    lay = ArenaLayout(a, [A.Zone("roi", h), A.Zone("rest", a.polygon(scale=ZONE_MARGIN), rest=True)])
    assert lay.area_fractions()["roi"] == pytest.approx(0.5, abs=0.01)
    # a patch clicked well inside the dish is kept exactly as clicked
    patch = np.array([[CX - 50, CY - 50], [CX + 50, CY - 50], [CX + 50, CY + 50], [CX - 50, CY + 50]])
    assert np.array_equal(clicked_roi_polygon(a, patch), patch)
    # a stimulus corner off the dish centre: each border keeps its own line out to the wall
    corner = np.array([CX + 20, CY + 10])
    p = clicked_roi_polygon(a, np.array([corner, at(1.02, 0) + [0, 10], at(1.02, 90) + [20, 0]]))
    assert np.allclose(p[0], corner)
    assert p[1][1] == pytest.approx(CY + 10) and p[-1][0] == pytest.approx(CX + 20)  # same horizontal / vertical


def test_two_clicks_still_make_two_halves():
    a = Arena(CX, CY, R)
    clicks = np.array([[CX, CY - 400], [CX, CY + 400]])  # a vertical border through the centre
    lay = layout_from_clicks(quadrant_bg(), a, clicks)
    d = clicks[1] - clicks[0]
    nvec = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    ref = halves(a, float(np.degrees(np.arctan2(nvec[1], nvec[0]))), ("a", "b"), float((clicks[0] - a.center) @ nvec))
    assert all(np.array_equal(z.polygon, r.polygon) for z, r in zip(lay.zones, ref))
    assert sum(lay.area_fractions().values()) == pytest.approx(1.0, abs=0.01)


# ------------------------------------------------------------------ 2. sector zones from YAML
def test_sector_zone_reaches_the_wall_huggers(tmp_path):
    d = {"arena": {"cx": CX, "cy": CY, "r": R, "diameter_mm": 138},
         "zones": [{"name": "light", "sector": {"start_deg": 0, "end_deg": 90}}, {"name": "dark", "rest": True}]}
    p = tmp_path / "s.arena.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    lay = ArenaLayout.load(p)
    pts = np.array([at(1.03, 45), at(1.07, 5), at(0.5, 45), at(1.03, 200)])
    assert lay.assign(pts).tolist() == ["light", "light", "light", "dark"]
    assert lay.area_fractions()["light"] == pytest.approx(0.25, abs=0.01)
    reach = np.linalg.norm(lay.zones[0].polygon - lay.arena.center, axis=1).max()
    assert reach >= ZONE_MARGIN * R


# ------------------------------------------------------------------ 3. scope note
def test_scope_note_says_what_an_unrecognised_dish_leaves_out():
    from tadpole_behavior.assays import not_measured, scope_note

    assert not_measured(None, "dark")  # measures ARE dropped...
    s = scope_note(None, "dark")  # ...so the note must not say every measure was made
    assert "every measure was made" not in s and "not made" in s and "dark" in s and "not recognized" in s
    assert scope_note(None, None) == "Zones not recognized as a light/dark or green/light dish: every measure was made."


# ------------------------------------------------------------------ 4. which test a video shows
class _Lay:
    def __init__(self, names):
        self.zone_names = names


def _fake_dish(monkeypatch, names_or_error):
    """video_test sees zones `names` (or raises the exception) for any video."""
    state = {"calls": 0, "value": names_or_error}

    def bg(video, n_samples=25):
        state["calls"] += 1
        if isinstance(state["value"], Exception):
            raise state["value"]
        return np.zeros((10, 10, 3), np.uint8)

    monkeypatch.setattr(A, "compute_background", bg)
    monkeypatch.setattr(A, "detect_arena", lambda bg: None)
    monkeypatch.setattr(A, "auto_zones", lambda bg, arena: _Lay(state["value"]))
    return state


def test_video_test_matches_with_assays_detect(monkeypatch):
    from tadpole_behavior import assays, sleap_ops as o

    seen = []
    real = assays.detect
    monkeypatch.setattr(assays, "detect", lambda names: seen.append(list(names)) or real(names))
    st = _fake_dish(monkeypatch, ["green", "light"])
    assert o.video_test("v.mp4") == "green_light" and seen == [["green", "light"]]
    st["value"] = ["light", "dark"]
    assert o.video_test("v.mp4") == "light_dark"
    st["value"] = ["dark", "green"]
    assert o.video_test("v.mp4") is None
    st["value"] = RuntimeError("No dish found")
    msgs = []
    assert o.video_test("v.mp4", msgs.append) is None and "No dish found" in msgs[0]


def test_video_tests_never_cache_a_failure(tmp_path, monkeypatch):
    from tadpole_behavior import sleap_ops as o

    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(tmp_path))
    v = tmp_path / "tad1.mp4"
    v.write_bytes(b"partly copied")
    st = _fake_dish(monkeypatch, OSError("cannot open"))
    assert o.video_tests([v], lambda s: None) == {v: None}
    cache_f = tmp_path / "results" / ".video_tests.json"
    assert not cache_f.exists() or json.loads(cache_f.read_text()) == {}
    st["value"] = ["green", "light"]  # the copy finished: looked at again
    assert o.video_tests([v], lambda s: None) == {v: "green_light"} and st["calls"] == 2
    assert o.video_tests([v], lambda s: None) == {v: "green_light"} and st["calls"] == 2  # now remembered
    st["value"] = ["light", "dark"]  # replaced by another video (new size): looked at again
    v.write_bytes(b"another video, longer")
    assert o.video_tests([v], lambda s: None) == {v: "light_dark"} and st["calls"] == 3
    # a "not recognised" left by an older version is not trusted
    cache_f.write_text(json.dumps({o._video_key(v): None}))
    assert o.video_tests([v], lambda s: None) == {v: "light_dark"} and st["calls"] == 4


def test_choose_models_keys_by_size_and_date_and_skips_failures(tmp_path, monkeypatch):
    from tadpole_behavior import sleap_ops as o

    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(tmp_path))
    _fake_models(tmp_path, ["m3", "m4"])
    (tmp_path / "tracking" / "runs" / o.RECOMMENDED_FILE).write_text("m3\ngreen_light: m4\n", encoding="utf-8")
    v = tmp_path / "tad1.mp4"
    v.write_bytes(b"x")
    out = tmp_path / "out"
    st = _fake_dish(monkeypatch, RuntimeError("No dish found"))
    assert o.choose_models([v], out, lambda s: None) == {v: "m3"}  # not recognised: default model
    assert json.loads((out / "tests.json").read_text()) == {}  # ...and not remembered
    st["value"] = ["green", "light"]
    assert o.choose_models([v], out, lambda s: None) == {v: "m4"} and st["calls"] == 2
    assert list(json.loads((out / "tests.json").read_text()).values()) == ["green_light"]
    assert next(iter(json.loads((out / "tests.json").read_text()))).startswith(str(v.resolve()) + "|")
    assert o.choose_models([v], out, lambda s: None) == {v: "m4"} and st["calls"] == 2  # remembered
    st["value"] = ["light", "dark"]
    v.write_bytes(b"a replaced video")
    t = v.stat().st_mtime + 60
    os.utime(v, (t, t))
    assert o.choose_models([v], out, lambda s: None) == {v: "m3"} and st["calls"] == 3


# ------------------------------------------------------------------ 5. importing a model
def _fake_models(root, names):
    for n in names:
        for part in ("centroid", "centered_instance"):
            d = root / "tracking" / "runs" / f"{n}_{part}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "best.ckpt").write_bytes(b"x")


def _zips(tmp_path, monkeypatch, names):
    from tadpole_behavior import models

    src = tmp_path / "src"
    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(src))
    _fake_models(src, names)
    return {n: models.export_model(n, tmp_path / f"{n}.model.zip") for n in names}


def test_import_keeps_a_named_default_that_is_not_installed_yet(tmp_path, monkeypatch):
    from tadpole_behavior import models, sleap_ops as o

    z = _zips(tmp_path, monkeypatch, ["m3", "m4"])
    dst = tmp_path / "dst"
    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(dst))
    (dst / "tracking" / "runs").mkdir(parents=True)
    rec = dst / "tracking" / "runs" / o.RECOMMENDED_FILE  # a temp copy, never the project's own file
    text = "m3\nlight_dark: m3\ngreen_light: m4\nretired: m1\n# notes\n"
    rec.write_text(text, encoding="utf-8")
    models.import_model(z["m4"], recommend=None)  # a fresh copy: the green/light model comes first
    assert rec.read_text(encoding="utf-8") == text  # m3 stays the default for good
    assert o.recommended_model() == "m4" and o.recommended_model("green_light") == "m4"  # m4 stands in meanwhile
    models.import_model(z["m3"], recommend=None)
    assert rec.read_text(encoding="utf-8") == text and o.recommended_model() == "m3"
    models.import_model(z["m4"], recommend=True, force=True)  # asked for: replaces only the default line
    assert rec.read_text(encoding="utf-8").splitlines() == ["m4", "light_dark: m3", "green_light: m4", "retired: m1",
                                                             "# notes"]


def test_import_writes_a_default_only_when_none_is_named(tmp_path, monkeypatch):
    from tadpole_behavior import models, sleap_ops as o

    z = _zips(tmp_path, monkeypatch, ["m4"])
    dst = tmp_path / "dst"
    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(dst))
    models.import_model(z["m4"], recommend=None)  # no file yet
    rec = dst / "tracking" / "runs" / o.RECOMMENDED_FILE
    assert rec.read_text(encoding="utf-8").splitlines() == ["m4"]
    rec.write_text("# models\nlight_dark: m3\ngreen_light: m4\n", encoding="utf-8")  # per-test lines, no default
    models.import_model(z["m4"], recommend=None, force=True)
    assert rec.read_text(encoding="utf-8").splitlines() == ["m4", "# models", "light_dark: m3", "green_light: m4"]
    assert o.default_model_named() == "m4"


# ------------------------------------------------------------------ 6. naming one neutral zone
def test_one_neutral_beside_one_coloured_zone_by_its_own_brightness():
    bright_green = np.array([200.0, 128 - 60, 128 + 50])
    dim_white = np.array([150.0, 128 - 2, 128 - 6])  # dimmer than the green: was named "dark"
    assert name_zones([bright_green, dim_white]) == ["green", "light"]
    assert name_zones([np.array([NEUTRAL_LIGHT_L + 5, 126, 124]), bright_green]) == ["light", "green"]
    dark = np.array([15.0, 128, 128])
    deep_blue = np.array([8.0, 128 + 20, 128 - 40])  # darker than the dark screen: was named "light"
    assert name_zones([dark, deep_blue]) == ["dark", "blue"]
    assert name_zones([dark, bright_green]) == ["dark", "green"]
    # two neutral zones (light/dark) and other cases keep the relative rule
    assert name_zones([np.array([120.0, 128, 128]), np.array([60.0, 128, 128])]) == ["light", "dark"]
    assert name_zones([np.array([60.0, 128, 128]), bright_green, np.array([120.0, 128, 128])]) == \
        ["dark", "green", "light"]
    assert name_zones([np.array([230.0, 128, 128]), np.array([40.0, 128, 128])]) == ["light", "dark"]


# ------------------------------------------------------------------ 7. what a layout was made from
def test_layout_remembers_video_and_frame_size(tmp_path):
    a = Arena(CX, CY, R, 138.0)
    lay = auto_zones(quadrant_bg(), a)
    assert lay.frame_size == (1000, 1000) and lay.video is None
    p = tmp_path / "t.arena.yaml"
    lay.save(p, video=tmp_path / "videos" / "tad1.MP4")
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert d["video"] == "tad1.MP4" and d["frame_size"] == [1000, 1000]
    back = ArenaLayout.load(p)
    assert back.video == "tad1.MP4" and back.frame_size == (1000, 1000)
    assert back.zone_names == lay.zone_names
    lay.save(p, frame_size=(1920, 1080))
    assert ArenaLayout.load(p).frame_size == (1920, 1080)
    # older layouts (and layouts made without them) have neither field and still load
    old = ArenaLayout(a, lay.zones, "old")
    old.save(p)
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert "video" not in d and "frame_size" not in d
    back = ArenaLayout.load(p)
    assert back.video is None and back.frame_size is None and back.zone_names == lay.zone_names
