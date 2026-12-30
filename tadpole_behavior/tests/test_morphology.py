"""Body size and shape (morphology.py): lens bend, mm sizes, odd body shape, size checks."""
import copy

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior import morphology as M
from tadpole_behavior.arena import Arena, ArenaLayout, halves
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.pipeline import analyze_pose
from tadpole_behavior.synthetic import simulate


def test_lens_coefficient_by_frame_size():
    assert M.lens_k("auto", (2028, 2704)) == M.WIDE_LENS_K
    assert M.lens_k("auto", (2704, 2028)) == M.WIDE_LENS_K  # filmed upright
    for shape in ((1520, 2704), (1080, 1920), (1920, 1080), None):
        assert M.lens_k("auto", shape) == 0.0
    assert M.lens_k(0, (2028, 2704)) == 0.0
    assert M.lens_k(-0.3, (1080, 1920)) == -0.3


def test_undistort_straightens_a_bent_line():
    shape, k = (2028, 2704), M.WIDE_LENS_K
    c = np.array([1352.0, 1014.0])
    hd = np.hypot(2704, 2028) / 2
    # a straight line (undistorted), bent the way the lens bends it: p_d = c + (p_u - c) * s, solved for s
    xs = np.linspace(600, 2100, 31)
    straight = np.column_stack([xs, np.full_like(xs, 250.0)])
    bent = []
    for p in straight:
        v = p - c
        s = 1.0
        for _ in range(60):  # p_u = c + s v / (1 + k (s |v| / hd)^2)  ->  fixed point for s
            s = 1 + k * (s * np.linalg.norm(v) / hd) ** 2
        bent.append(c + v * s)
    bent = np.array(bent)
    assert np.ptp(bent[:, 1]) > 20  # the lens sags the line
    back = M.undistort(bent, k, shape)
    assert np.ptp(back[:, 1]) < 0.5
    assert np.allclose(M.undistort(bent, 0.0, shape), bent)


def _pts(n=200, bl=60.0, eye=20.0, seed=0):
    rng = np.random.default_rng(seed)
    h = np.column_stack([np.full(n, 500.0), np.full(n, 400.0)]) + rng.normal(0, 0.3, (n, 2))
    b = h + [0, bl / 3]
    t = h + [0, bl]
    return {"head": h, "body": b, "tail": t, "left_eye": h + [-eye / 2, 0], "right_eye": h + [eye / 2, 0]}


def test_body_size_in_mm_and_ratio():
    arena = Arena(500, 500, 420, diameter_mm=84.0)  # 10 px / mm
    params = AnalysisParams()
    s = M.body_size(_pts(), 60.0, None, arena, params, (1000, 1000))
    assert s["body_length_mm"] == pytest.approx(6.0, abs=0.05)
    assert s["eye_distance_mm"] == pytest.approx(2.0, abs=0.05)
    assert s["body_length_eye_ratio"] == pytest.approx(3.0, abs=0.05)
    assert s["qc_lens_k"] == 0.0


def test_eye_distance_leaves_out_tilted_heads():
    arena = Arena(500, 500, 420, diameter_mm=84.0)
    p = _pts()
    p["left_eye"][:80] = p["head"][:80] + [-5, 0]  # 40 % of the frames: head tilted, eyes look 10 px apart
    p["right_eye"][:80] = p["head"][:80] + [5, 0]
    s = M.body_size(p, 60.0, None, arena, AnalysisParams(), (1000, 1000))
    assert s["eye_distance_mm"] == pytest.approx(2.0, abs=0.05)


def test_nominal_body_length_is_not_a_size():
    arena = Arena(500, 500, 420, diameter_mm=84.0)
    s = M.body_size(_pts(), 70.0, "tadpole (almost) never detected: BL set to a nominal 7 mm from the dish scale",
                    arena, AnalysisParams(), (1000, 1000))
    assert np.isnan(s["body_length_mm"]) and np.isnan(s["body_length_eye_ratio"])


def test_wide_lens_tadpole_near_the_wall_measures_its_true_size():
    """A tadpole 6 mm long with eyes 2 mm apart near the dish wall, filmed through the Wide lens."""
    shape, k = (2028, 2704), M.WIDE_LENS_K
    c = np.array([1352.0, 1014.0])
    hd = np.hypot(2704, 2028) / 2

    def bend(pu):  # undistorted -> lens picture
        pu = np.atleast_2d(pu)
        out = []
        for p in pu:
            v = p - c
            s = 1.0
            for _ in range(60):
                s = 1 + k * (s * np.linalg.norm(v) / hd) ** 2
            out.append(c + v * s)
        return np.array(out)

    ppm_u = 9.0  # undistorted pixels per mm; the dish (138 mm) centered in the picture
    circ_u = c + 69 * ppm_u * np.column_stack([np.cos(np.linspace(0, 6.28, 400)), np.sin(np.linspace(0, 6.28, 400))])
    circ_d = bend(circ_u)
    r_d = np.mean(np.linalg.norm(circ_d - c, axis=1))
    arena = Arena(c[0], c[1], r_d, diameter_mm=138.0)
    n = 50
    h_u = np.tile(c + [0, 60 * ppm_u], (n, 1))  # 9 mm from the wall, eye line radial, body along the wall
    p_u = {"head": h_u, "body": h_u + [2 * ppm_u, 0], "tail": h_u + [6 * ppm_u, 0],
           "left_eye": h_u + [0, -ppm_u], "right_eye": h_u + [0, ppm_u]}
    p_d = {kk: bend(v) for kk, v in p_u.items()}
    params = AnalysisParams()
    corrected = M.body_size(p_d, np.nan, None, arena, params, shape)
    assert corrected["eye_distance_mm"] == pytest.approx(2.0, rel=0.02)
    assert corrected["body_length_mm"] == pytest.approx(6.0, rel=0.02)
    params.morphology.lens_k = 0
    raw = M.body_size(p_d, np.nan, None, arena, params, shape)
    assert raw["eye_distance_mm"] < 1.85  # uncorrected, the radial eye line reads small


def _frames(n=600, fps=30.0):
    pts = _pts(n)
    h, b, t = pts["head"], pts["body"], pts["tail"]
    df = pd.DataFrame({"valid": True, "interpolated": False, "head_x_px": h[:, 0], "head_y_px": h[:, 1],
                       "body_x_px": b[:, 0], "body_y_px": b[:, 1], "tail_x_px": t[:, 0], "tail_y_px": t[:, 1],
                       "eye_sep_rel": 1.0})
    df.attrs["fps"] = fps
    return df


def test_odd_shape_needs_two_of_three():
    df = _frames()
    df.loc[100:139, "eye_sep_rel"] = 0.3  # eyes only (a tilted head): not odd
    df.loc[300:359, "eye_sep_rel"] = 0.3  # eyes and eyes-to-gut: odd (a mark)
    df.loc[300:359, ["body_x_px", "body_y_px"]] = df.loc[300:359, ["head_x_px", "head_y_px"]].to_numpy() + [0, 4]
    sc = M.shape_columns(df, AnalysisParams())
    assert not sc["shape_odd"][100:140].any()
    assert sc["shape_odd"][300:360].all()
    assert sc["shape_odd"].sum() == 60
    for col, v in sc.items():
        df[col] = v.to_numpy()
    st = M.odd_shape_stretches(df, AnalysisParams())
    assert len(st) == 1
    s, e, med = st[0]
    assert abs(s - 300) <= 15 and abs(e - 360) <= 15
    assert med["eye_sep_rel"] == pytest.approx(0.3)
    assert M.frac_shape_odd(df) == pytest.approx(0.1)


def test_odd_stretches_close_together_are_one_row():
    df = _frames(n=900)
    for a in (100, 190):  # two 1.5 s odd stretches 1.5 s apart
        df.loc[a:a + 44, "eye_sep_rel"] = 0.3
        df.loc[a:a + 44, ["tail_x_px", "tail_y_px"]] = df.loc[a:a + 44, ["head_x_px", "head_y_px"]].to_numpy() + [0, 25]
    for col, v in M.shape_columns(df, AnalysisParams()).items():
        df[col] = v.to_numpy()
    assert len(M.odd_shape_stretches(df, AnalysisParams())) == 1
    p = AnalysisParams()
    p.morphology.odd_shape_min_s = 0
    assert M.odd_shape_stretches(df, p) == []  # 0 = not listed


def test_size_flags():
    rng = np.random.default_rng(1)
    n = 60
    d = pd.DataFrame({"trial": [f"t{i}" for i in range(n)], "body_length_mm": rng.normal(7.5, 0.3, n),
                      "eye_distance_mm": rng.normal(2.6, 0.1, n), "qc_frac_shape_odd": 0.004,
                      "tadpole": [str(i) for i in range(n)], "date": "2024-01-01"})
    d.loc[3, "body_length_mm"] = 12.0  # far too long
    d.loc[5, "eye_distance_mm"] = 1.6  # narrow head
    d.loc[7, "qc_frac_shape_odd"] = 0.2
    d.loc[9, ["tadpole", "date"]] = ["8", "2024-01-02"]  # tadpole 8 again a day later, 20 % smaller all over
    d.loc[9, ["body_length_mm", "eye_distance_mm"]] = d.loc[8, ["body_length_mm", "eye_distance_mm"]].to_numpy() * 0.8
    d["body_length_eye_ratio"] = d.body_length_mm / d.eye_distance_mm
    f = M.size_flags(d)
    got = set(zip(f.trial, f.check))
    assert ("t3", "body length") in got and ("t3", "proportions") in got
    assert ("t5", "eye distance") in got and ("t5", "proportions") in got
    assert ("t7", "odd shape") in got
    assert ("t9", "size vs earlier trial") in got
    assert not any(t in ("t0", "t1", "t2") for t in f.trial)


def test_size_flag_shows_the_pi_change():
    # a size drop that comes with a PI drop: the flag says how much of it goes with the PI (light/dark)
    d = pd.DataFrame({"trial": ["a", "b"], "test": "LvD", "tadpole": ["1", "1"], "date": ["2024-01-01", "2024-01-02"],
                      "body_length_mm": [8.0, 6.6], "eye_distance_mm": [2.7, 2.2], "roi_frac_time": [0.7, 0.1]})
    f = M.size_flags(d)
    row = f[f.check == "size vs earlier trial"].iloc[0]
    assert row.trial == "b" and "PI 0.70 -> 0.10" in row.details and "-6%" in row.details


@pytest.fixture(scope="module")
def analysed():
    t = simulate(duration_s=120, seed=4)
    layout = ArenaLayout(t.arena, halves(t.arena, 180.0, ("light", "dark")))
    params = AnalysisParams(arena_diameter_mm=t.arena.diameter_mm)
    return analyze_pose(t.pose, layout, params, "syn", None, t.background)


def test_pipeline_reports_sizes(analysed):
    m = analysed.metrics
    for k in ("body_length_mm", "eye_distance_mm", "body_length_eye_ratio", "qc_frac_shape_odd", "mm_per_bl",
              "qc_lens_k"):
        assert k in m
    assert m["qc_lens_k"] == 0.0
    # no lens bend: the size is the BL the speeds are measured in
    assert m["body_length_mm"] == pytest.approx(m["mm_per_bl"])
    assert m["qc_frac_shape_odd"] < 0.02
    for col in ("head_len_rel", "body_path_rel", "shape_odd"):
        assert col in analysed.frames
