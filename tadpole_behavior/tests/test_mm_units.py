"""Tadpoles compared in mm and mm/s, not body lengths."""
import numpy as np
import pandas as pd

from tadpole_behavior.metrics import add_mm_twin_columns, add_mm_twins, is_bl_unit, mm_twin


def test_mm_twin_names():
    assert mm_twin("p95_speed_bl_s") == "p95_speed_mm_s"
    assert mm_twin("mean_speed_bl_s_light") == "mean_speed_mm_s_light"
    assert mm_twin("post_entry_speed_bl_s_roi") == "post_entry_speed_mm_s_roi"
    assert mm_twin("distance_bl_green") == "distance_mm_green"
    assert mm_twin("total_distance_bl") == "total_distance_mm"
    assert mm_twin("roi_median_max_depth_bl") == "roi_median_max_depth_mm"
    for keep in ("edge_band_bl", "median_eye_sep_bl", "mm_per_bl", "mean_speed_mm_s", "roi_frac_time",
                 "qc_body_length_px"):
        assert not is_bl_unit(keep)


def test_add_mm_twins_fills_only_missing():
    m = {"mm_per_bl": 7.5, "p95_speed_bl_s": 2.0, "mean_speed_bl_s": 1.0, "mean_speed_mm_s": 7.4,
         "distance_bl_light": np.nan, "median_eye_sep_bl": 0.3}
    add_mm_twins(m)
    assert m["p95_speed_mm_s"] == 15.0
    assert m["mean_speed_mm_s"] == 7.4  # an existing value is kept
    assert np.isnan(m["distance_mm_light"])
    assert "median_eye_sep_mm" not in m
    n = {"mm_per_bl": np.nan, "p95_speed_bl_s": 2.0}
    assert "p95_speed_mm_s" not in add_mm_twins(n)  # no dish scale: no mm value


def test_add_mm_twin_columns():
    df = pd.DataFrame({"mm_per_bl": [8.0, 6.0, np.nan], "roi_median_entry_speed_bl_s": [1.0, 2.0, 3.0],
                       "mean_speed_bl_s": [1.0, 1.0, 1.0], "mean_speed_mm_s": [8.1, np.nan, np.nan]})
    out = add_mm_twin_columns(df)
    assert out["roi_median_entry_speed_mm_s"].tolist()[:2] == [8.0, 12.0]
    assert np.isnan(out["roi_median_entry_speed_mm_s"].iloc[2])
    assert out["mean_speed_mm_s"].tolist()[:2] == [8.1, 6.0]


def test_pi_links_leaves_out_body_length_units():
    from tadpole_behavior.database import pi_links

    rng = np.random.default_rng(0)
    n = 30
    pi = rng.uniform(0, 1, n)
    df = pd.DataFrame({"roi_frac_time": pi, "mean_speed_bl_s": 2 - pi + rng.normal(0, .1, n),
                       "mean_speed_mm_s": 15 - 7 * pi + rng.normal(0, 1, n), "trial": [f"t{i}" for i in range(n)]})
    num = pi_links(df, [], "roi_frac_time")[3]
    assert "mean_speed_mm_s" in set(num["column"])
    assert "mean_speed_bl_s" not in set(num["column"])
