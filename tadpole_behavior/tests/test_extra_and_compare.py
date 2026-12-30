"""Preference over time, circling, exploration, and the group comparison."""

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior.arena import Arena
from tadpole_behavior.compare_groups import cliffs_delta, compare, group_columns, holm, write_comparison
from tadpole_behavior.extra_metrics import circling_metrics, exploration_metrics, time_course_metrics

FPS, C, R, BL = 10.0, 500.0, 400.0, 40.0


def _df(x, y, **cols):
    df = pd.DataFrame({"x_px": x, "y_px": y, **cols})
    df.attrs.update(fps=FPS, body_length_px=BL)
    return df


def test_time_course_thirds_and_change():
    z = np.array(["light"] * 300 + ["dark"] * 600)
    m = time_course_metrics(_df(np.zeros(900), np.zeros(900), zone=z), "light")
    assert m["roi_frac_time_part1"] == 1.0 and m["roi_frac_time_part3"] == 0.0
    assert m["roi_frac_change_last_vs_first"] == -1.0
    # mostly untracked third -> not reported
    z2 = z.copy()
    z2[600:850] = ""
    assert np.isnan(time_course_metrics(_df(np.zeros(900), np.zeros(900), zone=z2), "light")["roi_frac_time_part3"])


def test_circling_counts_laps_and_direction():
    n = 1200  # 2 laps in 120 s
    th = np.linspace(0, 4 * np.pi, n)  # increasing angle = clockwise on screen (y down)
    x, y = C + 0.9 * R * np.cos(th), C + 0.9 * R * np.sin(th)
    df = _df(x, y, swimming=np.ones(n, bool), in_edge=np.ones(n, bool))
    m = circling_metrics(df, Arena(C, C, R))
    assert m["wall_laps"] == pytest.approx(2, abs=0.01) and m["wall_laps_clockwise"] == pytest.approx(2, abs=0.01)
    assert m["circling_index"] == pytest.approx(-1)
    m2 = circling_metrics(_df(x[::-1], y[::-1], swimming=np.ones(n, bool), in_edge=np.ones(n, bool)), Arena(C, C, R))
    assert m2["circling_index"] == pytest.approx(1)
    # not swimming along the wall -> not counted
    m3 = circling_metrics(_df(x, y, swimming=np.zeros(n, bool), in_edge=np.ones(n, bool)), Arena(C, C, R))
    assert m3["wall_laps"] == 0


def test_exploration_one_spot_vs_everywhere():
    n = 1200
    still = exploration_metrics(_df(np.full(n, C), np.full(n, C)), Arena(C, C, R), BL)
    assert still["arena_coverage"] < 0.01 and still["spatial_evenness"] == pytest.approx(0)
    rng = np.random.default_rng(1)
    r = R * np.sqrt(rng.uniform(0, 1, 20000))
    a = rng.uniform(0, 2 * np.pi, 20000)
    df = _df(C + r * np.cos(a), C + r * np.sin(a))
    df.attrs["fps"] = 100.0
    every = exploration_metrics(df, Arena(C, C, R), BL)
    assert every["arena_coverage"] > 0.9 and every["spatial_evenness"] > 0.9


def test_holm_and_cliffs_delta():
    assert holm([0.01, 0.04, np.nan, 0.03]) == pytest.approx([0.03, 0.06, np.nan, 0.06], nan_ok=True)
    assert cliffs_delta(np.array([3.0, 4]), np.array([1.0, 2])) == 1.0


def _summary(seed=0, effect=0.3):
    rng = np.random.default_rng(seed)
    rows = []
    for g, shift in (("Dense", effect), ("Sparse", 0.0)):
        for k in range(10):
            rows.append({"trial": f"{g}{k}", "status": "ok", "condition": g, "tadpole": f"t{k}",
                         "roi_frac_time": float(np.clip(0.25 + shift + rng.normal(0, 0.08), 0, 1)),
                         "roi_n_visits": int(rng.integers(10, 30)), "roi_area_frac": 0.25, "roi_zone": "light",
                         "latency_s_light": float(rng.uniform(0, 60)), "frac_time_edge": float(rng.uniform(0.5, 0.9))})
    return pd.DataFrame(rows)


def test_compare_two_groups_finds_the_difference():
    s = _summary()
    assert group_columns(s) == ["condition", "tadpole"]  # fewest groups first; IDs repeat across groups
    res, per, notes = compare(s, "condition")
    r = res.set_index("column").loc["roi_frac_time"]
    assert r["test"] == "Mann-Whitney U" and r["p"] < 0.01 and r["effect"] > 0.5  # groups go sparse -> dense: Dense higher
    assert "Dense: mean" in r["vs_chance"] and "±" in r["vs_chance"] and "above chance" in r["vs_chance"]
    assert res.set_index("column").loc["roi_n_visits", "p"] > 0.01
    assert set(per["group"]) == {"Dense", "Sparse"}
    assert {"mean", "sem"} <= set(per.columns)
    # same animals in both groups -> paired test, chosen as in Barrus et al. 2026 (normal data -> t-test)
    res2, _, _ = compare(s, "condition", pair="tadpole")
    r2 = res2.set_index("column").loc["roi_frac_time"]
    assert r2["test"] == "paired t-test (same animals)" and r2["p"] < 0.01 and r2["effect"] > 0  # mean change sparse -> dense


def test_paired_test_follows_the_lab_rule():
    from tadpole_behavior.labstats import fmt_mean_sem, mean_sem, paired_test

    rng = np.random.default_rng(3)
    b = rng.normal(10, 1, 12)
    t = paired_test(b, b - 2 + rng.normal(0, 0.3, 12))
    assert t["test"] == "paired t-test" and t["p"] < 0.001 and t["down"] == 12
    assert t["mean_change"] == pytest.approx(-2, abs=0.3)
    skewed = np.r_[np.zeros(9), 50.0, 60.0, 70.0]  # not normal -> Wilcoxon
    t2 = paired_test(skewed + 1, skewed + 2)
    assert t2["test"] == "Wilcoxon signed-rank" and t2["up"] == 12
    assert paired_test([1, 2], [2, 3])["test"] == ""  # too few pairs
    m, se, n = mean_sem([1.0, 2.0, 3.0, np.nan])
    assert (m, n) == (2.0, 3) and se == pytest.approx(1 / np.sqrt(3))
    assert fmt_mean_sem([0.1, 0.2, 0.3], scale=100, nd=0, unit="%") == "20 ± 6%"


def test_compare_three_groups_and_files(tmp_path):
    s = _summary()
    s.loc[s.index[:5], "condition"] = "Individual"
    s.to_csv(tmp_path / "summary.csv", index=False)
    p = write_comparison(tmp_path, "condition")
    assert p.exists() and (tmp_path / "group_comparison_condition.xlsx").exists()
    text = p.read_text(encoding="utf-8")
    assert "Kruskal-Wallis" in text and "Preference index (PI" in text
    with pytest.raises(ValueError):
        write_comparison(tmp_path, "no_such_column")
