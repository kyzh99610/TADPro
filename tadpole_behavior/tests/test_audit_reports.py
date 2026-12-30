"""Audit fixes in the reports: units in light/dark (dark hidden), false-discovery-rate correction across
measures, tadpoles that never entered the ROI, p-value wording, effect-size labels, page header, and the
PI / preference_index definitions."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior.compare_groups import (MEASURES, _bh, _fmt_p, cliffs_size, compare, fmt_p, sentence,
                                             write_comparison)

HIDDEN = "visible area only (dark zone: occupancy inferred, no movement data)"


# ----------------------------------------------------------------------------- 1. units in light/dark
def _fake_trial(label, scope="", **vals):
    s = {"roi_frac_time": 0.4, "frac_time_swimming": 0.3, "frac_time_stalled": 0.5, "frac_time_edge": 0.7,
         "analysis_scope": scope, **vals}
    return SimpleNamespace(s=pd.Series(s, dtype=object), roi="light", other="dark", label=label, trial=label,
                           too_little_seen=False, df=pd.DataFrame())


def _units(T):
    from tadpole_behavior.plain_report import _measures

    tab = _measures(T)
    return dict(zip(tab["Measure"], tab["Unit"])), tab


def test_light_dark_shares_are_of_the_time_seen():
    units, _ = _units([_fake_trial("1", HIDDEN)])
    for m in ("Time swimming", "Time sitting still", "Time along the wall"):
        assert units[m] == "% of the time it could be seen", m
    assert units["Time in the light quarter"] == "% of the trial"  # the PI is still a share of the trial
    units, _ = _units([_fake_trial("1")])  # whole dish seen: shares of the trial
    for m in ("Time swimming", "Time sitting still", "Time along the wall"):
        assert units[m] == "% of the trial", m


def test_missing_thirds_show_a_dash_not_nan():
    _, tab = _units([_fake_trial("1"), _fake_trial("2", roi_frac_time_part1=0.4, roi_frac_time_part3=0.3)])
    row = tab[tab["Measure"].str.contains("first / middle / last third")].iloc[0]
    assert row["Tadpole 1"] == "–"
    assert row["Tadpole 2"] == "40% / – / 30%"
    assert "nan%" not in " ".join(str(v) for v in tab["Tadpole 1"]) + " ".join(str(v) for v in tab["Tadpole 2"])


def test_time_course_titles_follow_the_hidden_flag():
    from tadpole_behavior.plots import time_course_panels

    bins = pd.DataFrame({"bin_start_s": [0.0, 60.0], "bin_end_s": [60.0, 120.0], "frac_time_light": [0.5, 0.6],
                         "frac_time_edge": [0.4, 0.5], "distance_bl": [10.0, 12.0], "n_swim_starts": [3, 4],
                         "frac_time_stalled": [0.2, 0.3]})
    hid = {t.split(" (")[0]: t for _, t, *_ in time_course_panels(bins, "light", hidden=True)}
    assert hid["Time along the wall"] == "Time along the wall (% of the time it could be seen that minute)"
    assert hid["Time sitting still"] == "Time sitting still (% of the time it could be seen that minute)"
    assert hid["Time in the light quarter"].endswith("(% of the minute)")  # time in the ROI: the whole minute
    seen = {t.split(" (")[0]: t for _, t, *_ in time_course_panels(bins, "light")}
    assert seen["Time along the wall"] == "Time along the wall (% of the minute)"
    assert seen["Time sitting still"] == "Time sitting still (% of the minute)"
    # no ROI: the area-corrected index, named so it is not taken for the lab's PI
    no_roi = time_course_panels(bins.drop(columns="frac_time_light").assign(preference_index=[0.1, 0.2]))
    assert no_roi[0][1].startswith("Area-corrected preference index")


# ----------------------------------------------------------------------------- 2. BH across measures
def test_bh_q_values_known_example():
    p = [0.002, 0.004, 0.006, 0.01] + [0.5 + 0.02 * i for i in range(20)]  # 24 measures
    q = _bh(p)
    assert q[:4] == pytest.approx([0.048, 0.048, 0.048, 0.06])
    order = np.argsort(p)
    assert np.all(np.diff(np.asarray(q)[order]) >= -1e-12)  # monotone in the order of p
    assert max(q) <= 1.0
    assert _bh([0.01, np.nan, 0.04]) == pytest.approx([0.02, np.nan, 0.04], nan_ok=True)  # NaN kept


def _summary(never_dense=0, groups=(("Dense", 0.3), ("Sparse", 0.0)), n=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g, shift in groups:
        for k in range(n):
            lat = float(rng.uniform(0, 60))
            if g == "Dense" and k < never_dense:
                lat = np.nan  # never entered the ROI
            rows.append({"trial": f"{g}{k}", "status": "ok", "condition": g, "tadpole": f"t{k}",
                         "roi_frac_time": float(np.clip(0.25 + shift + rng.normal(0, 0.08), 0, 1)),
                         "roi_n_visits": int(rng.integers(10, 30)), "roi_area_frac": 0.25, "roi_zone": "light",
                         "latency_s_light": lat, "frac_time_edge": float(rng.uniform(0.5, 0.9))})
    return pd.DataFrame(rows)


def _row(res, col):
    return res[res["column"] == col].iloc[0]


def test_compare_corrects_across_measures_with_bh():
    res, per, _ = compare(_summary(), "condition")
    assert "q" in res.columns and "p_holm" not in res.columns
    assert res["q"].tolist() == pytest.approx(_bh(res["p"].tolist()), nan_ok=True)
    line = sentence(_row(res, "roi_frac_time"), per, "condition")
    assert "false discovery rate" in line and "q " in line


# ----------------------------------------------------------------------------- 3. never entered the ROI
def test_latency_says_how_many_never_entered(tmp_path):
    s = _summary(never_dense=3)
    res, per, _ = compare(s, "condition")
    r = _row(res, "latency_roi")
    assert r["never_entered"] == "Sparse 0 of 10; Dense 3 of 10"
    lat = per[per["column"] == "latency_roi"].set_index("group")
    assert lat.loc["Dense", "never_entered"] == 3 and lat.loc["Dense", "n"] == 7
    # the latency values themselves are unchanged: the mean of those that entered
    dense = pd.to_numeric(s.loc[s["condition"] == "Dense", "latency_s_light"])
    assert lat.loc["Dense", "mean"] == pytest.approx(dense.mean())
    assert "Never entered the ROI" in sentence(r, per, "condition")
    assert _row(res, "roi_frac_time")["never_entered"] == ""  # only for the latency
    s.to_csv(tmp_path / "summary.csv", index=False)
    text = write_comparison(tmp_path, "condition").read_text(encoding="utf-8")
    assert "never entered the ROI: 3 of 10" in text and "Dense 3 of 10" in text


# ----------------------------------------------------------------------------- 5. cleanup
def test_p_values_read_with_their_operator():
    assert fmt_p(0.0004) == "p < 0.001"
    assert fmt_p(0.012) == "p = 0.012"
    assert fmt_p(0.03, "q") == "q = 0.030"
    assert fmt_p(0.0497) == "p = 0.0497"  # just under 0.05: never "p = 0.050"
    assert fmt_p(0.0495) == "p = 0.0495"
    assert fmt_p(0.049999) == "p = 0.0499"  # cut, not rounded up to 0.05
    assert fmt_p(0.05) == "p = 0.050"
    assert fmt_p(np.nan) == "p = –"
    assert _fmt_p(0.0004) == "< 0.001"  # value alone, for callers that write "p = " themselves
    res, per, _ = compare(_summary(groups=(("Dense", 0.5), ("Sparse", 0.0)), n=12), "condition")
    text = " ".join(sentence(r, per, "condition") for _, r in res.iterrows())
    assert "p = <" not in text and "q = <" not in text
    assert "p < 0.001" in text  # the big PI difference


def test_cliffs_delta_size_labels():
    assert cliffs_size(0.10) == "negligible" and cliffs_size(-0.146) == "negligible"
    assert cliffs_size(0.147) == "small" and cliffs_size(0.32) == "small"
    assert cliffs_size(0.40) == "medium" and cliffs_size(-0.5) == "large"
    res, per, _ = compare(_summary(), "condition")
    r = _row(res, "roi_frac_time").copy()
    r["effect"] = 0.05
    assert "(negligible;" in sentence(r, per, "condition")


def test_page_header_counts_grouped_rows_in_group_order(tmp_path):
    s = _summary(groups=(("Dense", 0.3), ("Sparse", 0.0), ("Single", 0.1)), n=5)
    extra = s.iloc[:2].copy()
    extra["trial"] = ["x1", "x2"]
    extra["condition"] = ["", np.nan]  # no group value: not counted
    pd.concat([s, extra]).to_csv(tmp_path / "summary.csv", index=False)
    text = write_comparison(tmp_path, "condition").read_text(encoding="utf-8")
    assert "15 trials: Single (5), Sparse (5), Dense (5)." in text


def test_pi_definitions_say_known_position():
    from tadpole_behavior.glossary import ABBREVIATIONS
    from tadpole_behavior.results_book import KEY

    key = dict(ABBREVIATIONS)
    assert "known position" in key["PI"] and "tracking was lost" in key["PI"]
    assert "not the lab's PI" in key["preference_index"] and "area-corrected" in key["preference_index"]
    assert "known position" in next(t for c, _, t in KEY if c == "roi_frac_time")
    assert "known position" in next(n for c, n, *_ in MEASURES if c == "roi_frac_time")
    assert "negligible" in key["Cliff's delta"]
    assert any("false-discovery-rate" in v for v in key.values())


def test_comparison_figure_carries_significance_labels(tmp_path):
    """The comparison keeps each tested pair's p for the figure (2 groups: the test; 3+: Holm-corrected pairs),
    shown as stars / ns above the panels; the Excel sheet does not get the internal column."""
    import numpy as np
    import pandas as pd

    from tadpole_behavior import compare_groups as cg

    assert [cg.p_stars(p) for p in (0.0005, 0.005, 0.03, 0.2, float("nan"))] == ["***", "**", "*", "ns", ""]
    rng = np.random.default_rng(1)
    n = 8
    s = pd.DataFrame({"trial": [f"t{i}" for i in range(3 * n)], "status": "ok",
                      "group": ["single"] * n + ["sparse"] * n + ["dense"] * n,
                      "roi_zone": "light", "roi_frac_time": np.r_[rng.uniform(0.6, 0.9, n), rng.uniform(0.3, 0.5, n),
                                                                   rng.uniform(0.0, 0.2, n)],
                      "roi_n_visits": rng.integers(5, 40, 3 * n)})
    res, _, _ = cg.compare(s, "group")
    pi = res.set_index("column").loc["roi_frac_time"]
    assert len(pi["_pairs"]) == 3 and all(len(t) == 3 for t in pi["_pairs"])
    two, _, _ = cg.compare(s[s.group != "sparse"], "group")
    assert len(two.set_index("column").loc["roi_frac_time", "_pairs"]) == 1
    f = tmp_path / "s.csv"
    s.to_csv(f, index=False)
    page = cg.write_comparison(f, "group", out_dir=tmp_path / "out")
    assert (tmp_path / "out" / "group_comparison_group.png").exists() and page.exists()
    book = pd.read_excel(next((tmp_path / "out").glob("*.xlsx")), sheet_name="All statistics")
    assert "_pairs" not in book.columns
