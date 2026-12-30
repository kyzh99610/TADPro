"""The group reports say no more than the numbers do."""
import numpy as np
import pandas as pd
import pytest

from tadpole_behavior import app_core as core
from tadpole_behavior import compare_groups as G
from tadpole_behavior import database as D
from tadpole_behavior import refresh
from tadpole_behavior.profiles import cv_table
from test_app_tidy import _results

HIDDEN = "visible area only (the dark is hidden)"


def two_groups(n=30, seed=0):
    """Two groups that differ in PI; the speed goes with the PI only, the turns differ beyond it."""
    rng = np.random.default_rng(seed)
    g = np.array(["a"] * n + ["b"] * n)
    pi = np.clip(np.where(g == "a", 0.55, 0.3) + rng.normal(0, 0.12, 2 * n), 0.02, 0.98)
    return pd.DataFrame({"trial": [f"t{i}" for i in range(2 * n)], "group": g, "roi_frac_time": pi,
                         "mean_speed_mm_s": 30 - 30 * pi + rng.normal(0, 2, 2 * n),
                         "swim_starts_per_min": 10 - 5 * pi + np.where(g == "a", 5, 0) + rng.normal(0, 1, 2 * n),
                         "visible_time_s": 400.0, "analysis_scope": HIDDEN})


def test_a_difference_the_pi_explains_is_named_as_such():
    res, *_ = G.compare(two_groups(), "group")
    r = res.set_index("column")
    assert r.loc["mean_speed_mm_s", "p"] < 0.001 and r.loc["mean_speed_mm_s", "p_beyond_pi"] > 0.05
    assert r.loc["swim_starts_per_min", "p_beyond_pi"] < 0.001
    assert np.isnan(r.loc["roi_frac_time", "p_beyond_pi"])
    assert np.isnan(G.p_beyond_pi([1, 2, 3], [0.1, 0.2, 0.3], ["a", "b", "a"]))  # too few


def test_too_few_tadpoles_are_not_a_no():
    assert G.lowest_p("Wilcoxon signed-rank (same animals)", [4]) == pytest.approx(0.125)
    assert G.lowest_p("Mann-Whitney U", [3, 3]) == pytest.approx(0.1)
    assert G.lowest_p("Mann-Whitney U", [4, 4]) < 0.05 and G.lowest_p("paired t-test (same animals)", [4]) == 0
    assert G.verdict(0.125, 0.3, True, True) == "too few to tell" and G.verdict(0.125, 0.3, True, False) == "No"


def pairs(n=8):
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"trial": [f"t{i}{w}" for w in "ab" for i in range(n)], "animal": [f"t{i}" for i in range(n)] * 2,
                       "phase": ["after"] * n + ["before"] * n, "roi_zone": "light", "roi_frac_time": rng.uniform(0.2, 0.8, 2 * n),
                       "mean_speed_mm_s": np.r_[rng.uniform(2, 4, n), rng.uniform(8, 12, n)], "latency_s_light": 3.0,
                       "visible_time_s": 400.0, "analysis_scope": HIDDEN})
    df.loc[0:1, ["mean_speed_mm_s", "latency_s_light"]] = np.nan  # two never in the light afterwards ...
    df.loc[n:n + 1, "mean_speed_mm_s"] = 40.0  # ... which were the fastest before
    return df


def test_means_of_a_paired_page_are_of_the_pairs():
    df = pairs()
    df["latency_roi"] = G._latency_roi(df)
    res, per, notes = G.compare(df, "phase", "animal")
    p = per.set_index(["column", "group"])
    assert p.loc[("mean_speed_mm_s", "before"), "n"] == 6 and p.loc[("mean_speed_mm_s", "before"), "mean"] < 12
    assert p.loc[("roi_frac_time", "before"), "n"] == 8 and any("both times" in x for x in notes)
    lat = p.loc["latency_roi"]
    assert lat.loc["before", ["never_entered", "of"]].tolist() == [0, 8]
    assert lat.loc["after", ["never_entered", "of"]].tolist() == [2, 8]


def test_the_spread_test_for_pairs_and_groups():
    rng = np.random.default_rng(0)
    n = 30
    base = rng.normal(0, 1, n)
    ms = [("x", "x", "", ""), ("y", "y", "", "")]
    df = pd.DataFrame({"animal": [f"t{i}" for i in range(n)] * 2, "phase": ["before"] * n + ["after"] * n,
                       "x": np.r_[10 + base, 10 + 6 * rng.normal(0, 1, n)], "y": np.r_[10 + base, 12 + base + rng.normal(0, 0.3, n)]})
    for pair in ("animal", None):
        t = cv_table(df, "phase", ms, pair).drop_duplicates("column").set_index("column")
        assert t.loc["x", "q (equal spread)"] < 0.01 and t.loc["y", "q (equal spread)"] > 0.05


def test_a_group_named_none_or_na_is_a_group(tmp_path):
    f = tmp_path / "data.csv"
    pd.DataFrame({"trial": ["a", "b", "c"], "status": "ok", "drug": ["None", "NA", ""], "roi_frac_time": 0.3}).to_csv(f, index=False)
    df, _ = G.load_summary(f)
    assert df["drug"].fillna("").tolist() == ["None", "NA", ""]


# ---------------------------------------------------------------- the reports from the database
@pytest.fixture
def db(tmp_path):
    names = [f"tad{k}_LvD_10-{day}-24" for k in range(450, 456) for day in (1, 2)]  # each tadpole on two days
    d = tmp_path / "db"
    D.add_results(_results(tmp_path / "results" / "2024-10-28 LvD - x", names), d, log=lambda *_: None)
    df, _ = D.table(d)
    for key in df["key"]:
        D.set_factor([key], "drug_phase", "after" if "_10-2-24" in key else "before", d)
        D.set_factor([key], "drug", "pCPA", d)
    return d


def test_the_same_tadpoles_in_both_groups_are_paired_without_asking(db):
    page = D.compare_report("LvD", "drug_phase", None, db).read_text(encoding="utf-8")
    assert "compared paired by tadpole" in page and "same tadpoles" in page


def test_two_drugs_are_not_mixed_in_one_before_and_after(db):
    df, _ = D.table(db)
    D.set_factor(df["key"][:4].tolist(), "drug", "FLX", db)
    with pytest.raises(ValueError, match="more than one drug"):
        D.compare_report("LvD", "drug_phase", None, db)
    D.set_factor(df["key"].tolist(), "drug", "pCPA", db)
    D.set_factor(df["key"][:4].tolist(), "mating", "IVF", db)
    with pytest.raises(ValueError, match="IVF and naturally mated"):
        D.compare_report("LvD", "drug_phase", None, db)


def test_a_trial_2_that_was_the_first_of_its_test_is_said(tmp_path):
    d = tmp_path / "db"
    quiet = {"log": lambda *_: None}
    D.add_results(_results(tmp_path / "r" / "a", ["tad403_GvL_trial1_6-4-24"], test="GvL"), d, **quiet)
    D.add_results(_results(tmp_path / "r" / "b", ["tad403_LvD_trial2_6-5-24", "tad404_LvD_trial1_6-5-24"]), d, **quiet)
    _, notes = D.first_tests(D.table(d, "LvD")[0])
    said = next(n for n in notes if "Trial 2 or later" in n)
    assert "the Trial 1 is a GvL test" in said and "type trial_no 1" in said


def test_age_groups_are_named_after_the_ages_in_them():
    assert D._age_labels(pd.Series([10, 11, 12, 15, 20]), [0, 11.5, 12.5, 14.5, 99])[:2] == ["10-11 dpf", "12 dpf"]
    assert D._age_labels(pd.Series([10, 11, 12, 15, 20]), [0, 11.5, 12.5, 14.5, 99])[3] == "15-20 dpf"


# ---------------------------------------------------------------- the earlier copy of a report
def test_the_earlier_report_comes_back_when_the_new_one_cannot_be_made(db, monkeypatch):
    page = core.make_report("compare", ("drug_phase", None), "LvD", db, None)
    before = page.read_bytes()
    real = G.write_comparison

    def breaks(*a, **k):
        (k["out_dir"] / "half.html").write_text("half")
        raise ValueError("too few")

    monkeypatch.setattr(G, "write_comparison", breaks)
    with pytest.raises(core.UserError, match="too few"):
        core.make_report("compare", ("drug_phase", None), "LvD", db, None)
    assert page.read_bytes() == before and not (page.parent / "half.html").exists()
    assert not (db / refresh.EARLIER).exists()
    monkeypatch.setattr(G, "write_comparison", real)
    assert core.make_report("compare", ("drug_phase", None), "LvD", db, None) == page
    assert not (db / refresh.EARLIER).exists()


def test_a_report_whose_program_was_ended_comes_back(db):
    final = db / D.REPORTS / D.TEST_FOLDERS["LvD"] / "Age"
    aside = db / refresh.EARLIER / D.TEST_FOLDERS["LvD"] / "Age"
    aside.mkdir(parents=True)
    (aside / "age.html").write_text("earlier")
    final.mkdir(parents=True)
    (final / "data.csv").write_text("half")  # no page yet
    refresh.settle(db, True)
    assert [p.name for p in final.iterdir()] == ["age.html"] and not (db / refresh.EARLIER).exists()
