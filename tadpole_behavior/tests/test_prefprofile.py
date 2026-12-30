"""How each tadpole prefers or avoids (prefprofile.py): read against the control tadpoles only, every tadpole
profiled (controls, IVF, after a drug), the route to the PI, the lean of each behaviour, the report files."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior import database
from tadpole_behavior.prefprofile import explain, percentile, profile_reference, profiles_report

QUIET = lambda *_: None  # noqa: E731


def _db(tmp_path: Path) -> Path:
    """20 control tadpoles where a high PI goes with long bouts and slow swimming, plus 2 IVF and 2 after pCPA."""
    rng = np.random.default_rng(3)
    ctrl = [f"single{100 + i}_Trial1_10-1-24" for i in range(20)]
    other = ["LabAIVF_501_LvD_11-24-24", "LabAIVF_502_LvD_11-24-24", "tad381_LvD_pre-pCPA_04-14-24",
             "tad381_LvD_pCPAtreated_04-15-24"]
    trials = ctrl + other
    pi = np.r_[np.linspace(0.05, 0.95, 20), [0.02, 0.9, 0.5, 0.97]]
    n = len(trials)
    d = pd.DataFrame({"trial": trials, "status": "ok", "detected_test": "LvD", "roi_zone": "light",
                      "roi_area_frac": 0.25, "roi_frac_time": pi,
                      "roi_n_visits": np.round(30 - 15 * pi + rng.normal(0, 2, n)),
                      "roi_mean_visit_s": 5 + 120 * pi ** 2 + rng.normal(0, 2, n),
                      "mean_speed_mm_s": 12 - 9 * pi + rng.normal(0, 0.5, n),
                      "frac_time_stalled": 0.1 + 0.6 * pi + rng.normal(0, 0.03, n),
                      "frac_time_edge": rng.uniform(0.4, 0.9, n), "tracking_model": "tadpole_v3"})
    run = tmp_path / "run"
    run.mkdir()
    d.to_csv(run / "summary.csv", index=False)
    db = tmp_path / "db"
    database.add_results(run, db, log=QUIET)
    return db


def test_percentile_is_mid_rank():
    ref = np.arange(1, 11, dtype=float)
    assert percentile(5.5, ref) == 50 and percentile(0, ref) == 0 and percentile(11, ref) == 100
    assert np.isnan(percentile(np.nan, ref)) and np.isnan(percentile(1, ref[:3]))


def test_reference_is_controls_only_and_every_tadpole_is_profiled(tmp_path):
    db = _db(tmp_path)
    ref = profile_reference("LvD", db)
    assert ref["n"] == 21  # 20 singles + tad381 before the drug; not IVF, not after pCPA
    names = set(ref["controls"]["trial"])
    assert "LabAIVF_501_LvD_11-24-24" not in names and "tad381_LvD_pCPAtreated_04-15-24" not in names
    links = ref["links"].set_index("column")
    assert links.loc["mean_speed_mm_s", "rho"] < 0 and links.loc["frac_time_stalled", "rho"] > 0
    page = profiles_report("LvD", db)
    xl = pd.read_excel(page.parent / "each_tadpole.xlsx", sheet_name="Tadpoles")
    assert len(xl) == 24  # every tadpole test, controls included
    ivf = xl.set_index("Trial").loc["LabAIVF_501_LvD_11-24-24"]
    assert ivf["Control?"] == "no (IVF)" and ivf["Preference class"] == "extreme avoider"
    assert xl.set_index("Trial").loc["tad381_LvD_pCPAtreated_04-15-24", "Control?"] == "no (after a drug)"
    text = page.read_text(encoding="utf-8")
    assert "In short" in text and "Pick a tadpole" in text and "each read against the 21 control" in text
    assert set(pd.ExcelFile(page.parent / "each_tadpole.xlsx").sheet_names) == {
        "Read me", "Tadpoles", "Percentiles", "Values", "Profiles (long)", "Behaviors used"}
    files = sorted((page.parent / "Each tadpole (Excel)").glob("*.xlsx"))
    assert len(files) == 24  # one Excel file per tadpole test, for graphs
    one = next(f for f in files if "LabAIVF_501" in f.name)
    prof = pd.read_excel(one, sheet_name="Profile")
    assert {"Behavior", "This tadpole", "Percentile among controls", "Controls median", "Leans"} <= set(prof.columns)
    assert len(pd.read_excel(one, sheet_name="Controls")) == 21  # the controls' values, one row each


def test_a_strong_preferrer_reads_like_preferring_tadpoles(tmp_path):
    ref = profile_reference("LvD", _db(tmp_path))
    row = {"roi_frac_time": 0.97, "roi_n_visits": 12, "roi_mean_visit_s": 118, "mean_speed_mm_s": 3.0,
           "frac_time_stalled": 0.7}
    info = explain(row, ref)
    assert info["class"] == "extreme preferrer" and info["route"] == "long visits"
    assert "strongly prefers the light quarter" in info["pi_text"]
    speed = next(t for t in info["components"] + info["traits"] if t["column"] == "mean_speed_mm_s")
    assert speed["pct"] < 10 and speed["label"] == "like preferring tadpoles"  # slow = the preferring way
    assert info["n_pref"] >= info["n_avoid"] and "worth a look" not in info["fits"]
    odd = explain({**row, "mean_speed_mm_s": 13.0, "frac_time_stalled": 0.08}, ref)  # moves like an avoider
    assert odd["n_avoid"] > odd["n_pref"]


def test_too_little_light_time_is_not_judged(tmp_path):
    ref = profile_reference("LvD", _db(tmp_path))
    row = {"roi_frac_time": 0.013, "roi_n_visits": 1, "roi_mean_visit_s": 11.5, "mean_speed_mm_s": 2.0,
           "frac_time_stalled": 0.8, "visible_time_s": 11.5, "drug_phase": "after", "eye_check": "PI confirmed."}
    info = explain(row, ref)
    assert info["n_pref"] == info["n_avoid"] == 0 and "only 12 s" in info["summary"]
    assert "worth a look" not in info["summary"] and "Checked by eye: PI confirmed." in info["summary"]
    seen = explain({**row, "visible_time_s": 300}, ref)  # seen long enough: judged, and the drug is mentioned
    assert seen["n_pref"] > 0
