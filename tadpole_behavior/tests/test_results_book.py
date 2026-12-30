"""Plain-language results: results.xlsx and overview.html."""

import numpy as np
import pandas as pd

from tadpole_behavior.results_book import CHECK_HEADING, key_table, trial_checks, write_overview, write_workbook


def summary():
    return pd.DataFrame([
        {"trial": "GH2105", "status": "ok", "tadpole": "401", "roi_zone": "light", "time_s_light": 180.0,
         "time_s_dark": 720.0, "roi_frac_time": 0.2, "roi_n_visits": 30, "latency_s_light": 0.0,
         "qc_frac_time_unassigned": 0.01, "window_start_s": 59.99, "duration_s": 900.0, "visible_time_s": 300.0},
        {"trial": "GH2110", "status": "ok", "tadpole": "402", "roi_zone": "green", "time_s_green": 270.0,
         "roi_frac_time": 0.3, "roi_n_visits": 20, "latency_s_green": 7.8, "qc_frac_time_unassigned": 0.15,
         "roi_frac_time_min": 0.25, "roi_frac_time_max": 0.40, "window_start_s": 59.99, "duration_s": 900.0,
         "qc_window_short_s": 12.0},
        {"trial": "bad", "status": "error: no frames", "tadpole": "9"},
    ])


def test_key_table_picks_the_roi_colour_columns_and_flags_problems():
    s = summary()
    k, helptext = key_table(s, ["tadpole"])
    assert list(k["Trial"]) == ["GH2105", "GH2110", "bad"]
    assert list(k["tadpole"]) == ["401", "402", "9"]
    assert k["Time in ROI (s)"].tolist()[:2] == [180.0, 270.0]  # light for one, green for the other
    assert k["Latency to first entry (s)"].tolist()[:2] == [0.0, 7.8]
    assert k.loc[0, CHECK_HEADING] == ""
    assert "uncertain" in k.loc[1, CHECK_HEADING] and "0.25" in k.loc[1, CHECK_HEADING]
    assert "ends early" in k.loc[1, CHECK_HEADING]
    assert k.loc[2, CHECK_HEADING].startswith("Analysis FAILED")
    assert all(h in helptext for h in k.columns)


def test_short_visibility_is_flagged_but_roi_time_kept():
    r = pd.Series({"status": "ok", "roi_zone": "light", "visible_time_s": 4.0})
    text = trial_checks(r)
    assert "Seen for only 4 s" in text and "counts as time in the dark" in text and "Look at the light quarter" in text


def test_picture_change_is_flagged():
    """scene_check stretches change no number, so the Check? column asks a person to look."""
    r = pd.Series({"status": "ok", "roi_zone": "light", "qc_scene_changes": 1, "qc_scene_changed_s": 87.1})
    assert "picture changed for 87 s" in trial_checks(r)
    assert trial_checks(pd.Series({"status": "ok", "roi_zone": "light", "qc_scene_changes": 0})) == ""
    assert trial_checks(pd.Series({"status": "ok", "roi_zone": "light"})) == ""  # older results: no column


def test_workbook_and_overview(tmp_path):
    s = summary()
    bins = pd.DataFrame({"trial": ["GH2105"] * 2, "bin_start_s": [0, 60], "frac_time_light": [0.2, 0.3]})
    p = write_workbook(s, tmp_path / "results.xlsx", bins, ["tadpole"])
    xl = pd.ExcelFile(p)
    assert xl.sheet_names == ["Read me", "Key results", "All measures", "Per minute", "Column codes",
                              "Key to abbreviations"]
    key = pd.read_excel(xl, "Key to abbreviations", header=None)
    assert {"ROI", "PI", "BL", "BL/s"} <= set(key[0].dropna())
    key = pd.read_excel(p, sheet_name="Key results")
    assert key.loc[0, "Preference index (PI)"] == np.float64(0.2)
    from openpyxl import load_workbook

    ws = load_workbook(p)["Key results"]
    heads = {c.value: c for c in ws[1]}
    assert heads["Preference index (PI)"].comment is not None  # hover help on the heading
    readme = pd.read_excel(p, sheet_name="Read me", header=None)
    assert readme[1].astype(str).str.contains("1:00 to 16:00").any()
    (tmp_path / "GH2105").mkdir()
    (tmp_path / "GH2105" / "GH2105.report.html").write_text("<html></html>")
    html = write_overview(s, tmp_path, ["tadpole"]).read_text(encoding="utf-8")
    assert "href='GH2105/GH2105.report.html'" in html and "2 to check" in html and "1:00 to 16:00" in html
