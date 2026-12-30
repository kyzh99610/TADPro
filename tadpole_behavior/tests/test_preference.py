"""How the preference showed in swimming: ROI quarter vs three control quarters; light/dark
videos where the dark side can be seen (infrared); the plain-language report."""

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior.arena import auto_zones, detect_arena
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.io import PoseData
from tadpole_behavior.pipeline import analyze_pose
from tadpole_behavior.preference import analyze_preference, quarter_geometry
from tadpole_behavior.synthetic import roi_mask, simulate


@pytest.fixture(scope="module")
def gvl():
    t = simulate(duration_s=300, seed=11, roi="quadrant", assay="green_light", p_pref=0.45)
    layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    return t, layout


def test_quarter_geometry_splits_the_dish_in_four(gvl):
    t, layout = gvl
    roi = layout.roi_zone()
    apex, rays, ang = quarter_geometry(layout, roi)
    assert sum(r[2] for r in rays) == 2 and len(rays) == 4
    assert np.hypot(*(apex - [layout.arena.cx, layout.arena.cy])) < 0.1 * layout.arena.r  # corner near the centre
    steps = np.diff(np.r_[ang, ang[0] + 360])
    assert np.allclose(steps, 90, atol=12)  # four quarters of (nearly) equal angle


def test_preference_measures_in_a_green_light_trial(gvl, tmp_path):
    t, layout = gvl
    res = analyze_pose(t.pose, layout, AnalysisParams(), "gvl", tmp_path)
    m = res.metrics
    q = res.preference["quarters"]
    assert q["time_share_pct"].sum() == pytest.approx(100, abs=0.5)
    roi_share = float(q.loc[q["is_roi"], "time_share_pct"].iloc[0])
    assert roi_share == pytest.approx(100 * m["roi_frac_time"], abs=4)  # same head point as the time in the ROI
    for k in ("how_roi_pct_of_moving_time", "how_roi_swim_speed_mm_s", "how_ctrl_swim_speed_mm_s",
              "how_roi_pass_through_s", "how_entry_n", "how_ctrl_cross_n", "how_edge_in_approaches"):
        assert k in m
    assert m["how_entry_n"] > 0 and m["how_ctrl_cross_n"] > 0
    assert 0 <= m["how_roi_pct_of_moving_time"] <= 100
    for f in ("quarters", "crossings", "edge_approaches_wall", "quarter_visits"):
        assert (tmp_path / f"gvl.{f}.csv").exists()
    assert (tmp_path / "gvl.preference.png").exists()
    assert "How the preference showed in swimming" in (tmp_path / "gvl.report.html").read_text(encoding="utf-8")
    # green/light: the whole dish is seen, so the hidden-zone checks are not made (assays.py)
    assert m["detected_test"] == "GvL"
    assert "qc_hidden_zone_seen" not in m and "qc_frac_detections_in_hidden_zone" not in m
    assert "wall_laps" in m and "arena_coverage" in m  # whole-dish measures are made
    assert "green/light test (gvl)" in (tmp_path / "gvl.report.html").read_text(encoding="utf-8").lower()


def test_swimming_speed_outside_the_roi_in_detail(gvl, tmp_path):
    """Light minus green, after leaving the ROI vs the rest, next to vs across, by third; and the
    same measures made again from the saved files (tools/add_swim_speed_measures.py)."""
    from tadpole_behavior.preference import measures_from_saved

    t, layout = gvl
    res = analyze_pose(t.pose, layout, AnalysisParams(), "gvl", tmp_path / "results" / "gvl")
    m = res.metrics
    new = ["how_ctrl_minus_roi_swim_speed_mm_s", "how_exit_swim_speed_after_mm_s", "how_ctrl_swim_speed_rest_mm_s",
           "how_ctrl_next_swim_speed_mm_s", "how_ctrl_across_swim_speed_mm_s"] + [
        f"how_{w}_swim_speed_part{k}_mm_s" for w in ("roi", "ctrl") for k in (1, 2, 3)]
    for k in new:
        assert k in m
    assert m["how_ctrl_minus_roi_swim_speed_mm_s"] == pytest.approx(
        m["how_ctrl_swim_speed_mm_s"] - m["how_roi_swim_speed_mm_s"], abs=1e-9)
    assert np.isfinite(m["how_exit_swim_speed_after_mm_s"]) and np.isfinite(m["how_ctrl_swim_speed_rest_mm_s"])
    parts = [m[f"how_ctrl_swim_speed_part{k}_mm_s"] for k in (1, 2, 3)]
    assert min(parts) <= m["how_ctrl_swim_speed_mm_s"] <= max(parts)  # the whole lies among its thirds
    again = measures_from_saved(tmp_path / "results", "gvl")  # <results>/<trial>/<trial>.frames.csv etc.
    for k in new + ["how_roi_swim_speed_mm_s", "how_ctrl_swim_speed_mm_s"]:
        a, b = m[k], again[k]
        assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b, rel=1e-6), k


def test_merge_measures_keeps_the_rest(tmp_path):
    import json

    from tadpole_behavior import database as D

    con = D.connect(tmp_path)
    with con:
        con.execute("INSERT INTO trials VALUES (?,?,?,?,?,?,?,?)",
                    ("GvL|t1", "t1", "GvL", "", "", str(tmp_path), "", json.dumps({"roi_frac_time": 0.3})))
        con.execute("INSERT INTO factors VALUES (?,?,?,?)", ("GvL|t1", "dpf", "13", "whiteboard"))
    con.close()
    assert D.merge_measures({"GvL|t1": {"how_exit_swim_speed_after_mm_s": 21.5}, "GvL|nope": {"x": 1}}, tmp_path) == 1
    df, names = D.table(tmp_path)
    r = df.iloc[0]
    assert r["roi_frac_time"] == 0.3 and r["how_exit_swim_speed_after_mm_s"] == 21.5 and r["dpf"] == "13"


def _lvd(visible_in_dark: bool):
    t = simulate(duration_s=240, seed=4, roi="quadrant", assay="light_dark", p_pref=0.3)
    th = np.radians(t.true_heading)
    head = t.true_position + np.column_stack([np.cos(th), -np.sin(th)]) * 0.15 * t.bl_px
    light = roi_mask(head[:, 0], head[:, 1], t.arena, "quadrant")
    pts, sc = t.pose.points.copy(), t.pose.scores.copy()
    if not visible_in_dark:
        pts[~light] = np.nan
        sc[~light] = np.nan
    layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    p = AnalysisParams()
    p.zones.hidden_zone = "dark"
    return PoseData(pts, sc, t.pose.node_names, t.pose.fps, None, t.pose.frame_shape), layout, p, light


def test_light_dark_hidden_dark_skips_the_quarter_analysis():
    pose, layout, p, light = _lvd(visible_in_dark=False)
    res = analyze_pose(pose, layout, p, "lvd", None)
    assert not res.metrics["qc_hidden_zone_seen"]
    assert res.preference is None and not any(k.startswith("how_") for k in res.metrics)
    assert res.metrics["roi_frac_time"] == pytest.approx(light.mean(), abs=0.04)  # dark inferred as before


def test_light_dark_with_the_dark_visible_is_analysed_like_green_light():
    """An infrared setup: the tadpole is seen over the dark, so nothing is inferred and the
    ROI-vs-control analysis runs, even with the lab's light/dark settings (hidden_zone: dark)."""
    pose, layout, p, light = _lvd(visible_in_dark=True)
    res = analyze_pose(pose, layout, p, "lvd_ir", None)
    m = res.metrics
    assert m["qc_hidden_zone_seen"] is True
    assert m["qc_frac_detections_in_hidden_zone"] > 0.5
    assert "zone_inferred" not in res.frames or not res.frames["zone_inferred"].any()
    assert res.preference is not None and "how_roi_pct_of_moving_time" in m
    assert m["roi_frac_time"] == pytest.approx(light.mean(), abs=0.04)
    assert any("analyzed as a visible zone" in w for w in res.warnings)
    p.zones.hidden_zone_auto = False  # switched off: always infer, as before
    res2 = analyze_pose(pose, layout, p, "lvd_ir_off", None)
    assert not res2.metrics["qc_hidden_zone_seen"] and res2.preference is None


def test_not_applicable_for_a_half_dish_roi():
    t = simulate(duration_s=60, seed=2, roi="half", assay="green_light")
    layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    res = analyze_pose(t.pose, layout, AnalysisParams(), "half", None)
    assert res.preference is None  # one straight edge: no quarters (no error either)


def test_plain_report(gvl, tmp_path):
    from tadpole_behavior.plain_report import write_plain_report

    t, layout = gvl
    rows = []
    for i, seed in enumerate((11, 12)):
        tr = simulate(duration_s=120, seed=seed, roi="quadrant", assay="green_light")
        name = f"tad{i}"
        res = analyze_pose(tr.pose, layout, AnalysisParams(), name, tmp_path / name, make_plots=False,
                           metadata={"tadpole": str(400 + i)})
        rows.append({"trial": name, "status": "ok", "tadpole": str(400 + i), **res.metrics})
    pd.DataFrame(rows).to_csv(tmp_path / "summary.csv", index=False)
    page = write_plain_report(tmp_path, out_name="rep")
    assert page.exists()
    out = page.parent
    for f in ("fig1_heatmaps", "fig3_roi_time_per_minute", "fig6_moving_vs_resting", "fig7_speed_around_entries",
              "fig8_roi_vs_control_quarters", "fig9_edges"):
        assert (out / f"{f}.png").exists(), f
    tab = pd.read_csv(out / "measures.csv")
    assert list(tab.columns[2:4]) == ["Tadpole 400", "Tadpole 401"]
    assert "...hand score" not in set(tab["Measure"])  # no hand-score column in the sheet: no hand-score rows
    s = pd.read_csv(tmp_path / "summary.csv")
    s = pd.concat([s, pd.DataFrame({"hand_score_pi": [0.40, np.nan], "hand_score_bouts": [12, np.nan]})], axis=1)
    s.to_csv(tmp_path / "summary.csv", index=False)
    tab = pd.read_csv(write_plain_report(tmp_path, out_name="rep2").parent / "measures.csv")
    names = list(tab["Measure"])
    assert names[1] == names[4] == "...hand score"  # under the tracked time and under the tracked bouts
    assert names[3].startswith("Swimming bouts")
    assert float(tab.iloc[1]["Tadpole 400"]) == 40.0 and pd.isna(tab.iloc[1]["Tadpole 401"])  # mixed column: text
    xl = pd.ExcelFile(out / "tables.xlsx")
    assert xl.sheet_names == ["Read me", "Summary", "In-out (swimming bouts)", "Edge approaches (U-turns)", "Head dips",
                              "Per minute", "Key to abbreviations"]
    summ = pd.read_excel(xl, "Summary")
    assert list(summ["Tadpole"].astype(str)) == ["400", "401"]
    assert len(pd.read_excel(xl, "In-out (swimming bouts)")) > 0
    assert not any("bouts per minute" in c.lower() for c in summ.columns)  # swim starts, not "bouts"
    assert any(c.startswith("Swim starts per minute") for c in summ.columns)
    with pytest.raises(ValueError):
        write_plain_report(tmp_path, trials=[f"t{i}" for i in range(9)])
