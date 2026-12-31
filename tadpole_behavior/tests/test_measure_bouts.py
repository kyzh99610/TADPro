"""Measurement fixes of 2024-11-19 (swimming bouts = ROI visits, border episodes, time bins, edge
cases). Each fix sits behind a setting whose old value (config.OLD_MEASURES) gives the earlier
results exactly; the last test checks that against the code as it was before the fixes."""

from __future__ import annotations

import dataclasses
import io
import os
import pickle
import re
import subprocess
import sys
import tarfile
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior.arena import Arena, ArenaLayout, Zone
from tadpole_behavior.config import OLD_MEASURES, AnalysisParams, with_old_measures
from tadpole_behavior.events import border_episodes, debounce_labels
from tadpole_behavior.extra_metrics import circling_metrics, exploration_metrics, time_course_metrics
from tadpole_behavior.metrics import (bridge_same_zone_gaps, border_approach_table, roi_visit_table, summarize,
                                      time_bins, visit_table, _roi_preference_behaviour)

FPS, BL = 10.0, 50.0
ROI, REST = "green", "light"


def _layout() -> ArenaLayout:
    """A dish with a 25% ROI in the lower-right quadrant (image coords: x > cx and y > cy); its two
    borders meet at the dish centre."""
    a = Arena(500.0, 500.0, 400.0, diameter_mm=138.0)
    t = np.radians(np.linspace(0, 90, 46))
    quad = np.vstack([[a.cx, a.cy], np.column_stack([a.cx + 1.15 * a.r * np.cos(t), a.cy + 1.15 * a.r * np.sin(t)])])
    return ArenaLayout(a, [Zone(ROI, quad), Zone(REST, a.polygon(scale=1.08), rest=True)])


def _frames(z, pts=None, fps=FPS, **cols) -> pd.DataFrame:
    """Per-frame table as the metrics see it. Zone point: deep in the ROI for ROI frames, deep in the
    rest otherwise, missing where the zone is '' (unless pts are given)."""
    z = np.array(z, dtype=object)
    n = len(z)
    if pts is None:
        pts = np.where((z == ROI)[:, None], [700.0, 700.0], [300.0, 300.0])
        pts[z == ""] = np.nan
    pts = np.asarray(pts, float)
    ok = np.isfinite(pts).all(axis=1)
    df = pd.DataFrame({"zone": z, "zone_pt_x_px": pts[:, 0], "zone_pt_y_px": pts[:, 1], "x_px": pts[:, 0],
                       "y_px": pts[:, 1], "speed_bl_s": np.where(ok, 1.0, np.nan), "valid": ok,
                       "swimming": np.zeros(n, bool), "stalled": np.zeros(n, bool), "in_edge": np.zeros(n, bool),
                       "heading_deg": np.where(ok, 0.0, np.nan)})
    for k, v in cols.items():
        df[k] = v
    df.attrs.update(fps=fps, body_length_px=BL, roi_zone=ROI)
    return df


def _new() -> AnalysisParams:
    return AnalysisParams()


def _old() -> AnalysisParams:
    return with_old_measures(AnalysisParams())


def test_old_measures_switch_every_new_setting_back():
    new, old = _new(), _old()
    assert (new.zones.bridge_roi_gap_s, old.zones.bridge_roi_gap_s) == (30.0, 0.0)
    assert (new.zones.bridge_outside_gap_s, old.zones.bridge_outside_gap_s) == (30.0, 0.0)
    assert new.zones.untracked_not_outside and not old.zones.untracked_not_outside
    assert new.zones.debounce_first_label and not old.zones.debounce_first_label
    assert (new.zones.border_episode_rule, old.zones.border_episode_rule) == ("approach", "band")
    assert new.time_bin_merge_short_last and not old.time_bin_merge_short_last
    assert new.measure_edge_fixes and not old.measure_edge_fixes
    # the dict has the layout of a settings file
    d = new.to_dict()
    for k, v in OLD_MEASURES.items():
        if isinstance(v, dict):
            d[k].update(v)
        else:
            d[k] = v
    assert AnalysisParams.from_dict(d) == old
    assert new == AnalysisParams()  # with_old_measures does not change what it is given


# ---------------------------------------------------------------- 1. gaps inside the ROI
def test_gap_with_the_roi_on_both_sides_gets_the_roi():
    z = [ROI] * 5 + [""] * 50 + [ROI] * 5 + [""] * 400 + [ROI] * 5 + [""] * 50 + [REST] * 5 + [""] * 50 + [REST] * 5
    out, info = bridge_same_zone_gaps(_frames(z), _new())
    zz = out["zone"].to_numpy()
    assert (zz[5:55] == ROI).all() and out["zone_bridged"].to_numpy()[5:55].all()  # 5 s, ROI both sides
    assert (zz[60:460] == "").all()  # 40 s: longer than bridge_roi_gap_s
    assert (zz[465:515] == "").all()  # ROI -> rest: it changed zone while lost
    assert (zz[520:570] == REST).all()  # rest -> rest, 5 s: bridge_outside_gap_s
    assert info["roi_bridged_gaps"] == 1 and info["roi_bridged_s"] == pytest.approx(5.0)
    assert info["outside_bridged_gaps"] == 1 and info["outside_bridged_s"] == pytest.approx(5.0)
    assert info["bridged_s"] == pytest.approx(10.0)  # counted in qc_zone_gaps_bridged_s too
    assert np.isnan(out["zone_pt_x_px"].to_numpy()[5:55]).all()  # positions stay missing
    old, info0 = bridge_same_zone_gaps(_frames(z), _old())
    assert (old["zone"].to_numpy()[5:55] == "").all() and info0["bridged_gaps"] == 0
    p = _new()
    p.zones.bridge_roi_gap_s = 60.0  # easy to tune
    assert (bridge_same_zone_gaps(_frames(z), p)[0]["zone"].to_numpy()[60:460] == ROI).all()
    df = _frames(z)
    df.attrs["roi_zone"] = None  # no ROI known (no layout): only the 3 s rule
    assert (bridge_same_zone_gaps(df, _new())[0]["zone"].to_numpy()[5:55] == "").all()
    assert (bridge_same_zone_gaps(df, _new(), roi=ROI)[0]["zone"].to_numpy()[5:55] == ROI).all()


def test_gap_with_the_same_outside_zone_on_both_sides_gets_it():
    # green/light: the model loses the tadpole in the light for a few seconds once a lap; before, gaps over 3 s there dropped out of the PI while lost ROI time was counted
    z = [REST] * 5 + [""] * 50 + [REST] * 5 + [""] * 400 + [REST] * 5 + [""] * 300 + [REST] * 5 + [""] * 301 + [REST] * 5
    out, info = bridge_same_zone_gaps(_frames(z), _new())
    zz = out["zone"].to_numpy()
    assert (zz[5:55] == REST).all() and out["zone_bridged"].to_numpy()[5:55].all()  # 5 s
    assert (zz[60:460] == "").all()  # 40 s: too long, stays out of the PI
    assert (zz[465:765] == REST).all()  # exactly 30 s
    assert (zz[770:1071] == "").all()  # 30.1 s
    assert info["outside_bridged_gaps"] == 2 and info["outside_bridged_s"] == pytest.approx(35.0)
    assert info["roi_bridged_gaps"] == 0
    assert np.isnan(out["zone_pt_x_px"].to_numpy()[5:55]).all()  # positions stay missing
    p = _new()
    p.zones.bridge_outside_gap_s = 0.0  # off: only the 3 s rule, as in earlier versions
    assert (bridge_same_zone_gaps(_frames(z), p)[0]["zone"].to_numpy()[5:55] == "").all()
    assert (bridge_same_zone_gaps(_frames(z), _old())[0]["zone"].to_numpy()[5:55] == "").all()
    df = _frames(z)
    df.attrs["roi_zone"] = None  # no ROI known (no layout): only the 3 s rule
    assert (bridge_same_zone_gaps(df, _new())[0]["zone"].to_numpy()[5:55] == "").all()


def test_untracked_frames_are_not_time_outside():
    lay = _layout()
    #    visit 1     lost 4 s     visit 2      out 2 s, lost 1 s        visit 3     lost 1 s, out 2 s       visit 4
    z = [ROI] * 100 + [""] * 40 + [ROI] * 100 + [REST] * 20 + [""] * 10 + [ROI] * 100 + [""] * 10 + [REST] * 20 + [ROI] * 100
    df = _frames(z)
    new = roi_visit_table(df, lay, _new())
    old = roi_visit_table(df, lay, _old())
    assert len(new) == len(old) == 4
    assert np.isnan(new["time_out_before_s"][1]) and old["time_out_before_s"][1] == pytest.approx(4.0)
    assert new["time_out_before_s"][2] == pytest.approx(2.0) and old["time_out_before_s"][2] == pytest.approx(3.0)
    assert new["time_out_before_s"][3] == pytest.approx(2.0) and old["time_out_before_s"][3] == pytest.approx(3.0)
    # back in straight from tracking lost: not a quick re-entry / excursion; back in from a seen trip: is
    assert new["quick_reentry"].tolist() == [False, False, False, True]
    assert new["reentry_kind"].tolist() == ["", "", "", "excursion"]
    assert old["reentry_kind"].tolist() == ["", "excursion", "excursion", "excursion"]
    in_roi = df["zone"].to_numpy() == ROI
    mn = _roi_preference_behaviour(df, new, None, in_roi, False, _new())
    mo = _roi_preference_behaviour(df, old, None, in_roi, False, _old())
    assert mn["roi_median_time_outside_s"] == pytest.approx(2.0) and mo["roi_median_time_outside_s"] == pytest.approx(3.0)
    assert mn["roi_quick_excursion_frac"] == pytest.approx(1 / 3) and mo["roi_quick_excursion_frac"] == pytest.approx(1.0)


def test_roi_gap_keeps_one_swimming_bout_end_to_end():
    """A 10 s tracking gap inside the ROI: one ROI visit (swimming bout) of the full length, not two."""
    lay = _layout()
    z = [REST] * 50 + [ROI] * 100 + [""] * 100 + [ROI] * 100 + [REST] * 50
    for p, n_visits, mean_s in ((_new(), 1, 30.0), (_old(), 2, 10.0)):
        df, _ = bridge_same_zone_gaps(_frames(z), p)
        rv = roi_visit_table(df, lay, p)
        assert len(rv) == n_visits and rv["duration_s"].mean() == pytest.approx(mean_s)
        assert len(visit_table(df)[lambda v: v["zone"] == ROI]) == n_visits


# ---------------------------------------------------------------- 2. first label
def test_first_label_must_last_like_any_other():
    lab = np.array(["G"] + ["L"] * 20 + ["G"] * 20 + ["L"], dtype=object)
    old = debounce_labels(lab, 5)
    new = debounce_labels(lab, 5, first_min=True)
    assert old[0] == "G" and new[0] == "L"  # a 1-frame label at the start no longer counts...
    assert old[-1] == new[-1] == "G"  # ...just as one at the end never did
    assert (new[1:] == old[1:]).all()
    lead = np.array(["", "", "G", "G"] + ["L"] * 20, dtype=object)
    assert debounce_labels(lead, 5, first_min=True).tolist() == ["", ""] + ["L"] * 22  # missing stays missing
    jitter = np.array(["G", "L", "G", "L"], dtype=object)  # nothing lasts: first label, as before
    assert debounce_labels(jitter, 5, first_min=True).tolist() == ["G"] * 4
    # in the visit table: no ROI visit (swimming bout) at 0:00, so no latency of 0
    z = np.array([ROI] + [REST] * 30 + [ROI] * 30, dtype=object)
    for first, lat in ((False, 0.0), (True, 3.1)):
        v = visit_table(_frames(debounce_labels(z, 2, first)))
        assert v[v["zone"] == ROI]["start_s"].iloc[0] == pytest.approx(lat)


# ---------------------------------------------------------------- 3. time bins
def test_short_last_time_bin_joins_the_one_before():
    n = 3 * 600 + 3  # 3 min and 0.3 s at 10 fps
    z = np.where(np.arange(n) % 5 == 0, ROI, REST).astype(object)
    z[-3:] = ROI  # the 0.3 s scrap is all ROI: a big outlier as a bin of its own
    df = _frames(z)
    p = _new()
    new = time_bins(df, pd.DataFrame(), [ROI, REST], p)
    old = time_bins(df, pd.DataFrame(), [ROI, REST], _old())
    assert len(old) == 4 and old["bin_end_s"].iloc[-1] - old["bin_start_s"].iloc[-1] == pytest.approx(0.3)
    assert len(new) == 3 and new["bin_end_s"].iloc[-1] == pytest.approx(180.3)
    assert new["tracked_s"].sum() == pytest.approx(old["tracked_s"].sum())
    assert time_course_metrics(df, ROI, new)["roi_frac_slope_per_min"] == pytest.approx(0.0, abs=0.005)
    assert time_course_metrics(df, ROI, old)["roi_frac_slope_per_min"] > 0.1
    df2 = _frames(np.full(1800 + 400, REST, dtype=object))  # 400 frames = 2/3 of a bin: stays a bin of its own
    assert len(time_bins(df2, pd.DataFrame(), [ROI, REST], p)) == 4


# ---------------------------------------------------------------- 4. border episodes
def _ep(sd, heading=None, rule="approach"):
    sd = np.asarray(sd, float)
    kw = dict(far=1.5, heading=heading, min_turn_deg=90.0) if rule == "approach" else {}
    return border_episodes(sd, sd > 0, 0.5, **kw)


def test_resting_at_the_border_is_one_episode():
    rest = 0.5 + 0.2 * np.sin(np.arange(200) * 1.3)  # jitter in and out of the band, inside the ROI
    sd = np.r_[np.linspace(3, 0.6, 20), rest, np.linspace(0.6, 3, 20)]
    turned = np.r_[np.zeros(100), np.full(len(sd) - 100, 180.0)]  # turned around while there
    assert _ep(sd, rule="band")["returned"] > 20  # old: every dip into the band a "return"
    assert _ep(sd, turned) == dict(entered=0, rejected=0, exited=0, returned=1)
    assert _ep(sd, np.zeros(len(sd)))["returned"] == 0  # no turn: drifted along it, not a return


def test_straight_swim_past_the_border_is_no_rejection():
    sd = np.r_[np.linspace(-3, -0.2, 30), np.linspace(-0.2, -3, 30)]
    assert _ep(sd, rule="band")["rejected"] == 1
    assert _ep(sd, np.full(60, 45.0))["rejected"] == 0  # straight past (e.g. the ROI corner)
    assert _ep(sd, np.r_[np.full(30, 45.0), np.full(30, -135.0)])["rejected"] == 1  # a U-turn
    # an entry after hovering in and out of the band outside: one entry, no rejections
    cross = np.r_[np.linspace(-3, -0.7, 20), -0.5 + 0.2 * np.sin(np.arange(40) * 1.3), np.linspace(-0.4, 3, 40)]
    assert _ep(cross, np.zeros(100)) == dict(entered=1, rejected=0, exited=0, returned=0)
    band = _ep(cross, rule="band")
    assert band["entered"] == 1 and band["rejected"] > 5
    assert _ep(-cross, np.zeros(100)) == dict(entered=0, rejected=0, exited=1, returned=0)
    gap = cross.copy()
    gap[40] = np.nan  # touches missing data: skipped, as before
    assert sum(_ep(gap, np.zeros(100)).values()) == 0


def test_border_rule_leaves_uturns_alone():
    """roi_border_uturns (and every other border_approach_table count) do not depend on the rule."""
    from tadpole_behavior.arena import auto_zones, detect_arena
    from tadpole_behavior.pipeline import analyze_pose
    from tadpole_behavior.synthetic import simulate

    t = simulate(duration_s=120, seed=8, roi="quadrant", assay="green_light", p_pref=0.3)
    layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    res = {}
    for rule in ("band", "approach"):
        p = AnalysisParams()
        p.zones.border_episode_rule = rule
        res[rule] = analyze_pose(t.pose, layout, p, rule, None).metrics
    for k in ("roi_border_uturns", "roi_border_turnbacks", "roi_outside_uturns", "roi_n_visits", "roi_frac_time"):
        assert res["band"][k] == res["approach"][k]
    with pytest.raises(ValueError):
        p = AnalysisParams()
        p.zones.border_episode_rule = "bands"
        analyze_pose(t.pose, layout, p, "typo", None)


# ---------------------------------------------------------------- 5. edge cases
def test_entry_exit_speed_only_for_real_entries_and_exits():
    z = [ROI] * 50 + [REST] * 50 + [ROI] * 50 + [REST] * 50 + [ROI] * 50
    new = roi_visit_table(_frames(z), _layout(), _new())
    old = roi_visit_table(_frames(z), _layout(), _old())
    assert np.isnan(new["entry_speed_bl_s"][0]) and np.isfinite(new["exit_speed_bl_s"][0])  # under way at 1:00
    assert np.isnan(new["exit_speed_bl_s"][2]) and np.isfinite(new["entry_speed_bl_s"][2])  # still in at 16:00
    assert np.isfinite(new[["entry_speed_bl_s", "exit_speed_bl_s"]].to_numpy()[1]).all()
    assert np.isfinite(old[["entry_speed_bl_s", "exit_speed_bl_s"]].to_numpy()).all()


def test_shares_of_a_visit_are_of_the_frames_it_was_seen():
    z = [REST] * 20 + [ROI] * 100 + [REST] * 20
    pts = np.where((np.array(z) == ROI)[:, None], [700.0, 520.0], [300.0, 300.0])  # 0.4 BL from the border
    pts[70:120] = np.nan  # second half of the visit unseen (zone bridged)
    st = np.zeros(140, bool)
    st[20:45] = True
    df = _frames(z, pts, stalled=st, in_edge=st.copy(), swimming=np.zeros(140, bool))
    new = roi_visit_table(df, _layout(), _new()).iloc[0]
    old = roi_visit_table(df, _layout(), _old()).iloc[0]
    assert new["frac_near_border"] == pytest.approx(1.0) and old["frac_near_border"] == pytest.approx(0.5)
    assert new["frac_stalled"] == pytest.approx(0.5) and old["frac_stalled"] == pytest.approx(0.25)
    assert new["frac_wall"] == pytest.approx(0.5) and old["frac_wall"] == pytest.approx(0.25)


def test_passing_the_roi_corner_is_not_turning_away():
    lay = _layout()
    c = lay.arena.center
    t = np.linspace(250, -250, 101)
    straight = c + np.column_stack([-15 + t, -15 - t])  # diagonal past the centre, 0.4 BL from it, never in
    back = np.r_[t[:51], t[49::-1]]  # the same way in, then back out the way it came
    uturn = c + np.column_stack([-15 + back, -15 - back])
    for path, head, kind_new in ((straight, np.full(101, 135.0), "passed the corner"),
                                 (uturn, np.r_[np.full(51, 135.0), np.full(50, -45.0)], "turned back")):
        z = lay.assign(path)
        assert (z == REST).all()
        df = _frames(z, path, heading_deg=head)
        new = border_approach_table(df, lay, _new())
        old = border_approach_table(df, lay, _old())
        assert old["outcome"].tolist() == ["turned back"] and new["outcome"].tolist() == [kind_new]
    # the same pass far from the corner (along a border) still counts as turning away
    along = np.column_stack([c[0] + 200 + 0 * t, c[1] - 15 - np.abs(t) / 4])
    df = _frames(lay.assign(along), along, heading_deg=np.full(101, 90.0))
    assert border_approach_table(df, lay, _new())["outcome"].tolist() == ["turned back"]


def test_dish_cells_just_over_the_wall_keep_their_positions():
    a = Arena(500.0, 500.0, 400.0)
    for ang in np.linspace(0, 2 * np.pi, 721):  # a point at the wall whose 1-BL cell centre is outside
        q = a.center + 0.99 * a.r * np.array([np.cos(ang), np.sin(ang)])
        cc = (np.floor((q - a.center + a.r) / BL) + 0.5) * BL - a.r
        if np.hypot(*cc) > a.r:
            break
    pts = np.vstack([np.tile(q, (700, 1)), np.tile(a.center, (700, 1))])
    df = _frames(np.full(1400, REST, dtype=object), pts)
    new = exploration_metrics(df, a, BL, fix=True)
    old = exploration_metrics(df, a, BL, fix=False)
    assert old["spatial_evenness"] == pytest.approx(0.0)  # the wall half was dropped
    assert new["spatial_evenness"] > 0.05 and new["arena_coverage"] > old["arena_coverage"]
    df.attrs["measure_edge_fixes"] = False  # from the settings (annotate_events)
    assert exploration_metrics(df, a, BL) == old


def test_wall_laps_are_net_laps():
    a = Arena(500.0, 500.0, 400.0)
    n = 1200
    ang = np.radians(30) * np.sin(np.arange(n) / 10.0)  # back and forth along the wall, +-30 deg
    pts = a.center + 0.95 * a.r * np.column_stack([np.cos(ang), np.sin(ang)])
    df = _frames(np.full(n, REST, dtype=object), pts, swimming=np.ones(n, bool), in_edge=np.ones(n, bool))
    new, old = circling_metrics(df, a, net=True), circling_metrics(df, a, net=False)
    assert old["wall_laps"] > 2 and new["wall_laps"] < 0.1
    assert new["wall_turning_laps"] == pytest.approx(old["wall_laps"]) and "wall_turning_laps" not in old
    ang2 = np.linspace(0, 4 * np.pi, n)  # two laps one way
    pts2 = a.center + 0.95 * a.r * np.column_stack([np.cos(ang2), np.sin(ang2)])
    df2 = _frames(np.full(n, REST, dtype=object), pts2, swimming=np.ones(n, bool), in_edge=np.ones(n, bool))
    m = circling_metrics(df2, a, net=True)
    assert m["wall_laps"] == pytest.approx(2, abs=0.01) and m["wall_laps_clockwise"] == pytest.approx(2, abs=0.01)
    assert m["circling_index"] == pytest.approx(-1)


def _summary(p: AnalysisParams) -> dict:
    n = 300
    z = np.array([ROI] * 50 + [""] * 50 + [ROI] * 100 + [REST] * 100, dtype=object)
    df = _frames(z)
    valid = df["valid"].to_numpy().copy()
    valid[150:200] = False  # unseen ROI frames (zone bridged)
    st = np.zeros(n, bool)
    st[100:150] = True
    df = df.assign(valid=valid, stalled=st, in_edge=st.copy(), dist_wall_bl=1.0, ang_vel_deg_s=0.0, bend_deg=0.0,
                   head_yaw_deg=0.0)
    df.loc[~valid, ["x_px", "y_px", "speed_bl_s"]] = np.nan
    df.attrs.update(px_per_mm=None, edge_band_px=50.0)
    bouts = pd.DataFrame({"start_frame": [0, 120], "end_frame": [20, 140], "zone_start": [ROI, ROI], "duration_s": [1.0, 1.0],
                          "distance_bl": [1.0, 1.0], "peak_speed_bl_s": [2.0, 2.0], "pause_to_next_s": [10.0, np.nan],
                          "start_seen": [False, True],
                          "straightness": [1.0, 1.0], "bend_amp_deg": [5.0, 5.0], "bend_osc_freq_hz_apparent": [1.0, 1.0],
                          "tail_curve_amp_deg": [np.nan, np.nan], "turn": ["none", "none"],
                          "heading_change_deg": [0.0, 0.0]})
    return summarize(df, bouts, pd.DataFrame(), visit_table(df), [ROI, REST], p, {}, {ROI: 0.25, REST: 0.75})


def test_swim_starts_zone_changes_and_zone_shares():
    new, old = _summary(_new()), _summary(_old())
    assert old["n_swim_starts"] == 2 and new["n_swim_starts"] == 1  # one already under way at 1:00
    # 2 starts in the 150 ROI frames (15 s): 1 start in the 100 of them it was seen in
    assert old["swim_starts_per_min_green"] == pytest.approx(8) and new["swim_starts_per_min_green"] == pytest.approx(6)
    assert old["n_zone_transitions"] == 2 and new["n_zone_transitions"] == 1  # ROI, lost, ROI, rest
    # 50 of the 100 seen ROI frames stalled (and at the wall); 50 ROI frames unseen
    assert new["frac_time_stalled_green"] == pytest.approx(0.5) and old["frac_time_stalled_green"] == pytest.approx(1 / 3)
    assert new["frac_time_edge_green"] == pytest.approx(0.5) and old["frac_time_edge_green"] == pytest.approx(1 / 3)


def test_new_defaults_on_a_whole_synthetic_trial():
    from tadpole_behavior.arena import auto_zones, detect_arena
    from tadpole_behavior.pipeline import analyze_pose
    from tadpole_behavior.synthetic import simulate

    t = simulate(duration_s=180.1, seed=8, roi="quadrant", assay="green_light", p_pref=0.3)
    layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    res = analyze_pose(t.pose, layout, AnalysisParams(), "new", None)
    old = analyze_pose(t.pose, layout, with_old_measures(), "old", None)
    assert len(res.bins) == 3 and len(old.bins) == 4
    m, f = res.metrics, res.frames
    inz, seen = (f["zone"] == layout.roi_zone()).to_numpy(), f["valid"].to_numpy(bool)
    st = f["stalled"].to_numpy(bool)
    assert m[f"frac_time_stalled_{layout.roi_zone()}"] == pytest.approx((st & inz & seen).sum() / (inz & seen).sum())
    assert np.isfinite(m["wall_turning_laps"]) and m["wall_laps"] <= m["wall_turning_laps"] + 1e-9
    assert "wall_turning_laps" not in old.metrics


# ---------------------------------------------------------------- old values = code before the fixes
BASE = "8daf1c8"  # main just before these fixes were merged in (stuck-spot correction included)
_HEAD_RUN = textwrap.dedent("""
    import dataclasses, pickle, sys
    import numpy as np
    head, case_file, out_file = sys.argv[1:4]
    import tadpole_behavior
    assert tadpole_behavior.__file__.startswith(head), tadpole_behavior.__file__
    from tadpole_behavior import pipeline
    from tadpole_behavior.arena import ArenaLayout
    from tadpole_behavior.config import AnalysisParams
    from tadpole_behavior.io import PoseData
    from tadpole_behavior.metrics import border_approach_table, roi_visit_table
    from tadpole_behavior.preprocess import clean_pose
    case = pickle.load(open(case_file, "rb"))
    pose = PoseData(case["points"], case["scores"], case["nodes"], case["fps"], None, case["shape"])
    layout = ArenaLayout.load(case["layout"])
    params = AnalysisParams.from_dict(case["params"])
    ppm = layout.arena.px_per_mm
    cp = clean_pose(pose, params, fallback_bl=params.cleaning.nominal_body_length_mm * ppm, arena=layout.arena)
    pipeline.clean_pose = lambda *a, **k: cp
    res = pipeline.analyze_pose(pose, layout, params, "t", None)
    ap = border_approach_table(res.frames, layout, params)
    out = dict(metrics=res.metrics, frames=res.frames, bins=res.bins, visits=res.visits, bouts=res.swim_episodes,
               stalls=res.stalls, checks=res.checks, warnings=res.warnings, approaches=ap,
               roi_visits=roi_visit_table(res.frames, layout, params, ap),
               cp={f.name: getattr(cp, f.name) for f in dataclasses.fields(cp)})
    pickle.dump(out, open(out_file, "wb"))
""")


def _base_package(tmp: Path) -> Path | None:
    root = Path(__file__).resolve().parents[2]
    try:
        r = subprocess.run(["git", "-C", str(root), "archive", "--format=tar", BASE, "tadpole_behavior/src/tadpole_behavior"],
                           capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0 or not r.stdout:
        return None
    with tarfile.open(fileobj=io.BytesIO(r.stdout)) as tf:
        try:
            tf.extractall(tmp, filter="data")
        except TypeError:  # Python without extraction filters
            tf.extractall(tmp)
    return tmp / "tadpole_behavior" / "src"


def _assert_same(a, b, what):
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=True, obj=what)
    elif isinstance(a, pd.Series):
        pd.testing.assert_series_equal(a, b, check_exact=True, obj=what)
    elif isinstance(a, dict):
        assert sorted(a) == sorted(b), f"{what}: {sorted(set(a) ^ set(b))}"
        for k in a:
            va, vb = a[k], b[k]
            same = (va == vb) or (isinstance(va, float) and isinstance(vb, float) and np.isnan(va) and np.isnan(vb))
            assert same, f"{what}[{k}]: before {va!r}, now {vb!r}"
    else:
        assert a == b, what


def _cases():
    from tadpole_behavior.arena import auto_zones, detect_arena, border_signed_distance
    from tadpole_behavior.synthetic import simulate

    out = []
    rng = np.random.default_rng(11)
    for name, assay, seed in (("gvl", "green_light", 8), ("lvd", "light_dark", 7)):
        t = simulate(duration_s=180.1, seed=seed, roi="quadrant", assay=assay, p_pref=0.0)
        layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
        pts, sc = t.pose.points.copy(), t.pose.scores.copy()
        n = len(pts)
        for s in rng.choice(n - 300, 12, replace=False):  # tracking gaps of 0.5-12 s
            e = s + int(rng.uniform(0.5, 12) * t.pose.fps)
            pts[s:e], sc[s:e] = np.nan, np.nan
        params = {}
        if assay == "light_dark":  # unseen over the dark, as on the lab's videos
            roi = next(z for z in layout.zones if z.name == layout.roi_zone())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # frames with neither eye
                head = np.nanmean(t.pose.points[:, :2], axis=1)
            dark = np.nan_to_num(border_signed_distance(head, roi, layout.arena), nan=-1.0) < 0
            pts[dark], sc[dark] = np.nan, np.nan
            params = {"zones": {"hidden_zone": next(z for z in layout.zone_names if z != layout.roi_zone())}}
        out.append((name, t, layout, pts, sc, params))
    return out


def test_old_values_reproduce_the_code_before_the_fixes(tmp_path, monkeypatch):
    base = _base_package(tmp_path / "base")
    if base is None:
        pytest.skip(f"git or commit {BASE} not available")
    from tadpole_behavior import config, pipeline
    from tadpole_behavior.io import PoseData
    from tadpole_behavior.metrics import border_approach_table as bat, roi_visit_table as rvt
    from tadpole_behavior.preprocess import CleanPose

    script = tmp_path / "run_base.py"
    script.write_text(_HEAD_RUN, encoding="utf-8")
    for name, t, layout, pts, sc, pdict in _cases():
        lay_file = tmp_path / f"{name}.arena.yaml"
        layout.save(lay_file)
        case = dict(points=pts, scores=sc, nodes=t.pose.node_names, fps=t.pose.fps, shape=t.pose.frame_shape,
                    layout=str(lay_file), params=pdict)
        case_file, out_file = tmp_path / f"{name}.case.pkl", tmp_path / f"{name}.base.pkl"
        case_file.write_bytes(pickle.dumps(case))
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["PYTHONPATH"] = str(base)
        r = subprocess.run([sys.executable, str(script), str(base), str(case_file), str(out_file)],
                           capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=600)
        assert r.returncode == 0, r.stderr[-3000:]
        before = pickle.loads(out_file.read_bytes())

        layout = ArenaLayout.load(lay_file)  # as saved (rounded), like the code before
        params = with_old_measures(AnalysisParams.from_dict(pdict))
        for k, v in getattr(config, "OLD_CLEANING", {}).items():  # cleaning is bypassed; for the window
            setattr(params.cleaning, k, v)
        names = {f.name for f in dataclasses.fields(CleanPose)}
        cp = CleanPose(**{k: v for k, v in before["cp"].items() if k in names})  # the same cleaned track
        monkeypatch.setattr(pipeline, "clean_pose", lambda *a, **k: cp)
        pose = PoseData(pts, sc, t.pose.node_names, t.pose.fps, None, t.pose.frame_shape)
        res = pipeline.analyze_pose(pose, layout, params, "t", None)
        ap = bat(res.frames, layout, params)
        now = dict(metrics=res.metrics, frames=res.frames, bins=res.bins, visits=res.visits, bouts=res.swim_episodes,
                   stalls=res.stalls, checks=res.checks, warnings=res.warnings, approaches=ap,
                   roi_visits=rvt(res.frames, layout, params, ap))
        assert before["metrics"]["roi_n_visits"] >= 2  # the trial has something to measure
        # bookkeeping columns added after BASE (not measures): the old switches cut the window by frame / fps
        assert now["metrics"].pop("qc_window_clock") == "frame / fps"
        # did the camera's picture freeze: no video here, so not known
        assert np.isnan(now["metrics"].pop("qc_picture_froze_s"))
        # the video check of spots: no video here, so nothing checked
        assert now["metrics"].pop("qc_video_spots_checked") == 0
        assert now["metrics"].pop("qc_video_lookalike_s") == 0
        # the video check of short bursts out of nowhere: no video here either
        assert now["metrics"].pop("qc_islands_checked") == 0
        assert now["metrics"].pop("qc_island_lookalikes") == 0
        assert now["metrics"].pop("qc_island_lookalike_s") == 0
        assert now["metrics"].pop("qc_small_lookalikes") == 0  # nothing far too small
        assert now["metrics"].pop("qc_small_lookalike_s") == 0
        assert now["metrics"].pop("qc_second_inside_dish_s") == 0  # second detection inside the dish
        assert now["metrics"].pop("qc_jump_bursts_checked") >= 0  # short bursts jumped to
        assert now["metrics"].pop("qc_jump_bursts_dropped") == 0
        assert now["metrics"].pop("qc_jump_burst_s") == 0
        assert now["metrics"].pop("qc_video_fill_s") == 0  # unseen stretches filled from the video: no video
        assert now["metrics"].pop("qc_video_fill_stretches") == 0
        assert now["metrics"].pop("qc_video_fill_unfilled_s") == 0
        assert np.isnan(now["metrics"].pop("qc_video_fill_head_err_bl"))
        assert now["metrics"].pop("qc_second_detection_s") == 0  # tracked with one detection per frame
        # the video check of unseen light stretches, and layouts of another recording
        for k in ("qc_light_gaps_checked", "qc_light_gaps_dark_s", "qc_light_gaps_light_s", "qc_light_gaps_undecided",
                  "qc_wall_gaps_checked", "qc_wall_gaps_light_s"):  # the last two: Dec 30, 2024
            assert now["metrics"].pop(k) == 0
        assert not now["metrics"].pop("qc_layout_problem")
        # the video check of resting unseen: no video, so none found and nothing looked at
        assert now["metrics"].pop("rest_unseen_s") == 0
        assert now["metrics"].pop("qc_rest_stretches_checked") == 0
        assert now["metrics"].pop("rest_zone_s") == 0  # so no rest given a zone either
        for col in ("rest_unseen", "zone_rest", "video_fill"):  # video_fill: filled from the video
            if col in now.get("frames", pd.DataFrame()):
                assert not now["frames"].pop(col).any()
        assert now["metrics"].pop("qc_not_filmed_s") == 0  # the camera never hung
        assert not now["frames"].pop("not_filmed").any()
        # body size and shape: new columns; the body length in mm is the same as before
        for k in ("eye_distance_mm", "body_length_eye_ratio", "qc_frac_shape_odd", "qc_lens_k",
                  "qc_body_length_detections", "qc_eye_distance_detections"):
            now["metrics"].pop(k)
        # every body-length measure also in mm and mm/s: new columns, the BL value x mm_per_bl
        from tadpole_behavior.metrics import mm_twin

        for k in [c for c in list(now["metrics"]) if mm_twin(c) and mm_twin(c) not in before["metrics"]]:
            if mm_twin(k) in now["metrics"]:
                v = now["metrics"].pop(mm_twin(k))
                assert v == pytest.approx(now["metrics"][k] * now["metrics"]["mm_per_bl"], nan_ok=True)
        assert now["metrics"].pop("mm_per_bl") == pytest.approx(before["metrics"]["body_length_mm"])
        for col in ("head_len_rel", "body_path_rel", "shape_odd"):
            now["frames"].pop(col)
        # swimming speed outside the ROI in more detail (preference.py): new columns only; the ROI and
        # control swimming speeds are the same as before, and light minus green is their difference
        if "how_ctrl_minus_roi_swim_speed_mm_s" in now["metrics"]:
            d = now["metrics"].pop("how_ctrl_minus_roi_swim_speed_mm_s")
            if np.isfinite(d):
                assert d == pytest.approx(now["metrics"]["how_ctrl_swim_speed_mm_s"]
                                          - now["metrics"]["how_roi_swim_speed_mm_s"])
            for k in ["how_exit_swim_speed_after_mm_s", "how_ctrl_swim_speed_rest_mm_s", "how_ctrl_next_swim_speed_mm_s",
                      "how_ctrl_across_swim_speed_mm_s"] + [f"how_{w}_swim_speed_part{i}_mm_s" for w in ("roi", "ctrl")
                                                            for i in (1, 2, 3)]:
                now["metrics"].pop(k)
        # changed for good, because the earlier ones were wrong: the tail beat (counted from positions
        # smoothed over longer than a beat), the preference profile's shares by quarter (filled frames had no quarter),
        # and the wording of two warnings
        now["frames"].pop("bend_smooth_deg"), now["bouts"].pop("start_seen")
        for d in (before["metrics"], now["metrics"], before["bouts"], now["bouts"]):
            d.pop("bend_osc_freq_hz_apparent")
        assert now["bouts"].pop("bend_amp_deg").to_numpy() == pytest.approx(before["bouts"].pop("bend_amp_deg").to_numpy(),
                                                                              nan_ok=True)
        for k in ("how_roi_pct_of_moving_time", "how_ctrl_still_pct"):
            if k in now["metrics"]:
                assert now["metrics"].pop(k) == pytest.approx(before["metrics"].pop(k), abs=2)
        for d in (before, now):
            d["warnings"] = [w for w in d["warnings"] if "tail beat" not in w and "was visible for only" not in w]
            # the warnings were worded anew on Dec 30, 2024: as many of them, with the same numbers in them
            d["warnings"] = [sorted(set(re.findall(r"\d+(?:\.\d+)?", w))) for w in d["warnings"]]
        for k, v in now.items():
            _assert_same(before[k], v, f"{name}.{k}")
