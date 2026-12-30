"""Event tables and trial-level summary metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AnalysisParams
from .events import detect_swimming, detect_stalls, runs
from .io import video_time
from .kinematics import unwrap_nan, wrap_deg

PREFERRED_PAIRS = [("light", "dark"), ("green", "light"), ("green", "dark"), ("light", "green")]

# Output names in earlier versions, when the speed-defined "swim bouts" were renamed "swim
# episodes" (and their count "swim starts"): in the papers on this assay a "swimming bout" is an ROI
# visit (enter -> exit; roi_n_visits here). Old results folders still use these names.
LEGACY_COLUMNS = {
    "n_bouts": "n_swim_starts",
    "bout_rate_per_min": "swim_starts_per_min",
    "mean_bout_duration_s": "mean_swim_episode_s",
    "mean_bout_distance_bl": "mean_swim_episode_distance_bl",
    "mean_bout_peak_speed_bl_s": "mean_swim_episode_peak_speed_bl_s",
    "median_interbout_interval_s": "median_pause_between_swims_s",
    "mean_bout_straightness": "mean_swim_episode_straightness",
    "mean_bout_bend_amp_deg": "mean_swim_episode_bend_amp_deg",
    "mean_bout_tail_curve_amp_deg": "mean_swim_episode_tail_curve_amp_deg",
    "mean_abs_bout_heading_change_deg": "mean_abs_swim_episode_heading_change_deg",
    "bout": "swim_episode",
    "interbout_interval_s": "pause_to_next_s",
}


def upgrade_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename pre-2024-11-11 output columns (summary, time bins, swim-episode table) to today's
    names, incl. the per-zone bout_rate_per_min_<zone>; current names are left alone."""
    ren = {}
    for c in df.columns:
        new = LEGACY_COLUMNS.get(c)
        if new is None and c.startswith("bout_rate_per_min_"):
            new = "swim_starts_per_min_" + c[len("bout_rate_per_min_"):]
        if new and new not in df.columns:
            ren[c] = new
    return df.rename(columns=ren) if ren else df


# Measures in the tadpole's own body lengths (BL, BL/s) and their twins in mm (mm/s) on the dish scale. Tadpoles are compared in mm and mm/s:
# the measured body length varies between days, so dividing by it adds noise to a comparison. BL units stay for the thresholds within a trial (swimming, still).
NOT_BL_UNITS = frozenset({"edge_band_bl", "median_eye_sep_bl", "mm_per_bl"})  # a setting, a proportion, the scale


def mm_twin(col: str) -> str | None:
    """The mm / mm/s name of a body-length measure ('p95_speed_bl_s' -> 'p95_speed_mm_s'), or None."""
    col = str(col)
    if col in NOT_BL_UNITS or col.startswith("qc_"):
        return None
    if "_bl_s" in col:
        return col.replace("_bl_s", "_mm_s", 1)
    if col.startswith("distance_bl_"):
        return "distance_mm_" + col[len("distance_bl_"):]
    if col.endswith("_bl"):
        return col[:-3] + "_mm"
    return None


def is_bl_unit(col: str) -> bool:
    """A measure in body lengths or body lengths per second (left out when tadpoles are compared)."""
    return mm_twin(col) is not None


def add_mm_twins(m: dict) -> dict:
    """Fill (in place) the mm / mm/s twin of every body-length measure that has none: value x mm_per_bl."""
    try:
        k = float(m.get("mm_per_bl"))
    except (TypeError, ValueError):
        return m
    if not np.isfinite(k) or k <= 0:
        return m
    for c in list(m):
        t = mm_twin(c)
        if t is None:
            continue
        have = m.get(t)
        if have is not None and not (isinstance(have, float) and np.isnan(have)):
            continue
        try:
            v = float(m[c])
        except (TypeError, ValueError):
            continue
        m[t] = v * k if np.isfinite(v) else np.nan
    return m


def add_mm_twin_columns(df: pd.DataFrame) -> pd.DataFrame:
    """The same for a table (one row per trial): missing twins filled from the column x mm_per_bl."""
    if "mm_per_bl" not in df:
        return df
    k = pd.to_numeric(df["mm_per_bl"], errors="coerce")
    k = k.where(k > 0)
    new = {}
    for c in df.columns:
        t = mm_twin(c)
        if t is None:
            continue
        v = pd.to_numeric(df[c], errors="coerce") * k
        if t in df.columns:
            old = pd.to_numeric(df[t], errors="coerce")
            if old.notna().all():
                continue
            new[t] = old.fillna(v)
        else:
            new[t] = v
    if not new:
        return df
    out = pd.concat([df.drop(columns=[c for c in new if c in df.columns]), pd.DataFrame(new, index=df.index)], axis=1)
    return out.copy()  # one block (pandas PerformanceWarning otherwise)


def preference_pair(zone_names: list[str], params: AnalysisParams,
                    areas: dict[str, float] | None = None) -> tuple[str, str] | None:
    """(a, b) for the preference index. Default: if one zone is clearly smaller (an ROI,
    e.g. 25% vs 75%) it is `a`, so positive = preference for the ROI stimulus."""
    if params.zones.preference_pair:
        a, b = params.zones.preference_pair
        return (a, b)
    if areas and len(zone_names) == 2:
        a, b = sorted(zone_names, key=lambda z: areas.get(z, np.nan))
        if areas[b] - areas[a] > 0.1:
            return (a, b)
    names = set(zone_names)
    for a, b in PREFERRED_PAIRS:
        if a in names and b in names:
            return (a, b)
    if len(zone_names) == 2:
        return (zone_names[0], zone_names[1])
    return None


def _circmean_deg(a: np.ndarray) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return np.nan
    r = np.radians(a)
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())))


def _swing(x: np.ndarray) -> float:
    """How far a signal swings to each side: half its 5-95% range."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float((np.percentile(x, 95) - np.percentile(x, 5)) / 2) if len(x) >= 4 else np.nan


TAIL_BEAT_MIN_SWIM_S = 10.0  # a trial's tail beat needs this much swimming, in stretches of 1 s or more
TAIL_BEAT_FROM_HZ = 3.0  # slower swings of the body are turns, not tail beats
TAIL_BEAT_CLEAR = 1.5  # the peak stands this many times above the middle of the spectrum


def tail_beat_hz(bends: list[np.ndarray], fps: float, min_s: float = TAIL_BEAT_MIN_SWIM_S) -> float:
    """How often the tail beats while the tadpole swims (per second): the peak of the mean spectrum of the body bend
    over the given stretches of swimming (1 s or longer, in pieces of 1 s), between 3 Hz and just under half the frame
    rate. NaN with less than min_s of swimming or without a clear peak.

    Checked: 60 fps videos show 9-12 beats per second with a clear peak, and the same videos thinned to
    30 fps show the same (within 1); at 20-24 fps a beat above 10-12 per second would read too low. (Before, the bend
    was taken after the 0.2 s smoothing of the positions and its zero crossings were counted: 0.8-2 per second.)"""
    from scipy.signal import welch

    n = int(round(fps))
    stretches = [np.asarray(x, float) for x in bends]
    stretches = [x for x in stretches if len(x) >= n and np.isfinite(x).all()]
    total = sum(len(x) for x in stretches)
    if n < 8 or total < max(min_s * fps, n):
        return np.nan
    power = 0.0
    for x in stretches:
        f, p = welch(x - x.mean(), fps, nperseg=n, noverlap=n // 2, nfft=4 * n)
        power = power + p * len(x)
    k = np.flatnonzero((f >= TAIL_BEAT_FROM_HZ) & (f <= 0.48 * fps))
    top = k[np.argmax(power[k])]
    if top in (k[0], k[-1]) or power[top] < TAIL_BEAT_CLEAR * np.median(power[k]):
        return np.nan  # no peak: the slope of the slow turns, or noise
    return float(f[top])


def _seen_stretches(x: np.ndarray) -> list[np.ndarray]:
    """The parts of a signal without missing values."""
    return [x[a:b] for a, b in runs(np.isfinite(x))]


# ---------------------------------------------------------------------------- tables


def annotate_events(df: pd.DataFrame, params: AnalysisParams) -> pd.DataFrame:
    fps = df.attrs["fps"]
    df.attrs["measure_edge_fixes"] = bool(params.measure_edge_fixes)  # read by extra_metrics (no params there)
    b, s = params.swim_episodes, params.stalls
    df["swimming"] = detect_swimming(df["speed_bl_s"].to_numpy(), fps, b.onset_speed_bl_s,
                                     b.offset_speed_bl_s, b.min_duration_s, b.merge_gap_s)
    df["stalled"] = detect_stalls(df["speed_bl_s"].to_numpy(), fps, s.max_speed_bl_s, s.min_duration_s)
    tail_sd = df["tail_sd_bl"].to_numpy() if "tail_sd_bl" in df else np.full(len(df), np.nan)
    known = np.isfinite(tail_sd)
    active = known & (np.nan_to_num(tail_sd) > s.tail_active_sd_bl)
    df["hovering"] = df["stalled"].to_numpy() & active  # body still, tail moving
    df["quiescent"] = df["stalled"].to_numpy() & known & ~active  # body and tail still
    return df


KINEMATIC_COLS = ("x_px", "y_px", "head_x_px", "head_y_px", "body_x_px", "body_y_px", "tail_x_px", "tail_y_px",
                  "speed_px_s", "speed_bl_s", "speed_mm_s", "heading_deg", "ang_vel_deg_s", "bend_deg", "bend_smooth_deg",
                  "tail_curve_deg", "tail_lateral_bl", "head_yaw_deg", "head_dir_deg", "head_turn_rate_deg_s", "head_speed_bl_s",
                  "eye_sep_bl", "eye_sep_rel", "dist_wall_px", "dist_wall_bl", "dist_wall_mm", "tail_sd_bl")


HIDDEN_VISIBLE_MIN_FRAC = 0.25  # >= this share of detections over the hidden zone...
HIDDEN_VISIBLE_DEEP_BL = 2.0  # ...and >= HIDDEN_VISIBLE_DEEP_FRAC of all detections this far inside it
HIDDEN_VISIBLE_DEEP_FRAC = 0.10


def _visible_roi(layout, hz: str):
    """The ROI zone object next to a hidden zone: the layout's ROI (smallest zone), else the first
    zone that is not the hidden one (two equal halves)."""
    roi = layout.roi_zone()
    name = roi if roi and roi != hz else next(zz.name for zz in layout.zones if zz.name != hz)
    return next(zz for zz in layout.zones if zz.name == name)


def hidden_zone_visible(df: pd.DataFrame, layout, params: AnalysisParams) -> tuple[bool, dict]:
    """Is the 'hidden' zone actually visible in this video (e.g. light/dark filmed with infrared)?
    Yes if the tadpole is detected over it often (>= 25% of detections) and deep inside it (>= 10%
    of detections more than 2 BL from the ROI border), which an invisible zone never gives."""
    from .arena import border_signed_distance

    hz = params.zones.hidden_zone
    info = {"frac_detections_in_hidden": 0.0, "frac_detections_deep_in_hidden": 0.0}
    if not hz or hz not in layout.zone_names or len(layout.zone_names) < 2 or not params.zones.hidden_zone_auto:
        return False, info
    pts = df[["zone_pt_x_px", "zone_pt_y_px"]].to_numpy(float)
    det = np.isfinite(pts).all(axis=1) & df["raw_valid"].to_numpy(bool) if "raw_valid" in df else np.isfinite(pts).all(axis=1)
    if det.sum() < 100:
        return False, info
    z = df["zone"].fillna("").to_numpy()
    roi_obj = _visible_roi(layout, hz)
    depth = -border_signed_distance(pts, roi_obj, layout.arena) / df.attrs["body_length_px"]  # > 0 = outside the ROI
    in_h = det & (z == hz)
    info["frac_detections_in_hidden"] = float(in_h.sum() / det.sum())
    info["frac_detections_deep_in_hidden"] = float((in_h & (np.nan_to_num(depth) >= HIDDEN_VISIBLE_DEEP_BL)).sum() / det.sum())
    visible = (info["frac_detections_in_hidden"] >= HIDDEN_VISIBLE_MIN_FRAC
               and info["frac_detections_deep_in_hidden"] >= HIDDEN_VISIBLE_DEEP_FRAC)
    return visible, info


def cut_off_roi(layout, roi_obj, hz: str, frame_wh, reach_px: float = 0.0) -> np.ndarray:
    """Points (image px, about 1 per 4 px) of the ROI's floor that lie outside the video picture, when the
    cut-off part of the dish holds both the ROI and the hidden zone, so that a tadpole can go from the ROI to the
    hidden zone unseen there; otherwise none. frame_wh: (width, height) of the picture (None: unknown, none).
    reach_px: how far past the floor's edge (the fitted circle) the tadpole can be, on the sloping wall (1 body
    length, as in the heatmap): the cut-off part includes that wall band.

    Why: the video's edge can cut a strip of floor off the
    bottom of the dish, across the light/dark border. A tadpole then crosses between
    light and dark there unseen (left the view in the light and came back across the border from the dark, and the
    other way round); both gaps had been counted as light, because only the visible border led into the dark."""
    if frame_wh is None or hz not in layout.zone_names:
        return np.zeros((0, 2))
    w, h = int(frame_wh[0]), int(frame_wh[1])
    a = layout.arena
    rr = a.r + max(0.0, float(reach_px))
    g = np.arange(-rr, rr + 4.0, 4.0)
    gx, gy = np.meshgrid(a.cx + g, a.cy + g)
    p = np.column_stack([gx.ravel(), gy.ravel()])
    p = p[(np.hypot(p[:, 0] - a.cx, p[:, 1] - a.cy) <= rr) & ((p[:, 0] < 0) | (p[:, 1] < 0) | (p[:, 0] > w - 1)
                                                            | (p[:, 1] > h - 1))]
    if not len(p):
        return p
    in_roi = roi_obj.contains(p)
    # the hidden zone: whatever no other zone claims (its own polygon stops at the floor's edge, the wall band not)
    others = [z for z in layout.zones if z.name not in (hz, roi_obj.name) and not z.rest]
    hidden = ~in_roi & ~np.any([z.contains(p) for z in others], axis=0) if others else ~in_roi
    if not (in_roi.any() and hidden.any()):
        return np.zeros((0, 2))
    # the two must meet outside the picture (one cut across the border), not lie at two separate edges
    r, q = p[in_roi], p[hidden]
    step = max(1, len(q) // 2000)
    meet = min(float(np.hypot(*(r - x).T).min()) for x in q[::step])
    return r if meet <= 8.0 * step else np.zeros((0, 2))


def apply_hidden_zone(df: pd.DataFrame, layout, params: AnalysisParams) -> tuple[pd.DataFrame, dict]:
    """Light/dark videos where the tadpole is invisible over the dark area.

    * Tracking gaps whose last and next sighting are within `hidden_border_bl` of the ROI's
      stimulus border (the only way into the dark) become time in the hidden zone.
    * Where the video cuts off part of the dish that holds both the ROI and the hidden zone (a dish
      placed partly outside the picture), that cut-off part is a second, unseen way into the dark: a
      gap from the visible border to the video edge there (or back) is hidden-zone time too
      (cut_off_roi, zones.cut_edge_bl). A gap from that edge back to it stays as before: the tadpole
      was in the cut-off part of the ROI (or rested there, bridge_stayed_put).
    * Gaps that start or end away from the border are tracking failures and stay missing.
    * Movement data inside the hidden zone (e.g. stray detections) are blanked, so every
      kinematic measure describes the visible area only.
    """
    from .arena import border_signed_distance

    hz = params.zones.hidden_zone
    info = {"hidden_zone": hz, "hidden_gaps": 0, "hidden_s": 0.0, "failed_gaps": 0, "failed_s": 0.0,
            "cut_gaps": 0, "cut_s": 0.0}
    names = layout.zone_names
    if not hz or hz not in names or len(names) < 2:
        return df, info
    fps, bl = df.attrs["fps"], df.attrs["body_length_px"]
    roi_obj = _visible_roi(layout, hz)
    z = df["zone"].to_numpy().copy()
    pts = df[["zone_pt_x_px", "zone_pt_y_px"]].to_numpy()
    sd = border_signed_distance(pts, roi_obj, layout.arena)
    band = params.zones.hidden_border_bl * bl
    n = len(df)
    inferred = np.zeros(n, bool)
    cut = cut_off_roi(layout, roi_obj, hz, df.attrs.get("frame_wh"), reach_px=bl)
    cut_band = params.zones.cut_edge_bl * bl
    # area of the ROI outside the picture (px², floor and wall band; 0 when it does not matter), and of its floor alone
    info["cut_roi_px2"] = 16.0 * len(cut)
    info["cut_roi_floor_px2"] = 16.0 * int(np.sum(np.hypot(cut[:, 0] - layout.arena.cx, cut[:, 1] - layout.arena.cy)
                                                 <= layout.arena.r)) if len(cut) else 0.0

    def at_cut(i: int) -> bool:  # last/next seen within cut_edge_bl of the ROI floor outside the video
        return bool(len(cut) and np.isfinite(pts[i]).all() and np.hypot(*(cut - pts[i]).T).min() < cut_band)

    for s, e in runs(z == ""):
        near_before = s == 0 or (np.isfinite(sd[s - 1]) and abs(sd[s - 1]) < band) or z[s - 1] == hz
        near_after = e >= n or (np.isfinite(sd[e]) and abs(sd[e]) < band) or z[e] == hz
        cut_b, cut_a = s > 0 and at_cut(s - 1), e < n and at_cut(e)
        # one end seen at the border, the other at the cut-off part: it crossed unseen. From that edge back to it is
        # not a crossing, nor a gap to the start or end of the trial (it may lie in the cut-off part of the ROI)
        seen_b = s > 0 and near_before and not cut_b
        seen_a = e < n and near_after and not cut_a
        via_cut = (seen_b and cut_a) or (seen_a and cut_b)
        if (near_before and near_after) or via_cut:
            z[s:e] = hz
            inferred[s:e] = True
            info["hidden_gaps"] += 1
            info["hidden_s"] += (e - s) / fps
            if not (near_before and near_after):
                info["cut_gaps"] += 1
                info["cut_s"] += (e - s) / fps
        else:
            info["failed_gaps"] += 1
            info["failed_s"] += (e - s) / fps
    hidden = z == hz
    # a tadpole lying across the edge with one eye on each side (gut and tail in the light) is real,
    # not a stray detection over the dark: it keeps its 'straddle' flag, so times_to_check lists it
    # for a person to decide, just as when the eye midpoint is a pixel on the light side
    across = df["straddle"].to_numpy(bool) & ~inferred if "straddle" in df else np.zeros(n, bool)
    df["zone"] = z
    df["zone_inferred"] = inferred
    for c in KINEMATIC_COLS:
        if c in df:
            df.loc[hidden, c] = np.nan
    for c in ("valid", "in_edge"):
        if c in df:
            df.loc[hidden, c] = False
    if "straddle" in df:
        df.loc[hidden & ~across, "straddle"] = False
    return df, info


def _edge_heading(hd: np.ndarray, i: int, step: int, k: int = 5) -> float:
    """Circular mean body direction over up to k tracked frames from frame i going in `step`."""
    vals = []
    j = i
    while 0 <= j < len(hd) and len(vals) < k and abs(j - i) < 4 * k:
        if np.isfinite(hd[j]):
            vals.append(hd[j])
        j += step
    return _circmean_deg(np.array(vals)) if vals else np.nan


def _edge_score(sc: np.ndarray, i: int, step: int, n_max: int) -> float:
    """Median detection score over the run of scored frames starting at i going in `step`
    (at most n_max frames)."""
    vals = []
    j = i
    while 0 <= j < len(sc) and np.isfinite(sc[j]) and len(vals) < n_max:
        vals.append(sc[j])
        j += step
    return float(np.median(vals)) if vals else np.nan


def bridge_stayed_put(df: pd.DataFrame, params: AnalysisParams, layout=None) -> tuple[pd.DataFrame, dict]:
    """Tracking gaps (any length) after which the tadpole is found again where it was (eyes within
    zones.stay_put_bl) and facing the same way (within zones.stay_put_max_turn_deg) get the zone
    of that spot: it rested there unseen. Both sightings must be confident (median score >=
    zones.stay_put_min_score), so a look-alike flickering at one spot cannot anchor it. Runs
    BEFORE apply_hidden_zone, so on light/dark videos a tadpole resting in the light next to the
    border is not counted as gone into the dark. Only the zone is filled; positions stay missing."""
    zp = params.zones
    info = {"stayed_gaps": 0, "stayed_s": 0.0}
    z = df["zone"].to_numpy().copy()
    stayed = np.zeros(len(z), bool)
    bl, fps = df.attrs["body_length_px"], df.attrs["fps"]
    if zp.stay_put_bl > 0 and np.isfinite(bl) and bl > 0:
        pts = df[["zone_pt_x_px", "zone_pt_y_px"]].to_numpy()
        hd = df["heading_deg"].to_numpy() if "heading_deg" in df else np.full(len(z), np.nan)
        sc = df["mean_score"].to_numpy(float) if "mean_score" in df else None
        n_sc = max(1, int(round(0.5 * fps)))
        sd = None  # eyes' distance from the ROI border (BL)
        roi = layout.roi_zone() if layout is not None and layout.zone_names else None
        if roi is not None and zp.stay_put_min_border_bl > 0:
            from .arena import border_signed_distance

            roi_obj = next(zz for zz in layout.zones if zz.name == roi)
            sd = np.abs(border_signed_distance(pts, roi_obj, layout.arena)) / bl
        for s, e in runs(z == ""):
            if s == 0 or e >= len(z) or z[s - 1] == "" or z[s - 1] != z[e]:
                continue
            a, b = pts[s - 1], pts[e]
            if not (np.isfinite(a).all() and np.isfinite(b).all()) or np.linalg.norm(b - a) > zp.stay_put_bl * bl:
                continue
            if sc is not None and zp.stay_put_min_score > 0:
                s0, s1 = _edge_score(sc, s - 1, -1, n_sc), _edge_score(sc, e, 1, n_sc)
                if not (s0 >= zp.stay_put_min_score and s1 >= zp.stay_put_min_score):
                    continue
            if sd is not None and not (sd[s - 1] >= zp.stay_put_min_border_bl and sd[e] >= zp.stay_put_min_border_bl):
                continue
            h0, h1 = _edge_heading(hd, s - 1, -1), _edge_heading(hd, e, 1)
            if not (np.isfinite(h0) and np.isfinite(h1)) or abs(wrap_deg(h1 - h0)) > zp.stay_put_max_turn_deg:
                continue
            z[s:e] = z[s - 1]
            stayed[s:e] = True
            info["stayed_gaps"] += 1
            info["stayed_s"] += (e - s) / fps
    df["zone"] = z
    df["zone_stayed"] = stayed
    return df, info


def bridge_same_zone_gaps(df: pd.DataFrame, params: AnalysisParams,
                          roi: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Give short zone-less gaps the zone seen on both sides of them (see zones.bridge_gap_s), gaps
    with the ROI on both sides up to zones.bridge_roi_gap_s the ROI, and gaps with one zone outside
    the ROI on both sides up to zones.bridge_outside_gap_s that zone (roi: the layout's ROI, by
    default df.attrs['roi_zone'] from compute_kinematics; without one only the short rule applies).
    Runs after apply_hidden_zone, so on light/dark videos a gap that may have gone into the dark is
    already the hidden zone. Only the zone label is filled (zone_bridged = True); positions stay
    missing, so no movement is invented."""
    info = {"bridged_gaps": 0, "bridged_s": 0.0, "roi_bridged_gaps": 0, "roi_bridged_s": 0.0,
            "outside_bridged_gaps": 0, "outside_bridged_s": 0.0}
    fps = df.attrs["fps"]
    max_n = int(round(params.zones.bridge_gap_s * fps))
    roi = roi if roi is not None else df.attrs.get("roi_zone")
    max_roi = int(round(params.zones.bridge_roi_gap_s * fps)) if roi else 0
    max_out = int(round(params.zones.bridge_outside_gap_s * fps)) if roi else 0
    z = df["zone"].to_numpy().copy()
    bridged = np.zeros(len(z), bool)
    if max_n > 0 or max_roi > 0 or max_out > 0:
        for s, e in runs(z == ""):
            if not (s > 0 and e < len(z) and z[s - 1] == z[e]):
                continue
            long_ok = max_roi if z[e] == roi else max_out
            by_long = max_n < e - s <= long_ok
            if e - s <= max_n or by_long:
                z[s:e] = z[s - 1]
                bridged[s:e] = True
                info["bridged_gaps"] += 1
                info["bridged_s"] += (e - s) / fps
                if by_long:
                    key = "roi" if z[e] == roi else "outside"
                    info[f"{key}_bridged_gaps"] += 1
                    info[f"{key}_bridged_s"] += (e - s) / fps
    df["zone"] = z
    df["zone_bridged"] = bridged
    return df, info


def video_clock(t_s: float) -> str:
    """Seconds -> 'm:ss.s' (for finding an event in the video)."""
    if not np.isfinite(t_s):
        return ""
    t = round(float(t_s), 1)  # round first, so 119.97 s is 2:00.0, not 1:60.0
    return f"{int(t // 60)}:{t % 60:04.1f}"


APPROACH_COLS = ["side", "start_s", "video_time", "closest_s", "end_s", "duration_s", "min_dist_bl", "border",
                 "outcome", "turn_deg", "u_turn"]


def border_approach_table(df: pd.DataFrame, layout, params: AnalysisParams) -> pd.DataFrame:
    """Every approach to the ROI's stimulus border (not the dish wall), one row each.

    An approach starts when the tadpole (zone point, i.e. the eyes by default) is at least
    zones.turnback_from_bl from the border and comes within zones.border_band_bl of it. Its
    outcome is "turned back" (back to turnback_from_bl on the same side without crossing),
    "crossed", "tracking lost" or "window end". turn_deg = how far the body direction
    (gut -> head) turned from the start of the approach to the moment it was back at
    turnback_from_bl (positive = counterclockwise in the image); |turn_deg| >= zones.uturn_min_deg
    = a U-turn. side "inside" = approaches from within the ROI (the tadpole turning to stay
    in); side "outside" = from the rest of the dish (turning away from the ROI), only when the
    tadpole is visible there (not on light/dark videos with a hidden dark zone). With
    measure_edge_fixes, an outside approach that turned back without a U-turn and came closest
    within CORNER_BL of the ROI's corner (dish centre) is "passed the corner": swimming past the
    corner, not turning away.
    """
    from .arena import border_signed_distance, nearest_border, stimulus_borders

    roi = layout.roi_zone()
    if roi is None:
        return pd.DataFrame(columns=APPROACH_COLS)
    fps, bl = df.attrs["fps"], df.attrs["body_length_px"]
    zp = params.zones
    roi_obj = next(zz for zz in layout.zones if zz.name == roi)
    borders = stimulus_borders(roi_obj, layout.arena)
    if not borders:
        return pd.DataFrame(columns=APPROACH_COLS)
    pts = df[["zone_pt_x_px", "zone_pt_y_px"]].to_numpy()
    sd = border_signed_distance(pts, roi_obj, layout.arena) / bl
    bidx, _ = nearest_border(pts, borders)
    heading = df["heading_deg"].to_numpy() if "heading_deg" in df else np.full(len(df), np.nan)
    z = df["zone"].to_numpy()
    n = len(df)
    near, far = zp.border_band_bl, zp.turnback_from_bl
    hidden = bool(zp.hidden_zone) and zp.hidden_zone in layout.zone_names
    sides = [("inside", z == roi, sd)]
    if not hidden:
        sides.append(("outside", (z != roi) & (z != ""), -sd))
    rows, closest = [], []
    for side, member, x in sides:
        fin = np.isfinite(x)
        for a, b in runs(member):
            last_far = None
            k = a
            while k < b:
                if fin[k] and x[k] > far:
                    last_far = k
                elif last_far is not None and fin[k] and x[k] < near:
                    back = next((j for j in range(k, b) if fin[j] and x[j] > far), None)
                    stop = back if back is not None else b
                    i_min = k + int(np.nanargmin(x[k:stop]))
                    closest.append(i_min)
                    if back is not None:
                        outcome = "turned back"
                    elif b >= n:
                        outcome = "window end"
                    elif z[b] == "":
                        outcome = "tracking lost"
                    else:
                        outcome = "crossed"
                    turn = np.nan
                    if back is not None:
                        h = unwrap_nan(heading[last_far:back + 1])
                        ok = np.flatnonzero(np.isfinite(h))
                        if len(ok) >= 2:
                            turn = float(h[ok[-1]] - h[ok[0]])
                    rows.append({
                        "side": side, "start_s": last_far / fps, "video_time": video_clock(video_time(df, last_far)),
                        "closest_s": i_min / fps, "end_s": stop / fps, "duration_s": (stop - last_far) / fps,
                        "min_dist_bl": float(x[i_min]),
                        "border": borders[bidx[i_min]][2] if bidx[i_min] >= 0 else "",
                        "outcome": outcome, "turn_deg": turn,
                        "u_turn": bool(np.isfinite(turn) and abs(turn) >= zp.uturn_min_deg),
                    })
                    last_far = back
                    k = stop + 1 if back is not None else b
                    continue
                k += 1
    out = pd.DataFrame(rows, columns=APPROACH_COLS)
    if params.measure_edge_fixes and len(out):
        # passing close by the ROI's corner (where its two borders meet, at the dish centre) brings the
        # eyes within the band and away again without turning: not a turn away from the ROI
        corners = _roi_corners(borders, layout.arena)
        if len(corners):
            p = pts[np.array(closest, int)]
            d = np.linalg.norm(p[:, None, :] - corners[None], axis=-1).min(axis=1) / bl
            passed = ((out["side"] == "outside") & (out["outcome"] == "turned back") & ~out["u_turn"].astype(bool)
                      & (np.nan_to_num(d, nan=np.inf) <= CORNER_BL)).to_numpy()
            out.loc[passed, "outcome"] = "passed the corner"
    return out.sort_values("start_s", ignore_index=True) if len(out) else out


CORNER_BL = 1.0  # outside approaches closest to the ROI's corner within this (BL) may be a pass-by


def _roi_corners(borders: list, arena) -> np.ndarray:
    """Points where an ROI border ends inside the dish (not at the wall): the corner of a quadrant
    ROI at the dish centre. (k, 2) array; empty for a half."""
    out = []
    for a, b, _ in borders:
        pts = np.vstack([a, b])
        keys = [tuple(np.round(q, 3)) for q in pts]
        ends = [q for q, kk in zip(pts, keys) if keys.count(kk) == 1]  # polyline ends: vertices used once
        out += [q for q in ends if arena.radial_distance(q) < 0.9 * arena.r]
    return np.array(out, float).reshape(-1, 2)


def roi_visit_table(df: pd.DataFrame, layout, params: AnalysisParams,
                    approaches: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per ROI visit: duration, how it began/ended, entry & exit speed, depth reached,
    time near the stimulus border, swimming/stalling and wall-hugging inside the visit.

    ROI-preference columns:
      border_in / border_out: the stimulus border it came in / went out by (clock position)
      visit_type: "pass-through" (in by one border, out by the other, e.g. while swimming
        around the dish along the wall), "turned back" (out by the border it came in by: it
        turned around inside the ROI), "unclear (tracking gap)", "one border" (an ROI with a
        single border, e.g. a half), "started before window", "still in at window end"
      peek: a turned-back visit of at most zones.peek_max_s that came in from a real time
        outside: not when the time out before or after it is a head dip (then the head is
        just going back and forth across the border)
      time_out_before_s / quick_reentry: time outside since the previous visit; quick if
        <= zones.reentry_max_s (the tadpole went out and came straight back). With
        zones.untracked_not_outside, frames without a zone are not counted as outside (none seen
        outside = NaN) and a re-entry straight from such frames is never quick
      reentry_kind: "head dip" if that time out was <= zones.head_dip_max_s (checked on the
        video: the head crosses the border and the body stays visible in the ROI, a
        fish-hook across the border), "excursion" if longer but still quick, else ""
      n_turnbacks / n_uturns: approaches to the border from inside that turned back (see
        border_approach_table)
      stall_s / n_stalls / stall_at_border_s: stalling inside the visit; at the border =
        within zones.near_border_bl of the stimulus border
    """
    from .arena import border_signed_distance, nearest_border, stimulus_borders

    roi = layout.roi_zone()
    if roi is None:
        return pd.DataFrame()
    fps, bl = df.attrs["fps"], df.attrs["body_length_px"]
    zp = params.zones
    roi_obj = next(z for z in layout.zones if z.name == roi)
    z = df["zone"].to_numpy()
    pts = df[["zone_pt_x_px", "zone_pt_y_px"]].to_numpy()
    sd = border_signed_distance(pts, roi_obj, layout.arena) / bl
    borders = stimulus_borders(roi_obj, layout.arena)
    bidx, bdist = nearest_border(pts, borders)
    bdist = bdist / bl
    speed = df["speed_bl_s"].to_numpy()
    w = max(1, int(round(zp.entry_window_s * fps)))
    gap = max(1, int(round(zp.bridge_gap_s * fps)))
    band = zp.border_band_bl
    x, y = df["x_px"].to_numpy(), df["y_px"].to_numpy()
    sw = df["swimming"].to_numpy() if "swimming" in df else np.zeros(len(df), bool)
    st = df["stalled"].to_numpy() if "stalled" in df else np.zeros(len(df), bool)
    edge = df["in_edge"].to_numpy()
    seen = df["valid"].to_numpy().astype(bool)
    fix = params.measure_edge_fixes
    n = len(df)
    ins = approaches[approaches["side"] == "inside"] if approaches is not None and len(approaches) else None

    def share(mask: np.ndarray, seg: slice) -> float:
        """Share of the visit's frames; with measure_edge_fixes only of the frames it was seen in."""
        if not fix:
            return float(mask[seg].mean())
        v = seen[seg]
        return float(mask[seg][v].mean()) if v.any() else np.nan

    def border_at(frames, want_roi: bool) -> str | None:
        """Border nearest the first tracked point among `frames` (inside / outside the ROI);
        None if that point is not close to a border or nothing was tracked."""
        for i in frames:
            if (z[i] == roi) != want_roi or bidx[i] < 0:
                continue
            return borders[bidx[i]][2] if bdist[i] <= zp.near_border_bl else None
        return None

    rows = []
    prev_end, prev_out = None, None
    for s, e in runs(z == roi):
        seg = slice(s, e)
        step = np.linalg.norm(np.diff(np.column_stack([x[seg], y[seg]]), axis=0), axis=1)
        dep = sd[seg]
        # entry border: first point seen inside (within the first second), else the last
        # point seen outside just before (entries right after a tracking gap)
        b_in = border_at(range(s, min(e, s + w)), True) if s > 0 else None
        if s > 0 and b_in is None:
            b_in = border_at(range(s - 1, max(-1, s - 1 - gap), -1), False)
        b_out = border_at(range(e - 1, max(s - 1, e - 1 - w), -1), True) if e < n else None
        if e < n and b_out is None:
            b_out = border_at(range(e, min(n, e + gap)), False)
        if s == 0:
            vtype = "started before window"
        elif e >= n:
            vtype = "still in at window end"
        elif len(borders) < 2:
            vtype = "one border"
        elif b_in is None or b_out is None:
            vtype = "unclear (tracking gap)"
        else:
            vtype = "turned back" if b_in == b_out else "pass-through"
        out_before = (s - prev_end) / fps if prev_end is not None else np.nan
        from_lost = False
        if zp.untracked_not_outside and prev_end is not None:
            # frames without a zone are not known to be outside; none seen outside = not known
            n_out = int((z[prev_end:s] != "").sum())
            out_before = n_out / fps if n_out else np.nan
            from_lost = z[s - 1] == ""  # came back in from tracking lost: how long it was out is unknown
        quick = bool(np.isfinite(out_before) and out_before <= zp.reentry_max_s) and not from_lost
        if ins is not None:
            mine = ins[(ins["start_s"] >= s / fps) & (ins["start_s"] < e / fps) & (ins["outcome"] == "turned back")]
            n_tb, n_ut = len(mine), int(mine["u_turn"].sum())
        else:
            n_tb = n_ut = 0
        stall_runs = runs(st[seg])
        rows.append({
            "start_s": s / fps, "end_s": e / fps, "duration_s": (e - s) / fps,
            "video_start": video_clock(video_time(df, s)), "video_end": video_clock(video_time(df, e)),
            "entered": "start of window" if s == 0 else ("from " + (z[s - 1] or "untracked")),
            "left": "end of window" if e >= n else ("to " + (z[e] or "untracked")),
            "border_in": b_in or "", "border_out": b_out or "", "visit_type": vtype,
            "peek": bool(vtype == "turned back" and (e - s) / fps <= zp.peek_max_s),  # head dips removed below
            "time_out_before_s": out_before, "quick_reentry": quick,
            "reentry_kind": ("head dip" if out_before <= zp.head_dip_max_s else "excursion") if quick else "",
            "reentry_same_border": bool(quick and b_in is not None and b_in == prev_out),
            "n_turnbacks": n_tb, "n_uturns": n_ut,
            "stall_s": float(st[seg].sum()) / fps, "n_stalls": len(stall_runs),
            "stall_at_border_s": float((st[seg] & (np.nan_to_num(dep, nan=np.inf) < zp.near_border_bl)).sum()) / fps,
            # with measure_edge_fixes: none for a visit already under way at the window start (no entry
            # seen) or still under way at its end (no exit seen)
            "entry_speed_bl_s": (float(np.nanmean(speed[s:min(e, s + w)]))
                                 if np.isfinite(speed[s:min(e, s + w)]).any() and not (fix and s == 0) else np.nan),
            "exit_speed_bl_s": (float(np.nanmean(speed[max(s, e - w):e]))
                                if np.isfinite(speed[max(s, e - w):e]).any() and not (fix and e >= n) else np.nan),
            "max_depth_bl": float(np.nanmax(dep)) if np.isfinite(dep).any() else np.nan,
            "frac_near_border": ((float(np.mean(np.abs(dep[np.isfinite(dep)]) < band)) if fix
                                  else float(np.nanmean(np.abs(dep) < band))) if np.isfinite(dep).any() else np.nan),
            "path_bl": float(np.nansum(step)) / bl,
            "frac_swimming": share(sw, seg), "frac_stalled": share(st, seg),
            "frac_wall": share(edge, seg),
        })
        prev_end, prev_out = e, b_out
    # a "peek" between head dips is the head going back and forth across the border, not a
    # look in from outside
    for i, r in enumerate(rows):
        dip_after = i + 1 < len(rows) and rows[i + 1]["reentry_kind"] == "head dip"
        if r["peek"] and (r["reentry_kind"] == "head dip" or dip_after):
            r["peek"] = False
    return pd.DataFrame(rows)


def roi_metrics(df: pd.DataFrame, visits: pd.DataFrame, layout, params: AnalysisParams,
                roi_visits: pd.DataFrame | None = None, approaches: pd.DataFrame | None = None) -> dict:
    """Metrics specific to a stimulus ROI (e.g. a 25% light or green quadrant), designed to
    match manual-scoring readouts from the literature while adding kinematic detail."""
    from .arena import border_signed_distance, rotated_zone
    from .events import border_episodes, debounce_labels

    roi = layout.roi_zone()
    if roi is None:
        return {}
    fps, bl, ppm = df.attrs["fps"], df.attrs["body_length_px"], df.attrs.get("px_per_mm")
    zp = params.zones
    z = df["zone"].to_numpy()
    in_roi = z == roi
    valid_zone = z != ""
    n = len(df)
    minutes = n / fps / 60
    areas = layout.area_fractions()
    roi_obj = next(zz for zz in layout.zones if zz.name == roi)
    m: dict = {"roi_zone": roi, "roi_area_frac": areas[roi]}
    # raw occupancy (= the "preference index" of manual-scoring papers; chance = area share)
    m["roi_frac_time"] = float(in_roi[valid_zone].mean()) if valid_zone.any() else np.nan
    # Frames that could not be given a zone (tracking lost where the tadpole should be
    # visible) are left out above. Bounds: all of them outside / all of them inside the ROI.
    # A wide range means roi_frac_time depends on frames the tracker missed: check the video.
    if n:
        m["roi_frac_time_min"] = float(in_roi.sum() / n)
        m["roi_frac_time_max"] = float((in_roi.sum() + (~valid_zone).sum()) / n)
        m["qc_frac_time_unassigned"] = float((~valid_zone).mean())
    # once-per-interval sampling, as done when scoring videos by eye
    step = int(round(zp.sample_every_s * fps))
    idx = np.arange(step, n, step) if step > 0 else np.array([], int)
    idx = idx[valid_zone[idx]] if len(idx) else idx
    m["roi_sampled_frac"] = float(in_roi[idx].mean()) if len(idx) else np.nan
    m["roi_n_samples"] = int(len(idx))
    # visits / entries
    first = np.flatnonzero(valid_zone)
    rv = visits[visits["zone"] == roi] if len(visits) else visits
    entries = rv[rv["start_frame"] > first[0]] if len(rv) and len(first) else rv
    m["roi_entries_per_min"] = len(entries) / minutes if minutes else np.nan
    m["roi_median_visit_s"] = float(rv["duration_s"].median()) if len(rv) else np.nan
    m["roi_frac_time_straddling_border"] = (float(df["straddle"].to_numpy()[valid_zone].mean())
                                            if "straddle" in df and valid_zone.any() else np.nan)
    hidden = bool(zp.hidden_zone) and zp.hidden_zone in layout.zone_names
    if roi_visits is not None and len(roi_visits):
        rvv = roi_visits
        m.update(
            roi_n_visits=len(rvv),
            roi_mean_visit_s=float(rvv["duration_s"].mean()),
            roi_median_entry_speed_bl_s=float(rvv["entry_speed_bl_s"].median()),
            roi_median_exit_speed_bl_s=float(rvv["exit_speed_bl_s"].median()),
            roi_median_max_depth_bl=float(rvv["max_depth_bl"].median()),
            # time-weighted share of ROI time spent close to the stimulus border
            roi_frac_time_near_border=float(np.average(rvv["frac_near_border"].fillna(0), weights=rvv["duration_s"])),
            roi_frac_time_swimming=float(np.average(rvv["frac_swimming"], weights=rvv["duration_s"])),
            roi_frac_time_wall=float(np.average(rvv["frac_wall"], weights=rvv["duration_s"])),
        )
        if params.measure_edge_fixes:
            # out of the ROI frames where the tadpole was seen (= each visit's share weighted by its
            # seen frames), not all ROI frames: unseen (bridged) frames are not "away from the border"
            seen = in_roi & df["valid"].to_numpy().astype(bool)
            if "rest_unseen" in df:  # resting unseen: still, at the place where it was last seen
                seen |= in_roi & df["rest_unseen"].to_numpy(bool)
            dep = border_signed_distance(df[["zone_pt_x_px", "zone_pt_y_px"]].to_numpy(), roi_obj, layout.arena) / bl
            known = in_roi & np.isfinite(dep)
            m["roi_frac_time_near_border"] = (float((np.abs(dep[known]) < zp.border_band_bl).mean())
                                              if known.any() else np.nan)
            for key, col in (("roi_frac_time_swimming", "swimming"), ("roi_frac_time_wall", "in_edge")):
                m[key] = float(df[col].to_numpy().astype(bool)[seen].mean()) if seen.any() else np.nan
    else:  # never went in: 0 bouts (a real count, not a missing value); bout measures undefined
        m.update(roi_n_visits=0, roi_mean_visit_s=np.nan)
    m.update(_roi_preference_behaviour(df, roi_visits, approaches, in_roi, hidden, params))

    # speed in the window after each entry; equal-area control = ROI rotated 180 deg
    speed = df["speed_bl_s"].to_numpy()
    W = int(round(zp.post_entry_window_s * fps))

    def post_entry(member: np.ndarray, starts: np.ndarray) -> tuple[float, int]:
        vals = []
        for s in starts:
            if s + W > n:
                continue
            if member[s:s + W].mean() >= zp.post_entry_min_stay_frac:
                vals.append(np.nanmean(speed[s:s + W]))
        return (float(np.nanmean(vals)) if vals else np.nan), len(vals)

    v, k = post_entry(in_roi, entries["start_frame"].to_numpy() if len(entries) else np.array([], int))
    m["post_entry_speed_bl_s_roi"], m["n_post_entry_roi"] = v, k
    pts = df[["zone_pt_x_px", "zone_pt_y_px"]].to_numpy()
    if zp.border_episode_rule == "approach":  # hysteresis + a U-turn for returns / rejections
        heading = df["heading_deg"].to_numpy() if "heading_deg" in df else None
        ep_kw = dict(far=zp.turnback_from_bl * bl, heading=heading, min_turn_deg=zp.uturn_min_deg)
    elif zp.border_episode_rule == "band":
        ep_kw = {}
    else:
        raise ValueError(f"zones.border_episode_rule must be 'approach' or 'band', not {zp.border_episode_rule!r}")
    if hidden and not roi_obj.rest:
        # Only the ROI side is visible: count exits vs returns at the border from inside.
        # Approaches from the dark side (and U-turns there) cannot be observed.
        sd = border_signed_distance(pts, roi_obj, layout.arena)
        sd[z == zp.hidden_zone] = -1e9  # known to be outside, far from the border
        c = border_episodes(sd, in_roi, zp.border_band_bl * bl, **ep_kw)
        app_in = c["exited"] + c["returned"]
        m.update(roi_border_approaches_from_inside=app_in, roi_border_exits=c["exited"],
                 roi_border_returns=c["returned"],
                 roi_border_return_frac=c["returned"] / app_in if app_in else np.nan,
                 roi_border_entries=c["entered"])
    elif not roi_obj.rest:
        ctrl = rotated_zone(roi_obj, layout.arena)
        raw = np.where(ctrl.contains(pts), "c", np.where(np.isfinite(pts).all(1), "o", ""))
        lab = debounce_labels(raw.astype(object), int(round(zp.min_visit_s * fps)), zp.debounce_first_label)
        in_ctrl = lab == "c"
        starts = np.flatnonzero(in_ctrl[1:] & ~in_ctrl[:-1] & (lab[:-1] != "")) + 1
        v, k = post_entry(in_ctrl, starts)
        m["post_entry_speed_bl_s_control"], m["n_post_entry_control"] = v, k
        m["control_frac_time"] = float(in_ctrl[valid_zone].mean()) if valid_zone.any() else np.nan
        m["control_entries_per_min"] = len(starts) / minutes if minutes else np.nan

        # approaches to the stimulus border: entered vs rejected (U-turn), exited vs returned
        sd = border_signed_distance(pts, roi_obj, layout.arena)
        c = border_episodes(sd, in_roi, zp.border_band_bl * bl, **ep_kw)
        app_out, app_in = c["entered"] + c["rejected"], c["exited"] + c["returned"]
        m.update(
            roi_border_approaches_from_outside=app_out, roi_border_entries=c["entered"],
            roi_border_rejections=c["rejected"],
            roi_border_rejection_frac=c["rejected"] / app_out if app_out else np.nan,
            roi_border_approaches_from_inside=app_in, roi_border_exits=c["exited"],
            roi_border_returns=c["returned"],
            roi_border_return_frac=c["returned"] / app_in if app_in else np.nan,
        )
    if ppm:
        for key in ("post_entry_speed_bl_s_roi", "post_entry_speed_bl_s_control"):
            if key in m:
                m[key.replace("bl_s", "mm_s")] = m[key] * bl / ppm
    # tracking quality per zone: gaps attributed to the zone the animal was last seen in
    zf = pd.Series(np.where(z == "", None, z)).ffill().to_numpy()
    raw_valid = df["raw_valid"].to_numpy() if "raw_valid" in df else df["valid"].to_numpy()
    for zn in layout.zone_names:
        if hidden and zn == zp.hidden_zone:
            continue  # invisible by design
        sel = zf == zn
        m[f"qc_frac_missing_{zn}"] = float((~raw_valid[sel]).mean()) if sel.any() else np.nan
    return m


def _roi_preference_behaviour(df: pd.DataFrame, roi_visits: pd.DataFrame | None, approaches: pd.DataFrame | None,
                              in_roi: np.ndarray, hidden: bool, params: AnalysisParams) -> dict:
    """Ways a tadpole can keep itself in (or out of) the ROI besides plain occupancy:
    turning around inside it, turning back at its border, going out and straight back in, and
    stalling in it. See roi_visit_table and border_approach_table for the definitions."""
    fps = df.attrs["fps"]
    m: dict = {}
    nan = np.nan
    if roi_visits is not None and len(roi_visits) and "visit_type" in roi_visits:
        rv = roi_visits
        vt = rv["visit_type"]
        pt, tb = int((vt == "pass-through").sum()), int((vt == "turned back").sum())
        exits = int((vt != "still in at window end").sum())
        quick = int(rv["quick_reentry"].sum())
        dips = int((rv["reentry_kind"] == "head dip").sum()) if "reentry_kind" in rv else 0
        trips = int((rv["reentry_kind"] == "excursion").sum()) if "reentry_kind" in rv else 0
        roi_min = in_roi.sum() / fps / 60
        stall_s = float(rv["stall_s"].sum())
        m.update(
            roi_visits_pass_through=pt, roi_visits_turned_back=tb,
            roi_visits_unclear=int((vt == "unclear (tracking gap)").sum()),
            roi_frac_visits_turned_back=tb / (pt + tb) if pt + tb else nan,
            roi_peeks=int(rv["peek"].sum()),
            roi_quick_reentries=quick,
            roi_quick_reentry_frac=quick / exits if exits else nan,
            roi_head_dips=dips,
            roi_head_dip_frac=dips / exits if exits else nan,
            roi_head_dips_per_min_in_roi=dips / roi_min if roi_min > 0 else nan,
            roi_quick_excursions=trips,
            roi_quick_excursion_frac=trips / exits if exits else nan,
            roi_median_time_outside_s=float(rv["time_out_before_s"].median()) if rv["time_out_before_s"].notna().any() else nan,
            roi_n_stalls=int(rv["n_stalls"].sum()), roi_stall_s=stall_s,
            roi_frac_stall_at_border=float(rv["stall_at_border_s"].sum()) / stall_s if stall_s > 0 else nan,
        )
    else:
        m.update(roi_visits_pass_through=0, roi_visits_turned_back=0, roi_visits_unclear=0,
                 roi_frac_visits_turned_back=nan, roi_peeks=0, roi_quick_reentries=0, roi_quick_reentry_frac=nan,
                 roi_head_dips=0, roi_head_dip_frac=nan, roi_head_dips_per_min_in_roi=nan, roi_quick_excursions=0,
                 roi_quick_excursion_frac=nan,
                 roi_median_time_outside_s=nan, roi_n_stalls=0, roi_stall_s=0.0, roi_frac_stall_at_border=nan)
    if not hidden and "stalled" in df:
        st = df["stalled"].to_numpy()
        m["roi_stall_share"] = float((st & in_roi).sum() / st.sum()) if st.any() else nan
    roi_min = in_roi.sum() / fps / 60
    if approaches is not None:
        a_in = approaches[approaches["side"] == "inside"]
        tbk = int((a_in["outcome"] == "turned back").sum())
        crossed = int((a_in["outcome"] == "crossed").sum())
        m.update(
            roi_border_turnbacks=tbk, roi_border_uturns=int(a_in["u_turn"].sum()),
            roi_border_turnbacks_per_min_in_roi=tbk / roi_min if roi_min > 0 else nan,
            roi_border_turnback_frac=tbk / (tbk + crossed) if tbk + crossed else nan,
        )
        if not hidden:
            a_out = approaches[approaches["side"] == "outside"]
            ta = int((a_out["outcome"] == "turned back").sum())
            entered = int((a_out["outcome"] == "crossed").sum())
            m.update(roi_outside_turnaways=ta, roi_outside_uturns=int(a_out["u_turn"].sum()),
                     roi_outside_turnaway_frac=ta / (ta + entered) if ta + entered else nan)
    return m


def swim_episode_table(df: pd.DataFrame, params: AnalysisParams) -> pd.DataFrame:
    """One row per swim episode: a stretch of continuous swimming between two stops (faster than
    swim_episodes.onset_speed_bl_s until slower than offset_speed_bl_s)."""
    fps, ppm = df.attrs["fps"], df.attrs.get("px_per_mm")
    bl = df.attrs["body_length_px"]
    n = len(df)
    k = max(1, int(round(0.1 * fps)))  # frames averaged for pre/post heading
    margin = int(round(params.cleaning.smooth_window_s * fps / 2))  # smoothing spreads a turn this far
    max_walk = int(round(0.5 * fps))
    low = params.stalls.max_speed_bl_s
    view_sign = 1 if params.view == "dorsal" else -1
    head = df["heading_deg"].to_numpy()
    x, y = df["x_px"].to_numpy(), df["y_px"].to_numpy()
    speed = df["speed_bl_s"].to_numpy()
    # was the tadpole's movement known in this frame: seen, or resting unseen (still, lookalike.rest_unseen)
    known = np.isfinite(speed) | (df["rest_unseen"].to_numpy(bool) if "rest_unseen" in df else False)
    bout_runs = runs(df["swimming"].to_numpy())
    rows = []
    for i, (s, e) in enumerate(bout_runs):
        prev_end = bout_runs[i - 1][1] if i > 0 else 0
        next_start = bout_runs[i + 1][0] if i + 1 < len(bout_runs) else n
        # Detected onset/offset lag the true start/end of movement (hysteresis thresholds),
        # so walk outward to where the animal was actually still.
        s0 = s
        while s0 > max(prev_end, s - max_walk) and speed[s0 - 1] > low:
            s0 -= 1
        e0 = e
        while e0 < min(next_start, e + max_walk) and speed[e0] > low:
            e0 += 1
        pre_win = head[max(prev_end, s0 - margin - k):max(prev_end, s0 - margin)]
        post_win = head[min(next_start, e0 + margin):min(next_start, e0 + margin + k)]
        pre = _circmean_deg(pre_win)
        post = _circmean_deg(post_win)
        if not np.isfinite(pre):
            pre = _circmean_deg(head[max(0, s0 - k):s0]) if s0 > 0 else _circmean_deg(head[s:s + k])
        if not np.isfinite(post):
            post = _circmean_deg(head[e0:e0 + k]) if e0 < n else _circmean_deg(head[max(s, e - k):e])
        # total signed rotation between the two windows (handles turns > 180 deg)
        a0 = max(0, s0 - margin - 1)
        a1 = min(n, e0 + margin + 1)
        hu = unwrap_nan(head[a0:a1])
        rot = hu[np.isfinite(hu)]
        dtheta = float(rot[-1] - rot[0]) if len(rot) > 1 else np.nan
        if np.isfinite(pre) and np.isfinite(post):
            endpoint = float(wrap_deg(post - pre))
            # keep the unwrapped total only if it agrees with the endpoint change
            dtheta = dtheta if np.isfinite(dtheta) and abs(wrap_deg(dtheta - endpoint)) < 45 else endpoint
        seg = np.column_stack([x[s:e], y[s:e]])
        step = np.linalg.norm(np.diff(seg, axis=0), axis=1)
        dist_px = float(np.nansum(step))
        disp_px = float(np.linalg.norm(seg[-1] - seg[0])) if np.isfinite(seg[[0, -1]]).all() else np.nan
        amp = _swing(df["bend_deg"].to_numpy()[s:e])
        freq = tail_beat_hz(_seen_stretches(df["bend_deg"].to_numpy()[s:e]), fps, min_s=1.0)
        tail_amp = _swing(df["tail_curve_deg"].to_numpy()[s:e]) if "tail_curve_deg" in df else np.nan
        turn_thr = params.swim_episodes.turn_threshold_deg
        signed = dtheta * view_sign if np.isfinite(dtheta) else np.nan
        turn = "left" if signed >= turn_thr else "right" if signed <= -turn_thr else "none" if np.isfinite(signed) else ""
        z = df["zone"].to_numpy()
        row = {
            "swim_episode": i,
            "start_frame": s,
            "end_frame": e,
            "start_s": s / fps,
            "duration_s": (e - s) / fps,
            "distance_bl": dist_px / bl,
            "displacement_bl": disp_px / bl,
            "straightness": disp_px / dist_px if dist_px > 0 else np.nan,
            "mean_speed_bl_s": float(np.nanmean(speed[s:e])),
            "peak_speed_bl_s": float(np.nanmax(speed[s:e])),
            "heading_change_deg": signed,
            "turn": turn,
            "bend_amp_deg": amp,
            "bend_osc_freq_hz_apparent": freq,
            "tail_curve_amp_deg": tail_amp,
            "zone_start": z[s],
            "zone_end": z[e - 1],
            "edge_frac": float(df["in_edge"].to_numpy()[s:e].mean()),
            # Was the start seen, i.e. the tadpole not swimming just before? After a gap in the tracking (light/dark:
            # coming back out of the dark) a swim is already under way when it is first seen, and nobody knows of a
            # stop before it. In earlier versions each of those counted as a swim start, so the "starts" there followed the number of entries into the light
            "start_seen": bool(s > 0 and known[s - 1]),
        }
        if ppm:
            row["distance_mm"] = dist_px / ppm
            row["peak_speed_mm_s"] = row["peak_speed_bl_s"] * bl / ppm
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        nxt, end = out["start_frame"].to_numpy()[1:], out["end_frame"].to_numpy()[:-1]
        pause = (nxt - end) / fps
        if params.measure_edge_fixes:
            # a pause is only known when all of it was seen: in the dark (or lost) the tadpole may have swum
            pause[[not known[a:b].all() for a, b in zip(end, nxt)]] = np.nan
        out["pause_to_next_s"] = np.r_[pause, np.nan]
    return out


def zigzag(x: np.ndarray, h: float) -> list[int]:
    """Indices of alternating turning points of a NaN-free signal: a turning point is confirmed
    once the signal has moved back from it by at least h (so smaller wiggles are ignored)."""
    n = len(x)
    if n < 2:
        return [0] if n else []
    piv: list[int] = []
    trend, lo, hi, ext = 0, 0, 0, 0
    for i in range(1, n):
        if trend == 0:  # direction not known yet: wait for a move of h from the lowest / highest point
            lo = i if x[i] < x[lo] else lo
            hi = i if x[i] > x[hi] else hi
            if x[i] - x[lo] >= h:
                piv, trend, ext = [lo], 1, i
            elif x[hi] - x[i] >= h:
                piv, trend, ext = [hi], -1, i
        elif trend == 1:
            if x[i] > x[ext]:
                ext = i
            elif x[ext] - x[i] >= h:
                piv.append(ext)
                trend, ext = -1, i
        else:
            if x[i] < x[ext]:
                ext = i
            elif x[i] - x[ext] >= h:
                piv.append(ext)
                trend, ext = 1, i
    if trend:
        piv.append(ext)
    return piv


# A head turn is one that lasts. On the video, quicker "head scans" are a
# tadpole lying still at the wall while its two tracked eye points jitter by a few pixels: 25-45 degrees
# within 0.03-0.2 s, and back.
HEAD_TURN_HOLD_S = 0.2
HEAD_TURN_CLEAR = 3.0


def head_turn_table(df: pd.DataFrame, params: AnalysisParams) -> pd.DataFrame:
    """One row per head turn, from the eye-line head direction.

    A head turn is a change of head direction of at least `head.turn_min_deg` in one direction
    whose 10%-90% part takes at most `head.turn_max_s`. Slow drifts and small wiggles are not
    counted. Each turn records its size and direction, how fast it was, whether the body was
    stalled (a "head scan"), and how much the body axis (gut -> tail) turned with it.
    Also adds a per-frame column `head_turn` (True during the 10%-90% part of a turn)."""
    from .kinematics import angle_of, unwrap_nan

    fps = df.attrs["fps"]
    hp = params.head
    n = len(df)
    df["head_turn"] = False
    cols = ["turn", "start_s", "end_s", "duration_s", "angle_deg", "direction", "peak_rate_deg_s",
            "during_stall", "body_turn_deg", "head_only", "zone"]
    if "head_dir_deg" not in df or not np.isfinite(df["head_dir_deg"]).any():
        return pd.DataFrame(columns=cols)
    hd = df["head_dir_deg"].to_numpy()
    rate = df["head_turn_rate_deg_s"].to_numpy()
    stalled = df["stalled"].to_numpy() if "stalled" in df else np.zeros(n, bool)
    hold = max(2, int(round(HEAD_TURN_HOLD_S * fps)))

    def held(x: np.ndarray, i0: int, i1: int, delta: float) -> float:
        """The size of a turn that lasts, else NaN: the head points the old way before it and the new way after it,
        each for HEAD_TURN_HOLD_S, and the two middle directions differ by at least turn_min_deg and by
        HEAD_TURN_CLEAR times the scatter around them. Where the direction jumps by more than 90 deg from one frame
        to the next, which way around the head went was not seen: the shorter way is taken."""
        before, after = x[max(0, i0 - hold):i0 + 1], x[i1:i1 + hold + 1]
        if min(len(before), len(after)) < max(2, hold // 2):
            return np.nan
        ma, mb = np.median(before), np.median(after)
        scatter = 1.4826 * max(np.median(np.abs(before - ma)), np.median(np.abs(after - mb)))
        if np.abs(np.diff(x[i0:i1 + 1])).max(initial=0.0) > 90.0:
            delta = float(wrap_deg(mb - ma))
            mb = ma + delta
        return delta if abs(mb - ma) >= max(hp.turn_min_deg, HEAD_TURN_CLEAR * scatter) else np.nan

    body_axis = unwrap_nan(angle_of(df[["body_x_px", "body_y_px"]].to_numpy() - df[["tail_x_px", "tail_y_px"]].to_numpy()))
    zone = df["zone"].to_numpy()
    view = 1 if params.view == "dorsal" else -1
    head_turn = np.zeros(n, bool)
    rows = []
    # a short running median removes single-frame spikes of the eye points but keeps quick turns
    med_w = max(3, int(round(0.15 * fps)) | 1)
    resid = []
    for s, e in runs(np.isfinite(hd)):
        raw = unwrap_nan(hd[s:e])
        x = pd.Series(raw).rolling(med_w, center=True, min_periods=1).median().to_numpy()
        # noise: scatter of the raw head direction around a 0.5 s running median while stalled
        slow = pd.Series(raw).rolling(max(3, int(round(0.5 * fps)) | 1), center=True, min_periods=1).median()
        st = stalled[s:e]
        resid.append((raw - slow.to_numpy())[st] if st.sum() >= 10 else np.array([]))
        piv = zigzag(x, hp.turn_min_deg / 2)
        for a, b in zip(piv[:-1], piv[1:]):
            delta = x[b] - x[a]
            if abs(delta) < hp.turn_min_deg:
                continue
            prog = (x[a:b + 1] - x[a]) / delta  # 0 -> 1 along the turn
            i10 = a + int(np.argmax(prog >= 0.1))
            i90 = i10 + int(np.argmax(prog[i10 - a:] >= 0.9))
            if (i90 - i10) / fps > hp.turn_max_s:
                continue  # too slow: a drift, not a turn
            if params.measure_edge_fixes:
                delta = held(raw, i10, i90, delta)
                if not np.isfinite(delta):
                    continue  # the eye points jittered (a tadpole resting at the wall): the head did not turn
            g0, g1 = s + i10, s + i90 + 1
            head_turn[g0:g1] = True
            bt = body_axis[g1 - 1] - body_axis[g0] if np.isfinite(body_axis[[g0, g1 - 1]]).all() else np.nan
            r = rate[g0:g1]
            rows.append({
                "turn": len(rows), "start_s": g0 / fps, "end_s": g1 / fps, "duration_s": (g1 - g0) / fps,
                "angle_deg": float(delta),
                # dorsal view: counter-clockwise (y up) = the tadpole turns its head to its LEFT
                "direction": "left" if delta * view > 0 else "right",
                "peak_rate_deg_s": float(np.nanmax(np.abs(r))) if np.isfinite(r).any() else np.nan,
                "during_stall": bool(stalled[g0:g1].mean() >= 0.5),
                "body_turn_deg": float(bt),
                "head_only": bool(np.isfinite(bt) and abs(bt) < 0.5 * abs(delta)),
                "zone": zone[g0],
            })
    df["head_turn"] = head_turn
    r = np.concatenate(resid) if resid else np.array([])
    df.attrs["head_dir_noise_deg"] = (float(1.4826 * np.median(np.abs(r - np.median(r)))) if len(r) >= 30
                                      else np.nan)
    return pd.DataFrame(rows, columns=cols)


def stall_table(df: pd.DataFrame) -> pd.DataFrame:
    fps = df.attrs["fps"]
    z = df["zone"].to_numpy()
    dw = df["dist_wall_bl"].to_numpy(float)  # missing while resting unseen (lookalike.rest_unseen)
    rows = []
    for i, (s, e) in enumerate(runs(df["stalled"].to_numpy())):
        rows.append({
            "stall": i, "start_frame": s, "end_frame": e, "start_s": s / fps, "duration_s": (e - s) / fps,
            "zone": z[s], "edge_frac": float(df["in_edge"].to_numpy()[s:e].mean()),
            "mean_dist_wall_bl": (float(np.nanmean(dw[s:e])) if np.isfinite(dw[s:e]).any() else np.nan),
        })
    return pd.DataFrame(rows)


def visit_table(df: pd.DataFrame) -> pd.DataFrame:
    fps = df.attrs["fps"]
    bl = df.attrs["body_length_px"]
    z = df["zone"].to_numpy()
    x, y = df["x_px"].to_numpy(), df["y_px"].to_numpy()
    change = np.r_[True, z[1:] != z[:-1]] if len(z) else np.array([], bool)
    starts = np.where(change)[0]
    ends = np.r_[starts[1:], len(z)]
    rows = []
    for s, e in zip(starts, ends):
        if z[s] == "":
            continue
        step = np.linalg.norm(np.diff(np.column_stack([x[s:e], y[s:e]]), axis=0), axis=1)
        rows.append({"zone": z[s], "start_frame": s, "end_frame": e, "start_s": s / fps,
                     "duration_s": (e - s) / fps, "distance_bl": float(np.nansum(step)) / bl})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- summary


def _frac(mask: np.ndarray, valid: np.ndarray) -> float:
    n = valid.sum()
    return float((mask & valid).sum() / n) if n else np.nan


def _pi(ta: float, tb: float, area_a: float | None = None, area_b: float | None = None) -> float:
    """Preference index in [-1, 1]. With areas, time is normalised by zone area so that
    0 = chance for a randomly moving animal regardless of how big each zone is."""
    if area_a and area_b:
        ta, tb = ta / area_a, tb / area_b
    return (ta - tb) / (ta + tb) if (ta + tb) > 0 else np.nan


def _head_metrics(df: pd.DataFrame, stall: np.ndarray, valid: np.ndarray, turns: pd.DataFrame | None,
                  params: AnalysisParams) -> dict:
    """Head movements measured from the eyes (see head_turn_table)."""
    fps = df.attrs["fps"]
    if "head_dir_deg" not in df or not np.isfinite(df["head_dir_deg"]).any():
        return {}
    rate = np.abs(df["head_turn_rate_deg_s"].to_numpy())
    rel = df["eye_sep_rel"].to_numpy()
    yaw = df["head_yaw_deg"].to_numpy()
    stalled_min = stall.sum() / fps / 60
    has_eyes = np.isfinite(rel)
    turns = turns if turns is not None else pd.DataFrame(columns=["direction", "during_stall", "head_only",
                                                                  "angle_deg"])
    scans = turns[turns["during_stall"].astype(bool)] if len(turns) else turns
    nl, nr = int((scans["direction"] == "left").sum()), int((scans["direction"] == "right").sum())
    return {
        "mean_abs_head_turn_rate_deg_s": float(np.nanmean(rate)) if np.isfinite(rate).any() else np.nan,
        "head_turn_rate_stalled_deg_s": float(np.nanmean(rate[stall])) if np.isfinite(rate[stall]).any() else np.nan,
        "head_yaw_sd_stalled_deg": float(np.nanstd(yaw[stall])) if np.isfinite(yaw[stall]).any() else np.nan,
        "n_head_turns": len(turns),
        "frac_head_turns_head_only": float(turns["head_only"].astype(bool).mean()) if len(turns) else np.nan,
        "n_head_scans": len(scans),
        "head_scans_per_stalled_min": len(scans) / stalled_min if stalled_min > 0 else np.nan,
        "mean_head_scan_deg": float(np.abs(scans["angle_deg"]).mean()) if len(scans) else np.nan,
        "head_scan_laterality_index": (nl - nr) / (nl + nr) if nl + nr else np.nan,
        "median_eye_sep_bl": float(np.nanmedian(df["eye_sep_bl"])) if has_eyes.any() else np.nan,
        "frac_time_head_tilted": _frac(has_eyes & (np.nan_to_num(rel, nan=1.0) < params.head.tilt_eye_sep_rel),
                                       valid & has_eyes),
        # jitter of the head direction while the body is still (eye-point precision)
        "qc_head_dir_noise_deg": df.attrs.get("head_dir_noise_deg", np.nan),
    }


def summarize(df: pd.DataFrame, bouts: pd.DataFrame, stalls: pd.DataFrame, visits: pd.DataFrame,
              zone_names: list[str], params: AnalysisParams, qc: dict,
              areas: dict[str, float] | None = None, head_turns: pd.DataFrame | None = None) -> dict:
    fps, bl, ppm = df.attrs["fps"], df.attrs["body_length_px"], df.attrs.get("px_per_mm")
    valid = df["valid"].to_numpy()
    n_valid = int(valid.sum())
    t_valid = n_valid / fps
    # resting unseen (lookalike.rest_unseen): the video shows the tadpole lying still where it was last
    # seen, so those frames are still (speed 0) in the shares and rates of the time its movement is known
    rest = (df["rest_unseen"].to_numpy(bool) & ~valid.astype(bool)) if "rest_unseen" in df else np.zeros(len(df), bool)
    meas = valid.astype(bool) | rest
    minutes = meas.sum() / fps / 60 if meas.any() else np.nan
    x, y = df["x_px"].to_numpy(), df["y_px"].to_numpy()
    step = np.linalg.norm(np.diff(np.column_stack([x, y]), axis=0), axis=1)
    dist_bl = float(np.nansum(step)) / bl
    swim = df["swimming"].to_numpy()
    stall = df["stalled"].to_numpy()
    edge = df["in_edge"].to_numpy()
    speed = df["speed_bl_s"].to_numpy()
    speed_m = np.where(rest, 0.0, speed)  # resting unseen: speed 0
    zone = df["zone"].to_numpy()
    fix = params.measure_edge_fixes
    # swim starts: with measure_edge_fixes not a swim already under way at the window start or when the tadpole
    # comes back into view (swim_episode_table: start_seen)
    started = bouts[bouts["start_seen"].astype(bool)] if fix and len(bouts) else bouts

    m: dict = {
        "duration_s": len(df) / fps,
        "tracked_s": t_valid,
        "fps": fps,
        "body_length_px": bl,
        "body_length_mm": bl / ppm if ppm else np.nan,
        "mm_per_bl": bl / ppm if ppm else np.nan,  # BL units -> mm (the dish scale); body_length_mm: morphology.py
        # locomotion
        "total_distance_bl": dist_bl,
        "mean_speed_bl_s": float(np.nanmean(speed_m)) if n_valid else np.nan,
        "mean_swim_speed_bl_s": float(np.nanmean(speed[swim])) if swim.any() else np.nan,
        "p95_speed_bl_s": float(np.nanpercentile(speed, 95)) if n_valid else np.nan,
        "frac_time_swimming": _frac(swim, meas),
        # swim episodes (stretches of swimming between stops; NOT the lab's "bouts" = ROI visits)
        "n_swim_starts": len(started),
        "swim_starts_per_min": len(started) / minutes if minutes else np.nan,
        "mean_swim_episode_s": float(bouts["duration_s"].mean()) if len(bouts) else np.nan,
        "mean_swim_episode_distance_bl": float(bouts["distance_bl"].mean()) if len(bouts) else np.nan,
        "mean_swim_episode_peak_speed_bl_s": float(bouts["peak_speed_bl_s"].mean()) if len(bouts) else np.nan,
        "median_pause_between_swims_s": float(bouts["pause_to_next_s"].median()) if len(bouts) > 1 else np.nan,
        "mean_swim_episode_straightness": float(bouts["straightness"].mean()) if len(bouts) else np.nan,
        # stalls / immobility
        "n_stalls": len(stalls),
        "total_stall_s": float(stalls["duration_s"].sum()) if len(stalls) else 0.0,
        "frac_time_stalled": _frac(stall, meas),
        "rest_unseen_s": float(rest.sum()) / fps,
        "mean_stall_s": float(stalls["duration_s"].mean()) if len(stalls) else np.nan,
        "max_stall_s": float(stalls["duration_s"].max()) if len(stalls) else np.nan,
        "latency_first_stall_s": float(stalls["start_s"].iloc[0]) if len(stalls) else np.nan,
        "frac_time_hovering": _frac(df["hovering"].to_numpy(), valid) if "hovering" in df else np.nan,
        "frac_time_quiescent": _frac(df["quiescent"].to_numpy(), valid) if "quiescent" in df else np.nan,
        "max_quiescent_s": (max((e - s for s, e in runs(df["quiescent"].to_numpy())), default=0) / fps
                            if "quiescent" in df else np.nan),
        # thigmotaxis
        "edge_band_bl": df.attrs["edge_band_px"] / bl,
        "frac_time_edge": _frac(edge & meas, meas) if fix else _frac(edge, valid),
        "mean_dist_wall_bl": float(np.nanmean(df["dist_wall_bl"])) if n_valid else np.nan,
        "frac_distance_in_edge": float(np.nansum(step[edge[:-1]]) / np.nansum(step)) if np.nansum(step) > 0 else np.nan,
        # turning
        "mean_abs_ang_vel_deg_s": float(np.nanmean(np.abs(df["ang_vel_deg_s"]))) if n_valid else np.nan,
        # posture / tail / head
        "mean_abs_bend_deg": (float(np.nanmean(np.abs(df["bend_deg"]))) if np.isfinite(df["bend_deg"]).any()
                              else np.nan),
        "mean_swim_episode_bend_amp_deg": float(bouts["bend_amp_deg"].mean()) if len(bouts) else np.nan,
        "bend_osc_freq_hz_apparent": tail_beat_hz(
            [x for s, e in zip(bouts["start_frame"], bouts["end_frame"])
             for x in _seen_stretches(df["bend_deg"].to_numpy()[s:e])] if len(bouts) else [], fps),
        "mean_abs_tail_curve_deg": (float(np.nanmean(np.abs(df["tail_curve_deg"])))
                                    if "tail_curve_deg" in df and np.isfinite(df["tail_curve_deg"]).any() else np.nan),
        "mean_swim_episode_tail_curve_amp_deg": (float(np.nanmean(bouts["tail_curve_amp_deg"]))
                                         if len(bouts) and np.isfinite(bouts["tail_curve_amp_deg"]).any() else np.nan),
        "nyquist_hz": fps / 2,
        "head_yaw_sd_deg": float(np.nanstd(df["head_yaw_deg"])) if np.isfinite(df["head_yaw_deg"]).any() else np.nan,
    }
    m.update(_head_metrics(df, stall, valid, head_turns, params))
    if len(bouts):
        turns = bouts["turn"]
        nl, nr = int((turns == "left").sum()), int((turns == "right").sum())
        m.update(n_turns=nl + nr, n_left_turns=nl, n_right_turns=nr,
                 turn_laterality_index=(nl - nr) / (nl + nr) if nl + nr else np.nan,
                 mean_abs_swim_episode_heading_change_deg=float(np.nanmean(np.abs(bouts["heading_change_deg"]))))
    else:
        m.update(n_turns=0, n_left_turns=0, n_right_turns=0, turn_laterality_index=np.nan,
                 mean_abs_swim_episode_heading_change_deg=np.nan)
    if ppm:
        m["total_distance_mm"] = dist_bl * bl / ppm
        m["mean_speed_mm_s"] = m["mean_speed_bl_s"] * bl / ppm
        m["mean_swim_speed_mm_s"] = m["mean_swim_speed_bl_s"] * bl / ppm
        m["mean_dist_wall_mm"] = m["mean_dist_wall_bl"] * bl / ppm

    # ---- zones / preference
    if zone_names:
        first_valid = np.flatnonzero(zone != "")
        m["initial_zone"] = zone[first_valid[0]] if len(first_valid) else ""
        m["n_zone_transitions"] = int(max(0, len(visits) - 1)) if len(visits) else 0
        if fix and len(visits):  # a tracking gap between two visits of the same zone is not a change
            vz = visits["zone"].to_numpy()
            m["n_zone_transitions"] = int((vz[1:] != vz[:-1]).sum())
        for zn in zone_names:
            inz = zone == zn
            tz = inz.sum() / fps
            zv = visits[visits["zone"] == zn] if len(visits) else visits
            zb = started[started["zone_start"] == zn] if len(started) else started
            inz_seen = inz & meas if fix else inz  # shares below: of the frames it was seen (or rested unseen) in the zone
            m[f"time_s_{zn}"] = tz
            m[f"frac_time_{zn}"] = _frac(inz, zone != "")  # incl. inferred time in a hidden zone
            if areas:
                m[f"area_frac_{zn}"] = areas.get(zn, np.nan)
                # 1 = chance (time share equals area share); >1 = preferred
                m[f"pref_ratio_{zn}"] = m[f"frac_time_{zn}"] / areas[zn] if areas.get(zn) else np.nan
            m[f"latency_s_{zn}"] = float(zv["start_s"].iloc[0]) if len(zv) else np.nan
            m[f"n_entries_{zn}"] = int((zv["start_frame"] > first_valid[0]).sum()) if len(zv) and len(first_valid) else 0
            m[f"mean_visit_s_{zn}"] = float(zv["duration_s"].mean()) if len(zv) else np.nan
            m[f"distance_bl_{zn}"] = float(np.nansum(step[inz[:-1]])) / bl
            m[f"mean_speed_bl_s_{zn}"] = (float(np.nanmean(speed_m[inz])) if np.isfinite(speed_m[inz]).any()
                                          else np.nan)  # NaN for a hidden zone
            tz_seen = inz_seen.sum() / fps  # starts can only be counted while it is seen
            m[f"swim_starts_per_min_{zn}"] = len(zb) / (tz_seen / 60) if tz_seen > 0 else np.nan
            m[f"frac_time_stalled_{zn}"] = float((stall & inz_seen).sum() / inz_seen.sum()) if inz_seen.any() else np.nan
            m[f"frac_time_edge_{zn}"] = float((edge & inz_seen).sum() / inz_seen.sum()) if inz_seen.any() else np.nan
        pair = preference_pair(zone_names, params, areas)
        if pair and all(p in zone_names for p in pair):
            ta, tb = m[f"time_s_{pair[0]}"], m[f"time_s_{pair[1]}"]
            m["preference_pair"] = f"{pair[0]}_vs_{pair[1]}"
            if areas:
                aa, ab = areas.get(pair[0]), areas.get(pair[1])
                m["preference_index"] = _pi(ta, tb, aa, ab)  # area-corrected: 0 = chance
                m["preference_index_raw"] = _pi(ta, tb)  # chance = (aa - ab) / (aa + ab)
                m["preference_index_raw_chance"] = (aa - ab) / (aa + ab) if aa and ab else np.nan
            else:
                m["preference_index"] = _pi(ta, tb)
    m["qc_long_immobility"] = bool(m["max_quiescent_s"] >= params.stalls.flag_immobile_s) \
        if np.isfinite(m["max_quiescent_s"]) else False
    for k, v in qc.items():
        m[f"qc_{k}"] = v
    return add_mm_twins(m)  # every body-length measure also in mm (mm/s): what tadpoles are compared in


def time_bins(df: pd.DataFrame, bouts: pd.DataFrame, zone_names: list[str], params: AnalysisParams,
              areas: dict[str, float] | None = None, roi_visits: pd.DataFrame | None = None,
              approaches: pd.DataFrame | None = None, roi: str | None = None) -> pd.DataFrame:
    """Measures per time bin (zones.time_bin_s, 1 min by default). With the ROI tables it also
    counts, per bin, ROI entries, head dips, quick excursions, U-turns at the border (from inside)
    and the seconds stalled in the ROI, so changes over the trial can be followed."""
    fps, bl = df.attrs["fps"], df.attrs["body_length_px"]
    width = max(1, int(round(params.time_bin_s * fps)))
    x, y = df["x_px"].to_numpy(), df["y_px"].to_numpy()
    step = np.r_[0.0, np.linalg.norm(np.diff(np.column_stack([x, y]), axis=0), axis=1)]
    pair = preference_pair(zone_names, params, areas) if zone_names else None
    starts = bouts["start_frame"].to_numpy() if len(bouts) else np.array([], int)
    if params.measure_edge_fixes and len(bouts):
        starts = starts[bouts["start_seen"].to_numpy(bool)]  # not a swim under way when first seen (summarize)
    rv = roi_visits if roi_visits is not None and len(roi_visits) and "reentry_kind" in roi_visits else None
    ap = approaches if approaches is not None and len(approaches) else None
    stalled_roi = (df["stalled"].to_numpy() & (df["zone"].to_numpy() == roi)) if roi and "stalled" in df else None
    edges = list(range(0, len(df), width)) + [len(df)]
    if params.time_bin_merge_short_last and len(edges) > 2 and edges[-1] - edges[-2] < width / 2:
        del edges[-2]  # a short last bin (e.g. 0.1 s at 59.94 fps) joins the bin before it
    rows = []
    for b0, b1 in zip(edges[:-1], edges[1:]):
        sl = slice(b0, b1)
        valid = df["valid"].to_numpy()[sl]
        rest = (df["rest_unseen"].to_numpy(bool)[sl] & ~valid.astype(bool)) if "rest_unseen" in df else valid & False
        meas = valid.astype(bool) | rest  # resting unseen counts as still (summarize)
        z = df["zone"].to_numpy()[sl]
        sp = np.where(rest, 0.0, df["speed_bl_s"].to_numpy()[sl])
        row = {
            "bin_start_s": b0 / fps, "bin_end_s": b1 / fps, "tracked_s": valid.sum() / fps,
            "distance_bl": float(np.nansum(step[sl])) / bl,
            "mean_speed_bl_s": float(np.nanmean(sp)) if valid.any() else np.nan,
            "n_swim_starts": int(((starts >= b0) & (starts < b1)).sum()),
            "frac_time_swimming": _frac(df["swimming"].to_numpy()[sl], meas),
            "frac_time_stalled": _frac(df["stalled"].to_numpy()[sl], meas),
            "frac_time_edge": (_frac(df["in_edge"].to_numpy()[sl] & meas, meas) if params.measure_edge_fixes
                               else _frac(df["in_edge"].to_numpy()[sl], valid)),
        }
        for zn in zone_names:
            row[f"frac_time_{zn}"] = _frac(z == zn, z != "")
        if pair:
            ta, tb = float((z == pair[0]).sum()), float((z == pair[1]).sum())
            a = areas or {}
            row["preference_index"] = _pi(ta, tb, a.get(pair[0]), a.get(pair[1]))
        t0, t1 = b0 / fps, b1 / fps
        if rv is not None:
            inbin = (rv["start_s"] >= t0) & (rv["start_s"] < t1) & (rv["start_s"] > 0)
            row["roi_entries"] = int(inbin.sum())
            row["roi_head_dips"] = int((inbin & (rv["reentry_kind"] == "head dip")).sum())
            row["roi_quick_excursions"] = int((inbin & (rv["reentry_kind"] == "excursion")).sum())
        if ap is not None:
            row["roi_border_uturns"] = int(((ap["side"] == "inside") & ap["u_turn"].astype(bool)
                                            & (ap["start_s"] >= t0) & (ap["start_s"] < t1)).sum())
        if stalled_roi is not None:
            row["roi_stall_s"] = float(stalled_roi[sl].sum()) / fps
        rows.append(row)
    return pd.DataFrame(rows)
