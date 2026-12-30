"""More behaviour measures: preference over time, circling the dish, exploration.

time course (habituation / sensitisation)
  roi_frac_time_part1 / _part2 / _part3   share of time in the ROI in the first, middle and last
                                          third of the analysed window (5 min each with the lab
                                          protocol), unassigned frames left out as for roi_frac_time
  roi_frac_change_last_vs_first           part3 - part1: + = more time in the ROI as the trial goes on
  roi_frac_slope_per_min                  straight-line trend of the per-minute ROI share
circling (wall-following direction)
  wall_laps                               net laps around the dish while swimming in the wall band: per
                                          stay in the band, |net turning around the centre| / 360 deg, so
                                          swimming back and forth along the wall cancels out (in earlier versions and with measure_edge_fixes false: all turning in
                                          both directions added up)
  wall_turning_laps                       all turning around the centre in both directions / 360 deg (the
                                          old wall_laps; with measure_edge_fixes only)
  wall_laps_clockwise / _anticlockwise    the net laps by direction AS SEEN IN THE VIDEO (some videos are
                                          stored mirrored or upside down - compare within a setup)
  circling_index                          (counterclockwise - clockwise) / both: +1 = always
                                          counterclockwise, -1 = always clockwise, 0 = no bias
exploration
  arena_coverage                          share of the dish (cells of 1 body length) the tadpole's body
                                          visited at least once
  spatial_evenness                        how evenly time was spread over the visited dish (Shannon
                                          evenness over all dish cells: 0 = one spot, 1 = everywhere
                                          equally)
On light/dark videos the tadpole is seen in the light only, so circling and exploration of the whole
dish are not made there (assays.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .events import runs


def time_course_metrics(df: pd.DataFrame, roi: str | None, bins: pd.DataFrame | None = None) -> dict:
    m: dict = {}
    if not roi:
        return m
    z = df["zone"].to_numpy().astype(str)
    n = len(z)
    parts = []
    for k in range(3):
        seg = z[k * n // 3:(k + 1) * n // 3]
        ok = seg != ""
        val = float((seg[ok] == roi).mean()) if ok.sum() >= 0.2 * len(seg) and len(seg) else np.nan
        m[f"roi_frac_time_part{k + 1}"] = val
        parts.append(val)
    m["roi_frac_change_last_vs_first"] = parts[2] - parts[0] if np.isfinite(parts[0]) and np.isfinite(parts[2]) \
        else np.nan
    col = f"frac_time_{roi}"
    if bins is not None and col in bins and len(bins) >= 3:
        y = pd.to_numeric(bins[col], errors="coerce").to_numpy()
        t = ((bins["bin_start_s"] + bins["bin_end_s"]) / 2 / 60).to_numpy()
        ok = np.isfinite(y)
        m["roi_frac_slope_per_min"] = float(np.polyfit(t[ok], y[ok], 1)[0]) if ok.sum() >= 3 else np.nan
    else:
        m["roi_frac_slope_per_min"] = np.nan
    return m


def _edge_fixes(df: pd.DataFrame, fix: bool | None) -> bool:
    """measure_edge_fixes for these measures: given, else as set by metrics.annotate_events (df.attrs),
    else the default (on)."""
    return bool(df.attrs.get("measure_edge_fixes", True)) if fix is None else bool(fix)


def circling_metrics(df: pd.DataFrame, arena, min_seen_s: float = 60.0, net: bool | None = None) -> dict:
    """Laps around the dish centre while swimming in the wall band, by direction.

    net (measure_edge_fixes; None = from df.attrs): the turning around the centre is added up with
    its sign over each stay in the wall band (tracked frames in the band; only swimming moves count)
    and a stay counts |net| / 360 deg laps in the direction of its net, so going back and forth along
    the wall cancels out; wall_turning_laps = the turning in both directions added up (what wall_laps
    was in earlier versions). net False = the old wall_laps (no wall_turning_laps)."""
    fps = df.attrs["fps"]
    net = _edge_fixes(df, net)
    out = {"wall_laps": np.nan, "wall_laps_clockwise": np.nan, "wall_laps_anticlockwise": np.nan,
           "circling_index": np.nan}
    if net:
        out["wall_turning_laps"] = np.nan
    x, y = df["x_px"].to_numpy(), df["y_px"].to_numpy()
    ok = np.isfinite(x) & np.isfinite(y)
    if arena is None or ok.sum() < min_seen_s * fps:
        return out
    th = np.arctan2(y - arena.cy, x - arena.cx)
    moving = df["swimming"].to_numpy().astype(bool) if "swimming" in df else np.ones(len(df), bool)
    edge = df["in_edge"].to_numpy().astype(bool) if "in_edge" in df else np.ones(len(df), bool)
    use = ok & moving & edge
    cw = acw = 0.0
    for s, e in runs(use):
        if e - s < 2:
            continue
        d = np.diff(np.unwrap(th[s:e]))
        # image y points down: an increasing angle is clockwise on the screen
        cw += float(d[d > 0].sum())
        acw += float(-d[d < 0].sum())
    lap = 2 * np.pi
    out.update(wall_laps=(cw + acw) / lap, wall_laps_clockwise=cw / lap, wall_laps_anticlockwise=acw / lap,
               circling_index=(acw - cw) / (acw + cw) if acw + cw > 0 else np.nan)
    if net:
        ncw = nacw = 0.0
        for s, e in runs(ok & edge):  # one stay in the wall band (tracked)
            if e - s < 2:
                continue
            d = np.diff(np.unwrap(th[s:e]))[use[s + 1:e] & use[s:e - 1]]  # steps while swimming
            tot = float(d.sum())
            ncw += max(tot, 0.0)
            nacw += max(-tot, 0.0)
        out.update(wall_turning_laps=(cw + acw) / lap, wall_laps=(ncw + nacw) / lap, wall_laps_clockwise=ncw / lap,
                   wall_laps_anticlockwise=nacw / lap,
                   circling_index=(nacw - ncw) / (nacw + ncw) if nacw + ncw > 0 else np.nan)
    return out


def exploration_metrics(df: pd.DataFrame, arena, bl: float, min_seen_s: float = 60.0,
                        fix: bool | None = None) -> dict:
    """fix (measure_edge_fixes; None = from df.attrs): positions in a cell whose centre lies just
    outside the dish (the tadpole at the wall) count in the nearest cell inside it instead of being
    dropped, which had made wall-huggers look less even."""
    out = {"arena_coverage": np.nan, "spatial_evenness": np.nan}
    fps = df.attrs["fps"]
    x, y = df["x_px"].to_numpy(), df["y_px"].to_numpy()
    ok = np.isfinite(x) & np.isfinite(y)
    if arena is None or not np.isfinite(bl) or bl <= 0 or ok.sum() < min_seen_s * fps:
        return out
    cell = bl
    n = int(np.ceil(2 * arena.r / cell))
    g = (np.arange(n) + 0.5) * cell - arena.r
    gx, gy = np.meshgrid(g, g)
    inside = np.hypot(gx, gy) <= arena.r
    i = np.clip(((x[ok] - arena.cx + arena.r) // cell).astype(int), 0, n - 1)
    j = np.clip(((y[ok] - arena.cy + arena.r) // cell).astype(int), 0, n - 1)
    counts = np.zeros((n, n))
    np.add.at(counts, (j, i), 1)
    if _edge_fixes(df, fix) and inside.any():
        jj, ii = np.nonzero(inside)
        for a, b in zip(*np.nonzero((counts > 0) & ~inside)):
            k = int(np.argmin(np.hypot(gx[jj, ii] - gx[a, b], gy[jj, ii] - gy[a, b])))
            counts[jj[k], ii[k]] += counts[a, b]
    counts = counts * inside
    k = int(inside.sum())
    out["arena_coverage"] = float((counts > 0).sum() / k) if k else np.nan
    p = counts[inside]
    p = p[p > 0] / p.sum() if p.sum() else p
    out["spatial_evenness"] = float(-(p * np.log(p)).sum() / np.log(k)) if k > 1 and len(p) else np.nan
    return out


def extra_metrics(df: pd.DataFrame, layout, bins: pd.DataFrame | None = None, hidden: bool = False) -> dict:
    """All of the above for one trial."""
    roi = layout.roi_zone() if layout.zone_names else None
    m = time_course_metrics(df, roi, bins)
    arena = layout.arena
    bl = df.attrs.get("body_length_px", np.nan)
    if not hidden:  # only the light part is seen: laps and dish coverage cannot be followed (assays.py)
        m.update(circling_metrics(df, arena))
        m.update(exploration_metrics(df, arena, bl))
    return m
