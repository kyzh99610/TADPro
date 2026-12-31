"""How a preference shows in swimming: the ROI quarter against three control quarters.

The dish is split into four quarters by the ROI's two straight edges, each continued through
the ROI's corner. The ROI quarter is compared with the three other quarters, which have the same
shape, and the ROI edges with the two "plain lines" between control quarters, where nothing
changes. Positions are the head (eye midpoint), like the time in the ROI.

Needs the tadpole to be visible on both sides (green/light; light/dark only when the dark side
can be seen, e.g. with infrared light) and an ROI with two straight edges (a quarter or wedge).

Measures (metrics prefixed how_; per-trial tables <trial>.quarters.csv, <trial>.crossings.csv,
<trial>.edge_approaches_wall.csv):
  where it swam vs rested   ROI share of the moving time and of the resting (stalled) time
  quarters                  time share, speed while swimming, % of the time still, median time
                            to swim through (pass-through), turned back inside, per quarter
  crossings                 speed in the 5 s before and the 10 s after each entry into the ROI,
                            exit from it, and crossing of a plain line (control); stopped <= 10 s
  swimming speed outside    control quarters minus ROI quarter (same trial); in the first 10 s back
                            outside after each exit from the ROI vs the rest of the time outside; the
                            two quarters next to the ROI vs the one across; ROI and control quarters
                            in the first, middle and last third (each needs >= 2 s of swimming)
  edges (along the wall)    swimming along the wall into the last 3 cm before an edge: crossed,
                            U-turned along the wall, or turned off into the dish
  direction switches        circling direction changed by a U-turn at the wall or across the dish
Within-animal p-values (Mann-Whitney / Fisher) compare events of one tadpole, not animals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .events import runs
from .io import video_time
from .kinematics import unwrap_nan

MIN_STAY_S = 0.2  # quarter changes shorter than this are jitter at a line
PRE_S, POST_S = 5.0, 15.0  # speed traces around crossings
AFTER_S = 10.0  # "after" window for speed and stopping
MIN_SWIM_S = 2.0  # the detailed swimming speeds (after leaving, by quarter, by third) need this much swimming
WALL_ZONE_CM = 3.0  # along-the-wall approach: the last 3 cm of wall before an edge
WALL_OUT_CM = 3.5  # ...and it is over when the tadpole is this far away again (hysteresis)
WALL_MIN_CM = 2.0  # ...counted only if it came within 2 cm (not just grazing the zone)
CONTROL = "control"


# ----------------------------------------------------------------------------- geometry
def quarter_geometry(layout, roi: str):
    """(apex px, rays, ray angles) - rays: [(name, unit vector, is_roi_edge)] sorted by angle
    (image coordinates). Sector k lies between ray k and ray k+1."""
    from .arena import stimulus_borders

    z = next(z for z in layout.zones if z.name == roi)
    bs = stimulus_borders(z, layout.arena)
    if len(bs) != 2:
        raise ValueError(f"the ROI has {len(bs)} straight edge(s); quarter comparisons need 2 (a quarter or wedge)")
    ends = []
    for A, B, lab in bs:
        pts = np.vstack([A, B])
        d = layout.arena.radial_distance(pts)
        ends.append((pts[np.argmin(d)], pts[np.argmax(d)], lab))
    apex = np.mean([e[0] for e in ends], axis=0)
    rays = []
    for near, far, lab in ends:
        u = (far - near) / np.linalg.norm(far - near)
        rays.append((f"{roi} edge ({lab})", u, True))
    for near, far, lab in ends:
        u = -(far - near) / np.linalg.norm(far - near)
        rays.append((f"plain line (opposite the {lab} edge)", u, False))
    ang = [float(np.degrees(np.arctan2(u[1], u[0])) % 360) for _, u, _ in rays]
    order = np.argsort(ang)
    return apex, [rays[i] for i in order], [ang[i] for i in order]


def _side_name(theta_deg: float) -> str:
    """Image angle (0 = right, 90 = down) -> 'upper-left' etc., as seen in the video."""
    t = theta_deg % 360
    return ("lower" if 0 < t < 180 else "upper") + "-" + ("right" if (t < 90 or t > 270) else "left")


def _debounce(q: np.ndarray, n_min: int) -> np.ndarray:
    q = q.copy()
    idx = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    lens = np.diff(np.r_[idx, len(q)])
    for i, (s, ln) in enumerate(zip(idx, lens)):
        if ln < n_min and q[s] >= 0 and i > 0 and q[s - 1] >= 0:
            q[s:s + ln] = q[s - 1]
    return q


def _clock(t_s: float) -> str:
    t = round(float(t_s), 1)
    return f"{int(t // 60)}:{t % 60:04.1f}"


# ----------------------------------------------------------------------------- analysis
def _place_known(q: np.ndarray, zone: np.ndarray, roi: str, green_q: int, rest: np.ndarray | None) -> np.ndarray:
    """Frames whose place is known although the tadpole was not seen (a short gap that was filled, resting unseen) get
    their quarter: the ROI's own; outside the ROI the quarter it was last seen in when it is found again there, or while
    it rested there."""
    q = q.copy()
    lost = (q < 0) & (zone != "")
    part = np.where(lost, zone.astype(str), "")
    for s, e in [(a, b) for name in set(part[lost]) for a, b in runs(part == name)]:
        if part[s] == roi:
            q[s:e] = green_q
            continue
        before, after = (q[s - 1] if s > 0 else -1), (q[e] if e < len(q) else -1)
        if before == after and before >= 0 and before != green_q:
            q[s:e] = before
        elif rest is not None and rest[s:e].any():
            there = before if before >= 0 and before != green_q else after
            if there >= 0 and there != green_q:
                q[s:e][rest[s:e]] = there
    return q


def analyze_preference(df: pd.DataFrame, layout, roi: str | None = None) -> dict | None:
    """All measures for one analysed trial (frames table with attrs fps, body_length_px and
    optionally window_start_s / px_per_mm). Returns None if not applicable (no ROI with two
    straight edges). Result keys: metrics, quarters, crossings, traces, wall, switch, names."""
    roi = roi or layout.roi_zone()
    if roi is None:
        return None
    try:
        apex, rays, ray_ang = quarter_geometry(layout, roi)
    except (ValueError, StopIteration):
        return None
    fps = float(df.attrs["fps"])
    bl = float(df.attrs["body_length_px"])
    ppm = df.attrs.get("px_per_mm") or getattr(layout.arena, "px_per_mm", None)
    n = len(df)
    head = df[["zone_pt_x_px", "zone_pt_y_px"]].to_numpy(float)
    zone = df["zone"].fillna("").astype(str).to_numpy()
    other = next((z for z in layout.zone_names if z != roi), "rest")

    # --- quarter per frame (the ROI itself = the ROI quarter, like the time in the ROI)
    th = np.degrees(np.arctan2(head[:, 1] - apex[1], head[:, 0] - apex[0])) % 360
    q = np.full(n, -1)
    ok = np.isfinite(th) & (zone != "")
    a = np.array(ray_ang)
    for k in range(4):
        lo, hi = a[k], a[(k + 1) % 4]
        q[ok & (((th - lo) % 360) < ((hi - lo) % 360))] = k
    roi_idx = [i for i, (_, _, r) in enumerate(rays) if r]  # the ROI sector lies between its two edges
    green_q = roi_idx[0] if (roi_idx[1] - roi_idx[0]) % 4 == 1 else roi_idx[1]
    q[(zone == roi) & (q >= 0)] = green_q
    tie = np.flatnonzero((zone != roi) & (q == green_q))
    for i in tie:  # a non-ROI point inside the ROI sector (right at an edge): nearest neighbouring quarter
        d0 = abs(((th[i] - ray_ang[green_q]) + 180) % 360 - 180)
        d1 = abs(((th[i] - ray_ang[(green_q + 1) % 4]) + 180) % 360 - 180)
        q[i] = (green_q - 1) % 4 if d0 < d1 else (green_q + 1) % 4
    q = _debounce(q, max(1, int(round(MIN_STAY_S * fps))))
    q = _place_known(q, zone, roi, green_q, df["rest_unseen"].to_numpy(bool) if "rest_unseen" in df else None)
    names = []
    for k in range(4):
        mid = ray_ang[k] + ((ray_ang[(k + 1) % 4] - ray_ang[k]) % 360) / 2
        names.append(f"{roi} quarter" if k == green_q else f"{other}, {_side_name(mid)}")

    spd_bl = df["speed_bl_s"].to_numpy(float)
    unit, spd = ("mm_s", spd_bl * bl / ppm) if ppm else ("bl_s", spd_bl)
    still = df["stalled"].to_numpy(bool) if "stalled" in df else np.zeros(n, bool)
    swim = df["swimming"].to_numpy(bool) if "swimming" in df else spd_bl > 1.0
    edge = df["in_edge"].to_numpy(bool) if "in_edge" in df else np.zeros(n, bool)

    # --- runs in each quarter, with the line crossed in / out
    idx = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    seg = [(s, e, q[s]) for s, e in zip(idx, np.r_[idx[1:], n]) if q[s] >= 0]

    def _line(x, y):
        if x is None or y is None:
            return None
        if (y - x) % 4 == 1:
            return (x + 1) % 4
        if (x - y) % 4 == 1:
            return x
        return "centre"

    visits = []
    for i, (s, e, k) in enumerate(seg):
        prev = seg[i - 1][2] if i > 0 and s - seg[i - 1][1] <= fps else None
        nxt = seg[i + 1][2] if i + 1 < len(seg) and seg[i + 1][0] - e <= fps else None
        lin, lout = _line(prev, k), _line(k, nxt)
        if lin is not None and lout is not None and "centre" not in (lin, lout):
            kind = "pass-through" if lin != lout else "turned back"
        else:
            kind = "other"
        visits.append({"quarter": names[k], "is_roi": k == green_q, "start_s": s / fps, "video_time": _clock(video_time(df, s)),
                       "duration_s": (e - s) / fps, "kind": kind})
    visits = pd.DataFrame(visits, columns=["quarter", "is_roi", "start_s", "video_time", "duration_s", "kind"])

    rows = []
    for k in range(4):
        m = q == k
        v = visits[visits["quarter"] == names[k]]
        pt = v.loc[v["kind"] == "pass-through", "duration_s"]
        sec = m.sum() / fps
        rows.append({
            "quarter": names[k], "is_roi": k == green_q, "time_share_pct": 100 * m.sum() / max(1, (q >= 0).sum()),
            f"speed_{unit}": float(np.nanmean(spd[m])) if m.any() else np.nan,
            f"swim_speed_{unit}": float(np.nanmean(spd[m & swim])) if (m & swim).any() else np.nan,
            "still_pct_of_time_there": 100 * float(still[m].mean()) if m.any() else np.nan,
            "share_of_all_still_time_pct": 100 * (still & m).sum() / max(1, still.sum()),
            "visits": len(v), "pass_throughs": len(pt),
            "median_pass_through_s": float(pt.median()) if len(pt) else np.nan,
            "turned_back_inside": int((v["kind"] == "turned back").sum()),
            "seconds": sec})
    quarters = pd.DataFrame(rows)

    # --- crossings: speed around entries / exits / plain-line crossings
    w0, w1, wa = int(round(PRE_S * fps)), int(round(POST_S * fps)), int(round(AFTER_S * fps))
    ev, traces = [], {}
    for i in range(1, len(seg)):
        s, e, k = seg[i]
        ps, pe, pk = seg[i - 1]
        if s - pe > fps or (k - pk) % 4 not in (1, 3):
            continue
        kind = "entering ROI" if k == green_q else "leaving ROI" if pk == green_q else CONTROL
        tr = np.full(w0 + w1, np.nan)
        lo, hi = max(0, s - w0), min(n, s + w1)
        tr[lo - (s - w0):hi - (s - w0)] = spd[lo:hi]
        traces.setdefault(kind, []).append(tr)
        before, after = spd[max(0, s - w0):s], spd[s:min(n, s + wa)]
        ev.append({"kind": kind, "time_s": s / fps, "video_time": _clock(video_time(df, s)),
                   f"speed_before_{unit}": float(np.nanmean(before)) if np.isfinite(before).any() else np.nan,
                   f"speed_after_{unit}": float(np.nanmean(after)) if np.isfinite(after).any() else np.nan,
                   "stopped_within_10s": bool(still[s:min(n, s + wa)].any())})
    crossings = pd.DataFrame(ev, columns=["kind", "time_s", "video_time", f"speed_before_{unit}", f"speed_after_{unit}",
                                          "stopped_within_10s"])

    # --- along the wall: approaches to each line, U-turns, turning off into the dish
    c = np.array([layout.arena.cx, layout.arena.cy])
    pos = df[["x_px", "y_px"]].to_numpy(float)
    phi = np.degrees(np.arctan2(pos[:, 1] - c[1], pos[:, 0] - c[0])) % 360
    mm_per_deg = np.radians(1) * layout.arena.r / (ppm if ppm else bl / 7.0)  # nominal 7 mm BL if no scale
    line_ang = []
    for _, u, is_roi in rays:
        d0 = apex - c
        b_, c_ = 2 * d0 @ u, d0 @ d0 - layout.arena.r ** 2
        tt = (-b_ + np.sqrt(max(b_ * b_ - 4 * c_, 0))) / 2
        p = apex + tt * u
        line_ang.append((float(np.degrees(np.arctan2(p[1] - c[1], p[0] - c[0])) % 360), is_roi))
    wa_rows = []
    for li, ((la, is_roi), (lname, _, _)) in enumerate(zip(line_ang, rays)):
        arc = (((phi - la) + 180) % 360 - 180) * mm_per_deg / 10  # cm along the wall, signed
        on = edge & np.isfinite(arc)
        k = 1
        while k < n:
            if not (on[k] and on[k - 1] and abs(arc[k]) <= WALL_ZONE_CM < abs(arc[k - 1])):
                k += 1
                continue
            side = np.sign(arc[k])
            j = k
            while j < n and on[j] and np.sign(arc[j]) == side and abs(arc[j]) <= WALL_OUT_CM:
                j += 1
            if j >= n:
                break
            crossed = on[j] and np.sign(arc[j]) != side
            if np.nanmin(np.abs(arc[k:j + 1])) > WALL_MIN_CM and not crossed:
                k = j + 1
                continue
            if crossed:
                outcome = "crossed"
            elif on[j] and abs(arc[j]) > WALL_OUT_CM:
                outcome = "U-turn"
            elif not edge[j] and np.isfinite(pos[j]).all():
                here = q[k - 1]
                across = li if here == (li - 1) % 4 else (li - 1) % 4
                nxt = next((q[t] for t in range(j, min(n, j + int(10 * fps))) if q[t] >= 0 and q[t] != here), None)
                outcome = "crossed" if nxt == across else "turned off into the dish"
            else:
                outcome = "tracking lost"
            if is_roi:
                cat = "ROI edge, from inside" if zone[max(0, k - 1)] == roi else "ROI edge, from outside"
            else:
                cat = "plain line (control)"
            wa_rows.append({"edge": lname, "category": cat, "start_s": k / fps, "video_time": _clock(video_time(df, k)),
                            "outcome": outcome, "closest_cm": float(np.nanmin(np.abs(arc[k:j + 1])))})
            k = j + 1
    wall = pd.DataFrame(wa_rows, columns=["edge", "category", "start_s", "video_time", "outcome", "closest_cm"])

    # --- circling-direction switches: U-turn at the wall vs across the dish
    phiu = unwrap_nan(np.degrees(np.arctan2(pos[:, 1] - c[1], pos[:, 0] - c[0])))
    om = pd.Series(np.gradient(phiu) * fps).rolling(max(3, int(0.5 * fps)), center=True, min_periods=3).mean().to_numpy()
    tang = np.radians(np.abs(om)) * layout.arena.r / bl
    dirn = np.where(edge & (np.nan_to_num(tang) > 0.5), np.sign(np.nan_to_num(om)), 0).astype(int)
    rr = sorted([(s, e, d) for d in (1, -1) for s, e in runs(dirn == d) if e - s >= int(fps)])
    switch = {"u_turn_at_wall": 0, "across_the_dish": 0}
    for (s1, e1, d1), (s2, e2, d2) in zip(rr, rr[1:]):
        if d1 != d2:
            switch["u_turn_at_wall" if (s2 - e1 <= 3 * fps and edge[e1:s2].all()) else "across_the_dish"] += 1

    # --- summary metrics
    from scipy import stats

    rq = quarters[quarters["is_roi"]].iloc[0]
    ctrl = q >= 0
    ctrl &= q != green_q
    mt = {}
    mt["how_roi_pct_of_moving_time"] = 100 * ((q == green_q) & ~still).sum() / max(1, ((q >= 0) & ~still).sum())
    mt["how_roi_pct_of_resting_time"] = (100 * ((q == green_q) & still).sum() / still[q >= 0].sum()
                                         if still[q >= 0].sum() else np.nan)
    mt["how_resting_s"] = float(still[q >= 0].sum() / fps)
    mt[f"how_roi_swim_speed_{unit}"] = rq[f"swim_speed_{unit}"]
    mt[f"how_ctrl_swim_speed_{unit}"] = float(np.nanmean(spd[ctrl & swim])) if (ctrl & swim).any() else np.nan
    mt[f"how_roi_speed_{unit}"] = rq[f"speed_{unit}"]
    mt[f"how_ctrl_speed_{unit}"] = float(np.nanmean(spd[ctrl])) if ctrl.any() else np.nan
    mt["how_roi_still_pct"] = rq["still_pct_of_time_there"]
    mt["how_ctrl_still_pct"] = 100 * float(still[ctrl].mean()) if ctrl.any() else np.nan
    # swimming speed in the control quarters (green/light: the three light quadrants) in more detail
    #: a speed needs MIN_SWIM_S of swimming there
    need = max(1, int(round(MIN_SWIM_S * fps)))

    def _swim_speed(where):
        w = where & swim & np.isfinite(spd)
        return float(spd[w].mean()) if w.sum() >= need else np.nan

    roi_sw, ctrl_sw = _swim_speed(q == green_q), _swim_speed(ctrl)
    mt[f"how_ctrl_minus_roi_swim_speed_{unit}"] = ctrl_sw - roi_sw  # + = faster outside the ROI (same trial)
    known = np.flatnonzero(q >= 0)  # exits: the last known quarter was the ROI's, this one is not
    kq = q[known]
    exits = known[1:][(kq[:-1] == green_q) & (kq[1:] != green_q)]
    after = np.zeros(n, bool)
    wa_ = int(round(AFTER_S * fps))
    for k in exits:
        after[k:k + wa_] = True
    after &= ctrl
    mt[f"how_exit_swim_speed_after_{unit}"] = _swim_speed(after)  # the first 10 s back outside the ROI
    mt[f"how_ctrl_swim_speed_rest_{unit}"] = _swim_speed(ctrl & ~after)  # the rest of the time outside
    mt[f"how_ctrl_next_swim_speed_{unit}"] = _swim_speed((q == (green_q - 1) % 4) | (q == (green_q + 1) % 4))
    mt[f"how_ctrl_across_swim_speed_{unit}"] = _swim_speed(q == (green_q + 2) % 4)
    for k in range(3):  # first, middle and last third of the trial (5 min each), as roi_frac_time_part1-3
        part = np.zeros(n, bool)
        part[k * n // 3:(k + 1) * n // 3] = True
        mt[f"how_roi_swim_speed_part{k + 1}_{unit}"] = _swim_speed(part & (q == green_q))
        mt[f"how_ctrl_swim_speed_part{k + 1}_{unit}"] = _swim_speed(part & ctrl)
    pr = visits.loc[visits["is_roi"] & (visits["kind"] == "pass-through"), "duration_s"]
    pc = visits.loc[~visits["is_roi"] & (visits["kind"] == "pass-through"), "duration_s"]
    mt["how_roi_pass_through_s"] = float(pr.median()) if len(pr) else np.nan
    mt["how_ctrl_pass_through_s"] = float(pc.median()) if len(pc) else np.nan
    mt["how_pass_through_p"] = float(stats.mannwhitneyu(pr, pc).pvalue) if len(pr) >= 2 and len(pc) >= 2 else np.nan
    mt["how_roi_turned_back_inside"] = int(rq["turned_back_inside"])
    for kind, key in (("entering ROI", "entry"), ("leaving ROI", "exit"), (CONTROL, "ctrl_cross")):
        sub = crossings[crossings["kind"] == kind]
        mt[f"how_{key}_n"] = len(sub)
        mt[f"how_{key}_speed_before_{unit}"] = float(sub[f"speed_before_{unit}"].median()) if len(sub) else np.nan
        mt[f"how_{key}_speed_after_{unit}"] = float(sub[f"speed_after_{unit}"].median()) if len(sub) else np.nan
        mt[f"how_{key}_stop10_pct"] = 100 * float(sub["stopped_within_10s"].mean()) if len(sub) else np.nan
    e_ = crossings.loc[crossings["kind"] == "entering ROI", f"speed_after_{unit}"].dropna()
    c_ = crossings.loc[crossings["kind"] == CONTROL, f"speed_after_{unit}"].dropna()
    mt["how_entry_vs_ctrl_speed_after_p"] = float(stats.mannwhitneyu(e_, c_).pvalue) if len(e_) >= 2 and len(c_) >= 2 else np.nan
    wv = wall[wall["outcome"] != "tracking lost"]
    for cat, key in (("ROI edge, from outside", "edge_in"), ("ROI edge, from inside", "edge_out"),
                     ("plain line (control)", "ctrl_line")):
        sub = wv[wv["category"] == cat]
        nn = len(sub)
        ut = int((sub["outcome"] == "U-turn").sum())
        off = int((sub["outcome"] == "turned off into the dish").sum())
        mt[f"how_{key}_approaches"] = nn
        mt[f"how_{key}_uturns"] = ut
        mt[f"how_{key}_turned_off"] = off
        mt[f"how_{key}_turned_away_pct"] = 100 * (ut + off) / nn if nn else np.nan
    mt["how_dir_switch_uturn_at_wall"] = switch["u_turn_at_wall"]
    mt["how_dir_switch_across_dish"] = switch["across_the_dish"]
    top = quarters.sort_values("share_of_all_still_time_pct", ascending=False).iloc[0]
    mt["how_most_rest_quarter"] = top["quarter"] if still.any() else ""
    mt["how_most_rest_quarter_pct"] = float(top["share_of_all_still_time_pct"]) if still.any() else np.nan
    return {"metrics": mt, "quarters": quarters, "visits": visits, "crossings": crossings, "wall": wall,
            "traces": {k: np.vstack(v) for k, v in traces.items()}, "switch": switch, "names": names,
            "roi": roi, "other": other, "unit": unit, "fps": fps, "green_q": green_q}


def measures_from_saved(results, trial: str) -> dict | None:
    """The how_ measures of an analysed trial made again from its saved files (frames.csv, summary.csv,
    arena.yaml), the way the trial report does it: for measures added to this module after the trial was
    analysed (tools/add_swim_speed_measures.py). None when the analysis does not apply (no ROI with two
    straight edges, or the light/dark dark side hidden)."""
    from .arena import ArenaLayout
    from .metrics import upgrade_columns
    from .runs import trial_dir

    d = trial_dir(results, trial)
    s = upgrade_columns(pd.read_csv(d / f"{trial}.summary.csv")).iloc[0]
    if str(s.get("analysis_scope", "")).startswith("visible area only"):
        return None
    df = pd.read_csv(d / f"{trial}.frames.csv", low_memory=False)
    lay = ArenaLayout.load(d / f"{trial}.arena.yaml")
    roi = lay.roi_zone()
    if not roi:
        return None
    fps = 1.0 / np.median(np.diff(df["time_s"].to_numpy()))
    df.attrs.update(fps=fps, body_length_px=float(s["body_length_px"]),
                    window_start_s=float(s.get("window_start_s", 0.0)), px_per_mm=lay.arena.px_per_mm)
    res = analyze_preference(df, lay, roi)
    if not res:
        return None
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in res["metrics"].items()}


# ----------------------------------------------------------------------------- per-trial figure
def plot_preference(res: dict, path, title: str = ""):
    """One figure for the trial report: speed around crossings + ROI vs control quarters."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    roi, unit, fps = res["roi"], res["unit"], res["fps"]
    u = "mm per second" if unit == "mm_s" else "body lengths per second"
    fig = plt.figure(figsize=(13, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 4)
    ax = fig.add_subplot(gs[0, :2])
    tt = (np.arange(int(round(PRE_S * fps)) + int(round(POST_S * fps))) - int(round(PRE_S * fps))) / fps
    for kind, col, lab in ((CONTROL, "#9b9a94", "crossing a plain line (control)"),
                           ("entering ROI", "#2a78d6", f"entering the {roi} quarter")):
        M = res["traces"].get(kind)
        if M is None or not len(M):
            continue
        ax.fill_between(tt, np.nanpercentile(M, 25, axis=0), np.nanpercentile(M, 75, axis=0), color=col, alpha=0.15, lw=0)
        ax.plot(tt, np.nanmean(M, axis=0), color=col, lw=2.2, label=f"{lab} (n = {len(M)})")
    ax.axvline(0, color="#898781", lw=1)
    ax.set_xlabel("Seconds from the moment the head crossed the line")
    ax.set_ylabel(f"Speed ({u})")
    ax.set_title(f"Speed around each entry into the {roi} (line = mean, band = middle half of the entries)", loc="left", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(axis="y", color="#e1e0d9")
    # where it swam vs rested
    ax = fig.add_subplot(gs[0, 2:])
    mt = res["metrics"]
    vals = [mt["how_roi_pct_of_moving_time"], mt["how_roi_pct_of_resting_time"]]
    ax.bar([0, 1], np.nan_to_num(vals), color=["#2a78d6", "#9ec5f4"], width=0.55)
    for x, v in zip([0, 1], vals):
        ax.annotate("none" if not np.isfinite(v) else f"{v:.0f}%", (x, np.nan_to_num(v)), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=9)
    ax.axhline(25, color="#898781", lw=1.2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["of its moving time", f"of its resting time ({mt['how_resting_s']:.0f} s)"])
    ax.set_ylim(0, 105)
    ax.set_ylabel(f"% spent in the {roi} quarter")
    ax.set_title("Where it swam vs where it rested (line = 25%, chance)", loc="left", fontsize=11)
    ax.grid(axis="y", color="#e1e0d9")
    qd = res["quarters"]
    qd = pd.concat([qd[qd["is_roi"]], qd[~qd["is_roi"]]])
    labels = [nm.replace(", ", "\n").replace(" quarter", "\nquarter") for nm in qd["quarter"]]
    colors = ["#2a78d6" if r else "#b9b8b1" for r in qd["is_roi"]]
    for i, (key, t, yl) in enumerate((("time_share_pct", "Time in each quarter", "% of the trial"),
                                      (f"swim_speed_{unit}", "Speed while swimming there", u),
                                      ("still_pct_of_time_there", "Time still while there", "% of its time there"),
                                      ("median_pass_through_s", "Time to swim through (median)", "seconds"))):
        ax = fig.add_subplot(gs[1, i])
        v = qd[key].to_numpy(float)
        ax.bar(range(4), np.nan_to_num(v), color=colors, width=0.62)
        for x, val in enumerate(v):
            ax.annotate("–" if not np.isfinite(val) else f"{val:.1f}" if val < 100 else f"{val:.0f}", (x, np.nan_to_num(val)),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_title(t, loc="left", fontsize=10)
        ax.set_ylabel(yl, fontsize=8.5)
        ax.grid(axis="y", color="#e1e0d9")
        if key == "time_share_pct":
            ax.axhline(25, color="#898781", lw=1.2)
    fig.suptitle(title or f"How the {roi} preference showed in swimming ({roi} quarter vs the three control quarters)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
