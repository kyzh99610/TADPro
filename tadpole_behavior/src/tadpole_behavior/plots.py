"""Figures for a single trial (matplotlib, saved as PNG).

Every axis says what it shows in plain words, with its unit spelled out: dish positions in cm
from the dish centre (as seen in the video), time as video time in minutes, speed in mm per
second, distances in mm (body lengths only when the dish size is unknown). Any abbreviation left
in a figure is explained in a key under it (glossary.figure_key).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .arena import ArenaLayout
from .figstyle import (CTRL, GRID, INK2, MUTED, ROI_LINE, SERIES, STILL, SWIM, dish_ticks, heat_cmap, length_unit,
                       speed_unit, use_style, video_minutes)

plt = use_style()
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ZONE_COLORS = {"green": "#1baf7a", "light": "#eda100", "dark": "#52514e"}


def _zone_color(layout: ArenaLayout, name: str) -> str:
    if name in ZONE_COLORS:
        return ZONE_COLORS[name]
    names = layout.zone_names
    return SERIES[names.index(name) % len(SERIES)] if name in names else "#999999"


def frame_pad(df: pd.DataFrame | None, layout: ArenaLayout, fit_points: bool = False) -> tuple[float, float]:
    """How far past the dish edge a dish figure shows (px), and the tracked time that still falls outside it (s).
    8% of the radius; with fit_points, as far as needed to show every tracked position too (up to half the radius
    past the edge), because a figure must not crop away where the tadpole was. Positions are drawn where they are."""
    a = layout.arena
    pad = 0.08 * a.r
    if not fit_points or df is None or not len(df):
        return pad, 0.0
    v = df["valid"].to_numpy(dtype=bool)
    x, y = df["x_px"].to_numpy(dtype=float)[v], df["y_px"].to_numpy(dtype=float)[v]
    ok = np.isfinite(x) & np.isfinite(y)
    far = np.maximum(np.abs(x[ok] - a.cx), np.abs(y[ok] - a.cy)) - a.r  # the frame is a square
    if len(far):
        pad = min(max(pad, float(far.max()) + 0.03 * a.r), 0.5 * a.r)
    return pad, float((far > pad).sum()) / float(df.attrs.get("fps", 1.0))


def _zone_alpha(z) -> float:
    return 0.10 if z.rest else 0.18


def zone_handles(layout: ArenaLayout) -> list:
    """Legend entries naming the zones and their share of the dish ("light ROI: 27% of the dish"), the ROI first.
    Zone names go in the legend under a dish figure, never on the dish: a label there covered the path and the
    heatmap squares under it."""
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch

    stats = layout.zone_stats(150) if layout.zones else {}
    rois = [z for z in layout.zones if not z.rest]
    out = []
    for z in sorted(layout.zones, key=lambda z: z.rest):
        name = f"{z.name} ROI" if (not z.rest and len(rois) == 1) else z.name
        out.append(Patch(fc=to_rgba(_zone_color(layout, z.name), min(1.0, 2.5 * _zone_alpha(z))),
                         ec=ROI_LINE if not z.rest else "none", lw=1.6,
                         label=f"{name}: {stats[z.name]['area_frac']:.0%} of the dish"))
    return out


def _arena_axes(ax, layout: ArenaLayout, bg: np.ndarray | None, df: pd.DataFrame | None = None,
                ring: bool = True, pad: float | None = None, zone_z: float = 1.0):
    """The dish in image pixels, with the zones, a cm scale and (optionally) the wall ring. pad: how far past the
    dish edge to show (px; default 8% of the radius, frame_pad). zone_z: z-order of the zone tints (below 0 = under
    an image drawn on the axes, such as the heatmap, so its squares keep the colors of their color scale).
    Returns legend handles: the zones (zone_handles; nothing is written on the dish) and the wall ring."""
    a = layout.arena
    if bg is not None:
        ax.imshow(bg[..., ::-1] if bg.ndim == 3 else bg, cmap="gray", alpha=0.55)
    dish = Circle((a.cx, a.cy), a.r, transform=ax.transData)
    for z in sorted(layout.zones, key=lambda z: not z.rest):  # 'rest' zone underneath
        if z.polygon is None or not len(z.polygon):
            continue
        patch = Polygon(z.polygon, closed=True, fc=_zone_color(layout, z.name), alpha=_zone_alpha(z), ec="none",
                        zorder=zone_z)
        ax.add_patch(patch)
        patch.set_clip_path(dish)  # zones may be drawn larger than the dish; show only the inside
        if not z.rest:
            edge = Polygon(z.polygon, closed=True, fill=False, ec=ROI_LINE, lw=1.6)
            ax.add_patch(edge)
            edge.set_clip_path(dish)
    ax.add_patch(Circle((a.cx, a.cy), a.r, fill=False, ec=MUTED, lw=1.2))
    handles = zone_handles(layout)
    if ring and df is not None and "edge_band_px" in df.attrs:
        ax.add_patch(Circle((a.cx, a.cy), a.r - df.attrs["edge_band_px"], fill=False, ec=MUTED, lw=0.9, ls=(0, (4, 3))))
        handles.append(Line2D([], [], color=MUTED, lw=0.9, ls=(0, (4, 3)),
                              label="inner edge of the wall ring (ring and middle have the same area)"))
    if pad is None:
        pad = frame_pad(None, layout)[0]
    ax.set_xlim(a.cx - a.r - pad, a.cx + a.r + pad)
    ax.set_ylim(a.cy + a.r + pad, a.cy - a.r - pad)  # image coordinates (y down)
    ax.set_aspect("equal")
    dish_ticks(ax, layout, df)
    return handles


def plot_trajectory(df: pd.DataFrame, layout: ArenaLayout, path: Path, bg: np.ndarray | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(7.6, 7.2), constrained_layout=True)
    pad, outside_s = frame_pad(df, layout, fit_points=True)  # every tracked position in the frame
    handles = _arena_axes(ax, layout, bg, df, pad=pad)
    xy = df[["x_px", "y_px"]].to_numpy()
    seg = np.stack([xy[:-1], xy[1:]], axis=1)
    ok = np.isfinite(seg).all(axis=(1, 2))
    f, unit = speed_unit(df)
    sp = df["speed_bl_s"].to_numpy()[:-1][ok] * f
    lc = LineCollection(seg[ok], cmap="viridis", lw=1.0)
    lc.set_array(np.clip(sp, 0, np.nanpercentile(sp, 99) if len(sp) else 1))
    ax.add_collection(lc)
    cb = fig.colorbar(lc, ax=ax, fraction=0.04, pad=0.02, extend="max")  # the arrow: faster shows the top color
    cb.set_label(f"Swimming speed ({unit}; the fastest 1% in the top color)", color=INK2)
    valid = np.flatnonzero(df["valid"].to_numpy())
    if len(valid):
        ax.plot(*xy[valid[0]], "o", ms=9, mfc="#1baf7a", mec="k")
        ax.plot(*xy[valid[-1]], "s", ms=9, mfc="#e34948", mec="k")
        handles = handles + [Line2D([], [], marker="o", ls="", ms=8, mfc="#1baf7a", mec="k", label="start"),
                             Line2D([], [], marker="s", ls="", ms=8, mfc="#e34948", mec="k", label="end")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.09), fontsize=8.5, ncol=2)
    ax.set_title("The path it swam (color = speed)"
                 + (f"\n{secs(outside_s)} of it more than half the dish radius past the edge, outside this frame"
                    if outside_s > 0 else ""))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def heatmap_grid(df: pd.DataFrame, layout: ArenaLayout, bins: int = 60) -> dict:
    """The seconds per square that plot_heatmap draws: a bins x bins grid over the dish's bounding square.

    A tadpole resting or swimming along the wall has its tracked point (the eye midpoint) up to a few % of the
    radius past the fitted circle, which is the inner edge of the wall band: that can be half of
    all tracked time, so the squares outside the circle are not simply masked. That time is now
    drawn in the nearest square inside the dish (the rule extra_metrics uses for arena coverage), so nothing at the
    wall is lost. Only points within 1 body length of the circle count as the wall (cleaning.max_outside_dish_bl
    drops detections further out); anything further is not drawn, never moved in, and is returned as `left_out_s`.
    Squares outside the dish stay empty. The drawn squares add up to the tracked time minus `left_out_s`.

    Returns H (seconds; NaN outside the dish), the x and y edges (image px), and tracked_s / drawn_s / left_out_s."""
    a = layout.arena
    fps = float(df.attrs["fps"])
    cell = 2 * a.r / bins
    bl = float(df.attrs.get("body_length_px", np.nan))
    reach = bl if np.isfinite(bl) and bl > 0 else 0.1 * a.r  # how far past the circle still counts as the wall
    m = int(np.ceil(reach / cell)) + 1  # extra squares around the dish's square, for points past the circle
    n = bins + 2 * m
    g = (np.arange(n) - m + 0.5) * cell - a.r  # square centres, relative to the dish centre
    gx, gy = np.meshgrid(g, g)
    inside = np.hypot(gx, gy) <= a.r
    v = df["valid"].to_numpy(dtype=bool)
    x, y = df["x_px"].to_numpy(dtype=float)[v], df["y_px"].to_numpy(dtype=float)[v]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    near = np.hypot(x - a.cx, y - a.cy) <= a.r + reach
    i = np.floor((x[near] - a.cx + a.r) / cell).astype(int) + m
    j = np.floor((y[near] - a.cy + a.r) / cell).astype(int) + m
    counts = np.zeros((n, n))
    np.add.at(counts, (np.clip(j, 0, n - 1), np.clip(i, 0, n - 1)), 1)
    jj, ii = np.nonzero(inside)
    for r_, c_ in zip(*np.nonzero((counts > 0) & ~inside)):
        k = int(np.argmin(np.hypot(gx[jj, ii] - gx[r_, c_], gy[jj, ii] - gy[r_, c_])))
        counts[jj[k], ii[k]] += counts[r_, c_]
        counts[r_, c_] = 0
    H = counts[m:m + bins, m:m + bins] / fps
    H[~inside[m:m + bins, m:m + bins]] = np.nan
    edges = np.linspace(-a.r, a.r, bins + 1)
    return dict(H=H, xe=edges + a.cx, ye=edges + a.cy, tracked_s=len(x) / fps, drawn_s=float(np.nansum(H)),
                left_out_s=float((~near).sum()) / fps)


def heatmap_vmin(df: pd.DataFrame) -> float:
    """The lowest step of the heatmap's color scale (seconds per square): one video frame, so that every square the
    tadpole was in shows. In earlier versions it was 0.05 s, and squares visited for 1-2 frames showed white ("never
    there"): about 3 s per trial."""
    return 1.0 / float(df.attrs["fps"])


def secs(s: float) -> str:
    """A time for a figure note: a single frame left out still shows as more than '0.0 s'."""
    return f"{s:.1f} s" if s >= 0.095 else f"{s:.2f} s"


def heatmap_check(grid: dict, fps: float) -> list[str]:
    """What a heatmap must satisfy, in words for the trial's warnings; empty when it does. The drawn squares add up
    to the tracked time less the time left out (more than 1 body length past the dish edge, named in the figure)."""
    out = []
    if abs(grid["drawn_s"] - (grid["tracked_s"] - grid["left_out_s"])) > 1.0 / fps + 1e-9:
        out.append(f"The heatmap does not add up: {secs(grid['drawn_s'])} drawn, {secs(grid['tracked_s'])} tracked, "
                   f"{secs(grid['left_out_s'])} left out. The figure is wrong; the measures are not affected.")
    if grid["left_out_s"] > 0:
        out.append(f"{secs(grid['left_out_s'])} of tracked positions lie more than 1 body length past the dish edge. "
                   "The heatmap does not draw them (nothing is moved into the dish); check them on the video.")
    return out


def plot_heatmap(df: pd.DataFrame, layout: ArenaLayout, path: Path, bins: int = 60, info: dict | None = None) -> Path:
    """The time spent in each square of the dish (heatmap_grid). info, if given, receives the grid's tracked_s /
    drawn_s / left_out_s and 'problems' (heatmap_check), for the trial's warnings."""
    fig, ax = plt.subplots(figsize=(7.2, 6.6), constrained_layout=True)
    grid = heatmap_grid(df, layout, bins)
    H, xe, ye = grid["H"], grid["xe"], grid["ye"]
    vmin = heatmap_vmin(df)
    Hm = np.ma.masked_where(~np.isfinite(H) | (H <= 0), H)  # white = never there, and only that
    # the color scale tops at the darkest square drawn (a square left out must never set it)
    vmax = max(float(np.nanmax(H)) if np.isfinite(H).any() else 1.0, 0.1)
    im = ax.imshow(Hm, extent=[xe[0], xe[-1], ye[-1], ye[0]], cmap=heat_cmap(), origin="upper",
                   norm=LogNorm(vmin=vmin, vmax=vmax))
    handles = _arena_axes(ax, layout, None, df, ring=False, zone_z=-1)  # zone tints under the squares
    if handles:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.09), fontsize=8.5, ncol=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    ticks = [t for t in (0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300) if vmin <= t <= vmax]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t:g} s" for t in ticks])
    ppu, short, _ = length_unit(df)
    cell = (xe[1] - xe[0]) / ppu
    cb.set_label(f"Time spent in each {cell:.1f} × {cell:.1f} {short} square (seconds; time at the wall in the "
                 "squares along it)", color=INK2)
    title = "Where it spent its time (darker = longer; white = never there)"
    if grid["left_out_s"] > 0:
        title += f"\n{secs(grid['left_out_s'])} more than 1 body length past the dish edge not drawn"
    ax.set_title(title)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    if info is not None:
        info.update({k: grid[k] for k in ("tracked_s", "drawn_s", "left_out_s")},
                    problems=heatmap_check(grid, float(df.attrs["fps"])))
    return path


def plot_timeline(df: pd.DataFrame, layout: ArenaLayout, path: Path) -> Path:
    t = video_minutes(df["time_s"].to_numpy(), float(df.attrs.get("window_start_s", 0.0)))
    fig, axes = plt.subplots(4, 1, figsize=(12, 8.4), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [0.55, 2, 1.2, 1.2]})
    # where the head was
    ax = axes[0]
    z = df["zone"].fillna("").to_numpy()
    for zn in layout.zone_names:
        ax.fill_between(t, 0, 1, where=z == zn, color=_zone_color(layout, zn), step="post", lw=0, label=f"in {zn}")
    if (z == "").any():
        ax.fill_between(t, 0, 1, where=z == "", color="#e1e0d9", step="post", lw=0, label="not seen")
    ax.set_yticks([])
    ax.set_title("Where its head was")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.15), fontsize=8.5)
    # speed with swim episodes / still periods
    ax = axes[1]
    f, unit = speed_unit(df)
    sp = df["speed_bl_s"].to_numpy() * f
    top = np.nanpercentile(sp, 99.5) * 1.1 if np.isfinite(sp).any() else 1
    ax.fill_between(t, 0, top, where=df["swimming"].to_numpy(), color=SWIM, alpha=0.22, step="post", lw=0,
                    label="swimming (from a start to the next stop)")
    ax.fill_between(t, 0, top, where=df["stalled"].to_numpy(), color=STILL, alpha=0.18, step="post", lw=0,
                    label="sitting still (1 s or more)")
    ax.plot(t, sp, lw=0.5, color="#0b0b0b")
    ax.set_ylim(0, top)
    ax.set_ylabel(f"Speed\n({unit})")
    hidden = "zone_inferred" in df and df["zone_inferred"].astype(bool).any()
    peak = float(np.nanmax(sp)) if np.isfinite(sp).any() else 0.0
    over = f"; the fastest moments run off the top (up to {peak:.3g} {unit})" if peak > top else ""  # named, not hidden
    ax.set_title("How fast it swam" + (" (blank while it was in the dark: it cannot be seen there)" if hidden else "")
                 + over)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8.5)
    ax.grid(axis="y", color=GRID, lw=0.7)
    # distance from the wall
    ax = axes[2]
    ppu, short, long_ = length_unit(df)
    ax.plot(t, df["dist_wall_px"] / ppu if "dist_wall_px" in df else df["dist_wall_bl"], lw=0.6, color="#2a78d6")
    ax.axhline(df.attrs["edge_band_px"] / ppu, color=MUTED, ls=(0, (4, 3)), lw=0.9,
               label="inner edge of the wall ring")
    ax.set_ylabel(f"From the wall\n({long_})")
    ax.set_title("How far it was from the dish wall (below 0 = pressed against the sloping wall)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8.5)
    ax.grid(axis="y", color=GRID, lw=0.7)
    # body bend
    ax = axes[3]
    ax.plot(t, df["bend_deg"], lw=0.4, color="#6250d6")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("Body bend\n(degrees)")
    ax.set_title("How bent its body was (0 = straight; + and − = bent to either side)")
    ax.set_xlabel("Video time (minutes)")
    ax.grid(axis="y", color=GRID, lw=0.7)
    fig.align_ylabels(axes)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def time_course_panels(bins: pd.DataFrame, roi: str | None = None, bl_mm: float | None = None,
                       hidden: bool = False) -> list[tuple]:
    """The time-course panels: (values, title, reference line, its label, y limits).
    hidden: light/dark with the dark hidden (analysis_scope 'visible area only ...'): wall time and
    time still are shares of the time the tadpole could be seen that minute (in the light), not of
    the whole minute, and distance and swim starts count only that time."""
    share = "% of the time it could be seen that minute" if hidden else "% of the minute"
    seen = " - only while it could be seen" if hidden else ""
    panels = []
    if roi and f"frac_time_{roi}" in bins:
        panels.append((bins[f"frac_time_{roi}"] * 100, f"Time in the {roi} quarter (% of the minute)", 25,
                       "25% = chance", (0, 105)))
    elif "preference_index" in bins:  # area-corrected, not the lab's PI (roi_frac_time)
        panels.append((bins["preference_index"], "Area-corrected preference index (−1 avoids, 0 = chance, "
                       "+1 prefers)", 0, "", (-1.05, 1.05)))
    if "frac_time_edge" in bins:
        panels.append((bins["frac_time_edge"] * 100, f"Time along the wall ({share})", 50, "50% = random",
                       (0, 105)))
    if "distance_bl" in bins:
        if bl_mm and np.isfinite(bl_mm):
            panels.append((bins["distance_bl"] * bl_mm / 10, f"Distance swum (cm){seen}", None, "", None))
        else:
            panels.append((bins["distance_bl"], f"Distance swum (body lengths){seen}", None, "", None))
    if "n_swim_starts" in bins:
        panels.append((bins["n_swim_starts"], f"Swim starts: times it started swimming after a stop (number){seen}",
                       None, "", None))
    if "frac_time_stalled" in bins:
        panels.append((bins["frac_time_stalled"] * 100, f"Time sitting still ({share})", None, "", (0, 105)))
    return panels


def plot_time_course(bins: pd.DataFrame, path: Path, roi: str | None = None, t0: float = 0.0,
                     bl_mm: float | None = None, hidden: bool = False) -> Path:
    """Minute by minute: time in the ROI, along the wall, distance, swim starts, time still.
    hidden: True for a light/dark trial with the dark hidden (see time_course_panels)."""
    panels = time_course_panels(bins, roi, bl_mm, hidden)
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 2.0 * len(panels) + 0.6), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    full = (bins["bin_end_s"] - bins["bin_start_s"]) >= 30
    minute = (bins["bin_start_s"] / 60).round().astype(int) + 1
    for ax, (vals, title, ref, reflab, lim) in zip(axes, panels):
        ax.plot(minute[full], np.asarray(vals)[full], "o-", color="#2a78d6", ms=5, lw=1.8)
        if ref is not None:
            ax.axhline(ref, color=MUTED, lw=1.1)
            if reflab:
                ax.annotate(reflab, (1, ref), xytext=(2, 3), textcoords="offset points", color=MUTED, fontsize=8)
        if lim:
            ax.set_ylim(*lim)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.7)
    n = int(minute[full].max()) if full.any() else 1
    axes[-1].set_xticks(range(1, n + 1))
    s0 = float(round(t0))
    axes[-1].set_xlabel(f"Minute of the trial (minute 1 = video time {int(s0 // 60)}:{int(s0 % 60):02d}–"
                        f"{int((s0 + 60) // 60)}:{int((s0 + 60) % 60):02d})")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_distributions(df: pd.DataFrame, bouts: pd.DataFrame, stalls: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), constrained_layout=True)
    f, unit = speed_unit(df)
    ppu, short, long_ = length_unit(df)

    def hist(ax, vals, bins, color, title, xlab, ylab):
        vals = pd.Series(vals).dropna()
        if len(vals):
            ax.hist(vals, bins=bins, color=color, edgecolor="white", linewidth=0.5)
        else:
            ax.text(0.5, 0.5, "none", transform=ax.transAxes, ha="center", color=MUTED)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", color=GRID, lw=0.7)

    hist(axes[0, 0], bouts["duration_s"] if len(bouts) else [], 30, SWIM,
         "How long it swam each time before stopping", "seconds", "number of swim episodes")
    hist(axes[0, 1], bouts["pause_to_next_s"] if len(bouts) > 1 else [], 30, "#2a78d6",
         "Pause before it started swimming again", "seconds", "number of pauses")
    hist(axes[0, 2], bouts["peak_speed_bl_s"] * f if len(bouts) else [], 30, "#eda100",
         "Top speed each time it swam", unit, "number of swim episodes")
    hist(axes[1, 0], bouts["heading_change_deg"] if len(bouts) else [], np.arange(-180, 185, 10), "#6250d6",
         "How far it turned each time it swam", "degrees (+ = to the left, − = to the right, seen from above)",
         "number of swim episodes")
    ax = axes[1, 1]
    dw = (df["dist_wall_px"] / ppu) if "dist_wall_px" in df else df["dist_wall_bl"]
    w = np.full(int(dw.notna().sum()), 1.0 / df.attrs["fps"])
    ax.hist(dw.dropna(), bins=40, weights=w, color=CTRL, edgecolor="white", linewidth=0.5)
    ax.axvline(df.attrs["edge_band_px"] / ppu, color=INK2, ls=(0, (4, 3)), lw=1, label="inner edge of the wall ring")
    ax.set_title("How far from the dish wall it spent its time", fontsize=10)
    ax.set_xlabel(f"distance from the wall ({long_}; below 0 = pressed against the sloping wall)")
    ax.set_ylabel("time (seconds)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.7)
    hist(axes[1, 2], stalls["duration_s"] if len(stalls) else [], 30, STILL, "How long each still period lasted",
         "seconds", "number of still periods")
    fig.suptitle("How its swimming was spread out over the trial", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
