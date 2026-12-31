"""Plain-language report for a few tadpoles (up to 8) from an analysed results folder.

Figures with axes anyone can read (cm from the dish centre, mm per second, minute of the trial),
one colour per tadpole throughout, and the ROI-vs-control-quarters analysis (preference.py):

  fig1_heatmaps            where each tadpole spent its time
  fig2_paths               the path it swam
  fig3_roi_time_per_minute time in the ROI quarter, minute by minute (25% = chance)
  fig4_swimming_summary    ROI time and swimming bouts (= ROI visits, the lab's term), distance, speed,
                           swimming / still, swim starts (started swimming after a stop), wall-hugging
  fig5_activity_per_minute speed and time still, minute by minute
  fig6_moving_vs_resting   ROI share of the moving time vs of the resting time
  fig7_speed_around_entries speed before / after entering the ROI vs crossing a plain line (control)
  fig8_roi_vs_control      the ROI quarter vs the three control quarters
  fig9_edges               along the wall at an edge: crossed, U-turned or turned off into the dish;
                           light/dark (unseen in the dark): at the dark edge from inside the light,
                           crossed / turned back / U-turned, plus head dips and quick trips out
plus measures.csv (one row per measure, plain names, what it means) and summary.html.

    tadpole plain-report RESULTS_FOLDER [--trials T1 T2 ...] [--label-column tadpole] [-o NAME]
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd

from .arena import ArenaLayout
from . import tablekit
from . import xlsx_style

# dataviz reference palette (light): fixed slot per tadpole, sequential blue ramp, neutral control
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CTRL = "#b9b8b1"
ROI_LINE = "#008300"
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
WALL_CM = 0.6
MAX_TADPOLES = 8


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.titleweight": "bold", "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.25})
    return plt


# ----------------------------------------------------------------------------- loading
class Trial:
    def __init__(self, results: Path, trial: str, label: str):
        from .runs import trial_dir

        d = trial_dir(results, trial)
        self.trial, self.label = trial, label
        from .config import AnalysisParams
        from .metrics import upgrade_columns

        self.df = pd.read_csv(d / f"{trial}.frames.csv", low_memory=False)
        self.s = upgrade_columns(pd.read_csv(d / f"{trial}.summary.csv")).iloc[0]
        self.tb = upgrade_columns(pd.read_csv(d / f"{trial}.timebins.csv"))
        self.lay = ArenaLayout.load(d / f"{trial}.arena.yaml")
        # light/dark: rates and shares of the visible time from a few seconds are noise (a few
        # swim starts in 4 s seen = "40 per minute"), so they are left blank below min_visible_s
        try:
            min_seen = AnalysisParams.load(d / f"{trial}.params.yaml").zones.min_visible_s
        except Exception:  # noqa: BLE001
            min_seen = 60.0
        self.seen_s = float(self.s.get("visible_time_s", np.nan))
        self.min_seen_s = float(min_seen)
        self.too_little_seen = bool(_hidden(self) and np.isfinite(self.seen_s) and self.seen_s < self.min_seen_s)
        self.roi = self.lay.roi_zone() or ""
        self.other = next((z for z in self.lay.zone_names if z != self.roi), "")
        fps = 1.0 / np.median(np.diff(self.df["time_s"].to_numpy()))
        self.df.attrs.update(fps=fps, body_length_px=float(self.s["body_length_px"]),
                             window_start_s=float(self.s.get("window_start_s", 0.0)),
                             px_per_mm=self.lay.arena.px_per_mm, folder=d)
        self.mm = self.lay.arena.px_per_mm
        self.pref = None
        if self.roi and not str(self.s.get("analysis_scope", "")).startswith("visible area only"):
            from .preference import analyze_preference

            try:
                self.pref = analyze_preference(self.df, self.lay, self.roi)
            except Exception:  # noqa: BLE001
                self.pref = None

    def cm(self, x, y):
        """Pixels -> cm from the dish centre, x right, y up (as seen in the video)."""
        a = self.lay.arena
        mm = self.mm or (self.s["body_length_px"] / 7.0)
        return (np.asarray(x, float) - a.cx) / mm / 10, -(np.asarray(y, float) - a.cy) / mm / 10

    @property
    def wall_cm(self):
        """How far past the floor edge the figures show (cm): the wall band, at least 1 body length (the distance
        the app's heatmap counts as the wall, cleaning.max_outside_dish_bl)."""
        mm = self.mm or (self.s["body_length_px"] / 7.0)
        return max(WALL_CM, float(self.s["body_length_px"]) / mm / 10)

    @property
    def R(self):
        mm = self.mm or (self.s["body_length_px"] / 7.0)
        return self.lay.arena.r / mm / 10


def _dish(ax, t: Trial, clip=()):
    from matplotlib.patches import Circle, Polygon

    R = t.R
    ax.add_patch(Circle((0, 0), R, fill=False, ec=MUTED, lw=1.2, zorder=3))
    floor = Circle((0, 0), R, transform=ax.transData, visible=False)
    wall = Circle((0, 0), R + t.wall_cm, transform=ax.transData, visible=False)
    ax.add_patch(floor)
    ax.add_patch(wall)
    for a in clip:
        a.set_clip_path(wall)
    if t.roi:
        z = next(z for z in t.lay.zones if z.name == t.roi)
        if z.polygon is not None and len(z.polygon):
            px, py = t.cm(z.polygon[:, 0], z.polygon[:, 1])
            poly = ax.add_patch(Polygon(np.column_stack([px, py]), closed=True, fill=False, ec=ROI_LINE, lw=1.8, zorder=4))
            poly.set_clip_path(floor)  # the quarter is named under the figure (note), never on the dish
    lim = R + t.wall_cm + 0.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ticks = np.arange(-6, 7, 2) if R > 5 else np.arange(-int(R), int(R) + 1)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("Left  ←  across the dish  →  right (cm from center)")
    ax.set_ylabel("Bottom  ←  →  top (cm from center)")


def _grid(plt, n, w=5.2, h=5.6):
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(w * cols, h * rows), constrained_layout=True, squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes.ravel()[:n]


def _note(T) -> str:
    """The key under a dish figure. The ROI is named here, not on the dish: a label there covered the paths and
    heatmap squares under it."""
    rois = sorted({t.roi for t in T if t.roi})
    roi = (f" Green outline = the {' / '.join(rois)} quarter (the ROI)." if rois else "")
    return ("Seen from above, as in the video. Gray circle = edge of the dish floor." + roi + " A tadpole pressed "
            "against the sloping wall is just outside it: the paths show it there, and the heatmaps count that time in "
            "the squares along the edge.")


# ----------------------------------------------------------------------------- figures
def fig_heatmaps(plt, T, out):
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    from .plots import heatmap_grid, heatmap_vmin, secs

    fig, axes = _grid(plt, len(T))
    grids = []
    for t in T:
        # the app's heatmap rule (plots.heatmap_grid): time at the wall, up to 1 body length past the floor edge,
        # in the squares along it; anything further is not drawn (named in the title), never moved in
        g = heatmap_grid(t.df, t.lay, bins=max(10, int(round(2 * t.R / 0.5))))  # squares of about 5 mm
        xe, _ = t.cm(g["xe"], np.full_like(g["xe"], t.lay.arena.cy))
        _, ye = t.cm(np.full_like(g["ye"], t.lay.arena.cx), g["ye"])
        grids.append((g, xe, ye))
    # the color scale: from one frame (every square it was in shows) to the darkest square drawn
    vmin = min(heatmap_vmin(t.df) for t in T)
    vmax = max(max(float(np.nanmax(g["H"])) if np.isfinite(g["H"]).any() else 0.0 for g, _, _ in grids), 0.1)
    norm = LogNorm(vmin=vmin, vmax=vmax)
    im = None
    for ax, t, (g, xe, ye) in zip(axes, T, grids):
        H = g["H"]
        im = ax.pcolormesh(xe, ye, np.ma.masked_where(~np.isfinite(H) | (H <= 0), H), cmap=cmap, norm=norm, zorder=1)
        _dish(ax, t, clip=[im])
        share = t.s.get("roi_frac_time", np.nan)
        title = (f"Tadpole {t.label}: {share:.0%} of the time in the {t.roi} quarter" if t.roi
                 else f"Tadpole {t.label}")
        if g["left_out_s"] > 0:
            title += f"\n({secs(g['left_out_s'])} more than 1 body length past the edge not drawn)"
        ax.set_title(title, loc="left")
    cb = fig.colorbar(im, ax=list(axes), shrink=0.8, pad=0.02)
    ticks = [v for v in (0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300) if vmin <= v <= vmax]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{v:g} s" for v in ticks])
    cb.set_label("Time spent in each square of about 5 × 5 mm (seconds; time at the wall in the squares along it)", color=INK2)
    cb.outline.set_edgecolor(AXIS)
    fig.suptitle("Where each tadpole spent its time (darker = longer; white = never there)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.01, -0.01, _note(T), color=MUTED, fontsize=9, ha="left", va="top")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_paths(plt, T, out):
    from .plots import secs

    fig, axes = _grid(plt, len(T))
    for ax, t, col in zip(axes, T, SERIES):
        x, y = t.cm(t.df["x_px"], t.df["y_px"])
        (ln,) = ax.plot(x, y, color=col, lw=0.6, alpha=0.7, zorder=2)
        _dish(ax, t, clip=[ln])
        d = t.s.get("total_distance_mm", np.nan)
        title = (f"Tadpole {t.label}: swam {d / 1000:.1f} m" + (f" in the {t.roi}" if _hidden(t) else "")
                 if np.isfinite(d) else f"Tadpole {t.label}")
        v = t.df["valid"].to_numpy(bool) & np.isfinite(x) & np.isfinite(y)
        past = float((np.hypot(x[v], y[v]) > t.R + t.wall_cm).sum()) / t.df.attrs["fps"]
        if past > 0:  # cropped by the wall band drawn: say so
            title += f"\n({secs(past)} more than {t.wall_cm:.1f} cm past the edge not shown)"
        ax.set_title(title, loc="left")
    fig.suptitle("The path each tadpole swam", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, -0.01, _note(T), color=MUTED, fontsize=9, ha="left", va="top")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _full_bins(tb):
    return tb[(tb["bin_end_s"] - tb["bin_start_s"]) >= 30].reset_index(drop=True)


def _lines(ax, T, fn, ylab, title, chance=None, ymax=None, roi=""):
    ends = []
    nmax = 1
    for t, col in zip(T, SERIES):
        tb = _full_bins(t.tb)
        m = (tb["bin_start_s"] / 60).round().astype(int) + 1
        nmax = max(nmax, int(m.max()) if len(m) else 1)
        yv = fn(t, tb)
        ax.plot(m, yv, color=col, lw=2, marker="o", ms=5, mec=SURFACE, mew=1.5, label=f"Tadpole {t.label}", zorder=3)
        ok = np.flatnonzero(np.isfinite(np.asarray(yv, float)))
        if len(ok):
            ends.append([float(np.asarray(yv)[ok[-1]]), float(m.iloc[ok[-1]]), t.label])
    if ymax is not None:
        ax.set_ylim(0, ymax)
    lo, hi = ax.get_ylim()
    ends.sort()
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.06 * (hi - lo))
    if len(ends) <= 4:  # with more lines the labels pile up: the legend names them
        for yv, xv, lab in ends:
            ax.annotate(f"{lab}", (xv, yv), xytext=(8, 0), textcoords="offset points", color=INK2, fontsize=9, va="center")
    if chance is not None:
        ax.axhline(chance, color=MUTED, lw=1.2, zorder=1, label=f"{chance:g}% = chance (the {roi} quarter is 25% of the dish)")
    ax.set_xticks(range(1, nmax + 1))
    ax.set_xlim(0.5, nmax + 0.8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylab)
    ax.set_title(title, loc="left")


def _minute_label(T):
    s0 = float(round(float(T[0].s.get("window_start_s", 0.0))))  # 59.99 s (first frame of 1:00) reads 1:00, not 0:59
    return (f"Minute of the trial  (minute 1 = video {int(s0 // 60)}:{int(s0 % 60):02d}–"
            f"{int((s0 + 60) // 60)}:{int((s0 + 60) % 60):02d})")


def fig_roi_minutes(plt, T, out):
    roi = T[0].roi
    fig, ax = plt.subplots(figsize=(10, 4.6), constrained_layout=True)
    _lines(ax, T, lambda t, tb: tb[f"frac_time_{t.roi}"] * 100 if f"frac_time_{t.roi}" in tb else tb["bin_start_s"] * np.nan,
           f"Time in the {roi} quarter (% of that minute)", f"Time in the {roi} quarter, minute by minute",
           chance=25, ymax=105, roi=roi)
    ax.set_xlabel(_minute_label(T))
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=4)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _mm_per_bl(s) -> float:
    """mm per body length for turning BL units into mm: mm_per_bl, else body_length_mm (older
    summaries, where the two were the same)."""
    for k in ("mm_per_bl", "body_length_mm"):
        try:
            v = float(s.get(k, np.nan))
        except (TypeError, ValueError):
            v = np.nan
        if np.isfinite(v):
            return v
    return np.nan


def fig_activity(plt, T, out):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.4), sharex=True, constrained_layout=True)
    mmok = all(np.isfinite(_mm_per_bl(t.s)) for t in T)
    hid = any(_hidden(t) for t in T)
    note = f" (only while it could be seen, in the {T[0].roi}; gaps = in the {T[0].other})" if hid else ""
    _lines(axes[0], T, (lambda t, tb: tb["mean_speed_bl_s"] * _mm_per_bl(t.s)) if mmok else
           (lambda t, tb: tb["mean_speed_bl_s"]), "Average speed (mm per second)" if mmok else "Average speed (body lengths/s)",
           "How fast it moved, minute by minute" + note)
    _lines(axes[1], T, lambda t, tb: tb["frac_time_stalled"] * 100,
           "Time sitting still (% of the time seen)" if hid else "Time sitting still (% of that minute)",
           "How much of each minute it sat still (slower than 1/4 body length per second for 1 s or more)" + note, ymax=105)
    axes[1].set_xlabel(_minute_label(T))
    axes[1].legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=4)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _bars(ax, labels, vals, colors, fmt, ref=None, blank=None):
    """blank: per bar, a short text shown instead of a value (the bar is left out)."""
    xs = np.arange(len(vals))
    blank = blank or [None] * len(vals)
    vals = np.array([np.nan if b else v for v, b in zip(vals, blank)], float)
    ax.bar(xs, np.nan_to_num(vals), width=0.62, color=colors, zorder=2)
    for xv, v, b in zip(xs, vals, blank):
        txt = b if b else "–" if not np.isfinite(v) else (f"{v:.1f}%" if fmt == "{:.0f}%" and 0 < v < 1 else fmt.format(v))
        ax.annotate(txt, (xv, np.nan_to_num(v)), xytext=(0, 3),
                    textcoords="offset points", ha="center", color=MUTED if b else INK, fontsize=8 if b else 9)
    if ref is not None:
        ax.axhline(ref, color=MUTED, lw=1.2, zorder=3)
    top = np.nanmax(np.r_[np.asarray(vals, float), ref or 0]) if np.isfinite(vals).any() else 1
    ax.set_ylim(0, (top or 1) * 1.2)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _hidden(t) -> bool:
    return str(t.s.get("analysis_scope", "")).startswith("visible area only")


def fig_summary(plt, T, out):
    roi = T[0].roi
    hid = any(_hidden(t) for t in T)
    seen = f"\n(only where it could be seen: the {roi})" if hid else ""
    share = "% of the time it could be seen" if hid else "% of the trial"
    # last field: True = a rate or share of the time it could be seen (blank if seen too briefly)
    P = [(lambda s: s["roi_frac_time"] * 100, f"Time in the {roi} quarter\n(gray line = 25%, chance)", "% of the trial", "{:.0f}%", 25, False),
         (lambda s: s["roi_n_visits"], f"Swimming bouts: visits to the\n{roi} quarter (in → out)", "number of bouts (visits)", "{:.0f}", None, False),
         (lambda s: s["total_distance_mm"] / 1000, "Distance swum" + seen, "meters", "{:.1f} m", None, False),
         (lambda s: s["mean_speed_mm_s"], "Average speed" + seen, "mm per second", "{:.1f}", None, True),
         (lambda s: s["frac_time_swimming"] * 100, "Time swimming" + seen, share, "{:.0f}%", None, True),
         (lambda s: s["frac_time_stalled"] * 100, "Time sitting still" + seen, share, "{:.0f}%", None, True),
         (lambda s: s["swim_starts_per_min"], "Swim starts: times it started\nswimming after a stop" + seen,
          "per minute it could be seen" if hid else "per minute", "{:.1f}", None, True),
         (lambda s: s["frac_time_edge"] * 100, "Time along the wall\n(gray line = 50%, random swimming)", share, "{:.0f}%", 50, True)]
    fig, axes = plt.subplots(2, 4, figsize=(13 + 0.6 * max(0, len(T) - 3), 6.6), constrained_layout=True)
    for ax, (fn, title, unit, fmt, ref, per_seen) in zip(axes.ravel(), P):
        vals = []
        for t in T:
            try:
                vals.append(float(fn(t.s)))
            except (KeyError, TypeError, ValueError):
                vals.append(np.nan)
        blank = [f"seen\nonly {t.seen_s:.0f} s" if per_seen and t.too_little_seen else None for t in T]
        _bars(ax, [f"Tadpole\n{t.label}" for t in T], vals, SERIES[:len(T)], fmt, ref, blank)
        ax.set_title(title, loc="left")
        ax.set_ylabel(unit)
    fig.suptitle("Swimming behavior over the whole trial", x=0.01, ha="left", fontsize=13, fontweight="bold")
    few = [t for t in T if t.too_little_seen]
    if few:
        fig.text(0.01, -0.01, "Rates and shares of the time it could be seen are left blank for "
                 + ", ".join(f"tadpole {t.label} ({t.seen_s:.0f} s)" for t in few)
                 + f": seen in the {roi} for less than {few[0].min_seen_s:.0f} s, too short to measure them.",
                 ha="left", va="top", fontsize=9, color=INK2)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_moving_resting(plt, T, out):
    from matplotlib.patches import Patch

    P = [t for t in T if t.pref]
    if not P:
        return False
    roi = P[0].roi
    fig, ax = plt.subplots(figsize=(3 + 2.2 * len(P), 4.6), constrained_layout=True)
    w = 0.36
    xs = np.arange(len(P))
    for i, (key, alpha) in enumerate((("how_roi_pct_of_moving_time", 1.0), ("how_roi_pct_of_resting_time", 0.4))):
        vals = [float(t.pref["metrics"][key]) for t in P]
        cols = [SERIES[T.index(t)] for t in P]
        ax.bar(xs + (i - 0.5) * w, np.nan_to_num(vals), width=w - 0.04, color=cols, alpha=alpha, zorder=2)
        for xv, v in zip(xs + (i - 0.5) * w, vals):
            ax.annotate("none" if not np.isfinite(v) else f"{v:.0f}%", (xv, np.nan_to_num(v)), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=9)
    ax.axhline(25, color=MUTED, lw=1.2, zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Tadpole {t.label}\n(rested {t.pref['metrics']['how_resting_s']:.0f} s)" for t in P])
    ax.set_ylabel(f"Share spent in the {roi} quarter (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=INK2, label=f"% of its MOVING time spent in the {roi} quarter"),
                       Patch(color=INK2, alpha=0.4, label=f"% of its RESTING time spent in the {roi} quarter"),
                       plt.Line2D([], [], color=MUTED, lw=1.2, label="25% = chance")],
              loc="upper left", bbox_to_anchor=(0, -0.2), ncol=1, fontsize=9)
    ax.set_title("Where it swam vs where it rested: two ways to show a preference", loc="left", fontsize=13)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


def fig_entries(plt, T, out):
    from .preference import CONTROL, POST_S, PRE_S

    P = [t for t in T if t.pref]
    if not P:
        return False
    fig, axes = _grid(plt, len(P), w=5.4, h=4.6)
    unit = P[0].pref["unit"]
    for ax, t in zip(axes, P):
        col = SERIES[T.index(t)]
        fps = t.pref["fps"]
        tt = (np.arange(int(round(PRE_S * fps)) + int(round(POST_S * fps))) - int(round(PRE_S * fps))) / fps
        for kind, color, lw, lbl in ((CONTROL, CTRL, 2, "crossing a plain line (control)"),
                                     ("entering ROI", col, 2.4, f"entering the {t.roi} quarter")):
            M = t.pref["traces"].get(kind)
            if M is None or not len(M):
                continue
            ax.fill_between(tt, np.nanpercentile(M, 25, axis=0), np.nanpercentile(M, 75, axis=0), color=color, alpha=0.15, lw=0)
            ax.plot(tt, np.nanmean(M, axis=0), color=color, lw=lw, label=f"{lbl} (n = {len(M)})")
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(f"Tadpole {t.label}", loc="left")
        ax.set_xlabel("Seconds from the moment the head crossed the line")
        ax.set_ylabel(("Speed (mm per second)" if unit == "mm_s" else "Speed (body lengths/s)") + "\nline = average; band = middle half")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(-PRE_S, POST_S)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), fontsize=8.5)
    fig.suptitle(f"Does it slow down after entering the {P[0].roi}? Speed before and after each crossing", x=0.01,
                 ha="left", fontsize=13, fontweight="bold")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


def fig_quarters(plt, T, out):
    P = [t for t in T if t.pref]
    if not P:
        return False
    unit = P[0].pref["unit"]
    rows = [("time_share_pct", "time in each quarter (line = 25%, chance)", "% of the trial", "{:.0f}%", 25),
            (f"swim_speed_{unit}", "speed while swimming there", "mm per second" if unit == "mm_s" else "body lengths/s", "{:.1f}", None),
            ("still_pct_of_time_there", "time sitting still while there", "% of its time there", "{:.0f}%", None),
            ("median_pass_through_s", "time to swim through it (median)", "seconds", "{:.1f}", None)]
    fig, axes = plt.subplots(len(rows), len(P), figsize=(5.0 * len(P), 3.0 * len(rows)), constrained_layout=True, squeeze=False)
    for j, t in enumerate(P):
        col = SERIES[T.index(t)]
        qd = t.pref["quarters"]
        qd = pd.concat([qd[qd["is_roi"]], qd[~qd["is_roi"]]])
        labels = [nm.replace(", ", "\n").replace(" quarter", "\nquarter") for nm in qd["quarter"]]
        colors = [col if r else CTRL for r in qd["is_roi"]]
        for i, (key, title, ylab, fmt, ref) in enumerate(rows):
            ax = axes[i, j]
            _bars(ax, labels, qd[key].to_numpy(float), colors, fmt, ref)
            ax.set_title(f"Tadpole {t.label}: {title}", loc="left", fontsize=10)
            if j == 0:
                ax.set_ylabel(ylab)
    fig.suptitle(f"The {P[0].roi} quarter compared with the three other quarters of the same size", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


def _border_approaches(t) -> pd.DataFrame:
    f = t.df.attrs.get("folder")
    p = f / f"{t.trial}.border_approaches.csv" if f else None
    return pd.read_csv(p) if p is not None and p.exists() else pd.DataFrame()


def fig_border_edges(plt, T, out):
    """Light/dark (tadpole unseen over the dark): what it did each time it swam up to the ROI edge
    from INSIDE the ROI - crossed out, turned back, or U-turned (hairpin, 90 deg or more) - plus
    head dips and quick trips out. Approaches from the other side cannot be seen."""
    from matplotlib.patches import Patch

    roi, other = T[0].roi, T[0].other
    rows = []
    for t in T:
        ba = _border_approaches(t)
        ins = ba[ba["side"] == "inside"] if len(ba) else ba
        n = len(ins)
        ut = int(ins["u_turn"].astype(str).str.lower().eq("true").sum()) if n else 0
        tb = int((ins["outcome"] == "turned back").sum()) if n else 0
        rows.append((n, ut, tb - ut, n - tb, float(t.s.get("roi_head_dips", np.nan)),
                     float(t.s.get("roi_quick_excursions", np.nan))))
    if not any(r[0] for r in rows):
        return False
    fig, axes = plt.subplots(2, 1, figsize=(max(8.5, 3 + 1.25 * len(T)), 9.6), constrained_layout=True)
    ax = axes[0]
    xs = np.arange(len(T))
    for i, (t, (n, ut, tb, cr, _, _)) in enumerate(zip(T, rows)):
        if not n:
            ax.annotate("never swam\nup to it", (i, 0), xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=8.5, color=MUTED)
            continue
        col = SERIES[i]
        u, b = 100 * ut / n, 100 * tb / n
        ax.bar(i, u, width=0.62, color=col, zorder=2)
        ax.bar(i, b, bottom=u, width=0.62, color=col, alpha=0.4, zorder=2)
        ax.bar(i, 100 - u - b, bottom=u + b, width=0.62, color=CTRL, alpha=0.35, zorder=2)
        ax.annotate(f"{ut} U-turn{'s' if ut != 1 else ''}" + (f", {tb} back" if tb else "") + f"\nof {n} time{'s' if n != 1 else ''}",
                    (i, 100), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Tadpole\n{t.label}" for t in T], fontsize=8.5)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel(f"% of the times it swam up to the {other} edge")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"Swimming up to the {other} edge from inside the {roi}", loc="left")
    ax.legend(handles=[Patch(color=INK2, label="U-turn / hairpin (turned 90° or more)"),
                       Patch(color=INK2, alpha=0.4, label="turned back (less than 90°)"),
                       Patch(color=CTRL, alpha=0.35, label=f"crossed into the {other}")],
              loc="upper left", bbox_to_anchor=(1.0, 1.0), ncol=1, fontsize=8.5)
    ax = axes[1]
    w = 0.36
    dips = np.array([r[4] for r in rows], float)
    trips = np.array([r[5] for r in rows], float)
    for i in range(len(T)):
        for k, (v, alpha) in enumerate(((dips[i], 1.0), (trips[i], 0.4))):
            x = i + (k - 0.5) * w
            ax.bar(x, np.nan_to_num(v), width=w - 0.04, color=SERIES[i], alpha=alpha, zorder=2)
            ax.annotate("–" if not np.isfinite(v) else f"{v:.0f}", (x, np.nan_to_num(v)), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Tadpole\n{t.label}" for t in T], fontsize=8.5)
    top = np.nanmax(np.r_[dips, trips, 1]) if np.isfinite(np.r_[dips, trips]).any() else 1
    ax.set_ylim(0, top * 1.25 + 0.5)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_ylabel("number of times")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"Brief trips into the {other} and straight back", loc="left")
    ax.legend(handles=[Patch(color=INK2, label=f"head dip: head into the {other} and back within 1 s"),
                       Patch(color=INK2, alpha=0.4, label=f"quick trip: out of sight in the {other}, back in 1-5 s")],
              loc="upper left", bbox_to_anchor=(1.0, 1.0), ncol=1, fontsize=8.5)
    hid = any(_hidden(t) for t in T)
    fig.suptitle(f"At the {roi}/{other} edge: did it cross, turn back or U-turn?"
                 + (f"\n(seen from inside the {roi} only: the tadpole cannot be seen in the {other})" if hid else ""), x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


def fig_edges(plt, T, out):
    from matplotlib.patches import Patch

    P = [t for t in T if t.pref]
    if not P:
        return fig_border_edges(plt, T, out)
    cats = [("edge_in", f"Coming up to the {P[0].roi}\nfrom outside"), ("edge_out", f"Coming up to the exit\nfrom inside the {P[0].roi}"),
            ("ctrl_line", "Coming up to a plain line\n(no change there, control)")]
    fig, axes = _grid(plt, len(P), w=5.4, h=4.8)
    for ax, t in zip(axes, P):
        col = SERIES[T.index(t)]
        m = t.pref["metrics"]
        xs = np.arange(len(cats))
        nn = np.array([m[f"how_{k}_approaches"] for k, _ in cats], float)
        ut = np.array([m[f"how_{k}_uturns"] for k, _ in cats], float)
        off = np.array([m[f"how_{k}_turned_off"] for k, _ in cats], float)
        with np.errstate(invalid="ignore", divide="ignore"):
            up, op = np.where(nn > 0, 100 * ut / nn, 0), np.where(nn > 0, 100 * off / nn, 0)
        base = [col, col, "#8d8c86"]
        ax.bar(xs, up, width=0.62, color=base, zorder=2)
        ax.bar(xs, op, bottom=up, width=0.62, color=base, alpha=0.4, zorder=2)
        for xv, a_, u_, o_ in zip(xs, nn, ut, off):
            ax.annotate(f"{int(u_ + o_)} of {int(a_)}" if a_ else "never", (xv, (100 * (u_ + o_) / a_) if a_ else 0),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([c[1] for c in cats], fontsize=8.2)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"Tadpole {t.label}", loc="left")
        ax.set_ylabel("Turned away instead of crossing\n(% of times it swam up to the edge)")
    axes[0].legend(handles=[Patch(color=INK2, label="U-turn along the wall"),
                            Patch(color=INK2, alpha=0.4, label="turned off the wall into the dish")],
                   loc="upper left", bbox_to_anchor=(0, -0.24), ncol=2, fontsize=8.5)
    fig.suptitle("Swimming along the wall into the last 3 cm before an edge: did it cross, U-turn, or turn off into the dish?",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


# ----------------------------------------------------------------------------- table + page
HAND_PI = ("hand_score_pi", "pi_manual")  # trial-sheet columns with the lab's hand score (share of the trial)
HAND_BOUTS = ("hand_score_bouts", "n_visits_manual")


def _measures(T):
    def g(s, k, f=1.0):
        try:
            v = float(s[k]) * f
            return round(v, 1) if np.isfinite(v) else ""
        except (KeyError, TypeError, ValueError):
            return ""

    def seen(fn):  # a rate or share of the time it could be seen: blank if seen too briefly
        return lambda t: "" if t.too_little_seen else fn(t)

    def thirds(t):  # "–" for a third that was not measured (mostly untracked), never "nan%"
        v = [pd.to_numeric(t.s.get(f"roi_frac_time_part{i}", np.nan), errors="coerce") for i in (1, 2, 3)]
        if not any(np.isfinite(x) for x in v):
            return "–"
        return " / ".join(f"{x:.0%}" if np.isfinite(x) else "–" for x in v)

    roi = T[0].roi
    few = f" Blank if it was seen for less than {T[0].min_seen_s:.0f} s (light/dark)." if any(t.too_little_seen for t in T) else ""
    # light/dark (dark hidden): swimming, stillness and wall time are shares of the time it could be seen
    share = "% of the time it could be seen" if any(_hidden(t) for t in T) else "% of the trial"
    rows = [
        (f"Time in the {roi} quarter", "% of the trial", lambda t: g(t.s, "roi_frac_time", 100), "Head (between the eyes) in the ROI. 25% = chance. Same as the lab's PI."),
        (f"Time in {roi}: first / middle / last third", "%", thirds, "Did the preference build up or fade?"),
        (f"Swimming bouts (visits to the {roi} quarter)", "count", lambda t: g(t.s, "roi_n_visits"), "Each time it went in, until it came out: the lab's 'swimming bout'."),
        ("Average bout (visit) time", "s (mean)", lambda t: g(t.s, "roi_mean_visit_s"), "The lab's 'bout time': its time in the ROI / its bouts."),
        ("Distance swum", "m", lambda t: g(t.s, "total_distance_mm", 0.001), ""),
        ("Average speed", "mm/s", seen(lambda t: g(t.s, "mean_speed_mm_s")), "Including time sitting still." + few),
        ("Time swimming", share, seen(lambda t: g(t.s, "frac_time_swimming", 100)), "Faster than 1 BL/s until below 0.5 BL/s."),
        ("Time sitting still", share, seen(lambda t: g(t.s, "frac_time_stalled", 100)), "Slower than 1/4 BL/s for at least 1 s."),
        ("Swim starts per minute", "per min", seen(lambda t: g(t.s, "swim_starts_per_min")), "Times it started swimming after a stop (not the lab's 'bouts', which are ROI visits)."),
        ("Time along the wall", share, seen(lambda t: g(t.s, "frac_time_edge", 100)), "Outer ring = same area as the middle, so ~50% = random."),
        ("Laps around the dish", "count", lambda t: g(t.s, "wall_laps"), ""),
        ("Share of the dish visited", "%", lambda t: g(t.s, "arena_coverage", 100), ""),
        (f"{roi.capitalize()} share of its moving time", "%", lambda t: g(t.s, "how_roi_pct_of_moving_time"), "25% = chance: preference while swimming."),
        (f"{roi.capitalize()} share of its resting time", "%", lambda t: g(t.s, "how_roi_pct_of_resting_time"), "Where it chose to sit still."),
        (f"Speed while swimming in the {roi} quarter", "mm/s", lambda t: g(t.s, "how_roi_swim_speed_mm_s"), ""),
        ("...in the other three quarters", "mm/s", lambda t: g(t.s, "how_ctrl_swim_speed_mm_s"), "Same size and shape (control)."),
        (f"...in the 10 s after leaving the {roi} / the rest of the time outside", "mm/s",
         lambda t: f"{g(t.s, 'how_exit_swim_speed_after_mm_s')} / {g(t.s, 'how_ctrl_swim_speed_rest_mm_s')}",
         "Swimming only, in the other three quarters."),
        (f"...in the quarters next to the {roi} / across from it", "mm/s",
         lambda t: f"{g(t.s, 'how_ctrl_next_swim_speed_mm_s')} / {g(t.s, 'how_ctrl_across_swim_speed_mm_s')}", ""),
        ("...outside, first / middle / last 5 min", "mm/s",
         lambda t: " / ".join(str(g(t.s, f"how_ctrl_swim_speed_part{i}_mm_s")) for i in (1, 2, 3)), "Blank: under 2 s of swimming."),
        (f"Time to swim through the {roi} quarter", "s (median)", lambda t: g(t.s, "how_roi_pass_through_s"), "In by one edge, out by the other."),
        ("...through the other three quarters", "s (median)", lambda t: g(t.s, "how_ctrl_pass_through_s"), ""),
        (f"Speed 5 s before / 10 s after entering the {roi}", "mm/s", lambda t: f"{g(t.s, 'how_entry_speed_before_mm_s')} / {g(t.s, 'how_entry_speed_after_mm_s')}", "Medians over entries."),
        ("...before / after crossing a plain line (control)", "mm/s", lambda t: f"{g(t.s, 'how_ctrl_cross_speed_before_mm_s')} / {g(t.s, 'how_ctrl_cross_speed_after_mm_s')}", ""),
        (f"Swam up to the {T[0].other} edge from inside the {roi}", "times",
         lambda t: (lambda b: len(b[b["side"] == "inside"]) if len(b) else 0)(_border_approaches(t)),
         "From at least 1.5 body lengths away to within 0.5 of the edge."),
        ("...turned back without crossing", "times", lambda t: g(t.s, "roi_border_turnbacks"), ""),
        ("...of which U-turns / hairpins", "times", lambda t: g(t.s, "roi_border_uturns"), "Turned 90° or more."),
        (f"Head dips into the {T[0].other}", "times", lambda t: g(t.s, "roi_head_dips"), "Head over the edge and back within 1 s."),
        (f"Quick trips into the {T[0].other}", "times", lambda t: g(t.s, "roi_quick_excursions"), "Out and back in within 1-5 s."),
        (f"Turned away at the {roi} edge (from outside)", "% of approaches", lambda t: g(t.s, "how_edge_in_turned_away_pct"), "Along the wall, last 3 cm before the edge."),
        (f"Turned back at the exit (from inside the {roi})", "% of approaches", lambda t: g(t.s, "how_edge_out_turned_away_pct"), ""),
        ("Turned away at a plain line (control)", "% of approaches", lambda t: g(t.s, "how_ctrl_line_turned_away_pct"), ""),
        ("Body length", "mm", lambda t: g(t.s, "body_length_mm"), "Tracked points: eyes → gut → end of the dark tail."),
        ("Distance between the eyes", "mm", lambda t: g(t.s, "eye_distance_mm"), "Eye center to eye center, with the head level."),
        ("Body length in eye distances", "", lambda t: g(t.s, "body_length_eye_ratio"), "Proportions; usually 2.5-3.6."),
        ("Body length to the tail fin tip", "mm", lambda t: g(t.s, "body_length_video_mm"), "Its outline on enhanced close-ups of the video, the clear fin included."),
        ("Frames where it was found", "%", lambda t: g(t.s, "qc_frac_frames_tracked", 100),
         "Low when it stayed in the dark: the time out of sight counts as not found." if any(_hidden(t) for t in T)
         else "Tracking quality."),
        ("Seconds the computer was unsure about", "s", lambda t: g(t.s, "seconds_to_check"), "Listed in times_to_check.xlsx."),
    ]
    # hand scores of the same videos, when the trial sheet has them: shown under the tracked values
    def hand(keys, f=1.0):
        return lambda t: next((v for v in (g(t.s, k, f) for k in keys) if v != ""), "")

    hand_rows = [(1, ("...hand score", "% of the trial", hand(HAND_PI, 100),
                      "The lab's hand score of the same video, for comparison.")),
                 (3, ("...hand score", "count", hand(HAND_BOUTS), "The lab's hand score of the same video."))]
    for at, row in reversed(hand_rows):  # positions in the list above: after the time and after the bouts rows
        if any(row[2](t) != "" for t in T):
            rows.insert(at, row)
    out = []
    for name, unit, fn, note in rows:
        r = {"Measure": name, "Unit": unit}
        for t in T:
            r[f"Tadpole {t.label}"] = fn(t)
        if not any(str(v).strip(" /") for k, v in r.items() if k not in ("Measure", "Unit")):
            continue  # not measured for any of them: no empty row
        r["What it means"] = note
        out.append(r)
    return pd.DataFrame(out)


def _clock(t_s) -> str:
    try:
        t = round(float(t_s), 1)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(t):
        return ""
    return f"{int(t // 60)}:{t % 60:04.1f}"


def _f(s, k, scale=1.0, nd=1):
    try:
        v = float(s[k]) * scale
    except (KeyError, TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None


def write_tables(T: list, path: Path) -> Path:
    """tables.xlsx: plain-language tables for the chosen tadpoles - a summary per tadpole, every
    visit to the ROI (in-out), every approach to the ROI edge from inside (turn-backs and U-turns
    = hairpin turns), head dips, minute by minute, and the key."""
    from openpyxl.styles import Alignment, Font, PatternFill

    from .glossary import TITLE, key_rows

    roi = T[0].roi
    other = T[0].other
    summary, visits, edges, dips, minutes = [], [], [], [], []
    for t in T:
        s = t.s
        bl_mm = round(_mm_per_bl(s), 4) if np.isfinite(_mm_per_bl(s)) else np.nan  # BL units -> mm
        w0 = float(s.get("window_start_s", 0.0) or 0.0)
        hidden = str(s.get("analysis_scope", "")).startswith("visible area only")
        folder = t.df.attrs.get("folder")
        rv = pd.read_csv(folder / f"{t.trial}.roi_visits.csv") if folder and (folder / f"{t.trial}.roi_visits.csv").exists() else pd.DataFrame()
        ba = pd.read_csv(folder / f"{t.trial}.border_approaches.csv") if folder and (folder / f"{t.trial}.border_approaches.csv").exists() else pd.DataFrame()
        ins = ba[ba["side"] == "inside"] if len(ba) else ba

        def ok(v, t=t):  # a rate or share of the time it could be seen: blank if seen too briefly
            return None if t.too_little_seen else v

        row = {
            "Tadpole": t.label, "Video (trial)": t.trial,
            f"Time in the {roi} (s)": _f(s, f"time_s_{roi}"),
            f"Time in the {roi} (% of the trial)": _f(s, "roi_frac_time", 100),
            f"Time in the {other} (s)": _f(s, f"time_s_{other}"),
            f"Swimming bouts: went into the {roi} (times)": int(len(rv)) if len(rv) else _f(s, "roi_n_visits", nd=0),
            f"Came out of the {roi} (times)": int((rv["left"].astype(str) != "end of window").sum()) if len(rv) else None,
            "First entry (video time)": _clock(w0 + float(s.get(f"latency_s_{roi}", np.nan))),
            "Mean bout duration (s)": _f(s, "roi_mean_visit_s"),
            "Median bout duration (s)": _f(s, "roi_median_visit_s"),
            "Longest bout (s)": round(float(rv["duration_s"].max()), 1) if len(rv) else None,
            "Visits straight through (in by one edge, out by the other)": _f(s, "roi_visits_pass_through", nd=0),
            "Visits that turned around inside (out by the edge it came in by)": _f(s, "roi_visits_turned_back", nd=0),
            "Peeks (visits of 2 s or less that turned around inside)": _f(s, "roi_peeks", nd=0),
            "Head dips (head over the edge and back within 1 s)": _f(s, "roi_head_dips", nd=0),
            "Quick trips out (back in 1-5 s)": _f(s, "roi_quick_excursions", nd=0),
            "Swam up to the edge from inside (times)": int(len(ins)),
            "...turned back without crossing": _f(s, "roi_border_turnbacks", nd=0),
            "...of which U-turns / hairpins (turned 90° or more)": _f(s, "roi_border_uturns", nd=0),
            "Distance swum (mm)" + (" - in the light only" if hidden else ""): _f(s, "total_distance_mm", nd=0),
            "Average speed (mm per second)" + (" - in the light only" if hidden else ""): ok(_f(s, "mean_speed_mm_s")),
            "Time swimming (% of the time it could be seen)" if hidden else "Time swimming (% of the trial)": ok(_f(s, "frac_time_swimming", 100)),
            "Time sitting still (% of the time it could be seen)" if hidden else "Time sitting still (% of the trial)": ok(_f(s, "frac_time_stalled", 100)),
            "Swim starts per minute (times it started swimming after a stop)": ok(_f(s, "swim_starts_per_min", nd=2)),
            "Top speed each time it swam (mm per second, average)": ok(round(float(s["mean_swim_episode_peak_speed_bl_s"]) * bl_mm, 1) if np.isfinite(bl_mm) and pd.notna(s.get("mean_swim_episode_peak_speed_bl_s")) else None),
            f"Time still inside the {roi} (s)": _f(s, "roi_stall_s"),
            "Time along the wall (% of the time it could be seen)" if hidden else "Time along the wall (% of the trial)": ok(_f(s, "frac_time_edge", 100)),
            "Seconds it could be seen" if hidden else "Seconds tracked": _f(s, "visible_time_s") if hidden else _f(s, "tracked_s"),
            "Body length (mm)": _f(s, "body_length_mm", nd=2),
            "Distance between the eyes (mm)": _f(s, "eye_distance_mm", nd=2),
            "Body length to the fin tip (mm)": _f(s, "body_length_video_mm", nd=2),
            "Seconds the computer was unsure about": _f(s, "seconds_to_check"),
        }
        if t.too_little_seen:
            row["Note"] = (f"Seen in the {roi} for only {t.seen_s:.0f} s (< {t.min_seen_s:.0f} s): speed, swimming / still, "
                           "swim starts and wall time are left blank (too few frames).")
        for k, lab in (("how_roi_pct_of_moving_time", f"{roi.capitalize()} share of its moving time (%)"),
                       ("how_roi_pct_of_resting_time", f"{roi.capitalize()} share of its resting time (%)"),
                       ("how_roi_swim_speed_mm_s", f"Swim speed in the {roi} quarter (mm per second)"),
                       ("how_ctrl_swim_speed_mm_s", "Swim speed in the other quarters (mm per second)")):
            if k in s and pd.notna(s.get(k)):
                row[lab] = _f(s, k)
        summary.append(row)
        for i, v in enumerate(rv.itertuples(index=False), 1):
            visits.append({
                "Tadpole": t.label, "Bout (visit)": i, f"Went into the {roi} (video time)": v.video_start,
                "Came out (video time)": v.video_end if str(v.left) != "end of window" else "(still in at the end)",
                f"Seconds in the {roi}": round(v.duration_s, 2), "Came in from": str(v.entered).replace("from ", ""),
                "Went out to": str(v.left).replace("to ", ""), "Came in by the edge at": v.border_in if pd.notna(v.border_in) else "",
                "Went out by the edge at": v.border_out if pd.notna(v.border_out) else "",
                "Kind of visit": v.visit_type, "Seconds outside before this visit": round(v.time_out_before_s, 2) if pd.notna(v.time_out_before_s) else "",
                "Came back quickly as": (v.reentry_kind or "") if isinstance(v.reentry_kind, str) else "",
                "Turned back at the edge inside (times)": v.n_turnbacks, "...of which U-turns / hairpins": v.n_uturns,
                "Seconds still inside": round(v.stall_s, 1),
                "Speed going in (mm per second)": round(v.entry_speed_bl_s * bl_mm, 1) if pd.notna(v.entry_speed_bl_s) and np.isfinite(bl_mm) else "",
                "Speed coming out (mm per second)": round(v.exit_speed_bl_s * bl_mm, 1) if pd.notna(v.exit_speed_bl_s) and np.isfinite(bl_mm) else "",
                "Deepest point (mm from the edge)": round(v.max_depth_bl * bl_mm, 1) if pd.notna(v.max_depth_bl) and np.isfinite(bl_mm) else "",
                "Share of the visit swimming (%)": round(100 * v.frac_swimming, 0) if pd.notna(v.frac_swimming) else ""})
            if isinstance(v.reentry_kind, str) and v.reentry_kind == "head dip":
                dips.append({"Tadpole": t.label, "Head went out (video time)": _clock(w0 + v.start_s - (v.time_out_before_s or 0)),
                             "Came back in (video time)": v.video_start, "Seconds out": round(v.time_out_before_s, 2),
                             "Same edge": "yes" if v.reentry_same_border else "no"})
        for a in ba.itertuples(index=False) if len(ba) else []:
            edges.append({
                "Tadpole": t.label, "Video time": a.video_time,
                "Swam up to the edge from": f"inside the {roi}" if a.side == "inside" else f"the {other}",
                "Edge (clock position in the video)": a.border,
                "Closest to the edge (mm)": round(a.min_dist_bl * bl_mm, 1) if np.isfinite(bl_mm) else "",
                "What it did": a.outcome, "Turned by (degrees)": round(a.turn_deg, 0) if pd.notna(a.turn_deg) else "",
                "U-turn / hairpin (90° or more)": "yes" if str(a.u_turn).lower() == "true" else "no",
                "Seconds": round(a.duration_s, 2)})
        tb = t.tb[(t.tb["bin_end_s"] - t.tb["bin_start_s"]) >= 30]
        for b in tb.itertuples(index=False):
            minutes.append({
                "Tadpole": t.label, "Minute": int(round(b.bin_start_s / 60)) + 1,
                "Video time": f"{_clock(w0 + b.bin_start_s)[:-2]}-{_clock(w0 + b.bin_end_s)[:-2]}",
                f"Time in the {roi} (% of the minute)": round(100 * getattr(b, f"frac_time_{roi}", np.nan), 1),
                f"Swimming bouts: went into the {roi} (times)": getattr(b, "roi_entries", ""),
                "Head dips": getattr(b, "roi_head_dips", ""), "U-turns at the ROI border": getattr(b, "roi_border_uturns", ""),
                "Average speed (mm per second)": round(b.mean_speed_bl_s * bl_mm, 1) if np.isfinite(bl_mm) and pd.notna(b.mean_speed_bl_s) else "",
                "Time swimming (%)": round(100 * b.frac_time_swimming, 1) if pd.notna(b.frac_time_swimming) else "",
                "Time still (%)": round(100 * b.frac_time_stalled, 1) if pd.notna(b.frac_time_stalled) else "",
                "Swim starts (times it started swimming after a stop)": getattr(b, "n_swim_starts", "")})
    hidden_any = any(str(t.s.get("analysis_scope", "")).startswith("visible area only") for t in T)
    readme = [
        ("TABLES FOR " + ", ".join(f"TADPOLE {t.label}" for t in T), ""),
        ("Part of each video", f"Video time {_clock(float(T[0].s.get('window_start_s', 0)))[:-2]} to "
                               f"{_clock(float(T[0].s.get('window_start_s', 0)) + float(T[0].s.get('duration_s', 0)))[:-2]}."),
        ("In / out", f"The tadpole is in the {roi} when its head (the point between the eyes) is in it. This matches the lab's "
                     "hand-scoring rule (at least one eye and most of the head in the ROI; Barrus et al. 2026)."),
        ("Sheets", "Summary: one row per tadpole. In-out (swimming bouts): every visit with video times. Edge approaches: "
                   f"every time it swam up to the {roi} edge (U-turns / hairpins = turned back by 90° or more). Head dips. "
                   "Per minute. Key: the abbreviations."),
        ("Swimming bout", f"One visit to the {roi}: from going in to coming out, as in the lab's hand scoring and papers "
                          "(bout time = how long that visit lasted)."),
        ("Swim starts", "Something else: how many times the tadpole started swimming after a stop (faster than 1 body "
                        "length per second until it slowed below 0.5). Each stretch of swimming between two stops is a "
                        "'swim episode'."),
    ]
    few = [t for t in T if t.too_little_seen]
    if few:
        readme.append(("Seen too briefly", "; ".join(f"Tadpole {t.label}: seen in the {roi} for only {t.seen_s:.0f} s" for t in few)
                       + f". Below {few[0].min_seen_s:.0f} s, speed, time swimming / still, swim starts and wall time are "
                         "left blank: a few seconds give meaningless rates (3 swim starts in 4 s = '45 per minute')."))
    if hidden_any:
        readme.append(("Light vs dark", f"The tadpole cannot be seen over the {other}. Time there is still counted (it went in "
                                        f"and came out at the {roi} edge), but swimming, speed, U-turns and stillness are "
                                        f"measured only while it could be seen, i.e. in the {roi}."))
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(readme, columns=["", " "]).to_excel(xw, sheet_name="Read me", index=False, header=False)
        pd.DataFrame(summary).to_excel(xw, sheet_name="Summary", index=False)
        pd.DataFrame(visits).to_excel(xw, sheet_name="In-out (swimming bouts)", index=False)
        pd.DataFrame(edges).to_excel(xw, sheet_name="Edge approaches (U-turns)", index=False)
        pd.DataFrame(dips if dips else [{"Tadpole": "", "Head went out (video time)": "none"}]).to_excel(
            xw, sheet_name="Head dips", index=False)
        pd.DataFrame(minutes).to_excel(xw, sheet_name="Per minute", index=False)
        pd.DataFrame([(TITLE.upper(), "")] + key_rows(parts=False), columns=["", " "]).to_excel(
            xw, sheet_name="Key to abbreviations", index=False, header=False)
        wb = xw.book
        for name in ("Read me", "Key to abbreviations"):
            ws = wb[name]
            ws.column_dimensions["A"].width = 26
            ws.column_dimensions["B"].width = 110
            for r in ws.iter_rows():
                r[1].alignment = Alignment(wrap_text=True, vertical="top")
                if r[0].value:
                    r[0].font = Font(bold=True)
        for name in ("Summary", "In-out (swimming bouts)", "Edge approaches (U-turns)", "Head dips", "Per minute"):
            ws = wb[name]
            ws.freeze_panes = "B2"
            ws.row_dimensions[1].height = 60
            for j, c in enumerate(ws[1], 1):
                c.font = Font(bold=True)
                c.fill = PatternFill("solid", fgColor="DDEBF7")
                c.alignment = Alignment(wrap_text=True, vertical="top")
                ws.column_dimensions[c.column_letter].width = 16 if j > 1 else 10
        xlsx_style.tidy_book(xw.book)  # filters, frozen headings, number formats, meanings
    return path


def _key() -> str:
    from .glossary import key_html

    return key_html(parts=False)


def write_plain_report(results: str | Path, trials: list[str] | None = None, labels: list[str] | None = None,
                       label_column: str = "tadpole", out_name: str | None = None, title: str | None = None) -> Path:
    """Write the report into <results>/<out_name>/ and return the summary.html path."""
    results = Path(results)
    from .metrics import upgrade_columns
    from .runs import summary_file

    summ = upgrade_columns(pd.read_csv(summary_file(results)))
    if "status" in summ:
        summ = summ[summ["status"].astype(str) == "ok"]
    if trials is None:
        trials = summ["trial"].astype(str).tolist()
    if not trials:
        raise ValueError("no analyzed trials to report")
    if len(trials) > MAX_TADPOLES:
        raise ValueError(f"{len(trials)} trials: pick at most {MAX_TADPOLES} for one report (for whole groups use Compare groups)")
    if labels is None:
        row = summ.set_index(summ["trial"].astype(str))
        labels = [str(row.at[t, label_column]) if label_column in row and t in row.index and pd.notna(row.at[t, label_column])
                  else t for t in trials]
        labels = [lab[:-2] if lab.endswith(".0") else lab for lab in labels]
    T = [Trial(results, t, lab) for t, lab in zip(trials, labels)]
    by_trial = summ.set_index(summ["trial"].astype(str))
    for t in T:  # hand scores from the trial sheet live in the folder's summary.csv
        for k in HAND_PI + HAND_BOUTS:
            if k in by_trial and t.trial in by_trial.index and pd.isna(t.s.get(k, np.nan)):
                t.s[k] = by_trial.at[t.trial, k]
    name = out_name or ("report_" + "-".join(labels))[:80]
    out = Path(name) if Path(name).is_absolute() else results / name  # a name (sub-folder) or a full path
    out.mkdir(parents=True, exist_ok=True)
    plt = _style()
    figs = [("fig1_heatmaps.png", "Where each tadpole spent its time", fig_heatmaps),
            ("fig2_paths.png", "The path each tadpole swam", fig_paths),
            ("fig3_roi_time_per_minute.png", "Time in the ROI quarter, minute by minute", fig_roi_minutes),
            ("fig4_swimming_summary.png", "Swimming behavior over the whole trial", fig_summary),
            ("fig5_activity_per_minute.png", "Speed and sitting still, minute by minute", fig_activity),
            ("fig6_moving_vs_resting.png", "Where it swam vs where it rested", fig_moving_resting),
            ("fig7_speed_around_entries.png", "Speed before and after entering the ROI", fig_entries),
            ("fig8_roi_vs_control_quarters.png", "The ROI quarter vs the three other quarters", fig_quarters),
            ("fig9_edges.png", "What it did at the edges", fig_edges)]
    made = []
    for fname, cap, fn in figs:
        try:
            if fn(plt, T, out / fname) is not False:
                made.append((fname, cap))
        except Exception as exc:  # noqa: BLE001 - one figure must not stop the report
            made.append((None, f"{cap}: could not be drawn ({exc})"))
    tab = _measures(T)
    tab.to_csv(out / "measures.csv", index=False)
    tables_note = ""
    try:
        write_tables(T, out / "tables.xlsx")
        tables_note = ("All the numbers, in Excel: tables.xlsx (summary per tadpole, every visit with video times, "
                       "every approach to the edge with U-turns, head dips, minute by minute, key).")
    except PermissionError:
        tables_note = "tables.xlsx is open in Excel and was not updated: close it and make the report again."
    roi = T[0].roi
    notes = [f"Part of the video analyzed: from {_clock(float(T[0].s.get('window_start_s', 0)))[:-2]}, "
             f"{float(T[0].s.get('duration_s', np.nan)):.0f} s. Results folder: {results}.",
             "Tracking: " + ", ".join(f"tadpole {t.label} found in {float(t.s.get('qc_frac_frames_tracked', np.nan)):.1%} of frames" for t in T) + "."
             + (f" Time in the {T[0].other} counts as not found." if any(_hidden(t) for t in T) else "")]
    models = sorted({str(t.s.get("tracking_model", "")) for t in T} - {"", "nan"})
    if models:
        notes[-1] += f" Tracking model: {', '.join(models)}."
    if any(t.pref is None for t in T):
        notes.append("The ROI-vs-control-quarter figures need the tadpole to be visible on both sides of the ROI "
                     "(not light/dark videos where it disappears in the dark) and a quarter-shaped ROI.")
    if any(t.pref is not None for t in T):
        notes.append("The control = the other three quarters of the dish, of the same size and shape as the "
                     f"{roi} quarter, and the plain lines between them, where nothing changes.")
    notes.append(f"Swimming bout = one visit to the {roi} quarter, from going in to coming out (the lab's hand-scoring "
                 "'bout'). Swim starts = something else: the times it started swimming after a stop.")
    if any(str(t.s.get("analysis_scope", "")).startswith("visible area only") for t in T):
        notes.append(f"Light vs dark: the tadpole cannot be seen over the {T[0].other}. Time there is counted, but "
                     f"swimming, speed and U-turns are measured only where it could be seen (in the {roi}).")
    few = [t for t in T if t.too_little_seen]
    if few:
        notes.append("Seen too briefly to measure its swimming: " + ", ".join(f"tadpole {t.label} ({t.seen_s:.0f} s in the {roi})" for t in few)
                     + f". Below {few[0].min_seen_s:.0f} s, speed, time swimming / still, swim starts and wall time are left "
                     "blank; time in the ROI and the bouts (visits) still count.")
    if tables_note:
        notes.append(tables_note)
    rows = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>" for r in tab.itertuples(index=False))
    head = "".join(f"<th>{html.escape(c)}</th>" for c in tab.columns)
    body = "".join((f'<h2>{html.escape(c)}</h2><img src="{f}" alt="{html.escape(c)}">' if f else f"<p>{html.escape(c)}</p>")
                   for f, c in made)
    ttl = title or f"Tadpoles {', '.join(labels)}"
    page = out / "summary.html"
    page.write_text(tablekit.add(
        "<!doctype html><html><head><meta charset='utf-8'><title>" + html.escape(ttl) + "</title><style>"
        "body{font-family:system-ui,'Segoe UI',sans-serif;background:#fcfcfb;color:#0b0b0b;max-width:1400px;margin:24px auto;padding:0 16px}"
        "h1{font-size:22px}h2{font-size:16px;margin-top:28px}img{max-width:100%;border:1px solid #e1e0d9}"
        "table{border-collapse:collapse;font-size:13px}td,th{border-bottom:1px solid #e1e0d9;padding:5px 10px;text-align:left;vertical-align:top}"
        "th{color:#52514e}li{margin:4px 0}</style></head><body>"
        f"<h1>{html.escape(ttl)}</h1><ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in notes) + "</ul>"
        f"{body}<h2>All measures</h2><table><tr>{head}</tr>{rows}</table>{_key()}</body></html>"), encoding="utf-8")
    return page
