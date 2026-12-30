"""Shared look for every figure: palette (dataviz reference instance, light mode), fonts, and
helpers for axes people can read (dish positions in cm from the centre, video minutes)."""

from __future__ import annotations

import numpy as np

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CTRL = "#b9b8b1"  # control / neutral
ROI_LINE = "#008300"
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # sequential blue
SWIM, STILL = "#1baf7a", "#eb6834"


def use_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": False, "legend.frameon": False, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.25})
    return plt


def heat_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("blue", RAMP)


def length_unit(df) -> tuple[float, str, str]:
    """(pixels per unit, short unit, long unit) for distances: mm if the dish scale is known, else
    body lengths."""
    ppm = df.attrs.get("px_per_mm")
    if ppm:
        return float(ppm), "mm", "mm"
    return float(df.attrs.get("body_length_px", 1.0)), "BL", "body lengths"


def speed_unit(df) -> tuple[float, str]:
    """(factor from BL/s, axis words): mm per second if the dish scale is known."""
    ppm = df.attrs.get("px_per_mm")
    if ppm:
        return float(df.attrs["body_length_px"]) / float(ppm), "mm per second"
    return 1.0, "body lengths per second"


def dish_ticks(ax, layout, df=None, pad: float = 0.05):
    """Axes of a picture drawn in pixels, labelled in cm from the dish centre (x to the right,
    y up, as seen in the video), or in body lengths when the dish size is unknown."""
    from matplotlib.ticker import FixedLocator, FuncFormatter

    a = layout.arena
    ppm = a.px_per_mm or (df.attrs.get("px_per_mm") if df is not None else None)
    if ppm:
        unit_px, label = 10 * ppm, "cm from the dish center"
        step = 2 if a.r / unit_px > 4 else 1
    else:
        bl = df.attrs.get("body_length_px", a.r / 8) if df is not None else a.r / 8
        unit_px, label = bl, "body lengths from the dish center"
        step = 2
    k = np.arange(-int(a.r / unit_px), int(a.r / unit_px) + 1)
    k = k[k % step == 0]
    ax.xaxis.set_major_locator(FixedLocator(a.cx + k * unit_px))
    ax.yaxis.set_major_locator(FixedLocator(a.cy - k * unit_px))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{(v - a.cx) / unit_px:.0f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{(a.cy - v) / unit_px:.0f}"))
    ax.set_xlabel(f"Left  ←  →  right ({label})")
    ax.set_ylabel(f"Bottom  ←  →  top ({label})")


def video_minutes(t_s, t0: float = 0.0):
    """Analysis time (s from the window start) -> video time in minutes."""
    return (np.asarray(t_s, float) + t0) / 60.0
