"""Synthetic single-tadpole trials with known ground truth (for tests and demos).

Simulates episodic swimming (rest / swim episode), wall following, a side preference and an
oscillating tail, then renders SLEAP-like keypoints with noise and dropouts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .arena import Arena
from .io import PoseData

NODES = ["left eye", "right eye", "gut", "tail end", "melanocyte"]


@dataclass
class SyntheticTrial:
    pose: PoseData
    background: np.ndarray  # BGR uint8
    arena: Arena
    true_position: np.ndarray  # (n, 2) image coords
    true_swimming: np.ndarray  # (n,) bool
    true_heading: np.ndarray  # (n,) deg, math convention
    bl_px: float
    preferred_side: str  # name of the side the animal is biased toward
    split_x: float  # zones split at this x (left side = x < split_x)


SEGMENT_25_D = 0.4040  # chord at this fraction of r from the centre cuts off 25% of a disc


def roi_mask(xx: np.ndarray, yy: np.ndarray, arena: Arena, roi: str) -> np.ndarray:
    """Stimulus ROI geometry used by the synthetic backgrounds.
    half: left half | quadrant: upper-right 90 deg slice (25%) |
    segment: right strip cut by a straight chord (25%) | square: square patch (25% of disc)."""
    cx, cy, r = arena.cx, arena.cy, arena.r
    if roi == "half":
        return xx < cx
    if roi == "quadrant":
        return (xx >= cx) & (yy < cy)
    if roi == "segment":
        return xx >= cx + SEGMENT_25_D * r
    if roi == "square":
        s = np.sqrt(0.25 * np.pi) * r
        qx = cx + 0.3 * r  # fully inside the dish
        return (np.abs(xx - qx) <= s / 2) & (np.abs(yy - cy) <= s / 2)
    raise ValueError(roi)


ASSAY_COLORS = {  # (ROI colour, non-ROI colour), BGR -- matches the lab's assays
    "light_dark": ((235, 235, 235), (45, 45, 45)),  # 25% light ROI on 75% dark
    "green_light": ((70, 190, 60), (235, 235, 235)),  # 25% green ROI on 75% light
}
ASSAY_NAMES = {"light_dark": ("light", "dark"), "green_light": ("green", "light")}


def make_background(size: int, arena: Arena, assay: str = "light_dark", roi: str = "half") -> np.ndarray:
    """Synthetic screen-under-dish background. See ASSAY_COLORS for ROI / non-ROI colours."""
    import cv2

    if assay not in ASSAY_COLORS:
        raise ValueError(assay)
    img = np.full((size, size, 3), 200, np.uint8)
    cx, cy, r = int(arena.cx), int(arena.cy), int(arena.r)
    yy, xx = np.mgrid[0:size, 0:size]
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
    in_roi = roi_mask(xx, yy, arena, roi)
    roi_color, rest_color = ASSAY_COLORS[assay]
    img[inside & ~in_roi] = rest_color
    img[inside & in_roi] = roi_color
    cv2.circle(img, (cx, cy), r + 14, (70, 70, 70), 26)  # dish wall
    noise = np.random.default_rng(0).normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def simulate(duration_s: float = 300.0, fps: float = 30.0, seed: int = 1, assay: str = "light_dark",
             size: int = 1000, bl_px: float = 60.0, prefer: str = "left", p_left_turn: float = 0.6,
             tail_freq_hz: float = 8.0, p_pref: float = 0.45, roi: str = "half") -> SyntheticTrial:
    rng = np.random.default_rng(seed)
    arena = Arena(size / 2, size / 2, 0.42 * size, diameter_mm=0.84 * size / 10)  # 10 px/mm
    n = int(duration_s * fps)
    dt = 1 / fps

    pos = np.zeros((n, 2))
    head = np.zeros(n)  # heading deg, math convention
    swim = np.zeros(n, bool)
    bend = np.zeros(n)
    p = arena.center + rng.uniform(-0.3, 0.3, 2) * arena.r
    th = rng.uniform(-180, 180)
    i = 0
    margin = 0.35 * bl_px
    while i < n:
        # rest
        rest = max(int(0.3 * fps), int(rng.exponential(2.5) * fps))
        for _ in range(rest):
            if i >= n:
                break
            pos[i], head[i], bend[i] = p, th, rng.normal(0, 3)
            i += 1
        if i >= n:
            break
        # swim episode: choose turn
        side_dir = 180.0 if prefer == "left" else 0.0
        if rng.random() < p_pref:  # preference: turn toward preferred side
            target = side_dir + rng.normal(0, 40)
            dth = ((target - th + 180) % 360) - 180
        else:
            sign = 1 if rng.random() < p_left_turn else -1
            dth = sign * abs(rng.normal(45, 25))
        th = th + dth
        T = int(rng.uniform(0.3, 1.2) * fps)
        vpk = rng.uniform(3, 8) * bl_px
        for k in range(T):
            if i >= n:
                break
            v = vpk * np.sin(np.pi * (k + 0.5) / T)
            u = np.array([np.cos(np.radians(th)), -np.sin(np.radians(th))])
            q = p + u * v * dt
            if np.linalg.norm(q - arena.center) > arena.r - margin:  # slide along the wall
                radial = (q - arena.center) / np.linalg.norm(q - arena.center)
                tang = np.array([-radial[1], radial[0]])
                if tang @ u < 0:
                    tang = -tang
                th = float(np.degrees(np.arctan2(-tang[1], tang[0])))
                q = arena.center + radial * (arena.r - margin) + tang * v * dt * 0.5
            p = q
            pos[i], head[i], swim[i] = p, th, True
            bend[i] = 30 * np.sin(2 * np.pi * tail_freq_hz * k * dt) + rng.normal(0, 2)
            i += 1
        th = ((th + 180) % 360) - 180

    # ---- keypoints
    t = np.radians(head)
    u = np.column_stack([np.cos(t), -np.sin(t)])  # image coords
    left = np.column_stack([-np.sin(t), -np.cos(t)])  # animal's left (dorsal view)
    H = pos + u * 0.15 * bl_px
    G = pos - u * 0.15 * bl_px
    tdir = np.radians(head - bend)
    T_ = G - np.column_stack([np.cos(tdir), -np.sin(tdir)]) * 0.7 * bl_px
    pts = np.stack([
        H + left * 0.08 * bl_px,  # left eye
        H - left * 0.08 * bl_px,  # right eye
        G,  # gut
        T_,  # tail end
        H - u * 0.05 * bl_px,  # melanocyte
    ], axis=1)
    pts = pts + rng.normal(0, 0.8, pts.shape)
    scores = rng.uniform(0.6, 1.0, pts.shape[:2])
    on_dark = pos[:, 0] > arena.cx
    scores[on_dark] = rng.uniform(0.25, 0.8, (on_dark.sum(), len(NODES)))
    # dropouts: short whole-frame gaps and single-node misses
    for s in rng.choice(n, size=max(1, n // 200), replace=False):
        pts[s:s + rng.integers(1, 6)] = np.nan
    miss = rng.random(pts.shape[:2]) < 0.01
    pts[miss] = np.nan
    # a few gross outliers on single nodes
    for s in rng.choice(n, size=max(1, n // 1000), replace=False):
        pts[s, rng.integers(0, len(NODES))] += rng.normal(0, 8 * bl_px, 2)
    scores[~np.isfinite(pts).all(axis=-1)] = np.nan

    pose = PoseData(pts, scores, list(NODES), fps=fps, video_path=None, frame_shape=(size, size),
                    source=f"synthetic(seed={seed})")
    bg = make_background(size, arena, assay, roi)
    return SyntheticTrial(pose, bg, arena, pos, swim, head, bl_px, prefer, arena.cx)
