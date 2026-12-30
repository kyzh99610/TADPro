"""Body length to the tail fin tip, measured on enhanced close-ups of the video.

Why: the tracked tail end sits where the dark tail muscle ends; the clear fin reaches ~25 % farther, and how
much of it the tracking covers differs between tadpoles (75-82 % of the length to the fin tip) and between backgrounds (the pale fin fades into white).

How, on up to 40 frames per zone (GvL: green and white; light/dark: the light only, the dark is not backlit),
the tadpole slow and away from the wall first, spread over the trial:
1. flat field: the frame divided by the trial's background (the median frame without the tadpole), green
   channel. The dish sits on the screen, so the tadpole is backlit: frame / background = the share of the
   screen's light the tadpole lets through, alike on white and on green;
2. close-up: the crop around the tadpole enlarged 4x (bicubic) and smoothed a little: the fin tip is 2-4 pixels
   wide in the 2.7K videos;
3. outline: the dark area joined to the gut, above 3x the crop's own noise; the fin tip = the outline point
   farthest from the gut along the outline (bent tails included). An outline that runs into the crop edge, the
   dish wall or the dark is not used.
Then body length (video) = tracked eyes -> gut + gut -> fin tip along the outline (lens bend out, mm), median of
the frames; and the same in tracked eye distances, frame by frame (a proportion: a tadpole seen larger or
smaller as a whole, e.g. nearer the camera, does not change it).

Body length in pixels (the BL of BL/s speeds), positions, zones and PI do not use any of this.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

UP = 4  # close-up enlargement
HALF_BL = 1.9  # close-up half side, in tracked body lengths (the fin reaches ~1.5 BL from the gut)
N_PER_ZONE = 40  # frames per zone in green/light; light/dark (light only) 1.5x
GAP_FRAMES = 60  # sampled frames at least this far apart
SLOW_BL_S, AWAY_BL = 1.0, 0.4  # first choice: slower than this, farther from the wall than this
MAX_SPEED_BL_S, MIN_WALL_BL, MIN_BORDER_BL, MIN_SCORE = 3.0, 0.15, 0.5, 0.7
THR_SIGMA, THR_MIN = 3.0, 0.02  # outline: darker than 3x the noise, and at least 2 % of the light held back
MIN_FRAMES = 8  # fewer measured frames: no trial value
CACHE_COLUMNS = ["frame", "zone", "speed_bl_s", "dist_wall_bl", "head_x_px", "head_y_px", "body_x_px", "body_y_px",
                 "tail_x_px", "tail_y_px", "sigma", "touch", "track_mm", "video_mm", "eyes_mm"]


def border_distance_bl(df: pd.DataFrame, roi_polygon, bl: float) -> np.ndarray:
    """Distance of the gut point from the ROI border, in body lengths (NaN where not tracked)."""
    import cv2

    poly = np.asarray(roi_polygon, np.float32).reshape(-1, 1, 2)
    pts = df[["body_x_px", "body_y_px"]].to_numpy(float)
    out = np.full(len(df), np.nan)
    ok = np.isfinite(pts).all(1)
    out[ok] = [abs(cv2.pointPolygonTest(poly, (float(x), float(y)), True)) for x, y in pts[ok]]
    return out / bl


def candidates(df: pd.DataFrame, zones, border_bl: np.ndarray) -> pd.DataFrame:
    """Frames the outline can be measured on: detected (not filled in), confident, not fast, not against the wall,
    not at the zone border, in one of `zones`."""
    need = ["valid", "raw_valid", "interpolated", "mean_score", "speed_bl_s", "dist_wall_bl", "zone", "straddle",
            "head_x_px", "body_x_px", "tail_x_px"]
    if any(c not in df for c in need):
        return df.iloc[:0]
    ok = (df.valid.fillna(False).astype(bool) & df.raw_valid.fillna(False).astype(bool)
          & ~df.interpolated.fillna(True).astype(bool) & (df.mean_score >= MIN_SCORE)
          & (df.speed_bl_s < MAX_SPEED_BL_S) & (df.dist_wall_bl > MIN_WALL_BL) & (border_bl > MIN_BORDER_BL)
          & ~df.straddle.fillna(True).astype(bool) & df.zone.astype(str).isin(list(zones))
          & df[["head_x_px", "body_x_px", "tail_x_px"]].notna().all(axis=1))
    out = df[ok].copy()
    # without the analysis's attrs: they hold the look-alikes' frame masks (arrays), and pd.concat of the picked
    # frames compares attrs, which fails on arrays ("truth value of an array is ambiguous")
    out.attrs = {}
    return out


def pick(c: pd.DataFrame, n: int, gap: int = GAP_FRAMES) -> pd.DataFrame:
    """n frames spread over the trial, at least `gap` frames apart."""
    if c.empty or n <= 0:
        return c.iloc[:0]
    idx = c.index.to_numpy()
    want = np.linspace(0, len(idx) - 1, min(len(idx), n * 3)).astype(int)
    out, last = [], -10 ** 9
    for w in want:
        if idx[w] - last >= gap:
            out.append(idx[w])
            last = idx[w]
    out = np.asarray(out)
    if len(out) > n:
        out = out[np.linspace(0, len(out) - 1, n).astype(int)]
    return c.loc[out]


def pick_tiers(c: pd.DataFrame, n: int, gap: int = GAP_FRAMES) -> pd.DataFrame:
    """n frames: slow and away from the wall first, then slow at the wall, then swimming away from it, then any."""
    slow, away = c.speed_bl_s < SLOW_BL_S, c.dist_wall_bl > AWAY_BL
    got = []
    for tier in (slow & away, slow & ~away, ~slow & away, ~slow & ~away):
        need = n - sum(len(x) for x in got)
        if need <= 0:
            break
        got.append(pick(c[tier], need, gap))
    return pd.concat(got) if got else c.iloc[:0]


def flat_field(img: np.ndarray, bg: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """1 - frame / background, green channel, in the box; NaN where the background is too dark to see through."""
    import cv2

    f = img[y0:y1, x0:x1, 1].astype(np.float32)
    b = cv2.GaussianBlur(bg[y0:y1, x0:x1, 1].astype(np.float32), (0, 0), 1.0)
    a = 1.0 - f / np.maximum(b, 1.0)
    a[b < 60] = np.nan
    return a


def geodesic_path(mask: np.ndarray, start) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shortest paths inside `mask` (8-connected) from pixel `start` (x, y): distances and predecessors of the
    mask's pixels (in np.nonzero order), and those pixels' rows and columns."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    hh, ww = mask.shape
    idx = -np.ones(mask.shape, np.int64)
    ys, xs = np.nonzero(mask)
    idx[ys, xs] = np.arange(len(ys))
    src, dst, wt = [], [], []
    for dy, dx, w in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2)), (1, -1, np.sqrt(2))):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 < hh) & (x2 >= 0) & (x2 < ww)
        ok[ok] = mask[y2[ok], x2[ok]]
        src.append(idx[ys[ok], xs[ok]])
        dst.append(idx[y2[ok], x2[ok]])
        wt.append(np.full(ok.sum(), w))
    g = coo_matrix((np.concatenate(wt), (np.concatenate(src), np.concatenate(dst))), shape=(len(ys), len(ys))).tocsr()
    d, pred = dijkstra(g, directed=False, indices=int(idx[start[1], start[0]]), return_predecessors=True)
    return d, pred, ys, xs


def smooth_length(path_xy: np.ndarray, step: float) -> float:
    """Length of a path of close-up pixels, measured on every `step`-th point (removes the 8-connected staircase)."""
    if len(path_xy) < 2:
        return 0.0
    keep = np.unique(np.r_[np.arange(0, len(path_xy), max(1, int(step))), len(path_xy) - 1])
    q = path_xy[keep]
    return float(np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1)))


def outline(img: np.ndarray, bg: np.ndarray, arena, head, gut, tail, bl: float) -> dict:
    """The tadpole's outline around the tracked eyes (midpoint), gut and tail end of one frame.
    Returns {} if it cannot be measured, else sigma (the crop's noise), touch (the outline runs into the crop
    edge, the dish wall or the dark) and along: the path gut -> fin tip along the outline (video pixels) or None."""
    import cv2

    h, b, tl = (np.asarray(p, float) for p in (head, gut, tail))
    half = int(np.ceil(HALF_BL * bl))
    x0, y0 = int(b[0]) - half, int(b[1]) - half
    x1, y1 = x0 + 2 * half, y0 + 2 * half
    H, W = img.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return {}
    a = flat_field(img, bg, x0, y0, x1, y1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dish = np.hypot(xx - arena.cx, yy - arena.cy) < arena.r - 2
    seen = dish & np.isfinite(a)  # inside the dish and backlit (not the dark zone of light/dark)
    if not seen[int(b[1]) - y0, int(b[0]) - x0]:
        return {}
    a = np.where(seen, np.nan_to_num(a, nan=0.0), 0.0)
    # noise: the dish in the crop away from the tracked body (farther than 0.75 BL from its points)
    far = seen.copy()
    for p in (h, b, tl, (b + tl) / 2):
        far &= np.hypot(xx - p[0], yy - p[1]) > 0.75 * bl
    if far.sum() < 200:
        return {}
    bgv = a[far]
    med = float(np.median(bgv))
    sig = float(1.4826 * np.median(np.abs(bgv - med)))
    # close-up: 4x bicubic, smoothed
    up = cv2.resize(np.where(seen, a - med, 0.0).astype(np.float32), None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
    up = cv2.GaussianBlur(up, (0, 0), 0.6 * UP)
    sig_up = sig * 0.55  # the smoothing lowers the pixel noise to about 0.55x
    # where the outline cannot be followed: outside the dish, the dark zone, the crop edge (+-2 px)
    unseen = cv2.resize((~seen).astype(np.uint8), (up.shape[1], up.shape[0]), interpolation=cv2.INTER_NEAREST)
    unseen[0, :] = unseen[-1, :] = unseen[:, 0] = unseen[:, -1] = 1
    unseen = cv2.dilate(unseen, np.ones((4 * UP + 1, 4 * UP + 1), np.uint8)).astype(bool)

    def to_up(p):
        return (np.asarray(p, float) - [x0, y0]) * UP + (UP - 1) / 2

    def to_px(q):
        return (np.asarray(q, float) - (UP - 1) / 2) / UP + [x0, y0]

    bu, tu = to_up(b), to_up(tl)
    gi = (int(round(bu[0])), int(round(bu[1])))
    u = (tu - bu) / max(np.linalg.norm(tu - bu), 1e-6)
    out = {"sigma": sig, "touch": True, "along": None}
    m = (up > max(THR_SIGMA * sig_up, THR_MIN)).astype(np.uint8)
    _, lab = cv2.connectedComponents(m, connectivity=8)
    g = lab[gi[1], gi[0]]
    if g == 0:  # the gut point not on the dark area: the area nearest to it
        r0 = int(0.1 * bl * UP)
        sub = lab[max(0, gi[1] - r0):gi[1] + r0, max(0, gi[0] - r0):gi[0] + r0]
        vals = sub[sub > 0]
        if not len(vals):
            return out
        g = np.bincount(vals).argmax()
    comp = lab == g
    ys, xs = np.nonzero(comp)
    out["touch"] = bool(unseen[ys, xs].any())
    v = np.column_stack([xs, ys]).astype(float) - bu
    dist = np.hypot(v[:, 0], v[:, 1])
    start = gi if comp[gi[1], gi[0]] else (int(xs[np.argmin(dist)]), int(ys[np.argmin(dist)]))
    d, pred, ys2, xs2 = geodesic_path(comp, start)
    fin = np.isfinite(d)
    far_i = int(np.argmax(np.where(fin, d, -1))) if fin.sum() > 10 else -1
    if far_i >= 0 and (np.array([xs2[far_i], ys2[far_i]], float) - bu) @ u > 0:  # on the tail side
        path = [far_i]
        while pred[path[-1]] >= 0:
            path.append(int(pred[path[-1]]))
        out["along"] = to_px(np.column_stack([xs2[path], ys2[path]])[::-1])  # gut -> fin tip
    return out


def _lens(k: float, frame_shape):
    from .morphology import undistort

    return lambda p: undistort(np.asarray(p, float), k, frame_shape)


def measure_frames(video, bg: np.ndarray, layout, df: pd.DataFrame, offset: int, bl: float, k: float,
                   frame_shape, ppm: float, eyes: np.ndarray | None = None, log=None) -> pd.DataFrame:
    """Sample the frames (pick_tiers) and measure each: one row per measured frame (CACHE_COLUMNS).
    df: the trial's frames table (frame i = video frame offset + i); eyes: (n_video_frames, 2, 2) tracked eye
    positions (first detection) or None; ppm: pixels per mm with the lens bend out."""
    from .io import FrameSeeker

    names = [z.name for z in layout.zones]
    zones = ["green", "light"] if "green" in names else (["light"] if "light" in names else [])
    if not zones or not bl or not ppm:
        return pd.DataFrame(columns=CACHE_COLUMNS)
    roi = next(z for z in layout.zones if z.name == layout.roi_zone())
    border = pd.Series(border_distance_bl(df, roi.polygon, bl), index=df.index)
    und = _lens(k, frame_shape)
    rows = []
    fs = FrameSeeker(video)
    try:
        for z in zones:
            n = N_PER_ZONE if len(zones) > 1 else int(1.5 * N_PER_ZONE)
            c = candidates(df, [z], border.to_numpy())
            for i, r in pick_tiers(c, n).iterrows():
                img = fs.read(offset + int(i))
                if img is None:
                    continue
                h, b, tl = ((r[f"{p}_x_px"], r[f"{p}_y_px"]) for p in ("head", "body", "tail"))
                o = outline(img, bg, layout.arena, h, b, tl, bl)
                if not o:
                    continue
                hbt = und([h, b, tl])
                hb = np.linalg.norm(hbt[0] - hbt[1])
                row = {"frame": int(i), "zone": z, "speed_bl_s": r.speed_bl_s, "dist_wall_bl": r.dist_wall_bl,
                       "head_x_px": h[0], "head_y_px": h[1], "body_x_px": b[0], "body_y_px": b[1],
                       "tail_x_px": tl[0], "tail_y_px": tl[1], "sigma": o["sigma"], "touch": o["touch"],
                       "track_mm": (hb + np.linalg.norm(hbt[1] - hbt[2])) / ppm, "video_mm": np.nan,
                       "eyes_mm": np.nan}
                if o["along"] is not None:
                    row["video_mm"] = (hb + smooth_length(und(o["along"]), 0.08 * bl * UP)) / ppm
                vf = offset + int(i)
                if eyes is not None and vf < len(eyes):
                    le, re_ = eyes[vf]
                    mid = (le + re_) / 2
                    if np.isfinite(mid).all() and np.hypot(*(mid - np.asarray(h, float))) < 0.05 * bl:
                        e = und([le, re_])
                        row["eyes_mm"] = np.linalg.norm(e[0] - e[1]) / ppm
                rows.append(row)
    finally:
        fs.release()
    return pd.DataFrame(rows, columns=CACHE_COLUMNS)


def trial_values(rows: pd.DataFrame) -> dict:
    """body_length_video_mm (median of the frames), body_length_video_eye_ratio (median of video length / tracked
    eye distance, frame by frame) and how many frames they are from."""
    out = {"body_length_video_mm": np.nan, "body_length_video_eye_ratio": np.nan, "qc_size_video_frames": 0}
    if rows is None or not len(rows):
        return out
    ok = rows[~rows.touch.astype(bool) & rows.video_mm.notna()]
    out["qc_size_video_frames"] = int(len(ok))
    if len(ok) >= MIN_FRAMES:
        out["body_length_video_mm"] = float(ok.video_mm.median())
        r = (ok.video_mm / ok.eyes_mm).dropna()
        if len(r) >= MIN_FRAMES:
            out["body_length_video_eye_ratio"] = float(r.median())
    return out


def cached(path: Path, df: pd.DataFrame, tol_px: float = 0.05, ppm: float | None = None,
           k: float | None = None, frame_shape=None) -> pd.DataFrame | None:
    """The rows saved by an earlier analysis, if its frames still have the same tracked points and (given ppm, the
    pixels per mm, and k, the lens bend) were measured in the same scale; else None. An empty list is not used again:
    it is the result of a video that could not be read just then."""
    if not path.exists():
        return None
    try:
        rows = pd.read_csv(path)
    except (pd.errors.EmptyDataError, OSError):
        return None
    if list(rows.columns) != CACHE_COLUMNS:
        return None
    if not len(rows):
        return None
    if ppm and frame_shape is not None:  # the dish circle may have been fitted again since
        und = _lens(k or 0.0, frame_shape)
        h, b, t = (und(rows[[f"{p}_x_px", f"{p}_y_px"]].to_numpy(float)) for p in ("head", "body", "tail"))
        mm = (np.linalg.norm(h - b, axis=1) + np.linalg.norm(b - t, axis=1)) / ppm
        if not np.allclose(mm, rows["track_mm"].to_numpy(float), rtol=2e-3, atol=1e-3, equal_nan=True):
            return None
    fr = rows.frame.astype(int).to_numpy()
    if fr.max() >= len(df):
        return None
    cols = ["head_x_px", "head_y_px", "body_x_px", "body_y_px", "tail_x_px", "tail_y_px"]
    now = df.iloc[fr][cols].to_numpy(float)
    if not np.allclose(now, rows[cols].to_numpy(float), atol=tol_px, equal_nan=False):
        return None
    return rows
