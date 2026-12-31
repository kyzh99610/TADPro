"""Is the recording itself sound? One picture per second of the trial is looked at (keyframes.py), without the model.

  stuck    the camera wrote the same picture again (frozen.py finds a picture that stays stuck; this one also finds
           a camera that hung for some seconds and came back)
  dish     the dish slid on the screen, or the camera was knocked: the outline and the ROI no longer fit from then on
  screen   the light or the color of the ROI or of the rest changed: the tadpole was shown something else
"""
from __future__ import annotations

import numpy as np

WIDTH = 480
STILL = 0.05  # mean gray change of the picture in a second: stuck 0.000-0.003, live 0.5 or more
STILL_SQUARE = 0.5  # ... and the largest change of any 8 x 8 square


def changes(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(mean change, largest change of a square) of each picture against the one before (the first: NaN)."""
    mean, square = np.full(len(y), np.nan), np.full(len(y), np.nan)
    h, w = y.shape[1] // 8 * 8, y.shape[2] // 8 * 8
    for i in range(1, len(y)):
        d = np.abs(y[i].astype(np.int16) - y[i - 1])
        mean[i] = d.mean()
        square[i] = d[:h, :w].reshape(h // 8, 8, w // 8, 8).mean((1, 3)).max()
    return mean, square


def masks(layout, scale: float, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Where the dish wall, the ROI's border, the ROI and the rest lie in a picture `scale` times the video's size."""
    from .arena import internal_edges

    a, roi = layout.arena, layout.roi_zone()
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(float)
    xy = np.stack([(xx.ravel() + 0.5) / scale - 0.5, (yy.ravel() + 0.5) / scale - 0.5], 1)
    d = a.radial_distance(xy) / a.r
    out = {"wall": (d > 0.93) & (d < 1.12)}
    if roi:
        z = next(z for z in layout.zones if z.name == roi)
        p, q = internal_edges(z, a)
        near = np.full(len(xy), np.inf)
        for s, e in zip(p, q):
            v = e - s
            n = float(v @ v)
            if n > 0:
                k = np.clip(((xy - s) @ v) / n, 0, 1)
                near = np.minimum(near, np.linalg.norm(xy - (s + k[:, None] * v), axis=1))
        line = near * scale
        out["border"] = (line < 4) & (d < 0.88)
        out["wall"] &= line > 10
        zone = layout.assign(xy)
        inside = (d < 0.85) & (line > 8)
        out["roi"], out["rest"] = inside & (zone == roi), inside & (zone != roi) & (zone != "")
    return {k: v.reshape(shape) for k, v in out.items()}


FAR = 6  # the rough search goes this many pixels of the quarter-size picture each way (24 of 480: about 8 mm)


def rough_shift(ref: np.ndarray, im: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The move to the nearest 4 pixels, by trying them all on pictures a quarter the size: the fit in shift() finds
    its way only from about a wall's width away (a dish pushed by 3 mm came out as 0.5 mm in a test)."""
    import cv2

    size = (ref.shape[1] // 4, ref.shape[0] // 4)
    a, b = (cv2.resize(p, size, interpolation=cv2.INTER_AREA) for p in (ref, im))
    m = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.3
    m[:FAR], m[-FAR:], m[:, :FAR], m[:, -FAR:] = False, False, False, False
    yy, xx = np.nonzero(m)
    if len(yy) < 20:
        return np.zeros(2)
    best, move = np.inf, np.zeros(2)
    for dy in range(-FAR, FAR + 1):
        for dx in range(-FAR, FAR + 1):
            d = b[yy + dy, xx + dx] - a[yy, xx]
            cost = np.abs(d - np.median(d)).mean() + 1e-4 * np.hypot(dx, dy)
            if cost < best:
                best, move = cost, np.array([4.0 * dx, 4.0 * dy])
    return move


def shift(ref: np.ndarray, im: np.ndarray, mask: np.ndarray, turns: int = 6) -> tuple[float, float, float]:
    """How far (x, y in pixels) what lies under the mask moved from ref to im, and how sure in the worst direction
    (its standard error, pixels). Pixels that do not follow the move (the tadpole, a reflection) count little."""
    import cv2

    gx, gy = cv2.Sobel(ref, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(ref, cv2.CV_32F, 0, 1, ksize=3) / 8
    a = np.stack([gx[mask], gy[mask], np.ones(int(mask.sum()), np.float32), ref[mask]], 1).astype(float)
    move, err = rough_shift(ref, im, mask), np.inf
    for _ in range(turns):
        m = np.array([[1, 0, move[0]], [0, 1, move[1]]], np.float32)
        back = cv2.warpAffine(im, m, (im.shape[1], im.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
        b = (ref - back)[mask].astype(float)
        w = np.ones(len(b))
        for _ in range(4):
            aw = a * w[:, None]
            g = aw.T @ a + np.diag([1e-6, 1e-6, 1e-6, 1e-3])
            x = np.linalg.solve(g, aw.T @ b)
            r = b - a @ x
            s = 1.4826 * np.median(np.abs(r - np.median(r))) + 0.3
            w = 1 / (1 + (r / (2 * s)) ** 2)
        move = move + x[:2]
        err = s * float(np.sqrt(np.max(np.linalg.eigvalsh(np.linalg.inv(g)[:2, :2]))))
        if np.abs(x[:2]).max() < 0.01 or np.abs(move).max() > 40:
            break
    return float(move[0]), float(move[1]), err


DARK = 0.08  # a pixel this much darker (share of the empty dish's brightness) is part of a shape
BLOCK = 8
REACH = 1.15  # of the dish's radius: the camera sees a tadpole at the far wall a little outside the fitted circle
WITHIN = 1.0  # ... but on a light or green dish a second shape is looked for up to here only: water creeps along the rim
#               and darkens it
WITHIN_LOST = 1.06  # ... and up to here in a light quarter, or when the model has no tadpole: it rests at the wall
AMOUNT = 0.01  # the least darkness of a tadpole, per body length squared (in the pictures' pixels)


def empty_dish(level: np.ndarray, track: np.ndarray, bl: float, visible: np.ndarray, gone: np.ndarray | None = None,
               most: int = 120) -> np.ndarray:
    """The dish without the tadpole: each square's usual brightness while the track was elsewhere. A tadpole that rests
    long does not become part of it, and a mark that the track sat on does (it is there without the tadpole too).
    gone: seconds the tadpole was where it cannot be seen (in the dark); they count as elsewhere for a square that the
    track hardly ever left. With none of those either, the brightest the square ever was: a tadpole that rests there
    all the time still moves a little and shows the dish under it, a mark never does."""
    n, h, w = level.shape
    out = np.zeros((h, w), np.float32)
    far = bl * 1.5 + BLOCK
    known = np.isfinite(track).all(1)
    every = np.arange(0, n, max(1, n // most))
    for y in range(0, h, BLOCK):
        for x in range(0, w, BLOCK):
            part = np.s_[y:y + BLOCK, x:x + BLOCK]
            if not visible[part].any():
                continue
            away = np.flatnonzero(known & (np.hypot(track[:, 0] - x - BLOCK / 2, track[:, 1] - y - BLOCK / 2) > far))
            usual = 60
            if len(away) < 20:
                away = np.union1d(away, np.flatnonzero(gone & ~known)) if gone is not None else away
                if len(away) < 5:
                    away, usual = every, 95
            out[part] = np.percentile(level[(away[::max(1, len(away) // most)], *part)], usual, axis=0)
    return out


LONGEST = 0.45  # a tadpole's dark shape is compact: its spread along its length (standard deviation, body lengths)
THINNEST = 0.3  # ... and across it, as a share of that; the rim's thin edges are longer or thinner than this


def compact(lab: np.ndarray, d: np.ndarray, count: int, bl: float) -> np.ndarray:
    """Which of the labeled shapes are as compact as a tadpole (98 % of the tadpoles measured, 1 of 3 rim edges)?"""
    yy, xx = np.nonzero(lab)
    k, w = lab[yy, xx], d[yy, xx].astype(float)
    m = np.maximum(np.bincount(k, w, count), 1e-9)
    mx, my = np.bincount(k, w * xx, count) / m, np.bincount(k, w * yy, count) / m
    a = np.bincount(k, w * (xx - mx[k]) ** 2, count) / m
    c = np.bincount(k, w * (yy - my[k]) ** 2, count) / m
    b = np.bincount(k, w * (xx - mx[k]) * (yy - my[k]), count) / m
    mid, half = (a + c) / 2, np.sqrt(((a - c) / 2) ** 2 + b ** 2)
    long, short = np.sqrt(mid + half), np.sqrt(np.maximum(mid - half, 0))
    return (long < LONGEST * bl) & (short > THINNEST * long)


FIXED_N = 4  # a shape at one place in this many pictures, while the model surely has the tadpole elsewhere ...
FIXED_SWAM_BL = 3.0  # ... and that one swims about this far: something on the dish (a drying water film on the rim)
FIXED_BL = 0.4  # "at one place"
RIM = 0.9  # of the dish's radius: only out here; a still bubble on the floor of the dish is worth a look


def fixed_things(at: np.ndarray, second: np.ndarray, track: np.ndarray, bl: float) -> np.ndarray:
    """Which places (at: n x 2, seen in the pictures `second` while the track was sure to be elsewhere) hold a thing that
    stays put while the tadpole swims about? Returns those places (k x 2)."""
    from scipy.spatial import cKDTree

    left, out = np.ones(len(at), bool), []
    near = [np.array(k) for k in cKDTree(at).query_ball_point(at, FIXED_BL * bl)] if len(at) >= FIXED_N else []
    for k in np.argsort([-len(k) for k in near], kind="stable"):  # the busiest place first
        here = near[k][left[near[k]]]
        s = np.unique(second[here])
        if len(s) < FIXED_N:
            continue
        if np.hypot(*np.ptp(track[s], axis=0)) >= FIXED_SWAM_BL * bl:
            out.append(np.median(at[here], axis=0))
        left[here] = False
    return np.array(out).reshape(-1, 2)


def second_look(y: np.ndarray, layout, scale: float, track: np.ndarray, sure: np.ndarray, bl: float,
                hidden: str | None = None, gone: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Without the model: is a dark shape of the tadpole's size where the track says, and is one anywhere else?
    y: pictures; track: the tadpole's middle in them (NaN = not seen); sure: seconds the model was confident; bl: the
    body length, all in the pictures' pixels; gone: seconds in the dark (empty_dish). Amounts are in tadpoles (1 = as dark and large as this one usually is):
    here (under the track, within 0.8 BL), other (the largest shape 1.5 BL or more from it that is not a fixed thing on
    the rim), other_x, other_y."""
    import cv2

    h, w = y.shape[1:]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    xy = np.stack([(xx.ravel() + 0.5) / scale - 0.5, (yy.ravel() + 0.5) / scale - 0.5], 1)
    zone = layout.assign(xy).reshape(h, w)
    inside = (layout.arena.radial_distance(xy) / layout.arena.r).reshape(h, w) < REACH
    visible = inside & (zone != "") & (zone != (hidden or ""))
    out = (layout.arena.radial_distance(xy) / layout.arena.r).reshape(h, w)
    near, wide = visible & (out < WITHIN), visible & (out < WITHIN_LOST)
    n = len(y)
    here, other, ox, oy = np.zeros(n), np.zeros(n), np.full(n, np.nan), np.full(n, np.nan)
    if not visible.any():
        return {"here": here, "other": other, "other_x": ox, "other_y": oy, "usual": np.nan}
    bright = np.median(y[:, visible][:, ::7], axis=1).astype(np.float32)
    level = y * (np.median(bright) / np.maximum(bright, 1))[:, None, None]
    empty = np.maximum(empty_dish(level, track, bl, visible, gone), 20)
    shapes = []
    for i in range(n):
        d = cv2.GaussianBlur(np.where(visible, np.clip(1 - level[i] / empty, 0, 1), 0).astype(np.float32), (3, 3), 0)
        dark = d > DARK
        d[~dark] = 0
        seen = np.isfinite(track[i]).all()
        if seen:
            r = np.hypot(xx - track[i, 0], yy - track[i, 1])
            here[i] = d[r < 0.8 * bl].sum()
        searched = near if seen and not hidden else wide
        count, lab, _, mid = cv2.connectedComponentsWithStats((dark & searched).astype(np.uint8), connectivity=8)
        if count > 1:
            mass = np.bincount(lab.ravel(), d.ravel(), count)
            mass[0] = 0
            mass[~compact(lab, d, count, bl)] = 0
            if seen:
                mass[np.hypot(mid[:, 0] - track[i, 0], mid[:, 1] - track[i, 1]) < 1.5 * bl] = 0
                mass[np.unique(lab[r < 0.5 * bl])] = 0
            shapes += [(i, mass[k], *mid[k]) for k in np.argsort(-mass)[:4] if mass[k] > 0]
    ok = np.isfinite(track).all(1) & sure
    usual = float(np.median(here[ok])) if ok.sum() >= 5 else np.nan
    # a track that sat on a mark for most of the trial has little under it: no less than the smallest tadpole's
    # darkness for this body length counts as "a tadpole" (AMOUNT)
    unit = max(usual if np.isfinite(usual) else 0.0, AMOUNT * bl * bl)
    if shapes:
        q = np.array(shapes, float)
        q = q[q[:, 1] >= SHAPE[0] * unit]
        i = q[:, 0].astype(int)
        there = q[:, 2:]
        rim = out[there[:, 1].astype(int).clip(0, h - 1), there[:, 0].astype(int).clip(0, w - 1)] > RIM
        for spot in fixed_things(there[ok[i] & rim], i[ok[i] & rim], track, bl):
            keep = np.hypot(*(there - spot).T) >= 1.5 * FIXED_BL * bl
            q, there = q[keep], there[keep]
        for i, m, a, b in q[::-1]:  # the largest last
            other[int(i)], ox[int(i)], oy[int(i)] = m / unit, a, b
    return {"here": here / unit, "other": other, "other_x": ox, "other_y": oy, "usual": usual}


SHIFT_MM = 1.5  # the dish or the camera moved: more than this for MOVED_S or longer (still dishes: 0.3 mm or less)
MOVED_S = 20.0
SHIFT_SURE_MM = 0.2  # a shift measured less surely than this is not reported
LIGHT_CHANGE = 0.10  # the brightness of the ROI or of the rest changed by this share of what it was
COLOR_CHANGE = 6.0  # ... or its color by this much (Cb, Cr: 0-255)
EVERY = 5  # the shift is measured in every fifth picture (about every 5 s)
WRONG = 0.3  # less than this share of a tadpole under the track: it is not on the tadpole
SHAPE = (0.5, 3.0)  # a second shape between these many tadpoles could be the tadpole


class Pictures:
    """One picture per second of a trial: y (n x h x w, gray), color (n x h x w x 2: Cb, Cr) or None, frame (the
    video's frame numbers, all pieces counted on), scale (their size over the video's)."""

    def __init__(self, y, color, frame, scale):
        self.y, self.color, self.frame, self.scale = y, color, np.asarray(frame, int), float(scale)
        self.mean, self.square = changes(y)

    def stuck(self) -> list[tuple[int, int]]:
        """[(first, last picture of the same image), ...]"""
        same = (self.mean < STILL) & (self.square < STILL_SQUARE)
        out, i = [], 1
        while i < len(same):
            if same[i]:
                j = i
                while j + 1 < len(same) and same[j + 1]:
                    j += 1
                out.append((i - 1, j))
                i = j
            i += 1
        return out


def pictures(parts: list[tuple], first: int, last: int, read=None, fps: float | None = None) -> Pictures | None:
    """The pictures between frames first and last (both included) of a recording in one or more pieces [(video, number
    of frames), ...]. Videos without a usable index (not from a camera) are read with read(i), one frame per second."""
    from . import keyframes

    ys, cs, fr, start, width = [], [], [], 0, 0
    for video, n in parts:
        a, b = max(first - start, 0), min(last - start, n - 1)
        if a <= b:
            ix = keyframes.index(video)
            got = keyframes.read(video, frames=(a, b), width=WIDTH, ix=ix) if ix else None
            if got is None:
                ys = []
                break
            im, _, f = got
            ys.append(im[..., 0].copy())
            cs.append(im[..., 1:].copy())
            fr.append(f + start)
            width = ix["width"] if ix["turns"] % 2 == 0 else ix["height"]
        start += n
    if ys:
        y = np.concatenate(ys)
        return Pictures(y, np.concatenate(cs), np.concatenate(fr), y.shape[2] / width)
    if read is None or not fps:
        return None
    import cv2

    rows, at = [], []
    for i in range(first, last + 1, max(1, int(round(fps)))):
        im = read(i)
        if im is None:
            continue
        width = im.shape[1]
        w = min(WIDTH, width)
        rows.append(im if w == width else cv2.resize(im, (w, int(round(im.shape[0] * w / width))),
                                                     interpolation=cv2.INTER_AREA))
        at.append(i)
    return Pictures(np.stack(rows), None, at, rows[0].shape[1] / width) if len(rows) > 1 else None


def not_filmed(p: Pictures, read, last: int, fps: float) -> list[tuple[int, int, bool]]:
    """[(first frame of the stuck picture, first frame of the live one after it, does it last to the end?), ...]. The
    moments are found by halving between two of the pictures, with read(i) = frame i as a gray image."""
    from .frozen import MIN_S, same

    def edge(live: int, still: int, image) -> int:
        """The frame nearest to `live` that still shows the image; live and still may lie either way round."""
        while abs(still - live) > 1:
            mid = (live + still) // 2
            if same(read(mid), image):
                still = mid
            else:
                live = mid
        return still

    out = []
    for i, j in p.stuck():
        image = read(int(p.frame[j]))
        if image is None:
            continue
        a = edge(int(p.frame[i - 1]), int(p.frame[i]), image) if i else int(p.frame[0])
        if j + 1 < len(p.frame):
            b = edge(int(p.frame[j + 1]), int(p.frame[j]), image)
        else:
            b = last if same(read(last), image) else edge(last, int(p.frame[j]), image)
        end = last - b < MIN_S * fps
        out.append((a, last + 1 if end else b + 1, end))
    return out


def camera_faults(video, end_s: float = 960.0) -> tuple[float | None, list[tuple[float, float]]]:
    """For a new recording (the Join page), from its start to end_s (16:00, where a trial ends): (the time s at which
    its picture froze for good, or None; [(time s, for how many s), ...] where the camera hung and came back). About 15 s
    for a GoPro recording: told at once, while the tadpole may still be tested again. Never raises."""
    from .frozen import froze_at
    from .io import frame_times
    from .lookalike import frame_reader
    from .videofind import _frame_count

    try:
        n = _frame_count(video)
        times = frame_times(video)
        if not n or times is None or len(times) < 2:
            return None, []
        fps = (len(times) - 1) / float(times[-1] - times[0])
        last = min(n, len(times), int(np.searchsorted(times, end_s))) - 1
        read = frame_reader([(video, n)])
        p = pictures([(video, n)], 0, last)
        if p is None:  # no index: one frame every 30 s, so only a long freeze is found
            found = froze_at(read, 0, last, fps)
            gone = [] if found is None else [(found[0], found[1] + 1, last - found[1] < 5 * fps)]
        else:
            gone = not_filmed(p, read, last, fps)
        since = next((float(times[a]) for a, _, end in gone if end), None)
        return since, [(float(times[a]), (b - a) / fps) for a, b, end in gone if not end]
    except Exception:  # noqa: BLE001 - an extra check: it never stops the joining
        return None, []


def moves(p: Pictures, layout, skip: np.ndarray) -> dict:
    """Did the dish slide on the screen or the camera move, against the trial's first 20 pictures? {mm: the farthest
    it stayed for MOVED_S, from: the picture since when it was more than SHIFT_MM off (None = never), sure, every,
    path}. The wall and the ROI's border are followed apart: the surer one counts."""
    ppm = layout.arena.px_per_mm
    good = np.flatnonzero(~skip)
    if not ppm or len(good) < 40:
        return {"mm": np.nan, "from": None}
    ref = np.median(p.y[good[:20]], 0).astype(np.float32)
    parts = [m for k, m in masks(layout, p.scale, p.y.shape[1:]).items() if k in ("wall", "border") and m.sum() > 50]
    at = good[::EVERY]
    rows = np.full((len(at), 2), np.nan)
    for r, i in enumerate(at):
        im = p.y[i].astype(np.float32)
        x, y, e = min((shift(ref, im, m) for m in parts), key=lambda s: s[2], default=(np.nan, np.nan, np.inf))
        if e / p.scale / ppm <= SHIFT_SURE_MM:
            rows[r] = x, y
    off = np.hypot(rows[:, 0], rows[:, 1]) / p.scale / ppm
    n = max(1, int(round(MOVED_S / EVERY)))
    if np.isfinite(off).sum() < n:
        return {"mm": np.nan, "from": None}
    # what it reached AND kept for n measurements in a row: a hand or a reflection passing by does not count
    held = np.array([np.nanmin(off[k:k + n]) if np.isfinite(off[k:k + n]).any() else 0.0
                     for k in range(max(1, len(off) - n + 1))])
    k = int(np.argmax(held > SHIFT_MM)) if (held > SHIFT_MM).any() else None
    return {"mm": float(held.max()), "from": None if k is None else int(at[k])}


FOLLOW_MM = 1.0  # a move of at least this much is followed (still dishes: 0.4 mm or less)


def camera_path(p: Pictures, layout, bg: np.ndarray, skip: np.ndarray) -> np.ndarray | None:
    """How far the dish lies from its place in the background picture (which the outline was drawn on), at each of the
    pictures: (n, 2) in the video's pixels, smooth; None if it never moved by FOLLOW_MM or it cannot be measured surely.
    For example a camera that sinks in its mount during the trial."""
    import cv2

    ppm = layout.arena.px_per_mm
    good = np.flatnonzero(~skip)
    if not ppm or len(good) < 40:
        return None
    h, w = p.y.shape[1:]
    gray = bg if bg.ndim == 2 else cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    flat = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    ref = np.median(p.y[good[:20]], 0).astype(np.float32)
    parts = [m for k, m in masks(layout, p.scale, (h, w)).items() if k in ("wall", "border") and m.sum() > 50]
    if not parts:
        return None
    at, rows, start = good[::EVERY], [], []
    for r, i in enumerate(at):
        im = p.y[i].astype(np.float32)
        s = min((shift(ref, im, m) for m in parts), key=lambda s: s[2])
        rows.append(s if s[2] / p.scale / ppm <= SHIFT_SURE_MM else (np.nan, np.nan, np.nan))
        if r % 6 == 0:  # the way from the background to the first pictures: measured many times, one number
            s0 = min((shift(flat, im, m) for m in parts), key=lambda s: s[2])
            start.append((s0[0] - rows[-1][0], s0[1] - rows[-1][1]))
    path = np.array(rows, float)[:, :2]
    ok = np.isfinite(path).all(1)
    if ok.sum() < 0.8 * len(path) or len(path) < 8:
        return None
    n = np.arange(len(path))
    path = np.column_stack([np.interp(n, n[ok], path[ok, k]) for k in (0, 1)])
    # medians of 5 (25 s): a hand or a reflection for a moment is not a move
    wide = np.pad(path, ((2, 2), (0, 0)), mode="edge")
    path = np.median(np.stack([wide[k:k + len(path)] for k in range(5)]), axis=0) + np.nanmedian(np.array(start), axis=0)
    if np.hypot(*(path - np.median(path, axis=0)).T).max() / p.scale / ppm < FOLLOW_MM:
        return None
    return np.column_stack([np.interp(p.frame, p.frame[at], path[:, k]) for k in (0, 1)]) / p.scale


def steady(p: Pictures, path: np.ndarray) -> Pictures:
    """The pictures with the camera's movement taken out (path: camera_path)."""
    import cv2

    def back(im, move):
        m = np.array([[1, 0, move[0]], [0, 1, move[1]]], np.float32)
        return cv2.warpAffine(im, m, (im.shape[1], im.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    q = Pictures.__new__(Pictures)
    q.y = np.stack([back(im, s) for im, s in zip(p.y, path * p.scale)])
    q.color = None if p.color is None else np.stack([back(im, s) for im, s in zip(p.color, path * p.scale)])
    q.frame, q.scale, q.mean, q.square = p.frame, p.scale, p.mean, p.square  # stuck pictures: as filmed
    return q


def steady_reader(read, frames: np.ndarray, path: np.ndarray):
    """read(i) with the camera's movement taken out."""
    import cv2

    def one(i: int):
        im = read(i)
        x, y = (float(np.interp(i, frames, path[:, k])) for k in (0, 1))
        if im is None or np.hypot(x, y) < 0.25:
            return im
        m = np.array([[1, 0, x], [0, 1, y]], np.float32)
        return cv2.warpAffine(im, m, (im.shape[1], im.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
    return one


def screen(p: Pictures, layout, skip: np.ndarray) -> dict:
    """Did the light or the color of the ROI or of the rest change? {light: largest lasting change of brightness (a
    share), color: ... of Cb or Cr, from: the picture since when it was too large (None = never), where}"""
    m = masks(layout, p.scale, p.y.shape[1:])
    good = np.flatnonzero(~skip)
    out = {"light": np.nan, "color": np.nan, "from": None, "where": ""}
    if len(good) < 40:
        return out
    n = int(MOVED_S)
    for name in ("roi", "rest"):
        if name not in m or not m[name].any():
            continue
        bright = np.median(p.y[good][:, m[name]][:, ::3], axis=1).astype(float)
        base = np.median(bright[:20])
        off = [np.abs(bright - base) / max(base, 20.0)]
        if p.color is not None:
            c = np.median(p.color[good][:, m[name]][:, ::3], axis=1).astype(float)
            off.append(np.abs(c - np.median(c[:20], 0)).max(1))
        for key, o, limit in zip(("light", "color"), off, (LIGHT_CHANGE, COLOR_CHANGE)):
            held = np.array([o[k:k + n].min() for k in range(max(1, len(o) - n + 1))])
            out[key] = float(np.nanmax([out[key], held.max()]))
            if (held > limit).any():
                k = int(good[int(np.argmax(held > limit))])
                if out["from"] is None or k < out["from"]:
                    out["from"], out["where"] = k, name
    return out


def stretches(bad: np.ndarray, frame: np.ndarray, fps: float, join_s: float = 3.0) -> list[tuple[int, int, int]]:
    """Seconds marked bad as [(first frame, last frame, number of seconds), ...], joined over join_s or less."""
    out: list[list[int]] = []
    for i in np.flatnonzero(bad):
        a = int(frame[i])
        if out and a - out[-1][1] <= join_s * fps:
            out[-1][1], out[-1][2] = a, out[-1][2] + 1
        else:
            out.append([a, a, 1])
    return [tuple(x) for x in out]


def track_check(p: Pictures, layout, frames, offset: int, bl: float, hidden: str | None, skip: np.ndarray):
    """The track against the pictures, second by second (a table; None if there is nothing to compare):
      seen       the model has the tadpole here (away from the border to an area that cannot be seen into)
      wrong      ... but no shape of its darkness is there: the track is not on the tadpole
      two        ... and a second shape like a tadpole is somewhere else: one of them is not the tadpole
      missed     the model has nothing, a tadpole-like shape is in view, and the time was counted in another zone"""
    import pandas as pd

    from .arena import nearest_border, stimulus_borders

    row = p.frame - offset
    ok = (row >= 0) & (row < len(frames)) & ~skip
    if not ok.any() or not np.isfinite(bl):
        return None
    g = frames.iloc[row[ok]]
    head, body = (g[[f"{k}_x_px", f"{k}_y_px"]].to_numpy(float) for k in ("head", "body"))
    mid = np.where(np.isfinite(body) & np.isfinite(head), (head + body) / 2, np.where(np.isfinite(head), head, body))
    model = g["raw_valid"].to_numpy(bool) & ~g["interpolated"].to_numpy(bool)
    filled = g["video_fill"].to_numpy(bool) if "video_fill" in g else np.zeros(len(g), bool)
    mid[~(model | filled)] = np.nan
    model &= np.isfinite(mid).all(1)
    zone = g["zone"].to_numpy(dtype=object).astype(str)
    r = second_look(p.y[ok], layout, p.scale, mid * p.scale, model & (g["mean_score"].to_numpy(float) > 0.8),
                    bl * p.scale, hidden, zone == hidden if hidden else None)
    at = np.column_stack([r["other_x"], r["other_y"]]) / p.scale
    far, far_shape = np.ones(len(g), bool), np.ones(len(g), bool)
    if hidden:
        roi = next((z for z in layout.zones if z.name == layout.roi_zone()), None)
        borders = stimulus_borders(roi, layout.arena) if roi is not None else []
        far = ~(nearest_border(mid, borders)[1] < bl)
        far_shape = nearest_border(at, borders)[1] > bl
    shape = (r["other"] >= SHAPE[0]) & (r["other"] <= SHAPE[1]) & far_shape
    there = layout.assign(at).astype(str)
    seen = model & far
    wrong = seen & (r["here"] < WRONG)
    return pd.DataFrame({
        "frame": p.frame[ok], "seen": seen, "here": r["here"], "other": r["other"], "other_x": at[:, 0],
        "other_y": at[:, 1], "zone": zone, "zone_there": there, "wrong": wrong, "two": seen & ~wrong & shape,
        "missed": ~model & ~filled & shape & (there != zone) & (there != "")})


MIN_ROW_S = {"wrong": 1.0, "two": 3.0, "missed": 2.0}  # shorter stretches are counted, not listed
MAX_ROWS = 15  # of one kind in a trial's times to check (the longest)


def trial_checks(p: Pictures, layout, frames, m: dict, bg: np.ndarray, path: np.ndarray | None = None) -> dict:
    """All checks of one analyzed trial: {measures: {name: value}, rows: [times to check], warnings: [text]}. path: the
    camera's movement that was followed in the analysis (camera_path): it is taken out here, too."""
    from . import scene_check

    fps = float(frames.attrs.get("fps") or m.get("fps") or 30.0)
    offset = int(m.get("window_start_frame") or 0)
    clock = frames.attrs.get("clock") or (lambda i: offset / fps + i / fps)
    every = float(np.median(np.diff(p.frame))) / fps if len(p.frame) > 1 else 1.0  # seconds per picture
    skip = (p.frame < offset) | (p.frame >= offset + len(frames))
    for a, b in p.stuck():
        skip[a:b + 1] = True
    out: dict = {"measures": {}, "rows": [], "warnings": []}
    q, rows, say = out["measures"], out["rows"], out["warnings"]
    last = offset + len(frames) - 1

    def row(kind: str, a: int, b: int, counted: str, details: str, x=np.nan, y=np.nan) -> None:
        rows.append({"kind": kind, "a": int(a), "b": int(min(max(b, a + 1), last + 1)), "counted_as": counted,
                     "details": details, "x": x, "y": y})

    def text(i: int) -> str:
        t = float(clock(int(i) - offset))
        return f"{int(t // 60)}:{int(t % 60):02d}"

    as_tracked = "as tracked (this check changes nothing): look at the video"
    if "not_filmed" in frames:
        from .events import runs

        for a, b in runs(frames["not_filmed"].to_numpy(bool)):
            row("not_filmed", a + offset, b + offset, "in no zone and no movement measure",
                "the camera wrote one still picture here")

    v = moves(p, layout, skip)
    if path is not None:
        p = steady(p, path)
    k = np.flatnonzero(~skip)
    found = scene_check.changed_stretches(scene_check.samples(p.y[k], p.frame[k] / fps, bg))
    q["qc_scene_changes"] = len(found)
    q["qc_scene_changed_s"] = round(sum(s["end"] - s["start"] for s in found), 1)
    for s in found:
        row("scene_change", round(s["start"] * fps), round(s["end"] * fps), as_tracked,
            f"up to {s['peak'] * 100:.0f}% of the picture differed from the empty dish (hands, the whiteboard, the dish "
            "moved, or the lights?)")
    if found:
        say.append(f"{len(found)} stretch{'es' if len(found) != 1 else ''} where a large part of the picture changed during the analyzed part (hands, "
                   "the whiteboard, the dish moved or the lights?): listed in times_to_check.xlsx.")

    q["qc_camera_followed"] = path is not None
    q["qc_dish_moved_mm"] = round(v["mm"], 2) if np.isfinite(v["mm"]) else float("nan")
    if v["from"] is not None and path is not None:
        a = p.frame[v["from"]]
        row("moved", a, last, "with the dish outline moved along",
            f"the dish lies up to {v['mm']:.1f} mm from where it was at the start; the analysis followed it")
        say.append(f"The dish or the camera moved by {v['mm']:.1f} mm during the trial. The analysis followed it: the dish "
                   "outline and the ROI border fit in every second (cleaning.follow_camera). Tighten the camera's mount.")
    elif v["from"] is not None:
        a = p.frame[v["from"]]
        row("moved", a, last, "with the dish outline of the whole video: check that it fits after this",
            f"the dish lies up to {v['mm']:.1f} mm from where it was at the start")
        say.append(f"THE DISH OR THE CAMERA MOVED by {v['mm']:.1f} mm at about {text(a)}: the dish outline and the ROI "
                   "border fit only a part of the video. Look at the path in the report; if it is off, set the zones for "
                   "the longer part and analyze only that part (a NAME.window.yaml file next to the video: see 'One "
                   "trial filmed differently' in the Help).")
    v = screen(p, layout, skip)
    q["qc_light_changed"] = round(v["light"], 3) if np.isfinite(v["light"]) else float("nan")
    q["qc_color_changed"] = round(v["color"], 1) if np.isfinite(v["color"]) else float("nan")
    if v["from"] is not None:
        a = p.frame[v["from"]]
        name = layout.roi_zone() if v["where"] == "roi" else "rest of the dish"
        what = [f"brightness by up to {v['light']:.0%}"] if v["light"] > LIGHT_CHANGE else []
        what += [f"color by up to {v['color']:.0f} of 255"] if v["color"] > COLOR_CHANGE else []
        row("light_changed", a, last, as_tracked, f"in the {name}: {' and '.join(what)}")
        say.append(f"THE LIGHT OR THE COLOR UNDER THE DISH CHANGED at about {text(a)} ({name}: {' and '.join(what)}): the "
                   "tadpole was shown something else from then on. Look at the video.")

    zone = m.get("analysis_scope") and next((k[len("qc_inferred_"):-2] for k in m if k.startswith("qc_inferred_")), None)
    t = track_check(p, layout, frames, offset, float(m.get("body_length_px") or np.nan), zone, skip)
    names = {"wrong": "qc_not_on_tadpole_s", "two": "qc_two_shapes_s", "missed": "qc_seen_elsewhere_s"}
    q["qc_seconds_compared"] = round(float(t["seen"].sum()) * every, 1) if t is not None else 0.0
    for col, key in names.items():
        q[key] = round(float(t[col].sum()) * every, 1) if t is not None else float("nan")
    if t is None:
        return out
    kinds = {"wrong": ("not_tadpole", as_tracked, "the video shows no tadpole-like shape under the track"),
             "two": ("two_shapes", as_tracked, "one under the track and one at the place marked: which is the tadpole?"),
             "missed": ("seen_elsewhere", None, "the model saw no tadpole; the video shows a shape like it at the place "
                                                "marked")}
    for col, (kind, counted, why) in kinds.items():
        found = [s for s in stretches(t[col].to_numpy(), t["frame"].to_numpy(), fps)
                 if (s[1] - s[0]) / fps + every >= MIN_ROW_S[col] and s[2] * every >= MIN_ROW_S[col]]
        for a, b, n in sorted(sorted(found, key=lambda s: -s[2])[:MAX_ROWS]):
            g = t[(t["frame"] >= a) & (t["frame"] <= b) & t[col]]
            place = (np.nan, np.nan) if col == "wrong" else (g["other_x"].median(), g["other_y"].median())
            zone_now = g["zone"].mode().iloc[0]
            row(kind, a, b + round(every * fps), counted or (f"'{zone_now}'" if zone_now else "lost"),
                why + (f" ('{g['zone_there'].mode().iloc[0]}')" if col == "missed" else ""), *place)
    if q["qc_not_on_tadpole_s"] >= 5:
        say.append(f"For {q['qc_not_on_tadpole_s']:.0f} s the track lies where the video shows no tadpole-like shape "
                   f"(of {q['qc_seconds_compared']:.0f} s compared): the model followed something else. Look at the times "
                   "to check; the ROI share may be wrong.")
    if q["qc_two_shapes_s"] >= 10:
        say.append(f"For {q['qc_two_shapes_s']:.0f} s a second shape like a tadpole was in the dish (a bubble, a piece of "
                   "food, a reflection?). Check in the video that the track is on the tadpole.")
    if q["qc_seen_elsewhere_s"] >= 10:
        say.append(f"For {q['qc_seen_elsewhere_s']:.0f} s the model saw no tadpole while the video shows a shape like it "
                   "in a different zone than the one counted. Look at the times to check.")
    return out


def add_to_checks(checks, rows: list[dict], frames, clock):
    """The rows of trial_checks added to the trial's times to check; "Tadpole lost" within time that was not filmed
    is said once."""
    import pandas as pd

    from .review import KIND_TEXT

    offset = int(frames.attrs.get("window_start_frame", 0))
    fps = float(frames.attrs.get("fps") or 30.0)
    when = frames.attrs.get("clock") or (lambda i: (offset + i) / fps)
    n = len(frames)
    if len(checks) and "not_filmed" in frames and frames["not_filmed"].any():
        gone = np.concatenate([[0], np.cumsum(frames["not_filmed"].to_numpy(bool))])
        a = np.clip(checks["video_frame_from"].to_numpy(int) - offset, 0, n)
        b = np.clip(checks["video_frame_to"].to_numpy(int) - offset, 0, n)
        checks = checks[~((gone[b] - gone[a]) >= 0.8 * np.maximum(b - a, 1))]
    if not rows:
        return checks
    new = [{"what": KIND_TEXT[r["kind"]], "video_from": clock(float(when(r["a"] - offset))),
            "video_to": clock(float(when(min(r["b"] - offset, n - 1)))), "seconds": round((r["b"] - r["a"]) / fps, 2),
            "counted_as": r["counted_as"], "details": r["details"], "kind": r["kind"], "video_frame_from": r["a"],
            "video_frame_to": r["b"], "x_before": round(r["x"], 1), "y_before": round(r["y"], 1),
            "x_after": round(r["x"], 1), "y_after": round(r["y"], 1)} for r in rows]
    return pd.concat([checks, pd.DataFrame(new)], ignore_index=True) if len(checks) else pd.DataFrame(new)
