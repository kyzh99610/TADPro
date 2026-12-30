"""Unseen stretches filled from the video (cleaning.fill_from_video).

Why: the model can miss the tadpole for a second or two at a time where it swims along the rim channel over the
green, though the video
shows it plainly once the empty dish (the trial's background picture) is taken away. Unseen stretches that end
in another zone are left out of the ROI share (the papers' rule), and the trajectory breaks there.

How: in each frame of an unseen stretch, the parts of the dish darker than the background picture are found
(blobs). The tadpole's blob is followed frame by frame forward from its last sighting and backward from the next
one. A frame is filled only where both directions picked the same blob, so a reflection, a shadow or a mark cannot
carry the track away: where they part, the frames stay unseen. The head is put at the blob's dark core (head and
gut) plus the trial's own core-to-eyes distance along the heading, measured on frames the model saw; the gut point
likewise. The heading is the way the blob swims (2 BL/s or faster), else the blob's long axis with the head end
carried on from the sighting. Frames filled this way have no eyes or tail (no straddle, no tail measures) and are marked video_fill.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

# blob finding
WORK_BL_PX = 36.0  # the picture is shrunk so a body length is about this many pixels (faster; plenty to find it)
MARGIN_BL = 1.2  # the dish circle plus this much: a tadpole in the rim channel can lie ~0.7 BL outside the circle
RELATIVE = True  # darkness as the share of the background's light the tadpole takes away (percent), not gray levels
MIN_DARK = 4.0  # percent darker than the background (gray levels if not RELATIVE), at least ...
K_NOISE = 4.0  # ... and this many times the frame's noise (robust SD of the difference over the dish)
CORE_K = 2.5  # the dark core (head and gut): this many times the blob threshold
MIN_AREA_BL2 = 0.02  # blobs smaller than this (in BL^2) are noise
MAX_BLOBS = 40  # the strongest blobs kept per frame
NCOL = 10  # blob columns: core x, y, darkness, area, core axis, core elongation, blob x, y, blob axis, elongation

BG_N = 12  # frames for the local background ...
BG_FROM_S, BG_TO_S = 2.0, 12.0  # ... this far before and after the stretch

# following
STEP_MARGIN = 1.4  # a frame's search radius: the fastest a tadpole swims (max_speed_bl_s) per frame, times this
STEP_MIN_BL = 0.25  # ... and never under this
LOST_MAX_S = 0.25  # a direction gives up after this long without a blob
MASS_W = 0.5  # weight of a blob's darkness unlike the tadpole's, against its distance, in picking the blob

# calibration on frames the model saw
CAL_MATCH_BL = 0.5  # a seen frame's blob: its core within this of the model's position
CTX_S = 0.5  # seen frames read on each side of a stretch: its anchors, and the calibration
EL_MIN = 1.3  # a rounder blob (curled up in a turn) gives no body axis: the last one is kept
# The body axis is the whole blob's (tail too): on seen frames it lay 3.9 deg (median) from
# the model's gut-to-eyes line, the dark core's 5.0 deg. Which end is the head cannot be told from one frame (the
# blob's centre lies behind the core by only 0.02 BL; that guess was wrong in 15% of frames), so it is carried on
# from the anchor: the model's gut-to-eyes direction at the last (or next) sighting.
# Swimming at 2 BL/s or faster, the heading is the way the blob moves: on the same seen frames it lay 4.8 deg (median)
# from the model's gut-to-eyes line, over 45 deg in 0.9%. Where the rim's reflection of the tadpole merges into its
# blob, the long axis tilts; the way it moves does not.
MOTION_BL_S = 2.0
MOTION_HALF_S = 0.06  # the movement over this long on each side of the frame
# Slower, the long axis is taken only within this angle of the heading a frame before: a slow tadpole cannot turn
# further in 1/60 s, while a blob merged with the rim's dark edge or the tadpole's reflection can.
SLOW_TURN_DEG = 40.0
# Not further out than the model ever sees this tadpole. The rim limit is the model's own positions past the dish
# edge in that part of the rim (99.5th percentile of the frames it saw, plus RIM_MARGIN_BL; at least RIM_MIN_BL,
# at most cleaning.max_outside_dish_bl). Pixels further out than the limit plus RIM_PAD_BL (half a body width) are
# not looked at, and a shape whose core lies past the limit is not taken.: along the rim the tadpole's reflection in the wall shows as a second, broader dark shape without a
# tail, 0.5-0.9 BL further out than the tadpole, and the two often merge into one shape. Its center lay at
# +0.45 BL against the model's +0.18 BL, and the fill drew the path outside the dish. The model puts the tadpole
# at most 0.42 BL past the edge (the median trial's 99.5th percentile).
RIM_Q = 0.995
RIM_MARGIN_BL = 0.1
RIM_MIN_BL = 0.3
RIM_PAD_BL = 0.1
RIM_SECTORS = 16  # parts of the rim (perspective: the far side's floor shows further out than the near side's)
RIM_MIN_FRAMES = 300  # seen frames a part needs for its own limit; else the trial's
BG_CACHE_S = 10.0  # stretches this close in time share one local background
MERGE_S = 2.0  # stretches this close are read through in one go (a seek costs more than reading on)
FILL_MAX_S = 10.0  # longer unseen stretches are not looked at (a tadpole resting unseen: lookalike.rest_unseen)


@dataclass
class Scene:
    """Where the dish lies in the picture, and how much the picture is shrunk to look for the tadpole."""
    x0: int
    y0: int
    x1: int
    y1: int
    scale: float
    mask: np.ndarray  # the dish (+ margin) in the shrunk box
    xs: np.ndarray  # pixel coordinates of the shrunk box (full-size pixels)
    ys: np.ndarray
    bl_px: float

    @cached_property
    def sample(self) -> np.ndarray:
        """Every fifth pixel of the dish, for its middle brightness and its noise."""
        return np.flatnonzero(self.mask)[::5]


def make_scene(frame_shape, arena, bl_px: float, rim_lims: np.ndarray | None = None) -> Scene:
    """rim_lims: per part of the rim, how far past the dish edge (px) the tadpole can be (rim_limits); pixels
    further out than that plus RIM_PAD_BL are left out."""
    H, W = frame_shape[:2]
    rr = arena.r + MARGIN_BL * bl_px
    x0, y0 = max(0, int(arena.cx - rr)), max(0, int(arena.cy - rr))
    x1, y1 = min(W, int(np.ceil(arena.cx + rr)) + 1), min(H, int(np.ceil(arena.cy + rr)) + 1)
    scale = min(1.0, WORK_BL_PX / bl_px) if np.isfinite(bl_px) and bl_px > 0 else 0.5
    w, h = max(1, int(round((x1 - x0) * scale))), max(1, int(round((y1 - y0) * scale)))
    xs = x0 + (np.arange(w) + 0.5) / scale - 0.5
    ys = y0 + (np.arange(h) + 0.5) / scale - 0.5
    X, Y = np.meshgrid(xs, ys)
    dist = np.hypot(X - arena.cx, Y - arena.cy)
    mask = dist <= rr
    if rim_lims is not None:
        sec = _sector(np.column_stack([X.ravel(), Y.ravel()]), arena).reshape(X.shape)
        mask &= dist <= arena.r + np.asarray(rim_lims)[sec] + RIM_PAD_BL * bl_px
    return Scene(x0, y0, x1, y1, scale, mask, xs, ys, float(bl_px))


def shrink(scene: Scene, grey: np.ndarray) -> np.ndarray:
    """The dish box of a gray picture, shrunk, as float32."""
    import cv2

    g = grey[scene.y0:scene.y1, scene.x0:scene.x1].astype(np.float32)
    h, w = scene.mask.shape
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA) if g.shape != (h, w) else g


def local_background(read, scene: Scene, frame: int, lo: int, hi: int, fps: float, away=None) -> np.ndarray | None:
    """The empty dish around video frame `frame`: the median of BG_N frames BG_FROM_S-BG_TO_S s before and after
    it (within lo..hi), where the tadpole has swum elsewhere. Local, not the trial's one background picture: the
    light and the camera's exposure drift over 15 minutes and can change between the parts a GoPro splits a
    video into."""
    offs = np.linspace(BG_FROM_S, BG_TO_S, BG_N // 2) * fps
    want = np.r_[frame - offs[::-1], frame + offs].astype(int)
    want = want[(want >= lo) & (want < hi)]
    if away is not None:
        want = want[[not any(a <= w < b for a, b in away) for w in want]]
    ims = [read(int(w)) for w in want]
    ims = [shrink(scene, im) for im in ims if im is not None]
    if len(ims) < 3:
        return None
    return np.median(np.stack(ims), axis=0).astype(np.float32)


def blobs(scene: Scene, g: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """The dark blobs of one (shrunk) frame against the (shrunk) background: rows of NCOL columns (core x, core y,
    darkness, area px^2, core axis angle rad, its elongation, blob x, blob y, blob axis, its elongation),
    full-size pixels, darkest first. Darkness is the summed difference
    (gray levels x shrunk pixels): comparable within a trial."""
    import cv2

    diff = 100.0 * (bg - g) / np.maximum(bg, 16.0) if RELATIVE else bg - g
    d = cv2.GaussianBlur(diff, (0, 0), 1.0)
    vals = d.ravel()[scene.sample]
    med = float(np.median(vals))
    d -= med
    noise = 1.4826 * float(np.median(np.abs(vals - med)))
    thr = max(MIN_DARK, K_NOISE * noise)
    m = ((d > thr) & scene.mask).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros((0, NCOL))
    s2 = scene.scale ** 2
    area = stats[:, cv2.CC_STAT_AREA] / s2
    keep = np.flatnonzero(area >= MIN_AREA_BL2 * scene.bl_px ** 2)
    keep = keep[keep > 0]
    if not len(keep):
        return np.zeros((0, NCOL))
    # from here on only the kept blobs' own pixels, a few hundred of a quarter of a million (the same
    # sums, a green/light trial's fill in about half the time)
    number = np.full(n, -1)
    number[keep] = np.arange(len(keep))
    L = number[lab.ravel()]
    on = np.flatnonzero(L >= 0)
    L, n, area = L[on], len(keep), area[keep]
    dv = np.clip(d.ravel()[on], 0, None)
    X, Y = scene.xs[on % d.shape[1]], scene.ys[on // d.shape[1]]
    mass = np.bincount(L, weights=dv, minlength=n)
    core = dv >= CORE_K * thr
    wc = np.where(core, dv, 0.0)
    cm = np.bincount(L, weights=wc, minlength=n)
    # where a blob has no core, its whole body stands in
    use = np.where(cm[L] > 0, wc, dv)
    sw = np.bincount(L, weights=use, minlength=n)
    sx = np.bincount(L, weights=use * X, minlength=n)
    sy = np.bincount(L, weights=use * Y, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        cx, cy = sx / sw, sy / sw
        dx, dy = X - cx[L], Y - cy[L]
        sxx = np.bincount(L, weights=use * dx * dx, minlength=n) / sw
        syy = np.bincount(L, weights=use * dy * dy, minlength=n) / sw
        sxy = np.bincount(L, weights=use * dx * dy, minlength=n) / sw
    ang, el = _axis(sxx, syy, sxy)
    # the whole blob (tail too): its centre lies behind the core, toward the tail
    bw = mass
    with np.errstate(invalid="ignore", divide="ignore"):
        bx = np.bincount(L, weights=dv * X, minlength=n) / bw
        by = np.bincount(L, weights=dv * Y, minlength=n) / bw
        ex, ey = X - bx[L], Y - by[L]
        bxx = np.bincount(L, weights=dv * ex * ex, minlength=n) / bw
        byy = np.bincount(L, weights=dv * ey * ey, minlength=n) / bw
        bxy = np.bincount(L, weights=dv * ex * ey, minlength=n) / bw
    bang, bel = _axis(bxx, byy, bxy)
    out = np.column_stack([cx, cy, mass, area, ang, el, bx, by, bang, bel])
    out = out[np.argsort(-out[:, 2])][:MAX_BLOBS]
    return out[np.isfinite(out[:, :2]).all(axis=1)]


def _axis(sxx, syy, sxy):
    ang = 0.5 * np.arctan2(2 * sxy, sxx - syy)
    tr, det = sxx + syy, sxx * syy - sxy ** 2
    disc = np.sqrt(np.clip(tr ** 2 / 4 - det, 0, None))
    l1, l2 = tr / 2 + disc, np.clip(tr / 2 - disc, 1e-9, None)
    return ang, np.sqrt(l1 / l2)


def follow(cands: list[np.ndarray], start_xy, ref_mass: float, step_px: float, lost_max: int) -> np.ndarray:
    """Index of the tadpole's blob in each frame of `cands` (-1 = none), followed from start_xy (frame -1)."""
    out = np.full(len(cands), -1, int)
    p = np.asarray(start_xy, float)
    lost = 0
    ref = float(ref_mass)
    for k, c in enumerate(cands):
        if len(c):
            r = step_px * (1 + lost)
            dist = np.hypot(c[:, 0] - p[0], c[:, 1] - p[1])
            ok = dist <= r
            if ok.any():
                cost = (dist / step_px) ** 2 + MASS_W * np.log(np.clip(c[:, 2], 1e-6, None) / ref) ** 2
                cost[~ok] = np.inf
                j = int(np.argmin(cost))
                out[k] = j
                p = c[j, :2]
                ref = 0.8 * ref + 0.2 * float(c[j, 2])
                lost = 0
                continue
        lost += 1
        if lost > lost_max:
            break
    return out


def _unit(a) -> np.ndarray:
    a = np.atleast_1d(np.asarray(a, float))
    return np.column_stack([np.cos(a), np.sin(a)])


def gaps(valid: np.ndarray, max_len: int) -> list[tuple[int, int]]:
    """Unseen stretches (a, b) = frames a..b-1, with a sighting at a-1 and at b, at most max_len frames."""
    e = np.flatnonzero(np.diff(np.r_[0, (~np.asarray(valid, bool)).astype(int), 0]))
    st, en = e[::2], e[1::2]
    return [(int(a), int(b)) for a, b in zip(st, en) if a > 0 and b < len(valid) and b - a <= max_len]


def _windows(gs: list[tuple[int, int]], n: int, ctx: int, merge: int = 0) -> list[list]:
    """Frames to read: each stretch with ctx frames on each side; windows within `merge` frames read as one."""
    w: list[list] = []
    for a, b in gs:
        lo, hi = max(0, a - ctx), min(n, b + ctx)
        if w and lo <= w[-1][1] + merge:
            w[-1][1] = max(w[-1][1], hi)
            w[-1][2].append((a, b))
        else:
            w.append([lo, hi, [(a, b)]])
    return w


def _sector(xy: np.ndarray, arena) -> np.ndarray:
    a = np.arctan2(xy[:, 1] - arena.cy, xy[:, 0] - arena.cx)
    return (((a + np.pi) / (2 * np.pi)) * RIM_SECTORS).astype(int) % RIM_SECTORS


def rim_limits(pos: np.ndarray, seen: np.ndarray, arena, bl_px: float, cap_bl: float = 1.0) -> np.ndarray:
    """How far past the dish edge (px) a blob's core may lie, in each of RIM_SECTORS parts of the rim: as far as
    the model's own positions there (see RIM_Q)."""
    ok = np.asarray(seen, bool) & np.isfinite(pos).all(axis=1)
    rd = np.hypot(pos[:, 0] - arena.cx, pos[:, 1] - arena.cy) - arena.r
    overall = float(np.quantile(rd[ok], RIM_Q)) if ok.sum() >= RIM_MIN_FRAMES else cap_bl * bl_px
    lim = np.full(RIM_SECTORS, overall)
    sec = _sector(np.where(ok[:, None], pos, 0.0), arena)
    for k in range(RIM_SECTORS):
        m = ok & (sec == k)
        if m.sum() >= RIM_MIN_FRAMES:
            lim[k] = float(np.quantile(rd[m], RIM_Q))
    return np.clip(lim + RIM_MARGIN_BL * bl_px, RIM_MIN_BL * bl_px, cap_bl * bl_px)


def _within_rim(c: np.ndarray, arena, lims: np.ndarray) -> np.ndarray:
    if not len(c):
        return c
    rd = np.hypot(c[:, 0] - arena.cx, c[:, 1] - arena.cy) - arena.r
    return c[rd <= lims[_sector(c[:, :2], arena)]]


def _nearest(c: np.ndarray, xy, r: float) -> int:
    if not len(c) or not np.isfinite(xy).all():
        return -1
    dist = np.hypot(c[:, 0] - xy[0], c[:, 1] - xy[1])
    j = int(np.argmin(dist))
    return j if dist[j] <= r else -1


def _axes(cands: list[np.ndarray], idx: np.ndarray, u0, fps: float, bl_px: float, backward: bool = False
          ) -> np.ndarray:
    """The heading (unit vector toward the head) in each frame of a followed chain. Swimming at MOTION_BL_S or
    faster: the way the blob moves. Slower: the blob's long axis, its head end kept from frame to frame starting
    from u0 (the model's head-gut direction at the anchor); a round blob, or an axis more than SLOW_TURN_DEG from
    the last heading, keeps the last heading. backward: the
    frames are in reverse time order (followed from the next sighting), so the blob moves the other way."""
    n = len(idx)
    u = np.full((n, 2), np.nan)
    P = np.full((n, 2), np.nan)
    for k, j in enumerate(idx):
        if j >= 0:
            P[k] = cands[k][j][:2]
    h = max(1, int(round(MOTION_HALF_S * fps)))
    prev = np.asarray(u0, float)
    if not np.isfinite(prev).all() or np.hypot(*prev) == 0:
        prev = None
    else:
        prev = prev / np.hypot(*prev)
    for k, j in enumerate(idx):
        if j < 0:
            continue
        c = cands[k][j]
        lo, hi = max(0, k - h), min(n - 1, k + h)
        mv = (P[lo] - P[hi]) if backward else (P[hi] - P[lo])
        if hi > lo and np.isfinite(mv).all() and np.hypot(*mv) * fps / (hi - lo) >= MOTION_BL_S * bl_px:
            prev = mv / np.hypot(*mv)
        elif c[9] >= EL_MIN or prev is None:
            v = _unit(c[8])[0]
            if prev is not None and v @ prev < 0:
                v = -v
            if prev is None or v @ prev >= np.cos(np.radians(SLOW_TURN_DEG)):
                prev = v
        u[k] = prev
    return u


def fill_unseen(head: np.ndarray, body: np.ndarray, pos: np.ndarray, raw_seen: np.ndarray, read, first_frame: int,
                arena, frame_shape, bl_px: float, fps: float, max_speed_bl_s: float = 30.0,
                max_fill_s: float = FILL_MAX_S, log: list | None = None, only: list | None = None,
                smooth_window: int = 0, max_outside_bl: float = 1.0
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Head and body points for unseen frames, from the video. head/body/pos: the cleaned track (NaN = unseen);
    raw_seen: frames the model itself saw (the calibration). Returns (head, body, filled mask, info); only the
    filled frames of head and body are new. log: one dict per unseen stretch looked at. only: look at these
    stretches (a, b) alone (a test). smooth_window: frames of the track's own smoothing (preprocess.smooth),
    applied to the filled points together with the sightings around them. max_outside_bl: the farthest past the
    dish edge a blob may ever lie (cleaning.max_outside_dish_bl)."""
    n = len(pos)
    valid = np.isfinite(pos).all(axis=1)
    info: dict = {"stretches": 0, "filled_s": 0.0, "looked_s": 0.0}
    head_f, body_f = head.copy(), body.copy()
    filled = np.zeros(n, bool)
    if not np.isfinite(bl_px) or bl_px <= 0:
        return head_f, body_f, filled, info
    gs = gaps(valid, int(round(max_fill_s * fps)))
    if only is not None:
        gs = [g for g in gs if tuple(g) in {tuple(o) for o in only}]
    if not gs:
        return head_f, body_f, filled, info
    lims = rim_limits(pos, raw_seen, arena, bl_px, max_outside_bl)
    scene = make_scene(frame_shape, arena, bl_px, lims)
    ctx = max(2, int(round(CTX_S * fps)))
    cands: dict[int, np.ndarray] = {}
    cal = []
    bgs: dict[int, np.ndarray | None] = {}
    for lo, hi, _ in _windows(gs, n, ctx, int(round(MERGE_S * fps))):
        key = int((lo + hi) / 2 // (BG_CACHE_S * fps))
        if key not in bgs:
            bgs[key] = local_background(read, scene, first_frame + (lo + hi) // 2, 0, 10 ** 9, fps,
                                        away=[(first_frame + lo, first_frame + hi)])
        bg = bgs[key]
        if bg is None:
            continue
        for i in range(lo, hi):
            im = read(int(first_frame + i))
            if im is None:
                continue
            c = _within_rim(blobs(scene, shrink(scene, im), bg), arena, lims)
            cands[i] = c
            if raw_seen[i] and valid[i]:
                j = _nearest(c, pos[i], CAL_MATCH_BL * bl_px)
                if j >= 0:
                    u = _unit(c[j, 8])[0]
                    if u @ (head[i] - body[i]) < 0:
                        u = -u
                    C, perp = c[j, :2], np.array([-u[1], u[0]])
                    if np.isfinite(head[i]).all() and np.isfinite(body[i]).all() and c[j, 9] >= EL_MIN:
                        cal.append(((head[i] - C) @ u, (head[i] - C) @ perp, (body[i] - C) @ u, c[j, 2]))
    info["calibration_frames"] = len(cal)
    if len(cal) < 20:
        info["note"] = f"too few seen frames matched a blob to measure the head ({len(cal)})"
        return head_f, body_f, filled, info
    cal = np.asarray(cal)
    a_head, b_head, a_body, mass_ref = (float(np.median(cal[:, k])) for k in range(4))
    err = np.hypot(cal[:, 0] - a_head, cal[:, 1] - b_head) / bl_px
    info.update(a_head_bl=a_head / bl_px, a_body_bl=a_body / bl_px, head_err_bl_median=float(np.median(err)),
                head_err_bl_90=float(np.quantile(err, 0.9)))
    step = max(STEP_MIN_BL * bl_px, STEP_MARGIN * max_speed_bl_s * bl_px / fps)
    lost_max = max(1, int(round(LOST_MAX_S * fps)))
    for a, b in gs:
        info["stretches"] += 1
        info["looked_s"] += (b - a) / fps
        cs = [cands.get(i, np.zeros((0, NCOL))) for i in range(a, b)]
        row = {"from": a, "to": b, "seconds": (b - a) / fps, "filled_s": 0.0}
        if a - 1 not in cands or b not in cands:
            row["note"] = "video not read"
            if log is not None:
                log.append(row)
            continue
        ja, jb = (_nearest(cands[a - 1], pos[a - 1], CAL_MATCH_BL * bl_px),
                  _nearest(cands[b], pos[b], CAL_MATCH_BL * bl_px))
        start = cands[a - 1][ja, :2] if ja >= 0 else pos[a - 1]
        end = cands[b][jb, :2] if jb >= 0 else pos[b]
        ma = cands[a - 1][ja, 2] if ja >= 0 else mass_ref
        mb = cands[b][jb, 2] if jb >= 0 else mass_ref
        fwd = follow(cs, start, ma, step, lost_max)
        bwd = follow(cs[::-1], end, mb, step, lost_max)[::-1]
        agree = (fwd >= 0) & (fwd == bwd)
        row.update(anchor_start=ja >= 0, anchor_end=jb >= 0, fwd_found=int((fwd >= 0).sum()),
                   bwd_found=int((bwd >= 0).sum()), agree=int(agree.sum()))
        if agree.any():
            uf = _axes(cs, fwd, head[a - 1] - body[a - 1], fps, bl_px)
            ub = _axes(cs[::-1], bwd[::-1], head[b] - body[b], fps, bl_px, backward=True)[::-1]
            k = np.flatnonzero(agree)
            C = np.array([cs[q][fwd[q], :2] for q in k])
            u = uf[k]
            # the two directions disagree on which end is the head (a turn inside the stretch): the way it moves
            flip = np.einsum("ij,ij->i", uf[k], ub[k]) < 0
            if flip.any():
                v = np.gradient(C, axis=0) if len(C) > 1 else np.zeros_like(C)
                fast = np.hypot(*v.T) * fps > 1.0 * bl_px
                use_b = flip & fast & (np.einsum("ij,ij->i", ub[k], v) > np.einsum("ij,ij->i", uf[k], v))
                u[use_b] = ub[k][use_b]
            row["sign_disagree"] = int(flip.sum())
            perp = np.column_stack([-u[:, 1], u[:, 0]])
            fr = a + k
            head_f[fr] = C + a_head * u + b_head * perp
            body_f[fr] = C + a_body * u
            filled[fr] = True
            row["filled_s"] = len(k) / fps
        if log is not None:
            log.append(row)
    if filled.any() and smooth_window:
        from .preprocess import smooth

        for arr in (head_f, body_f):
            arr[filled] = smooth(arr, smooth_window)[filled]
    info["filled_s"] = float(filled.sum() / fps)
    return head_f, body_f, filled, info
