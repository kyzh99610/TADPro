"""Clean raw pose: confidence masking, eye-swap repair, outlier removal, gap filling,
smoothing. Produces body landmarks (head / body / tail / position) per frame."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import savgol_filter

from .config import AnalysisParams
from .events import runs
from .io import PoseData


@dataclass
class CleanPose:
    fps: float
    head: np.ndarray  # (n, 2) pixel coords, NaN = missing
    body: np.ndarray
    tail: np.ndarray
    position: np.ndarray
    left_eye: np.ndarray | None
    right_eye: np.ndarray | None
    body_length_px: float
    interpolated: np.ndarray  # (n,) bool: position was gap-filled in this frame
    raw_valid: np.ndarray  # (n,) bool: position available before gap filling
    mean_score: np.ndarray  # (n,) mean confidence of used points
    qc: dict = field(default_factory=dict)
    eye_sign: int = 1  # labeling convention for left/right eyes (+1 anatomical, -1 mirrored)
    tail_mid: np.ndarray | None = None  # halfway along the tail (None: not in the skeleton)
    # the kept detections body length is measured on (head, body, tail, left_eye, right_eye: (n, 2) px, NaN = missing),
    # before gap filling and smoothing: morphology.body_size measures mm sizes on them
    size_points: dict | None = None
    video_fill: np.ndarray | None = None  # (n,) bool: unseen frames filled from the video (video_fill.py)
    # head, body, tail and tail_mid, cleaned and gap-filled like the ones above but hardly smoothed
    # (cleaning.tail_smooth_window_s), for the bend of the body and the tail: the tail beat must stay in
    quick: dict | None = None


def _mean_nodes(pose: PoseData, names: list[str], pts: np.ndarray) -> np.ndarray | None:
    idx = [pose.node_names.index(n) for n in names if n in pose.node_names]
    if not idx:
        return None
    with np.errstate(invalid="ignore"), _quiet():
        return np.nanmean(pts[:, idx], axis=1)


class _quiet:
    def __enter__(self):
        import warnings

        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", category=RuntimeWarning)

    def __exit__(self, *exc):
        self._w.__exit__(*exc)


KEEP_DENSE_GAP = 2  # a "continuous" confident stretch has no gap longer than this many frames
# ...set on a video of 59.88 fps (nominal 59.94): the same time at any frame rate
# (cleaning.frame_rules_in_seconds); 2 frames at both 59.88 and 59.94 fps
TUNED_FPS = 59.94
KEEP_DENSE_GAP_S = KEEP_DENSE_GAP / TUNED_FPS  # 0.033 s


def frames_for(seconds: float, fps: float) -> int:
    """A duration in whole frames (at least 1) at this frame rate."""
    return max(1, int(round(seconds * fps)))


def low_confidence_runs(instance_scores: np.ndarray, max_gap: int, min_median: float,
                        keep_min_len: int = 0, keep_score: float = 1.0,
                        dense_gap: int = KEEP_DENSE_GAP) -> np.ndarray:
    """Frames belonging to runs of detections whose median whole-detection score is low.

    A run is a stretch of frames with a detection; gaps of up to `max_gap` frames do not end
    it. A real tadpole is detected with high confidence most of the time, so even its worst
    runs have a high median. A static look-alike (scratch, bubble, reflection on the dish rim)
    is detected on and off at low confidence, so its runs have a low median and are dropped
    as a whole, including the occasional frame that scored high.

    keep_min_len > 0: inside a dropped run, a continuous stretch of detections scoring >= min_median
    (gaps <= dense_gap frames, the look-alike's low frames do not link or count), at least
    keep_min_len frames long, with a median score >= keep_score, is kept: that is the real tadpole,
    which a look-alike flickering nearby in time had chained into its run."""
    s = np.asarray(instance_scores, float)
    det = np.isfinite(s)
    drop = np.zeros(len(s), bool)
    idx = np.flatnonzero(det)
    if not len(idx):
        return drop
    brk = np.flatnonzero(np.diff(idx) > max_gap + 1)
    for a, b in zip(np.r_[idx[0], idx[brk + 1]], np.r_[idx[brk], idx[-1]]):
        seg = slice(a, b + 1)
        if np.median(s[seg][det[seg]]) < min_median:
            drop[seg] = det[seg]
    if keep_min_len <= 0:
        return drop
    with np.errstate(invalid="ignore"):
        di = np.flatnonzero(drop & (s >= min_median))
    if not len(di):
        return drop
    brk = np.flatnonzero(np.diff(di) > dense_gap + 1)
    for a, b in zip(np.r_[0, brk + 1], np.r_[brk, len(di) - 1]):
        f0, f1 = di[a], di[b]
        if f1 - f0 + 1 >= keep_min_len and np.median(s[di[a:b + 1]]) >= keep_score:
            drop[f0:f1 + 1] = False
    return drop


def interpolate_gaps(x: np.ndarray, max_gap: int, max_step: float = 0.0,
                     min_dist: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation of NaN runs of length <= max_gap (interior gaps only).

    max_step > 0: a gap is only filled if the two ends are at most
    max(min_dist, max_step * (gap length + 1)) apart, i.e. the animal could have moved that
    far in the time (no straight line drawn to a look-alike across the dish).
    x: (n,) or (n, d). Returns (filled, filled_mask)."""
    x = np.array(x, float)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[:, None]
    valid = np.isfinite(x).all(axis=1)
    filled = np.zeros(len(x), bool)
    if valid.sum() < 2 or max_gap <= 0:
        return (x[:, 0] if squeeze else x), filled
    t = np.arange(len(x))
    for s, e in runs(~valid):
        if s == 0 or e == len(x) or (e - s) > max_gap:
            continue
        if max_step > 0 and np.linalg.norm(x[e] - x[s - 1]) > max(min_dist, max_step * (e - s + 1)):
            continue
        filled[s:e] = True
    if filled.any():
        for d in range(x.shape[1]):
            x[filled, d] = np.interp(t[filled], t[valid], x[valid, d])
    return (x[:, 0] if squeeze else x), filled


def smooth(x: np.ndarray, window: int, polyorder: int = 2) -> np.ndarray:
    """Savitzky-Golay smoothing applied separately to each contiguous non-NaN segment."""
    x = np.array(x, float)
    if window < polyorder + 2:
        return x
    window = window + 1 - window % 2  # odd
    valid = np.isfinite(x).all(axis=1) if x.ndim == 2 else np.isfinite(x)
    for s, e in runs(valid):
        if e - s >= window:
            x[s:e] = savgol_filter(x[s:e], window, polyorder, axis=0)
    return x


def remove_jumps(xy: np.ndarray, max_jump: float, max_gap: int | None = None) -> np.ndarray:
    """NaN-out isolated points that jump further than max_jump from both neighbours.

    max_gap (frames): only if both neighbouring sightings are within max_gap missing frames of
    the point (as in short_excursions). Sightings minutes apart say nothing about each other: a
    single real sighting between two long gaps must not be deleted (on light/dark videos that
    turned time seen into time 'in the dark'). None = any distance in time (in earlier versions)."""
    xy = np.array(xy, float)
    valid = np.isfinite(xy).all(axis=1)
    idx = np.where(valid)[0]
    if len(idx) < 3:
        return xy
    p = xy[idx]
    d_prev = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1)]
    d_next = np.r_[np.linalg.norm(np.diff(p, axis=0), axis=1), 0.0]
    # an outlier is far from both neighbours, while the neighbours are close to each other
    d_skip = np.r_[0.0, np.linalg.norm(p[2:] - p[:-2], axis=1), 0.0]
    bad = (d_prev > max_jump) & (d_next > max_jump) & (d_skip < max_jump)
    if max_gap is not None:
        close = np.diff(idx) <= max_gap + 1  # close[k]: sightings k and k+1 are close in time
        bad &= np.r_[False, close] & np.r_[close, False]
    xy[idx[bad]] = np.nan
    return xy


def short_excursions(xy: np.ndarray, max_jump: float, max_len: int, max_gap: int) -> np.ndarray:
    """Frames where the track briefly teleports somewhere else and comes back.

    With one tadpole per video, SLEAP keeps the single best detection in each frame. When the
    real tadpole is hard to see (e.g. pressed against the wall over green), a look-alike
    elsewhere (a reflection on the dish rim) can win for a few frames. The track then jumps
    away by more than `max_jump`, stays there for at most `max_len` frames and jumps back to
    where it left. A swimming tadpole cannot do that, so those frames are marked.
    Jumps across tracking gaps longer than `max_gap` frames are not counted.

    When the track flips back and forth between the tadpole and a look-alike, every short stretch
    sits between two jumps, the tadpole's own stretches included. So within each block of marked frames, the stretches that
    carry on from the sightings on BOTH sides of the block (each starting within `max_jump` of the
    previous kept place, walking forward from the sighting just before the block and backward from
    the one just after it) are given back. Where the two walks disagree, nothing is given back.
    This gives back only the tadpole when the sightings either side of the block are the tadpole;
    if a look-alike holds both of those sightings (e.g. a stretch of look-alike longer than
    `max_len` around a block), the stretches continuing from it are the ones given back.
    (Choosing by stretch length or by the spot held most often instead kept look-alikes: a single
    tadpole frame between two look-alike stretches protected both.)"""
    xy = np.asarray(xy, float)
    bad = np.zeros(len(xy), bool)
    idx = np.flatnonzero(np.isfinite(xy).all(axis=1))
    if len(idx) < 3:
        return bad
    p = xy[idx]
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    close_in_time = np.diff(idx) <= max_gap + 1
    jump = (step > max_jump) & close_in_time  # jump[k]: between valid frames k and k+1
    cuts = np.flatnonzero(jump)
    # jump and return: segments between consecutive jumps, valid-index ranges [a, b]
    for i in range(len(cuts) - 1):
        a, b = cuts[i] + 1, cuts[i + 1]  # segment after jump i, before jump i+1
        if idx[b] - idx[a] + 1 > max_len:
            continue
        before, after = p[cuts[i]], p[b + 1]
        if np.linalg.norm(after - before) < 0.5 * min(step[cuts[i]], step[b]):
            bad[idx[a]:idx[b] + 1] = True
    # give back the stretches inside each block of marked frames that continue the sightings on both
    # sides. A block starts right after a jump and ends right before one (it is a union of marked
    # segments, which do), and a jump links two sightings close in time, so both neighbouring
    # sightings a - 1 and b + 1 always exist and are within max_gap of the block.
    m = bad[idx]
    edges = np.flatnonzero(np.diff(np.r_[0, m.astype(np.int8), 0]))
    for a, b in zip(edges[::2], edges[1::2] - 1):  # block = valid indices a..b, all marked
        inner = [k for k in range(a, b) if jump[k]]
        segs = list(zip([a] + [k + 1 for k in inner], inner + [b]))
        fwd, bwd = set(), set()
        here = p[a - 1]
        for s, e in segs:
            if np.linalg.norm(p[s] - here) <= max_jump:
                fwd.add((s, e))
                here = p[e]
        here = p[b + 1]
        for s, e in reversed(segs):
            if np.linalg.norm(p[e] - here) <= max_jump:
                bwd.add((s, e))
                here = p[s]
        for s, e in fwd & bwd:
            bad[idx[s]:idx[e] + 1] = False
    return bad


FLICKER_MIN_FRAC = 0.05  # the spot holds at least this share of all detections...
FLICKER_SHORT_RUN = 3  # ...and at least FLICKER_MIN_SHORT of them come and go in runs of <= 3 frames...
# ...set on 59.88 fps videos: the same
# time at any frame rate (cleaning.frame_rules_in_seconds)
FLICKER_SHORT_RUN_S = FLICKER_SHORT_RUN / TUNED_FPS  # 0.050 s
FLICKER_MIN_SHORT = 0.25
FLICKER_MAX_SCORE = 0.8  # ...at a median confidence below this (a real tadpole scores ~0.95)
FLICKER_TOP_SPOTS = 5  # the busiest spots checked


def flicker_spot(body: np.ndarray, scores: np.ndarray | None, bl: float,
                 short_run: int = FLICKER_SHORT_RUN) -> dict | None:
    """A fixed spot where detections flicker on and off: a mark on the dish that the model
    sometimes takes for a tadpole (e.g. dark specks on the dish wall in the light,
    while the real tadpole hides in the dark). A real tadpole resting in one
    place is detected continuously (no flicker), so this does not fire on resting tadpoles.
    short_run: runs of at most this many frames count as flicker.
    Returns {frac, flicker, score, x, y, mask} or None."""
    from .events import runs

    ok = np.isfinite(body).all(axis=1)
    if ok.sum() < 100 or not np.isfinite(bl) or bl <= 0:
        return None
    cell = 0.25 * bl
    cx = np.full(len(body), -10**9)
    cy = np.full(len(body), -10**9)
    cx[ok] = np.floor(body[ok, 0] / cell).astype(int)
    cy[ok] = np.floor(body[ok, 1] / cell).astype(int)
    keys = cx[ok] * 1_000_003 + cy[ok]
    vals, counts = np.unique(keys, return_counts=True)
    # the busiest spots, not only the busiest one: a tadpole resting for minutes can outnumber a
    # look-alike that flickers in short runs at low confidence
    for k in vals[np.argsort(counts)[::-1][:FLICKER_TOP_SPOTS]]:
        kx, ky = k // 1_000_003, k % 1_000_003
        if ky > 500_000:  # negative y cell wrapped by the modulo
            kx, ky = kx + 1, ky - 1_000_003
        mask = ok & (np.abs(cx - kx) <= 1) & (np.abs(cy - ky) <= 1)
        frac = float(mask.sum() / ok.sum())
        lens = np.array([e - s for s, e in runs(mask)])
        flicker = float(lens[lens <= short_run].sum() / lens.sum()) if len(lens) else 0.0
        score = float(np.nanmedian(scores[mask])) if scores is not None and np.isfinite(scores[mask]).any() else np.nan
        if frac < FLICKER_MIN_FRAC or flicker < FLICKER_MIN_SHORT or not (score < FLICKER_MAX_SCORE):
            continue
        x, y = np.median(body[mask], axis=0)
        return {"frac": frac, "flicker": flicker, "score": score, "x": float(x), "y": float(y), "mask": mask}
    return None


FLICKER_SATELLITE_BL = 1.0  # the same look-alike with a shifted pose: head or body this close...
FLICKER_SATELLITE_MAX_S = 0.5  # ...in a run of detections no longer than this that never leaves


def flicker_satellites(head: np.ndarray, body: np.ndarray, fs: dict, bl: float, fps: float,
                       already: np.ndarray) -> np.ndarray:
    """Detections of a flicker spot's look-alike that the spot's cells miss: the model sometimes
    places the body 0.4-1 BL off the spot with the head on it, which splits the time in the dark into
    'lost' pieces.
    A run of consecutive detections is dropped only if it is short (<= 0.5 s) and stays within
    1 BL of the spot the whole time: a real tadpole swims in from elsewhere (its run starts
    outside), and one resting there is seen continuously for longer."""
    from .events import runs

    spot = np.array([fs["x"], fs["y"]])
    # head OR body: a low-confidence look-alike often has only some points left (the head
    # kept, the gut point dropped), which the spot's cells (body point) never see
    present = (np.isfinite(body).all(axis=1) | np.isfinite(head).all(axis=1)) & ~already
    with np.errstate(invalid="ignore"):
        close = (np.linalg.norm(body - spot, axis=1) < FLICKER_SATELLITE_BL * bl) | \
                (np.linalg.norm(head - spot, axis=1) < FLICKER_SATELLITE_BL * bl)
    out = np.zeros(len(body), bool)
    max_len = max(1, int(round(FLICKER_SATELLITE_MAX_S * fps)))
    for s, e in runs(present):
        if e - s <= max_len and close[s:e].all():
            out[s:e] = True
    return out


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _path_length(h: np.ndarray, b: np.ndarray, t: np.ndarray, pct: float) -> tuple[float, str | None]:
    """Body length = the pct-th percentile of the head->gut->tail path length (robust to
    bending); 2 x head->gut if the tail is missing."""
    s1 = np.linalg.norm(h - b, axis=1)
    full = s1 + np.linalg.norm(b - t, axis=1)
    if np.isfinite(full).sum() >= 10:
        return float(np.nanpercentile(full, pct)), None
    if np.isfinite(s1).sum() >= 10:
        return float(2.0 * np.nanpercentile(s1, pct)), "tail missing: BL estimated as 2 x head-body distance"
    return float("nan"), None


def outside_dish(pose: PoseData, pts: np.ndarray, params: AnalysisParams, arena,
                 fallback_bl: float = float("nan"), bl_px: float | None = None) -> np.ndarray:
    """(n,) bool: frames whose detection lies more than cleaning.max_outside_dish_bl body
    lengths outside the dish's inner edge. The detection's place = the median of its visible
    points, so one stray point does not condemn a real tadpole. Body length for this check
    comes from the detections inside the dish (bl_px: use this one instead)."""
    roles, cp = params.nodes, params.cleaning
    n = len(pts)
    if arena is None or cp.max_outside_dish_bl <= 0 or not getattr(arena, "r", 0):
        return np.zeros(n, bool)
    with np.errstate(invalid="ignore"), _quiet():
        centre = np.nanmedian(pts, axis=1)
    d = arena.dist_to_wall(centre)  # > 0 inside the dish
    if bl_px is not None and np.isfinite(bl_px) and bl_px > 0:
        return np.isfinite(d) & (d < -cp.max_outside_dish_bl * bl_px)
    head = _mean_nodes(pose, roles.head, pts)
    body = _mean_nodes(pose, roles.body, pts)
    tail = _mean_nodes(pose, roles.tail, pts)
    bl = float("nan")
    if head is not None and body is not None and tail is not None:
        inside = np.isfinite(d) & (d >= 0)
        if inside.sum() >= 10:
            bl, _ = _path_length(head[inside], body[inside], tail[inside], cp.body_length_percentile)
    if not np.isfinite(bl):
        bl = fallback_bl
    if not np.isfinite(bl) or bl <= 0:
        bl = 0.12 * arena.r  # a stage 47 tadpole in a 14 cm dish is ~1/8 of the dish radius
    return np.isfinite(d) & (d < -cp.max_outside_dish_bl * bl)


def _dish_bl(pose: PoseData, pts: np.ndarray, params: AnalysisParams, arena, fallback_bl: float) -> float:
    """The body length outside_dish uses: from the detections inside the dish, else fallback_bl, else 0.12 x
    the dish radius."""
    roles, cp = params.nodes, params.cleaning
    with np.errstate(invalid="ignore"), _quiet():
        d = arena.dist_to_wall(np.nanmedian(pts, axis=1))
    head, body, tail = (_mean_nodes(pose, r, pts) for r in (roles.head, roles.body, roles.tail))
    bl = float("nan")
    if head is not None and body is not None and tail is not None:
        inside = np.isfinite(d) & (d >= 0)
        if inside.sum() >= 10:
            bl, _ = _path_length(head[inside], body[inside], tail[inside], cp.body_length_percentile)
    if not np.isfinite(bl):
        bl = fallback_bl
    return bl if np.isfinite(bl) and bl > 0 else 0.12 * arena.r


def second_inside_dish(pose: PoseData, params: AnalysisParams, arena,
                       fallback_bl: float = float("nan")) -> tuple[PoseData, np.ndarray]:
    """Tracked with two detections per frame (-n 2): where the stronger one lies outside the dish
    (outside_dish) and the second one inside it, the second is the tadpole, so the two swap. Returns the
    pose (unchanged when there is nothing to swap) and the (n,) bool frames swapped.
    Why: an object beside the dish can score higher than the tadpole on
    the bright green. The stronger detection was used and, outside the dish, dropped, so the frame counted as not seen
    while the video shows the tadpole. cleaning.second_inside_dish."""
    n = len(pose.points)
    none = np.zeros(n, bool)
    cp = params.cleaning
    if (not getattr(cp, "second_inside_dish", False) or pose.alt_points is None or arena is None
            or cp.max_outside_dish_bl <= 0 or not getattr(arena, "r", 0)):
        return pose, none

    def masked(points, scores):
        p = points.copy()
        p[~(scores >= cp.min_point_score)] = np.nan
        return p

    pts, apts = masked(pose.points, pose.scores), masked(pose.alt_points, pose.alt_scores)
    bl = _dish_bl(pose, pts, params, arena, fallback_bl)
    off = outside_dish(pose, pts, params, arena, bl_px=bl)
    if not off.any():
        return pose, none
    a_det = np.isfinite(apts).any(axis=(1, 2))
    swap = off & a_det & ~outside_dish(pose, apts, params, arena, bl_px=bl)
    if not swap.any():
        return pose, none
    import dataclasses

    def swapped(a, b):
        if a is None or b is None:
            return a, b
        a2, b2 = a.copy(), b.copy()
        a2[swap], b2[swap] = b[swap], a[swap]
        return a2, b2

    p, ap = swapped(pose.points, pose.alt_points)
    s, as_ = swapped(pose.scores, pose.alt_scores)
    i, ai = swapped(pose.instance_scores, pose.alt_instance_scores)
    return dataclasses.replace(pose, points=p, alt_points=ap, scores=s, alt_scores=as_, instance_scores=i,
                               alt_instance_scores=ai), swap


def clean_pose(pose: PoseData, params: AnalysisParams, fallback_bl: float = float("nan"),
               arena=None) -> CleanPose:
    """fallback_bl: body length in px to use when the detections don't give one (the tadpole
    is almost never seen in the window), e.g. nominal_body_length_mm x the dish's px per mm.
    arena: the dish (layout.arena); detections far outside it are dropped (see
    cleaning.max_outside_dish_bl)."""
    roles, cp = params.nodes, params.cleaning
    fps = params.fps or pose.fps
    if not fps:
        raise ValueError("Frame rate unknown: video not found. Set `fps:` in the analysis config.")
    if cp.excursion_points not in ("visible", "body"):
        raise ValueError(f"cleaning.excursion_points must be 'visible' or 'body', not {cp.excursion_points!r}")
    if cp.position_fallback not in ("offset", "jump"):
        raise ValueError(f"cleaning.position_fallback must be 'offset' or 'jump', not {cp.position_fallback!r}")
    # rules tuned in frames: the same time at any frame rate, or (old) the same frame count
    dense_gap = frames_for(KEEP_DENSE_GAP_S, fps) if cp.frame_rules_in_seconds else KEEP_DENSE_GAP
    short_run = frames_for(FLICKER_SHORT_RUN_S, fps) if cp.frame_rules_in_seconds else FLICKER_SHORT_RUN
    pts = pose.points.copy()
    sc = pose.scores.copy()
    low = ~(sc >= cp.min_point_score)
    pts[low] = np.nan
    sc[low] = np.nan
    qc: dict = {}

    # ---- detections outside the dish (objects beside it, rim glare, mirror images in the wall)
    det = np.isfinite(pts).any(axis=(1, 2))
    off_dish = outside_dish(pose, pts, params, arena, fallback_bl)
    if off_dish.any():
        pts[off_dish] = np.nan
        sc[off_dish] = np.nan
    qc["frac_detections_outside_dish"] = float(off_dish.sum() / det.sum()) if det.any() else 0.0
    pts_before_runs = pts.copy()  # body-length fallback if nothing trustworthy is left
    body_all = _mean_nodes(pose, roles.body, pts)  # every in-dish detection, for the flicker-spot check

    # ---- whole runs of low-confidence detections (dish marks, bubbles, reflections)
    if pose.instance_scores is not None and cp.min_run_score > 0:
        inst = np.where(off_dish, np.nan, pose.instance_scores)
        drop = low_confidence_runs(inst, int(round(cp.max_gap_s * fps)), cp.min_run_score,
                                   int(round(cp.keep_confident_s * fps)), cp.keep_confident_score, dense_gap)
        n_det = int(np.isfinite(inst).sum())
        pts[drop] = np.nan
        sc[drop] = np.nan
        qc["frac_detections_dropped_low_confidence"] = float(drop.sum() / n_det) if n_det else 0.0

    # ---- eye swaps: enforce one consistent left/right convention
    le = pose.node_names.index(roles.left_eye) if roles.left_eye in pose.node_names else None
    re = pose.node_names.index(roles.right_eye) if roles.right_eye in pose.node_names else None
    body0 = _mean_nodes(pose, roles.body, pts)
    eye_sign = 1
    n_swaps = 0
    if le is not None and re is not None and body0 is not None:
        mid = (pts[:, le] + pts[:, re]) / 2
        fwd = (mid - body0) * [1, -1]  # math orientation (y up)
        lvec = (pts[:, le] - mid) * [1, -1]
        s = np.sign(_cross(fwd, lvec))
        ok = np.isfinite(s) & (s != 0)
        if ok.any():
            # dorsal view: the anatomical left eye is counter-clockwise of the heading
            expected = 1 if params.view == "dorsal" else -1
            majority = 1 if (s[ok] > 0).sum() >= (s[ok] < 0).sum() else -1
            eye_sign = majority * expected  # -1 => labels follow image-left, not anatomy
            if cp.fix_eye_swaps:
                swap = ok & (s != majority)
                n_swaps = int(swap.sum())
                pts[swap, le], pts[swap, re] = pts[swap, re].copy(), pts[swap, le].copy()
    qc["eye_swaps_fixed"] = n_swaps
    qc["eye_label_convention"] = "anatomical" if eye_sign == 1 else "mirrored"

    # ---- landmarks
    head = _mean_nodes(pose, roles.head, pts)
    if head is None or np.isfinite(head).all(axis=1).sum() == 0:
        # no head point anywhere (e.g. the tadpole is never visible, or every detection was
        # dropped as low-confidence): try the fallback nodes, but keep an all-missing head when
        # the skeleton has none (skeleton v2 has no melanocyte) - the trial is still analysed
        # (nothing visible), it must not fail as if the skeleton were wrong
        fb = _mean_nodes(pose, roles.head_fallback, pts)
        if fb is not None:
            head = fb
    elif roles.head_fallback:
        fb = _mean_nodes(pose, roles.head_fallback, pts)
        if fb is not None:
            miss = ~np.isfinite(head).all(axis=1)
            head[miss] = fb[miss]
    body = _mean_nodes(pose, roles.body, pts)
    tail = _mean_nodes(pose, roles.tail, pts)
    if head is None or body is None:
        raise ValueError(
            f"Skeleton nodes {pose.node_names} do not match the configured head/body roles; "
            "edit `nodes:` in the analysis config."
        )
    if tail is None:
        tail = np.full_like(body, np.nan)
    tail_mid = _mean_nodes(pose, roles.tail_mid, pts) if roles.tail_mid else None
    if tail_mid is not None and not np.isfinite(tail_mid).any():
        tail_mid = None  # node exists but was never placed (e.g. not predicted)

    # ---- body length (path length head->body->tail; robust to bending)
    def _body_length(h: np.ndarray, b: np.ndarray, t: np.ndarray) -> tuple[float, str | None]:
        return _path_length(h, b, t, cp.body_length_percentile)

    bl, note = _body_length(head, body, tail)

    def _eye(pp, i):
        return pp[:, i].copy() if i is not None else None

    size_points = {"head": head.copy(), "body": body.copy(), "tail": tail.copy(), "left_eye": _eye(pts, le),
                   "right_eye": _eye(pts, re)}
    if not np.isfinite(bl):
        # e.g. a light/dark trial where the tadpole never entered the visible area and the only
        # detections were dropped as low-confidence: their shape still gives a usable scale
        h0 = _mean_nodes(pose, roles.head, pts_before_runs)
        if h0 is None or not np.isfinite(h0).all(axis=1).any():
            h0 = _mean_nodes(pose, roles.head_fallback, pts_before_runs)
        b0 = _mean_nodes(pose, roles.body, pts_before_runs)
        t0 = _mean_nodes(pose, roles.tail, pts_before_runs)
        if h0 is not None and b0 is not None:
            t0 = np.full_like(b0, np.nan) if t0 is None else t0
            bl, _ = _body_length(h0, b0, t0)
            note = "too few confident detections: BL estimated from all detections"
            size_points = {"head": h0.copy(), "body": b0.copy(), "tail": t0.copy(),
                           "left_eye": _eye(pts_before_runs, le), "right_eye": _eye(pts_before_runs, re)}
    if not np.isfinite(bl) and np.isfinite(fallback_bl) and fallback_bl > 0:
        # e.g. a light/dark trial spent entirely in the dark with a model that (rightly) finds
        # nothing: still analysed (ROI time 0), with movement measures empty
        bl = float(fallback_bl)
        note = (f"tadpole (almost) never detected: BL set to a nominal {cp.nominal_body_length_mm:g} mm "
                "from the dish scale")
    if not np.isfinite(bl):
        raise ValueError("Too few tracked frames to estimate body length (and no dish scale for a nominal one: "
                         "set arena_diameter_mm)")
    if note:
        qc["body_length_note"] = note

    # ---- outliers, gaps, smoothing
    max_gap = int(round(cp.max_gap_s * fps))
    win = int(round(cp.smooth_window_s * fps))
    # brief teleports to a look-alike and back: drop the whole detection in those frames. Followed on a
    # place every detection has (median of its visible points): a look-alike that keeps the eyes but
    # loses the gut point would pass a gut-only check, and the eyes decide the zone
    if cp.excursion_points == "visible":
        with np.errstate(invalid="ignore"), _quiet():
            exc_xy = np.nanmedian(pts, axis=1)
    else:
        exc_xy = body
    exc = short_excursions(exc_xy, cp.max_jump_bl * bl, max(1, int(round(cp.max_excursion_s * fps))), max_gap)
    if exc.any():
        pts[exc] = np.nan
        sc[exc] = np.nan
        head, body, tail = head.copy(), body.copy(), tail.copy()
        head[exc] = body[exc] = tail[exc] = np.nan
        if tail_mid is not None:
            tail_mid = tail_mid.copy()
            tail_mid[exc] = np.nan
    qc["frac_frames_excursions_removed"] = float(exc.mean()) if len(exc) else 0.0
    # a fixed spot where detections flicker on and off (a mark on the dish): reported, and
    # left out if cleaning.drop_flicker_spots
    # checked on all in-dish detections: the low-confidence step has often already removed most of a
    # look-alike's frames, hiding how often it flickers
    fs = flicker_spot(body_all if body_all is not None else body, pose.instance_scores, bl, short_run)
    qc["flicker_spot_frac"] = fs["frac"] if fs else 0.0
    if fs:
        qc["flicker_spot_x"], qc["flicker_spot_y"] = round(fs["x"]), round(fs["y"])
        qc["flicker_spot_dropped"] = bool(cp.drop_flicker_spots)
        if cp.drop_flicker_spots:
            m = fs["mask"] | flicker_satellites(head, body, fs, bl, fps, fs["mask"])
            qc["flicker_spot_frac_dropped"] = float(m.sum() / max(1, np.isfinite(body_all).all(axis=1).sum()))
            pts[m] = np.nan
            sc[m] = np.nan
            head, body, tail = head.copy(), body.copy(), tail.copy()
            head[m] = body[m] = tail[m] = np.nan
            if tail_mid is not None:
                tail_mid = tail_mid.copy()
                tail_mid[m] = np.nan
    out = {}
    jump_gap = max_gap if cp.jump_neighbours_within_gap else None
    parts = [("head", head), ("body", body), ("tail", tail)] + ([("tail_mid", tail_mid)] if tail_mid is not None else [])
    for name, arr in parts:
        arr = remove_jumps(arr, cp.max_jump_bl * bl, jump_gap)
        out[name] = arr
    eyes = {}
    for name, idx in (("left_eye", le), ("right_eye", re)):
        eyes[name] = remove_jumps(pts[:, idx], cp.max_jump_bl * bl, jump_gap) if idx is not None else None

    position = _position(out["head"], out["body"], pts, roles.position, cp.position_fallback, max_gap)
    raw_valid = np.isfinite(position).all(axis=1)

    # gaps are filled only where the tadpole could have swum the distance in the time
    step = cp.max_speed_bl_s * bl / fps if cp.max_speed_bl_s > 0 else 0.0
    near = cp.max_jump_bl * bl
    quick, quick_win = {}, int(round(cp.tail_smooth_window_s * fps))
    for name in out:
        out[name], _ = interpolate_gaps(out[name], max_gap, step, near)
        quick[name] = smooth(out[name], min(quick_win, win))
        out[name] = smooth(out[name], win)
    for name in eyes:
        if eyes[name] is not None:
            eyes[name], _ = interpolate_gaps(eyes[name], max_gap, step, near)
            eyes[name] = smooth(eyes[name], win)
    position, interp = interpolate_gaps(position, max_gap, step, near)
    position = smooth(position, win)

    with np.errstate(invalid="ignore"), _quiet():
        mean_score = np.nanmean(sc, axis=1)

    qc.update(
        frac_frames_tracked=float(raw_valid.mean()) if len(raw_valid) else 0.0,
        frac_frames_interpolated=float(interp.mean()) if len(interp) else 0.0,
        frac_frames_missing=float((~np.isfinite(position).all(axis=1)).mean()) if len(position) else 1.0,
        mean_point_score=float(np.nanmean(mean_score)) if np.isfinite(mean_score).any() else float("nan"),
        body_length_px=bl,
        max_instances_in_frame=pose.n_candidates_max,
    )
    return CleanPose(
        fps=float(fps), head=out["head"], body=out["body"], tail=out["tail"], position=position,
        left_eye=eyes["left_eye"], right_eye=eyes["right_eye"], body_length_px=bl,
        interpolated=interp, raw_valid=raw_valid, mean_score=mean_score, qc=qc, eye_sign=eye_sign,
        tail_mid=out.get("tail_mid"), size_points=size_points, quick=quick,
    )


def _position(head: np.ndarray, body: np.ndarray, pts: np.ndarray, mode: str, fallback: str = "jump",
              max_gap: int = 0) -> np.ndarray:
    """fallback (head_body_mid, frames with only one of head / gut point): "jump" = that point
    itself (in earlier versions); "offset" = see _midpoint_from_one."""
    if mode == "head":
        return head.copy()
    if mode == "body":
        return body.copy()
    if mode == "all_nodes":
        with np.errstate(invalid="ignore"), _quiet():
            return np.nanmean(pts, axis=1)
    if mode == "head_body_mid":
        pos = (head + body) / 2
        # fall back to whichever landmark is available
        miss = ~np.isfinite(pos).all(axis=1)
        pos[miss] = np.where(np.isfinite(head[miss]).all(axis=1, keepdims=True), head[miss], body[miss])
        if fallback == "offset":
            _midpoint_from_one(pos, head, body, max_gap)
        return pos
    raise ValueError(f"Unknown position mode: {mode}")


def _midpoint_from_one(pos: np.ndarray, head: np.ndarray, body: np.ndarray, max_gap: int) -> None:
    """In frames where only the head or only the gut point is seen, put the position (in place)
    where the head-gut midpoint is: the seen point plus / minus half the head->gut vector of the
    nearest frame with both points, taken only from the same run of sightings (frames with either
    point, gaps up to max_gap frames bridged), so the body's pose is known from a moment ago.
    Without it, the position jumped by half a body length each time one point was lost or found
    (e.g. the eyes going dark first at the light/dark border: a speed spike, a false swim start).
    A run in which the two are never seen together keeps the seen point (no jump inside it)."""
    hok = np.isfinite(head).all(axis=1)
    bok = np.isfinite(body).all(axis=1)
    both, one = np.flatnonzero(hok & bok), np.flatnonzero(hok ^ bok)
    if not len(both) or not len(one):
        return
    seen = np.flatnonzero(hok | bok)
    run_id = np.full(len(pos), -1)
    run_id[seen] = np.cumsum(np.r_[True, np.diff(seen) > max_gap + 1])
    k = np.searchsorted(both, one)  # both[k - 1] < one < both[k]
    prv, nxt = both[np.clip(k - 1, 0, len(both) - 1)], both[np.clip(k, 0, len(both) - 1)]
    ok_p = (k > 0) & (run_id[prv] == run_id[one])
    ok_n = (k < len(both)) & (run_id[nxt] == run_id[one])
    use_p = ok_p & (~ok_n | (one - prv <= nxt - one))  # the nearer one; the earlier one on a tie
    src = np.where(use_p, prv, nxt)
    sel = ok_p | ok_n
    f, src = one[sel], src[sel]
    half = 0.5 * (body[src] - head[src])  # head -> midpoint
    pos[f] = np.where(hok[f][:, None], head[f] + half, body[f] - half)
