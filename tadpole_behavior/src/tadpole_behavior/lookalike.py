"""Look-alikes found in the video: a spot the track sat on that looks the same when the tadpole is elsewhere.

Why this is needed. The model judges one picture at a time. In light/dark the tadpole is out of
sight over the dark for most of the trial; in those frames there is no tadpole to find, and a speck, a shadow or
glare that looks a little like one is the best guess. Every dish and session brings new ones, so more training
only teaches the model the marks it has seen (and teaching it to doubt makes it doubt resting tadpoles). The decisive fact is not in any single picture: a mark is fixed to the dish and is still there while the
tadpole swims somewhere else. The track-only rules (review.stuck_spots) need a mark beyond the wall, a low score
with a bent "body", or 100+ returns; a mark inside the dish with a fair score, or one picked up for only ~20 s,
passes them.

The check, for every spot where the head sat for SPOT_MIN_S or more in all (within SPOT_R_BL body lengths):
  Q    = how much the spot looks different when the track is on it than when the tadpole is swimming elsewhere
         (at least AWAY_BL body lengths off), relative to how much it varies when the tadpole is away: each
         pixel's difference in units of that pixel's spread over the "away" frames (standard deviation, so glare
         and reflections that flicker in the wall count as the spot's normal variation), the largest 2 %.
         A real tadpole: the spot is empty once it swims off (Q large). A mark: there either way (Q near 1).
  Q_bg = the same against the trial's background picture (median of 60 frames over the whole video, in which a
         fixed mark appears and a tadpole that moved around does not). Used when the tadpole is never seen
         elsewhere.
A spot is a look-alike when Q < Q_MAX. With Q not measurable and Q_bg low it is only listed as possible (a
tadpole lying still for most of the video is in the background too). A look-alike's frames are treated as not
seen, like a mark written into the layout by hand (review.hand_marked_spots), BEFORE the gap rules, so a mark
can no longer anchor "rested unseen" or bridged time.

Marks checked by eye have Q below 1.6; real tadpoles, among them resting GvL tadpoles beside flickering wall
reflections, have Q above 3. The spread is the standard deviation, not the median
deviation: with that, flickering glare lowered real tadpoles' Q too close to that of a rim mark.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

SPOT_MIN_S = 10.0
SPOT_R_BL = 0.35
AWAY_BL = 3.0
AWAY_SPEED_BL_S = 0.5  # "elsewhere": swimming (a mark never swims); stillness allowed if too few such frames
N_AT, N_AWAY = 10, 10  # video frames read per spot for each side
PATCH_BL = 0.8  # half-width of the compared square, body lengths
NEAR_BL = 2.0  # half-width of the square the stretch check looks in (the real tadpole at or beside the mark)
TOP_FRAC = 0.02  # the largest 2 % of pixel differences (about the head's area in the square)
SIGMA_FLOOR = 2.0  # grey levels: the least a pixel is taken to vary
Q_MAX = 2.0  # marks lie below it, every other spot above
Q_BG_MAX = 1.5  # possible look-alike (no frames elsewhere to compare with): marks' Q_bg 1.15-1.46
DROP_R_BL = 0.5  # a look-alike's frames: every detection this close to the spot ...
STRETCH_MIN_S, Q_REAL = 1.0, 2.0  # ... except stretches (>= 1 s) where the video shows the tadpole there,
STRETCH_STEP_S, MAX_STRETCH_READS = 2.0, 150  # looked at every 2 s (at most 150 looks per spot)
# Tracked with two detections per frame (-n 2): in a look-alike's dropped frames the second detection is used
# instead, when its head lies at least this far from every look-alike spot (so it is not the mark again)
SECOND_AWAY_BL = 0.75
SECOND_MIN_SCORE = 0.0  # and its whole-detection score is at least this

FrameReader = Callable[[int], "np.ndarray | None"]  # video frame index (of the joined parts) -> grey image


def frame_reader(videos: list[tuple[str | Path, int]]) -> FrameReader:
    """Reader over one or more consecutive video parts: (path, number of frames) each. Frames are found by their
    own timestamps (io.FrameSeeker): in earlier versions OpenCV's seek read a frame up to 0.5 s away from the
    tracked one on videos that dropped frames."""
    import cv2

    from .io import FrameSeeker

    starts = np.cumsum([0] + [int(n) for _, n in videos])
    caps: dict[int, FrameSeeker] = {}

    def read(i: int):
        k = int(min(max(0, np.searchsorted(starts, i, side="right") - 1), len(videos) - 1))
        if k not in caps:
            caps[k] = FrameSeeker(videos[k][0])
        im = caps[k].read(int(i - starts[k]))
        if im is None:
            return None
        return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im

    return read


def crop(im: np.ndarray, x: float, y: float, h: int) -> np.ndarray:
    """The (2h+1)-pixel square of a grey image centred on (x, y), as float (NaN beyond the picture)."""
    H, W = im.shape[:2]
    x0, y0 = int(round(x)) - h, int(round(y)) - h
    out = np.full((2 * h + 1, 2 * h + 1), np.nan, np.float32)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + 2 * h + 1), min(H, y0 + 2 * h + 1)
    if xb > xa and yb > ya:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = im[ya:yb, xa:xb]
    return out


def _norm(c: np.ndarray) -> np.ndarray:
    """Brightness taken out (the square's median), so a change of exposure does not count."""
    c = np.asarray(c, np.float32)
    return c - np.nanmedian(c) if np.isfinite(c).any() else c


def _usual(crops) -> tuple[np.ndarray, np.ndarray]:
    """(middle, spread) of a spot in many frames; NaN, without a warning, where it lies outside the video's edge."""
    stack = np.array(crops)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(stack, axis=0), np.nanstd(stack, axis=0)


def _top(z: np.ndarray, frac: float) -> float:
    """Mean of the largest `frac` of the values (the tadpole's head fills only a small part of the square)."""
    v = z[np.isfinite(z)]
    if not len(v):
        return float("nan")
    k = max(1, int(round(len(v) * frac)))
    return float(np.mean(np.partition(v, -k)[-k:]))


def scores_from_looks(at: list, away: list | None, bg: np.ndarray | None = None, top_frac: float | None = None,
                      sigma_floor: float | None = None) -> dict:
    """Q and Q_bg from the squares at the spot: `at` (track on the spot), `away` (tadpole elsewhere; >= 4 needed)
    and the background picture's square. Each pixel's difference is measured in units of how much that pixel
    varies while the tadpole is away (standard deviation of the away squares, at least sigma_floor grey levels),
    so flickering reflections in the wall do not count and the dark head on an otherwise steady floor does. (The
    standard deviation, not a robust spread: glare that changes in only some of the away frames must widen the
    spread, or those frames make the away look itself seem to vary a lot and a real tadpole's Q comes out low.)"""
    top_frac = TOP_FRAC if top_frac is None else top_frac
    sigma_floor = SIGMA_FLOOR if sigma_floor is None else sigma_floor
    A = [_norm(a) for a in at]
    B = [_norm(b) for b in away] if away is not None and len(away) >= 4 else None
    g = _norm(bg) if bg is not None else None
    out = {"q": float("nan"), "q_bg": float("nan")}
    if len(A) < 4:
        return out
    if B is not None:
        empty, spread = _usual(B)
        sigma = np.maximum(spread, sigma_floor)
        s_away = float(np.median([_top(np.abs(b - empty) / sigma, top_frac) for b in B]))
        out["q"] = float(np.median([_top(np.abs(a - empty) / sigma, top_frac) for a in A]) / max(s_away, 1.0))
        out.update(_empty=empty, _sigma=sigma, _ref=max(s_away, 1.0))  # for the stretch check (drop_mask)
        if g is not None:
            ref = float(np.median([_top(np.abs(b - g) / sigma, top_frac) for b in B]))
            out["q_bg"] = float(np.median([_top(np.abs(a - g) / sigma, top_frac) for a in A]) / max(ref, 1.0))
    elif g is not None:
        m, spread = _usual(A)
        sigma = np.maximum(spread, sigma_floor)
        ref = float(np.median([_top(np.abs(a - m) / sigma, top_frac) for a in A]))
        out["q_bg"] = float(np.median([_top(np.abs(a - g) / sigma, top_frac) for a in A]) / max(ref, 1.0))
    return out


def look_score(c: np.ndarray, scores: dict, top_frac: float | None = None) -> float:
    """One square against the spot's look while the tadpole is away, relative to the away frames (needs Q's
    internals): >= Q_REAL = the tadpole is there."""
    top_frac = TOP_FRAC if top_frac is None else top_frac
    return _top(np.abs(_norm(c) - scores["_empty"]) / scores["_sigma"], top_frac) / scores["_ref"]


def _pick(idx: np.ndarray, n: int) -> np.ndarray:
    return idx if len(idx) <= n else idx[np.linspace(0, len(idx) - 1, n).round().astype(int)]


def seen_frames(df: pd.DataFrame) -> np.ndarray:
    """Frames where the model really detected the tadpole (not filled in), with a head position."""
    seen = (df["raw_valid"] if "raw_valid" in df else df["valid"]).fillna(False).to_numpy(bool).copy()
    if "interpolated" in df:
        seen &= ~df["interpolated"].fillna(False).to_numpy(bool)
    return seen & np.isfinite(df["head_x_px"].to_numpy(float)) & np.isfinite(df["head_y_px"].to_numpy(float))


def candidate_spots(df: pd.DataFrame, taken: np.ndarray | None = None) -> list[dict]:
    """Spots where the detected head sat SPOT_MIN_S or more in all: x, y, mask (frames at the spot). Frames in
    `taken` (already found as look-alikes) are left out."""
    fps, bl = df.attrs.get("fps"), df.attrs.get("body_length_px", np.nan)
    if not fps or not np.isfinite(bl) or bl <= 0 or "head_x_px" not in df:
        return []
    hx, hy = df["head_x_px"].to_numpy(float), df["head_y_px"].to_numpy(float)
    ok = seen_frames(df)
    if taken is not None:
        ok &= ~np.asarray(taken, bool)
    if ok.sum() < SPOT_MIN_S * fps:
        return []
    cell = 0.25 * bl
    keys, inv, counts = np.unique(np.column_stack([np.floor(hx[ok] / cell), np.floor(hy[ok] / cell)]).astype(int),
                                  axis=0, return_inverse=True, return_counts=True)
    oki = np.flatnonzero(ok)
    spots: list[dict] = []
    for k in np.argsort(-counts)[:40]:
        if counts[k] < 0.3 * SPOT_MIN_S * fps:
            break
        sel = oki[inv.ravel() == k]
        x, y = float(np.median(hx[sel])), float(np.median(hy[sel]))
        if any(np.hypot(x - s["x"], y - s["y"]) < 2 * SPOT_R_BL * bl for s in spots):
            continue
        with np.errstate(invalid="ignore"):
            at = ok & (np.hypot(hx - x, hy - y) <= SPOT_R_BL * bl)
        if at.sum() / fps < SPOT_MIN_S:
            continue
        spots.append({"x": float(np.median(hx[at])), "y": float(np.median(hy[at])), "mask": at, "ok": ok})
    return spots


def grey(bg: np.ndarray | None) -> np.ndarray | None:
    """The background picture as grey, converted as the video frames are (BGR -> grey)."""
    if bg is None or bg.ndim == 2:
        return bg
    import cv2

    return cv2.cvtColor(np.ascontiguousarray(bg, dtype=np.uint8), cv2.COLOR_BGR2GRAY)


def away_frames(df: pd.DataFrame, spot: dict) -> np.ndarray:
    """Frames with the tadpole elsewhere: at least AWAY_BL body lengths off and swimming; any such frames if too
    few swim; none if fewer than N_AWAY."""
    bl = df.attrs["body_length_px"]
    hx, hy = df["head_x_px"].to_numpy(float), df["head_y_px"].to_numpy(float)
    sp = df["speed_bl_s"].to_numpy(float) if "speed_bl_s" in df else np.zeros(len(df))
    with np.errstate(invalid="ignore"):
        far = spot["ok"] & (np.hypot(hx - spot["x"], hy - spot["y"]) >= AWAY_BL * bl)
        away = far & (sp >= AWAY_SPEED_BL_S)
    if away.sum() < 3 * N_AWAY:
        away = far
    return away if away.sum() >= N_AWAY else np.zeros_like(far)


def read_looks(df: pd.DataFrame, spot: dict, read: FrameReader, first_frame: int, h: int) -> dict:
    """The (2h+1)-pixel squares at the spot from N_AT frames on it and N_AWAY frames with the tadpole elsewhere."""
    frame_no = df["frame"].to_numpy(int) if "frame" in df else np.arange(len(df))
    looks = {}
    for kind, mask, n in (("at", spot["mask"], N_AT), ("away", away_frames(df, spot), N_AWAY)):
        looks[kind] = []
        for i in sorted(_pick(np.flatnonzero(mask), n)):
            im = read(first_frame + int(frame_no[i]))
            if im is not None:
                looks[kind].append(crop(im, spot["x"], spot["y"], h))
    return looks


def spot_scores(df: pd.DataFrame, spot: dict, read: FrameReader, first_frame: int,
                bg: np.ndarray | None = None) -> dict:
    """Q and Q_bg for one spot (see the module text). first_frame = the video frame of df's row 0. The squares are
    read NEAR_BL wide; Q uses their middle (PATCH_BL), and the whole square gives the reference for the stretch
    check of drop_mask (is the real tadpole at or beside the spot?)."""
    bl = df.attrs["body_length_px"]
    h = max(3, int(round(PATCH_BL * bl)))
    hn = max(h, int(round(NEAR_BL * bl)))
    looks = read_looks(df, spot, read, first_frame, hn)
    k = hn - h

    def mid(c):
        return c[k:k + 2 * h + 1, k:k + 2 * h + 1]

    g = grey(bg)
    out = scores_from_looks([mid(a) for a in looks["at"]], [mid(b) for b in looks["away"]],
                            crop(g, spot["x"], spot["y"], h) if g is not None else None)
    near = scores_from_looks(looks["at"], looks["away"])
    if "_empty" in near:
        out.update(_near={"_empty": near["_empty"], "_sigma": near["_sigma"], "_ref": near["_ref"]})
    out.update(frames_at=len(looks["at"]), frames_away=len(looks["away"]), _h=h, _hn=hn)
    return out


def is_look_alike(scores: dict) -> bool:
    """Dropped as a look-alike: Q measured and low. Q needs the tadpole seen elsewhere; without it the background
    alone cannot tell a mark from a tadpole that lay still at one spot for most of the video (it is in the
    background too), so that case is only listed (possible)."""
    q = scores.get("q", np.nan)
    return bool(np.isfinite(q) and q < Q_MAX)


def is_possible_look_alike(scores: dict) -> bool:
    """Not measurable against frames elsewhere, but the spot is in the background picture: for a person to check."""
    q, qb = scores.get("q", np.nan), scores.get("q_bg", np.nan)
    return bool(not np.isfinite(q) and np.isfinite(qb) and qb < Q_BG_MAX)


def drop_mask(df: pd.DataFrame, spot: dict, scores: dict, read: FrameReader, first_frame: int) -> tuple[np.ndarray, float]:
    """The frames of a look-alike spot to treat as not seen: every detection within DROP_R_BL of it (the mark's
    points jitter a little beyond the spot radius), except
    stretches (>= STRETCH_MIN_S, looked at every STRETCH_STEP_S) where the video shows the real tadpole there, on
    or beside the mark (within NEAR_BL): the square around the spot then differs from its look while the tadpole
    is elsewhere by Q_REAL or more. Those frames stay the tadpole at the spot, at most about two body lengths off
    (a tadpole can rest one to two body lengths from a rim mark for minutes while the model's one detection
    sits on the mark). Returns (mask, seconds kept as the tadpole)."""
    fps, bl = df.attrs["fps"], df.attrs["body_length_px"]
    hx, hy = df["head_x_px"].to_numpy(float), df["head_y_px"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        mask = spot["ok"] & (np.hypot(hx - spot["x"], hy - spot["y"]) <= DROP_R_BL * bl)
    mask |= spot["mask"]
    near = scores.get("_near")
    hn = scores.get("_hn", scores.get("_h"))
    idx = np.flatnonzero(mask)
    if near is None or not len(idx):
        return mask, 0.0
    frame_no = df["frame"].to_numpy(int) if "frame" in df else np.arange(len(df))
    segs = [s for s in np.split(idx, np.flatnonzero(np.diff(idx) > max(1, int(0.5 * fps))) + 1)
            if (s[-1] - s[0] + 1) / fps >= STRETCH_MIN_S]
    if not segs:
        return mask, 0.0
    # one look every STRETCH_STEP_S along each stretch (at most MAX_STRETCH_READS for the spot); every frame takes
    # the call of the nearest look in its stretch, so a rest that runs straight into the mark's time is split off
    step = max(STRETCH_STEP_S, sum(len(s) for s in segs) / fps / MAX_STRETCH_READS)
    real = np.zeros(len(mask), bool)
    for seg in segs:
        n = max(1, int(np.ceil(len(seg) / fps / step)))
        picks = seg[np.linspace(0, len(seg) - 1, n + 2)[1:-1].round().astype(int)] if n > 1 else seg[[len(seg) // 2]]
        calls = []
        for i in picks:
            im = read(first_frame + int(frame_no[i]))
            calls.append(None if im is None else look_score(crop(im, spot["x"], spot["y"], hn), near) >= Q_REAL)
        got = [(p, c) for p, c in zip(picks, calls) if c is not None]
        if not got:
            continue
        pos = np.array([p for p, _ in got])
        nearest = np.abs(seg[:, None] - pos[None, :]).argmin(axis=1)
        real[seg] = np.array([c for _, c in got])[nearest]
    kept = float((mask & real).sum() / fps)
    return mask & ~real, kept


def video_look_alikes(df: pd.DataFrame, read: FrameReader, first_frame: int, bg: np.ndarray | None = None,
                      taken: np.ndarray | None = None, log: list | None = None) -> list[dict]:
    """Spots that are look-alikes by the video check, as entries like review.stuck_spots (x, y, seconds, share,
    reasons, mask, ...). `log`, if given, gets every checked spot with its scores."""
    fps = df.attrs["fps"]
    found = []
    for s in candidate_spots(df, taken):
        sc = spot_scores(df, s, read, first_frame, bg)
        at = s["mask"]
        kept = 0.0
        # the spot's look while the tadpole is away, for the one-frame checks of SpotLooks
        check = _patch_look(sc)
        if is_look_alike(sc):
            at, kept = drop_mask(df, s, sc, read, first_frame)
            if taken is not None:
                at &= ~np.asarray(taken, bool)
        sc = {k: v for k, v in sc.items() if not k.startswith("_")}
        entry = {"x": s["x"], "y": s["y"], "seconds": round(float(at.sum() / fps), 1),
                 "share": float(at.sum() / max(1, s["ok"].sum())), "kept_as_tadpole_s": round(kept, 1), **sc}
        if log is not None:
            log.append({k: v for k, v in entry.items()} | {"look_alike": is_look_alike(sc),
                                                          "possible": is_possible_look_alike(sc)})
        if is_look_alike(sc):
            bg_note = f"; against the background picture Q_bg {sc['q_bg']:.2f}" if np.isfinite(sc["q_bg"]) else ""
            found.append({**entry, "returns": 0, "score": float("nan"), "bend": float("nan"),
                          "eye_rel": float("nan"), "wall_bl": float("nan"),
                          "reasons": [f"found in the video: the spot looks the same while the tadpole swims elsewhere "
                                      f"(Q = how different it looks: {sc['q']:.2f}, under {Q_MAX:g} = the same{bg_note})"], "mask": at, "_check": check})
    return found


# ----------------------------------------------------------------------------- islands
# A tadpole swims: it cannot vanish and pop up somewhere else without being seen on the way, unless it was out of
# sight (the dark, or missed by the model). A burst of detections with unseen time on both sides (an "island") is
# therefore the pattern of a mark picked up while the real tadpole is out of sight - and also of a real tadpole
# briefly seen. Two things tell them apart:
# - a mark does not move: the head stays put over the whole burst (marks in the database: within 0.26 body
#   lengths; real tadpoles whose bursts looked like a mark in the video moved 3.9-8.5 BL);
# - the video: at the island's own head position, the picture is compared with the same square in nearby frames
#   where the tadpole is clearly elsewhere (Q, as for spots). A mark is there either way (Q near 1); a tadpole is
#   not there once it has gone (Q large). A very pale tadpole can score low too, which is why a moving burst is never taken for a mark.
# Such a speck, picked up in islands of 1-3 frames while the tadpole is in the dark, can turn into a minute or
# more of light time once the ROI gap bridging has joined them; the spot check above never sees it, because it
# holds the track for too short a time in all. The closest real tadpole (lying still in the rim groove): Q 2.85.
ISLAND_MAX_S = SPOT_MIN_S  # a burst of detections at most this long (longer: the spot check's) ...
ISLAND_GAP_S = 0.3  # ... with at least this much unseen time on each side (shorter gaps do not split a burst)
ISLAND_STILL_BL = 0.5  # a mark's burst: every head within this many body lengths of the burst's median head
ISLAND_POOL = 80  # reference frames: the tadpole seen in longer runs, spread over the video
ISLAND_N_REF = 10  # the nearest of them in time with the tadpole AWAY_BL or more from the island's head
ISLAND_PICKS = 3  # frames of an island looked at (its first, middle and last)
ISLAND_Q_MAX = Q_MAX  # below: a look-alike


def find_islands(seen: np.ndarray, fps: float) -> list[np.ndarray]:
    """Bursts of detections (frame indices) at most ISLAND_MAX_S long with at least ISLAND_GAP_S unseen on each
    side (the window's start or end counts as unseen)."""
    idx = np.flatnonzero(np.asarray(seen, bool))
    if not len(idx) or not fps:
        return []
    brk = np.flatnonzero(np.diff(idx) - 1 >= ISLAND_GAP_S * fps)
    runs = np.split(idx, brk + 1)
    return [r for r in runs if (r[-1] - r[0] + 1) / fps <= ISLAND_MAX_S]


def _island_seen(df: pd.DataFrame, taken: np.ndarray | None) -> np.ndarray:
    hx, hy = df["head_x_px"].to_numpy(float), df["head_y_px"].to_numpy(float)
    seen = (df["raw_valid"] if "raw_valid" in df else df["valid"]).fillna(False).to_numpy(bool).copy()
    if "interpolated" in df:
        seen &= ~df["interpolated"].fillna(False).to_numpy(bool)
    seen &= np.isfinite(hx) & np.isfinite(hy)
    if taken is not None:
        seen &= ~np.asarray(taken, bool)
    return seen


def island_scores(df: pd.DataFrame, read: FrameReader, first_frame: int, taken: np.ndarray | None = None) -> list[dict]:
    """Every island with how far its head moved (`moved_bl`: the farthest head from the island's median head) and,
    for still islands (moved_bl <= ISLAND_STILL_BL), its Q: the median over up to ISLAND_PICKS of its frames, each
    looked at at its own head position against the ISLAND_N_REF nearest reference frames with the tadpole
    elsewhere. Q is NaN for a moving island (not looked at) and when fewer than 4 reference frames exist: either
    way the island is kept. Each reference frame is read once."""
    fps, bl = df.attrs.get("fps"), df.attrs.get("body_length_px", np.nan)
    if not fps or not np.isfinite(bl) or bl <= 0 or "head_x_px" not in df:
        return []
    seen = _island_seen(df, taken)
    isl = find_islands(seen, fps)
    if not isl:
        return []
    hx, hy = df["head_x_px"].to_numpy(float), df["head_y_px"].to_numpy(float)
    frame_no = df["frame"].to_numpy(int) if "frame" in df else np.arange(len(df))
    moved = [float(np.max(np.hypot(hx[r] - np.median(hx[r]), hy[r] - np.median(hy[r]))) / bl) for r in isl]
    # references: every frame the tadpole is seen except the still islands (the suspects). Moving islands are the
    # tadpole, and keeping them keeps the references close in time 
    suspect = np.zeros(len(df), bool)
    for r, mv in zip(isl, moved):
        suspect[r] = mv <= ISLAND_STILL_BL
    pool = _pick(np.flatnonzero(seen & ~suspect), ISLAND_POOL)
    if len(pool) < 4:  # the tadpole is only ever seen in still bursts: the other islands are the references
        pool = _pick(np.flatnonzero(seen), ISLAND_POOL)
    h = max(3, int(round(PATCH_BL * bl)))
    picks = [_pick(r, ISLAND_PICKS) if mv <= ISLAND_STILL_BL else np.array([], int) for r, mv in zip(isl, moved)]
    need: dict[int, list[tuple[int, int]]] = {}  # pool frame -> [(island, pick)]
    refs: dict[tuple[int, int], list[int]] = {}
    for k, pk in enumerate(picks):
        for i in pk:
            with np.errstate(invalid="ignore"):
                far = pool[np.hypot(hx[pool] - hx[i], hy[pool] - hy[i]) >= AWAY_BL * bl]
            far = far[np.argsort(np.abs(far - i), kind="stable")][:ISLAND_N_REF]
            refs[(k, int(i))] = [int(j) for j in far]
            for j in far:
                need.setdefault(int(j), []).append((k, int(i)))
    away: dict[tuple[int, int], list[np.ndarray]] = {key: [] for key in refs}
    for j, users in need.items():
        im = read(first_frame + int(frame_no[j]))
        if im is None:
            continue
        for k, i in users:
            away[(k, i)].append(_norm(crop(im, hx[i], hy[i], h)))
    out = []
    for k, (r, pk) in enumerate(zip(isl, picks)):
        qs = []
        for i in pk:
            B = away[(k, int(i))]
            if len(B) < 4:
                continue
            im = read(first_frame + int(frame_no[i]))
            if im is None:
                continue
            empty, spread = _usual(B)
            sigma = np.maximum(spread, SIGMA_FLOOR)
            ref = float(np.median([_top(np.abs(b - empty) / sigma, TOP_FRAC) for b in B]))
            qs.append(_top(np.abs(_norm(crop(im, hx[i], hy[i], h)) - empty) / sigma, TOP_FRAC) / max(ref, 1.0))
        prev = np.flatnonzero(seen[:r[0]])
        out.append({"frames": r, "x": float(np.median(hx[r])), "y": float(np.median(hy[r])),
                    "start": int(r[0]), "n": int(len(r)), "seconds": round(len(r) / fps, 2),
                    "moved_bl": round(moved[k], 3), "still": bool(moved[k] <= ISLAND_STILL_BL),
                    "q": float(np.median(qs)) if qs else float("nan"), "looks": len(qs),
                    "unseen_before_s": round((r[0] - 1 - prev[-1]) / fps, 2) if len(prev) else float("nan")})
    return out


def island_look_alikes(df: pd.DataFrame, read: FrameReader, first_frame: int, taken: np.ndarray | None = None,
                       log: list | None = None) -> list[dict]:
    """Still islands the video shows are not the tadpole (Q < ISLAND_Q_MAX), grouped by place (within 2 SPOT_R_BL), as
    entries like video_look_alikes (x, y, seconds, share, reasons, mask; island=True). `log`, if given, gets every
    island checked (without its frames)."""
    fps, bl = df.attrs.get("fps"), df.attrs.get("body_length_px", np.nan)
    checked = island_scores(df, read, first_frame, taken)
    seen_n = max(1, int(_island_seen(df, taken).sum())) if checked else 1
    groups: list[dict] = []
    for s in checked:
        bad = bool(s["still"] and np.isfinite(s["q"]) and s["q"] < ISLAND_Q_MAX)
        if log is not None:
            log.append({k: v for k, v in s.items() if k != "frames"} | {"look_alike": bad})
        if not bad:
            continue
        g = next((g for g in groups if np.hypot(g["x"] - s["x"], g["y"] - s["y"]) < 2 * SPOT_R_BL * bl), None)
        if g is None:
            g = {"x": s["x"], "y": s["y"], "mask": np.zeros(len(df), bool), "qs": [], "n_islands": 0}
            groups.append(g)
        g["mask"][s["frames"]] = True
        g["qs"].append(s["q"])
        g["n_islands"] += 1
    found = []
    for g in groups:
        n = int(g["mask"].sum())
        found.append({"x": g["x"], "y": g["y"], "seconds": round(n / fps, 1), "share": n / seen_n,
                      "returns": g["n_islands"], "score": float("nan"), "bend": float("nan"), "eye_rel": float("nan"),
                      "wall_bl": float("nan"), "island": True, "q": float(np.median(g["qs"])),
                      "reasons": [f"found in the video: {g['n_islands']} burst{'s' if g['n_islands'] != 1 else ''} of detections out of nowhere "
                                  f"(at most {ISLAND_MAX_S:.0f} s, unseen before and after) that did not move and "
                                  f"where the video shows no tadpole (Q {min(g['qs']):.2f}-{max(g['qs']):.2f})"],
                      "mask": g["mask"]})
    return found


# Short bursts the track JUMPS to. cleaning.max_excursion_s drops a burst of up to 0.5 s the track
# jumps to and back from, to where it left. A burst it jumps to and does not come back from there (the tadpole was
# lost after it, or had moved meanwhile) was kept. In the videos looked at, every such burst of 0.5 s or less reached
# or left by a jump of JUMP_BL or more faster than cleaning.max_speed_bl_s was a mark, none the tadpole:
#   - a speck, bump or droplet in the rim;
#   - the equipment beside the dish, seen through it;
#   - a speck in the water, and drifting bubbles.
# Such a burst can make a false 1-6 frame ROI visit in light/dark, or, held as the last sighting before a long
# gap, have that gap counted in the light. The islands' video check (Q) misses the drifting bubbles and the
# equipment's changing display. A head dip or a
# fast swim is followed frame by frame and never jumps, and the short visits out of nowhere (unseen before and after)
# were the tadpole poking into the light at the border. So a
# still burst (head within ISLAND_STILL_BL) of at most JUMP_BURST_MAX_S reached or left by such a jump is not the
# tadpole; its other end is such a jump, ISLAND_GAP_S or more unseen, or the window's edge. The one moving burst
# (a detection mixed between the tadpole and the mark beside it) is kept.
JUMP_BURST_MAX_S = 0.5
JUMP_BL = 1.5


def jump_bursts(seen: np.ndarray, pos: np.ndarray, fps: float, bl: float, max_speed_bl_s: float
                ) -> list[tuple[np.ndarray, bool, bool]]:
    """Bursts of detections (frame indices) at most JUMP_BURST_MAX_S long that the head reaches or leaves by a jump
    of JUMP_BL or more faster than max_speed_bl_s, as (frames, came by a jump, left by a jump); the burst's other end
    is such a jump, ISLAND_GAP_S or more unseen, or the window's edge. pos: the head per frame (the raw detection,
    so a one-frame jump is not smoothed away)."""
    idx = np.flatnonzero(np.asarray(seen, bool) & np.isfinite(pos).all(axis=1))
    if len(idx) < 2 or not fps or not np.isfinite(bl) or bl <= 0 or not max_speed_bl_s:
        return []
    dt = np.diff(idx) / fps
    step = np.hypot(*np.diff(pos[idx], axis=0).T) / bl
    tele = (step >= JUMP_BL) & (step / dt > max_speed_bl_s)
    cut = tele | (np.diff(idx) - 1 >= ISLAND_GAP_S * fps)
    out = []
    for a, b in zip(np.r_[0, np.flatnonzero(cut) + 1], np.r_[np.flatnonzero(cut), len(idx) - 1]):
        came, left = bool(a > 0 and tele[a - 1]), bool(b < len(idx) - 1 and tele[b])
        if (came or left) and (idx[b] - idx[a] + 1) / fps <= JUMP_BURST_MAX_S:
            out.append((idx[a:b + 1], came, left))
    return out


def jump_look_alikes(df: pd.DataFrame, params, raw_head: np.ndarray | None = None,
                     taken: np.ndarray | None = None, log: list | None = None) -> list[dict]:
    """Still short bursts the track jumps to (jump_bursts; see above), grouped by place (within 2 SPOT_R_BL), as entries
    like island_look_alikes (x, y, seconds, share, reasons, mask; island=True, jumped=True). raw_head: the raw head per
    frame (head_points); else the analysed head. `log`, if given, gets every burst (without its frames)."""
    fps, bl = df.attrs.get("fps"), df.attrs.get("body_length_px", np.nan)
    if not fps or not np.isfinite(bl) or bl <= 0 or "head_x_px" not in df:
        return []
    seen = _island_seen(df, taken)
    pos = np.column_stack([df["head_x_px"].to_numpy(float), df["head_y_px"].to_numpy(float)])
    if raw_head is not None and len(raw_head) == len(df):
        ok = np.isfinite(raw_head).all(axis=1)
        pos[ok] = raw_head[ok]
    bursts = jump_bursts(seen, pos, fps, bl, float(getattr(params.cleaning, "max_speed_bl_s", 0) or 0))
    groups: list[dict] = []
    for r, came, left in bursts:
        mx, my = np.median(pos[r], axis=0)
        moved = float(np.max(np.hypot(pos[r, 0] - mx, pos[r, 1] - my)) / bl)
        bad = moved <= ISLAND_STILL_BL
        if log is not None:
            log.append({"start": int(r[0]), "n": int(len(r)), "seconds": round(len(r) / fps, 3), "x": round(float(mx), 1),
                        "y": round(float(my), 1), "moved_bl": round(moved, 3), "came_by_jump": came,
                        "left_by_jump": left, "look_alike": bad})
        if not bad:
            continue
        g = next((g for g in groups if np.hypot(g["x"] - mx, g["y"] - my) < 2 * SPOT_R_BL * bl), None)
        if g is None:
            g = {"x": float(mx), "y": float(my), "mask": np.zeros(len(df), bool), "n": 0}
            groups.append(g)
        g["mask"][r] = True
        g["n"] += 1
    seen_n = max(1, int(seen.sum()))
    found = []
    for g in groups:
        n = int(g["mask"].sum())
        found.append({"x": g["x"], "y": g["y"], "seconds": round(n / fps, 2), "share": n / seen_n, "returns": g["n"],
                      "score": float("nan"), "bend": float("nan"), "eye_rel": float("nan"), "wall_bl": float("nan"),
                      "island": True, "jumped": True, "q": float("nan"),
                      "reasons": [f"{g['n']} short burst{'s' if g['n'] != 1 else ''} of detections (at most {JUMP_BURST_MAX_S:g} s) that the track "
                                  f"jumped to or from faster than a tadpole swims ({JUMP_BL:g} body lengths or more "
                                  "within a frame or two) and that did not move: a mark, not the tadpole"],
                      "mask": g["mask"]})
    return found


# Too small to be the tadpole. Example: two tiny water
# bubbles drifting near the middle of the dish held the track while the tadpole lay in the
# rim channel, unseen. The track got onto them by jumping several body lengths in a frame or two (far faster than a
# tadpole swims) or after the tadpole was lost, and every detection on them was about a third of the tadpole: eye
# distance 0.2-0.3x, eyes to gut 0.2-0.4x, eyes to tail tip 0.4-0.5x the tadpole's usual, confidence 0.42-0.53 (the
# tadpole 0.83). The checks above passed them: the bubbles drift (~3 px/s), so in the frames compared they had moved
# on and the square looked emptied (Q 5.3 and 8.0, as for a tadpole that swam off), and each stay outlasted the
# short-excursion rule (cleaning.max_excursion_s, 0.5 s). Body size and eye distance were measured but never used to
# reject a detection. So the track is cut into pieces wherever the head moves faster than cleaning.max_speed_bl_s
# or the tadpole is unseen for SMALL_GAP_S or more and then seen SMALL_JUMP_BL or more away, and a piece is not the
# tadpole when both its ends are jumps of SMALL_JUMP_BL or more (or the window's edge), it stays put, is held at low
# confidence and is far smaller than the eye distance and length of the tadpole. (A
# tadpole seen side-on or tilted in the rim, or a detection mixed with a mark beside it, is larger in one
# measure, confident, or swum to.)
SMALL_REL = 0.6  # a small detection: eye distance under this x the tadpole's usual, and eyes->gut or eyes->tail tip
SMALL_MAX_REL = 1.0  # too (each one measured under SMALL_REL), none of the three over this ...
SMALL_SHARE = 0.8  # ... in at least this share of the piece's detections
SMALL_MIN_S = 0.5  # a piece at least this long (shorter: cleaning.max_excursion_s already drops a jump and back)
SMALL_MAX_SCORE = 0.6  # median confidence of the piece's detections under this
SMALL_STILL_BL = 1.0  # every head of the piece within this many body lengths of its median head
SMALL_GAP_S = ISLAND_GAP_S  # unseen this long, then seen SMALL_JUMP_BL or more away, cuts the track (so does a
SMALL_JUMP_BL = 1.5  # step faster than cleaning.max_speed_bl_s); an end is a jump when this far or more


def small_look_alikes(df: pd.DataFrame, params, raw_head: np.ndarray | None = None,
                      taken: np.ndarray | None = None, log: list | None = None) -> list[dict]:
    """Pieces of the track that are not the tadpole because they are far too small (see above), as entries like
    island_look_alikes (x, y, seconds, share, reasons, mask; island=True, small=True). raw_head: the raw head point
    per frame (head_points), for the steps between sightings; else the analysed head. `log`, if given, gets every
    piece with small detections in it (without its frames)."""
    from .morphology import shape_columns

    fps, bl = df.attrs.get("fps"), df.attrs.get("body_length_px", np.nan)
    if not fps or not np.isfinite(bl) or bl <= 0 or "head_x_px" not in df or "eye_sep_rel" not in df:
        return []
    n = len(df)
    det = df["valid"].fillna(False).to_numpy(bool).copy()
    if "interpolated" in df:
        det &= ~df["interpolated"].fillna(False).to_numpy(bool)
    hx, hy = df["head_x_px"].to_numpy(float), df["head_y_px"].to_numpy(float)
    pos = np.column_stack([hx, hy])
    if raw_head is not None and len(raw_head) == n:
        ok = np.isfinite(raw_head).all(axis=1)
        pos = np.where(ok[:, None], raw_head, pos)
    det &= np.isfinite(pos).all(axis=1)
    if taken is not None:
        det &= ~np.asarray(taken, bool)
    shp = df[["head_len_rel", "body_path_rel"]] if {"head_len_rel", "body_path_rel"} <= set(df) \
        else shape_columns(df, params)
    eye = df["eye_sep_rel"].to_numpy(float)
    gut, tail = shp["head_len_rel"].to_numpy(float), shp["body_path_rel"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        # the eye distance is the anchor (fixed by the tadpole's anatomy); the keypoints on a speck are often missing,
        # so a length not measured does not count against it
        small = det & (eye < SMALL_REL) & ((gut < SMALL_REL) | (tail < SMALL_REL)) \
            & ~(gut > SMALL_MAX_REL) & ~(tail > SMALL_MAX_REL) & ~(eye > SMALL_MAX_REL)
    if not small.any():
        return []
    score = df["mean_score"].to_numpy(float) if "mean_score" in df else np.full(n, np.nan)
    idx = np.flatnonzero(det)
    dt = np.diff(idx) / fps
    step = np.hypot(*np.diff(pos[idx], axis=0).T) / bl
    max_speed = float(getattr(params.cleaning, "max_speed_bl_s", 0) or np.inf)
    cut = (step / dt > max_speed) | ((dt >= SMALL_GAP_S) & (step >= SMALL_JUMP_BL))
    pieces = np.split(idx, np.flatnonzero(cut) + 1)
    starts = np.r_[0, np.flatnonzero(cut) + 1]  # position in idx of each piece's first sighting

    def end(k_prev: int, k_next: int) -> tuple[str, bool]:
        """How the track reached (or left) the piece between sightings idx[k_prev] and idx[k_next]."""
        if k_prev < 0 or k_next >= len(idx):
            return "the window's edge", True
        gap, d = (idx[k_next] - idx[k_prev]) / fps, step[k_prev]
        what = f"{gap:.1f} s unseen, then {d:.1f} BL away" if gap >= SMALL_GAP_S else f"a jump of {d:.1f} BL in {gap:.2f} s"
        return what, bool(d >= SMALL_JUMP_BL)

    found = []
    for piece, k0 in zip(pieces, starts):
        sm = small[piece]
        if not sm.any():
            continue
        a, b = int(piece[0]), int(piece[-1])
        mx, my = np.median(pos[piece, 0]), np.median(pos[piece, 1])
        moved = float(np.max(np.hypot(pos[piece, 0] - mx, pos[piece, 1] - my)) / bl)
        secs = (b - a + 1) / fps
        med_score = float(np.nanmedian(score[piece])) if np.isfinite(score[piece]).any() else float("nan")
        came, came_jump = end(k0 - 1, k0)
        left, left_jump = end(k0 + len(piece) - 1, k0 + len(piece))
        bad = bool(secs >= SMALL_MIN_S and sm.mean() >= SMALL_SHARE and med_score < SMALL_MAX_SCORE
                   and moved <= SMALL_STILL_BL and came_jump and left_jump)
        if log is not None:
            log.append({"start": a, "n": int(len(piece)), "seconds": round(secs, 2), "x": round(float(mx), 1),
                        "y": round(float(my), 1), "small_share": round(float(sm.mean()), 3),
                        "score": round(med_score, 3), "moved_bl": round(moved, 3), "came": came, "left": left,
                        "eye_rel": round(float(np.nanmedian(eye[piece])), 3), "look_alike": bad})
        if not bad:
            continue
        mask = np.zeros(n, bool)
        mask[a:b + 1] = True
        found.append({"x": float(mx), "y": float(my), "seconds": round(secs, 2), "share": len(piece) / max(1, len(idx)),
                      "returns": 1, "score": med_score, "bend": float("nan"),
                      "eye_rel": float(np.nanmedian(eye[piece])), "wall_bl": float("nan"), "island": True,
                      "small": True, "q": float("nan"),
                      "reasons": [f"far too small to be the tadpole ({sm.mean():.0%} of its detections under "
                                  f"{SMALL_REL:.1f}x the tadpole's eye distance and length; confidence "
                                  f"{med_score:.2f}), reached by {came}, left by {left}, and it did not move"],
                      "mask": mask})
    return found


LEFTOVER_GAP_S = 0.5  # a run on the spot this close to the spot's dropped frames belongs to the same look-alike
SHORT_MAX_READS = 300  # runs of a spot looked at one frame each (the longest first); any others are not looked at


def _patch_look(sc: dict):
    """(scores, half-width) of the spot's own square (PATCH_BL) while the tadpole is elsewhere, from spot_scores."""
    if "_empty" not in sc:
        return None
    return {"_empty": sc["_empty"], "_sigma": sc["_sigma"], "_ref": sc["_ref"]}, sc["_h"]


class SpotLooks:
    """One-frame video checks at look-alike spots: is the real tadpole on the spot in this frame?
    The spot's own square (PATCH_BL, as for Q) against its look while the tadpole is elsewhere: Q_REAL or more =
    the tadpole is there. Not the wider square of drop_mask's stretches (NEAR_BL): a tadpole slipping into the dark
    a body length from a rim mark, its tail still in that square, scored
    2.1-3.0 there and 1.5-1.6 here, while the tadpole on the mark scored 8.8-10.2 here.
    The look is the one video_look_alikes kept (spot["_check"]) or is read here once (spot_scores) for spots found
    otherwise (review.stuck_spots, marks in the layout). Islands get none: their bursts were looked at already,
    with the tadpole out of sight."""

    def __init__(self, spots: list[dict], df: pd.DataFrame, read: FrameReader | None, first_frame: int,
                 confidence: np.ndarray | None = None, min_confidence: float = 0.0):
        self.spots, self.df, self.read, self.first = spots, df, read, first_frame
        self.frame_no = df["frame"].to_numpy(int) if "frame" in df else np.arange(len(df))
        self.conf = None if confidence is None else np.asarray(confidence, float)
        self.min_conf = float(min_confidence)
        self._ok = None

    def confident(self, run: np.ndarray) -> bool:
        """The model's own confidence in the run's detections (median) reaches min_confidence (cleaning.min_run_score):
        a tadpole beside a rim speck with the speck detected weakly in its place is not one."""
        if self.conf is None or self.min_conf <= 0:
            return True
        c = self.conf[run]
        c = c[np.isfinite(c)]
        return bool(len(c)) and float(np.median(c)) >= self.min_conf

    def tadpole_run(self, s: dict, run: np.ndarray) -> bool:
        """A run on the spot is the tadpole: the model was confident in it and its middle frame shows the tadpole on
        the spot."""
        return self.confident(run) and bool(self.tadpole_there(s, run[len(run) // 2]))

    def look(self, s: dict):
        if self.read is None or s.get("island"):
            return None
        if "_check" in s:
            return s["_check"]
        df = self.df
        if "head_x_px" not in df or not np.isfinite(df.attrs.get("body_length_px", np.nan)):
            return None
        if self._ok is None:  # the tadpole elsewhere: seen, and in no spot's frames
            self._ok = seen_frames(df) & ~np.logical_or.reduce([np.asarray(x["mask"], bool) for x in self.spots])
        sc = spot_scores(df, {"x": s["x"], "y": s["y"], "mask": np.asarray(s["mask"], bool), "ok": self._ok},
                         self.read, self.first)
        s["_check"] = _patch_look(sc)
        return s["_check"]

    def tadpole_there(self, s: dict, i: int) -> bool | None:
        """None: no look for this spot, or the frame could not be read."""
        chk = self.look(s)
        if chk is None:
            return None
        im = self.read(self.first + int(self.frame_no[i]))
        return None if im is None else bool(look_score(crop(im, s["x"], s["y"], chk[1]), chk[0]) >= Q_REAL)


def add_raw_leftovers(spots: list[dict], raw_head: np.ndarray, bl_px: float, fps: float,
                      looks: SpotLooks | None = None) -> float:
    """Extend each spot's mask with the frames whose RAW head (before smoothing and gap filling) lies on the spot
    (within DROP_R_BL, or the spot's r_px if larger), in runs shorter than STRETCH_MIN_S that lie within
    LEFTOVER_GAP_S of the spot's dropped frames, unless the run is the real tadpole (`looks.tadpole_run`: detected
    confidently, and the video shows it on the spot in the run's middle frame). Returns the seconds added.

    Why: a spot's frames are found from the cleaned head. At each end of a stretch on the mark the
    smoothing pulls the cleaned head toward the tadpole's real positions (and the outlier rule fills in single
    frames), so a few frames at each end escaped. Cleaned again without the rest, those leftovers were smoothed
    with the real track into places that are neither: e.g. the head 1.2 body lengths past the dish edge
    on empty background beside a water drop on the outside of the dish (the mark), reached in a "dart" of 16 BL/s.
    The video check: a tadpole swimming past its mark is on the spot too. Without it, its
    frames were added; the gap grew past cleaning.max_gap_s, so it was no longer filled, and the hidden-zone rule
    counted it dark. Runs of STRETCH_MIN_S or more are left as they are: drop_mask keeps such stretches when the
    video shows the real tadpole at the mark."""
    if not spots or not (bl_px > 0) or not fps or raw_head is None:
        return 0.0
    n = len(raw_head)
    seen = np.isfinite(raw_head).all(axis=1)
    gap = max(1, int(round(LEFTOVER_GAP_S * fps)))
    longest = int(round(STRETCH_MIN_S * fps))
    added = np.zeros(n, bool)
    for s in spots:
        m = np.asarray(s["mask"], bool)
        if len(m) != n or not m.any():
            continue
        r = max(DROP_R_BL * bl_px, float(s.get("r_px", 0.0) or 0.0))
        with np.errstate(invalid="ignore"):
            on = seen & (np.hypot(raw_head[:, 0] - s["x"], raw_head[:, 1] - s["y"]) <= r) & ~m
        if not on.any():
            continue
        # how far each frame is from the spot's dropped frames (in frames), both ways
        idx = np.flatnonzero(m)
        pos = np.arange(n)
        k = np.searchsorted(idx, pos)
        before = np.where(k > 0, pos - idx[np.maximum(k - 1, 0)], n)
        after = np.where(k < len(idx), idx[np.minimum(k, len(idx) - 1)] - pos, n)
        near = np.minimum(before, after) <= gap
        on_idx = np.flatnonzero(on)
        cand = [g for g in np.split(on_idx, np.flatnonzero(np.diff(on_idx) > 1) + 1)
                if len(g) < longest and near[g].any()]
        if looks is not None:
            order = sorted(range(len(cand)), key=lambda j: -len(cand[j]))
            seen_there = set(j for j in order[:SHORT_MAX_READS] if looks.tadpole_run(s, cand[j]))
            cand = [g for j, g in enumerate(cand) if j not in seen_there]
        ext = np.zeros(n, bool)
        for g in cand:
            ext[g] = True
        if ext.any():
            s["mask"] = m | ext
            s["leftover_frames"] = int(ext.sum())
            added |= ext
    return float(added.sum()) / fps


def keep_seen_short_runs(spots: list[dict], df: pd.DataFrame, looks: SpotLooks) -> float:
    """Give back a look-alike's short runs where the video shows the real tadpole. Returns the
    seconds given back.

    drop_mask looks at the video only in stretches of STRETCH_MIN_S or more: a shorter run on the spot was dropped
    unseen. When the real tadpole swims past its mark, those are real frames. Each run shorter
    than STRETCH_MIN_S (runs split as in drop_mask) is looked at once, in its middle frame (SpotLooks.tadpole_run):
    where the tadpole is on the spot and was detected confidently, the run is the tadpole again. Weak detections stay
    dropped: a speck detected weakly in place of the tadpole beside it, given back, joins the tadpole's runs, and
    the low-confidence rule (cleaning.min_run_score) then drops whole runs (dropped, the frame's second detection is used)."""
    fps = df.attrs["fps"]
    back = np.zeros(len(df), bool)
    for s in spots:
        m = np.asarray(s["mask"], bool).copy()
        idx = np.flatnonzero(m)
        if not len(idx):
            continue
        runs = [g for g in np.split(idx, np.flatnonzero(np.diff(idx) > max(1, int(0.5 * fps))) + 1)
                if (g[-1] - g[0] + 1) / fps < STRETCH_MIN_S]
        runs.sort(key=len, reverse=True)
        for g in runs[:SHORT_MAX_READS]:
            if looks.tadpole_run(s, g):
                m[g] = False
                back[g] = True
        s["mask"] = m
    return float(back.sum()) / fps


def head_points(points: np.ndarray, scores: np.ndarray, node_names: list[str], head: list[str],
                fallback: list[str], min_point_score: float) -> np.ndarray:
    """(n_frames, 2) head point from raw points as preprocess.clean_pose makes it: the mean of the head nodes
    seen with at least min_point_score, else of the fallback nodes; NaN where neither is seen."""
    pts = np.where((np.asarray(scores) >= min_point_score)[..., None], points, np.nan)

    def mean_of(names):
        idx = [node_names.index(n) for n in names if n in node_names]
        if not idx:
            return np.full((len(pts), 2), np.nan)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(pts[:, idx], axis=1)

    h = mean_of(head)
    miss = ~np.isfinite(h).all(axis=1)
    h[miss] = mean_of(fallback)[miss]
    return h


def second_detection(pose, held: np.ndarray, spots: list[dict], bl_px: float, head: list[str],
                     fallback: list[str], min_point_score: float) -> np.ndarray:
    """Frames of `held` (the detection is a look-alike) where the video was tracked with two detections per
    frame (`-n 2`) and the second one is the tadpole rather than the mark again: its head at least SECOND_AWAY_BL
    body lengths (or a hand mark's radius) from every look-alike spot, and its whole-detection score at least
    SECOND_MIN_SCORE. Those frames take the second detection instead of being left unseen."""
    held = np.asarray(held, bool)
    use = np.zeros(len(held), bool)
    if getattr(pose, "alt_points", None) is None or not held.any() or not (bl_px > 0):
        return use
    h = head_points(pose.alt_points, pose.alt_scores, pose.node_names, head, fallback, min_point_score)
    use = held & np.isfinite(h).all(axis=1)
    if pose.alt_instance_scores is not None and SECOND_MIN_SCORE > 0:
        with np.errstate(invalid="ignore"):
            use &= np.asarray(pose.alt_instance_scores, float) >= SECOND_MIN_SCORE
    for s in spots:
        r = max(float(s.get("r_px") or 0.0), SECOND_AWAY_BL * bl_px)
        with np.errstate(invalid="ignore"):
            use &= ~(np.hypot(h[:, 0] - s["x"], h[:, 1] - s["y"]) < r)
    return use


# ----------------------------------------------------------------------------- resting unseen
# A tadpole the model loses while it lies still (e.g. head-up against the sloping wall) is still there in the video. Checked without the
# model, every REST_STEP_S of an unseen stretch, at the spot where it was last seen resting: the square there must
# still look like the tadpole (look_score >= Q_REAL against the spot's look while the tadpole is elsewhere) and must
# not have changed since the look before by more than REST_CHANGE_REL of the tadpole's own contrast there (Q). The
# first look that fails ends the rest. Walked forward from the sighting before the stretch and backward from the one
# after it. Set on seen frames: 1 s after the tadpole swam off, the change was 0.83-2.3 of Q (78 looks, all caught);
# while it rested (head within 0.3 BL for 4 s or more), 0.16-0.31 of Q at the median, higher where glare in the wall
# flickers. REST_CHANGE_REL 0.6 lets 89% of those resting looks through and keeps a margin below
# the smallest change after leaving; a rest the check does not let through is simply not counted (as before).
REST_QUIET_BL = 0.3  # resting when seen: head within this of its median over the REST_QUIET_S seen
REST_QUIET_S = 1.0
REST_STEP_S = 1.0
REST_CHANGE_REL = 0.6
REST_MIN_GAP_S = 0.5
REST_KEEP = 40  # pictures kept in memory while a stretch is looked at (in earlier versions all: up to 3.8 GB)
REST_AT_S = 3.0  # the 'at' looks: seen frames this close in time to the stretch, at the spot


def _quiet_end(seen: np.ndarray, hx: np.ndarray, hy: np.ndarray, lo: int, hi: int, fps: float, bl: float):
    """The head's median over the seen frames in [lo, hi) if it stayed within REST_QUIET_BL of it there (and at least
    half of the frames are seen), else None."""
    k = np.flatnonzero(seen[lo:hi]) + lo
    if len(k) < 0.5 * REST_QUIET_S * fps:
        return None
    p = (float(np.nanmedian(hx[k])), float(np.nanmedian(hy[k])))
    spread = float(np.nanmax(np.hypot(hx[k] - p[0], hy[k] - p[1]))) / bl
    return p if spread <= REST_QUIET_BL else None


def rest_unseen(df: pd.DataFrame, read: FrameReader, first_frame: int,
                skip: np.ndarray | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    """Frames the tadpole spent resting unseen (see REST_*), and one row per unseen stretch looked at. skip: frames
    not to count (a person's 'leave out'). Needs df attrs fps and body_length_px and the columns valid, head_x_px,
    head_y_px and frame (the window's frame; video frame = first_frame + frame)."""
    fps, bl = df.attrs.get("fps"), df.attrs.get("body_length_px", np.nan)
    n = len(df)
    rest = np.zeros(n, bool)
    cols = ["start_s", "unseen_s", "side", "x", "y", "q", "rest_s", "why"]
    if not fps or not np.isfinite(bl) or bl <= 0 or "head_x_px" not in df:
        return rest, pd.DataFrame(columns=cols)
    from .events import runs

    seen = df["valid"].fillna(False).to_numpy(bool)
    hx, hy = df["head_x_px"].to_numpy(float), df["head_y_px"].to_numpy(float)
    seen = seen & np.isfinite(hx) & np.isfinite(hy)
    frame_no = df["frame"].to_numpy(int) if "frame" in df else np.arange(n)
    h = max(3, int(round(PATCH_BL * bl)))
    step = max(1, int(round(REST_STEP_S * fps)))
    w_q, w_at = int(round(REST_QUIET_S * fps)), int(round(REST_AT_S * fps))
    cache: dict[int, np.ndarray | None] = {}  # the last REST_KEEP pictures (4 MB each)
    skip = None if skip is None else np.asarray(skip, bool)

    def frame(i: int):
        if i not in cache:
            while len(cache) >= REST_KEEP:
                cache.pop(next(iter(cache)))
            cache[i] = read(first_frame + int(frame_no[i]))
        return cache[i]

    def looks(p, idx):
        out = []
        for i in idx:
            im = frame(int(i))
            if im is not None:
                out.append(crop(im, p[0], p[1], h))
        return out

    rows = []
    for a, b in runs(~seen):
        if (b - a) / fps < REST_MIN_GAP_S or (skip is not None and skip[a:b].all()):
            continue  # too short, or none of it would count (light/dark: out of sight in the dark)
        for side in ("after", "before"):  # rest after the sighting before the stretch, before the one after it
            if side == "after":
                if a == 0:
                    continue
                p = _quiet_end(seen, hx, hy, max(0, a - w_q), a, fps, bl)
                lo, hi = max(0, a - w_at), a
                order = list(range(a + step - 1, b, step))
                if not order or order[-1] != b - 1:
                    order.append(b - 1)
            else:
                if b >= n:
                    continue
                p = _quiet_end(seen, hx, hy, b, min(n, b + w_q), fps, bl)
                lo, hi = b, min(n, b + w_at)
                order = list(range(b - step, a - 1, -step))
                if not order or order[-1] != a:
                    order.append(a)
            if p is None:
                continue
            with np.errstate(invalid="ignore"):
                at_i = np.flatnonzero(seen[lo:hi] & (np.hypot(hx[lo:hi] - p[0], hy[lo:hi] - p[1]) <= REST_QUIET_BL * bl)) + lo
                far = np.flatnonzero(seen & (np.hypot(hx - p[0], hy - p[1]) >= AWAY_BL * bl))
            row = {"start_s": a / fps, "unseen_s": (b - a) / fps, "side": side, "x": p[0], "y": p[1],
                   "q": np.nan, "rest_s": 0.0, "why": ""}
            if len(at_i) < 4 or len(far) < 4:
                row["why"] = "too few frames to compare with"
                rows.append(row)
                continue
            near_end = a if side == "after" else b
            at_i = _pick(at_i[np.argsort(np.abs(at_i - near_end), kind="stable")][:N_AT], N_AT)
            far = far[np.argsort(np.abs(far - near_end), kind="stable")][:N_AWAY]
            at, away = looks(p, at_i), looks(p, far)
            sc = scores_from_looks(at, away)
            q = sc.get("q", np.nan)
            row["q"] = q
            if not np.isfinite(q) or q < Q_REAL:
                row["why"] = "the tadpole does not stand out there in the video"
                rows.append(row)
                continue
            prev = at[int(np.argmin(np.abs(at_i - near_end)))]
            reached = None
            for i in order:
                im = frame(int(i))
                if im is None:
                    break
                c = crop(im, p[0], p[1], h)
                ch = _top(np.abs(_norm(c) - _norm(prev)) / sc["_sigma"], TOP_FRAC) / sc["_ref"]
                if look_score(c, sc) < Q_REAL or ch > REST_CHANGE_REL * q:
                    break
                reached, prev = i, c
            if reached is not None:
                s0, s1 = (a, reached + 1) if side == "after" else (reached, b)
                if s1 - s0 >= step or reached in (a, b - 1):
                    rest[s0:s1] = True
                    row["rest_s"] = (s1 - s0) / fps
            row["why"] = ("rested the whole stretch" if row["rest_s"] >= (b - a) / fps - 1e-9 else
                          "rested part of the stretch" if row["rest_s"] > 0 else "moved off")
            rows.append(row)
    if skip is not None:
        rest &= ~skip
    return rest, pd.DataFrame(rows, columns=cols)


def rest_zones(zone: np.ndarray, valid: np.ndarray, rest: np.ndarray,
               hidden: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Zones for resting-unseen frames that have none (config cleaning.rest_gives_zone): each run of rest frames
    takes the zone of the sighting it was found from, the seen frame just before it (or, when the run starts later
    in the unseen stretch, just after it). Only frames without a zone ("") are filled. Not filled: a run whose
    sighting lies in the hidden zone, or whose seen frames before and after lie in different zones. Returns the new
    zones and the frames filled."""
    z = pd.Series(zone, dtype=object).fillna("").to_numpy(copy=True)
    v, r = np.asarray(valid, bool), np.asarray(rest, bool)
    filled = np.zeros(len(z), bool)
    if not r.any():
        return z, filled
    n = len(z)
    edges = np.flatnonzero(np.diff(np.r_[0, r.astype(np.int8), 0]))
    for a, b in zip(edges[::2], edges[1::2]):  # rest frames a .. b-1
        before = z[a - 1] if a > 0 and v[a - 1] and z[a - 1] else None
        after = z[b] if b < n and v[b] and z[b] else None
        if before is not None and after is not None and before != after:
            continue  # seen in different zones at the two ends: no single spot to place it
        zk = before if before is not None else after
        if zk is None or (hidden and zk == hidden):
            continue
        idx = a + np.flatnonzero(z[a:b] == "")
        z[idx] = zk
        filled[idx] = True
    return z, filled
