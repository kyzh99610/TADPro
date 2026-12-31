"""Times the automatic scoring was unsure about - for a person to check, and to override.

Every analysis lists them:
  <trial>/<trial>.times_to_check.csv   one trial
  times_to_check.xlsx                  a batch: all trials, with a "Your decision" column

What is listed (each with its video time, so it is quick to find in the video):
  * Tadpole lost      - the tracker lost it where it should be visible; those frames are left
                        out of the ROI share (light/dark: time out of sight that starts and ends
                        at the ROI edge is counted as dark and is NOT listed - that is normal)
  * Short gap at the ROI edge - a gap of 1-3 s next to the edge, given the zone seen before and
                        after it; a quick trip across the edge could be hidden in it
  * Sitting across the ROI edge - 2 s or more lying across the edge; "in" or "out" was decided
                        by where the head (between the eyes) was
  * Lost in the light next to the video's edge - light/dark: the video cuts off a part of the light, and the
                        tadpole may have been there, out of the picture (light_gaps.py)
  * Possible look-alike - detections flickering at one fixed spot (a mark on the dish?) that
                        were counted as the tadpole (only when cleaning.drop_flicker_spots is off)
  * Resting unseen    - a gap counted as resting in place (found again at the same spot, same way round)
  * Out of sight after lying at the edge - light/dark: it lay still (or across the edge) for
                        10 s or more, then went out of sight for 30 s or more without swimming
                        away. Counted as dark, but it may have stayed lying at the edge (seen by
                        eye, head just in or out of the light).
  * Tracking held on one spot - the head sat at one place for 60 s or more in all, and there it
                        was beyond the dish wall, or low-confidence and strongly bent, or the track
                        came back to that exact spot 100 times or more: a mark on the dish rim
                        holding the track. With cleaning.drop_stuck_spots (on) those frames are
                        counted as the tadpole out of sight (light/dark: dark); each stretch is still listed, as
                        corrected. Summary columns qc_stuck_spot_s / qc_stuck_frames_dropped_s.

A decision typed into times_to_check.xlsx - "in the ROI", "outside the ROI" or "leave out" -
is used the next time the same results folder is analysed: those frames get that zone and
every number (ROI time, visits, ...) is recomputed with it. Blank = keep the automatic result.
Decisions are stored by video frame, so they still apply if the analysis settings change.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .events import runs
from .io import video_time
from . import xlsx_style

REVIEW_FILE = "times_to_check.xlsx"
SHEET = "Times to check"
DECISION_LABELS = ["in the ROI", "outside the ROI", "leave out"]
MIN_LOST_S = 0.5
MIN_BRIDGED_S = 1.0
MIN_ON_BORDER_S = 2.0
MIN_LOOKALIKE_S = 0.5
MIN_STAYED_S = 5.0
MIN_CUT_OFF_S = 2.0
SLIP_STILL_S = 10.0  # still (or across the edge) at least this long just before going out of sight ...
SLIP_HIDDEN_S = 30.0  # ... and then out of sight at least this long
SLIP_STILL_BL_S = 0.3  # "still": slower than this (body lengths per second)
# Tracking held on one spot: the head sat within STUCK_CELL_BL of one point for STUCK_MIN_S or more in all, and
# either sat beyond the dish wall, or with low confidence and a strongly bent "body", or the track came back to
# that exact spot again and again (in light/dark: each time the real tadpole went into the dark, the mark was
# picked up instead).
STUCK_CELL_BL = 0.3
STUCK_MIN_S = 60.0
STUCK_BEYOND_WALL_BL = -0.6
STUCK_LOW_SCORE = 0.5
STUCK_BENT_DEG = 60.0
STUCK_MANY_RETURNS = 100
STUCK_MIN_RUN_S = 5.0  # stretches at the spot listed for checking (joined over gaps up to 2 s)
# A real tadpole resting at such a spot is not a mark: one can rest nose to the
# wall in the light a few pixels from a rim mark. A mark is fixed to a fraction of a pixel; a
# resting tadpole's tail still moves. A stretch at the spot (>= STUCK_LIVE_MIN_S, joined over gaps up to 0.5 s)
# is kept as the tadpole when its tail end moves (median frame-to-frame step >= STUCK_LIVE_TAIL_BL body lengths)
# with high confidence (median >= STUCK_LIVE_SCORE). Measured: a
# resting tadpole 0.031 BL/frame at 0.94, marks <= 0.003 BL/frame or low confidence.
STUCK_LIVE_TAIL_BL = 0.012
STUCK_LIVE_SCORE = 0.85
STUCK_LIVE_MIN_S = 1.0

KIND_TEXT = {
    "lost": "Tadpole lost",
    "gap_at_edge": "Short gap at the ROI edge",
    "on_edge": "Sitting across the ROI edge",
    "look_alike": "Possible look-alike",
    "stayed": "Resting unseen (counted in place)",
    "slipped_at_edge": "Out of sight after lying at the edge",
    "cut_off": "Lost in the light next to the video's edge",  # light_gaps.py: the video cuts off a part of the light
    "stuck": "Tracking held on one spot",
    "scene_change": "Something large changed in the picture",  # scene_check.py: hands, whiteboard, dish moved
    "not_filmed": "Not filmed: the camera hung",  # video_health.py, this one and the five below
    "moved": "The dish or the camera moved",
    "light_changed": "The light or the color changed",
    "not_tadpole": "The track is not on a tadpole-like shape",
    "two_shapes": "Two tadpole-like shapes at once",
    "seen_elsewhere": "A tadpole-like shape the tracking missed",
    "island": "Short detection out of nowhere, not the tadpole",  # lookalike.island_look_alikes: dropped
    "odd_shape": "Odd body shape (a look-alike?)",  # morphology.odd_shape_stretches
    "small": "Too small to be the tadpole (a speck?)",  # lookalike.small_look_alikes: dropped
    "jump": "Jumped to a mark for a moment, not the tadpole",  # lookalike.jump_look_alikes: dropped
}

# internal column -> heading in the workbook
COLUMNS = [
    ("trial", "Trial"),
    ("what", "What happened"),
    ("video_from", "Video time from"),
    ("video_to", "to"),
    ("seconds", "Seconds"),
    ("counted_as", "Counted as"),
    ("details", "Details"),
    ("decision", "Your decision"),
    ("note", "Your note"),
    ("kind", "kind"),
    ("video_frame_from", "video_frame_from"),
    ("video_frame_to", "video_frame_to"),
    ("x_before", "x_before"),  # where the tadpole was last seen before / first seen after (pixels),
    ("y_before", "y_before"),  # so the review window can zoom in on it
    ("x_after", "x_after"),
    ("y_after", "y_after"),
]
PROGRAM_COLS = ("kind", "video_frame_from", "video_frame_to", "x_before", "y_before", "x_after", "y_after")
HEAD = dict(COLUMNS)
FROM_HEAD = {h: c for c, h in COLUMNS}


def parse_decision(text) -> str | None:
    """'in the ROI' -> 'roi', 'outside the ROI' -> 'out', 'leave out' -> 'drop', blank -> None.
    A few natural variants are accepted; anything else raises ValueError."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    t = " ".join(str(text).strip().lower().replace("_", " ").split())
    if not t:
        return None
    if t in ("leave out", "leave it out", "exclude", "drop", "skip", "ignore", "can't tell", "cant tell", "unsure"):
        return "drop"
    if t in ("in the roi", "in roi", "in", "inside", "roi", "yes", "in the light", "in the green"):
        return "roi"
    if t in ("outside the roi", "outside roi", "outside", "out", "no", "in the dark", "not in roi"):
        return "out"
    raise ValueError(f"not understood: '{text}' (use one of: {', '.join(DECISION_LABELS)}, or leave blank)")


def _window_start_frame(df: pd.DataFrame) -> int:
    """The analysed window's first video frame (decisions are stored in video frames)."""
    if "window_start_frame" in df.attrs:
        return int(df.attrs["window_start_frame"])
    return int(round(df.attrs.get("window_start_s", 0.0) * df.attrs["fps"]))


def _clock(t_s: float) -> str:
    t = round(float(t_s), 1)
    return f"{int(t // 60)}:{t % 60:04.1f}"


def _live_at_spot(df: pd.DataFrame, at: np.ndarray, fps: float, bl: float) -> np.ndarray:
    """Frames at a held spot that belong to a real resting tadpole (see STUCK_LIVE_*): stretches of the spot's
    frames (joined over gaps up to 0.5 s, at least STUCK_LIVE_MIN_S long) whose tail end moves and whose
    confidence is high."""
    live = np.zeros(len(at), bool)
    # the raw tail-end point and the detection confidence from the predictions (pipeline sets them for this call)
    tail, sc = df.attrs.get("raw_tail_xy"), df.attrs.get("raw_instance_score")
    if tail is None or sc is None or len(tail) != len(at) or len(sc) != len(at):
        return live
    tx, ty = np.asarray(tail, float)[:, 0], np.asarray(tail, float)[:, 1]
    sc = np.asarray(sc, float)
    idx = np.flatnonzero(at)
    if len(idx) < 2:
        return live
    brk = np.flatnonzero(np.diff(idx) > max(1, int(0.5 * fps)))
    for seg in np.split(idx, brk + 1):
        if (seg[-1] - seg[0] + 1) / fps < STUCK_LIVE_MIN_S:
            continue
        p = np.column_stack([tx[seg], ty[seg]])
        consecutive = np.diff(seg) == 1
        step = np.hypot(*np.diff(p, axis=0).T)[consecutive]
        step = step[np.isfinite(step)]
        if len(step) < 10:
            continue
        if np.median(step) / bl >= STUCK_LIVE_TAIL_BL and np.nanmedian(sc[seg]) >= STUCK_LIVE_SCORE:
            live[seg[0]:seg[-1] + 1] |= at[seg[0]:seg[-1] + 1]
    return live


def stuck_spots(df: pd.DataFrame) -> list[dict]:
    """Spots where a look-alike (e.g. a mark on the dish rim) held the track. The head positions are binned in
    cells of STUCK_CELL_BL body lengths; a spot = a busy cell with its 8 neighbours, kept if the head sat there
    >= STUCK_MIN_S in all and (median) beyond the dish wall, or with low confidence and a strongly bent "body",
    or the track came back to it STUCK_MANY_RETURNS times or more. Returns one dict per spot: x, y (pixels),
    seconds, share (of the time the head was seen), returns, score, bend, eye_rel, wall_bl, reasons, mask
    (frames at the spot)."""
    fps = df.attrs.get("fps")
    bl = df.attrs.get("body_length_px", np.nan)
    if not fps or not np.isfinite(bl) or bl <= 0 or "head_x_px" not in df:
        return []
    hx, hy = df["head_x_px"].to_numpy(float), df["head_y_px"].to_numpy(float)
    ok = np.isfinite(hx) & np.isfinite(hy)
    if ok.sum() < STUCK_MIN_S * fps:
        return []
    cell = STUCK_CELL_BL * bl
    cx = np.full(len(df), -10**9)
    cy = np.full(len(df), -10**9)
    cx[ok], cy[ok] = np.floor(hx[ok] / cell).astype(int), np.floor(hy[ok] / cell).astype(int)
    keys, counts = np.unique(np.column_stack([cx[ok], cy[ok]]), axis=0, return_counts=True)

    def med(col, sel, absolute=False):
        if col not in df:
            return np.nan
        v = df[col].to_numpy(float)[sel]
        v = np.abs(v) if absolute else v
        return float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan

    out, used = [], set()
    for k in np.argsort(-counts)[:10]:  # the busiest cells
        x0, y0 = int(keys[k, 0]), int(keys[k, 1])
        if (x0, y0) in used:
            continue
        used |= {(x0 + i, y0 + j) for i in (-1, 0, 1) for j in (-1, 0, 1)}
        at = ok & (np.abs(cx - x0) <= 1) & (np.abs(cy - y0) <= 1)
        live = _live_at_spot(df, at, fps, bl)  # a real tadpole resting there: not the mark
        at = at & ~live
        secs = float(at.sum() / fps)
        if secs < STUCK_MIN_S:
            continue
        # returns: separate arrivals at the spot after the head was seen elsewhere
        seen_away = ok & ~at
        last_away = np.maximum.accumulate(np.where(seen_away, np.arange(len(at)), -1))
        starts = np.flatnonzero(at & ~np.r_[False, at[:-1]])
        returns = int(sum(1 for i in starts if i > 0 and last_away[i - 1] >= 0))
        s = {"x": float(np.nanmedian(hx[at])), "y": float(np.nanmedian(hy[at])), "seconds": round(secs, 1),
             "share": float(at.sum() / ok.sum()), "returns": returns, "score": med("mean_score", at),
             "bend": med("bend_smooth_deg" if "bend_smooth_deg" in df else "bend_deg", at, True), "eye_rel": med("eye_sep_rel", at), "wall_bl": med("dist_wall_bl", at)}
        reasons = []
        if np.isfinite(s["wall_bl"]) and s["wall_bl"] < STUCK_BEYOND_WALL_BL:
            reasons.append(f"the 'head' {-s['wall_bl']:.1f} body lengths beyond the dish wall")
        if np.isfinite(s["score"]) and np.isfinite(s["bend"]) and s["score"] < STUCK_LOW_SCORE \
                and s["bend"] > STUCK_BENT_DEG:
            reasons.append(f"confidence {s['score']:.2f} and the 'body' bent {s['bend']:.0f} deg")
        if returns >= STUCK_MANY_RETURNS:
            reasons.append(f"the track came back to this exact spot {returns} times")
        if reasons:
            out.append({**s, "reasons": reasons, "mask": at})
    return out


def hand_marked_spots(df: pd.DataFrame, look_alikes) -> list[dict]:
    """Marks found by eye on the video and written into the trial's layout (ArenaLayout.look_alikes: x, y, r_px,
    note): every frame whose head lies within r_px of one is the mark, not the tadpole. Returns entries like
    stuck_spots (with mask) for the spots that held the track at all."""
    if not look_alikes or "head_x_px" not in df:
        return []
    fps = df.attrs.get("fps")
    hx, hy = df["head_x_px"].to_numpy(float), df["head_y_px"].to_numpy(float)
    ok = np.isfinite(hx) & np.isfinite(hy)
    out = []
    for s in look_alikes:
        with np.errstate(invalid="ignore"):
            at = ok & (np.hypot(hx - s["x"], hy - s["y"]) <= s["r_px"])
        if not at.any():
            continue
        note = f": {s['note']}" if s.get("note") else ""
        out.append({"x": float(s["x"]), "y": float(s["y"]), "r_px": float(s["r_px"]),
                    "seconds": round(float(at.sum() / fps), 1) if fps else float("nan"),
                    "share": float(at.sum() / ok.sum()), "returns": 0, "score": float("nan"), "bend": float("nan"),
                    "eye_rel": float("nan"), "wall_bl": float("nan"),
                    "reasons": [f"marked by hand in the layout as a look-alike{note}"], "mask": at})
    return out


def uncertain_times(df: pd.DataFrame, layout, params, auto_zone: np.ndarray,
                    flicker: dict | None = None) -> pd.DataFrame:
    """The uncertain stretches of one analysed trial (see the module docstring).
    `auto_zone` = the zone per frame as decided automatically (before any person's decision)."""
    from .arena import border_signed_distance

    cols = [c for c, _ in COLUMNS if c not in ("trial", "decision", "note")]
    fps = df.attrs["fps"]
    f0 = _window_start_frame(df)
    bl = df.attrs.get("body_length_px", np.nan)
    n = len(df)
    z = np.asarray(auto_zone).astype(str)
    roi = layout.roi_zone() if layout.zone_names else None
    rows: list[dict] = []
    xy = df[["x_px", "y_px"]].to_numpy()
    seen = np.flatnonzero(np.isfinite(xy).all(axis=1))

    def near_point(i: int, after: bool):
        """Last tracked position at or before frame i (after=False) / first at or after it."""
        if not len(seen):
            return np.nan, np.nan
        k = np.searchsorted(seen, i, side="left" if after else "right")
        k = k if after else k - 1
        if k < 0 or k >= len(seen):
            k = 0 if k < 0 else len(seen) - 1
        return round(float(xy[seen[k], 0]), 1), round(float(xy[seen[k], 1]), 1)

    def add(kind, s, e, counted, details):
        xb, yb = near_point(max(0, s - 1), after=False)
        xa, ya = near_point(min(n - 1, e), after=True)
        rows.append({"what": KIND_TEXT[kind], "video_from": _clock(video_time(df, s)), "video_to": _clock(video_time(df, e)),
                     "seconds": round((e - s) / fps, 2), "counted_as": counted, "details": details, "kind": kind,
                     "video_frame_from": f0 + int(s), "video_frame_to": f0 + int(e),
                     "x_before": xb, "y_before": yb, "x_after": xa, "y_after": ya})

    def zname(v: str) -> str:
        return f"'{v}'" if v else "lost"

    # stretches the video itself decided (light_gaps.py) need no person
    by_video = df["zone_by_video"].to_numpy(bool) if "zone_by_video" in df else np.zeros(n, bool)

    # 1. lost where it should be visible (zone left empty)
    for s, e in runs(z == ""):
        if (e - s) / fps < MIN_LOST_S:
            continue
        before = z[s - 1] if s > 0 else None
        after = z[e] if e < n else None
        if before is None and after is None:
            where = "never seen in this part of the video"
        elif before is None:
            where = f"not seen from the start; then in {zname(after)}"
        elif after is None:
            where = f"in {zname(before)} before; not seen again until the end"
        elif before == after:
            where = f"in {zname(before)} before and after"
        else:
            where = f"in {zname(before)} before, in {zname(after)} after (it changed zone while lost)"
        add("lost", s, e, "left out of the ROI share", where)

    sd = None
    if roi is not None and np.isfinite(bl) and bl > 0:
        roi_obj = next(zz for zz in layout.zones if zz.name == roi)
        pts = df[["zone_pt_x_px", "zone_pt_y_px"]].to_numpy()
        sd = border_signed_distance(pts, roi_obj, layout.arena) / bl

    # 2. short gaps bridged with the zone on both sides, next to the ROI edge
    if "zone_bridged" in df and sd is not None:
        near = params.zones.near_border_bl
        for s, e in runs(df["zone_bridged"].to_numpy().astype(bool)):
            if (e - s) / fps < MIN_BRIDGED_S or by_video[s:e].all():
                continue
            ends = [i for i in (s - 1, e) if 0 <= i < n and np.isfinite(sd[i])]
            if not any(abs(sd[i]) <= near for i in ends):
                continue
            add("gap_at_edge", s, e, f"in {zname(z[s])}",
                f"lost for a moment next to the ROI edge, in {zname(z[s])} before and after: was it out (or in) "
                "for a quick trip?")

    # 3. lying across the ROI edge for a while
    if "straddle" in df:
        strad = df["straddle"].to_numpy().astype(bool) & (z != "")
        for s, e in runs(strad):
            if (e - s) / fps < MIN_ON_BORDER_S:
                continue
            seg = z[s:e]
            share_in = float((seg == roi).mean()) if roi else np.nan
            counted = (f"in the ROI {share_in:.0%} of the time, by where the head was" if roi else "by the head")
            add("on_edge", s, e, counted, "body across the ROI edge: the head (between the eyes) decided in/out")

    # 4. look-alike detections that were kept
    if flicker and not flicker.get("dropped") and np.isfinite(flicker.get("x", np.nan)) and np.isfinite(bl):
        d = np.hypot(xy[:, 0] - flicker["x"], xy[:, 1] - flicker["y"])
        at = np.nan_to_num(d, nan=np.inf) < 0.5 * bl
        # join flickers separated by short gaps
        from .events import fill_short_gaps

        at = fill_short_gaps(at, int(round(0.5 * fps)))
        for s, e in runs(at):
            if (e - s) / fps < MIN_LOOKALIKE_S:
                continue
            add("look_alike", s, e, f"the tadpole, in {zname(z[s])}",
                f"detections flicker on and off at one spot ({flicker['x']:.0f}, {flicker['y']:.0f} px): a mark on "
                "the dish? If so, the tadpole was somewhere else")

    # 5. long gaps counted as resting in place (lost and found again at the same spot, same way round)
    if "zone_stayed" in df:
        for s, e in runs(df["zone_stayed"].to_numpy().astype(bool)):
            if (e - s) / fps < MIN_STAYED_S or by_video[s:e].all():
                continue
            add("stayed", s, e, f"in {zname(z[s])}",
                "not detected, but found again at the same spot facing the same way, so counted as resting there "
                "(often nose against the wall). Did it leave and come back?")

    # 6. light/dark: went out of sight after lying still at the edge (it may still be lying there)
    if "zone_inferred" in df:
        k = int(round(SLIP_STILL_S * fps))
        quiet = np.zeros(n, bool)
        if "speed_bl_s" in df:
            quiet |= np.nan_to_num(df["speed_bl_s"].to_numpy(float), nan=np.inf) < SLIP_STILL_BL_S
        if "straddle" in df:
            quiet |= df["straddle"].to_numpy().astype(bool)
        for s, e in runs(df["zone_inferred"].to_numpy().astype(bool)):
            if s < k or (e - s) / fps < SLIP_HIDDEN_S or quiet[s - k:s].mean() < 0.9:
                continue
            add("slipped_at_edge", s, e, f"in {zname(z[s])}",
                f"it lay still at the ROI edge for {SLIP_STILL_S:.0f} s or more, then went out of sight without "
                "swimming away: it may have stayed lying at the edge. Check its eyes: over the light they are easy "
                "to see, so if only the tail shows in the light it is outside the ROI")

    # 6b. light/dark: lost in the light for a while where the video cuts off a part of the light: it may have left
    # there unseen, into the dark (the video cannot tell, light_gaps.py)
    for r in df.attrs.get("light_gaps") or []:
        if "cuts off" in str(r.get("note")) and r["gone_s"] >= MIN_CUT_OFF_S:
            s, e = int(r["from"]), int(r["to"])
            rows[:] = [x for x in rows if not (x["kind"] in ("gap_at_edge", "stayed", "lost")
                                               and x["video_frame_from"] < f0 + e and f0 + s < x["video_frame_to"])]
            add("cut_off", s, e, f"in {zname(z[s])}" if z[s] else "left out of the ROI share",
                f"lost next to the edge of the video, which cuts off a part of the light there; the visible light is "
                f"empty for {r['gone_s']:.1f} s of it. It may have rested in the hidden part, or gone into the dark "
                "through it: decide 'outside the ROI' if you think it left")

    # 7. tracking held on one spot by a look-alike (a mark on the dish rim): long, with an implausible shape there
    from .events import fill_short_gaps

    held = df.attrs.get("held_spots") or []  # found and corrected before measuring (cleaning.drop_stuck_spots)
    on_mark = np.zeros(n, bool)  # a mark both found by the computer and marked by hand is listed once
    for spot in held or ([] if df.attrs.get("stuck_checked") else stuck_spots(df)):
        at = fill_short_gaps(spot["mask"], int(round(2.0 * fps)))
        why = ", ".join(spot["reasons"])
        why = f"; {why}"
        if spot.get("jumped"):  # short bursts the track jumped to (lookalike.jump_look_alikes): each one listed
            for s, e in runs(spot["mask"]):
                add("jump", s, e, f"out of sight ({zname(z[s])}), not the mark" if z[s] else
                    "out of sight, left out of the ROI share (not the mark)",
                    f"detections at ({spot['x']:.0f}, {spot['y']:.0f} px): {spot['reasons'][0]}. Counted as the "
                    "tadpole out of sight. If the tadpole really was there, decide 'in the ROI' / 'outside the ROI'")
            continue
        if spot.get("small"):  # far too small to be the tadpole (lookalike.small_look_alikes): each one listed
            for s, e in runs(at):
                add("small", s, e, f"out of sight ({zname(z[s])}), not the speck" if z[s] else
                    "out of sight, left out of the ROI share (not the speck)",
                    f"detections at ({spot['x']:.0f}, {spot['y']:.0f} px) {spot['reasons'][0]}. Counted as the "
                    "tadpole out of sight. If the tadpole really was there, decide 'in the ROI' / 'outside the ROI'")
            continue
        if spot.get("island"):  # bursts out of nowhere (lookalike.island_look_alikes): each one listed
            for s, e in runs(at):
                add("island", s, e, f"out of sight ({zname(z[s])}), not the mark",
                    f"a burst of detection at ({spot['x']:.0f}, {spot['y']:.0f} px) with the tadpole unseen before "
                    f"and after that did not move; the video there looks the same as when the tadpole is elsewhere (Q "
                    f"{spot['q']:.2f}; {spot['returns']} such burst{'s' if spot['returns'] != 1 else ''} at this place). Counted as the tadpole out "
                    "of sight. If the tadpole really was there, decide 'in the ROI' / 'outside the ROI'")
            continue
        for s, e in runs(at):
            if (e - s) / fps < STUCK_MIN_RUN_S or on_mark[s:e].mean() >= 0.9:
                continue
            on_mark[s:e] = True
            if held:
                add("stuck", s, e, f"out of sight ({zname(z[s])}), not the mark",
                    f"the track sat at one spot ({spot['x']:.0f}, {spot['y']:.0f} px) for {spot['seconds']:.0f} s in "
                    f"all ({spot['share']:.0%} of the time seen){why}: a mark on the dish, so these frames were "
                    "counted as the tadpole out of sight. Check the video: if the tadpole really was at that spot, "
                    "decide 'in the ROI' / 'outside the ROI'")
            else:
                add("stuck", s, e, f"the tadpole, in {zname(z[s])}",
                    f"the track sat at one spot ({spot['x']:.0f}, {spot['y']:.0f} px) for {spot['seconds']:.0f} s in "
                    f"all ({spot['share']:.0%} of the time seen){why}: probably a mark on the dish, not the "
                    "tadpole. Check the video: if the tadpole was elsewhere, decide where (or leave the stretch out)")

    # 9. odd body shape (morphology.py): detections that do not look like this tadpole
    from .morphology import odd_shape_stretches

    for s, e, med in odd_shape_stretches(df, params):
        def x(v, what):
            return f"{what} {v:.1f}x" if np.isfinite(v) else f"{what} not seen"

        add("odd_shape", s, e, f"the tadpole, in {zname(z[s])}",
            f"{x(med['eye_sep_rel'], 'distance between the eyes')}, {x(med['head_len_rel'], 'eyes to gut')}, "
            f"{x(med['body_path_rel'], 'eyes to tail tip')} (x the tadpole's usual): a look-alike (a mark, its mirror "
            "image), a detection mixed between the tadpole and a mark, or the tadpole seen side-on. Check the video: "
            "if the tadpole was elsewhere, decide where (or leave the stretch out)")

    # a stretch dropped as far too small is listed once, not again as the time out of sight it leaves
    small = [(r["video_frame_from"], r["video_frame_to"]) for r in rows if r["kind"] == "small"]
    if small:
        tol = int(round(0.5 * fps))
        rows = [r for r in rows if r["kind"] not in ("lost", "gap_at_edge", "stayed", "slipped_at_edge", "on_edge")
                or not any(a - tol <= r["video_frame_from"] and r["video_frame_to"] <= b + tol for a, b in small)]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values("video_frame_from").reset_index(drop=True)


def seconds_listed(checks: pd.DataFrame, fps: float) -> float:
    """The seconds in a trial's list of unsure times, each counted once (one moment can be listed for two reasons)."""
    total, end = 0, -1
    for a, b in sorted(zip(checks["video_frame_from"], checks["video_frame_to"])) if len(checks) else ():
        total += max(0, int(b) - max(int(a), end))
        end = max(end, int(b))
    return round(total / fps, 2)


def outside_zone(layout, params) -> str:
    """The zone 'outside the ROI' means: the hidden zone (light/dark: dark) or the other zone."""
    roi = layout.roi_zone()
    hz = params.zones.hidden_zone
    if hz and hz in layout.zone_names and hz != roi:
        return hz
    return next((z for z in layout.zone_names if z != roi), "")


def apply_decisions(df: pd.DataFrame, decisions: list[dict] | None, layout, params) -> tuple[pd.DataFrame, dict]:
    """Overwrite the zone of decided stretches. decisions: [{video_frame_from, video_frame_to,
    code}] with code 'roi' / 'out' / 'drop'. Positions are left as they are: no movement is invented."""
    info = {"n": 0, "seconds": 0.0, "skipped": 0}
    if not decisions:
        return df, info
    fps = df.attrs["fps"]
    f0 = _window_start_frame(df)
    n = len(df)
    roi = layout.roi_zone()
    out = outside_zone(layout, params)
    z = df["zone"].to_numpy().astype(object).copy()
    human = np.zeros(n, bool)
    for d in decisions:
        s, e = int(d["video_frame_from"]) - f0, int(d["video_frame_to"]) - f0
        s, e = max(0, s), min(n, e)
        if e <= s or roi is None:
            info["skipped"] += 1
            continue
        z[s:e] = {"roi": roi, "out": out, "drop": ""}[d["code"]]
        human[s:e] = True
        info["n"] += 1
    df["zone"] = z.astype(str)
    df["zone_by_person"] = human
    info["seconds"] = float(human.sum()) / fps
    return df, info


# ----------------------------------------------------------------------------- workbook
def _put_aside(path: Path, why: str, log) -> None:
    """Keep a list that cannot be used under another name: the next one written must not replace the decisions typed
    in it (before, a renamed heading or a damaged file cost all of them, at the next analysis)."""
    kept = path.with_name(f"{path.stem} (not read {time.strftime('%Y-%m-%d %H.%M.%S')}){path.suffix}")
    try:
        path.rename(kept)
    except OSError as e:
        raise PermissionError(f"{path.name} in {path.parent} could not be used ({why}) and is open in another program. "
                              "Close it there, then analyze again: the decisions typed in it are not lost.") from e
    log(f"WARNING: {path.name} could not be used ({why}), so the decisions typed in it were NOT applied. The file is "
        f"kept as {kept.name}. To use them, put the sheet's name and headings back as they were, give the file its "
        f"name back ({path.name}) and analyze again.")


DECISIONS_USED = "{name}.decisions.json"  # in a trial's folder: the decisions its results were made with


def _as_used(decisions: list[dict] | None) -> list:
    return sorted([int(d["video_frame_from"]), int(d["video_frame_to"]), d["code"]] for d in decisions or [])


def remember_decisions(folder: str | Path, name: str, decisions: list[dict] | None) -> None:
    """Write down in the trial's folder which decisions its results were made with (no file: none)."""
    f = Path(folder) / DECISIONS_USED.format(name=name)
    try:
        if decisions:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(_as_used(decisions)), encoding="utf-8")
        else:
            f.unlink(missing_ok=True)
    except OSError:
        pass  # not known then: the trial is measured again the next time


def new_decisions(run: str | Path, trials: str = "trials") -> tuple[list[str], list[str]]:
    """(the trials of a run folder whose results do not match the decisions in its times_to_check.xlsx as it is now,
    all its trials): only those have to be measured again. A trial that could not be measured, or whose results used
    decisions that were not written down (in earlier versions), is one of them."""
    from .runs import summary_file

    run = Path(run)
    s = pd.read_csv(summary_file(run), dtype={"trial": str})
    _, now = read_review(run / REVIEW_FILE, log=lambda *_: None)
    out = []
    for r in s.to_dict("records"):
        name = r["trial"]
        mine = _as_used(now.get(name) or now.get(str(r.get("camera_recording"))))
        base = run / trials / name if (run / trials / name).is_dir() else run / name
        try:
            used = json.loads((base / DECISIONS_USED.format(name=name)).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            n = pd.to_numeric(r.get("n_decisions_applied"), errors="coerce")
            used = [] if not n > 0 else None  # None: some were used, but which ones is not known
        if str(r.get("status")) != "ok" or used != mine:
            out.append(name)
    return out, [str(t) for t in s["trial"]]


def read_review(path: str | Path, log=print, put_aside: bool = False) -> tuple[pd.DataFrame, dict[str, list[dict]]]:
    """Read times_to_check.xlsx. Returns (all rows, {trial: [decisions]}). put_aside: the list will be written again
    (an analysis), so one that cannot be used is kept under another name; PermissionError when it cannot even be
    read because another program has it."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(), {}

    def unusable(why: str):
        if put_aside:
            _put_aside(path, why, log)
        else:
            log(f"Could not use {path.name} ({why}); your decisions in it were not used.")
        return pd.DataFrame(), {}

    try:
        tab = pd.read_excel(path, sheet_name=SHEET, dtype={HEAD["decision"]: str, HEAD["note"]: str})
    except PermissionError as e:
        if put_aside:
            raise PermissionError(f"{path.name} in {path.parent} is open in another program (Excel?). Close it there, "
                                  "then analyze again: your decisions in it are needed.") from e
        return unusable(str(e))
    except Exception as e:  # noqa: BLE001
        return unusable(str(e))
    tab = tab.rename(columns=FROM_HEAD)
    need = {"trial", "video_frame_from", "video_frame_to", "decision"}
    if not need <= set(tab.columns):
        return unusable("columns missing: " + ", ".join(HEAD.get(c, c) for c in sorted(need - set(tab.columns))))
    dec: dict[str, list[dict]] = {}
    bad = []
    for i, r in tab.iterrows():
        try:
            code = parse_decision(r.get("decision"))
        except ValueError as e:
            bad.append(f"row {i + 2}: {e}")
            continue
        if code is None:
            continue
        try:
            f0, f1 = int(r["video_frame_from"]), int(r["video_frame_to"])
        except (TypeError, ValueError):
            bad.append(f"row {i + 2}: decision '{r.get('decision')}' has no video frames (the gray columns at the "
                       "right were emptied or edited), so it was not used")
            continue
        dec.setdefault(str(r["trial"]), []).append({"video_frame_from": f0, "video_frame_to": f1, "code": code})
    for b in bad[:10]:
        log(f"{path.name} {b}")
    return tab, dec


def write_review(checks: pd.DataFrame, path: str | Path, previous: pd.DataFrame | None = None) -> Path:
    """Write times_to_check.xlsx, keeping the decisions and notes of `previous` (same trial and frames)."""
    path = Path(path)
    tab = checks.copy()
    for c in ("decision", "note"):
        tab[c] = ""
    keep = []
    if previous is not None and len(previous):
        prev = previous.copy()
        for c in ("decision", "note"):
            if c not in prev:
                prev[c] = ""
        prev = prev[(prev["decision"].fillna("").astype(str).str.strip() != "") |
                    (prev["note"].fillna("").astype(str).str.strip() != "")]
        if len(prev) and len(tab):
            tab["_k"] = list(zip(tab["trial"].astype(str), tab["video_frame_from"].astype(int),
                                 tab["video_frame_to"].astype(int)))
            pk = {(str(r.trial), int(r.video_frame_from), int(r.video_frame_to)): r for r in prev.itertuples()}
            for i, k in enumerate(tab["_k"]):
                if k in pk:
                    tab.at[tab.index[i], "decision"] = "" if pd.isna(pk[k].decision) else pk[k].decision
                    tab.at[tab.index[i], "note"] = "" if pd.isna(pk[k].note) else pk[k].note
            found = set(tab["_k"])
            tab = tab.drop(columns="_k")
            # a person's decision on a stretch the new analysis no longer lists is kept (and still applied)
            for k, r in pk.items():
                if k not in found:
                    keep.append({c: getattr(r, c, "") for c, _ in COLUMNS if hasattr(r, c)} |
                                {"details": "(no longer listed by the analysis; your decision is still used)"})
        elif len(prev):
            keep = [{c: r.get(c, "") for c, _ in COLUMNS} for _, r in prev.iterrows()]
    if keep:
        tab = pd.concat([tab, pd.DataFrame(keep)], ignore_index=True)
    tab = tab.reindex(columns=[c for c, _ in COLUMNS]).rename(columns=HEAD)
    how = [
        ("TIMES THE AUTOMATIC SCORING WAS UNSURE ABOUT", ""),
        ("What this is", "Every trial's stretches where the computer had to guess (it lost the tadpole, or the "
                         "tadpole lay across the ROI edge, ...). Most are harmless; this list lets you check the "
                         "ones that matter and correct them."),
        ("How to check one", "Open the trial's video, go to 'Video time from', and watch until 'to'. Then pick "
                             "your decision in the 'Your decision' column (a list appears when you click the cell):"),
        ("   in the ROI", "at least one eye and most of the head were in the ROI the whole time (the lab's rule: "
                         "Barrus et al. 2026, Hunt et al. 2020)"),
        ("   outside the ROI", "it was outside the ROI (light/dark tests: in the dark) the whole time"),
        ("   leave out", "you cannot tell either: those seconds are left out of the ROI share"),
        ("   (blank)", "keep what the computer decided"),
        ("If it was in for part of the time", "Leave it blank (or 'leave out'), and say so in 'Your note'."),
        ("Then", "Save this file (keep its name and folder) and have the trials measured again: in the app, 'Check unsure times' "
                 "and then 'Use my decisions'. Your decisions are used: the ROI time, "
                 "visits and every other number are recomputed, and the report says how many seconds you decided."),
        ("Your decisions are kept", "This file is rewritten after each analysis, but what you typed in 'Your "
                                    "decision' and 'Your note' is carried over."),
        ("Which matter most", "Long ones (see 'Seconds'), 'Tadpole lost' rows where it changed zone while lost, and "
                              "'Out of sight after lying at the edge' (light/dark: often still lying at the edge, "
                              "which a person may score differently)."),
        ("Columns at the far right", "The gray columns (kind, video_frame_from, ... y_after) are for the program: "
                                     "do not change them."),
        ("", ""),
        ("KEY", ""),
        ("ROI", "Region of interest: the stimulus quarter (the light quarter in light vs dark, the green quarter in "
                "green vs light)."),
        ("Video time", "The time a video player shows (minutes:seconds), so you can find the stretch in the video."),
        ("s", "Seconds."),
    ]
    # written beside it first: a program that ends (or a drive that fills up) while writing must not cost the decisions
    new = path.with_name(f"{path.stem}.{os.getpid()}.new{path.suffix}")
    try:
        _write_book(new, tab, how)
        for wait in (0.1, 0.4, 1.0, None):
            try:
                os.replace(new, path)
                break
            except PermissionError:  # open in Excel, or looked at by a virus scanner for a moment
                if wait is None:
                    raise
                time.sleep(wait)
    finally:
        new.unlink(missing_ok=True)
    return path


def _write_book(path: Path, tab: pd.DataFrame, how: list[tuple[str, str]]) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        tab.to_excel(xw, sheet_name=SHEET, index=False)
        pd.DataFrame(how, columns=["", " "]).to_excel(xw, sheet_name="How to use", index=False, header=False)
        wb = xw.book
        ws = wb[SHEET]
        ws.freeze_panes = "C2"
        widths = {"Trial": 22, "What happened": 26, "Video time from": 12, "to": 9, "Seconds": 9,
                  "Counted as": 30, "Details": 60, "Your decision": 18, "Your note": 30}
        head_fill = PatternFill("solid", fgColor="DDEBF7")
        you_fill = PatternFill("solid", fgColor="E2EFDA")
        dcol = None
        for j, cell in enumerate(ws[1], 1):
            cell.font = Font(bold=True, color="999999" if cell.value in PROGRAM_COLS else "000000")
            cell.fill = you_fill if cell.value in ("Your decision", "Your note") else head_fill
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            ws.column_dimensions[get_column_letter(j)].width = widths.get(cell.value, 14)
            if cell.value == "Your decision":
                dcol = get_column_letter(j)
        if dcol and ws.max_row >= 2:
            dv = DataValidation(type="list", formula1='"' + ",".join(DECISION_LABELS) + '"', allow_blank=True,
                                showErrorMessage=True, errorTitle="Your decision",
                                error="Pick from the list: " + ", ".join(DECISION_LABELS) + " (or leave blank).")
            ws.add_data_validation(dv)
            dv.add(f"{dcol}2:{dcol}{max(ws.max_row, 2) + 200}")
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                if ws.cell(1, cell.column).value == "Details":
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws = wb["How to use"]
        ws.column_dimensions["A"].width = 32
        ws.column_dimensions["B"].width = 110
        for r in ws.iter_rows():
            r[1].alignment = Alignment(wrap_text=True, vertical="top")
            if r[0].value and not str(r[0].value).startswith("   "):
                r[0].font = Font(bold=True, color="1F4E79" if r[0].row == 1 else "000000")
        xlsx_style.tidy_book(xw.book)  # filters, frozen headings, number formats, meanings
