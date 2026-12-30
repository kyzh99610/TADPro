"""Light/dark: was the tadpole in the light or in the dark while it was not seen? The video tells.

Why: over the dark the tadpole cannot be seen, so its time there is worked out from where it was last and next seen:
both at the light/dark border = it was in the dark (metrics.apply_hidden_zone); both in the light, one of them away
from the border = the model lost it in the light, up to 30 s (metrics.bridge_same_zone_gaps). A tadpole swimming fast
along the wall is lost up to 3 body lengths before the border, though, and then a whole trip into the dark was counted
as light. The distance to the border does not tell these apart. Nor does
finding it again at the same spot, facing the same way (metrics.bridge_stayed_put): a tadpole
can come back out of the dark to where it had gone in, along the wall.

How: the light part of the dish (and its wall) is compared with the empty light, the median of 12 video frames close in
time while the tadpole was in the dark or far away. Its dark shape is plain against the light: in the frames right
before and after the stretch, where the model saw it, it must show there too, or the video is not used. Frames without a
patch of a tadpole's size at least a quarter as dark as the tadpole are time in the dark; frames with one are time in
the light. (A patch, and only what is clearly darker: when the dish moves by a pixel, its wall shows as a long, faint
line.) Where the video cuts off a part of the light, an empty light proves nothing, and the stretch stays as it was.
"""
from __future__ import annotations

import numpy as np

from . import video_fill as vf
from .events import runs

MIN_S = 1.0  # shorter unseen stretches stay as they are (each moves the PI by 0.1 points at most)
STEP_S = 0.1  # one frame is looked at this often
SHARE = 0.25  # "the tadpole": a patch this share of its own darkness (its summed difference from the empty light)
PATCH_BL = 0.7  # ... of this size
CLEAR = 0.3  # only what is darker than this share of the tadpole's darkest part counts, and at least ...
CLEAR_MIN = 10.0  # ... this many percent darker than the empty light
MARK_EDGE_BL = 0.1  # a mark is left out with this much around it
ANCHOR_S = 0.5  # the seen frames this close to the stretch show how dark the tadpole is
ANCHOR_MIN = 0.6  # ... and it must be found in this share of them
RUN_S = 0.3  # it is gone (or there) for at least this long
BORDER_BL = 0.25  # a strip along the light/dark border is not looked at (the edge shifts by a pixel now and then)
EMPTY_N = 12  # frames for the empty light ...
EMPTY_WITHIN_S = 150.0  # ... this close in time
EMPTY_AWAY_BL = 2.5  # ... with the tadpole this far from where the stretch starts and ends


def light_scene(frame_shape, arena, roi_obj, bl_px: float) -> vf.Scene:
    """The part of the picture to look at: the light and its wall, without a strip along the border."""
    from .arena import border_signed_distance

    scene = vf.make_scene(frame_shape, arena, bl_px)
    X, Y = np.meshgrid(scene.xs, scene.ys)
    p = np.column_stack([X.ravel(), Y.ravel()])
    inside = roi_obj.contains(p) & (border_signed_distance(p, roi_obj, arena) > BORDER_BL * bl_px)
    scene.mask = scene.mask & inside.reshape(scene.mask.shape)
    return scene


def _darker(scene: vf.Scene, im: np.ndarray, empty: np.ndarray) -> np.ndarray:
    """How much darker than the empty light each spot is (percent); 0 outside the part looked at."""
    import cv2

    g = vf.shrink(scene, im)
    d = cv2.GaussianBlur(100.0 * (empty - g) / np.maximum(empty, 16.0), (0, 0), 1.0)
    d -= float(np.median(d[scene.mask][::5]))  # the exposure drifts
    d[~scene.mask] = 0.0
    return d


def _patches(d: np.ndarray, above: float, size: int) -> np.ndarray:
    """The darkness beyond `above`, summed over a patch of size x size around each spot."""
    import cv2

    return cv2.boxFilter(np.clip(d - above, 0.0, None), -1, (size, size), normalize=False)


def _empty_frames(seen: np.ndarray, hidden: np.ndarray, pos: np.ndarray, s: int, e: int, fps: float, bl_px: float
                  ) -> np.ndarray:
    """Up to EMPTY_N frames close to s..e in which the light is empty there: the tadpole in the dark (for 0.5 s on
    either side), or seen far from where the stretch starts and ends."""
    n = len(seen)
    pad = max(1, int(round(0.5 * fps)))
    ok = np.zeros(n, bool)
    for a, b in runs(hidden):
        ok[a + pad:max(a + pad, b - pad)] = True
    ends = [pos[i] for i in (s - 1, e) if 0 <= i < n and np.isfinite(pos[i]).all()]
    if ends:
        with np.errstate(invalid="ignore"):
            far = np.min([np.hypot(pos[:, 0] - q[0], pos[:, 1] - q[1]) for q in ends], axis=0) > EMPTY_AWAY_BL * bl_px
        ok |= seen & far
    lo, hi = max(0, s - int(EMPTY_WITHIN_S * fps)), min(n, e + int(EMPTY_WITHIN_S * fps))
    ok[:lo] = ok[hi:] = ok[max(0, s - pad):min(n, e + pad)] = False
    at = np.flatnonzero(ok)
    out: list[int] = []
    for i in at[np.argsort(np.maximum(s - at, at - e), kind="stable")]:  # the nearest first, half a second apart
        if all(abs(i - j) >= pad for j in out):
            out.append(int(i))
            if len(out) == EMPTY_N:
                break
    return np.sort(np.asarray(out, int))


def look(zone: np.ndarray, pos: np.ndarray, read, first_frame: int, layout, roi: str, hidden_zone: str, frame_shape,
         bl_px: float, fps: float, stretches: list[tuple[int, int]], log: list | None = None
         ) -> tuple[np.ndarray, np.ndarray]:
    """The given unseen stretches (frames a..b-1), looked at in the video. zone: each frame's zone as worked out so
    far; pos: where the tadpole's eyes were seen (NaN = unseen); read(i): video frame i, gray. Returns two masks:
    frames in which the light is empty (it was in the dark), frames in which the tadpole is in the light. log: one
    dict per stretch."""
    import cv2

    n = len(zone)
    gone, there = np.zeros(n, bool), np.zeros(n, bool)
    if not stretches or not np.isfinite(bl_px) or bl_px <= 0:
        return gone, there
    seen = np.isfinite(pos).all(axis=1)
    roi_obj = next(z for z in layout.zones if z.name == roi)
    scene = light_scene(frame_shape, layout.arena, roi_obj, bl_px)
    if scene.mask.sum() < 50:
        return gone, there
    X, Y = np.meshgrid(scene.xs, scene.ys)
    step = max(1, int(round(STEP_S * fps)))
    for s, e in stretches:
        row = {"from": s, "to": e, "seconds": (e - s) / fps, "gone_s": 0.0, "there_s": 0.0, "note": ""}
        if log is not None:
            log.append(row)
        k = max(2, int(round(ANCHOR_S * fps)))
        near = [i for i in (*range(max(0, s - k), s, max(1, k // 5)), *range(e, min(n, e + k), max(1, k // 5))) if seen[i]]
        empty = _empty_frames(seen, zone == hidden_zone, pos, s, e, fps, bl_px)
        if len(near) < 4 or len(empty) < 5:
            row["note"] = "too few frames to compare with"
            continue
        ims = [read(int(first_frame + i)) for i in empty]
        ims = [vf.shrink(scene, im) for im in ims if im is not None]
        if len(ims) < 5:
            row["note"] = "video not read"
            continue
        bg = np.median(np.stack(ims), axis=0).astype(np.float32)
        size = max(3, int(round(PATCH_BL * bl_px * scene.scale)) | 1)
        ds, here, at_i = [], [], []
        for i in near:
            im = read(int(first_frame + i))
            if im is not None:
                ds.append(_darker(scene, im, bg))
                here.append(np.hypot(X - pos[i, 0], Y - pos[i, 1]) <= vf.CAL_MATCH_BL * bl_px)
                at_i.append(i)
        peaks = [float(d[h].max()) if h.any() else 0.0 for d, h in zip(ds, here)]
        above = max(CLEAR_MIN, CLEAR * float(np.median(peaks))) if peaks else np.inf
        own = [float(_patches(d, above, size)[h].max()) if h.any() else 0.0 for d, h in zip(ds, here)]
        ref = float(np.median(own)) if own else 0.0
        row["shown_next_to_it"] = float(np.mean([o > 0.25 * ref for o in own])) if ref > 0 else 0.0
        if ref <= 0 or len(ds) < 4 or row["shown_next_to_it"] < ANCHOR_MIN:
            row["note"] = "the tadpole does not show in the frames next to it"
            continue
        # the tadpole is in one place: what is as dark away from it, in all the frames before the stretch or in all
        # those after it, is a mark: not looked at
        mark = np.zeros(scene.mask.shape, bool)
        for side in (lambda i: i < s, lambda i: i >= e):
            of = [(d, i) for d, i in zip(ds, at_i) if side(i)]
            if len(of) >= 2:
                spot = np.min([d for d, _ in of], axis=0) > above
                for _, i in of:
                    spot &= np.hypot(X - pos[i, 0], Y - pos[i, 1]) > 1.2 * bl_px
                mark |= spot
        if mark.any():
            w = max(3, int(round(MARK_EDGE_BL * bl_px * scene.scale)) * 2 + 1)
            mark = cv2.dilate(mark.astype(np.uint8), np.ones((w, w), np.uint8)) > 0
        at = np.arange(s + step // 2, e, step)
        share = np.full(len(at), np.nan)
        for q, i in enumerate(at):
            im = read(int(first_frame + i))
            if im is not None:
                d = _darker(scene, im, bg)
                d[mark] = 0.0
                share[q] = float(_patches(d, above, size).max()) / ref
        if np.isnan(share).mean() > 0.1:
            row["note"] = "video not read"
            continue
        away = np.nan_to_num(share, nan=1.0) < SHARE
        for want in (True, False):  # short breaks of either kind belong to what is around them
            for a, b in runs(away == want):
                if (b - a) * step < RUN_S * fps and a > 0 and b < len(away):
                    away[a:b] = not want
        which = np.clip((np.arange(s, e) - s) // step, 0, len(at) - 1)
        gone[s:e], there[s:e] = away[which], ~away[which]
        row.update(gone_s=float(gone[s:e].sum() / fps), there_s=float(there[s:e].sum() / fps),
                   darkest=float(np.nanmax(share)), middle=float(np.nanmedian(share)))
    return gone, there


def decide(df, layout, params, read, first_frame: int, frame_shape, cut_off: bool = False, log: list | None = None):
    """Unseen stretches of MIN_S or longer between two sightings in the light (or up to the start or end of the
    window), decided by the video: df with their zone set, and the seconds that became dark and light. cut_off: the
    video cuts off a part of the light, so an empty light proves nothing."""
    info = {"looked": 0, "dark_s": 0.0, "light_s": 0.0, "undecided": 0}
    hz, roi = params.zones.hidden_zone, layout.roi_zone()
    if not hz or hz not in layout.zone_names or not roi or roi == hz:
        return df, info
    fps, bl = df.attrs["fps"], df.attrs["body_length_px"]
    z = df["zone"].fillna("").astype(str).to_numpy().copy()
    pos = df[["zone_pt_x_px", "zone_pt_y_px"]].to_numpy(float)
    seen = np.isfinite(pos).all(axis=1)
    todo = [(s, e) for s, e in runs(~seen & (z != hz)) if (e - s) >= MIN_S * fps
            and (s == 0 or z[s - 1] == roi) and (e == len(z) or z[e] == roi)]
    if not todo:
        return df, info
    rows: list[dict] = []
    gone, there = look(z, pos, read, first_frame, layout, roi, hz, frame_shape, bl, fps, todo, rows)
    if cut_off:
        for r in rows:
            if r["gone_s"]:
                r["note"] = "the video cuts off a part of the light: not decided"
        gone[:] = False
    new_light = there & (z != roi)
    info.update(looked=len(todo), dark_s=float(gone.sum() / fps), light_s=float(new_light.sum() / fps),
                undecided=sum(bool(r["note"]) for r in rows))
    z[gone], z[new_light] = hz, roi
    df = df.copy(deep=False)
    df["zone"] = z
    df["zone_by_video"] = gone | there
    if "zone_inferred" in df:
        df["zone_inferred"] = df["zone_inferred"].to_numpy(bool) | gone
    if "zone_stayed" in df:
        df["zone_stayed"] = df["zone_stayed"].to_numpy(bool) & ~gone
    if "zone_bridged" in df:
        df["zone_bridged"] = (df["zone_bridged"].to_numpy(bool) & ~gone) | new_light
    if log is not None:
        log.extend(rows)
    return df, info
