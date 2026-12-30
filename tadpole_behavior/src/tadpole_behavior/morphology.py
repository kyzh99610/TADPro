"""Body size and shape from the tracked points.

- Body length (mm) and the distance between the eyes (interocular distance, mm), measured with the bend of the
  GoPro Wide lens taken out, so trials filmed in different camera modes can be compared (IVF vs naturally mated).
- Their ratio (body length in eye distances): a scale-free proportion. Far from the usual ~3 it means odd
  proportions or a measuring problem (the tail tip missed, the eyes misplaced).
- Odd body shape per detection: the eye distance, the eyes-to-gut distance and the eyes-to-gut-to-tail-tip path
  compared with the tadpole's own usual values. Two of the three far off = a detection that does not look like this
  tadpole: a look-alike (a mark, the tadpole's mirror image), a detection mixed between the tadpole and a mark,
  or the tadpole seen side-on. Stretches of it are listed among the times to check.

Body length in pixels (the unit of BL/s speeds) and every position, zone and PI are not changed by any of this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Barrel bend of the GoPro "Wide" field of view, division model about the picture center:
#   undistorted = c + (p - c) / (1 + k r^2),  r = |p - c| / half the picture diagonal.
# Fitted on the straight edges of the screen's black rectangle in the background frames of three
# 2.7K 4:3 sessions: the edges sag 22-27 px; with k = -0.575 they are
# straight to 0.6-1.2 px. 2.7K 4:3 is filmed in Wide only; the 16:9 sessions (2704x1520, 1920x1080, phone videos)
# show straight screen edges, so they need no correction.
WIDE_LENS_K = -0.575
LENS_BY_FRAME = {(2028, 2704): WIDE_LENS_K, (2704, 2028): WIDE_LENS_K}  # (height, width)

SHAPE_COLUMNS = ("eye_sep_rel", "head_len_rel", "body_path_rel")
ODD_MERGE_S = 5.0  # odd stretches closer than this are one row in the times to check


def lens_k(setting, frame_shape) -> float:
    """The lens coefficient for a video: morphology.lens_k = 'auto' (by frame size) or a number."""
    if setting is None:
        return 0.0
    if isinstance(setting, str):
        if setting.strip().lower() != "auto":
            return float(setting)
        if not frame_shape:
            return 0.0
        return LENS_BY_FRAME.get((int(frame_shape[0]), int(frame_shape[1])), 0.0)
    return float(setting)


def undistort(xy: np.ndarray, k: float, frame_shape) -> np.ndarray:
    """Points (..., 2) in the video's pixels -> the same points with the lens bend taken out (pixels)."""
    xy = np.asarray(xy, float)
    if not k or not frame_shape:
        return xy
    h, w = float(frame_shape[0]), float(frame_shape[1])
    c = np.array([w / 2, h / 2])
    r2 = (np.sum((xy - c) ** 2, axis=-1, keepdims=True)) / ((w * w + h * h) / 4)
    return c + (xy - c) / (1 + k * r2)


def undistorted_px_per_mm(arena, k: float, frame_shape) -> float | None:
    """Pixels per mm of the dish after the lens bend is taken out (the dish circle undistorted and refitted)."""
    ppm = arena.px_per_mm
    if not ppm or not k or not frame_shape:
        return ppm
    circ = undistort(arena.polygon(360), k, frame_shape)
    a = np.column_stack([2 * circ, np.ones(len(circ))])
    sol = np.linalg.lstsq(a, np.sum(circ ** 2, axis=1), rcond=None)[0]
    r = float(np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2))
    return 2.0 * r / float(arena.diameter_mm)


def body_size(pts: dict | None, bl_px: float, bl_note: str | None, arena, params, frame_shape) -> dict:
    """Trial values: body length and eye distance in mm (lens bend out), their ratio, and what they are from.
    pts: the kept detections the body length is measured on (CleanPose.size_points): head, body, tail, left_eye,
    right_eye, each (n, 2) pixels with NaN where missing."""
    mp = params.morphology
    k = lens_k(mp.lens_k, frame_shape)
    out = {"body_length_mm": np.nan, "eye_distance_mm": np.nan, "body_length_eye_ratio": np.nan,
           "qc_lens_k": k, "qc_body_length_detections": 0, "qc_eye_distance_detections": 0}
    ppm_u = undistorted_px_per_mm(arena, k, frame_shape) if arena is not None else None
    nominal = bool(bl_note) and "nominal" in str(bl_note)
    if pts is None:  # the detections are not at hand (a track cleaned elsewhere): body length as measured, in mm
        ppm = arena.px_per_mm if arena is not None else None
        if ppm and not nominal and np.isfinite(bl_px):
            out["body_length_mm"] = bl_px / ppm
        return out
    h, b, t = (undistort(pts[n], k, frame_shape) for n in ("head", "body", "tail"))
    path = np.linalg.norm(h - b, axis=1) + np.linalg.norm(b - t, axis=1)
    out["qc_body_length_detections"] = int(np.isfinite(path).sum())
    bl_u = np.nan
    if not nominal:  # nominal = not measured (the tadpole was almost never seen): no size
        from .preprocess import _path_length

        bl_u, _ = _path_length(h, b, t, params.cleaning.body_length_percentile)  # = body_length_px when k = 0
    eye_u = np.nan
    if pts.get("left_eye") is not None and pts.get("right_eye") is not None:
        e = np.linalg.norm(undistort(pts["left_eye"], k, frame_shape) - undistort(pts["right_eye"], k, frame_shape),
                           axis=1)
        ok_e = np.isfinite(e)
        if ok_e.sum() >= 10:
            # head level: not tilted (a tilted head brings the eyes closer together in the picture)
            level = ok_e & (e >= params.head.tilt_eye_sep_rel * np.nanmedian(e[ok_e]))
            out["qc_eye_distance_detections"] = int(level.sum())
            eye_u = float(np.nanmedian(e[level]))
    if ppm_u:
        out["body_length_mm"] = bl_u / ppm_u if np.isfinite(bl_u) else np.nan
        out["eye_distance_mm"] = eye_u / ppm_u if np.isfinite(eye_u) else np.nan
    if np.isfinite(bl_u) and np.isfinite(eye_u) and eye_u > 0:
        out["body_length_eye_ratio"] = bl_u / eye_u
    return out


def shape_columns(df: pd.DataFrame, params) -> pd.DataFrame:
    """Per frame: head_len_rel (eyes -> gut), body_path_rel (eyes -> gut -> tail tip) relative to the trial's
    medians over detected frames (eye_sep_rel is already in the table), and shape_odd: a detected frame with two of
    the three outside morphology.shape_low-shape_high x the usual value."""
    mp = params.morphology
    n = len(df)
    out = pd.DataFrame(index=df.index)
    det = df["valid"].to_numpy(bool).copy()
    if "interpolated" in df:
        det &= ~df["interpolated"].to_numpy(bool)

    def xy(p):
        c = (f"{p}_x_px", f"{p}_y_px")
        return df[list(c)].to_numpy(float) if all(x in df for x in c) else np.full((n, 2), np.nan)

    h, b, t = xy("head"), xy("body"), xy("tail")
    head = np.linalg.norm(h - b, axis=1)
    path = head + np.linalg.norm(b - t, axis=1)
    rel = {}
    for name, v in (("head_len_rel", head), ("body_path_rel", path)):
        ok = det & np.isfinite(v)
        rel[name] = v / np.nanmedian(v[ok]) if ok.sum() >= 10 else np.full(n, np.nan)
        out[name] = rel[name]
    eye = df["eye_sep_rel"].to_numpy(float) if "eye_sep_rel" in df else np.full(n, np.nan)
    lo, hi = mp.shape_low, mp.shape_high
    with np.errstate(invalid="ignore"):
        odd_n = sum(((v < lo) | (v > hi)).astype(int) for v in (eye, rel["head_len_rel"], rel["body_path_rel"]))
    out["shape_odd"] = det & (odd_n >= 2)
    return out


def odd_shape_stretches(df: pd.DataFrame, params) -> list[tuple[int, int, dict]]:
    """Stretches where most detections have an odd shape: [(start, end, details)] with end exclusive. A stretch =
    at least morphology.odd_shape_min_s where >= odd_shape_share of the detected frames in a 1 s window are odd."""
    from .events import runs

    mp = params.morphology
    if "shape_odd" not in df or mp.odd_shape_min_s <= 0:
        return []
    fps = df.attrs["fps"]
    det = df["valid"].to_numpy(bool).copy()
    if "interpolated" in df:
        det &= ~df["interpolated"].to_numpy(bool)
    odd = df["shape_odd"].to_numpy(bool)
    w = max(1, int(round(fps)))
    k = np.ones(w)
    share = np.convolve(odd.astype(float), k, "same") / np.maximum(np.convolve(det.astype(float), k, "same"), 1)
    flag = (share >= mp.odd_shape_share) & det
    # one row for one event: stretches less than ODD_MERGE_S apart are joined
    joined: list[list[int]] = []
    for s, e in runs(flag):
        if joined and (s - joined[-1][1]) / fps < ODD_MERGE_S:
            joined[-1][1] = e
        else:
            joined.append([s, e])
    out = []
    for s, e in joined:
        if (e - s) / fps < mp.odd_shape_min_s:
            continue
        seg = slice(s, e)
        med = {c: float(np.nanmedian(df[c].to_numpy(float)[seg][det[seg]])) if c in df else np.nan
               for c in SHAPE_COLUMNS}
        out.append((int(s), int(e), med))
    return out


def frac_shape_odd(df: pd.DataFrame) -> float:
    """Share of the detected frames with an odd body shape."""
    if "shape_odd" not in df:
        return np.nan
    det = df["valid"].to_numpy(bool).copy()
    if "interpolated" in df:
        det &= ~df["interpolated"].to_numpy(bool)
    return float(df["shape_odd"].to_numpy(bool)[det].mean()) if det.any() else np.nan


# ---- across trials: sizes that look wrong
# body length / eye distance: outside this range the tadpole is narrow-headed or its tail tip was placed far out
RATIO_RANGE = (2.2, 3.6)
SIZE_Z = 3.0  # body length or eye distance beyond this many robust SDs of all trials
ODD_SHAPE_FRAC = 0.05  # more than this share of the detections odd
# the same tadpole tested again within REPEAT_DAYS: body length and eye distance both changed by more than
# REPEAT_CHANGE the same way (more than growth over 1-3 days and the measuring noise)
REPEAT_DAYS = 3
REPEAT_CHANGE = 0.12
# A tadpole seen mostly darting in and out of the light is measured on blurred, partly hidden bodies. Shown with the repeat flags.
PI_SIZE_SLOPE = 0.1


def _robust_z(v: pd.Series) -> pd.Series:
    v = pd.to_numeric(v, errors="coerce")
    med = v.median()
    mad = 1.4826 * (v - med).abs().median()
    return (v - med) / mad if mad and np.isfinite(mad) else v * np.nan


def size_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Trials whose size or shape looks wrong, one row per flag: trial, check, value, details.
    df: one row per trial with trial, body_length_mm, eye_distance_mm, body_length_eye_ratio, qc_frac_shape_odd and,
    for the repeat check, tadpole and date. Nothing here says the tadpole is abnormal: each flag is a reason to look
    at the tadpole on the video (a small or odd-shaped tadpole, the wrong tadpole, or a measuring problem)."""
    rows = []

    def flag(r, check, value, details):
        rows.append({"trial": r["trial"], "check": check, "value": value, "details": details})

    d = df.reset_index(drop=True)
    z = {c: _robust_z(d[c]) if c in d else pd.Series(np.nan, index=d.index)
         for c in ("body_length_mm", "eye_distance_mm")}
    for i, r in d.iterrows():
        for c, name in (("body_length_mm", "body length"), ("eye_distance_mm", "eye distance")):
            zz = z[c].iloc[i]
            if np.isfinite(zz) and abs(zz) > SIZE_Z:
                flag(r, name, round(float(r[c]), 2),
                     f"{name} {float(r[c]):.2f} mm, {zz:+.1f} robust SD from all trials: "
                     f"{'small' if zz < 0 else 'large'} tadpole, or a measuring problem")
        ratio = pd.to_numeric(pd.Series([r.get("body_length_eye_ratio")]), errors="coerce").iloc[0]
        if np.isfinite(ratio) and not RATIO_RANGE[0] <= ratio <= RATIO_RANGE[1]:
            flag(r, "proportions", round(float(ratio), 2),
                 f"body length {ratio:.2f} eye distances (usual {RATIO_RANGE[0]}-{RATIO_RANGE[1]}): "
                 f"{'a short body or tail for its head' if ratio < RATIO_RANGE[0] else 'a narrow head for its length'}"
                 ", or the tail tip / eyes placed wrong")
        odd = pd.to_numeric(pd.Series([r.get("qc_frac_shape_odd")]), errors="coerce").iloc[0]
        if np.isfinite(odd) and odd > ODD_SHAPE_FRAC:
            flag(r, "odd shape", round(float(odd), 3),
                 f"{100 * odd:.0f} % of the detections do not look like this tadpole (usual under 1 %): look-alikes "
                 "in the track? See 'Odd body shape' in the times to check")
    if {"tadpole", "date"} <= set(d.columns):
        dd = d.assign(_date=pd.to_datetime(d["date"], errors="coerce")).dropna(subset=["tadpole", "_date"])
        for _, g in dd.groupby("tadpole"):
            g = g.sort_values("_date")
            for a in range(len(g)):
                for b in range(a + 1, len(g)):
                    ra, rb = g.iloc[a], g.iloc[b]
                    days = (rb["_date"] - ra["_date"]).days
                    if days > REPEAT_DAYS:
                        continue
                    ch = []
                    for c in ("body_length_mm", "eye_distance_mm"):
                        va, vb = (pd.to_numeric(pd.Series([x[c] if c in x else np.nan]), errors="coerce").iloc[0]
                                  for x in (ra, rb))
                        ch.append(vb / va - 1 if np.isfinite(va) and np.isfinite(vb) and va > 0 else np.nan)
                    if all(np.isfinite(ch)) and min(abs(c) for c in ch) > REPEAT_CHANGE and np.sign(ch[0]) == np.sign(ch[1]):
                        pi = [pd.to_numeric(pd.Series([x.get("roi_frac_time", np.nan)]), errors="coerce").iloc[0]
                              for x in (ra, rb)]
                        why = ""
                        lvd = "lvd" in f"{rb.get('test', '')} {rb['trial']}".lower()
                        if all(np.isfinite(pi)) and lvd:
                            dpi = pi[1] - pi[0]
                            why = (f"; PI {pi[0]:.2f} -> {pi[1]:.2f}, which in light/dark alone goes with about "
                                   f"{PI_SIZE_SLOPE * dpi:+.0%} in both sizes")
                        flag(rb, "size vs earlier trial", round(float(ch[0]), 3),
                             f"body length {ch[0]:+.0%} and eye distance {ch[1]:+.0%} from {ra['trial']} "
                             f"{days} day(s) before{why}: the same tadpole? (or a different dish scale)")
    return pd.DataFrame(rows, columns=["trial", "check", "value", "details"])
