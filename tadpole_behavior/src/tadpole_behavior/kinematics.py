"""Per-frame kinematic features.

Angle convention: degrees, counter-clockwise positive **as seen in the image with y
pointing up** (i.e. the image y axis is flipped). With a camera above the dish
(dorsal view) a positive change in heading is a LEFT turn for the tadpole.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .arena import ArenaLayout
from .config import AnalysisParams
from .events import debounce_labels
from .preprocess import CleanPose


def wrap_deg(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def angle_of(vec: np.ndarray) -> np.ndarray:
    """Angle (deg, math orientation) of image-space vectors."""
    return np.degrees(np.arctan2(-vec[:, 1], vec[:, 0]))


def unwrap_nan(angle_deg: np.ndarray) -> np.ndarray:
    """np.unwrap that tolerates NaNs (each valid segment is unwrapped)."""
    out = np.array(angle_deg, float)
    ok = np.isfinite(out)
    if ok.sum() > 1:
        out[ok] = np.degrees(np.unwrap(np.radians(out[ok])))
    return out


def edge_band_px(layout: ArenaLayout, params: AnalysisParams, bl_px: float) -> float:
    t = params.thigmotaxis
    r = layout.arena.r
    if t.edge_mode == "equal_area":
        return r * (1 - 1 / np.sqrt(2))
    if t.edge_mode == "fraction":
        return t.edge_value * r
    if t.edge_mode == "body_lengths":
        return t.edge_value * bl_px
    if t.edge_mode == "mm":
        ppm = layout.arena.px_per_mm
        if not ppm:
            raise ValueError("thigmotaxis.edge_mode='mm' needs arena_diameter_mm")
        return t.edge_value * ppm
    raise ValueError(f"Unknown thigmotaxis.edge_mode: {t.edge_mode}")


# The head cannot point further from the gut-to-eyes direction than this: one eye was put in the wrong place (barely
# visible eyes, low confidence). In earlier versions those
# frames gave "head turns" of 180 degrees.
MAX_HEAD_YAW_DEG = 60.0


def compute_kinematics(cp: CleanPose, layout: ArenaLayout, params: AnalysisParams) -> pd.DataFrame:
    n = len(cp.position)
    fps = cp.fps
    bl = cp.body_length_px
    ppm = layout.arena.px_per_mm
    t = np.arange(n) / fps

    pos = cp.position
    # speed from central differences of the smoothed position
    vel = np.gradient(pos, axis=0) * fps if n > 1 else np.zeros_like(pos)
    speed_px = np.linalg.norm(vel, axis=1)
    vmax = params.cleaning.max_speed_bl_s * bl if params.cleaning.max_speed_bl_s > 0 else np.inf
    with np.errstate(invalid="ignore"):
        speed_px = np.where(speed_px > vmax, np.nan, speed_px)  # a jump to a look-alike, not swimming

    heading = angle_of(cp.head - cp.body)
    heading_unw = unwrap_nan(heading)
    ang_vel = np.gradient(heading_unw) * fps if n > 1 else np.zeros(n)

    # body bend: angle of head segment relative to tail segment (0 = straight), from the hardly smoothed points: the
    # tail beat (8-12 Hz) does not survive the smoothing of the positions (cleaning.tail_smooth_window_s)
    qk = cp.quick or {"head": cp.head, "body": cp.body, "tail": cp.tail, "tail_mid": cp.tail_mid}
    bend = wrap_deg(angle_of(qk["head"] - qk["body"]) - angle_of(qk["body"] - qk["tail"]))
    bend_smooth = wrap_deg(heading - angle_of(cp.body - cp.tail))  # without the tail beat: review.stuck_spots
    # tail curvature (needs the "tail mid" node): direction of the front half of the tail
    # (tail mid -> gut) relative to the back half (tail end -> tail mid); 0 = straight tail
    if qk.get("tail_mid") is not None:
        tail_curve = wrap_deg(angle_of(qk["body"] - qk["tail_mid"]) - angle_of(qk["tail_mid"] - qk["tail"]))
    else:
        tail_curve = np.full(n, np.nan)

    # signed lateral tail displacement from the body axis (BL units);
    # positive = tail to the CCW side of the forward axis (tadpole's left, dorsal view)
    with np.errstate(invalid="ignore", divide="ignore"):
        fwd_up = (cp.head - cp.body) * [1, -1]
        fwd_up = fwd_up / np.linalg.norm(fwd_up, axis=1, keepdims=True)
    rel_up = (cp.tail - cp.body) * [1, -1]
    tail_lat_px = fwd_up[:, 0] * rel_up[:, 1] - fwd_up[:, 1] * rel_up[:, 0]

    # Head movements from the eyes. Head direction = perpendicular to the inter-ocular line
    # (independent of the gut/tail points); head yaw = head direction relative to the body axis.
    head_yaw = np.full(n, np.nan)
    head_dir = np.full(n, np.nan)
    eye_sep = np.full(n, np.nan)
    if cp.left_eye is not None and cp.right_eye is not None:
        lr = (cp.left_eye - cp.right_eye) * [1, -1]  # y-up
        s = cp.eye_sign * (1 if params.view == "dorsal" else -1)
        fwd = np.column_stack([lr[:, 1], -lr[:, 0]]) * s  # rotate -90 deg (dorsal)
        head_dir = np.degrees(np.arctan2(fwd[:, 1], fwd[:, 0]))
        head_yaw = wrap_deg(head_dir - heading)
        med = np.nanmedian(head_yaw) if np.isfinite(head_yaw).any() else 0.0
        head_yaw = wrap_deg(head_yaw - med)  # remove anatomical offset
        if params.measure_edge_fixes:
            with np.errstate(invalid="ignore"):
                off = np.abs(head_yaw) > MAX_HEAD_YAW_DEG
            head_dir[off] = head_yaw[off] = np.nan
        eye_sep = np.linalg.norm(cp.left_eye - cp.right_eye, axis=1)
    head_turn_rate = np.gradient(unwrap_nan(head_dir)) * fps if n > 1 else np.zeros(n)
    sep_med = np.nanmedian(eye_sep) if np.isfinite(eye_sep).any() else np.nan
    head_vel = np.gradient(cp.head, axis=0) * fps if n > 1 else np.zeros_like(cp.head)
    head_speed = np.linalg.norm(head_vel, axis=1)
    with np.errstate(invalid="ignore"):
        head_speed = np.where(head_speed > vmax, np.nan, head_speed) / bl

    dist_wall = layout.arena.dist_to_wall(pos)
    band = edge_band_px(layout, params, bl)
    valid = np.isfinite(pos).all(axis=1)
    in_edge = np.where(valid, dist_wall <= band, False)

    # zone membership: by default the head (eye midpoint), like manual scoring
    zp = params.zones.assign_by
    if zp not in ("head", "position"):
        raise ValueError(f"zones.assign_by must be 'head' or 'position', not {zp!r}")
    zone_pt = cp.head if zp == "head" else pos
    zone_raw = layout.assign(zone_pt) if layout.zones else np.full(n, "", dtype=object)
    zone = debounce_labels(zone_raw, int(round(params.zones.min_visit_s * fps)), params.zones.debounce_first_label)
    straddle = np.zeros(n, bool)
    if layout.zones and cp.left_eye is not None and cp.right_eye is not None:
        zl, zr = layout.assign(cp.left_eye), layout.assign(cp.right_eye)
        straddle = (zl != "") & (zr != "") & (zl != zr)  # one eye on each side of the border

    # tail activity: rolling SD of the tail's lateral offset (detects hovering with a
    # fluttering tail even when the body barely moves; works at 30 fps too)
    w = max(3, int(round(params.stalls.tail_window_s * fps)))
    tail_sd = (pd.Series(tail_lat_px / bl).rolling(w, center=True, min_periods=max(2, w // 2)).std()
               .to_numpy())

    df = pd.DataFrame(
        {
            "frame": np.arange(n),
            "time_s": t,
            "x_px": pos[:, 0],
            "y_px": pos[:, 1],
            "head_x_px": cp.head[:, 0],
            "head_y_px": cp.head[:, 1],
            "body_x_px": cp.body[:, 0],
            "body_y_px": cp.body[:, 1],
            "tail_x_px": cp.tail[:, 0],
            "tail_y_px": cp.tail[:, 1],
            "valid": valid,
            "raw_valid": cp.raw_valid,
            "interpolated": cp.interpolated,
            "video_fill": cp.video_fill if cp.video_fill is not None else np.zeros(n, bool),
            "mean_score": cp.mean_score,
            "speed_px_s": speed_px,
            "speed_bl_s": speed_px / bl,
            "heading_deg": heading,
            "ang_vel_deg_s": ang_vel,
            "bend_deg": bend,
            "bend_smooth_deg": bend_smooth,
            "tail_curve_deg": tail_curve,
            "tail_lateral_bl": tail_lat_px / bl,
            "head_yaw_deg": head_yaw,
            "head_dir_deg": head_dir,
            "head_turn_rate_deg_s": head_turn_rate,
            "head_speed_bl_s": head_speed,
            "eye_sep_bl": eye_sep / bl,
            "eye_sep_rel": eye_sep / sep_med,
            "dist_wall_px": dist_wall,
            "dist_wall_bl": dist_wall / bl,
            "in_edge": in_edge,
            "zone": zone,
            "zone_pt_x_px": zone_pt[:, 0],
            "zone_pt_y_px": zone_pt[:, 1],
            "straddle": straddle,
            "tail_sd_bl": tail_sd,
        }
    )
    if ppm:
        df["speed_mm_s"] = speed_px / ppm
        df["dist_wall_mm"] = dist_wall / ppm
    df.attrs.update(fps=fps, body_length_px=bl, px_per_mm=ppm, edge_band_px=band)
    df.attrs["roi_zone"] = layout.roi_zone() if layout.zones else None  # for bridge_same_zone_gaps
    return df
