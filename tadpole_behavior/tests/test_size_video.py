"""Body length to the tail fin tip on enhanced close-ups of the video (size_video.py)."""
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from tadpole_behavior import size_video as sv

GUT, TAIL_END, FIN_TIP, HEAD = (400.0, 300.0), (440.0, 300.0), (455.0, 300.0), (385.0, 300.0)
BL = 55.0  # tracked eyes -> gut -> tail end, px


def _scene(bg_bgr, seed=0, fin=0.9, blur=0.8):
    """A backlit tadpole: dark head and gut, a dark tail stripe to TAIL_END, then a faint fin to FIN_TIP."""
    rng = np.random.default_rng(seed)
    h, w = 600, 800
    bg = np.empty((h, w, 3), np.float32)
    bg[:] = bg_bgr
    trans = np.ones((h, w), np.float32)  # share of the screen's light the tadpole lets through
    cv2.ellipse(trans, (395, 300), (14, 10), 0, 0, 360, 0.25, -1)  # head and gut
    cv2.line(trans, (400, 300), (440, 300), 0.45, 3)  # tail muscle
    cv2.line(trans, (440, 300), (455, 300), fin, 2)  # clear fin
    trans = cv2.GaussianBlur(trans, (0, 0), blur)
    frame = bg * trans[..., None] + rng.normal(0, 1.5, bg.shape)
    return np.clip(frame, 0, 255).astype(np.uint8), bg.astype(np.uint8)


ARENA = SimpleNamespace(cx=400.0, cy=300.0, r=280.0)


@pytest.mark.parametrize("bg_bgr", [(225, 230, 228), (36, 176, 15)])  # white, the GvL green
def test_outline_reaches_the_fin_tip(bg_bgr):
    frame, bg = _scene(bg_bgr)
    o = sv.outline(frame, bg, ARENA, HEAD, GUT, TAIL_END, BL)
    assert o and not o["touch"]
    tip = o["along"][-1]
    # the fin tip, not the tracked tail end, within a pixel or two
    assert tip[0] == pytest.approx(FIN_TIP[0], abs=2.5) and tip[1] == pytest.approx(300, abs=2.0)
    assert sv.smooth_length(o["along"], 0.08 * BL * sv.UP) == pytest.approx(FIN_TIP[0] - GUT[0], rel=0.08)


def test_same_length_on_white_and_on_green():
    lengths = []
    for bg_bgr in ((225, 230, 228), (36, 176, 15)):
        frame, bg = _scene(bg_bgr, seed=1)
        o = sv.outline(frame, bg, ARENA, HEAD, GUT, TAIL_END, BL)
        lengths.append(sv.smooth_length(o["along"], 0.08 * BL * sv.UP))
    assert lengths[0] == pytest.approx(lengths[1], rel=0.04)


def test_outline_into_the_crop_edge_or_dark_is_not_used():
    frame, bg = _scene((225, 230, 228))
    dim = np.clip((452 - np.arange(frame.shape[1])) / 6.0, 0.03, 1.0)[None, :, None]  # the dark zone from x ~450
    frame, bg = (frame * dim).astype(np.uint8), (bg * dim).astype(np.uint8)  # the fin runs into it: not backlit
    o = sv.outline(frame, bg, ARENA, HEAD, GUT, TAIL_END, BL)
    assert o["touch"]
    frame, bg = _scene((225, 230, 228))
    o = sv.outline(frame, bg, ARENA, HEAD, GUT, TAIL_END, 300.0)  # crop larger than the picture
    assert o == {}


def _rows(n, video=10.0, eyes=2.5, touch=False):
    return pd.DataFrame({"frame": np.arange(n) * 60, "zone": "light", "speed_bl_s": 0.2, "dist_wall_bl": 1.0,
                         "head_x_px": 1.0, "head_y_px": 1.0, "body_x_px": 2.0, "body_y_px": 2.0, "tail_x_px": 3.0,
                         "tail_y_px": 3.0, "sigma": 0.01, "touch": touch, "track_mm": 8.0,
                         "video_mm": video, "eyes_mm": eyes})[sv.CACHE_COLUMNS]


def test_trial_values():
    v = sv.trial_values(_rows(20))
    assert v["body_length_video_mm"] == pytest.approx(10.0)
    assert v["body_length_video_eye_ratio"] == pytest.approx(4.0)
    assert v["qc_size_video_frames"] == 20
    few = sv.trial_values(_rows(sv.MIN_FRAMES - 1))
    assert np.isnan(few["body_length_video_mm"]) and few["qc_size_video_frames"] == sv.MIN_FRAMES - 1
    assert sv.trial_values(_rows(20, touch=True))["qc_size_video_frames"] == 0
    assert np.isnan(sv.trial_values(None)["body_length_video_mm"])


def test_cache_reused_only_while_the_track_is_unchanged(tmp_path):
    df = pd.DataFrame({c: np.full(2000, v) for c, v in (("head_x_px", 1.0), ("head_y_px", 1.0), ("body_x_px", 2.0),
                                                       ("body_y_px", 2.0), ("tail_x_px", 3.0), ("tail_y_px", 3.0))})
    p = tmp_path / "t.size_video.csv"
    assert sv.cached(p, df) is None
    _rows(10).to_csv(p, index=False)
    assert len(sv.cached(p, df)) == 10
    df.loc[120, "tail_x_px"] = 3.5  # the track moved at a measured frame: measure again
    assert sv.cached(p, df) is None


def test_pick_tiers_prefers_slow_frames_away_from_the_wall():
    n = 3000
    c = pd.DataFrame({"speed_bl_s": np.where(np.arange(n) < 1000, 0.3, 2.0),
                      "dist_wall_bl": np.where(np.arange(n) % 2 == 0, 1.0, 0.2)})
    p = sv.pick_tiers(c, 10)
    assert len(p) == 10 and (p.speed_bl_s < sv.SLOW_BL_S).all() and (p.dist_wall_bl > sv.AWAY_BL).all()
    assert np.diff(np.sort(p.index)).min() >= sv.GAP_FRAMES
    few = sv.pick_tiers(c.iloc[:100], 10)  # 50 slow-and-away frames fit only 1-2 picks 60 apart: filled up
    assert len(few) >= 2 and (few.speed_bl_s < sv.SLOW_BL_S).all()
