"""Was the dish disturbed during the analysed part of the video? A check without the model.

Hands putting the tadpole in late, the whiteboard held up again, the dish nudged or the room lights switched on
during 1:00-16:00 all change a large part of the picture, while the tadpole itself changes a tiny patch (about 0.2 %
of it). So one picture per second of the video (video_health.pictures) is compared with the trial's background
picture: each one's share of pixels that differ clearly (after taking out an overall brightness change) is measured,
and stretches where more than THRESHOLD of the picture changed are listed in times_to_check.xlsx ("Something large
changed in the picture"), for a person to look at. Nothing is changed in the measurements.
"""
from __future__ import annotations

import numpy as np

THRESHOLD = 0.03  # share of the picture that changed: tadpole about 0.002, hands / lights / whiteboard 0.1-0.7
PIXEL_DIFF = 40  # grey levels a pixel must differ by (after the brightness shift is taken out)
MERGE_S = 3.0  # changed samples this close together form one stretch
WIDTH = 320  # frames are compared at this width


def samples(pictures: np.ndarray, times: np.ndarray, background: np.ndarray) -> list[tuple[float, float]]:
    """[(video time s, share of the picture changed), ...] for gray pictures of the video (video_health.pictures)."""
    import cv2

    bg = background if background.ndim == 2 else cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    size = (WIDTH, max(2, int(round(bg.shape[0] * WIDTH / bg.shape[1] / 2)) * 2))
    bg = cv2.resize(bg, size, interpolation=cv2.INTER_AREA).astype(np.int16)
    bg = bg - int(np.median(bg))
    out = []
    for f, t in zip(pictures, times):
        f = cv2.resize(f, size, interpolation=cv2.INTER_AREA).astype(np.int16)
        out.append((round(float(t), 2), float((np.abs((f - int(np.median(f))) - bg) > PIXEL_DIFF).mean())))
    return out


def changed_stretches(samples: list[tuple[float, float]], threshold: float = THRESHOLD,
                      merge_s: float = MERGE_S) -> list[dict]:
    """Stretches of samples above threshold, joined when less than merge_s apart: [{start, end, peak}, ...]."""
    runs: list[dict] = []
    for t, frac in samples:
        if frac <= threshold:
            continue
        if runs and t - runs[-1]["end"] <= merge_s:
            runs[-1]["end"], runs[-1]["peak"] = t, max(runs[-1]["peak"], frac)
        else:
            runs.append({"start": t, "end": t, "peak": frac})
    return runs
