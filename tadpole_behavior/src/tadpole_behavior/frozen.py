"""Did the camera's picture freeze?

A camera's picture can get stuck at one moment and stay so
to the end, while the sound and the length of the file ran on. The tracker follows a still picture without complaint
(the tadpole just seems to rest). The camera's own motion data stops at the same second: nothing to rescue.

How it is seen: two frames of a real video always differ, by the noise of the picture if nothing else. The mean change
of the whole picture between frames 15 s apart was 0.47 gray levels or more in live videos, whatever the
tadpole did, and 0.06 or less in frozen ones (measured on frames made half as large; at full size, as here, 0.12
or less against 1.2 or more). No small part of the picture may change either (frozen 0.8 or less
in every square, a tadpole that moved 4 or more), so a video without noise is not taken for a frozen one. It cannot be seen in the track: a tadpole that is not detected in
the frozen image leaves no track at all.

What is done with it (pipeline.analyze_trial): the trial ends where the picture froze, as if the video ended there; the
report says so, and the trial is left out of group comparisons (database: exclude = yes, unless you typed something
else there), because most of its 15 minutes were never filmed.
"""
from __future__ import annotations

import numpy as np

SAME = 0.25  # mean gray change of the whole picture: below = the same image, if no square changed either
SAME_SQUARE = 2.0  # the largest mean change in any square of SQUARE x SQUARE of the pixels compared
SQUARE = 16
STEP_S = 30.0  # how far apart the frames compared are
MIN_S = 5.0  # a picture that stood still for less than this at the very end is not reported


def same(a: np.ndarray | None, b: np.ndarray | None) -> bool | None:
    """Are two gray frames the same image? None if one could not be read."""
    if a is None or b is None or a.shape != b.shape:
        return None
    d = np.abs(a[::2, ::2].astype(np.int16) - b[::2, ::2])
    if d.mean() >= SAME:
        return False
    h, w = d.shape[0] // SQUARE * SQUARE, d.shape[1] // SQUARE * SQUARE
    if not h or not w:
        return bool(d.max() < SAME_SQUARE)
    return bool(d[:h, :w].reshape(h // SQUARE, SQUARE, w // SQUARE, SQUARE).mean((1, 3)).max() < SAME_SQUARE)


def froze_at(read, first: int, last: int, fps: float) -> tuple[int, int] | None:
    """(first frame of the still picture, last frame known to show it) between frames first and last, or None.
    read(i) gives frame i as a gray image. One frame every STEP_S is compared with the one before; where two are the
    same image, the moment it began is found by halving. The end of the stretch is where the next step differs."""
    first, last = int(first), int(last)
    if not fps or last - first < MIN_S * fps:
        return None
    step = max(1, int(round(STEP_S * fps)))
    at = list(range(first, last, step))
    if last - at[-1] < MIN_S * fps and len(at) > 1:
        at.pop()  # the last step reaches to the very end instead of a short one after it
    at.append(last)
    prev, start, end = read(at[0]), None, None
    for a, b in zip(at, at[1:]):
        im = read(b)
        alike = same(prev, im)
        if alike and start is None:
            start, still = a, im
        if alike:
            end = b
        elif start is not None and alike is False:
            break  # the picture came back
        if im is not None:
            prev = im
    if start is None:
        # frozen only since a moment between the last two frames compared: is the end already still?
        k = last - int(round(MIN_S * fps))
        still = read(last)
        if k <= at[-2] or not same(read(k), still):
            return None
        start, end = k, last
    lo, hi = max(first, start - step), start  # still from hi on; lo is before it (or the start of the video)
    if same(read(lo), still):
        return lo, end
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if same(read(mid), still):
            hi = mid
        else:
            lo = mid
    return hi, end


def video_froze_at(path, end_s: float = 960.0) -> float | None:
    """The time (s) at which one video's picture froze, looked for from its start to end_s (16:00, where a trial ends);
    None = it did not, or the video cannot be read. About 10 seconds for a GoPro recording: the Join page tells at
    once, while the tadpole may still be tested again."""
    from .io import frame_times
    from .lookalike import frame_reader
    from .videofind import _frame_count

    try:
        n = _frame_count(path)
        times = frame_times(path)
        if not n or times is None or len(times) < 2:
            return None
        fps = (len(times) - 1) / float(times[-1] - times[0])
        found = froze_at(frame_reader([(path, n)]), 0, min(n, len(times), int(np.searchsorted(times, end_s))) - 1, fps)
        return None if found is None else float(times[found[0]])
    except Exception:  # noqa: BLE001 - an extra check: it never stops the joining
        return None
