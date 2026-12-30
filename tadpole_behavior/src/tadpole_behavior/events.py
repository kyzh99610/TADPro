"""Event detection on per-frame signals: run-length utilities, swim episodes (stretches of
continuous swimming between stops), stalls, zone visits."""

from __future__ import annotations

import numpy as np


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, end_exclusive) for each run of True values."""
    m = np.asarray(mask, bool).astype(np.int8)
    if m.size == 0:
        return []
    d = np.diff(np.r_[0, m, 0])
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def hysteresis(signal: np.ndarray, on: float, off: float) -> np.ndarray:
    """True from when signal rises above `on` until it falls below `off`.
    NaN ends an active period."""
    x = np.asarray(signal, float)
    out = np.zeros(len(x), bool)
    active = False
    for i, v in enumerate(x):
        if not np.isfinite(v):
            active = False
        elif active:
            active = v >= off
        else:
            active = v > on
        out[i] = active
    return out


def fill_short_gaps(mask: np.ndarray, max_gap: int, valid: np.ndarray | None = None) -> np.ndarray:
    """Set False runs of length <= max_gap that lie between True runs to True.
    Gaps containing invalid (NaN) frames are not filled."""
    m = np.asarray(mask, bool).copy()
    if max_gap <= 0:
        return m
    for s, e in runs(~m):
        if s == 0 or e == len(m) or (e - s) > max_gap:
            continue
        if valid is not None and not np.all(valid[s:e]):
            continue
        m[s:e] = True
    return m


def drop_short_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    m = np.asarray(mask, bool).copy()
    for s, e in runs(m):
        if e - s < min_len:
            m[s:e] = False
    return m


def detect_swimming(speed_bl_s: np.ndarray, fps: float, onset: float, offset: float,
                    min_duration_s: float, merge_gap_s: float) -> np.ndarray:
    """Boolean per-frame swimming mask from speed (body lengths / s); each True run is one
    swim episode."""
    valid = np.isfinite(speed_bl_s)
    m = hysteresis(speed_bl_s, onset, offset)
    m = fill_short_gaps(m, int(round(merge_gap_s * fps)), valid)
    m = drop_short_runs(m, max(1, int(round(min_duration_s * fps))))
    return m


def detect_stalls(speed_bl_s: np.ndarray, fps: float, max_speed: float, min_duration_s: float) -> np.ndarray:
    """Boolean per-frame mask of sustained immobility (NaN frames break a stall)."""
    slow = np.isfinite(speed_bl_s) & (speed_bl_s < max_speed)
    return drop_short_runs(slow, max(1, int(round(min_duration_s * fps))))


def debounce_labels(labels: np.ndarray, min_len: int, first_min: bool = False) -> np.ndarray:
    """Suppress brief label changes (e.g. jitter across a zone boundary).

    A new label is only accepted once it persists for >= min_len frames; shorter
    excursions keep the previous label. Empty labels ('' = missing) are kept as-is.
    first_min (zones.debounce_first_label): the first label must persist >= min_len frames too;
    shorter runs before the first such run take its label. False = the very first label is
    accepted however short it is (in earlier versions). With no run that long, the first label is
    taken either way.
    """
    lab = np.asarray(labels, dtype=object).copy()
    if min_len <= 1 or len(lab) == 0:
        return lab
    # run-length encode
    change = np.r_[True, lab[1:] != lab[:-1]]
    starts = np.where(change)[0]
    ends = np.r_[starts[1:], len(lab)]
    current = None
    if first_min:
        current = next((lab[s] for s, e in zip(starts, ends) if lab[s] != "" and e - s >= min_len), None)
    for s, e in zip(starts, ends):
        v = lab[s]
        if v == "":
            continue
        if current is None or v == current or (e - s) >= min_len:
            current = v
        else:
            lab[s:e] = current
    return lab


def border_episodes(signed_dist: np.ndarray, inside: np.ndarray, band: float, far: float | None = None,
                    heading: np.ndarray | None = None, min_turn_deg: float | None = None) -> dict[str, int]:
    """Classify visits to the ROI's stimulus border.

    A border episode is a run of frames within `band` of the border. The side the animal
    came from (frame before) and left to (frame after) give the outcome:
      outside -> inside : approach from outside that ENTERED the ROI
      outside -> outside: approach from outside that was REJECTED (U-turn at the border)
      inside  -> outside: approach from inside that EXITED
      inside  -> inside : approach from inside that RETURNED (turned back into the ROI)
    `inside` is the (debounced) ROI membership. Episodes touching missing data or the
    start/end of the recording are skipped.

    far (zones.border_episode_rule "approach"): with hysteresis. An episode starts when the animal
    comes within `band` and ends only when it is more than `far` from the border again (either
    side), so resting or jittering at the border is one episode; "left to" is the side at that
    point. With `heading` (body direction, deg) and min_turn_deg, "returned" / "rejected" also need
    the body to have turned >= min_turn_deg between the start and the end of the episode, so a
    straight swim past the ROI corner is neither (and is not counted at all). far None = every run
    within `band` counts (in earlier versions).
    """
    sd = np.asarray(signed_dist, float)
    ins = np.asarray(inside, bool)
    finite = np.isfinite(sd)
    near = finite & (np.abs(np.where(finite, sd, np.inf)) < band)
    c = dict(entered=0, rejected=0, exited=0, returned=0)
    if far is not None:
        from .kinematics import unwrap_nan

        n = len(sd)
        beyond = finite & (np.abs(np.where(finite, sd, 0.0)) > far)
        i = 0
        while i < n:
            if not near[i]:
                i += 1
                continue
            s, j = i, i + 1
            while j < n and finite[j] and not beyond[j]:
                j += 1
            i = j
            if s == 0 or not finite[s - 1] or j >= n or not finite[j]:
                continue  # touches the window's start / end or missing data
            before, after = ins[s - 1], ins[j]
            if before == after and heading is not None and min_turn_deg is not None:
                h = unwrap_nan(np.asarray(heading, float)[s:j + 1])
                ok = np.flatnonzero(np.isfinite(h))
                turn = float(h[ok[-1]] - h[ok[0]]) if len(ok) >= 2 else np.nan
                if not (np.isfinite(turn) and abs(turn) >= min_turn_deg):
                    continue  # passed by (or turn not seen): neither returned nor rejected
            c[("returned" if after else "exited") if before else ("entered" if after else "rejected")] += 1
        return c
    for s, e in runs(near):
        if s == 0 or e >= len(sd) or not (finite[s - 1] and finite[e]):
            continue
        before, after = ins[s - 1], ins[e]
        key = ("returned" if after else "exited") if before else ("entered" if after else "rejected")
        c[key] += 1
    return c


def segments_table(mask: np.ndarray) -> np.ndarray:
    """(n, 2) array of [start, end_exclusive] for True runs."""
    r = runs(mask)
    return np.asarray(r, dtype=int).reshape(-1, 2)
