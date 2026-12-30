"""Was the dish disturbed during the analysed part of the video? A check without the model.

Hands putting the tadpole in late, the whiteboard held up again, the dish nudged or the room lights switched on
during 1:00-16:00 all change a large part of the picture, while the tadpole itself changes a tiny patch (about 0.2 %
of it). So the video's keyframes (about one a second; only keyframes are decoded, about 1 min for a 15-min trial)
are compared with the trial's background picture: each frame's share of pixels that differ clearly (after taking
out an overall brightness change) is measured, and stretches where more than THRESHOLD of the picture changed are
listed in times_to_check.xlsx ("Something large changed in the picture"), for a person to look at. Nothing is
changed in the measurements. The result is kept per trial (<trial>.scene_check.json, for one video and window), so
a re-analysis does not scan again.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .hidden import NO_WINDOW

THRESHOLD = 0.03  # share of the picture that changed: tadpole about 0.002, hands / lights / whiteboard 0.1-0.7
PIXEL_DIFF = 40  # grey levels a pixel must differ by (after the brightness shift is taken out)
MERGE_S = 3.0  # changed samples this close together form one stretch
WIDTH = 320  # frames are compared at this width
VERSION = 1


def _ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def _decode_keyframes(video: str | Path, start_s: float, end_s: float, height: int,
                      hwaccel: bool) -> tuple[np.ndarray, list[float]]:
    exe = _ffmpeg()
    if not exe:
        raise RuntimeError("ffmpeg not found")
    args = [exe, "-v", "info"] + (["-hwaccel", "cuda"] if hwaccel else []) + [
        "-skip_frame", "nokey", "-ss", f"{start_s:.3f}", "-t", f"{max(0.0, end_s - start_s):.3f}", "-i", str(video),
        "-vf", f"scale={WIDTH}:{height},format=gray,showinfo", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    r = subprocess.run(args, capture_output=True, creationflags=NO_WINDOW)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="ignore").strip()[-300:])
    times = [start_s + float(x) for x in re.findall(r"pts_time:([\d.]+)", r.stderr.decode(errors="ignore"))]
    n = len(r.stdout) // (WIDTH * height)
    frames = np.frombuffer(r.stdout[: n * WIDTH * height], np.uint8).reshape(n, height, WIDTH)
    return frames, times[:n] + [start_s + i for i in range(len(times), n)]


def scan(video: str | Path, background: np.ndarray, start_s: float, end_s: float) -> list[tuple[float, float]]:
    """[(video time s, share of the picture changed), ...] for the keyframes between start_s and end_s."""
    import cv2

    bg = background if background.ndim == 2 else cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    height = max(2, int(round(bg.shape[0] * WIDTH / bg.shape[1] / 2)) * 2)
    bg = cv2.resize(bg, (WIDTH, height), interpolation=cv2.INTER_AREA).astype(np.int16)
    try:
        frames, times = _decode_keyframes(video, start_s, end_s, height, hwaccel=True)
    except RuntimeError:
        frames, times = _decode_keyframes(video, start_s, end_s, height, hwaccel=False)
    bg = bg - int(np.median(bg))
    out = []
    for f, t in zip(frames, times):
        f = f.astype(np.int16)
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


def check(video: str | Path, background: np.ndarray, start_s: float, end_s: float,
          cache: Path | None = None, video_id: dict | None = None) -> dict:
    """{'samples': n, 'median': share, 'stretches': [...]} for one trial, from the cache when it matches."""
    key = {"version": VERSION, "start_s": round(start_s, 2), "end_s": round(end_s, 2), **(video_id or {})}
    if cache is not None and cache.exists():
        try:
            stored = json.loads(cache.read_text(encoding="utf-8"))
            if stored.get("key") == key:
                return stored["result"]
        except (OSError, ValueError, KeyError):
            pass
    samples = scan(video, background, start_s, end_s)
    fr = [f for _, f in samples]
    result = {"samples": len(samples), "median": float(np.median(fr)) if fr else None,
              "max": float(max(fr)) if fr else None, "stretches": changed_stretches(samples)}
    if cache is not None:
        try:
            cache.write_text(json.dumps({"key": key, "result": result}, indent=1), encoding="utf-8")
        except OSError:
            pass
    return result


def add_to_checks(checks: pd.DataFrame, stretches: list[dict], fps: float, clock) -> pd.DataFrame:
    """The changed stretches as rows of the trial's times to check (kind 'scene_change')."""
    from .review import KIND_TEXT

    rows = [{"what": KIND_TEXT["scene_change"], "video_from": clock(s["start"]), "video_to": clock(s["end"]),
             "seconds": round(s["end"] - s["start"], 2),
             "counted_as": "as tracked (this check changes nothing): look at the video",
             "details": f"up to {s['peak'] * 100:.0f}% of the picture differed from the empty dish (hands, the "
                        "whiteboard, the dish moved, or the lights?)",
             "kind": "scene_change", "video_frame_from": int(round(s["start"] * fps)),
             "video_frame_to": int(round(s["end"] * fps))} for s in stretches]
    if not rows:
        return checks
    return pd.concat([checks, pd.DataFrame(rows)], ignore_index=True)
