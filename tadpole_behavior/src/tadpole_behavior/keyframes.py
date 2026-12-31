"""One picture per second of a whole recording, read in seconds.

A camera writes a complete picture (a keyframe) about once a second; the frames between hold only changes. An MP4's
index says where in the file each one lies, so only those are read (about 5 % of a GoPro recording) and decoded. The
checks of the recording itself (video_health.py) use them: a stuck picture, a moved dish, a changed screen.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from .hidden import NO_WINDOW
from .io import _mp4_boxes, _mp4_child, mp4_frame_times

START = b"\x00\x00\x00\x01"


def _u32(b: bytes) -> np.ndarray:
    return np.frombuffer(b, ">u4").astype(np.int64)


def _table(f, stbl, kind: str, skip: int = 4) -> bytes | None:
    box = _mp4_child(f, *stbl, kind)
    if box is None:
        return None
    f.seek(box[0] + skip)
    return f.read(box[1] - box[0] - skip)


def _codec(f, stbl) -> tuple[str, int, bytes, int, int] | None:
    """(ffmpeg's name of the stream, bytes of a length prefix, parameter sets, width, height)."""
    raw = _table(f, stbl, "stsd", 8)
    if not raw or len(raw) < 86:
        return None
    w, h = int.from_bytes(raw[32:34], "big"), int.from_bytes(raw[34:36], "big")
    pos = 86
    while pos + 8 <= len(raw):
        n, kind = int.from_bytes(raw[pos:pos + 4], "big"), raw[pos + 4:pos + 8]
        b = raw[pos + 8:pos + n]
        if n < 8:
            return None
        if kind == b"avcC":
            sets, p = [], 6
            for k in range(2):
                count = b[5] & 31 if k == 0 else b[p]
                p += k
                for _ in range(count):
                    m = int.from_bytes(b[p:p + 2], "big")
                    sets.append(b[p + 2:p + 2 + m])
                    p += 2 + m
            return "h264", (b[4] & 3) + 1, b"".join(START + s for s in sets), w, h
        if kind == b"hvcC":
            sets, p = [], 23
            for _ in range(b[22]):
                count = int.from_bytes(b[p + 1:p + 3], "big")
                p += 3
                for _ in range(count):
                    m = int.from_bytes(b[p:p + 2], "big")
                    sets.append(b[p + 2:p + 2 + m])
                    p += 2 + m
            return "hevc", (b[21] & 3) + 1, b"".join(START + s for s in sets), w, h
        pos += n
    return None


def _turned(f, trak) -> int:
    """Quarter turns (counter-clockwise, as np.rot90 counts them) a player gives the picture, from the track's header:
    a camera hung upside down writes the picture as it is and notes "turn it by 180 degrees"."""
    box = _mp4_child(f, *trak, "tkhd")
    if box is None:
        return 0
    f.seek(box[0])
    raw = f.read(box[1] - box[0])
    at = 52 if raw[0] == 1 else 40
    a, b = np.frombuffer(raw[at:at + 8], ">i4") / 65536.0
    return int(round(-np.degrees(np.arctan2(b, a)) / 90.0)) % 4


def index(video: str | Path) -> dict | None:
    """Where the keyframes lie: {codec, prefix, sets, width, height (as stored), turns, frame, time, offset, size};
    None if the file is not an MP4/MOV with a plain video track."""
    times = mp4_frame_times(video)
    if times is None:
        return None
    try:
        with open(video, "rb") as f:
            f.seek(0, 2)
            moov = _mp4_child(f, 0, f.tell(), "moov")
            for kind, s, e in _mp4_boxes(f, *moov):
                mdia = _mp4_child(f, s, e, "mdia") if kind == "trak" else None
                hdlr = mdia and _mp4_child(f, *mdia, "hdlr")
                if not hdlr:
                    continue
                f.seek(hdlr[0] + 8)
                if f.read(4) != b"vide":
                    continue
                stbl = _mp4_child(f, *_mp4_child(f, *mdia, "minf"), "stbl")
                codec = _codec(f, stbl)
                z, key, sc = _table(f, stbl, "stsz"), _table(f, stbl, "stss"), _table(f, stbl, "stsc")
                at = _table(f, stbl, "stco")
                chunk = _u32(at[4:]) if at else np.frombuffer(_table(f, stbl, "co64")[4:], ">u8").astype(np.int64)
                n = int.from_bytes(z[4:8], "big")
                one = int.from_bytes(z[:4], "big")
                size = np.full(n, one) if one else _u32(z[8:8 + 4 * n])
                if codec is None or key is None or n != len(times):
                    return None
                key = _u32(key[4:]) - 1
                runs = _u32(sc[4:]).reshape(-1, 3)
                per = np.zeros(len(chunk), np.int64)
                for (first, count, _), nxt in zip(runs, [*runs[1:, 0], len(chunk) + 1]):
                    per[first - 1:nxt - 1] = count
                first_in = np.concatenate([[0], np.cumsum(per)])
                c = np.searchsorted(first_in, key, side="right") - 1
                before = np.concatenate([[0], np.cumsum(size)])
                offset = chunk[c] + before[key] - before[first_in[c]]
                return {"codec": codec[0], "prefix": codec[1], "sets": codec[2], "width": codec[3], "height": codec[4],
                        "turns": _turned(f, (s, e)),
                        "frame": key, "time": times[key], "offset": offset, "size": size[key]}
    except (OSError, ValueError, IndexError, TypeError):
        return None
    return None


def _annexb(data: bytes, prefix: int) -> bytes:
    out, p = [], 0
    while p + prefix <= len(data):
        n = int.from_bytes(data[p:p + prefix], "big")
        out += [START, data[p + prefix:p + prefix + n]]
        p += prefix + n
    return b"".join(out)


def read(video: str | Path, start_s: float = 0.0, end_s: float | None = None, width: int = 480,
         ix: dict | None = None, frames: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(pictures n x h x w x 3 as Y, Cb, Cr with the colors at half size filled up, turned as a player shows them;
    their times s; their frame numbers) from start_s to end_s (or between two frame numbers, both included), or None when
    the file cannot be read this way. width: of the picture as stored."""
    import shutil
    import threading

    exe = shutil.which("ffmpeg")
    ix = ix or index(video)
    if not exe or ix is None:
        return None
    pick = ((ix["frame"] >= frames[0]) & (ix["frame"] <= frames[1]) if frames is not None else
            (ix["time"] >= start_s) & (ix["time"] <= (np.inf if end_s is None else end_s)))
    if not pick.any():
        return None
    height = int(round(ix["height"] * width / ix["width"] / 2)) * 2
    p = subprocess.Popen([exe, "-v", "error", "-flags", "+output_corrupt", "-f", ix["codec"], "-i", "-", "-vf",
                          f"scale={width}:{height}:flags=area", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)

    def feed() -> None:
        try:
            with open(video, "rb") as f:
                for o, n in zip(ix["offset"][pick], ix["size"][pick]):
                    f.seek(int(o))
                    p.stdin.write(ix["sets"] + _annexb(f.read(int(n)), ix["prefix"]))
        except OSError:
            pass
        finally:
            try:
                p.stdin.close()
            except OSError:
                pass

    t = threading.Thread(target=feed, daemon=True)
    t.start()
    raw = p.stdout.read()
    t.join()
    p.wait()
    one = width * height * 3 // 2
    n = len(raw) // one
    if n != int(pick.sum()):
        return None  # a picture is missing: which one is not known
    a = np.frombuffer(raw, np.uint8).reshape(n, one)
    y = a[:, :width * height].reshape(n, height, width)
    c = a[:, width * height:].reshape(n, 2, height // 2, width // 2)
    c = c.repeat(2, axis=2).repeat(2, axis=3)
    out = np.stack([y, c[:, 0], c[:, 1]], axis=-1)
    return np.ascontiguousarray(np.rot90(out, ix["turns"], axes=(1, 2))), ix["time"][pick], ix["frame"][pick]
