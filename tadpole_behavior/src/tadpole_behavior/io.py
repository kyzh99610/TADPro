"""Load SLEAP pose predictions for single-animal trials."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


@dataclass
class PoseData:
    """Pose for a single animal over a whole video.

    points: (n_frames, n_nodes, 2) pixel coordinates (x right, y down), NaN = missing
    scores: (n_frames, n_nodes) point confidences, NaN = missing
    instance_scores: (n_frames,) SLEAP's confidence that a tadpole is there at all (the
        whole detection whose points are used), NaN = no detection; None if the file has none
        (e.g. .h5 exports without an instance_scores dataset)
    alt_points / alt_scores / alt_instance_scores: the second detection in each frame, the same shapes as
        points / scores / instance_scores (NaN where there is none); None unless the video was tracked with
        more than one detection per frame (`-n 2`). Used only where the first sits on a look-alike
        (pipeline.analyze_pose).
    """

    points: np.ndarray
    scores: np.ndarray
    node_names: list[str]
    fps: float | None = None
    video_path: str | None = None
    frame_shape: tuple[int, int] | None = None  # (height, width)
    source: str | None = None
    n_candidates_max: int = 1  # max instances seen in one frame (QC: >1 = extra detections)
    instance_scores: np.ndarray | None = None
    model: str = ""  # tracking model that made the predictions (from the .slp provenance), "" if unknown
    # (n_frames,) video time of each frame in s, from the video's own timestamps (frame_times);
    # None = assume a steady frame rate (frame / fps)
    frame_times: np.ndarray | None = None
    alt_points: np.ndarray | None = None
    alt_scores: np.ndarray | None = None
    alt_instance_scores: np.ndarray | None = None
    stored_frames: int | None = None  # the tracked video's number of frames as the .slp says; None if it does not

    def padded(self, n: int) -> "PoseData":
        """With frames without a detection added at the end, up to n frames (the video's length): a tracking file
        that does not store its video's length ends at the last frame the tadpole was seen in."""
        more = n - self.n_frames
        if more <= 0:
            return self

        def pad(a):
            return None if a is None else np.concatenate([a, np.full((more,) + a.shape[1:], np.nan)])

        return replace(self, points=pad(self.points), scores=pad(self.scores),
                       instance_scores=pad(self.instance_scores), alt_points=pad(self.alt_points),
                       alt_scores=pad(self.alt_scores), alt_instance_scores=pad(self.alt_instance_scores))

    def sliced(self, s: int, e: int) -> "PoseData":
        """Frames s..e-1 (everything else unchanged)."""
        def cut(a):
            return None if a is None else a[s:e]

        return replace(self, points=self.points[s:e], scores=self.scores[s:e], instance_scores=cut(self.instance_scores),
                       frame_times=cut(self.frame_times), alt_points=cut(self.alt_points), alt_scores=cut(self.alt_scores),
                       alt_instance_scores=cut(self.alt_instance_scores))

    @property
    def n_frames(self) -> int:
        return self.points.shape[0]

    def has(self, name: str) -> bool:
        return name in self.node_names

    def node(self, name: str) -> np.ndarray:
        return self.points[:, self.node_names.index(name)]

    def node_score(self, name: str) -> np.ndarray:
        return self.scores[:, self.node_names.index(name)]


def keyframes(path: str | Path, at_s: float = 0.0, seconds: float = 12.0, width: int = 960) -> list[np.ndarray]:
    """The keyframes (the lab's cameras make one a second) of a stretch of a video, made smaller: BGR pictures. Only
    they are decoded, so this takes about half a second where reading frame by frame takes many. [] without ffmpeg."""
    import shutil
    import subprocess

    import cv2

    from .hidden import NO_WINDOW

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    raw = subprocess.run([ffmpeg, "-v", "error", "-ss", str(at_s), "-skip_frame", "nokey", "-i", str(path), "-t",
                          str(seconds), "-map", "0:v:0", "-vf", f"scale={width}:-2", "-fps_mode", "passthrough",
                          "-c:v", "bmp", "-f", "image2pipe", "-"], stdin=subprocess.DEVNULL, capture_output=True,
                         creationflags=NO_WINDOW).stdout
    out, i = [], 0
    while raw[i:i + 2] == b"BM":
        n = int.from_bytes(raw[i + 2:i + 6], "little")
        img = cv2.imdecode(np.frombuffer(raw[i:i + n], np.uint8), cv2.IMREAD_COLOR) if n > 0 else None
        if img is None:
            break
        out.append(img)
        i += n
    return out


def concat_pose(parts: list[PoseData]) -> PoseData:
    """Join consecutive recordings of one trial (e.g. GoPro chapters GH01xxxx + GH02xxxx).
    Frame rate, frame size and video path are taken from the first part."""
    if len(parts) == 1:
        return parts[0]
    names = parts[0].node_names
    for p in parts[1:]:
        if p.node_names != names:
            raise ValueError("Chapters of one trial were tracked with different skeletons")
        if parts[0].fps and p.fps and abs(p.fps - parts[0].fps) > 0.01:
            raise ValueError("Chapters of one trial have different frame rates")
    inst = None
    if any(p.instance_scores is not None for p in parts):
        inst = np.concatenate([p.instance_scores if p.instance_scores is not None else np.full(p.n_frames, np.nan)
                               for p in parts])
    alt = {}
    if any(p.alt_points is not None for p in parts):  # a part tracked with one detection per frame has no second
        alt = {"alt_points": np.concatenate([p.alt_points if p.alt_points is not None
                                             else np.full(p.points.shape, np.nan) for p in parts]),
               "alt_scores": np.concatenate([p.alt_scores if p.alt_scores is not None
                                             else np.full(p.scores.shape, np.nan) for p in parts]),
               "alt_instance_scores": np.concatenate([p.alt_instance_scores if p.alt_instance_scores is not None
                                                      else np.full(p.n_frames, np.nan) for p in parts])}
    return PoseData(
        points=np.concatenate([p.points for p in parts]),
        scores=np.concatenate([p.scores for p in parts]),
        node_names=list(names),
        fps=parts[0].fps,
        video_path=parts[0].video_path,
        frame_shape=parts[0].frame_shape,
        source=" + ".join(str(p.source) for p in parts),
        n_candidates_max=max(p.n_candidates_max for p in parts),
        instance_scores=inst,
        model=" + ".join(dict.fromkeys(p.model for p in parts if p.model)),
        **alt,
    )


def _mp4_boxes(f, start: int, end: int):
    """(type, payload start, payload end) of each box in f[start:end] (ISO base media / MP4)."""
    import struct

    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        head = f.read(8)
        if len(head) < 8:
            return
        size, kind = struct.unpack(">I4s", head)
        hdr = 8
        if size == 1:  # 64-bit size (e.g. the mdat of a multi-GB video)
            size = struct.unpack(">Q", f.read(8))[0]
            hdr = 16
        elif size == 0:  # runs to the end
            size = end - pos
        if size < hdr:
            return
        yield kind.decode("latin-1"), pos + hdr, min(pos + size, end)
        pos += size


def _mp4_child(f, start: int, end: int, kind: str):
    for k, s, e in _mp4_boxes(f, start, end):
        if k == kind:
            return s, e
    return None


def mp4_frame_times(video: str | Path) -> np.ndarray | None:
    """Video time (s) of every frame of the first video track, the first frame at 0, read from the
    MP4's sample tables (stts decoding-time deltas + ctts composition offsets, the same numbers
    ffprobe's packet pts come from), so only the index is read, not the whole file. None if the file
    is not an MP4/MOV with a plain (unfragmented) video track."""
    try:
        with open(video, "rb") as f:
            f.seek(0, 2)
            moov = _mp4_child(f, 0, f.tell(), "moov")
            if moov is None:
                return None
            for kind, s, e in _mp4_boxes(f, *moov):
                if kind != "trak":
                    continue
                mdia = _mp4_child(f, s, e, "mdia")
                hdlr = mdia and _mp4_child(f, *mdia, "hdlr")
                if not hdlr:
                    continue
                f.seek(hdlr[0] + 8)
                if f.read(4) != b"vide":
                    continue
                minf = _mp4_child(f, *mdia, "minf")
                stbl = minf and _mp4_child(f, *minf, "stbl")
                stts = stbl and _mp4_child(f, *stbl, "stts")
                mdhd = _mp4_child(f, *mdia, "mdhd")
                if not (stts and mdhd):
                    return None
                f.seek(mdhd[0])
                ver = f.read(1)[0]
                f.seek(mdhd[0] + (20 if ver == 1 else 12))
                timescale = int.from_bytes(f.read(4), "big")
                f.seek(stts[0] + 4)
                n = int.from_bytes(f.read(4), "big")
                tab = np.frombuffer(f.read(8 * n), ">u4").reshape(-1, 2).astype(np.int64)
                if len(tab) != n:
                    return None
                deltas = np.repeat(tab[:, 1], tab[:, 0])
                if not timescale or len(deltas) < 2:
                    return None
                dts = np.concatenate([[0], np.cumsum(deltas[:-1])])
                ctts = _mp4_child(f, *stbl, "ctts")
                pts = dts
                if ctts:
                    f.seek(ctts[0] + 4)
                    m = int.from_bytes(f.read(4), "big")
                    # signed, as ffmpeg reads them (version 0 tables are unsigned on paper)
                    c = np.frombuffer(f.read(8 * m), ">i4").reshape(-1, 2).astype(np.int64)
                    off = np.repeat(c[:, 1], c[:, 0])
                    if len(off) != len(dts):
                        return None
                    pts = dts + off
                t = np.sort(pts).astype(float) / timescale
                return t - t[0]
    except (OSError, ValueError, IndexError):
        return None
    return None


def _frame_times_cache(video: Path) -> Path | None:
    """Where the timestamps read from a video by ffprobe are kept (keyed by path, size and
    modification time), so the whole video is read only once. TADPOLE_CACHE_DIR, else
    ~/.cache/tadpole_behavior."""
    import hashlib
    import os

    try:
        st = video.stat()
    except OSError:
        return None
    base = Path(os.environ.get("TADPOLE_CACHE_DIR") or Path.home() / ".cache" / "tadpole_behavior")
    key = hashlib.sha1(f"{video.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
    return base / "frame_times" / f"{key}.npy"


def frame_times(video: str | Path, timeout_s: float = 3600.0) -> np.ndarray | None:
    """Video time (s) of every frame, the first frame at 0, from the video's own timestamps.
    Many recordings drop a frame now and then, so frame / fps drifts from what a video player shows by
    up to ~0.5 s. MP4/MOV: read from the file's index (mp4_frame_times). Otherwise ffprobe, which
    reads the whole file (minutes for a multi-GB video on a USB drive); its result is cached.
    None if neither works."""
    import shutil
    import subprocess

    from .hidden import NO_WINDOW

    video = Path(video)
    if not video.exists():
        return None
    t = mp4_frame_times(video)
    if t is not None:
        return t
    cache = _frame_times_cache(video)
    if cache is not None and cache.exists():
        try:
            return np.load(cache)
        except (OSError, ValueError):
            pass
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                            "-of", "csv=p=0", str(video)], capture_output=True, text=True, timeout=timeout_s,
                           creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return None
    t = []
    for line in r.stdout.splitlines():
        line = line.strip().rstrip(",")
        try:
            t.append(float(line))
        except ValueError:
            continue  # "N/A" timestamps
    if r.returncode != 0 or len(t) < 2:
        return None
    t = np.sort(np.asarray(t))  # packets come in decoding order
    t = t - t[0]
    if cache is not None:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, t)
        except OSError:
            pass
    return t


class FrameSeeker:
    """Reads frame i of a video, i counted in decoding order as SLEAP tracked it.

    Why: OpenCV's own seek (CAP_PROP_POS_FRAMES = i) goes to the time i / average fps. On a video
    that dropped frames now and then (see frame_times) that is a different frame, up to
    half a second earlier or later than the track. Seeking to frame i's own timestamp (CAP_PROP_POS_MSEC) lands on it
    exactly; the timestamp of the frame read is checked, and the reader steps forward if it landed early.
    Consecutive frames are read without seeking. Without timestamps (not an MP4/MOV and no ffprobe) it
    falls back to OpenCV's seek.

    A frame up to STEP_ON frames ahead is reached by reading on (a seek takes 0.2-0.8 s in a GoPro
    video, reading past a frame 3-13 ms). Where a seek lands behind the frame wanted (a hole in the recording), it
    is found by seeking 1, 2, 4 and 8 s earlier and reading on, not by OpenCV's own seek."""

    STEP_ON = 48
    BACK_S = (0.0, 1.0, 2.0, 4.0, 8.0)

    def __init__(self, path: str | Path, times: np.ndarray | None = None):
        import cv2

        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        self.t = frame_times(path) if times is None else np.asarray(times, float)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not fps and self.t is not None and len(self.t) > 1:
            fps = (len(self.t) - 1) / self.t[-1]
        self.half = 0.5 / fps if fps else 0.0
        self.next = None  # the frame the next plain read() returns
        self.misses = 0  # frames that could not be found by their timestamp (OpenCV's seek used)

    def _at(self) -> float:
        import cv2

        return self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    def read(self, i: int) -> np.ndarray | None:
        import cv2

        i = int(i)
        t = self.t
        ahead = i - self.next if self.next is not None and 0 <= i - self.next <= self.STEP_ON else None
        self.next = None
        if t is not None and 0 <= i < len(t) and self.half > 0:
            im = self._read_on(t[i], ahead + 1) if ahead is not None else None
            for back in self.BACK_S if im is None else ():
                self.cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t[i] - back) * 1000.0)
                im = self._read_on(t[i], 64 + int(back / self.half))
                if im is not None or t[i] <= back:
                    break
            if im is not None:
                self.next = i + 1
                return im
            self.misses += 1
            ahead = None
        if ahead is None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        for _ in range(ahead or 0):
            self.cap.grab()
        ok, im = self.cap.read()
        self.next = i + 1 if ok else None
        return im if ok else None

    def _read_on(self, t: float, most: int) -> np.ndarray | None:
        """Reads on from where the video stands to the frame shown at time t, over at most `most` frames; None when
        it is not there (past it already, or the end of the video)."""
        for _ in range(most):
            if not self.cap.grab():
                return None
            at = self._at()
            if at >= t - self.half:
                ok, im = self.cap.retrieve() if at <= t + self.half else (False, None)
                return im if ok else None
        return None

    def release(self):
        self.cap.release()


def read_video_frame(video: str | Path, frame_idx: int) -> np.ndarray | None:
    """One frame (decoding order, as tracked) of a video, BGR; None if it cannot be read (see FrameSeeker)."""
    fs = FrameSeeker(video)
    try:
        return fs.read(frame_idx)
    finally:
        fs.release()


class VideoClock:
    """Frame index (within the analysed window) -> video time in s, from the video's timestamps
    when known, else window start + frame / fps. Kept in a frames table's attrs ('clock'); it is
    shared, not copied, when pandas copies attrs."""

    def __init__(self, times: np.ndarray | None, start_s: float, fps: float):
        self.times = None if times is None else np.asarray(times, float)
        self.start_s, self.fps = float(start_s), float(fps)

    def __call__(self, k) -> float:
        k = int(k)
        t = self.times
        if t is not None and len(t):
            if 0 <= k < len(t):
                return float(t[k])
            if k >= len(t):
                return float(t[-1] + (k - len(t) + 1) / self.fps)
        return self.start_s + k / self.fps

    def __deepcopy__(self, memo):
        return self


def video_time(df, k) -> float:
    """Video time (s) of frame k of an analysed frames table (see VideoClock)."""
    clock = df.attrs.get("clock")
    if clock is not None:
        return clock(k)
    return float(df.attrs.get("window_start_s", 0.0)) + int(k) / float(df.attrs["fps"])


def load_predictions(path: str | Path, video_index: int = 0) -> PoseData:
    """Load a SLEAP ``.slp`` predictions file or a SLEAP analysis ``.h5`` export."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".slp":
        return _load_slp(path, video_index)
    if suffix in (".h5", ".hdf5"):
        return _load_analysis_h5(path)
    raise ValueError(f"Unsupported predictions file type: {path.name} (need .slp or .h5)")


def _select_best_instance(arr: np.ndarray, inst_scores: np.ndarray | None = None):
    """arr: (n_frames, n_inst, n_nodes, 3) -> best instance per frame.

    The best instance is the one with the most visible points, ties broken by mean
    point confidence. User-labeled points with no score count as confidence 1.
    Returns (points, scores, n_candidates); with inst_scores (n_frames, n_inst) also the chosen
    instance's own whole-detection score per frame (NaN where it has no visible point).
    """
    n_frames, n_inst, n_nodes, _ = arr.shape
    xy = arr[..., :2]
    sc = arr[..., 2].copy()
    visible = np.isfinite(xy).all(axis=-1)
    sc[visible & ~np.isfinite(sc)] = 1.0
    sc[~visible] = np.nan
    n_vis = visible.sum(axis=-1)  # (n_frames, n_inst)
    with np.errstate(invalid="ignore"):
        mean_sc = np.where(n_vis > 0, np.nansum(np.nan_to_num(sc), axis=-1) / np.maximum(n_vis, 1), -1)
    key = n_vis * 10.0 + mean_sc  # visibility dominates, confidence breaks ties
    best = np.argmax(key, axis=1)
    idx = np.arange(n_frames)
    points = xy[idx, best]
    scores = sc[idx, best]
    n_candidates = int(((n_vis > 0).sum(axis=1)).max()) if n_frames else 0
    if inst_scores is None:
        return points.astype(float), scores.astype(float), n_candidates
    inst = np.asarray(inst_scores, float)[idx, best]
    inst[n_vis[idx, best] == 0] = np.nan
    return points.astype(float), scores.astype(float), n_candidates, inst


def _load_slp(path: Path, video_index: int) -> PoseData:
    import sleap_io as sio

    labels = sio.load_slp(str(path))
    if not labels.videos:
        raise ValueError(f"{path} contains no videos")
    video = labels.videos[video_index]
    node_names = list(labels.skeletons[0].node_names)
    arr = labels.numpy(video=video, untracked=True, return_confidence=True)
    if arr.ndim != 4 or arr.shape[1] == 0:
        n = arr.shape[0] if arr.ndim >= 1 else 0
        arr = np.full((n, 1, len(node_names), 3), np.nan)
    alt = None
    if arr.shape[1] > 1 and _all_predicted(labels, video):
        # tracked with more than one detection per frame (-n 2): the first is the one tracking with -n 1 would
        # have kept (the highest whole-detection score, i.e. the strongest centroid), the second is kept apart
        points, scores, inst, alt, n_cand = _by_instance_score(labels, video, arr.shape[0], len(node_names))
    else:
        points, scores, n_cand = _select_best_instance(np.asarray(arr, dtype=float))
        # whole-detection confidence per frame: the score of the instance whose points are used (user-labeled
        # instances count as 1). With one instance per frame (tracking with -n 1) that is the only one; with
        # several, the one whose points match the chosen points (in earlier versions the highest score in the
        # frame was taken, even when it belonged to another instance than the points)
        inst = np.full(points.shape[0], np.nan)
        for lf in labels.labeled_frames:
            if lf.video is video and lf.instances and 0 <= lf.frame_idx < len(inst):
                cands = list(lf.instances)
                if len(cands) > 1:
                    same = [i for i in cands if _same_points(i, points[lf.frame_idx])]
                    cands = same or cands
                inst[lf.frame_idx] = max(_instance_score(i) for i in cands)

    fps = None
    frame_shape = None
    video_path = str(video.filename) if isinstance(video.filename, (str, Path)) else None
    try:
        if video.exists():
            fps = float(video.fps) if video.fps else None
            shape = video.shape
            if shape is not None:
                frame_shape = (int(shape[1]), int(shape[2]))
    except Exception:  # video not reachable: fps/shape must come from config
        pass
    try:  # the tracked video's own length, whatever is at its place now
        stored = int((video.backend_metadata.get("shape") or [0])[0]) or None
    except (AttributeError, TypeError, ValueError, IndexError):
        stored = None

    pose = PoseData(
        points=points,
        scores=scores,
        node_names=node_names,
        fps=fps,
        video_path=video_path,
        frame_shape=frame_shape,
        source=str(path),
        n_candidates_max=n_cand,
        instance_scores=inst,
        model=_model_name(labels),
        alt_points=None if alt is None else alt[0],
        alt_scores=None if alt is None else alt[1],
        alt_instance_scores=None if alt is None else alt[2],
        stored_frames=stored,
    )
    return pose.padded(stored) if stored else pose  # to the full video length


def _all_predicted(labels, video) -> bool:
    """Only model detections in this video (no hand-labeled instances): a predictions file, not a labels project."""
    import sleap_io as sio

    return all(isinstance(i, sio.PredictedInstance) for lf in labels.labeled_frames if lf.video is video
               for i in lf.instances)


def _by_instance_score(labels, video, n_frames: int, n_nodes: int):
    """A predictions file with more than one detection per frame: per frame the detection with the highest
    whole-detection score first (what tracking with -n 1 keeps) and the next one second.
    Returns points, scores, instance scores, (alt points, alt scores, alt instance scores), max detections."""
    first = np.full((n_frames, n_nodes, 3), np.nan)
    second = np.full((n_frames, n_nodes, 3), np.nan)
    s1, s2 = np.full(n_frames, np.nan), np.full(n_frames, np.nan)
    n_max = 0
    for lf in labels.labeled_frames:
        if lf.video is not video or not (0 <= lf.frame_idx < n_frames):
            continue
        cands = [i for i in lf.instances if np.isfinite(i.numpy()).all(axis=-1).any()]  # a visible point at least
        n_max = max(n_max, len(cands))
        cands.sort(key=_instance_score, reverse=True)
        for k, (dst, sc) in enumerate(((first, s1), (second, s2))[:len(cands)]):
            dst[lf.frame_idx] = cands[k].numpy(scores=True)
            sc[lf.frame_idx] = _instance_score(cands[k])
    pts1, sc1 = first[..., :2].astype(float), first[..., 2].astype(float)
    pts2, sc2 = second[..., :2].astype(float), second[..., 2].astype(float)
    for p, s in ((pts1, sc1), (pts2, sc2)):
        s[~np.isfinite(p).all(axis=-1)] = np.nan
    return pts1, sc1, s1, (pts2, sc2, s2), n_max


def _instance_score(inst) -> float:
    """A SLEAP instance's whole-detection score; user-labeled instances (no score) count as 1."""
    return 1.0 if getattr(inst, "score", None) is None else float(inst.score)


def _same_points(inst, xy: np.ndarray) -> bool:
    """Are these (n_nodes, 2) points this instance's points (NaN = missing in both)?"""
    try:
        p = np.asarray(inst.numpy(), dtype=np.float32)[:, :2]
    except Exception:  # noqa: BLE001
        return False
    q = np.asarray(xy, dtype=np.float32)
    return p.shape == q.shape and bool(np.array_equal(np.isnan(p), np.isnan(q))) and \
        bool(np.allclose(p[~np.isnan(p)], q[~np.isnan(q)], atol=1e-3))


def _model_name(labels) -> str:
    """Model name from the predictions' provenance (sleap-track records the model folders, e.g.
    .../tadpole_v3_centroid and .../tadpole_v3_centered_instance -> 'tadpole_v3')."""
    import ast
    import re

    paths = getattr(labels, "provenance", {}).get("model_paths", "")
    if isinstance(paths, str):
        try:
            paths = ast.literal_eval(paths)
        except (ValueError, SyntaxError):
            paths = [paths]
    names = [re.sub(r"_(centroid|centered_instance|single_instance)$", "", Path(str(q)).name) for q in paths or []]
    return " + ".join(dict.fromkeys(n for n in names if n))


def _load_analysis_h5(path: Path) -> PoseData:
    import h5py

    with h5py.File(path, "r") as f:
        tracks = f["tracks"][:]  # (n_tracks, 2, n_nodes, n_frames)
        node_names = [n.decode() if isinstance(n, bytes) else str(n) for n in f["node_names"][:]]
        if "point_scores" in f:
            pscores = f["point_scores"][:]  # (n_tracks, n_nodes, n_frames)
        else:
            pscores = np.where(np.isfinite(tracks[:, 0]), 1.0, np.nan)
        iscores = f["instance_scores"][:] if "instance_scores" in f else None  # (n_tracks, n_frames)
        video_path = None
        if "video_path" in f:
            vp = f["video_path"][()]
            video_path = vp.decode() if isinstance(vp, bytes) else str(vp)
    # -> (n_frames, n_tracks, n_nodes, 3)
    xy = np.transpose(tracks, (3, 0, 2, 1))
    sc = np.transpose(pscores, (2, 0, 1))[..., None]
    n_tracks, n_frames = tracks.shape[0], tracks.shape[-1]
    if iscores is not None:
        iscores = np.asarray(iscores, float)
        if iscores.shape == (n_tracks, n_frames):
            iscores = iscores.T
        elif iscores.shape != (n_frames, n_tracks):
            iscores = None  # an unexpected layout: no whole-detection scores (as in earlier versions)
    inst = None
    if iscores is None:
        points, scores, n_cand = _select_best_instance(np.concatenate([xy, sc], axis=-1).astype(float))
    else:
        # whole-detection score of the instance whose points are used: the low-confidence filters
        # (cleaning.min_run_score, flicker spots) then work on .h5 exports too
        points, scores, n_cand, inst = _select_best_instance(np.concatenate([xy, sc], axis=-1).astype(float),
                                                             iscores)

    fps, frame_shape = None, None
    if video_path and Path(video_path).exists():
        fps, frame_shape = probe_video(video_path)
    return PoseData(points, scores, node_names, fps, video_path, frame_shape, str(path), n_cand,
                    instance_scores=inst)


def probe_video(video_path: str | Path) -> tuple[float | None, tuple[int, int] | None]:
    """Return (fps, (height, width)) using OpenCV, or (None, None) if unreadable."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None, None
        fps = cap.get(cv2.CAP_PROP_FPS) or None
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        return (float(fps) if fps else None), ((h, w) if h and w else None)
    finally:
        cap.release()
