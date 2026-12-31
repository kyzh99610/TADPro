"""Arena (dish) geometry and stimulus zones.

Everything here is in **pixel coordinates** (x to the right, y down), matching SLEAP.

Typical flow for a light/dark or green/light trial:
    bg = compute_background(video)                 # median frame, tadpole removed
    arena = detect_arena(bg)                       # dish inner wall (circle)
    layout = auto_zones(bg, arena)                 # split by colour/brightness
    layout.save("trial.arena.yaml"); render_layout(bg, layout, "trial.arena.png")
The YAML can be edited by hand if auto-detection is off.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

# ---------------------------------------------------------------------------- geometry


@dataclass
class Arena:
    cx: float
    cy: float
    r: float  # radius of the swimmable area (inner wall), pixels
    diameter_mm: float | None = None

    @property
    def center(self) -> np.ndarray:
        return np.array([self.cx, self.cy], dtype=float)

    @property
    def px_per_mm(self) -> float | None:
        if self.diameter_mm:
            return 2.0 * self.r / float(self.diameter_mm)
        return None

    def radial_distance(self, xy: np.ndarray) -> np.ndarray:
        return np.linalg.norm(np.asarray(xy, float) - self.center, axis=-1)

    def dist_to_wall(self, xy: np.ndarray) -> np.ndarray:
        return self.r - self.radial_distance(xy)

    def polygon(self, n: int = 720, scale: float = 1.0) -> np.ndarray:
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        r = self.r * scale
        return np.column_stack([self.cx + r * np.cos(t), self.cy + r * np.sin(t)])


# Zones reach this far beyond the fitted inner wall, so a tadpole pressed against the wall
# (whose tracked point can fall a pixel or two outside the circle) is still counted in its
# zone. Area shares are always computed inside the dish itself.
ZONE_MARGIN = 1.08
# A stimulus wedge (a quadrant ROI found by auto_zones, a `sector:` zone, a hand-drawn ROI that follows
# the wall) reaches this far (x r): beyond the zones' reach above, so its whole strip along the wall,
# wall-huggers included, belongs to it. Only the part inside the dish matters.
WEDGE_REACH = 1.15


@dataclass
class Zone:
    """A stimulus zone. ``rest=True`` means "everything in the arena not claimed by the
    other zones" (e.g. the 75% non-ROI around a 25% ROI); its polygon is the arena."""

    name: str
    polygon: np.ndarray  # (N, 2) pixel coordinates
    color: tuple[int, int, int] | None = None  # mean BGR of the stimulus, for display
    rest: bool = False

    def contains(self, xy: np.ndarray) -> np.ndarray:
        from matplotlib.path import Path as MplPath

        xy = np.asarray(xy, float).reshape(-1, 2)
        ok = np.isfinite(xy).all(axis=1)
        out = np.zeros(len(xy), bool)
        if ok.any():
            out[ok] = MplPath(self.polygon).contains_points(xy[ok])
        return out

    @property
    def area_px(self) -> float:
        x, y = self.polygon[:, 0], self.polygon[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


@dataclass
class ArenaLayout:
    arena: Arena
    zones: list[Zone] = field(default_factory=list)
    notes: str = ""
    # what the layout was made from, so a layout used with another video can be noticed: the video's
    # file name and its frame size (width, height) in pixels. None when unknown (older layouts).
    video: str | None = None
    frame_size: tuple[int, int] | None = None
    # marks on or beside the dish that the model takes for the tadpole, marked by hand after a check on the video
    # (e.g. a speck on the rim that holds the track while the tadpole is in the dark): {x, y, r_px, note}. A
    # detection whose head lies within r_px of one is not the tadpole (review.hand_marked_spots).
    look_alikes: list[dict] = field(default_factory=list)
    problem: str = ""  # what looks wrong about it (detect_layout, pipeline.layout_mismatch); not saved with it

    @property
    def zone_names(self) -> list[str]:
        return [z.name for z in self.zones]

    def assign(self, xy: np.ndarray) -> np.ndarray:
        """Zone name per point ('' = outside all zones / missing).
        Explicit zones are tested first (in order), then 'rest' zones."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        out = self._assign(xy)
        # A point beyond the zones' reach (outside the fitted circle by more than ZONE_MARGIN) is
        # still a tadpole the cleaning step kept as inside the dish: near the far wall the camera
        # sees the dish floor past the rim (perspective), so a tadpole resting against that wall
        # can sit ~0.7 body lengths outside the circle. Such a point takes the zone straight in
        # from it, at the wall.
        a = self.arena
        rd = a.radial_distance(xy)
        lost = (out == "") & np.isfinite(rd) & (rd > a.r)
        if lost.any() and self.zones:
            u = (xy[lost] - a.center) / rd[lost, None]
            out[lost] = self._assign(a.center + u * 0.995 * a.r)
        return out

    def _assign(self, xy: np.ndarray) -> np.ndarray:
        out = np.full(len(xy), "", dtype=object)
        for z in sorted(self.zones, key=lambda z: z.rest):  # stable: keeps order otherwise
            hit = z.contains(xy) & (out == "")
            out[hit] = z.name
        return out

    def zone_stats(self, n: int = 300) -> dict[str, dict]:
        """Area fraction of the arena and a label position for each zone, by sampling
        an n x n grid over the arena (exact for any zone shape, incl. 'rest' zones)."""
        a = self.arena
        g = np.linspace(-a.r, a.r, n)
        X, Y = np.meshgrid(a.cx + g, a.cy + g)
        pts = np.column_stack([X.ravel(), Y.ravel()])
        pts = pts[a.radial_distance(pts) <= a.r]
        lab = self.assign(pts)
        out = {}
        for z in self.zones:
            m = lab == z.name
            out[z.name] = {
                "area_frac": float(m.mean()) if len(m) else np.nan,
                "label_xy": pts[m].mean(0) if m.any() else z.polygon.mean(0),
            }
        return out

    def area_fractions(self) -> dict[str, float]:
        return {k: v["area_frac"] for k, v in self.zone_stats().items()}

    def roi_zone(self, tol: float = 0.1) -> str | None:
        """The smallest zone if zones clearly differ in area (e.g. a 25% ROI), else None."""
        if len(self.zones) < 2:
            return None
        af = self.area_fractions()
        names = sorted(af, key=af.get)
        return names[0] if af[names[1]] - af[names[0]] > tol else None

    # -------------------------------------------------------------- io
    def to_dict(self) -> dict:
        zones = []
        for z in self.zones:
            d = {"name": z.name, "color_bgr": list(map(int, z.color)) if z.color is not None else None}
            if z.rest:
                d["rest"] = True
            else:
                d["polygon"] = [[round(float(x), 2), round(float(y), 2)] for x, y in z.polygon]
            zones.append(d)
        out = {
            "arena": {
                "cx": float(self.arena.cx),
                "cy": float(self.arena.cy),
                "r": float(self.arena.r),
                "diameter_mm": self.arena.diameter_mm,
            },
            "zones": zones,
            "notes": self.notes,
        }
        if self.video:
            out["video"] = str(self.video)
        if self.frame_size is not None:
            out["frame_size"] = [int(v) for v in self.frame_size]
        if self.look_alikes:
            out["look_alikes"] = [{"x": round(float(s["x"]), 1), "y": round(float(s["y"]), 1),
                                   "r_px": round(float(s["r_px"]), 1), **({"note": s["note"]} if s.get("note") else {})}
                                  for s in self.look_alikes]
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "ArenaLayout":
        """Zones may be given as: polygon: [[x,y],...]; half_plane: {angle_deg, offset_px};
        sector: {start_deg, end_deg} (reaches past the wall, like an auto-detected wedge); or rest: true
        (= remainder of the arena). Optional: video (file name), frame_size ([width, height]) and look_alikes
        ([{x, y, r_px, note}]: marks the model takes for the tadpole, found by eye on the video)."""
        a = d["arena"]
        arena = Arena(float(a["cx"]), float(a["cy"]), float(a["r"]), a.get("diameter_mm"))
        zones = []
        for z in d.get("zones") or []:
            rest = bool(z.get("rest", False))
            if rest:
                poly = arena.polygon(scale=ZONE_MARGIN)
            elif "polygon" in z:
                poly = np.asarray(z["polygon"], float)
            elif "half_plane" in z:
                hp = z["half_plane"]
                poly = half_plane_polygon(arena, hp["angle_deg"], hp.get("offset_px", 0.0))
            elif "sector" in z:
                sc = z["sector"]
                poly = sector_polygon(arena, sc["start_deg"], sc["end_deg"])
            else:
                raise ValueError(f"Zone {z.get('name')} needs polygon, half_plane, sector or rest")
            color = tuple(z["color_bgr"]) if z.get("color_bgr") else None
            zones.append(Zone(z["name"], poly, color, rest))
        fs = d.get("frame_size")
        frame_size = (int(fs[0]), int(fs[1])) if isinstance(fs, (list, tuple)) and len(fs) == 2 else None
        looks = [{"x": float(s["x"]), "y": float(s["y"]), "r_px": float(s["r_px"]), "note": str(s.get("note") or "")}
                 for s in d.get("look_alikes") or []]
        return cls(arena, zones, d.get("notes", ""), video=d.get("video") or None, frame_size=frame_size,
                   look_alikes=looks)

    def save(self, path: str | Path, video: str | Path | None = None,
             frame_size: tuple[int, int] | None = None) -> None:
        """Write the layout as YAML. video (its file name is kept) and frame_size ((width, height) in
        pixels) stamp what the layout was made from; when given they replace the layout's own."""
        if video:
            self.video = Path(video).name
        if frame_size is not None:
            self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path) -> "ArenaLayout":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f))


def fit_circle(points: np.ndarray) -> tuple[float, float, float]:
    """Least-squares (Kasa) circle fit. Returns (cx, cy, r)."""
    p = np.asarray(points, float)
    if len(p) < 3:
        raise ValueError("Need at least 3 points to fit a circle")
    A = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
    b = (p**2).sum(axis=1)
    (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    r = np.sqrt(c + cx**2 + cy**2)
    return float(cx), float(cy), float(r)


def fit_circle_robust(points: np.ndarray, n_iter: int = 3, k: float = 2.5):
    """Circle fit with iterative rejection of outliers (residual > k * MAD)."""
    p = np.asarray(points, float)
    keep = np.ones(len(p), bool)
    cx, cy, r = fit_circle(p)
    for _ in range(n_iter):
        res = np.abs(np.hypot(p[:, 0] - cx, p[:, 1] - cy) - r)
        mad = np.median(res[keep]) + 1e-9
        new_keep = res < k * 1.4826 * mad + 1.0
        if new_keep.sum() < 3 or (new_keep == keep).all():
            break
        keep = new_keep
        cx, cy, r = fit_circle(p[keep])
    return cx, cy, r


def clip_polygon_halfplane(poly: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Keep the part of a convex polygon where dot(p, normal) >= offset."""
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        dp, dq = p @ normal - offset, q @ normal - offset
        if dp >= 0:
            out.append(p)
        if (dp >= 0) != (dq >= 0):
            t = dp / (dp - dq)
            out.append(p + t * (q - p))
    return np.asarray(out, float)


def half_plane_polygon(arena: Arena, angle_deg: float, offset_px: float = 0.0) -> np.ndarray:
    """Part of the arena on one side of a straight boundary.

    The zone is the set of points p with dot(p - center, n) >= offset_px, where n is the
    unit vector at ``angle_deg`` (image coordinates: 0 = +x/right, 90 = +y/down).
    """
    th = np.deg2rad(angle_deg)
    nvec = np.array([np.cos(th), np.sin(th)])
    poly = arena.polygon(scale=ZONE_MARGIN) - arena.center
    return clip_polygon_halfplane(poly, nvec, offset_px) + arena.center


def rotated_zone(zone: Zone, arena: Arena, deg: float = 180.0, name: str | None = None) -> Zone:
    """Copy of a zone rotated about the arena centre (e.g. the opposite quadrant, used as an
    equal-area within-trial control region for a 25% ROI)."""
    th = np.radians(deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    poly = (zone.polygon - arena.center) @ R.T + arena.center
    return Zone(name or f"{zone.name}_control", poly)


def internal_edges(zone: Zone, arena: Arena) -> tuple[np.ndarray, np.ndarray]:
    """Edges of a zone polygon that are stimulus borders, i.e. not lying on the dish wall."""
    a = zone.polygon
    b = np.roll(a, -1, axis=0)
    mid = (a + b) / 2
    keep = arena.radial_distance(mid) < 0.985 * arena.r
    return a[keep], b[keep]


def border_signed_distance(xy: np.ndarray, zone: Zone, arena: Arena) -> np.ndarray:
    """Distance (px) from each point to the zone's stimulus border; positive inside the zone.
    NaN for missing points or if the zone has no internal border."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    A, B = internal_edges(zone, arena)
    out = np.full(len(xy), np.nan)
    ok = np.isfinite(xy).all(axis=1)
    if not len(A) or not ok.any():
        return out
    P = xy[ok][:, None, :]  # (n, 1, 2)
    AB = (B - A)[None]  # (1, m, 2)
    t = np.clip(((P - A[None]) * AB).sum(-1) / np.maximum((AB**2).sum(-1), 1e-12), 0, 1)
    d = np.linalg.norm(P - (A[None] + t[..., None] * AB), axis=-1).min(axis=1)
    out[ok] = np.where(zone.contains(xy[ok]), d, -d)
    return out


def stimulus_borders(zone: Zone, arena: Arena, tol_deg: float = 25.0) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """The separate straight stimulus borders of a zone, as (A, B, label) per border: A/B are
    the start/end points of its polygon edges. A quadrant has two borders (two radii of the
    dish), a half has one. Consecutive edges with a similar direction form one border. The
    label is the clock position (in the image) of the border's end at the dish wall, e.g. a
    lower-left quadrant has borders at "6 o'clock" and "9 o'clock"."""
    A, B = internal_edges(zone, arena)
    if not len(A):
        return []
    ang = np.degrees(np.arctan2(B[:, 1] - A[:, 1], B[:, 0] - A[:, 0])) % 180

    def similar(i, j):
        return abs((ang[i] - ang[j] + 90) % 180 - 90) < tol_deg

    g = np.zeros(len(A), int)
    for i in range(1, len(A)):
        g[i] = g[i - 1] if (np.allclose(A[i], B[i - 1]) and similar(i, i - 1)) else g[i - 1] + 1
    if len(A) > 1 and g[-1] != 0 and np.allclose(A[0], B[-1]) and similar(0, len(A) - 1):
        g[g == g[-1]] = 0
    out = []
    for k in np.unique(g):
        a, b = A[g == k], B[g == k]
        ends = np.vstack([a, b])
        far = ends[np.argmax(arena.radial_distance(ends))]
        th = np.degrees(np.arctan2(far[1] - arena.cy, far[0] - arena.cx))  # image coords: 0 = right, 90 = down
        hour = int(round(((th + 90) % 360) / 30)) % 12 or 12
        out.append((a, b, f"{hour} o'clock"))
    labels = [o[2] for o in out]
    return [(a, b, lab if labels.count(lab) == 1 else f"{lab} ({i + 1})") for i, (a, b, lab) in enumerate(out)]


def nearest_border(xy: np.ndarray, borders: list) -> tuple[np.ndarray, np.ndarray]:
    """For each point: index of the nearest stimulus border (from stimulus_borders) and the
    distance to it (px). -1 / NaN for missing points or when there are no borders."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    idx = np.full(len(xy), -1)
    dist = np.full(len(xy), np.nan)
    ok = np.isfinite(xy).all(axis=1)
    if not borders or not ok.any():
        return idx, dist
    P = xy[ok][:, None, :]
    per = []
    for A, B, _ in borders:
        AB = (B - A)[None]
        t = np.clip(((P - A[None]) * AB).sum(-1) / np.maximum((AB**2).sum(-1), 1e-12), 0, 1)
        per.append(np.linalg.norm(P - (A[None] + t[..., None] * AB), axis=-1).min(axis=1))
    per = np.column_stack(per)
    idx[ok] = per.argmin(axis=1)
    dist[ok] = per.min(axis=1)
    return idx, dist


def sector_polygon(arena: Arena, start_deg: float, end_deg: float, n: int = 360,
                   reach: float = WEDGE_REACH) -> np.ndarray:
    """Pie slice from the arena centre, from start_deg to end_deg going in the
    direction of increasing angle (image coordinates: 0 = right, 90 = down). It reaches `reach` x r,
    past the wall like an auto-detected wedge (beyond ZONE_MARGIN), so a tadpole against the wall
    inside the slice is counted in it, not in the 'rest' zone around it."""
    span = (end_deg - start_deg) % 360 or 360
    t = np.radians(start_deg + np.linspace(0, span, max(3, int(n * span / 360))))
    rad = arena.r * reach
    arc = np.column_stack([arena.cx + rad * np.cos(t), arena.cy + rad * np.sin(t)])
    return np.vstack([[arena.cx, arena.cy], arc])


def halves(arena: Arena, angle_deg: float, names: tuple[str, str], offset_px: float = 0.0):
    """Two zones split by a straight line; ``names[0]`` lies in direction ``angle_deg``."""
    a = Zone(names[0], half_plane_polygon(arena, angle_deg, offset_px))
    b = Zone(names[1], half_plane_polygon(arena, angle_deg + 180.0, -offset_px))
    return [a, b]


# ---------------------------------------------------------------------------- images


def compute_background(video_path: str | Path, n_samples: int = 60, start_frame: int = 0) -> np.ndarray:
    """Median of frames sampled across the video (removes the moving tadpole). BGR uint8."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idxs = np.linspace(start_frame, max(start_frame, n - 1), n_samples).astype(int)
        frames = []
        for i in np.unique(idxs):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"Could not read frames from {video_path}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def detect_scene_start(video_path: str | Path, bg: np.ndarray, max_s: float = 300.0, step_s: float = 1.0,
                       threshold: float = 0.8, persist: int = 5) -> tuple[float, list[float]]:
    """Time (s) when the dish scene first appears, e.g. after a whiteboard slate.

    Each sampled frame is compared with the trial background (normalised correlation of
    small grayscale images). The scene has started at the first sample from which the next
    `persist` samples all exceed `threshold`. Returns (start_s, correlations)."""
    import cv2

    def small(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        s = cv2.resize(g, (160, int(160 * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA).astype(np.float32)
        s -= s.mean()
        return s / (np.linalg.norm(s) + 1e-6)

    ref = small(bg)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        corrs = []
        for t in np.arange(0, min(max_s, n / fps), step_s):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
            ok, f = cap.read()
            corrs.append(float((small(f) * ref).sum()) if ok else 0.0)
    finally:
        cap.release()
    c = np.asarray(corrs)
    for i in range(len(c)):
        if (c[i:i + persist] > threshold).all() and len(c[i:i + persist]) == min(persist, len(c) - i):
            return float(i * step_s), corrs
    return 0.0, corrs


def read_frame(video_path: str | Path, frame_idx: int) -> np.ndarray | None:
    """Frame frame_idx (decoding order, as tracked), found by its own timestamp (io.FrameSeeker)."""
    from .io import read_video_frame

    return read_video_frame(video_path, frame_idx)


def detect_arena(bg: np.ndarray, diameter_mm: float | None = None, refine: bool = True) -> Arena:
    """Find the dish in a background image with a Hough transform, then refine to its
    inner wall using radial intensity profiles."""
    import cv2

    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY) if bg.ndim == 3 else bg
    h, w = gray.shape
    scale = min(1.0, 800.0 / max(h, w))
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 2)
    sh, sw = small.shape
    min_r, max_r = int(0.2 * min(sh, sw)), int(0.62 * min(sh, sw))
    circles = None
    for param2 in (60, 45, 35, 25, 18):
        circles = cv2.HoughCircles(
            small, cv2.HOUGH_GRADIENT, dp=1.5, minDist=min(sh, sw),
            param1=80, param2=param2, minRadius=min_r, maxRadius=max_r,
        )
        if circles is not None:
            break
    if circles is None:
        raise RuntimeError("No dish found; define the arena manually (tadpole arena --interactive)")
    cx, cy, r = (circles[0, 0] / scale).tolist()
    arena = Arena(cx, cy, r, diameter_mm)
    if refine:
        try:
            arena = refine_inner_wall(gray, arena)
        except Exception:
            pass
    return arena


def _inner_wall_points(gray: np.ndarray, arena: Arena, n_angles: int = 240) -> np.ndarray:
    """Points on the inner edge of the dish wall, one per ray from the circle's centre where one is found.

    For each ray, the interior level is measured just inside the rim (0.76-0.84 r) and the first strong change
    (darker OR brighter, so it also works on a dark stimulus screen) beyond 0.86 r is taken as the wall.
    Searching only near the rim keeps stimulus edges (e.g. the border of a 25% ROI) from being mistaken for
    the wall; rays whose reference band a stimulus edge crosses are skipped."""
    from scipy.ndimage import map_coordinates

    g = gray.astype(float)
    r0 = arena.r
    radii = np.linspace(0.7 * r0, 1.15 * r0, 300)
    ref_band = (radii >= 0.76 * r0) & (radii <= 0.84 * r0)
    search = radii >= 0.86 * r0
    pts = []
    for th in np.linspace(0, 2 * np.pi, n_angles, endpoint=False):
        xs = arena.cx + radii * np.cos(th)
        ys = arena.cy + radii * np.sin(th)
        prof = map_coordinates(g, [ys, xs], order=1, mode="nearest")
        ref = prof[ref_band]
        if ref.max() - ref.min() > 30:  # a stimulus edge crosses the reference band
            continue
        med = np.median(ref)
        noise = 1.4826 * np.median(np.abs(ref - med))
        thr = max(12.0, 5.0 * noise)  # first change clearly above the interior's noise
        over = (search & (np.abs(prof - med) > thr)).astype(np.int8)
        run4 = np.convolve(over, np.ones(4, np.int8), mode="valid") == 4  # persists >= 4 samples
        hit = np.flatnonzero(run4)
        if len(hit):
            pts.append((xs[hit[0]], ys[hit[0]]))
    return np.asarray(pts, float).reshape(-1, 2)


def refine_inner_wall(gray: np.ndarray, arena: Arena, n_angles: int = 240) -> Arena:
    """Move the circle onto the *inner* edge of the dish wall (_inner_wall_points), with a robust circle fit.
    A fit that moves the centre or the radius by more than 20% is implausible: the input circle is kept."""
    pts = _inner_wall_points(gray, arena, n_angles)
    if len(pts) < 20:
        return arena
    r0 = arena.r
    cx, cy, r = fit_circle_robust(pts)
    if abs(r - r0) > 0.2 * r0 or np.hypot(cx - arena.cx, cy - arena.cy) > 0.2 * r0:
        return arena  # implausible, keep the Hough result
    return Arena(cx, cy, r, arena.diameter_mm)


def _hough_candidates(gray: np.ndarray, r_min: float, r_max: float, n: int = 3) -> list[tuple[float, float, float]]:
    """Up to n Hough circles with a radius between r_min and r_max (full-resolution pixels), strongest first."""
    import cv2

    h, w = gray.shape[:2]
    scale = min(1.0, 800.0 / max(h, w))
    small = cv2.GaussianBlur(cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA), (0, 0), 2)
    lo, hi = int(r_min * scale), int(r_max * scale)
    if hi <= lo or lo < 5:
        return []
    for param2 in (45, 30, 20):
        c = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1.5, minDist=max(10, lo // 2), param1=80, param2=param2,
                             minRadius=lo, maxRadius=hi)
        if c is not None:
            return [(float(x / scale), float(y / scale), float(r / scale)) for x, y, r in c[0][:n]]
    return []


def wall_fit(gray: np.ndarray, seed: Arena, n_iter: int = 8, n_angles: int = 240):
    """Refine a circle onto the inner wall repeatedly from a seed until it stops moving (< 0.5 px).
    Returns (arena, support, residual): support = share of the rays that found the wall at the final circle,
    residual = median distance of those wall points from the circle as a share of r. None if it fails."""
    a = seed
    for _ in range(n_iter):
        b = refine_inner_wall(gray, a, n_angles)
        moved = np.hypot(b.cx - a.cx, b.cy - a.cy) + abs(b.r - a.r)
        a = b
        if moved < 0.5:
            break
    pts = _inner_wall_points(gray, a, n_angles)
    if len(pts) < 20:
        return None
    d = np.abs(np.hypot(pts[:, 0] - a.cx, pts[:, 1] - a.cy) - a.r)
    return a, len(pts) / n_angles, float(np.median(d) / a.r)


def wall_support(gray: np.ndarray, arena: Arena, tol: float = 0.02, n_angles: int = 240) -> float:
    """Share of the rays from the circle's centre that find the dish's inner wall (_inner_wall_points) within
    tol x r of the circle. A circle on the wall: 0.05-0.78 (median 0.42) over many dishes;
    a circle running past the dish all around: 0.00-0.004."""
    pts = _inner_wall_points(gray, arena, n_angles)
    if len(pts) == 0:
        return 0.0
    d = np.abs(np.hypot(pts[:, 0] - arena.cx, pts[:, 1] - arena.cy) - arena.r) / arena.r
    return float((d < tol).sum() / n_angles)


def layout_problem(layout: "ArenaLayout", roi_frac: tuple[float, float] = (0.22, 0.32),
                   max_corner: float = 0.15, gray: np.ndarray | None = None, min_wall: float = 0.03) -> str | None:
    """Why an automatically detected layout looks wrong for a quarter-dish stimulus, or None if it looks right:
    no zones, no clearly smaller zone, an ROI far from a quarter of the dish, (for a quarter / wedge fit) the
    quarter's corner far from the dish centre (it is placed under the dish centre), or (with the background's
    gray image) a circle the dish wall does not lie on (wall_support < min_wall). The usual failures: a circle
    fitted to the light quarter's wall arc (too small: ROI 40-50% or none), or one running past the dish on the
    dark side (too big: ROI 15-22%, corner well off-centre), or past it all around (too big but centred: the ROI
    still ~25%, only the wall check sees it).
    The limits lie between right and wrong circles checked by eye."""
    if len(layout.zones) < 2:
        return "no stimulus zones found"
    roi = layout.roi_zone()
    if roi is None:
        return "no zone is clearly smaller than the other (no ROI)"
    f = layout.area_fractions()[roi]
    if not roi_frac[0] <= f <= roi_frac[1]:
        return f"the ROI ('{roi}') is {f:.0%} of the dish"
    apex = getattr(layout, "fit_apex", None)
    if apex is not None:
        off = float(np.hypot(apex[0] - layout.arena.cx, apex[1] - layout.arena.cy)) / layout.arena.r
        if off > max_corner:
            return f"the ROI quarter's corner is {off:.0%} of the dish radius away from the dish center"
    if gray is not None and min_wall > 0:
        s = wall_support(gray, layout.arena)
        if s < min_wall:
            return f"the circle is not on the wall of the dish (it meets the wall in only {s:.1%} of the directions checked)"
    return None


def detect_layout(bg: np.ndarray, diameter_mm: float | None = None,
                  roi_frac: tuple[float, float] | None = (0.22, 0.32), max_corner: float = 0.15,
                  min_wall: float = 0.03) -> "ArenaLayout":
    """Dish + stimulus zones from a background image (detect_arena + auto_zones), checked and re-fitted.

    If the result looks wrong for a quarter-dish stimulus (layout_problem, with the wall check), the circle is
    fitted to the inner wall again from 12 seeds (the first circle's centre and, for a quarter fit, the quarter's
    corner, which lies under the true dish centre; each at 0.7-1.2 x the first radius) plus Hough circles 0.6-0.9
    and 1.1-1.6 x the first radius. Each converged circle gets its zones again; among those whose layout passes the
    check, the one whose centre is closest to the quarter's corner wins (the dish is placed centred on it), then the
    one the wall supports best (most rays finding the wall). If none passes, the first layout is kept, with a note.
    roi_frac None: no check (e.g. half-field
    stimuli)."""
    import cv2

    arena = detect_arena(bg, diameter_mm)
    lay = auto_zones(bg, arena)
    if roi_frac is None:
        return lay
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY) if bg.ndim == 3 else bg
    why = layout_problem(lay, roi_frac, max_corner, gray, min_wall)
    if why is None:
        return lay
    h, w = gray.shape[:2]
    centres = [np.array([arena.cx, arena.cy], float)]
    apex = getattr(lay, "fit_apex", None)
    if apex is not None:
        centres.append(np.asarray(apex, float))
    seeds = [(c, f * arena.r) for c in centres for f in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2)]
    # Hough circles clearly bigger or smaller than the first one (e.g. the first fitted the light quarter's wall arc)
    seeds += [(np.array([x, y]), r) for x, y, r in _hough_candidates(gray, 0.6 * arena.r, 0.9 * arena.r)
              + _hough_candidates(gray, 1.1 * arena.r, 1.6 * arena.r)]
    seen, cands = [], []
    for c, r_seed in seeds:
        got = wall_fit(gray, Arena(float(c[0]), float(c[1]), float(r_seed), diameter_mm))
        if got is None:
            continue
        a, support, resid = got
        if not 0.2 * min(h, w) <= a.r <= 0.62 * min(h, w) or not (0 <= a.cx < w and 0 <= a.cy < h):
            continue  # the radius range detect_arena searches
        if any(np.hypot(a.cx - b.cx, a.cy - b.cy) < 3 and abs(a.r - b.r) < 3 for b in seen):
            continue
        seen.append(a)
        l2 = auto_zones(bg, a)
        if layout_problem(l2, roi_frac, max_corner, gray, min_wall) is None:
            ap = getattr(l2, "fit_apex", None)
            corner = float(np.hypot(ap[0] - a.cx, ap[1] - a.cy)) / a.r if ap is not None else 1.0
            cands.append((corner, wall_support(gray, a), resid, l2))
    if not cands:
        lay.notes += f" | check: {why}; no re-fitted circle gave a plausible layout (check the picture)"
        lay.problem = why
        return lay
    # only circles the wall supports nearly as well as the best one (>= 60% of its rays within 2% of r): a ring
    # further out (the dish's top lip, a box edge) can also pass the check, centred on the corner by chance. Among those the dish
    # sits centred on the quarter's corner: the one whose centre is closest to it wins (to 0.01 r), then the one
    # the wall supports best.
    top = max(c[1] for c in cands)
    cands = [c for c in cands if c[1] >= 0.6 * top]
    corner, support, resid, best = min(cands, key=lambda c: (round(c[0], 2), -round(c[1], 2), c[2]))
    a0, a1 = arena, best.arena
    best.notes += (f" | re-fitted: the first circle (center {a0.cx:.0f}, {a0.cy:.0f}, r {a0.r:.0f}) gave {why}; "
                   f"circle refitted to the inner wall: center {a1.cx:.0f}, {a1.cy:.0f}, r {a1.r:.0f} "
                   f"(wall within 2% of it on {support:.0%} of the rays)")
    return best


def _hue_name(a: float, b: float) -> str:
    hue = (np.degrees(np.arctan2(b, a)) + 360) % 360
    if 60 <= hue < 115:
        return "yellow"
    if 115 <= hue < 200:
        return "green"
    if 200 <= hue < 300:
        return "blue"
    if 300 <= hue < 330:
        return "magenta"
    return "red"


# One neutral zone next to one coloured zone is "light" above this brightness (OpenCV 8-bit L, 0-255;
# 95 = L* 37), else "dark". Halfway between the dark screen and the white screen of every saved layout
# (white beside green L 171-185, dark beside light L 1-19): a dim white is still "light"
# however bright the green, so a green/light dish never reads as green + dark.
NEUTRAL_LIGHT_L = 95.0


def name_zones(lab_means: list[np.ndarray]) -> list[str]:
    """Name stimulus zones from their mean CIELAB colours (OpenCV 8-bit Lab).

    A zone counts as coloured only if it is clearly more saturated than the other
    (cameras filming a screen often tint white slightly). Uncoloured zones are
    "light"/"dark" by brightness: against each other when there are two or more; one neutral zone
    beside one coloured zone by its own brightness (NEUTRAL_LIGHT_L).
    """
    n = len(lab_means)
    L = [float(m[0]) for m in lab_means]
    ab = [(float(m[1]) - 128.0, float(m[2]) - 128.0) for m in lab_means]
    chroma = [float(np.hypot(*v)) for v in ab]
    colored = [
        chroma[i] > 20 and chroma[i] > max([chroma[j] for j in range(n) if j != i], default=0.0) + 10
        for i in range(n)
    ]
    achrom = [i for i in range(n) if not colored[i]]
    names = []
    for i in range(n):
        if colored[i]:
            names.append(_hue_name(*ab[i]))
        elif len(achrom) == 1 and n == 2:  # one neutral zone vs one coloured zone: its own brightness
            names.append("light" if L[i] > NEUTRAL_LIGHT_L else "dark")
        elif len(achrom) == 1:  # one neutral zone vs coloured zones: compare brightness
            others = [L[j] for j in range(n) if j != i]
            names.append("light" if not others or L[i] >= np.mean(others) else "dark")
        else:
            names.append("light" if L[i] == max(L[j] for j in achrom) else "dark")
    return names


def _fit_line(coords: np.ndarray, is_roi: np.ndarray, center: np.ndarray):
    """Best straight boundary separating ROI pixels from the rest.
    Returns (agreement, angle_deg, offset_px) with the ROI on the +normal side."""
    c_roi, c_rest = coords[is_roi].mean(0), coords[~is_roi].mean(0)
    nvec = (c_roi - c_rest) / (np.linalg.norm(c_roi - c_rest) + 1e-9)
    proj = (coords - center) @ nvec
    order = np.argsort(proj)
    roi_sorted = is_roi[order].astype(float)
    # threshold between positions k-1 and k: rest below, ROI above
    below_rest = np.concatenate([[0], np.cumsum(1 - roi_sorted)])
    above_roi = np.concatenate([[0], np.cumsum(roi_sorted[::-1])])[::-1]
    score = below_rest + above_roi
    k = int(np.argmax(score))
    sp = proj[order]
    offset = float(sp[0] - 1) if k == 0 else float(sp[-1] + 1) if k == len(sp) else float((sp[k - 1] + sp[k]) / 2)
    return float(score[k] / len(sp)), float(np.degrees(np.arctan2(nvec[1], nvec[0]))), offset


def _fit_sector_at(coords: np.ndarray, is_roi: np.ndarray, apex: np.ndarray, bins: int = 720):
    ang = (np.degrees(np.arctan2(coords[:, 1] - apex[1], coords[:, 0] - apex[0])) + 360) % 360
    b = np.minimum((ang * bins / 360).astype(int), bins - 1)
    gain = np.bincount(b[is_roi], minlength=bins) - np.bincount(b[~is_roi], minlength=bins)
    c = np.concatenate([[0], np.cumsum(np.r_[gain, gain])])  # doubled for wrap-around
    starts = np.arange(bins)[:, None]
    lengths = np.arange(1, bins)[None, :]
    total = c[starts + lengths] - c[starts]
    i, j = np.unravel_index(np.argmax(total), total.shape)
    agreement = (total[i, j] + (~is_roi).sum()) / len(is_roi)
    return float(agreement), i * 360 / bins, (i + j + 1) * 360 / bins


def _fit_sector(coords: np.ndarray, is_roi: np.ndarray, center: np.ndarray, r: float):
    """Best wedge (two straight edges meeting at an apex) containing the ROI. The apex starts
    at the dish centre and is moved up to 15% of r to wherever the stimulus corner really is
    (the screen quadrant is rarely placed exactly under the dish centre).
    Returns (agreement, start_deg, end_deg, apex_xy)."""
    sub = slice(None, None, max(1, len(coords) // 40000))  # subsample for the search
    cs, rs = coords[sub], is_roi[sub]
    best = (-1.0, 0.0, 0.0, center)
    for step, span in ((0.025 * r, 0.15 * r), (0.004 * r, 0.03 * r)):
        c0 = best[3] if best[0] >= 0 else center
        offs = np.arange(-span, span + 1e-9, step)
        for dx in offs:
            for dy in offs:
                apex = c0 + [dx, dy]
                acc, s0, s1 = _fit_sector_at(cs, rs, apex, bins=360)
                if acc > best[0]:
                    best = (acc, s0, s1, apex)
    acc, s0, s1 = _fit_sector_at(coords, is_roi, best[3])
    return acc, s0, s1, np.asarray(best[3], float)


def wedge_polygon(apex: np.ndarray, start_deg: float, end_deg: float, radius: float, n: int = 180) -> np.ndarray:
    """Wedge from `apex` sweeping from start_deg to end_deg (image coords), reaching `radius`
    (choose it beyond the dish wall; only the part inside the dish matters)."""
    span = (end_deg - start_deg) % 360 or 360
    t = np.radians(start_deg + np.linspace(0, span, max(3, int(n * span / 360))))
    arc = np.column_stack([apex[0] + radius * np.cos(t), apex[1] + radius * np.sin(t)])
    return np.vstack([apex, arc])


def _fit_polygon(roi_img: np.ndarray, to_full: float, origin: np.ndarray, arena: Arena,
                 coords: np.ndarray, is_roi: np.ndarray, rim_frac: float):
    """Free polygon around the largest ROI blob. Returns (agreement, polygon) or None."""
    import cv2
    from matplotlib.path import Path as MplPath

    m = roi_img.astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(cnt, 0.01 * cv2.arcLength(cnt, True), True)[:, 0, :].astype(float)
    if len(approx) < 3:
        return None
    poly = (approx + 0.5) * to_full + origin - 0.5
    # vertices on the classification rim: push out past the wall so the ROI reaches it
    rad = arena.radial_distance(poly)
    near = rad >= (rim_frac - 0.04) * arena.r
    poly[near] = arena.center + (poly[near] - arena.center) / rad[near, None] * 1.05 * arena.r
    inside = MplPath(poly).contains_points(coords)
    return float((inside == is_roi).mean()), poly


def auto_zones(
    bg: np.ndarray, arena: Arena, inner_frac: float = 0.85, min_contrast: float = 20.0,
    min_agreement: float = 0.9, rim_frac: float = 0.93,
) -> ArenaLayout:
    """Find two stimulus zones (e.g. a 25% ROI and the 75% remainder, or two halves)
    from the background colours.

    1. Arena pixels are clustered (k-means, k=2) in CIELAB colour space; the smaller
       cluster is the ROI.
    2. Three shapes are fitted to the ROI and the best is kept (simpler shapes win ties):
       a straight boundary (halves, or a strip/segment), a pie slice from the centre
       (quadrant), or a free polygon (e.g. a square patch).
    3. Zones are named from their colour ("light", "dark", "green", ...).

    No zones are returned for uniform backgrounds (e.g. all-white controls): the colour
    clusters must differ by >= ``min_contrast`` (8-bit Lab units) AND the best shape must
    explain >= ``min_agreement`` of pixels. Lighting gradients and vignetting fail this.
    """
    import cv2

    # crop + downscale the arena region for speed
    x0, y0 = max(0, int(arena.cx - arena.r)), max(0, int(arena.cy - arena.r))
    x1, y1 = min(bg.shape[1], int(arena.cx + arena.r) + 1), min(bg.shape[0], int(arena.cy + arena.r) + 1)
    crop = bg[y0:y1, x0:x1]
    scale = min(1.0, 400.0 / (2 * arena.r))
    small = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = small.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    to_full = 1.0 / scale
    origin = np.array([x0, y0], float)
    X = (xx + 0.5) * to_full + x0 - 0.5
    Y = (yy + 0.5) * to_full + y0 - 0.5
    rr = np.hypot(X - arena.cx, Y - arena.cy)
    fit_mask = rr <= inner_frac * arena.r
    cls_mask = rr <= rim_frac * arena.r

    frame_size = (int(bg.shape[1]), int(bg.shape[0]))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    _, labels, centers = cv2.kmeans(lab[fit_mask], 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    contrast = float(np.linalg.norm(centers[0] - centers[1]))
    counts = np.bincount(labels, minlength=2)
    if contrast < min_contrast or counts.min() < 0.05 * len(labels):
        return ArenaLayout(arena, [], notes=f"auto_zones: no two-zone stimulus (color contrast {contrast:.1f} < {min_contrast})",
                           frame_size=frame_size)
    roi_label = int(np.argmin(counts))

    # classify every pixel within the rim by nearest colour centre
    d = np.linalg.norm(lab[..., None, :] - centers[None, None], axis=-1)
    cls_img = np.argmin(d, axis=-1)
    roi_img = (cls_img == roi_label) & cls_mask
    coords = np.column_stack([X[cls_mask], Y[cls_mask]])
    is_roi = roi_img[cls_mask]

    cands = []  # (agreement, simplicity rank, kind, params)
    acc, angle, offset = _fit_line(coords, is_roi, arena.center)
    cands.append((acc, 0, "line", (angle, offset)))
    acc, s0, s1, apex = _fit_sector(coords, is_roi, arena.center, arena.r)
    cands.append((acc, 1, "sector", (s0, s1, apex)))
    poly = _fit_polygon(roi_img, to_full, origin, arena, coords, is_roi, rim_frac)
    if poly is not None:
        cands.append((poly[0], 2, "polygon", poly[1]))
    best_acc = max(c[0] for c in cands)
    acc, _, kind, prm = min((c for c in cands if c[0] >= best_acc - 0.01), key=lambda c: c[1])
    summary = ", ".join(f"{c[2]} {c[0]:.1%}" for c in cands)
    if acc < min_agreement:
        return ArenaLayout(arena, [], notes=(
            f"auto_zones: no clear stimulus shape (best agreement {acc:.1%} < {min_agreement:.0%}; {summary}; "
            f"color contrast {contrast:.1f}). Use --interactive if this is a stimulus video."), frame_size=frame_size)

    lab_means = [centers[roi_label], centers[1 - roi_label]]
    names = name_zones(lab_means)
    if names[0] == names[1]:
        names = [f"{names[0]}_roi", f"{names[1]}_rest"]
    bgr = [tuple(int(v) for v in cv2.cvtColor(np.uint8([[m]]), cv2.COLOR_LAB2BGR)[0, 0]) for m in lab_means]

    if kind == "line":
        zones = halves(arena, prm[0], (names[0], names[1]), prm[1])
        desc = f"straight boundary angle={prm[0]:.1f} deg offset={prm[1]:.1f}px"
    else:
        if kind == "sector":
            s0, s1, apex = prm
            reach = WEDGE_REACH * arena.r + float(np.linalg.norm(apex - arena.center))
            roi_poly = wedge_polygon(apex, s0, s1, reach)
            off = apex - arena.center
            desc = (f"quadrant/wedge {s0:.0f}-{s1:.0f} deg, corner offset from dish center "
                    f"({off[0]:+.0f}, {off[1]:+.0f}) px")
        else:
            roi_poly = prm
            desc = f"polygon ({len(prm)} vertices)"
        zones = [Zone(names[0], roi_poly), Zone(names[1], arena.polygon(scale=ZONE_MARGIN), rest=True)]
    zones[0].color, zones[1].color = bgr
    layout = ArenaLayout(arena, zones, frame_size=frame_size)
    layout.fit_apex = np.asarray(prm[2], float) if kind == "sector" else None  # for layout_problem (not saved)
    af = layout.area_fractions()
    layout.notes = (f"auto_zones: {kind} fit ({desc}); pixel agreement {acc:.1%} [{summary}]; "
                    f"color contrast {contrast:.1f}; area: " + ", ".join(f"{k} {v:.1%}" for k, v in af.items()))
    return layout


WALL_CLICK_FRAC = 0.9  # a click at or beyond this x r marks a point on the dish wall


def clicked_roi_polygon(arena: Arena, clicks: np.ndarray, wall_frac: float = WALL_CLICK_FRAC,
                        reach: float = WEDGE_REACH) -> np.ndarray:
    """ROI polygon from 3+ clicked corners.

    A click at or beyond ``wall_frac`` x r is a point on the dish wall. Between two consecutive wall
    points the ROI follows the wall (an arc at ``reach`` x r around the dish centre, as far as an
    auto-detected wedge reaches) instead of a straight chord, and a stimulus border that ends at a
    wall point is extended along its own line out to that radius. So "centre + 2 points just outside
    the wall" gives the whole quadrant, curved strip along the wall included, not a triangle.
    Two wall points stay joined by a straight line when the arc between them would bulge into the
    ROI (a border straight across the dish, e.g. the flat side of a half-disc ROI)."""
    p = np.asarray(clicks, float).reshape(-1, 2)
    n = len(p)
    c = arena.center
    R = reach * arena.r
    wall = arena.radial_distance(p) >= wall_frac * arena.r
    if n < 3 or not wall.any():
        return p.copy()
    orient = np.sign(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))

    def unit(v):
        return v / (np.linalg.norm(v) + 1e-12)

    def to_wall(w):  # straight out from the centre to radius R
        return c + R * unit(w - c)

    def extend(q, w):  # the point at radius R on the line from q through w, beyond w
        d = w - q
        a, b, cc = d @ d, 2.0 * (q - c) @ d, (q - c) @ (q - c) - R * R
        disc = b * b - 4.0 * a * cc
        if a < 1e-12 or disc < 0:
            return to_wall(w)
        return q + (-b + np.sqrt(disc)) / (2.0 * a) * d

    def arc(u, v):  # points between u and v (both at radius R) the shorter way round, ends excluded
        a0 = np.arctan2(u[1] - c[1], u[0] - c[0])
        da = (np.arctan2(v[1] - c[1], v[0] - c[0]) - a0 + np.pi) % (2 * np.pi) - np.pi
        k = int(np.ceil(abs(da) / np.radians(2.0)))  # a vertex every ~2 deg, as auto wedges
        t = a0 + da * np.arange(1, k) / max(k, 1)
        return [c + R * np.array([np.cos(x), np.sin(x)]) for x in t]

    follows = np.zeros(n, bool)  # edge i (p[i] -> p[i+1]) follows the wall
    for i in range(n):
        j = (i + 1) % n
        if wall[i] and wall[j] and orient != 0:
            s = unit(p[i] - c) + unit(p[j] - c)
            if np.linalg.norm(s) > 1e-6:
                m, d = c + R * unit(s), p[j] - p[i]  # m: middle of the shorter arc
                side = d[0] * (m - p[i])[1] - d[1] * (m - p[i])[0]
                follows[i] = np.sign(side) == -orient  # the arc bulges out of the ROI
    out = []
    for i in range(n):
        h, j = (i - 1) % n, (i + 1) % n
        if not wall[i]:
            out.append(p[i])
        else:
            a_in = to_wall(p[i]) if follows[h] else extend(p[h], p[i])
            a_out = to_wall(p[i]) if follows[i] else extend(p[j], p[i])
            out.append(a_in)
            if np.linalg.norm(a_out - a_in) > 1e-6:
                out += arc(a_in, a_out) + [a_out]
        if follows[i]:
            out += arc(to_wall(p[i]), to_wall(p[j]))
    return np.asarray(out, float)


def layout_from_clicks(bg: np.ndarray, arena: Arena, clicks: np.ndarray) -> ArenaLayout:
    """Zones from user clicks: 2 points = straight border (two half-plane zones);
    3+ points = corners of the ROI polygon (the rest of the dish is the other zone). A corner clicked
    at or beyond 0.9 r is on the dish wall: the ROI follows the wall between such corners
    (clicked_roi_polygon), so a quadrant drawn as centre + 2 points by the wall covers 25% of the dish.
    Zones are named from the colours underneath (light / dark / green ...)."""
    import cv2

    clicks = np.asarray(clicks, float)
    if len(clicks) == 2:
        d = clicks[1] - clicks[0]
        nvec = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        offset = float((clicks[0] - arena.center) @ nvec)
        angle = float(np.degrees(np.arctan2(nvec[1], nvec[0])))
        zones = halves(arena, angle, ("a", "b"), offset)
    elif len(clicks) >= 3:
        zones = [Zone("a", clicked_roi_polygon(arena, clicks)), Zone("b", arena.polygon(scale=ZONE_MARGIN), rest=True)]
    else:
        raise ValueError("Click 2 points (straight border) or 3+ corners (ROI)")
    layout = ArenaLayout(arena, zones, notes="drawn by hand", frame_size=(int(bg.shape[1]), int(bg.shape[0])))
    lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    h, w = bg.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    step = max(1, (h * w) // 200000)
    coords = np.column_stack([xx.ravel(), yy.ravel()])[::step]
    inside = arena.radial_distance(coords) <= 0.95 * arena.r
    assigned = layout.assign(coords)
    means = []
    for z in zones:
        sel = (assigned == z.name) & inside
        sub = lab[::step][sel] if sel.any() else lab[::step][assigned == z.name]
        m = sub.mean(0)
        means.append(m)
        z.color = tuple(int(v) for v in cv2.cvtColor(np.uint8([[m]]), cv2.COLOR_LAB2BGR)[0, 0])
    names = name_zones(means)
    if names[0] == names[1]:
        names = [names[0] + "_roi", names[1] + "_rest"] if zones[1].rest else [names[0] + "_1", names[1] + "_2"]
    zones[0].name, zones[1].name = names
    af = layout.area_fractions()
    layout.notes = "drawn by hand; area: " + ", ".join(f"{k} {v:.1%}" for k, v in af.items())
    return layout


def render_layout(bg: np.ndarray, layout: ArenaLayout, path: str | Path | None = None) -> np.ndarray:
    """Draw arena + zones over the background for visual verification."""
    import cv2

    img = bg.copy() if bg.ndim == 3 else cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
    overlay = img.copy()
    palette = [(255, 170, 0), (0, 140, 255), (0, 200, 0), (200, 0, 200)]
    order = sorted(range(len(layout.zones)), key=lambda i: not layout.zones[i].rest)  # rest first
    for i in order:
        z = layout.zones[i]
        cv2.fillPoly(overlay, [np.round(z.polygon).astype(np.int32)], palette[i % len(palette)])
    a = layout.arena
    # only tint inside the arena
    disc = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(disc, (int(round(a.cx)), int(round(a.cy))), int(round(a.r)), 255, -1)
    blended = cv2.addWeighted(overlay, 0.3, img, 0.7, 0)
    img = np.where(disc[..., None] > 0, blended, img)
    thick = max(2, int(a.r / 150))
    cv2.circle(img, (int(round(a.cx)), int(round(a.cy))), int(round(a.r)), (0, 0, 255), thick)
    cv2.drawMarker(img, (int(round(a.cx)), int(round(a.cy))), (0, 0, 255), cv2.MARKER_CROSS, 20, thick)
    fs = max(0.6, a.r / 300)
    stats = layout.zone_stats(150) if layout.zones else {}
    for i, z in enumerate(layout.zones):
        c = stats[z.name]["label_xy"]
        txt = f"{z.name} {stats[z.name]['area_frac']:.0%}"
        org = (int(c[0]) - 40, int(c[1]))
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), thick + 2)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, palette[i % len(palette)], thick)
    if path is not None:
        write_image(path, img)
    return img


def write_image(path: str | Path, img: np.ndarray) -> None:
    """cv2.imwrite writes nothing, without an error, to a path with non-ASCII characters on Windows: encode, then write the bytes."""
    import cv2

    ok, buf = cv2.imencode(Path(path).suffix or ".png", img)
    if not ok:
        raise OSError(f"could not encode {Path(path).name}")
    buf.tofile(str(path))
