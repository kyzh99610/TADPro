"""End-to-end analysis of one trial or a batch of trials."""

from __future__ import annotations

import glob
import json
import re
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .arena import ArenaLayout, auto_zones, compute_background, detect_layout, render_layout
from .config import AnalysisParams
from .io import PoseData, VideoClock, load_predictions
from .kinematics import compute_kinematics
from .metrics import (annotate_events, apply_hidden_zone, border_approach_table, bridge_same_zone_gaps,
                      bridge_stayed_put, head_turn_table, hidden_zone_visible, roi_metrics, roi_visit_table,
                      stall_table, summarize, swim_episode_table, time_bins, visit_table)
from .preprocess import clean_pose, second_inside_dish
from .report import write_report


@dataclass
class TrialResult:
    name: str
    metrics: dict
    frames: pd.DataFrame
    swim_episodes: pd.DataFrame  # stretches of swimming between stops (not ROI "bouts")
    stalls: pd.DataFrame
    visits: pd.DataFrame
    bins: pd.DataFrame
    layout: ArenaLayout
    warnings: list[str] = field(default_factory=list)
    out_dir: Path | None = None
    checks: pd.DataFrame = field(default_factory=pd.DataFrame)  # times to check (review.uncertain_times)
    preference: dict | None = None  # how the preference showed in swimming (preference.analyze_preference)


_NAME_SUFFIXES = (re.compile(r"\.(slp|h5|hdf5)$", re.I), re.compile(r"\.predictions$"), re.compile(r"\.analysis$"),
                  re.compile(r"\.(mp4|avi|mov|mkv)$", re.I))


def trial_name(pred_path: str | Path) -> str:
    """The trial's name: the file name without the tracking and video suffixes, stripped again until
    none is left (X.predictions.slp, X.analysis.h5, X.mp4.predictions.slp, X.predictions.analysis.h5 -> X)."""
    stem = Path(pred_path).name
    while True:
        new = stem
        for rx in _NAME_SUFFIXES:
            new = rx.sub("", new)
        if new == stem:
            return stem
        stem = new


def find_video(pose: PoseData, video: str | Path | None, video_dir: str | Path | None,
               n_frames: int | None = None) -> Path | None:
    """The trial's video. n_frames: how many frames were tracked; a moved video with as many is taken first."""
    if video:
        return Path(video)
    if pose.video_path and Path(pose.video_path).is_file():
        if is_tracked_video(pose, pose.video_path):
            return Path(pose.video_path)
        return _the_right_one(pose)
    if video_dir and pose.video_path:
        cand = Path(video_dir) / Path(pose.video_path.replace("\\", "/")).name
        if cand.exists():
            return cand
    if pose.video_path:  # moved or renamed since tracking: found again by its content or name (videofind.py)
        from .videofind import CAMERA_NAME, locate_video

        found = locate_video(pose.video_path, n_frames=n_frames)
        if found is None and not CAMERA_NAME.match(Path(pose.video_path.replace("\\", "/")).stem):
            found = locate_video(pose.video_path)  # by its name alone: not with a name that cameras use again
        return found
    return None


def _noted_size(pose: PoseData) -> int | None:
    """The size of the video this tracking was made from, noted next to it when it was tracked (runs.record_source)."""
    from .runs import SOURCE_SUFFIX

    try:
        rec = json.loads(Path(f"{pose.source}{SOURCE_SUFFIX}").read_text(encoding="utf-8"))
        return int(rec["size"]) if int(rec.get("size", -1)) >= 0 else None
    except (OSError, ValueError, TypeError, KeyError):
        return None


def is_tracked_video(pose: PoseData, path: str | Path) -> bool:
    """Is this file the recording the tracking was made from? Cameras use names again: another
    recording at the stored place (the next session's GX010001.MP4 on the card) gave its own dish and pictures to the
    old track, without a word. By the size noted when it was tracked or, if that differs or was not noted, by the
    number of frames stored with the tracking; True when neither is known."""
    from .videofind import _frame_count

    size = _noted_size(pose)
    try:
        if size is not None and Path(path).stat().st_size == size:
            return True
    except OSError:
        return False
    n = _frame_count(path) if pose.stored_frames or size is not None else 0
    if pose.stored_frames:
        return n == 0 or n == pose.stored_frames  # a copy with other tags has another size but the same frames
    return size is None or n == 0 or n >= pose.n_frames  # no length stored: at least as long as the track


def _the_right_one(pose: PoseData) -> Path:
    """The tracked video, when another recording is at its place now: wherever it is, by its content. An error for
    people when it is nowhere: nothing may be measured on another recording."""
    from .videofind import locate_video

    here = Path(pose.video_path)
    found = locate_video(pose.video_path, size=_noted_size(pose), n_frames=pose.stored_frames, elsewhere=True)
    if found is not None and not (found.exists() and here.exists() and found.samefile(here)) \
            and is_tracked_video(pose, found):
        return found
    raise ValueError(
        f"the file {here.name} in {here.parent} is another recording than the one this trial was tracked from (another "
        "length), and the right one is on none of the connected drives, so nothing was measured. Connect the drive "
        "with the right video, or analyze this video as a new trial")


def joined_since(parts: list[PoseData], video_dir: str | Path | None) -> tuple[Path | None, dict | None]:
    """(the joined video that the parts of this trial became, its first piece), when their own videos were deleted
    after joining (joining.free_pieces): it must hold exactly these parts, in order. (None, None): use the parts'
    own videos."""
    from .videofind import joined_from, locate_video

    rows, first = [], 0
    for pp in parts:
        if not pp.video_path or Path(pp.video_path).exists() or (
                video_dir and (Path(video_dir) / Path(pp.video_path.replace("\\", "/")).name).exists()):
            return None, None
        r = joined_from(pp.video_path)
        n = pp.n_frames
        if r is not None and not pp.stored_frames and n < r["n_frames"]:
            n = r["n_frames"]  # no length stored: the track ends at the last sighting (analyze_trial adds the rest)
        if r is None or r["first_frame"] != first or r["n_frames"] != n or (
                rows and r["joined"] != rows[0]["joined"]):
            return None, None
        rows.append(r)
        first += n
    if not rows or rows[0]["joined_frames"] != first:
        return None, None
    return locate_video(rows[0]["joined"], n_frames=first), rows[0]


def layout_mismatch(lay: ArenaLayout, bg: np.ndarray, params: AnalysisParams) -> str | None:
    """Why a saved layout does not fit this video, or None (a layout file is used by its name, so
    one from another recording, or from before the camera was moved, was used without a word). The dish and zones found
    in the video itself decide, if they pass their own check (arena.layout_problem)."""
    h, w = bg.shape[:2]
    if lay.frame_size and tuple(lay.frame_size) not in ((w, h), (h, w)):
        return f"it was made on a picture of {lay.frame_size[0]} x {lay.frame_size[1]}, this video has {w} x {h}"
    if not lay.zones or lay.roi_zone() is None:
        return None
    try:
        now = detect_layout(bg, params.arena_diameter_mm)
    except Exception:  # noqa: BLE001 - no dish found: nothing to compare with
        return None
    if now.roi_zone() is None or "no re-fitted circle" in (now.notes or ""):
        return None
    a = now.arena
    g = np.linspace(-1, 1, 60)
    X, Y = np.meshgrid(a.cx + a.r * g, a.cy + a.r * g)
    p = np.column_stack([X.ravel(), Y.ravel()])
    p = p[np.hypot(p[:, 0] - a.cx, p[:, 1] - a.cy) <= a.r]
    mine, there = lay.assign(p) == lay.roi_zone(), now.assign(p) == now.roi_zone()
    same = float((mine & there).sum() / max(1, (mine | there).sum()))
    off = float(np.hypot(lay.arena.cx - a.cx, lay.arena.cy - a.cy)) / a.r
    if same >= 0.7 and off <= 0.12 and abs(lay.arena.r / a.r - 1) <= 0.12:
        return None
    return (f"its dish center lies {off:.0%} of the dish radius from the one seen in the video, and its ROI covers "
            f"{same:.0%} of the ROI seen there")


def find_layout(name: str, pred_path: Path, layouts_dir: str | Path | None) -> Path | None:
    cands = [pred_path.with_name(f"{name}.arena.yaml")]
    if layouts_dir:
        cands.insert(0, Path(layouts_dir) / f"{name}.arena.yaml")
    return next((c for c in cands if c.exists()), None)


def find_window(name: str, pred_path: Path, layouts_dir: str | Path | None, video: Path | None) -> Path | None:
    """A trial's own analysis window: <trial>.window.yaml in the layouts folder, next to the
    tracking file or next to the video. For a trial filmed differently from the rest (e.g.
    put into the dish late, so its window starts later)."""
    cands = ([Path(layouts_dir) / f"{name}.window.yaml"] if layouts_dir else []) + [pred_path.with_name(f"{name}.window.yaml")]
    if video is not None:
        cands += [video.with_name(f"{video.stem}.window.yaml"), video.with_name(f"{name}.window.yaml")]
    return next((c for c in cands if c.exists()), None)


def read_window(path: str | Path) -> tuple[float, float | None, str]:
    """(start_s, end_s or None, why) from a <trial>.window.yaml (start_s / end_s = video time in seconds)."""
    import yaml

    d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if "start_s" not in d:
        raise ValueError(f"{Path(path).name}: needs start_s (video time in seconds where the analysis starts)")
    start = float(d["start_s"])
    end = d.get("end_s")
    end = None if end in (None, "") else float(end)
    if start < 0 or (end is not None and end <= start):
        raise ValueError(f"{Path(path).name}: start_s {start:g} / end_s {end} do not make a window")
    return start, end, str(d.get("why") or "").strip()


def _clock(s: float | None) -> str:
    return "the end" if s is None else f"{int(s // 60)}:{int(round(s % 60)):02d}"


GOPRO = re.compile(r"^(G[HXLP])(\d{2})(\d{4})$", re.I)
OWN_COLUMNS = ("trial", "status")  # the analysis's own columns: a trial sheet's columns of these names are renamed
HIDDEN_ZONE_OFF = ("none", "off", "no", "false")  # zones.hidden_zone values that mean "no hidden zone, no default"


def sheet_columns(sheet: dict | None) -> dict:
    """A trial sheet's columns for one trial, with its own 'trial' / 'status' columns (if any) kept as
    'sheet_trial' / 'sheet_status', so they never replace the trial's real name or analysis status."""
    return {(f"sheet_{k}" if k in OWN_COLUMNS else k): v for k, v in (sheet or {}).items()}


def _sheet_key(name) -> str:
    """Trial names in a trial sheet match ignoring surrounding spaces and upper/lower case."""
    return str(name).strip().lower()


def read_trial_sheet(path: str | Path) -> tuple[dict[str, dict], dict[str, str], str | None, list[str]]:
    """A trial sheet (first column = trial name). Returns ({matching key: the row's other columns, with
    'trial'/'status' renamed}, {matching key: the name as written}, the include column (found ignoring
    case) or None, the info columns as they appear in the summary)."""
    mdf = pd.read_csv(path, dtype=str).fillna("")
    key = mdf.columns[0]
    meta, written = {}, {}
    for r in mdf.to_dict("records"):
        if not str(r[key]).strip():
            continue
        k = _sheet_key(r[key])
        meta[k] = sheet_columns({c: v for c, v in r.items() if c != key})
        written[k] = str(r[key]).strip()
    inc = next((c for c in mdf.columns[1:] if str(c).strip().lower() == "include"), None)
    inc = f"sheet_{inc}" if inc in OWN_COLUMNS else inc
    return meta, written, inc, list(sheet_columns({c: "" for c in mdf.columns[1:]}))


def _imwrite(path: Path, img: np.ndarray) -> None:
    """cv2.imwrite cannot write to a path with non-ASCII characters on Windows: encode, then write the bytes."""
    import cv2

    ok, buf = cv2.imencode(Path(path).suffix or ".png", img)
    if not ok:
        raise OSError(f"could not encode {Path(path).name}")
    buf.tofile(str(path))


def _imread(path: Path) -> np.ndarray | None:
    """cv2.imread for any path (also non-ASCII); None if unreadable."""
    import cv2

    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def _video_id(video: Path) -> dict:
    """What a cached background / scene start was made from: the video's file name and size."""
    try:
        size = Path(video).stat().st_size
    except OSError:
        size = None
    return {"video": Path(video).name, "video_size": size}


def _cache_matches(stored: dict | None, video: Path, piece: dict | None = None) -> bool:
    """A cache made from this video? Caches from before the video was recorded with them (no 'video'
    entry) are trusted as before, so earlier results do not change. piece: the first piece of a joined video whose
    pieces were deleted (joined_since): a cache made from it still counts, for the same reason."""
    if not stored or "video" not in stored:
        return True
    mine = {k: stored.get(k) for k in ("video", "video_size")}
    return mine == _video_id(video) or (piece is not None and mine["video_size"] == piece["size"]
                                        and str(mine["video"]).lower() == piece["name"])


def group_trials(files: list[Path], clashes: list | None = None) -> list[tuple[str, list[Path]]]:
    """Group prediction files into trials. GoPro splits long recordings into chapters
    (GH01xxxx, GH02xxxx, ... = parts 1, 2, ... of recording xxxx); these are joined in
    chapter order into one trial named e.g. 'GH2105'. Other files are one trial each.

    Two files with the same name and chapter (e.g. tad1 from two folders, or GH010045 from two
    GoPro cards) are different recordings, never chapters of one: they become separate trials
    named '<name>_<folder name>' (made unique). `clashes`, if given, receives (name, [new names])
    for each such case so the caller can say so."""
    groups: dict[str, list[tuple[int, Path]]] = {}
    order: list[str] = []
    for f in files:
        stem = trial_name(f)
        m = GOPRO.match(stem)
        key, chap = (f"{m.group(1).upper()}{m.group(3)}", int(m.group(2))) if m else (stem, 0)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append((chap, f))
    taken = set(order)
    out: list[tuple[str, list[Path]]] = []
    for k in order:
        items = sorted(groups[k], key=lambda x: x[0])
        chaps = [c for c, _ in items]
        if len(set(chaps)) == len(chaps):
            out.append((k, [f for _, f in items]))
            continue
        # the same chapter twice: split by folder (chapters within one folder still join)
        by_dir: dict[str, list[tuple[int, Path]]] = {}
        for c, f in items:
            by_dir.setdefault(str(Path(f).parent), []).append((c, f))
        parts: list[tuple[str, list[Path]]] = []
        for d, its in by_dir.items():
            cs = [c for c, _ in its]
            sets = [[f for _, f in its]] if len(set(cs)) == len(cs) else [[f] for _, f in its]
            for fs in sets:
                base = f"{k}_{Path(d).name or 'files'}"
                name, n = base, 2
                while name in taken:
                    name, n = f"{base}_{n}", n + 1
                taken.add(name)
                parts.append((name, fs))
        out += parts
        if clashes is not None:
            clashes.append((k, [n for n, _ in parts]))
    return out


_CAMERA_NAME = re.compile(r"(G[HXLP])(\d{4})", re.I)  # a GoPro recording joined by group_trials: GH2165


def _tracked_test(pred: Path, video: str) -> str | None:
    """'LvD' / 'GvL' as noted in the tracking folder's tests.json for this video, or None."""
    from .assays import ASSAYS

    try:
        tests = json.loads((pred.parent / "tests.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    test = tests.get(str(video)) or tests.get(str(Path(video)))
    return ASSAYS[test].short if test in ASSAYS else None


def names_from_folders(trials: list[tuple[str, list[Path]]], log=None) -> tuple[list[tuple[str, list[Path]]], dict]:
    """GoPro recordings analyzed straight from the camera's chapter files are named for the camera (GH2165).
    When the folder the videos came from is named for its tadpoles, as the lab names session folders
    ('LabA-IVF_537-540_GvL_12-18-24', or 'LabA-IVF_533-#_GvL_12-18-24' with the last number open), each trial is
    named for its tadpole as the Join tool names joined recordings (joining.guess_names): LabAIVF_537_GvL_12-18-24
    and so on, the numbers following the camera's recording numbers of all the recordings in that folder (one
    missing from the folder leaves its number out). So the results database reads the group, test and date from
    the name (in earlier versions such tadpoles went in under the camera's names).
    The name is kept in each tracking file's <pred>.source.json ('trial'), so a later analysis keeps it when the
    videos have moved; a folder that is no longer there, or whose name gives no tadpole numbers, leaves the camera
    names. Returns (trials, {new name: camera name})."""
    from .joining import guess_names, tadpoles_in
    from .runs import SOURCE_SUFFIX

    def source(p: Path) -> tuple[Path, dict]:
        f = Path(str(p) + SOURCE_SUFFIX)
        try:
            return f, json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return f, {}

    new: dict[str, str] = {}
    shown: dict[tuple[Path, str], str | None] = {}  # the test each video shows, where the tracking noted it
    by_folder: dict[Path, list[str]] = {}
    for name, parts in trials:
        if not _CAMERA_NAME.fullmatch(name):
            continue
        _, src = source(parts[0])
        if src.get("trial"):
            new[name] = str(src["trial"])
        elif src.get("path"):
            by_folder.setdefault(Path(src["path"]).parent, []).append(name)
            shown[Path(src["path"]).parent, name.upper()] = _tracked_test(parts[0], src["path"])
    for folder, names in by_folder.items():
        tadpoles, open_end = tadpoles_in(folder.name)
        if not tadpoles or not folder.is_dir():
            continue
        pieces: dict[str, int] = {}  # every GoPro recording in the folder (tracked or not): its number of pieces
        for f in folder.iterdir():
            m = GOPRO.match(trial_name(f)) if f.suffix.lower() in (".mp4", ".mov") else None
            if m:
                key = f"{m.group(1).upper()}{m.group(3)}"
                pieces[key] = pieces.get(key, 0) + 1
        if not set(n.upper() for n in names) <= set(pieces):
            continue
        whole = {k for k, n in pieces.items() if n > 1 or max(pieces.values()) == 1}
        # (a single piece among recordings of several is one that was broken off and keeps the camera's name, unless
        # the folder names just as many tadpoles as there are recordings: then only its other piece is missing)
        if not open_end and len(pieces) == len(tadpoles):
            whole = set(pieces)
        recs = [type("Rec", (), {"key": k}) for k in sorted(whole, key=lambda k: (k[:2], int(k[2:])))]
        guessed, warning = guess_names(folder.name, recs, [shown.get((folder, r.key)) for r in recs])
        named = dict(zip([r.key for r in recs], guessed))
        for n in names:
            if n.upper() in named:
                new[n] = named[n.upper()]
        if warning and log is not None:
            log(f"Trial names from the folder '{folder.name}': {warning}")
    taken = {n for n, _ in trials}
    out, renamed = [], {}
    for name, parts in trials:
        to = new.get(name)
        if not to or to == name or to in taken or to in renamed:
            out.append((name, parts))
            continue
        renamed[to] = name
        out.append((to, parts))
        for p in parts:  # remember the name with the tracking
            f, src = source(p)
            if src and src.get("trial") != to:
                try:
                    f.write_text(json.dumps({**src, "trial": to}, indent=1), encoding="utf-8")
                except OSError:
                    pass
    if renamed and log is not None:
        log(f"{_n(len(renamed), 'trial')} named for their tadpole from the video folder's name: "
            + ", ".join(f"{c} -> {t}" for t, c in list(renamed.items())[:4]) + (", ..." if len(renamed) > 4 else ""))
    return out, renamed


def _crop(pose: PoseData, params: AnalysisParams, t0: float = 0.0) -> tuple[PoseData, int]:
    """Cut the analysis window [t0 + start_s, t0 + end_s] (t0 = scene start if aligned).

    cleaning.window_by_timestamps and the video's frame timestamps known (pose.frame_times, one per
    frame): the window is the frames whose video time lies in it (to the nearest frame, so with a
    steady frame rate the same frames as frame / fps). Videos that drop frames otherwise end the window late (~16:01). Else frame = time x fps."""
    fps = params.fps or pose.fps
    if not fps or (params.start_s == 0 and params.end_s is None and t0 == 0):
        return pose, 0
    ft = pose.frame_times
    if params.cleaning.window_by_timestamps and ft is not None and len(ft) == pose.n_frames and len(ft):
        half = 0.5 / fps  # the frame nearest the time, as round() does below
        s = int(np.searchsorted(ft, t0 + params.start_s - half, side="left"))
        e = pose.n_frames if params.end_s is None else \
            int(np.searchsorted(ft, t0 + params.end_s - half, side="left"))
        return pose.sliced(s, e), s
    s = int(round((t0 + params.start_s) * fps))
    e = pose.n_frames if params.end_s is None else min(pose.n_frames, int(round((t0 + params.end_s) * fps)))
    return pose.sliced(s, e), s


def window_length_s(pose: PoseData, params: AnalysisParams, fps: float) -> float:
    """How much video time the (cut) window covers: frames / fps, or, when the window was cut by the
    video's timestamps (cleaning.window_by_timestamps), last minus first timestamp plus one frame, so a
    video that drops frames (fewer frames for the same 15 min) does not look as if it ended early."""
    ft = pose.frame_times
    if params.cleaning.window_by_timestamps and ft is not None and len(ft) == pose.n_frames and len(ft):
        return float(ft[-1] - ft[0]) + 1.0 / fps
    return pose.n_frames / fps


def _with_fill(cp, head: np.ndarray, body: np.ndarray, filled: np.ndarray, params: AnalysisParams):
    """The cleaned track with frames filled from the video (video_fill.fill_unseen): head and gut points there,
    the position from them as nodes.position says (the fill has no eyes or tail), not interpolated."""
    import dataclasses

    mode = params.nodes.position
    p = head if mode == "head" else body if mode == "body" else (head + body) / 2
    pos = cp.position.copy()
    pos[filled] = p[filled]
    interp = cp.interpolated.copy()
    interp[filled] = False
    return dataclasses.replace(cp, head=head, body=body, position=pos, interpolated=interp, video_fill=filled)


def _without_frames(pose: PoseData, mask: np.ndarray, second: np.ndarray | None = None) -> PoseData:
    """The same pose with the frames in `mask` empty (not detected), except the frames in `second`, which take
    the frame's second detection (tracked with two per frame; lookalike.second_detection)."""
    pts, sc = pose.points.copy(), pose.scores.copy()
    pts[mask] = np.nan
    sc[mask] = np.nan
    inst = None if pose.instance_scores is None else np.where(mask, np.nan, pose.instance_scores)
    if second is not None and second.any() and pose.alt_points is not None:
        pts[second], sc[second] = pose.alt_points[second], pose.alt_scores[second]
        if inst is not None and pose.alt_instance_scores is not None:
            inst[second] = pose.alt_instance_scores[second]
    return PoseData(pts, sc, pose.node_names, pose.fps, pose.video_path, pose.frame_shape, pose.source,
                    pose.n_candidates_max, inst, pose.model, pose.frame_times)


def analyze_pose(pose: PoseData, layout: ArenaLayout, params: AnalysisParams, name: str = "trial",
                 out_dir: str | Path | None = None, bg: np.ndarray | None = None,
                 metadata: dict | None = None, make_plots: bool = True,
                 extra_warnings: list[str] | None = None, scene_start_s: float = 0.0,
                 decisions: list[dict] | None = None, video_frames=None,
                 before_writing=None, froze_at_s: float | None = None,
                 not_filmed: list[tuple[int, int]] | None = None) -> TrialResult:
    """decisions: a person's calls on uncertain stretches (review.read_review), applied over
    the automatic zones before anything is counted. video_frames: video frame index -> grey image
    (lookalike.frame_reader), for the video check of spots the track sat on (cleaning.check_spots_in_video).
    before_writing(res, out_dir or None): called once the results are complete and before the trial's own files
    are written, so what it adds to res.metrics / res.checks / res.warnings is in all of them (the scene check,
    _scene_check: in earlier versions it ran after the files were written, and the trial's own summary.csv, warnings
    and report page missed it). froze_at_s: the video time (s) at which the camera's picture froze (frozen.py); the
    pose ends there."""
    from .review import apply_decisions, uncertain_times

    warnings = list(extra_warnings or [])
    if params.arena_diameter_mm and not layout.arena.diameter_mm:
        import copy

        layout = copy.deepcopy(layout)  # do not change the caller's layout (it may be shared by trials)
        layout.arena.diameter_mm = params.arena_diameter_mm
    elif params.arena_diameter_mm and layout.arena.diameter_mm and \
            abs(params.arena_diameter_mm - layout.arena.diameter_mm) > 0.01 * layout.arena.diameter_mm:
        # the layout's value is used (results made so far depend on it); say that the two differ
        warnings.append(f"The dish diameter given for this analysis ({params.arena_diameter_mm:g} mm) differs from "
                        f"the one saved in the dish layout ({layout.arena.diameter_mm:g} mm). The layout's "
                        f"{layout.arena.diameter_mm:g} mm was used for every distance in mm; if it is wrong, correct "
                        "diameter_mm in the layout file (.arena.yaml) and analyze again.")
    hz_set = params.zones.hidden_zone
    if hz_set is False or (isinstance(hz_set, str) and hz_set.strip().lower() in HIDDEN_ZONE_OFF):
        # 'hidden_zone: none' (or off / no / false) = explicitly no hidden zone: the tadpole can be seen
        # everywhere, and the light/dark default below does not apply. Kept as 'none' (no zone has that
        # name, so nothing is hidden) so the trial's saved params.yaml says the same.
        import copy

        params = copy.deepcopy(params)
        params.zones.hidden_zone = "none"
    elif (not hz_set and params.zones.hidden_zone_auto
            and set(layout.zone_names) == {"light", "dark"} and layout.roi_zone() == "light"):
        # the light/dark test (a light ROI on a dark dish) without a hidden zone (e.g. `tadpole analyze`
        # without -c) would score time out of sight over the dark as 'not seen' and give a meaningless PI.
        # (Equal light and dark halves have no ROI and no PI: left as they are.)
        import copy

        params = copy.deepcopy(params)
        params.zones.hidden_zone = "dark"
        warnings.append("The settings used name no hidden zone, so the dark was taken as the zone where the tadpole "
                        "cannot be seen, unless the video shows it there. That is right for the lab's light/dark test: "
                        "nothing to do. The lab protocol in the app sets it by itself (zones.hidden_zone).")
    t0 = scene_start_s if params.align_to_scene_start else 0.0
    n_video = pose.n_frames
    pose, offset = _crop(pose, params, t0)
    # the camera hung for some seconds and came back (video_health.not_filmed): what it wrote there is one old picture,
    # so nothing in it is a sighting, a rest or a time in the dark
    gone = np.zeros(pose.n_frames, bool)
    for a, b in not_filmed or []:
        gone[max(0, a - offset):max(0, b - offset)] = True
    if gone.any():
        import dataclasses

        def empty(a):
            return None if a is None else np.where(gone.reshape(-1, *[1] * (a.ndim - 1)), np.nan, a)

        pose = dataclasses.replace(pose, **{k: empty(getattr(pose, k)) for k in (
            "points", "scores", "instance_scores", "alt_points", "alt_scores", "alt_instance_scores")})
    fps_w = params.fps or pose.fps
    if fps_w and pose.n_frames < fps_w:  # e.g. a recording stopped by accident
        long, start = n_video / fps_w, t0 + params.start_s
        if froze_at_s is not None:
            raise ValueError(f"the camera's picture froze at {int(long // 60)}:{int(long % 60):02d}, before the trial "
                             f"starts at {int(start // 60)}:{int(start % 60):02d}: this test was not filmed")
        raise ValueError(f"the video is only {int(long // 60)}:{int(long % 60):02d} long, and the trial starts at "
                         f"{int(start // 60)}:{int(start % 60):02d}")
    short_s = 0.0
    if fps_w and params.end_s is not None:
        want_s = params.end_s - params.start_s
        got_s = window_length_s(pose, params, fps_w)
        if got_s < want_s - 2.0 / fps_w:
            short_s = want_s - got_s
            end_at = t0 + params.start_s + got_s
            warnings.append(f"The {'live picture' if froze_at_s is not None else 'video'} ends at "
                            f"{int(end_at // 60)}:{end_at % 60:04.1f}, so only {got_s:.1f} s of the "
                            f"requested {want_s:.0f} s window ({t0 + params.start_s:.0f}-{t0 + params.end_s:.0f} s) "
                            f"could be analyzed. The PI and the other shares are out of {got_s:.1f} s; for a PI out of "
                            f"{want_s:.0f} s divide the seconds in the ROI by {want_s:.0f}.")
    if froze_at_s is not None:
        warnings.append(f"THE CAMERA'S PICTURE FROZE at {_clock(int(froze_at_s))}: from there on the video shows one still "
                        "image, although the sound runs on. What the tadpole did after that was not filmed, so the trial "
                        "ends there, and it is left out of group comparisons (type exclude = no in the results database "
                        "to use it anyway).")
    ppm = layout.arena.px_per_mm
    # tracked with two per frame: the stronger detection outside the dish, the second inside it -> the second
    pose, inside_swap = second_inside_dish(pose, params, layout.arena, fallback_bl=params.cleaning.
                                           nominal_body_length_mm * ppm if ppm else float("nan"))
    if inside_swap.any():
        warnings.append(f"In {inside_swap.sum() / (params.fps or pose.fps):.1f} s the model was surer of something beside "
                        "the dish than of the tadpole inside it: the one inside was used "
                        "(cleaning.second_inside_dish).")
    cp = clean_pose(pose, params, fallback_bl=params.cleaning.nominal_body_length_mm * ppm if ppm else float("nan"),
                    arena=layout.arena)
    df = compute_kinematics(cp, layout, params)
    stuck_dropped_s = 0.0
    df_held = None  # frames where a look-alike held the track (cleaning.drop_stuck_spots)
    held_spots: list[dict] = []
    # marks written into the layout by hand after a check on the video (look_alikes): never the tadpole
    from .review import hand_marked_spots

    spots = hand_marked_spots(df, getattr(layout, "look_alikes", None))
    if params.cleaning.drop_stuck_spots:
        # a look-alike that held the track at one spot (review.stuck_spots): those frames are "not seen", and the
        # pose is cleaned and measured again without them
        from .review import stuck_spots

        # the raw tail end and detection confidence (not the cleaned columns): a real tadpole resting at a held
        # spot moves its tail, a mark does not (review.STUCK_LIVE_*)
        tail_name = next((n for n in params.nodes.tail if pose.has(n)), None)
        df.attrs["raw_tail_xy"] = pose.node(tail_name) if tail_name else None
        df.attrs["raw_instance_score"] = pose.instance_scores
        spots = stuck_spots(df) + spots
        df.attrs.pop("raw_tail_xy", None)
        df.attrs.pop("raw_instance_score", None)
    video_checked: list[dict] = []
    if params.cleaning.check_spots_in_video and video_frames is not None:
        # a spot that looks the same in the video while the tadpole swims elsewhere is a mark, shadow or glare
        # (lookalike.py); found before the gap rules, so it cannot anchor "rested unseen" or bridged time
        from .lookalike import video_look_alikes

        taken = np.logical_or.reduce([s["mask"] for s in spots]) if spots else None
        try:
            spots = spots + video_look_alikes(df, video_frames, offset, bg, taken, log=video_checked)
        except Exception as exc:  # noqa: BLE001 - never stops an analysis
            warnings.append(f"The video check for look-alikes (cleaning.check_spots_in_video) could not be done: {exc}")
        for s in video_checked:
            if s.get("possible"):
                warnings.append(
                    f"POSSIBLE LOOK-ALIKE: the track sat at one spot ({s['x']:.0f}, {s['y']:.0f} px) for {s['seconds']:.0f} s "
                    "and that spot is in the video's background picture, but the tadpole was never seen swimming "
                    "elsewhere to compare with. A mark there and a tadpole lying still for most of the video look the "
                    "same to this check: look at the video, and if it is a mark add it to the layout's look_alikes.")
    island_checked: list[dict] = []
    if params.cleaning.check_islands_in_video and video_frames is not None:
        # a burst of detections out of nowhere that does not move and where the video shows no tadpole
        # (lookalike.island_look_alikes): a mark picked up while the tadpole was out of sight; before the gap rules
        from .lookalike import island_look_alikes

        taken = np.logical_or.reduce([s["mask"] for s in spots]) if spots else None
        try:
            spots = spots + island_look_alikes(df, video_frames, offset, taken, log=island_checked)
        except Exception as exc:  # noqa: BLE001 - never stops an analysis
            warnings.append("The video check of bursts of detections out of nowhere (cleaning.check_islands_in_video) "
                            f"could not be done: {exc}")
    small_checked: list[dict] = []
    if params.cleaning.drop_small_lookalikes:
        # a piece of the track far smaller than the tadpole, reached and left by a jump it could not swim, that
        # stays put at low confidence (lookalike.small_look_alikes: e.g. drifting water bubbles); needs no video
        from .lookalike import head_points as _raw_heads, small_look_alikes

        taken = np.logical_or.reduce([s["mask"] for s in spots]) if spots else None
        raw_now = _raw_heads(pose.points, pose.scores, pose.node_names, params.nodes.head,
                             params.nodes.head_fallback, params.cleaning.min_point_score)
        spots = spots + small_look_alikes(df, params, raw_now, taken, log=small_checked)
    second_s = 0.0
    two_detections = pose.alt_points is not None
    leftover_s = shown_s = 0.0
    if spots and params.cleaning.drop_lookalike_leftovers:
        # the look-alike's frames were found from the smoothed head: add the short runs at their ends whose raw
        # detection sits on the same spot, unless the video shows the tadpole there (lookalike.add_raw_leftovers);
        # and every short run on a spot (< 1 s, never looked at before) is looked at once in the video: where the
        # real tadpole is there, it swam past its mark and the run is the tadpole (lookalike.keep_seen_short_runs)
        from .lookalike import SpotLooks, add_raw_leftovers, head_points, keep_seen_short_runs

        raw_head = head_points(pose.points, pose.scores, pose.node_names, params.nodes.head,
                               params.nodes.head_fallback, params.cleaning.min_point_score)
        looks = SpotLooks(spots, df, video_frames, offset, pose.instance_scores, params.cleaning.min_run_score)
        leftover_s = add_raw_leftovers(spots, raw_head, float(df.attrs.get("body_length_px", np.nan)), cp.fps,
                                       looks)
        shown_s = keep_seen_short_runs(spots, df, looks)
    jump_checked: list[dict] = []
    if params.cleaning.drop_jump_bursts:
        # a still burst of 0.5 s or less the track jumps to faster than a tadpole swims and does not come back from
        # to where it left (lookalike.jump_look_alikes: marks in the rim, equipment, bubbles); needs no video. After
        # the leftovers, so the short runs at the ends of a look-alike's stretches stay that look-alike's; its
        # frames are not extended by leftovers (the rule is exact)
        from .lookalike import head_points as _raw_heads, jump_look_alikes

        taken = np.logical_or.reduce([s["mask"] for s in spots]) if spots else None
        raw_now = _raw_heads(pose.points, pose.scores, pose.node_names, params.nodes.head,
                             params.nodes.head_fallback, params.cleaning.min_point_score)
        spots = spots + jump_look_alikes(df, params, raw_now, taken, log=jump_checked)
    for s in spots:
        s.pop("_check", None)  # the video look of the spot: not kept with the results
    if spots:
        held = np.logical_or.reduce([s["mask"] for s in spots])
        # tracked with two detections per frame: where the second is away from every look-alike, it is the tadpole.
        # Not for islands: there the tadpole is out of sight, so the second detection is no better than the first
        from .lookalike import second_detection
        # a burst the track jumped to: the tadpole may well be seen elsewhere, as the second detection
        marks = [s for s in spots if not s.get("island")]
        held_marks = np.logical_or.reduce([s["mask"] for s in marks]) if marks else np.zeros_like(held)
        held_jumps = [s["mask"] for s in spots if s.get("jumped")]
        second = second_detection(pose, np.logical_or.reduce([held_marks, *held_jumps]), spots, float(df.attrs.get("body_length_px", np.nan)),
                                  params.nodes.head, params.nodes.head_fallback, params.cleaning.min_point_score)
        second_s = float(second.sum() / cp.fps)
        stuck_dropped_s = float((held_marks & ~second).sum() / cp.fps)
        # islands too: a mark is picked up only while the model cannot see the tadpole, in light/dark = in the dark
        df_held = held & ~second
        held_spots = spots
        pose = _without_frames(pose, held, second)
        cp = clean_pose(pose, params, fallback_bl=params.cleaning.nominal_body_length_mm * ppm if ppm
                        else float("nan"), arena=layout.arena)
        df = compute_kinematics(cp, layout, params)
        if marks:
            took = (f" For {second_s:.0f} s of them the frame's second detection (tracked with two per frame), away "
                    "from the look-alike, was used instead." if second_s else "")
            warnings.append(f"Something that looks like a tadpole (a mark, glare) held the track at "
                            f"{len(marks)} spot{'s' if len(marks) != 1 else ''} for {stuck_dropped_s + second_s:.0f} "
                            f"s in all ({'; '.join(', '.join(s['reasons']) for s in marks)}): those frames were "
                            "treated as not seen (cleaning.drop_stuck_spots, or look_alikes in the layout), so the "
                            f"time out of sight is inferred as usual.{took}")
        jumped = [s for s in spots if s.get("jumped")]
        if jumped:
            n_b = sum(s["returns"] for s in jumped)
            warnings.append(f"{n_b} time{'s' if n_b != 1 else ''} ({sum(s['seconds'] for s in jumped):.2f} s in all) the track "
                            "jumped for a moment to something that does not move, faster than a tadpole swims: a mark, "
                            "not the tadpole. Those moments were treated as not seen; each is listed in the times to "
                            "check (cleaning.drop_jump_bursts).")
        smalls = [s for s in spots if s.get("small")]
        if smalls:
            sm_s = sum(int(s["mask"].sum()) for s in smalls) / cp.fps
            warnings.append(f"{len(smalls)} time{'s' if len(smalls) != 1 else ''} ({sm_s:.1f} s in all) the track jumped to "
                            "something far smaller than the tadpole that does not move: a speck or bubbles. That time "
                            "was treated as not seen; each stretch is listed in the times to check "
                            "(cleaning.drop_small_lookalikes: eye distance and length under 0.6x the tadpole's own).")
        islands = [s for s in spots if s.get("island") and not s.get("small") and not s.get("jumped")]
        if islands:
            n_isl = sum(s["returns"] for s in islands)
            isl_s = sum(int(s["mask"].sum()) for s in islands) / cp.fps
            warnings.append(f"{n_isl} time{'s' if n_isl != 1 else ''} ({isl_s:.2f} s in all, at {len(islands)} "
                            f"place{'s' if len(islands) != 1 else ''}) the model marked a tadpole out of nowhere that was "
                            "none: it did not move, and the video there looks the same as when the tadpole is elsewhere. "
                            "That time was treated as not seen; each stretch is listed in the times to check "
                            "(cleaning.check_islands_in_video).")
    # unseen stretches filled from the video (video_fill.py, cleaning.fill_from_video): the tadpole's dark shape
    # against the empty dish, followed from the sightings at both ends; not where an area cannot be seen into
    fill_info: dict = {}
    fill_log: list[dict] = []
    hz_fill = params.zones.hidden_zone
    if (params.cleaning.fill_from_video and video_frames is not None
            and not (hz_fill and hz_fill in layout.zone_names)):
        from .video_fill import fill_unseen

        shape = pose.frame_shape or (tuple(bg.shape[:2]) if bg is not None else None)
        try:
            if shape is not None:
                hf, bf, filled, fill_info = fill_unseen(
                    cp.head, cp.body, cp.position, cp.raw_valid & ~cp.interpolated, video_frames, offset,
                    layout.arena, shape, cp.body_length_px, cp.fps, params.cleaning.max_speed_bl_s,
                    params.cleaning.fill_max_s, log=fill_log,
                    smooth_window=int(round(params.cleaning.smooth_window_s * cp.fps)),
                    max_outside_bl=params.cleaning.max_outside_dish_bl or 1.0)
                if (filled & gone).any():
                    fill_info["filled_s"] -= float((filled & gone).sum() / cp.fps)
                    filled = filled & ~gone
                if filled.any():
                    cp = _with_fill(cp, hf, bf, filled, params)
                    df = compute_kinematics(cp, layout, params)
                    left = fill_info["looked_s"] - fill_info["filled_s"]
                    warnings.append(
                        f"{fill_info['filled_s']:.1f} s of unseen frames were filled from the video "
                        f"({sum(r['filled_s'] > 0 for r in fill_log)} stretch{'es' if sum(r['filled_s'] > 0 for r in fill_log) != 1 else ''}): the tadpole's dark shape against "
                        "the empty dish, followed from the sightings at both ends (cleaning.fill_from_video; on this "
                        f"video's seen frames the head put this way lay {fill_info['head_err_bl_median']:.2f} BL from "
                        "the model's, median)."
                        + (f" {left:.1f} s of the {fill_info['looked_s']:.1f} s looked at stayed unseen (the two "
                           "directions did not meet)." if left >= 0.05 else ""))
        except Exception as exc:  # noqa: BLE001 - never stops an analysis
            warnings.append(f"Filling unseen stretches from the video (cleaning.fill_from_video) could not be done: {exc}")
    df.attrs["stuck_dropped_s"] = stuck_dropped_s
    df.attrs["lookalike_leftover_s"] = leftover_s  # added: the leftovers at the ends of a look-alike's stretches
    df.attrs["lookalike_short_runs_shown_s"] = shown_s  # given back: short runs where the video shows the tadpole
    df.attrs["second_detection_s"] = second_s
    df.attrs["second_inside_dish_s"] = float(inside_swap.sum() / (params.fps or pose.fps))
    df.attrs["two_detections"] = two_detections
    df.attrs["held_spots"] = held_spots  # listed in the times to check as corrected
    # the spots were checked with the raw tail / confidence (a resting tadpole is not a mark): later listings use
    # that result instead of checking again without them
    df.attrs["stuck_checked"] = bool(params.cleaning.drop_stuck_spots)
    vis, vis_info = hidden_zone_visible(df, layout, params)
    if vis:
        # the 'hidden' zone can be seen in this video (e.g. infrared light): analyse it like any zone
        import copy

        hz0 = params.zones.hidden_zone
        params = copy.deepcopy(params)
        params.zones.hidden_zone = None
        warnings.append(
            f"The tadpole was seen over the '{hz0}' area ({vis_info['frac_detections_in_hidden']:.0%} of detections, "
            f"{vis_info['frac_detections_deep_in_hidden']:.0%} deep inside it), so '{hz0}' was analyzed as a visible "
            "zone: nothing is inferred, and all movement measures cover the whole dish (zones.hidden_zone_auto).")
    # the picture's size, for the part of the dish the video cuts off (apply_hidden_zone / cut_off_roi); the
    # background picture is the video's own frame (a layout's stored frame_size is not always width, height)
    df.attrs["frame_wh"] = (bg.shape[1], bg.shape[0]) if bg is not None else None
    df, stay_info = bridge_stayed_put(df, params, layout)
    df, hidden_info = apply_hidden_zone(df, layout, params)
    if hidden_info.get("cut_roi_px2"):
        roi_px2 = layout.area_fractions().get(layout.roi_zone() or "", np.nan) * np.pi * layout.arena.r ** 2
        floor = hidden_info["cut_roi_floor_px2"] / roi_px2
        warnings.append(
            f"The video cuts off part of the ROI where it meets the '{hidden_info['hidden_zone']}' area "
            + (f"({floor:.1%} of the ROI's floor, and the sloping wall beside it), " if floor >= 0.0005 else
               "(the sloping wall beside the ROI's floor), ")
            + f"so the tadpole can cross there unseen: "
            f"{hidden_info['cut_gaps']} gap{'s' if hidden_info['cut_gaps'] != 1 else ''} between the border and that video edge ({hidden_info['cut_s']:.1f} s) "
            f"{'were' if hidden_info['cut_gaps'] != 1 else 'was'} counted as '{hidden_info['hidden_zone']}' (zones.cut_edge_bl).")
    hz = params.zones.hidden_zone
    if df_held is not None and hz and hz in layout.zone_names:
        # light/dark: the mark is only picked up while the real tadpole is out of sight, i.e. in the dark, so the
        # held frames the gap rule left without a zone are counted as the hidden zone too
        z = df["zone"].to_numpy().copy()
        fill = np.asarray(df_held, bool) & (z == "")
        if fill.any():
            z[fill] = hz
            df["zone"] = z
            if "zone_inferred" in df:
                df.loc[fill, "zone_inferred"] = True
            warnings.append(f"{fill.sum() / cp.fps:.1f} s where the look-alike held the track were counted as "
                            f"'{hz}' (out of sight), the rest by the usual gap rule.")
    df, bridge_info = bridge_same_zone_gaps(df, params)
    # unseen between two sightings in the light: did it stay there, or slip into the dark and back? The video tells
    # (light_gaps.py, cleaning.check_light_gaps_in_video)
    gap_log: list[dict] = []
    gap_info: dict = {}
    hz = hidden_info.get("hidden_zone")
    if (params.cleaning.check_light_gaps_in_video and video_frames is not None and hz and hz in layout.zone_names):
        from . import light_gaps

        shape = pose.frame_shape or (tuple(bg.shape[:2]) if bg is not None else None)
        try:
            if shape is not None:
                df, gap_info = light_gaps.decide(df, layout, params, video_frames, offset, shape,
                                                 cut_off=bool(hidden_info.get("cut_roi_px2")), log=gap_log)
        except Exception as exc:  # noqa: BLE001 - never stops an analysis
            warnings.append(f"The video check of unseen time in '{layout.roi_zone()}' "
                            f"(cleaning.check_light_gaps_in_video) could not be done: {exc}")
        if gap_info.get("dark_s") or gap_info.get("light_s") or gap_info.get("wall_s"):
            from .events import runs

            was_lost = ~np.isfinite(df[["zone_pt_x_px", "zone_pt_y_px"]].to_numpy(float)).all(axis=1)
            lost = was_lost & (df["zone"] != hz).to_numpy() & ~df["zone_stayed"].to_numpy(bool)
            hidden_info["hidden_s"] += gap_info["dark_s"] - gap_info["wall_s"]
            hidden_info["failed_s"], hidden_info["failed_gaps"] = float(lost.sum() / cp.fps), len(runs(lost))
            stay_info["stayed_s"] = float(df["zone_stayed"].sum() / cp.fps)
            stay_info["stayed_gaps"] = len(runs(df["zone_stayed"].to_numpy(bool)))
            bridge_info["bridged_s"] = float(df["zone_bridged"].sum() / cp.fps)
            say = [f"{gap_info['dark_s']:.1f} s with the '{layout.roi_zone()}' empty, so counted as '{hz}'"
                   ] if gap_info["dark_s"] else []
            say += [f"{gap_info['light_s']:.1f} s without a zone before with the tadpole in the '{layout.roi_zone()}'"
                    ] if gap_info["light_s"] else []
            if gap_info["wall_s"]:
                warnings.append(f"{_n(gap_info['wall_n'], 'time')} ({gap_info['wall_s']:.1f} s in all) the model lost the "
                                f"tadpole at the wall for a moment, and the video shows it in the '{layout.roi_zone()}' "
                                f"there: counted as '{layout.roi_zone()}', not as a trip into the '{hz}' "
                                "(cleaning.check_light_gaps_in_video).")
        if gap_info.get("dark_s") or gap_info.get("light_s"):
            warnings.append(f"The video was looked at for {gap_info['looked']} stretch{'es' if gap_info['looked'] != 1 else ''} of 1 s or more in which the "
                            f"model lost the tadpole between two sightings in the '{layout.roi_zone()}': "
                            + " and ".join(say) + " (cleaning.check_light_gaps_in_video).")
    df.attrs["light_gaps"] = gap_log
    df.attrs["window_start_s"] = offset / cp.fps  # video time of frame 0 at a steady frame rate
    df.attrs["window_start_frame"] = offset  # the window's first video frame (decisions are stored in video frames)
    ft = pose.frame_times if pose.frame_times is not None and len(pose.frame_times) == len(df) else None
    df.attrs["clock"] = VideoClock(ft, offset / cp.fps, cp.fps)  # video time of each frame, for the event tables
    auto_zone = df["zone"].to_numpy().copy()  # the computer's call, before any person's decision
    df, dec_info = apply_decisions(df, decisions, layout, params)
    if gone.any():
        if "zone_inferred" in df and hidden_info.get("hidden_s"):
            hidden_info["hidden_s"] -= float((df["zone_inferred"].to_numpy(bool) & gone).sum() / cp.fps)
        df.loc[gone, "zone"] = ""
        for c in ("zone_inferred", "zone_bridged", "zone_stayed", "zone_by_person"):
            if c in df:
                df.loc[gone, c] = False
    df["not_filmed"] = gone
    df = annotate_events(df, params)
    # resting unseen (lookalike.rest_unseen, cleaning.check_rest_in_video): the video shows the tadpole still lying
    # where it was last seen at rest; those frames are still (speed 0) in the movement shares and rates (summarize)
    rest = np.zeros(len(df), bool)
    rest_tab = pd.DataFrame()
    hz = hidden_info.get("hidden_zone")
    hz = hz if hz and hz in layout.zone_names else None
    if params.cleaning.check_rest_in_video and video_frames is not None:
        from .lookalike import rest_unseen

        zone_now = df["zone"].to_numpy().astype(str)
        left_out = ((df["zone_by_person"].to_numpy(bool) & (zone_now == ""))
                    if "zone_by_person" in df else np.zeros(len(df), bool))
        # Time in the hidden zone (the dark of the light/dark test, apply_hidden_zone) is never resting: the movement
        # measures there describe the visible area only. Found on the video: the spot where the tadpole
        # was last seen can lie on the stimulus border, and the tadpole just past it in the dark still darkens the
        # spot's square.
        if hz:
            left_out = left_out | (zone_now == hz)
        left_out = left_out | gone
        try:
            rest, rest_tab = rest_unseen(df, video_frames, offset, skip=left_out)
        except Exception as e:  # noqa: BLE001 - the check must never stop an analysis
            warnings.append(f"The video check of resting unseen (cleaning.check_rest_in_video) did not run: {e}")
    df["rest_unseen"] = rest
    rest_zone = np.zeros(len(df), bool)
    if rest.any():
        df.loc[rest, "stalled"] = True
        df.loc[rest, "swimming"] = False
        # it lies where it was last seen: near the wall if it was (before, the time near the wall was a
        # share of the time seen only)
        seen_ = df["valid"].to_numpy(bool)
        at = pd.Series(np.where(seen_, df["in_edge"].to_numpy(bool).astype(float), np.nan))
        df.loc[rest, "in_edge"] = at.ffill().bfill().to_numpy()[rest] > 0.5
        if params.cleaning.rest_gives_zone and "zone" in df:
            # a rest the analysis had left out of the PI (no zone) takes the zone of the spot where the tadpole lies
            from .lookalike import rest_zones

            z, rest_zone = rest_zones(df["zone"].to_numpy(), df["valid"].to_numpy(bool), rest, hz)
            df["zone"] = z
    df["zone_rest"] = rest_zone
    bouts = swim_episode_table(df, params)
    stalls = stall_table(df)
    head_turns = head_turn_table(df, params)
    visits = visit_table(df)
    zone_names = layout.zone_names
    areas = layout.area_fractions() if zone_names else None
    from . import morphology as morph

    for col, v in morph.shape_columns(df, params).items():  # odd body shape per frame
        df[col] = v.to_numpy()
    m = summarize(df, bouts, stalls, visits, zone_names, params, cp.qc, areas, head_turns)
    # body length and eye distance in mm with the Wide lens bend taken out; not measured (nominal BL) = blank
    frame_shape = pose.frame_shape or (tuple(bg.shape[:2]) if bg is not None else None)
    m.update(morph.body_size(cp.size_points, cp.body_length_px, cp.qc.get("body_length_note"), layout.arena, params,
                             frame_shape))
    m["qc_frac_shape_odd"] = morph.frac_shape_odd(df)
    approaches = border_approach_table(df, layout, params) if zone_names else pd.DataFrame()
    roi_visits = roi_visit_table(df, layout, params, approaches) if zone_names else pd.DataFrame()
    if zone_names:
        m.update(roi_metrics(df, visits, layout, params, roi_visits, approaches))
    bins = time_bins(df, bouts, zone_names, params, areas, roi_visits, approaches,
                     layout.roi_zone() if zone_names else None)
    from .extra_metrics import extra_metrics

    m.update(extra_metrics(df, layout, bins,
                           hidden=bool(hidden_info["hidden_zone"]) and hidden_info["hidden_zone"] in zone_names))
    m["qc_zone_gaps_bridged_s"] = bridge_info["bridged_s"]
    m["qc_resting_unseen_s"] = stay_info["stayed_s"]
    m["qc_resting_unseen_gaps"] = stay_info["stayed_gaps"]
    flick = None
    if cp.qc.get("flicker_spot_frac", 0) > 0:
        flick = {"x": float(cp.qc.get("flicker_spot_x", np.nan)), "y": float(cp.qc.get("flicker_spot_y", np.nan)),
                 "dropped": bool(cp.qc.get("flicker_spot_dropped", False))}
    checks = uncertain_times(df, layout, params, auto_zone, flick) if zone_names else pd.DataFrame()
    m["n_times_to_check"] = int(len(checks))
    from .review import seconds_listed, stuck_spots

    m["seconds_to_check"] = seconds_listed(checks, df.attrs["fps"])

    held_now = df.attrs.get("held_spots") or []  # found and corrected (cleaning.drop_stuck_spots)
    # a look-alike holding the track at one spot (listed in the times to check)
    spots = held_now if df.attrs.get("stuck_checked") else stuck_spots(df)
    m["qc_stuck_spot_s"] = round(float(sum(s["seconds"] for s in spots)), 1)
    m["qc_stuck_frames_dropped_s"] = round(float(df.attrs.get("stuck_dropped_s", 0.0)), 1)
    # the video check of spots (lookalike.py): how many spots were checked, and seconds found to be a look-alike
    m["qc_layout_problem"] = layout.problem  # what looks wrong about the dish outline / zones ("" = nothing)
    m["qc_video_spots_checked"] = len(video_checked)
    m["qc_video_lookalike_s"] = round(float(sum(s["seconds"] for s in video_checked if s["look_alike"])), 1)
    # the video check of bursts out of nowhere (islands): how many were checked, dropped, and their seconds
    m["qc_islands_checked"] = len(island_checked)
    m["qc_island_lookalikes"] = int(sum(bool(s["look_alike"]) for s in island_checked))
    m["qc_island_lookalike_s"] = round(float(sum(s["seconds"] for s in island_checked if s["look_alike"])), 2)
    # short bursts the track jumped to (lookalike.jump_look_alikes): how many checked, dropped, and their seconds
    m["qc_jump_bursts_checked"] = len(jump_checked)
    m["qc_jump_bursts_dropped"] = int(sum(bool(s["look_alike"]) for s in jump_checked))
    m["qc_jump_burst_s"] = round(float(sum(s["seconds"] for s in jump_checked if s["look_alike"])), 2)
    # pieces of the track far too small to be the tadpole (lookalike.small_look_alikes): how many, and their seconds
    m["qc_small_lookalikes"] = int(sum(bool(s["look_alike"]) for s in small_checked))
    m["qc_small_lookalike_s"] = round(float(sum(s["seconds"] for s in small_checked if s["look_alike"])), 2)
    # tracked with two detections per frame: seconds of look-alike frames that took the second one (the tadpole)
    m["qc_second_detection_s"] = round(float(df.attrs.get("second_detection_s", 0.0)), 1)
    # the second detection used where the stronger lay outside the dish (preprocess.second_inside_dish)
    m["qc_second_inside_dish_s"] = round(float(df.attrs.get("second_inside_dish_s", 0.0)), 1)
    # unseen stretches filled from the video (video_fill.py): seconds filled, stretches, seconds looked at but not
    # filled, and how far the head put from the video lay from the model's on this video's seen frames
    m["qc_video_fill_s"] = round(float(fill_info.get("filled_s", 0.0)), 2)
    m["qc_video_fill_stretches"] = int(sum(r.get("filled_s", 0) > 0 for r in fill_log))
    m["qc_video_fill_unfilled_s"] = round(float(fill_info.get("looked_s", 0.0) - fill_info.get("filled_s", 0.0)), 2)
    m["qc_video_fill_head_err_bl"] = (round(float(fill_info["head_err_bl_median"]), 3)
                                      if "head_err_bl_median" in fill_info else np.nan)
    if out_dir is not None and video_checked:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(video_checked).round(3).to_csv(Path(out_dir) / f"{name}.video_spot_check.csv", index=False)
    # unseen time between two sightings in the light, looked at in the video (light_gaps.py)
    m["qc_light_gaps_checked"] = int(gap_info.get("looked", 0))
    m["qc_light_gaps_dark_s"] = round(float(gap_info.get("dark_s", 0.0)), 2)
    m["qc_light_gaps_light_s"] = round(float(gap_info.get("light_s", 0.0)), 2)
    m["qc_light_gaps_undecided"] = int(gap_info.get("undecided", 0))
    m["qc_wall_gaps_checked"] = int(gap_info.get("wall_looked", 0))
    m["qc_wall_gaps_light_s"] = round(float(gap_info.get("wall_s", 0.0)), 2)
    if out_dir is not None:
        p = Path(out_dir) / f"{name}.light_gaps.csv"
        if gap_log:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            gl = pd.DataFrame(gap_log)
            gl.insert(0, "video_frame", offset + gl["from"])
            gl.rename(columns={"from": "window_frame", "to": "window_frame_end"}).round(3).to_csv(p, index=False)
        else:
            p.unlink(missing_ok=True)
    m["qc_rest_stretches_checked"] = len(rest_tab)
    m["rest_zone_s"] = round(float(rest_zone.sum() / df.attrs["fps"]), 2)  # rest seconds given a zone (PI)
    if out_dir is not None:
        p = Path(out_dir) / f"{name}.rest_check.csv"
        if len(rest_tab):
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            rt = rest_tab.copy()
            rt.insert(0, "video_s", rt["start_s"] + offset / cp.fps)  # where the stretch starts in the video
            rt.round(3).to_csv(p, index=False)
        else:
            p.unlink(missing_ok=True)  # none this time: an earlier analysis's table must not stay behind
    if out_dir is not None and island_checked:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        isl = pd.DataFrame(island_checked)
        isl.insert(0, "video_frame", offset + isl["start"])  # the burst's first frame (decisions use video frames)
        isl = isl.rename(columns={"start": "window_frame"})
        isl.round(3).to_csv(Path(out_dir) / f"{name}.island_check.csv", index=False)
    if out_dir is not None:
        p = Path(out_dir) / f"{name}.video_fill.csv"
        if fill_log:  # every unseen stretch looked at in the video, and how much of it was filled
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            fl = pd.DataFrame(fill_log)
            fl.insert(0, "video_frame", offset + fl["from"])
            fl.rename(columns={"from": "window_frame", "to": "window_frame_end"}).round(3).to_csv(p, index=False)
        else:
            p.unlink(missing_ok=True)
    for checked, what in ((small_checked, "small_check"), (jump_checked, "jump_check")):
        if out_dir is None:
            break
        p = Path(out_dir) / f"{name}.{what}.csv"
        if checked:  # every piece with small detections / every short burst jumped to, and whether it was dropped
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            sm = pd.DataFrame(checked)
            sm.insert(0, "video_frame", offset + sm["start"])
            sm.rename(columns={"start": "window_frame"}).round(3).to_csv(p, index=False)
        else:
            p.unlink(missing_ok=True)
    for s in ([] if held_now else spots):
        warnings.append(f"The track sat at one spot ({s['x']:.0f}, {s['y']:.0f} px) for {s['seconds']:.0f} s in all "
                        f"({s['share']:.0%} of the time seen) with {', '.join(s['reasons'])}: probably a mark on the "
                        "dish holding the track, not the tadpole. Check the 'Tracking held on one spot' times: the "
                        "ROI share and swimming bouts may be wrong.")
    m["n_decisions_applied"] = dec_info["n"]
    m["seconds_decided_by_person"] = dec_info["seconds"]
    if dec_info["n"]:
        warnings.append(f"{dec_info['n']} stretch{'es' if dec_info['n'] != 1 else ''} of the video ({dec_info['seconds']:.1f} s) {'were' if dec_info['n'] != 1 else 'was'} decided by a person "
                        f"(times_to_check.xlsx) and used instead of the automatic result.")
    if dec_info["skipped"]:
        warnings.append(f"Not used, because outside the analyzed part of the video: {dec_info['skipped']} "
                        f"decision{'s' if dec_info['skipped'] != 1 else ''} in times_to_check.xlsx.")
    m["window_start_frame"] = offset
    m["window_start_s"] = offset / cp.fps
    # how the 1:00-16:00 window was found: from the video's own frame timestamps, or frame / fps (steady rate
    # assumed: the timestamps could not be read)
    m["qc_window_clock"] = ("video timestamps" if params.cleaning.window_by_timestamps and ft is not None
                            else "frame / fps")
    m["qc_window_short_s"] = short_s
    m["qc_picture_froze_s"] = float(froze_at_s) if froze_at_s is not None else float("nan")
    m["qc_not_filmed_s"] = round(float(gone.sum() / cp.fps), 2)
    if gone.any():
        from .events import runs
        from .frozen import MAX_LOST_S

        holes = runs(gone)
        clock = df.attrs["clock"]
        m["qc_not_filmed_gaps"] = len(holes)
        times = "once" if len(holes) == 1 else f"{len(holes)} times"
        warnings.append(f"The camera hung {times} and wrote one still picture for {m['qc_not_filmed_s']:.1f} s "
                        "in all (from " + ", ".join(_clock(round(clock(a))) for a, _ in holes[:8]) + "): that time was not "
                        "filmed, so it counts in no zone and in no movement measure"
                        + (f". More than {MAX_LOST_S:.0f} s are lost, so the trial is left out of group comparisons (type "
                           "exclude = no in the results database to use it anyway)." if
                           m["qc_not_filmed_s"] > MAX_LOST_S else "."))
    m["scene_start_s"] = scene_start_s
    hidden_on = hidden_info["hidden_zone"] in zone_names if hidden_info["hidden_zone"] else False
    if hidden_on:
        hz = hidden_info["hidden_zone"]
        m["analysis_scope"] = f"visible area only ({hz} zone: occupancy inferred, no movement data)"
        m[f"qc_inferred_{hz}_s"] = hidden_info["hidden_s"]
        m["qc_tracking_failure_s"] = hidden_info["failed_s"]
        m["qc_tracking_failure_gaps"] = hidden_info["failed_gaps"]
        warnings.append(
            f"The tadpole cannot be seen over the '{hz}' area. Time out of sight that starts and ends at the "
            f"ROI border is counted as time in '{hz}' ({hidden_info['hidden_s']:.0f} s). All movement measures "
            f"(speed, swim starts, stalls, wall-hugging, turning) describe the visible ROI only.")
        seen_s = float(df["valid"].sum()) / cp.fps if "valid" in df else 0.0
        m["visible_time_s"] = seen_s
        if seen_s < params.zones.min_visible_s:
            warnings.append(
                f"The tadpole was visible for only {seen_s:.0f} s of the window. Movement measures (speed, swim "
                f"starts, stalls, turning, head movements) rest on too few frames to compare between animals and "
                f"are left blank in the plain report. The time out of sight counts as time in '{hz}': look at the rest "
                f"of the dish in the video, in case the tadpole was missed there.")
        if hidden_info["failed_s"] > 5:
            warnings.append(
                f"The tadpole was lost inside the visible area for {hidden_info['failed_s']:.0f} s "
                f"({hidden_info['failed_gaps']} gap{'s' if hidden_info['failed_gaps'] != 1 else ''} that began or ended "
                "away from the ROI border). That time is left out; if it is long, label more frames from this video.")

    unassigned = m.get("qc_frac_time_unassigned", 0.0)
    if unassigned > params.zones.max_unassigned_frac:
        warnings.append(
            f"The PI is UNCERTAIN: for {unassigned:.0%} of the trial it is not known where the tadpole was (it was "
            f"lost where it should be visible). The PI ({m.get('roi_frac_time', np.nan):.2f}) leaves that time "
            f"out; the true value lies between {m.get('roi_frac_time_min', np.nan):.2f} "
            f"and {m.get('roi_frac_time_max', np.nan):.2f}. Check the video, and label frames from it to "
            "improve the model.")
    off = cp.qc.get("frac_detections_outside_dish", 0.0)
    if off > 0.01:
        warnings.append(
            f"{off:.0%} of detections lay more than {params.cleaning.max_outside_dish_bl:g} body length{'' if params.cleaning.max_outside_dish_bl == 1 else 's'} outside the "
            "dish (an object or printed mark beside the dish, glare on the rim, or the tadpole's mirror image in the "
            "wall) and were left out. If the dish outline in the arena picture is wrong, fix the layout.")
    if stay_info["stayed_s"] > 10:
        warnings.append(
            f"For {stay_info['stayed_s']:.0f} s ({stay_info['stayed_gaps']} gap{'s' if stay_info['stayed_gaps'] != 1 else ''}) the "
            "tadpole was lost and then found at the same spot, facing the same way: counted as resting there unseen "
            "(longer ones are listed in times_to_check.xlsx).")
    dropped = cp.qc.get("frac_detections_dropped_low_confidence", 0.0)
    if dropped > 0.05:
        warnings.append(
            f"{dropped:.0%} of detections were dropped as low-confidence look-alikes (whole runs with median "
            f"confidence < {params.cleaning.min_run_score}), e.g. a mark or bubble on the dish. Check the "
            "trajectory picture; if the real tadpole was dropped, lower cleaning.min_run_score (continuous "
            f"confident stretches of at least {params.cleaning.keep_confident_s:g} s are already kept).")
    fsf = cp.qc.get("flicker_spot_frac", 0.0)
    if fsf > 0:
        where = f"({cp.qc.get('flicker_spot_x')}, {cp.qc.get('flicker_spot_y')})"
        if cp.qc.get("flicker_spot_dropped"):
            warnings.append(f"{fsf:.0%} of the detections flickered on and off at one fixed spot {where}, like a "
                            "mark on the dish that the model sometimes takes for a tadpole. They were left out "
                            "(cleaning.drop_flicker_spots).")
        else:
            warnings.append(f"POSSIBLE LOOK-ALIKE: {fsf:.0%} of the detections flicker on and off at one fixed spot "
                            f"{where} with low confidence, like a mark on the dish that the model sometimes takes "
                            "for a tadpole, while the real tadpole may be elsewhere (e.g. hidden in the dark). "
                            "Look at the trajectory picture and the video. If it is a mark, set "
                            "cleaning.drop_flicker_spots: true in the settings and analyze again.")
    if not np.isfinite(cp.position).all(axis=1).any():
        warnings.append("No confident detection of the tadpole in the analysis window."
                        + (f" It is counted as time in '{hidden_info['hidden_zone']}': look at the light part of the "
                           "video, in case the tadpole was missed there."
                           if hidden_on else ""))

    fps = cp.fps
    if fps < 45:
        warnings.append(
            f"The video has {fps:.0f} frames per second: a tail beating faster than {fps / 2:.0f} times a second looks "
            "slower in it, so the tail beat frequency can read too low (at 60 frames per second these tadpoles beat "
            "their tail 9-12 times a second while swimming). The PI, times, distances and speeds do not depend on it.")
    if m.get("qc_frac_frames_tracked", 1) < 0.9 and not hidden_on:
        warnings.append(f"The tadpole was found in only {m['qc_frac_frames_tracked']:.0%} of the frames. Look at the "
                        "video where it was lost (often in low contrast, e.g. over the dark) and label frames from there "
                        "to improve the model.")
    if two_detections:
        warnings.append("The tracking keeps the two best tadpole-like shapes of each frame (-n 2). The stronger one is "
                        "used; the second only where the stronger one is a look-alike or lies outside the dish. "
                        "Nothing to do.")
    elif cp.qc.get("max_instances_in_frame", 1) > 1:
        warnings.append("In some frames the model marked more than one tadpole; the one it was surest of was used.")
    if not zone_names:
        warnings.append("No stimulus zones defined: preference metrics were skipped.")
    if not layout.arena.px_per_mm:
        warnings.append("The dish diameter is not known, so distances are in body lengths (BL), not in mm. Enter the "
                        "dish's inside diameter and analyze again (arena_diameter_mm).")
    noise = m.get("qc_head_dir_noise_deg", np.nan)
    if np.isfinite(noise) and noise > params.head.turn_min_deg / 4:
        warnings.append(
            f"Head direction jitters by ~{noise:.0f} deg while the tadpole is still (eye points imprecise or the "
            f"eyes only {m.get('median_eye_sep_bl', np.nan) * cp.body_length_px:.0f} px apart). Head-turn and "
            f"head-scan counts (>= {params.head.turn_min_deg:.0f} deg) are unreliable; label the eye centers more "
            "precisely or film at a higher resolution.")
    if cp.qc.get("eye_label_convention") == "mirrored":
        warnings.append("Eye labels look mirrored (named by image side rather than the animal's side). "
                        "Head-yaw still works; left/right turn naming does not depend on eyes.")

    m["tracking_model"] = pose.model  # which model made the predictions (batches may mix models per test)
    m["qc_frac_detections_in_hidden_zone"] = vis_info["frac_detections_in_hidden"]
    m["qc_hidden_zone_seen"] = bool(vis)
    # how the preference showed in swimming: ROI quarter vs three control quarters (needs both sides
    # of the ROI visible; never lets a trial fail)
    pref = None
    if zone_names and not hidden_on:
        try:
            from .preference import analyze_preference

            pref = analyze_preference(df, layout)
            if pref:
                m.update({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in pref["metrics"].items()})
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"The swimming-preference analysis (ROI vs control quarters) could not be done: {exc}")
            pref = None

    # the test this dish shows, and the measures it does not make (assays.py): left out, not shown as 0
    from .assays import detect, drop_not_measured, scope_note

    assay = detect(zone_names)
    hidden_zone = hidden_info["hidden_zone"] if hidden_on else None
    drop_not_measured(m, assay, hidden_zone)
    m["detected_test"] = assay.short if assay else ""
    scope = scope_note(assay, hidden_zone) if zone_names else ""
    res = TrialResult(name, m, df, bouts, stalls, visits, bins, layout, warnings, checks=checks, preference=pref)
    out = Path(out_dir) if out_dir is not None else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        res.out_dir = out
    if before_writing is not None:
        before_writing(res, out)
        checks = res.checks  # m and warnings are res.metrics / res.warnings themselves
    if out is not None:
        df.drop(columns="bend_smooth_deg", errors="ignore").to_csv(out / f"{name}.frames.csv", index=False)
        bouts.to_csv(out / f"{name}.swim_episodes.csv", index=False)  # was NAME.bouts.csv in earlier versions
        stalls.to_csv(out / f"{name}.stalls.csv", index=False)
        head_turns.to_csv(out / f"{name}.head_turns.csv", index=False)
        visits.to_csv(out / f"{name}.visits.csv", index=False)
        # none this time: the table of an earlier analysis of the trial must not stay behind
        if len(roi_visits):
            roi_visits.to_csv(out / f"{name}.roi_visits.csv", index=False)
        else:
            (out / f"{name}.roi_visits.csv").unlink(missing_ok=True)
        if len(approaches.columns):
            approaches.to_csv(out / f"{name}.border_approaches.csv", index=False)
        else:
            (out / f"{name}.border_approaches.csv").unlink(missing_ok=True)
        bins.to_csv(out / f"{name}.timebins.csv", index=False)
        checks.to_csv(out / f"{name}.times_to_check.csv", index=False)
        if pref:
            pref["quarters"].to_csv(out / f"{name}.quarters.csv", index=False)
            pref["visits"].to_csv(out / f"{name}.quarter_visits.csv", index=False)
            pref["crossings"].to_csv(out / f"{name}.crossings.csv", index=False)
            pref["wall"].to_csv(out / f"{name}.edge_approaches_wall.csv", index=False)
        row = {"trial": name, **sheet_columns(metadata), **m}
        row["trial"] = name  # a sheet's own 'trial' column never replaces the real name
        pd.DataFrame([row]).to_csv(out / f"{name}.summary.csv", index=False)
        layout.save(out / f"{name}.arena.yaml")
        params.save(out / f"{name}.params.yaml")
        (out / f"{name}.warnings.json").write_text(json.dumps(warnings, indent=2), encoding="utf-8")
        figs = []
        if make_plots:
            heat: dict = {}  # the heatmap's own check: drawn time = tracked time - time left out (and that named)
            figs = [
                plots.plot_trajectory(df, layout, out / f"{name}.trajectory.png", bg),
                plots.plot_heatmap(df, layout, out / f"{name}.heatmap.png", info=heat),
                plots.plot_timeline(df, layout, out / f"{name}.timeline.png"),
                plots.plot_time_course(bins, out / f"{name}.timecourse.png", roi=layout.roi_zone() if zone_names else None,
                                       t0=offset / cp.fps, bl_mm=m.get("mm_per_bl"), hidden=bool(hidden_on)),
                plots.plot_distributions(df, bouts, stalls, out / f"{name}.distributions.png"),
            ]
            if pref:
                try:
                    from .preference import plot_preference

                    figs.append(plot_preference(pref, out / f"{name}.preference.png"))
                except Exception as exc:  # noqa: BLE001
                    warnings.append(f"The swimming-preference figure could not be drawn: {exc}")
            if heat.get("problems"):
                warnings.extend(heat["problems"])
                (out / f"{name}.warnings.json").write_text(json.dumps(warnings, indent=2), encoding="utf-8")
        from .results_book import key_table

        key, helptext = key_table(pd.DataFrame([{"trial": name, "status": "ok", **m}]))
        main = [(h, key.iloc[0][h], helptext.get(h, "")) for h in key.columns[1:]]
        prof = ""
        try:  # how this tadpole shows its preference, against the control tadpoles in the database
            from .database import _test_of
            from .prefprofile import trial_block

            row = {**(metadata or {}), **m}
            prof = trial_block(row, _test_of(pd.Series(row)), xlsx=out / f"{name}.profile.xlsx")
        except Exception:  # noqa: BLE001 - never stops an analysis
            prof = ""
        write_report(out / f"{name}.report.html", f"Tadpole behavior report: {name}", m, figs, warnings,
                     metadata, main=main, checks=checks, scope=scope, extra_html=prof)
    return res


def missing_pieces(parts: list[Path]) -> str | None:
    """A recording the camera split into pieces (GH012181, GH022181, ...) of which one is not here: said, because the
    trial would otherwise be cut short or its times shifted without a word."""
    m = [GOPRO.match(trial_name(p)) for p in parts]
    if not m or not all(m):
        return None
    have = sorted(int(x.group(2)) for x in m)
    lost = sorted(set(range(1, max(have) + 1)) - set(have))
    if not lost:
        return None
    what = ", ".join(f"{m[0].group(1).upper()}{k:02d}{m[0].group(3)}" for k in lost)
    return (f"PIECE MISSING: the camera split this recording, and {what} {'is' if len(lost) == 1 else 'are'} not among the videos analyzed. "
            + ("The times count from the first piece that is here, so the analysis window is wrong. " if 1 in lost else
               "Everything after it is placed too early. ")
            + "Join all pieces ('Join video pieces'), then analyze the joined video.")


def _frame_times(parts: list[PoseData], vids: list[Path | None], fps: float | None) -> np.ndarray | None:
    """Video time of every frame of the joined parts, from the videos' own timestamps; a later
    chapter continues where the one before ended. None (steady frame rate assumed) unless every
    part's video is found and has exactly as many frames as were tracked."""
    from .io import frame_times

    if not fps:
        return None
    out, start = [], 0.0
    for pp, v in zip(parts, vids):
        t = frame_times(v) if v is not None else None
        if t is None or len(t) != pp.n_frames:
            return None
        out.append(t + start)
        start = float(out[-1][-1]) + 1.0 / fps
    return np.concatenate(out)


def analyze_trial(predictions: str | Path | list, video: str | Path | None = None, layout: str | Path | None = None,
                  params: AnalysisParams | None = None, out_dir: str | Path | None = None,
                  name: str | None = None, layouts_dir: str | Path | None = None,
                  video_dir: str | Path | None = None, metadata: dict | None = None,
                  make_plots: bool = True, arena_from: str | Path | None = None,
                  decisions: list[dict] | None = None) -> TrialResult:
    """Analyse one trial. `predictions` may be a list of files (consecutive chapters of one
    recording); they are joined in the given order. The first chapter's video is used for the
    dish/zone layout, background and slate detection. `decisions`: a person's calls on
    uncertain stretches (see review.py)."""
    from .io import concat_pose

    params = params or AnalysisParams()
    parts = [Path(p) for p in predictions] if isinstance(predictions, (list, tuple)) else [Path(predictions)]
    pred_path = parts[0]
    name = name or (group_trials(parts)[0][0] if len(parts) > 1 else trial_name(pred_path))
    loaded = [load_predictions(p) for p in parts]
    warnings: list[str] = []
    lost = missing_pieces(parts)
    if lost:
        warnings.append(lost)
    whole, piece = (None, None) if video else joined_since(loaded, video_dir)
    if whole is not None:  # tracked piece by piece, the pieces deleted since: the joined video is the trial's video
        from .videofind import joined_from

        loaded = [pp if pp.stored_frames else pp.padded(joined_from(pp.video_path)["n_frames"]) for pp in loaded]
        loaded = [concat_pose(loaded)]
        vids: list[Path | None] = [whole]
    else:
        vids = [find_video(pp, video if k == 0 else None, video_dir, pp.stored_frames or pp.n_frames)
                for k, pp in enumerate(loaded)]
        for k, (pp, v) in enumerate(zip(loaded, vids)):
            if v is not None and not pp.stored_frames:  # its length is not in the .slp: from the video
                from .videofind import _frame_count

                loaded[k] = pp.padded(_frame_count(v))
    pose = concat_pose(loaded)
    vid = vids[0]
    if vid is not None and (pose.fps is None):
        from .io import probe_video

        pose.fps, pose.frame_shape = probe_video(vid)
    pose.frame_times = _frame_times(loaded, vids, pose.fps)
    out = Path(out_dir) if out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        # where each part's video is (the 'Check unsure times' window shows pictures from it)
        from .videofind import remember

        notes = []
        for pp, v in zip(loaded, vids):
            if v is not None:  # its content, to find it again wherever it is moved to
                remember(v, n_frames=int(pp.n_frames), fresh=True)
            notes.append({"path": str(v) if v else str(pp.video_path or ""), "n_frames": int(pp.n_frames),
                          "fps": float(pp.fps or pose.fps or 0) or None})
        (out / f"{name}.videos.json").write_text(json.dumps(notes, indent=1), encoding="utf-8")

    bg = None
    if vid is not None:
        # cached per trial name; <name>.background.json says which video (name, size) it was made from,
        # so a different video under the same trial name gets its own background
        bg_cache = out / f"{name}.background.png" if out else None
        bg_meta = out / f"{name}.background.json" if out else None
        if bg_cache is not None and bg_cache.exists():
            stored = None
            if bg_meta.exists():
                try:
                    stored = json.loads(bg_meta.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    stored = {"video": None}  # unreadable: make it again
            if _cache_matches(stored, vid, piece):
                bg = _imread(bg_cache)
        if bg is None:
            bg = compute_background(vid)
            if bg_cache is not None:
                _imwrite(bg_cache, bg)
        if bg_meta is not None and bg_cache.exists():
            try:
                bg_meta.write_text(json.dumps(_video_id(vid)), encoding="utf-8")
            except OSError:
                pass

    win = find_window(name, pred_path, layouts_dir, vid)
    if win is not None:  # this trial's own window replaces the run's (e.g. a tadpole put into the dish late)
        import dataclasses

        w_start, w_end, why = read_window(win)
        params = dataclasses.replace(params, start_s=w_start, end_s=w_end, align_to_scene_start=False)
        warnings.append(f"Analyzed video {_clock(w_start)} to {_clock(w_end)}: this trial's own window "
                        f"({win.name})" + (f": {why}" if why else "") + ".")

    scene_start = 0.0
    if params.align_to_scene_start:
        if vid is None or bg is None:
            warnings.append("The video was not found, so the moment the dish appears in it is not known: the times "
                            "count from the first frame. Give the videos folder and analyze again "
                            "(align_to_scene_start).")
        else:
            cache = out / f"{name}.scene_start.json" if out else None
            stored = None
            if cache is not None and cache.exists():
                try:
                    stored = json.loads(cache.read_text())
                except (OSError, ValueError):
                    stored = None
            if stored is not None and "scene_start_s" in stored and _cache_matches(stored, vid, piece):
                scene_start = float(stored["scene_start_s"])
            else:
                from .arena import detect_scene_start

                scene_start, _ = detect_scene_start(vid, bg)
            if cache is not None:
                cache.write_text(json.dumps({"scene_start_s": scene_start, **_video_id(vid)}))

    layout_path = Path(layout) if layout else find_layout(name, pred_path, layouts_dir)
    if layout_path is None and vid is not None:  # saved next to the video (e.g. by the app's step 4)
        for cand in (vid.with_name(f"{vid.stem}.arena.yaml"), vid.with_name(f"{name}.arena.yaml")):
            if cand.exists():
                layout_path = cand
                break
    if layout_path is not None:
        lay = ArenaLayout.load(layout_path)
        why = layout_mismatch(lay, bg, params) if bg is not None else None
        if why:
            warnings.append(f"CHECK THE DISH OUTLINE: the saved layout ({layout_path.name}) does not fit this video: "
                            f"{why}. Look at the dish picture; if it is wrong, set the zones for this video again.")
            lay.problem = why
        if out and bg is not None:
            # the layout this analysis used: in earlier versions only auto-detected layouts were drawn, so a
            # trial re-run with a layout file kept an older picture
            render_layout(bg, lay, out / f"{name}.arena.png")
    elif bg is not None:
        if arena_from:
            arena = ArenaLayout.load(arena_from).arena
            arena.diameter_mm = arena.diameter_mm or params.arena_diameter_mm
            lay = auto_zones(bg, arena)
        else:  # dish + zones, checked and refitted if implausible (params.arena_check)
            lay = detect_layout(bg, params.arena_diameter_mm, **({} if params.arena_check else {"roi_frac": None}))
        warnings.append(f"The dish and its zones were found automatically ({lay.notes}). Look at {name}.arena.png; "
                        f"if they are wrong, set them by hand (Expert tools, 'Arena & zones') and analyze again.")
        if out:
            render_layout(bg, lay, out / f"{name}.arena.png")
    else:
        raise FileNotFoundError(
            f"No arena layout for {name} and the video was not found. Pass --video or --layout."
        )
    if len(parts) > 1:
        warnings.append(f"Joined {len(parts)} chapters: " + " + ".join(p.name for p in parts))
    frames = None
    cl = params.cleaning
    if any((cl.check_spots_in_video, cl.check_islands_in_video, cl.check_rest_in_video, cl.fill_from_video,
            cl.check_light_gaps_in_video, cl.drop_lookalike_leftovers)) and all(v is not None and Path(v).exists() for v in vids):
        # the parts' videos, for the steps that look at the video itself (lookalike.py, video_fill.py, light_gaps.py)
        from .lookalike import frame_reader

        frames = frame_reader([(v, int(pp.n_frames)) for v, pp in zip(vids, loaded)])
    froze_at_s, holes, looked = None, [], None
    if ((cl.check_frozen_picture or params.scene_check) and pose.fps
            and all(v is not None and Path(v).exists() for v in vids)):
        read = frames or _reader(vids, loaded)
        looked = _look_at_video(pose, vids, loaded, read, params, scene_start, warnings)
        if cl.check_frozen_picture:
            froze_at_s, holes = _froze_at(pose, looked, read, params, scene_start, warnings)
        if froze_at_s is not None:
            pose = pose.sliced(0, _frame_at(pose, froze_at_s))
    scene = params.scene_check and looked is not None and bg is not None
    sizes = params.morphology.video_sizes and vid is not None and bg is not None and len(loaded) == 1
    if len(loaded) > 1 and vid is not None and params.morphology.video_sizes:
        warnings.append("Analyzed from the camera's pieces: the body length to the tail fin tip is measured in joined "
                        "videos only ('Join video pieces', then analyze the joined video).")

    # the camera sank in its mount or the dish slid: the track and every picture read from the video are moved back to
    # where the dish outline was drawn (video_health.camera_path)
    path = None
    if cl.follow_camera and looked is not None and bg is not None:
        path = _camera_path(looked, lay, bg, warnings)
    filmed = pose
    if path is not None:
        from .video_health import steady_reader

        pose = _moved_back(pose, looked.frame, path)
        frames = steady_reader(frames, looked.frame, path) if frames is not None else None

    def before_writing(r: TrialResult, o: Path | None) -> None:
        if scene:
            _video_checks(r, looked, bg, path)
        if sizes:
            _video_sizes(r, vid, bg, filmed, o, name, params, None if path is None else (looked.frame, path))
    return analyze_pose(pose, lay, params, name, out, bg, metadata, make_plots, warnings, scene_start,
                        decisions=decisions, video_frames=frames, before_writing=before_writing,
                        froze_at_s=froze_at_s, not_filmed=holes)


def _reader(vids: list, loaded: list):
    from .lookalike import frame_reader

    return frame_reader([(v, int(pp.n_frames)) for v, pp in zip(vids, loaded)])


def _frame_at(pose: PoseData, t: float) -> int:
    """The first frame at video time t (s) or later."""
    ft = pose.frame_times
    if ft is not None and len(ft) == pose.n_frames and len(ft):
        return int(np.searchsorted(ft, t - 1e-6, side="left"))
    return int(round(t * pose.fps))


def _window_frames(pose: PoseData, params: AnalysisParams, scene_start: float) -> tuple[int, int]:
    """The first and the last frame of the part analyzed (1:00-16:00), in the video's frames."""
    t0 = scene_start if params.align_to_scene_start else 0.0
    last = pose.n_frames - 1
    if params.end_s is not None:
        last = min(last, _frame_at(pose, params.end_s + t0))
    return min(_frame_at(pose, params.start_s + t0), last), last


def _look_at_video(pose: PoseData, vids: list, loaded: list, read, params: AnalysisParams, scene_start: float,
                   warnings: list[str]):
    """One picture per second of the part analyzed (video_health.Pictures), or None. Never fails the analysis."""
    from .video_health import pictures

    try:
        first, last = _window_frames(pose, params, scene_start)
        found = pictures([(v, int(pp.n_frames)) for v, pp in zip(vids, loaded)], first, last, read, pose.fps)
        if found is not None:
            return found
        why = "its pictures could not be read"
    except Exception as exc:  # noqa: BLE001 - the video cannot be read: the analysis goes on without the checks
        why = str(exc)
    warnings.append(f"THE VIDEO ITSELF COULD NOT BE CHECKED (a stuck picture, a moved dish, a changed light): {why}. "
                    "Look through the video once.")
    return None


def _froze_at(pose: PoseData, looked, read, params: AnalysisParams, scene_start: float,
              warnings: list[str]) -> tuple[float | None, list[tuple[int, int]]]:
    """(the video time (s) at which the picture froze for good, or None; the stretches in which it only hung and came
    back, as frames [first, end) of the video). Never fails the analysis."""
    from .frozen import froze_at
    from .video_health import not_filmed

    try:
        first, last = _window_frames(pose, params, scene_start)
        if looked is None:  # one frame every 30 s, from the start of the video: only a long freeze is found
            found = froze_at(read, 0, last, pose.fps)
            gone = [] if found is None else [(found[0], found[1] + 1, last - found[1] < 5 * pose.fps)]
        else:
            gone = not_filmed(looked, read, last, pose.fps)
            if gone and gone[-1][2] and gone[-1][0] <= first:  # stuck before the trial began: since when?
                found = froze_at(read, 0, last, pose.fps)
                gone[-1] = (found[0] if found else gone[-1][0], *gone[-1][1:])
    except Exception as exc:  # noqa: BLE001 - the video cannot be read: the analysis goes on without this check
        warnings.append(f"Whether the camera's picture froze (cleaning.check_frozen_picture) could not be checked: {exc}")
        return None, []
    holes = [(a, b) for a, b, end in gone if not end]
    since = next((a for a, _, end in gone if end), None)
    if since is None:
        return None, holes
    ft = pose.frame_times
    return float(ft[since]) if ft is not None and len(ft) == pose.n_frames else since / pose.fps, holes


def _video_sizes(res: TrialResult, vid: Path, bg: np.ndarray, pose: PoseData, out: Path | None, name: str,
                 params: AnalysisParams, moved: tuple[np.ndarray, np.ndarray] | None = None) -> None:
    """Body length to the tail fin tip, measured on enhanced close-ups of the video (size_video.py), with the
    frames measured kept in NAME.size_video.csv: a later analysis whose track has not moved at those frames reuses
    them instead of reading the video again. Never fails the analysis."""
    from . import size_video as sv
    from .morphology import lens_k, undistorted_px_per_mm

    m = res.metrics
    m.update(sv.trial_values(None))
    try:
        bl = float(m.get("body_length_px") or np.nan)
        if not np.isfinite(bl) or "nominal" in str(m.get("qc_body_length_note") or ""):
            return  # the tadpole (almost) never seen: no size
        from .database import recommended_models

        rec = recommended_models().get(str(m.get("detected_test") or ""))
        if rec and m.get("tracking_model") and m["tracking_model"] != rec:
            # tracked with another model than the one in use for this test (a comparison folder): not measured,
            # the video is read for the model in use only
            m["qc_size_video_note"] = f"not measured: tracked with {m['tracking_model']}, {rec} is in use"
            return
        df = res.frames
        if moved is not None:  # the video is read here as it was filmed: positions as filmed, too
            i = np.arange(len(df)) + int(df.attrs.get("window_start_frame", 0))
            df = df.copy()
            for k, side in enumerate(("_x_px", "_y_px")):
                step = np.interp(i, moved[0], moved[1][:, k])
                for c in [c for c in df.columns if c.endswith(side) or c == side[1:]]:
                    df[c] = df[c] + step
        shape = pose.frame_shape or tuple(bg.shape[:2])
        k = lens_k(params.morphology.lens_k, shape)
        ppm = undistorted_px_per_mm(res.layout.arena, k, shape)
        cache = out / f"{name}.size_video.csv" if out else None
        rows = sv.cached(cache, df, ppm=ppm, k=k, frame_shape=shape) if cache is not None else None
        if rows is None:
            roles, names = params.nodes, pose.node_names
            eyes = None
            if roles.left_eye in names and roles.right_eye in names:
                eyes = pose.points[:, [names.index(roles.left_eye), names.index(roles.right_eye)], :]
            rows = sv.measure_frames(vid, bg, res.layout, df, int(df.attrs.get("window_start_frame", 0)), bl, k,
                                     shape, ppm, eyes)
            if cache is not None:
                rows.to_csv(cache, index=False)
        m.update(sv.trial_values(rows))
    except Exception as e:  # noqa: BLE001 - an extra measure
        res.warnings.append(f"Body length on the video could not be measured ({e}).")


def _n(n: int, what: str) -> str:
    """1 trial, 2 trials."""
    return f"{n} {what}{'s' * (n != 1)}"


def _camera_path(looked, layout: ArenaLayout, bg: np.ndarray, warnings: list[str]) -> np.ndarray | None:
    from .video_health import camera_path

    try:
        skip = np.zeros(len(looked.frame), bool)
        for a, b in looked.stuck():
            skip[a:b + 1] = True
        return camera_path(looked, layout, bg, skip)
    except Exception as exc:  # noqa: BLE001 - the analysis goes on with the outline standing still, as before
        warnings.append(f"Whether the camera moved (cleaning.follow_camera) could not be measured: {exc}")
        return None


def _moved_back(pose: PoseData, at: np.ndarray, path: np.ndarray) -> PoseData:
    """The pose with the camera's movement (path at the frames `at`, in pixels) taken out."""
    import dataclasses

    i = np.arange(pose.n_frames)
    move = np.column_stack([np.interp(i, at, path[:, k]) for k in (0, 1)])[:, None, :]
    return dataclasses.replace(pose, points=pose.points - move,
                               alt_points=None if pose.alt_points is None else pose.alt_points - move)


def _video_checks(res: TrialResult, looked, bg: np.ndarray, path: np.ndarray | None = None) -> None:
    """The recording and the track against one picture per second of the video, without the model: large changes
    (scene_check.py), the dish or the camera moved, the stimulus changed, and whether the track lies on a tadpole-like
    shape (video_health.py). Adds what it finds to the trial's times to check and to its results; it changes no other
    number and never fails the analysis. Runs before the trial's own files are written (before_writing)."""
    from . import video_health as vh
    from .review import _clock as review_clock  # the workbook's format, e.g. 1:40.3

    m, df = res.metrics, res.frames
    try:
        out = vh.trial_checks(looked, res.layout, df, m, bg, path)
    except Exception as e:  # noqa: BLE001 - extra checks
        res.warnings.append(f"The checks of the video itself could not run ({e}).")
        return
    m.update(out["measures"])
    res.checks = vh.add_to_checks(res.checks, out["rows"], df, review_clock)
    m["n_times_to_check"] = int(len(res.checks))
    res.warnings.extend(out["warnings"])


def collect_inputs(inputs: list[str]) -> list[Path]:
    """Prediction files from folders, files or wildcard patterns. An existing file is used as it is (its
    name may contain [ ], which a pattern would read as wildcards)."""
    import os

    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files += sorted(p.glob("*.slp")) + sorted(p.glob("*.analysis.h5"))
        elif p.is_file():
            files.append(p)
        else:
            files += [Path(f) for f in sorted(glob.glob(item))]
    # NAME.partial.slp = tracking still running or stopped part-way: not a finished trial
    files = [f for f in files if not f.name.lower().endswith(".partial.slp")]

    # X.predictions.slp and its export X.analysis.h5 in one folder are one tracking, not two chapters
    def where(f: Path) -> tuple[str, str]:
        return os.path.normcase(str(f.parent.absolute())), trial_name(f)

    slp = {where(f) for f in files if f.suffix.lower() == ".slp"}
    files = [f for f in files if not (f.suffix.lower() in (".h5", ".hdf5") and where(f) in slp)]
    seen: set[str] = set()  # the same file given twice (a folder and a file in it) counts once
    unique = []
    for f in files:
        k = os.path.normcase(str(f.absolute()))
        if k not in seen:
            seen.add(k)
            unique.append(f)
    return unique


def analyze_batch(inputs: list[str], out_dir: str | Path, params: AnalysisParams | None = None,
                  layouts_dir: str | Path | None = None, layout: str | Path | None = None,
                  video_dir: str | Path | None = None, metadata_csv: str | Path | None = None,
                  make_plots: bool = True, arena_from: str | Path | None = None,
                  log=print, should_stop=None, trial_subdir: str | None = None,
                  only: set[str] | None = None, on_trial=None) -> pd.DataFrame:
    """Analyse many prediction files. A metadata CSV (first column = trial name) adds
    columns such as condition, stage or stimulus side to the combined summary.
    `log(str)` receives progress lines; `should_stop()` is checked between trials. on_trial(name, camera name or
    None, row): called when a trial is begun (row None) and when it is finished (its row of the summary).
    trial_subdir: put each trial's folder in <out_dir>/<trial_subdir>/<trial> (the app's run folders,
    runs.TRIALS) instead of <out_dir>/<trial>.
    only: analyse just these trials (names as in the summary); every other trial keeps its row, minute-by-minute
    rows and times to check from the earlier results in out_dir, as after a stop (e.g. after a check that changes
    only some trials, such as the video check of look-alikes).

    Trial-sheet names match ignoring surrounding spaces and case; the sheet's own 'trial' / 'status'
    columns (if any) are kept as 'sheet_trial' / 'sheet_status'.
    Returns the summary. summary.attrs: 'stopped' (should_stop() ended the batch early), 'n_analysed'
    (trials analysed in this run) and 'n_trials' (trials to analyse). After a stop, the trials not reached
    keep their row (and minute-by-minute and times-to-check rows) from the earlier results in out_dir,
    or get the status 'not analyzed (stopped)'."""
    params = params or AnalysisParams()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tdir = out / trial_subdir if trial_subdir else out
    meta, written, inc_col, info_cols = {}, {}, None, None
    if metadata_csv:
        meta, written, inc_col, info_cols = read_trial_sheet(metadata_csv)
    from .review import REVIEW_FILE, read_review, remember_decisions

    files = collect_inputs(inputs)
    before = _earlier_summary(out)
    if not files:
        log(f"No predictions files (.slp / .analysis.h5) found in: {', '.join(map(str, inputs))}")
        if before is not None and len(before):  # never an empty table over a filled one
            log(f"Nothing was changed: the earlier results of {_n(len(before), 'trial')} in {out} stay as they are.")
            before.attrs.update(stopped=False, n_analysed=0, n_trials=0)
            return before
    prev_review, decisions = read_review(out / REVIEW_FILE, log=log, put_aside=True)
    n_dec = sum(len(v) for v in decisions.values())
    if n_dec:
        log(f"Using {_n(n_dec, 'decision')} you made in {REVIEW_FILE} ({_n(len(decisions), 'trial')}).")
    rows, bins, checks = [], [], []
    clashes: list = []
    trials = group_trials(files, clashes)
    if len(trials) < len(files):
        log(f"{len(files)} files -> {len(trials)} trials (GoPro chapters joined)")
    trials, camera_of = names_from_folders(trials, log=log)
    for key, names in clashes:
        log(f"WARNING: more than one recording gives the trial name '{key}' (same name and chapter, in different "
            f"folders), so they are analyzed as separate trials: {', '.join(names)}. Check that these are the "
            "trials you meant (and use these names in the trial sheet).")
    if meta:
        here = {_sheet_key(n) for n, _ in trials} | {_sheet_key(c) for c in camera_of.values()}
        unmatched = [written[k] for k in meta if k not in here]
        if unmatched:
            log(f"{_n(len(unmatched), 'row')} of the trial sheet {'matches' if len(unmatched) == 1 else 'match'} no trial here: {', '.join(unmatched[:5])}"
                + (", ..." if len(unmatched) > 5 else ""))

    def sheet(name: str) -> dict | None:  # a trial named from its folder still matches a row with its camera name
        return meta.get(_sheet_key(name)) or meta.get(_sheet_key(camera_of.get(name, "")))

    def excluded(name: str) -> bool:
        s = sheet(name)
        return bool(s) and inc_col is not None and \
            str(s.get(inc_col, "yes")).strip().lower() in ("no", "n", "0", "false", "exclude")

    if only is not None:
        only = {next((t for t, c in camera_of.items() if c == n), n) for n in only}  # camera names asked for
        missing = sorted(set(only) - {n for n, _ in trials})
        if missing:
            log(f"{_n(len(missing), 'trial')} asked for {'is' if len(missing) == 1 else 'are'} not here: {', '.join(missing)}")
    n_trials = sum(1 for n, _ in trials if not excluded(n) and (only is None or n in only))
    stopped_at = None
    left_as_before: list[str] = []  # not in `only`: their earlier results are kept
    here_now = {n for n, _ in trials} | set(camera_of.values())  # (an earlier result may still have its camera name)
    lost = [] if before is None else [n for n in before["trial"].astype(str) if n not in here_now]
    if lost and only is not None:
        left_as_before += lost
    elif lost:
        log(f"WARNING: {_n(len(lost), 'trial')} of the earlier results {'has' if len(lost) == 1 else 'have'} no tracking file here any "
            f"more, so {'it is' if len(lost) == 1 else 'they are'} not in the new table: {', '.join(lost[:8])}{', ...' if len(lost) > 8 else ''}")
    for k, (name, parts) in enumerate(trials, 1):
        if should_stop is not None and should_stop():
            log("Stopped by user.")
            stopped_at = k - 1
            break
        if excluded(name):
            log(f"[{k}/{len(trials)}] skip   {name} (include = no in the trial sheet)")
            continue
        if only is not None and name not in only:
            left_as_before.append(name)
            continue
        if on_trial is not None:
            on_trial(name, camera_of.get(name), None)
        try:
            mine = decisions.get(name) or decisions.get(camera_of.get(name, ""))
            res = analyze_trial(parts, layout=layout, params=params, out_dir=tdir / name, name=name,
                                layouts_dir=layouts_dir, video_dir=video_dir, metadata=sheet(name),
                                make_plots=make_plots, arena_from=arena_from, decisions=mine)
            remember_decisions(tdir / name, name, mine)
            row = {"trial": name, "status": "ok", **(sheet(name) or {}), **res.metrics}
            if name in camera_of:
                row["camera_recording"] = camera_of[name]  # the GoPro's name for it (GH2165)
            row.update(trial=name, status="ok")  # never replaced by a column of the same name
            rows.append(row)
            b = res.bins.copy()
            b.insert(0, "trial", name)
            bins.append(b)
            if len(res.checks):
                c = res.checks.copy()
                c.insert(0, "trial", name)
                checks.append(c)
            _remove_quietly(tdir / f"{name}.error.txt")  # an earlier failure's report no longer applies
            pi = res.metrics.get("roi_frac_time", res.metrics.get("preference_index", float("nan")))
            log(f"[{k}/{len(trials)}] ok     {name}" + (f"   (ROI time {pi:.2f})" if pi == pi else ""))
            for w in res.warnings:
                if "fps" not in w:  # the frame-rate note repeats for every trial
                    log(f"           note: {w}")
        except Exception as e:  # keep going; record the failure
            why = str(e) or type(e).__name__
            if isinstance(e, PermissionError) and e.filename:
                why = f"{Path(e.filename).name} is open in another program (Excel?). Close it there and analyze again"
            rows.append({"trial": name, "status": f"error: {why}", **(sheet(name) or {})})
            log(f"[{k}/{len(trials)}] ERROR  {name}: {why}")
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / f"{name}.error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            _remove_quietly(tdir / name / f"{name}.report.html")  # an earlier report would look current
        if on_trial is not None:
            on_trial(name, camera_of.get(name), dict(rows[-1]))
    n_analysed = len(rows)
    if stopped_at is not None:
        rest = [n for n, _ in trials[stopped_at:] if not excluded(n)]
        rows += _not_reached(rest, out, sheet, bins, checks, prev_review, log)
        log(f"Stopped: {n_analysed} of {_n(n_trials, 'trial')} analyzed in this run; the other {len(rest)} keep their "
            "earlier results (or are marked 'not analyzed (stopped)' if there were none).")
    if left_as_before:
        rows += _not_reached(left_as_before, out, sheet, bins, checks, prev_review, log,
                             status="not analyzed (not in the trials asked for)")
        order = {n: i for i, (n, _) in enumerate(trials)}
        rows.sort(key=lambda r: order.get(str(r.get("trial")), len(order)))
        log(f"Analyzed {_n(n_analysed, 'trial')} asked for; the other {len(left_as_before)} keep their earlier results.")
    summary = pd.DataFrame(rows)
    save_table(summary, out / "summary.csv", log)
    allbins = pd.concat(bins) if bins else None
    if allbins is not None:
        save_table(allbins, out / "timebins_all.csv", log)
    write_readable_results(summary, out, allbins, info_cols=info_cols, log=log)
    write_review_file(pd.concat(checks, ignore_index=True) if checks else pd.DataFrame(), out, prev_review, log)
    summary.attrs.update(stopped=stopped_at is not None, n_analysed=n_analysed, n_trials=n_trials)
    return summary


def save_table(df: pd.DataFrame, path: Path, log=print) -> Path:
    """Write a table of the whole folder. When it is open in Excel it is saved next to it as 'NAME (new).csv' and the
    log says so (runs.summary_file reads that one until it can take the other's place): in earlier versions the
    analysis ended with an error there, and its trials were not added to the database."""
    new = path.with_name(f"{path.stem} (new){path.suffix}")
    try:
        df.to_csv(path, index=False)
        _remove_quietly(new)
        return path
    except PermissionError:
        df.to_csv(new, index=False)
        log(f"{path.name} is open in Excel, so the new one was saved as {new.name} in the same folder. Close Excel: "
            "TADPro then puts it in place by itself." if path.stem == "summary" else
            f"{path.name} is open in Excel, so the new one was saved as {new.name} in the same folder.")
        return new


def _remove_quietly(p: Path) -> None:
    try:
        p.unlink(missing_ok=True)
    except OSError:
        pass


def _earlier_summary(out: Path) -> pd.DataFrame | None:
    """The summary.csv that is in the results folder now (None: there is none, or it cannot be read)."""
    from .runs import summary_file

    f = summary_file(out)
    try:
        df = pd.read_csv(f, dtype={"trial": str}, low_memory=False) if f.exists() else None
    except (OSError, ValueError):
        return None
    return df if df is not None and "trial" in df else None


def _not_reached(rest: list[str], out: Path, sheet, bins: list, checks: list, prev_review: pd.DataFrame | None,
                 log=print, status: str = "not analyzed (stopped)") -> list[dict]:
    """Rows for the trials a stopped batch did not reach: each keeps its row from the earlier summary.csv
    in `out` (its minute-by-minute rows are added to `bins` and its times to check to `checks`), or gets
    the status 'not analyzed (stopped)'."""
    from .runs import summary_file

    prev_rows: dict[str, dict] = {}
    if rest and summary_file(out).exists():
        try:
            prev = pd.read_csv(summary_file(out), dtype={"trial": str})
            prev_rows = {str(r["trial"]): r for r in prev.to_dict("records")}
        except Exception as e:  # noqa: BLE001
            log(f"Could not read the earlier summary.csv ({e}).")
    kept = [n for n in rest if n in prev_rows]
    rows = [prev_rows[n] if n in prev_rows else {"trial": n, "status": status, **(sheet(n) or {})}
            for n in rest]
    if kept and (out / "timebins_all.csv").exists():
        try:
            pb = pd.read_csv(out / "timebins_all.csv", dtype={"trial": str})
            pb = pb[pb["trial"].isin(kept)]
            if len(pb):
                bins.append(pb)
        except Exception as e:  # noqa: BLE001
            log(f"Could not read the earlier timebins_all.csv ({e}).")
    if rest and prev_review is not None and len(prev_review) and "trial" in prev_review:
        pr = prev_review[prev_review["trial"].astype(str).isin(rest)].drop(columns=["decision", "note"],
                                                                            errors="ignore")
        if len(pr) and {"video_frame_from", "video_frame_to"} <= set(pr.columns):
            fr = pr[["video_frame_from", "video_frame_to"]].apply(pd.to_numeric, errors="coerce")
            pr = pr[fr.notna().all(axis=1)].copy()
            for c in ("video_frame_from", "video_frame_to"):
                pr[c] = pd.to_numeric(pr[c]).astype(int)
            pr["trial"] = pr["trial"].astype(str)
            if len(pr):
                checks.append(pr)
    return rows


def write_review_file(checks: pd.DataFrame, out: Path, previous: pd.DataFrame | None = None, log=print) -> None:
    """times_to_check.xlsx (all trials' uncertain times + your decisions). Never fails the analysis."""
    from .review import REVIEW_FILE, write_review

    if not len(checks) and (previous is None or not len(previous)):
        return
    if not len(checks):
        checks = pd.DataFrame(columns=["trial", "what", "video_from", "video_to", "seconds", "counted_as", "details",
                                       "kind", "video_frame_from", "video_frame_to"])
    try:
        write_review(checks, out / REVIEW_FILE, previous)
        n_trials = checks["trial"].nunique() if len(checks) else 0
        log(f"{_n(len(checks), 'uncertain time')} in {_n(n_trials, 'trial')} listed in {REVIEW_FILE} - check the long ones "
            "and type your decision there; the next analysis of this folder uses them.")
    except PermissionError:
        alt = out / REVIEW_FILE.replace(".xlsx", " (new).xlsx")
        try:
            write_review(checks, alt, previous)
            log(f"{REVIEW_FILE} is open in Excel, so the new list was saved as {alt.name}. Close Excel, then "
                f"delete the old file and rename the new one (your decisions were carried over into it).")
        except Exception as e:  # noqa: BLE001
            log(f"Could not write {REVIEW_FILE} ({e}).")
    except Exception as e:  # noqa: BLE001
        log(f"Could not write {REVIEW_FILE} ({e}).")


def write_readable_results(summary: pd.DataFrame, out: Path, bins: pd.DataFrame | None = None,
                           info_cols: list[str] | None = None, log=print) -> None:
    """results.xlsx + overview.html (plain-language results). A failure here never fails the analysis."""
    from .results_book import write_overview, write_workbook

    if not len(summary):
        return
    try:
        write_workbook(summary, out / "results.xlsx", bins, info_cols)
    except PermissionError:
        log("Could not update results.xlsx: it is open in Excel. Close it and run the analysis again "
            "(summary.csv and the reports are up to date).")
    except Exception as e:  # noqa: BLE001
        log(f"Could not write results.xlsx ({e}); summary.csv has all the numbers.")
    try:
        write_overview(summary, out, info_cols)
    except Exception as e:  # noqa: BLE001
        log(f"Could not write overview.html ({e}).")
