"""Merge hand-corrected labels with the automatic labels into one training file.

Run with SLEAP's own Python :
    python merge_training_labels.py --corrected my_labels.v010.slp --auto my_labels.auto_v002.slp
                                    --out train_tadpole_v5.slp [--no-auto] [--min-labels 50]
                                    [--previous train_tadpole_v4.slp test_tadpole_v4.slp]
                                    [--training-videos training_videos.csv] [--holdout 6 --holdout-out test.slp]
                                    [--relink relink_videos.csv]

* Only hand-made instances count: a grey pre-placed skeleton that was never double-clicked and
  corrected is NOT used, and a frame where the pre-placed points were deleted (no tadpole) is
  left out.
* Automatic labels fill in the rest (more frames, every camera setup), except on frames that
  were corrected by hand or lie within 0.5 s of one: there the hand label wins.
* Stops with exit code 2 if fewer than --min-labels frames are hand-labelled, so a model is not
  retrained on a project that was only opened. With --previous (the previous model's training and
  test sets) only frames NOT in those count: the project keeps every
  earlier round's frames, so a plain count would always pass.
* Every video used is checked against training_videos.csv, the list of videos whose trials do
  not count when a model is validated. A new video is added to it, with a warning.
* Hand labels are checked (check_instance):
  - left and right eye swapped (seen from above, the tadpole's left eye lies left of the
    gut -> head line) -> swapped back automatically, because a mix of both conventions teaches the
    model to put both eyes in the middle;
  - eyes implausibly far apart or close together, tail mid not between gut and tail end, a point
    off the image -> listed (video, frame) so they can be fixed in SLEAP; kept for training.
* --holdout N keeps about 1 in N hand-labelled frames out of training as test frames, saved to
  --holdout-out (automatic labels within 0.5 s of them are left out too). Which frames is fixed by
  a hash of video name + frame, so the same frames stay unseen in every later round and
  skeleton_error.py can compare old and new models on them fairly.
* --relink relink_videos.csv (old_video, new_video, frame_offset): labels on GoPro chapter files
  move to the joined trial video (frame + offset), for hand and automatic labels alike. The
  test-frame hash still uses the chapter file and frame, so the held-out set does not change.
* Hold-out rule: no frame (hand-labelled or automatic, held out or not) may come from a video of the
  hand-scored validation trials (--validation-trials). Their videos are matched by file name or trial
  name, case-insensitive, before and after relinking. If any does, the videos are listed and the
  script stops with exit code 3 without saving anything.
"""

from __future__ import annotations

import argparse
import csv
import sys
import zlib
from pathlib import Path, PureWindowsPath

import numpy as np
import sleap_io as sio

VALIDATION_TRIALS = [Path(__file__).resolve().parents[2] / "experiments" / "validation_trials.csv"]
EXIT_VALIDATION_VIDEO = 3


def validation_videos(tables) -> dict[str, str]:
    """{lower-case video file name, video stem or trial name: trial} of the hand-scored validation
    trials in these CSV files (columns trial and video). Raises FileNotFoundError for a missing file:
    without the list the hold-out rule cannot be checked."""
    out: dict[str, str] = {}
    for t in tables:
        with open(t, encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                trial = (r.get("trial") or "").strip()
                video = (r.get("video") or "").strip()
                v = PureWindowsPath(video)  # Windows paths, also with forward slashes, on any system
                label = trial or v.stem
                if video:
                    out[v.name.lower()] = label
                    out[v.stem.lower()] = label
                if trial:
                    out[trial.lower()] = label
    return out


def validation_hit(filenames, val: dict[str, str]) -> str | None:
    """The validation trial that any of these video file names (paths) belongs to, or None."""
    for fn in filenames:
        if not fn:
            continue
        p = PureWindowsPath(str(fn))
        for k in (p.name.lower(), p.stem.lower()):
            if k in val:
                return val[k]
    return None


def is_holdout(video_filename: str, frame: int, n: int) -> bool:
    """About 1 in n frames, chosen by a fixed hash of (video name, frame): the same frames stay
    held out in every round, however many frames are added later."""
    return zlib.crc32(f"{Path(video_filename).name.lower()}:{int(frame)}".encode()) % n == 0


def user_frames(labels) -> list:
    return [lf for lf in labels.labeled_frames if lf.user_instances]


def _locate(path):
    """A moved video found again by name under the video roots (tadpole_behavior/videofind.py, loaded on its own:
    SLEAP's python does not have the analysis package), or None."""
    import importlib.util

    f = Path(__file__).resolve().parents[2] / "tadpole_behavior" / "src" / "tadpole_behavior" / "videofind.py"
    try:
        spec = importlib.util.spec_from_file_location("videofind", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.locate_video(path)
    except Exception:  # noqa: BLE001
        return None


def _norm(p: str) -> str:
    return str(Path(p)).lower()


class Relink:
    """Chapter file -> joined video (relink_videos.csv), and back (for the test-frame hash)."""

    def __init__(self, table: str | None):
        self.fwd: dict[str, tuple[str, int]] = {}
        self.rev: dict[str, list[tuple[int, str]]] = {}
        self._videos: dict[str, sio.Video] = {}
        if table:
            with open(table, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    self.fwd[_norm(r["old_video"])] = (r["new_video"], int(r["frame_offset"]))
                    self.rev.setdefault(_norm(r["new_video"]), []).append((int(r["frame_offset"]), r["old_video"]))
            for v in self.rev.values():
                v.sort(reverse=True)

    def __call__(self, video, frame: int):
        """(video, frame) after relinking."""
        hit = self.fwd.get(_norm(video.filename))
        if hit is None:
            return video, frame
        path, off = hit
        if _norm(path) not in self._videos:
            if not Path(path).exists():  # moved since: found again by name under the video roots
                found = _locate(path)
                if found is None:
                    raise FileNotFoundError(f"relink target missing: {path}")
                path = str(found)
            self._videos[_norm(path)] = sio.Video.from_filename(path)
        return self._videos[_norm(path)], frame + off

    def original(self, filename: str, frame: int) -> tuple[str, int]:
        """(chapter file, frame in it) for a frame of a joined video; else unchanged."""
        for off, old in self.rev.get(_norm(filename), []):
            if frame >= off:
                return old, frame - off
        return filename, frame


def check_instance(pts: np.ndarray, names: list[str], shape: tuple[int, int] | None = None):
    """Check one hand-labelled instance. Returns (points, eyes_swapped, problems).

    The tadpole's own left eye, seen from above, lies on the left of the line gut -> head
    (image y points down, so cross(forward, left eye - gut) < 0)."""
    pts = pts.copy()
    idx = {n: i for i, n in enumerate(names)}
    P = {n: pts[i] for n, i in idx.items() if np.all(np.isfinite(pts[i]))}
    problems, swapped = [], False
    if shape is not None:
        h, w = shape
        off = [n for n, p in P.items() if not (-2 <= p[0] <= w + 2 and -2 <= p[1] <= h + 2)]
        if off:
            problems.append("off the image: " + ", ".join(off))
    if {"left eye", "right eye", "gut"} <= P.keys():
        le, re_, gut = P["left eye"], P["right eye"], P["gut"]
        fwd = (le + re_) / 2 - gut
        side = fwd[0] * (le - gut)[1] - fwd[1] * (le - gut)[0]
        if side > 0:
            pts[[idx["left eye"], idx["right eye"]]] = pts[[idx["right eye"], idx["left eye"]]]
            swapped = True
        if "tail end" in P:
            # head + tail measured along the tail (through tail mid if placed): a curled tail
            # does not make the body look short
            tail = (np.linalg.norm(P["tail mid"] - gut) + np.linalg.norm(P["tail end"] - P["tail mid"])
                    if "tail mid" in P else np.linalg.norm(P["tail end"] - gut))
            body = np.linalg.norm(fwd) + tail
            sep = np.linalg.norm(le - re_) / body if body > 0 else np.nan
            if not 0.12 <= sep <= 0.65:
                problems.append(f"eyes {sep:.2f} x the eye-to-tail-end length apart (usually ~0.3-0.45)")
    if {"gut", "tail mid", "tail end"} <= P.keys():
        u, v = P["tail mid"] - P["gut"], P["tail end"] - P["tail mid"]
        a, b = np.linalg.norm(u), np.linalg.norm(v)
        if a + b > 0:
            turn = np.degrees(np.arccos(np.clip(u @ v / (a * b), -1, 1))) if a * b > 0 else 180.0
            # tail mid should sit about halfway along gut -> tail end; a turn of >120 deg at the
            # mid means the path doubles back (tail mid and tail end swapped, or a stray click)
            if not 0.25 <= a / (a + b) <= 0.75 or turn > 120:
                problems.append("tail mid not halfway between gut and tail end (or tail points swapped)")
    return pts, swapped, problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corrected", required=True)
    ap.add_argument("--auto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-auto", action="store_true")
    ap.add_argument("--min-labels", type=int, default=50,
                    help="at least this many hand-labelled frames (new ones, with --previous) or exit with code 2")
    ap.add_argument("--previous", nargs="*", default=[],
                    help="the previous model's train_/test_ .slp files: only frames not in them count as new")
    ap.add_argument("--training-videos")
    ap.add_argument("--holdout", type=int, default=0,
                    help="keep about 1 in N hand-labelled frames out of training as test frames (0 = none)")
    ap.add_argument("--holdout-out", help="where to save the held-out test frames (.slp)")
    ap.add_argument("--relink", help="relink_videos.csv: move labels from GoPro chapter files to the joined video")
    ap.add_argument("--validation-trials", nargs="+", default=None,
                    help="CSV files (trial, video columns) of the hand-scored validation trials: no frame from "
                         "their videos may be trained on (default: experiments/validation_trials.csv, if there is one)")
    a = ap.parse_args(argv)
    relink = Relink(a.relink)
    try:
        lists = a.validation_trials or [p for p in VALIDATION_TRIALS if p.exists()]
        if not lists:
            print("No list of hand-scored trials (--validation-trials): their videos are not checked for.")
        val = validation_videos(lists)
    except FileNotFoundError as e:
        print(f"Cannot check that no validation-trial video is trained on: {e}. Nothing was saved.")
        return EXIT_VALIDATION_VIDEO
    banned: dict[str, int] = {}  # validation trial -> frames of its video found in the labels

    def check_val(lf, src_video, fi) -> None:
        """Note a frame whose video (as labelled, relinked, or its chapter file) is a validation trial's."""
        hit = validation_hit([lf.video.filename, src_video.filename,
                              relink.original(src_video.filename, fi)[0]], val)
        if hit:
            banned[hit] = banned.get(hit, 0) + 1

    C = sio.load_slp(a.corrected, open_videos=False)
    skel = C.skeletons[0]
    hand = user_frames(C)
    print(f"{Path(a.corrected).name}: {len(hand)} hand-labelled frames "
          f"({sum(len(lf.user_instances) for lf in hand)} instances)")
    if a.previous:
        # only frames the previous model was not trained or tested on count towards --min-labels:
        # the project keeps every earlier round's frames, so a plain count would always pass
        def key(lf):  # (video file name, frame) after moving GoPro chapter files to the joined video
            try:
                v, f = relink(lf.video, lf.frame_idx)
            except FileNotFoundError:
                v, f = lf.video, lf.frame_idx
            return Path(v.filename).name.lower(), f

        seen = set()
        for prev in a.previous:
            if Path(prev).exists():
                seen |= {key(lf) for lf in sio.load_slp(prev, open_videos=False).labeled_frames}
        new_hand = [lf for lf in hand if key(lf) not in seen]
        print(f"{len(new_hand)} of them are new since the previous model "
              f"({', '.join(Path(p).name for p in a.previous)})")
        n_new = len(new_hand)
    else:
        n_new = len(hand)
    if n_new < a.min_labels:
        print(f"Fewer than {a.min_labels} new hand-labelled frames: label more (double-click each grey skeleton, "
              "drag the points, save) before training the next model.")
        return 2

    videos = {}

    def vid(v):
        key = Path(v.filename).name.lower()
        if key not in videos:
            videos[key] = v  # first project that uses this video provides the Video object
        return videos[key]

    out_lfs, held_lfs, taken = [], [], {}
    n_swapped, flagged = 0, []
    for lf in hand:
        src_video, fi = relink(lf.video, lf.frame_idx)
        check_val(lf, src_video, fi)
        v = vid(src_video)
        try:
            shape = tuple(src_video.shape[1:3]) if src_video.shape else None
        except Exception:  # video file not reachable: skip the off-image check
            shape = None
        insts = []
        for i in lf.user_instances:
            pts, swapped, problems = check_instance(i.numpy(), skel.node_names, shape)
            n_swapped += swapped
            flagged += [(Path(src_video.filename).name, fi, p) for p in problems]
            insts.append(sio.Instance.from_numpy(points_data=pts, skeleton=skel))
        new_lf = sio.LabeledFrame(video=v, frame_idx=fi, instances=insts)
        held = a.holdout and is_holdout(*relink.original(src_video.filename, fi), a.holdout)
        (held_lfs if held else out_lfs).append(new_lf)
        # automatic labels on or next to a hand-labelled frame are left out (held-out ones too,
        # so the test frames stay unseen)
        taken.setdefault(Path(src_video.filename).name.lower(), []).append(fi)
    # frames decided to show no tadpole (an empty frame in the labelling project: no instance at all, or one marked
    # negative) -> negative frames: all-zero confidence maps in training (tune_config.py turns use_negative_frames
    # on). Until round 5 these were dropped here, so no model had ever been shown one. They always go
    # to training (none is held out), and automatic labels on or next to them are left out like those near hand labels.
    negatives = [lf for lf in C.labeled_frames if not lf.user_instances
                 and (len(lf.instances) == 0 or getattr(lf, "is_negative", False))]
    for lf in negatives:
        src_video, fi = relink(lf.video, lf.frame_idx)
        check_val(lf, src_video, fi)
        out_lfs.append(sio.LabeledFrame(video=vid(src_video), frame_idx=fi, instances=[], is_negative=True))
        taken.setdefault(Path(src_video.filename).name.lower(), []).append(fi)
    if negatives:
        print(f"{len(negatives)} frame(s) with no tadpole visible: kept as negative frames (trained on, never held out)")
    if n_swapped:
        print(f"Left/right eye swapped in {n_swapped} hand label(s): swapped back (the tadpole's own left eye "
              "is on the left of the gut -> head line, seen from above).")
    if flagged:
        print(f"Check these {len(flagged)} hand label(s) in SLEAP (kept for training):")
        for name, fi, p in flagged:
            print(f"  {name} frame {fi}: {p}")

    n_auto = n_skip = 0
    if a.auto and not a.no_auto:
        A = sio.load_slp(a.auto, open_videos=False)
        names = skel.node_names
        for lf in user_frames(A):
            src_video, fi = relink(lf.video, lf.frame_idx)
            check_val(lf, src_video, fi)
            key = Path(src_video.filename).name.lower()
            near = taken.get(key, [])
            if any(abs(fi - f) <= 30 for f in near):  # ~0.5 s at 60 fps
                n_skip += 1
                continue
            insts = []
            for i in lf.user_instances:
                p = i.numpy()
                src = i.skeleton.node_names
                pts = np.array([p[src.index(n)] if n in src else [np.nan, np.nan] for n in names])
                insts.append(sio.Instance.from_numpy(points_data=pts, skeleton=skel))
            out_lfs.append(sio.LabeledFrame(video=vid(src_video), frame_idx=fi, instances=insts))
            n_auto += 1
        print(f"{Path(a.auto).name}: {n_auto} automatic labels added, {n_skip} skipped (a hand label is on or "
              "next to that frame)")

    if banned:
        print(f"STOP: {sum(banned.values())} frame(s) come from the videos of {len(banned)} hand-scored validation "
              "trial(s). Those trials measure the model against the hand scores, so their videos must never be "
              "trained on. Delete these videos' labelled frames from the labelling project (or the automatic "
              "labels), save, and start again. Nothing was saved.")
        for trial, n in sorted(banned.items()):
            print(f"  {trial}: {n} frame(s)")
        return EXIT_VALIDATION_VIDEO

    # training reads the frames from the videos: a video moved since it was labelled is found again by name under
    # the video roots (tadpole_behavior/videofind.py) and the training file points to its new place
    moved, missing = [], []
    for v in videos.values():
        fn = v.filename if isinstance(v.filename, str) else v.filename[0]
        if Path(fn).exists():
            continue
        found = _locate(fn)
        if found is None:
            missing.append(fn)
        else:
            v.replace_filename(str(found), open=False)
            moved.append(Path(fn).name)
    if moved:
        print(f"{len(moved)} video(s) moved since labelling, found again: {', '.join(moved)}")
    if missing:
        print(f"WARNING: {len(missing)} video(s) not found (their frames cannot be read for training): "
              + ", ".join(Path(m).name for m in missing))
    labels = sio.Labels(labeled_frames=out_lfs, videos=list(videos.values()), skeletons=[skel])
    sio.save_slp(labels, a.out)
    print(f"Saved {a.out}: {len(out_lfs)} frames from {len(videos)} videos "
          f"({len(hand) - len(held_lfs)} hand-labelled, {n_auto} automatic)")
    if a.holdout:
        if a.holdout_out:
            sio.save_slp(sio.Labels(labeled_frames=held_lfs, videos=list(videos.values()), skeletons=[skel]),
                         a.holdout_out)
        print(f"{len(held_lfs)} hand-labelled frames held out as test frames (not trained on)"
              + (f": {a.holdout_out}" if a.holdout_out else ""))

    if a.training_videos:
        tv = Path(a.training_videos)
        rows = list(csv.DictReader(open(tv, encoding="utf-8"))) if tv.exists() else []
        known = {Path(r["video"]).name.lower() for r in rows}
        new = [v for k, v in videos.items() if k not in known]
        if new:
            fields = list(rows[0]) if rows else ["name", "video", "group"]
            with open(tv, "a", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                if not rows:
                    w.writeheader()
                for v in new:
                    w.writerow({k: "" for k in fields} | {"name": Path(v.filename).stem, "video": v.filename,
                                                           "group": f"added with {Path(a.corrected).name}"})
            print(f"WARNING: {len(new)} video(s) not in {tv.name} were added to it, so compare.py keeps their "
                  "trials out of the validation statistics: " + ", ".join(Path(v.filename).name for v in new))
    return 0


if __name__ == "__main__":
    sys.exit(main())
