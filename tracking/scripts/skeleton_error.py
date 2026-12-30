"""How far a model's points are from hand-corrected points, per body part.

Run with SLEAP's own Python (run_round2.ps1 does this):
    python skeleton_error.py --labels test_tadpole_v4.slp --models tadpole_v3 tadpole_v4
                             [--out skeleton_error.csv] [--training-videos training_videos.csv]

* Uses only hand-made instances (corrected skeletons), with their left/right eyes put in the
  standard convention first (merge_training_labels.check_instance).
* Runs every model on exactly those frames (fast_track.py, one tadpole per frame) and prints,
  per point and assay: the typical (median) and 90th-percentile distance in pixels, and the
  median as % of the tadpole's length (eyes -> gut -> tail mid -> tail end on the hand label).
  Also counts frames where the model found no tadpole, frames where it found something more than
  a body length away ("elsewhere": a look-alike or the wrong spot; these are left out of the
  distances, which describe how well the points sit when the tadpole IS found), and frames with
  the eyes swapped. Frames listed in labels\\border_frames.csv (the tadpole entering the light,
  tail still in the dark) are reported as their own group, "LvD light entry": tadpole_auto_v2
  missed all of them, so "not found" there shows whether a new model has learnt them.
* Only fair for a model that was NOT trained on these frames: the starting model of a round, or
  a new model on the frames held out from its training (merge_training_labels.py --holdout).
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import sleap_io as sio

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from merge_training_labels import check_instance  # noqa: E402

ROOT = HERE.parents[1]
NODES = ["left eye", "right eye", "gut", "tail mid", "tail end"]


def hand_frames(path: str) -> tuple[list, dict]:
    """[(video, frame, points in NODES order)], video name -> Video, from user instances."""
    L = sio.load_slp(path, open_videos=False)
    out = []
    for lf in L.labeled_frames:
        for inst in lf.user_instances[:1]:
            names = inst.skeleton.node_names
            p = inst.numpy()
            pts = np.array([p[names.index(n)] if n in names else [np.nan, np.nan] for n in NODES], float)
            pts, _, _ = check_instance(pts, NODES)
            out.append((lf.video, lf.frame_idx, pts))
    return out, L


def body_length(p: np.ndarray) -> float:
    le, re_, gut, mid, end = p
    head = np.linalg.norm((le + re_) / 2 - gut)
    tail = np.linalg.norm(mid - gut) + np.linalg.norm(end - mid) if np.isfinite(mid).all() else np.linalg.norm(end - gut)
    return float(head + tail)


def predict(model: str, labels, frames: list, tmpdir: Path) -> dict:
    runs = ROOT / "tracking" / "runs"
    cm, im = runs / f"{model}_centroid", runs / f"{model}_centered_instance"
    if not (cm.exists() and im.exists()):
        raise SystemExit(f"model {model} not found in {runs}")
    tmp, pred = tmpdir / "frames.slp", tmpdir / f"{model}.predictions.slp"
    sugg = [sio.SuggestionFrame(video=v, frame_idx=f) for v, f, _ in frames]
    sio.save_slp(sio.Labels(videos=list(labels.videos), skeletons=[labels.skeletons[0]], suggestions=sugg),
                 str(tmp), verbose=False)
    r = subprocess.run([sys.executable, "-I", str(HERE / "fast_track.py"), str(tmp), "-m", str(cm), "-m", str(im),
                        "-n", "1", "--only-suggested-frames", "-o", str(pred)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not pred.exists():
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit(f"prediction with {model} failed (is the external drive connected?)")
    P = sio.load_slp(str(pred), open_videos=False)
    names = P.skeletons[0].node_names
    out = {}
    for lf in P.labeled_frames:
        if lf.instances:
            best = max(lf.instances, key=lambda i: float(i.score or 0))
            p = best.numpy()
            out[(Path(lf.video.filename).name.lower(), lf.frame_idx)] = np.array(
                [p[names.index(n)] if n in names else [np.nan, np.nan] for n in NODES], float)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out")
    ap.add_argument("--training-videos",
                    default=str(ROOT / "experiments" / "my_experiment" / "labels" / "training_videos.csv"))
    ap.add_argument("--title", default="")
    a = ap.parse_args(argv)

    frames, labels = hand_frames(a.labels)
    if not frames:
        print(f"{Path(a.labels).name}: no hand-corrected frames yet - nothing to compare.")
        return 0
    assay = {}
    if Path(a.training_videos).exists():
        assay = {Path(r["video"]).name.lower(): r.get("assay") or "?"
                 for r in csv.DictReader(open(a.training_videos, encoding="utf-8"))}
    # light-entry frames (head in the light, tail in the dark; build_border_project.py) are their own
    # group: "not found" there is exactly the late-entry problem they were added for
    entry_csv = Path(a.training_videos).parent / "border_frames.csv"
    entries = ({(Path(r["video"]).name.lower(), int(r["frame"])) for r in csv.DictReader(open(entry_csv, encoding="utf-8"))}
               if entry_csv.exists() else set())

    def group_of(v, f):
        name = Path(v.filename).name.lower()
        return "LvD light entry" if (name, int(f)) in entries else assay.get(name, "?")

    groups = ["all"] + sorted({group_of(v, f) for v, f, _ in frames})
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for model in a.models:
            pred = predict(model, labels, frames, Path(td))
            errs = {g: {n: [] for n in NODES} for g in groups}
            rel = {g: {n: [] for n in NODES} for g in groups}
            missed, swapped, n_fr = dict.fromkeys(groups, 0), dict.fromkeys(groups, 0), dict.fromkeys(groups, 0)
            elsewhere = dict.fromkeys(groups, 0)
            bls = [b for b in (body_length(h) for _, _, h in frames) if np.isfinite(b) and b > 0]
            typical_bl = float(np.median(bls)) if bls else np.nan
            for v, f, h in frames:
                g = group_of(v, f)
                p = pred.get((Path(v.filename).name.lower(), f))
                bl = body_length(h)
                if not (np.isfinite(bl) and bl > 0):
                    bl = typical_bl
                for gg in ("all", g):
                    n_fr[gg] += 1
                    if p is None:
                        missed[gg] += 1
                        continue
                    centre_h = h[2] if np.isfinite(h[2]).all() else np.nanmean(h, axis=0)
                    centre_p = p[2] if np.isfinite(p[2]).all() else np.nanmean(p, axis=0)
                    if np.isfinite(bl) and np.linalg.norm(centre_p - centre_h) > bl:
                        # found something else (a look-alike) or a different spot: a detection
                        # failure, counted on its own instead of inflating the point distances
                        elsewhere[gg] += 1
                        continue
                    if np.isfinite(h[:2]).all() and np.isfinite(p[:2]).all():
                        same = np.linalg.norm(p[0] - h[0]) + np.linalg.norm(p[1] - h[1])
                        cross = np.linalg.norm(p[0] - h[1]) + np.linalg.norm(p[1] - h[0])
                        swapped[gg] += int(cross < same)
                    for j, n in enumerate(NODES):
                        if np.isfinite(h[j]).all() and np.isfinite(p[j]).all():
                            d = float(np.linalg.norm(p[j] - h[j]))
                            errs[gg][n].append(d)
                            if np.isfinite(bl) and bl > 0:
                                rel[gg][n].append(100 * d / bl)
            for g in groups:
                for n in NODES:
                    e = np.array(errs[g][n])
                    rows.append({"model": model, "assay": g, "point": n, "frames": n_fr[g], "compared": len(e),
                                 "median_px": round(float(np.median(e)), 2) if len(e) else "",
                                 "p90_px": round(float(np.percentile(e, 90)), 2) if len(e) else "",
                                 "median_pct_body_length": round(float(np.median(rel[g][n])), 1) if rel[g][n] else "",
                                 "tadpole_not_found": missed[g], "found_elsewhere": elsewhere[g],
                                 "eyes_swapped": swapped[g]})

    counts = {g: sum(1 for v, f, _ in frames if group_of(v, f) == g) for g in groups[1:]}
    print(f"\n{a.title or 'Distance between the model and your corrected points'} "
          f"({len(frames)} frames: " + ", ".join(f"{g} {c}" for g, c in counts.items()) + ")")
    for g in groups:
        if g != "all" and len(groups) == 2:
            continue  # one assay only: "all" says it
        print(f"  {g}:" + "".join(f"  {m:>28s}" for m in a.models))
        print(f"  {'point':10s}" + "".join(f"  {'median px  90% px  % length':>28s}" for _ in a.models))
        for n in NODES:
            cells = []
            for m in a.models:
                r = next(r for r in rows if r["model"] == m and r["assay"] == g and r["point"] == n)
                cells.append(f"{r['median_px']!s:>9s} {r['p90_px']!s:>8s} {r['median_pct_body_length']!s:>9s}"
                             if r["compared"] else f"{'-':>28s}")
            print(f"  {n:10s}" + "".join(f"  {c:>28s}" for c in cells))
        print(f"  {'not found':10s}" + "".join(
            f"  {next(r['tadpole_not_found'] for r in rows if r['model'] == m and r['assay'] == g):>28d}" for m in a.models))
        print(f"  {'elsewhere':10s}" + "".join(
            f"  {next(r['found_elsewhere'] for r in rows if r['model'] == m and r['assay'] == g):>28d}" for m in a.models))
        print(f"  {'eyes swap':10s}" + "".join(
            f"  {next(r['eyes_swapped'] for r in rows if r['model'] == m and r['assay'] == g):>28d}" for m in a.models))
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"Saved {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
