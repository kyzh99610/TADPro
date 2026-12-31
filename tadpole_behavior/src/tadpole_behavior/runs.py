"""Where the app puts results: one folder per run, named by date, test and videos.

    <destination>\\
      2024-11-19 LvD - LabA-Tad476-478_11-2-24\\   one run of 'Analyse videos' (one test)
        overview.html          the results page: start here
        results.xlsx           the same for Excel, plus every measure
        summary.csv            every measure, one row per trial (Prism, R, scripts)
        timebins_all.csv       minute by minute
        times_to_check.xlsx    the times the computer was unsure about, for your decisions
        About this run.txt     what was analysed, when and how
        trials\\<trial>\\        each trial's report, pictures and tables
        tracking\\              the tracked points (.predictions.slp), reused by later runs

A folder of videos with both tests gives one run folder per test. Running the same videos again on
the same day continues in the same folder; on another day a new folder is made, and the tracking
(the slow part) and your decisions on unsure times are taken over from the newest earlier run.
"""

from __future__ import annotations

import json
import ntpath
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

from . import tablekit

RUN_INFO = "run_info.json"
ABOUT = "About this run.txt"
TRIALS = "trials"
NEW_SUMMARY = "summary (new).csv"  # summary_file
TRACKING = "tracking"


def trial_dir(results: str | Path, name: str) -> Path:
    """A trial's folder in a results folder: <results>\\trials\\<name> (app runs) or <results>\\<name>
    (older results, and the command line's 'tadpole batch')."""
    results = Path(results)
    sub = results / TRIALS / name
    if sub.exists() or (not (results / name).exists() and (results / TRIALS).is_dir()):
        return sub
    return results / name


def summary_file(run: str | Path) -> Path:
    """The summary.csv of a results folder. When it was open in Excel as an analysis finished, the results were saved
    next to it (pipeline.save_table): that file takes its place as soon as it can, and is the one to read till then."""
    f, new = Path(run) / "summary.csv", Path(run) / NEW_SUMMARY
    if new.exists():
        try:
            os.replace(new, f)
        except OSError:
            return new
    return f


def files_in_use(run: str | Path) -> list[str]:
    """The files of a run folder an analysis writes that another program (Excel) has open now."""
    from .review import REVIEW_FILE

    out = []
    for name in (REVIEW_FILE, "summary.csv", "results.xlsx", "timebins_all.csv"):
        try:
            with open(Path(run) / name, "r+b"):
                pass
        except FileNotFoundError:
            continue
        except OSError:
            out.append(name)
    return out


def trial_link(results: str | Path, name: str) -> str:
    """The trial report's path relative to the results folder, for links in web pages: written as a link, because in
    one a '#' or '%' of a name means something else ('LabA-IVF_533-#_GvL_12-18-24')."""
    d = trial_dir(results, name)
    rel = d.relative_to(Path(results)).as_posix()
    return quote(f"{rel}/{name}.report.html")


def _clean(text: str, n: int = 60) -> str:
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", str(text)).strip(" .")
    s = re.sub(r"\s+", " ", s)
    return s[:n].rstrip(" .") or "videos"


def label_for(src: str | Path) -> str:
    """What a run is called after: the video folder's name, or one video's name."""
    p = Path(str(src).strip())
    return _clean(p.name if p.is_dir() else p.stem)


def run_name(test_short: str, label: str, day: datetime | None = None) -> str:
    """'2024-11-19 LvD - LabA-Tad476-478_11-2-24'."""
    day = day or datetime.now()
    return f"{day:%Y-%m-%d} {test_short or 'Other'} - {_clean(label)}"


def run_folder(destination: str | Path, test_short: str, label: str, day: datetime | None = None) -> Path:
    return Path(destination) / run_name(test_short, label, day)


def _same_path(a: str | Path, b: str | Path) -> bool:
    def norm(p):
        s = str(p).strip()
        if re.match(r"^([A-Za-z]:[\\/]|\\\\)", s):  # a Windows path (drive or network), also when read on Linux
            return ntpath.normcase(ntpath.normpath(s))
        return os.path.normcase(os.path.normpath(os.path.abspath(s)))

    return norm(a) == norm(b)


SOURCE_SUFFIX = ".source.json"  # next to a tracking file: the name and size of the video it was made from


def fingerprint(video: str | Path) -> dict | None:
    """{'name', 'size'} of a video file (None if it cannot be read). Two GoPro cards read through the same
    card reader give the same path for GH010045, but almost never the same size in bytes."""
    try:
        return {"name": Path(video).name, "size": int(Path(video).stat().st_size)}
    except OSError:
        return None


def record_source(pred: str | Path, video: str | Path) -> None:
    """Note next to a tracking file which video it was made from (<pred>.source.json)."""
    fp = fingerprint(video)
    if fp is not None:
        try:
            Path(str(pred) + SOURCE_SUFFIX).write_text(json.dumps({**fp, "path": str(video)}, indent=1),
                                                       encoding="utf-8")
        except OSError:
            pass


def add_fingerprints(run: Path, videos: list[str | Path]) -> None:
    """Add the videos' names and sizes to run_info.json (so a later same-named card is told apart)."""
    old = dict(read_run_info(run).get("fingerprints") or {})
    for v in videos:
        fp = fingerprint(v)
        if fp is not None:
            old[fp["name"]] = fp["size"]
    write_run_info(run, {"fingerprints": old})


def _other_videos(run: Path, videos: list[str | Path]) -> bool:
    """True if this run recorded a video of the same name as one of `videos` but a different size."""
    fps = read_run_info(run).get("fingerprints") or {}
    for v in videos:
        fp = fingerprint(v)
        if fp is not None and fp["name"] in fps and int(fps[fp["name"]]) != fp["size"]:
            return True
    return False


def run_folder_for(destination: str | Path, test_short: str, label: str, source: str | Path,
                   day: datetime | None = None, videos: list[str | Path] = ()) -> Path:
    """The run folder for videos from `source`. Run folders are named after the video folder alone, so two
    GoPro cards (both '100GOPRO') analysed on the same day would share one: a folder whose run_info.json
    names another source, or the same source but a same-named video of another size (a second card read
    through the same card reader), is left alone and '<name> (2)', '(3)', ... is used instead. A folder
    without a recorded source (made before sources were recorded) is used as before."""
    base = run_folder(destination, test_short, label, day)
    cand, n = base, 2
    while cand.exists():
        old = read_run_info(cand).get("source")
        if not old or (_same_path(old, source) and not _other_videos(cand, videos)):
            return cand
        cand = base.with_name(f"{base.name} ({n})")
        n += 1
    return cand


def _runs_under(destination: Path) -> list[Path]:
    if not destination.is_dir():
        return []
    try:
        return [d for d in destination.iterdir() if d.is_dir() and (d / TRACKING).is_dir()]
    except OSError:
        return []


def stored_video(slp: str | Path) -> str | None:
    """The video path stored in a SLEAP .slp file, read with h5py (the video itself is not opened).
    None if the file is not a readable .slp or names no video file."""
    try:
        import h5py

        with h5py.File(str(slp), "r") as f:
            if "videos_json" not in f or not len(f["videos_json"]):
                return None
            raw = f["videos_json"][0]
        d = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
        fn = (d.get("backend") or {}).get("filename") or d.get("filename")
    except Exception:  # noqa: BLE001 - not an .slp (or unreadable): nothing to compare
        return None
    return str(fn) if isinstance(fn, str) and fn.strip() not in ("", ".") else None


def tracked_with(slp: str | Path) -> str:
    """The model that made a tracking file (e.g. 'tadpole_v3'), read without loading it; "" if it does not say."""
    from .io import _model_name

    try:
        import h5py

        with h5py.File(str(slp), "r") as f:
            meta = json.loads(f["metadata"].attrs["json"])
    except Exception:  # noqa: BLE001 - not an .slp, or an old one
        return ""
    return _model_name(SimpleNamespace(provenance=meta.get("provenance") or {}))


def same_video(slp: str | Path, video: str | Path) -> tuple[str, str | None]:
    """Was this .slp made from `video`? Returns (verdict, the stored video path):
    'same'      - the stored path is this video file
    'different' - the stored path is another, existing file (e.g. GH010045 from another GoPro card)
    'missing'   - the stored video no longer exists (moved, deleted, or its drive has another letter)
    'unknown'   - the .slp names no video that can be read; it is used as before.
    When the tracking has a <slp>.source.json (written when it was made), the video's size decides: a
    same-named video of another size is 'different' even at the same path (another card, same reader)."""
    side = Path(str(slp) + SOURCE_SUFFIX)
    fp = fingerprint(video)
    if side.exists() and fp is not None:
        try:
            rec = json.loads(side.read_text(encoding="utf-8"))
            if int(rec.get("size", -1)) >= 0:
                return ("same" if int(rec["size"]) == fp["size"] else "different"), rec.get("path") or rec.get("name")
        except (OSError, ValueError, TypeError):
            pass
    stored = stored_video(slp)
    if not stored:
        return "unknown", None
    sp = Path(stored)
    if not sp.is_absolute():
        sp = Path(slp).parent / sp
    try:
        if not sp.exists():
            return "missing", stored
        if not Path(video).exists():
            return ("same" if _same_path(sp, video) else "different"), stored
        return ("same" if os.path.samefile(sp, video) else "different"), stored
    except OSError:
        return "unknown", stored


def _not_this_video(video: str | Path, slp: Path, verdict: str, stored: str | None) -> str:
    where = slp.parent.parent.name if slp.parent.name == TRACKING else str(slp.parent)
    if verdict == "different":
        return (f"{Path(video).name}: the tracking in {where} has the same name but was made from another video "
                f"({stored}; another size or place), so it is not used for this one.")
    return (f"{Path(video).name}: the tracking in {where} was made from {stored}, which no longer exists (moved, "
            "or the drive has another letter), so it is not used: this video will be tracked again.")


def find_tracked(video: str | Path, destination: str | Path, extra: list[str | Path] = (), log=None,
                 model: str | None = None) -> Path | None:
    """The newest earlier tracking of this video: <stem>.predictions.slp in a run folder under
    `destination`, in <destination>\\tracking (results from before run folders), or in `extra`
    tracking folders, made from this same video file (the video path stored in the .slp; GoPro names
    such as GH010045 repeat across cards). None if it was never tracked there. log(str), if given,
    hears why a same-named tracking was not used. model: a model chosen by name - a tracking made with
    another one does not count (before, it was used without a word)."""
    stem = Path(video).stem
    dest = Path(destination)
    places = [r / TRACKING for r in _runs_under(dest)] + [dest / TRACKING] + [Path(e) for e in extra]
    found = [p / f"{stem}.predictions.slp" for p in places]
    found = [f for f in found if f.exists() and f.stat().st_size > 0]
    for f in sorted(found, key=lambda f: f.stat().st_mtime, reverse=True):
        verdict, stored = same_video(f, video)
        if verdict not in ("same", "unknown"):
            if log is not None:
                log(_not_this_video(video, f, verdict, stored))
        elif model and tracked_with(f) not in ("", model):
            if log is not None:
                log(f"{Path(video).name}: the tracking in {f.parent.parent.name} was made with {tracked_with(f)}, not "
                    f"with {model}, so it is not used.")
        else:
            return f
    return None


def _move_aside(p: Path) -> Path:
    """Rename a file out of the way (not ending in .slp, so it is never read as a trial)."""
    aside, n = p.with_name(p.name + ".replaced"), 2
    while aside.exists():
        aside, n = p.with_name(f"{p.name}.replaced-{n}"), n + 1
    p.replace(aside)
    return aside


def take_over(video: str | Path, run: Path, destination: str | Path, extra: list[str | Path] = (), log=print,
              model: str | None = None) -> bool:
    """Copy an earlier tracking of `video` into `run` (the decisions on its unsure times: merge_decisions). True if
    the video needs no tracking. Tracking is reused only when it was made from this same video file (see same_video), also when this run already has a same-named one, and with
    the model chosen by name, if there is one (model)."""
    from .review import REVIEW_FILE

    tdir = run / TRACKING
    dst = tdir / f"{Path(video).stem}.predictions.slp"
    if dst.exists():
        verdict, stored = same_video(dst, video)
        same = verdict in ("same", "unknown")
        if same and (not model or tracked_with(dst) in ("", model)):
            if verdict == "same" and not Path(str(dst) + SOURCE_SUFFIX).exists():
                record_source(dst, video)
            return True
        if same:
            aside = _move_aside(dst)
            log(f"{Path(video).name}: tracked before with {tracked_with(aside)}; you chose {model}, so it is tracked "
                f"again. The earlier tracking is kept as {aside.name}.")
            src = find_tracked(video, destination, extra, log, model)
            if src is not None:
                shutil.copy2(src, dst)
                record_source(dst, video)
            return src is not None
        log(_not_this_video(video, dst, verdict, stored))
        aside = _move_aside(dst)
        log(f"   It was renamed {aside.name}. Decisions on unsure times already typed in this folder for "
            f"{Path(video).stem} were made on that other video: check them in {REVIEW_FILE}.")
    src = find_tracked(video, destination, extra, log, model)
    if src is None:
        return False
    tdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    record_source(dst, video)  # checked to be this video: note its size for later runs
    by = tracked_with(src)
    log(f"{Path(video).name}: tracked before ({src.parent.parent.name}{', with ' + by if by else ''}), not tracked "
        "again.")
    return True


def _same_recording(a: Path, b: Path) -> bool:
    """Were two tracking files made from the same video? By the sizes noted next to them, else the stored paths."""
    def size(p: Path):
        try:
            return int(json.loads(Path(str(p) + SOURCE_SUFFIX).read_text(encoding="utf-8")).get("size", -1))
        except (OSError, ValueError, TypeError):
            return -1

    sa, sb = size(a), size(b)
    if sa >= 0 and sb >= 0:
        return sa == sb
    va, vb = stored_video(a), stored_video(b)
    return bool(va and vb and _same_path(va, vb))


def merge_decisions(run: Path, destination: str | Path, log=print) -> int:
    """Decisions a person made on unsure times in earlier runs of the same videos, for the trials of `run` that have
    none there: each trial's from the run whose list was changed last. Returns how many trials got some."""
    import pandas as pd

    from .pipeline import collect_inputs, group_trials, names_from_folders
    from .review import REVIEW_FILE, read_review, write_review

    trials, camera_of = names_from_folders(group_trials(collect_inputs([str(run / TRACKING)])))
    own, mine = read_review(run / REVIEW_FILE, log=log, put_aside=True)
    want = {n: parts for n, parts in trials if n not in mine and camera_of.get(n, n) not in mine}
    lists = [r / REVIEW_FILE for r in _runs_under(Path(destination)) if r != run and (r / REVIEW_FILE).exists()]
    lists.sort(key=lambda f: f.stat().st_mtime, reverse=True)
    got, came = [], {}
    for f in lists:
        here = {n: parts for n, parts in want.items()
                if all((f.parent / TRACKING / p.name).exists() and _same_recording(f.parent / TRACKING / p.name, p)
                       for p in parts)}
        if not here:
            continue
        tab, dec = read_review(f, log=lambda *_: None)
        for n in here:
            name = next((x for x in (n, camera_of.get(n)) if x and x in dec), None)
            if name is None:
                continue
            rows = tab[tab["trial"].astype(str) == name]
            typed = rows[["decision", "note"]].fillna("").astype(str).apply(lambda c: c.str.strip() != "").any(axis=1)
            got.append(rows[typed].assign(trial=n))
            came.setdefault(f.parent.name, []).append(n)
            del want[n]
    if not got:
        return 0
    own = own if len(own) else pd.DataFrame(columns=got[0].columns)
    write_review(own.drop(columns=["decision", "note"], errors="ignore"), run / REVIEW_FILE,
                 pd.concat([own, *got], ignore_index=True) if len(own) else pd.concat(got, ignore_index=True))
    for r, names in came.items():
        log(f"Your decisions on unsure times from {r} were taken over ({', '.join(names)}).")
    return sum(map(len, came.values()))


def write_run_info(run: Path, info: dict) -> None:
    """run_info.json (for the app and the database) and 'About this run.txt' (for people)."""
    run.mkdir(parents=True, exist_ok=True)
    old = read_run_info(run)
    if info.get("videos") is not None and old.get("videos"):  # a later batch adds its videos to the earlier ones
        info = {**info, "videos": list(dict.fromkeys([*map(str, old["videos"]), *map(str, info["videos"])]))}
    info = {**old, **info, "updated": datetime.now().isoformat(timespec="seconds")}
    info.setdefault("created", info["updated"])
    (run / RUN_INFO).write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    lines = [
        "ABOUT THIS RUN",
        f"Test: {info.get('test_name', info.get('test', '?'))}",
        f"First analyzed: {info.get('created', '')[:16].replace('T', ' ')}",
        f"Last analyzed: {info['updated'][:16].replace('T', ' ')}",
        f"Videos: {info.get('source', '')}",
        f"Number of videos: {len(info.get('videos', []))}",
        f"Tracking model: {info.get('model', '')}"
        + (f"; these videos were tracked with {info['tracked_with']}" if info.get("tracked_with") else ""),
        f"Settings: {info.get('settings', '')}",
        f"Dish inside diameter: {info.get('dish_mm', '')} mm",
    ] + ([f"Last run: {info['last_run']}"] if info.get("last_run") else []) + [
        "",
        "WHAT IS IN THIS FOLDER",
        "overview.html - the results page: start here (one row per video, trial names link to the full reports)",
        "results.xlsx - the same for Excel; the first sheet explains every column",
        "summary.csv - every measure, one row per trial (for Prism, R or scripts)",
        "timebins_all.csv - the measures minute by minute",
        "times_to_check.xlsx - the times the computer was unsure about; type your decision there, then use",
        "    'Check unsure times' in the app (or run the analysis again) to apply it",
        "trials\\ - one folder per trial: its report (.report.html), pictures and tables",
        "tracking\\ - the tracked points; a later run of the same videos reuses them",
        "",
        "Videos:",
    ] + [f"  {v}" for v in info.get("videos", [])]
    (run / ABOUT).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_run_info(run: str | Path) -> dict:
    p = Path(run) / RUN_INFO
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except (OSError, ValueError):
        return {}


def is_results_folder(p: str | Path) -> bool:
    return (Path(p) / "summary.csv").exists() or (Path(p) / NEW_SUMMARY).exists()


def made_time(run: Path) -> float:
    """When a run folder was made: its creation time where the system keeps one (Windows), else its last change.
    Analyzing a folder again does not change it, so lists of runs keep the order they were made in."""
    st = Path(run).stat()
    return getattr(st, "st_birthtime", None) or st.st_ctime


def list_runs(destination: str | Path) -> list[Path]:
    """Run folders (with results) under `destination`, newest made first (a re-analysis does not move one up)."""
    dest = Path(destination)
    if not dest.is_dir():
        return []
    runs = [d for d in dest.iterdir() if d.is_dir() and is_results_folder(d)]
    return sorted(runs, key=made_time, reverse=True)


RESULTS_INDEX = "Results - start here.html"


def results_index(destination: str | Path) -> Path:
    """'Results - start here.html' in a results folder: every run folder (newest first) with its test, how many
    trials, when it was analysed and links to its overview page and Excel file. Made again after each analysis."""
    import html as _h

    import pandas as pd

    dest = Path(destination)
    rows = []
    for run in list_runs(dest):
        info = read_run_info(run)
        try:
            s = pd.read_csv(summary_file(run), usecols=lambda c: c in ("trial", "status"))
            n, ok = len(s), int((s.get("status", pd.Series(dtype=str)) == "ok").sum())
        except (OSError, ValueError):
            n = ok = 0
        made = datetime.fromtimestamp(summary_file(run).stat().st_mtime)
        link = quote((run / "overview.html").relative_to(dest).as_posix())
        xl = quote((run / "results.xlsx").relative_to(dest).as_posix())
        rows.append(f"<tr><td><a href='{_h.escape(link)}'>{_h.escape(run.name)}</a></td>"
                    f"<td>{_h.escape(str(info.get('test_name') or info.get('test') or ''))}</td>"
                    f"<td>{ok} of {n}</td><td>{made:%b} {made.day}, {made:%Y %H:%M}</td>"
                    f"<td><a href='{_h.escape(xl)}'>results.xlsx</a></td></tr>")
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Results</title><style>body{font-family:Segoe UI,"
            "Arial,sans-serif;margin:24px auto;max-width:1100px;padding:0 16px;color:#222;line-height:1.45}"
            "table{border-collapse:collapse;font-size:14px}td,th{padding:6px 12px;border-bottom:1px solid #eee;"
            "text-align:left}th{background:#f2f2f2}a{color:#1F4E79;font-weight:600}</style></head><body>"
            "<h1>Results: start here</h1><p>Every analysis run in this folder, newest first. Click a run to open its "
            "results page; each trial's own page (with how that tadpole shows its preference) is linked from there. "
            "All runs are also in the results database (TADPro, Results database page).</p>"
            "<table><tr><th>Run</th><th>Test</th><th>Trials analyzed</th><th>Analyzed</th><th>Excel</th></tr>"
            + "".join(rows) + "</table></body></html>")
    p = dest / RESULTS_INDEX
    p.write_text(tablekit.add(page), encoding="utf-8")
    return p
