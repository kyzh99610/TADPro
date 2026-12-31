"""Locate the SLEAP installation and build training / tracking jobs.

Shared by the CLI (`tadpole train`, `tadpole track`) and the desktop app. A job is a list
of steps; each step is either an external command or a Python callable, so the GUI can
stream output and stop between steps.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
# Detections kept per frame (sleap-track -n). One tadpole per video, but two: the stronger is the
# one -n 1 keeps and is the track; the second is used only where the first sits on a look-alike (a mark the video
# check finds) and the second lies away from it (lookalike.second_detection).
DETECTIONS_PER_FRAME = 2
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def project_root() -> Path:
    """The 'TADPro' folder (parent of tadpole_behavior/). Override: TADPOLE_PROJECT_ROOT."""
    env = os.environ.get("TADPOLE_PROJECT_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3]


def tracking_dir() -> Path:
    return project_root() / "tracking"


@dataclass
class SleapTools:
    sleap_label: Path | None
    sleap_track: Path | None
    sleap_nn: Path | None
    python: Path | None = None  # SLEAP's own Python (runs tracking/scripts/fast_track.py)

    @property
    def ok(self) -> bool:
        return all((self.sleap_label, self.sleap_track, self.sleap_nn))

    def track_command(self) -> list[str]:
        """Command prefix for tracking one video (followed by the usual sleap-track arguments).

        Uses tracking/scripts/fast_track.py when SLEAP's Python is available: the same models
        and points as sleap-track, about 4x faster (frame resizing on the GPU, no wasted
        padding). Otherwise falls back to plain sleap-track.
        """
        fast = tracking_dir() / "scripts" / "fast_track.py"
        if self.python and fast.exists():
            return [str(self.python), str(fast)]
        return [str(self.sleap_track)]


def find_sleap() -> SleapTools:
    home = Path(os.environ.get("USERPROFILE", Path.home()))
    appdata = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))
    tool_scripts = appdata / "uv" / "tools" / "sleap" / "Scripts"
    local_bin = home / ".local" / "bin"

    def pick(name: str) -> Path | None:
        for d in (local_bin, tool_scripts):
            p = d / f"{name}.exe"
            if p.exists():
                return p
        w = shutil.which(name)
        return Path(w) if w else None

    py = tool_scripts / "python.exe"
    return SleapTools(pick("sleap-label"), pick("sleap-track"), pick("sleap-nn"), py if py.exists() else None)


def check_environment() -> list[tuple[str, bool, str]]:
    """(item, ok, detail) rows for the start page."""
    rows = []
    tools = find_sleap()
    rows.append(("SLEAP 1.6 (finds the tadpole in the videos)", tools.ok,
                 str(tools.sleap_label.parent) if tools.ok and tools.sleap_label else "not found, or not complete. Double-click "
                 "'Set up this computer.bat' in the project folder, then start TADPro again"))
    gpu = ("not found. TADPro works without it, but tracking a video then takes much longer, and training a model is not "
           "practical. If this computer has an NVIDIA card, install its driver from nvidia.com and restart the computer")
    ok_gpu = False
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10, creationflags=_no_window())
            if out.returncode == 0 and out.stdout.strip():
                gpu, ok_gpu = out.stdout.strip().splitlines()[0], True
        except Exception:
            pass
    rows.append(("NVIDIA graphics card (makes tracking fast)", ok_gpu, gpu))
    models = list_models()
    rows.append(("Trained tadpole models", bool(models), ", ".join(models) if models else "none yet. If you have one (a .model.zip "
                 "file, usually in the shared_models folder of the project folder), click 'Import a tracking model' on the "
                 "Home page. If not, train one: Help, 'Train a tracking model'"))
    if models:
        named = models_named()
        missing = [n for n in named if n not in models]
        per = model_per_test(installed_only=False)
        detail = "; ".join(f"{TESTS.get(t, t)}: {n}" for t, n in per.items()) or "one model for every video"
        if missing:
            detail = (f"not installed: {', '.join(missing)}. Click 'Import a tracking model' on the Home page and "
                      f"choose {missing[0]}.model.zip (usually in the shared_models folder). Until then the default model is used instead. "
                      + detail)
        rows.append(("The model chosen for each test is installed", not missing, detail))
    ff = shutil.which("ffmpeg")
    rows.append(("ffmpeg (joins the camera's video pieces, video checks)", bool(ff), ff or "not installed: "
                 "analyzing works without it, joining videos does not. Double-click 'Set up this computer.bat' in the "
                 "project folder (it installs what is missing), then start TADPro again"))
    return rows


def list_models() -> list[str]:
    """Model names with both a centroid and a centered-instance run in tracking/runs."""
    runs = tracking_dir() / "runs"
    if not runs.exists():
        return []
    names = []
    for c in sorted(runs.glob("*_centroid")):
        name = c.name[: -len("_centroid")]
        if (runs / f"{name}_centered_instance").exists() and _has_ckpt(c) and _has_ckpt(runs / f"{name}_centered_instance"):
            names.append(name)
    return names


def _has_ckpt(d: Path) -> bool:
    return any(d.glob("*.ckpt")) or any(d.glob("*.h5"))


def suggest_model_name(prefix: str = "tadpole_v") -> str:
    """The next model name: one above the highest <prefix>N used so far, by a trained model or a
    results folder in experiments/ (a deleted model's name stays taken).
    Gaps are not refilled: tadpole_v1 never existed, but the next model after tadpole_v11 is tadpole_v12, not v1."""
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)(?:_|$)")
    nums = []
    runs = tracking_dir() / "runs"
    if runs.exists():
        nums += [int(m.group(1)) for p in runs.iterdir() if (m := pat.match(p.name))]
    exp = project_root() / "experiments"
    if exp.exists():
        nums += [int(m.group(1)) for p in exp.glob("*/runs/*") if p.is_dir() and (m := pat.match(p.name))]
    return f"{prefix}{max(nums, default=0) + 1}"


def latest_labels() -> Path | None:
    """The labelling project that pre-fills the app's Label and Train tabs: under
    experiments/*/labels/, the highest version of a `<name>.vNNN.slp` project (e.g.
    my_labels.v009.slp). Training and test sets (train_*.slp, test_*.slp), automatic labels
    (*.auto_vNNN.slp) and predictions are left out. Without a versioned project: the most recently
    changed of the rest."""
    cands = [p for p in (project_root() / "experiments").glob("*/labels/*.slp")
             if not p.name.startswith(("train_", "test_")) and ".predictions." not in p.name]
    versioned = [(int(m.group(1)), p.stat().st_mtime, p) for p in cands
                 if (m := re.match(r"^.+\.v(\d+)\.slp$", p.name))]
    if versioned:
        return max(versioned)[2]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def is_video_file(f: str | Path) -> bool:
    """A real video: a video file ending, not hidden. Drives used on a Mac carry hidden "._<video>.mp4" files
    (4 KB of Mac metadata, not videos) next to each video: they are skipped, as are Windows hidden / system files.
    Other files (e.g. concat.txt, the list a join was made from) are not videos, nor a join's unfinished
    <name>.partial.mp4."""
    f = Path(f)
    if f.suffix.lower() not in VIDEO_EXTS or f.name.startswith(".") or f.stem.lower().endswith(".partial"):
        return False  # (<name>.partial.mp4: a join still being made, or cut off)
    try:
        st = f.stat()
    except OSError:
        return False
    return not (getattr(st, "st_file_attributes", 0) & 0x6)  # FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM


def list_videos(path: str | Path | list) -> list[Path]:
    """The videos in a folder, one video, or a list of videos (is_video_file: hidden and tiny files left out)."""
    if isinstance(path, (list, tuple)):
        return [Path(v) for v in path if is_video_file(v)]
    p = Path(path)
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.is_file() and is_video_file(f))
    return [p] if is_video_file(p) else []


# ---------------------------------------------------------------------------- jobs


@dataclass
class Step:
    title: str
    argv: list[str] | None = None  # external command...
    func: Callable[[Callable[[str], None]], None] | None = None  # ...or python callable(log)
    cwd: Path | None = None
    of: Path | None = None  # the video it is for: when a step of one video fails, the others still go on (run_job)


@dataclass
class Job:
    steps: list[Step] = field(default_factory=list)
    failed: list[Path] = field(default_factory=list)  # the videos a step failed for (run_job)
    went_through: bool = False  # every step was tried (run_job): what is not in `failed` is done


def newest_model() -> str | None:
    """Most recently trained model (by its centered-instance checkpoint), or None."""
    runs = tracking_dir() / "runs"
    models = list_models()
    if not models:
        return None
    return max(models, key=lambda m: (runs / f"{m}_centered_instance" / "best.ckpt").stat().st_mtime
               if (runs / f"{m}_centered_instance" / "best.ckpt").exists() else 0.0)


RECOMMENDED_FILE = "recommended_model.txt"


AUTO_MODEL = "automatic (best for each test)"
TESTS = {"light_dark": "light vs dark", "green_light": "green vs light"}


def _recommended_lines() -> list[str]:
    p = tracking_dir() / "runs" / RECOMMENDED_FILE
    if not p.exists():
        return []
    return [ln.split("#", 1)[0].strip() for ln in p.read_text(encoding="utf-8").splitlines()]


def model_per_test(installed_only: bool = True) -> dict[str, str]:
    """Per-test choices in recommended_model.txt, e.g. a line 'green_light: tadpole_v10'. By default
    only installed models (what tracking can use); installed_only=False gives the names as written
    (e.g. to label results on a computer without the model weights)."""
    models = list_models() if installed_only else None
    out = {}
    for ln in _recommended_lines():
        if ":" in ln:
            test, name = (s.strip() for s in ln.split(":", 1))
            if test in TESTS and (models is None or name in models):
                out[test] = name
    return out


def retired_models() -> set[str]:
    """Models listed on a 'retired: <name>, <name>' line of recommended_model.txt: still installed (for
    re-checking old results) but no longer offered in the app's model lists."""
    out = set()
    for ln in _recommended_lines():
        if ln.lower().startswith("retired:"):
            out |= {n.strip() for n in ln.split(":", 1)[1].split(",") if n.strip()}
    return out


def usable_models() -> list[str]:
    """Installed models that are not retired: what the app offers."""
    retired = retired_models()
    return [m for m in list_models() if m not in retired]


def default_model_named() -> str | None:
    """The default model as recommended_model.txt names it (its first plain model name), whether or not
    it is installed; None if the file names no default."""
    return next((ln for ln in _recommended_lines() if ln and ":" not in ln), None)


def models_named() -> list[str]:
    """Every model recommended_model.txt names: the default (first plain name) and each test's."""
    default, per = None, []
    for ln in _recommended_lines():
        if not ln:
            continue
        if ":" in ln:
            test, name = (s.strip() for s in ln.split(":", 1))
            if test in TESTS and name:
                per.append(name)
        elif default is None:
            default = ln
    return list(dict.fromkeys(([default] if default else []) + per))


def recommended_model(test: str | None = None) -> str | None:
    """The model to use: for a known test ('light_dark', 'green_light') the per-test choice in
    tracking/runs/recommended_model.txt if there is one, else the default (the first plain model
    name in that file: the best model overall in the validation against hand scoring), else the
    newest model."""
    if test:
        per = model_per_test()
        if test in per:
            return per[test]
    models = list_models()
    for name in _recommended_lines():
        if name in models:
            return name
    return newest_model()


QUICK_LOOKS_S = (60.0, 300.0)  # when the dish is looked at (the analyzed stretch starts at 1:00)


def _dish_test(bg) -> str | None:
    from .arena import auto_zones, detect_arena
    from .assays import detect

    a = detect(auto_zones(bg, detect_arena(bg)).zone_names)
    return a.key if a else None


def quick_test(video: str | Path) -> str | None:
    """The test from two short looks at the dish (the median of 12 keyframes at 1:00 and at 5:00, half size): about
    1 s instead of 5 s. None unless both show the same test."""
    import numpy as np

    from .io import keyframes

    seen = []
    for at in QUICK_LOOKS_S:
        pics = keyframes(video, at, 12.0, 1352)
        if len(pics) < 3:
            return None
        try:
            seen.append(_dish_test(np.median(np.stack(pics), axis=0).astype(np.uint8)))
        except Exception:  # noqa: BLE001 - no dish found in it: the long look decides
            return None
        if seen[-1] is None or seen[-1] != seen[0]:
            return None
    return seen[0]


def video_test(video: str | Path, log: Callable[[str], None] | None = None) -> str | None:
    """Which test a video shows, from its dish picture (assays.detect on the auto-detected zones):
    'light_dark' (light + dark zones), 'green_light' (green + light zones) or None (not recognised, or
    the video could not be looked at: log(str), if given, gets why). Two quick looks first (quick_test); when they
    do not agree, pictures from the whole video."""
    from .arena import compute_background

    try:
        return quick_test(video) or _dish_test(compute_background(video, n_samples=25))
    except Exception as e:  # noqa: BLE001 - unreadable (still copying?) or no dish found: the default model
        if log is not None:
            log(f"{Path(video).name}: could not look at the dish ({e}); it is checked again next time")
        return None


def _video_key(video: Path) -> str | None:
    """A video's cache key: path, size and modification time, so a replaced or re-copied video is
    looked at again. None if the file cannot be read."""
    try:
        st = video.stat()
    except OSError:
        return None
    return f"{video.resolve()}|{st.st_size}|{int(st.st_mtime)}"


def choose_models(videos: list[Path], cache_dir: Path | None = None, log=print) -> dict[Path, str]:
    """{video: model} with the per-test choice for each video (AUTO_MODEL). The detected test is
    cached in cache_dir/tests.json by path, size and date, so a re-run does not look at the videos
    again. Only a recognised test is kept: a video not recognised (or not readable yet) is looked at
    again next time. An entry by path alone (the app writes those just before tracking, from a fresh
    look at each video) is used when there is none by path, size and date."""
    import json

    cache_f = cache_dir / "tests.json" if cache_dir else None
    try:
        cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f and cache_f.exists() else {}
    except (OSError, ValueError):
        cache = {}
    cache = {k: t for k, t in cache.items() if t}
    out = {}
    for v in videos:
        key = _video_key(Path(v))
        test = (cache.get(key) if key else None) or cache.get(str(Path(v).resolve()))
        if test is None:
            test = video_test(v, log)
        if test is not None and key:
            cache[key] = test
        out[v] = recommended_model(test)
        log(f"{Path(v).name}: {TESTS.get(test, 'test not recognized')} -> model {out[v]}")
    if cache_f:
        cache_f.parent.mkdir(parents=True, exist_ok=True)
        cache_f.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return out


def count_frames(videos: list[Path]) -> int:
    """Total frame count of the videos (0 for any that cannot be read)."""
    import cv2

    n = 0
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        n += max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        cap.release()
    return n


TRACK_FPS = 50.0  # measured tracking speed on the lab PC (RTX 2080 Ti, fast_track), frames per second


def _tune(prefix: Path, log: Callable[[str], None], init_from: str | None = None) -> None:
    script = tracking_dir() / "scripts" / "tune_config.py"
    spec = importlib.util.spec_from_file_location("tune_config", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    init = tracking_dir() / "runs" / init_from if init_from else None
    for kind in ("centroid", "centered_instance"):
        msg = mod.tune(prefix.with_name(f"{prefix.name}_{kind}.yaml"), kind, init)
        log(msg or f"applied tadpole settings to {prefix.name}_{kind}.yaml")


def train_job(labels: str | Path, name: str, max_epochs: int = 200, tune: bool = True,
              init_from: str | None = None) -> Job:
    """init_from: name of an earlier model in tracking/runs to start from (fine-tuning; needs tune)."""
    tools = find_sleap()
    if not tools.sleap_nn:
        raise FileNotFoundError("sleap-nn not found. Is SLEAP 1.6 installed? Run \"Set up this computer.bat\" (docs/ENVIRONMENT.md)")
    labels = Path(labels).resolve()
    if not labels.exists():
        raise FileNotFoundError(f"Labels file not found: {labels}")
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
        raise ValueError("Model name may only contain letters, numbers, '_' and '-' (no spaces).")
    if init_from:
        if not tune:
            raise ValueError("Starting from an earlier model needs the tadpole-tuned settings (check that box).")
        if init_from not in list_models():
            raise FileNotFoundError(f"Model '{init_from}' to start from was not found in {tracking_dir() / 'runs'}")
        if init_from == name:
            raise ValueError("A model cannot start from itself: pick a new model name.")
    cfg_dir = tracking_dir() / "configs" / name
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (tracking_dir() / "runs").mkdir(parents=True, exist_ok=True)
    prefix = cfg_dir / name
    job = Job([Step("Generate training configs from your labels",
                    [str(tools.sleap_nn), "config", str(labels), "--auto", "--pipeline", "topdown",
                     "-o", str(cfg_dir / f"{name}.yaml")])])
    if tune:
        title = "Apply single-tadpole settings" + (f" (start from {init_from})" if init_from else "")
        job.steps.append(Step(title, func=lambda log: _tune(prefix, log, init_from)))
    for kind, title in (("centroid", "Train model 1/2: centroid (finds the tadpole)"),
                        ("centered_instance", "Train model 2/2: centered instance (finds body parts)")):
        job.steps.append(Step(title, [str(tools.sleap_nn), "train", str(cfg_dir / f"{name}_{kind}.yaml"),
                                      "trainer_config.ckpt_dir=runs", f"trainer_config.run_name={name}_{kind}",
                                      f"trainer_config.max_epochs={int(max_epochs)}"], cwd=tracking_dir()))
    job.steps.append(Step("Accuracy summary", [str(tools.sleap_nn), "info", f"runs/{name}_centered_instance"],
                          cwd=tracking_dir()))
    return job


def track_job(videos: str | Path | list, model: str, out_dir: str | Path | None = None, skip_existing: bool = True,
              log=None) -> tuple[Job, Path]:
    """Tracking steps for a video, a folder or a list of videos. model = a model name, or AUTO_MODEL to
    use the best model for each video's test (light vs dark / green vs light; see recommended_model).
    log(str) gets the per-video choice."""
    tools = find_sleap()
    if not tools.sleap_track:
        raise FileNotFoundError("sleap-track not found. Is SLEAP 1.6 installed? Run \"Set up this computer.bat\" (docs/ENVIRONMENT.md)")
    runs = tracking_dir() / "runs"
    vids = list_videos(videos)
    if not vids:
        raise FileNotFoundError(f"No videos found at {videos}")
    out = Path(out_dir) if out_dir else default_results_dir(vids[0].parent if len(vids) > 1 else vids[0]) / "tracking"
    out.mkdir(parents=True, exist_ok=True)
    todo = [v for v in vids if not (skip_existing and (out / f"{v.stem}.predictions.slp").exists())]
    # one model for all videos, or (AUTO_MODEL) the best model for each video's test
    per_video = choose_models(todo, out, log or print) if model == AUTO_MODEL else {v: model for v in todo}
    installed = list_models()  # both folders AND a finished checkpoint (a folder alone may hold only settings)
    for m in set(per_video.values()):
        if m not in installed:
            raise FileNotFoundError(f"Model '{m}' is not installed in {runs} (installed: {', '.join(installed) or 'none'})")
    job = Job()
    for k, v in enumerate(vids, 1):
        pred = out / f"{v.stem}.predictions.slp"
        if v not in per_video:
            job.steps.append(Step(f"[{k}/{len(vids)}] {v.name}: already tracked, skipped",
                                  func=lambda log: None))
            continue
        m = per_video[v]
        c, i = runs / f"{m}_centroid", runs / f"{m}_centered_instance"
        # write NAME.partial.slp and give it the final name only when tracking finished, so a
        # stopped or crashed run never leaves a file that later counts as 'already tracked'
        part = out / f"{v.stem}.partial.slp"
        job.steps.append(Step(f"[{k}/{len(vids)}] Tracking {v.name}" + (f" (model {m})" if model == AUTO_MODEL else ""),
                              tools.track_command() + [str(v), "-m", str(c), "-m", str(i),
                                                       "-n", str(DETECTIONS_PER_FRAME), "-o", str(part)], of=v))
        job.steps.append(Step(f"[{k}/{len(vids)}] {v.name}: saving", func=_finish_partial(part, pred), of=v))
    return job, out


def _finish_partial(part: Path, pred: Path):
    def fin(log):
        if not part.exists():
            raise FileNotFoundError(f"tracking wrote no output for {pred.name}")
        part.replace(pred)
        log(f"Saved {pred}")
    return fin


def default_results_dir(videos: str | Path) -> Path:
    """Where results for a video folder (or one video) go by default in the expert Track tab:
    <project>/results/<name>, never inside the video folder (video folders are often read-only lab
    drives)."""
    v = Path(str(videos).strip() or "videos")
    return project_root() / "results" / (v.name if v.is_dir() else v.stem)


def default_destination() -> Path:
    """Where 'Analyse videos' makes its run folders when no folder is chosen: <project>/results."""
    return project_root() / "results"


def video_tests(videos: list[Path], log=print, found=None, stop: threading.Event | None = None,
                like: dict | None = None) -> dict[Path, str | None]:
    """{video: 'light_dark' / 'green_light' / None} from each video's dish picture. A recognised test is
    remembered in <project>/results/.video_tests.json (by path, size and date), so a video is looked at
    only once; a video not recognised (or not readable yet, e.g. still copying) is looked at again.
    Three videos are looked at at the same time (1 to 5 s each); found(video, test) is called as each is known, stop
    leaves out the rest. like: {video: test} known from elsewhere, e.g. a joined video from its first piece."""
    import json
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache_f = default_destination() / ".video_tests.json"
    try:
        cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.exists() else {}
    except (OSError, ValueError):
        cache = {}
    n0 = len(cache)
    cache = {k: t for k, t in cache.items() if t}  # older versions also kept "not recognised"
    videos = [Path(v) for v in videos]
    out, changed = dict.fromkeys(videos), len(cache) != n0
    keys = {v: _video_key(v) for v in videos}
    for v, t in (like or {}).items():
        if t and _video_key(Path(v)):
            cache[_video_key(Path(v))] = t
            changed = True

    def look(v: Path) -> str | None:
        return None if stop is not None and stop.is_set() else video_test(v, log)

    with ThreadPoolExecutor(3) as ex:
        jobs = {}
        for v, key in keys.items():
            if key is None:
                continue
            if cache.get(key):
                jobs[ex.submit(cache.get, key)] = v
            else:
                jobs[ex.submit(look, v)] = v
        for j in as_completed(jobs):
            v, test = jobs[j], j.result()
            if test and cache.get(keys[v]) != test:
                cache[keys[v]] = test
                changed = True
            out[v] = test
            if stop is None or not stop.is_set():
                log(f"{v.name}: {TESTS.get(test, 'test not recognized')}")
                if found is not None:
                    found(v, test)
    if changed:
        try:
            cache_f.parent.mkdir(parents=True, exist_ok=True)
            cache_f.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        except OSError:
            pass
    return out


# ---------------------------------------------------------------------------- runner


def _no_window() -> int:
    from .hidden import NO_WINDOW

    return NO_WINDOW


def run_job(job: Job, log: Callable[[str], None], stop: threading.Event | None = None,
            progress: Callable[[int, int], None] | None = None) -> bool:
    """Run steps in order, streaming output to `log`. Returns True if all succeeded.
    A step that fails for one video (Step.of) is noted in job.failed and the other videos go on (before, one damaged video stopped all after it), unless the first two videos both fail: then it is not the video.
    Tracking steps (fast_track.py) print "PROGRESS <frames done> <frames in the video>" about every 2 s:
    those lines go to `progress(done, total)` (if given), never to the log."""
    stop = stop or threading.Event()
    env = dict(os.environ, PYTHONUNBUFFERED="1", NO_COLOR="1", TERM="dumb", PYTHONIOENCODING="utf-8",
               TADPOLE_PROGRESS="1")
    finished: set[Path] = set()

    def go_on(step: Step) -> bool:
        """After a failed step: go on with the other videos?"""
        if step.of is None:
            return False
        if step.of not in job.failed:
            job.failed.append(step.of)
        others = {s.of for s in job.steps[n:] if s.of is not None} - set(job.failed)
        if len(job.failed) >= 2 and not finished - set(job.failed):
            log("Two videos failed and none worked: stopped, because the videos are not the reason.")
            return False
        if others:
            log(f"{step.of.name} is left out; the other videos go on.")
        return True

    for n, step in enumerate(job.steps, 1):
        if stop.is_set():
            log("Stopped by user.")
            return False
        if step.of is not None and step.of in job.failed:
            continue
        log(f"\n=== Step {n}/{len(job.steps)}: {step.title}")
        if step.func is not None:
            try:
                step.func(log)
            except Exception as e:  # noqa: BLE001
                log(f"ERROR: {e}")
                if not go_on(step):
                    return False
                continue
            if step.of is not None:
                finished.add(step.of)
            continue
        proc = subprocess.Popen(step.argv, cwd=step.cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", env=env,
                                creationflags=_no_window())
        watcher = threading.Thread(target=_kill_on_stop, args=(proc, stop), daemon=True)
        watcher.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            line = ANSI.sub("", line.rstrip("\n"))
            line = line.split("\r")[-1]  # progress bars redraw with carriage returns
            if line.startswith("PROGRESS "):
                if progress is not None:
                    try:
                        done, total = (int(x) for x in line.split()[1:3])
                        progress(done, total)
                    except (ValueError, IndexError):
                        pass
                continue
            if line.strip():
                log(line)
        rc = proc.wait()
        if stop.is_set():
            log("Stopped by user.")
            return False
        if rc != 0:
            log(f"ERROR: step failed (exit code {rc}).")
            if not go_on(step):
                return False
    job.went_through = True
    if job.failed:
        log(f"\nFinished, without {', '.join(v.name for v in job.failed)}.")
        return False
    log("\nAll steps finished.")
    return True


def _kill_on_stop(proc: subprocess.Popen, stop: threading.Event) -> None:
    while proc.poll() is None:
        if stop.wait(0.5):
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True,
                               creationflags=_no_window())
            else:
                proc.kill()
            return
