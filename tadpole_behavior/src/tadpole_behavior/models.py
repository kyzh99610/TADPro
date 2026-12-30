"""Share a trained tracking model between computers as one .zip file.

    tadpole model export tadpole_v3                 -> tadpole_v3.model.zip (about 30 MB)
    tadpole model import tadpole_v3.model.zip [--recommend]
    tadpole model list

The trained weights are not kept in git (they are large), so a fresh copy of the project has no
model. A model file holds what tracking needs from both runs (centroid and centered instance):
best.ckpt, training_config.yaml, initial_config.yaml, training_log.csv and the metrics. It leaves
out the training labels (labels_*.slp, which hold pictures from the lab's videos) and last.ckpt.
model_manifest.json inside lists every file with its SHA-256, so a damaged download is caught.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime
from pathlib import Path

from .sleap_ops import RECOMMENDED_FILE, default_model_named, list_models, model_per_test, recommended_model, tracking_dir

PARTS = ("centroid", "centered_instance")
KEEP = ("best.ckpt", "training_config.yaml", "initial_config.yaml", "training_log.csv")
KEEP_GLOB = ("metrics.*.json",)
MANIFEST = "model_manifest.json"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _files(run: Path) -> list[Path]:
    out = [run / k for k in KEEP if (run / k).exists()]
    for g in KEEP_GLOB:
        out += sorted(run.glob(g))
    return out


def export_model(name: str, out: str | Path | None = None, note: str = "") -> Path:
    """Write <name>.model.zip (or `out`). Returns its path."""
    runs = tracking_dir() / "runs"
    if name not in list_models():
        raise FileNotFoundError(f"No model '{name}' in {runs} (models here: {', '.join(list_models()) or 'none'})")
    out = Path(out) if out else Path.cwd() / f"{name}.model.zip"
    files = []
    for part in PARTS:
        run = runs / f"{name}_{part}"
        if not (run / "best.ckpt").exists():
            raise FileNotFoundError(f"{run} has no best.ckpt (training did not finish?)")
        files += [(f, f"{name}_{part}/{f.name}") for f in _files(run)]
    manifest = {"model": name, "exported": datetime.now().isoformat(timespec="seconds"), "note": note,
                "recommended_here": recommended_model() == name,
                "used_for_tests_here": [t for t, n in model_per_test().items() if n == name],
                "files": {arc: {"sha256": _sha256(f), "bytes": f.stat().st_size} for f, arc in files}}
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f, arc in files:
            z.write(f, arc)
        z.writestr(MANIFEST, json.dumps(manifest, indent=1))
    return out


def import_model(zip_path: str | Path, recommend: bool | None = False, force: bool = False) -> str:
    """Unpack a model file into tracking/runs after checking every file. Returns the model name.
    recommend: True = make it the default model (first line of recommended_model.txt); None = only
    if that file names no default model yet (the app's import button: importing the green/light
    model must not replace the light/dark default, even on a fresh copy where the default model is
    not installed yet; until it is, the newest installed model stands in); False = never."""
    zip_path = Path(zip_path)
    runs = tracking_dir() / "runs"
    with zipfile.ZipFile(zip_path) as z:
        try:
            manifest = json.loads(z.read(MANIFEST))
        except KeyError:
            raise ValueError(f"{zip_path.name} is not a model file (no {MANIFEST} inside)") from None
        name = manifest["model"]
        for arc in z.namelist():  # nothing may be written outside the two run folders
            if arc != MANIFEST and not any(arc.startswith(f"{name}_{p}/") and "/" not in arc[len(name) + len(p) + 2:]
                                           for p in PARTS):
                raise ValueError(f"unexpected file in {zip_path.name}: {arc}")
        for arc, info in manifest["files"].items():
            if hashlib.sha256(z.read(arc)).hexdigest() != info["sha256"]:
                raise ValueError(f"{arc} in {zip_path.name} is damaged (checksum differs): download it again")
        targets = [runs / f"{name}_{p}" for p in PARTS]
        if any((t / "best.ckpt").exists() for t in targets) and not force:
            raise FileExistsError(f"Model '{name}' is already installed in {runs}. Use --force to replace it.")
        runs.mkdir(parents=True, exist_ok=True)
        for arc in manifest["files"]:
            dest = runs / arc
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(arc))
    if recommend is None:
        recommend = default_model_named() is None
    if recommend:
        set_recommended(name)
    return name


def set_recommended(name: str) -> None:
    """Make `name` the app's default model in tracking/runs/recommended_model.txt: it replaces the
    default named there (the first plain model name, normally line 1), or goes on a new first line if
    there is none. Every other line (each test's model, retired models, explanations) is kept."""
    p = tracking_dir() / "runs" / RECOMMENDED_FILE
    lines = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
    for i, ln in enumerate(lines):
        s = ln.split("#", 1)[0].strip()
        if s and ":" not in s:
            lines[i] = name
            break
    else:
        lines.insert(0, name)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
