"""Starting training from an earlier model (tune_config --init-from / train_job(init_from=...)) and
the hand-label checks of merge_training_labels.py."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from tadpole_behavior import sleap_ops as ops

REAL_SCRIPTS = Path(__file__).resolve().parents[2] / "tracking" / "scripts"
UNET = {"in_channels": 1, "kernel_size": 3, "filters": 24, "filters_rate": 1.5, "max_stride": 16,
        "stem_stride": None, "middle_block": True, "up_interpolate": True, "stacks": 1,
        "convs_per_block": 2, "output_stride": 2}
OLD_PARTS = ["left eye", "right eye", "gut", "tail end", "melanocyte"]
NEW_PARTS = ["left eye", "right eye", "gut", "tail mid", "tail end"]


def _head(kind, parts):
    c = {"anchor_part": "gut", "sigma": 2.5, "output_stride": 2}
    if kind == "centered_instance":
        c["part_names"] = parts
    return {kind: {"confmaps": c}}


def _model_cfg(kind, parts, unet):
    return {"model_config": {"pretrained_backbone_weights": None, "pretrained_head_weights": None,
                             "backbone_config": {"unet": unet, "convnext": None},
                             "head_configs": _head(kind, parts)}}


@pytest.fixture()
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(tmp_path))
    scripts = tmp_path / "tracking" / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy(REAL_SCRIPTS / "tune_config.py", scripts)
    for kind in ("centroid", "centered_instance"):
        run = tmp_path / "tracking" / "runs" / f"old_{kind}"
        run.mkdir(parents=True)
        (run / "best.ckpt").write_bytes(b"x")
        (run / "training_config.yaml").write_text(yaml.safe_dump(_model_cfg(kind, OLD_PARTS, UNET)))
    return tmp_path


def _new_configs(root: Path, parts, unet) -> Path:
    d = root / "tracking" / "configs" / "new"
    d.mkdir(parents=True, exist_ok=True)
    for kind in ("centroid", "centered_instance"):
        (d / f"new_{kind}.yaml").write_text(yaml.safe_dump(_model_cfg(kind, parts, unet)))
    return d / "new"


def _load(prefix: Path, kind: str) -> dict:
    return yaml.safe_load(prefix.with_name(f"new_{kind}.yaml").read_text())["model_config"]


def test_init_from_other_skeleton(project):
    # auto-config leaves some keys empty: that must not count as a different network
    sparse = dict(UNET, middle_block=None, up_interpolate=None, stacks=None, convs_per_block=None)
    prefix = _new_configs(project, NEW_PARTS, sparse)
    log = []
    ops._tune(prefix, log.append, "old")
    c, i = _load(prefix, "centroid"), _load(prefix, "centered_instance")
    ckpt_c = str((project / "tracking" / "runs" / "old_centroid" / "best.ckpt").resolve())
    assert c["pretrained_backbone_weights"] == ckpt_c and c["pretrained_head_weights"] == ckpt_c
    assert i["pretrained_backbone_weights"].endswith("old_centered_instance\\best.ckpt") or \
        i["pretrained_backbone_weights"].endswith("old_centered_instance/best.ckpt")
    assert i["pretrained_head_weights"] is None  # tail mid / tail end replace tail end / melanocyte
    assert i["backbone_config"]["unet"] == UNET
    assert "whole model" in log[0] and "feature layers only" in log[1]
    assert not any("network size" in m for m in log)


def test_init_from_same_skeleton_takes_head(project):
    prefix = _new_configs(project, OLD_PARTS, dict(UNET, filters=32))
    log = []
    ops._tune(prefix, log.append, "old")
    i = _load(prefix, "centered_instance")
    assert i["pretrained_head_weights"] is not None
    assert i["backbone_config"]["unet"]["filters"] == 24  # earlier model's size so its weights fit
    assert "network size taken from the earlier model" in log[1]


def test_train_job_checks_init_from(project, tmp_path, monkeypatch):
    exe = tmp_path / "sleap-nn.exe"
    exe.write_bytes(b"")
    monkeypatch.setattr(ops, "find_sleap", lambda: ops.SleapTools(exe, exe, exe))
    labels = tmp_path / "x.slp"
    labels.write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        ops.train_job(labels, "new", init_from="missing")
    with pytest.raises(ValueError):
        ops.train_job(labels, "new", tune=False, init_from="old")
    with pytest.raises(ValueError):
        ops.train_job(labels, "old", init_from="old")
    job = ops.train_job(labels, "new", init_from="old")
    assert any("start from old" in s.title for s in job.steps)
    assert ops.newest_model() == "old"


# ----------------------------------------------------------------------- hand-label checks


@pytest.fixture(scope="module")
def check_instance():
    spec = importlib.util.spec_from_file_location("merge_training_labels", REAL_SCRIPTS / "merge_training_labels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check_instance


# facing up the image (-y); seen from above the tadpole's own left eye is at smaller x
GOOD = np.array([[95, 80], [105, 80], [100, 90], [100, 115], [100, 140]], float)


def test_good_label_passes(check_instance):
    pts, swapped, problems = check_instance(GOOD, NEW_PARTS, (200, 200))
    assert not swapped and problems == [] and np.allclose(pts, GOOD)


def test_swapped_eyes_fixed_in_any_direction(check_instance):
    rng = np.random.default_rng(1)
    for a in rng.uniform(0, 2 * np.pi, 50):
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        q = (GOOD - GOOD[2]) @ R.T + 500
        assert not check_instance(q, NEW_PARTS)[1]
        pts, swapped, _ = check_instance(q[[1, 0, 2, 3, 4]], NEW_PARTS)
        assert swapped and np.allclose(pts, q)


def test_tail_problems_flagged(check_instance):
    assert check_instance(GOOD[[0, 1, 2, 4, 3]], NEW_PARTS)[2]  # tail mid / tail end swapped
    bent = GOOD.copy()
    bent[3], bent[4] = [110, 110], [125, 100]  # strong C-bend is fine
    assert check_instance(bent, NEW_PARTS)[2] == []
    hidden = GOOD.copy()
    hidden[3:] = np.nan  # tail not visible: nothing to check
    assert check_instance(hidden, NEW_PARTS)[2] == []
    off = GOOD.copy()
    off[4] = [100, 260]
    assert any("off the image" in p for p in check_instance(off, NEW_PARTS, (200, 200))[2])
