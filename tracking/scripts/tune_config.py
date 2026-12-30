"""Apply single-tadpole settings to sleap-nn auto-generated top-down configs.

Run with SLEAP's own Python (train_topdown.ps1 does this):
    python tune_config.py <prefix>   # edits <prefix>_centroid.yaml and <prefix>_centered_instance.yaml
    python tune_config.py <prefix> --init-from <tracking/runs/earlier_model>   # fine-tune (see below)

--init-from (train_topdown.ps1 -InitFrom <model>): start from an earlier model's weights instead of
random ones. The network has already learned what a tadpole looks like, so training converges in
a fraction of the epochs. The centroid model (finds the gut) is taken over whole. The
centered-instance model keeps its feature layers; its output layer is taken over only when the
skeleton is the same (same points, same order), otherwise it is learned anew. If sleap-nn's
auto-config picks a different network size for the new labels, the earlier model's size is used
so its weights fit.

Why each setting (one small animal, filmed from above, on light / dark / green screens):
  * rotation +-180 deg  - a tadpole seen from above can face any direction; SLEAP's default
                          (+-15 deg) leaves most headings unseen during training.
  * scale 0.85-1.15     - tadpoles grow between stages / camera height varies slightly.
  * brightness/contrast - the same animal must be found over a light ROI, a dark background
    + mild noise          and a green ROI; intensity augmentation makes that robust.
  * grayscale input     - features should not depend on the stimulus colour.
  * anchor = gut        - most reliably visible part; stable crop centre.
  * hard keypoint mining (centered instance) - focuses training on difficult nodes
                          (eyes, tail tip) instead of the easy gut.
  * cache images on disk + 4 data-loader workers - augmentation runs on the CPU; with one
                          loader (RAM cache) the GPU sat ~30% busy on 2704x2704 frames. A disk
                          cache lets several workers share the images without copying them
                          into each worker's memory.
  * early-stopping patience 15 with LR-plateau patience 5 - lets the learning-rate
                          schedule act before training stops (both were 5 by default).
  * negative frames on   - frames decided to show no tadpole (an empty frame in the labelling
                          project, saved as is_negative by merge_training_labels.py) train
                          all-zero confidence maps: e.g. a mark on the dish wall while the
                          tadpole is in the dark (round 5). Before that, the merge
                          dropped empty frames, so no model had ever seen one.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ANCHOR = "gut"
# loss weight of the negative (empty) training frames
DEFAULT_NEGATIVE_WEIGHT = 0.25

COMMON = {
    "data_config": {
        "data_pipeline_fw": "torch_dataset_cache_img_disk",
        "preprocessing": {"ensure_grayscale": True, "ensure_rgb": False},
        "use_augmentations_train": True,
        "use_negative_frames": True,
        "augmentation_config": {
            "geometric": {
                "rotation_min": -180.0, "rotation_max": 180.0, "rotation_p": 1.0,
                "scale_min": 0.85, "scale_max": 1.15, "scale_p": 1.0,
            },
            "intensity": {
                "brightness_min": 0.7, "brightness_max": 1.3, "brightness_p": 0.5,
                "contrast_min": 0.7, "contrast_max": 1.3, "contrast_p": 0.5,
                "gaussian_noise_mean": 0.0, "gaussian_noise_std": 0.02, "gaussian_noise_p": 0.2,
            },
        },
    },
    "trainer_config": {
        "train_data_loader": {"num_workers": 4},
        "val_data_loader": {"num_workers": 2},
        "max_epochs": 200,
        "early_stopping": {"stop_training_on_plateau": True, "patience": 15, "min_delta": 1.0e-6},
        "visualize_preds_during_training": True,
    },
}

PER_MODEL = {
    "centroid": {
        "model_config": {"head_configs": {"centroid": {"confmaps": {"anchor_part": ANCHOR}}}},
        "trainer_config": {"train_data_loader": {"batch_size": 4}, "val_data_loader": {"batch_size": 4}},
    },
    "centered_instance": {
        "model_config": {"head_configs": {"centered_instance": {"confmaps": {"anchor_part": ANCHOR}}}},
        "trainer_config": {
            "train_data_loader": {"batch_size": 8},
            "val_data_loader": {"batch_size": 8},
            "online_hard_keypoint_mining": {"online_mining": True},
        },
    },
}


def deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def init_from(cfg: dict, kind: str, prev_run: Path) -> str:
    """Point cfg at an earlier model's weights (prev_run = tracking/runs/<model>_<kind>)."""
    ckpt = prev_run / "best.ckpt"
    prev_cfg = prev_run / "training_config.yaml"
    if not (ckpt.exists() and prev_cfg.exists()):
        raise FileNotFoundError(f"no trained model at {prev_run} (best.ckpt + training_config.yaml)")
    prev = yaml.safe_load(prev_cfg.read_text(encoding="utf-8"))["model_config"]
    mc = cfg["model_config"]
    notes = []

    # auto-config leaves some keys empty (training fills in defaults): compare only keys set in both
    new_bb = mc["backbone_config"].get("unet") or {}
    old_bb = prev["backbone_config"].get("unet") or {}
    if any(new_bb.get(k) is not None and old_bb.get(k) is not None and new_bb[k] != old_bb[k] for k in new_bb):
        notes.append("network size taken from the earlier model")
    mc["backbone_config"] = prev["backbone_config"]  # identical layout, so the weights fit
    mc["pretrained_backbone_weights"] = str(ckpt.resolve())
    head = mc["head_configs"][kind]["confmaps"]
    prev_head = ((prev["head_configs"].get(kind) or {}).get("confmaps")) or {}
    if (head.get("part_names") == prev_head.get("part_names")
            and head.get("anchor_part") == prev_head.get("anchor_part")):
        mc["pretrained_head_weights"] = str(ckpt.resolve())
        notes.append("whole model")
    else:
        mc["pretrained_head_weights"] = None
        notes.append("feature layers only (different skeleton)")
    return f"starts from {prev_run.name}: " + ", ".join(notes)


def split_with_negatives(cfg: dict, out_dir: Path) -> str | None:
    """sleap-nn's own train/val split keeps only frames with a labelled tadpole, so negative frames
    (is_negative) would be dropped before training sees them. When the training labels hold negatives and no
    validation file is set, split here instead: a fixed 1 in 10 of the labelled frames (by video name and
    frame) for validation, the rest plus EVERY negative frame for training. Both models use the same files.
    Returns a note, or None when nothing was done."""
    import zlib

    import sleap_io as sio

    dc = cfg["data_config"]
    if not dc.get("use_negative_frames") or dc.get("val_labels_path") or not dc.get("train_labels_path"):
        return None
    paths = dc["train_labels_path"]
    paths = [paths] if isinstance(paths, str) else list(paths)
    if len(paths) != 1:
        return None
    src = Path(paths[0])
    train_p, val_p = out_dir / f"{src.stem}.train_split.slp", out_dir / f"{src.stem}.val_split.slp"
    if not (train_p.exists() and val_p.exists()):
        lab = sio.load_slp(str(src), open_videos=False)
        neg = [lf for lf in lab.labeled_frames if getattr(lf, "is_negative", False)]
        if not neg:
            return None
        pos = [lf for lf in lab.labeled_frames if lf.user_instances]
        n = max(2, round(1 / max(float(dc.get("validation_fraction") or 0.1), 1e-6)))

        def is_val(lf) -> bool:
            return zlib.crc32(f"{Path(lf.video.filename).name.lower()}:{lf.frame_idx}".encode()) % n == 0

        val = [lf for lf in pos if is_val(lf)]
        train = [lf for lf in pos if not is_val(lf)] + neg
        kw = dict(videos=lab.videos, skeletons=lab.skeletons)
        sio.save_slp(sio.Labels(labeled_frames=train, **kw), str(train_p))
        sio.save_slp(sio.Labels(labeled_frames=val, **kw), str(val_p))
    dc["train_labels_path"] = [str(train_p)]
    dc["val_labels_path"] = [str(val_p)]
    return f"own train/val split with the negative frames in training ({train_p.name}, {val_p.name})"


def tune(path: Path, kind: str, init_prefix: Path | None = None) -> str:
    """Apply the tadpole settings to one config; init_prefix = tracking/runs/<model> to fine-tune.
    The loss weight of the negative (empty) frames is 0.25 by default: with weight 1 a
    model can learn to doubt a tadpole resting at the wall. The environment variable TADPOLE_NEGATIVE_WEIGHT overrides it; 0 = negative frames off."""
    import os

    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    deep_update(cfg, yaml.safe_load(yaml.safe_dump(COMMON)))  # deep copy
    deep_update(cfg, yaml.safe_load(yaml.safe_dump(PER_MODEL[kind])))
    w = os.environ.get("TADPOLE_NEGATIVE_WEIGHT", str(DEFAULT_NEGATIVE_WEIGHT))
    if w is not None:
        if float(w) <= 0:
            cfg["data_config"]["use_negative_frames"] = False
        else:
            cfg["data_config"]["negative_loss_weight"] = float(w)
    skel_nodes = cfg["model_config"]["head_configs"].get("centered_instance") or {}
    parts = (skel_nodes.get("confmaps") or {}).get("part_names")
    if parts and ANCHOR not in parts:
        raise ValueError(f"anchor '{ANCHOR}' not in skeleton nodes {parts}")
    msg = f"tuned {path.name}"
    note = split_with_negatives(cfg, path.parent)
    if note:
        msg += "; " + note
    if init_prefix is not None:
        msg += "; " + init_from(cfg, kind, init_prefix.with_name(f"{init_prefix.name}_{kind}"))
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(msg)
    return msg


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", type=Path, help="config prefix: <dir>/<name> (edits <name>_centroid.yaml ...)")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="tracking/runs/<model> of an earlier model to start from (fine-tuning)")
    a = ap.parse_args()
    try:
        for kind in ("centroid", "centered_instance"):
            tune(a.prefix.with_name(f"{a.prefix.name}_{kind}.yaml"), kind, a.init_from)
    except (FileNotFoundError, ValueError) as e:
        # As a script (train_topdown.ps1): the message on stderr and exit code 1. As a library (the
        # app's Train tab, via sleap_ops._tune) these stay normal exceptions, never SystemExit, which
        # would end the app's worker thread without a message.
        sys.exit(f"tune_config.py: {e}")
