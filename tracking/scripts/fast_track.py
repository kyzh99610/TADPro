"""`sleap-track`, but faster: frame resizing on the GPU and no wasted padding.

Run it with SLEAP's own Python, with exactly the same arguments as `sleap-track`:
    python fast_track.py VIDEO -m CENTROID_MODEL -m INSTANCE_MODEL -n 2 -o OUT.slp
(-n 2, two detections per frame, is what the app and track_list.ps1 use; see lookalike.py.)

What plain sleap-nn 0.3.4 (legacy top-down pipeline) does with every frame:
  1. scale it and pad it to the training box (2704 x 2704 here, because the training videos
     include portrait recordings);
  2. convert it to grayscale;
  3. halve it for the centroid model.
All three steps run on the CPU, and only the result goes to the GPU.

Profiling a real run showed 72% of the time in those CPU steps, with the GPU ~30% busy
(about 15 frames/s). A landscape 2704x1520 frame padded to 2704x2704 is also 44% empty, and
the centroid network still processes those pixels. This wrapper changes two things:
  * Each decoded frame moves to the GPU before step 1, so all three steps and the crops for
    the instance model run there.
  * The frame is scaled by exactly the same factor as before (the one the training box
    implies). It is padded only to its own shape, though: 2704x1520 stays 2704x1520 and
    1920x1080 becomes 2704x1521.
Both networks are fully convolutional and see the same pixels at the same scale, so models,
weights, crop positions and outputs are unchanged. check_fast_track.py compares the points
with plain `sleap-track` on the same frames; they agree to < 0.01 px.
Without a CUDA GPU only the padding change applies. For a labels project (.slp input, e.g.
predicting suggested frames) the full training box is kept, because one batch can then mix
videos of different sizes.
"""

from __future__ import annotations

import os
import sys
import time

import torch
import torch.nn.functional as F
import torchvision.transforms.v2.functional as tvf

import sleap_nn.inference.predictors as _predictors
from sleap_nn.data.resizing import compute_eff_scale

_orig_sizematcher = _predictors.apply_sizematcher

# Pad to a multiple of this, so the centroid model's 0.5x resize and its stride-16 network
# divide the frame exactly (as they do for the full 2704 x 2704 box).
PAD_MULTIPLE = 64
FULL_PAD = os.environ.get("FAST_TRACK_FULL_PAD") == "1"  # diagnostics: keep the training box
# The app sets TADPOLE_PROGRESS=1: then a line "PROGRESS <frames done> <frames in the video>" is printed
# about every 2 s, for its progress bar. apply_sizematcher runs once for every video frame.
PROGRESS = os.environ.get("TADPOLE_PROGRESS") == "1"
_prog = {"done": 0, "total": 0, "last": 0.0}
# A video whose frames stop coming before its end is not tracked: the run fails instead of being saved as done. A few frames short of the container's count is normal.
COMPLETE = 0.98


def _progress():
    now = time.monotonic()
    if now - _prog["last"] >= 2.0:
        _prog["last"] = now
        print(f"PROGRESS {_prog['done']} {_prog['total']}", flush=True)


def stopped_early(done: int, total: int) -> bool:
    """True when fewer than COMPLETE of the video's frames were read (total 0 = unknown: no check)."""
    return total > 0 and done < COMPLETE * total


def _fast_sizematcher(image, max_height=None, max_width=None):
    _prog["done"] += int(image.shape[0]) if image.ndim == 4 else 1  # frames read (a batch counts each frame)
    if PROGRESS:
        _progress()
    if torch.cuda.is_available() and not image.is_cuda:
        image = image.to("cuda", non_blocking=True)
    if FULL_PAD or max_height is None or max_width is None:
        return _orig_sizematcher(image, max_height, max_width)
    h, w = image.shape[-2:]
    s = compute_eff_scale((h, w), (max_height, max_width))  # same scale as plain sleap-track
    th, tw = int(round(h * s)), int(round(w * s))
    if (th, tw) != (h, w):
        image = tvf.resize(image, size=(th, tw))
    image = F.pad(image, (0, -tw % PAD_MULTIPLE, 0, -th % PAD_MULTIPLE), mode="constant")
    return image, s


_predictors.apply_sizematcher = _fast_sizematcher


def main() -> int:
    global FULL_PAD
    from sleap.legacy_cli_adaptors import track_command

    # A labels project (.slp) can mix videos of different sizes in one batch: keep the common
    # training box then (frames are still resized on the GPU).
    if sys.argv[1:] and sys.argv[1].lower().endswith(".slp"):
        FULL_PAD = True
    whole_video = bool(sys.argv[1:]) and not sys.argv[1].lower().endswith(".slp") and "--frames" not in sys.argv
    if whole_video:
        try:  # frames in the video: for the progress line and the completeness check
            import sleap_io as sio

            _prog["total"] = int(sio.load_video(sys.argv[1]).shape[0])
        except Exception:  # noqa: BLE001 - both are optional
            pass
    sys.argv[0] = "sleap-track"
    try:
        code = track_command()  # a click command: it ends by exiting, so the check below catches that
    except SystemExit as e:
        code = e.code
    if code in (0, None) and whole_video and stopped_early(_prog["done"], _prog["total"]):
        print(f"ERROR: tracking stopped early: {_prog['done']} of {_prog['total']} frames were read from "
              f"{sys.argv[1]}. The tracking file is not complete; track the video again.", file=sys.stderr, flush=True)
        return 3
    return code


if __name__ == "__main__":
    sys.exit(main())
