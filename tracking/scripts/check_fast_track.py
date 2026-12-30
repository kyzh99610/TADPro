"""Compare two prediction files of the same frames (e.g. fast_track.py vs plain sleap-track).

    python check_fast_track.py A.slp B.slp

Prints, per node, the median and maximum distance between the two files' points (pixels in
the original video) and how many frames have a tadpole in one file but not the other.
"""

from __future__ import annotations

import sys

import numpy as np
import sleap_io as sio


def points_by_frame(path: str) -> tuple[dict[int, np.ndarray], dict[int, float], list[str]]:
    labels = sio.load_slp(path)
    out, scores = {}, {}
    for lf in labels.labeled_frames:
        if lf.instances:
            best = max(lf.instances, key=lambda i: getattr(i, "score", 0.0) or 0.0)
            out[lf.frame_idx] = best.numpy()
            scores[lf.frame_idx] = float(getattr(best, "score", np.nan) or np.nan)
    return out, scores, [n.name for n in labels.skeletons[0].nodes]


def main(a: str, b: str) -> int:
    pa, sa, nodes = points_by_frame(a)
    pb, _, _ = points_by_frame(b)
    common = sorted(set(pa) & set(pb))
    print(f"frames with a tadpole: {len(pa)} vs {len(pb)}, in both: {len(common)}")
    if not common:
        return 1
    d = np.linalg.norm(np.stack([pa[f] for f in common]) - np.stack([pb[f] for f in common]), axis=-1)
    for j, name in enumerate(nodes):
        col = d[:, j]
        ok = np.isfinite(col)
        if ok.any():
            print(f"  {name:12s} median {np.median(col[ok]):6.3f} px   p99 {np.percentile(col[ok], 99):6.3f}"
                  f"   max {col[ok].max():7.3f}   (n={ok.sum()})")
        else:
            print(f"  {name:12s} not predicted")
    worst = np.nanmax(d, axis=1)
    off = worst > 0.5
    sc = np.array([sa[f] for f in common])
    print(f"frames where any point differs by > 0.5 px: {off.sum()} of {len(common)}"
          + (f"; their median instance score {np.nanmedian(sc[off]):.2f}"
             f" (all frames {np.nanmedian(sc):.2f})" if off.any() else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
