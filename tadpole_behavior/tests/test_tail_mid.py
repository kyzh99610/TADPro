"""The optional "tail mid" node (skeleton from round 2 on) gives the tail's curvature."""

import numpy as np
import pytest

from tadpole_behavior.arena import auto_zones, detect_arena
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.io import PoseData
from tadpole_behavior.pipeline import analyze_pose
from tadpole_behavior.synthetic import simulate


def test_tail_mid_gives_tail_curvature():
    t = simulate(duration_s=120, seed=3, roi="quadrant", assay="green_light")
    layout = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    P, S = t.pose.points, t.pose.scores
    names = t.pose.node_names
    le, re_, gut, tail = (P[:, names.index(n)] for n in ("left eye", "right eye", "gut", "tail end"))
    d = tail - gut
    half = d / 2
    mid = gut + half
    a = np.radians(25.0)  # the back half of the tail bent by 25 deg
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    curved_tail = mid + half @ rot.T
    pts = np.stack([le, re_, gut, mid, curved_tail], axis=1)
    sc = np.stack([S[:, names.index(n)] for n in ("left eye", "right eye", "gut", "tail end", "tail end")], axis=1)
    pose = PoseData(pts, sc, ["left eye", "right eye", "gut", "tail mid", "tail end"], t.pose.fps, None,
                    t.pose.frame_shape)
    res = analyze_pose(pose, layout, AnalysisParams(), "curved", None)
    assert res.metrics["mean_abs_tail_curve_deg"] == pytest.approx(25.0, abs=5.0)
    assert "tail_curve_deg" in res.frames
    curve = res.frames["tail_curve_deg"].to_numpy()
    assert np.nanmedian(np.abs(curve)) == pytest.approx(25.0, abs=3.0)

    # first skeleton (no tail mid): the tail-curvature metrics are empty, the rest still works
    res0 = analyze_pose(t.pose, layout, AnalysisParams(), "straight", None)
    assert np.isnan(res0.metrics["mean_abs_tail_curve_deg"])
    assert np.isfinite(res0.metrics["mean_abs_bend_deg"])
