"""The check without the model for large changes in the picture (scene_check.py)."""
import numpy as np
import pandas as pd

from tadpole_behavior import scene_check as sc


def test_stretches_join_close_samples_and_keep_the_peak():
    samples = [(60, 0.001), (61, 0.002), (62, 0.20), (63, 0.35), (65, 0.10), (70, 0.001), (90, 0.05), (91, 0.001)]
    st = sc.changed_stretches(samples)
    assert st == [{"start": 62, "end": 65, "peak": 0.35}, {"start": 90, "end": 90, "peak": 0.05}]
    assert sc.changed_stretches([(t, 0.002) for t in range(60, 960)]) == []  # a tadpole alone is not a change


def test_scene_change_reaches_the_trials_own_files(tmp_path, monkeypatch):
    """The scene check runs before the trial's own files are written (analyze_pose's before_writing): its row, its
    two numbers and its warning are in the trial's summary.csv, times_to_check.csv, warnings.json and report page."""
    import json

    from tadpole_behavior import pipeline
    from tadpole_behavior.arena import auto_zones, detect_arena
    from tadpole_behavior.config import AnalysisParams
    from tadpole_behavior.synthetic import simulate
    from tadpole_behavior.video_health import Pictures

    monkeypatch.setattr(sc, "changed_stretches", lambda s: [{"start": 2.0, "end": 5.0, "peak": 0.67}])
    t = simulate(duration_s=20, seed=6, roi="quadrant", assay="light_dark")
    lay = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    gray = t.background.mean(axis=2).astype(np.uint8)
    looked = Pictures(np.stack([gray + np.uint8(k % 2) for k in range(20)]), None, np.arange(20) * 30, 1.0)
    res = pipeline.analyze_pose(
        t.pose, lay, AnalysisParams(), "scene", tmp_path, t.background, make_plots=False,
        before_writing=lambda r, o: pipeline._video_checks(r, looked, t.background))
    s = pd.read_csv(tmp_path / "scene.summary.csv").iloc[0]
    assert s["qc_scene_changes"] == 1 and s["qc_scene_changed_s"] == 3.0
    assert s["n_times_to_check"] == res.metrics["n_times_to_check"] == len(res.checks)
    rows = pd.read_csv(tmp_path / "scene.times_to_check.csv")
    assert len(rows) == len(res.checks) and "scene_change" in set(rows["kind"])
    warned = json.loads((tmp_path / "scene.warnings.json").read_text(encoding="utf-8"))
    assert any("large part of the picture changed" in w for w in warned)
    assert "large part of the picture changed" in (tmp_path / "scene.report.html").read_text(encoding="utf-8")
