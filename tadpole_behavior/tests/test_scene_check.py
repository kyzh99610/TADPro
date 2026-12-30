"""The check without the model for large changes in the picture (scene_check.py)."""
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior import scene_check as sc
from tadpole_behavior.review import _clock

FFMPEG = shutil.which("ffmpeg")


def test_stretches_join_close_samples_and_keep_the_peak():
    samples = [(60, 0.001), (61, 0.002), (62, 0.20), (63, 0.35), (65, 0.10), (70, 0.001), (90, 0.05), (91, 0.001)]
    st = sc.changed_stretches(samples)
    assert st == [{"start": 62, "end": 65, "peak": 0.35}, {"start": 90, "end": 90, "peak": 0.05}]
    assert sc.changed_stretches([(t, 0.002) for t in range(60, 960)]) == []  # a tadpole alone is not a change


def test_stretches_become_rows_to_check():
    checks = pd.DataFrame([{"what": "Tadpole lost", "video_from": "2:00.0", "kind": "lost"}])
    out = sc.add_to_checks(checks, [{"start": 62.0, "end": 65.0, "peak": 0.35}], 30.0, _clock)
    row = out.iloc[-1]
    assert len(out) == 2 and row["kind"] == "scene_change" and row["video_from"] == "1:02.0"
    assert row["seconds"] == 3.0 and "35%" in row["details"] and row["video_frame_from"] == 1860


def test_scene_change_reaches_the_trials_own_files(tmp_path, monkeypatch):
    """The scene check runs before the trial's own files are written (analyze_pose's before_writing): its row, its
    two numbers and its warning are in the trial's summary.csv, times_to_check.csv, warnings.json and report page."""
    import json

    from tadpole_behavior import pipeline
    from tadpole_behavior.arena import auto_zones, detect_arena
    from tadpole_behavior.config import AnalysisParams
    from tadpole_behavior.synthetic import simulate

    monkeypatch.setattr(sc, "check", lambda *a, **k: {"stretches": [{"start": 2.0, "end": 5.0, "peak": 0.67}]})
    t = simulate(duration_s=20, seed=6, roi="quadrant", assay="light_dark")
    lay = auto_zones(t.background, detect_arena(t.background, t.arena.diameter_mm))
    res = pipeline.analyze_pose(
        t.pose, lay, AnalysisParams(), "scene", tmp_path, t.background, make_plots=False,
        before_writing=lambda r, o: pipeline._scene_check(r, tmp_path / "scene.mp4", t.background, o, "scene"))
    s = pd.read_csv(tmp_path / "scene.summary.csv").iloc[0]
    assert s["qc_scene_changes"] == 1 and s["qc_scene_changed_s"] == 3.0
    assert s["n_times_to_check"] == res.metrics["n_times_to_check"] == len(res.checks)
    rows = pd.read_csv(tmp_path / "scene.times_to_check.csv")
    assert len(rows) == len(res.checks) and rows["kind"].iloc[-1] == "scene_change"
    warned = json.loads((tmp_path / "scene.warnings.json").read_text(encoding="utf-8"))
    assert any("large part of the picture changed" in w for w in warned)
    assert "large part of the picture changed" in (tmp_path / "scene.report.html").read_text(encoding="utf-8")


@pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")
def test_scan_finds_a_hand_sized_change(tmp_path):
    """A grey dish picture with a dark tadpole-sized dot; from 4 s to 6 s a large white patch (a hand) covers it."""
    video = tmp_path / "trial.mp4"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "color=c=gray:s=320x240:r=10:d=10", "-vf",
                    "drawbox=x=150:y=110:w=4:h=4:color=black:t=fill,"
                    "drawbox=x=40:y=40:w=160:h=120:color=white:t=fill:enable='between(t,4,6)'",
                    "-c:v", "libx264", "-g", "10", "-pix_fmt", "yuv420p", str(video)], check=True)
    bg = np.full((240, 320, 3), 128, np.uint8)
    samples = sc.scan(video, bg, 0, 10)
    assert len(samples) >= 9
    st = sc.changed_stretches(samples)
    assert len(st) == 1 and 3.5 <= st[0]["start"] <= 4.5 and st[0]["peak"] > 0.2
    r = sc.check(video, bg, 0, 10, tmp_path / "trial.scene_check.json", {"video": "trial.mp4", "video_size": 1})
    assert (tmp_path / "trial.scene_check.json").exists() and r["stretches"] == st
