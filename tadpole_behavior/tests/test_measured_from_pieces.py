"""A trial that was tracked and measured from the camera's pieces keeps its name and its numbers after they are joined
and deleted (joining.free_pieces): measured again, it reads the joined video."""
import shutil
import subprocess

import numpy as np
import pytest

from tadpole_behavior import joining as J
from tadpole_behavior import runs
from tadpole_behavior import videofind as F
from tadpole_behavior.synthetic import NODES, simulate

FFMPEG = shutil.which("ffmpeg")
CUT = 700  # the frame the second piece begins with


@pytest.mark.skipif(FFMPEG is None or shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_results_from_pieces_are_the_same_once_they_are_joined_and_deleted(tmp_path, monkeypatch):
    import cv2
    import sleap_io as sio

    from tadpole_behavior import review_book as rb
    from tadpole_behavior.config import AnalysisParams
    from tadpole_behavior.pipeline import analyze_batch

    monkeypatch.setattr(F, "MIN_BYTES", 1)
    monkeypatch.setattr(J, "on_camera_card", lambda p: False)
    session, tracking = tmp_path / "LabA-IVF550_LvD_12-22-24", tmp_path / "run" / runs.TRACKING
    session.mkdir()
    tracking.mkdir(parents=True)
    t = simulate(duration_s=40, fps=30, seed=11, size=600, bl_px=40, roi="quadrant", assay="light_dark")
    pts = t.pose.points
    skel = sio.Skeleton(nodes=list(NODES), edges=[("left eye", "melanocyte"), ("right eye", "melanocyte"),
                                                  ("melanocyte", "gut"), ("gut", "tail end")])
    for name, a, b in (("GH012182", 0, CUT), ("GH022182", CUT, len(pts))):
        raw = tmp_path / f"{name}.avi"
        vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), 30, (600, 600))
        for i in range(a, b):
            frame = t.background.copy()
            p = np.nan_to_num(pts[i], nan=-100).astype(int)
            cv2.line(frame, tuple(p[2]), tuple(p[3]), (60, 60, 60), 3)
            cv2.circle(frame, tuple(p[2]), 7, (30, 30, 30), -1)
            for k in (0, 1):
                cv2.circle(frame, tuple(p[k]), 3, (10, 10, 10), -1)
            vw.write(frame)
        vw.release()
        video = session / f"{name}.MP4"
        subprocess.run([FFMPEG, "-v", "error", "-i", str(raw), "-c:v", "libx264", "-g", "30", "-bf", "0", "-sc_threshold",
                        "0", "-pix_fmt", "yuv420p", str(video)], check=True)
        vid, frames = sio.Video.from_filename(str(video)), []
        for i in range(a, b):
            if np.isfinite(pts[i]).any():
                sc = np.nan_to_num(t.pose.scores[i], nan=0.0)
                inst = sio.PredictedInstance.from_numpy(points_data=pts[i], skeleton=skel, point_scores=sc,
                                                        score=float(sc.mean()))
                frames.append(sio.LabeledFrame(video=vid, frame_idx=i - a, instances=[inst]))
        pred = tracking / f"{name}.predictions.slp"
        sio.save_slp(sio.Labels(labeled_frames=frames, videos=[vid], skeletons=[skel]), str(pred), verbose=False)
        vid.close()
        runs.record_source(pred, video)

    def measure(out):
        s = analyze_batch([str(tracking)], out, AnalysisParams(arena_diameter_mm=60), log=lambda *_: None)
        assert list(s["status"]) == ["ok"]
        return s.iloc[0]

    out, name = tmp_path / "run", "LabAIVF_550_LvD_12-22-24"
    before = measure(out)
    assert before["trial"] == name and before["camera_recording"] == "GH2182"
    pics = rb.Pictures(out)
    vids, _ = pics.trial_info(name)
    then, _ = pics.frame(vids, CUT + 50)
    pics.close()

    rec = J.find_recordings(session)[0]
    whole = J.join(rec, session / f"{name}.mp4")
    F.remember(whole, fresh=True)
    assert J.free_pieces(rec, whole) > 0 and [p.name for p in session.iterdir()] == [whole.name]

    after = measure(out)
    assert after["trial"] == name
    for col in before.index:
        x, y = before[col], after[col]
        if isinstance(x, (float, np.floating)) and not col.startswith(("analysis_s", "elapsed")):
            assert (x != x and y != y) or x == pytest.approx(y, rel=1e-9, abs=1e-9), col
    fresh = measure(tmp_path / "again")  # nothing kept from before: the dish is looked for in the joined video
    assert fresh["trial"] == name and fresh["roi_frac_time"] == pytest.approx(before["roi_frac_time"], abs=0.01)
    pics = rb.Pictures(out)  # 'Check unsure times' shows the same moment, now from the joined video
    vids, _ = pics.trial_info(name)
    now, why = pics.frame(vids, CUT + 50)
    pics.close()
    assert now is not None, why
    assert np.array_equal(then, now)
