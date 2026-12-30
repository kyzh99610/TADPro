"""End-to-end: a synthetic video + a real SLEAP .slp predictions file -> analysis,
through the Python API and through the desktop app's Analyze tab."""

import time

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior.synthetic import NODES, roi_mask, simulate

EDGES = [("left eye", "melanocyte"), ("right eye", "melanocyte"), ("melanocyte", "gut"), ("gut", "tail end")]


@pytest.fixture(scope="module")
def trial_files(tmp_path_factory):
    import cv2
    import sleap_io as sio

    d = tmp_path_factory.mktemp("trial")
    t = simulate(duration_s=40, fps=30, seed=11, size=600, bl_px=40, roi="quadrant", assay="light_dark")
    video = d / "T01_LD.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (600, 600))
    pts = t.pose.points
    for i in range(len(pts)):
        frame = t.background.copy()
        p = np.nan_to_num(pts[i], nan=-100).astype(int)
        cv2.line(frame, tuple(p[2]), tuple(p[3]), (60, 60, 60), 3)  # tail
        cv2.circle(frame, tuple(p[2]), 7, (30, 30, 30), -1)  # gut
        for k in (0, 1):
            cv2.circle(frame, tuple(p[k]), 3, (10, 10, 10), -1)  # eyes
        vw.write(frame)
    vw.release()

    skel = sio.Skeleton(nodes=list(NODES), edges=EDGES)
    vid = sio.Video.from_filename(str(video))
    lfs = []
    for i in range(len(pts)):
        if not np.isfinite(pts[i]).any():
            continue
        sc = np.nan_to_num(t.pose.scores[i], nan=0.0)
        inst = sio.PredictedInstance.from_numpy(points_data=pts[i], skeleton=skel, point_scores=sc,
                                                score=float(sc.mean()))
        lfs.append(sio.LabeledFrame(video=vid, frame_idx=i, instances=[inst]))
    labels = sio.Labels(labeled_frames=lfs, videos=[vid], skeletons=[skel])
    pred = d / "T01_LD.predictions.slp"
    sio.save_slp(labels, str(pred), verbose=False)
    return t, video, pred, d


def _truth_roi_frac(t):
    th = np.radians(t.true_heading)
    head = t.true_position + np.column_stack([np.cos(th), -np.sin(th)]) * 0.15 * t.bl_px
    return roi_mask(head[:, 0], head[:, 1], t.arena, "quadrant").mean()


def test_slp_loads(trial_files):
    from tadpole_behavior.io import load_predictions

    t, video, pred, _ = trial_files
    pose = load_predictions(pred)
    assert pose.node_names == list(NODES)
    assert pose.n_frames == len(t.pose.points)
    assert pose.fps == pytest.approx(30, abs=0.1)
    assert np.nanmax(np.abs(pose.points - t.pose.points)) < 1e-3


def test_analyze_trial_from_files(trial_files):
    from tadpole_behavior.config import AnalysisParams
    from tadpole_behavior.pipeline import analyze_trial

    t, video, pred, d = trial_files
    res = analyze_trial(pred, params=AnalysisParams(arena_diameter_mm=60), out_dir=d / "api_out")
    m = res.metrics
    assert "sector fit" in res.layout.notes, res.layout.notes  # quadrant found on the real video
    assert m["roi_zone"] == "light"
    assert m["roi_frac_time"] == pytest.approx(_truth_roi_frac(t), abs=0.05)
    assert (d / "api_out" / "T01_LD.report.html").exists()
    assert (d / "api_out" / "T01_LD.arena.png").exists()


def test_gui_analyze_tab(trial_files, monkeypatch):
    """Drives the Analyze tab without a running mainloop. That is stricter than real use:
    any Tk call from a worker thread raises, so it also guards thread safety."""
    tk = pytest.importorskip("tkinter")
    from tadpole_behavior import gui
    from tadpole_behavior.gui import App

    shown = []
    for fn in ("showerror", "showinfo", "showwarning"):  # never pop dialogs during tests
        monkeypatch.setattr(gui.messagebox, fn, lambda *a, _fn=fn, **k: shown.append((_fn, a)))
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *a, **k: True)

    t, video, pred, d = trial_files
    try:
        app = App()
    except tk.TclError:
        pytest.skip("no display")
    app.withdraw()
    try:
        a = app.analyze
        assert a.protocol.get() == a.PROTO_LAB  # the lab protocol is the default
        a.protocol.set(a.PROTO_WHOLE)  # the synthetic video is only 40 s long
        a.preds.set(str(pred.parent))
        a.diam.set("60")
        a.out.set(str(d / "gui_out"))
        app.db.dir.set(str(d / "db"))  # a test database, never the project's
        a.start()
        t0 = time.time()
        while str(a.start_btn["state"]) == "disabled" and time.time() - t0 < 180:
            app.update()
            time.sleep(0.05)
        assert not [s for s in shown if s[0] == "showerror"], shown
        summary = pd.read_csv(d / "gui_out" / "summary.csv")
        assert summary.loc[0, "status"] == "ok"
        assert a.reports.size() == 1
        # the plain-language results are written next to summary.csv
        assert (d / "gui_out" / "results.xlsx").exists() and (d / "gui_out" / "overview.html").exists()
        key = pd.read_excel(d / "gui_out" / "results.xlsx", sheet_name="Key results")
        assert key.loc[0, "Trial"] == "T01_LD" and "Preference index (PI)" in key.columns
        # the trial went into the results database, and its tab shows it
        from tadpole_behavior.database import table

        db, _ = table(d / "db")
        assert db["trial"].tolist() == ["T01_LD"] and db.loc[0, "test"] == "LvD"
        app.update()
        assert app.db.tree.get_children() == ("LvD|T01_LD",)
        # every tab was built (the 5 expert tabs can be hidden) and tooltips/help exist
        assert app.nb.index("end") == 10  # + Join video pieces
        # the easy tab refuses to start without videos, and explains a missing drive
        q = app.quick
        q.start()
        assert shown[-1][0] == "showerror" and "No videos" in shown[-1][1][0]
        q.videos.set(r"Q:\no such drive\videos")
        q.start()
        assert "not connected" in shown[-1][1][1] or "does not exist" in shown[-1][1][1]
    finally:
        app.destroy()


def test_decisions_in_times_to_check_are_applied(trial_files, tmp_path, monkeypatch):
    """A person's decision typed into times_to_check.xlsx changes the numbers on the next analysis,
    is reported, and is kept in the rewritten file; the review window shows and saves decisions."""
    import openpyxl

    from tadpole_behavior.config import AnalysisParams
    from tadpole_behavior.pipeline import analyze_batch
    from tadpole_behavior.review import REVIEW_FILE, read_review, write_review

    t, video, pred, d = trial_files
    out = tmp_path / "res"
    p = AnalysisParams(arena_diameter_mm=60)
    s1 = analyze_batch([str(pred)], out, p, log=lambda *_: None)
    assert "n_times_to_check" in s1 and (out / "T01_LD" / "T01_LD.times_to_check.csv").exists()
    assert (out / "T01_LD" / "T01_LD.videos.json").exists()
    # pretend a person checked the first 10 s and saw the tadpole in the ROI the whole time
    fps = 30
    checks = pd.DataFrame([{"trial": "T01_LD", "what": "Tadpole lost", "video_from": "0:00.0", "video_to": "0:10.0",
                            "seconds": 10.0, "counted_as": "x", "details": "x", "kind": "lost",
                            "video_frame_from": 0, "video_frame_to": 10 * fps}])
    write_review(checks, out / REVIEW_FILE)
    wb = openpyxl.load_workbook(out / REVIEW_FILE)
    ws = wb["Times to check"]
    head = [c.value for c in ws[1]]
    ws.cell(row=2, column=head.index("Your decision") + 1, value="in the ROI")
    wb.save(out / REVIEW_FILE)
    logs = []
    s2 = analyze_batch([str(pred)], out, p, log=logs.append)
    assert s2.loc[0, "n_decisions_applied"] == 1 and s2.loc[0, "seconds_decided_by_person"] == pytest.approx(10, abs=0.1)
    assert s2.loc[0, "roi_frac_time"] > s1.loc[0, "roi_frac_time"]
    assert any("Using 1 decision" in s for s in logs)
    assert "decided by a person" in (out / "T01_LD" / "T01_LD.report.html").read_text(encoding="utf-8")
    _, dec = read_review(out / REVIEW_FILE)
    assert dec == {"T01_LD": [{"video_frame_from": 0, "video_frame_to": 300, "code": "roi"}]}

    # the review window opens on it, shows pictures, and saves a click into the workbook
    tk = pytest.importorskip("tkinter")
    from tadpole_behavior import gui, review_gui

    for fn in ("showerror", "showinfo", "showwarning"):
        monkeypatch.setattr(review_gui.messagebox, fn, lambda *a, **k: None)
        monkeypatch.setattr(gui.messagebox, fn, lambda *a, **k: None)
    try:
        app = gui.App()
    except tk.TclError:
        pytest.skip("no display")
    app.withdraw()
    try:
        win = gui.open_review(app, out)
        win.withdraw()
        win.update()
        assert len(win.tree.get_children()) >= 1
        k = next(i for i, v in enumerate(win.rows) if v["video_frame_from"] == 0)
        win.tree.selection_set(str(k))
        win.update()
        assert win._imgs and win._imgs[0] is not None  # a picture from the video
        win._decide("leave out")
        _, dec = read_review(out / REVIEW_FILE)
        assert dec["T01_LD"][0]["code"] == "drop" or any(x["code"] == "drop" for x in dec["T01_LD"])
        win.destroy()
    finally:
        app.destroy()
