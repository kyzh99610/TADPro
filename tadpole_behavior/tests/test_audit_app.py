"""Audit fixes in the training/tracking scripts and the desktop app:
tune_config errors, App.background, the validation-video hold-out check of merge_training_labels.py,
the Train tab's refusals, the tracking progress count, the model import refresh, the Arena tab's save
error and the help text."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from tadpole_behavior import gui_help as H
from tadpole_behavior import sleap_ops as ops

PROJECT = Path(__file__).resolve().parents[2]
SCRIPTS = PROJECT / "tracking" / "scripts"
NODES = ["left eye", "right eye", "gut", "tail mid", "tail end"]
PTS = np.array([[95, 80], [105, 80], [100, 90], [100, 115], [100, 140]], float)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def merge():
    return _load("merge_training_labels")


@pytest.fixture(scope="module")
def gui():
    pytest.importorskip("tkinter")
    from tadpole_behavior import gui as g

    return g


# ----------------------------------------------------------------------- 1. tune_config / App.background
def _cfg(kind: str, parts) -> dict:
    head = {"anchor_part": "gut"}
    if kind == "centered_instance":
        head["part_names"] = parts
    return {"model_config": {"backbone_config": {"unet": {"filters": 24}},
                             "head_configs": {kind: {"confmaps": head}}}}


def test_tune_config_raises_normal_exceptions(tmp_path):
    tc = _load("tune_config")
    bad = tmp_path / "m_centered_instance.yaml"
    bad.write_text(yaml.safe_dump(_cfg("centered_instance", ["left eye", "right eye", "tail end"])))
    with pytest.raises(ValueError, match="anchor"):  # not SystemExit: the app's worker would die silently
        tc.tune(bad, "centered_instance")
    ok = tmp_path / "m_centroid.yaml"
    ok.write_text(yaml.safe_dump(_cfg("centroid", None)))
    with pytest.raises(FileNotFoundError, match="no trained model"):
        tc.tune(ok, "centroid", tmp_path / "missing_model")


def test_tune_config_cli_still_exits_with_a_message(tmp_path):
    prefix = tmp_path / "m"
    for kind in ("centroid", "centered_instance"):
        (tmp_path / f"m_{kind}.yaml").write_text(yaml.safe_dump(_cfg(kind, ["left eye", "tail end"])))
    r = subprocess.run([sys.executable, str(SCRIPTS / "tune_config.py"), str(prefix)], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 1 and "anchor 'gut' not in skeleton nodes" in r.stderr


def test_run_job_reports_a_failed_settings_step(tmp_path, monkeypatch):
    """The Train tab's 'Apply single-tadpole settings' step (sleap_ops._tune) with a missing starting
    model: run_job logs the error and returns False (it only catches Exception)."""
    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(tmp_path))
    (tmp_path / "tracking" / "scripts").mkdir(parents=True)
    (tmp_path / "tracking" / "scripts" / "tune_config.py").write_bytes((SCRIPTS / "tune_config.py").read_bytes())
    d = tmp_path / "tracking" / "configs" / "new"
    d.mkdir(parents=True)
    for kind in ("centroid", "centered_instance"):
        (d / f"new_{kind}.yaml").write_text(yaml.safe_dump(_cfg(kind, NODES)))
    job = ops.Job([ops.Step("Apply single-tadpole settings", func=lambda log: ops._tune(d / "new", log, "gone"))])
    log: list[str] = []
    assert ops.run_job(job, log.append) is False
    assert any(s.startswith("ERROR:") and "no trained model" in s for s in log)


def _background(gui, work):
    """App.background without a window: post() calls at once; returns what on_done received."""
    got, done = [], threading.Event()
    fake = SimpleNamespace(post=lambda fn, *a: fn(*a), _running=0)
    logbox = SimpleNamespace(append=lambda s: None)
    gui.App.background(fake, work, logbox, lambda res: (got.append(res), done.set()))
    assert done.wait(10), "on_done never ran"
    return got[0]


def test_background_always_calls_on_done(gui):
    assert _background(gui, lambda log: 42) == 42
    res = _background(gui, lambda log: (_ for _ in ()).throw(ValueError("bad value")))
    assert isinstance(res, ValueError)

    def exits(log):
        raise SystemExit("tune_config: anchor 'gut' not in skeleton nodes")

    res = _background(gui, exits)
    assert isinstance(res, RuntimeError) and "anchor 'gut'" in str(res)
    res = _background(gui, lambda log: sys.exit(2))
    assert isinstance(res, RuntimeError) and "exit code 2" in str(res)


# ----------------------------------------------------------------------- 2. validation videos never trained on
def _project(path: Path, video: str, frames: list[int]) -> None:
    import sleap_io as sio

    skel = sio.Skeleton(nodes=NODES, edges=[("left eye", "gut"), ("right eye", "gut"), ("gut", "tail mid"),
                                            ("tail mid", "tail end")])
    v = sio.Video(filename=video, open_backend=False)
    lfs = [sio.LabeledFrame(video=v, frame_idx=f, instances=[sio.Instance.from_numpy(PTS, skeleton=skel)])
           for f in frames]
    sio.save_slp(sio.Labels(labeled_frames=lfs, videos=[v], skeletons=[skel]), str(path))


@pytest.fixture()
def val_csv(tmp_path):
    p = tmp_path / "val.csv"
    p.write_text("trial,tadpole,assay,video\n"
                 "tad360_GvL_02-4-24,360,GvL,E:\\scored\\tads356-360\\tad360_GvL_02-4-24.mp4\n"
                 "tad382_LvD_x,382,LvD,E:\\scored\\tad382_LvD_x.MP4\n", encoding="utf-8")
    return p


def test_validation_matcher(merge, val_csv):
    val = merge.validation_videos([val_csv])
    hit = merge.validation_hit
    assert hit(["C:/other/folder/TAD360_gvl_02-4-24.MP4"], val) == "tad360_GvL_02-4-24"  # case, folder, slashes
    assert hit([r"D:\copy\tad382_lvd_x.mp4"], val) == "tad382_LvD_x"
    assert hit(["C:/x/tad382_LvD_x.avi"], val) == "tad382_LvD_x"  # same trial, other container
    assert hit(["C:/x/tad360_GvL_02-4-24_extra.mp4", "C:/x/tad361_GvL.mp4", None, ""], val) is None


def _run(merge, tmp_path, val_csv, hand_video, auto_video=None, relink=None):
    _project(tmp_path / "hand.slp", hand_video, list(range(0, 3000, 100)))
    args = ["--corrected", str(tmp_path / "hand.slp"), "--out", str(tmp_path / "train.slp"), "--min-labels", "10",
            "--validation-trials", str(val_csv)]
    if auto_video:
        _project(tmp_path / "auto.slp", auto_video, list(range(50, 3000, 100)))
        args += ["--auto", str(tmp_path / "auto.slp")]
    if relink:
        args += ["--relink", str(relink)]
    return merge.main(args)


def test_merge_stops_on_a_validation_video(merge, tmp_path, val_csv, capsys):
    assert _run(merge, tmp_path, val_csv, "C:/videos/Tad360_GvL_02-4-24.mp4") == merge.EXIT_VALIDATION_VIDEO
    assert not (tmp_path / "train.slp").exists()  # nothing saved
    assert "tad360_GvL_02-4-24: 30 frame(s)" in capsys.readouterr().out


def test_merge_stops_on_a_validation_video_in_the_automatic_labels(merge, tmp_path, val_csv):
    assert _run(merge, tmp_path, val_csv, "C:/videos/tad999_GvL.mp4",
                auto_video="C:/videos/tad382_LvD_x.mp4") == merge.EXIT_VALIDATION_VIDEO
    assert not (tmp_path / "train.slp").exists()


def test_merge_stops_on_a_validation_video_through_the_relink_table(merge, tmp_path, val_csv):
    """Labels on a joined video whose GoPro chapter file is a validation trial's video."""
    rl = tmp_path / "relink.csv"
    rl.write_text("old_video,new_video,frame_offset,why\n"
                  "D:/chapters/tad360_GvL_02-4-24.mp4,C:/videos/joined999.mp4,0,\n", encoding="utf-8")
    assert _run(merge, tmp_path, val_csv, "C:/videos/joined999.mp4", relink=rl) == merge.EXIT_VALIDATION_VIDEO
    assert not (tmp_path / "train.slp").exists()


def test_merge_saves_without_validation_videos(merge, tmp_path, val_csv):
    assert _run(merge, tmp_path, val_csv, "C:/videos/tad999_GvL.mp4") == 0
    assert (tmp_path / "train.slp").exists()


def test_merge_stops_without_the_validation_list(merge, tmp_path):
    _project(tmp_path / "hand.slp", "C:/videos/tad999_GvL.mp4", list(range(0, 3000, 100)))
    assert merge.main(["--corrected", str(tmp_path / "hand.slp"), "--out", str(tmp_path / "train.slp"),
                       "--min-labels", "10", "--validation-trials", str(tmp_path / "missing.csv")]) == 3
    assert not (tmp_path / "train.slp").exists()


# ----------------------------------------------------------------------- 3. Train tab refusals
REC = """tadpole_v3
light_dark: tadpole_v3
green_light: tadpole_v4
retired: tadpole_auto_v2, old_one
# Next: tadpole_v5 (round 4) - a comment, not a name
"""


def test_recommended_names(gui):
    assert gui.recommended_names(REC) == {"tadpole_v3", "tadpole_v4", "tadpole_auto_v2", "old_one"}


def test_train_refuses_labelling_project_and_test_frames(gui):
    refuse = lambda labels: gui.train_refusal(labels, "tadpole_v9", set(), set())  # noqa: E731
    msg = refuse(r"C:\proj\experiments\my_experiment\labels\my_labels.v010.slp")
    assert msg and "merge_training_labels.py" in msg
    assert refuse("MY_LABELS.V002.SLP")
    assert "TEST frames" in refuse("labels/test_tadpole_v4.slp")
    assert refuse(r"C:\proj\labels\train_tadpole_v4.slp") is None
    assert refuse("my_own_project.slp") is None
    assert refuse("my_labels.auto_v002.slp") is None  # automatic labels: not a labelling project


def test_train_refuses_names_in_use_or_installed(gui, tmp_path):
    protected = gui.recommended_names(REC)
    ok_labels = "train_tadpole_v5.slp"
    for name in ("tadpole_v3", "TADPOLE_V4", "tadpole_auto_v2"):
        assert "recommended_model.txt" in gui.train_refusal(ok_labels, name, protected, set())
    assert "already exists" in gui.train_refusal(ok_labels, "tadpole_v2", protected, {"tadpole_v2"})
    (tmp_path / "half_centroid").mkdir()  # a folder without a finished model counts too
    assert "already exists" in gui.train_refusal(ok_labels, "half", protected, set(), tmp_path)
    assert gui.train_refusal(ok_labels, "tadpole_v5", protected, {"tadpole_v2"}, tmp_path) is None


def test_protected_names_come_from_the_file(gui, tmp_path, monkeypatch):
    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(tmp_path))
    assert gui.protected_model_names() == set()
    (tmp_path / "tracking" / "runs").mkdir(parents=True)
    (tmp_path / "tracking" / "runs" / "recommended_model.txt").write_text(REC, encoding="utf-8")
    assert "tadpole_v4" in gui.protected_model_names()


# ----------------------------------------------------------------------- 5. progress bar counts each video once
def test_progress_counts_tracking_steps_only(gui, tmp_path, monkeypatch):
    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(tmp_path))
    exe = tmp_path / "sleap-track.exe"
    exe.write_bytes(b"")
    monkeypatch.setattr(ops, "find_sleap", lambda: ops.SleapTools(exe, exe, exe))
    monkeypatch.setattr(ops, "list_models", lambda: ["m"])
    vids = []
    for n in ("a.mp4", "Tracking b.mp4", "c.mp4"):
        (tmp_path / n).write_bytes(b"")
        vids.append(tmp_path / n)
    out = tmp_path / "out"
    out.mkdir()
    (out / "c.predictions.slp").write_bytes(b"")  # already tracked: skipped
    job, _ = ops.track_job(vids, "m", out)
    titles = [s.title for s in job.steps]
    assert any(t.endswith(": saving") for t in titles)
    tracked = [t for t in titles if gui.is_tracking_step(t)]
    assert tracked == ["[1/3] Tracking a.mp4", "[2/3] Tracking Tracking b.mp4"]
    assert gui.is_tracking_step("[2/5] Tracking x.mp4 (model tadpole_v4)")


# ----------------------------------------------------------------------- 6. model import refreshes Analyse videos
class _Var:
    def __init__(self, v=""):
        self.v = v

    def get(self):
        return self.v

    def set(self, v):
        self.v = v


def test_import_refreshes_the_analyse_tab_model(gui, monkeypatch):
    calls = []
    box = SimpleNamespace(configure=lambda **k: calls.append(k))
    quick = SimpleNamespace(model=_Var(""), model_box=box)
    app = SimpleNamespace(quick=quick, track=SimpleNamespace(refresh_models=lambda: calls.append("track")),
                          train=SimpleNamespace(refresh_init=lambda: calls.append("train")))
    monkeypatch.setattr(gui, "model_options", lambda: ["tadpole_v3"])
    monkeypatch.setattr(gui, "default_model_choice", lambda: "tadpole_v3")
    gui.StartTab._refresh_model_choices(SimpleNamespace(app=app), before="")
    assert quick.model.get() == "tadpole_v3"  # no more 'No tracking model'
    assert {"values": ["tadpole_v3"]} in calls and "track" in calls and "train" in calls
    # a model the person chose themselves stays chosen
    quick.model.set("tadpole_v4")
    monkeypatch.setattr(gui, "model_options", lambda: [ops.AUTO_MODEL, "tadpole_v3", "tadpole_v4"])
    monkeypatch.setattr(gui, "default_model_choice", lambda: ops.AUTO_MODEL)
    gui.StartTab._refresh_model_choices(SimpleNamespace(app=app), before="tadpole_v3")
    assert quick.model.get() == "tadpole_v4"
    # the old default follows the new default
    quick.model.set("tadpole_v3")
    gui.StartTab._refresh_model_choices(SimpleNamespace(app=app), before="tadpole_v3")
    assert quick.model.get() == ops.AUTO_MODEL


# ----------------------------------------------------------------------- 7. Arena tab: save error is shown
def _arena(gui, tmp_path, layout):
    tab = SimpleNamespace(layout=layout, bg=np.zeros((4, 4, 3), np.uint8), out=_Var(""), msg=_Var(""),
                          video=_Var(str(tmp_path / "ro" / "trial1.mp4")),
                          save_btn=SimpleNamespace(configure=lambda **k: None))
    tab._default_out = lambda: gui.ArenaTab._default_out(tab)
    return tab


def test_arena_save_error_is_shown(gui, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **k: shown.append(a))
    monkeypatch.setenv("TADPOLE_PROJECT_ROOT", str(tmp_path / "proj"))

    def deny(path, *a, **k):
        raise PermissionError(13, "Permission denied", str(path))

    tab = _arena(gui, tmp_path, SimpleNamespace(save=deny))
    assert gui.ArenaTab.save(tab, quiet=True) is False
    assert tab.msg.get().startswith("NOT SAVED") and "Permission denied" in tab.msg.get()
    assert tab.out.get() == str(tmp_path / "proj" / "results" / "layouts" / "trial1.arena.yaml")
    assert "Layouts folder" in tab.msg.get() and not shown
    assert gui.ArenaTab.save(tab, quiet=False) is False and shown  # the button: a message box as well


def test_arena_save_still_saves(gui, tmp_path, monkeypatch):
    from tadpole_behavior import arena

    monkeypatch.setattr(arena, "render_layout", lambda bg, layout, path: None)
    monkeypatch.setattr(gui.messagebox, "showinfo", lambda *a, **k: None)
    tab = _arena(gui, tmp_path, SimpleNamespace(save=lambda p: Path(p).write_text("layout")))
    assert gui.ArenaTab.save(tab, quiet=True) is True
    assert (tmp_path / "ro" / "trial1.arena.yaml").read_text() == "layout"
    assert tab.out.get() == str(tmp_path / "ro" / "trial1.arena.yaml")


# ----------------------------------------------------------------------- 8. help text
def test_help_text_is_up_to_date():
    label, train = H.STEPS["label"], H.STEPS["train"]
    assert "v009 now" not in label
    assert "opens that folder" in label  # the 'Show skeleton_v2.json' button opens the project folder
    assert "merge_training_labels.py" in train and "merge_training_labels.py" in H.FIELDS["train_labels"]
    assert "recommended_model.txt" in H.FIELDS["train_name"]


def test_database_table_sorts_by_a_clicked_column():
    """Results database tab: a click on a heading sorts by that column (numbers by value, dates and text in
    order, blanks last); a second click reverses it."""
    from tadpole_behavior.gui import sort_table_rows

    rows = [("0.5", "a"), ("", "b"), ("10", "c"), ("2", "d")]
    assert sort_table_rows(rows) == ["a", "d", "c", "b"]  # 0.5, 2, 10, then the blank
    assert sort_table_rows(rows, descending=True) == ["c", "d", "a", "b"]  # blanks stay last
    dates = [("2024-05-18", "x"), ("2024-05-03", "y"), ("2024-11-19", "z")]
    assert sort_table_rows(dates) == ["y", "x", "z"]
    words = [("naturally mated", 1), ("IVF", 2), ("", 3)]
    assert sort_table_rows(words) == [2, 1, 3]
    # the same tadpole: its tests in the order they were made (pre before post), whichever way the numbers run
    # (by name, 'tad376_LvD_post-pCPA' would come before 'tad376_LvD_pre-pCPA')
    tads = [("1", "post1"), ("2", "pre2"), ("1", "pre1"), ("2", "post2")]
    made = {"pre1": 1, "post1": 2, "pre2": 1, "post2": 2}.get
    assert sort_table_rows(tads, then=made) == ["pre1", "post1", "pre2", "post2"]
    assert sort_table_rows(tads, descending=True, then=made) == ["pre2", "post2", "pre1", "post1"]
