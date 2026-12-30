"""The camera's picture froze while the sound ran on: the analysis sees it, ends
the trial there, says so, and group comparisons leave the trial out."""
import numpy as np
import pandas as pd
import pytest

from tadpole_behavior import database, frozen
from tadpole_behavior.arena import auto_zones
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.pipeline import analyze_pose
from tadpole_behavior.results_book import trial_checks
from tadpole_behavior.synthetic import simulate

FPS = 10


def camera(freeze: int | None = None, back: int | None = None, noise: float = 2.0, jpeg: float = 0.0):
    """read(i): a 160 x 160 picture with noise and a dark spot that moves; the frame `freeze` over and over from there
    on (until `back`), with a little change from the encoding (jpeg)."""
    def read(i):
        k = freeze if freeze is not None and i >= freeze and (back is None or i < back) else i
        rng = np.random.default_rng(k)
        im = 180 + rng.normal(0, noise, (160, 160))
        x = 20 + (k * 7) % 110
        im[60:72, x:x + 12] = 40
        if k != i and jpeg:
            im = im + np.random.default_rng(10 ** 6 + i).choice([-1, 0, 1], (160, 160), p=[jpeg / 2, 1 - jpeg, jpeg / 2])
        return np.clip(np.rint(im), 0, 255).astype(np.uint8)
    return read


@pytest.mark.parametrize("freeze", [1, 437, 3040, 8948, 9500])
def test_the_moment_the_picture_froze_is_found(freeze):
    found = frozen.froze_at(camera(freeze, jpeg=0.05), 0, 9600, FPS)
    assert found is not None and abs(found[0] - freeze) <= 1 and found[1] == 9600


def test_a_live_video_is_not_frozen():
    assert frozen.froze_at(camera(), 0, 9600, FPS) is None
    assert frozen.froze_at(camera(noise=0.0), 0, 9600, FPS) is None  # no noise at all, but the tadpole moves
    assert frozen.froze_at(camera(9590), 0, 9600, FPS) is None  # one second at the very end
    assert frozen.froze_at(camera(0), 0, 30, FPS) is None  # three seconds of video: too short to say


def test_a_picture_that_comes_back_ends_where_it_comes_back():
    start, end = frozen.froze_at(camera(2000, back=5000), 0, 9600, FPS)
    assert abs(start - 2000) <= 1 and 4700 <= end < 5000


def test_frames_that_cannot_be_read_are_not_a_frozen_picture():
    assert frozen.froze_at(lambda i: None, 0, 9600, FPS) is None
    ok = camera()
    assert frozen.froze_at(lambda i: None if i > 5000 else ok(i), 0, 9600, FPS) is None


@pytest.fixture(scope="module")
def trial():
    return simulate(duration_s=60, fps=30, seed=3, size=600, bl_px=40, roi="quadrant", assay="light_dark")


def run(trial, froze=None, **kw):
    p = AnalysisParams(arena_diameter_mm=60, start_s=5.0, end_s=55.0, **kw)
    pose = trial.pose if froze is None else trial.pose.sliced(0, int(froze * 30))
    return analyze_pose(pose, auto_zones(trial.background, trial.arena), p, "T01_LvD",
                        make_plots=False, froze_at_s=froze)


def test_the_trial_ends_where_the_picture_froze(trial):
    whole, cut = run(trial), run(trial, 35.0)
    assert np.isnan(whole.metrics["qc_picture_froze_s"]) and cut.metrics["qc_picture_froze_s"] == 35.0
    assert cut.metrics["qc_window_short_s"] == pytest.approx(20, abs=0.1) and len(cut.frames) == 30 * 30
    text = " ".join(cut.warnings)
    assert "PICTURE FROZE at 0:35" in text and "live picture ends at" in text and "The video ends" not in text
    assert "FROZE" not in " ".join(whole.warnings)
    assert "PICTURE FROZE at 0:35" in trial_checks(pd.Series(cut.metrics)) and "20 s" in trial_checks(pd.Series(cut.metrics))


def test_a_picture_frozen_before_the_trial_is_an_error_that_says_so(trial):
    with pytest.raises(ValueError, match="froze at 0:05, before the trial"):
        run(trial, 5.0)


def results(folder, froze: dict):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"trial": t, "status": "ok", "detected_test": "light_dark", "roi_zone": "light", "roi_frac_time": 0.4,
                   "qc_picture_froze_s": z} for t, z in froze.items()]).to_csv(folder / "summary.csv", index=False)
    return folder


def test_the_database_leaves_it_out_unless_you_say_otherwise(tmp_path):
    db, quiet = tmp_path / "db", (lambda *a, **k: None)
    a, b = "tad1_LvD_1-2-24", "tad2_LvD_1-2-24"
    database.add_results(results(tmp_path / "run", {a: 304.0, b: np.nan}), db, log=quiet)
    df = database.table(db)[0].set_index("trial")
    assert list(database._excluded(df.loc[[a, b]])) == [True, False]
    database.set_factor([df.at[a, "key"]], "exclude", "no", db)  # yours wins
    assert not database._excluded(database.table(db)[0]).any()
    database.set_factor([df.at[a, "key"]], "exclude", "", db)
    assert database._excluded(database.table(db)[0]).sum() == 1
    database.add_results(results(tmp_path / "run", {a: np.nan, b: np.nan}), db, log=quiet)  # analyzed again: live
    assert "exclude" not in database.table(db)[0] or not database._excluded(database.table(db)[0]).any()


def test_a_folders_group_comparison_leaves_it_out(tmp_path):
    from tadpole_behavior.compare_groups import load_summary

    df, _ = load_summary(results(tmp_path / "run", {"a": 100.0, "b": np.nan, "c": np.nan}))
    assert list(df["trial"]) == ["b", "c"]
