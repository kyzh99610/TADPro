"""'Use my decisions' measures only the tadpoles whose decisions changed (before, every tadpole of the run
was measured again, the video checks included): which ones those are, and that the others keep their results."""
import threading

import pandas as pd
import pytest
from test_audit_pipeline import _fake_result, _trials_folder

from tadpole_behavior import app_core as core
from tadpole_behavior import pipeline, review, webapp

QUIET = lambda *_: None  # noqa: E731


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A run folder with three tadpoles, two times to check each, and what was measured with which decisions."""
    monkeypatch.setattr(core, "add_to_database", lambda *a: None)
    folder = tmp_path / "run"
    _trials_folder(tmp_path, ["t1", "t2", "t3"]).rename(tmp_path / "x")
    folder.mkdir()
    (tmp_path / "x").rename(folder / core.runs.TRACKING)
    (folder / core.runs.TRIALS).mkdir()
    measured = []

    def fake(parts, name=None, decisions=None, **kw):
        measured.append(name)
        r = _fake_result(name, 0.6 if decisions else 0.3, 2)
        r.metrics["n_decisions_applied"] = len(decisions or [])
        return r

    monkeypatch.setattr(pipeline, "analyze_trial", fake)
    pipeline.analyze_batch([str(folder / core.runs.TRACKING)], folder, log=QUIET, trial_subdir=core.runs.TRIALS)
    measured.clear()
    folder_and = type("Run", (), {"path": folder, "measured": measured})()
    return folder_and


def decide(run, trial, what, row=0):
    api = webapp.Api()
    rows = [r for r in api.review_rows(str(run.path))["rows"] if r["Trial"] == trial]
    return api.review_decide(str(run.path), rows[row], what)


def use(run, only):
    return core.reanalyse_run(run.path, "138", None, QUIET, threading.Event(), only=only)


def pi(run):
    s = pd.read_csv(run.path / "summary.csv")
    return dict(zip(s["trial"], s["roi_frac_time"]))


def test_only_the_tadpoles_with_new_decisions(run):
    assert core.reanalysis_plan(run.path)["changed"] == []
    decide(run, "t2", "in the ROI")
    plan = core.reanalysis_plan(run.path)
    assert plan["changed"] == ["t2"] and plan["n"] == 3
    result = use(run, plan["changed"])
    assert run.measured == ["t2"] and pi(run) == {"t1": 0.3, "t2": 0.6, "t3": 0.3}
    note, made, stopped = core.result_note(result)
    assert "1 tadpole measured again with your decisions; the other 2 keep their results" in note and not stopped
    assert core.reanalysis_plan(run.path)["changed"] == []  # nothing is left to do


def test_a_changed_and_a_withdrawn_decision_count_as_new(run):
    decide(run, "t1", "in the ROI")
    decide(run, "t3", "leave out", 1)
    use(run, ["t1", "t3"])
    assert core.reanalysis_plan(run.path)["changed"] == []
    decide(run, "t1", "outside the ROI")
    assert core.reanalysis_plan(run.path)["changed"] == ["t1"]
    decide(run, "t3", "", 1)  # back to the computer's result
    assert core.reanalysis_plan(run.path)["changed"] == ["t1", "t3"]
    use(run, ["t1", "t3"])
    assert pi(run)["t3"] == 0.3 and not list(run.path.rglob("t3.decisions.json"))
    assert core.reanalysis_plan(run.path)["changed"] == []


def test_results_from_before_the_decisions_were_written_down(run):
    decide(run, "t1", "in the ROI")
    use(run, ["t1"])
    (run.path / core.runs.TRIALS / "t1" / review.DECISIONS_USED.format(name="t1")).unlink()
    assert core.reanalysis_plan(run.path)["changed"] == ["t1"]  # which ones were used is not known: measure it


def test_everything_can_be_measured_again(run):
    result = use(run, None)
    assert run.measured == ["t1", "t2", "t3"] and "3 trials analyzed" in core.result_note(result)[0]


def test_the_page_asks_first(run):
    decide(run, "t2", "outside the ROI")
    p = webapp.Api().reanalysis_plan(str(run.path))
    assert p["changed"] == ["t2"] and p["time_changed"] and p["time_all"].startswith("about")
    assert "error" in webapp.Api().reanalysis_plan(str(run.path / "not there"))
