"""Run folders (runs.py), the tests' measure profiles (assays.py) and the results database (database.py)."""

import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior import assays, database, runs


# ----------------------------------------------------------------------------- assays
def test_detect_and_find_tests():
    assert assays.detect(["light", "dark"]).short == "LvD"
    assert assays.detect(["green", "light"]).short == "GvL"
    assert assays.detect(["a", "b"]) is None
    for t in ("light_dark", "LvD", "Light/dark", "lvd"):
        assert assays.find(t).key == "light_dark"
    assert assays.find("GvL").roi == "green" and assays.find("nonsense") is None


def test_not_measured_per_test():
    lvd, gvl = assays.ASSAYS["light_dark"], assays.ASSAYS["green_light"]
    hidden = assays.not_measured(lvd, "dark")
    assert "wall_laps" in hidden and "distance_bl_dark" in hidden and "distance_bl_light" not in hidden
    assert assays.not_measured(lvd, None) == []  # dark seen (e.g. infrared): everything is made
    assert set(assays.not_measured(gvl, None)) == set(assays.HIDDEN_ZONE_QC)
    m = {"wall_laps": 1.0, "distance_bl_dark": 0.0, "roi_frac_time": 0.4}
    assert sorted(assays.drop_not_measured(m, lvd, "dark")) == ["distance_bl_dark", "wall_laps"]
    assert m == {"roi_frac_time": 0.4}


# ----------------------------------------------------------------------------- run folders
def test_run_names_and_trial_folders(tmp_path):
    vids = tmp_path / "LabA-Tad476-478_11-2-24"
    vids.mkdir()
    assert runs.label_for(vids) == "LabA-Tad476-478_11-2-24"
    assert runs.label_for(vids / "LABAivf_476_11-2-24.mp4") == "LABAivf_476_11-2-24"
    name = runs.run_name("LvD", "a:b/c", datetime(2024, 11, 19))
    assert name == "2024-11-19 LvD - a b c"
    # a trial's folder: trials\<name> in run folders, <name> in older (flat) results
    run = tmp_path / "run"
    (run / runs.TRIALS / "T1").mkdir(parents=True)
    assert runs.trial_dir(run, "T1") == run / "trials" / "T1"
    assert runs.trial_link(run, "T1") == "trials/T1/T1.report.html"
    flat = tmp_path / "flat"
    (flat / "T1").mkdir(parents=True)
    assert runs.trial_dir(flat, "T1") == flat / "T1" and runs.trial_link(flat, "T1") == "T1/T1.report.html"


def test_earlier_tracking_is_taken_over(tmp_path):  # (the decisions: test_safe_files.py)
    dest = tmp_path / "results"
    old = dest / "2024-11-13 LvD - videos"
    (old / runs.TRACKING).mkdir(parents=True)
    (old / runs.TRACKING / "V1.predictions.slp").write_bytes(b"x")
    legacy = dest / runs.TRACKING  # results from before run folders
    legacy.mkdir()
    (legacy / "V2.predictions.slp").write_bytes(b"y")
    new = runs.run_folder(dest, "LvD", "videos", datetime(2024, 11, 19))
    logs = []
    assert runs.take_over(Path("D:/v/V1.mp4"), new, dest, log=logs.append)
    assert (new / runs.TRACKING / "V1.predictions.slp").read_bytes() == b"x"
    assert runs.take_over(Path("D:/v/V2.mp4"), new, dest, log=logs.append)
    assert not runs.take_over(Path("D:/v/V3.mp4"), new, dest, log=logs.append)
    assert any("not tracked again" in s for s in logs)


def test_run_info_and_listing(tmp_path):
    run = tmp_path / "2024-11-19 GvL - x"
    runs.write_run_info(run, {"test": "GvL", "test_name": "Green/light", "source": "D:/x", "videos": ["a.mp4"],
                              "model": "tadpole_v4", "dish_mm": 138})
    info = runs.read_run_info(run)
    assert info["test"] == "GvL" and info["created"] and info["updated"]
    about = (run / runs.ABOUT).read_text(encoding="utf-8")
    assert "Green/light" in about and "a.mp4" in about and "overview.html" in about
    pd.DataFrame({"trial": ["a"], "status": ["ok"]}).to_csv(run / "summary.csv", index=False)
    assert runs.list_runs(tmp_path) == [run]


def test_runs_are_listed_newest_made_first(tmp_path, monkeypatch):
    """A run analyzed again (its summary.csv rewritten) keeps its place: the order is when each run was made."""
    old, new = tmp_path / "2024-11-01 LvD - old", tmp_path / "2024-12-01 LvD - new"
    for r in (old, new):
        r.mkdir()
        pd.DataFrame({"trial": ["a"], "status": ["ok"]}).to_csv(r / "summary.csv", index=False)
    made = {old.name: 1000.0, new.name: 2000.0}
    monkeypatch.setattr(runs, "made_time", lambda r: made[Path(r).name])
    os.utime(old / "summary.csv", (3000.0, 3000.0))  # re-analyzed last
    assert runs.list_runs(tmp_path) == [new, old]


# ----------------------------------------------------------------------------- database
def _results(folder: Path, trials: list[str], test="LvD", pi=None, extra=None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(len(trials))
    n = len(trials)
    pi = np.asarray(pi if pi is not None else rng.uniform(0.1, 0.7, n))
    d = pd.DataFrame({"trial": trials, "status": "ok", "detected_test": test,
                      "roi_zone": "light" if test == "LvD" else "green", "roi_area_frac": 0.25,
                      "roi_frac_time": pi, "roi_n_visits": rng.integers(5, 40, n),
                      "roi_mean_visit_s": 900 * pi / 20, "mean_speed_mm_s": 2 + 3 * pi + rng.normal(0, 0.2, n),
                      "frac_time_edge": rng.uniform(0.4, 0.9, n), "tracking_model": "tadpole_v3"})
    for k, v in (extra or {}).items():
        d[k] = v
    d.to_csv(folder / "summary.csv", index=False)
    return folder


def test_factors_from_lab_trial_names():
    f = database.factors_from_name("tad394_LvD_PreFLX_5-18-24")
    assert f == {"tadpole": "394", "recorded": "2024-05-18", "drug": "FLX", "drug_phase": "before",
                 "mating": "naturally mated"}
    f = database.factors_from_name("LABAivf_476_11-2-24")
    assert f["tadpole"] == "476" and f["origin"] == "LabA IVF" and f["recorded"] == "2024-11-02"
    assert f["mating"] == "IVF" and database.factors_from_name("Tad479_LabAlabIVF_11-3-24")["mating"] == "IVF"
    f = database.factors_from_name("dense467_Trial2_10-6-24")
    assert f["social_group"] == "dense" and f["trial_no"] == "2" and f["tadpole"] == "467"
    for name in ("IndvLvDtad415_7-15-24", "Ind456_9-3-24", "Ind_LvDtad417_7-16-24", "single462_Trial2_10-4-24"):
        assert database.factors_from_name(name)["social_group"] == "single", name
    assert database.factors_from_name("Sparse_LvDtad429_7-17-24")["social_group"] == "sparse"
    assert database.factors_from_name("PostCPA451_8-26-24")["drug"] == "pCPA"
    assert "social_group" not in database.factors_from_name("tad394_LvD_PreFLX_5-18-24")


def test_age_and_stage_are_not_factors(tmp_path):
    db = tmp_path / "db"
    r = _results(tmp_path / "run", ["tad1_LvD_1-2-24"], extra={"age_dpf": [13], "stage_NF": [48], "clutch": [2],
                                                              "sheet": ["Dense LvD"]})
    database.add_results(r, db, log=lambda *_: None)
    df, names = database.table(db)
    assert "age_dpf" not in names and "stage_NF" not in names and "clutch" in names
    assert df.loc[0, "social_group"] == "dense"  # from the scoring sheet's name


def test_database_add_update_and_your_factors(tmp_path):
    db = tmp_path / "db"
    r1 = _results(tmp_path / "run1", ["tad394_LvD_PreFLX_5-18-24", "tad395_LvD_PreFLX_5-18-24"],
                  extra={"condition": ["a", "b"]})
    c = database.add_results(r1, db, log=lambda *_: None)
    assert c == {"added": 2, "updated": 0, "skipped": 0, "kept": 0}
    df, names = database.table(db)
    assert len(df) == 2 and set(df["test"]) == {"LvD"}
    assert {"tadpole", "drug", "drug_phase", "recorded", "condition"} <= set(names)
    key = df.loc[df["trial"] == "tad394_LvD_PreFLX_5-18-24", "key"].iloc[0]
    database.set_factor([key], "group", "control", db)
    database.set_factor([key], "drug", "none really", db)  # yours wins over the name
    # analysed again: the record is replaced, your factors stay
    c = database.add_results(_results(tmp_path / "run2", ["tad394_LvD_PreFLX_5-18-24"], pi=[0.9]), db, log=lambda *_: None)
    assert c["updated"] == 1
    df, names = database.table(db)
    row = df.set_index("key").loc[key]
    assert row["roi_frac_time"] == pytest.approx(0.9) and row["group"] == "control" and row["drug"] == "none really"
    assert row["results_folder"].endswith("run2")
    database.set_factor([key], "drug", "", db)  # empty = back to the value from the name
    assert database.table(db)[0].set_index("key").loc[key, "drug"] == "FLX"
    assert database.remove([key], db) == 1 and len(database.table(db)[0]) == 1


def test_factors_round_trip_through_excel(tmp_path):
    db = tmp_path / "db"
    database.add_results(_results(tmp_path / "run", ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24"]), db, log=lambda *_: None)
    x = database.export_factors(tmp_path / "factors.xlsx", db)
    sheet = pd.read_excel(x, sheet_name="Factors", dtype=str).fillna("")
    sheet.loc[0, "group"] = "control"
    sheet["clutch"] = ["3", ""]
    sheet.to_excel(x, sheet_name="Factors", index=False)
    assert database.import_factors(x, db) == 2
    df, names = database.table(db)
    assert "clutch" in names and df.set_index("trial").loc["tad1_LvD_1-2-24", "group"] == "control"
    out = database.export_table(tmp_path / "all.xlsx", db)
    assert "LvD key results" in pd.ExcelFile(out).sheet_names


def test_database_reports(tmp_path):
    db = tmp_path / "db"
    n = 16
    trials = [f"{'dense' if i % 2 else 'sparse'}{400 + i}_Trial1_10-{1 + i % 3}-24" for i in range(n)]
    pi = np.where(np.arange(n) % 2, 0.6, 0.3) + np.random.default_rng(3).normal(0, 0.05, n)
    database.add_results(_results(tmp_path / "run", trials, pi=pi), db, log=lambda *_: None)
    page = database.compare_report("LvD", "social_group", None, db)
    assert page.exists() and "Social group" in page.read_text(encoding="utf-8")
    page = database.factors_report("LvD", db)
    text = page.read_text(encoding="utf-8")
    assert "what goes with the preference" in text.lower() and "social group" in text.lower()
    assert (page.parent / "what_goes_with_the_preference.xlsx").exists()
    num = pd.read_excel(page.parent / "what_goes_with_the_preference.xlsx", sheet_name="Links")
    assert "mean_speed_mm_s" in set(num["Measure code"])  # built to go with the PI
    assert not num["Measure code"].str.startswith("roi_frac_time").any()  # the PI itself is not a predictor
    with pytest.raises(ValueError):
        database.factors_report("GvL", db)  # no green/light trials yet


def test_standing_comparisons_use_untreated_first_tests(tmp_path):
    """Social groups and IVF vs naturally mated: trials after a drug and repeat tests of a tadpole are left
    out, exclude = yes is respected, groups come in the lab's order."""
    db = tmp_path / "db"
    trials = ([f"single{400 + i}_Trial1_10-1-24" for i in range(4)] + [f"single{400 + i}_Trial2_10-2-24" for i in range(4)]
              + [f"Sparse_LvDtad{410 + i}_10-1-24" for i in range(4)] + [f"dense{420 + i}_Trial1_10-1-24" for i in range(4)]
              + ["PostCPA430_10-1-24", "LABAivf_440_11-2-24", "LABAivf_441_11-2-24", "LabBivf_442_10-29-24"])
    pi = np.linspace(0.2, 0.8, len(trials))
    database.add_results(_results(tmp_path / "run", trials, pi=pi), db, log=lambda *_: None)
    database.set_factor(["LvD|dense423_Trial1_10-1-24"], "exclude", "yes", db)
    page = database.standard_report("social", "LvD", db)
    text = page.read_text(encoding="utf-8")
    assert "single 4, sparse 4, dense 3" in text  # 4 repeat tests and 1 excluded trial left out
    assert "4 repeat tests" in text and "Social groups: single vs sparse vs dense" in text
    per = pd.read_excel(next(page.parent.glob("*.xlsx")), sheet_name="All statistics per group")
    assert per.loc[per["Measure code"] == "roi_frac_time", "Group"].tolist() == ["single", "sparse", "dense"]
    page = database.standard_report("mating", "LvD", db)
    text = page.read_text(encoding="utf-8")
    assert "naturally mated 11, IVF 3" in text  # 4 + 4 + 3; PostCPA430 is after a drug
    assert "1 trial after a drug" in text
    with pytest.raises(ValueError):
        database.standard_report("mating", "GvL", db)


def test_social_groups_from_the_scoring_workbook(tmp_path):
    """Lab's workbook: one sheet per social group, a block per tadpole headed 'TAD n'; remembered, so trials
    added later get their group too; odd sheets and labels are reported."""
    wb = tmp_path / "Social groups.xlsx"
    blank = [""] * 9

    def sheet(tads):
        rows = [blank[:], blank[:], blank[:], blank[:], blank[:], blank[:]]
        for i, (t, label) in enumerate(tads):
            rows[3][1 + 4 * i], rows[4][1 + 4 * i], rows[5][1 + 4 * i] = f"TAD {t}", "LvD", label
        return pd.DataFrame(rows)

    with pd.ExcelWriter(wb, engine="openpyxl") as xw:
        sheet([(401, "Dense-LvD-1/2/24"), (402, "Dense-LvD-1/2/24")]).to_excel(xw, sheet_name="Dense LvD", index=False, header=False)
        sheet([(403, "Sparse-LvD-1/2/24")]).to_excel(xw, sheet_name="Individual LvD", index=False, header=False)
        sheet([(404, "SS-LvD-1/2/24")]).to_excel(xw, sheet_name="Same Batch", index=False, header=False)
        sheet([(405, "LabB-LvD-1/2/24")]).to_excel(xw, sheet_name="LabB IVF Tads", index=False, header=False)
    groups, notes = database.social_groups_from_workbook(wb)
    assert groups == {"401": "dense", "402": "dense", "403": "single"}
    assert any("TAD 403" in n for n in notes) and any("Same Batch" in n for n in notes)
    assert not any("LabB" in n for n in notes)  # IVF sheets are not social groups, and not a problem
    db = tmp_path / "db"
    database.add_results(_results(tmp_path / "r1", [f"LvDtad{t}_1-2-24" for t in (401, 403, 404)]), db, log=lambda *_: None)
    res = database.read_social_workbook(wb, db)
    assert res["trials"] == 2
    # the wrong Excel file: it says so, and the groups and the remembered workbook stay as they are
    other = tmp_path / "Shopping list.xlsx"
    pd.DataFrame({"a": [1]}).to_excel(other, index=False)
    with pytest.raises(ValueError, match="Nothing was changed"):
        database.read_social_workbook(other, db)
    assert database.table(db)[0].set_index("trial").loc["LvDtad401_1-2-24", "social_group"] == "dense"
    assert database.get_setting("social_workbook", db) == str(wb.resolve())
    database.add_results(_results(tmp_path / "r2", ["LvDtad402_1-3-24"]), db, log=lambda *_: None)
    t = database.table(db)[0].set_index("trial")["social_group"]
    assert t["LvDtad401_1-2-24"] == "dense" and t["LvDtad403_1-2-24"] == "single" and t["LvDtad402_1-3-24"] == "dense"
    assert pd.isna(t["LvDtad404_1-2-24"])
    database.set_factor(["LvD|LvDtad401_1-2-24"], "social_group", "sparse", db)  # yours win over the workbook
    assert database.table(db)[0].set_index("trial").loc["LvDtad401_1-2-24", "social_group"] == "sparse"
    # a tadpole without a social group (Same Batch) is left out of the social comparison only: it still
    # counts as naturally mated and in its test's PI
    database.add_results(_results(tmp_path / "r3", ["LvDtad403_1-3-24", "Ind_LvDtad407_1-3-24", "LabBivf_360_1-2-24",
                                                    "LabBivf_361_1-2-24"]), db, log=lambda *_: None)
    database.set_factor(["LvD|LvDtad401_1-2-24"], "social_group", "", db)
    tab = database.table(db)[0].set_index("trial")
    assert tab.loc["LvDtad404_1-2-24", "mating"] == "naturally mated" and "exclude" not in tab.columns
    social = database.standard_report("social", "LvD", db).read_text(encoding="utf-8")
    assert "without a social group left out of this comparison only" in social and "LvDtad404_1-2-24" in social
    mating = database.standard_report("mating", "LvD", db).read_text(encoding="utf-8")
    assert "naturally mated 5, IVF 2" in mating  # 401, 402, 403, 404 (Same Batch) and 407


def test_database_keeps_the_recommended_model_per_test(tmp_path, monkeypatch):
    """The same trials analysed with two models (the validation set): light/dark keeps v3 and green/light v4,
    whatever order the folders are added in; between other models the newest analysis counts."""
    monkeypatch.setattr(database, "recommended_models", lambda: {"LvD": "tadpole_v3", "GvL": "tadpole_v4"})
    db, quiet = tmp_path / "db", (lambda *_: None)
    lvd, gvl = ["LvDtad1_1-2-24", "LvDtad2_1-2-24"], ["GvLtad3_1-2-24"]
    for i, (model, order) in enumerate((("tadpole_v4", "first"), ("tadpole_v3", "second"), ("tadpole_v4", "third"))):
        r = _results(tmp_path / f"l{i}", lvd, extra={"tracking_model": model})
        g = _results(tmp_path / f"g{i}", gvl, test="GvL", extra={"tracking_model": model})
        database.add_results(r, db, log=quiet)
        database.add_results(g, db, log=quiet)
    t = database.table(db)[0].set_index("trial")["tracking_model"]
    assert t[lvd].tolist() == ["tadpole_v3"] * 2 and t[gvl].tolist() == ["tadpole_v4"]
    c = database.add_results(_results(tmp_path / "x", lvd, extra={"tracking_model": "tadpole_v4"}), db, log=quiet)
    assert c["kept"] == 2 and c["updated"] == 0
    c = database.add_results(_results(tmp_path / "y", lvd, extra={"tracking_model": "tadpole_v3"}), db, log=quiet)
    assert c["updated"] == 2  # re-analysed with the recommended model: the newest counts


def test_extreme_is_a_result_for_every_tadpole(tmp_path):
    assert database.extreme_of(0.05, "LvD") == "extreme avoider" and database.extreme_of(0.80, "LvD") == "extreme preferrer"
    assert database.extreme_of(0.70, "LvD") == "no" and database.extreme_of(0.70, "GvL") == "extreme preferrer"
    assert database.extreme_of(0.5, "LvD") == "no" and database.extreme_of(float("nan")) == ""
    assert database.extreme_of(0.85, "Other") == "no"  # other tests: 0.10 / 0.90
    db = tmp_path / "db"
    trials = [f"tad{20 + i}_LvD_1-2-24" for i in range(6)] + [f"LabBivf_{60 + i}_1-2-24" for i in range(4)]
    pi = [0.02, 0.95, 0.5, 0.4, 0.97, 0.3, 0.05, 0.06, 0.2, 0.3]
    database.add_results(_results(tmp_path / "run", trials, pi=pi), db, log=lambda *_: None)
    df, _ = database.table(db)
    assert (df.set_index("trial")["extreme"] == "extreme avoider").sum() == 3  # IVF tadpoles count too
    text = database.standard_report("mating", "LvD", db).read_text(encoding="utf-8")
    assert ("naturally mated 1 extreme avoider and 2 extreme preferrers of 6; IVF 2 extreme avoiders and 0 extreme "
            "preferrers of 4") in text
    assert "Share of extreme avoiders: no clear difference" in text and "Share of extreme preferrers: " in text


def test_extreme_limits_follow_barrus_2026():
    """The per-test limits are the 2.5th / 97.5th percentiles of a beta distribution with the mean and SD of
    untreated single tadpoles in Barrus et al. 2026, Table 1 (mean = SD / CV)."""
    from scipy import stats

    for test, sds, cvs in (("LvD", (0.20, 0.18), (0.518, 0.453)), ("GvL", (0.14, 0.15), (0.473, 0.527))):
        m = float(np.mean([s / c for s, c in zip(sds, cvs)]))
        sd = float(np.sqrt(np.mean(np.square(sds))))
        k = m * (1 - m) / sd ** 2 - 1
        lo, hi = stats.beta.ppf([0.025, 0.975], m * k, (1 - m) * k)
        assert database.extreme_limits(test) == (round(float(lo), 2), round(float(hi), 2))


def test_bh_q_values():
    q = database._bh([0.01, 0.04, 0.03, np.nan])
    assert q[0] == pytest.approx(0.03) and q[1] == pytest.approx(0.04) and np.isnan(q[3])


def test_add_results_only_named_trials(tmp_path):
    # re-analysed trials of a run (a fix applied to some of them): only their rows are refreshed
    db = tmp_path / "db"
    names = ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24", "tad3_LvD_1-2-24"]
    database.add_results(_results(tmp_path / "run", names, pi=[0.1, 0.2, 0.3]), db, log=lambda *_: None)
    r = _results(tmp_path / "run", names, pi=[0.5, 0.6, 0.7])  # the same run folder, all rows rewritten
    c = database.add_results(r, db, log=lambda *_: None, only={"tad2_LvD_1-2-24"})
    assert c["updated"] == 1
    pi = database.table(db)[0].set_index("trial")["roi_frac_time"]
    assert pi["tad2_LvD_1-2-24"] == pytest.approx(0.6)
    assert pi["tad1_LvD_1-2-24"] == pytest.approx(0.1) and pi["tad3_LvD_1-2-24"] == pytest.approx(0.3)
