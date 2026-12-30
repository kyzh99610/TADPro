"""Audit fixes in the results database (database.py) and the 'tadpole db' command: trial names, one test per
tadpole, exclude = yes, Excel round trip against the export, group names, report folders."""

import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from tadpole_behavior import cli, database

QUIET = lambda *_: None  # noqa: E731


def _results(folder: Path, trials: list[str], test="LvD", pi=None, extra=None) -> Path:
    """A results folder with summary.csv (as in test_app_tidy)."""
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


NAT, IVF = "naturally mated", "IVF"
NAMES = [  # name, tadpole, recorded, drug, drug_phase, social_group, mating
    ("tad394_LvD_PreFLX_5-18-24", "394", "2024-05-18", "FLX", "before", None, NAT),
    ("PostCPA451_8-26-24", "451", "2024-08-26", "pCPA", "after", None, NAT),
    ("pCPA_LvDtad424_7-17-24", "424", "2024-07-17", "pCPA", "after", None, NAT),
    ("tad381_LvD_pCPAtreated_04-15-24", "381", "2024-04-15", "pCPA", "after", None, NAT),
    ("tad381_LvD_pre-pCPA_04-14-24", "381", "2024-04-14", "pCPA", "before", None, NAT),
    ("tad391_LvD_PrepCPA_5-3-24", "391", "2024-05-03", "pCPA", "before", None, NAT),
    ("tad390_LvD_PostCPA_5-4-24", "390", "2024-05-04", "pCPA", "after", None, NAT),
    ("tad353_LvD_pCPA_02-4-24", "353", "2024-02-04", "pCPA", "after", None, NAT),
    ("LABAivf_476_11-2-24", "476", "2024-11-02", None, None, None, IVF),
    ("LabBivf_469_10-29-24", "469", "2024-10-29", None, None, None, IVF),
    ("Tad479_LabAlabIVF_11-3-24", "479", "2024-11-03", None, None, None, IVF),
    ("dense467_Trial2_10-6-24", "467", "2024-10-06", None, None, "dense", NAT),
    ("single465_Trial1_10-3-24", "465", "2024-10-03", None, None, "single", NAT),
    ("Ind_LvDtad417_7-16-24", "417", "2024-07-16", None, None, "single", NAT),
    ("IndvLvDtad415_7-15-24", "415", "2024-07-15", None, None, "single", NAT),
    ("SparseLvDtad421_7-15-24", "421", "2024-07-15", None, None, "sparse", NAT),
    ("SameBatch_LvDtad444_8-21-24", "444", "2024-08-21", None, None, None, NAT),
    ("LvDtad449_8-24-24", "449", "2024-08-24", None, None, None, NAT),
    ("tad5_LvD_10-2-24", "5", "2024-10-02", None, None, None, NAT),  # not the month (10)
    ("PreCPA451_8-25-24", "451", "2024-08-25", "pCPA", "before", None, NAT),
    ("tad7_LvD_Pre-CPA_8-25-24", "7", "2024-08-25", "pCPA", "before", None, NAT),
    ("Ind460_LvD_9-7-24", "460", "2024-09-07", None, None, "single", NAT),
    ("LabA_420_LvD_11-2-24", "420", "2024-11-02", None, None, None, IVF),  # LabA and LabB tadpoles are IVF
    ("LabB_421_LvD_10-29-24", "421", "2024-10-29", None, None, None, IVF),
]


@pytest.mark.parametrize("name,tadpole,recorded,drug,phase,social,mating", NAMES)
def test_factors_from_trial_names(name, tadpole, recorded, drug, phase, social, mating):
    f = database.factors_from_name(name)
    got = (f.get("tadpole"), f.get("recorded"), f.get("drug"), f.get("drug_phase"), f.get("social_group"),
           f.get("mating"))
    assert got == (tadpole, recorded, drug, phase, social, mating)


def test_name_details():
    assert database.factors_from_name("LABAivf_476_11-2-24")["origin"] == "LabA IVF"
    assert database.factors_from_name("LabBivf_469_10-29-24")["origin"] == "LabB IVF"
    assert "origin" not in database.factors_from_name("tad394_LvD_PreFLX_5-18-24")
    assert database.factors_from_name("tad5_LvD_Trial12_10-2-24")["trial_no"] == "12"
    assert database.factors_from_name("tad5_LvD_Trial12_10-2-24")["tadpole"] == "5"
    # 'ind' inside a word is not single housing
    for name in ("Index_LvDtad5_1-2-24", "tad5_Indoor_LvD_1-2-24", "tad5_LvD_window_1-2-24"):
        assert "social_group" not in database.factors_from_name(name), name
    for text in ("Individual LvD", "Ind_LvDtad417_7-16-24", "IndvLvDtad415_7-15-24", "Ind460_LvD_9-7-24",
                 "single465_Trial1_10-3-24", "tad5_LvD_single_1-2-24"):
        assert database._social(text) == "single", text
    assert database._social("Index") == "" and database._social("Indoor tank") == ""


def test_the_animal_includes_its_source():
    df = pd.DataFrame({"trial": ["LvDtad420_1-2-24", "LABAivf_420_11-2-24", "x_y"], "tadpole": ["420", "420", ""],
                       "origin": [np.nan, "LabA IVF", np.nan]})
    a = database.animal_of(df)
    assert a.iloc[0] != a.iloc[1] and a.iloc[2] == "trial|x_y"


def test_lab_and_laba_tadpole_420_are_two_animals(tmp_path):
    db = tmp_path / "db"
    trials = [f"LvDtad{t}_1-2-24" for t in (420, 421, 422)] + [f"LABAivf_{t}_11-2-24" for t in (420, 421, 422)]
    database.add_results(_results(tmp_path / "run", trials), db, log=QUIET)
    text = database.standard_report("mating", "LvD", db).read_text(encoding="utf-8")
    assert "naturally mated 3, IVF 3" in text and "repeat test" not in text
    assert "exact test, p = " in text and "p = &lt;" not in text  # fmt_p: 'p < 0.001', never 'p = < 0.001'


def test_workbook_groups_are_for_the_labs_own_tadpoles(tmp_path):
    wb = tmp_path / "Social groups.xlsx"
    rows = [[""] * 9 for _ in range(6)]
    for i, t in enumerate((420, 421)):
        rows[3][1 + 4 * i], rows[4][1 + 4 * i], rows[5][1 + 4 * i] = f"TAD {t}", "LvD", "Dense-LvD-1/2/24"
    with pd.ExcelWriter(wb, engine="openpyxl") as xw:
        pd.DataFrame(rows).to_excel(xw, sheet_name="Dense LvD", index=False, header=False)
    db = tmp_path / "db"
    database.add_results(_results(tmp_path / "run", ["LvDtad420_1-2-24", "LABAivf_420_11-2-24",
                                                     "LabBivf_421_10-29-24"]), db, log=QUIET)
    res = database.read_social_workbook(wb, db)
    assert res["trials"] == 1 and any("IVF trial(s)" in n and "LABAivf_420" in n for n in res["notes"])
    soc = database.table(db)[0].set_index("trial")["social_group"]
    assert soc["LvDtad420_1-2-24"] == "dense"
    assert pd.isna(soc["LABAivf_420_11-2-24"]) and pd.isna(soc["LabBivf_421_10-29-24"])


def test_group_names_typed_in_another_case_join_their_group(tmp_path):
    db = tmp_path / "db"
    trials = [f"single{400 + i}_Trial1_10-1-24" for i in range(4)] + [f"sparse{410 + i}_Trial1_10-1-24" for i in range(4)]
    database.add_results(_results(tmp_path / "run", trials), db, log=QUIET)
    database.set_factor(["LvD|single400_Trial1_10-1-24", "LvD|single401_Trial1_10-1-24"], "social_group", "Single", db)
    database.set_factor(["LvD|sparse410_Trial1_10-1-24"], "social_group", " SPARSE ", db)
    page = database.standard_report("social", "LvD", db)
    assert "single 4, sparse 4, dense 0" in page.read_text(encoding="utf-8")
    per = pd.read_excel(next(page.parent.glob("*.xlsx")), sheet_name="All statistics per group")
    assert set(per["Group"]) == {"single", "sparse"}


def test_an_excluded_first_test_is_not_replaced_by_a_later_one(tmp_path):
    db = tmp_path / "db"
    trials = ([f"single{400 + i}_Trial1_10-1-24" for i in range(4)] + [f"single{400 + i}_Trial2_10-2-24" for i in range(4)]
              + [f"sparse{410 + i}_Trial1_10-1-24" for i in range(4)])
    database.add_results(_results(tmp_path / "run", trials), db, log=QUIET)
    database.set_factor(["LvD|single400_Trial1_10-1-24"], "exclude", "yes", db)
    database.set_factor(["LvD|single401_Trial2_10-2-24"], "exclude", "yes", db)  # a repeat: no effect
    text = database.standard_report("social", "LvD", db).read_text(encoding="utf-8")
    assert "single 3, sparse 4" in text
    assert "1 tadpole(s) whose first test is marked exclude = yes are left out (their later tests are not used " \
           "instead)" in text
    page = database.factors_report("LvD", db)
    text = page.read_text(encoding="utf-8")
    assert "7 tadpoles, PI" in text and "1 tadpole(s) whose first test is marked exclude = yes" in text
    used = pd.read_excel(page.parent / "what_goes_with_the_preference.xlsx", sheet_name="Tadpoles")["trial"]
    assert "single400_Trial2_10-2-24" not in set(used) and "single400_Trial1_10-1-24" not in set(used)


def test_factors_report_counts_each_tadpole_once(tmp_path):
    db = tmp_path / "db"
    singles = [f"single{400 + i}_Trial1_10-1-24" for i in range(6)] + [f"single{400 + i}_Trial2_10-2-24" for i in range(6)]
    before = [f"tad{420 + i}_LvD_PreFLX_5-18-24" for i in range(4)]
    after = [f"tad{420 + i}_LvD_FLX_5-19-24" for i in range(4)]
    database.add_results(_results(tmp_path / "run", singles + before + after), db, log=QUIET)
    page = database.factors_report("LvD", db)
    text = page.read_text(encoding="utf-8")
    assert "10 tadpoles, PI" in text and "Control tadpoles: untreated and naturally mated, one test per tadpole" in text
    assert "4 trial(s) after a drug" in text and "6 repeat test(s) of the same tadpole" in text
    readme = pd.read_excel(page.parent / "what_goes_with_the_preference.xlsx", sheet_name="Read me", header=None)
    assert "Who is included" in set(readme[0])
    # your selection: one test per tadpole, but trials after a drug are kept
    keys = [f"LvD|{t}" for t in singles + after]
    page = database.factors_report("LvD", db, keys=keys)
    text = page.read_text(encoding="utf-8")
    assert "10 tadpoles, PI" in text and "Your selection: 10 LvD tadpole(s)" in text
    used = set(pd.read_excel(page.parent / "what_goes_with_the_preference.xlsx", sheet_name="Tadpoles")["trial"])
    assert set(after) <= used and not any("Trial2" in t for t in used)


def test_compare_report_one_test_per_tadpole_in_each_group(tmp_path):
    db = tmp_path / "db"
    tads = range(1, 7)
    trials = ([f"tad{t}_LvD_PreFLX_5-17-24" for t in tads] + [f"tad{t}_LvD_PreFLX_5-18-24" for t in tads]
              + [f"tad{t}_LvD_FLX_5-19-24" for t in tads])
    pi = np.r_[np.full(12, 0.5), np.full(6, 0.2)] + np.random.default_rng(1).normal(0, 0.03, 18)
    database.add_results(_results(tmp_path / "run", trials, pi=pi), db, log=QUIET)
    page = database.compare_report("LvD", "drug_phase", "tadpole", db)
    text = page.read_text(encoding="utf-8")
    assert "6 repeat test(s) of the same tadpole within a drug phase group left out" in text
    data = pd.read_csv(page.parent / "data.csv")
    assert len(data) == 12 and data["drug_phase"].value_counts().to_dict() == {"before": 6, "after": 6}
    assert set(data.loc[data["drug_phase"] == "before", "trial"]) == {f"tad{t}_LvD_PreFLX_5-17-24" for t in tads}


def _edit_factors(path: Path, edits: dict[tuple[str, str], str], drop_snapshot=False):
    """Change cells of the 'Factors' sheet as Excel would (the other sheets stay)."""
    wb = openpyxl.load_workbook(path)
    ws = wb["Factors"]
    head = {c.value: c.column for c in ws[1]}
    rows = {ws.cell(r, head["key"]).value: r for r in range(2, ws.max_row + 1)}
    for (key, col), v in edits.items():
        ws.cell(rows[key], head[col]).value = v or None
    if drop_snapshot:
        del wb[database.EXPORTED]
    wb.save(path)


def test_reading_the_sheet_again_keeps_what_was_typed_in_the_app_since(tmp_path):
    """Typed in Excel and read back, then changed in the app: reading the same file again must not put the older
    value back (audit). 'NA' and 'None' typed in a cell are values, not empty cells."""
    db = tmp_path / "db"
    names = ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24", "tad3_LvD_1-2-24"]
    database.add_results(_results(tmp_path / "run", names), db, log=QUIET)
    k1, k2, k3 = (f"LvD|{n}" for n in names)
    group = lambda k: database.table(db)[0].set_index("key").loc[k, "group"]  # noqa: E731
    database.set_factor([k1, k2, k3], "group", "a", db)
    x = database.export_factors(tmp_path / "factors.xlsx", db)
    _edit_factors(x, {(k1, "group"): "b", (k2, "group"): "NA", (k3, "group"): "None"})
    assert database.excel_has_changes(x, db)
    assert database.import_factors(x, db) == 3
    assert [group(k) for k in (k1, k2, k3)] == ["b", "NA", "None"]
    assert not database.excel_has_changes(x, db)  # all of it was read back
    database.set_factor([k1], "group", "c", db)
    assert database.import_factors(x, db) == 0 and group(k1) == "c"
    _edit_factors(x, {(k1, "group"): "d"})  # changed in Excel after that
    assert database.excel_has_changes(x, db)
    assert database.import_factors(x, db) == 1 and group(k1) == "d"
    _edit_factors(x, {(k1, "group"): "b"})  # back to the value read first
    assert database.import_factors(x, db) == 1 and group(k1) == "b"


def test_excel_import_reads_only_the_cells_changed_since_export(tmp_path):
    db = tmp_path / "db"
    database.add_results(_results(tmp_path / "run", ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24", "tad3_LvD_PreFLX_1-2-24"]),
                         db, log=QUIET)
    k1, k2, k3 = "LvD|tad1_LvD_1-2-24", "LvD|tad2_LvD_1-2-24", "LvD|tad3_LvD_PreFLX_1-2-24"
    database.set_factor([k2], "group", "ctrl", db)
    x = database.export_factors(tmp_path / "factors.xlsx", db)
    assert openpyxl.load_workbook(x)[database.EXPORTED].sheet_state == "hidden"
    database.set_factor([k1], "group", "late", db)  # set in the app after the export
    _edit_factors(x, {(k3, "group"): "drugged", (k2, "group"): "", (k3, "drug"): ""})
    assert database.import_factors(x, db) == 2  # k3 group set, k2 group removed; k3's drug is from its name
    t = database.table(db)[0].set_index("key")
    assert t.loc[k1, "group"] == "late"  # not in the sheet as it is now: kept
    assert t.loc[k3, "group"] == "drugged" and pd.isna(t.loc[k2, "group"]) and t.loc[k3, "drug"] == "FLX"
    # the same sheet read again: nothing more changes, and a value set in the app since is neither removed
    # nor replaced by the stale workbook value
    assert database.import_factors(x, db) == 0
    database.set_factor([k1], "group", "late2", db)
    assert database.import_factors(x, db) == 0
    assert database.table(db)[0].set_index("key").loc[k1, "group"] == "late2"
    assert not ((database.factor_sources(db)["key"] == k1) & (database.factor_sources(db)["name"] == "drug")).any()
    # a file from before the snapshot: compared with the database as it is now (the earlier behaviour)
    _edit_factors(x, {}, drop_snapshot=True)
    database.import_factors(x, db)
    assert pd.isna(database.table(db)[0].set_index("key").loc[k1, "group"])


def test_a_report_made_again_replaces_its_earlier_copy(tmp_path):
    a = database._report_dir(tmp_path, "LvD by drug")
    (a / "old.html").write_text("old", encoding="utf-8")
    b = database._report_dir(tmp_path, "LvD by drug")
    assert a == b and b.name == "LvD by drug" and not (b / "old.html").exists()  # one up-to-date copy
    c = database._report_dir(tmp_path, "LvD by drug", keys=["LvD|x"])
    assert c.name == "LvD by drug - selected trials" and b.exists()  # a selection never replaces the full report


def test_cli_db_add_needs_folders_and_goes_on_after_a_bad_one(tmp_path, capsys):
    db = tmp_path / "db"
    with pytest.raises(SystemExit) as e:
        cli.main(["db", "add", "--db", str(db)])
    assert e.value.code == 2 and "usage:" in capsys.readouterr().err
    good = _results(tmp_path / "good", ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24"])
    with pytest.raises(SystemExit) as e:
        cli.main(["db", "add", str(tmp_path / "no_such_folder"), str(good), "--db", str(db), "--test", "LvD"])
    assert "1 folder(s) could not be added" in str(e.value.code)
    err = capsys.readouterr().err
    assert "Not added" in err and "no_such_folder" in err and "--test not used by 'db add'" in err
    assert len(database.table(db)[0]) == 2  # the good folder after the bad one was added
    cli.main(["db", "list", "--db", str(db), "--factor", "x", "-o", "y.xlsx"])
    out = capsys.readouterr()
    assert "--factor, -o/--output not used by 'db list'" in out.err and "tad1_LvD_1-2-24" in out.out


def test_a_trial_2_is_a_repeat_even_without_its_trial_1(tmp_path):
    """A test labelled Trial 2 or later never counts as a first test, also when that tadpole's Trial 1 is not in
    the database; comparing by trial number itself still sees every trial."""
    db = tmp_path / "db"
    trials = ([f"single{400 + i}_Trial1_10-1-24" for i in range(3)] + [f"single{400 + i}_Trial2_10-2-24" for i in range(3)]
              + [f"dense{420 + i}_Trial2_10-6-24" for i in range(2)]  # their Trial 1 is not here
              + [f"dense{430 + i}_LvD_10-6-24" for i in range(3)])
    database.add_results(_results(tmp_path / "run", trials), db, log=QUIET)
    df, _ = database.table(db, "LvD")
    first, notes = database.untreated_first_tests(df)
    assert set(first["trial"]) == {f"single{400 + i}_Trial1_10-1-24" for i in range(3)} | \
        {f"dense{430 + i}_LvD_10-6-24" for i in range(3)}
    assert any("2 test(s) labeled Trial 2 or later left out as repeat tests, although no Trial 1 of that tadpole in this "
               "test is in the database" in n and "dense420_Trial2_10-6-24" in n for n in notes)
    assert any("3 repeat test(s) of the same tadpole" in n for n in notes)  # the three with their Trial 1
    by_trial, _ = database.first_tests(df, within="trial_no")
    assert len(by_trial) == 11  # every trial is kept when trial number is the comparison itself
    text = database.standard_report("social", "LvD", db).read_text(encoding="utf-8")
    assert "single 3, sparse 0, dense 3" in text and "Trial 2 or later left out" in text


def test_drug_report_pairs_the_same_tadpoles_before_and_after(tmp_path):
    """Drug treatments, before vs after: each tadpole's first test before and first test after the drug,
    paired by tadpole (the lab's paired rule); tadpoles with only one of the two are named and left out."""
    db = tmp_path / "db"
    before = [f"tad{420 + i}_LvD_PreFLX_5-18-24" for i in range(5)]
    after = [f"tad{420 + i}_LvD_FLX_5-19-24" for i in range(5)] + ["tad430_LvD_FLX_5-19-24"]  # 430: after only
    pcpa = [f"tad{440 + i}_LvD_PrepCPA_5-3-24" for i in range(2)] + [f"tad{440 + i}_LvD_PostCPA_5-4-24" for i in range(2)]
    database.add_results(_results(tmp_path / "run", before + after + pcpa), db, log=QUIET)
    page = database.drug_report("FLX", "LvD", db)
    text = page.read_text(encoding="utf-8")
    assert "Included: 5 naturally mated LvD tadpoles tested before and after FLX, paired by tadpole" in text
    assert "1 tadpole(s) tested only before or only after FLX left out" in text and "tad430_LvD_FLX_5-19-24" in text
    comp = pd.read_excel(next(page.parent.glob("*.xlsx")), sheet_name="All statistics")
    pi = comp.set_index("Measure code").loc["roi_frac_time"]
    assert "same animals" in pi["Test"] and int(pi["Tadpole pairs"]) == 5
    with pytest.raises(ValueError, match="fewer than 3 tadpoles"):
        database.drug_report("pCPA", "LvD", db)  # only 2 pairs
    assert set(database.DRUGS) == {"pCPA", "FLX"}


def test_repeat_tests_without_a_number_are_numbered_by_date(tmp_path):
    """A first test whose name gives no trial number is Trial 1 when the same tadpole has later tests; unnumbered repeats follow by date; drug tests, unknown dates and clashes are left as they are."""
    db = tmp_path / "db"
    trials = ["tad311GvL_9-26-23", "tad311GvL_trial2_9-27-23", "tad311GvL_trial4_10-1-23",  # 1 is missing
              "tad336_lvd_11-23-23", "tad336_lvd_11-24-23",  # none named
              "tad351_lvd_02-3-24", "tad351_LvD_pCPA_02-4-24",  # a drug pair: no numbers
              "tad370_GvL_02-9-24",  # tested once: no number
              "Ind455_9-3-24", "Tad455_single_LvD"]  # a test without a date: not guessed
    tests = ["GvL"] * 3 + ["LvD"] * 4 + ["GvL"] + ["LvD"] * 2
    for t in ("GvL", "LvD"):
        database.add_results(_results(tmp_path / t, [n for n, x in zip(trials, tests) if x == t], test=t), db,
                             log=QUIET)
    df, names = database.table(db)
    no = dict(zip(df["trial"], df["trial_no"].fillna("").astype(str)))
    assert "trial_no" in names
    assert [no["tad311GvL_9-26-23"], no["tad311GvL_trial2_9-27-23"], no["tad311GvL_trial4_10-1-23"]] == ["1", "2", "4"]
    assert [no["tad336_lvd_11-23-23"], no["tad336_lvd_11-24-23"]] == ["1", "2"]
    assert no["tad351_lvd_02-3-24"] == no["tad351_LvD_pCPA_02-4-24"] == no["tad370_GvL_02-9-24"] == ""
    assert no["Ind455_9-3-24"] == no["Tad455_single_LvD"] == ""
    first, _ = database.untreated_first_tests(df[df["test"] == "LvD"])
    assert "tad336_lvd_11-23-23" in set(first["trial"]) and "tad336_lvd_11-24-23" not in set(first["trial"])


def test_ivf_drug_pairs_have_their_own_report(tmp_path):
    """IVF tadpoles given a drug are reported apart from the naturally mated ones: the
    naturally mated report is unchanged by them, and the IVF pairs have their own report and folder."""
    db = tmp_path / "db"
    nat = [f"tad{420 + i}_LvD_PreFLX_5-18-24" for i in range(5)] + [f"tad{420 + i}_LvD_FLX_5-19-24" for i in range(5)]
    database.add_results(_results(tmp_path / "run", nat), db, log=QUIET)
    alone = database.drug_report("FLX", "LvD", db).parent / "data.csv"
    before = pd.read_csv(alone)[["trial", "roi_frac_time"]].sort_values("trial").reset_index(drop=True)
    ivf = [f"LabAIVF_{529 + i}_LvD_preFLX_11-30-24" for i in range(4)] + \
          [f"LabAIVF_{529 + i}_LvD_postFLX_12-1-24" for i in range(4)]
    database.add_results(_results(tmp_path / "run_ivf", ivf), db, log=QUIET)
    page = database.drug_report("FLX", "LvD", db)
    text = page.read_text(encoding="utf-8")
    assert "Included: 5 naturally mated LvD tadpoles tested before and after FLX" in text
    assert "4 IVF tadpole(s) given FLX left out" in text and "IVF FLX before vs after" in text
    after = pd.read_csv(page.parent / "data.csv")[["trial", "roi_frac_time"]].sort_values("trial")
    pd.testing.assert_frame_equal(before, after.reset_index(drop=True))  # the IVF pairs change nothing here
    own = database.drug_report("FLX", "LvD", db, mating="IVF")
    assert own.parent.name == "IVF FLX before vs after" and own.parent.parent == page.parent.parent
    text = own.read_text(encoding="utf-8")
    assert "Included: 4 IVF LvD tadpoles tested before and after FLX" in text
    assert "5 naturally mated tadpole(s) given FLX left out" in text
    assert set(pd.read_csv(own.parent / "data.csv")["trial"]) == set(ivf)
    with pytest.raises(ValueError, match="No LvD trials of IVF tadpoles with pCPA"):
        database.drug_report("pCPA", "LvD", db, mating="IVF")
    with pytest.raises(ValueError, match="mating must be one of"):
        database.drug_report("FLX", "LvD", db, mating="both")
    assert "IVF FLX before vs after" in database.reports_index(db).read_text(encoding="utf-8")


def test_age_report_groups_by_dpf_and_correlates(tmp_path):
    """Age (dpf) at stage 48: untreated, naturally mated tadpoles with an age, grouped by dpf, with the Spearman
    correlation of each measure (build-up/loss included) with dpf; IVF tadpoles are left out."""
    db = tmp_path / "db"
    trials = [f"tad{420 + i}_LvD_5-18-24" for i in range(10)] + ["LabBivf_469_10-29-24", "LabBivf_470_10-29-24"]
    ages = [11, 11, 12, 12, 13, 13, 14, 14, 15, 16, 11, 11]
    database.add_results(_results(tmp_path / "run", trials, extra={"age_dpf": ages}), db, log=QUIET)
    page = database.age_report("LvD", db)
    text = page.read_text(encoding="utf-8")
    assert page.parent.name == "Age" and page.parent.parent.name == "LvD - light vs dark"
    assert "Included: 10 untreated, naturally mated LvD tadpoles with a recorded age" in text
    assert "2 IVF tadpole(s) left out" in text and "Spearman with dpf, PI" in text
    sp = pd.read_csv(page.parent / "spearman_vs_dpf.csv")
    assert "roi_frac_time" in set(sp["column"]) and sp["q"].notna().all()
    again = database.age_report("LvD", db)
    assert again == page  # made again: replaces the earlier copy


def test_reports_are_grouped_by_test_with_a_start_page(tmp_path):
    db = tmp_path / "db"
    assert database.report_folder(db, "LvD Social groups").relative_to(db / "reports").as_posix() == \
        "LvD - light vs dark/Social groups"
    assert database.report_folder(db, "GvL what goes with the preference").parent.name == "GvL - green vs light"
    assert database.report_folder(db, "LvD by clutch").parent.name == "Your own selections"
    assert database.report_folder(db, "LvD Social groups", keys=["x"]).name == "LvD Social groups - selected trials"
    page = database.report_folder(db, "LvD Social groups") / "group_comparison_social_group.html"
    page.parent.mkdir(parents=True)
    page.write_text("<html></html>", encoding="utf-8")
    text = database.reports_index(db).read_text(encoding="utf-8")
    assert "LvD - light vs dark" in text and "Social groups" in text and "Single vs sparse vs dense" in text
