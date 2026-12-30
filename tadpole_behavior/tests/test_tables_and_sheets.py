"""Report pages get the table kit once; Excel files get filters, frozen headings, number formats, meanings and PI
bars, without any value changing, and styling twice changes nothing more."""
import openpyxl
import pandas as pd

from tadpole_behavior import tablekit, xlsx_style


def test_table_kit_goes_in_once_before_the_end_of_the_page(tmp_path):
    page = "<html><body><table><tr><th>PI</th></tr><tr><td>0.4</td></tr></table></body></html>"
    once = tablekit.add(page)
    assert once.count(tablekit.START) == 1 and once.index(tablekit.END) < once.lower().rindex("</body>")
    assert tablekit.add(once) == once  # a page that has it keeps one copy
    assert tablekit.strip(once) == page
    p = tmp_path / "r.html"
    p.write_text(page, encoding="utf-8")
    assert tablekit.upgrade_file(p) and not tablekit.upgrade_file(p)
    q = tmp_path / "no_tables.html"
    q.write_text("<html><body>text</body></html>", encoding="utf-8")
    assert not tablekit.upgrade_file(q)  # a page without tables is left as it is


def _book(path):
    df = pd.DataFrame({"Trial": ["tad1_LvD_1-2-24", "tad2_LvD_1-2-24", "tad3_LvD_1-2-24"],
                       "Preference index (PI)": [0.4213197, 0.7, 0.05],
                       "Swimming bouts": [6, 12, 3],
                       "Mean bout duration (s)": [18.04, 33.333, 7.1],
                       "PI percentile": [12.0, 80.0, 45.0]})
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame([("TITLE", ""), ("Sheet", "What it holds")]).to_excel(xw, sheet_name="Read me", index=False,
                                                                           header=False)
        df.to_excel(xw, sheet_name="Key results", index=False)
        xlsx_style.tidy_book(xw.book)
    return df


def test_excel_sheets_are_ready_to_sort_filter_and_compare(tmp_path):
    p = tmp_path / "results.xlsx"
    df = _book(p)
    ws = openpyxl.load_workbook(p)["Key results"]
    assert ws.auto_filter.ref == "A1:E4" and ws.freeze_panes == "B2"
    heads = {c.value: c for c in ws[1]}
    assert heads["Preference index (PI)"].font.bold and heads["Preference index (PI)"].comment is not None
    assert ws["B2"].number_format == "0.000" and ws["C2"].number_format == "0" and ws["D2"].number_format == "0.0"
    assert ws["B2"].value == df.iloc[0, 1]  # only the display is rounded
    bars = [str(r.sqref) for r in ws.conditional_formatting]
    assert bars == ["B2:B4"]  # the PI from 0 to 1; not the percentile
    assert ws.column_dimensions["A"].width >= len("tad1_LvD_1-2-24")
    readme = openpyxl.load_workbook(p)["Read me"]
    assert readme.auto_filter.ref is None and readme.column_dimensions["B"].width == 110


def test_styling_an_old_file_again_keeps_every_value_and_adds_nothing_twice(tmp_path):
    p = tmp_path / "old.xlsx"
    pd.DataFrame({"Trial": ["a", "b", "c"], "PI": [0.1, 0.2, 0.3]}).to_excel(p, sheet_name="Key results", index=False)
    before = pd.read_excel(p, sheet_name=None)
    assert xlsx_style.upgrade_file(p) and xlsx_style.upgrade_file(p)
    after = pd.read_excel(p, sheet_name=None)
    assert all(before[k].equals(after[k]) for k in before)
    ws = openpyxl.load_workbook(p)["Key results"]
    assert len(list(ws.conditional_formatting)) == 1 and ws.auto_filter.ref == "A1:B4"
