"""One look for every Excel file the program writes, made for comparing measures.

On each table sheet:
  - the heading row is bold on blue, wrapped, and stays in view (frozen); the first column (trial, tadpole,
    behavior...) stays in view too;
  - a filter button on every heading: sort or filter by any column (Data > Filter in Excel);
  - each column as wide as its contents (not wider than 45 characters; longer text wraps); a width the program
    chose is kept unless it cuts the contents;
  - numbers shown with sensible decimals per column (0.442, 33.3, 400): the cell keeps the full value;
  - the PI columns get a bar from 0 to 1 in each cell, to compare tadpoles at a glance;
  - a heading whose meaning is known gets it as a note (rest the mouse on the heading).
'Read me' and 'Key' sheets (two columns of text) get bold terms and wrapped text.

`tidy_book(wb)` styles a workbook as it is written; `upgrade_file(path)` styles one written earlier (only what
is missing is added, so running it again changes nothing).
"""
from __future__ import annotations

import math
from pathlib import Path

TEXT_SHEETS = {"read me", "how to", "how to use", "key to abbreviations", "key", "empty", "about"}
PI_HEADS = {"pi", "preference index (pi)", "mean pi", "roi_frac_time", "pi (time in roi / time seen)"}
HEAD_FILL = "DDEBF7"
WIDEST = 45


def _is_text_sheet(ws) -> bool:
    return ws.title.strip().lower() in TEXT_SHEETS


def meanings() -> dict[str, str]:
    """{heading: what it means}, from the program's own explanations (key results, abbreviations, column names)."""
    out: dict[str, str] = {}
    try:
        from .glossary import ABBREVIATIONS, COLUMN_NAMES
        for abbr, text in ABBREVIATIONS:
            out.setdefault(str(abbr), text)
        for code, name in COLUMN_NAMES.items():
            out.setdefault(code, f"{name}. Column {code}.")
            out.setdefault(name, f"Column {code} of summary.csv.")
    except Exception:  # noqa: BLE001
        pass
    try:
        from .results_book import CHECK_HEADING, CHECK_HELP, KEY
        for _, head, expl in KEY:
            out[head] = expl
        out[CHECK_HEADING] = CHECK_HELP
    except Exception:  # noqa: BLE001
        pass
    try:
        from .compare_groups import MEASURES
        for code, label, unit, _ in MEASURES:
            out.setdefault(code, f"{label}" + (f" ({unit})" if unit else "") + f". Column {code}.")
    except Exception:  # noqa: BLE001
        pass
    return out


def _fmt_for(values: list[float]) -> str:
    """One number format for a column, from its values: whole numbers plain, else decimals by size."""
    vals = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
    if not vals:
        return ""
    if all(float(v).is_integer() for v in vals):
        return "0" if max(abs(v) for v in vals) < 1e15 else ""
    mid = sorted(abs(v) for v in vals)[len(vals) // 2]
    return "0.000" if mid < 1 else "0.00" if mid < 10 else "0.0" if mid < 1000 else "#,##0"


def tidy_table(ws, help_text: dict[str, str] | None = None, freeze: str | None = None) -> None:
    from openpyxl.comments import Comment
    from openpyxl.formatting.rule import DataBarRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    nrow, ncol = ws.max_row, ws.max_column
    if nrow < 1 or ncol < 1 or ws.cell(1, 1).value is None and ncol == 1:
        return
    heads = [ws.cell(1, j).value for j in range(1, ncol + 1)]
    fill = PatternFill("solid", fgColor=HEAD_FILL)
    first = str(heads[0] or "").strip().lower()
    if ws.freeze_panes in (None, "A1"):
        ws.freeze_panes = freeze or ("B2" if ncol > 3 and first not in ("", "test") else "A2")
    if nrow >= 3 and not ws.auto_filter.ref and not ws.merged_cells.ranges:
        ws.auto_filter.ref = f"A1:{get_column_letter(ncol)}{nrow}"
    longest_head = 0
    have_bars = {str(r.sqref) for r in ws.conditional_formatting}
    sample = min(nrow, 400)
    for j, h in enumerate(heads, 1):
        c = ws.cell(1, j)
        c.font = Font(bold=True)
        if c.fill is None or c.fill.fill_type is None:
            c.fill = fill
        c.alignment = Alignment(wrap_text=True, vertical="top")
        name = "" if h is None else str(h)
        if help_text and name in help_text and c.comment is None:
            c.comment = Comment(help_text[name], "TADPro", width=340, height=130)
        letter = get_column_letter(j)
        col = [ws.cell(i, j).value for i in range(2, sample + 1)]
        # width: as wide as the contents (headings wrap at their longest word), unless the program set one
        explicit = letter in ws.column_dimensions  # a width the program (or an earlier styling) chose
        dim = ws.column_dimensions[letter]
        lens = [len(str(v)) if not isinstance(v, float) else len(f"{v:.3f}") for v in col if v is not None]
        head_word = max((len(w) for w in name.split()), default=4)
        want = max([min(len(name), 18), head_word] + lens) + 2 if lens or name else 10
        width = max(8, min(WIDEST, want))
        if not explicit or (dim.width or 0) < width:  # a set width is kept, unless it cuts the contents
            dim.width = width
        longest_head = max(longest_head, math.ceil(len(name) / max(1, (dim.width or width) - 2)))
        # numbers: sensible decimals for the whole column (the cell keeps its full value)
        fmt = _fmt_for(col)
        long_text = any(isinstance(v, str) and len(v) > (dim.width or width) for v in col)
        for i in range(2, nrow + 1):
            cell = ws.cell(i, j)
            v = cell.value
            if fmt and isinstance(v, (int, float)) and not isinstance(v, bool) and cell.number_format == "General":
                cell.number_format = fmt
            elif long_text and isinstance(v, str) and len(v) > (dim.width or width) and not cell.alignment.wrap_text:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        # the PI: a bar from 0 to 1 in each cell
        nums = [v for v in col if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
        if name.strip().lower() in PI_HEADS and nrow >= 3 and nums and all(0 <= v <= 1 for v in nums):
            ref = f"{letter}2:{letter}{nrow}"
            if ref not in have_bars:
                ws.conditional_formatting.add(ref, DataBarRule(start_type="num", start_value=0, end_type="num",
                                                               end_value=1, color="F4B183", showValue=True))
    if ws.row_dimensions[1].height is None:
        ws.row_dimensions[1].height = 15 * max(1, min(6, longest_head)) + 3


def tidy_text(ws) -> None:
    """A 'Read me' or 'Key' sheet: terms bold in the first column, text wrapped in a wide second column."""
    from openpyxl.styles import Alignment, Font

    if "A" not in ws.column_dimensions:
        ws.column_dimensions["A"].width = 28
    if "B" not in ws.column_dimensions:
        ws.column_dimensions["B"].width = 110
    for row in ws.iter_rows():
        if row[0].value and not row[0].font.bold:
            row[0].font = Font(bold=True)
        for c in row:
            if not c.alignment.wrap_text:
                c.alignment = Alignment(wrap_text=True, vertical="top")


def tidy_book(wb, help_text: dict[str, str] | None = None, skip: tuple[str, ...] = ()) -> None:
    """Every sheet of a workbook: table sheets and text sheets as above. Hidden sheets are left alone."""
    known = meanings()
    if help_text:
        known.update(help_text)
    for ws in wb.worksheets:
        if ws.sheet_state != "visible" or ws.title in skip:
            continue
        if _is_text_sheet(ws):
            tidy_text(ws)
        else:
            tidy_table(ws, known)


def upgrade_file(path: str | Path) -> bool:
    """Style an Excel file the program wrote earlier. False when it could not be opened or saved (open in Excel)."""
    import openpyxl

    p = Path(path)
    try:
        wb = openpyxl.load_workbook(p)
        tidy_book(wb)
        wb.save(p)
        return True
    except (OSError, PermissionError, KeyError, ValueError, TypeError):
        return False
