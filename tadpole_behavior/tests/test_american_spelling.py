"""Text TADPro shows (report pages, Excel sheets, figures, messages) is in American English.

Checks every string in the package except docstrings, SQL and one-word code names (column names and keys that
files written earlier still use, e.g. the database column 'analysed')."""

import ast
import re
from pathlib import Path

import tadpole_behavior

PKG = Path(tadpole_behavior.__file__).parent
BRITISH = re.compile(r"\b(behaviour\w*|colour\w*|(re)?analys(e|ed|ing)|centre\w*|labell\w*|grey\w*|favourite|"
                     r"recognis\w*|(milli|centi)?metres?|anti-?clockwise|(un)?tick(ed)?|whilst|fertilis\w*|normalis\w*|summaris\w*|stabilis\w*|onwards|neighbour\w*)\b", re.I)
SQL = re.compile(r"\b(SELECT|CREATE TABLE|INSERT INTO|ALTER TABLE)\b")
# names inside the page script and style of profiles.py, never shown
CODE = re.compile(r"\.colours\b|\"colours\"|\btp-tick\b")
OLD_DATA = {"not analysed"}  # results_book: reads the status of runs made in earlier versions


def _docstrings(tree) -> set[int]:
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) \
                    and isinstance(b[0].value.value, str):
                out.add(id(b[0].value))
    return out


def test_shown_text_is_american():
    found = []
    for f in sorted(PKG.glob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        docs = _docstrings(tree)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)) or id(node) in docs:
                continue
            t = node.value
            if SQL.search(t) or t in OLD_DATA or re.fullmatch(r"[\w.\-/]+", t.strip()):
                continue
            for m in BRITISH.finditer(CODE.sub("", t)):
                found.append(f"{f.name}:{node.lineno} {m.group(0)!r} in {t.strip()[:60]!r}")
    assert not found, "British spelling in shown text:\n" + "\n".join(found)
