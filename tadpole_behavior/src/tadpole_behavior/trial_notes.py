"""Your notes on trials (a video cut off, the incubator door opened, the tadpole looked unwell ...).

A note is kept in the results database (a column of yours named 'note'), so it stays when the app is closed,
goes into the Excel export and can be typed there too. Report pages show it without being made again: each
run folder has a small notes.js with the notes of its trials, rewritten whenever a note changes, and every
report page reads it when it is opened (a page already open shows a new note after F5). Pages made before
notes existed get the few lines that read it when a note is first typed for one of their trials.

A note never leaves a trial out of anything: leaving out stays your decision (the 'exclude' column)."""
from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path

NOTE = "note"  # the database column
NOTES_JS = "notes.js"  # in each run folder
MARK = "<!-- tadpro-notes -->"
QUICK = ("Video cut off", "Light leak (incubator door opened)", "Disturbed (noise, bump, vibration)",
         "Tadpole looked unwell", "Not the usual test conditions")

_STYLE = ("background:#FDF1EC;border-left:4px solid #D97757;padding:8px 12px;margin:10px 0;max-width:1000px;"
          "font-size:14px;white-space:pre-wrap;font-family:Segoe UI,Arial,sans-serif;color:#222")
# Shows the notes from notes.js. On a tadpole's page: its note under the title. On a run's overview: each note
# under its trial's name, and how many trials have one. Text only (never read as HTML).
_SCRIPT = """(function(){var N=window.TADPRO_NOTES||{},T=%s;
function box(lead,t){var d=document.createElement('div');d.className='tadpro-note';d.style.cssText=%s;
var b=document.createElement('b');b.textContent=lead;d.appendChild(b);d.appendChild(document.createTextNode(t));return d;}
var h=document.querySelector('h1');if(!h)return;
if(T){if(N[T])h.parentNode.insertBefore(box('Note: ',N[T]),h.nextSibling);return;}
var n=0;Array.prototype.forEach.call(document.querySelectorAll('td.t'),function(td){var t=N[td.textContent.trim()];
if(!t)return;n++;var s=document.createElement('div');s.style.cssText='font-weight:400;color:#8A4A33;white-space:pre-wrap;max-width:420px;font-size:12px;margin-top:2px';
s.textContent='Note: '+t;td.appendChild(s);});
if(n)h.parentNode.insertBefore(box('Notes: ',(n===1?'1 trial has a note, shown under its name.':n+' trials have a note, shown under their names.')),h.nextSibling);})();"""


# ---------------------------------------------------------------------------- what a page needs
def page_kind(page: Path) -> tuple[str | None, Path] | None:
    """(trial or None for a run's overview, the run folder) of a report page; None for other pages."""
    from .runs import TRIALS

    page = Path(page)
    if page.name == "overview.html":
        return None, page.parent
    if page.name.endswith(".report.html"):
        trial = page.name[: -len(".report.html")]
        tdir = page.parent
        return trial, (tdir.parent.parent if tdir.parent.name == TRIALS else tdir.parent)
    return None


def snippet(page: Path) -> str:
    """The lines a report page needs to show the notes (empty for other pages)."""
    kind = page_kind(page)
    if kind is None:
        return ""
    trial, run = kind
    rel = os.path.relpath(run, Path(page).parent).replace("\\", "/")
    src = NOTES_JS if rel == "." else f"{rel}/{NOTES_JS}"
    return (f"{MARK}<script src=\"{html.escape(src)}\"></script>"
            f"<script>{_SCRIPT % (json.dumps(trial), json.dumps(_STYLE))}</script>")


def ensure_snippet(page: Path) -> bool:
    """Give an existing report page the lines that read the notes (once). True when the page was changed."""
    page = Path(page)
    try:
        text = page.read_text(encoding="utf-8")
    except OSError:
        return False
    if MARK in text:
        return False
    add = snippet(page)
    if not add:
        return False
    i = text.lower().rfind("</body>")
    page.write_text(text[:i] + add + text[i:] if i >= 0 else text + add, encoding="utf-8")
    return True


# ---------------------------------------------------------------------------- the notes
def all_notes(db_dir: str | Path | None) -> dict[str, str]:
    """{database key ('<test>|<trial>'): note} of every trial with a note."""
    from .database import DB_FILE, connect

    if db_dir is not None and not (Path(db_dir) / DB_FILE).exists():
        return {}
    con = connect(db_dir)
    rows = con.execute("SELECT key, value FROM factors WHERE name=? AND source='you' AND value<>''", (NOTE,)).fetchall()
    con.close()
    return {k: v for k, v in rows}


def by_trial(notes: dict[str, str]) -> dict[str, str]:
    """{trial name: note} (a key is '<test>|<trial>')."""
    return {k.split("|", 1)[-1]: v for k, v in notes.items()}


def run_trials(run: Path) -> list[str]:
    """The trials of a run folder (from its summary.csv, else its trial folders)."""
    import csv

    from .runs import TRIALS, summary_file

    s = summary_file(run)
    try:
        with open(s, newline="", encoding="utf-8") as fh:
            return [r["trial"] for r in csv.DictReader(fh) if r.get("trial")]
    except (OSError, KeyError):
        pass
    d = Path(run) / TRIALS
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.is_dir() else []


def sync_run(run: Path, notes: dict[str, str], patch: bool = True) -> int:
    """Write the run folder's notes.js with the notes of its trials; patch=True also gives its overview and
    the noted trials' pages the lines that read it. Returns how many of its trials have a note."""
    from .runs import trial_dir

    run = Path(run)
    if not run.is_dir():
        return 0
    names = set(run_trials(run))
    mine = {t: v for t, v in by_trial(notes).items() if t in names}
    body = json.dumps(mine, ensure_ascii=True, indent=0, sort_keys=True)
    target = run / NOTES_JS
    new = f"// Notes typed in TADPro for the trials of this run (made by the app; do not edit).\n" \
          f"window.TADPRO_NOTES = {body};\n"
    try:
        if not target.exists() or target.read_text(encoding="utf-8") != new:
            target.write_text(new, encoding="utf-8")
    except OSError:
        return 0
    if patch and mine:
        ensure_snippet(run / "overview.html")
        for t in mine:
            ensure_snippet(trial_dir(run, t) / f"{t}.report.html")
    return len(mine)


def sync(db_dir: str | Path | None, keys: list[str] | None = None, runs: list | None = None) -> int:
    """Bring the notes.js of run folders up to date: the run folders of these trials (as the database
    records them; all trials when keys is None) and any run folders given. Returns how many were written."""
    from .database import table

    notes = all_notes(db_dir)
    folders: set[str] = {str(r) for r in (runs or []) if r}
    try:
        df, _ = table(db_dir)
    except Exception:  # noqa: BLE001 - no database yet
        df = None
    if df is not None and len(df) and "results_folder" in df:
        sel = df if keys is None else df[df["key"].isin(list(keys))]
        folders |= {str(f) for f in sel["results_folder"].dropna() if str(f)}
    n = 0
    for f in sorted(folders):
        if Path(f).is_dir():
            sync_run(Path(f), notes)
            n += 1
    return n


def set_note(keys: list[str], text: str, db_dir: str | Path | None, runs: list | None = None) -> int:
    """Your note for these trials (empty text = no note), then the run folders' notes.js. Returns how many
    run folders were brought up to date."""
    from .database import set_factor

    set_factor(list(keys), NOTE, clean(text), db_dir)
    return sync(db_dir, keys, runs)


def clean(text: str) -> str:
    """A note as kept: no spaces around it, at most one empty line in a row, at most 2000 characters."""
    t = re.sub(r"\n{3,}", "\n\n", str(text or "").replace("\r\n", "\n").strip())
    return t[:2000]


# ---------------------------------------------------------------------------- reports made on request
def add_section(page: Path, notes: dict[str, str]) -> int:
    """Add 'Notes on trials in this report' to a report page made on request (group reports, plain report):
    the notes of the trials named on the page. Returns how many were listed."""
    page = Path(page)
    try:
        text = page.read_text(encoding="utf-8")
    except OSError:
        return 0
    if "id='tadpro-notes'" in text:
        return 0
    shown = {t: v for t, v in sorted(by_trial(notes).items()) if t and re.search(r"(?<![\w-])" + re.escape(t) + r"(?![\w-])", text)}
    if not shown:
        return 0
    items = "".join(f"<li><b>{html.escape(t)}</b>: <span style='white-space:pre-wrap'>{html.escape(v)}</span></li>"
                    for t, v in shown.items())
    sec = (f"<div id='tadpro-notes' style='{_STYLE};white-space:normal'><b>Notes on trials in this report</b> "
           f"(typed in TADPro; they do not leave any trial out)<ul style='margin:6px 0 0 0'>{items}</ul></div>")
    i = text.lower().rfind("</body>")
    page.write_text(text[:i] + sec + text[i:] if i >= 0 else text + sec, encoding="utf-8")
    return len(shown)
