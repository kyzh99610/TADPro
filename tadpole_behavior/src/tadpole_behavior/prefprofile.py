"""How each tadpole prefers or avoids: the atlas ('what goes with the
preference', database.pi_links), read for one tadpole at a time.

The reference is always the control tadpoles of the same test: untreated, naturally mated, first test
(database.control_first_tests). Every tadpole, control or not (IVF, after a drug, a repeat test), is placed among
them, so an altered tadpole is read against the same yardstick:

1. How its time in the ROI is made: the number of swimming bouts, how long they last, the time outside between
   them and the first entry, each as a percentile among the controls.
2. How it behaves: the behaviours that go most clearly with the PI in the controls (q < 0.05), each as a
   percentile among the controls, and whether it leans the way of tadpoles that prefer the ROI (high PI) or of
   those that avoid it.

    ref = profile_reference("LvD")          # database.py: controls + their links, cached
    info = explain(row, ref)               # one tadpole (a database row, or a trial's summary)
    block_html(info)                        # the block shown in the report pages
"""

from __future__ import annotations

import html
import math
import re

import numpy as np
import pandas as pd

from .compare_groups import MIN_SEEN_S
from .profiles import CLASS_COLOURS, INDIFFERENT, preference_class
from . import tablekit
from . import xlsx_style

ROI_NAME = {"LvD": "the light quarter", "GvL": "the green quarter"}
CLASS_PHRASE = {"extreme preferrer": "strongly prefers {roi}", "preferrer": "prefers {roi}",
                "indifferent": "no clear preference (close to chance, 0.25)", "avoider": "avoids {roi}",
                "extreme avoider": "strongly avoids {roi}"}
TYPICAL = 15  # within 15 percentile points of the controls' middle (35th to 65th): typical
CLEAR = 25    # 75th percentile or more, or 25th or less: clearly
PREF_COL, AVOID_COL, TYP_COL = "#d9822b", "#3c78b5", "#9a9a9a"


def components(test: str) -> list[tuple[str, str]]:
    """The parts the time in the ROI is made of (column, plain name)."""
    roi = {"LvD": "light", "GvL": "green"}.get(test, "light")
    return [("roi_n_visits", "Swimming bouts (visits to the ROI)"), ("roi_mean_visit_s", "Mean bout duration (s)"),
            ("roi_median_time_outside_s", "Time outside between bouts (median, s)"),
            (f"latency_s_{roi}", "Latency to the first ROI entry (s)")]


def percentile(v: float, ref: np.ndarray) -> float:
    """Mid-rank percentile (0-100) of v among the reference values; NaN without a value or < 5 references."""
    ref = np.sort(ref[np.isfinite(ref)])
    if v is None or not np.isfinite(v) or len(ref) < 5:
        return float("nan")
    below, upto = np.searchsorted(ref, v, "left"), np.searchsorted(ref, v, "right")
    return float(100 * (below + upto) / (2 * len(ref)))


def _num(row, col) -> float:
    try:
        v = float(row.get(col))
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _rel(p: float) -> str:
    if not np.isfinite(p):
        return "no comparison"
    return f"higher than {p:.0f}% of controls" if p >= 50 else f"lower than {100 - p:.0f}% of controls"


def _lean(rho: float, p: float) -> tuple[float, str]:
    """(lean, label): + = the way of tadpoles that prefer the ROI, - = of those that avoid it."""
    if not (np.isfinite(rho) and np.isfinite(p)) or rho == 0:
        return float("nan"), ""
    lean = math.copysign(1, rho) * (p - 50)
    return lean, ("typical" if abs(p - 50) < TYPICAL else "like preferring tadpoles" if lean > 0
                  else "like avoiding tadpoles")


def _route(pi: float, b: float, d: float) -> str:
    """The route to the PI in a few words, from the percentiles of the bouts (b) and the bout duration (d)."""
    if pi > INDIFFERENT[1]:
        return ("many and long visits" if b >= 75 and d >= 75 else "long visits" if d >= 75 else "many visits"
                if b >= 75 else "ordinary visits")
    if pi < INDIFFERENT[0]:
        return ("few and short visits" if b <= 25 and d <= 25 else "short visits" if d <= 25 else "few visits"
                if b <= 25 else "ordinary visits")
    return "near chance"


def explain(row, ref: dict, top: int = 12) -> dict:
    """One tadpole's profile against the controls (ref from database.profile_reference)."""
    from scipy import stats

    test, ctrl, links = ref["test"], ref["controls"], ref["links"]
    roi = ROI_NAME.get(test, "the ROI")
    pi = _num(row, "roi_frac_time")
    cls = preference_class(pi, test)
    y = pd.to_numeric(ctrl["roi_frac_time"], errors="coerce")
    rho_of = dict(zip(links["column"], links["rho"])) if len(links) else {}

    def item(col, name):
        v = _num(row, col)
        r = pd.to_numeric(ctrl[col], errors="coerce") if col in ctrl else pd.Series(dtype=float)
        p = percentile(v, r.to_numpy(float))
        rho = rho_of.get(col, np.nan)
        if not np.isfinite(rho) and len(r):
            ok = r.notna() & y.notna()
            rho = float(stats.spearmanr(r[ok], y[ok])[0]) if ok.sum() >= 8 and r[ok].nunique() > 2 else np.nan
        lean, label = _lean(rho, p)
        return {"column": col, "name": name, "value": v, "pct": p, "rho": rho, "lean": lean, "label": label}

    comp = [item(c, n) for c, n in components(test)]
    comp_cols = {c for c, _ in components(test)} | {"roi_median_visit_s"}
    beh = links[(links["kind"] == "behavior") & (links["q"] < 0.05) & ~links["column"].isin(comp_cols)] \
        if len(links) else links
    beh = beh.reindex(beh["rho"].abs().sort_values(ascending=False).index).head(top) if len(beh) else beh
    traits = [item(r["column"], r["what"]) for _, r in beh.iterrows()]
    # light vs dark: movement is only measured while the tadpole is in the light. Seen for under a minute, its
    # speeds and shares rest on seconds, so they are not read (as compare_groups does)
    seen = _num(row, "visible_time_s")
    too_little = test == "LvD" and np.isfinite(seen) and seen < MIN_SEEN_S
    if too_little:
        for t in traits:
            t.update(pct=float("nan"), lean=float("nan"), label="")

    # how the time in the ROI is made
    b, d = comp[0]["pct"], comp[1]["pct"]
    nb, md = comp[0]["value"], comp[1]["value"]
    route = ""
    if not np.isfinite(pi):
        how = "no PI for this trial"
    else:
        if pi > INDIFFERENT[1]:  # the limits of the preference classes: the text never says otherwise than the class
            often, long_ = b >= 75, d >= 75
            how = ("from going in often and staying long" if often and long_ else "mostly from staying long each time"
                   if long_ else "mostly from going in often" if often else
                   "from visits that are neither unusually many nor unusually long")
        elif pi < INDIFFERENT[0]:
            rare, short = b <= 25, d <= 25
            how = ("from going in rarely and leaving quickly" if rare and short else "mostly from leaving quickly each "
                   "time" if short else "mostly from going in rarely" if rare else
                   "from visits that are neither unusually few nor unusually short")
        else:
            how = "close to chance"
        route = _route(pi, b, d)
        how = (f"Its PI of {pi:.2f} comes {how}: {nb:.0f} swimming bouts ({_rel(b)}), mean bout duration "
               f"{md:.1f} s ({_rel(d)})." if np.isfinite(nb) and np.isfinite(md) else f"Its PI of {pi:.2f} comes {how}.")
    n_pref = sum(t["label"] == "like preferring tadpoles" for t in traits)
    n_avoid = sum(t["label"] == "like avoiding tadpoles" for t in traits)
    n_typ = sum(t["label"] == "typical" for t in traits)
    clear_pref = [t for t in traits if np.isfinite(t["lean"]) and t["lean"] >= CLEAR]
    clear_avoid = [t for t in traits if np.isfinite(t["lean"]) and t["lean"] <= -CLEAR]
    # does its behaviour fit its PI? Judged against where its PI falls among the controls (the
    # controls' middle PI need not be 0.25)
    pi_pct = percentile(pi, y.to_numpy(float))
    measured = sum(np.isfinite(t["pct"]) for t in traits)
    if not traits:
        fits = ""
    elif measured < 3:
        fits = ""
    elif np.isfinite(pi_pct) and pi_pct >= 75:
        fits = ("Its behavior fits its high PI." if n_pref + 2 >= n_avoid else
                "Its behavior is more like that of avoiding tadpoles than its high PI suggests: worth a look at the "
                "video.")
    elif np.isfinite(pi_pct) and pi_pct <= 25:
        fits = ("Its behavior fits its low PI." if n_avoid + 2 >= n_pref else
                "Its behavior is more like that of preferring tadpoles than its low PI suggests: worth a look at the "
                "video.")
    else:
        fits = ("Its behavior leans toward preferring tadpoles." if n_pref > n_avoid + 1 else
                "Its behavior leans toward avoiding tadpoles." if n_avoid > n_pref + 1 else
                "Its behavior is in between, like its PI.")
    if not traits:
        summary = "No behavior goes clearly with the PI."
    elif measured < 3:
        summary = ((f"Its behavior could not be measured: it was in the light for only {seen:.0f} s (at least "
                    f"{MIN_SEEN_S:.0f} s are needed), and in light vs dark the tadpole can only be followed in the light."
                    if np.isfinite(seen) else "Its behavior could not be measured: it was hardly seen. In light vs "
                    "dark the tadpole can only be followed in the light.") if test == "LvD"
                   else "Its behavior could not be measured.")
    else:
        if "worth a look" in fits and str(row.get("drug_phase", "")).strip().lower() == "after":
            fits += " It was tested after a drug, which can change how a tadpole moves as well as where it stays."
        summary = (f"Of the {len(traits)} behaviors that go most clearly with the PI in the {ref['n']} control "
                   f"tadpoles, {n_pref} lean{'s' if n_pref == 1 else ''} the way of tadpoles that prefer {roi}, {n_avoid} the way of those that "
                   f"avoid it, and {n_typ} {'is' if n_typ == 1 else 'are'} typical. {fits}")
    eye = str(row.get("eye_check", "") or "").strip()
    if eye and eye.lower() != "nan":
        summary += f" Checked by eye: {eye}"
    return {"test": test, "roi": roi, "pi": pi, "class": cls,
            "pi_pct": pi_pct,
            "pi_text": (f"PI {pi:.2f}: " + CLASS_PHRASE.get(cls, "").format(roi=roi)
                        + (f" ({_rel(pi_pct)})" if np.isfinite(pi_pct) else "")) if np.isfinite(pi) else "No PI",
            "how": how, "route": route, "components": comp, "traits": traits, "summary": summary, "fits": fits,
            "n_pref": n_pref, "n_avoid": n_avoid, "n_typical": n_typ,
            "clear_pref": [f"{t['name']} ({_rel(t['pct'])})" for t in clear_pref],
            "clear_avoid": [f"{t['name']} ({_rel(t['pct'])})" for t in clear_avoid], "n_controls": ref["n"]}


CSS = """
.tpp{border:1px solid #ddd;border-radius:8px;padding:12px 16px;margin:12px 0;max-width:1100px;background:#fff}
.tpp-head{font-size:16px;margin-bottom:4px}.tpp-cls{color:#fff;padding:2px 9px;border-radius:10px;font-size:12.5px;white-space:nowrap;
margin-left:6px}.tpp-pi{font-size:15px;margin:4px 0 8px}.tpp p{margin:6px 0;max-width:1000px}
table.tpp-t{border-collapse:collapse;font-size:13px;margin:6px 0 10px}table.tpp-t td,table.tpp-t th{padding:4px 10px;
border-bottom:1px solid #eee;text-align:left;vertical-align:middle}table.tpp-t th{background:#f4f4f4}
.tpp-bar{position:relative;width:170px;height:12px;background:#f0f0f0;border-radius:6px}
.tpp-bar i{position:absolute;top:0;height:12px;border-radius:6px}.tpp-bar b{position:absolute;left:50%;top:-2px;
width:1px;height:16px;background:#888}.tpp-n{color:#666;font-size:12px}
"""


def _bar(t: dict) -> str:
    p = t["pct"]
    if not np.isfinite(p):
        return "<span class='tpp-n'>–</span>"
    col = TYP_COL if t["label"] in ("typical", "") else PREF_COL if t["lean"] > 0 else AVOID_COL
    lo, w = min(50.0, p), abs(p - 50)
    return (f"<div class='tpp-bar' title='percentile {p:.0f} among the controls'><b></b><i style='left:{lo:.0f}%;"
            f"width:{max(w, 1.5):.0f}%;background:{col}'></i></div>")


def _fmt(v: float) -> str:
    if not np.isfinite(v):
        return "–"
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}"


def block_html(info: dict, title: str = "", subtitle: str = "", block_id: str = "") -> str:
    """The profile as an HTML block (needs CSS on the page once)."""
    e = html.escape
    cls = info["class"]
    badge = (f"<span class='tpp-cls' style='background:{CLASS_COLOURS.get(cls, '#888')}'>{e(cls)}</span>"
             if cls else "")

    def rows(items, lean_col=True):
        out = []
        for t in items:
            lab = t["label"] or "–"
            colr = PREF_COL if lab == "like preferring tadpoles" else AVOID_COL if lab == "like avoiding tadpoles" \
                else "#555"
            out.append(f"<tr><td>{e(t['name'])}</td><td>{_fmt(t['value'])}</td><td>{_bar(t)}</td>"
                       f"<td class='tpp-n'>{e(_rel(t['pct']))}</td>"
                       + (f"<td style='color:{colr}'>{e(lab)}</td>" if lean_col else "") + "</tr>")
        return "".join(out)

    head = "<tr><th>{}</th><th>This tadpole</th><th>Among the controls</th><th></th><th>Leans</th></tr>"
    roi = info["roi"]
    out = ["<div class='tpp'" + (f" id='{e(block_id)}'" if block_id else "") + ">",
           f"<div class='tpp-head'><b>{e(title)}</b>{(' · ' + e(subtitle)) if subtitle else ''}{badge}</div>",
           f"<p class='tpp-pi'>{e(info['pi_text'])}.</p>",
           f"<p><b>How its time in {e(roi)} is made.</b> {e(info['how'])}</p>",
           f"<table class='tpp-t'>{head.format('Part of the PI')}{rows(info['components'])}</table>"]
    if info["traits"]:
        out += [f"<p><b>How it behaves.</b> {e(info['summary'])}</p>",
                f"<table class='tpp-t'>{head.format('Behavior (strongest link with the PI first)')}"
                f"{rows(info['traits'])}</table>"]
    out.append(f"<p class='tpp-n'>Bars: where this tadpole falls among the {info['n_controls']} control tadpoles of "
               "this test (untreated, naturally mated, first test); the line is the middle control. Orange = the way "
               "of tadpoles that prefer the ROI, blue = the way of those that avoid it, gray = typical.</p></div>")
    return "".join(out)


def profile_table(info: dict, ref: dict) -> pd.DataFrame:
    """One tadpole's profile as a plain table for graphs (Igor Pro, Prism, Excel): one row per part of the PI and
    per behaviour, with the tadpole's value, its percentile among the controls, the controls' 25th / 50th / 75th
    percentiles and how it leans."""
    ctrl = ref["controls"]
    rows = []
    for kind, items in (("part of the PI", info["components"]), ("behavior", info["traits"])):
        for t in items:
            c = pd.to_numeric(ctrl[t["column"]], errors="coerce").dropna() if t["column"] in ctrl else pd.Series(
                dtype=float)
            rows.append({"Kind": kind, "Behavior": t["name"], "This tadpole": t["value"],
                         "Percentile among controls": round(t["pct"]) if np.isfinite(t["pct"]) else np.nan,
                         "Controls 25th percentile": c.quantile(0.25) if len(c) else np.nan,
                         "Controls median": c.median() if len(c) else np.nan,
                         "Controls 75th percentile": c.quantile(0.75) if len(c) else np.nan,
                         "Control tadpoles": len(c), "Leans": t["label"] or "",
                         "Link with the PI in controls (rho)": t["rho"], "Measure code": t["column"]})
    return pd.DataFrame(rows)


def controls_table(info: dict, ref: dict) -> pd.DataFrame:
    """The control tadpoles' values for the same parts and behaviours (one row per control tadpole), to draw the
    distribution a tadpole is read against."""
    from .profiles import tadpole_id

    ctrl = ref["controls"]
    out = pd.DataFrame({"Tadpole": tadpole_id(ctrl).to_numpy(), "Trial": ctrl["trial"].astype(str).to_numpy(),
                        "PI": pd.to_numeric(ctrl["roi_frac_time"], errors="coerce").to_numpy()})
    for t in info["components"] + info["traits"]:
        if t["column"] in ctrl:
            out[t["name"]] = pd.to_numeric(ctrl[t["column"]], errors="coerce").to_numpy()
    return out


def write_profile_xlsx(path, info: dict, ref: dict, title: str = "") -> None:
    """One tadpole's profile as an Excel file: Read me, Profile (its table), Controls (the controls' values)."""
    from pathlib import Path

    from .compare_groups import _sig4, _tidy_sheet

    path = Path(path)
    readme = [(f"PROFILE: {title}" if title else "PROFILE OF ONE TADPOLE", ""),
              ("Class", f"{info['class']} ({info['pi_text']})"), ("How", info["how"]), ("Behavior", info["summary"]),
              ("", ""), ("Profile", "One row per part of the PI and per behavior: this tadpole's value, where it falls "
                                    "among the control tadpoles (percentile, 50 = the middle control), the controls' "
                                    "quartiles and which way it leans."),
              ("Controls", f"The {ref['n']} control tadpoles of this test (untreated, naturally mated, first test), one "
                           "row each, with the same measures: to draw the distribution behind this tadpole.")]
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(readme, columns=["", " "]).to_excel(xw, sheet_name="Read me", index=False, header=False)
        ws = xw.book["Read me"]
        ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 14, 120
        for name, t, fr in (("Profile", profile_table(info, ref), "C2"), ("Controls", controls_table(info, ref), "C2")):
            _sig4(t).to_excel(xw, sheet_name=name, index=False)
            _tidy_sheet(xw.book[name], fr, widest=50)
        xlsx_style.tidy_book(xw.book)  # filters, frozen headings, number formats, meanings


def app_db_dir():
    """The database folder the app uses (its 'Database folder' setting), else the default."""
    import json
    from pathlib import Path

    from .database import default_dir
    from .sleap_ops import project_root

    try:
        st = json.loads((project_root() / "app_settings.json").read_text(encoding="utf-8"))
        if st.get("db_dir"):
            return Path(st["db_dir"])
    except (OSError, ValueError):
        pass
    return default_dir()


_REF_CACHE: dict = {}


def profile_reference(test: str, db_dir=None) -> dict:
    """The control tadpoles of one test (untreated, naturally mated, first test; exclude = yes left out) and what
    goes with their PI (database.pi_links, without trial information): the yardstick every tadpole is read against.
    Cached until the database file changes."""
    from pathlib import Path

    from .database import DB_FILE, _excluded, _ok_rows, control_first_tests, pi_links

    d = Path(db_dir) if db_dir else app_db_dir()
    f = d / DB_FILE
    key = (str(d), test, f.stat().st_mtime if f.exists() else 0.0)
    if key in _REF_CACHE:
        return _REF_CACHE[key]
    df, names = _ok_rows(d, test)
    ctrl, _ = control_first_tests(df)
    ctrl = ctrl[~_excluded(ctrl)]
    if len(ctrl) < 10:
        raise ValueError(f"{test}: fewer than 10 control tadpoles in the database ({len(ctrl)}).")
    masked, _, per_seen, links, _ = pi_links(ctrl, names)
    if len(links):
        links = links[links["kind"] != "trial information"].reset_index(drop=True)
    ref = {"test": test, "controls": masked, "links": links, "per_seen": per_seen, "n": len(masked)}
    _REF_CACHE[key] = ref
    return ref


def _about(r) -> str:
    """Group, mating, drug and test number of one trial, in words."""
    parts = []
    for col, fmt in (("social_group", "{}"), ("mating", "{}"), ("origin", "from {}"), ("drug", "{}"),
                     ("drug_phase", "{} the drug"), ("trial_no", "test {}"), ("recorded", "{}")):
        v = r.get(col)
        if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "nan"):
            continue
        v = str(v)[:-2] if col == "trial_no" and str(v).endswith(".0") else str(v)
        parts.append(fmt.format(v))
    return ", ".join(parts)


def _why_not_control(r) -> str:
    if str(r.get("mating", "")).strip().lower() == "ivf":
        return "IVF"
    if str(r.get("drug_phase", "")).strip().lower() == "after":
        return "after a drug"
    return "a later test of this tadpole"


PAGE_JS = """<script>(function(){const sel=document.getElementById('pick');function show(id){
document.querySelectorAll('.one').forEach(d=>d.style.display='none');const b=document.getElementById('b'+id);
if(b){b.style.display='block';sel.value=id;b.scrollIntoView({behavior:'smooth',block:'start'});}}
sel.addEventListener('change',()=>show(sel.value));document.querySelectorAll('tr[data-id]').forEach(r=>
r.addEventListener('click',()=>show(r.dataset.id)));})();</script>"""


def profiles_report(test: str, db_dir=None, keys: list[str] | None = None):
    """'Each tadpole: how it prefers or avoids' for one test: every tadpole test in the database (controls, IVF,
    after a drug, repeat tests), each read against the control tadpoles. Web page (pick a tadpole, or click it in
    the list) + Excel (one row per tadpole test, Igor Pro ready). Returns the web page."""
    from datetime import datetime
    from pathlib import Path

    from .compare_groups import _sig4, _tidy_sheet
    from .database import _excluded, _ok_rows, _report_dir
    from .profiles import CLASSES, tadpole_id

    d = Path(db_dir) if db_dir else app_db_dir()
    ref = profile_reference(test, d)
    df, _ = _ok_rows(d, test)
    df = df[~_excluded(df)].copy()
    if keys:
        df = df[df["key"].isin(keys)]
    if not len(df):
        raise ValueError(f"No {test} trials to profile.")
    df["_tad"] = tadpole_id(df).to_numpy()
    df["_n"] = pd.to_numeric(df["_tad"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    df["_d"] = pd.to_datetime(df.get("recorded"), errors="coerce")
    df = df.sort_values(["_n", "_tad", "_d", "trial"], na_position="last")
    ctrl_keys = set(ref["controls"]["key"])
    infos, rows, pct_rows, val_rows = [], [], [], []
    for i, (_, r) in enumerate(df.iterrows()):
        info = explain(r, ref)
        is_ctrl = r["key"] in ctrl_keys
        why = "" if is_ctrl else _why_not_control(r)
        info.update(id=f"t{i}", tad=str(r["_tad"]), trial=str(r["trial"]), about=_about(r), control=is_ctrl, why=why)
        infos.append(info)
        base = {"Tadpole": info["tad"], "Trial": info["trial"], "Date": r.get("recorded", ""),
                "Social group": r.get("social_group", ""), "Mating": r.get("mating", ""),
                "IVF from": r.get("origin", ""), "Drug": r.get("drug", ""),
                "Before/after drug": r.get("drug_phase", ""), "Control?": "yes" if is_ctrl else f"no ({why})",
                "Preference class": info["class"], "PI": info["pi"]}
        rows.append({**base, "How its time in the ROI is made": info["route"], "In words": info["how"],
                     "Behaviors like preferring tadpoles": info["n_pref"],
                     "Behaviors like avoiding tadpoles": info["n_avoid"], "Typical behaviors": info["n_typical"],
                     "Clearly like preferring tadpoles": "; ".join(info["clear_pref"]),
                     "Clearly like avoiding tadpoles": "; ".join(info["clear_avoid"]), "Fits its PI?": info["fits"],
                     "Checked by eye": "" if pd.isna(r.get("eye_check")) else str(r.get("eye_check") or "")})
        first = {k: base[k] for k in ("Tadpole", "Trial", "Preference class", "PI")}
        items = info["components"] + info["traits"]
        pct_rows.append({**first, **{t["name"]: t["pct"] for t in items}})
        val_rows.append({**first, **{t["name"]: t["value"] for t in items}})
    tab = pd.DataFrame(rows)
    links = ref["links"]
    used = links[(links["kind"] == "behavior") & (links["q"] < 0.05)] if len(links) else links
    used_x = (used.assign(higher=["more / higher" if v > 0 else "less / lower" for v in used["rho"]])[
        ["what", "higher", "rho", "n", "q"]].rename(columns={"what": "Behavior", "higher": "A higher PI goes with",
                                                             "n": "Control tadpoles", "q": "q (corrected)"})
              if len(used) else pd.DataFrame())
    roi = ROI_NAME.get(test, "the ROI")

    short = [f"{len(tab)} {test} tests of {tab['Tadpole'].nunique()} tadpoles, each read against the {ref['n']} "
             "control tadpoles (untreated, naturally mated, first test)."]
    counts = tab["Preference class"].value_counts()
    short.append("Preference classes: " + "; ".join(f"{c} {int(counts.get(c, 0))}" for c in reversed(CLASSES)) + ".")
    for c in ("extreme preferrer", "extreme avoider"):
        sub = tab[tab["Preference class"] == c]
        if len(sub):
            routes = sub["How its time in the ROI is made"].value_counts()
            short.append((f"The one {c} gets there by: " if len(sub) == 1 else f"The {len(sub)} {c}s get there by: ") + "; ".join(f"{k} ({v})" for k, v in routes.items())
                         + ".")
    odd = tab[tab["Fits its PI?"].str.contains("worth a look", na=False)]
    if len(odd):
        seen = odd["Checked by eye"].fillna("").astype(str).str.strip() != ""
        msg = f"In {len(odd)} test{'s' if len(odd) != 1 else ''} the tadpole behaved more like the other side than its PI suggests."
        if (~seen).any():
            msg += " Worth a look at the video: " + ", ".join(
                f"{t} ({c})" for t, c in zip(odd.loc[~seen, "Trial"], odd.loc[~seen, "Preference class"])) + "."
        if seen.any():
            msg += (" Already checked by eye (see each one's note): " + ", ".join(odd.loc[seen, "Trial"]) + ".")
        short.append(msg)

    e = html.escape
    opts = "".join(
        f"<optgroup label='{e(c + ('' if c == 'indifferent' else 's'))}'>" + "".join(
            f"<option value='{i['id']}'>Tadpole {e(i['tad'])} - {e(i['trial'])}</option>" for i in infos
            if i["class"] == c) + "</optgroup>" for c in reversed(CLASSES))
    over = "".join(
        f"<tr data-id='{i['id']}'><td>{e(i['tad'])}</td><td>{e(i['trial'])}</td><td>{e(i['about'])}</td>"
        f"<td>{'yes' if i['control'] else e('no: ' + i['why'])}</td><td><span class='tpp-cls' style='background:"
        f"{CLASS_COLOURS.get(i['class'], '#888')}'>{e(i['class'])}</span></td>"
        f"<td>{_fmt(i['pi'])}</td><td>{e(i['route'])}</td><td>{i['n_pref']} / {i['n_avoid']} / {i['n_typical']}</td>"
        "</tr>" for i in infos)
    blocks = "".join(
        f"<div class='one' id='b{i['id']}' style='display:none'>"
        + block_html(i, f"Tadpole {i['tad']}", f"{i['trial']} · {i['about']}"
                     + ("" if i["control"] else f" · not a control ({i['why']})")) + "</div>" for i in infos)
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>{e(test)}: each tadpole</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:24px auto;color:#222;max-width:1250px;padding:0 16px;
line-height:1.45}}h2{{margin-top:30px;border-bottom:1px solid #ddd;padding-bottom:4px}}.sub{{color:#555}}
.short{{background:#F3F7FB;border:1px solid #C9D8EA;border-radius:8px;padding:6px 22px 8px}}li{{margin:5px 0}}
table.o{{border-collapse:collapse;font-size:13px}}table.o td,table.o th{{padding:4px 9px;border-bottom:1px solid #eee;
text-align:left}}table.o td:nth-child(n+5){{white-space:nowrap}}table.o tr[data-id]{{cursor:pointer}}table.o tr[data-id]:hover{{background:#FFF6E5}}
table.o th{{background:#f2f2f2;position:sticky;top:0}}select{{font-size:14px;padding:3px}}
details{{margin:14px 0}}summary{{cursor:pointer;font-weight:600;color:#1F4E79}}{CSS}</style></head><body>
<h1>{e(test)}: each tadpole, how it prefers or avoids</h1>
<p class='sub'>Every tadpole in the database, read against the control tadpoles of this test: the atlas ('what goes
with the preference') for one tadpole at a time. Made {datetime.now():%b} {datetime.now().day}, {datetime.now():%Y %H:%M}. Numbers for graphs:
each_tadpole.xlsx (one row per tadpole test).</p>
<div class='short'><h2 style='border:0;margin-top:10px'>In short</h2><ul>{''.join(f'<li>{e(x)}</li>' for x in short)}
</ul></div>
<h2>Pick a tadpole</h2><p>Choose one here, or click a row in the list below: <select id='pick'>
<option value=''>(choose a tadpole)</option>{opts}</select></p>{blocks}
<h2>All tadpoles</h2><p class='sub'>Click a row to see that tadpole. Leans: how many of its behaviors are like
preferring / like avoiding / typical tadpoles.</p>
<table class='o'><tr><th>Tadpole</th><th>Trial</th><th>About</th><th>Control?</th><th>Class</th><th>PI</th>
<th>How its time in {e(roi)} is made</th><th>Leans</th></tr>{over}</table>
<details><summary>How it is done</summary><p class='sub'>The controls are the untreated, naturally mated tadpoles
at their first test. For every behavior TADPro measures, the Spearman correlation with the PI in the controls says
which way goes with preferring {e(roi)} (the atlas). For one tadpole, each behavior is placed among the controls as a
percentile (50 = the middle control). It "leans like preferring tadpoles" when the tadpole is on the side that goes
with a high PI, at least 15 percentile points from the middle; "clearly" from 25 points. The behaviors used are those
that go clearly with the PI in the controls (q below 0.05), strongest first. The parts of the PI (bouts, bout
duration) count as "many" or "long" from the 75th percentile of the controls, "few" or "short" up to the 25th.</p>
</details>{PAGE_JS}</body></html>"""
    out = _report_dir(d, f"{test} Each tadpole - how it prefers or avoids", keys)
    p = out / "each_tadpole.html"
    p.write_text(tablekit.add(page), encoding="utf-8")
    readme = ([("EACH TADPOLE: HOW IT PREFERS OR AVOIDS", ""), ("Test", test),
               ("Made", f"{datetime.now():%b} {datetime.now().day}, {datetime.now():%Y %H:%M}"),
               ("Read against", f"{ref['n']} control tadpoles (untreated, naturally mated, first test)"), ("", ""),
               ("IN SHORT", "")] + [("", x) for x in short] + [
              ("", ""), ("THE SHEETS IN THIS FILE", ""),
              ("Tadpoles", "One row per tadpole test: its class, PI, how its time in the ROI is made, and how many of "
                           "its behaviors lean like preferring or avoiding tadpoles."),
              ("Percentiles", "One row per tadpole test, one column per behavior: where it falls among the controls "
                              "(0-100, 50 = the middle control)."),
              ("Values", "The same with the measured values (for graphs in Igor Pro, Prism, Excel)."),
              ("Profiles (long)", "Every tadpole's profile in one long table: one row per tadpole and behavior, with "
                                  "its value, percentile, the controls' quartiles and its lean (filter by tadpole)."),
              ("Behaviors used", "The behaviors that go clearly with the PI in the controls, with their link (rho)."),
              ("", ""), ("ONE FILE PER TADPOLE", "The folder 'Each tadpole (Excel)' next to this file has one Excel "
                                                 "file per tadpole test: its profile, and the controls' values to "
                                                 "draw the distribution behind it.")])
    long = []
    one_dir = out / "Each tadpole (Excel)"
    one_dir.mkdir(exist_ok=True)
    for info in infos:
        t = profile_table(info, ref)
        t.insert(0, "PI", info["pi"])
        t.insert(0, "Preference class", info["class"])
        t.insert(0, "Trial", info["trial"])
        t.insert(0, "Tadpole", info["tad"])
        long.append(t)
        name = re.sub(r'[\\/:*?"<>|]', "-", f"{info['class']} - Tadpole {info['tad']} - {info['trial']}")[:150]
        try:
            write_profile_xlsx(one_dir / f"{name}.xlsx", info, ref, f"Tadpole {info['tad']}, {info['trial']}")
        except PermissionError:
            pass
    try:
        with pd.ExcelWriter(out / "each_tadpole.xlsx", engine="openpyxl") as xw:
            pd.DataFrame(readme, columns=["", " "]).to_excel(xw, sheet_name="Read me", index=False, header=False)
            for name, t in (("Tadpoles", tab), ("Percentiles", pd.DataFrame(pct_rows).round(0)),
                            ("Values", pd.DataFrame(val_rows)),
                            ("Profiles (long)", pd.concat(long, ignore_index=True) if long else pd.DataFrame()),
                            ("Behaviors used", used_x)):
                if len(t):
                    _sig4(t).to_excel(xw, sheet_name=name, index=False)
                    _tidy_sheet(xw.book[name], "B2" if name == "Behaviors used" else "C2", widest=60)
            ws = xw.book["Read me"]
            ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 26, 110
            xlsx_style.tidy_book(xw.book)  # filters, frozen headings, number formats, meanings
    except PermissionError:
        pass
    return p


def trial_block(metrics: dict, test: str, db_dir=None, xlsx=None) -> str:
    """The profile section for one trial's own results page ('' when the database has too few controls).
    xlsx: also write the profile there as Excel (write_profile_xlsx), for graphs."""
    if test not in ("LvD", "GvL"):
        return ""
    try:
        ref = profile_reference(test, db_dir or app_db_dir())
    except Exception:  # noqa: BLE001 - no database yet, or too few controls: no section
        return ""
    info = explain(metrics, ref)
    note = ""
    if xlsx:
        try:
            from pathlib import Path

            write_profile_xlsx(xlsx, info, ref, Path(xlsx).name.replace(".profile.xlsx", ""))
            note = (f"<p class='tpp-n'>The numbers of this profile, and the controls' values, are in "
                    f"{html.escape(Path(xlsx).name)} next to this page.</p>")
        except OSError:
            note = ""
    return (f"<style>{CSS}</style><h2>How this tadpole shows its preference</h2>"
            + block_html(info, "This tadpole", f"compared with the {ref['n']} {test} control tadpoles in the database")
            + note)
