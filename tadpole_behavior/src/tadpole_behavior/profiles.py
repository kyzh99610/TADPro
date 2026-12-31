"""TADPro profiles: how each tadpole shows its preference, and how much tadpoles
differ within a group.

* Preference classes, fixed limits (preference_class): extreme avoider / avoider / indifferent / preferrer /
  extreme preferrer. Extreme limits: the central 95% of untreated single tadpoles in Barrus et al. 2026
  (database.EXTREME: light/dark <= 0.07 / >= 0.78, green/light <= 0.06 / >= 0.61). Indifferent: PI 0.20-0.30 in
  both tests, chance +/- 0.05. The ROI is a quarter of the dish, so 0.25 is what a tadpole gets by chance whatever
  the stimulus. 0.05 allows for the program's measurement error, so inside the band a tadpole cannot be told from chance. It is also narrower than the modest
  green preference of Hunt et al. 2020 (32.4%), which therefore counts as a preference. The extremes stay
  per test: they say what is unusual among normal tadpoles, and the green preference is weaker than the light one.
* Per-tadpole tables (per_tadpole_tables): one sheet per group, one row per tadpole, the tadpole number first, then
  every key measure with its unit in the header: plain numbers for Igor Pro / Prism / Excel graphs.
* Variability within groups (cv_table): mean, SD and CV (SD / mean, %, with a bootstrap 95% interval) of every
  measure in every group, and the Brown-Forsythe test of equal spread (Levene's test around the median), corrected
  for the number of measures. CV is given only for measures that cannot be negative.
* Repeatability (icc_a1): the same tadpole on two days, two-way absolute-agreement single-measure ICC with the
  McGraw & Wong 95% interval and F test, exactly as R's irr::icc(model = "twoway", type = "agreement",
  unit = "single") that the lab's ICC script uses; read as Koo & Li 2016 (< 0.5 poor, 0.5-0.75 moderate,
  0.75-0.9 good, > 0.9 excellent).
* Against the controls (percentile_vs): each tadpole's place (percentile) among the control tadpoles (untreated,
  naturally mated, first test) on every measure.
* The individuality page (individuality_html): pick a tadpole (list, slider, or click a dot) and its dots light up
  in every measure's chart, with its profile beside them.
"""

from __future__ import annotations

import html
import json
import math

import numpy as np
import pandas as pd

CLASSES = ["extreme avoider", "avoider", "indifferent", "preferrer", "extreme preferrer"]
# Indifferent = chance (0.25, set by the ROI being a quarter of the dish) +/- the program's measurement error (0.05),
# the same for both tests.
INDIFFERENT = (0.20, 0.30)
CLASS_COLOURS = {"extreme avoider": "#2c5fa8", "avoider": "#7ba7d9", "indifferent": "#9a9a9a",
                 "preferrer": "#e3a04f", "extreme preferrer": "#c0531c"}
# short column names (with units) for the per-tadpole sheets: Igor Pro takes the header as the wave name
SHORT = {
    "roi_frac_time": "PI", "roi_n_visits": "Swimming bouts", "roi_mean_visit_s": "Mean bout duration (s)",
    "latency_roi": "Latency to first entry (s)", "roi_frac_change_last_vs_first": "PI change last-first 5 min",
    "roi_frac_visits_turned_back": "Visits turned around (share)", "roi_border_uturns": "U-turns at border",
    "roi_head_dips": "Head dips", "roi_quick_excursions": "Quick trips out", "roi_stall_s": "Time still in ROI (s)",
    "how_roi_pct_of_moving_time": "ROI share of its moving time (%)",
    "how_roi_pct_of_resting_time": "ROI share of resting time (%)",
    "how_roi_swim_speed_mm_s": "Swim speed in ROI (mm per s)", "how_roi_pass_through_s": "ROI pass-through time (s)",
    "how_ctrl_swim_speed_mm_s": "Swim speed outside ROI (mm per s)",
    "how_ctrl_minus_roi_swim_speed_mm_s": "Swim speed outside minus ROI (mm per s)",
    "how_exit_swim_speed_after_mm_s": "Swim speed 10 s after exit (mm per s)",
    "how_entry_speed_after_mm_s": "Speed 10 s after entry (mm per s)", "frac_time_edge": "Time near wall (share)",
    "total_distance_mm": "Distance (mm)", "mean_speed_mm_s": "Mean speed (mm per s)",
    "frac_time_stalled": "Time still (share)", "swim_starts_per_min": "Swim starts per min",
    "wall_laps": "Wall laps", "circling_index": "Circling (+ counterclockwise)", "arena_coverage": "Dish visited (share)",
    "turn_laterality_index": "Turning bias (+ left)",
}
SIGNED = {"roi_frac_change_last_vs_first", "circling_index", "turn_laterality_index",
          "how_ctrl_minus_roi_swim_speed_mm_s"}  # no CV for these


# ----------------------------------------------------------------------------- classes
def preference_class(pi, test: str = "LvD") -> str:
    """One of CLASSES for a PI (time in the ROI as a share), with the test's extreme limits; '' without a PI."""
    from .database import extreme_limits

    try:
        pi = float(pi)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(pi):
        return ""
    lo, hi = extreme_limits(test)
    if pi <= lo:
        return "extreme avoider"
    if pi >= hi:
        return "extreme preferrer"
    if pi < INDIFFERENT[0]:
        return "avoider"
    if pi > INDIFFERENT[1]:
        return "preferrer"
    return "indifferent"


def class_limits_text(test: str) -> str:
    from .database import extreme_limits

    lo, hi = extreme_limits(test)
    return (f"extreme avoider PI <= {lo:.2f}; avoider {lo:.2f}-{INDIFFERENT[0]:.2f}; indifferent "
            f"{INDIFFERENT[0]:.2f}-{INDIFFERENT[1]:.2f} (chance, 0.25, within the measurement error); preferrer "
            f"{INDIFFERENT[1]:.2f}-{hi:.2f}; extreme preferrer >= {hi:.2f}")


def class_counts(df: pd.DataFrame, group: str, test: str) -> pd.DataFrame:
    """Per group: how many tadpoles in each preference class (and %)."""
    cls = df["roi_frac_time"].map(lambda v: preference_class(v, test))
    rows = []
    for g, sub in cls.groupby(df[group].astype(str), sort=False):
        n = int((sub != "").sum())
        row = {"group": g, "n": n}
        for c in CLASSES:
            k = int((sub == c).sum())
            row[c] = k
            row[f"{c} %"] = round(100 * k / n, 1) if n else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- per-tadpole tables
def tadpole_id(df: pd.DataFrame) -> pd.Series:
    """The tadpole's number as the lab writes it (e.g. '7', 'LabA 7'), else the trial name."""
    # astype(object) first: a column that is all numbers or all empty is float, and filling it with "" will be an
    # error in pandas 4 (Pandas4Warning)
    tad = df.get("tadpole", pd.Series("", index=df.index)).astype(object).fillna("").astype(str).str.strip()
    tad = tad.str.replace(r"\.0$", "", regex=True)
    org = (df.get("origin", pd.Series("", index=df.index)).astype(object).fillna("").astype(str)
           .str.replace(" IVF", "", regex=False))
    out = np.where(tad != "", np.where(org != "", org + " " + tad, tad), df["trial"].astype(str))
    return pd.Series(out, index=df.index)


def _num_key(s: str):
    import re

    m = re.search(r"(\d+)", str(s))
    return (int(m.group(1)) if m else 10 ** 9, str(s))


def per_tadpole_tables(df: pd.DataFrame, group: str, measures: list[tuple], test: str | None) -> dict[str, pd.DataFrame]:
    """{group: table}: one row per tadpole (sorted by number), Tadpole first, then trial, date, class and every
    measure present (short name with unit)."""
    out = {}
    ids = tadpole_id(df)
    for g in pd.unique(df[group].astype(str)):
        sub = df[df[group].astype(str) == g]
        t = pd.DataFrame({"Tadpole": ids[sub.index].to_numpy(), "Trial": sub["trial"].astype(str).to_numpy()})
        if "recorded" in sub:
            t["Date"] = sub["recorded"].astype(str).to_numpy()
        if test and "roi_frac_time" in sub:
            t["Preference class"] = [preference_class(v, test) for v in sub["roi_frac_time"]]
        for col, name, unit, *_ in measures:
            if col in sub:
                t[SHORT.get(col, f"{name} ({unit})" if unit else name)] = pd.to_numeric(sub[col], errors="coerce").to_numpy()
        t = t.iloc[sorted(range(len(t)), key=lambda i: _num_key(t["Tadpole"].iloc[i]))].reset_index(drop=True)
        out[g] = t
    return out


# ----------------------------------------------------------------------------- variability
def _cv_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    if len(x) < 3:
        return np.nan, np.nan
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    s = x[idx]
    m = s.mean(axis=1)
    cv = np.where(m > 0, s.std(axis=1, ddof=1) / np.where(m > 0, m, 1), np.nan) * 100
    cv = cv[np.isfinite(cv)]
    return (float(np.percentile(cv, 2.5)), float(np.percentile(cv, 97.5))) if len(cv) else (np.nan, np.nan)


def cv_table(df: pd.DataFrame, group: str, measures: list[tuple], pair: str | None = None) -> pd.DataFrame:
    """Per measure and group: n, mean, SD, CV % (95% bootstrap interval); per measure a test of equal spread across the
    groups, corrected for the number of measures (q): Brown-Forsythe or, for the same tadpoles in both groups (pair, as
    in compare_groups.by_group), its paired form: the distances from each group's median, compared tadpole by tadpole
    with the Wilcoxon signed-rank test (Sandvik & Olsson 1982). In earlier versions the Feltz-Miller test of equal CV counted too, uncorrected: it is made for normally distributed values, and
    behavior measures are not."""
    from scipy import stats

    from .compare_groups import _bh, by_group, label

    rows = []
    groups = list(pd.unique(df[group].astype(str)))
    for col, name, unit, *_ in measures:
        if col not in df:
            continue
        vals = {g: v.to_numpy(float) for g, v in by_group(df, col, group, groups, pair).items()}
        if sum(len(v) for v in vals.values()) < 3:
            continue
        ratio = col not in SIGNED and all((v >= 0).all() for v in vals.values() if len(v))
        for g, v in vals.items():
            n = len(v)
            mean = float(v.mean()) if n else np.nan
            sd = float(v.std(ddof=1)) if n >= 2 else np.nan
            cv = 100 * sd / mean if ratio and n >= 2 and mean > 0 else np.nan
            lo, hi = _cv_ci(v) if ratio and n >= 3 else (np.nan, np.nan)
            rows.append({"measure": "PI" if col == "roi_frac_time" else label(col, name, unit), "column": col,
                         "group": g, "n": n, "mean": mean, "SD": sd, "CV %": cv, "CV % low 95": lo,
                         "CV % high 95": hi})
        usable = [v for v in vals.values() if len(v) >= 2]
        if pair and pair in df and len(groups) == 2:
            w = df.assign(_v=pd.to_numeric(df[col], errors="coerce")).pivot_table(
                index=pair, columns=group, values="_v").reindex(columns=groups).dropna()
            away = (w - w.median()).abs()
            d = away[groups[1]] - away[groups[0]]
            p = float(stats.wilcoxon(d).pvalue) if len(w) >= 3 and (d != 0).any() else np.nan
        else:
            p = float(stats.levene(*usable, center="median").pvalue) if len(usable) >= 2 else np.nan
        for r in rows[-len(vals):]:
            r["p (equal spread)"] = p
    out = pd.DataFrame(rows)
    if len(out):
        p = out.groupby("column", sort=False)["p (equal spread)"].first()
        out["q (equal spread)"] = out["column"].map(dict(zip(p.index, _bh(p.tolist()))))
    return out


def icc_a1(x1, x2, alpha: float = 0.05) -> dict:
    """Two-way, absolute-agreement, single-measure ICC of two sessions (the same tadpoles on day 1 and day 2),
    with the McGraw & Wong (1996) interval and F test, as R's irr::icc(model='twoway', type='agreement',
    unit='single'). Returns {n, icc, low, high, p, reading}."""
    from scipy import stats

    r = np.column_stack([np.asarray(x1, float), np.asarray(x2, float)])
    r = r[np.isfinite(r).all(axis=1)]
    ns, nr = r.shape[0], 2
    out = {"n": ns, "icc": np.nan, "low": np.nan, "high": np.nan, "p": np.nan, "reading": ""}
    if ns < 3:
        return out
    ss_total = float(np.var(r, ddof=1) * (ns * nr - 1))
    msr = float(np.var(r.mean(axis=1), ddof=1) * nr)
    msc = float(np.var(r.mean(axis=0), ddof=1) * ns)
    mse = (ss_total - msr * (ns - 1) - msc * (nr - 1)) / ((ns - 1) * (nr - 1))
    den = msr + (nr - 1) * mse + (nr / ns) * (msc - mse)
    if not np.isfinite(den) or den <= 0 or mse <= 0:
        return out  # no variation (e.g. every value 0 on both days): no ICC
    icc = (msr - mse) / den
    if icc >= 1:
        out.update(icc=1.0, reading="excellent")
        return out
    f = msr / mse if mse > 0 else np.inf
    p = float(stats.f.sf(f, ns - 1, (ns - 1) * (nr - 1)))
    a = (nr * icc) / (ns * (1 - icc))
    b = 1 + (nr * icc * (ns - 1)) / (ns * (1 - icc))
    v = (a * msc + b * mse) ** 2 / ((a * msc) ** 2 / (nr - 1) + (b * mse) ** 2 / ((ns - 1) * (nr - 1)))
    fl = stats.f.ppf(1 - alpha / 2, ns - 1, v)
    fu = stats.f.ppf(1 - alpha / 2, v, ns - 1)
    low = (ns * (msr - fl * mse)) / (fl * (nr * msc + (nr * ns - nr - ns) * mse) + ns * msr)
    high = (ns * (fu * msr - mse)) / (nr * msc + (nr * ns - nr - ns) * mse + ns * fu * msr)
    reading = ("poor" if icc < 0.5 else "moderate" if icc < 0.75 else "good" if icc < 0.9 else "excellent")
    out.update(icc=float(icc), low=float(low), high=float(high), p=p, reading=reading)
    return out


# ----------------------------------------------------------------------------- against the controls
def percentile_vs(values: pd.DataFrame, reference: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Each row's percentile (0-100, mid-rank) among the reference rows, per column."""
    out = pd.DataFrame(index=values.index)
    for c in cols:
        if c not in values or c not in reference:
            continue
        ref = np.sort(pd.to_numeric(reference[c], errors="coerce").dropna().to_numpy(float))
        v = pd.to_numeric(values[c], errors="coerce").to_numpy(float)
        if len(ref) < 5:
            continue
        below = np.searchsorted(ref, v, side="left")
        upto = np.searchsorted(ref, v, side="right")
        pct = 100 * (below + upto) / (2 * len(ref))
        out[c] = np.where(np.isfinite(v), pct, np.nan)
    return out


# ----------------------------------------------------------------------------- the individuality page
_JS = r"""
(function(){
const D = __DATA__;
const root = document.getElementById(D.id);
const sel = root.querySelector('select'), rng = root.querySelector('input[type=range]');
const prof = root.querySelector('.tp-profile'), grid = root.querySelector('.tp-grid');
const ids = D.ids; rng.max = ids.length; rng.value = 0;
ids.forEach(t => { const o = document.createElement('option'); o.value = t; o.textContent = 'Tadpole ' + t; sel.appendChild(o); });
const NS = 'http://www.w3.org/2000/svg', W = 230, H = 170, PADL = 44, PADB = 34, PADT = 22;
function el(n, a){ const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); return e; }
function ticks(lo, hi){ const span = hi - lo; let st = Math.pow(10, Math.floor(Math.log10(span / 3)));
  const r = span / 3 / st; if (r >= 5) st *= 5; else if (r >= 2) st *= 2; const out = [];
  for (let t = Math.ceil(lo / st) * st; t <= hi + 1e-9; t += st) out.push(+t.toPrecision(10)); return out; }
function fmt(v){ if (v === null || v === undefined || !isFinite(v)) return '-'; const a = Math.abs(v);
  return a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toFixed(3); }
const charts = [];
D.measures.forEach(m => {
  const vals = D.rows.map(r => r.v[m.col]).filter(v => v !== null && isFinite(v));
  if (!vals.length) return;
  let lo = Math.min(...vals), hi = Math.max(...vals); if (hi === lo) { hi += 1; lo -= 1; }
  const pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
  const box = document.createElement('div'); box.className = 'tp-chart';
  const svg = el('svg', {viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': m.name});
  svg.appendChild(el('text', {x: 4, y: 14, class: 'tp-title'})).textContent = m.name;
  const y = v => PADT + (H - PADT - PADB) * (1 - (v - lo) / (hi - lo));
  const gx = i => PADL + (W - PADL - 8) * (i + 0.5) / D.groups.length;
  ticks(lo, hi).forEach(t => { svg.appendChild(el('line', {x1: PADL - 3, x2: W - 6, y1: y(t), y2: y(t), class: 'tp-gl'}));
    svg.appendChild(el('text', {x: PADL - 6, y: y(t) + 3, class: 'tp-tick', 'text-anchor': 'end'})).textContent = String(+t.toPrecision(3)); });
  if (m.col === 'roi_frac_time') svg.appendChild(el('line', {x1: PADL, x2: W - 6, y1: y(0.25), y2: y(0.25), class: 'tp-chance'}));
  D.groups.forEach((g, i) => { const t = el('text', {x: gx(i), y: H - 14, class: 'tp-tick', 'text-anchor': 'middle'}); t.textContent = g.length > 14 ? g.slice(0, 13) + '…' : g; svg.appendChild(t); });
  const line = el('polyline', {class: 'tp-pair', points: ''}); svg.appendChild(line);
  const dots = [];
  D.rows.forEach((r, k) => { const v = r.v[m.col]; if (v === null || !isFinite(v)) return;
    const gi = D.groups.indexOf(r.g); const jit = ((k * 37) % 23 - 11) / 11 * (W - PADL) / D.groups.length * 0.28;
    const c = el('circle', {cx: gx(gi) + jit, cy: y(v), r: 3.2, class: 'tp-dot'});
    c.style.fill = D.colours[r.c] || '#888';
    const tt = el('title', {}); tt.textContent = `Tadpole ${r.id} (${r.g}): ${fmt(v)}`; c.appendChild(tt);
    c.addEventListener('click', () => pick(r.id)); svg.appendChild(c); dots.push({c, r, x: gx(gi) + jit, y: y(v)}); });
  box.appendChild(svg); grid.appendChild(box); charts.push({m, dots, line});
});
function ordinal(n){ const s = ['th', 'st', 'nd', 'rd'], v = n % 100; return n + (s[(v - 20) % 10] || s[v] || s[0]); }
function pick(id){
  sel.value = id || ''; rng.value = id ? ids.indexOf(id) + 1 : 0;
  charts.forEach(ch => { const pts = [];
    ch.dots.forEach(d => { const on = d.r.id === id; d.c.classList.toggle('on', on); d.c.classList.toggle('off', !!id && !on);
      if (on) { d.c.parentNode.appendChild(d.c); pts.push(d); } });
    ch.line.setAttribute('points', D.paired && pts.length > 1 ? pts.sort((a, b) => a.x - b.x).map(d => d.x + ',' + d.y).join(' ') : ''); });
  if (!id) { prof.innerHTML = '<p class="tp-hint">Pick a tadpole to see its profile; its dots light up in every chart.</p>'; return; }
  const mine = D.rows.filter(r => r.id === id);
  let h = `<h3>Tadpole ${id}</h3>`;
  mine.forEach(r => { h += `<p><b>${r.g}</b> · ${r.trial}${r.c ? ' · <span class="tp-cls" style="background:' + (D.colours[r.c] || '#888') + '">' + r.c + '</span>' : ''}</p>`; });
  h += '<table><tr><th>Behavior</th>' + mine.map(r => `<th>${r.g}</th>`).join('') + (D.hasPct ? mine.map(r => `<th>Percentile among controls${mine.length > 1 ? ', ' + r.g : ''}</th>`).join('') : '') + '</tr>';
  D.measures.forEach(m => { h += `<tr><td>${m.name}</td>` + mine.map(r => `<td>${fmt(r.v[m.col])}</td>`).join('');
    if (D.hasPct) mine.forEach(r => { const p = r.p ? r.p[m.col] : null; h += `<td>${p === null || p === undefined ? '-' : ordinal(Math.round(p))}</td>`; });
    h += '</tr>'; });
  prof.innerHTML = h + '</table>';
}
sel.addEventListener('change', () => pick(sel.value));
rng.addEventListener('input', () => pick(+rng.value ? ids[+rng.value - 1] : ''));
root.querySelector('button').addEventListener('click', () => pick(''));
pick('');
})();
"""

_CSS = """
.tp{--tp-bg:#fff;--tp-ink:#222;--tp-mute:#777;--tp-line:#e5e5e5;--tp-hi:#d0021b;border:1px solid var(--tp-line);
padding:12px;border-radius:8px;margin:14px 0;background:var(--tp-bg);color:var(--tp-ink)}
@media (prefers-color-scheme: dark){.tp{--tp-bg:#1d1f23;--tp-ink:#e8e8e8;--tp-mute:#aaa;--tp-line:#3a3d42;--tp-hi:#ff5a6e}.tp-tick{fill:#bbb}}
.tp-bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:8px}
.tp-bar select{min-width:160px}.tp-bar input[type=range]{flex:1;min-width:160px}
.tp-body{display:flex;gap:14px;flex-wrap:wrap}.tp-grid{display:flex;flex-wrap:wrap;gap:6px;flex:3;min-width:300px}
.tp-chart svg{width:230px;height:170px}.tp-profile{flex:1;min-width:260px;font-size:13px}
.tp-profile table{border-collapse:collapse}.tp-profile td,.tp-profile th{padding:2px 8px;border-bottom:1px solid var(--tp-line);text-align:left}
.tp-title{font-size:11.5px;font-weight:600;fill:var(--tp-ink);stroke:none}.tp-tick{font-size:10px;fill:#555;stroke:none}
.tp-gl{stroke:var(--tp-line)}.tp-chance{stroke:var(--tp-mute);stroke-dasharray:3 3}
.tp-dot{stroke:var(--tp-bg);stroke-width:.6;cursor:pointer;opacity:.85}.tp-dot.off{opacity:.22}
.tp-dot.on{r:6;stroke:var(--tp-hi);stroke-width:2.2;opacity:1}.tp-pair{fill:none;stroke:var(--tp-hi);stroke-width:1.6}
.tp-cls{color:#fff;padding:1px 6px;border-radius:8px;font-size:11px}.tp-hint{color:var(--tp-mute)}
.tp-legend span{display:inline-block;margin-right:10px;font-size:12px}.tp-legend i{display:inline-block;width:10px;
height:10px;border-radius:50%;margin-right:4px;vertical-align:middle}
"""


def individuality_html(df: pd.DataFrame, group: str, measures: list[tuple], test: str | None, paired: bool = False,
                       reference: pd.DataFrame | None = None, block_id: str = "tp1") -> str:
    """The clickable 'each tadpole' block for a report page (self-contained: inline SVG + JavaScript)."""
    from .compare_groups import label, order_groups

    ids = tadpole_id(df)
    cols = [(c, "PI" if c == "roi_frac_time" else label(c, n, u)) for c, n, u, *_ in measures if c in df]
    pct = percentile_vs(df, reference, [c for c, _ in cols]) if reference is not None and len(reference) else None
    rows = []
    for i in df.index:
        v = {}
        for c, _ in cols:
            x = pd.to_numeric(pd.Series([df.at[i, c]]), errors="coerce").iloc[0]
            v[c] = None if pd.isna(x) else float(x)
        r = {"id": str(ids[i]), "g": str(df.at[i, group]), "trial": str(df.at[i, "trial"]), "v": v,
             "c": preference_class(df.at[i, "roi_frac_time"], test) if test and "roi_frac_time" in df else ""}
        if pct is not None:
            r["p"] = {c: (None if pd.isna(pct.at[i, c]) else float(pct.at[i, c])) for c in pct.columns}
        rows.append(r)
    data = {"id": block_id, "rows": rows, "measures": [{"col": c, "name": n} for c, n in cols],
            "groups": order_groups(pd.unique(df[group].astype(str))), "paired": bool(paired),
            "ids": sorted({r["id"] for r in rows}, key=_num_key), "colours": CLASS_COLOURS, "hasPct": pct is not None}
    legend = "".join(f"<span><i style='background:{CLASS_COLOURS[c]}'></i>{c}</span>" for c in CLASSES) if test else ""
    ref_note = (" The last column of the profile is the tadpole's percentile among the control tadpoles (untreated, "
                "naturally mated, first test): 50th = a typical control.") if pct is not None else ""
    return (f"<style>{_CSS}</style><div class='tp' id='{block_id}'><h2>Each tadpole</h2>"
            "<p>Pick a tadpole from the list, slide through them, or click any dot: its dots light up in every "
            "chart (dot color = its preference class; dashed line in the PI chart = chance, 0.25)." + html.escape(ref_note) + "</p>"
            f"<div class='tp-legend'>{legend}</div><div class='tp-bar'><select><option value=''>(no tadpole)</option>"
            "</select><input type='range' min='0' step='1'><button type='button'>Clear</button></div>"
            "<div class='tp-body'><div class='tp-grid'></div><div class='tp-profile'></div></div></div>"
            f"<script>{_JS.replace('__DATA__', json.dumps(data, allow_nan=False, default=str))}</script>")
