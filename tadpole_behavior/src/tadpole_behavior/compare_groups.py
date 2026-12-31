"""Compare groups of trials (e.g. Dense vs Sparse vs Individual, or before vs after a drug).

    tadpole compare <results folder or summary.csv> --group condition [--pair tadpole]

The group column comes from the trial sheet (copied into summary.csv by the analysis), or from
a trial sheet given with --sheet. Writes, into the results folder:
  group_comparison.html   plain-language summary, one sentence per measure, plots
  group_comparison.xlsx   the same numbers for Excel / Prism
Each group is described by its mean ± SEM, as in the papers on this assay (labstats.py).
Tests, as in the papers on this assay:
  2 groups            Mann-Whitney U (independent animals), effect size = Cliff's delta
  same animals        (--pair, e.g. pre/post) Shapiro-Wilk on each group: two-tailed paired t-test
                      if both are normal, otherwise Wilcoxon signed-rank (Barrus et al. 2026);
                      effect = mean change ± SEM
  3 or more groups    Kruskal-Wallis, then every pair of groups with Mann-Whitney U
  time in ROI         also: does each group differ from chance (one-sample Wilcoxon against the
                      ROI's share of the dish, 0.25 for a quarter)?
  latency             tadpoles that never entered the ROI have no latency and are not in the mean:
                      each group says how many ("never entered the ROI: k of n")
p-values are also given corrected for the number of measures: q-values, the false-discovery-rate
correction (Benjamini-Hochberg, as in the database reports and the IVF analysis), because testing
many measures makes some small p-values likely by luck. The pairs of groups within one measure
(3 or more groups) are Holm-corrected.
"""

from __future__ import annotations

import html
import math
import textwrap
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from . import tablekit
from . import xlsx_style

# (column, plain name, unit or "", higher means)
MEASURES = [
    ("roi_frac_time", "Preference index (PI: time in ROI / time with a known position)", "",
     "a higher preference index"),
    ("roi_n_visits", "Swimming bouts (ROI entry to exit)", "", "more swimming bouts"),
    ("roi_mean_visit_s", "Mean bout duration", "s", "longer swimming bouts"),
    ("latency_roi", "Latency to the first ROI entry", "s", "a later first entry"),
    ("roi_frac_change_last_vs_first", "Change in PI, last vs first 5 min", "", "a rising preference"),
    ("roi_frac_visits_turned_back", "Visits that turned around", "", "more turning around inside"),
    ("roi_border_uturns", "U-turns at the ROI border", "", "more U-turns"),
    ("roi_head_dips", "Head dips", "", "more head dips"),
    ("roi_quick_excursions", "Quick trips out", "", "more quick trips out"),
    ("roi_stall_s", "Time still in ROI", "s", "more time still in the ROI"),
    ("how_roi_pct_of_moving_time", "ROI share of its moving time", "%", "more of its moving in the ROI"),
    ("how_roi_pct_of_resting_time", "ROI share of the resting time", "%", "more of the resting in the ROI"),
    ("how_roi_swim_speed_mm_s", "Swimming speed in the ROI quadrant", "mm/s", "faster swimming in the ROI"),
    ("how_ctrl_swim_speed_mm_s", "Swimming speed in the other three quadrants (green/light: the light)", "mm/s",
     "faster swimming outside the ROI"),
    ("how_ctrl_minus_roi_swim_speed_mm_s", "Swimming speed outside minus in the ROI quadrant (same test)", "mm/s",
     "faster outside the ROI than in it"),
    ("how_roi_pass_through_s", "Time to swim through the ROI quadrant", "s", "slower passes through the ROI"),
    ("how_entry_speed_after_mm_s", "Speed in the 10 s after entering the ROI", "mm/s", "faster after entering"),
    ("how_exit_swim_speed_after_mm_s", "Swimming speed in the 10 s after leaving the ROI", "mm/s",
     "faster swimming after leaving"),
    ("frac_time_edge", "Time near the wall (share)", "", "more wall-hugging"),
    ("total_distance_mm", "Distance swum", "mm", "more swimming"),
    ("mean_speed_mm_s", "Average speed", "mm/s", "faster"),
    ("frac_time_stalled", "Time still (share)", "", "more time still"),
    ("swim_starts_per_min", "Swim starts per minute (started swimming after a stop)", "", "more swim starts"),
    ("wall_laps", "Laps around the dish", "", "more laps"),
    ("circling_index", "Circling direction (+ counterclockwise)", "", "more counterclockwise"),
    ("arena_coverage", "Share of the dish visited", "", "more exploration"),
    ("turn_laterality_index", "Turning bias (+ left)", "", "more left turns"),
    # size from the video (morphology.py): the Wide lens bend taken out, so camera modes compare
    ("body_length_mm", "Body length", "mm", "longer tadpoles"),
    ("eye_distance_mm", "Distance between the eyes (interocular distance)", "mm", "eyes farther apart"),
    ("body_length_eye_ratio", "Body length in eye distances (proportions)", "", "a longer body for the head"),
    # the outline on enhanced close-ups of the video, to the end of the clear fin (size_video.py)
    ("body_length_video_mm", "Body length to the tail fin tip (video)", "mm", "longer tadpoles"),
    ("body_length_video_eye_ratio", "Body length to the fin tip in eye distances (video, proportions)", "",
     "a longer body for the head"),
]
SIZE_MEASURES = ["body_length_mm", "eye_distance_mm", "body_length_eye_ratio", "body_length_video_mm",
                 "body_length_video_eye_ratio"]
# measures that are rates or shares of the time the tadpole could be seen (light/dark: the light)
SEEN_ONLY = ["mean_speed_mm_s", "mean_speed_bl_s", "frac_time_stalled", "frac_time_swimming", "swim_starts_per_min",
             "frac_time_edge", "turn_laterality_index", "wall_laps", "circling_index"]
MIN_SEEN_S = 60.0  # zones.min_visible_s
# light/dark with the dark hidden: the tadpole cannot be seen in the dark, so its swimming is measured only while it
# is in the light; these panels and sentences say so (they can go with
# the PI, so a group difference in them can be the PI difference again)
LIGHT_ONLY = SEEN_ONLY + ["total_distance_mm", "total_distance_bl", "arena_coverage"]
LIGHT_ONLY_LABEL = " (in the light only)"
# turning bias (L - R) / (L + R) from a few turns is noise (1 turn gives +-1): left out below this many turns
MIN_TURNS = 10


def blank_unreliable(df: pd.DataFrame) -> pd.DataFrame:
    """Blanks (in place, and returns df) the values that rest on too little: light/dark trials seen for under a
    minute (rates and shares of the seen time: 3 swim starts in 4 s = "45 per minute"; time in the ROI and the
    bouts still count), and the turning bias of a tadpole with fewer than MIN_TURNS turns."""
    if "visible_time_s" in df and "analysis_scope" in df:
        few = (df["analysis_scope"].astype(str).str.startswith("visible area only")
               & (pd.to_numeric(df["visible_time_s"], errors="coerce") < MIN_SEEN_S))
        df.loc[few, [c for c in SEEN_ONLY if c in df.columns]] = np.nan
    if "turn_laterality_index" in df and "n_turns" in df:
        df.loc[pd.to_numeric(df["n_turns"], errors="coerce").fillna(0) < MIN_TURNS, "turn_laterality_index"] = np.nan
    return df


def light_only(df: pd.DataFrame) -> bool:
    """True when most trials are light/dark with the dark hidden (their swimming measured in the light only)."""
    return "analysis_scope" in df and bool(
        df["analysis_scope"].astype(str).str.startswith("visible area only").mean() > 0.5)


def measures_of(df: pd.DataFrame, measures: list[tuple] | None = None) -> list[tuple]:
    """MEASURES, those of the swimming named ' (in the light only)' when that is all that could be seen."""
    measures = measures or MEASURES
    if not light_only(df):
        return measures
    return [(c, n + LIGHT_ONLY_LABEL if c in LIGHT_ONLY else n, *rest) for c, n, *rest in measures]


def by_group(df: pd.DataFrame, col: str, group: str, groups: list[str], pair: str | None = None) -> dict:
    """{group: the values of one measure}. pair (the same tadpoles in both groups): only tadpoles that have a value in
    both, as the paired test uses, when there are at least 3 of them. In earlier versions the means were of every value:
    a tadpole never seen in the light after a drug has no speed then, but its speed before still counted."""
    vals, g = pd.to_numeric(df[col], errors="coerce"), df[group].fillna("").astype(str).str.strip()
    if pair and pair in df and len(groups) == 2:
        n = g[vals.notna() & g.isin(groups)].groupby(df[pair]).nunique()
        both = df[pair].isin(n[n == 2].index)
        if (n == 2).sum() >= 3:
            vals = vals.where(both)
    return {k: vals[g == k].dropna() for k in groups}


def lowest_p(test: str, ns: list[int]) -> float:
    """The smallest p a test can give with so few tadpoles, when all of them change the same way or the groups do not
    overlap at all: a Wilcoxon test of 5 pairs never gets below 0.06, whatever the tadpoles do."""
    if test.startswith("Wilcoxon") and ns:
        return 2.0 / 2 ** min(ns)
    if test.startswith("Mann-Whitney") and len(ns) == 2:
        return 2.0 / math.comb(sum(ns), ns[0])
    return 0.0


def p_beyond_pi(values, pi, group) -> float:
    """Do the groups differ in a behavior more than their PIs explain? Quade's rank analysis of covariance (1967):
    the behavior and the PI are ranked over all the tadpoles, what the line of one rank on the other explains is taken
    out, and the groups are compared on what is left. NaN with too few tadpoles."""
    from scipy import stats

    y, x, g = np.asarray(values, float), np.asarray(pi, float), np.asarray(group, dtype=object)
    ok = np.isfinite(y) & np.isfinite(x)
    y, x, g = y[ok], x[ok], g[ok]
    groups = [k for k in pd.unique(g) if (g == k).sum() >= 3]
    if len(groups) < 2 or len(y) < 10 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    ry, rx = stats.rankdata(y) - (len(y) + 1) / 2, stats.rankdata(x) - (len(x) + 1) / 2
    left = ry - rx * float(rx @ ry) / float(rx @ rx)
    return float(stats.f_oneway(*[left[g == k] for k in groups]).pvalue)


CHANCE = 0.25  # the ROI is one quadrant (25%) of the test dish, as in the papers on this assay


def _latency_roi(summary: pd.DataFrame) -> pd.Series:
    roi = summary.get("roi_zone", pd.Series([""] * len(summary), index=summary.index)).fillna("").astype(str)
    return pd.Series([pd.to_numeric(summary.at[i, f"latency_s_{r}"], errors="coerce")
                      if r and f"latency_s_{r}" in summary else np.nan for i, r in zip(summary.index, roi)],
                     index=summary.index, dtype=float)


def _never_entered(summary: pd.DataFrame) -> pd.Series:
    """True for trials with an ROI and a latency column but no latency: the tadpole never entered
    the ROI (metrics.py leaves the latency blank then), so it drops out of the latency mean."""
    roi = summary.get("roi_zone", pd.Series([""] * len(summary), index=summary.index)).fillna("").astype(str)
    return pd.Series([bool(r and r.lower() != "nan" and f"latency_s_{r}" in summary
                           and pd.isna(pd.to_numeric(summary.at[i, f"latency_s_{r}"], errors="coerce")))
                      for i, r in zip(summary.index, roi)], index=summary.index, dtype=bool)


_FIRST = re.compile(r"^(before|pre|control|ctrl|baseline|untreated|vehicle|sham|day ?1\b|d1\b)", re.I)
_LAST = re.compile(r"^(after|post|treated|day ?2\b|d2\b)", re.I)


# groups with a natural order: the social groups by density, naturally mated before IVF
_KNOWN_ORDER = {"single": 0, "individual": 0, "sparse": 1, "dense": 2, "naturally mated": 0, "ivf": 1}


def order_groups(values) -> list[str]:
    """Groups in a readable order: before/pre/control first, after/post/treated last, the rest
    alphabetically in between - so a paired change reads 'before -> after', not the reverse.
    Social groups go single -> sparse -> dense; naturally mated comes before IVF."""
    vals = [str(v) for v in values]
    return sorted(vals, key=lambda v: (0 if _FIRST.match(v.strip()) else 2 if _LAST.match(v.strip()) else 1,
                                       _KNOWN_ORDER.get(v.strip().lower(), 99), v))


def holm(p: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (NaN kept)."""
    idx = [i for i, v in enumerate(p) if np.isfinite(v)]
    order = sorted(idx, key=lambda i: p[i])
    m = len(order)
    adj = [np.nan] * len(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def _bh(p: list[float]) -> list[float]:
    """Benjamini-Hochberg q-values (false discovery rate; NaN kept): the same correction as the
    database reports (database._bh) - p x m / rank, made monotone, clipped to 1."""
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q.tolist()
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    qq = np.empty(len(pv))
    qq[order] = np.clip(ranked, 0, 1)
    q[ok] = qq
    return q.tolist()


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) - P(a < b): -1..+1, 0 = groups overlap completely."""
    if not len(a) or not len(b):
        return np.nan
    d = np.sign(a[:, None] - b[None, :])
    return float(d.mean())


def _fmt_p(p: float) -> str:
    """The p-value alone ('< 0.001', '0.012'), for callers that write 'p = ' themselves; in a
    sentence use fmt_p, which puts the right operator in ('p < 0.001', not 'p = < 0.001')."""
    if not np.isfinite(p):
        return "–"
    if p < 0.001:
        return "< 0.001"
    if 0.0495 <= p < 0.05:  # 3 significant figures, cut not rounded: never "0.050" next to "p < 0.05"
        return f"{math.floor(round(p * 1e4, 6)) / 1e4:.4f}"
    return f"{p:.3f}"


def fmt_p(p: float, name: str = "p") -> str:
    """'p < 0.001', 'p = 0.012', 'p = 0.0497' (name='q' for q-values); 'p = –' if there is no value."""
    v = _fmt_p(p)
    return f"{name} {v}" if v.startswith("<") else f"{name} = {v}"


def cliffs_size(d: float) -> str:
    """Size of a Cliff's delta, as in the key: negligible < 0.147 <= small < 0.33 <= medium < 0.474 <= large."""
    a = abs(d)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


def _fmt(v: float, unit: str = "") -> str:
    if not np.isfinite(v):
        return "–"
    s = f"{v:,.0f}" if abs(v) >= 100 else (f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}")
    return f"{s} {unit}".strip()


def load_summary(src: str | Path, sheet: str | Path | None = None) -> tuple[pd.DataFrame, Path]:
    src = Path(src)
    from .metrics import upgrade_columns
    from .runs import summary_file

    path = summary_file(src) if src.is_dir() else src

    # (only an empty cell is missing: "None" or "NA" typed as a group's name is that group)
    df = upgrade_columns(pd.read_csv(path, keep_default_na=False, na_values=[""]))
    df = df[df.get("status", "ok") == "ok"].copy() if "status" in df else df
    if sheet:
        meta = pd.read_csv(sheet, dtype=str).fillna("")
        key = meta.columns[0]
        meta = meta.rename(columns={key: "trial"})
        df = df.drop(columns=[c for c in meta.columns if c != "trial" and c in df.columns]).merge(
            meta, on="trial", how="left")
    if "include" in df:
        df = df[~df["include"].astype(str).str.strip().str.lower().isin(["no", "n", "0", "false", "exclude"])]
    if "qc_picture_froze_s" in df:  # the camera's picture froze: part of the test was not filmed (frozen.py)
        from .frozen import left_out

        none = pd.Series(np.nan, index=df.index)
        df = df[[not left_out(a, b) for a, b in zip(df["qc_picture_froze_s"], df.get("qc_not_filmed_s", none))]]
    return blank_unreliable(df), path.parent


def group_columns(summary: pd.DataFrame) -> list[str]:
    """Columns that look like groups (from the trial sheet): text, 2-12 distinct values, at least
    one repeated value. Numeric columns (measures, or numbers such as stage) are not suggested,
    but can still be named."""
    out = []
    for c in summary.columns:
        if c in ("trial", "status", "roi_zone", "initial_zone", "preference_pair", "analysis_scope", "video",
                 "note", "notes") or c.startswith("qc_"):
            continue
        s = summary[c].dropna().astype(str).str.strip()
        s = s[s != ""]
        if not len(s) or pd.to_numeric(s, errors="coerce").notna().all():
            continue
        if 2 <= s.nunique() <= 12 and s.nunique() < len(s):
            out.append((s.nunique(), c))
    return [c for _, c in sorted(out, key=lambda t: t[0])]  # fewest groups first (condition before animal ID)


def _group_counts(summary: pd.DataFrame, group: str) -> pd.Series:
    """Trials per group, only rows that have a group value (as compare() uses them), in order_groups order."""
    g = summary[group].fillna("").astype(str).str.strip()
    g = g[(g != "") & (g.str.lower() != "nan")]
    counts = g.value_counts()
    return counts.reindex(order_groups(counts.index)).astype(int)


def compare(summary: pd.DataFrame, group: str, pair: str | None = None,
            measures: list[tuple] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Returns (one row per measure with the test, one row per measure x group, notes)."""
    from scipy import stats

    from .labstats import mean_sem, paired_test

    df = summary.copy()
    measures, seen_only = measures_of(df, measures), light_only(df)
    df["latency_roi"] = _latency_roi(df)
    never = _never_entered(df)
    df[group] = df[group].fillna("").astype(str).str.strip()
    df = df[(df[group] != "") & (df[group].str.lower() != "nan")]
    groups = order_groups(df[group].unique())
    notes = []
    if light_only(df):
        notes.append("Light/dark: the tadpole cannot be seen in the dark, so its swimming (distance, speed, time "
                     "still, swim starts, time near the wall, turning, laps) is measured only while it is in the light; "
                     "those panels say 'in the light only'. They can go with the PI, "
                     "so a group difference there can be the PI "
                     "difference again.")
    if any(c in df and pd.to_numeric(df[c], errors="coerce").notna().any() for c in SIZE_MEASURES) and \
            any(m[0] in SIZE_MEASURES for m in measures):
        notes.append("Body length and the distance between the eyes are measured on the video (tracked points: eyes "
                     "to gut to the end of the dark tail; eye center to eye center with the head level), with the "
                     "GoPro Wide lens bend taken out, so sessions filmed in different camera modes can be compared. 'Body "
                     "length to the tail fin tip' follows the tadpole's outline on enhanced close-ups of the video to "
                     "the end of the clear fin (about 25% longer). Tadpoles grow with age: check the groups' ages "
                     "(dpf) before reading a size difference as a group difference. Sizes in mm also change a little "
                     "with how the tadpole was seen, body and eyes alike, as if it were nearer the camera. The proportions (body length in eye distances) cancel that: compare them when the groups "
                     "differ in PI or test.")
    if "turn_laterality_index" in df and any(m[0] == "turn_laterality_index" for m in measures):
        notes.append(f"Turning bias is shown only for tadpoles with at least {MIN_TURNS} turns: from fewer it is "
                     "noise (one turn gives +1 or -1).")
    if len(groups) < 2:
        raise ValueError(f"Column '{group}' has fewer than 2 groups ({', '.join(groups) or 'none'}).")
    paired = bool(pair) and len(groups) == 2 and pair in df
    if pair and not paired:
        notes.append(f"Not compared as pairs by '{pair}': " + ("paired tests need exactly 2 groups." if pair in df
                     else "the results have no such column."))
    if paired:
        notes.append("Every mean is over the tadpoles that have the value both times, the ones the test compares (their "
                     "number stands next to it when that is not all of them): a tadpole that is never seen in the light "
                     "one time has no speed then, so its speed of the other time is left out too.")
    elif "recorded" in df:
        days = df.groupby(group)["recorded"].nunique()
        notes.append("Recording days: " + ", ".join(f"{k} {int(days.get(k, 0))}" for k in groups) + ". Tadpoles filmed "
                     "on the same day resemble each other, which the tests do not know: a group filmed on only a few days is less "
                     "certain than its p says.")
    rows, per_group = [], []
    for col, name, unit, higher in measures:
        if col not in df:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.notna().sum() < 4:
            continue
        g = {k: v.to_numpy(float) for k, v in by_group(df, col, group, groups, pair if paired else None).items()}
        # latency: tadpoles that never entered the ROI have none and drop out of the mean - say how many
        k_never = ({k: int((never.reindex(df.index, fill_value=False) & (df[group] == k)).sum()) for k in groups}
                   if col == "latency_roi" else {})
        n_with = {k: int(vals[df[group] == k].notna().sum()) for k in groups}
        for k in groups:
            v = g[k]
            m, se, _ = mean_sem(v)
            row = {"measure": name, "column": col, "group": k, "n": len(v), "mean": m, "sem": se,
                   "sd": float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
                   "median": float(np.median(v)) if len(v) else np.nan,
                   "q1": float(np.percentile(v, 25)) if len(v) else np.nan,
                   "q3": float(np.percentile(v, 75)) if len(v) else np.nan}
            if k_never:
                row["never_entered"], row["of"] = k_never[k], k_never[k] + n_with[k]
            per_group.append(row)
        r = {"measure": name, "column": col, "unit": unit, "higher_means": higher, "test": "", "p": np.nan,
             "effect": np.nan, "effect_sem": np.nan, "effect_name": "", "n_pairs": np.nan, "pairwise": "",
             "vs_chance": "", "never_entered": "", "p_beyond_pi": np.nan, "too_few": False,
             "_pairs": []}  # _pairs: (group, group, p) for the figure
        if k_never:
            r["never_entered"] = "; ".join(f"{k} {k_never[k]} of {k_never[k] + n_with[k]}" for k in groups)
        ok_groups = [k for k in groups if len(g[k]) >= 2]
        if len(ok_groups) < 2:
            rows.append(r)
            continue
        if paired:
            w = df[[pair, group]].assign(v=vals).dropna(subset=["v"])
            w = w.pivot_table(index=pair, columns=group, values="v", aggfunc="mean").dropna()
            if len(w) >= 3:
                pt = paired_test(w[groups[0]], w[groups[1]])
                r.update(test=f"{pt['test']} (same animals)", p=pt["p"], effect=pt["mean_change"],
                         effect_sem=pt["sem_change"], effect_name=f"mean change {groups[0]} -> {groups[1]}",
                         n_pairs=len(w), _pairs=[(groups[0], groups[1], float(pt["p"]))])
        elif len(ok_groups) == 2:
            a, b = g[ok_groups[0]], g[ok_groups[1]]
            res = stats.mannwhitneyu(a, b, alternative="two-sided")
            r.update(test="Mann-Whitney U", p=float(res.pvalue), effect=cliffs_delta(b, a),
                     effect_name=f"Cliff's delta ({ok_groups[1]} vs {ok_groups[0]})",
                     _pairs=[(ok_groups[0], ok_groups[1], float(res.pvalue))])
        else:
            res = stats.kruskal(*[g[k] for k in ok_groups])
            r.update(test="Kruskal-Wallis", p=float(res.pvalue))
            pw = []
            pairs = [(a, b) for i, a in enumerate(ok_groups) for b in ok_groups[i + 1:]]
            ps = [float(stats.mannwhitneyu(g[a], g[b], alternative="two-sided").pvalue) for a, b in pairs]
            for (a, b), p, pa in zip(pairs, ps, holm(ps)):
                pw.append(f"{a} vs {b}: {fmt_p(pa)}")
                r["_pairs"].append((a, b, float(pa)))
            r["pairwise"] = "; ".join(pw) + " (Mann-Whitney, Holm-corrected)"
        r["too_few"] = lowest_p(r["test"], [int(r["n_pairs"])] if paired and r["test"] else
                                [len(g[k]) for k in ok_groups]) >= 0.05
        if seen_only and not paired and col in LIGHT_ONLY and "roi_frac_time" in df:
            r["p_beyond_pi"] = p_beyond_pi(vals, pd.to_numeric(df["roi_frac_time"], errors="coerce"), df[group])
        if col == "roi_frac_time":
            chance = CHANCE  # the ROI is one quadrant: 25% (one-sample Wilcoxon against 25%, Hunt et al. 2020)
            parts = []
            for k in groups:
                v = g[k]
                if len(v) >= 3 and np.any(v != chance):
                    p = float(stats.wilcoxon(v - chance).pvalue)
                    m, se, _ = mean_sem(v)
                    side = "above" if m > chance else "below"
                    parts.append(f"{k}: mean {m:.2f} ± {se:.2f}, {side} chance ({chance:.2f}), {fmt_p(p)}")
            r["vs_chance"] = "; ".join(parts)
        rows.append(r)
    res = pd.DataFrame(rows)
    if len(res):  # corrected across the measures: false discovery rate (Benjamini-Hochberg), as the database
        res["q"] = _bh(res["p"].tolist())
    return res, pd.DataFrame(per_group), notes


def _fmt_ms(m: float, se: float, unit: str = "") -> str:
    """mean ± SEM with the same number of decimals for both."""
    if not np.isfinite(m):
        return "–"
    if not np.isfinite(se):
        return _fmt(m, unit)
    nd = 0 if abs(m) >= 100 else (2 if abs(m) < 10 else 1)
    return f"{m:,.{nd}f} ± {se:,.{nd}f} {unit}".strip()


def sentence(r: pd.Series, per_group: pd.DataFrame, group: str) -> str:
    g = per_group[per_group["column"] == r["column"]]
    med = ", ".join(f"{k} {_fmt_ms(m, se, r['unit'])} (n={n})"
                    for k, m, se, n in zip(g["group"], g["mean"], g["sem"], g["n"]))
    never = r.get("never_entered", "")
    never = (f" Never entered the ROI (no latency, so not in the mean): {never}."
             if isinstance(never, str) and never else "")
    if not r["test"]:
        return f"{r['measure']}: mean ± SEM {med}. Too few trials per group to test.{never}"
    p, q = r["p"], r.get("q", np.nan)
    if r.get("too_few", False):
        verdict = "too few tadpoles for this test to show a difference, whatever they do"
    elif np.isfinite(q) and q < 0.05:
        verdict = "differs clearly between groups"
    elif np.isfinite(p) and p < 0.05:
        verdict = "may differ between groups (p < 0.05, but not after correcting for testing many measures)"
    else:
        verdict = "no clear difference between groups"
    out = f"{r['measure']}: {verdict}. Mean ± SEM: {med}. {r['test']}, {fmt_p(p)}"
    if np.isfinite(q):
        out += f" (corrected for the false discovery rate: {fmt_p(q, 'q')})"
    out += "."
    out += never
    if r["effect_name"].startswith("Cliff"):
        d = r["effect"]
        out += f" Effect size {d:+.2f} ({cliffs_size(d)}; + = {r['higher_means']} in the second group)."
    elif r["effect_name"]:
        out += f" {r['effect_name']}: {_fmt_ms(r['effect'], r.get('effect_sem', np.nan), r['unit'])}."
    if np.isfinite(r.get("p_beyond_pi", np.nan)) and np.isfinite(p) and p < 0.05:
        b = r["p_beyond_pi"]
        out += (f" With the PI taken into account (Quade's test): {fmt_p(b)}"
                + (", so no more than the difference in PI explains." if b >= 0.05 else ", so beyond the PI too."))
    if r["pairwise"]:
        out += f" Pairs: {r['pairwise']}."
    if r["vs_chance"]:
        out += f" Against chance: {r['vs_chance']}."
    return out


def p_stars(p: float) -> str:
    """'***' p < 0.001, '**' p < 0.01, '*' p < 0.05, 'ns' otherwise ('' without a p-value)."""
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def _trim_ticks(ax, top: float | None) -> None:
    """No y-axis numbers above the data (the space above holds the significance brackets)."""
    if top is None:
        return
    lim = ax.get_ylim()
    span = (lim[1] - lim[0]) or 1.0
    ticks = [t for t in ax.get_yticks() if lim[0] - 1e-9 <= t <= top + 0.02 * span]
    if len(ticks) >= 2:
        ax.set_yticks(ticks)
        ax.set_ylim(lim)


def _significance(ax, row: pd.DataFrame, groups: list[str], data: list) -> float | None:
    """Brackets with stars / ns above a panel: the comparison's test for each pair of groups (compare(): 2 groups,
    the test itself; 3+, Holm-corrected pairwise Mann-Whitney, and the Kruskal-Wallis result in the corner).
    A star that does not survive the false-discovery-rate correction across measures (q >= 0.05) gets a '†'.
    Returns the highest data value (for _trim_ticks), or None when nothing was drawn."""
    if not len(row):
        return None
    r = row.iloc[0]
    pairs = [t for t in (r.get("_pairs") or []) if t[0] in groups and t[1] in groups]
    vals = [np.asarray(v, float) for v in data if len(v)]
    if not pairs or not vals:
        return None
    allv = np.concatenate(vals)
    lo, hi = float(np.nanmin(allv)), float(np.nanmax(allv))
    span = (hi - lo) or abs(hi) or 1.0
    pos = {g: k for k, g in enumerate(groups, 1)}
    q = float(r.get("q", np.nan)) if pd.notna(r.get("q", np.nan)) else np.nan
    two = len(pairs) == 1
    level = 0
    for a, b, p in sorted(pairs, key=lambda t: abs(pos[t[1]] - pos[t[0]])):  # short brackets first, lowest
        y = hi + span * (0.10 + 0.14 * level)
        x1, x2 = sorted((pos[a], pos[b]))
        ax.plot([x1, x1, x2, x2], [y - span * 0.03, y, y, y - span * 0.03], color="#0b0b0b", lw=1, zorder=5)
        lab = "too few to tell" if two and bool(r.get("too_few", False)) else p_stars(p)
        if two and "*" in lab and np.isfinite(q) and q >= 0.05:
            lab += " †"
        ax.text((x1 + x2) / 2, y + span * 0.005, lab, ha="center", va="bottom", zorder=5,
                fontsize=11 if "*" in lab else 8.5, color="#0b0b0b" if "*" in lab else "#52514e")
        level += 1
    if not two:  # the overall test across the groups
        lab = p_stars(float(r.get("p", np.nan)))
        if lab not in ("", "ns") and np.isfinite(q) and q >= 0.05:
            lab += " †"
        ax.text(0.02, 0.98, f"Kruskal-Wallis: {lab}", transform=ax.transAxes, ha="left", va="top", fontsize=8,
                color="#52514e")
    bottom, _ = ax.get_ylim()
    ax.set_ylim(bottom, hi + span * (0.10 + 0.14 * level + 0.06))
    return max(hi, *(m for m in (np.nanmean(v) + (np.nanstd(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
                                 for v in vals) if np.isfinite(m)))


def _plot(summary: pd.DataFrame, res: pd.DataFrame, group: str, path: Path, pair: str | None = None) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = [c for c in res["column"] if c in summary or c == "latency_roi"]
    if not cols:
        return None
    df = summary.copy()
    df["latency_roi"] = _latency_roi(df)
    groups = order_groups(g for g in df[group].fillna("").astype(str).str.strip().unique() if g and g.lower() != "nan")
    n = len(cols)
    ncol = 4
    nrow = math.ceil(n / ncol)
    from .figstyle import MUTED, use_style
    from .labstats import mean_sem

    use_style()
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), squeeze=False, constrained_layout=True)
    rng = np.random.default_rng(0)
    names = dict(zip(res["column"], res["measure"]))
    units = {m[0]: m[2] for m in MEASURES}
    words = {"": "", "s": "seconds", "mm": "mm", "mm/s": "mm per second", "%": "percent"}
    for ax, c in zip(axes.flat, cols):
        data = list(by_group(df, c, group, groups, pair).values())
        for k, v in enumerate(data, 1):
            ax.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=16, alpha=0.75, color="#2a78d6", zorder=3)
            m, se, nv = mean_sem(v)
            if nv:  # mean ± SEM, as in the papers on this assay
                ax.plot([k - 0.25, k + 0.25], [m, m], color="#0b0b0b", lw=2, zorder=4)
                if np.isfinite(se):
                    ax.errorbar(k, m, yerr=se, color="#0b0b0b", lw=1.4, capsize=5, zorder=4)
        top = _significance(ax, res.loc[res["column"] == c], groups, data)
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels(groups, rotation=20, fontsize=8)
        # long names (with " (in the light only)") on two lines, so they do not run into the next panel's
        ax.set_title(textwrap.fill(str(names.get(c, c)), 50), fontsize=9.5)
        u = units.get(c, "")
        from matplotlib.ticker import MaxNLocator

        if c == "roi_frac_time":
            ax.axhline(0.25, color=MUTED, lw=1.2)
            ax.set_ylabel("share of the trial (0.25 = chance)", fontsize=8.5)
        elif c == "roi_frac_change_last_vs_first":
            ax.axhline(0, color=MUTED, lw=1)
            ax.set_ylabel("change in share (+ = more time in the ROI at the end)", fontsize=8.5)
        elif "frac" in c or c in ("arena_coverage",):
            ax.set_ylabel("share (0 to 1)", fontsize=8.5)
        elif c in ("circling_index", "turn_laterality_index"):
            ax.set_ylabel("−1 to +1 (0 = no bias)", fontsize=8.5)
        elif c.endswith("eye_ratio"):
            ax.set_ylabel("eye distances", fontsize=8.5)
        elif c == "swim_starts_per_min":
            ax.set_ylabel("per minute", fontsize=8.5)
        elif u:
            ax.set_ylabel(words.get(u, u), fontsize=8.5)
        else:
            ax.set_ylabel("number", fontsize=8.5)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel(group.replace('_', ' '), fontsize=8.5)
        _trim_ticks(ax, top)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.text(0.01, -0.01, "Each dot = one trial (one tadpole). Black bar = the group mean, whiskers = ± SEM (standard "
             "error of the mean), as in the papers on this assay. Gray line = chance (25% of the trial in the ROI). ROI = region "
             "of interest (the stimulus quarter). Full key at the bottom of the page.\nAbove each panel: the test named in "
             "the text (2 groups: Mann-Whitney U, or the paired test for the same animals; 3 or more: Mann-Whitney for "
             "each pair, Holm-corrected, with the Kruskal-Wallis result in the corner): * p < 0.05, ** p < 0.01, "
             "*** p < 0.001, ns = not significant; † = not significant after the false-discovery-rate correction for "
             "testing many measures (q ≥ 0.05).", fontsize=8.5, color="#52514e", ha="left", va="top", wrap=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- the report, in plain words
ROI_NAME = {"LvD": "the light quarter", "GvL": "the green quarter"}
VERDICT_CLASS = {"Yes, clearly": "yes", "Perhaps": "maybe", "No": "no", "too few to test": "no",
                 "too few to tell": "no"}
RES_HEADS = {"measure": "Behavior", "column": "Measure code", "unit": "Unit", "higher_means": "Higher means",
             "test": "Test", "p": "p", "q": "q (corrected)", "effect": "Effect size", "effect_sem": "Effect size SEM",
             "effect_name": "Effect size is", "n_pairs": "Tadpole pairs", "pairwise": "Pairs (Holm-corrected)",
             "vs_chance": "PI against chance (0.25)", "never_entered": "Never entered the ROI", "summary": "In words",
             "p_beyond_pi": "p with the PI taken into account", "too_few": "Too few to tell"}
PER_GROUP_HEADS = {"measure": "Behavior", "column": "Measure code", "group": "Group", "n": "n", "mean": "Mean",
                   "sem": "SEM", "sd": "SD", "median": "Median", "q1": "Lower quartile", "q3": "Upper quartile",
                   "never_entered": "Never entered the ROI"}


def label(col: str, name: str = "", unit: str = "") -> str:
    """A measure's name for people: short, with its unit (profiles.SHORT); the PI by its full name."""
    from .profiles import SHORT

    if col == "roi_frac_time":
        return "Preference index (PI)"
    base = name.removesuffix(LIGHT_ONLY_LABEL)
    return SHORT.get(col, f"{base} ({unit})" if unit else base) + name[len(base):]


def verdict(p: float, q: float, tested: bool = True, too_few: bool = False) -> str:
    """'Yes, clearly' (p and q below 0.05), 'Perhaps' (only p), 'No', 'too few to test', or 'too few to tell' (the
    test cannot get below 0.05 with so few: lowest_p)."""
    if not tested or p is None or not np.isfinite(p):
        return "too few to test"
    if too_few:
        return "too few to tell"
    if q is not None and np.isfinite(q) and q < 0.05:
        return "Yes, clearly"
    return "Perhaps" if p < 0.05 else "No"


def _short_test(t: str) -> str:
    return str(t or "").replace("(same animals)", "(same tadpoles)")


def _direction(means: dict) -> str:
    """'higher in dense' (2 groups) or 'highest in dense, lowest in single' (3 or more)."""
    m = {g: v for g, v in means.items() if v is not None and np.isfinite(v)}
    if len(m) < 2:
        return ""
    hi, lo = max(m, key=m.get), min(m, key=m.get)
    return f"higher in {hi}" if len(m) == 2 else f"highest in {hi}, lowest in {lo}"


def _sig4(df: pd.DataFrame) -> pd.DataFrame:
    """Floats to 4 significant digits (Excel shows 0.4213, not 0.42131978...); everything else unchanged."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = [float(f"{v:.4g}") if pd.notna(v) and np.isfinite(v) else v for v in out[c]]
    return out


def _tidy_sheet(ws, freeze: str = "A2", widest: int = 50) -> None:
    """Bold, wrapped header row, frozen; each column as wide as its content (up to `widest`)."""
    from openpyxl.styles import Alignment, Font

    for c in ws[1]:
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = freeze
    for col in ws.columns:
        head = len(str(col[0].value or ""))
        vals = [len(str(c.value)) for c in col[1:300] if c.value is not None]
        w = max([min(head, 24)] + vals) if vals else head
        ws.column_dimensions[col[0].column_letter].width = max(8, min(widest, w + 2))


def _html_table(df: pd.DataFrame, cls: str = "t") -> str:
    """A plain HTML table: no index, numbers rounded, '–' for a missing value."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "–" if not np.isfinite(v) else (f"{v:.3f}" if abs(v) < 10 else f"{v:,.1f}")
        if v is None or (isinstance(v, str) and v.strip() == ""):
            return "–"
        return html.escape(str(v))

    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>" for row in df.itertuples(index=False))
    return f"<table class='{cls}'><tr>{head}</tr>{body}</table>"


def vs_chance(summary: pd.DataFrame, group: str, groups: list[str]) -> dict:
    """Per group: (mean PI, SEM, n, p of the one-sample Wilcoxon against 0.25)."""
    from scipy import stats

    from .labstats import mean_sem

    out = {}
    if "roi_frac_time" not in summary:
        return out
    g = summary[group].fillna("").astype(str).str.strip()
    for k in groups:
        v = pd.to_numeric(summary.loc[g == k, "roi_frac_time"], errors="coerce").dropna().to_numpy(float)
        m, se, _ = mean_sem(v)
        p = float(stats.wilcoxon(v - CHANCE).pvalue) if len(v) >= 3 and np.any(v != CHANCE) else np.nan
        out[k] = (m, se, len(v), p)
    return out


def in_short(summary, group, groups, res, per_group, classes, cvt, icc, pair, test) -> list[str]:
    """The main answers in plain words, as HTML list items (already escaped)."""
    e = html.escape
    roi = ROI_NAME.get(test or "", "the ROI")
    items = []
    ch = vs_chance(summary, group, groups)
    if ch:
        sub = []
        for k, (m, se, n, p) in ch.items():
            if not n:
                continue
            if not np.isfinite(p):
                where = "too few tadpoles to test against chance"
            elif lowest_p("Wilcoxon", [n]) >= 0.05:
                where = (f"too few tadpoles to tell from chance (with {n}, this test never gets below "
                         f"{fmt_p(lowest_p('Wilcoxon', [n]))})")
            elif p < 0.05:
                where = (f"prefers {roi} (more than chance, {fmt_p(p)})" if m > CHANCE
                         else f"avoids {roi} (less than chance, {fmt_p(p)})")
            else:
                where = f"no clear preference (not different from chance, {fmt_p(p)})"
            sub.append(f"<li><b>{e(k)}</b>: PI {_fmt_ms(m, se)} (n = {n}): {e(where)}</li>")
        items.append("Preference index (PI, mean ± SEM; 0.25 = no preference, as by chance):<ul>" + "".join(sub) + "</ul>")
    between = f"between {groups[0]} and {groups[1]}" if len(groups) == 2 else "between the groups"
    if len(res):
        r = res.set_index("column")
        pg = per_group.set_index(["column", "group"])

        def means(col):
            return {k: pg.loc[(col, k), "mean"] if (col, k) in pg.index else np.nan for k in groups}

        if "roi_frac_time" in r.index:
            x = r.loc["roi_frac_time"]
            v = verdict(x["p"], x.get("q", np.nan), bool(x["test"]), bool(x["too_few"]))
            if v == "Yes, clearly":
                items.append(f"The PI differs clearly {e(between)}: {e(_direction(means('roi_frac_time')))} "
                             f"({e(fmt_p(x['p']))}).")
            elif v == "Perhaps":
                items.append(f"The PI may differ {e(between)} ({e(_direction(means('roi_frac_time')))}, "
                             f"{e(fmt_p(x['p']))}), but not once the many behaviors tested are allowed for: "
                             "a lead to check, not a result.")
            elif v == "No":
                items.append(f"The PI does not differ clearly {e(between)} ({e(fmt_p(x['p']))}).")
            elif v == "too few to tell":
                n = (f"{int(x['n_pairs'])} pairs" if pd.notna(x["n_pairs"]) else
                     " and ".join(str(int(pg.loc[("roi_frac_time", k), "n"])) for k in groups) + " tadpoles")
                items.append(f"Whether the PI differs {e(between)} cannot be told from {n}: even if "
                             + ("every tadpole changed the same way" if pd.notna(x["n_pairs"]) else
                                "the groups did not overlap at all")
                             + f", this test could not show it ({e(fmt_p(x['p']))}).")
        others = r.drop(index=[c for c in ("roi_frac_time",) if c in r.index])
        clear, maybe, by_pi, told = [], [], [], 0
        for col, x in others.iterrows():
            v = verdict(x["p"], x.get("q", np.nan), bool(x["test"]), bool(x["too_few"]))
            told += v in ("Yes, clearly", "Perhaps", "No")
            name = label(col, x["measure"], x["unit"])
            if v == "Yes, clearly" and x["p_beyond_pi"] >= 0.05:
                by_pi.append(f"{name} ({_direction(means(col))}; {fmt_p(x['p'])}, with the PI taken into account "
                             f"{fmt_p(x['p_beyond_pi'])})")
            elif v == "Yes, clearly":
                clear.append(f"{name} ({_direction(means(col))})")
            elif v == "Perhaps":
                maybe.append(name)
        if clear:
            items.append(f"Other behaviors that differ clearly {e(between)}: " + e("; ".join(clear)) + ".")
        elif told:
            items.append(f"No other behavior differs clearly {e(between)}" + (", apart from what goes with the PI"
                         if by_pi else "") + f" (of {told} compared).")
        if len(others) > told:
            items.append(f"{len(others) - told} of {len(others)} behaviors {'has' if len(others) - told == 1 else 'have'} too few tadpoles to tell.")
        if by_pi:
            items.append("These differ too, but no more than the difference in PI explains (swimming is seen only in "
                         "the light): "
                         + e("; ".join(by_pi)) + ".")
        if maybe:
            items.append("Perhaps different (p below 0.05, but not once the many behaviors tested are allowed for): "
                         + e(", ".join(maybe)) + ".")
    if classes is not None and len(classes):
        from .profiles import CLASSES

        ct = classes.set_index("group")
        sub = []
        for k in groups:
            if k not in ct.index or not ct.at[k, "n"]:
                continue
            parts = [f"{int(ct.at[k, c])} {c}{'s' if int(ct.at[k, c]) != 1 and c != 'indifferent' else ''}"
                     for c in reversed(CLASSES) if int(ct.at[k, c])]
            sub.append(f"<li><b>{e(k)}</b> ({int(ct.at[k, 'n'])} tadpole{'s' if int(ct.at[k, 'n']) != 1 else ''}): {e(', '.join(parts))}</li>")
        if sub:
            items.append("Preference classes (fixed limits, see the table below):<ul>" + "".join(sub) + "</ul>")
    if cvt is not None and len(cvt):
        bf = cvt.groupby("column", sort=False).first()
        flagged = bf[pd.to_numeric(bf["q (equal spread)"], errors="coerce") < 0.05]
        pi = cvt[cvt["column"] == "roi_frac_time"]
        line = ""
        if len(pi) and pi["CV %"].notna().any():
            cv = pi.set_index("group")["CV %"]
            line = " PI variability (CV): " + e(", ".join(f"{g} {cv[g]:.0f}%" for g in groups
                                                       if g in cv.index and pd.notna(cv[g]))) + "."
        if len(flagged):
            parts = []
            for col, x in flagged.iterrows():
                sd = cvt[cvt["column"] == col].set_index("group")["SD"]
                sd = sd[sd.notna()]
                if len(sd) >= 2:
                    parts.append(f"{x['measure']} (most spread in {sd.idxmax()}, least in {sd.idxmin()})")
            items.append("In some groups the tadpoles differ more from each other: " + e("; ".join(parts))
                         + "." + line)
        else:
            items.append("How much the tadpoles within a group differ from each other: no clear difference between "
                         "the groups in any behavior." + line)
    if icc is not None and len(icc):
        x = icc[icc["column"] == "roi_frac_time"]
        if len(x) and pd.notna(x["ICC(2,1)"].iloc[0]):
            x = x.iloc[0]
            items.append(f"Does each tadpole keep its own PI? ICC {x['ICC(2,1)']:.2f} (95% interval "
                         f"{x['low 95']:.2f} to {x['high 95']:.2f}): {e(x['reading (Koo & Li)'])} (0 = not at all, "
                         "1 = exactly the same both times).")
    return items


def _readme_rows(title, counts, notes, sheet_help) -> list[tuple[str, str]]:
    rows = [(title, ""), ("Made", f"{datetime.now():%b} {datetime.now().day}, {datetime.now():%Y %H:%M}"),
            ("Groups (tadpoles)", ", ".join(f"{k} ({v})" for k, v in counts.items())), ("", "")]
    rows += [("Who is included" if i == 0 else "", n) for i, n in enumerate(notes)]
    rows += [("", ""), ("THE SHEETS IN THIS FILE", "")] + sheet_help + [("", ""), ("HOW TO READ IT", ""),
             ("Mean ± SEM", "The average of the tadpoles of a group ± its standard error, as in the papers on this assay."),
             ("Do the groups differ?", "'Yes, clearly' = p and q both below 0.05. 'Perhaps' = only p below 0.05: a "
                                       "lead to check, not a result. 'No' = p 0.05 or more: no difference was found, "
                                       "which does not prove there is none. 'Too few to tell' = with so few tadpoles "
                                       "the test cannot get below 0.05, whatever they do."),
             ("With the PI taken into account", "Light/dark only: the swimming is seen only in the light, so it goes "
                                                "with the PI. This p (Quade's rank analysis of covariance) asks "
                                                "whether the groups differ by more than their PIs explain."),
             ("p", "The chance of a difference at least this big if the groups were really the same. Below 0.05 is the "
                   "usual sign of a real difference."),
             ("q (corrected)", "The p-value corrected because many behaviors are compared at once (Benjamini-"
                               "Hochberg false discovery rate)."),
             ("Tests", "As in the papers on this assay: Mann-Whitney U (2 groups); Kruskal-Wallis then Mann-Whitney between "
                       "each pair, Holm-corrected (3 or more groups). The same tadpoles in both groups: Shapiro-Wilk "
                       "on each group, then a paired t-test if both are normal, otherwise the Wilcoxon signed-rank "
                       "test (Barrus et al. 2026). The PI of each group is also tested against chance (0.25; "
                       "one-sample Wilcoxon)."),
             ("Effect size", "Cliff's delta (2 groups): 0 = the groups overlap completely, +1 or -1 = no overlap. "
                             "Below 0.15 negligible, about 0.15 small, 0.33 medium, 0.47 large."),
             ("Latency", "Tadpoles that never entered the ROI have no latency and are not in its mean; the tables "
                         "say how many.")]
    return rows


def _test_of_summary(summary: pd.DataFrame) -> str | None:
    """LvD / GvL from the results' test or assay column (one value), else None."""
    for c in ("test", "assay", "detected_test"):
        if c in summary:
            v = summary[c].dropna().astype(str).str.strip()
            v = v[v != ""].unique()
            if len(v) == 1 and v[0] in ("LvD", "GvL"):
                return str(v[0])
    return None


def _repeatability(summary: pd.DataFrame, group: str, pair: str) -> pd.DataFrame:
    """ICC across the two conditions for the same tadpoles (only for paired designs with exactly 2 groups)."""
    from .profiles import icc_a1

    groups = list(pd.unique(summary[group].astype(str)))
    if len(groups) != 2:
        return pd.DataFrame()
    rows = []
    for col, name, unit, *_ in measures_of(summary):
        if col not in summary:
            continue
        w = summary.assign(_v=pd.to_numeric(summary[col], errors="coerce")).pivot_table(
            index=pair, columns=group, values="_v", aggfunc="first")
        if not set(groups) <= set(w.columns.astype(str)):
            continue
        w.columns = w.columns.astype(str)
        r = icc_a1(w[groups[0]], w[groups[1]])
        rows.append({"measure": "PI" if col == "roi_frac_time" else label(col, name, unit), "column": col,
                     "tadpoles": r["n"], "ICC(2,1)": r["icc"],
                     "low 95": r["low"], "high 95": r["high"], "p": r["p"], "reading (Koo & Li)": r["reading"],
                     "conditions": f"{groups[0]} vs {groups[1]}"})
    return pd.DataFrame(rows)


def write_comparison(src: str | Path, group: str, pair: str | None = None, sheet: str | Path | None = None,
                     out_dir: str | Path | None = None, notes_first: list[str] | None = None,
                     title: str | None = None, test: str | None = None,
                     reference: pd.DataFrame | None = None, extra_sheets: dict | None = None,
                     findings: list[str] | None = None) -> Path:
    """Run the comparison and write group_comparison.html / .xlsx. Returns the HTML path.
    notes_first: lines shown above the results (e.g. which trials were included); title: the page title;
    test: LvD / GvL (for the preference classes; read from the results if not given); reference: the control
    tadpoles (untreated, naturally mated, first test) to place each tadpole against (percentiles).
    Besides the comparison (TADPro): one sheet per group with one row per tadpole (Igor Pro / Prism
    ready), the preference classes, the variability within each group (CV, compared between groups), the
    repeatability (ICC) when the same tadpoles are in both groups, and the clickable 'each tadpole' block."""
    import base64

    from .glossary import TITLE, key_html, key_rows
    from .profiles import (class_counts, class_limits_text, cv_table, individuality_html, percentile_vs,
                           per_tadpole_tables, tadpole_id)

    summary, folder = load_summary(src, sheet)
    if group not in summary:
        raise ValueError(f"No column '{group}' in the results. Columns that look like groups: "
                         f"{', '.join(group_columns(summary)) or 'none - fill in a trial sheet first'}.")
    res, per_group, notes = compare(summary, group, pair)
    notes = list(notes_first or []) + notes
    test = test or _test_of_summary(summary)
    present = [m for m in measures_of(summary) if m[0] in summary]
    tad_tables = per_tadpole_tables(summary, group, present, test)
    classes = class_counts(summary, group, test) if test and "roi_frac_time" in summary else pd.DataFrame()
    # as compare(): a paired test needs exactly two groups
    paired_by = pair if pair and pair in summary and len(_group_counts(summary, group)) == 2 else None
    cvt = cv_table(summary, group, present, paired_by)
    icc = _repeatability(summary, group, pair) if pair and pair in summary else pd.DataFrame()
    pct = None
    if reference is not None and len(reference):
        pct = percentile_vs(summary, reference, [m[0] for m in present])
        pct = pct.round(0)
        pct.insert(0, "Group", summary[group].astype(str).to_numpy())
        pct.insert(0, "Tadpole", tadpole_id(summary).to_numpy())
        from .profiles import SHORT

        pct = pct.rename(columns={c: SHORT.get(c, c) for c in pct.columns})
    title = title or f"Group comparison: {group}"
    out = Path(out_dir) if out_dir else folder
    out.mkdir(parents=True, exist_ok=True)
    import re

    stem = "group_comparison_" + re.sub(r"[^\w-]+", "_", group).strip("_")
    png = _plot(summary, res, group, out / f"{stem}.png", paired_by)
    lines = [sentence(r, per_group, group) for _, r in res.iterrows()]
    counts = _group_counts(summary, group)
    groups = [str(g) for g in counts.index]
    e = html.escape
    extra_sheets = {k: (v if isinstance(v, tuple) else (v, "")) for k, v in (extra_sheets or {}).items()}

    # ---- the main table: one row per behaviour, the groups side by side, 'Do they differ?'
    pg = per_group.set_index(["column", "group"]) if len(per_group) else per_group
    three = len(groups) >= 3
    main_rows, xl_rows = [], []
    for _, r in res.iterrows():
        col = r["column"]
        tested = bool(r["test"]) and np.isfinite(r["p"])
        q = r.get("q", np.nan)
        v = verdict(r["p"], q, tested, bool(r["too_few"]))
        beyond = r["p_beyond_pi"] if v in ("Yes, clearly", "Perhaps") else np.nan
        means = {}
        cells, xl = [], {"Behavior": label(col, r["measure"], r["unit"]), "Unit": r["unit"]}
        for g in groups:
            if (col, g) in pg.index:
                x = pg.loc[(col, g)]
                means[g] = x["mean"]
                txt = e(_fmt_ms(x["mean"], x["sem"]))
                if int(x["n"]) != int(counts[g]):
                    txt += f" <span class='n'>(n = {int(x['n'])})</span>"
                k = x.get("never_entered", np.nan) if hasattr(x, "get") else np.nan
                if pd.notna(k):
                    txt += f"<br><span class='n'>never entered the ROI: {int(k)} of {int(x['of'])}</span>"
                cells.append(f"<td>{txt}</td>")
                xl.update({f"{g}: mean": x["mean"], f"{g}: SEM": x["sem"], f"{g}: n": int(x["n"])})
            else:
                cells.append("<td>–</td>")
        d = _direction(means) if v in ("Yes, clearly", "Perhaps") else ""
        pairs = ""
        if three and v in ("Yes, clearly", "Perhaps"):
            pairs = "; ".join(f"{a} vs {b_} ({fmt_p(pp)})" for a, b_, pp in r["_pairs"] if pp < 0.05)
        vcell = f"<td class='{VERDICT_CLASS[v]}'><b>{e(v)}</b>" + (f"<br><span class='n'>{e(d)}</span>" if d else "")
        vcell += f"<br><span class='n'>pairs: {e(pairs)}</span>" if pairs else ""
        vcell += (f"<br><span class='n'>{'no more than the PI explains' if beyond >= 0.05 else 'beyond the PI too'} "
                  f"({e(fmt_p(beyond))})</span>" if np.isfinite(beyond) else "") + "</td>"
        main_rows.append(f"<tr><th class='m'>{e(label(col, r['measure'], r['unit']))}</th>{''.join(cells)}{vcell}"
                         f"<td class='p'>{e(_fmt_p(r['p']) if tested else '–')}</td>"
                         f"<td class='p'>{e(_fmt_p(q) if tested else '–')}</td>"
                         f"<td class='n'>{e(_short_test(r['test']) or '–')}</td></tr>")
        xl.update({"Do the groups differ?": v, "Higher in": d, "p": r["p"], "q (corrected)": q,
                   "Test": _short_test(r["test"])})
        if res["p_beyond_pi"].notna().any():
            xl["p, PI taken into account"] = r["p_beyond_pi"]
        if pd.notna(r["n_pairs"]):
            xl["Pairs"] = int(r["n_pairs"])
        if three:
            xl["Pairs that differ"] = pairs
        if r["effect_name"].startswith("Cliff"):
            xl["Effect size (Cliff's delta)"] = r["effect"]
        elif r["effect_name"]:
            xl[f"Mean change ({groups[0]} to {groups[-1]})"] = r["effect"]
        xl_rows.append(xl)
    heads = "".join(f"<th>{e(g)}<br><span class='n'>n = {int(counts[g])}</span></th>" for g in groups)
    main_html = (f"<table class='t main'><tr><th>Behavior</th>{heads}<th>Do the groups differ?</th><th>p</th>"
                 f"<th>q (corrected)</th><th>Test</th></tr>{''.join(main_rows)}</table>")
    summary_xl = pd.DataFrame(xl_rows)

    # ---- preference classes, variability, repeatability: flat, plain tables
    from .profiles import CLASSES

    class_html, class_xl = "", None
    if len(classes):
        ct = classes.set_index("group").reindex([g for g in groups if g in set(classes["group"])])
        show = pd.DataFrame({"Group": ct.index, "Tadpoles": ct["n"].astype(int).to_numpy()})
        for c in reversed(CLASSES):
            show[c[0].upper() + c[1:]] = [f"{int(ct.at[g, c])} ({ct.at[g, c + ' %']:.0f}%)" if ct.at[g, "n"] else "–"
                                          for g in ct.index]
        class_html = (f"<h2>Preference classes</h2><p class='lead'>Fixed limits: {e(class_limits_text(test))}.</p>"
                      + _html_table(show))
        class_xl = ct.reset_index().rename(columns={"group": "Group", "n": "Tadpoles"})
        class_xl.columns = [c[0].upper() + c[1:] if isinstance(c, str) else c for c in class_xl.columns]
    cv_html, cv_xl = "", None
    if len(cvt):
        rows = []
        for col, sub in cvt.groupby("column", sort=False):
            sub = sub.set_index("group")
            row = {"Behavior": sub["measure"].iloc[0]}
            for g in groups:
                if g in sub.index and pd.notna(sub.at[g, "CV %"]):
                    lo, hi = sub.at[g, "CV % low 95"], sub.at[g, "CV % high 95"]
                    row[g] = f"{sub.at[g, 'CV %']:.0f}%" + (f" ({lo:.0f}–{hi:.0f})" if pd.notna(lo) else "")
                else:
                    row[g] = "–"
            bf, bq = sub["p (equal spread)"].iloc[0], sub["q (equal spread)"].iloc[0]
            row["Do the groups differ in spread?"] = verdict(bf, bq, pd.notna(bf))
            row["p (spread)"] = _fmt_p(bf) if pd.notna(bf) else "–"
            row["q (corrected)"] = _fmt_p(bq) if pd.notna(bq) else "–"
            rows.append(row)
        cv_html = ("<h2>How much the tadpoles within each group differ</h2><p class='lead'>CV = SD / mean, in %, with "
                   "a 95% interval: a big CV means the tadpoles of that group are very different from each other. "
                   "The last columns test whether the groups differ in their spread (" + ("each tadpole's distance from the "
                   "median, both times: Wilcoxon signed-rank test" if paired_by else "Brown-Forsythe test") + ", corrected "
                   "for the many behaviors as in the main table). '–': no CV for behaviors that can be negative.</p>"
                   + _html_table(pd.DataFrame(rows)))
        cv_xl = cvt.drop(columns=["column"]).rename(columns={
            "measure": "Behavior", "group": "Group", "n": "Tadpoles", "mean": "Mean", "CV % low 95": "CV % 95% low",
            "CV % high 95": "CV % 95% high"})
    icc_html, icc_xl = "", None
    if len(icc):
        show = pd.DataFrame({
            "Behavior": icc["measure"], "Tadpoles": icc["tadpoles"],
            "ICC": [f"{v:.2f}" if pd.notna(v) else "–" for v in icc["ICC(2,1)"]],
            "95% interval": [f"{lo:.2f} to {hi:.2f}" if pd.notna(lo) else "–" for lo, hi in zip(icc["low 95"], icc["high 95"])],
            "p": [_fmt_p(v) if pd.notna(v) else "–" for v in icc["p"]],
            "Reading": [r or "–" for r in icc["reading (Koo & Li)"]]})
        icc_html = ("<h2>Does each tadpole keep its own behavior? (repeatability)</h2><p class='lead'>ICC: how well "
                    "a tadpole's value in one condition predicts its value in the other (0 = not at all, 1 = exactly "
                    "the same). Below 0.5 poor, 0.5–0.75 moderate, 0.75–0.9 good, above 0.9 excellent (Koo & Li "
                    "2016). Two-way, absolute agreement, single measure, as R's irr::icc.</p>"
                    + _html_table(show))
        icc_xl = icc.drop(columns=["column"]).rename(columns={
            "measure": "Behavior", "tadpoles": "Tadpoles", "ICC(2,1)": "ICC", "low 95": "95% low",
            "high 95": "95% high", "reading (Koo & Li)": "Reading", "conditions": "Conditions compared"})
    extra_html = "".join(f"<h2>{e(str(name))}</h2>" + (f"<p class='lead'>{e(desc)}</p>" if desc else "")
                         + _html_table(t) for name, (t, desc) in extra_sheets.items())
    each = individuality_html(summary, group, present, test, paired=bool(paired_by), reference=reference)

    # ---- Excel: Read me, Summary, one sheet per group, the rest; the full statistics last
    # the group sheets in the groups' order, without behaviours that no tadpole of this report has
    tad_tables = {g: tad_tables[g] for g in [g for g in groups if g in tad_tables] +
                  [g for g in tad_tables if g not in groups]}
    empty = {c for t in tad_tables.values() for c in t.columns
             if all(c not in u or u[c].isna().all() for u in tad_tables.values())}
    tad_tables = {g: t.drop(columns=[c for c in t.columns if c in empty]) for g, t in tad_tables.items()}
    if cv_xl is not None:
        rank = {g: i for i, g in enumerate(groups)}
        cv_xl = cv_xl.assign(_o=cv_xl["Group"].map(rank)).sort_values(["Behavior", "_o"], kind="stable",
                                                                    key=lambda s: s if s.name == "_o" else
                                                                    s.map({b: i for i, b in enumerate(
                                                                        pd.unique(cv_xl["Behavior"]))}))
        cv_xl = cv_xl.drop(columns="_o")
    if pct is not None:
        pct = pct.drop(columns=[c for c in pct.columns if pct[c].isna().all()])
    sheet_help = [("Summary", "One row per behavior: each group's mean, SEM and number of tadpoles, whether the "
                              "groups differ, and the test used.")]
    sheet_help += [(f"Tadpoles {g}"[:31], f"One row per tadpole of the group '{g}', one column per behavior: the "
                                          "numbers for graphs (Igor Pro, Prism, Excel).") for g in tad_tables]
    if class_xl is not None:
        sheet_help.append(("Preference classes", "How many tadpoles of each group are in each preference class ("
                                                 + class_limits_text(test) + ")."))
    if cv_xl is not None:
        sheet_help.append(("Variability (CV)", "How much the tadpoles within each group differ from each other: SD, "
                                               "and CV = SD / mean (%) with a 95% interval; whether the groups differ "
                                               "in this (p values)."))
    if icc_xl is not None:
        sheet_help.append(("Repeatability (ICC)", "The same tadpoles in both conditions: how well one predicts the "
                                                  "other (ICC, 0 to 1)."))
    if pct is not None:
        sheet_help.append(("Vs controls (percentile)", "Where each tadpole falls among the control tadpoles "
                                                       "(untreated, naturally mated, first test): 50 = like the "
                                                       "middle control, 90 = higher than 90% of the controls."))
    sheet_help += [(str(name)[:31], desc or "See the web page.") for name, (t, desc) in extra_sheets.items()]
    sheet_help += [("All statistics", "Every number of the comparison, for checking: tests, p and q values, effect "
                                      "sizes, the pairwise tests, the PI against chance."),
                   ("All statistics per group", "Per behavior and group: n, mean, SEM, SD, median and quartiles."),
                   ("Key to abbreviations", "What each short name means.")]
    try:
        with pd.ExcelWriter(out / f"{stem}.xlsx", engine="openpyxl") as xw:
            pd.DataFrame(_readme_rows(title, counts, notes, sheet_help), columns=["", " "]).to_excel(
                xw, sheet_name="Read me", index=False, header=False)
            sheets = [("Summary", summary_xl, "B2")]
            used = {"read me", "summary"}
            for g, t in tad_tables.items():
                name = re.sub(r"[\\/*?:\[\]]", "-", f"Tadpoles {g}")[:31]
                while name.lower() in used:  # (Excel takes "Tadpoles A" and "Tadpoles a" for the same sheet)
                    name = name[:28] + f"_{len(used)}"
                used.add(name.lower())
                sheets.append((name, t, "B2"))
            sheets += [(n_, t, "B2") for n_, t in (("Preference classes", class_xl), ("Variability (CV)", cv_xl),
                                                   ("Repeatability (ICC)", icc_xl),
                                                   ("Vs controls (percentile)", pct)) if t is not None]
            sheets += [(str(name)[:31], t, "A2") for name, (t, _) in extra_sheets.items()]
            full = res.drop(columns=[c for c in res.columns if str(c).startswith("_")]).assign(summary=lines)
            sheets += [("All statistics", full.rename(columns=RES_HEADS), "B2"),
                       ("All statistics per group", per_group.rename(columns=PER_GROUP_HEADS), "C2")]
            for name, t, freeze in sheets:
                _sig4(t).to_excel(xw, sheet_name=name, index=False)
                _tidy_sheet(xw.book[name], freeze, widest=60 if name == "All statistics" else 40)
            pd.DataFrame([(TITLE.upper(), "")] + key_rows(parts=False), columns=["", " "]).to_excel(
                xw, sheet_name="Key to abbreviations", index=False, header=False)
            from openpyxl.styles import Alignment, Font

            for sh in ("Read me", "Key to abbreviations"):
                ws = xw.book[sh]
                ws.column_dimensions["A"].width = 26
                ws.column_dimensions["B"].width = 110
                for row in ws.iter_rows():
                    row[0].font = Font(bold=True)
                    for c in row:
                        c.alignment = Alignment(wrap_text=True, vertical="top")
            xlsx_style.tidy_book(xw.book)  # filters, frozen headings, number formats, meanings
    except PermissionError:
        notes.append(f"{stem}.xlsx is open in Excel and was not updated: close it and make the report again.")

    # ---- the web page
    img = (f"<img src='data:image/png;base64,{base64.b64encode(png.read_bytes()).decode()}' "
           "style='max-width:100%'>") if png else ""
    short = "".join(f"<li>{x}</li>" for x in in_short(summary, group, groups, res, per_group, classes, cvt, icc, pair,
                                                      test))
    short += "".join(f"<li>{e(x)}</li>" for x in (findings or []))
    who = "".join(f"<li>{e(n)}</li>" for n in notes)
    items = "".join(f"<li>{e(x)}</li>" for x in lines)
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>{e(title)}</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:24px auto;color:#222;max-width:1250px;padding:0 16px;
line-height:1.45}}h1{{margin-bottom:4px}}h2{{margin-top:34px;border-bottom:1px solid #ddd;padding-bottom:4px}}
li{{margin:5px 0}}.sub{{color:#555;margin-top:0}}.short{{background:#F3F7FB;border:1px solid #C9D8EA;border-radius:8px;
padding:6px 22px 8px}}.short h2{{border:0;margin-top:10px}}.lead{{color:#444;max-width:950px}}
table.t{{border-collapse:collapse;font-size:13.5px;margin:8px 0}}table.t td,table.t th{{padding:5px 10px;
border-bottom:1px solid #e6e6e6;text-align:left;vertical-align:top}}table.t tr:first-child th{{background:#F2F2F2;
border-bottom:2px solid #ccc}}th.m{{font-weight:600;background:none}}.n{{color:#666;font-size:12px;font-weight:normal}}
td.p{{white-space:nowrap}}
td.yes{{background:#DFF0D8}}td.maybe{{background:#FFF3CD}}td.no{{color:#555}}details{{margin:14px 0}}
summary{{cursor:pointer;font-weight:600;color:#1F4E79}}</style></head><body>
<h1>{e(title)}</h1>
<p class='sub'>{int(counts.sum())} trials: {e(', '.join(f'{k} ({v})' for k, v in counts.items()))}.
{'The same tadpoles in both groups (paired).' if paired_by and len(groups) == 2 else ''} Made {datetime.now():%b} {datetime.now().day}, {datetime.now():%Y %H:%M}.
Numbers for graphs: {e(stem)}.xlsx (one sheet per group, one row per tadpole).</p>
<div class='short'><h2>In short</h2><ul>{short}</ul></div>
<h2>Who is included</h2><ul>{who}</ul>
<h2>Every behavior, group by group</h2>
<p class='lead'>Mean ± SEM of each group. <b>Do the groups differ?</b> Yes, clearly = p and q both below 0.05;
Perhaps = only p below 0.05 (a lead to check, not a result); No = p 0.05 or more. q is p corrected for comparing many
behaviors at once.</p>{main_html}
<h2>Plots</h2><p class='lead'>Each dot is one tadpole; bar = mean ± SEM; gray line = chance (0.25).</p>{img}
{class_html}{cv_html}{icc_html}{extra_html}{each}
<details><summary>Every behavior in words (the full statistics)</summary><ul>{items}</ul></details>
<details><summary>How the groups were compared</summary><p class='lead'>As in the papers on this assay: Mann-Whitney U for 2
groups; Kruskal-Wallis for 3 or more, then Mann-Whitney between each pair (Holm-corrected). When the same tadpoles are
in both groups: Shapiro-Wilk on each group, then a two-tailed paired t-test if both are normal, otherwise the Wilcoxon
signed-rank test (Barrus et al. 2026). The PI of each group is also tested against chance (0.25: the ROI is one quarter
of the dish; one-sample Wilcoxon). q values: Benjamini-Hochberg false discovery rate over all the behaviors. Effect
size (2 groups): Cliff's delta, 0 = complete overlap, ±1 = no overlap. These comparisons are exploratory: plan the
main test before looking.</p></details>
{key_html(parts=False)}</body></html>"""
    p = out / f"{stem}.html"
    p.write_text(tablekit.add(page), encoding="utf-8")
    return p
