"""Time in the ROI minute by minute over the 15-minute trial (video time 1:00-16:00), naturally mated vs LabA IVF.

Trials: one test per tadpole, its first (database.first_tests: Trial 2+ is a repeat test; exclude = yes left out),
untreated (tests after pCPA or FLX left out, tests before the drug kept; database.untreated_first_tests). Each minute's share is computed from the trial's frame table exactly as the trial's PI (roi_frac_time):
frames in the ROI / frames with a known zone (in the ROI or the other zone) in that minute, so the 15 minutes add up
to the trial's PI. A trial whose frame table does not give its database PI (within 0.5 points) is left out and
listed (e.g. a folder being re-analysed while this ran).

Is there a pattern? For each group:
  - Friedman test across the 15 minutes (tadpoles with all 15 minutes);
  - each tadpole's straight-line slope (points per minute), tested against 0;
  - first 5 vs last 5 minutes, paired;
  and the slopes and the change first -> last 5 minutes compared between the groups.
Paired / one-sample tests: t-test when the differences pass Shapiro-Wilk (p > 0.05), else Wilcoxon signed-rank (the
lab's rule); between groups: Welch t-test or Mann-Whitney U the same way. Values: mean ± SEM.

    uv run --project tadpole_behavior python -m tadpole_behavior.timecourse [GvL|LvD]
Writes database/reports/<test folder>/Time course over the 15 minutes/ (page, figures, Excel). TADPro remakes it with
every other report (refresh.remake_all).
"""
from __future__ import annotations

import html
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from tadpole_behavior import database as D  # noqa: E402
from tadpole_behavior import tablekit  # noqa: E402
from tadpole_behavior import xlsx_style  # noqa: E402

ROI = {"GvL": ("green", "light", "green quarter"), "LvD": ("light", "dark", "light quarter")}
GROUPS = [("NM", "Naturally mated", "#2a78d6"), ("LabA IVF", "LabA IVF", "#eb6834")]
INK, INK2, GRID, TRACE = "#0b0b0b", "#52514e", "#e4e3df", "#b9b8b2"
N_MIN = 15


def trials(test: str, db_dir=None) -> tuple[pd.DataFrame, list[str]]:
    df, _ = D.table(db_dir, test=test)
    if not len(df):
        raise D.NoData(f"There is no {test} trial in the results database.")
    org = df["origin"].fillna("").astype(str)
    df["group"] = np.where(org == "LabA IVF", "LabA IVF", np.where(df["mating"] == "naturally mated", "NM", ""))
    other = df[df["group"] == ""]  # other IVF tadpoles (LabB, the lab's own) are not in either group
    df = df[df["group"] != ""]
    # untreated, as the standing reports: tests after pCPA or FLX left out, the tests before the drug kept
    first, notes = D.untreated_first_tests(df)
    first = first[~D._excluded(first)]
    if len(other):
        what = other["origin"].fillna("").astype(str).str.strip().replace("", "the lab's own IVF").value_counts()
        notes.append(f"{len(other)} other trial{'s' if len(other) != 1 else ''} in neither group, left out: "
                     + ", ".join(f"{k} {v}" for k, v in what.items()) + ".")
    return first, notes


def frames_path(r) -> Path | None:
    f = Path(str(r["results_folder"]))
    for p in (f / r["trial"] / f"{r['trial']}.frames.csv", f / "trials" / r["trial"] / f"{r['trial']}.frames.csv"):
        if p.exists():
            return p
    return None


def per_minute(test: str, first: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    roi, other, _ = ROI[test]
    rows, skipped = [], []
    for _, r in first.iterrows():
        p = frames_path(r)
        if p is None:
            skipped.append(f"{r['trial']}: its table of every frame (.frames.csv) was not found; analyze it again")
            continue
        f = pd.read_csv(p, usecols=["time_s", "zone"], low_memory=False)
        m = np.floor(f["time_s"].to_numpy(float) / 60.0)
        f = f[(m >= 0) & (m < N_MIN)].assign(minute=m[(m >= 0) & (m < N_MIN)].astype(int) + 1)
        n_roi = f["zone"].eq(roi).groupby(f["minute"]).sum()
        n_known = f["zone"].isin([roi, other]).groupby(f["minute"]).sum()
        pi = n_roi.sum() / n_known.sum() if n_known.sum() else np.nan
        if not np.isfinite(pi) or abs(pi - float(r["roi_frac_time"])) > 0.005:
            skipped.append(f"{r['trial']}: its table of every frame gives a PI of {pi:.3f}, the database {float(r['roi_frac_time']):.3f}; analyze it again")
            continue
        share = (n_roi / n_known.where(n_known > 0)).reindex(range(1, N_MIN + 1))
        row = {"trial": r["trial"], "group": r["group"], "tadpole": r.get("tadpole"), "date": r.get("recorded"),
               "PI": float(r["roi_frac_time"])}
        row.update({f"min_{k}": share.loc[k] for k in range(1, N_MIN + 1)})
        for name, lo, hi in (("first_5", 1, 5), ("last_5", 11, 15)):
            a, b = n_roi.loc[lo:hi].sum(), n_known.loc[lo:hi].sum()
            row[name] = a / b if b else np.nan
        y = share.to_numpy(float)
        ok = np.isfinite(y)
        row["slope_pts_per_min"] = np.polyfit(np.arange(1, N_MIN + 1)[ok], 100 * y[ok], 1)[0] if ok.sum() >= 10 else np.nan
        rows.append(row)
    return pd.DataFrame(rows), skipped


def sem(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def one_sample(d: np.ndarray) -> tuple[str, float, float]:
    """(test, statistic, p) of d against 0: t-test if Shapiro passes, else Wilcoxon."""
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return "too few", np.nan, np.nan
    if stats.shapiro(d).pvalue > 0.05:
        t = stats.ttest_1samp(d, 0.0)
        return "t-test", float(t.statistic), float(t.pvalue)
    w = stats.wilcoxon(d)
    return "Wilcoxon", float(w.statistic), float(w.pvalue)


def two_groups(a: np.ndarray, b: np.ndarray) -> tuple[str, float, float]:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if min(len(a), len(b)) < 3:
        return "too few", np.nan, np.nan
    if stats.shapiro(a).pvalue > 0.05 and stats.shapiro(b).pvalue > 0.05:
        t = stats.ttest_ind(a, b, equal_var=False)
        return "Welch t-test", float(t.statistic), float(t.pvalue)
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    return "Mann-Whitney U", float(u.statistic), float(u.pvalue)


def summarise(pm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = [f"min_{k}" for k in range(1, N_MIN + 1)]
    curve, tests = [], []
    for g, label, _ in GROUPS:
        x = pm[pm["group"] == g]
        if not len(x):
            continue
        for k, c in enumerate(cols, 1):
            v = 100 * x[c].to_numpy(float)
            curve.append({"group": label, "minute": k, "video_time": f"{k}:00-{k + 1}:00",
                          "n": int(np.isfinite(v).sum()), "mean_pct": np.nanmean(v), "sem_pct": sem(v)})
        full = x[cols].dropna()
        fr = stats.friedmanchisquare(*[full[c] for c in cols]) if len(full) >= 3 else None
        tests.append({"group": label, "question": "Does the share change across the 15 minutes? (Friedman)",
                      "n": len(full), "test": "Friedman", "statistic": fr.statistic if fr else np.nan,
                      "p": fr.pvalue if fr else np.nan, "values": ""})
        s = x["slope_pts_per_min"].to_numpy(float)
        name, st, p = one_sample(s)
        tests.append({"group": label, "question": "Straight-line trend per tadpole (points per minute) vs 0",
                      "n": int(np.isfinite(s).sum()), "test": name, "statistic": st, "p": p,
                      "values": f"{np.nanmean(s):+.2f} ± {sem(s):.2f} points per minute"})
        d = 100 * (x["last_5"] - x["first_5"]).to_numpy(float)
        name, st, p = one_sample(d)
        tests.append({"group": label, "question": "First 5 vs last 5 minutes (paired)", "n": int(np.isfinite(d).sum()),
                      "test": name, "statistic": st, "p": p,
                      "values": f"{100 * x['first_5'].mean():.1f} ± {100 * sem(x['first_5']):.1f}% -> "
                                f"{100 * x['last_5'].mean():.1f} ± {100 * sem(x['last_5']):.1f}% "
                                f"(change {np.nanmean(d):+.1f} ± {sem(d):.1f} points)"})
    a, b = (pm[pm["group"] == g] for g, _, _ in GROUPS)
    if len(a) and len(b):
        for q, col, scale in (("Trend (points per minute): naturally mated vs LabA IVF", "slope_pts_per_min", 1),
                              ("Change first -> last 5 minutes: naturally mated vs LabA IVF", None, 100)):
            va = a[col].to_numpy(float) if col else scale * (a["last_5"] - a["first_5"]).to_numpy(float)
            vb = b[col].to_numpy(float) if col else scale * (b["last_5"] - b["first_5"]).to_numpy(float)
            name, st, p = two_groups(va, vb)
            tests.append({"group": "both", "question": q, "n": f"{np.isfinite(va).sum()} / {np.isfinite(vb).sum()}",
                          "test": name, "statistic": st, "p": p,
                          "values": f"{np.nanmean(va):+.2f} ± {sem(va):.2f} vs {np.nanmean(vb):+.2f} ± {sem(vb):.2f} {'points per minute' if col else 'points'}"})
    return pd.DataFrame(curve), pd.DataFrame(tests)


def style(ax, ylabel: str):
    ax.set_xlim(0.5, N_MIN + 0.5)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(1, N_MIN + 1))
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Minute of the trial (minute 1 = video 1:00-2:00)", color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b0afa9")
    ax.tick_params(colors=INK2, labelsize=9)


def chance(ax, pct: float = 25.0):
    ax.axhline(pct, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    # in the right margin, clear of the data
    ax.text(1.01, pct, f"chance {pct:.0f}%", transform=ax.get_yaxis_transform(), ha="left", va="center",
            fontsize=8.5, color=INK2, clip_on=False)


def plot_group(pm, curve, g, label, colour, roi_name, out: Path):
    x = pm[pm["group"] == g]
    c = curve[curve["group"] == label]
    cols = [f"min_{k}" for k in range(1, N_MIN + 1)]
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=200)
    for _, r in x.iterrows():
        ax.plot(range(1, N_MIN + 1), 100 * r[cols].to_numpy(float), color=TRACE, lw=0.7, alpha=0.35, zorder=2)
    m, s = c["mean_pct"].to_numpy(), c["sem_pct"].to_numpy()
    ax.fill_between(c["minute"], m - s, m + s, color=colour, alpha=0.22, lw=0, zorder=3)
    ax.plot(c["minute"], m, color=colour, lw=2.2, marker="o", ms=5, mec="white", mew=1, zorder=4)
    chance(ax)
    style(ax, f"Time in the {roi_name} (%)")
    ax.set_title(f"{label}: time in the {roi_name}, minute by minute (n = {len(x)} tadpoles)", loc="left",
                 fontsize=11.5, color=INK, pad=10)
    ax.text(0.0, -0.2, "Line and band: mean ± SEM. Gray lines: each tadpole. First test of each tadpole.",
            transform=ax.transAxes, fontsize=8.5, color=INK2)
    fig.savefig(out, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_both(curve, roi_name, out: Path):
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=200)
    for g, label, colour in GROUPS:
        c = curve[curve["group"] == label]
        if not len(c):
            continue
        m, s = c["mean_pct"].to_numpy(), c["sem_pct"].to_numpy()
        ax.fill_between(c["minute"], m - s, m + s, color=colour, alpha=0.18, lw=0, zorder=3)
        ax.plot(c["minute"], m, color=colour, lw=2.2, marker="o", ms=5, mec="white", mew=1, zorder=4,
                label=f"{label} (n = {int(c['n'].max())})")
    chance(ax)
    style(ax, f"Time in the {roi_name} (%)")
    ax.set_title(f"Time in the {roi_name}, minute by minute: naturally mated vs LabA IVF", loc="left",
                 fontsize=11.5, color=INK, pad=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    ax.text(0.0, -0.2, "Mean ± SEM. First test of each tadpole.", transform=ax.transAxes, fontsize=8.5, color=INK2)
    fig.savefig(out, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def page(test, roi_name, pm, curve, tests, notes, skipped, figs, out: Path):
    def p_txt(p):
        return "" if not np.isfinite(p) else ("< 0.001" if p < 0.001 else f"{p:.3f}")

    rows = "".join(f"<tr><td>{html.escape(str(r.group))}</td><td>{html.escape(r.question)}</td><td>{r.n}</td>"
                   f"<td>{html.escape(r.values)}</td><td>{html.escape(r.test)}</td><td>{p_txt(r.p)}</td></tr>"
                   for r in tests.itertuples())
    imgs = "".join(f"<figure><img src='{html.escape(f.name)}' alt='{html.escape(cap)}'><figcaption>"
                   f"{html.escape(cap)}</figcaption></figure>" for f, cap in figs)
    n = pm.groupby("group").size().to_dict()
    pis = {g: f"{100 * pm.loc[pm.group == g, 'PI'].mean():.1f} ± {100 * sem(pm.loc[pm.group == g, 'PI']):.1f}%"
           for g in n}
    left = "".join(f"<li>{html.escape(s)}</li>" for s in notes + skipped)
    body = (f"<h1>{test}: time in the {roi_name} over the 15 minutes</h1>"
            f"<p>Made {datetime.now():%b} {datetime.now().day}, {datetime.now():%Y %H:%M}. Each tadpole's first test, untreated (tests after a drug left out). PIs are mean ± SEM. Naturally mated: "
            f"{n.get('NM', 0)} tadpoles (PI {pis.get('NM', '')}); LabA IVF: {n.get('LabA IVF', 0)} "
            f"(PI {pis.get('LabA IVF', '')}). Each minute's share is worked out like the trial's PI: time in the "
            f"{roi_name} / time with a known zone, so the 15 minutes add up to the PI. Minute 1 = video 1:00-2:00.</p>"
            f"{imgs}<h2>Is there a pattern?</h2><table><tr><th>Group</th><th>Question</th><th>n</th><th>Values "
            f"(mean ± SEM)</th><th>Test</th><th>p</th></tr>{rows}</table>"
            "<p>Paired and one-sample tests: t-test if the differences pass Shapiro-Wilk (p &gt; 0.05), else "
            "Wilcoxon signed-rank; between groups: Welch t-test or Mann-Whitney U the same way. Friedman: tadpoles "
            "with a known zone in all 15 minutes.</p>"
            + (f"<h2>Left out</h2><ul>{left}</ul>" if left else "")
            + "<p>Excel file in this folder: the curve (mean, SEM, n per minute), every tadpole's 15 minutes, the "
              "tests. Made by TADPro.</p>")
    css = ("body{font-family:Segoe UI,Arial,sans-serif;margin:24px auto;max-width:1000px;padding:0 16px;color:#222;"
           "line-height:1.45}img{max-width:100%;border:1px solid #eee}figure{margin:18px 0}figcaption{font-size:13px;"
           "color:#555}table{border-collapse:collapse;font-size:14px}td,th{padding:6px 10px;border-bottom:1px solid "
           "#eee;text-align:left;vertical-align:top}th{background:#f2f2f2}")
    out.write_text(tablekit.add(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{test} time course</title>"
                                f"<style>{css}</style></head><body>{body}</body></html>"), encoding="utf-8")


FOLDER = "Time course over the 15 minutes"


def make(test: str = "GvL", db_dir=None, log=print) -> Path:
    """Write the time-course report of one test into the database's reports folder; returns its page."""
    from . import refresh

    roi, _, roi_name = ROI[test]
    first, notes = trials(test, db_dir)
    pm, skipped = per_minute(test, first)
    if pm.empty:
        raise D.NoData(f"No {test} trial of the naturally mated or LabA IVF tadpoles has a frame table.")
    curve, tests = summarise(pm)
    base = (Path(db_dir) if db_dir else D.default_dir()) / D.REPORTS / D.TEST_FOLDERS.get(test, test) / FOLDER
    base.mkdir(parents=True, exist_ok=True)
    refresh.stamp(base, test, db_dir)
    figs = []
    for g, label, colour in GROUPS:
        if (pm["group"] == g).any():
            f = base / f"{test} time course - {label}.png"
            plot_group(pm, curve, g, label, colour, roi_name, f)
            figs.append((f, f"{label}: minute-by-minute time in the {roi_name}, each tadpole in gray"))
    f = base / f"{test} time course - both groups.png"
    plot_both(curve, roi_name, f)
    figs.append((f, "Both groups on one axis"))
    with pd.ExcelWriter(base / f"{test} time course.xlsx") as xw:
        curve.rename(columns={"video_time": "video time", "mean_pct": "mean (%)", "sem_pct": "SEM (%)"}).to_excel(
            xw, sheet_name="Curve (mean, SEM)", index=False)
        out = pm.copy()
        for c in [c for c in out.columns if c.startswith("min_") or c in ("PI", "first_5", "last_5")]:
            out[c] = 100 * out[c]
        out.rename(columns={**{f"min_{k}": f"minute {k} (%)" for k in range(1, N_MIN + 1)}, "PI": "PI (%)",
                            "first_5": "first 5 min (%)", "last_5": "last 5 min (%)",
                            "slope_pts_per_min": "slope (points per minute)"}).to_excel(
            xw, sheet_name="Each tadpole", index=False)
        tests.to_excel(xw, sheet_name="Tests", index=False)
        pd.DataFrame({"note": notes + skipped or ["none"]}).to_excel(xw, sheet_name="Left out", index=False)
        xlsx_style.tidy_book(xw.book)  # filters, frozen headings, number formats, meanings
    out = base / f"{test} time course.html"
    page(test, roi_name, pm, curve, tests, notes, skipped, figs, out)
    log(str(base))
    log(pm.groupby("group").size().to_string())
    for s in skipped:
        log(s)
    return out


def main():
    test = sys.argv[1] if len(sys.argv) > 1 else "GvL"
    make(test)
    D.reports_index()


if __name__ == "__main__":
    main()
