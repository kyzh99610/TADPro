"""Re-analyse every run folder in results\\ with the current code, as the app's "Measure again" does (the tracking is
not repeated): the lab protocol with the run's dish size, the decisions in times_to_check.xlsx, the run record, the
results database, then 'Results - start here.html'. The companion of reanalyse_all.ps1 (the experiment folders).

    uv run --project ..\\..\\tadpole_behavior python reanalyse_results.py [run folder name ...] [--only trial,trial]

--only: analyse just these trials in the run folders; their other trials keep their results (e.g. the
trials the video check of look-alikes changes).

Every trial page compares the tadpole with the control tadpoles in the database at the time of its
analysis, so after trials are added the pages are made again.
"""
import sys
from pathlib import Path

from tadpole_behavior import runs
from tadpole_behavior.database import add_results
from tadpole_behavior.gui import lab_protocol, last_run_note
from tadpole_behavior.pipeline import analyze_batch

sys.stdout.reconfigure(line_buffering=True)
RESULTS = Path(__file__).resolve().parents[2] / "results"
argv = sys.argv[1:]
trials_only = None
if "--only" in argv:
    k = argv.index("--only")
    trials_only = {t.strip() for t in argv[k + 1].split(",") if t.strip()}
    argv = argv[:k] + argv[k + 2:]
only = set(argv)
done, failed = [], []
for run in runs.list_runs(RESULTS):
    if only and run.name not in only:
        continue
    if not any((run / runs.TRACKING).glob("*.predictions.slp")):
        print(f"{run.name}: no tracking, skipped")
        continue
    info = runs.read_run_info(run)
    params = lab_protocol()
    try:
        params.arena_diameter_mm = float(info.get("dish_mm") or 138)
    except (TypeError, ValueError):
        params.arena_diameter_mm = 138.0
    sub = runs.TRIALS if (info or (run / runs.TRIALS).is_dir()) else None
    print(f"\n=== {run.name}", flush=True)
    try:
        s = analyze_batch([str(run / runs.TRACKING)], run, params, log=print, trial_subdir=sub, only=trials_only)
        if info:
            runs.write_run_info(run, {"last_run": last_run_note(s)})
        add_results(run, None, print, only=trials_only)  # with --only: just those trials' rows
        done.append(run.name)
    except Exception as e:  # noqa: BLE001 - the other runs go on
        failed.append(f"{run.name}: {type(e).__name__}: {e}")
        print("FAILED:", e)
runs.results_index(RESULTS)
print(f"\nre-analysed {len(done)} run folder(s); failed: {failed or 'none'}")
