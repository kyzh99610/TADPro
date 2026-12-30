"""The app's "Analyse videos" from the command line: track a folder of videos with the model of each video's test,
measure them with the lab protocol (video 1:00-16:00, 138 mm dish), write the run folder in results\\ (one per test),
add the trials to the results database and update 'Results - start here.html'. Uses the app's own functions, so
the result is the same as clicking the button; it can run on its own process (e.g. overnight, or started from
another program) and is safe to start again (tracked videos are skipped).

    uv run --project ..\\..\\tadpole_behavior python analyse_videos.py "<folder with the joined videos>"
"""
import sys
import threading
from pathlib import Path

from tadpole_behavior import runs
from tadpole_behavior import sleap_ops as ops
from tadpole_behavior.assays import ASSAYS
from tadpole_behavior.database import add_results
from tadpole_behavior.gui import lab_protocol, last_run_note
from tadpole_behavior.pipeline import analyze_batch
from tadpole_behavior.sleap_ops import list_videos

sys.stdout.reconfigure(line_buffering=True)
src = Path(sys.argv[1])
dest = ops.default_destination()
vids = list_videos(src)
if not vids:
    sys.exit(f"No videos in {src}")
label = runs.label_for(src)
tests = ops.video_tests(vids, print)
groups: dict[str, list[Path]] = {}
key_of: dict[str, str | None] = {}
for v in vids:
    t = tests.get(v)
    short = ASSAYS[t].short if t in ASSAYS else "Other"
    groups.setdefault(short, []).append(v)
    key_of[short] = t
params = lab_protocol()
params.arena_diameter_mm = 138.0
for short, gv in groups.items():
    run = runs.run_folder_for(dest, short, label, src, videos=gv)
    tdir = run / runs.TRACKING
    tdir.mkdir(parents=True, exist_ok=True)
    runs.write_run_info(run, {"test": short, "source": str(src)})
    for v in gv:
        runs.take_over(v, run, dest, [], print)
    runs.add_fingerprints(run, gv)
    print(f"\n=== {run.name}: {len(gv)} video(s), {short}", flush=True)
    job, _ = ops.track_job(gv, ops.AUTO_MODEL, tdir, skip_existing=True, log=print)
    ok = ops.run_job(job, print, threading.Event())
    for v in gv:
        pred = tdir / f"{v.stem}.predictions.slp"
        if pred.exists() and not Path(str(pred) + runs.SOURCE_SUFFIX).exists():
            runs.record_source(pred, v)
    if not ok:
        sys.exit(f"Tracking stopped or failed for {run.name}; finished videos are kept. Start again to go on.")
    summary = analyze_batch([str(tdir)], run, params, log=print, trial_subdir=runs.TRIALS)
    model = ops.recommended_model(key_of[short]) if key_of[short] else ops.AUTO_MODEL
    runs.write_run_info(run, {"test": short, "test_name": ASSAYS[key_of[short]].name if key_of[short] in ASSAYS
                              else "not recognised", "source": str(src), "videos": [str(v) for v in gv],
                              "model": f"{model} (automatic: the model for this test)",
                              "settings": "lab protocol (video 1:00 to 16:00)", "dish_mm": 138.0,
                              "last_run": last_run_note(summary)})
    add_results(run, None, print)
runs.results_index(dest)
print("DONE")
