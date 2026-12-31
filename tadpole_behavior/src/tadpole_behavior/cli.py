"""Command line interface: ``tadpole <command> ...``"""

from __future__ import annotations

import argparse
import sys
from importlib import resources
from pathlib import Path

import numpy as np


def _params(args):
    from .config import AnalysisParams

    p = AnalysisParams.load(getattr(args, "config", None))
    if getattr(args, "diameter_mm", None):
        p.arena_diameter_mm = args.diameter_mm
    if getattr(args, "fps", None):
        p.fps = args.fps
    return p


PRESETS = {"quadrant15": "presets/quadrant_roi_15min.yaml"}


def cmd_init_config(args):
    rel = PRESETS[args.preset] if args.preset else "default_config.yaml"
    text = resources.files("tadpole_behavior").joinpath(rel).read_text(encoding="utf-8")
    out = Path(args.path)
    if out.exists() and not args.force:
        sys.exit(f"{out} exists (use --force to overwrite)")
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {out}")


def _interactive_layout(bg, diameter_mm):
    import matplotlib.pyplot as plt

    from .arena import Arena, auto_zones, fit_circle

    plt.switch_backend("TkAgg")
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(bg[..., ::-1])
    ax.set_title("Click 3+ points on the INNER wall of the dish, then press Enter")
    pts = np.asarray(plt.ginput(n=-1, timeout=0))
    if len(pts) < 3:
        sys.exit("Need at least 3 points.")
    cx, cy, r = fit_circle(pts)
    arena = Arena(cx, cy, r, diameter_mm)
    ax.add_patch(plt.Circle((cx, cy), r, fill=False, ec="r", lw=2))
    ax.set_title("Zones: click 2 points on a straight boundary, OR the corners around the ROI\n"
                 "(click past the dish wall where the ROI reaches it). Enter = done; Enter alone = auto")
    fig.canvas.draw()
    clicks = np.asarray(plt.ginput(n=-1, timeout=0))
    plt.close(fig)
    if len(clicks) < 2:
        return auto_zones(bg, arena)
    from .arena import layout_from_clicks

    return layout_from_clicks(bg, arena, clicks)


def cmd_arena(args):
    from .arena import (ArenaLayout, auto_zones, compute_background, detect_arena, detect_layout, render_layout,
                        write_image)

    video = Path(args.video)
    stem = video.stem
    out = Path(args.output) if args.output else video.with_name(f"{stem}.arena.yaml")
    bg = compute_background(video, n_samples=args.samples)
    write_image(out.with_name(f"{stem}.background.png"), bg)
    if args.interactive:
        layout = _interactive_layout(bg, args.diameter_mm)
    else:
        if args.arena_from:  # dish circle from a well-lit video/layout of the same session
            arena = ArenaLayout.load(args.arena_from).arena
            if args.diameter_mm:
                arena.diameter_mm = args.diameter_mm
            layout = auto_zones(bg, arena) if not args.no_zones else ArenaLayout(arena)
        elif args.no_zones:
            layout = ArenaLayout(detect_arena(bg, args.diameter_mm))
        else:  # checked: an implausible dish (ROI far from a quarter) is refitted (arena.detect_layout)
            layout = detect_layout(bg, args.diameter_mm, **({"roi_frac": None} if args.no_check else {}))
    layout.save(out)
    png = out.with_suffix(".png")
    render_layout(bg, layout, png)
    print(f"Arena: center=({layout.arena.cx:.1f}, {layout.arena.cy:.1f}) r={layout.arena.r:.1f}px")
    print(f"Zones: {layout.zone_names or 'none'}  {layout.notes}")
    print(f"Saved {out} and preview {png} -- open the preview to confirm.")


def cmd_analyze(args):
    from .pipeline import analyze_trial, trial_name

    params = _params(args)
    name = args.name or trial_name(args.predictions)
    out = Path(args.output) if args.output else Path(args.predictions).parent / f"{name}_analysis"
    res = analyze_trial(args.predictions, video=args.video, layout=args.layout, params=params,
                        out_dir=out, name=name, video_dir=args.video_dir, make_plots=not args.no_plots,
                        arena_from=args.arena_from)
    _print_key_metrics(res.metrics)
    for w in res.warnings:
        print(f"! {w}")
    print(f"Report: {out / (name + '.report.html')}")


def cmd_batch(args):
    from .pipeline import analyze_batch

    summary = analyze_batch(args.inputs, args.output, _params(args), layouts_dir=args.layouts_dir,  # noqa
                            layout=args.layout, video_dir=args.video_dir, metadata_csv=args.metadata,
                            make_plots=not args.no_plots, arena_from=args.arena_from,
                            only={t.strip() for t in args.only.split(",") if t.strip()} if args.only else None)
    if len(summary) and summary.attrs.get("n_analysed") == 0:
        print(f"Nothing analyzed: the earlier results in {args.output} stay as they are")
        return
    ok = (summary["status"] == "ok").sum() if len(summary) else 0
    print(f"{ok}/{len(summary)} trials analyzed -> {Path(args.output) / 'summary.csv'}")


def cmd_compare(args):
    from .compare_groups import group_columns, load_summary, write_comparison

    if not args.group:
        summary, _ = load_summary(args.results, args.sheet)
        print("Columns that look like groups:", ", ".join(group_columns(summary)) or "none (fill in a trial sheet)")
        return
    p = write_comparison(args.results, args.group, args.pair, args.sheet, args.output)
    print(f"Group comparison: {p}")


def cmd_plain_report(args):
    from .plain_report import write_plain_report

    labels = args.labels.split(",") if args.labels else None
    page = write_plain_report(args.results, args.trials or None, labels, args.label_column, args.output, args.title)
    print(f"Plain-language report: {page}")


def cmd_backup(args):
    """Back up the project folder (results, database, experiments, models, git history) to another drive."""
    import time

    from .backup import backup

    said = [0.0]

    def report(status=None, fraction=None, left=None, **_):
        now = time.monotonic()
        if status and now - said[0] > 5:
            said[0] = now
            print(f"{100 * (fraction or 0):3.0f} %  {status}" + (f"  {left}" if left else ""), flush=True)

    try:
        done = backup(args.to, report=report)
    except (OSError, RuntimeError) as e:
        sys.exit(str(e))
    if done.damaged:
        sys.exit(1)


def cmd_join(args):
    """Join a recording's pieces (GoPro chapters) into one named file per trial (joining.py)."""
    from .joining import filmed_at, find_recordings, join, numbered_names, whiteboard_sheet

    recs = find_recordings(args.folder)
    if not recs:
        sys.exit(f"No recording with 2 or more pieces in {args.folder}")
    names = (numbered_names(recs, args.pattern, args.first, args.skip or []) if args.pattern
             else [r.key for r in recs])
    out = Path(args.output) if args.output else None
    for r, n in zip(recs, names):
        when, note = filmed_at(r, n, Path(args.folder).name)
        day = f"{when:%b %d, %Y %H:%M}" if when else "?"
        print(f"{r.key}: {len(r.parts)} pieces, {r.duration / 60:.1f} min, {r.size / 1e9:.1f} GB, filmed {day} "
              f"-> {n}.mp4" + (f"  ({note})" if note else ""))
    if args.sheet:
        if out is None:
            sys.exit("give -o OUTPUT_FOLDER for the whiteboard picture")
        print("whiteboards:", whiteboard_sheet(recs, out / "whiteboards.jpg", names))
    if args.dry_run:
        return
    if out is None:
        sys.exit("give -o OUTPUT_FOLDER to join (the pieces' own folder is never written to by default)")
    for r, n in zip(recs, names):
        target = out / f"{n}.mp4"
        if target.exists():
            print(f"exists, left as it is: {target}")
            continue
        print(f"joined: {join(r, target, log=lambda s: print('  checked: ' + s))}")


def cmd_demo(args):
    from .arena import auto_zones, detect_arena, render_layout
    from .config import AnalysisParams
    from .pipeline import analyze_pose
    from .synthetic import simulate

    trial = simulate(duration_s=args.duration, assay=args.assay, seed=args.seed, roi=args.roi)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    arena = detect_arena(trial.background, trial.arena.diameter_mm)
    layout = auto_zones(trial.background, arena)
    render_layout(trial.background, layout, out / "demo.arena.png")
    params = AnalysisParams(arena_diameter_mm=trial.arena.diameter_mm)
    res = analyze_pose(trial.pose, layout, params, "demo", out, trial.background,
                       metadata={"assay": args.assay, "data": "synthetic"})
    _print_key_metrics(res.metrics)
    print(f"Report: {out / 'demo.report.html'}")


def cmd_gui(args):
    from .gui import main as gui_main

    gui_main((["--classic"] if args.classic else []) + (["--expert"] if args.expert else []))


def cmd_train(args):
    from .sleap_ops import run_job, train_job

    job = train_job(args.labels, args.name, args.max_epochs, tune=not args.no_tune, init_from=args.init_from)
    sys.exit(0 if run_job(job, print) else 1)


def cmd_track(args):
    from .sleap_ops import AUTO_MODEL, run_job, track_job

    model = AUTO_MODEL if args.model.lower() == "auto" else args.model
    job, out = track_job(args.videos, model, args.output, skip_existing=not args.redo, log=print)
    ok = run_job(job, print)
    print(f"Predictions in {out}")
    sys.exit(0 if ok else 1)


def cmd_model(args):
    from . import models
    from .sleap_ops import list_models, model_per_test, recommended_model, retired_models

    if args.action == "list":
        rec = recommended_model()
        per = model_per_test()
        retired = retired_models()
        tests = {"light_dark": "light/dark", "green_light": "green/light"}
        for m in list_models():
            tags = (["recommended"] if m == rec else []) + [f"{tests.get(t, t)} test" for t, n in per.items() if n == m] \
                + (["retired: not offered in the app"] if m in retired else [])
            print(f"  {m}{'   (' + ', '.join(tags) + ')' if tags else ''}")
        if not list_models():
            print("No trained model installed. Import one: tadpole model import <file>.model.zip --recommend")
    elif args.action == "export":
        name = args.target or recommended_model()
        if not name:
            sys.exit("No model to export.")
        print(f"Wrote {models.export_model(name, args.output, args.note or '')}")
    else:
        if not args.target:
            sys.exit("Give the .model.zip file to import.")
        name = models.import_model(args.target, recommend=args.recommend, force=args.force)
        print(f"Installed model '{name}'" + (" and made it the default" if args.recommend else ""))


DB_USES = {  # the arguments each 'db' action reads (besides --db); others are named as ignored
    "add": {"folders"}, "list": {"test"}, "export": {"output"}, "social": {"test"}, "ivf": {"test"},
    "compare": {"test", "factor", "pair"}, "factors": {"test"}, "drug": {"test", "factor"}, "age": {"test"},
    "repeat": {"test", "factor"}, "profiles": {"test"},
}
DB_ARGS = (("folders", "folders"), ("test", "--test"), ("factor", "--factor"), ("pair", "--pair"),
           ("output", "-o/--output"))


def _report(db, make, *args, **kw):
    """One report, as the app makes it: the earlier copy comes back when it cannot be made, your notes are on the
    page, and refresh knows which files are TADPro's."""
    from . import refresh
    from .app_core import notes_on_page

    with refresh.replacing(db):
        page = make(*args, **kw)
    notes_on_page(page, db)
    refresh.sign(Path(page).parent)
    return page


def cmd_db(args):
    """The results database (database.py): add results folders, list, export, reports."""
    from . import database as D
    from .runs import is_results_folder, list_runs

    ignored = [flag for name, flag in DB_ARGS if getattr(args, name, None) and name not in DB_USES[args.action]]
    if ignored:
        print(f"Note: {', '.join(ignored)} not used by 'db {args.action}': ignored.", file=sys.stderr)
    db = args.db or None
    if args.action == "add":
        if not args.folders:
            args.db_parser.error("db add needs one or more results folders (or folders of run folders)")
        failed = []
        for f in args.folders:
            f = Path(f)
            for r in ([f] if is_results_folder(f) else list_runs(f)) or [f]:
                try:
                    D.add_results(r, db)
                except Exception as e:  # noqa: BLE001 - one bad folder does not stop the others
                    failed.append(r)
                    print(f"! Not added: {r} ({e})", file=sys.stderr)
        if failed:
            sys.exit(f"{len(failed)} folder{'s' * (len(failed) != 1)} could not be added; the others were.")
    elif args.action == "list":
        df, names = D.table(db, args.test)
        cols = [c for c in ["trial", "test", "roi_frac_time", "roi_n_visits", "roi_mean_visit_s"] + names if c in df]
        print(df[cols].to_string(index=False) if len(df) else "The database is empty.")
    elif args.action == "export":
        print(f"Written {D.export_table(args.output or 'tadpole_results.xlsx', db)}")
    elif args.action in ("social", "ivf"):
        page = _report(db, D.standard_report, "social" if args.action == "social" else "mating", args.test or "LvD", db)
        print(f"Report: {page}")
    elif args.action == "profiles":
        from .prefprofile import profiles_report

        for t in ([args.test] if args.test else [x for x in D.tests_in(db) if x in ("LvD", "GvL")]):
            try:
                print("Report:", _report(db, profiles_report, t, db))
            except ValueError as e:
                print(f"{t}: {e}")
    elif args.action == "repeat":
        for t in ([args.test] if args.test else D.tests_in(db)):
            try:
                print("Report:", _report(db, D.repeat_report, t, db, by=args.factor or "social_group"))
            except ValueError as e:
                print(f"{t}: {e}")
    elif args.action == "age":
        print(f"Report: {_report(db, D.age_report, args.test or 'LvD', db)}")
    elif args.action == "drug":
        for drug in ([args.factor] if args.factor else D.DRUGS):
            for mating in D.DRUG_MATINGS:  # naturally mated and IVF pairs: two reports, never mixed
                try:
                    print(f"Report: {_report(db, D.drug_report, drug, args.test or 'LvD', db, mating=mating)}")
                except ValueError as e:
                    print(f"{drug} ({mating}): no report ({e})", file=sys.stderr)
    elif args.action == "compare":
        if not args.factor:
            raise SystemExit("--factor is needed (e.g. --factor housing)")
        print(f"Report: {_report(db, D.compare_report, args.test or 'LvD', args.factor, args.pair, db)}")
    elif args.action == "factors":
        print(f"Report: {_report(db, D.factors_report, args.test or 'LvD', db)}")
    elif args.action == "reports":
        from . import refresh

        for s in refresh.status(db):
            made = f"{s['made']:%b %d, %Y %H:%M}" if s["made"] else "?"
            print(f"{s['state']:8s} {made:20s} {s['test']} {s['name']}")
        print(refresh.summary(db)["message"])
    elif args.action == "remake-reports":
        from . import refresh

        made, failed = refresh.remake_all(db, print)
        print(f"{len(made)} report{'s' * (len(made) != 1)} made; not made: {'; '.join(failed) or 'none'}")
        print("All reports:", D.reports_index(db))
    if args.action in ("social", "ivf", "drug", "age", "compare", "factors", "repeat", "profiles"):
        print("All reports:", D.reports_index(db))


def cmd_doctor(args):
    """What is installed on this computer (the app's Home page, as text)."""
    from .sleap_ops import check_environment

    rows = check_environment()
    for item, ok, detail in rows:
        print(f"  [{'ok' if ok else '--'}] {item}: {detail}")
    need = [r for r in rows if not r[1] and "optional" not in r[0]]
    print("\nReady." if not need else "\nMissing: " + "; ".join(r[0] for r in need) + " (see setup.ps1 / README).")
    sys.exit(0 if not need else 1)


def _print_key_metrics(m: dict):
    keys = ["preference_pair", "preference_index", "preference_index_raw", "frac_time_edge", "total_distance_mm", "n_swim_starts",
            "swim_starts_per_min", "frac_time_stalled", "turn_laterality_index", "qc_frac_frames_tracked"]
    for k in keys:
        if k in m:
            v = m[k]
            print(f"  {k:28s} {v:.3f}" if isinstance(v, float) else f"  {k:28s} {v}")


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(prog="tadpole", description="Tadpole behavior analysis from SLEAP tracking")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init-config", help="write an editable analysis settings file")
    p.add_argument("path", nargs="?", default="analysis_config.yaml")
    p.add_argument("--preset", choices=sorted(PRESETS), help="quadrant15 = 25%% quadrant ROI, 1+15 min protocol")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_init_config)

    p = sub.add_parser("arena", help="detect the dish and stimulus zones in a video")
    p.add_argument("video")
    p.add_argument("-o", "--output", help="layout YAML (default: <video>.arena.yaml)")
    p.add_argument("--diameter-mm", type=float)
    p.add_argument("--interactive", action="store_true", help="click the wall / boundary yourself")
    p.add_argument("--no-zones", action="store_true")
    p.add_argument("--no-check", action="store_true",
                   help="do not check the detected dish (normally a dish whose ROI is far from a quarter of the dish "
                        "is refitted to the inner wall); use for stimuli that are not a quarter")
    p.add_argument("--arena-from", help="reuse the dish circle from this layout YAML (e.g. from a "
                   "white-screen video of the same session); only zones are detected")
    p.add_argument("--samples", type=int, default=60, help="frames used for the background")
    p.set_defaults(func=cmd_arena)

    def common(p):
        p.add_argument("-c", "--config", help="analysis settings YAML")
        p.add_argument("--layout", help="arena layout YAML (otherwise auto-detected)")
        p.add_argument("--arena-from", help="layout YAML whose dish circle is reused; zones auto-detected")
        p.add_argument("--video-dir", help="where to look for videos if paths in the .slp are stale")
        p.add_argument("--diameter-mm", type=float)
        p.add_argument("--fps", type=float)
        p.add_argument("--no-plots", action="store_true")

    p = sub.add_parser("analyze", help="analyze one predictions file (.slp or .analysis.h5)")
    p.add_argument("predictions")
    p.add_argument("--video")
    p.add_argument("--name")
    p.add_argument("-o", "--output")
    common(p)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("batch", help="analyze many predictions files")
    p.add_argument("inputs", nargs="+", help="folders and/or glob patterns")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--layouts-dir")
    p.add_argument("--metadata", help="CSV: first column = trial name, other columns = conditions")
    p.add_argument("--only", help="comma-separated trial names: analyze just these; the other trials keep their "
                                  "earlier results in the output folder")
    common(p)
    p.set_defaults(func=cmd_batch)

    p = sub.add_parser("compare", help="compare groups of trials (e.g. conditions) on the key measures")
    p.add_argument("results", help="results folder (with summary.csv) or a summary.csv")
    p.add_argument("--group", help="column with the group of each trial (leave out to list candidates)")
    p.add_argument("--pair", help="column with the animal ID, for the same animals in 2 groups (pre/post)")
    p.add_argument("--sheet", help="trial sheet CSV to add the group column from (first column = trial)")
    p.add_argument("-o", "--output", help="folder for group_comparison_*.html/.xlsx (default: the results folder)")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("plain-report", help="plain-language figures (heat maps, swimming, ROI vs control quarters) "
                       "for up to 8 tadpoles")
    p.add_argument("results", help="results folder (with summary.csv and one folder per trial)")
    p.add_argument("--trials", nargs="*", help="trial names (default: all, if 8 or fewer)")
    p.add_argument("--label-column", default="tadpole", help="trial-sheet column used to name the tadpoles")
    p.add_argument("--labels", help="comma-separated names instead, in the order of --trials")
    p.add_argument("-o", "--output", help="sub-folder name for the report (default: report_<names>)")
    p.add_argument("--title")
    p.set_defaults(func=cmd_plain_report)

    p = sub.add_parser("gui", help="open the TADPro desktop app")
    p.add_argument("--classic", action="store_true", help="the classic (Tkinter) window instead of the new one")
    p.add_argument("--expert", action="store_true", help="classic window: show the expert tabs (label ... analyze)")
    p.set_defaults(func=cmd_gui)

    p = sub.add_parser("train", help="train a SLEAP top-down model with the tadpole settings")
    p.add_argument("labels", help="SLEAP labels project (.slp)")
    p.add_argument("--name", required=True, help="model name: one above the highest used (tadpole_v12 after tadpole_v11; the app fills it in)")
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--no-tune", action="store_true", help="use SLEAP's plain auto-config")
    p.add_argument("--init-from", default=None, metavar="MODEL",
                   help="start from this earlier model's weights (fine-tuning, much faster)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("track", help="track one tadpole per video with a trained model (two detections per frame are "
                                     "kept; the analysis uses the second only where the first sits on a mark)")
    p.add_argument("videos", help="video file or folder")
    p.add_argument("--model", default="auto", help="model name, or auto (default): the best model for each video's test, from tracking/runs/recommended_model.txt")
    p.add_argument("-o", "--output", help="predictions folder (default: <project>/results/<videos folder name>/tracking)")
    p.add_argument("--redo", action="store_true", help="re-track videos that already have predictions")
    p.set_defaults(func=cmd_track)

    p = sub.add_parser("model", help="list, export or import trained tracking models (to share them)")
    p.add_argument("action", choices=["list", "export", "import"])
    p.add_argument("target", nargs="?", help="export: model name (default: the default model; export each test's model, e.g. tadpole_v10, by name); import: .model.zip")
    p.add_argument("-o", "--output", help="export: file to write (default: <name>.model.zip here)")
    p.add_argument("--note", help="export: a note stored in the file (e.g. how it was validated)")
    p.add_argument("--recommend", action="store_true", help="import: make it the default model")
    p.add_argument("--force", action="store_true", help="import: replace a model of the same name")
    p.set_defaults(func=cmd_model)

    p = sub.add_parser("db", help="the results database: add results folders, list, export to Excel, reports")
    p.add_argument("action", choices=["add", "list", "export", "social", "ivf", "drug", "age", "compare", "factors",
                                      "repeat", "profiles", "reports", "remake-reports"],
                   help="add = add results folders (or folders of run folders); social = single vs sparse vs dense; "
                        "ivf = IVF vs naturally mated; compare = groups of any factor; factors = what goes with "
                        "the preference; reports = which reports are up to date; remake-reports = make every "
                        "standing report again from the database as it is now")
    p.add_argument("folders", nargs="*", help="for add: results folders")
    p.add_argument("--db", help="database folder (default: the project's 'database' folder)")
    p.add_argument("--test", choices=["LvD", "GvL", "Other"], help="light/dark (LvD) or green/light (GvL)")
    p.add_argument("--factor", help="for compare: the factor whose groups are compared, e.g. housing")
    p.add_argument("--pair", help="for compare: the factor naming the same tadpoles in 2 groups, e.g. tadpole")
    p.add_argument("-o", "--output", help="for export: the Excel file")
    p.set_defaults(func=cmd_db, db_parser=p)

    p = sub.add_parser("join", help="join a recording's pieces (GoPro chapters) into one named file per trial")
    p.add_argument("folder", help="the folder with the pieces")
    p.add_argument("--pattern", help="trial name with {n} for the tadpole number, e.g. NM_{n}_LvD_11-24-24")
    p.add_argument("--first", type=int, default=1, help="tadpole number of the first recording filmed")
    p.add_argument("--skip", type=int, nargs="*", help="tadpole numbers with no recording here (e.g. 503)")
    p.add_argument("-o", "--output", help="folder for the joined files (required to join)")
    p.add_argument("--sheet", action="store_true", help="write whiteboards.jpg (first seconds of each recording)")
    p.add_argument("--dry-run", action="store_true", help="only list the recordings and their names")
    p.set_defaults(func=cmd_join)

    p = sub.add_parser("backup", help="back up results, database, experiments, models and git history to another "
                                      "drive (only new or changed files; nothing deleted there)")
    p.add_argument("--to", help="the backup folder (default: backup_target.txt in the project folder, else "
                                "D:\\TADPro backup)")
    p.set_defaults(func=cmd_backup)

    p = sub.add_parser("doctor", help="check this computer: SLEAP, GPU, models, ffmpeg")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("demo", help="run the full analysis on a synthetic tadpole")
    p.add_argument("-o", "--output", default="demo_output")
    p.add_argument("--assay", choices=["light_dark", "green_light"], default="light_dark")
    p.add_argument("--roi", choices=["quadrant", "segment", "square", "half"], default="quadrant",
                   help="stimulus geometry (25%% ROI shapes, or half/half)")
    p.add_argument("--duration", type=float, default=300)
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_demo)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
