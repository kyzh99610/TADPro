"""TADPro desktop app (Tkinter).

Everyday tabs: Home, Analyze videos (videos in, a run folder of results out), Results database (every
analysed trial, factors, group comparisons). Expert tabs, shown on request: label -> train -> track ->
arena -> analyze.

Start with `tadpole gui`, the `tadpole-gui` executable, or "TADPro.exe" in the
project folder. All help text lives in gui_help.py.
"""

from __future__ import annotations

import base64
import csv
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from . import app_core as core
from . import gui_help as H
from . import runs
from . import sleap_ops as ops
from .hidden import hide_consoles
from .app_core import (SETTINGS_FILE, UserError, add_to_database, default_model_choice, is_tracking_step,  # noqa: F401
                       lab_protocol, last_run_note, load_settings, missing_path_message, model_options, not_started,
                       save_setting, sort_table_rows, table_sort_key)

PAD = {"padx": 6, "pady": 4}


# ============================================================================ helpers
def open_path(p: str | Path) -> None:
    try:
        core.open_path(p)
    except FileNotFoundError:
        messagebox.showwarning("Not found", f"Does not exist (yet):\n{p}")


class Tooltip:
    """Help text that appears when the mouse rests on a widget."""

    def __init__(self, widget: tk.Widget, text: str, delay_ms: int = 450):
        self.widget, self.text, self.delay = widget, text, delay_ms
        self.tip: tk.Toplevel | None = None
        self.after_id = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _e=None):
        self._hide()
        self.after_id = self.widget.after(self.delay, self._show)

    def _show(self):
        x = self.widget.winfo_rootx() + 16
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, justify="left", wraplength=420, bg="#FFFBE6", relief="solid",
                 borderwidth=1, font=("Segoe UI", 9), padx=8, pady=6).pack()

    def _hide(self, _e=None):
        if self.after_id:
            self.widget.after_cancel(self.after_id)
            self.after_id = None
        if self.tip:
            self.tip.destroy()
            self.tip = None


def open_review(master, out_dir: Path, on_apply=None):
    """The 'Check unsure times' window for a results folder."""
    from .review import REVIEW_FILE
    from .review_gui import ReviewWindow

    if not (Path(out_dir) / REVIEW_FILE).exists():
        messagebox.showinfo("Nothing to check", f"There is no list of unsure times ({REVIEW_FILE}) in\n{out_dir}\n\n"
                            "Run the analysis first. If it has run, the computer was sure about every trial.")
        return None
    return ReviewWindow(master, out_dir, on_apply)


def compare_dialog(master, out_dir: Path, sheet: str | None = None):
    """'Compare groups': pick the group column (from the trial sheet), optionally the animal ID
    for before/after designs; writes and opens group_comparison_<column>.html."""
    from .compare_groups import group_columns, load_summary, write_comparison

    out_dir = Path(out_dir)
    if not (out_dir / "summary.csv").exists():
        messagebox.showinfo("No results yet", f"No results (summary.csv) in\n{out_dir}\n\nRun the analysis first.")
        return None
    try:
        summary, _ = load_summary(out_dir, sheet or None)
    except Exception as e:  # noqa: BLE001
        messagebox.showerror("Cannot read the results", str(e))
        return None
    cands = group_columns(summary)
    win = tk.Toplevel(master)
    win.title("Compare groups")
    win.transient(master)
    frm = ttk.Frame(win, padding=12)
    frm.pack(fill="both", expand=True)
    ttk.Label(frm, text="Compare groups of trials", style="H.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
    ttk.Label(frm, wraplength=520, justify="left", text=(
        "Which column says what group each trial belongs to (e.g. condition)? The columns come from your trial "
        "sheet. Every key measure is compared between the groups, with plots and a sentence each.")).grid(
        row=1, column=0, columnspan=2, sticky="w", pady=(2, 8))
    group = tk.StringVar(value=cands[0] if cands else "")
    pair = tk.StringVar(value="")
    ttk.Label(frm, text="Group column").grid(row=2, column=0, sticky="w", **PAD)
    gb = ttk.Combobox(frm, textvariable=group, values=cands, width=30)
    gb.grid(row=2, column=1, sticky="w", **PAD)
    Tooltip(gb, H.FIELDS["cmp_group"])
    ttk.Label(frm, text="Same animals? Animal ID column").grid(row=3, column=0, sticky="w", **PAD)
    others = [""] + [c for c in summary.columns if c not in ("status",) and summary[c].dtype == object][:40]
    pb = ttk.Combobox(frm, textvariable=pair, values=others, width=30)
    pb.grid(row=3, column=1, sticky="w", **PAD)
    Tooltip(pb, H.FIELDS["cmp_pair"])
    if not cands:
        ttk.Label(frm, foreground="#B00020", wraplength=520, justify="left", text=(
            "No group column found. Fill in a trial sheet (Analyze tab: 'Create trial sheet...'), choose it as the "
            "trial sheet and run the analysis again - or type a column name above.")).grid(
            row=4, column=0, columnspan=2, sticky="w", pady=4)

    def run():
        g = group.get().strip()
        if not g:
            messagebox.showerror("Group column", "Choose the column with the groups.", parent=win)
            return
        win.configure(cursor="watch")
        win.update()
        try:
            p = write_comparison(out_dir, g, pair.get().strip() or None, sheet or None)
        except Exception as e:  # noqa: BLE001
            win.configure(cursor="")
            messagebox.showerror("Could not compare", str(e), parent=win)
            return
        win.destroy()
        open_path(p)

    ttk.Button(frm, text="Compare", style="Big.TButton", command=run).grid(row=5, column=1, sticky="e", pady=8)
    return win


def plain_report_dialog(master, out_dir: Path):
    """'Plain report': pick up to 8 trials; writes heat maps, swimming and ROI-vs-control figures
    with plain axes into a sub-folder of the results and opens its summary page."""
    import pandas as pd

    from .plain_report import MAX_TADPOLES, write_plain_report

    out_dir = Path(out_dir)
    if not (out_dir / "summary.csv").exists():
        messagebox.showinfo("No results yet", f"No results (summary.csv) in\n{out_dir}\n\nRun the analysis first.")
        return None
    summ = pd.read_csv(out_dir / "summary.csv")
    if "status" in summ:
        summ = summ[summ["status"].astype(str) == "ok"]
    trials = summ["trial"].astype(str).tolist()
    if not trials:
        messagebox.showinfo("No results yet", "No trial was analyzed successfully in this folder.")
        return None
    text_cols = [c for c in summ.columns if summ[c].dtype == object and c not in ("status", "trial")][:30]
    lab_default = "tadpole" if "tadpole" in summ.columns else ""
    win = tk.Toplevel(master)
    win.title("Plain report")
    win.transient(master)
    frm = ttk.Frame(win, padding=12)
    frm.pack(fill="both", expand=True)
    ttk.Label(frm, text="Plain-language report for a few tadpoles", style="H.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
    ttk.Label(frm, wraplength=560, justify="left", text=(
        f"Choose up to {MAX_TADPOLES} trials (Ctrl+click for several). You get heat maps, swim paths, time in the ROI "
        "minute by minute, swimming measures, and how the preference showed in swimming (the ROI quarter against "
        "the three other quarters), all with axes in cm, mm per second and minutes.")).grid(
        row=1, column=0, columnspan=2, sticky="w", pady=(2, 8))
    lb = tk.Listbox(frm, selectmode="extended", height=min(14, max(4, len(trials))), width=46, exportselection=False)
    labcol = summ.set_index(summ["trial"].astype(str))
    for t in trials:
        extra = f"  (tadpole {labcol.at[t, 'tadpole']})" if "tadpole" in labcol and pd.notna(labcol.at[t, "tadpole"]) else ""
        lb.insert("end", t + extra)
    if len(trials) <= MAX_TADPOLES:
        lb.select_set(0, "end")
    lb.grid(row=2, column=0, columnspan=2, sticky="we", **PAD)
    ttk.Label(frm, text="Name the tadpoles by column").grid(row=3, column=0, sticky="w", **PAD)
    lab = tk.StringVar(value=lab_default)
    cb = ttk.Combobox(frm, textvariable=lab, values=[""] + text_cols + (["tadpole"] if "tadpole" in summ.columns else []), width=24)
    cb.grid(row=3, column=1, sticky="w", **PAD)
    Tooltip(cb, H.FIELDS["plain_label"])

    def run():
        sel = [trials[i] for i in lb.curselection()]
        if not sel:
            messagebox.showerror("Choose trials", "Select at least one trial.", parent=win)
            return
        if len(sel) > MAX_TADPOLES:
            messagebox.showerror("Too many", f"Choose at most {MAX_TADPOLES} trials (for whole groups use 'Compare groups').",
                                 parent=win)
            return
        win.configure(cursor="watch")
        win.update()
        try:
            page = write_plain_report(out_dir, sel, label_column=lab.get().strip() or "trial")
            core.notes_on_page(page)
        except Exception as e:  # noqa: BLE001
            win.configure(cursor="")
            messagebox.showerror("Could not make the report", str(e), parent=win)
            return
        win.destroy()
        open_path(page)

    ttk.Button(frm, text="Make report", style="Big.TButton", command=run).grid(row=4, column=1, sticky="e", pady=8)
    return win


class LogBox(ScrolledText):
    def __init__(self, master, height=12):
        super().__init__(master, height=height, wrap="word", font=("Consolas", 9), bg="#111418", fg="#D8DEE9",
                         insertbackground="white", state="disabled")
        self.tag_configure("err", foreground="#FF6B6B")
        self.tag_configure("ok", foreground="#7FD17F")
        self.tag_configure("head", foreground="#7FB8FF", font=("Consolas", 9, "bold"))

    def append(self, text: str):
        tag = None
        low = text.lower()
        if "error" in low or "traceback" in low or "failed" in low:
            tag = "err"
        elif text.startswith("\n===") or text.startswith("==="):
            tag = "head"
        elif "finished" in low or text.startswith("[") and "] ok" in text:
            tag = "ok"
        self.configure(state="normal")
        self.insert("end", text + "\n", tag)
        # keep the widget responsive on very long runs
        if int(self.index("end-1c").split(".")[0]) > 6000:
            self.delete("1.0", "1000.0")
        self.see("end")
        self.configure(state="disabled")

    def clear(self):
        self.configure(state="normal")
        self.delete("1.0", "end")
        self.configure(state="disabled")


def help_panel(master, text: str) -> ScrolledText:
    """Read-only help text. List items get hanging indents; ALL-CAPS lines are headings."""
    import tkinter.font as tkfont

    font = ("Segoe UI", 10)
    box = ScrolledText(master, wrap="word", font=font, bg="#F7F9FC", relief="flat", padx=10, pady=8)
    cw = tkfont.Font(font=font).measure("0")
    box.tag_configure("heading", font=("Segoe UI", 10, "bold"), foreground="#1F4E79", spacing1=4)
    for line in text.split("\n"):
        m = H._LIST.match(line)
        stripped = line.strip()
        if m:
            lead = len(m.group(1))
            tag = f"li{lead}"
            box.tag_configure(tag, lmargin1=lead * cw, lmargin2=(lead + len(m.group(2))) * cw + cw)
            box.insert("end", stripped + "\n", tag)
        elif stripped and stripped.upper() == stripped and any(c.isalpha() for c in stripped):
            box.insert("end", stripped + "\n", "heading")
        else:
            box.insert("end", line + "\n")
    box.configure(state="disabled")
    return box


# ============================================================================ app
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(H.APP_TITLE)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1320, sw - 60), min(860, sh - 110)
        self.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 2 - 30)}")
        self.minsize(min(1050, w), min(640, h))
        icon = ops.project_root() / "launcher" / "tadpole.ico"
        if icon.exists():
            try:
                self.iconbitmap(default=str(icon))
            except tk.TclError:
                pass
        # the taskbar button: TADPro's tadpole, not Python's icon (once the window is on the screen)
        self.after(300, lambda: core.set_taskbar_identity(int(self.wm_frame(), 16), icon,
                                                          ops.project_root() / "TADPro.exe"))
        self._q: queue.Queue = queue.Queue()
        self._running = 0  # what is being done in the background (background())
        self.stop_all = threading.Event()  # set when the window closes: joining ends cleanly
        self.after(80, self._drain)
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Big.TButton", font=("Segoe UI", 10, "bold"), padding=(10, 6))
        style.configure("H.TLabel", font=("Segoe UI", 12, "bold"))
        style.configure("TNotebook.Tab", padding=(14, 6), font=("Segoe UI", 10))

        self.settings = load_settings()
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)
        self.start = StartTab(self.nb, self)
        self.quick = QuickTab(self.nb, self)
        self.db = DatabaseTab(self.nb, self)
        self.label = LabelTab(self.nb, self)
        self.train = TrainTab(self.nb, self)
        self.track = TrackTab(self.nb, self)
        self.arena = ArenaTab(self.nb, self)
        self.analyze = AnalyzeTab(self.nb, self)
        self.join = JoinTab(self.nb, self)
        self.helptab = HelpTab(self.nb, self)
        self.expert_tabs = [self.label, self.train, self.track, self.arena, self.analyze]
        # the everyday tabs in the order of the work: join the camera's pieces, analyse, the results
        for tab, title in ((self.start, "  Home  "), (self.join, "  Join video pieces  "),
                           (self.quick, "  Analyze videos  "), (self.db, "  Results database  "),
                           (self.label, "1  Label"), (self.train, "2  Train"), (self.track, "3  Track"),
                           (self.arena, "4  Arena & zones"), (self.analyze, "5  Analyze"), (self.helptab, "  Help  ")):
            self.nb.add(tab, text=title)
        self.show_expert(bool(self.settings.get("show_expert", False)), save=False)
        self.protocol("WM_DELETE_WINDOW", self.close)

    def close(self):
        """Close the window; ask first while something is running, and stop it so that nothing half made is left."""
        if self._running and not messagebox.askyesno(
                "TADPro is still working", "Something is still running (see the messages in its tab).\n\nClose anyway? What "
                "is being made is stopped; what is finished is kept.", icon="warning", default="no", parent=self):
            return
        self.stop_all.set()
        for tab in self.nb.winfo_children():
            if isinstance(getattr(tab, "stop_event", None), threading.Event):
                tab.stop_event.set()  # tracking, training: their programs end with the window
        end = time.monotonic() + 10
        while self._running and time.monotonic() < end:
            self.update()
            time.sleep(0.05)
        self.destroy()

    def show_expert(self, on: bool, save: bool = True):
        """The expert tabs (1 Label ... 5 Analyze): shown or hidden; remembered for the next start."""
        for t in self.expert_tabs:
            if on:
                self.nb.add(t)  # a hidden tab comes back in its place
            else:
                self.nb.hide(t)
        if save:
            save_setting("show_expert", bool(on))

    # ---- thread-safe UI updates
    def post(self, fn, *args):
        self._q.put((fn, args))

    def _drain(self):
        try:
            while True:
                fn, args = self._q.get_nowait()
                try:
                    fn(*args)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
        except queue.Empty:
            pass
        self.after(80, self._drain)

    def background(self, work, log: LogBox | None = None, on_done=None):
        """Run work(log_fn) in a thread; on_done(result_or_exception) runs on the UI thread."""
        def logf(s):
            if log is not None:
                self.post(log.append, str(s))

        self._running += 1

        def ended():
            self._running -= 1

        def runner():
            # on_done ALWAYS runs (finally), so a tab's buttons never stay disabled. A SystemExit (e.g.
            # from a script used as a library) is shown as an error too, never a silent end of the thread.
            res = None
            try:
                res = work(logf)
            except (Exception, SystemExit) as e:  # noqa: BLE001
                if isinstance(e, SystemExit):
                    msg = e.code if isinstance(e.code, str) else f"stopped (exit code {e.code})"
                    e = RuntimeError(msg)
                logf("ERROR: " + "".join(traceback.format_exception_only(type(e), e)).strip())
                logf(traceback.format_exc())
                res = e
            except BaseException as e:  # noqa: BLE001 - KeyboardInterrupt etc.: still tell the tab
                res = RuntimeError(f"interrupted ({type(e).__name__})")
                raise
            finally:
                self.post(ended)
                if on_done:
                    self.post(on_done, res)

        threading.Thread(target=runner, daemon=True).start()


# ============================================================================ base tab
class StepTab(ttk.Frame):
    help_key = ""

    def __init__(self, master, app: App):
        super().__init__(master)
        self.app = app
        pw = ttk.PanedWindow(self, orient="horizontal")
        pw.pack(fill="both", expand=True)
        self._pw = pw
        self.left = ttk.Frame(pw, padding=10)
        pw.add(self.left, weight=3)
        self._help = None
        if self.help_key:
            self._help = ttk.Frame(pw, padding=(0, 10, 10, 10))
            ttk.Label(self._help, text="What to do here", style="H.TLabel").pack(anchor="w")
            help_panel(self._help, H.STEPS[self.help_key]).pack(fill="both", expand=True, pady=(4, 0))
            top = ttk.Frame(self.left)
            top.pack(fill="x")
            self._help_on = bool(app.settings.get("show_help", True)) if hasattr(app, "settings") else True
            self._help_btn = ttk.Button(top, text="Hide help" if self._help_on else "Show help", width=10,
                                        command=self.toggle_help)
            self._help_btn.pack(side="right")
            if self._help_on:
                pw.add(self._help, weight=2)
            self._sized = False
            self.bind("<Map>", self._first_map, add="+")
        self.form = ttk.LabelFrame(self.left, text="Inputs", padding=8)
        self.form.pack(fill="x")
        self.form.columnconfigure(1, weight=1)
        self.row = 0
        self.stop_event = threading.Event()

    def _first_map(self, _e=None):
        """The first time the tab is shown: the form gets about 60% of the width, the help the rest."""
        if self._sized or not self._help_on:
            return
        w = self.winfo_toplevel().winfo_width()
        if w > 200:
            self._sized = True
            self.after_idle(lambda: self._pw.sashpos(0, int(w * 0.6)))

    def toggle_help(self):
        """Hide or show the 'What to do here' panel (more room for the form); remembered for the next start."""
        self._help_on = not self._help_on
        if self._help_on:
            self._pw.add(self._help, weight=2)
        else:
            self._pw.forget(self._help)
        self._help_btn.configure(text="Hide help" if self._help_on else "Show help")
        save_setting("show_help", self._help_on)

    # ---- form builders
    def _label(self, text, help_key):
        lab = ttk.Label(self.form, text=text)
        lab.grid(row=self.row, column=0, sticky="w", **PAD)
        if help_key:
            Tooltip(lab, H.FIELDS[help_key])
        return lab

    def path_row(self, text, var: tk.StringVar, help_key: str, kind: str = "file", filetypes=None,
                 initialdir_var: tk.StringVar | None = None):
        self._label(text, help_key)
        ent = ttk.Entry(self.form, textvariable=var)
        ent.grid(row=self.row, column=1, sticky="ew", **PAD)
        Tooltip(ent, H.FIELDS[help_key])
        show_path_end(ent, var)
        bf = ttk.Frame(self.form)
        bf.grid(row=self.row, column=2, sticky="w")
        ft = filetypes or [("All files", "*.*")]

        def start_dir():
            cur = var.get() or (initialdir_var.get() if initialdir_var else "")
            p = Path(cur) if cur else ops.project_root()
            return str(p if p.is_dir() else p.parent)

        def pick_file():
            p = filedialog.askopenfilename(filetypes=ft, initialdir=start_dir())
            if p:
                var.set(str(Path(p)))

        def pick_dir():
            p = filedialog.askdirectory(initialdir=start_dir())
            if p:
                var.set(str(Path(p)))

        def pick_save():
            p = filedialog.asksaveasfilename(filetypes=ft, initialdir=start_dir(),
                                             defaultextension=ft[0][1].replace("*", ""))
            if p:
                var.set(str(Path(p)))

        if kind in ("file", "file_or_dir"):
            ttk.Button(bf, text="File...", width=8, command=pick_file).pack(side="left", padx=2)
        if kind in ("dir", "file_or_dir"):
            ttk.Button(bf, text="Folder...", width=8, command=pick_dir).pack(side="left", padx=2)
        if kind == "save":
            ttk.Button(bf, text="Save as...", width=10, command=pick_save).pack(side="left", padx=2)
        self.row += 1
        return ent

    def entry_row(self, text, var, help_key, width=18):
        self._label(text, help_key)
        ent = ttk.Entry(self.form, textvariable=var, width=width)
        ent.grid(row=self.row, column=1, sticky="w", **PAD)
        Tooltip(ent, H.FIELDS[help_key])
        self.row += 1
        return ent

    def check_row(self, text, var, help_key):
        cb = ttk.Checkbutton(self.form, text=text, variable=var)
        cb.grid(row=self.row, column=1, sticky="w", **PAD)
        Tooltip(cb, H.FIELDS[help_key])
        self.row += 1
        return cb

    def button_bar(self):
        bar = ttk.Frame(self.left)
        bar.pack(fill="x", pady=(10, 4))
        return bar

    def log_area(self, height=14):
        ttk.Label(self.left, text="Progress log").pack(anchor="w", pady=(6, 0))
        log = LogBox(self.left, height=height)
        log.pack(fill="both", expand=True)
        return log


class JoinTab(StepTab):
    """Join a GoPro recording's pieces into one named video per trial (joining.py), in three plain steps."""
    help_key = "join"

    def __init__(self, master, app):
        super().__init__(master, app)
        self.form.configure(text="Step 1: the folder with the video pieces")
        self.folder = tk.StringVar()
        self.out = tk.StringVar()
        self.recs, self.name_vars, self._imgs = [], [], []
        row = ttk.Frame(self.form)
        row.grid(row=0, column=0, columnspan=3, sticky="ew", **PAD)
        ttk.Button(row, text="Choose folder...", style="Big.TButton", command=self.choose).pack(side="left")
        ttk.Label(row, textvariable=self.folder, foreground="#333").pack(side="left", padx=10)
        Tooltip(row, H.FIELDS["join_folder"])
        self.status = tk.StringVar(value="Choose the folder of one recording session (for example the GoPro folder "
                                         "of one day). The pieces of each recording are found by themselves.")
        ttk.Label(self.left, textvariable=self.status, wraplength=820, justify="left").pack(anchor="w", pady=(8, 2))
        self.warn = tk.StringVar()
        ttk.Label(self.left, textvariable=self.warn, wraplength=820, justify="left", foreground="#b45f06",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w")
        lf = ttk.LabelFrame(self.left, text="Step 2: check each recording's name against its whiteboard",
                            padding=6)
        lf.pack(fill="both", expand=True, pady=(6, 0))
        self.canvas = tk.Canvas(lf, highlightthickness=0, height=330)
        sb = ttk.Scrollbar(lf, orient="vertical", command=self.canvas.yview)
        self.rows = ttk.Frame(self.canvas)
        self.rows.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.create_window((0, 0), window=self.rows, anchor="nw")
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.canvas.bind_all("<MouseWheel>", self._wheel, add="+")
        bottom = ttk.LabelFrame(self.left, text="Step 3: join", padding=6)
        bottom.pack(fill="x", pady=(6, 0))
        r = ttk.Frame(bottom)
        r.pack(fill="x")
        ttk.Label(r, text="Save the joined videos in:").pack(side="left")
        ttk.Label(r, textvariable=self.out, foreground="#333").pack(side="left", padx=8)
        ttk.Button(r, text="Change...", command=self.choose_out).pack(side="left")
        r2 = ttk.Frame(bottom)
        r2.pack(fill="x", pady=(6, 0))
        self.join_btn = ttk.Button(r2, text="Join the videos", style="Big.TButton", command=self.join,
                                   state="disabled")
        self.join_btn.pack(side="left")
        ttk.Label(r2, text="Each recording becomes one video, copied as it is (no quality loss); the pieces are "
                           "not changed. About 10 GB per 17-minute video.", foreground="#555").pack(side="left", padx=10)
        self.log = self.log_area(height=5)

    def _wheel(self, e):
        if str(self.canvas.winfo_containing(e.x_root, e.y_root)).startswith(str(self.canvas)):
            self.canvas.yview_scroll(int(-e.delta / 120), "units")

    def choose(self):
        d = filedialog.askdirectory(title="Choose the folder with the video pieces")
        if not d:
            return
        self.folder.set(str(Path(d)))
        if not self.out.get():
            self.out.set(str(ops.project_root() / "joined_videos" / Path(d).name))
        self.find()

    def choose_out(self):
        d = filedialog.askdirectory(title="Where should the joined videos go?")
        if d:
            self.out.set(str(Path(d)))

    def find(self):
        folder = Path(self.folder.get())
        for w in self.rows.winfo_children():
            w.destroy()
        self.recs, self.name_vars, self._imgs = [], [], []
        self.warn.set("")
        self.join_btn.configure(state="disabled")
        self.status.set("Looking for the pieces of each recording...")

        def work(log):
            return core.find_join(folder)

        def done(res):
            if isinstance(res, FileNotFoundError):
                self.status.set(f"This folder cannot be found: {folder}. Is its drive connected?")
                return
            if isinstance(res, PermissionError):
                self.status.set(f"Windows does not allow reading this folder: {folder}.")
                return
            if isinstance(res, Exception):
                self.status.set(f"Could not read the folder ({res}).")
                return
            recs, names, warning, thumbs = res
            self.recs = recs
            if not recs:
                self.status.set("No recording in this folder is split into pieces, so there is nothing to join. "
                                "(A GoPro splits a recording into pieces named GX01xxxx, GX02xxxx, ...)")
                return
            self.status.set(f"{core._n(len(recs), 'recording')} found, in the order they were filmed. The names below are a "
                            "guess from the folder name: compare each with its whiteboard picture and correct it "
                            "if needed.")
            self.warn.set(warning)
            for i, (rec, name, png) in enumerate(zip(recs, names, thumbs)):
                fr = ttk.Frame(self.rows, padding=(2, 6))
                fr.grid(row=i, column=0, sticky="ew")
                if png:
                    img = tk.PhotoImage(data=base64.b64encode(png).decode())
                    self._imgs.append(img)
                    ttk.Label(fr, image=img).grid(row=0, column=0, rowspan=3, sticky="nw", padx=(0, 12))
                ttk.Label(fr, text=f"Recording {i + 1} of {len(recs)}", font=("Segoe UI", 11, "bold")).grid(
                    row=0, column=1, sticky="w")
                ttk.Label(fr, text=core.recording_note(rec, name, folder),
                          foreground="#555", wraplength=760, justify="left").grid(row=1, column=1, sticky="w")
                nr = ttk.Frame(fr)
                nr.grid(row=2, column=1, sticky="w", pady=(4, 0))
                ttk.Label(nr, text="Name of the joined video:").pack(side="left")
                v = tk.StringVar(value=name)
                v.trace_add("write", lambda *_: self._check())
                ttk.Entry(nr, textvariable=v, width=36, font=("Segoe UI", 11)).pack(side="left", padx=6)
                ttk.Label(nr, text=".mp4").pack(side="left")
                self.name_vars.append(v)
            self._check()

        self.app.background(work, self.log, done)

    def _check(self):
        names = [v.get().strip() for v in self.name_vars]
        problem = core.join_name_problem(names)
        if problem and names:
            self.status.set(problem)
        ok = problem is None
        self.join_btn.configure(state="normal" if ok else "disabled")

    def join(self):
        names = [v.get().strip() for v in self.name_vars]
        out_dir = Path(self.out.get())
        if not messagebox.askyesno("Join the videos", f"Join {core._n(len(self.recs), 'recording')} into\n{out_dir}?\n\n"
                                   + "\n".join(f"  {n}.mp4" for n in names)):
            return
        self.join_btn.configure(state="disabled")

        def work(log):
            return core.join_videos(self.recs, names, out_dir, log, stop=self.app.stop_all)

        def done(res):
            self.join_btn.configure(state="normal")
            if isinstance(res, Exception):
                self.status.set(f"Joining stopped: {res}")
            else:
                self.status.set(f"Done: {core._n(len(res), 'joined video')} in {out_dir}.")
                open_path(out_dir)

        self.app.background(work, self.log, done)

# ============================================================================ start
class StartTab(ttk.Frame):
    """Home: what the app does, the two everyday tabs, this computer's status, and the expert-tabs switch."""

    def __init__(self, master, app: App):
        super().__init__(master, padding=14)
        self.app = app
        ttk.Label(self, text="TADPro", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Label(self, text="Tadpole Automated Detection Profiler", font=("Segoe UI", 10)).pack(anchor="w")
        ttk.Label(self, text="Visual preference assay of single Xenopus tadpoles: SLEAP tracking and the lab's "
                             "readouts, all on this computer", font=("Segoe UI", 10)).pack(anchor="w", pady=(0, 8))
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        txt = help_panel(body, H.START)
        txt.pack(side="left", fill="both", expand=True)
        side = ttk.Frame(body, padding=(16, 0, 0, 0))
        side.pack(side="left", fill="y")
        ttk.Label(side, text="Start here", style="H.TLabel").pack(anchor="w")
        # in the order of the work: join the camera's pieces, analyse, then the results
        b = ttk.Button(side, text="1. Join video pieces  >", style="Big.TButton",
                       command=lambda: app.nb.select(app.join))
        b.pack(anchor="w", fill="x", pady=3)
        Tooltip(b, "A GoPro cuts each recording into 2-3 pieces: join them into one named video per tadpole. "
                   "Do this first; videos that are already one file need no joining.")
        b = ttk.Button(side, text="2. Analyze videos  >", style="Big.TButton", command=lambda: app.nb.select(app.quick))
        b.pack(anchor="w", fill="x", pady=3)
        Tooltip(b, "Choose your (joined) videos, click one button, get the results page. No settings needed.")
        b = ttk.Button(side, text="3. Results database  >", style="Big.TButton", command=lambda: app.nb.select(app.db))
        b.pack(anchor="w", fill="x", pady=3)
        Tooltip(b, "Every trial analyzed so far: add information, compare groups, see what goes with the preference.")
        ttk.Separator(side).pack(fill="x", pady=10)
        ttk.Label(side, text="This computer", style="H.TLabel").pack(anchor="w")
        self.status = ttk.Frame(side)
        self.status.pack(anchor="w", fill="x", pady=4)
        ttk.Button(side, text="Check again", command=self.refresh).pack(anchor="w", pady=(0, 4))
        ttk.Separator(side).pack(fill="x", pady=10)
        ttk.Label(side, text="More", style="H.TLabel").pack(anchor="w")
        b = ttk.Button(side, text="Run demo (simulated tadpole)", command=self.demo)
        b.pack(anchor="w", fill="x", pady=2)
        Tooltip(b, "Simulates a tadpole in a light/dark dish (25% light quadrant), runs the complete analysis and "
                   "opens the report. Takes about 20 s. Shows what real results look like.")
        b = ttk.Button(side, text="Import a tracking model...", command=self.import_model)
        b.pack(anchor="w", fill="x", pady=2)
        Tooltip(b, "Install a trained model shared by another computer (a .model.zip file). "
                   "No training needed.")
        b = ttk.Button(side, text="Back up results to the backup drive", command=self.backup)
        b.pack(anchor="w", fill="x", pady=2)
        Tooltip(b, H.FIELDS["home_backup"])
        ttk.Button(side, text="Open the HOW-TO guide (text)", command=self.open_guide).pack(anchor="w", fill="x", pady=2)
        ttk.Button(side, text="Open project folder", command=lambda: open_path(ops.project_root())).pack(
            anchor="w", fill="x", pady=2)
        self.expert = tk.BooleanVar(value=bool(app.settings.get("show_expert", False)))
        cb = ttk.Checkbutton(side, text="Show the expert tabs (1 Label ... 5 Analyze)", variable=self.expert,
                             command=lambda: app.show_expert(self.expert.get()))
        cb.pack(anchor="w", pady=(12, 0))
        Tooltip(cb, H.FIELDS["home_expert"])
        self.msg = tk.StringVar()
        ttk.Label(side, textvariable=self.msg, wraplength=300, justify="left", foreground="#1F4E79").pack(
            anchor="w", pady=(10, 0))
        self.refresh()

    def say(self, text: str):
        self.msg.set(text)

    def refresh(self):
        for w in self.status.winfo_children():
            w.destroy()
        ttk.Label(self.status, text="checking...").pack(anchor="w")
        self.app.background(lambda log: ops.check_environment(), None, self._show_status)

    def _show_status(self, rows):
        for w in self.status.winfo_children():
            w.destroy()
        if isinstance(rows, Exception):
            ttk.Label(self.status, text=f"check failed: {rows}").pack(anchor="w")
            return
        for name, ok, detail in rows:
            f = ttk.Frame(self.status)
            f.pack(anchor="w", fill="x", pady=1)
            tk.Label(f, text="✔" if ok else "✖", fg="#2E7D32" if ok else "#C62828",
                     font=("Segoe UI", 11, "bold")).pack(side="left")
            lab = ttk.Label(f, text=name)
            lab.pack(side="left", padx=4)
            Tooltip(lab, detail)

    def open_guide(self):
        p = H.export_txt(ops.project_root() / "HOW TO USE - TADPro.txt")
        open_path(p)

    def import_model(self):
        f = filedialog.askopenfilename(title="Tracking model file", filetypes=[("Tadpole model", "*.model.zip"),
                                                                               ("Zip files", "*.zip")])
        if not f:
            return
        from .models import import_model

        from .sleap_ops import TESTS, model_per_test, recommended_model

        before = default_model_choice()
        try:
            name = import_model(f, recommend=None)
        except FileExistsError:
            if not messagebox.askyesno("Model already installed", "A model with this name is already installed. "
                                       "Replace it with the one in this file?"):
                return
            try:
                name = import_model(f, recommend=None, force=True)
            except Exception as e:  # noqa: BLE001
                messagebox.showerror("Could not import the model", str(e))
                return
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Could not import the model", str(e))
            return
        uses = [TESTS[t] for t, n in model_per_test().items() if n == name]
        role = ("used for the " + " and ".join(uses) + " test") if uses else "not chosen for any test"
        if recommended_model() == name:
            role += "; the default model"
        self.say(f"Installed tracking model '{name}' ({role}).")
        self._refresh_model_choices(before)
        self.refresh()

    def _refresh_model_choices(self, before: str) -> None:
        """After an import: the Analyze videos tab's model box offers the new model, and a choice that was
        empty ('No tracking model'), the old default or no longer offered becomes the new default; the
        expert tabs' model lists are refreshed too."""
        q = self.app.quick
        opts = model_options()
        q.model_box.configure(values=opts)
        if q.model.get() in ("", before) or q.model.get() not in opts:
            q.model.set(default_model_choice() or (opts[0] if opts else ""))
        for refresh in (self.app.track.refresh_models, self.app.train.refresh_init):
            try:
                refresh()
            except Exception:  # noqa: BLE001 - a list that cannot be refreshed must not hide the import
                traceback.print_exc()

    def demo(self):
        out = ops.project_root() / "demo_output"
        self.say("Running the demo... (simulating 16 min of a tadpole, then analyzing)")

        def work(log):
            return core.run_demo(out)

        def done(res):
            if isinstance(res, Exception):
                self.say(f"The demo failed: {res}")
                return
            self.say(f"Demo report: {res}")
            open_path(res)

        self.app.background(work, None, done)

    def backup(self):
        from . import backup as bk

        dest = bk.target(ops.project_root())
        self.say(f"Backing up to {dest} (only new or changed files; the first backup takes a few minutes)...")

        def work(log):
            return bk.backup(dest, ops.project_root(), log=lambda s: None).text()

        def done(res):
            if isinstance(res, Exception):
                self.say(f"The backup did not finish: {res}")
                return
            self.say(res)

        self.app.background(work, None, done)


# ============================================================================ quick: analyze videos
def show_path_end(ent: ttk.Entry, var: tk.StringVar) -> None:
    """Keep a path box scrolled to the END of the path (the file or folder name) whenever the person
    is not typing in it: the start (C:\\Users\\...) is the same for every path."""
    def to_end(*_):
        try:
            if ent.focus_get() is ent:
                return
        except (KeyError, tk.TclError):  # focus on a popup (e.g. a combobox list)
            pass
        ent.after_idle(lambda: (ent.icursor("end"), ent.xview_moveto(1.0)))

    var.trace_add("write", to_end)
    ent.bind("<FocusOut>", to_end, add="+")
    ent.bind("<Configure>", to_end, add="+")
    to_end()


class QuickTab(StepTab):
    """Videos in, results out: each video's test is recognised, the tadpole is tracked with the model checked
    for that test, and the lab protocol is measured. One run folder per test, named by date, test and videos
    (runs.py); the trials go into the results database."""

    help_key = "quick"

    def __init__(self, master, app):
        super().__init__(master, app)
        self.form.configure(text="What to analyze")
        self.videos = tk.StringVar()
        self.diam = tk.StringVar(value="138")
        self.out = tk.StringVar()
        self.model = tk.StringVar(value=ops.AUTO_MODEL if ops.model_per_test() else (ops.recommended_model() or ""))
        self.path_row("1. Your videos (one video or a folder)", self.videos, "quick_videos", "file_or_dir",
                      [("Videos", "*.mp4 *.avi *.mov *.mkv *.m4v"), ("All files", "*.*")])
        self.entry_row("2. Dish inside diameter (mm)", self.diam, "quick_diam", 8)
        self.path_row("3. Put the results in (optional)", self.out, "quick_out", "dir", initialdir_var=self.videos)
        self.more = tk.BooleanVar(value=False)
        cb = ttk.Checkbutton(self.form, text="More options", variable=self.more, command=self._toggle_more)
        cb.grid(row=self.row, column=1, columnspan=2, sticky="w", **PAD)
        Tooltip(cb, H.FIELDS["quick_more"])
        self.row += 1
        before = set(self.form.winfo_children())
        self._label("Tracking model", "quick_model")
        self.model_box = ttk.Combobox(self.form, textvariable=self.model, state="readonly", width=34,
                                      postcommand=lambda: self.model_box.configure(values=model_options()))
        self.model_box.grid(row=self.row, column=1, sticky="w", **PAD)
        Tooltip(self.model_box, H.FIELDS["quick_model"])
        self.row += 1
        self._more_widgets = [w for w in self.form.winfo_children() if w not in before]
        self._toggle_more()
        self.where = tk.StringVar()
        where_lbl = ttk.Label(self.left, textvariable=self.where, foreground="#555", wraplength=560, justify="left")
        where_lbl.pack(anchor="w", pady=(6, 0))
        self.videos.trace_add("write", lambda *_: self._update_where())
        self.out.trace_add("write", lambda *_: (self._update_where(), self._refresh_runs()))
        bar = self.button_bar()
        self.start_btn = ttk.Button(bar, text="Analyze videos", style="Big.TButton", command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(bar, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        self.status = tk.StringVar(value="Choose your videos, then click 'Analyze videos'.")
        status_lbl = ttk.Label(self.left, textvariable=self.status, font=("Segoe UI", 11), wraplength=560)
        status_lbl.pack(anchor="w", pady=(6, 2))
        wrap_to_width(self.left, where_lbl, status_lbl)
        self.bar = ttk.Progressbar(self.left, mode="determinate", maximum=100)
        self.bar.pack(fill="x", pady=(0, 6))
        res = ttk.LabelFrame(self.left, text="Results", padding=6)
        res.pack(fill="x")
        res.columnconfigure(5, weight=1)
        self.run_var = tk.StringVar()
        self._run_paths: dict[str, Path] = {}
        self.run_box = ttk.Combobox(res, textvariable=self.run_var, state="readonly", postcommand=self._refresh_runs)
        self.run_box.grid(row=0, column=0, columnspan=6, sticky="ew", pady=(0, 4))
        self.run_box.bind("<<ComboboxSelected>>", lambda e: self._enable_results())
        Tooltip(self.run_box, H.FIELDS["quick_runs"])
        self.res_btns = []
        for i, (text, cmd, tip) in enumerate((
                ("Results page", lambda: self._open("overview.html"), None),
                ("Excel", lambda: self._open("results.xlsx"), None),
                ("Folder", lambda: self._open(""), None),
                ("Check unsure times", self._review, H.FIELDS["review"]),
                ("Plain report", lambda: plain_report_dialog(self, self._run()) if self._run() else None,
                 H.FIELDS["plain_report"]))):
            b = ttk.Button(res, text=text, command=cmd)
            b.grid(row=1, column=i, sticky="w", padx=(0, 6))
            if tip:
                Tooltip(b, tip)
            self.res_btns.append(b)
        self.show_log = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.left, text="Show details (the full messages; needed only if something goes wrong)",
                        variable=self.show_log, command=self._toggle_log).pack(anchor="w", pady=(8, 0))
        self.log = LogBox(self.left, height=10)
        self._runs_made: list[Path] = []
        self._update_where()
        self._refresh_runs()

    # ---- where results go
    def _dest(self) -> Path:
        return core.destination(self.out.get())

    def _update_where(self):
        self.where.set(core.where_note(self.videos.get(), self.out.get()))

    def _refresh_runs(self, select: Path | None = None):
        dest = self._dest()
        self._run_paths = dict(core.list_run_folders(self.out.get(), self._runs_made))
        self.run_box.configure(values=list(self._run_paths))
        if not self._run_paths:
            self.run_var.set(f"(no results in {dest.name or dest} yet)")
            self._enable_results()
            return
        cur = self.run_var.get()
        if select is not None:
            cur = next((t for t, r in self._run_paths.items() if r == select), cur)
        if cur not in self._run_paths:
            cur = next(iter(self._run_paths), "")
        self.run_var.set(cur)
        self._enable_results()

    def _run(self) -> Path | None:
        return self._run_paths.get(self.run_var.get())

    def _enable_results(self):
        on = self._run() is not None and str(self.start_btn["state"]) != "disabled"
        for b in self.res_btns:
            b.configure(state="normal" if on else "disabled")

    def _open(self, name: str):
        r = self._run()
        if r is not None:
            open_path(r / name if name else r)

    def _review(self):
        r = self._run()
        if r is not None:
            open_review(self, r, lambda: self.reanalyse(r))

    def _toggle_more(self):
        for w in self._more_widgets:
            w.grid() if self.more.get() else w.grid_remove()

    def _toggle_log(self):
        if self.show_log.get():
            self.log.pack(fill="both", expand=True)
        else:
            self.log.pack_forget()

    def _busy(self, on: bool):
        self.start_btn.configure(state="disabled" if on else "normal")
        self.stop_btn.configure(state="normal" if on else "disabled")
        self._enable_results()

    def stop(self):
        if messagebox.askyesno("Stop", "Stop now? Videos that are finished are kept; run again later to "
                                       "continue where it stopped."):
            self.stop_event.set()

    def start(self):
        try:
            plan = core.plan_analysis(self.videos.get(), self.out.get(), self.diam.get(), self.model.get())
        except UserError as e:
            messagebox.showerror(e.title, e.message)
            return
        q = plan.question()
        if q and not messagebox.askyesno("Start the analysis?", q):
            return
        db_dir = self.app.db.current_dir()
        self.stop_event.clear()
        self._busy(True)
        self.log.clear()
        self.bar["value"] = 0
        self.log.append(plan.start_note())
        post, said = self.app.post, {"status": "", "left": ""}

        def report(status=None, fraction=None, left=None, **_):
            if status is not None or left is not None:
                said.update({k: v for k, v in (("status", status), ("left", left)) if v is not None})
                post(self.status.set, ".  ".join(v for v in said.values() if v))
            if fraction is not None:
                post(self.bar.configure, {"value": 100 * fraction})

        self.app.background(lambda log: core.analyze_videos(plan, db_dir, log, self.stop_event, report),
                            self.log, self.done)

    def reanalyse(self, run: Path):
        """Measure a run folder again (after decisions on unsure times); the tracking is not repeated."""
        db_dir = self.app.db.current_dir()
        self.stop_event.clear()
        self._busy(True)
        self.status.set(f"Measuring {run.name} again with your decisions (the tracking is not repeated)...")
        self.app.background(lambda log: core.reanalyse_run(run, self.diam.get(), db_dir, log, self.stop_event),
                            self.log, self.done)

    def done(self, result):
        self._busy(False)
        if isinstance(result, Exception):
            self.status.set("Not finished: " + str(result))
            self.show_log.set(True)
            self._toggle_log()
            if not self.stop_event.is_set():
                messagebox.showerror("Something went wrong", f"{result}\n\nThe details below show the full "
                                     "messages (red lines).")
            return
        self.bar["value"] = 100
        note, made, stopped = core.result_note(result)
        self._runs_made = made + [r for r in self._runs_made if r not in made]
        self.status.set(note)
        self._refresh_runs(select=made[0] if made else None)
        self.app.db.refresh()
        if stopped:
            return
        for r in made:
            if (r / "overview.html").exists():
                open_path(r / "overview.html")


def wrap_to_width(container: tk.Widget, *labels: ttk.Label, margin: int = 30) -> None:
    """Keep these labels' text wrapped to the container's width (it changes with the window and the help panel)."""
    def fit(e):
        for lb in labels:
            lb.configure(wraplength=max(260, e.width - margin))

    container.bind("<Configure>", fit, add="+")


# ============================================================================ 1 label
class LabelTab(StepTab):
    help_key = "label"

    def __init__(self, master, app):
        super().__init__(master, app)
        latest = ops.latest_labels()
        self.project = tk.StringVar(value=str(latest) if latest else "")
        self.path_row("SLEAP project (.slp)", self.project, "label_project", "file",
                      [("SLEAP project", "*.slp"), ("All files", "*.*")])
        bar = self.button_bar()
        b = ttk.Button(bar, text="Open SLEAP labeling program", style="Big.TButton", command=self.launch)
        b.pack(side="left")
        Tooltip(b, "Starts SLEAP's labeling window (with the project above, if one is chosen).")
        ttk.Button(bar, text="Open existing project...", command=self.pick_and_launch).pack(side="left", padx=6)
        ttk.Button(bar, text="Show skeleton_v2.json", command=lambda: open_path(ops.project_root())).pack(side="left")
        self.log = self.log_area(8)
        tools = ops.find_sleap()
        self.log.append("SLEAP found: " + (str(tools.sleap_label) if tools.sleap_label else
                                           "NO - run \"Set up this computer.bat\" (docs/ENVIRONMENT.md)"))

    def pick_and_launch(self):
        p = filedialog.askopenfilename(filetypes=[("SLEAP project", "*.slp")], initialdir=str(ops.project_root()))
        if p:
            self.project.set(str(Path(p)))
            self.launch()

    def launch(self):
        tools = ops.find_sleap()
        if not tools.sleap_label:
            messagebox.showerror("SLEAP not found", "sleap-label was not found. Double-click \"Set up this computer.bat\" in the project folder (docs/ENVIRONMENT.md).")
            return
        argv = [str(tools.sleap_label)]
        if self.project.get().strip():
            argv.append(self.project.get().strip())
        subprocess.Popen(argv, cwd=str(ops.project_root()), creationflags=ops._no_window())
        self.log.append("Starting SLEAP... the window appears in ~10-30 s. You can keep using this app.")


# ============================================================================ 2 train
RAW_PROJECT = re.compile(r"^(?!train_).+\.v\d+\.slp$", re.IGNORECASE)  # a labelling project, e.g. my_labels.v010.slp


def recommended_names(text: str) -> set[str]:
    """Every model name in the text of recommended_model.txt: the default (plain lines), each test's
    ('light_dark: tadpole_v3') and the retired ones ('retired: a, b'). Comments (#) are ignored."""
    names: set[str] = set()
    for ln in text.splitlines():
        ln = ln.split("#", 1)[0].strip()
        if ln:
            part = ln.split(":", 1)[1] if ":" in ln else ln
            names |= {n.strip() for n in part.split(",") if n.strip()}
    return names


def protected_model_names() -> set[str]:
    """The names recommended_model.txt lists (read only, never written)."""
    p = ops.tracking_dir() / "runs" / ops.RECOMMENDED_FILE
    try:
        return recommended_names(p.read_text(encoding="utf-8")) if p.exists() else set()
    except (OSError, UnicodeDecodeError):
        return set()


def train_refusal(labels: str, name: str, protected: set[str], installed: set[str],
                  runs_dir: Path | None = None) -> str | None:
    """Why the Train tab must not start, or None. Refused: a raw labelling project (<name>.vNNN.slp:
    training needs the merged train_<model>.slp that tracking/scripts/merge_training_labels.py makes, with the held-out
    test frames left out, swapped eyes fixed and the videos registered), a test set (test_*.slp), and a
    model name that recommended_model.txt lists (default, per-test or retired) or that is already installed,
    so a validated model is never overwritten."""
    fname = Path(labels.strip()).name if labels.strip() else ""
    if fname.lower().startswith("test_"):
        return (f"{fname} holds TEST frames: they are never trained on (they measure a model on frames it has "
                "not seen). Choose a training file (train_<model>.slp).")
    if RAW_PROJECT.match(fname):
        return (f"{fname} is the labeling project itself. Training straight from it would train on the "
                "held-out test frames (1 in 6 corrected frames), skip the checks of the hand labels (swapped "
                "eyes are not fixed), leave out the automatic labels and not register the videos (their "
                "trials would then count in the validation).\n\nClose SLEAP and run "
                "tracking\\scripts\\merge_training_labels.py: it merges the labels into "
                "labels\\train_<model>.slp and checks them. This tab only takes a merged training file "
                "(train_*.slp) or a project of your own that is not a versioned <name>.vNNN.slp.")
    n = name.strip().lower()
    if n and n in {p.lower() for p in protected}:
        return (f"'{name.strip()}' is named in tracking\\runs\\recommended_model.txt (a model in use or retired): "
                "it is never trained over. Choose a new model name (the next free one is filled in when the "
                "tab opens).")
    taken = n in {m.lower() for m in installed} or (
        runs_dir is not None and n and any((runs_dir / f"{name.strip()}_{k}").exists()
                                           for k in ("centroid", "centered_instance")))
    if taken:
        return (f"A model called '{name.strip()}' already exists in tracking\\runs. Choose a new model name: "
                "trained models are never overwritten.")
    return None


class TrainTab(StepTab):
    help_key = "train"

    def __init__(self, master, app):
        super().__init__(master, app)
        latest = ops.latest_labels()
        self.labels = tk.StringVar(value=str(latest) if latest else "")
        self.name = tk.StringVar(value=ops.suggest_model_name())
        self.epochs = tk.StringVar(value="200")
        self.tune = tk.BooleanVar(value=True)
        self.path_row("Labels file (.slp)", self.labels, "train_labels", "file",
                      [("SLEAP project", "*.slp"), ("All files", "*.*")])
        self.entry_row("Model name", self.name, "train_name", 24)
        self.entry_row("Max epochs", self.epochs, "train_epochs", 8)
        self.check_row("Use tadpole-tuned settings (recommended)", self.tune, "train_tune")
        self.init_from = tk.StringVar(value=ops.newest_model() or self.SCRATCH)
        self._label("Start from model", "train_init")
        self.init_box = ttk.Combobox(self.form, textvariable=self.init_from, state="readonly", width=28,
                                     postcommand=self.refresh_init)
        self.init_box.grid(row=self.row, column=1, sticky="w", **PAD)
        Tooltip(self.init_box, H.FIELDS["train_init"])
        self.row += 1
        self.refresh_init()
        bar = self.button_bar()
        self.start_btn = ttk.Button(bar, text="Start training", style="Big.TButton", command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(bar, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        ttk.Button(bar, text="Open models folder", command=lambda: open_path(ops.tracking_dir() / "runs")).pack(
            side="left")
        self.log = self.log_area()

    SCRATCH = "(none - start from scratch)"

    def refresh_init(self):
        self.init_box["values"] = [self.SCRATCH] + ops.usable_models()
        if self.init_from.get() not in self.init_box["values"]:
            self.init_from.set(self.SCRATCH)

    def start(self):
        init = self.init_from.get()
        init = None if init in ("", self.SCRATCH) else init
        name = self.name.get().strip()
        # checked before train_job, which already makes the model's config folder
        why = train_refusal(self.labels.get(), name, protected_model_names(), set(ops.list_models()),
                            ops.tracking_dir() / "runs")
        if why:
            messagebox.showerror("Cannot start training", why)
            return
        try:
            epochs = int(self.epochs.get())
            job = ops.train_job(self.labels.get().strip(), name, epochs, self.tune.get(), init_from=init)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Cannot start training", str(e))
            return
        self.stop_event.clear()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.log.clear()
        self.log.append(f"Training model '{name}' from {self.labels.get()}"
                        + (f", starting from model '{init}'" if init else ", from scratch"))
        self.app.background(lambda log: ops.run_job(job, log, self.stop_event), self.log, self.done)

    def stop(self):
        if messagebox.askyesno("Stop training", "Stop training now? The best model so far is kept."):
            self.stop_event.set()

    def done(self, ok):
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.app.track.refresh_models()
        if ok is True:
            messagebox.showinfo("Training finished", f"Model '{self.name.get()}' is ready.\n"
                                "Next: step 3 (Track). Check the accuracy summary at the end of the log.")
            self.name.set(ops.suggest_model_name())
        elif not self.stop_event.is_set():
            messagebox.showerror("Training failed", "See the log for the error (red lines).")


# ============================================================================ 3 track
class TrackTab(StepTab):
    help_key = "track"

    def __init__(self, master, app):
        super().__init__(master, app)
        self.videos = tk.StringVar()
        self.model = tk.StringVar()
        self.out = tk.StringVar()
        self.skip = tk.BooleanVar(value=True)
        self.then_analyze = tk.BooleanVar(value=False)
        self.path_row("Videos (file or folder)", self.videos, "track_videos", "file_or_dir",
                      [("Videos", "*.mp4 *.avi *.mov *.mkv *.m4v"), ("All files", "*.*")])
        self._label("Model", "track_model")
        mf = ttk.Frame(self.form)
        mf.grid(row=self.row, column=1, sticky="w", **PAD)
        self.model_box = ttk.Combobox(mf, textvariable=self.model, state="readonly", width=28)
        self.model_box.pack(side="left")
        Tooltip(self.model_box, H.FIELDS["track_model"])
        ttk.Button(mf, text="Refresh", command=self.refresh_models).pack(side="left", padx=4)
        self.row += 1
        self.path_row("Output folder", self.out, "track_out", "dir", initialdir_var=self.videos)
        self.check_row("Skip videos that are already tracked", self.skip, "track_skip")
        self.check_row("Analyze right after tracking (uses the Analyze tab settings)", self.then_analyze,
                       "track_analyze")
        bar = self.button_bar()
        self.start_btn = ttk.Button(bar, text="Start tracking", style="Big.TButton", command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(bar, text="Stop", command=lambda: self.stop_event.set(), state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        ttk.Button(bar, text="Open output folder", command=self.open_out).pack(side="left")
        ttk.Button(bar, text="Open a predictions file in SLEAP...", command=self.view_in_sleap).pack(
            side="left", padx=6)
        self.log = self.log_area()
        self.refresh_models()

    def refresh_models(self):
        models = model_options()
        self.model_box["values"] = models
        if models and self.model.get() not in models:
            self.model.set(ops.AUTO_MODEL if ops.AUTO_MODEL in models else (ops.recommended_model() or models[-1]))

    def _out_dir(self) -> Path | None:
        if self.out.get().strip():
            return Path(self.out.get().strip())
        v = self.videos.get().strip()
        if not v:
            return None
        return ops.default_results_dir(v) / "tracking"  # never inside the (often read-only) video folder

    def open_out(self):
        d = self._out_dir()
        if d:
            open_path(d)

    def view_in_sleap(self):
        d = self._out_dir()
        p = filedialog.askopenfilename(filetypes=[("SLEAP predictions", "*.slp")],
                                       initialdir=str(d) if d and d.exists() else str(ops.project_root()))
        tools = ops.find_sleap()
        if p and tools.sleap_label:
            subprocess.Popen([str(tools.sleap_label), p], creationflags=ops._no_window())
            self.log.append(f"Opening {Path(p).name} in SLEAP...")

    def start(self):
        if not self.model.get():
            messagebox.showerror("No model", "No tracking model is installed. Click 'Import a tracking model' on the Home tab (a .model.zip file)"
                                 ", or train one in step 2.")
            return
        v = self.videos.get().strip()
        if not v:
            messagebox.showerror("No videos chosen", "Choose a video file or a folder of videos.")
            return
        if not Path(v).exists():
            messagebox.showerror("Videos not found", missing_path_message(v))
            return
        out = self._out_dir()
        model, skip = self.model.get(), self.skip.get()
        self.out.set(str(out))
        self.stop_event.clear()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.log.clear()
        todo = [p for p in ops.list_videos(v) if not (skip and (out / f"{p.stem}.predictions.slp").exists())]
        minutes = ops.count_frames(todo) / ops.TRACK_FPS / 60 if todo else 0
        self.log.append(f"Tracking {core._n(len(ops.list_videos(v)), 'video')} with model '{model}' -> {out}"
                        + (f"\nAbout {minutes:.0f} min for the {core._n(len(todo), 'video')} not tracked yet "
                           f"(~{ops.TRACK_FPS:.0f} frames/s on this computer's GPU)." if todo else ""))

        def work(log):  # building the job may look at each video (automatic model choice): not on the UI thread
            job, _ = ops.track_job(v, model, out, skip, log=log)
            return ops.run_job(job, log, self.stop_event)

        self.app.background(work, self.log, self.done)

    def done(self, ok):
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        if ok is True and self.then_analyze.get():
            a = self.app.analyze
            a.preds.set(self.out.get())
            if not a.videos.get().strip():
                v = Path(self.videos.get())
                a.videos.set(str(v if v.is_dir() else v.parent))
            self.app.nb.select(a)
            a.start()
        elif ok is True:
            messagebox.showinfo("Tracking finished", "Predictions are ready. Next: step 5 (Analyze), "
                                "or check them in SLEAP first.")
        else:
            messagebox.showwarning("Tracking did not finish", "Not every video was tracked. The messages below the "
                                   "buttons say why (red lines). Start it again: videos already tracked are kept.")


# ============================================================================ 4 arena
class ArenaTab(StepTab):
    help_key = "arena"
    CANVAS = 620

    def __init__(self, master, app):
        super().__init__(master, app)
        self.video = tk.StringVar()
        self.diam = tk.StringVar(value="138")  # the lab protocol's dish (settings.yaml); measure yours
        self.arena_from = tk.StringVar()
        self.out = tk.StringVar()
        self.path_row("Video", self.video, "arena_video", "file",
                      [("Videos", "*.mp4 *.avi *.mov *.mkv *.m4v"), ("All files", "*.*")])
        self.entry_row("Dish inner diameter (mm)", self.diam, "arena_diam", 10)
        self.path_row("Reuse dish circle from (optional)", self.arena_from, "arena_from", "file",
                      [("Arena layout", "*.arena.yaml *.yaml"), ("All files", "*.*")])
        self.path_row("Save layout as", self.out, "arena_out", "save", [("Arena layout", "*.arena.yaml")])
        bar = self.button_bar()
        self.auto_btn = ttk.Button(bar, text="Detect automatically", style="Big.TButton", command=self.detect)
        self.auto_btn.pack(side="left")
        ttk.Button(bar, text="Draw by hand", command=self.draw_mode).pack(side="left", padx=6)
        self.fit_btn = ttk.Button(bar, text="Fit dish circle", command=self.fit_circle, state="disabled")
        self.fit_btn.pack(side="left")
        self.zone_btn = ttk.Button(bar, text="Make zones", command=self.make_zones, state="disabled")
        self.zone_btn.pack(side="left", padx=6)
        ttk.Button(bar, text="Reset clicks", command=self.reset_clicks).pack(side="left")
        self.save_btn = ttk.Button(bar, text="Save layout", command=self.save, state="disabled")
        self.save_btn.pack(side="left", padx=6)
        self.msg = tk.StringVar(value="Pick a video, then 'Detect automatically'.")
        ttk.Label(self.left, textvariable=self.msg, wraplength=760, foreground="#1F4E79",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=4)
        self.canvas = tk.Canvas(self.left, width=self.CANVAS, height=self.CANVAS, bg="#222", highlightthickness=0)
        self.canvas.pack(anchor="w")
        self.canvas.bind("<Button-1>", self.on_click)
        self.bg = None
        self.bg_video = None
        self.scale = 1.0
        self.photo = None
        self.arena_obj = None
        self.layout = None
        self.clicks: list[tuple[float, float]] = []
        self.mode = None

    # ---- helpers
    def _diam(self):
        try:
            return float(self.diam.get()) if self.diam.get().strip() else None
        except ValueError:
            return None

    def _default_out(self) -> Path:
        v = Path(self.video.get().strip())
        return v.with_name(f"{v.stem}.arena.yaml")

    def show(self, img_bgr):
        import cv2

        h, w = img_bgr.shape[:2]
        self.scale = min(self.CANVAS / w, self.CANVAS / h)
        small = cv2.resize(img_bgr, (int(w * self.scale), int(h * self.scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", small)
        self.photo = tk.PhotoImage(data=base64.b64encode(buf.tobytes()).decode())
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self._redraw_overlays()

    def _redraw_overlays(self):
        self.canvas.delete("ov")
        s = self.scale
        if self.mode in ("wall", "zones") and self.arena_obj is not None and self.mode == "zones":
            a = self.arena_obj
            self.canvas.create_oval((a.cx - a.r) * s, (a.cy - a.r) * s, (a.cx + a.r) * s, (a.cy + a.r) * s,
                                    outline="red", width=2, tags="ov")
        for x, y in self.clicks:
            self.canvas.create_oval(x * s - 4, y * s - 4, x * s + 4, y * s + 4, fill="yellow", outline="black",
                                    tags="ov")
        if self.mode == "zones" and len(self.clicks) >= 2:
            pts = [c * s for xy in self.clicks for c in xy]
            self.canvas.create_line(*pts, fill="yellow", width=2, tags="ov")

    def _need_bg(self, then):
        v = self.video.get().strip()
        if not v or not Path(v).exists():
            messagebox.showerror("No video", "Choose a video first.")
            return
        if self.bg is not None and self.bg_video == v:
            then()
            return
        self.msg.set("Building the background picture (median of 60 frames)... ~5-20 s")

        def work(log):
            from .arena import compute_background

            return compute_background(v)

        def done(res):
            if isinstance(res, Exception):
                self.msg.set(f"Could not read the video: {res}")
                return
            self.bg, self.bg_video = res, v
            then()

        self.app.background(work, None, done)

    # ---- automatic
    def detect(self):
        def go():
            from .arena import ArenaLayout, auto_zones, detect_layout, render_layout

            try:
                if self.arena_from.get().strip():
                    arena = ArenaLayout.load(self.arena_from.get().strip()).arena
                    arena.diameter_mm = self._diam() or arena.diameter_mm
                    self.layout = auto_zones(self.bg, arena)
                else:  # checked: an implausible dish (ROI far from a quarter) is refitted
                    self.layout = detect_layout(self.bg, self._diam())
            except Exception as e:  # noqa: BLE001
                self.msg.set(f"Automatic detection failed: {e}. Use 'Draw by hand'.")
                self.show(self.bg)
                return
            self.mode = None
            self.clicks = []
            self.show(render_layout(self.bg, self.layout))
            zn = ", ".join(self.layout.zone_names) or "no zones (uniform screen)"
            if not self.save(quiet=True):  # the message line already says why and where else to save
                self.msg.set(f"Found: dish r={self.layout.arena.r:.0f}px; zones: {zn}. " + self.msg.get())
                return
            self.msg.set(f"Found: dish r={self.layout.arena.r:.0f}px; zones: {zn}. Saved. If the red circle is "
                         f"not on the inner wall or the zones are wrong, use 'Draw by hand'.")

        self._need_bg(go)

    # ---- manual
    def draw_mode(self):
        def go():
            self.mode = "wall"
            self.clicks = []
            self.arena_obj = None
            self.layout = None
            self.show(self.bg)
            self.fit_btn.configure(state="normal")
            self.zone_btn.configure(state="disabled")
            self.save_btn.configure(state="disabled")
            self.msg.set("Click 3 or more points ON THE INNER WALL of the dish (spread around), then "
                         "'Fit dish circle'.")

        self._need_bg(go)

    def on_click(self, ev):
        if self.mode not in ("wall", "zones") or self.bg is None:
            return
        self.clicks.append((ev.x / self.scale, ev.y / self.scale))
        self._redraw_overlays()

    def reset_clicks(self):
        self.clicks = []
        self._redraw_overlays()

    def fit_circle(self):
        from .arena import Arena, fit_circle

        if len(self.clicks) < 3:
            messagebox.showinfo("More points", "Click at least 3 points on the inner wall.")
            return
        cx, cy, r = fit_circle(self.clicks)
        self.arena_obj = Arena(cx, cy, r, self._diam())
        self.mode = "zones"
        self.clicks = []
        self.zone_btn.configure(state="normal")
        self._redraw_overlays()
        self.msg.set("Dish fitted (red). Now click 2 points on a straight stimulus border, OR the corners around "
                     "the ROI (quadrant: center + 2 points just outside the wall). Then 'Make zones'.")

    def make_zones(self):
        from .arena import ArenaLayout, layout_from_clicks, render_layout

        try:
            if len(self.clicks) < 2:
                self.layout = ArenaLayout(self.arena_obj, [], notes="drawn by hand; no zones")
            else:
                self.layout = layout_from_clicks(self.bg, self.arena_obj, self.clicks)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Could not make zones", str(e))
            return
        self.mode = None
        self.clicks = []
        self.show(render_layout(self.bg, self.layout))
        self.save_btn.configure(state="normal")
        self.msg.set(f"{self.layout.notes}. Check the picture, then 'Save layout'.")

    def save(self, quiet: bool = False) -> bool:
        """Save the layout (default: next to the video). On failure (e.g. a read-only video drive) the
        tab's message line says so and where else to save; returns whether it was saved."""
        if self.layout is None:
            return False
        out = Path(self.out.get().strip()) if self.out.get().strip() else self._default_out()
        try:
            from .arena import render_layout

            out.parent.mkdir(parents=True, exist_ok=True)
            self.layout.save(out)
            render_layout(self.bg, self.layout, out.with_suffix(".png"))
        except Exception as e:  # noqa: BLE001 - never fail silently (this runs inside a posted callback)
            alt = ops.project_root() / "results" / "layouts" / out.name
            self.save_btn.configure(state="normal")
            if alt != out:
                self.out.set(str(alt))
            self.msg.set(f"NOT SAVED: the layout could not be written to {out} ({e}). The folder may be read-only "
                         f"(e.g. a lab video drive). 'Save layout as' now suggests {alt}: click 'Save layout' to save "
                         "there (or choose another writable folder), then choose that folder as 'Layouts folder' on "
                         "the Analyze tab so the analysis finds it.")
            if not quiet:
                messagebox.showerror("Layout not saved", self.msg.get())
            return False
        self.out.set(str(out))
        self.save_btn.configure(state="normal")
        if not quiet:
            next_to_video = out.parent == self._default_out().parent
            messagebox.showinfo("Saved", f"Layout saved:\n{out}\n\n" + (
                "The Analyze step uses it automatically for this video (it sits next to the video)." if next_to_video
                else f"Choose {out.parent} as 'Layouts folder' on the Analyze tab so the analysis finds it."))
        return True


# ============================================================================ 5 analyze
class AnalyzeTab(StepTab):
    help_key = "analyze"

    def __init__(self, master, app):
        super().__init__(master, app)
        self.preds = tk.StringVar()
        self.videos = tk.StringVar()
        self.config = tk.StringVar()
        self.meta = tk.StringVar()
        self.layout = tk.StringVar()
        self.arena_from = tk.StringVar()
        self.diam = tk.StringVar()
        self.out = tk.StringVar()
        self.path_row("Predictions (file or folder)", self.preds, "an_preds", "file_or_dir",
                      [("SLEAP predictions", "*.slp *.h5"), ("All files", "*.*")])
        self.protocol = tk.StringVar(value=self.PROTO_LAB)
        self._label("Protocol", "an_protocol")
        pb = ttk.Combobox(self.form, textvariable=self.protocol, state="readonly", width=32,
                          values=[self.PROTO_LAB, self.PROTO_WHOLE, self.PROTO_FILE])
        pb.grid(row=self.row, column=1, sticky="w", **PAD)
        Tooltip(pb, H.FIELDS["an_protocol"])
        self.row += 1
        self.path_row("Settings file (.yaml)", self.config, "an_config", "file",
                      [("Settings", "*.yaml *.yml"), ("All files", "*.*")])
        self.config.trace_add("write", lambda *_: self.protocol.set(self.PROTO_FILE)
                              if self.config.get().strip() else None)
        cf = ttk.Frame(self.form)
        cf.grid(row=self.row, column=1, sticky="w")
        ttk.Button(cf, text="New settings from preset...", command=self.new_settings).pack(side="left", padx=2)
        ttk.Button(cf, text="Edit settings", command=lambda: open_path(self.config.get()) if self.config.get()
                   else None).pack(side="left", padx=2)
        self.row += 1
        self.path_row("Trial sheet (.csv, optional)", self.meta, "an_meta", "file",
                      [("CSV", "*.csv"), ("All files", "*.*")], initialdir_var=self.preds)
        mf = ttk.Frame(self.form)
        mf.grid(row=self.row, column=1, sticky="w")
        ttk.Button(mf, text="Create trial sheet...", command=self.new_sheet).pack(side="left", padx=2)
        self.row += 1
        self.entry_row("Dish diameter mm (optional)", self.diam, "an_diam", 10)
        self.path_row("Output folder", self.out, "an_out", "dir", initialdir_var=self.preds)
        # rarely needed: hidden until "Show advanced options" is checked
        self.show_adv = tk.BooleanVar(value=False)
        adv_cb = ttk.Checkbutton(self.form, text="Show advanced options",
                                 variable=self.show_adv, command=self._toggle_adv)
        adv_cb.grid(row=self.row, column=1, sticky="w", **PAD)
        Tooltip(adv_cb, "Only needed in special cases: the videos were moved after tracking, or you want to use "
                        "dish/zone layouts saved by hand (tab 4) from somewhere other than next to the videos.")
        self.row += 1
        before = set(self.form.winfo_children())
        self.path_row("Videos folder (if moved)", self.videos, "an_videos", "dir", initialdir_var=self.preds)
        self.layouts_dir = tk.StringVar()
        self.path_row("Layouts folder (optional)", self.layouts_dir, "an_layouts_dir", "dir",
                      initialdir_var=self.preds)
        self.path_row("One layout for all (optional)", self.layout, "an_layout", "file",
                      [("Arena layout", "*.arena.yaml *.yaml"), ("All files", "*.*")])
        self.path_row("Reuse dish circle from (optional)", self.arena_from, "an_arena_from", "file",
                      [("Arena layout", "*.arena.yaml *.yaml"), ("All files", "*.*")])
        self._adv_widgets = [w for w in self.form.winfo_children() if w not in before]
        self._toggle_adv()
        bar = self.button_bar()
        self.start_btn = ttk.Button(bar, text="Run analysis", style="Big.TButton", command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(bar, text="Stop", command=lambda: self.stop_event.set(), state="disabled")
        self.stop_btn.pack(side="left", padx=6)
        bar = ttk.Frame(self.left)  # second row: the results
        bar.pack(fill="x", pady=(0, 4))
        ttk.Label(bar, text="Results:").pack(side="left", padx=(0, 6))
        ttk.Button(bar, text="Open overview", command=lambda: open_path(self._out() / "overview.html")).pack(
            side="left")
        ttk.Button(bar, text="Open in Excel", command=lambda: open_path(self._out() / "results.xlsx")).pack(
            side="left", padx=6)
        ttk.Button(bar, text="Open folder", command=lambda: open_path(self._out())).pack(side="left")
        rb = ttk.Button(bar, text="Check unsure times", command=lambda: open_review(self, self._out(), self.start))
        rb.pack(side="left", padx=6)
        Tooltip(rb, H.FIELDS["review"])
        cb = ttk.Button(bar, text="Compare groups",
                        command=lambda: compare_dialog(self, self._out(), self.meta.get().strip() or None))
        cb.pack(side="left")
        Tooltip(cb, H.FIELDS["compare"])
        pr = ttk.Button(bar, text="Plain report", command=lambda: plain_report_dialog(self, self._out()))
        pr.pack(side="left", padx=6)
        Tooltip(pr, H.FIELDS["plain_report"])
        body = ttk.Frame(self.left)
        body.pack(fill="both", expand=True, pady=(6, 0))
        lf = ttk.Frame(body)
        lf.pack(side="left", fill="y")
        ttk.Label(lf, text="Trial reports (double-click)").pack(anchor="w")
        self.reports = tk.Listbox(lf, width=34, height=14)
        self.reports.pack(fill="y", expand=True)
        self.reports.bind("<Double-Button-1>", self.open_report)
        Tooltip(self.reports, "Each analyzed trial. Double-click to open its HTML report (figures + all measures).")
        rf = ttk.Frame(body)
        rf.pack(side="left", fill="both", expand=True, padx=(8, 0))
        ttk.Label(rf, text="Progress log").pack(anchor="w")
        self.log = LogBox(rf, height=14)
        self.log.pack(fill="both", expand=True)

    PROTO_LAB = "Lab protocol (video 1:00-16:00)"
    PROTO_WHOLE = "Whole video (general settings)"
    PROTO_FILE = "My settings file (below)"

    def _out(self) -> Path:
        if self.out.get().strip():
            return Path(self.out.get().strip())
        p = Path(self.preds.get().strip() or ops.project_root())
        return (p if p.is_dir() else p.parent) / "analysis"

    def _toggle_adv(self):
        for w in self._adv_widgets:
            w.grid() if self.show_adv.get() else w.grid_remove()

    def _params(self):
        from .config import AnalysisParams

        proto = self.protocol.get()
        if proto == self.PROTO_FILE:
            if not self.config.get().strip():
                raise ValueError("Protocol is 'My settings file', but no settings file is chosen.")
            return AnalysisParams.load(self.config.get().strip())
        return lab_protocol() if proto == self.PROTO_LAB else AnalysisParams()

    def new_settings(self):
        win = tk.Toplevel(self)
        win.title("New settings file")
        win.transient(self)
        choice = tk.StringVar(value="quadrant15")
        ttk.Label(win, text="Start from which settings?", style="H.TLabel").pack(anchor="w", padx=12, pady=8)
        ttk.Radiobutton(win, text="15-min quadrant protocol (recommended for the 25% ROI assays):\n"
                        "skip 1-min acclimation, analyze 60-960 s, 138 mm dish, head-based ROI rule",
                        variable=choice, value="quadrant15").pack(anchor="w", padx=16, pady=4)
        ttk.Radiobutton(win, text="General defaults: whole video, no mm calibration",
                        variable=choice, value="default").pack(anchor="w", padx=16, pady=4)

        def ok():
            from importlib import resources

            win.destroy()
            p = filedialog.asksaveasfilename(defaultextension=".yaml", filetypes=[("Settings", "*.yaml")],
                                             initialdir=str(self._out().parent), initialfile="analysis_settings.yaml")
            if not p:
                return
            rel = "presets/quadrant_roi_15min.yaml" if choice.get() == "quadrant15" else "default_config.yaml"
            text = resources.files("tadpole_behavior").joinpath(rel).read_text(encoding="utf-8")
            Path(p).write_text(text, encoding="utf-8")
            self.config.set(str(Path(p)))
            open_path(p)

        ttk.Button(win, text="Create and open in editor", command=ok).pack(pady=10)

    def new_sheet(self):
        from .joining import folder_tadpoles, guess_names
        from .pipeline import _CAMERA_NAME, collect_inputs, group_trials, names_from_folders

        src = self.preds.get().strip()
        names = [n for n, _ in names_from_folders(group_trials(collect_inputs([src])))[0]] if src else []
        if not names:
            v = self.videos.get().strip()
            # GoPro chapters (GH01xxxx, GH02xxxx) are one trial, named as the analysis names it: GHxxxx, or for
            # its tadpole when the folder's name gives the numbers (pipeline.names_from_folders)
            names = [n for n, _ in group_trials([p.with_name(p.stem) for p in ops.list_videos(v)])] if v else []
            if names and folder_tadpoles(Path(v).name) and all(_CAMERA_NAME.fullmatch(n) for n in names):
                names = guess_names(Path(v).name, [type("Rec", (), {"key": n.upper()}) for n in names])[0]
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                         initialdir=str(self._out().parent), initialfile="trials.csv")
        if not p:
            return
        cols = ["trial", "include", "tadpole", "assay", "condition", "stage_NF", "dpf", "clutch", "date",
                "clock_time", "roi_position", "test_day", "temperature_C", "notes"]
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for n in names:
                w.writerow([n, "yes"] + [""] * (len(cols) - 2))
        self.meta.set(str(Path(p)))
        open_path(p)
        if not names:
            messagebox.showinfo("Trial sheet", "Created an empty sheet (no predictions found yet). Put the trial "
                                "names (video names without extension) in the first column.")

    def start(self):
        src = self.preds.get().strip()
        if not src:
            messagebox.showerror("No predictions", "Choose a predictions file or folder (the output of step 3).")
            return
        if not Path(src).exists():
            messagebox.showerror("Not found", missing_path_message(src))
            return
        try:
            params = self._params()
            if self.diam.get().strip():
                params.arena_diameter_mm = float(self.diam.get().replace(",", "."))
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Settings problem", f"Could not read the settings:\n{e}")
            return
        out = self._out()
        self.out.set(str(out))
        self.stop_event.clear()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.reports.delete(0, "end")
        self.log.clear()
        self.log.append(f"Analyzing {src}\n-> {out}\nProtocol: {self.protocol.get()}")

        # read every field HERE (UI thread); Tk variables must not be touched from the worker
        opts = dict(layout=self.layout.get().strip() or None, video_dir=self.videos.get().strip() or None,
                    layouts_dir=self.layouts_dir.get().strip() or None,
                    metadata_csv=self.meta.get().strip() or None,
                    arena_from=self.arena_from.get().strip() or None)
        stop = self.stop_event
        db_dir = self.app.db.current_dir()

        def work(log):
            from .pipeline import analyze_batch

            s = analyze_batch([src], out, params, log=log, should_stop=stop.is_set, **opts)
            add_to_database(out, db_dir, log)
            return s

        self.app.background(work, self.log, self.done)

    def done(self, summary):
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        if isinstance(summary, Exception):
            messagebox.showerror("Analysis failed", f"{summary}\n\nSee the log.")
            return
        self.app.db.refresh()
        n_ok = int((summary["status"] == "ok").sum()) if len(summary) else 0
        for _, r in summary.iterrows():
            self.reports.insert("end", ("  " if r["status"] == "ok" else "! ") + str(r["trial"]))
        if summary.attrs.get("stopped"):  # pipeline.analyze_batch: the trials not reached keep earlier results
            self.log.append(f"\nStopped: {summary.attrs.get('n_analysed', 0)} of {summary.attrs.get('n_trials', 0)} "
                            "trials analyzed; the others keep their earlier results. Results: "
                            f"{self._out() / 'overview.html'}.")
        elif len(summary) and summary.attrs.get("n_analysed") == 0:
            self.log.append("\nNothing was analyzed: no tracking files were found. The earlier results in "
                            f"{self._out()} stay as they are.")
        else:
            self.log.append(f"\nFinished: {n_ok}/{len(summary)} trials OK. Results: {self._out() / 'overview.html'} "
                            f"(web page), results.xlsx (Excel) and summary.csv (all numbers) in that folder.")
        if len(summary) and summary["status"].astype(str).str.startswith("error").any():
            self.log.append("Trials marked '!' failed - the reason is in the log and in <trial>.error.txt.")

    def open_report(self, _e=None):
        sel = self.reports.curselection()
        if not sel:
            return
        name = self.reports.get(sel[0])[2:]
        open_path(runs.trial_dir(self._out(), name) / f"{name}.report.html")


# ============================================================================ results database
class DatabaseTab(StepTab):
    """Every analysed trial (database.py): the table with factors, factors set here or in Excel, and the
    reports (compare groups; what goes with the preference)."""

    help_key = "database"
    SHOW_FACTORS, FIRST_FACTORS, FACTOR_HEADS = core.SHOW_FACTORS, core.FIRST_FACTORS, core.FACTOR_HEADS

    def __init__(self, master, app):
        super().__init__(master, app)
        from .database import default_dir

        self.form.configure(text="Database")
        self.dir = tk.StringVar(value=app.settings.get("db_dir") or str(default_dir()))
        self.path_row("Database folder", self.dir, "db_dir", "dir")
        self.dir.trace_add("write", lambda *_: self.after_idle(self._dir_changed))
        nb = ttk.Notebook(self.left)
        nb.pack(fill="both", expand=True, pady=(8, 0))
        self.nb = nb
        page1, page2 = ttk.Frame(nb, padding=8), ttk.Frame(nb, padding=8)
        nb.add(page1, text="  1. The trials  ")
        nb.add(page2, text="  2. Reports  ")
        # ---- page 1: the trials
        bar = ttk.Frame(page1)
        bar.pack(fill="x", pady=(0, 4))
        ttk.Label(bar, text="Show").pack(side="left")
        self.test = tk.StringVar(value="All")
        tb = ttk.Combobox(bar, textvariable=self.test, state="readonly", width=7, values=["All", "LvD", "GvL", "Other"])
        tb.pack(side="left", padx=(4, 4))
        tb.bind("<<ComboboxSelected>>", lambda e: self.fill())
        Tooltip(tb, H.FIELDS["db_test"])
        ttk.Label(bar, text="trials.   Find:").pack(side="left")
        self.search = tk.StringVar()
        se = ttk.Entry(bar, textvariable=self.search, width=18)
        se.pack(side="left", padx=4)
        Tooltip(se, H.FIELDS["db_search"])
        self.search.trace_add("write", lambda *_: self.fill())
        self.count = tk.StringVar()
        ttk.Label(bar, textvariable=self.count, foreground="#555").pack(side="left", padx=8)
        ttk.Button(bar, text="Refresh", command=self.refresh).pack(side="right")
        tf = ttk.Frame(page1)
        tf.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(tf, show="headings", selectmode="extended", height=10)
        ysb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview)
        xsb = ttk.Scrollbar(tf, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        xsb.grid(row=1, column=0, sticky="ew")
        tf.rowconfigure(0, weight=1)
        tf.columnconfigure(0, weight=1)
        self.tree.bind("<Double-1>", self.open_trial)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._sel_count())
        ttk.Label(page1, text="Double-click a trial to open its report. Click a column heading to sort. Ctrl+click "
                              "or Shift+click to select several trials.", foreground="#555").pack(anchor="w",
                                                                                                 pady=(2, 4))
        fb = ttk.LabelFrame(page1, text="Information about the trials (social group, drug, your own groups...)",
                            padding=6)
        fb.pack(fill="x")
        row1, row2 = ttk.Frame(fb), ttk.Frame(fb)
        row1.pack(fill="x")
        row2.pack(fill="x", pady=(4, 0))
        for parent, text, cmd, key in ((row1, "Add information to the selected trials...", self.set_factor, "db_set"),
                                       (row1, "Edit all of it in Excel", self.edit_excel, "db_excel"),
                                       (row1, "Read it back from Excel", self.read_excel, "db_import"),
                                       (row2, "Read social groups from the scoring workbook...", self.read_workbook,
                                        "db_workbook")):
            b = ttk.Button(parent, text=text, command=cmd)
            b.pack(side="left", padx=(0, 6))
            Tooltip(b, H.FIELDS[key])
        self.wb_text = tk.StringVar()
        ttk.Label(row2, textvariable=self.wb_text, foreground="#555").pack(side="left", padx=4)
        ab = ttk.Frame(page1)
        ab.pack(fill="x", pady=(6, 0))
        b = ttk.Button(ab, text="Add a results folder...", command=self.add_folder)
        b.pack(side="left")
        Tooltip(b, H.FIELDS["db_add"])
        b = ttk.Button(ab, text="Take the selected trials out", command=self.remove)
        b.pack(side="left", padx=6)
        Tooltip(b, H.FIELDS["db_remove"])
        b = ttk.Button(ab, text="Whole database to Excel", command=self.export)
        b.pack(side="right")
        Tooltip(b, H.FIELDS["db_export"])
        # ---- page 2: the reports
        self.r_test, self.c_factor, self.c_pair = tk.StringVar(value="LvD"), tk.StringVar(), tk.StringVar()
        top = ttk.Frame(page2)
        top.pack(fill="x", pady=(0, 6))
        ttk.Label(top, text="Report for the test:", style="H.TLabel").pack(side="left")
        tb = ttk.Combobox(top, textvariable=self.r_test, state="readonly", width=5, values=["LvD", "GvL", "Other"])
        tb.pack(side="left", padx=(6, 16))
        Tooltip(tb, H.FIELDS["db_test"])
        self.only_sel = tk.BooleanVar(value=False)
        cb = ttk.Checkbutton(top, text="Use only the trials I selected on page 1", variable=self.only_sel)
        cb.pack(side="left")
        Tooltip(cb, H.FIELDS["db_only_sel"])
        ttk.Label(page2, text="Each report is a web page and an Excel file (one sheet per group, one row per tadpole, "
                              "ready for graphs), saved in the database's reports folder and opened when ready.",
                  foreground="#555", wraplength=640, justify="left").pack(anchor="w", pady=(0, 6))
        grid = ttk.Frame(page2)
        grid.pack(fill="x")
        grid.columnconfigure(1, weight=1)
        for i, (_id, title, text, buttons, key) in enumerate(core.REPORTS):
            ttk.Label(grid, text=title, font=("Segoe UI", 10, "bold")).grid(row=i, column=0, sticky="nw",
                                                                           padx=(0, 12), pady=4)
            lab = ttk.Label(grid, text=text, foreground="#444", wraplength=520, justify="left")
            lab.grid(row=i, column=1, sticky="nw", pady=4)
            bf = ttk.Frame(grid)
            bf.grid(row=i, column=2, sticky="ne", pady=2)
            for bt, kind, args in buttons:
                b = ttk.Button(bf, text=bt, command=lambda kind=kind, args=args: self.make(kind, args))
                b.pack(side="left", padx=(6, 0))
                Tooltip(b, H.FIELDS[key])
        own = ttk.LabelFrame(page2, text="Your own comparison", padding=6)
        own.pack(fill="x", pady=(8, 0))
        r1 = ttk.Frame(own)
        r1.pack(fill="x")
        ttk.Label(r1, text="Compare the groups in the column").pack(side="left")
        self.factor_box = ttk.Combobox(r1, textvariable=self.c_factor, width=16)
        self.factor_box.pack(side="left", padx=4)
        Tooltip(self.factor_box, H.FIELDS["db_cmp_factor"])
        ttk.Button(r1, text="Make report", command=self.compare).pack(side="right")
        r2 = ttk.Frame(own)
        r2.pack(fill="x", pady=(4, 0))
        ttk.Label(r2, text="Are the same tadpoles in every group? If so, pair them by").pack(side="left")
        self.pair_box = ttk.Combobox(r2, textvariable=self.c_pair, width=10)
        self.pair_box.pack(side="left", padx=4)
        Tooltip(self.pair_box, H.FIELDS["db_cmp_pair"])
        ttk.Label(r2, text="(leave empty if not)", foreground="#555").pack(side="left")
        ttk.Button(page2, text="Open the list of reports", command=self.open_reports).pack(anchor="w", pady=(8, 0))
        self.msg = tk.StringVar()
        msg_lbl = ttk.Label(self.left, textvariable=self.msg, foreground="#1F4E79", wraplength=560, justify="left")
        msg_lbl.pack(anchor="w", pady=(6, 0))
        wrap_to_width(self.left, msg_lbl)
        self.df = None
        self.names: list[str] = []
        self.after(400, self.refresh)

    # ---- data
    def current_dir(self) -> Path:
        from .database import default_dir

        return Path(self.dir.get().strip()) if self.dir.get().strip() else default_dir()

    def _dir_changed(self):
        d = self.current_dir()
        if d.is_dir() or not self.dir.get().strip():
            save_setting("db_dir", self.dir.get().strip())
            self.refresh()

    def refresh(self):
        from .database import DB_FILE, get_setting, table

        d = self.current_dir()
        self.wb_text.set("")
        if not (d / DB_FILE).exists():
            self.df, self.names = None, []
            self.fill()
            self.msg.set(f"No database in {d} yet: it is made when the first results are added (after 'Analyze "
                         "videos', or with 'Add a results folder').")
            return
        try:
            self.df, self.names = table(d)
            wb = get_setting("social_workbook", d)
            self.wb_text.set(f"(social groups from {Path(wb).name})" if wb else "")
        except Exception as e:  # noqa: BLE001
            self.df, self.names = None, []
            self.msg.set(f"Could not read the database: {e}")
        self.fill()

    def _shown_factors(self) -> list[str]:
        return core.shown_factors(self.df, self.names)

    def fill(self):
        import numpy as np
        import pandas as pd

        self.tree.delete(*self.tree.get_children())
        facs = self._shown_factors()
        cols = ["trial", "test", "pi", "pref", "bouts", "bout_s"] + [f"f:{n}" for n in facs] + ["analysed"]
        heads = {"trial": ("Trial", 230), "test": ("Test", 50), "pi": ("PI", 60), "pref": ("Preference", 135),
                 "bouts": ("Bouts", 55), "bout_s": ("Mean bout (s)", 105), "analysed": ("Analyzed on", 120)}
        heads.update({f"f:{k}": v for k, v in self.FACTOR_HEADS.items()})
        self.tree.configure(columns=cols)
        self._head_text = {}
        for c in cols:
            h, w = heads.get(c, (c[2:].replace("_", " "), 110 if c[2:] in ("mating", "social_group", "recorded")
                                 else 90))
            self._head_text[c] = h
            self.tree.heading(c, text=h, command=lambda c=c: self.sort_by(c))  # click a heading to sort by it
            self.tree.column(c, width=w, stretch=False, anchor="w")
        self.factor_box.configure(values=self.names)
        self.pair_box.configure(values=[""] + [n for n in self.names if n in ("tadpole",)] +
                                [n for n in self.names if n not in ("tadpole",)])
        if self.df is None or not len(self.df):
            self.count.set("0 trials")
            return
        self.msg.set("")
        d = self.df
        t = self.test.get()
        if t and t != "All":
            d = d[d["test"] == t]
        q = self.search.get().strip().lower()
        if q:
            text = d[["trial"] + [n for n in self.names if n in d]].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
            d = d[text.str.contains(re.escape(q))]

        def num(v, fmt):
            try:
                v = float(v)
                return fmt.format(v) if np.isfinite(v) else ""
            except (TypeError, ValueError):
                return ""

        for _, r in d.iterrows():
            pref = r.get("preference", "")
            vals = [r["trial"], r["test"], num(r.get("roi_frac_time"), "{:.3f}"),
                    "" if pd.isna(pref) else str(pref), num(r.get("roi_n_visits"), "{:.0f}"),
                    num(r.get("roi_mean_visit_s"), "{:.1f}")]
            vals += ["" if pd.isna(r.get(n)) else str(r.get(n)) for n in facs]
            vals.append(str(r.get("analysed", ""))[:16].replace("T", " "))
            self.tree.insert("", "end", iid=r["key"], values=vals)
        self.count.set(f"{len(d)} of {len(self.df)} trials")
        self._apply_sort()  # keep the column it was sorted by after a refresh or a search

    def sort_by(self, col: str) -> None:
        """Sort the table by a column (a click on its heading); a second click on it reverses the order."""
        cur, desc = getattr(self, "_sort", (None, False))
        self._sort = (col, not desc if cur == col else False)
        self._apply_sort()

    def _made_order(self):
        """Rows with the same value in the sorted column follow the order the tests were made in (core.made_order)."""
        return core.made_order(self.df)

    def _apply_sort(self) -> None:
        col, desc = getattr(self, "_sort", (None, False))
        cols = list(self.tree["columns"])
        if col not in cols:
            return
        order = sort_table_rows([(self.tree.set(k, col), k) for k in self.tree.get_children("")], desc,
                                then=self._made_order())
        for i, k in enumerate(order):
            self.tree.move(k, "", i)
        for c in cols:  # an arrow on the sorted column
            self.tree.heading(c, text=self._head_text.get(c, c) + ((" ▼" if desc else " ▲") if c == col else ""))

    def read_workbook(self):
        from .database import get_setting, read_social_workbook

        d = self.current_dir()
        start = get_setting("social_workbook", d) if (d / "tadpole_results.sqlite").exists() else ""
        f = filedialog.askopenfilename(title="The lab's scoring workbook (one sheet per social group)",
                                       filetypes=[("Excel", "*.xlsx *.xlsm"), ("All files", "*.*")],
                                       initialdir=str(Path(start).parent) if start else None)
        if not f:
            return
        try:
            res = read_social_workbook(f, d)
        except PermissionError:
            messagebox.showerror("Excel", "The workbook is open in Excel with changes: save and close it first.")
            return
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Could not read the workbook", str(e))
            return
        self.refresh()
        lines = [f"{res['tadpoles']} tadpoles in {Path(f).name}; {core._n(res['trials'], 'trial')} in the database got their "
                 "social group. The workbook is read again whenever trials are added."]
        lines += res["notes"]
        if res["differs_from_name"]:
            lines.append("The workbook differs from the trial name for: " + "; ".join(res["differs_from_name"]) +
                         " (the workbook counts).")
        messagebox.showinfo("Social groups", "\n\n".join(lines))
        self.msg.set(lines[0])

    def _sel_count(self):
        n = len(self.tree.selection())
        if n:
            self.msg.set(f"{core._n(n, 'trial')} selected.")

    def _keys(self, need: bool = True) -> list[str]:
        keys = list(self.tree.selection())
        if need and not keys:
            messagebox.showinfo("Select trials", "Select one or more trials in the table first (Ctrl+click or "
                                "Shift+click for several).")
        return keys

    # ---- actions
    def open_trial(self, _e=None):
        keys = self._keys(need=False)
        if not keys or self.df is None:
            return
        r = self.df.set_index("key").loc[keys[0]]
        folder = Path(str(r["results_folder"]))
        open_path(runs.trial_dir(folder, r["trial"]) / f"{r['trial']}.report.html")

    def add_folder(self):
        from .database import add_results

        f = filedialog.askdirectory(title="A results folder (with summary.csv), or a folder of run folders")
        if not f:
            return
        f = Path(f)
        found = [f] if runs.is_results_folder(f) else runs.list_runs(f)
        if not found:
            messagebox.showinfo("No results here", f"There are no TADPro results in\n{f}\nor in the folders directly inside it. "
                                "Choose a run folder, or the folder that holds your run folders.")
            return
        d = self.current_dir()
        lines = []
        for r in found:
            try:
                add_results(r, d, lines.append)
            except Exception as e:  # noqa: BLE001
                lines.append(f"{r.name}: {e}")
        self.refresh()
        self.msg.set(" ".join(lines[-4:]))

    def set_factor(self):
        from .database import set_factor

        keys = self._keys()
        if not keys:
            return
        win = tk.Toplevel(self)
        win.title("Add information to the selected trials")
        win.transient(self)
        frm = ttk.Frame(win, padding=12)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text=f"For the {core._n(len(keys), 'selected trial')}:", style="H.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w")
        name, value = tk.StringVar(), tk.StringVar()
        ttk.Label(frm, text="Column (e.g. group, clutch, exclude)").grid(row=1, column=0, sticky="w", **PAD)
        ttk.Combobox(frm, textvariable=name, values=self.names, width=24).grid(row=1, column=1, sticky="w", **PAD)
        ttk.Label(frm, text="Value (e.g. control, 3, yes; empty = remove)").grid(row=2, column=0, sticky="w", **PAD)
        ttk.Entry(frm, textvariable=value, width=26).grid(row=2, column=1, sticky="w", **PAD)

        def ok():
            try:
                set_factor(keys, name.get(), value.get(), self.current_dir())
            except Exception as e:  # noqa: BLE001
                messagebox.showerror("Could not add it", str(e), parent=win)
                return
            win.destroy()
            self.refresh()
            for k in keys:
                if self.tree.exists(k):
                    self.tree.selection_add(k)
            self.msg.set((f"{name.get()} = {value.get()}" if value.get() else f"What you typed in '{name.get()}' was removed")
                         + f" for {core._n(len(keys), 'trial')}.")

        ttk.Button(frm, text="Set", style="Big.TButton", command=ok).grid(row=3, column=1, sticky="e", pady=8)

    def edit_excel(self):
        from .database import export_factors

        p = self.current_dir() / "factors.xlsx"
        try:
            export_factors(p, self.current_dir())
        except PermissionError:
            messagebox.showerror("Excel", f"{p.name} is open in Excel: close it first.")
            return
        open_path(p)
        self.msg.set(f"Fill in {p.name} in Excel (add a column for something new, e.g. clutch), save and close "
                     "Excel, then click 'Read it back from Excel'.")

    def read_excel(self):
        from .database import import_factors

        p = self.current_dir() / "factors.xlsx"
        if not p.exists():
            f = filedialog.askopenfilename(title="The trial information sheet (factors.xlsx)", filetypes=[("Excel", "*.xlsx")])
            if not f:
                return
            p = Path(f)
        try:
            n = import_factors(p, self.current_dir())
        except PermissionError:
            messagebox.showerror("Excel", f"{p.name} is open in Excel: save and close it first.")
            return
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Could not read the sheet", str(e))
            return
        self.refresh()
        self.msg.set(f"{core._n(n, 'value')} changed from {p.name}.")

    def remove(self):
        from .database import remove

        keys = self._keys()
        if not keys:
            return
        if not messagebox.askyesno("Take out of the database", f"Take {core._n(len(keys), 'trial')} out of the database? Their "
                                   "results folders are not touched; adding the folder again brings them back, but "
                                   "information you typed for them is lost."):
            return
        n = remove(keys, self.current_dir())
        self.refresh()
        self.msg.set(f"{core._n(n, 'trial')} taken out of the database.")

    def make(self, kind: str, args: tuple = ()):
        """One of the database's reports (core.REPORTS, or 'compare' with your own column), made in the background."""
        keys = self._keys() if self.only_sel.get() else None
        if self.only_sel.get() and not keys:
            return
        t, d = self.r_test.get(), self.current_dir()
        self.msg.set(f"Making the report ({core.report_name(kind, args, t)})...")
        self.configure(cursor="watch")

        def done(res):
            self.configure(cursor="")
            if isinstance(res, UserError):
                messagebox.showerror(res.title, res.message)
                self.msg.set("")
                return
            if isinstance(res, Exception):
                self.msg.set(f"No report: {res}")
                messagebox.showerror("No report", str(res))
                return
            self.msg.set(f"Report: {res}")
            open_path(res)

        self.app.background(lambda log: core.make_report(kind, args, t, d, keys), None, done)

    def compare(self):
        self.make("compare", (self.c_factor.get(), self.c_pair.get()))

    def export(self):
        from .database import export_table

        p = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")],
                                         initialdir=str(self.current_dir()), initialfile="tadpole_results.xlsx")
        if not p:
            return
        try:
            export_table(p, self.current_dir())
        except PermissionError:
            messagebox.showerror("Excel", "That file is open in Excel: close it first.")
            return
        open_path(p)

    def open_reports(self):
        """The reports' start page (every report by test, with links), made fresh."""
        from .database import reports_index

        open_path(reports_index(self.current_dir()))


# ============================================================================ help
class HelpTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, padding=10)
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Label(bar, text="Complete guide", style="H.TLabel").pack(side="left")
        ttk.Button(bar, text="Save as text file...", command=self.save).pack(side="right")
        ttk.Button(bar, text="Open docs folder", command=lambda: open_path(ops.project_root() / "docs")).pack(
            side="right", padx=6)
        box = help_panel(self, H.full_text())
        box.configure(font=("Consolas", 10), wrap="none")  # pre-formatted at 90 columns
        box.pack(fill="both", expand=True, pady=(6, 0))

    def save(self):
        p = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="HOW TO USE - TADPro.txt",
                                         initialdir=str(ops.project_root()))
        if p:
            H.export_txt(p)
            open_path(p)


def main(argv: list[str] | None = None):
    """TADPro's window: the web-style one (webapp.py); with --classic (or if that cannot start, e.g. without the
    Edge WebView2 runtime) this Tkinter one. --expert shows the expert tabs (how the new window opens it)."""
    argv = sys.argv[1:] if argv is None else argv
    core.set_windows_app_id()  # both windows: TADPro's own taskbar button and icon
    hide_consoles()  # ffmpeg, ffprobe, robocopy...: no black console windows popping up
    if "--classic" not in argv:
        try:
            from .webapp import main as web_main

            return web_main()
        except Exception:  # noqa: BLE001 - the classic window still works
            traceback.print_exc()
    if sys.platform == "win32":
        try:  # crisp text on high-DPI screens
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            pass
    app = App()
    if "--expert" in argv:
        app.show_expert(True, save=False)
        app.nb.select(app.label)
    app.mainloop()


if __name__ == "__main__":
    main()
