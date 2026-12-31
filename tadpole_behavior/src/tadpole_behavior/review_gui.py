"""'Check unsure times' window: go through times_to_check.xlsx with the video pictures shown.

For each stretch the computer was unsure about, it shows four pictures of the dish (just
before, start, middle, just after; the ROI outlined in yellow) and three buttons: in the ROI /
outside the ROI / leave out. Each click is saved straight into times_to_check.xlsx (the same
file a person can also fill in by hand in Excel). "Use my decisions" analyses the folder again.
"""

from __future__ import annotations

import os
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from . import review_book as rb
from .review_book import DECISION_LABELS, REVIEW_FILE, THUMB, chapter_frame, find_vlc  # noqa: F401 - kept importable


class ReviewWindow(tk.Toplevel):
    def __init__(self, master, out_dir: str | Path, on_apply=None):
        super().__init__(master)
        self.out = Path(out_dir)
        self.path = self.out / REVIEW_FILE
        self.on_apply = on_apply
        self.title("Check unsure times - " + self.out.name)
        self.geometry("1320x860")
        self._imgs: list = []
        self.pics = rb.Pictures(self.out)
        self.bind("<Destroy>", lambda e: self.pics.close() if e.widget is self else None, add="+")
        if not self.path.exists():
            messagebox.showinfo("Nothing to check", f"No {REVIEW_FILE} in\n{self.out}\n\nRun the analysis first. "
                                "(If it ran and there is no file, the computer was sure about every trial.)",
                                parent=master)
            self.destroy()
            return
        self._load()
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Times the computer was unsure about", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        ttk.Label(top, wraplength=1200, justify="left", text=(
            "Pick a row (longest first is a good order). Look at the pictures - the ROI is outlined in yellow - and "
            "click what the tadpole's head was doing during that time. Each click is saved in times_to_check.xlsx. "
            "When done, click 'Use my decisions' to recompute the results. Not sure? 'Leave out' takes those "
            "seconds out of the ROI share; 'Keep the computer's result' undoes a decision. 'Play in VLC' shows the "
            "video from just before that time.")).pack(anchor="w")
        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=4)
        left = ttk.Frame(body)
        body.add(left, weight=2)
        cols = ("trial", "what", "from", "secs", "dec")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", selectmode="browse")
        for c, h, w in zip(cols, ("Trial", "What happened", "Video time", "Seconds", "Your decision"),
                           (170, 170, 80, 60, 110)):
            self.tree.heading(c, text=h, command=lambda c=c: self._sort(c))
            self.tree.column(c, width=w, anchor="w")
        sb = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._show())
        right = ttk.Frame(body, padding=(8, 0, 0, 0))
        body.add(right, weight=3)
        self.info = tk.StringVar()
        ttk.Label(right, textvariable=self.info, wraplength=660, justify="left", font=("Segoe UI", 10)).pack(
            anchor="w")
        bar = ttk.Frame(right)
        bar.pack(anchor="w", pady=4)
        for k, lab in enumerate(DECISION_LABELS, 1):
            b = ttk.Button(bar, text=f"{lab}  [{k}]", command=lambda lab=lab: self._decide(lab))
            b.pack(side="left", padx=3)
        ttk.Button(bar, text="Keep the computer's result  [0]", command=lambda: self._decide("")).pack(
            side="left", padx=3)
        bar2 = ttk.Frame(right)
        bar2.pack(anchor="w", pady=4)
        ttk.Button(bar2, text="< Previous", command=lambda: self._step(-1)).pack(side="left", padx=3)
        ttk.Button(bar2, text="Next >", command=lambda: self._step(1)).pack(side="left", padx=3)
        ttk.Button(bar2, text="Play in VLC", command=self._play).pack(side="left", padx=12)
        ttk.Button(bar2, text="Open the list in Excel",
                   command=lambda: os.startfile(self.path) if os.name == "nt" else None).pack(side="left", padx=3)
        self.apply_btn = ttk.Button(bar2, text="Use my decisions", style="Big.TButton",
                                    command=self._apply)
        self.apply_btn.pack(side="left", padx=12)
        if on_apply is None:
            self.apply_btn.configure(state="disabled")
        self.status = tk.StringVar()
        ttk.Label(right, textvariable=self.status, foreground="#1F4E79").pack(anchor="w")
        ttk.Label(right, foreground="#555555", wraplength=660, justify="left", text=(
            "Pictures zoom in on where the tadpole was last seen before the stretch (and first seen after it). The "
            "yellow line is the edge of the ROI; the small picture shows the whole dish.")).pack(anchor="w")
        pics = ttk.Frame(right)
        pics.pack(anchor="w", pady=4)
        self.pic_labels = []
        for k, cap in enumerate(("just before", "start", "middle", "just after")):
            f = ttk.Frame(pics)
            f.grid(row=k // 2, column=k % 2, padx=3, pady=3)
            lab = ttk.Label(f)
            lab.pack()
            txt = tk.StringVar(value=cap)
            ttk.Label(f, textvariable=txt).pack()
            self.pic_labels.append((lab, txt, cap))
        f = ttk.Frame(pics)
        f.grid(row=0, column=2, rowspan=2, padx=6, sticky="n")
        self.dish_label = ttk.Label(f)
        self.dish_label.pack()
        ttk.Label(f, text="whole dish (middle)").pack()
        for k in range(len(DECISION_LABELS)):
            self.bind(str(k + 1), lambda _e, k=k: self._decide(DECISION_LABELS[k]))
        self.bind("0", lambda _e: self._decide(""))
        self.bind("<Right>", lambda _e: self._step(1))
        self.bind("<Left>", lambda _e: self._step(-1))
        self._fill()
        kids = self.tree.get_children()
        if kids:
            self.tree.selection_set(kids[0])
            self.tree.focus(kids[0])

    # ------------------------------------------------------------ workbook
    # The workbook is read from disk again before every save, so what a person typed in Excel meanwhile
    # (the "Open the list in Excel" button) is kept; nothing is saved from an old copy in memory.
    def _load(self):
        self.rows = rb.load_rows(self.path)
        if getattr(self, "_sort_col", None):
            self._sort_rows(self._sort_col)

    @staticmethod
    def _matches(v: dict, w: dict) -> bool:
        return rb.matches(v, w)

    def _reload(self, select: dict | None = None, step: int = 0):
        """Read the list from disk again and show it; select stretch `select` (moved on by `step`)."""
        try:
            self._load()
        except Exception as e:  # noqa: BLE001
            self.status.set(f"Could not read {REVIEW_FILE} again ({e}).")
            return
        self._fill()
        if select is not None:
            k = next((i for i, w in enumerate(self.rows) if self._matches(select, w)), None)
            if k is not None:
                self._select(min(len(self.rows) - 1, max(0, k + step)))

    def _fill(self):
        self.tree.delete(*self.tree.get_children())
        for k, v in enumerate(self.rows):
            self.tree.insert("", "end", iid=str(k), values=(v["Trial"], v["What happened"], v["Video time from"],
                                                            f"{float(v.get('Seconds') or 0):.1f}",
                                                            v.get("Your decision") or ""))
        n_dec = sum(1 for v in self.rows if v.get("Your decision"))
        self.status.set(f"{len(self.rows)} stretch{'es' * (len(self.rows) != 1)}, {n_dec} decided.")

    def _sort_rows(self, col):
        key = {"trial": "Trial", "what": "What happened", "from": "video_frame_from", "secs": "Seconds",
               "dec": "Your decision"}[col]
        rev = col == "secs"
        self.rows.sort(key=lambda v: (v.get(key) is None, v.get(key) if not isinstance(v.get(key), str)
                                      else v.get(key).lower()), reverse=rev)

    def _sort(self, col):
        self._sort_col = col
        self._sort_rows(col)
        self._fill()

    def _current(self):
        sel = self.tree.selection()
        return (int(sel[0]), self.rows[int(sel[0])]) if sel else (None, None)

    def _select(self, k: int):
        kids = self.tree.get_children()
        if not kids:
            return
        k = min(len(kids) - 1, max(0, k))
        self.tree.selection_set(kids[k])
        self.tree.focus(kids[k])
        self.tree.see(kids[k])

    def _decide(self, label: str):
        k, v = self._current()
        if v is None:
            return
        try:
            rb.save_decision(self.path, v, label)
        except rb.ReviewError as e:
            messagebox.showerror(e.title, e.message, parent=self)
            if e.title == "Not found":
                self._reload()
            return
        self._reload(select=v, step=1)  # shows decisions typed in Excel too, and moves to the next stretch
        n_dec = sum(1 for x in self.rows if x.get("Your decision"))
        self.status.set(f"Saved. {len(self.rows)} stretch{'es' * (len(self.rows) != 1)}, {n_dec} decided.")

    def _step(self, d: int):
        kids = self.tree.get_children()
        if not kids:
            return
        k, _ = self._current()
        k = 0 if k is None else min(len(kids) - 1, max(0, k + d))
        self.tree.selection_set(kids[k])
        self.tree.focus(kids[k])
        self.tree.see(kids[k])

    # ------------------------------------------------------------ pictures
    @staticmethod
    def _photo(rgb):
        from PIL import Image, ImageTk

        return ImageTk.PhotoImage(Image.fromarray(rgb)) if rgb is not None else None

    def _show(self):
        _, v = self._current()
        if v is None:
            return
        self.info.set(f"{v['Trial']}  -  {v['What happened']}, video time {v['Video time from']} to {v['to']} "
                      f"({float(v.get('Seconds') or 0):.1f} s)\nCounted as: {v.get('Counted as')}.  "
                      f"{v.get('Details') or ''}")
        self.update_idletasks()
        pics = self.pics.stretch(v)
        self._imgs = [self._photo(rgb) for rgb, _ in pics]
        for (lab, txt, _cap), img, (_, caption) in zip(self.pic_labels, self._imgs, pics):
            lab.configure(image=img if img else "", text="" if img else f"({caption})")
            txt.set(caption)
        self.dish_label.configure(image=self._imgs[-1] if self._imgs[-1] else "")

    def _play(self):
        _, v = self._current()
        if v is None:
            return
        try:
            at = self.pics.play(v)
        except rb.ReviewError as e:
            messagebox.showinfo(e.title, e.message, parent=self)
            return
        if at:
            messagebox.showinfo("Video", f"VLC (free video player) is not installed, so the video opens in your usual "
                                f"player: go to {at}.", parent=self)

    def _apply(self):
        if self.on_apply is None:
            return
        self._reload(select=self._current()[1])  # count what is in the file now, including decisions typed in Excel
        n = sum(1 for v in self.rows if v.get("Your decision"))
        if not messagebox.askyesno("Use my decisions", f"Analyze the folder again with your {n} decision{'s' * (n != 1)}? "
                                   "(About a minute per trial; the tracking is not repeated.)", parent=self):
            return
        self.destroy()
        self.on_apply()
