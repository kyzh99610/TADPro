"""Bursts of detection out of nowhere ("islands") checked against the video (lookalike.island_look_alikes): a mark picked up while the tadpole is out of sight (a burst that does not move and looks the same as
when the tadpole is elsewhere) is dropped; the real tadpole seen briefly is kept, and so is a moving burst the
video cannot confirm (a very pale tadpole)."""
import numpy as np
import pandas as pd

from tadpole_behavior import lookalike as L

FPS, BL = 30.0, 40.0
H, W = 300, 400
MARK = (300.0, 80.0)  # a fixed speck, in every frame


def _frame(tadpole_xy, f):
    rng = np.random.default_rng(f)  # camera noise, new in every frame
    im = np.full((H, W), 200.0) + rng.normal(0, 2.0, (H, W))
    y, x = np.ogrid[:H, :W]
    im[(x - MARK[0]) ** 2 + (y - MARK[1]) ** 2 <= 9] = 60  # the speck
    if tadpole_xy is not None:
        tx, ty = tadpole_xy
        im[((x - tx) / 14.0) ** 2 + ((y - ty) / 6.0) ** 2 <= 1] = 40  # the tadpole's dark head and body
    return np.clip(im, 0, 255).astype(np.uint8)


def _trial():
    """60 s: the tadpole swims along y = 220 for 0-20 s and 40-60 s (seen); in 20-40 s it is out of sight. The
    model picks up the speck in three 2-frame bursts (22, 27, 33 s) and sees the real tadpole once, briefly, at
    (120, 150) at 30 s (4 frames)."""
    n = int(60 * FPS)
    hx, hy = np.full(n, np.nan), np.full(n, np.nan)
    where = [None] * n
    for i in range(n):
        t = i / FPS
        if t < 20 or t >= 40:
            hx[i], hy[i] = 50 + 5 * (t % 60), 220.0
            where[i] = (hx[i], hy[i])
    for t0 in (22, 27, 33):
        i = int(t0 * FPS)
        hx[i:i + 2], hy[i:i + 2] = MARK
    i = int(30 * FPS)
    hx[i:i + 4], hy[i:i + 4] = 120.0, 150.0
    for k in range(i, i + 4):
        where[k] = (120.0, 150.0)
    df = pd.DataFrame({"frame": np.arange(n), "head_x_px": hx, "head_y_px": hy, "raw_valid": np.isfinite(hx),
                       "interpolated": False})
    df.attrs.update(fps=FPS, body_length_px=BL)
    return df, (lambda f: _frame(where[f], f) if 0 <= f < n else None)


def test_find_islands_splits_on_long_gaps_only():
    seen = np.zeros(800, bool)
    seen[10:20] = True  # an island ...
    seen[22:25] = True  # ... joined to this one (gap of 2 frames < 0.3 s)
    seen[60:150] = True  # 3 s: an island too
    seen[300:640] = True  # 11.3 s: longer than ISLAND_MAX_S (the spot check's)
    seen[780:782] = True
    isl = L.find_islands(seen, FPS)
    assert [(int(r[0]), int(r[-1])) for r in isl] == [(10, 24), (60, 149), (780, 781)]


def test_marks_dropped_real_tadpole_kept():
    df, read = _trial()
    log = []
    found = L.island_look_alikes(df, read, 0, log=log)
    assert len(log) == 4  # three speck bursts and the real tadpole's
    real = [s for s in log if abs(s["x"] - 120) < 1]
    assert len(real) == 1 and not real[0]["look_alike"] and real[0]["q"] > 3
    marks = [s for s in log if abs(s["x"] - MARK[0]) < 1]
    assert len(marks) == 3 and all(s["look_alike"] and s["q"] < L.ISLAND_Q_MAX for s in marks)
    assert len(found) == 1 and found[0]["island"] and found[0]["returns"] == 3  # grouped by place
    assert int(found[0]["mask"].sum()) == 6 and not found[0]["mask"][int(30 * FPS)]


def test_taken_frames_are_not_islands():
    df, read = _trial()
    taken = np.zeros(len(df), bool)
    taken[int(22 * FPS):int(22 * FPS) + 2] = True  # already found by another check
    log = []
    L.island_look_alikes(df, read, 0, taken=taken, log=log)
    assert len(log) == 3


def _only_bursts(df):
    only = df.copy()
    only.loc[only.index[:int(20 * FPS)], ["head_x_px", "head_y_px"]] = np.nan
    only.loc[only.index[int(40 * FPS):], ["head_x_px", "head_y_px"]] = np.nan
    only["raw_valid"] = np.isfinite(only["head_x_px"])
    only.attrs.update(df.attrs)
    return only


def test_only_bursts_compare_with_each_other():
    """The tadpole only ever seen in bursts: the bursts elsewhere are the references, so the speck (in every
    frame) is still found and the real tadpole is still kept."""
    df, read = _trial()
    log = []
    found = L.island_look_alikes(_only_bursts(df), read, 0, log=log)
    real = [s for s in log if abs(s["x"] - 120) < 1]
    assert len(real) == 1 and not real[0]["look_alike"]
    assert len(found) == 1 and abs(found[0]["x"] - MARK[0]) < 1


def test_too_few_references_keep_the_island():
    df, read = _trial()
    one = df.copy()
    one.loc[:, ["head_x_px", "head_y_px"]] = np.nan
    i = int(30 * FPS)
    one.loc[one.index[i:i + 4], ["head_x_px", "head_y_px"]] = (120.0, 150.0)
    one["raw_valid"] = np.isfinite(one["head_x_px"])
    one.attrs.update(df.attrs)
    log = []
    assert L.island_look_alikes(one, read, 0, log=log) == []
    assert len(log) == 1 and not np.isfinite(log[0]["q"]) and not log[0]["look_alike"]


def test_moving_burst_is_never_a_mark():
    """A burst that moves 2.5 body lengths, where the video shows nothing (a tadpole too pale to see): kept, and
    not looked at in the video."""
    df, read = _trial()
    i = int(35 * FPS)
    df.loc[df.index[i:i + 60], "head_x_px"] = np.linspace(150, 250, 60)
    df.loc[df.index[i:i + 60], "head_y_px"] = 100.0
    df["raw_valid"] = np.isfinite(df["head_x_px"])
    log = []
    found = L.island_look_alikes(df, read, 0, log=log)
    moving = [s for s in log if s["start"] == i]
    assert len(moving) == 1 and not moving[0]["still"] and moving[0]["moved_bl"] > 1
    assert not moving[0]["look_alike"] and not np.isfinite(moving[0]["q"]) and moving[0]["looks"] == 0
    assert len(found) == 1 and not found[0]["mask"][i:i + 60].any()


def test_longer_still_burst_on_a_mark_is_dropped():
    """The speck held for 5 s (too short in all for the spot check): dropped."""
    df, read = _trial()
    i = int(34 * FPS)
    df.loc[df.index[i:i + 150], ["head_x_px", "head_y_px"]] = MARK
    df["raw_valid"] = np.isfinite(df["head_x_px"])
    log = []
    found = L.island_look_alikes(df, read, 0, log=log)
    long_ = [s for s in log if s["start"] == i]
    assert len(long_) == 1 and long_[0]["still"] and long_[0]["look_alike"]
    assert len(found) == 1 and found[0]["mask"][i:i + 150].all()
