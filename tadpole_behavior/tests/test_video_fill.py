"""Unseen stretches filled from the video (video_fill.py)."""
from types import SimpleNamespace

import numpy as np

from tadpole_behavior import video_fill as V

FPS = 30.0
BL = 40.0
W = H = 400


def _scene_reader(path, reflection=True):
    """A synthetic video: a dish whose left half is darker (green) than the right (light), and a tadpole (dark
    head and gut, faint tail) at path(i), with a fainter mirror image below it like the rim's reflection."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bg = np.where(xx < 200, 95.0, 170.0).astype(np.float32)

    def blob(img, x, y, ang, dark, scale=1.0):
        u = np.array([np.cos(ang), np.sin(ang)])
        dx, dy = xx - x, yy - y
        a, b = dx * u[0] + dy * u[1], -dx * u[1] + dy * u[0]
        core = (a / (0.22 * BL * scale)) ** 2 + (b / (0.11 * BL * scale)) ** 2 <= 1  # head and gut
        tail = (a < -0.15 * BL) & (a > -0.75 * BL) & (np.abs(b) < 0.03 * BL)
        img[core] *= 1 - dark
        img[tail] *= 1 - dark / 3

    def read(i):
        x, y, ang = path(i)
        img = bg.copy()
        blob(img, x, y, ang, 0.6)
        if reflection:
            blob(img, x + 5, y + 0.9 * BL, ang, 0.25, 0.8)
        return img.astype(np.uint8)

    return read


def _path(i):
    """Away from the trial window it swims a slow circle elsewhere; frames 0-89 it crosses right to left."""
    if 0 <= i < 90:
        return 330 - 2.5 * i, 150.0, np.pi  # heading left (head toward -x)
    t = i / 40.0
    return 200 + 120 * np.cos(t), 200 + 120 * np.sin(t), t + np.pi / 2


def test_a_crossing_the_model_missed_is_filled_from_the_video():
    n = 90
    x = np.array([_path(i)[0] for i in range(n)])
    y = np.full(n, 150.0)
    head = np.column_stack([x - 0.2 * BL, y])  # the head ahead of the core, toward -x
    body = np.column_stack([x + 0.05 * BL, y])
    pos = (head + body) / 2
    seen = np.ones(n, bool)
    seen[30:60] = False  # 1 s unseen, crossing from the light (x > 200) into the green
    H0, B0, P0 = head.copy(), body.copy(), pos.copy()
    for a in (H0, B0, P0):
        a[~seen] = np.nan
    arena = SimpleNamespace(cx=200.0, cy=200.0, r=190.0)
    log = []
    hf, bf, filled, info = V.fill_unseen(H0, B0, P0, seen, _scene_reader(_path), 0, arena, (H, W), BL, FPS,
                                         log=log)
    assert filled[30:60].mean() > 0.9 and not filled[seen].any()
    err = np.linalg.norm(hf[filled] - head[filled], axis=1) / BL
    assert np.median(err) < 0.1 and err.max() < 0.25  # the head, not the reflection 0.9 BL below
    assert log[0]["agree"] >= 27 and info["filled_s"] > 0.9


def test_nothing_is_filled_where_the_video_shows_no_tadpole():
    n = 90
    x = np.array([_path(i)[0] for i in range(n)])
    head = np.column_stack([x - 0.2 * BL, np.full(n, 150.0)])
    body = np.column_stack([x + 0.05 * BL, np.full(n, 150.0)])
    pos = (head + body) / 2
    seen = np.ones(n, bool)
    seen[30:60] = False
    for a in (head, body, pos):
        a[~seen] = np.nan
    base = _scene_reader(_path, reflection=False)
    empty = np.where(np.mgrid[0:H, 0:W][1] < 200, 95, 170).astype(np.uint8)

    def read(i):  # the tadpole is out of the picture while unseen (e.g. under the rim)
        return empty if 30 <= i < 60 else base(i)

    arena = SimpleNamespace(cx=200.0, cy=200.0, r=190.0)
    _, _, filled, _ = V.fill_unseen(head, body, pos, seen, read, 0, arena, (H, W), BL, FPS)
    assert not filled.any()


def test_a_shape_further_out_than_the_model_ever_sees_the_tadpole_is_not_taken():
    """Along the rim the tadpole's reflection in the wall shows as a second dark shape 0.5-0.9 BL further out: blobs past the model's own farthest positions in that part of the rim are left out."""
    arena = SimpleNamespace(cx=200.0, cy=200.0, r=150.0)
    rng = np.random.default_rng(0)
    ang = rng.uniform(-np.pi, np.pi, 5000)
    rad = arena.r + rng.uniform(-3.0, 0.2, 5000) * BL  # the model: never more than 0.2 BL past the edge
    pos = np.column_stack([arena.cx + rad * np.cos(ang), arena.cy + rad * np.sin(ang)])
    lims = V.rim_limits(pos, np.ones(len(pos), bool), arena, BL)
    assert np.allclose(lims, 0.3 * BL, atol=0.02 * BL)  # 0.2 + 0.1 BL margin (and the 0.3 BL floor)
    a = 0.5
    c = np.zeros((3, V.NCOL))
    for k, out_bl in enumerate((0.15, 0.8, -1.0)):  # the tadpole at the rim, its reflection, one on the floor
        rr = arena.r + out_bl * BL
        c[k, :2] = arena.cx + rr * np.cos(a), arena.cy + rr * np.sin(a)
    kept = V._within_rim(c, arena, lims)
    assert len(kept) == 2 and not np.isclose(kept[:, :2], c[1, :2]).all(axis=1).any()
    # the pixels of a reflection merged with the tadpole are cut off before the shape's center is taken
    sc = V.make_scene((400, 400), arena, BL, lims)
    X, Y = np.meshgrid(sc.xs, sc.ys)
    out_bl = (np.hypot(X - arena.cx, Y - arena.cy) - arena.r) / BL
    assert sc.mask[out_bl < 0.35].all() and not sc.mask[out_bl > 0.45].any()
