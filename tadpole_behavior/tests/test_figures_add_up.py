"""Figures must show all the tracked time they claim to show (time at the wall,
just past the fitted circle, was once masked out of every heatmap), and must never move a position into the dish."""
import numpy as np
import pandas as pd

from tadpole_behavior import plots
from tadpole_behavior.arena import Arena, ArenaLayout

FPS, BL, R, C = 60.0, 20.0, 200.0, 300.0


def frames(points: list[tuple[float, float, int]]) -> pd.DataFrame:
    """(distance from the dish centre in px, angle in degrees, number of frames) for each stretch."""
    xs, ys = [], []
    for d, ang, n in points:
        a = np.deg2rad(np.linspace(ang, ang + 300, n))  # moving around the dish
        xs.append(C + d * np.cos(a))
        ys.append(C + d * np.sin(a))
    x, y = np.concatenate(xs), np.concatenate(ys)
    df = pd.DataFrame({"x_px": x, "y_px": y, "valid": True, "speed_bl_s": 1.0})
    df.attrs.update(fps=FPS, body_length_px=BL)
    return df


def layout() -> ArenaLayout:
    return ArenaLayout(Arena(C, C, R))


def test_wall_hugger_time_is_all_drawn():
    # 10 s at the wall, 0.3 BL past the fitted circle (the circle is the inner edge of the wall band), 10 s inside
    df = frames([(R + 0.3 * BL, 0, 600), (0.5 * R, 0, 600)])
    g = plots.heatmap_grid(df, layout())
    assert abs(g["tracked_s"] - 20.0) < 1e-9
    assert abs(g["drawn_s"] - 20.0) < 1e-9 and g["left_out_s"] == 0.0
    # the wall time is drawn in squares inside the dish; squares outside it stay empty
    n = g["H"].shape[0]
    cells = (np.arange(n) + 0.5) * (2 * R / n) - R
    gx, gy = np.meshgrid(cells, cells)
    assert np.isnan(g["H"][np.hypot(gx, gy) > R]).all()
    assert plots.heatmap_check(g, FPS) == []


def test_old_rule_would_have_hidden_the_wall():
    # the regression itself: masking squares whose centre is outside the circle drew well under the tracked time
    df = frames([(R + 0.3 * BL, 0, 600), (0.5 * R, 0, 600)])
    a = layout().arena
    H, xe, ye = np.histogram2d(df.x_px, df.y_px, bins=60, range=[[a.cx - a.r, a.cx + a.r], [a.cy - a.r, a.cy + a.r]])
    X, Y = np.meshgrid((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2)
    old = H.T[(X - a.cx) ** 2 + (Y - a.cy) ** 2 <= a.r ** 2].sum() / FPS
    assert old < 15.0 and plots.heatmap_grid(df, layout())["drawn_s"] == 20.0


def test_point_far_outside_is_never_moved_in():
    # 1 s at 2 body lengths past the dish edge: not drawn, counted as left out, and named
    df = frames([(0.5 * R, 0, 600), (R + 2 * BL, 0, 60)])
    g = plots.heatmap_grid(df, layout())
    assert abs(g["left_out_s"] - 1.0) < 1e-9
    assert abs(g["drawn_s"] - 10.0) < 1e-9
    msgs = plots.heatmap_check(g, FPS)
    assert len(msgs) == 1 and "not draw" in msgs[0]


def test_figures_leave_positions_and_frames_unchanged(tmp_path):
    df = frames([(R + 0.3 * BL, 0, 300), (R + 2 * BL, 40, 30), (0.3 * R, 0, 300)])
    before = df.copy()
    info: dict = {}
    plots.plot_heatmap(df, layout(), tmp_path / "h.png", info=info)
    plots.plot_trajectory(df, layout(), tmp_path / "t.png")
    pd.testing.assert_frame_equal(df, before)  # a display fix never touches the data (or the measures from it)
    assert (tmp_path / "h.png").exists() and (tmp_path / "t.png").exists()
    assert abs(info["drawn_s"] - (info["tracked_s"] - info["left_out_s"])) <= 1 / FPS
    assert abs(info["left_out_s"] - 0.5) < 1e-9 and len(info["problems"]) == 1


def test_every_visited_square_has_a_color():
    # one frame in a square must not show white ("never there"): the color scale starts at one frame
    df = frames([(0.5 * R, 0, 600), (0.1 * R, 0, 1)])
    g = plots.heatmap_grid(df, layout())
    vmin = plots.heatmap_vmin(df)
    H = g["H"][np.isfinite(g["H"])]
    assert abs(vmin - 1 / FPS) < 1e-12
    assert not ((H > 0) & (H < vmin - 1e-12)).any()


def test_trajectory_frame_holds_every_position():
    # a tadpole 0.3 of the radius past the edge (a mark or a wild detection) is shown where it is, not cropped
    df = frames([(0.5 * R, 0, 600), (1.3 * R, 0, 30)])
    pad, outside_s = plots.frame_pad(df, layout(), fit_points=True)
    assert pad >= 0.3 * R and outside_s == 0.0
    assert plots.frame_pad(df, layout())[0] == 0.08 * R  # the other dish figures keep their frame


def test_nothing_is_written_on_the_dish(tmp_path, monkeypatch):
    # zone names go in the legend under the figure: on the dish a label covered the path and the heatmap squares
    # under it. The heatmap's squares are drawn over the zone tints, so they keep their colors.
    import matplotlib.figure

    from tadpole_behavior.arena import Zone

    quarter = np.array([[C, C], [C - R, C], [C - R, C + R], [C, C + R]], float)
    disc = np.column_stack([C + R * np.cos(np.linspace(0, 2 * np.pi, 90)), C + R * np.sin(np.linspace(0, 2 * np.pi, 90))])
    lay = ArenaLayout(Arena(C, C, R), zones=[Zone("light", quarter), Zone("dark", disc, rest=True)])
    df = frames([(0.5 * R, 0, 600), (R + 0.3 * BL, 0, 300)])
    seen = []
    save0 = matplotlib.figure.Figure.savefig

    def save(fig, *a, **k):
        seen.append(fig.axes[0])
        return save0(fig, *a, **k)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", save)
    plots.plot_heatmap(df, lay, tmp_path / "h.png")
    plots.plot_trajectory(df, lay, tmp_path / "t.png")
    for ax in seen:
        assert len(ax.texts) == 0  # no text inside the plot
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "light ROI: 25% of the dish" in labels and "dark: 75% of the dish" in labels
    heat = seen[0]
    tints = [p for p in heat.patches if p.get_fill() and p.get_alpha()]
    assert tints and max(p.get_zorder() for p in tints) < min(im.get_zorder() for im in heat.images)
