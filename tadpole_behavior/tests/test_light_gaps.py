"""light_gaps: the video tells whether an unseen stretch between two sightings in the light was spent
there or in the dark."""
import numpy as np
import pandas as pd
import pytest

from tadpole_behavior.arena import Arena, ArenaLayout, Zone, sector_polygon
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.light_gaps import decide

FPS, BL, N, C, R = 10.0, 30.0, 600, 200.0, 150.0
SPOT = (C - 70.0, C + 70.0)  # in the light quarter
MARK = (C - 40.0, C + 110.0)  # a spot on the dish, 1.7 body lengths from it


def layout():
    a = Arena(C, C, R)
    return ArenaLayout(a, [Zone("light", sector_polygon(a, 90, 180)), Zone("dark", a.polygon(), rest=True)])


def video(there, mark=lambda i: False):
    """read(i): the light quarter with the tadpole at SPOT in the frames there(i); in the dark it is not to be seen."""
    lay, rng = layout(), np.random.default_rng(0)
    yy, xx = np.mgrid[0:400, 0:400]
    light = lay.zones[0].contains(np.column_stack([xx.ravel(), yy.ravel()])).reshape(400, 400)

    def read(i):
        im = np.where(light, 200.0, 40.0) + rng.normal(0, 2, (400, 400))
        for where, shown in ((SPOT, there(i)), (MARK, mark(i))):
            if shown:
                im[((xx - where[0]) / 14) ** 2 + ((yy - where[1]) / 7) ** 2 <= 1] = 90
        return np.clip(im, 0, 255).astype(np.uint8)

    return read


def table(gap_zone="light"):
    """Seen in the light until frame 200 and from 300 to 400; unseen between, in the dark from 400 on."""
    seen = np.zeros(N, bool)
    seen[:200] = seen[300:400] = True
    zone = np.where(seen, "light", "dark").astype(object)
    zone[200:300] = gap_zone
    pos = np.where(seen[:, None], SPOT, np.nan)
    df = pd.DataFrame({"zone": zone, "zone_pt_x_px": pos[:, 0], "zone_pt_y_px": pos[:, 1], "zone_inferred": ~seen,
                       "zone_stayed": False, "zone_bridged": False})
    df.loc[200:299, "zone_bridged"] = True
    df.attrs.update(fps=FPS, body_length_px=BL)
    return df


def run(there, gap_zone="light", cut_off=False, mark=lambda i: False):
    params = AnalysisParams()
    params.zones.hidden_zone = "dark"
    log = []
    df, info = decide(table(gap_zone), layout(), params, video(there, mark), 0, (400, 400), cut_off, log)
    return df, info, log


def test_an_empty_light_is_time_in_the_dark():
    df, info, log = run(lambda i: i < 200 or 300 <= i < 400)
    assert (df["zone"][200:300] == "dark").all() and info["dark_s"] == pytest.approx(10.0)
    assert not df["zone_bridged"].any() and df["zone_by_video"][200:300].all() and not df["zone_by_video"][:200].any()
    assert info["looked"] == 1 and not info["undecided"] and log[0]["seconds"] == 10.0


@pytest.mark.parametrize("before", ["light", ""])  # counted as light already, or left out of the PI
def test_a_tadpole_the_model_lost_in_the_light_stays_there(before):
    df, info, _ = run(lambda i: i < 400, before)
    assert (df["zone"][200:300] == "light").all() and info["dark_s"] == 0
    assert info["light_s"] == pytest.approx(0.0 if before else 10.0)


def test_leaving_part_way_through_the_stretch():
    df, info, _ = run(lambda i: i < 240 or 300 <= i < 400)
    z = df["zone"].to_numpy(str)
    assert (z[200:235] == "light").all() and (z[245:300] == "dark").all()


def test_a_mark_that_fades_is_not_the_tadpole():
    # (the spot is there until frame 400, so it shows against the empty light, in every frame before the stretch too)
    df, _, _ = run(lambda i: i < 200 or 300 <= i < 400, mark=lambda i: i < 400)
    assert (df["zone"][200:300] == "dark").all()


def test_what_the_video_cannot_tell_stays_as_it_was():
    df, info, log = run(lambda i: i < 200 or 300 <= i < 400, cut_off=True)  # the light goes on beyond the picture
    assert (df["zone"][200:300] == "light").all() and info["undecided"] == 1 and "cuts off" in log[0]["note"]
    df, info, log = run(lambda i: False)  # the frames where the model saw it show nothing: a video of something else
    assert (df["zone"][200:300] == "light").all() and info["undecided"] == 1 and "does not show" in log[0]["note"]


def test_without_a_hidden_zone_nothing_is_looked_at():
    df, info = decide(table(), layout(), AnalysisParams(), None, 0, (400, 400))
    assert info["looked"] == 0 and "zone_by_video" not in df


# ---- counted as dark, lost and found again at the wall within a moment
WALL = (C - 136.0, C + 26.0)  # in the light, on the dish wall, near the light/dark border


def at_wall(there, a=250, b=265, spot=WALL, tail=False):
    """Seen in the light at `spot` until frame 400 but for a..b (counted as dark); in the dark from 400 on."""
    lay, rng = layout(), np.random.default_rng(0)
    yy, xx = np.mgrid[0:400, 0:400]
    light = lay.zones[0].contains(np.column_stack([xx.ravel(), yy.ravel()])).reshape(400, 400)

    def read(i):
        im = np.where(light, 200.0, 40.0) + rng.normal(0, 2, (400, 400))
        if there(i):
            w, h, dark = (9, 3, 150) if tail and a <= i < b else (14, 7, 90)
            im[((xx - spot[0]) / w) ** 2 + ((yy - spot[1]) / h) ** 2 <= 1] = dark
        return np.clip(im, 0, 255).astype(np.uint8)

    seen = np.arange(N) < 400
    seen[a:b] = False
    pos = np.where(seen[:, None], spot, np.nan)
    df = pd.DataFrame({"zone": np.where(seen, "light", "dark").astype(object), "zone_pt_x_px": pos[:, 0],
                       "zone_pt_y_px": pos[:, 1], "zone_inferred": ~seen, "zone_stayed": False, "zone_bridged": False})
    df.attrs.update(fps=FPS, body_length_px=BL)
    params = AnalysisParams()
    params.zones.hidden_zone = "dark"
    df, info = decide(df, lay, params, read, 0, (400, 400))
    return df["zone"].to_numpy(str)[a:b] if "zone" in df else None, info, df


def test_lost_at_the_wall_for_a_moment_is_not_a_trip_into_the_dark():
    z, info, df = at_wall(lambda i: i < 400)
    assert (z == "light").all() and info["wall_n"] == 1 and info["wall_s"] == pytest.approx(1.5)
    assert info["light_s"] == 0 and info["looked"] == 0  # told apart from the stretches of the first check
    assert not df["zone_inferred"][250:265].any() and df["zone_inferred"][400:].all()


def test_a_real_quick_trip_along_the_wall_stays_one():
    z, info, _ = at_wall(lambda i: i < 250 or 265 <= i < 400)
    assert (z == "dark").all() and info["wall_looked"] == 1 and info["wall_n"] == 0
    z, info, _ = at_wall(lambda i: i < 256 or 265 <= i < 400)  # gone for the second half: not shortened either
    assert (z == "dark").all() and info["wall_s"] == 0


def test_only_a_tail_in_the_light_is_not_the_tadpole_in_the_light():
    z, info, _ = at_wall(lambda i: i < 400, tail=True)
    assert (z == "dark").all() and info["wall_n"] == 0


def test_lying_across_the_border_stays_as_it_was():
    z, info, _ = at_wall(lambda i: i < 400, spot=(C - 137.0, C + 5.0))
    assert (z == "dark").all() and info["wall_looked"] == 1 and info["wall_n"] == 0


def test_away_from_the_wall_or_longer_it_stays_as_it_was():
    assert at_wall(lambda i: i < 400, spot=SPOT)[1]["wall_looked"] == 0
    assert at_wall(lambda i: i < 400, a=250, b=310)[1]["wall_looked"] == 0  # 6 s
