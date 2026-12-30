"""lookalike.rest_unseen: an unseen stretch is resting only while the video still shows the tadpole,
unchanged, where it was last seen at rest."""
import numpy as np
import pandas as pd

from tadpole_behavior.lookalike import rest_unseen

FPS, BL, N = 10.0, 40.0, 300
REST, AWAY = (100.0, 100.0), (400.0, 400.0)


def video(where):
    """where(i) -> (x, y) of the tadpole in window frame i, or None (not in the picture)."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:500, 0:500]

    def read(i):
        im = 120 + rng.normal(0, 2, (500, 500))
        p = where(i)
        if p is not None:
            im[((xx - p[0]) / 14) ** 2 + ((yy - p[1]) / 8) ** 2 <= 1] = 40  # the dark head
        return np.clip(im, 0, 255).astype(np.uint8)

    return read


def frames(where, seen):
    pos = np.array([where(i) if seen[i] else (np.nan, np.nan) for i in range(N)], float)
    df = pd.DataFrame({"frame": np.arange(N), "valid": seen, "head_x_px": pos[:, 0], "head_y_px": pos[:, 1]})
    df.attrs.update(fps=FPS, body_length_px=BL)
    return df


def seen_mask():
    s = np.ones(N, bool)
    s[60:180] = False  # 12 s unseen after resting at REST; seen again far away from frame 180
    return s


def test_rests_the_whole_stretch():
    where = lambda i: REST if i < 180 else AWAY  # noqa: E731
    rest, tab = rest_unseen(frames(where, seen_mask()), video(where), 0)
    assert rest[60:180].all() and not rest[:60].any() and not rest[180:].any()
    assert "rested the whole stretch" in set(tab["why"])


def test_stops_when_it_swims_off():
    # swims off 6 s into the stretch, unseen, and keeps swimming (seen again swimming from frame 180)
    where = lambda i: REST if i < 120 else (300.0 + 40 * np.cos(i / 3), 350.0 + 40 * np.sin(i / 3))  # noqa: E731
    rest, _ = rest_unseen(frames(where, seen_mask()), video(where), 0)
    assert rest[60:110].all()  # up to the last look before it left
    assert not rest[121:180].any()


def test_found_resting_where_it_is_seen_again():
    # swims off unseen and lies still at the far spot, where it is seen again: the walk back from that sighting
    where = lambda i: REST if i < 120 else AWAY  # noqa: E731
    rest, _ = rest_unseen(frames(where, seen_mask()), video(where), 0)
    assert rest[60:110].all() and rest[130:180].all()


def test_left_out_frames_stay_out():
    where = lambda i: REST if i < 180 else AWAY  # noqa: E731
    skip = np.zeros(N, bool)
    skip[60:180] = True  # a person decided 'leave out'
    rest, _ = rest_unseen(frames(where, seen_mask()), video(where), 0, skip=skip)
    assert not rest.any()


def test_not_resting_when_last_seen_moving():
    path = lambda i: (100.0 + 3 * i, 100.0) if i < 60 else AWAY  # noqa: E731 - swimming when lost
    rest, _ = rest_unseen(frames(path, seen_mask()), video(lambda i: None if 60 <= i < 180 else path(i)), 0)
    assert not rest.any()


# ---- rest_zones: a rest the analysis left without a zone takes the zone where the tadpole lies
from tadpole_behavior.lookalike import rest_zones  # noqa: E402


def _z(s):
    return np.array(["" if c == "." else {"L": "light", "D": "dark", "G": "green"}[c] for c in s], dtype=object)


def test_rest_without_zone_takes_the_zone_it_was_seen_in():
    zone = _z("LLL....LL")
    valid = np.array([c != "." for c in "LLL....LL"])
    rest = np.array([c == "r" for c in "...rr...."])
    z, filled = rest_zones(zone, valid, rest)
    assert list(z) == list(_z("LLLLL..LL"))
    assert filled.tolist() == rest.tolist()


def test_rest_found_from_the_sighting_after_takes_that_zone():
    zone = _z("DDD....GG")
    valid = np.array([c != "." for c in "DDD....GG"])
    rest = np.array([c == "r" for c in ".....rr.."])
    z, _ = rest_zones(zone, valid, rest)
    assert list(z) == list(_z("DDD..GGGG"))


def test_zones_already_set_are_kept_and_hidden_or_two_zone_rests_left():
    zone = _z("LL..DDG")  # frames 2-3 unzoned, 4-5 put in the dark by the hidden-zone rule
    valid = np.array([True, True, False, False, False, False, True])
    rest = np.array([False, False, True, True, True, True, False])  # ends seen in light and green: no single spot
    z, filled = rest_zones(zone, valid, rest, hidden="dark")
    assert list(z) == list(zone) and not filled.any()
    zone2 = _z("DD..LL")  # a rest found from a sighting in the hidden zone is not placed
    valid2 = np.array([True, True, False, False, True, True])
    rest2 = np.array([False, False, True, False, False, False])
    z2, filled2 = rest_zones(zone2, valid2, rest2, hidden="dark")
    assert list(z2) == list(zone2) and not filled2.any()


def test_nan_zone_counts_as_none():
    zone = np.array(["light", np.nan, np.nan, "light"], dtype=object)
    z, filled = rest_zones(zone, [True, False, False, True], [False, True, True, False])
    assert list(z) == ["light"] * 4 and filled.sum() == 2
