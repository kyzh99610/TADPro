"""A mark on the dish that the model takes for a tadpole now and then: detections that flicker on
and off at one fixed spot. A resting tadpole must not trigger it."""

import numpy as np

from tadpole_behavior.preprocess import flicker_spot


def _track(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    body = np.column_stack([500 + 200 * np.cos(t / 300), 500 + 200 * np.sin(t / 300)])  # swimming
    return body + rng.normal(0, 0.5, body.shape), np.full(n, 0.95)


def test_flickering_mark_is_found():
    body, sc = _track()
    rng = np.random.default_rng(1)
    # the real tadpole is out of sight (hidden) 40% of the time; a speck at (900, 300) is detected
    # in 1-2 frame bursts during that time, at ~0.6
    hidden = np.zeros(len(body), bool)
    hidden[2000:4400] = True
    body[hidden] = np.nan
    sc[hidden] = np.nan
    blips = np.flatnonzero(hidden)[rng.random(hidden.sum()) < 0.4]
    body[blips] = [900.0, 300.0]
    sc[blips] = 0.6
    fs = flicker_spot(body, sc, bl=50.0)
    assert fs is not None and abs(fs["x"] - 900) < 1 and abs(fs["y"] - 300) < 1
    assert fs["flicker"] > 0.5 and fs["mask"].sum() == len(blips)


def test_resting_tadpole_is_not_a_look_alike():
    body, sc = _track()
    body[1000:3500] = [700.0, 650.0]  # rests (continuously detected) for 2500 frames
    sc[1000:3500] = 0.7
    assert flicker_spot(body, sc, bl=50.0) is None
