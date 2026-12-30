"""Group reports: light/dark swimming panels say "in the light only", and turning bias needs
at least MIN_TURNS turns."""
import numpy as np
import pandas as pd

from tadpole_behavior.compare_groups import LIGHT_ONLY_LABEL, MIN_TURNS, blank_unreliable, compare

HIDDEN = "visible area only (the dark is hidden)"


def summary(scope: str = HIDDEN) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 12
    return pd.DataFrame({
        "trial": [f"t{i}" for i in range(n)], "group": ["a"] * 6 + ["b"] * 6,
        "roi_frac_time": rng.uniform(0.1, 0.9, n), "roi_n_visits": rng.integers(5, 40, n),
        "mean_speed_mm_s": rng.uniform(5, 30, n), "total_distance_mm": rng.uniform(1000, 8000, n),
        "turn_laterality_index": rng.uniform(-1, 1, n), "n_turns": [2, 30, 40, 9, 25, 50, 10, 33, 1, 44, 60, 12],
        "visible_time_s": [400.0] * n, "analysis_scope": [scope] * n})


def test_turning_bias_needs_enough_turns():
    df = blank_unreliable(summary())
    few = df["n_turns"] < MIN_TURNS
    assert df.loc[few, "turn_laterality_index"].isna().all()
    assert df.loc[~few, "turn_laterality_index"].notna().all()


def test_light_dark_swimming_named_in_the_light_only():
    res, _, notes = compare(blank_unreliable(summary()), "group")
    names = dict(zip(res["column"], res["measure"]))
    assert names["mean_speed_mm_s"].endswith(LIGHT_ONLY_LABEL)
    assert names["total_distance_mm"].endswith(LIGHT_ONLY_LABEL)
    assert not names["roi_n_visits"].endswith(LIGHT_ONLY_LABEL)  # bouts are ROI (light) visits, seen anyway
    assert not names["roi_frac_time"].endswith(LIGHT_ONLY_LABEL)
    assert any("in the light only" in n for n in notes) and any(f"{MIN_TURNS} turns" in n for n in notes)


def test_green_light_names_unchanged():
    res, _, notes = compare(blank_unreliable(summary(scope="whole dish")), "group")
    assert not any(str(m).endswith(LIGHT_ONLY_LABEL) for m in res["measure"])
    assert not any("in the light only" in n for n in notes)
