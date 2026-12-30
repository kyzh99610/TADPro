"""The five preference classes: fixed limits. Indifferent 0.20-0.30 in both tests (chance 0.25,
set by the ROI, +/- the program's measurement error); extremes per test (Barrus et al. 2026)."""
import pytest

from tadpole_behavior.profiles import INDIFFERENT, class_limits_text, preference_class


def test_indifferent_band_is_chance_plus_minus_measurement_error():
    assert INDIFFERENT == (0.20, 0.30)


@pytest.mark.parametrize("pi,lvd,gvl", [
    (0.05, "extreme avoider", "extreme avoider"),
    (0.065, "extreme avoider", "avoider"),        # extremes differ by test: GvL <= 0.06, LvD <= 0.07
    (0.15, "avoider", "avoider"),
    (0.20, "indifferent", "indifferent"),         # the band is the same in both tests
    (0.25, "indifferent", "indifferent"),
    (0.30, "indifferent", "indifferent"),
    (0.324, "preferrer", "preferrer"),            # a modest preference is a preference
    (0.65, "preferrer", "extreme preferrer"),     # GvL >= 0.61, LvD >= 0.78
    (0.80, "extreme preferrer", "extreme preferrer"),
])
def test_cascade(pi, lvd, gvl):
    assert preference_class(pi, "LvD") == lvd
    assert preference_class(pi, "GvL") == gvl


def test_no_pi_no_class():
    assert preference_class(None) == "" and preference_class(float("nan")) == ""


def test_limits_text():
    t = class_limits_text("GvL")
    assert "indifferent 0.20-0.30" in t and "extreme preferrer >= 0.61" in t
