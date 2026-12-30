"""The preference tests the app knows, and which measures each one leaves out.

light_dark  (LvD)  a light quarter on a dark dish. Over the dark the tadpole cannot be seen, so the
                   time there is inferred and every movement measure describes the light only. Not
                   made, because they cannot be measured:
                   - circling and exploration of the whole dish (a lap, or the share of the dish
                     visited, cannot be followed when three quarters of the dish are unseen);
                   - movement inside the dark (distance, speed, swim starts, time at the wall and
                     time still there): they would come out as 0, which reads as "did not move".
green_light (GvL)  a green quarter on a light dish: the whole dish is seen. Not made: the hidden-zone
                   checks (they only mean something when a zone cannot be seen).

A light/dark video in which the tadpole CAN be seen over the dark (e.g. infrared light; the app
notices by itself) is analysed like a fully visible test: nothing is left out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Assay:
    key: str  # light_dark / green_light (as in tracking/runs/recommended_model.txt)
    short: str  # LvD / GvL (as in the lab's sheets)
    name: str  # plain name
    zones: frozenset
    roi: str  # the stimulus zone


ASSAYS = {
    "light_dark": Assay("light_dark", "LvD", "Light/dark", frozenset({"light", "dark"}), "light"),
    "green_light": Assay("green_light", "GvL", "Green/light", frozenset({"green", "light"}), "green"),
}

# made only when the whole dish can be seen
WHOLE_DISH = ("wall_laps", "wall_laps_clockwise", "wall_laps_anticlockwise", "circling_index", "arena_coverage",
              "spatial_evenness")
# movement inside one zone: not made for a zone where the tadpole cannot be seen
ZONE_MOVEMENT = ("distance_bl_{z}", "mean_speed_bl_s_{z}", "distance_mm_{z}", "mean_speed_mm_s_{z}", "swim_starts_per_min_{z}", "frac_time_stalled_{z}",
                 "frac_time_edge_{z}")
# checks of a zone that cannot be seen: only for tests that have one
HIDDEN_ZONE_QC = ("qc_frac_detections_in_hidden_zone", "qc_hidden_zone_seen")


def detect(zone_names) -> Assay | None:
    """The test shown by a dish with these zones, or None (custom zones)."""
    names = frozenset(str(z) for z in (zone_names or []))
    return next((a for a in ASSAYS.values() if a.zones == names), None)


def find(text: str | None) -> Assay | None:
    """An assay from its key, short name or plain name ('light_dark', 'LvD', 'Light/dark'), or None."""
    t = re.sub(r"[^a-z]", "", str(text or "").lower())
    for a in ASSAYS.values():
        if t in (re.sub(r"[^a-z]", "", a.key), a.short.lower(), re.sub(r"[^a-z]", "", a.name.lower())):
            return a
    return None


def not_measured(assay: Assay | None, hidden_zone: str | None) -> list[str]:
    """Measures that are not made for a trial of this test. hidden_zone: the zone the tadpole could
    not be seen in (None when the whole dish was seen)."""
    out: list[str] = []
    if hidden_zone:
        out += list(WHOLE_DISH) + [k.format(z=hidden_zone) for k in ZONE_MOVEMENT]
    elif assay is not None and assay.key != "light_dark":
        out += list(HIDDEN_ZONE_QC)
    return out


def drop_not_measured(metrics: dict, assay: Assay | None, hidden_zone: str | None) -> list[str]:
    """Remove the measures this test does not make from `metrics` (in place). Returns their names."""
    gone = [k for k in not_measured(assay, hidden_zone) if k in metrics]
    for k in gone:
        del metrics[k]
    return gone


def scope_note(assay: Assay | None, hidden_zone: str | None) -> str:
    """One plain sentence for the report: which test, and what is left out and why."""
    if assay is None:
        if hidden_zone:  # not_measured() leaves these out whatever the test: say so
            return (f"Zones not recognized as a light/dark or green/light dish. The tadpole cannot be seen over "
                    f"the {hidden_zone}, so the measures that need it there are not made: circling and "
                    f"exploration of the whole dish, and movement inside the {hidden_zone} (distance, speed, "
                    f"swim starts, time at the wall and time still there).")
        return "Zones not recognized as a light/dark or green/light dish: every measure was made."
    if hidden_zone:
        return (f"{assay.name} test ({assay.short}). The tadpole cannot be seen over the {hidden_zone}, so the "
                f"measures that need it there are not made: circling and exploration of the whole dish, and "
                f"movement inside the {hidden_zone} (distance, speed, swim starts, time at the wall and time still "
                f"there). All movement measures describe the {assay.roi} only.")
    if assay.key == "light_dark":
        return (f"{assay.name} test ({assay.short}). The tadpole could be seen over the dark too (e.g. infrared "
                "light), so the whole dish was analyzed and every measure was made.")
    return f"{assay.name} test ({assay.short}). The whole dish is seen, so every movement measure covers the whole dish."
