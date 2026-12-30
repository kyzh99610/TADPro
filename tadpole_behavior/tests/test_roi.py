"""ROI-specific behaviour (25% quadrant light/green ROI) and paper-derived metrics."""

from importlib import resources

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior.arena import Arena, Zone, auto_zones, border_signed_distance, detect_arena, sector_polygon
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.events import border_episodes
from tadpole_behavior.metrics import annotate_events
from tadpole_behavior.pipeline import analyze_pose
from tadpole_behavior.synthetic import roi_mask, simulate


def test_border_episodes():
    band = 1.0
    # far out -> near -> cross in (entered); far in -> near -> back in (returned);
    # far in -> near -> out (exited); far out -> near -> back out (rejected)
    sd = np.array([-3, -0.5, 0.5, 3, 3, 0.5, 3, 0.5, -0.5, -3, -0.5, -3], float)
    inside = sd > 0
    c = border_episodes(sd, inside, band)
    assert c == {"entered": 1, "returned": 1, "exited": 1, "rejected": 1}


def test_border_signed_distance_ignores_wall():
    a = Arena(0, 0, 100)
    q = Zone("light", sector_polygon(a, 0, 90))  # +x/+y quadrant (image coords)
    d = border_signed_distance(np.array([[50.0, 10.0], [50.0, -10.0], [95.0, 95.0 * 0]]), q, a)
    assert d[0] == pytest.approx(10, abs=0.5)  # inside, 10 px from the y=0 border
    assert d[1] == pytest.approx(-10, abs=0.5)  # outside
    # a point near the dish wall but far from the stimulus border is not "near the border"
    assert abs(border_signed_distance(np.array([[60.0, 60.0]]), q, a)[0]) > 50


def test_hovering_vs_quiescent():
    fps = 30
    n = 300
    t = np.arange(n) / fps
    df = pd.DataFrame({
        "speed_bl_s": np.zeros(n),
        "tail_sd_bl": np.r_[np.full(150, 0.2), np.full(150, 0.005)],  # tail moving, then still
    })
    df.attrs.update(fps=fps)
    out = annotate_events(df, AnalysisParams())
    assert out["hovering"][:140].all() and not out["hovering"][160:].any()
    assert out["quiescent"][160:].all() and not out["quiescent"][:140].any()
    assert not out["swimming"].any()


def test_preset_loads():
    text = resources.files("tadpole_behavior").joinpath("presets/quadrant_roi_15min.yaml")
    p = AnalysisParams.load(str(text))
    assert p.start_s == 60 and p.end_s == 960 and p.zones.assign_by == "head"


@pytest.fixture(scope="module")
def quadrant_trial():
    return simulate(duration_s=300, seed=7, roi="quadrant", assay="light_dark")


def test_quadrant_roi_metrics(quadrant_trial):
    t = quadrant_trial
    arena = detect_arena(t.background, t.arena.diameter_mm)
    layout = auto_zones(t.background, arena)
    assert "sector fit" in layout.notes
    res = analyze_pose(t.pose, layout, AnalysisParams(), "q", None)
    m = res.metrics
    assert m["roi_zone"] == "light" and m["preference_pair"] == "light_vs_dark"
    assert m["roi_area_frac"] == pytest.approx(0.25, abs=0.02)
    # ROI occupancy from the head (eye midpoint) matches the simulated ground truth
    th = np.radians(t.true_heading)
    head = t.true_position + np.column_stack([np.cos(th), -np.sin(th)]) * 0.15 * t.bl_px
    truth = roi_mask(head[:, 0], head[:, 1], t.arena, "quadrant").mean()
    assert m["roi_frac_time"] == pytest.approx(truth, abs=0.03)
    # area-corrected PI is consistent with the raw fraction: PI = (4p - 1) / (2p + 1) for 25/75
    p = m["roi_frac_time"]
    assert m["preference_index"] == pytest.approx((4 * p - 1) / (2 * p + 1), abs=0.02)
    assert m["roi_n_samples"] == 4 and 0 <= m["roi_sampled_frac"] <= 1
    for k in ("roi_entries_per_min", "roi_median_visit_s", "control_frac_time",
              "roi_border_approaches_from_outside", "roi_border_rejection_frac", "qc_frac_missing_light",
              "frac_time_hovering", "frac_time_quiescent"):
        assert k in m, k
    # every border-mediated entry is an ROI entry
    assert m["roi_border_entries"] <= m["n_entries_light"] + 1
    # synthetic dropouts are more frequent... nothing to assert; but QC values are fractions
    assert 0 <= m["qc_frac_missing_light"] <= 1


def test_head_vs_position_assignment(quadrant_trial):
    t = quadrant_trial
    layout = auto_zones(t.background, detect_arena(t.background))
    r_head = analyze_pose(t.pose, layout, AnalysisParams(), "h", None)
    p = AnalysisParams()
    p.zones.assign_by = "position"
    r_pos = analyze_pose(t.pose, layout, p, "p", None)
    # The head leads the body across borders, so frame labels differ around crossings
    # (totals can be equal: the head enters earlier but also leaves earlier).
    zh, zpos = r_head.frames["zone"].to_numpy(), r_pos.frames["zone"].to_numpy()
    differ = (zh != zpos).mean()
    assert 0 < differ < 0.05
    # with assign_by=head, labels follow the head landmark
    f = r_head.frames
    raw = layout.assign(f[["head_x_px", "head_y_px"]].to_numpy())
    assert (raw == zh).mean() > 0.98
    assert abs(r_head.metrics["roi_frac_time"] - r_pos.metrics["roi_frac_time"]) < 0.05
