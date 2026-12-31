"""Analysis parameters.

All behavioral thresholds are expressed in **body lengths (BL)** and **seconds** so the
same settings work across camera setups, zoom levels and developmental stages.
Outputs are additionally reported in millimetres when the arena diameter is known.

The dataclasses below are the single source of truth for defaults; the commented
template in ``configs/analysis_default.yaml`` mirrors them (a test checks this).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class NodeRoles:
    """Which skeleton nodes define each body landmark (lists are averaged)."""

    head: list[str] = field(default_factory=lambda: ["left eye", "right eye"])
    head_fallback: list[str] = field(default_factory=lambda: ["melanocyte"])
    body: list[str] = field(default_factory=lambda: ["gut"])
    tail: list[str] = field(default_factory=lambda: ["tail end"])
    # optional: a point halfway along the tail; with it the tail's curvature is measured
    # (tail_curve_deg). Skeletons without it simply leave those metrics empty.
    tail_mid: list[str] = field(default_factory=lambda: ["tail mid"])
    left_eye: str = "left eye"
    right_eye: str = "right eye"
    # Point used for position (zones, thigmotaxis, speed):
    #   "head_body_mid" (default), "head", "body", "all_nodes"
    position: str = "head_body_mid"


@dataclass
class CleaningParams:
    min_point_score: float = 0.2  # points below this SLEAP confidence are discarded
    # A "run" = consecutive frames with a detection (gaps up to max_gap_s bridged). Runs whose
    # MEDIAN whole-detection score is below this are dropped: the model is unsure the whole
    # time, e.g. a scratch or bubble on the dish rim. A real tadpole scores ~0.95. 0 = off.
    min_run_score: float = 0.6
    # ...but a continuous stretch (no gap over 2 frames) inside such a run, at least this long and
    # with a median score of at least keep_confident_score, is the real tadpole and is kept. A
    # look-alike flickering on and off can chain a long run around the tadpole's own visits. Not shorter than 0.5 s: marks on
    # the dish wall reach 0.85 for up to ~0.4 s at a time. 0 = off.
    keep_confident_s: float = 0.5
    keep_confident_score: float = 0.85
    max_gap_s: float = 0.35  # gaps up to this long are linearly interpolated
    smooth_window_s: float = 0.2  # Savitzky-Golay window (0 disables smoothing)
    # the same for the bend of the body and the tail: the tail beats 8-12 times a second (seen in the
    # raw points at 24, 30 and 60 fps), which 0.2 s of smoothing takes out (2% of the swing left at 8 Hz)
    tail_smooth_window_s: float = 0.08
    max_jump_bl: float = 1.5  # frame-to-frame jumps larger than this are outliers
    # The track jumping away (> max_jump_bl), staying at most this long and jumping back is a
    # look-alike winning for a few frames, not swimming: those frames are dropped.
    max_excursion_s: float = 0.5
    # A fixed spot where detections FLICKER on and off at low confidence is a mark on the dish
    # that the model sometimes takes for a tadpole (see preprocess.flicker_spot). It is always
    # reported (qc_flicker_spot_frac + a warning); true = also leave those detections out.
    drop_flicker_spots: bool = False
    # A spot where a look-alike HELD the track (review.stuck_spots: >= 60 s in all, beyond the dish wall, or
    # low-confidence and strongly bent, or returned to 100+ times). It is
    # always listed to check; true = the frames at that spot are "not seen" (the pose is cleaned and measured
    # again without them), and on light/dark videos they count as the hidden zone (dark): the mark is only
    # picked up while the real tadpole is out of sight. false = the earlier behaviour.
    drop_stuck_spots: bool = True
    # The video check of every spot the track sat on for 10 s or more (lookalike.py): a spot that looks
    # the same in the video while the tadpole swims elsewhere (or is in the video's background picture) is a mark,
    # shadow or glare, not the tadpole; its frames are "not seen", found before the gap rules (so it cannot anchor
    # "rested unseen" or bridged time), and listed to check as corrected. Needs the video;
    # without it nothing changes. false = the earlier behaviour.
    check_spots_in_video: bool = True
    # The video check of every burst of detections out of nowhere (lookalike.island_look_alikes): at
    # most 10 s of detections with unseen time on both sides. A tadpole cannot vanish and reappear elsewhere without
    # being seen on the way unless it was out of sight, so such a burst is either the real tadpole briefly seen or a
    # mark picked up while the tadpole is out of sight. A burst whose head stays put (within 0.5 body lengths) is
    # compared in the video with nearby frames where the tadpole is clearly elsewhere: a mark looks the same, a
    # tadpole does not. A moving burst is never taken for a mark (a very pale tadpole can look like one in the
    # video). A mark's bursts are "not seen", before the gap rules (so they cannot anchor bridged or inferred time).
    # Needs the video; without it nothing changes.
    # false = the earlier behaviour.
    check_islands_in_video: bool = True
    # A piece of the track far too small to be the tadpole (lookalike.small_look_alikes): the track
    # jumped there several body lengths faster than a tadpole swims (or the tadpole reappeared there 1.5 BL or more
    # from where it was last seen), stayed put at low confidence (< 0.6), and in 80 % or more of its detections the
    # eye distance and the length were under 0.6x the tadpole's own; at least 0.5 s (a shorter jump-and-back is
    # cleaning.max_excursion_s's). An example: water bubbles that drift, which the video checks above let pass.
    # The frames are "not seen", before the gap rules, each listed in the times to check.
    # Needs no video. false = the earlier behavior.
    drop_small_lookalikes: bool = True
    # A still burst of 0.5 s or less the track JUMPS to or from (1.5 BL or more, faster than max_speed_bl_s) and does
    # not come back from to where it left (so max_excursion_s keeps it: the tadpole was lost after it, or had moved) is
    # a mark, not the tadpole (lookalike.jump_look_alikes): a speck, bump
    # or droplet in the rim, the equipment beside the dish seen through it, a speck in the water, drifting
    # bubbles. They can make false 1-6 frame ROI visits in light/dark. A head dip or a fast swim is followed frame by frame and never jumps; short visits out of nowhere
    # (unseen before and after) are not touched. The frames are "not seen", before the gap rules, each listed in the
    # times to check. Needs no video. false = the earlier behavior.
    drop_jump_bursts: bool = True
    # A look-alike's frames are found from the smoothed head, so a few frames at each end of a stretch on the mark
    # escaped and were then smoothed with the real track into places that are neither. true = also
    # drop the short runs (under 1 s) whose raw detection sits on the same look-alike next to its dropped frames,
    # unless the run is the tadpole (lookalike.add_raw_leftovers); and look in the video once at each short run a
    # look-alike dropped unseen, giving it back where it is the tadpole (it swam past its mark;
    # lookalike.keep_seen_short_runs). "The tadpole" = detected with median confidence >= min_run_score and on the
    # spot in the video (lookalike.SpotLooks). false = the earlier behavior.
    drop_lookalike_leftovers: bool = True
    # A tadpole the model loses while it lies still is often still plainly there in the video (e.g.
    # head-up against the sloping wall). true = every unseen stretch next to a sighting where the head stayed put
    # for 1 s is looked at in the video, once a second, at that spot: while the square there still shows the tadpole
    # and has not changed, it is resting unseen (lookalike.rest_unseen). Those frames count as still, speed 0, in
    # Time still, Time swimming, Average speed and Swim starts per minute; positions stay missing (heatmaps, paths
    # and distance are unchanged). Frames a person decided to leave out stay out. Needs the
    # video; without it nothing changes. false = the earlier behavior.
    check_rest_in_video: bool = True
    # Light/dark: the model loses the tadpole in the light for 1 s or more and finds it in the light again. Did it stay
    # there, or slip into the dark and come back? true = the video is looked at: the light empty = time in the dark, the
    # tadpole's dark shape in it = time in the light (light_gaps.py). Before, such a stretch counted
    # as light whenever one end lay away from the border, also where the video shows an empty light. Not decided where the video cuts
    # off a part of the light. The other way round, too: lost and found again at the wall within 5 s and
    # counted as a trip into the dark, but the video shows the tadpole's body in the light all along: light, one bout.
    # Needs the video; without it nothing changes. false = the earlier behavior.
    check_light_gaps_in_video: bool = True
    # Did the camera's picture freeze (one still image while the sound runs on)? true = one picture per second is compared
    # with the one before. Stuck to the end: the trial ends at the moment the picture froze, as if the video ended there,
    # and the database leaves it out of group comparisons (frozen.py). Hung and came back (video_health.py): that time was not filmed, so it counts in no zone and in
    # no movement measure; more than 20 s in all = left out of group comparisons, too. Needs the video; without it
    # nothing changes. false = the earlier behavior.
    check_frozen_picture: bool = True
    # The camera sank in its mount or the dish slid during the trial: true = where
    # it moved by 1 mm or more and stayed there, the track and every picture taken from the video are moved back to where
    # the dish outline was drawn, so the outline and the ROI border fit in every second (video_health.camera_path, added
    # Dec 30, 2024). Needs the video; without it nothing changes. false = the earlier behavior.
    follow_camera: bool = True
    # Where the analysis had left such a rest out of the PI (a lost stretch with no zone), it gets the zone of the spot
    # where the tadpole lies (the zone of the sighting the rest was found from), as positions found by a person do.
    # Rests in the hidden zone never count (the dark of light/dark: a spot on the border can't be placed), and a rest
    # whose two ends were seen in different zones is left without one. false = rests keep no zone.
    rest_gives_zone: bool = True
    # Detections whose gut lies more than this many body lengths OUTSIDE the dish's inner edge
    # are not the tadpole: objects or printed marks beside the dish, glare on the rim, the
    # tadpole's mirror image in the dish wall. A real tadpole pressed against the sloping wall
    # appears up to ~0.8 BL outside the fitted bottom edge;
    # false ones sit further out. 0 = off.
    max_outside_dish_bl: float = 1.0
    # Tracked with two detections per frame (-n 2): where the stronger one lies outside the dish (as above)
    # and the second one inside it, the second is the tadpole and is used (preprocess.second_inside_dish): an object beside the dish can score higher than the tadpole on the bright green. false = the earlier behavior.
    second_inside_dish: bool = True
    # Unseen stretches of up to fill_max_s filled from the video (video_fill.py): the tadpole's
    # dark shape against the empty dish (the median of frames 2-12 s around), followed forward from the last
    # sighting and backward from the next; a frame is filled only where both directions picked the same shape.
    # Why: the model can miss whole light -> green crossings along the rim channel over the green, which were
    # then left out of the ROI share. Checked by blanking out crossings the model did see. Not past the model's own rim (the wall's reflection). Not in tests with an area the
    # tadpole cannot be seen over (the dark of light/dark). false = the earlier behavior.
    fill_from_video: bool = True
    fill_max_s: float = 10.0
    # Fastest believable swimming speed: real top speeds
    # 8-18 BL/s; higher "speeds" are the track jumping to a look-alike. Gaps are not filled
    # across a jump the tadpole could not have swum in the time, and speed samples above this
    # are blanked. 0 = off.
    max_speed_bl_s: float = 30.0
    fix_eye_swaps: bool = True
    # Body length = this percentile of the head->gut->tail path length. A high percentile
    # avoids underestimating BL when stage 48/49 tadpoles hover head-down (foreshortened).
    body_length_percentile: float = 90.0
    # Used only when the tadpole is (almost) never detected in the window, e.g. a light/dark
    # trial spent entirely in the dark: body length from the dish scale (needs the dish
    # diameter), so the trial is still analysed (ROI time 0) instead of failing. Stage 47/48
    # tadpoles are ~7 mm long.
    nominal_body_length_mm: float = 7.0
    # Measurement fixes of 2024-11-19 (each one's old value, in OLD_CLEANING, gives the results
    # made before):
    # Which point the look-alike excursion check follows: "visible" = the median of the detection's
    # visible points (exists whenever any point does, as in the outside-dish check); "body" (old) = the
    # gut point only, so a look-alike that kept the eyes but lost the gut point was never checked.
    excursion_points: str = "visible"
    # true: the two rules written in frames (the gap allowed inside a kept confident stretch, the
    # run length that counts as a flicker) are converted to seconds at the frame rate they were tuned
    # at (59.94 fps), so a 30 fps video gets the same time, not the same frame count; false = old.
    frame_rules_in_seconds: bool = True
    # nodes.position head_body_mid with only one of head / gut point seen: "offset" = that point plus
    # half the head->gut vector of the nearest frame (same run of sightings) with both, i.e. where
    # the midpoint was; "jump" (old) = the point itself, a half-body jump that made false swim starts.
    position_fallback: str = "offset"
    # true: a point is only removed as an isolated jump if the sightings before and after it are
    # within max_gap_s of it (one real sighting between two long gaps is kept); false = old.
    jump_neighbours_within_gap: bool = True
    # true: the analysis window (start_s / end_s) is found from the video's own frame timestamps
    # when they are known (videos that drop frames: frame / fps runs late); false (old) = frame / fps.
    window_by_timestamps: bool = True


# The cleaning settings' values before the 2024-11-19 measurement fixes: settings with these
# reproduce the earlier results exactly, e.g. AnalysisParams.from_dict({"cleaning": OLD_CLEANING}).
OLD_CLEANING = {
    "excursion_points": "body",
    "frame_rules_in_seconds": False,
    "position_fallback": "jump",
    "jump_neighbours_within_gap": False,
    "window_by_timestamps": False,
}


@dataclass
class SwimEpisodeParams:
    # A swim episode = one stretch of continuous swimming between two stops (speed hysteresis).
    # Not the lab's "swimming bout", which is an ROI visit (Udoh et al. 2023; Barrus et al. 2026).
    onset_speed_bl_s: float = 1.0  # swimming starts when speed rises above this
    offset_speed_bl_s: float = 0.5  # ...and ends when it falls below this
    min_duration_s: float = 0.1
    merge_gap_s: float = 0.1  # swim episodes separated by shorter pauses are merged
    turn_threshold_deg: float = 30.0  # |heading change| per swim episode counted as a turn


@dataclass
class StallParams:
    max_speed_bl_s: float = 0.25  # "stalled" when slower than this...
    min_duration_s: float = 1.0  # ...for at least this long
    # Stalled frames are split into "hovering" (tail still moving; typical head-down
    # stage 48/49 posture) and "quiescent" (tail still too) using the rolling SD of the
    # tail's lateral position over tail_window_s.
    tail_active_sd_bl: float = 0.05
    tail_window_s: float = 0.5
    flag_immobile_s: float = 600.0  # QC flag: a single quiescent episode at least this long


@dataclass
class HeadParams:
    # Head movements from the two eyes. Head direction = perpendicular to the line between the
    # eyes, so it does not depend on the gut or tail points.
    # A head turn = the head direction changes by >= turn_min_deg in one direction, going from
    # 10% to 90% of that change within turn_max_s. A head turn while the body is stalled is a
    # "head scan".
    turn_min_deg: float = 20.0
    turn_max_s: float = 1.0
    # Eye-to-eye distance below this share of its trial median = head tilted (pitched head-down
    # or rolled), because the eyes then appear closer together from above.
    tilt_eye_sep_rel: float = 0.8


@dataclass
class ZoneParams:
    # Point that decides which zone the tadpole is in:
    #   "head" = midpoint of the eyes (matches manual scoring: eyes / most of the head in ROI)
    #   "position" = the tracked position point (see nodes.position)
    assign_by: str = "head"
    min_visit_s: float = 0.2  # zone changes shorter than this are treated as jitter
    # true: the first zone is the first one held for min_visit_s, and shorter labels before it take
    # that zone, as every later change is judged. false (in earlier versions) took the very first label
    # however short it was, so a 1-frame ROI label at 1:00 added a visit and set the latency to 0.
    debounce_first_label: bool = True
    # Preference index = (t[a] - t[b]) / (t[a] + t[b]); auto-picked if empty
    preference_pair: list[str] = field(default_factory=list)
    sample_every_s: float = 60.0  # once-per-interval occupancy sampling (manual-scoring style)
    post_entry_window_s: float = 10.0  # speed measured over this window after each ROI entry...
    post_entry_min_stay_frac: float = 0.5  # ...if the animal stays in for at least this share
    border_band_bl: float = 0.5  # approach band around the ROI's stimulus border (U-turn analysis)
    # How roi_border_entries / _exits / _returns / _rejections are counted:
    #   "approach": an episode starts when the eyes come within border_band_bl of the border and ends
    #     only when they are turnback_from_bl from it again (on either side), so resting at the border
    #     with jitter is one episode; "returned" / "rejected" (back to the side it came from) also need
    #     the body to have turned >= uturn_min_deg, so a straight swim past the ROI corner is neither
    #   "band": every run of frames within border_band_bl counts (in earlier versions)
    border_episode_rule: str = "approach"
    # ROI-preference behaviours (see border_approach_table / roi_visit_table):
    # A "turn-back" = the tadpole swims from at least turnback_from_bl away from the stimulus
    # border to within border_band_bl of it, then goes back to turnback_from_bl without
    # crossing. It is a U-turn if its body direction changed by >= uturn_min_deg on the way.
    turnback_from_bl: float = 1.5
    uturn_min_deg: float = 90.0
    reentry_max_s: float = 5.0  # leaving the ROI and coming back within this = a quick re-entry
    # ...and within this = a head dip: checked on the video, out-times up to ~1 s
    # are the head crossing the border while the body stays in the ROI (a fish-hook across the
    # border); longer ones are real trips out ("excursions").
    head_dip_max_s: float = 1.0
    peek_max_s: float = 2.0  # a visit this short that leaves by the border it came in = a peek
    near_border_bl: float = 1.0  # stalls this close to the stimulus border count as "at the border"
    # Zone where the tadpole CANNOT BE SEEN (e.g. "dark" in light/dark videos without IR light).
    # Tracking gaps that begin and end near the ROI border are counted as time in this zone;
    # movement measures are then computed only where the tadpole is visible.
    hidden_zone: str | None = None
    hidden_border_bl: float = 2.0  # a gap counts as hidden-zone time if last/next seen this close to the border
    # Where the video cuts off part of the dish holding both the ROI and the hidden zone, a gap between the border
    # and the video edge there (last or next seen this close to the ROI floor outside the picture) is hidden-zone
    # time too: the tadpole crossed unseen (metrics.cut_off_roi). 0 = off.
    cut_edge_bl: float = 1.0
    # The hidden zone is treated as VISIBLE (normal zone, no inference) when the tadpole is clearly
    # seen over it: >= 25% of detections there and >= 10% more than 2 BL inside it, e.g. a light/dark
    # trial filmed with infrared light. false = always infer.
    hidden_zone_auto: bool = True
    entry_window_s: float = 1.0  # speed / depth measured over the first and last second of each ROI visit
    # Warn that ROI time is uncertain when more than this share of the window has no zone
    # (tracking lost where the tadpole should be visible); see roi_frac_time_min / _max.
    max_unassigned_frac: float = 0.1
    # A tracking gap with the SAME zone on both sides, up to this long, is given that zone:
    # the tadpole could not have left and come back unseen that fast. Stops short dropouts
    # from splitting one ROI visit into many. Longer gaps stay
    # unassigned (a light/dark tadpole can spend minutes unseen in the dark). 0 = off.
    bridge_gap_s: float = 3.0
    # A tracking gap with the ROI on BOTH sides, up to this long, is given the ROI as well (the zone
    # label only: positions stay missing). On light/dark videos the gaps that may have gone into the
    # dark are already the hidden zone by then (hidden_border_bl), so a gap left between two ROI
    # sightings is the tracker losing the tadpole inside the ROI; it had split one swimming bout in
    # two and counted as time outside. To be tuned on the validation set. 0 = off (in earlier versions).
    bridge_roi_gap_s: float = 30.0
    # The same for a tracking gap with one zone OUTSIDE the ROI on both sides (green/light: the light), up to
    # this long (layouts with an ROI only). In earlier versions only gaps up to bridge_gap_s were filled there, so
    # light time lost in longer gaps dropped out of the PI's denominator while lost ROI time was counted, which
    # pushed the PI up: the GvL model loses some tadpoles in the rim channel of the dish wall once a lap
    # Light/dark videos: gaps that may have gone into the dark are the hidden zone by then. 0 = off.
    bridge_outside_gap_s: float = 30.0
    # true: frames without a zone (tracking lost) are not counted as time outside the ROI
    # (time_out_before_s), and a re-entry straight from such frames is not a quick re-entry, head dip
    # or excursion (its time out was not seen). false = counted (in earlier versions).
    untracked_not_outside: bool = True
    # A tracking gap of ANY length after which the tadpole is found again at the same spot
    # (eyes within stay_put_bl) facing the same way (body direction within
    # stay_put_max_turn_deg) is time spent resting there unseen, e.g. nose against the wall,
    # which the model finds harder to see. It gets the zone of that spot, even on light/dark
    # videos next to the dark border. A tadpole that went into the dark and came back
    # would return facing the other way. 0 = off.
    stay_put_bl: float = 0.5
    stay_put_max_turn_deg: float = 45.0
    # ...and only if the model was confident at both ends (median score of the sightings just
    # before / after). Real resting tadpoles: 0.61-0.89; a look-alike
    # in the rim that flickers on and off at one spot: 0.29-0.38.
    stay_put_min_score: float = 0.5
    # ...and not with the eyes within this of the ROI border at either end: there a small push
    # forward hides the head on the other side without turning around.
    stay_put_min_border_bl: float = 0.25
    # Light/dark: warn when the tadpole was visible for less than this many seconds in total
    # (all movement measures then rest on too few frames).
    min_visible_s: float = 60.0


@dataclass
class ThigmotaxisParams:
    # How the outer "edge" band is defined:
    #   "equal_area": inner disc and outer ring have equal area (chance level = 50%)
    #   "fraction": band width = value * arena radius
    #   "body_lengths": band width = value * body length
    #   "mm": band width = value millimetres (needs arena diameter)
    edge_mode: str = "equal_area"
    edge_value: float = 0.0


@dataclass
class MorphologyParams:
    # Body size and shape (morphology.py). Body length in pixels (the BL of BL/s speeds), positions,
    # zones and PI do not use any of this.
    # Lens bend taken out of body length and eye distance in mm: "auto" = by frame size (2.7K 4:3 = GoPro Wide:
    # -0.575, fitted on the straight screen edges of three sessions; every other size 0); a number = that value for
    # every video; 0 = none (in earlier versions: Wide-mode eye distances read ~10 % small).
    lens_k: float | str = "auto"
    # Odd body shape: a detection whose eye distance, eyes->gut distance and eyes->gut->tail-tip path are compared
    # with the trial's medians; two of the three outside shape_low-shape_high x the usual value = odd (rare in kept
    # detections, common in marks and mirror images).
    shape_low: float = 0.6
    shape_high: float = 1.5
    # Listed in the times to check: >= odd_shape_min_s where >= odd_shape_share of the detected frames in 1 s are
    # odd (0 = not listed).
    odd_shape_min_s: float = 1.0
    odd_shape_share: float = 0.8
    # Body length to the tail fin tip, measured on enhanced close-ups of the video (size_video.py):
    # up to 40 frames per backlit zone are read from the video (~30-60 s a trial the first time; kept in
    # NAME.size_video.csv and reused while the track is unchanged). false = not measured.
    video_sizes: bool = True


@dataclass
class AnalysisParams:
    fps: float | None = None  # override video frame rate
    arena_diameter_mm: float | None = None  # inner diameter of the dish (enables mm)
    # true: an auto-detected dish is checked (arena.detect_layout; limits tightened): if its
    # ROI is outside 22-32% of the dish, the quarter's corner is more than 0.15 r from the dish centre, or the dish
    # wall does not lie on the circle, the circle is refitted to the inner wall from the quarter's corner;
    # false = as before (set false for stimuli that are not a quarter)
    arena_check: bool = True
    view: str = "dorsal"  # camera above the dish ("dorsal") or below ("ventral")
    time_bin_s: float = 60.0  # bin width for time-course outputs
    # true: a last time bin shorter than half a bin (0.1 s is left of 1:00-16:00 at 59.94 fps) is
    # merged into the bin before it; false = kept as a bin of its own (in earlier versions)
    time_bin_merge_short_last: bool = True
    # true: edge cases fixed: entry / exit speed only for visits that really began /
    # ended inside the window; shares of a zone's or a visit's time (stalled, at the wall, swimming,
    # near the border) out of the frames the tadpole was seen in it; approaches from outside that pass
    # the ROI corner at the dish centre without a U-turn are not "turned away"; dish cells just over the
    # wall keep their positions (exploration); wall_laps = net laps (wall_turning_laps = all turning);
    # a swim under way at the window start is not a swim start; a tracking gap is not a zone change.
    # false = as before.
    measure_edge_fixes: bool = True
    start_s: float = 0.0  # analyse from this time...
    end_s: float | None = None  # ...to this time (None = end of video)
    # Measure start_s / end_s from the moment the dish scene appears (skips a slate / whiteboard
    # filmed at the start of the video) instead of from the first video frame.
    align_to_scene_start: bool = False
    # Check without the model whether something large changed in the picture during the analysed part (hands, the
    # whiteboard, the lights: scene_check.py), and whether the dish or the camera moved, the light or
    # the color under the dish changed, and whether a tadpole-like shape lies under the track in every second
    # (video_health.py). What is found is listed in times_to_check.xlsx; no number changes. One picture per second is
    # read, 5-20 s per trial. false = no check.
    scene_check: bool = True
    nodes: NodeRoles = field(default_factory=NodeRoles)
    cleaning: CleaningParams = field(default_factory=CleaningParams)
    swim_episodes: SwimEpisodeParams = field(default_factory=SwimEpisodeParams)
    stalls: StallParams = field(default_factory=StallParams)
    head: HeadParams = field(default_factory=HeadParams)
    thigmotaxis: ThigmotaxisParams = field(default_factory=ThigmotaxisParams)
    zones: ZoneParams = field(default_factory=ZoneParams)
    morphology: MorphologyParams = field(default_factory=MorphologyParams)

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AnalysisParams":
        data = dict(data or {})
        if "bouts" in data:  # the section's name in earlier versions (settings / params files)
            data.setdefault("swim_episodes", data.pop("bouts"))
        return _build(cls, data)

    @classmethod
    def load(cls, path: str | Path | None) -> "AnalysisParams":
        if path is None:
            return cls()
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def save(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)


def _build(cls, data: dict[str, Any]):
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} option(s): {sorted(unknown)}")
    kwargs = {}
    defaults = cls()
    for name, value in data.items():
        current = getattr(defaults, name)
        if is_dataclass(current) and isinstance(value, dict):
            kwargs[name] = _build(type(current), value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


# The measurement settings as they were before the fixes of 2024-11-19 (same layout as a settings
# file), so a validation script can measure the old way: with_old_measures(params).
OLD_MEASURES: dict[str, Any] = {
    "time_bin_merge_short_last": False,
    "measure_edge_fixes": False,
    "zones": {"debounce_first_label": False, "border_episode_rule": "band", "bridge_roi_gap_s": 0.0,
              "bridge_outside_gap_s": 0.0, "untracked_not_outside": False},
}


def with_old_measures(params: AnalysisParams | None = None) -> AnalysisParams:
    """A copy of `params` (default settings if None) with every OLD_MEASURES setting switched back."""
    import copy

    p = copy.deepcopy(params) if params is not None else AnalysisParams()
    for name, value in OLD_MEASURES.items():
        if isinstance(value, dict):
            for k, v in value.items():
                setattr(getattr(p, name), k, v)
        else:
            setattr(p, name, value)
    return p
