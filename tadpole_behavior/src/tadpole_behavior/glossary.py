"""One key to every abbreviation and column-name part used in the outputs.

Used by the trial reports, the overview page, results.xlsx ("Key" sheet), the plain-language
report, the group comparison, the figures (footnotes) and the app's Help tab, so the same short
forms always mean the same thing.
"""

from __future__ import annotations

import html

# (short form, what it means) - things a reader meets in figures, tables and reports
ABBREVIATIONS = [
    ("ROI", "Region of interest: the stimulus quarter of the dish - the light quarter in the light vs dark "
            "test, the green quarter in the green vs light test."),
    ("PI", "Preference index as used in hand scoring: the share of the trial with the tadpole's head in the "
           "ROI (0.25 = chance, because the ROI is a quarter of the dish). Here: time in the ROI / time with a known "
           "position (frames where tracking was lost are left out). Column roi_frac_time."),
    ("preference_index", "Column name, not the lab's PI: an area-corrected index from −1 to +1 (0 = chance, +1 = "
                         "only in the ROI, −1 = never in the ROI) that allows for the ROI being a quarter of the dish. "
                         "In summary.csv, and in the time-course figure when there is no ROI. The PI is "
                         "roi_frac_time (chance 0.25)."),
    ("BL", "Body length of that tadpole, measured from its own video: eyes -> gut -> tail tip (about 7-8 mm "
           "here). Distances in BL make big and small tadpoles and different camera zooms comparable."),
    ("BL/s", "Body lengths per second: how many of its own body lengths the tadpole swims each second. Used "
             "within a trial (when it counts as swimming or still); tadpoles are compared in mm/s."),
    ("mm/s", "Millimeters per second."),
    ("mm, cm", "Millimeters, centimeters (need the dish diameter in the settings)."),
    ("s, min", "Seconds, minutes."),
    ("deg, °", "Degrees (of turning or bending; a full circle is 360)."),
    ("px", "Pixels of the video picture."),
    ("fps", "Frames per second of the video."),
    ("Video time", "The time shown by a video player. The lab protocol analyzes video time 1:00 to 16:00."),
    ("Minute 1, 2 ...", "Minutes of the analyzed part: minute 1 = video time 1:00-2:00 with the lab protocol."),
    ("Control (ctrl)", "The comparison: the other three quarters of the dish, of the same size and shape as the "
                       "ROI quarter, and the 'plain lines' between them where nothing changes."),
    ("Plain line", "A line between two control quarters: the tadpole crosses it with no change in light or "
                   "color, so it shows how the tadpole behaves at a line anyway."),
    ("Bout (swimming bout)", "As in the lab's hand scoring and papers: one visit to the ROI, from going in to "
                             "coming out. 'Bout time' = how long that visit lasted. Column names call it a 'visit' "
                             "(roi_n_visits = number of bouts)."),
    ("Swim start / swim episode", "Something else: a swim start is each time the tadpole starts swimming after a "
                                  "stop (faster than 1 BL/s), and the swim episode lasts until it slows below 0.5 "
                                  "BL/s. swim_starts_per_min = how often it started swimming."),
    ("Stall / still", "Slower than 1/4 BL/s for at least 1 s. Hovering = still with the tail moving; "
                      "quiescent = body and tail still."),
    ("Wall ring / edge", "The outer ring of the dish with the same area as the middle, so random swimming "
                         "spends about 50% of the time there (thigmotaxis = wall-hugging)."),
    ("U-turn", "Swimming up to an edge and turning around (90° or more) instead of crossing."),
    ("Pass-through", "Swimming through a quarter: in by one edge, out by the other."),
    ("Head dip", "Only the head goes over the ROI edge and comes back within 1 s."),
    ("n", "Number (of trials, events, ...)."),
    ("p", "p-value: how likely a difference this big would be by chance alone. Within one tadpole "
          "(events of the same animal) read it as descriptive; between groups of animals use 'Compare groups'."),
    ("q, p (corrected)", "p-values corrected because many measures were tested at once: the false-discovery-rate "
                         "correction (Benjamini-Hochberg q-values). Pairs of groups within one measure are "
                         "Holm-corrected."),
    ("Cliff's delta", "Effect size for two groups: 0 = they overlap completely, ±1 = no overlap; below 0.15 "
                      "negligible, about 0.15 small, 0.33 medium, 0.47 large."),
    ("Median", "The middle value: half are lower, half higher."),
    ("Middle half / IQR", "The range holding the middle 50% of values (interquartile range)."),
    ("ICC", "Intraclass correlation: how well two measurements agree (1 = identical), e.g. the hand and the "
            "computer score of the same trials, or a tadpole's day 1 and day 2."),
    ("GvL, LvD", "Green vs light test, light vs dark test."),
    ("IR", "Infrared light: invisible to the tadpole, visible to a suitable camera."),
    ("NF stage", "Nieuwkoop-Faber developmental stage of Xenopus."),
    ("dpf", "Days post fertilization: the tadpole's age in days."),
    ("QC", "Quality control: checks of how well the tracking worked."),
    ("CSV, XLSX", "Table files (CSV opens in Excel; XLSX is an Excel workbook)."),
]

# parts of the technical column names in summary.csv / results.xlsx ("All measures")
NAME_PARTS = [
    ("roi_...", "About the ROI (the stimulus quarter)."),
    ("how_...", "How the preference showed in swimming: the ROI quarter compared with the three control "
                "quarters (green vs light, or light vs dark when the dark side can be seen)."),
    ("..._ctrl_... / ctrl_...", "The control: the other three quarters, or the plain lines between them."),
    ("qc_...", "Quality control (how well the tracking worked)."),
    ("frac_... / ..._frac", "A share between 0 and 1 (0.25 = 25%)."),
    ("..._pct", "A percentage (0-100)."),
    ("n_...", "A count."),
    ("..._s", "Seconds."),
    ("..._mm / ..._mm_s", "Millimeters / millimeters per second."),
    ("..._bl / ..._bl_s", "Body lengths / body lengths per second."),
    ("..._deg / ..._deg_s", "Degrees / degrees per second."),
    ("..._<zone> (e.g. _green)", "The same measure for that zone only."),
    ("latency_s_<zone>", "Seconds until the first visit to that zone."),
    ("..._p", "A p-value (see p)."),
    ("time_s_<zone>", "Seconds spent in that zone."),
    ("..._part1 / 2 / 3", "First, middle and last third of the trial."),
]

TITLE = "Key to abbreviations and column names"


def key_rows(parts: bool = True) -> list[tuple[str, str]]:
    return list(ABBREVIATIONS) + ([("", ""), ("COLUMN NAMES", "")] + list(NAME_PARTS) if parts else [])


def key_html(parts: bool = True) -> str:
    """A collapsible HTML block with the key (works in every report page)."""
    def dl(rows):
        return "<dl class='key'>" + "".join(f"<dt>{html.escape(a)}</dt><dd>{html.escape(b)}</dd>" for a, b in rows) + "</dl>"

    style = ("<style>details.key{margin:18px 0;max-width:1100px}details.key summary{font-weight:600;cursor:pointer;"
             "font-size:15px}dl.key{display:grid;grid-template-columns:max-content 1fr;gap:4px 14px;font-size:13px}"
             "dl.key dt{font-weight:600}dl.key dd{margin:0;color:#444}</style>")
    body = "<h3>Abbreviations</h3>" + dl(ABBREVIATIONS)
    if parts:
        body += "<h3>Parts of the technical column names</h3>" + dl(NAME_PARTS)
    return f"{style}<details class='key'><summary>{TITLE}</summary>{body}</details>"


def key_text(width: int = 92) -> str:
    """Plain-text key (Help tab / HOW TO USE file)."""
    import textwrap

    out = [TITLE.upper()]
    for title, rows in (("Abbreviations", ABBREVIATIONS), ("Parts of the technical column names", NAME_PARTS)):
        out.append(f"\n{title}:")
        for a, b in rows:
            lines = textwrap.wrap(b, width - 26) or [""]
            out.append(f"  {a:<22} {lines[0]}")
            out += [f"  {'':<22} {ln}" for ln in lines[1:]]
    return "\n".join(out)


def figure_key(fig, terms: list[str], extra: str = "", y: float = -0.02):
    """Footnote under a figure explaining the abbreviations it uses, e.g. figure_key(fig, ['BL', 'ROI'])."""
    meaning = dict(ABBREVIATIONS)
    parts = []
    for t in terms:
        m = meaning.get(t)
        if m:
            parts.append(f"{t} = {m.split(':')[0].split('.')[0].strip()}")
    txt = "Key: " + "; ".join(parts) + (". " + extra if extra else "") if parts else extra
    if txt:
        fig.text(0.01, y, txt, ha="left", va="top", fontsize=8.5, color="#52514e", wrap=True)


# Plain names for result columns (report pages and Excel files show these, not the column codes).
# Definitions: the column explanations in the Help tab (gui_help.py).
COLUMN_NAMES = {
    "trial": "Trial", "status": "Status", "camera_recording": "Camera recording (GoPro)",
    "duration_s": "Analyzed length (s)", "tracked_s": "Time tracked (s)",
    "fps": "Frames per second", "body_length_px": "Body length (pixels)",
    "window_start_s": "Analyzed part starts at (video time, s)", "bin_start_s": "Minute starts at (s)",
    "bin_end_s": "Minute ends at (s)", "frac_time_light": "Time in the light (share)",
    "frac_time_dark": "Time in the dark (share)", "frac_time_green": "Time in the green (share)",
    "preference_index": "Area-corrected preference index (-1 to +1, 0 = chance)", "roi_entries": "ROI entries",
    "distance_bl": "Distance swum (body lengths)", "total_distance_mm": "Distance swum (mm)",
    "mean_speed_mm_s": "Average speed (mm/s)", "mean_swim_speed_mm_s": "Swimming speed while swimming (mm/s)",
    "distance_mm_green": "Distance swum in the green (mm)", "distance_mm_light": "Distance swum in the light (mm)",
    "distance_mm_dark": "Distance swum in the dark (mm)", "mean_speed_mm_s_green": "Average speed in the green (mm/s)",
    "mean_speed_mm_s_light": "Average speed in the light (mm/s)",
    "mean_speed_mm_s_dark": "Average speed in the dark (mm/s)",
    "mean_swim_episode_distance_mm": "Distance per swim episode (mm)",
    "mean_swim_episode_peak_speed_mm_s": "Top speed per swim episode (mm/s)",
    "p95_speed_mm_s": "Top speed (95th percentile, mm/s)",
    "roi_median_entry_speed_mm_s": "Speed when entering the ROI (mm/s)",
    "roi_median_exit_speed_mm_s": "Speed when leaving the ROI (mm/s)",
    "roi_median_max_depth_mm": "How deep into the ROI a visit goes (mm)", "roi_frac_time": "Preference index (PI)",
    "head_scans_per_stalled_min": "Head scans per minute still",
    "nyquist_hz": "Fastest tail beat the video can show (per s)",
    "roi_n_visits": "Swimming bouts", "roi_mean_visit_s": "Mean bout duration (s)",
    "bend_osc_freq_hz_apparent": "Tail beats while swimming (per s)",
    "body_length_mm": "Body length (mm)",
    "eye_distance_mm": "Distance between the eyes (interocular distance, mm)",
    "body_length_eye_ratio": "Body length in eye distances (proportions)",
    "body_length_video_mm": "Body length to the tail fin tip, on enhanced close-ups of the video (mm)",
    "body_length_video_eye_ratio": "Body length to the fin tip in eye distances (proportions, video)",
    "qc_size_video_frames": "Frames the body length on the video is measured on",
    "mm_per_bl": "Millimeters per body length (turns BL units into mm)",
    "qc_frac_shape_odd": "Detections with an odd body shape (share)",
    "qc_lens_k": "Lens bend taken out of the sizes (0 = none)",
    "qc_body_length_detections": "Detections the body length is measured on",
    "qc_eye_distance_detections": "Detections the eye distance is measured on (head level)",
    "control_entries_per_min": "Entries into the opposite quarter per minute",
    "control_frac_time": "Time in the opposite quarter (share)",
    "distance_bl_green": "Distance swum in the green (body lengths)",
    "distance_bl_light": "Distance swum in the light (body lengths)",
    "frac_distance_in_edge": "Share of the distance swum near the wall",
    "frac_head_turns_head_only": "Head turns without turning the body (share)",
    "frac_time_edge_green": "Time near the wall in the green (share)",
    "frac_time_quiescent": "Time fully still, tail too (share)",
    "frac_time_stalled_green": "Time still in the green (share)",
    "frac_time_stalled_light": "Time still in the light (share)",
    "head_scan_laterality_index": "Head scans, side bias (+ left)",
    "head_turn_rate_stalled_deg_s": "Head turning speed while still (degrees/s)",
    "head_yaw_sd_deg": "Head swing relative to the body (degrees)",
    "head_yaw_sd_stalled_deg": "Head swing while still (degrees)",
    "how_ctrl_cross_n": "Crossings of a plain line (control)",
    "how_ctrl_cross_speed_after_mm_s": "Speed after crossing a plain line (mm/s)",
    "how_ctrl_cross_speed_before_mm_s": "Speed before crossing a plain line (mm/s)",
    "how_ctrl_cross_stop10_pct": "Stopped after crossing a plain line (%)",
    "how_ctrl_line_approaches": "Approaches to a plain line along the wall",
    "how_ctrl_line_turned_away_pct": "Turned away at a plain line (%)",
    "how_ctrl_line_turned_off": "Turned off into the dish at a plain line",
    "how_ctrl_line_uturns": "U-turns at a plain line",
    "how_ctrl_pass_through_s": "Time to swim through a control quarter (s)",
    "how_ctrl_speed_mm_s": "Speed in the control quarters (mm/s)",
    "how_ctrl_still_pct": "Time still in the control quarters (%)",
    "how_ctrl_swim_speed_mm_s": "Swimming speed in the control quarters (mm/s; green/light: the light)",
    "how_ctrl_minus_roi_swim_speed_mm_s": "Swimming speed in the control quarters minus in the ROI quarter, same "
                                          "test (mm/s; green/light: light minus green)",
    "how_ctrl_swim_speed_rest_mm_s": "Swimming speed in the control quarters apart from the 10 s after leaving the "
                                     "ROI (mm/s)",
    "how_ctrl_next_swim_speed_mm_s": "Swimming speed in the two control quarters next to the ROI (mm/s)",
    "how_ctrl_across_swim_speed_mm_s": "Swimming speed in the control quarter across from the ROI (mm/s)",
    "how_ctrl_swim_speed_part1_mm_s": "Swimming speed in the control quarters, first 5 min (mm/s)",
    "how_ctrl_swim_speed_part2_mm_s": "Swimming speed in the control quarters, middle 5 min (mm/s)",
    "how_ctrl_swim_speed_part3_mm_s": "Swimming speed in the control quarters, last 5 min (mm/s)",
    "how_dir_switch_across_dish": "Circling direction changes across the dish",
    "how_dir_switch_uturn_at_wall": "Circling direction changes by a U-turn at the wall",
    "how_edge_in_approaches": "Approaches to the ROI edge from outside (along the wall)",
    "how_edge_in_turned_away_pct": "Turned away at the ROI edge from outside (%)",
    "how_edge_in_turned_off": "Turned off into the dish at the ROI edge from outside",
    "how_edge_in_uturns": "U-turns at the ROI edge from outside",
    "how_edge_out_approaches": "Approaches to the ROI edge from inside (along the wall)",
    "how_edge_out_turned_away_pct": "Turned back at the ROI edge from inside (%)",
    "how_edge_out_turned_off": "Turned off into the dish at the ROI edge from inside",
    "how_edge_out_uturns": "U-turns at the ROI edge from inside",
    "how_entry_n": "ROI entries (quarter edges)",
    "how_entry_speed_after_mm_s": "Speed after entering the ROI (mm/s)",
    "how_entry_speed_before_mm_s": "Speed before entering the ROI (mm/s)",
    "how_entry_stop10_pct": "Stopped after entering the ROI (%)",
    "how_entry_vs_ctrl_speed_after_p": "Speed after entering the ROI vs after a plain line (p, one tadpole)",
    "how_exit_n": "ROI exits (quarter edges)",
    "how_exit_speed_after_mm_s": "Speed after leaving the ROI (mm/s)",
    "how_exit_swim_speed_after_mm_s": "Swimming speed in the 10 s after leaving the ROI (mm/s; swimming only)",
    "how_exit_speed_before_mm_s": "Speed before leaving the ROI (mm/s)",
    "how_exit_stop10_pct": "Stopped after leaving the ROI (%)",
    "how_most_rest_quarter_pct": "Resting time in its favorite quarter (%)",
    "how_pass_through_p": "Time to swim through, ROI vs control quarters (p, one tadpole)",
    "how_resting_s": "Time resting (s)",
    "how_roi_pct_of_moving_time": "ROI share of its moving time (%)",
    "how_roi_pct_of_resting_time": "ROI share of the resting time (%)",
    "how_roi_pass_through_s": "Time to swim through the ROI quarter (s)",
    "how_roi_speed_mm_s": "Speed in the ROI quarter (mm/s)",
    "how_roi_still_pct": "Time still in the ROI quarter (%)",
    "how_roi_swim_speed_mm_s": "Swimming speed in the ROI quarter (mm/s)",
    "how_roi_swim_speed_part1_mm_s": "Swimming speed in the ROI quarter, first 5 min (mm/s)",
    "how_roi_swim_speed_part2_mm_s": "Swimming speed in the ROI quarter, middle 5 min (mm/s)",
    "how_roi_swim_speed_part3_mm_s": "Swimming speed in the ROI quarter, last 5 min (mm/s)",
    "how_roi_turned_back_inside": "Turned around inside the ROI quarter",
    "latency_first_stall_s": "Time to the first stall (s)",
    "latency_s_green": "Latency to the first green entry (s)",
    "latency_s_light": "Latency to the first light entry (s)",
    "latency_s_dark": "Latency to the first dark entry (s)",
    "max_quiescent_s": "Longest fully still period (s)",
    "max_stall_s": "Longest stall (s)",
    "mean_abs_ang_vel_deg_s": "Turning speed (degrees/s)",
    "mean_abs_bend_deg": "Body bend (degrees)",
    "mean_abs_head_turn_rate_deg_s": "Head turning speed (degrees/s)",
    "mean_abs_swim_episode_heading_change_deg": "Change of heading per swim episode (degrees)",
    "mean_abs_tail_curve_deg": "Tail curve (degrees)",
    "mean_dist_wall_bl": "Mean distance from the wall (body lengths)",
    "mean_dist_wall_mm": "Mean distance from the wall (mm)",
    "mean_head_scan_deg": "Size of the head scans (degrees)",
    "mean_stall_s": "Mean stall duration (s)",
    "mean_swim_episode_bend_amp_deg": "Body bend while swimming (degrees)",
    "mean_swim_episode_distance_bl": "Distance per swim episode (body lengths)",
    "mean_swim_episode_peak_speed_bl_s": "Top speed per swim episode (body lengths/s)",
    "mean_swim_episode_s": "Mean swim episode (s)",
    "mean_swim_episode_straightness": "Straightness of the swim episodes (1 = straight)",
    "mean_swim_episode_tail_curve_amp_deg": "Tail swing while swimming (degrees)",
    "median_eye_sep_bl": "Eyes apart for the body length (proportion: eye distance / body length)",
    "median_pause_between_swims_s": "Pause between swim episodes (s)",
    "n_entries_green": "Entries into the green",
    "n_entries_light": "Entries into the light",
    "n_entries_dark": "Entries into the dark",
    "n_head_scans": "Head scans (head turns while still)",
    "n_head_turns": "Quick head turns",
    "n_left_turns": "Left turns",
    "n_right_turns": "Right turns",
    "n_turns": "Turns",
    "n_post_entry_control": "Opposite-quarter entries used for the speed after entry",
    "n_post_entry_roi": "ROI entries used for the speed after entry",
    "n_stalls": "Stalls (still for 1 s or more)",
    "n_swim_starts": "Swim starts",
    "n_zone_transitions": "Zone changes",
    "p95_speed_bl_s": "Top speed (95th percentile, body lengths/s)",
    "post_entry_speed_bl_s_control": "Speed after entering the opposite quarter (body lengths/s)",
    "post_entry_speed_bl_s_roi": "Speed after entering the ROI (body lengths/s)",
    "post_entry_speed_mm_s_control": "Speed after entering the opposite quarter (mm/s)",
    "post_entry_speed_mm_s_roi": "Speed after entering the ROI (mm/s)",
    "roi_border_approaches_from_inside": "Approaches to the ROI border from inside",
    "roi_border_approaches_from_outside": "Approaches to the ROI border from outside",
    "roi_border_entries": "Border approaches from outside that went in",
    "roi_border_exits": "Border approaches from inside that went out",
    "roi_border_rejection_frac": "Turned back at the ROI border from outside (share)",
    "roi_border_rejections": "Turned back at the ROI border from outside",
    "roi_border_return_frac": "Turned back into the ROI at its border (share)",
    "roi_border_returns": "Turned back into the ROI at its border",
    "roi_border_turnback_frac": "Turn-backs at the border from inside (share)",
    "roi_border_turnbacks": "Turn-backs at the border from inside",
    "roi_border_turnbacks_per_min_in_roi": "Turn-backs at the border per minute in the ROI",
    "roi_frac_slope_per_min": "Trend of the PI over the trial (per minute)",
    "roi_frac_stall_at_border": "Stall time in the ROI near its border (share)",
    "roi_frac_time_near_border": "ROI time near the border (share)",
    "roi_head_dip_frac": "Head dips (share of exits)",
    "roi_head_dips_per_min_in_roi": "Head dips per minute in the ROI",
    "roi_median_entry_speed_bl_s": "Speed when entering the ROI (body lengths/s)",
    "roi_median_exit_speed_bl_s": "Speed when leaving the ROI (body lengths/s)",
    "roi_median_max_depth_bl": "How deep into the ROI a visit goes (body lengths)",
    "roi_n_stalls": "Stalls in the ROI",
    "roi_outside_turnaway_frac": "Turned away from the ROI border, outside (share)",
    "roi_outside_turnaways": "Turned away from the ROI border, outside",
    "roi_outside_uturns": "U-turns away from the ROI border, outside",
    "roi_peeks": "Peeks (in and straight back out)",
    "roi_quick_excursion_frac": "Quick trips out (share of exits)",
    "roi_quick_reentries": "Quick re-entries (back within 5 s)",
    "roi_quick_reentry_frac": "Quick re-entries (share of exits)",
    "roi_stall_share": "Share of all stall time spent in the ROI",
    "roi_visits_pass_through": "Visits that passed through",
    "roi_visits_turned_back": "Visits that turned around inside",
    "roi_visits_unclear": "Visits with an unclear border",
    "spatial_evenness": "Evenness of use of the dish (1 = everywhere equally)",
    "swim_starts_per_min_green": "Swim starts per minute in the green",
    "swim_starts_per_min_light": "Swim starts per minute in the light",
    "total_distance_bl": "Distance swum (body lengths)",
    "total_stall_s": "Time stalled (s)",
    "wall_laps_anticlockwise": "Laps around the dish, counterclockwise",
    "wall_laps_clockwise": "Laps around the dish, clockwise",
    "wall_turning_laps": "Turning around the dish along the wall (both ways)",
    # the automatic checks for marks taken for the tadpole and for a disturbed picture
    "qc_stuck_spot_s": "Check: a mark held the track at one spot (s)",
    "qc_stuck_frames_dropped_s": "Check: frames on a mark counted as out of sight (s)",
    "qc_video_spots_checked": "Check: spots compared in the video (number)",
    "qc_video_lookalike_s": "Check: spots that were a mark, not the tadpole (s)",
    "qc_islands_checked": "Check: short bursts of detection compared in the video (number)",
    "qc_island_lookalikes": "Check: short bursts that were a mark (number)",
    "qc_island_lookalike_s": "Check: short bursts that were a mark (s)",
    "qc_second_inside_dish_s": "Check: second detection used, the stronger outside the dish (s)",
    "qc_video_fill_s": "Check: unseen time filled from the video (s)",
    "qc_video_fill_stretches": "Check: unseen stretches filled from the video (number)",
    "qc_video_fill_unfilled_s": "Check: unseen time looked at in the video but not filled (s)",
    "qc_video_fill_head_err_bl": "Check: head from the video vs the model's on seen frames (BL)",
    "qc_light_gaps_checked": "Check: unseen stretches in the light looked at in the video (number)",
    "qc_light_gaps_dark_s": "Check: unseen in the light, but the light was empty: counted as dark (s)",
    "qc_light_gaps_light_s": "Check: left-out time found in the light on the video (s)",
    "qc_light_gaps_undecided": "Check: unseen stretches in the light the video could not decide (number)",
    "qc_wall_gaps_checked": "Check: short trips into the dark along the wall looked at in the video (number)",
    "qc_wall_gaps_light_s": "Check: ... with the tadpole in the light on the video: counted as light (s)",
    "qc_layout_problem": "Check: what looks wrong about the dish outline",
    "qc_jump_bursts_checked": "Check: short bursts the track jumped to (number)",
    "qc_jump_bursts_dropped": "Check: short bursts the track jumped to that were a mark (number)",
    "qc_jump_burst_s": "Check: short bursts the track jumped to that were a mark (s)",
    "qc_small_lookalikes": "Check: detections far too small to be the tadpole (number)",
    "qc_small_lookalike_s": "Check: detections far too small to be the tadpole (s)",
    "qc_second_detection_s": "Check: the second detection used, away from a mark (s)",
    "qc_scene_changes": "Check: large changes in the picture (number)",
    "qc_scene_changed_s": "Check: large changes in the picture (s)",
    "qc_window_clock": "Check: 1:00-16:00 found from",
    "qc_picture_froze_s": "Check: the camera's picture froze at (s of the video)",
    "qc_not_filmed_s": "Check: the camera hung and came back, time not filmed (s)",
    "qc_not_filmed_gaps": "Check: the camera hung and came back (times)",
    "qc_dish_moved_mm": "Check: how far the dish or the camera moved (mm)",
    "qc_camera_followed": "Check: the dish outline was moved along with the camera",
    "qc_light_changed": "Check: how much the light under the dish changed (share)",
    "qc_color_changed": "Check: how much the color under the dish changed (of 255)",
    "qc_seconds_compared": "Check: seconds in which the track was compared with the video",
    "qc_not_on_tadpole_s": "Check: no tadpole-like shape under the track (s)",
    "qc_two_shapes_s": "Check: a second tadpole-like shape in the dish (s)",
    "qc_seen_elsewhere_s": "Check: a tadpole-like shape in another zone, not tracked (s)",
    "qc_resting_unseen_gaps": "Check: gaps counted as resting in place (number)",
    "qc_tracking_failure_gaps": "Check: tadpole lost where visible (number of gaps)",
    "qc_eye_label_convention": "Check: eye labels (anatomical or mirrored)",
    "qc_flicker_spot_dropped": "Check: flickering spot left out",
}
_UNITS = [("_px", "pixels"), ("_deg_s", "degrees/s"), ("_mm_s", "mm/s"), ("_bl_s", "body lengths/s"), ("_deg", "degrees"),
          ("_mm", "mm"), ("_bl", "body lengths"), ("_hz", "per s"), ("_pct", "%"), ("_per_min", "per minute"),
          ("_s", "s"), ("_p", "p")]
_WORDS = {"n": "number of", "frac": "share of", "roi": "ROI", "ctrl": "control", "abs": "absolute",
          "ang": "angular", "vel": "velocity", "dist": "distance", "max": "longest", "min": "minute", "dir": "direction",
          "stall": "stall", "stalled": "still", "uturns": "U-turns", "qc": "check:"}


def plain_name(col: str) -> str:
    """A readable name for a result column: COLUMN_NAMES, else built from its parts
    ('mean_head_scan_deg' -> 'Mean head scan (degrees)')."""
    if col in COLUMN_NAMES:
        return COLUMN_NAMES[col]
    rest, unit = str(col), ""
    for suf, u in _UNITS:
        if rest.endswith(suf) and len(rest) > len(suf):
            rest, unit = rest[: -len(suf)], u
            break
    zone = ""
    for z in ("light", "dark", "green", "roi", "control"):
        if rest.endswith("_" + z):
            rest, zone = rest[: -len(z) - 1], f" in the {'ROI' if z == 'roi' else z}"
            break
    words = " ".join(_WORDS.get(w, w) for w in rest.split("_") if w)
    out = (words[:1].upper() + words[1:]) + zone
    return f"{out} ({unit})" if unit else out
