"""All help text for the TADPro app (side panels, tooltips, Help tab, TXT export).

Edit the wording here; the app and the exported "HOW TO USE" text both read from it.
Formatting rule for START and STEPS: ONE LINE PER PARAGRAPH OR LIST ITEM (no manual line
breaks inside sentences). The app word-wraps them to the panel width, and the TXT export
wraps them at 90 columns, keeping the indentation of list items.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

APP_TITLE = "TADPro - Tadpole Automated Detection Profiler (SLEAP tracking + behavior analysis)"

# ----------------------------------------------------------------------------- start page
START = """\
WHAT TADPRO DOES
TADPro turns videos of single Xenopus tadpoles in the visual preference test into the lab's measures. One quarter of the dish is the region of interest (ROI). For every tadpole it measures:
  - the preference index (PI): the share of the trial spent in the ROI (about 0.25 = no preference, as by chance);
  - the swimming bouts (each visit to the ROI, from entry to exit) and how long they last, as in hand scoring;
  - how it swims: speed, time near the dish wall, starts after a stop, turning back at the ROI border, head movements.
Everything runs on this computer: nothing is sent anywhere.

THE EVERYDAY WAY
  1. Join video pieces (first, when the camera saved a recording in pieces): a GoPro cuts each recording into 2 or 3 pieces. This tab joins them into one video per tadpole, with the tadpole's name, the test the video shows (and its drug and trial tags), compares the joined video with its pieces, and deletes the pieces to free the space (uncheck that to keep them). Then analyze the joined videos: each trial gets its name and its number from the name of its video. (The analysis can read the pieces too. It then takes the names from the folder's name and cannot measure the body length to the tail fin tip.)
  2. Analyze videos: choose a video or a folder of videos and click "Analyze videos". TADPro recognizes the test (light/dark or green/light), finds the tadpole in every frame and opens a results page. Each run gets its own folder.
  3. Results database: every analyzed trial is collected there by itself. 'The trials' page lists them; the 'Reports' page has the reports, which TADPro keeps up to date: social groups, IVF vs naturally mated, drug before vs after, day 1 vs day 2, age, and your own comparisons. Each report is a web page plus an Excel file with one row per tadpole, ready for graphs (Igor Pro, Prism, Excel).

EXPERT TABS
Labeling, training, tracking, the dish and zones, and the analysis step by step (tabs 1-5). They are only needed to teach TADPro (new labels, a new tracking model) or for special cases. Open them with "Expert tools" at the bottom left of the window (in the classic window: the "Show the expert tabs" box at the bottom right of the Start page, under "More").

FIRST TIME HERE?
  - "Run demo" makes a simulated tadpole and its full results page, so you can see the results before you have data.
  - Rest the mouse on any button or box to see what it does. Each page explains itself with its Help button at the top right (in the classic window: "Show help" / "Hide help").
  - The full guide is in the Help tab and in "HOW TO USE - TADPro.txt" in the project folder."""

# ----------------------------------------------------------------------------- per tab
STEPS = {
    "quick": """\
ANALYZE VIDEOS - THE EASY WAY

You need: the trial videos (on this computer or a connected drive). Nothing else.

HOW
  1. Your videos: click "Choose a folder..." and pick the folder with the trial videos, or "Choose a video..." for one video (you can also drop them on the box; in the classic window: "Folder..." and "File..."). Every video in the folder is analyzed. GoPro recordings split into parts (GH01..., GH02...) are joined automatically; when a recording's joined video is in the same folder too, its parts are left out.
  2. Dish inside diameter: leave 138 for the lab's standard dish. It only turns distances into millimeters; time in the ROI does not depend on it.
  3. Put the results in: leave it empty to use the "results" folder of this project, or choose any folder (e.g. on the lab drive). Inside it the app makes one folder per run, named by date, test and videos, e.g. "2024-11-19 LvD - LabA-Tad476-478_11-2-24". A folder of videos with both tests gives one folder per test. Nothing is ever written into your video folder.
  4. Click "Analyze videos". If it will take long, the app tells you how long first.

WHAT HAPPENS
  - First the app looks at each video's dish to tell the test (light/dark or green/light) and picks the tracking model checked for that test.
  - Step 1, finding the tadpole: the app finds the tadpole's eyes, gut and tail in every frame of every video. This is the slow part: about as long as the video itself (a 17-minute video takes about 20 minutes). The page has a row with its own bar for each video, and above them one bar for all of it, about how long it still takes and when it will be done (an estimate at first, then from the real speed of this computer). You can use the computer meanwhile; keep the video drive connected. Videos already tracked in this place (in an earlier run folder) are not tracked again: their tracking and your decisions on unsure times are taken over, so if you stop, the next run continues where it stopped.
  - Step 2, measuring: about a minute per video. As soon as a video is measured, its row shows the PI and the preference, and "to check" when some moments need a look. It finds the dish and the stimulus quarter by itself, and analyzes 1:00 to 16:00 of each video (the lab protocol, 15 minutes, like the hand scoring).
  - One trial filmed differently (e.g. the tadpole was put into the dish late): put a small text file named <video name>.window.yaml next to its video, with the lines  start_s: 153  and  end_s: 1053  (video time in seconds: here 2:33 to 17:33) and  why: put in at 1:33. That trial is then measured over its own window, and its report says so (the row is yellow, with the reason). The other trials keep 1:00 to 16:00.
  - When it is done, the results page opens and the trials are added to the Results database.

THE RESULTS
  - Results page (overview.html): one row per video with the main numbers. Rows in YELLOW need a look (the "Check?" column says why). Click a video's name to see its full report with pictures of where the tadpole swam.
  - Results in Excel (results.xlsx): the same table, plus every other number and a minute-by-minute sheet. The first sheet explains every column. Rest the mouse on a column heading to see what it means.
  - The key number is the preference index (PI): time spent in the ROI / trial time, as in hand scoring; seconds in which its place is not known are left out (Udoh et al. 2023; Barrus et al. 2026). Chance = 0.25, because the ROI is one quadrant (25%) of the test dish; above = preference, below = avoidance.
  - Swimming bouts: one bout = from entering the ROI to exiting it; the mean bout duration = time in the ROI / number of bouts (Hunt et al. 2020).
  - Each trial's report (click its name) says which test it is and which measures that test does not make. In light/dark the tadpole cannot be seen over the dark, so circling and exploration of the whole dish, and movement inside the dark, are left out rather than shown as 0.
  - The "Results" box lists this run and the earlier runs in the same place, newest first; the buttons open the one chosen.
  - In each run folder: overview.html, results.xlsx, summary.csv (every measure, for Prism or R), times_to_check.xlsx, "About this run.txt", trials\\ (one folder per trial with its report and pictures) and tracking\\ (reused by later runs).

CHECKING THE TIMES THE COMPUTER WAS UNSURE ABOUT
  - The column "Unsure (s)" says how many seconds of each video the computer had to guess (for example it lost the tadpole against the wall, or the tadpole lay across the edge of the ROI). Each of these stretches is listed with its video time.
  - "Resting unseen" stretches: the tadpole was not detected but was found again at the same spot facing the same way, so the computer counted it as resting there (often nose against the wall). Check that it did not leave and come back.
  - "Out of sight after lying at the edge" stretches (light/dark): it lay still at the light's edge for 10 s or more, then went out of sight for 30 s or more without swimming away. The computer counts that as dark, but the tadpole may stay lying at the edge, where a person may score it differently. Check where its head was.
  - "Tracking held on one spot" stretches: the track sat at one place for a minute or more in all. There it was beyond the dish wall, or low-confidence and strongly bent, or it came back to that exact spot 100 times or more. That is a mark on the dish rim holding the track, not the tadpole: in light/dark the mark is picked up whenever the real tadpole is in the dark, so the ROI share and the swimming bouts come out wrong. These frames are counted as the tadpole out of sight (light/dark: dark) automatically (setting cleaning.drop_stuck_spots); the stretches are still listed so you can check them. A real tadpole resting at such a spot is kept. A mark sits still to a fraction of a pixel, but a resting tadpole's tail still moves. So a stretch where the tail end moves and the detection is confident counts as the tadpole. The summary columns qc_stuck_spot_s and qc_stuck_frames_dropped_s give the seconds held and corrected, and the report says so.
  - A mark that holds the track but slips past that rule (inside the dish, or confident enough, or held without coming back) shows on the heatmap as a hot spot where the tadpole cannot be, often while the light quarter is empty on the video. Once checked on the video, write it into the trial's checked layout (<trial>.arena.yaml in the layouts folder) under look_alikes, with its x, y, a radius in pixels and a note. Every detection there is then treated as the tadpole out of sight, like the stuck spots.
  - Marks are also looked for in the video by itself (setting cleaning.check_spots_in_video). Every spot where the track sat for 10 s or more in all is compared with the same place while the tadpole swims elsewhere (3 BL or more away). A mark is fixed to the dish and looks the same either way; a tadpole is gone once it leaves. A spot that looks the same (Q under 2) is a look-alike: its frames are treated as the tadpole out of sight and listed as "Tracking held on one spot". The summary columns qc_video_spots_checked and qc_video_lookalike_s say how many spots were checked and how many seconds were a look-alike; <trial>.video_spot_check.csv in the trial's folder lists each spot.
  - "Short detection out of nowhere, not the tadpole" stretches (cleaning.check_islands_in_video): a short burst of detections (10 s or less, with the tadpole unseen just before and after) that does not move and where the video looks the same as when the tadpole is elsewhere. That is a mark picked up while the tadpole was out of sight. It is treated as not seen. A burst that moves is always kept: very pale tadpoles are seen in short moving bursts. Columns qc_islands_checked, qc_island_lookalikes, qc_island_lookalike_s; <trial>.island_check.csv lists every burst checked.
  - "Jumped to a mark for a moment, not the tadpole" stretches (cleaning.drop_jump_bursts): a still burst of 0.5 s or less that the track jumped to or from faster than a tadpole can swim (1.5 body lengths or more within a frame or two). A burst from which the track jumps back to where it left is dropped earlier, as a short excursion. Typical causes: a speck, bump or droplet in the rim, the equipment beside the dish seen through it, a speck in the water, drifting bubbles. A head dip or a fast swim is followed frame by frame and never jumps; short visits out of nowhere (unseen before and after) are not touched. Columns qc_jump_bursts_checked, qc_jump_bursts_dropped, qc_jump_burst_s.
  - "Too small to be the tadpole (a speck?)" stretches (cleaning.drop_small_lookalikes): detections whose eye distance and length are under 0.6x the tadpole's own, at low confidence, that the track jumped to and away from faster than a tadpole can swim, and that did not move. That is a speck or a bubble picked up while the tadpole was out of sight (e.g. water bubbles drifting near the middle of the dish). It is treated as not seen. Columns qc_small_lookalikes, qc_small_lookalike_s; <trial>.small_check.csv lists every stretch with small detections.
  - "Odd body shape (a look-alike?)" stretches (morphology.py): for a second or more, almost every detection had two of these three far from the tadpole's own usual values (under 0.6x or over 1.5x): the distance between the eyes, eyes to gut, eyes to gut to tail tip. That is a detection that does not look like this tadpole: a mark, its mirror image, a detection mixed between the tadpole and a mark, or the tadpole seen side-on. Stretches less than 5 s apart are one row. Check the video; if the tadpole was elsewhere, decide where. Per frame (frames.csv): head_len_rel, body_path_rel (with eye_sep_rel) and shape_odd.
  - Light/dark, lost at the wall for a moment (cleaning.check_light_gaps_in_video): a tadpole swimming along the wall near the border can be lost against the dark rim for less than a second. That used to count as a trip into the dark, and split one swimming bout into two. Now every such moment of up to 5 s is looked at in the video: if the tadpole's body shows in the light all along, the time counts as light and the bout goes on. Real quick trips stay trips (qc_wall_gaps_checked, qc_wall_gaps_light_s).
  - Resting unseen in the video (cleaning.check_rest_in_video): when the model loses a tadpole that was lying still (its head stayed put for a second before it was lost, or after it is found again), the video is looked at once a second at that spot. While the tadpole still shows there and nothing has changed, it is resting unseen: those seconds count as still (speed 0) in Time still, Time swimming, Average speed and Swim starts per minute. Positions are not filled in, so the heatmap, path and distance are unchanged. Where the analysis had left such a stretch out of the ROI share (lost, no zone), it gets the zone of the spot where the tadpole lies (cleaning.rest_gives_zone). Stretches you decided to leave out stay out, and so does time the analysis puts in the dark of the light/dark test (the movement measures there cover the light only; the spot can lie right on the border with the tadpole just past it in the dark). Columns rest_unseen_s and qc_rest_stretches_checked; <trial>.rest_check.csv lists every stretch looked at.
  - Unseen stretches filled from the video (cleaning.fill_from_video): where the model loses the tadpole for up to 10 s, the program looks at those frames itself. It takes away the empty dish (the middle of frames 2-12 s around, where the tadpole has swum elsewhere) so the tadpole shows as a dark shape, and follows that shape forward from the last sighting and backward from the next one. A frame is filled only where both directions found the same shape, so a reflection or a mark cannot lead it astray. The head is put on the shape the way this video's own seen frames show, facing the way it swims (or, while slow, the way it last faced). Why: along the rim over the green the model can miss whole crossings, which were then left out of the ROI share. It does not look further past the dish edge than the model ever puts the tadpole there, so the tadpole's reflection in the wall (a second dark shape just outside it) is not followed. Tested on crossings the model did see, blanked out. Not in light/dark tests (the tadpole cannot be seen over the dark). Filled frames have no eyes or tail, so tail measures and the straddle rule skip them.
  - Two detections per frame (the app's default): the tracking keeps the model's two best guesses in each frame. The first is always the track; the second is used only where the first sits on a look-alike and the second lies away from it, which is then the real tadpole (qc_second_detection_s: seconds that took the second detection).
  - "Something large changed in the picture" stretches: more than 3% of the picture changed during the analyzed part (hands putting the tadpole in late, the whiteboard held up, the dish nudged, the room lights switched on), while a tadpole changes only about 0.2% of it. Nothing is changed in the numbers: look at the video and decide. Columns qc_scene_changes and qc_scene_changed_s (setting scene_check).
  - The video itself is checked too, once a second and without the tracking model. "Not filmed: the camera hung": the camera wrote one still image for a while (the GoPro HERO7 does this). That time counts in no zone and in no movement measure, and a trial that lost more than 20 s in all is left out of group comparisons. "The dish or the camera moved": by more than 1.5 mm. The dish outline and the ROI are moved along where the move could be measured; if not, the trial is marked. "The light or the color changed": the tadpole was shown something else from then on. "The track is not on a tadpole-like shape": nothing like a tadpole lies under the track there. "Two tadpole-like shapes at once" and "A tadpole-like shape the tracking missed": look which one is the tadpole. The last four change no number: look at the video and decide.
  - Click "Check unsure times". A window shows each stretch with four zoomed pictures (just before, start, middle, just after; the ROI outlined in yellow) and one of the whole dish. Click what the tadpole's head was doing: "in the ROI", "outside the ROI", or "leave out" if you cannot tell. Keys 1, 2, 3 do the same, and 0 keeps the computer's result; the arrow keys move between stretches. Start with the longest ones - they change the result the most.
  - Then click "Use my decisions": the tadpoles with new decisions are measured again with them (the tracking is not repeated, and the others keep their results). It says before it starts which tadpoles those are and about how long it takes. The report says how many seconds were decided by a person.
  - Your decisions are saved in times_to_check.xlsx in the results folder (you can also fill it in by hand in Excel) and are kept when you analyze again.
  - The list of stretches: drag a heading's right edge for a wider or narrower column (double-click: fit), click a heading again to sort the other way, and drag the line between the list and the pictures for a wider list. The program keeps these for next time.

IF SOMETHING GOES WRONG
  - "Videos not found" or "drive not connected": plug in the external drive (e.g. the external drive) and try again.
  - A yellow row: read its "Check?" text and open that video's report. Most often the tadpole was hard to see for part of the video; the report shows where.
  - Anything else: "Show the full messages" under the progress shows everything that was done; copy it for whoever looks after the computer.""",

    "database": """\
RESULTS DATABASE
Every trial analyzed with "Analyze videos" is added here by itself (analyzing a trial again replaces it: the newest analysis counts). Nothing leaves this computer.

PAGE 1: THE TRIALS
  - One row per trial: the test (LvD = light vs dark, GvL = green vs light), the PI, the preference class, the swimming bouts, the mean bout duration, and what is known about the trial (social group, mating, drug, tadpole number, date...).
  - Double-click a row to open that trial's results page. Click a column heading to sort by it. Use the LvD / GvL buttons and the search box to narrow the list (in the classic window: "Show" and "Find").
  - The columns are yours to set: drag a heading to move its column, drag its right edge to make it wider or narrower (double-click the edge: as wide as its contents), right-click a heading to sort, fit or hide it. "Columns..." makes any measure a column (every number of the results, in groups, each with what it means); "Column set" above the table has ready-made sets (preference in detail, swimming, body size, all report measures). The table keeps your columns and widths for next time.
  - The summary row at the bottom gives each measure's mean ± SEM and its lowest - highest value, for the trials shown (narrow them with LvD / GvL and the search box) or for the selected ones when several are selected. Hover a cell for n, SD and median. "Compare selected" puts 2 to 8 selected trials side by side, every measure in a row with the highest and lowest marked. "Hide panel" gives the table the whole width; drag the panel's edge for a wider panel, and the line under the table for a taller table.
  - Most information is read from the trial's name by itself (tadpole number, date, drug and before/after, Ind/sparse/dense, IVF, trial number). When a tadpole was tested more than once in a test, a test whose name gives no trial number gets it from the recording dates (e.g. tad331_lvd_11-20-23 is Trial 1 before tad331_lvd-trial2_11-21-23); tests before and after a drug are labeled by the drug instead. A number in the name, in the trial sheet or typed by you always counts first. The social groups can also come from the lab's scoring workbook ("Read social groups from the scoring workbook").
  - To add your own (for example clutch = 3, or group = control), select trials and click "Add information to the selected trials", or "Edit all of it in Excel" to fill in a sheet, then "Read it back from Excel". What you type is never overwritten by a later analysis.
  - To leave a trial out of every report (a bad recording, for example), give it exclude = yes.
  - "Add a results folder" adds results made earlier (any folder with a summary.csv).

THE PREFERENCE CLASSES (FIXED)
  - Light vs dark: extreme avoider PI 0.07 or less; avoider below 0.20; indifferent 0.20 to 0.30; preferrer above 0.30; extreme preferrer 0.78 or more.
  - Green vs light: the same, but extreme avoider 0.06 or less and extreme preferrer 0.61 or more.
  - Indifferent is the same in both tests: the ROI is a quarter of the dish, so 0.25 is what a tadpole gets by chance whatever the stimulus. The 0.05 either side allows for the program's measurement error. Inside it, a tadpole cannot be told from chance.
  - The extremes differ by test because they say what is unusual among normal tadpoles, and the green preference is weaker than the light one. They are those of Barrus et al. 2026. Being extreme is a result, never a reason to leave a tadpole out.
  - The limits are fixed numbers: adding tadpoles never changes anyone's class.

PAGE 2: REPORTS
  - Choose the test first: each report is for one test. Click "Open" to see a report. The line under its name says when it was made, and the round arrow beside "Open" makes it again. Each report is a web page plus an Excel file, saved in the database's reports folder (one folder per test, and a 'Reports - start here' page that lists them all); making it again replaces the old copy.
  - Social groups and IVF vs naturally mated: untreated tadpoles, each counted once with its first test (Trial 2 and later are repeat tests and are left out).
  - Drug before vs after (pCPA, FLX): the same tadpoles before and after the drug, compared tadpole by tadpole. Naturally mated tadpoles only; IVF tadpoles given a drug have their own report (the 'pCPA, IVF' and 'FLX, IVF' buttons) and are never mixed into the naturally mated pairs.
  - Day 1 vs day 2: control tadpoles tested twice. Shows how well a tadpole's first test predicts its second (ICC) and each tadpole's two tests side by side.
  - Age: whether the age at testing goes with the behavior.
  - What goes with the preference: in the control tadpoles only (untreated, naturally mated, first test), which measures and which trial information go with a high or low PI.
  - Each tadpole: every tadpole (controls, IVF, after a drug) read against the control tadpoles, one at a time: how its PI is made (many visits, long visits, few or short visits) and which of its behaviors lean like those of preferring or avoiding tadpoles. Tadpoles whose behavior does not fit their PI are listed first, to look at on the video. The same profile is on each trial's own results page.
  - Time course: time in the ROI minute by minute over the 15 minutes, for the naturally mated and the LabA IVF tadpoles.
  - All data per tadpole: Excel files with one row per tadpole and every measure in its own column (controls, IVF tadpoles and, for LvD, the social groups), for your own graphs.
  - Your own comparison: choose any column, for example drug_phase or a column you added. If the same tadpoles are in every group, choose "tadpole" under "pair them by".
  - Controls are always untreated, naturally mated tadpoles at their first test. Treated and IVF tadpoles appear only in their own comparisons, and every report shows where each tadpole falls among the controls.
  - Up to date? TADPro notes which database each report was made from. The top of this page, the Home page and the 'Reports - start here' page (its 'Up to date?' column) say which reports were made before the database last changed: trials added, taken out or re-analyzed, or information typed in. A note on a trial does not count: report pages show notes without being made again.
  - The reports keep themselves up to date: after an analysis, or when you change the database, TADPro makes the reports that are out of date again in the background. That takes a few minutes for all of them. Keep working, or close the app: they are finished anyway. The earlier report stays in place until the new one is ready. A report open in Excel waits until you close it. If you changed a report's Excel file or put a file of your own in its folder, that file is first copied to "Your edited copies" in the reports folder. To switch this off, uncheck "Keep them up to date automatically".
  - Remake all reports: makes every standing report again from the database as it is now, for both tests, with the time course over the 15 minutes and the 'All data per tadpole' Excel files. It takes a few minutes and you can keep working. A report the data cannot make yet (for example no IVF tadpoles given pCPA) is listed and the others are made. A report open in Excel cannot be replaced: it is left as it was, close it and remake. Reports on trials you selected are left as they were made. From the command line: tadpole db reports (which are up to date) and tadpole db remake-reports.

WHAT IS IN A REPORT
  - In short: the main answer in plain words, then a table with each group side by side and whether they differ.
  - The statistics follow the papers on this assay: mean ± SEM; Mann-Whitney U (2 groups) or Kruskal-Wallis (3 or more); for the same tadpoles, a paired t-test or a Wilcoxon signed-rank test, chosen by the Shapiro-Wilk test; the PI of each group against chance (0.25).
  - How much the tadpoles within a group differ from each other (CV), compared between groups.
  - Each tadpole: pick one and its dots light up in every graph, with its own profile.
  - The Excel file: a "Read me" sheet explaining each sheet, then one sheet per group with one row per tadpole and one column per behavior.
  - The tables in the report pages work like the database table. Click a heading to sort (again: the other way; a third time: back to the order it came in). Drag its right edge for a wider or narrower column (double-click: as wide as its contents). Right-click it to fit or hide a column or to copy the table for Excel. Click a row to mark it, to follow it across a wide table; a wide table scrolls sideways with its first column in view. Longer tables have "Find in this table" (only the rows with every word typed) and "Copy for Excel" above them. A trial's report has "Find a measure" and "Go to..." in the bottom right corner. The page remembers your changes; "Undo changes" puts the table back.
  - The Excel files: every heading has a filter button (sort or filter by any column), and the heading row and the first column stay in view. Numbers have tidy decimals (the cell keeps the full value), the PI columns have a bar from 0 to 1 in each cell, and resting the mouse on a heading shows what it means.""",

    "label": """\
STEP 1 - LABEL FRAMES IN SLEAP

Goal: give SLEAP examples. You click the body parts of the tadpole on a few hundred video frames; SLEAP learns from them.

HOW
  1. Click "Open SLEAP labeling program". The SLEAP window opens (it can take ~20 s).
  2. First time: File > New Project, then File > Add Videos and pick videos from SEVERAL sessions, tadpoles and both assays (light/dark and green/light). Later: click "Open existing project..." and pick your .slp file.
  3. Skeleton (Skeleton tab on the right): nodes left eye, right eye, gut, tail mid, tail end; edges left eye -> gut, right eye -> gut, gut -> tail mid -> tail end. You can load it: Skeleton > Load from file > skeleton_v2.json in the project folder (the "Show skeleton_v2.json" button opens that folder). (An earlier skeleton had a melanocyte point instead of the tail mid; nobody could label the melanocyte reliably, and without a tail mid the tail's shape cannot be measured.)
  4. Labeling Suggestions (right panel): method "image features", ~20 frames per video, Generate. Label each suggested frame:
      - if the frame already shows a GRAY pre-placed skeleton (projects built by the experiment scripts do this), double-click it to turn it into an editable one, then drag EVERY point to its exact spot - the pre-placement is only a rough guess;
      - otherwise double-click on the tadpole to place a full skeleton, then drag each point to the right spot;
      - left/right eye = the TADPOLE'S own left/right (be consistent). From above, the eyes are the two small dark dots on the left and right edges of the clear head, in front of the dark gut. Click the CENTER of each dot: head direction, head turns and head tilt are all measured from these two points, so they are the most important points to get right;
      - gut = center of the dark gut coil, always the same spot;
      - tail end = the very tip of the tail (the faint end counts);
      - tail mid = on the middle line of the tail, halfway between the gut and the tail end measured ALONG the tail. On a bent tail it sits on the curve, not on the straight line between gut and tip;
      - if a point is not visible (e.g. the tail tip over the dark area), mark it "not visible" - never guess. In SLEAP, right-click the point (on a skeleton you have double-clicked): it is hidden; right-click again to show it. Points the gray skeleton did not have start hidden.
  5. Save often (Ctrl+S). Start with 100-150 frames.

WHICH FRAMES MATTER MOST
Tadpole over the DARK area, at the ROI border, against the wall, hovering head-down, fast swimming (blurred), strongly bent. Hard frames teach the model the most.
Every CAMERA SETUP you will track: each resolution (1080p, 2.7K), frame rate and orientation (upright, upside down, portrait). A model works well only on setups it has seen; 8-10 frames from one video of each setup are enough.

VIDEOS ON AN EXTERNAL DRIVE
The project stores where each video is, not the frames. Connect the drive (e.g. the external drive as E:) before opening the project, labeling or training. If SLEAP cannot find a video it asks for its new location.

IMPROVE LATER (human in the loop)
After a first model exists (step 2): in SLEAP use Predict > Run Inference on new suggested frames, fix the mistakes, save, and train again under a new model name. Two or three rounds (200-400 frames) usually give a reliable tracker.

ADDING FRAMES AND TRAINING THE NEXT MODEL
  1. Keep one labeling project per lab, with a version in its name (my_labels.v001.slp, v002, ...). Each version holds everything of the one before plus new frames, so always open the highest one.
  2. In SLEAP, click the "Labeling Suggestions" tab (under the videos list): it lists the suggested frames and how many are labeled. SPACE = next suggested frame, Shift+SPACE = previous.
  3. On each frame: double-click the GRAY skeleton (a model's guess) and drag every point onto the tadpole. If no tadpole is visible, delete the gray skeleton. If a part cannot be seen, right-click that point to mark it "not visible": never guess a point. Only skeletons you double-clicked are used for training.
  4. Save, close SLEAP, and merge the labels with tracking\\scripts\\merge_training_labels.py (its first lines explain every option): it checks your corrections (swapped eyes, points off the image), keeps about 1 in 6 corrected frames out of training as TEST FRAMES, and adds automatic labels if you have them.
  5. Train on the merged file (step 2, or tracking\\scripts\\train_topdown.ps1 -InitFrom <the newest model>).
  6. Compare the old and the new model on the test frames with tracking\\scripts\\skeleton_error.py, and on trials you scored by hand. Never train on frames of those trials' videos: list them for merge_training_labels.py (--validation-trials).
  7. A new model is not used until you choose it. tracking\\runs\\recommended_model.txt names the model for each test. Change a test's model only if the new one does at least as well on that test's hand-scored trials.""",

    "train": """\
STEP 2 - TRAIN A TRACKING MODEL

Goal: turn your labels into a model that finds the tadpole and its body parts.

A VERSIONED LABELING PROJECT: NOT HERE
To train the next model from a versioned labeling project (my_labels.vNNN.slp), close SLEAP and merge it first with tracking\\scripts\\merge_training_labels.py (Help of step 1, "Adding frames and training the next model"): about 1 in 6 corrected frames is kept out as test frames, swapped eyes are fixed, and the automatic labels are added. This tab skips all of that, so it refuses a versioned labeling project (<name>.vNNN.slp) and test frames (test_*.slp).

HOW
  1. Labels file: a merged training file (labels\\train_<model>.slp, made by "Train the next model.bat"), or the .slp project of your own that you saved in step 1 (not a versioned <name>.vNNN.slp).
  2. Model name: the next free name is filled in. Use a NEW name for every training round so you can compare and keep the best. A model that is already installed, or named in tracking\\runs\\recommended_model.txt (a model in use or retired), is never trained over. Letters, numbers, _ and - only.
  3. Leave "Use tadpole-tuned settings" checked (recommended, see below).
  4. Start from model: the newest trained model is pre-selected. Training then continues from what that model already learned (fine-tuning) instead of starting from zero, which is much faster. Pick "(none - start from scratch)" only for a completely new camera setup, or to compare.
  5. Click "Start training". Two models are trained one after the other:
      - centroid: finds where the tadpole is in the whole frame;
      - centered instance: zooms in and finds eyes, gut and tail.
  6. Watch the log: "val/loss" going down means it is learning. Training stops by itself when it stops improving; max epochs is only an upper limit.
  7. At the end an accuracy summary is printed. Look at the typical (median / p50) distance error in pixels for each body part: a few pixels for eyes and gut is good; the tail end is usually worse. If a part is poor, label more frames where it fails and train the next version.

WHAT "TADPOLE-TUNED SETTINGS" CHANGE (vs. SLEAP's automatic defaults)
  - rotate training images in all directions (seen from above, a tadpole can face any way);
  - vary brightness and contrast (the same tadpole over light, dark and green screens);
  - use grayscale (results don't depend on the stimulus color);
  - center everything on the gut (the most reliably visible part);
  - spend extra effort on hard points (eyes, tail tip);
  - train on frames that show no tadpole (empty frames: what is NOT a tadpole), but let them count only a quarter as much as a labeled tadpole. At full weight a model learns to doubt a real tadpole resting at the wall;
  - keep prepared images on disk and load them with 4 parallel workers (keeps the GPU busy), and wait longer before stopping early.

TIME
On the RTX 2080 Ti with ~300 labeled 2.7K frames: about 2-2.5 h from scratch (centroid ~1 h, centered instance ~1-1.5 h); starting from an earlier model about 1 h (measured: 61 min for 361 frames, centroid ~22 min, centered instance ~36 min). You can keep using the other tabs meanwhile. "Stop" ends training; the best model so far is kept. Don't train two models at the same time: they share the one GPU.

WHERE ARE THE MODELS?
tracking\\runs\\<name>_centroid and tracking\\runs\\<name>_centered_instance.""",

    "join": """\
JOIN VIDEO PIECES: one video per trial
Why: a GoPro cuts a long recording into pieces of about 4 GB (GX012121, GX022121, GX032121 = pieces 1, 2, 3 of recording 2121). A 17-18 minute trial is usually 2 or 3 pieces. This joins the pieces of each recording into one video with the trial's name, compares it with them, and then deletes the pieces, so that each recording is on the drive once and not twice.
  Step 1. Open a session. The list shows every folder with camera pieces next to the sessions you opened before, and the camera's card while it is connected: how many recordings, how big they are, and whether they are joined already. "Choose folder..." (or dropping a folder on the page) opens any other one. The recordings on the camera's card are joined straight from it, nothing has to be copied first: type the session's name (e.g. LabA-IVF559-564_LvD_12-30-24) in "Session name" in step 2, and the tadpoles' names follow from it.
  Step 2. Each recording shows its whiteboard (click it to see it larger, and to choose another moment of the board; the round arrow turns it) and a suggested name. The tadpole's number comes from the folder name (LabA-IVF499-503_LvD_11-24-24 gives LabAIVF_499_LvD_11-24-24, LabAIVF_500_..., and so on). The test, LvD or GvL, is what the dish in the video shows, so a session with both tests is named right (LabA-IVF549-554_GvL+LvD_12-22-24 gives LabAIVF_549_GvL_12-22-24, LabAIVF_550_LvD_12-22-24, ...). What the folder name says about a drug or the test number is kept in every name, written the way the results database reads it (LabA-IVF529-532_LvD_preFLX_11-30-24 gives LabAIVF_529_LvD_preFLX_11-30-24; also postFLX, prepCPA, postpCPA, Trial2), so that each trial is filed as before or after its drug. Compare every name with the number on its whiteboard and type a correction if needed. If a tadpole has no recording in the folder (taken out), the next names skip its number by themselves when the camera's recording numbers skip too; an orange note says so.
  Step 3. Check where the joined videos go (the session's own folder; for the camera's card, a new folder beside the sessions joined before; or click "Change...") and click "Join ... videos". Each recording is copied as it is: no quality is lost. Before a joined video gets its name, it is compared with its pieces packet by packet (every bit of video and sound, in order): a video that is not exactly its pieces is not kept, and the page says why.
  - Deleting the pieces: this is checked at first; uncheck "Delete the camera pieces" to keep them (the joined videos then go to the project's joined_videos folder). A recording's pieces are deleted only after its joined video was compared with them and is exactly the same. They stay when anything differs, when a piece was changed meanwhile or is open in another program. Deleted pieces do not go to the Recycle Bin, and the joined video is then the only copy, unless you have another (the camera's card, a backup). Pieces on the camera's card and single pieces (a recording that was stopped early) are never deleted. The camera's own motion-sensor data, which only the pieces hold, goes with them; TADPro does not use it.
  - Recordings joined before: they are found by what is in the video, also when the joined video has another name or is on another drive. Then only the pieces are left to compare and delete: "Check and delete joined pieces" under the list does it for all sessions at once.
  - Trials that were analyzed from their pieces keep working: TADPro remembers which joined video holds each deleted piece, for "Check unsure times" and for measuring again.
  - Room on the drive: when the pieces are deleted, joining needs room for one recording at a time (about 8-10 GB); when they are kept, for all of them.
  - "Analyze the joined videos right away" starts the analysis when the joining is done (or after the analysis that is running). Videos whose trial is in the results database already are left out.
  - You do not have to join before analyzing: the analysis joins a recording's pieces by itself. Joined videos are simply easier to keep, watch and share.
  - The camera can hang: the video then shows one still image for a while, or to the end (the GoPro HERO7 does this). TADPro looks for every such second in each joined video, up to 16:00, and says so in the video's row. The analysis finds them too and does not count them. A trial that lost more than 20 s in all, or whose picture stayed frozen to the end, is left out of group comparisons. If you can, test that tadpole again.
  - Dates: each joined video gets the day it was filmed, so Windows shows the right "Media created" date. If the camera's own clock is wrong (Windows shows the GoPro pieces as filmed in 2016 or 2017), the date in the video's name is used instead. For a camera whose clock error is known (CLOCK_ERRORS in joining.py), the time of day is corrected too. Set the camera's clock to stop this: connect it once to the GoPro Quik app, or set Date & Time in the camera's Preferences. The analysis never uses the camera's clock: a trial's date always comes from its name.
""",
    "track": """\
STEP 3 - TRACK YOUR VIDEOS

Goal: run a trained model on trial videos. Each video gives a <video>.predictions.slp file with the eye, gut and tail positions in every frame.

HOW
  1. Videos: pick ONE video, or a FOLDER (every .mp4, .avi, .mov, .mkv or .m4v in it is tracked).
  2. Model: leave "automatic (best for each test)": the app looks at each video's dish and uses the model that tracking\\runs\\recommended_model.txt names for that test. The newest model is not always the best.
  3. Output folder: where predictions go (default: results\\<video folder name>\\tracking in the project folder, never inside the video folder).
  4. Click "Start tracking". Videos that were already tracked are skipped (uncheck the box to redo them).
  5. Optional: check "Analyze right after tracking" to run step 5 automatically with the settings currently entered on the Analyze tab.

CHECK THE RESULT (recommended for the first videos)
Click "Open a predictions file in SLEAP": the points are drawn on the video. Scroll through, especially frames where the tadpole is over the dark area. If the tracker fails somewhere, label those frames (step 1) and train a new model.

GOOD TO KNOW
  - Speed: about 50 frames per second on the lab PC's GPU (RTX 2080 Ti). A 17-min 2.7K video at 60 fps takes about 20 min, a 1080p video at 24 fps about 8 min. Track a day's videos overnight.
  - The app tracks with tracking\\scripts\\fast_track.py: the same models and points as SLEAP's own sleap-track, about 4x faster, because frames are resized on the GPU instead of the CPU.
  - Only ONE tadpole per video is tracked (the most confident detection in each frame). A second detection per frame is kept too: the analysis uses it only where the first sits on a mark or reflection that the video check finds, and the second lies away from it.""",

    "arena": """\
STEP 4 - DISH AND STIMULUS ZONES

Goal: tell the analysis where the dish wall is (for thigmotaxis and mm units) and where the stimulus ROI is (for preference). The Analyze step does this automatically for every video; use this tab to CHECK it, or to fix it by hand.

AUTOMATIC
  1. Pick a video and enter the dish's inner diameter in mm (the lab's 14 cm dishes are 138 mm inside, the value filled in; measure the inside at the water line for exact mm values).
  2. Click "Detect automatically". After ~10 s the picture shows the RED CIRCLE (inner wall of the dish = the swimmable area) and the COLORED ZONES with their share of the dish (e.g. light 25%).
  - The automatic result is checked. It is doubted when the ROI is far from a quarter of the dish (outside 22-32%), when the quarter's corner lies more than 0.15 dish radii from the dish center, or when the dish wall does not lie on the circle. Then the circle was probably fitted to the light quarter's wall only (too small) or ran past the dish (too big). The program then fits the circle to the inner wall again, starting from the quarter's corner (the dish is placed centered on it), and keeps the result that looks right; the notes say "re-fitted". For stimuli that are not a quarter, turn it off (setting arena_check: false; command line: tadpole arena --no-check).
  3. If it looks right, you are done: the layout is saved next to the video as <video>.arena.yaml, and the Analyze step uses it automatically. If the video folder is read-only (e.g. a lab drive), the message line says "NOT SAVED" and suggests results\\layouts in the project folder instead: click "Save layout", then choose that folder as "Layouts folder" on the Analyze tab.

DRAW IT YOURSELF (if the automatic result is wrong)
  1. Click "Draw by hand". The video background appears.
  2. Click 3 or more points ON THE INNER WALL of the dish (spread around), then "Fit dish circle".
  3. Zones: click 2 points on a straight stimulus border, OR click the corners around the ROI (for a quadrant: the dish center and two points just OUTSIDE the wall where the quadrant's edges meet it). Then "Make zones" and "Save layout".

DARK VIDEOS (25% light ROI on a 75% dark screen)
On a dark screen the dish wall may be nearly invisible. Record a few seconds of an all-white screen at the start of each session (camera and dish not moved), detect the dish on that video, then for the trial videos choose its layout under "Reuse dish circle from": the circle is copied and only the zones are detected.

CONTROLS
All-white or all-dark control videos correctly get NO zones.""",

    "analyze": """\
STEP 5 - ANALYZE BEHAVIOR

Goal: compute all behavior measures from the predictions.

HOW
  1. Predictions: one .predictions.slp file, or the folder that contains them.
  2. (Easier: the "Analyze videos" tab does tracking and analysis in one go, with the lab protocol. This tab is for predictions you already have, other settings, or a trial sheet.)
  3. Protocol: leave "Lab protocol" (analyzes 1:00 to 16:00 of the video = exactly 15 min, like the hand scoring; 138 mm dish; the head decides whether the tadpole is in the ROI). "Whole video" analyzes everything with general settings. For your own settings: click "New settings from preset...", edit the file that opens in Notepad (every setting is explained in it), save, and choose it as the settings file; the protocol then switches to "My settings file".
  4. Trial information (optional but very useful): click "Create trial sheet..." - a CSV with one row per trial opens. Fill in assay, condition, stage, clutch, clock time, ROI position, animal ID... These columns are copied into the results table so you can sort and compare groups.
  5. Advanced options (check "Show advanced options"; normally not needed). "Videos folder": where to look for a video that was moved and is not found by itself (the videos are used to find the dish and zones and for the pictures in the reports). "Layouts folder": dish/zone layouts saved by hand somewhere else (layouts saved in step 4 next to the videos are used automatically). "One layout for all": a single layout file for every trial. "Reuse dish circle from": copies only the dish circle (dark videos, see step 4).
  6. Choose the output folder, then click "Run analysis".

GOPRO CHAPTERS ARE JOINED AUTOMATICALLY
GoPro cameras split long recordings into ~4 GB pieces: GH01xxxx is part 1 and GH02xxxx part 2 of recording xxxx. Track all pieces; the analysis joins them in order into one trial. If the folder is named for its tadpoles (e.g. LabA-IVF_537-540_GvL_12-18-24), each trial gets its tadpole's name (LabAIVF_537_GvL_12-18-24). Otherwise it is named for the recording, e.g. GH2105: use that name in the trial sheet, with a "tadpole" column to say which tadpole it was ("Create trial sheet..." fills the names in).

THE TRIAL WINDOW: 1:00 TO 16:00
With the 15-min preset, the analysis starts at 1:00 and ends at 16:00 of the video (video time, as when scoring by hand), so every trial covers the same 900 s. The PI (roi_frac_time) = ROI seconds / seconds with a known place: 900 in most trials, a little less where the tadpole was lost and nothing told where it was (roi_frac_time_min and _max give the possible range). The whiteboard slate and the acclimation are inside the first minute. If a video stops before 16:00, a warning says how many seconds are missing (qc_window_short_s); fractions are then out of the shorter time, so for a score out of 900 s divide the seconds (time_s_light, time_s_green) by 900. To time the window from the end of the slate instead, set align_to_scene_start: true in the settings file (the detected slate end is reported as scene_start_s).

LIGHT vs DARK VIDEOS (tadpole invisible over the dark area)
The preset sets hidden_zone: dark. Time out of sight that starts and ends at the ROI border counts as time in the dark. Speed, swim starts, stalls, wall-hugging and turning are measured only inside the light ROI (entering, inside, exiting, at the border). They are left blank in the plain report if the tadpole was seen there for under a minute. Green/light videos are analyzed everywhere. Exclude a trial by writing "no" in the include column of the trial sheet.

RESULTS
  - overview.html ("Open overview"): one row per trial with the main numbers in plain words; trials that need a look are yellow, with the reason. Click a trial's name for its report.
  - results.xlsx ("Open in Excel"): the same key table, every measure, the minute-by-minute numbers, and a "Read me" sheet that explains each column.
  - times_to_check.xlsx ("Check unsure times"): every stretch where the computer had to guess, with its video time. The tadpole was lost where it should be visible, or in the light where the video cuts off a part of the dish; or there was a short gap next to the ROI edge; or it lay across the ROI edge for 2 s or more; or the detections may be a mark on the dish. It also lists what the checks of the video itself found, once a second and without the model: the camera hung, the dish moved, the light or color changed, something large changed in the picture (hands, the whiteboard, the lights), or no tadpole-like shape lies under the track. Look at those in the video. Decide them in the "Check unsure times" window (pictures of each one) or type "in the ROI" / "outside the ROI" / "leave out" in the "Your decision" column in Excel; then analyze the same folder again and your decisions are used for every number. They are kept when you analyze again, even with other settings (they are stored by video frame).
  - summary.csv: ONE ROW PER TRIAL with every measure under its short technical name - for Prism, R or scripts.
  - <trial>\\<trial>.roi_visits.csv: one row per ROI visit with its start and end in VIDEO time (video_start, video_end), duration, which border it came in and went out by, its type (pass-through, turned back, peek), whether it was a quick re-entry and which kind (head dip or excursion), turn-backs and stalls inside it, entry/exit speed and how deep into the ROI it went.
  - <trial>\\<trial>.border_approaches.csv: every time the tadpole swam up to the ROI border, with its video time, which border, how close it came, what it did (turned back / crossed) and how far it turned (U-turn or not). Use the video times to look at examples in the video.
  - <trial>\\<trial>.quarters.csv, .crossings.csv, .edge_approaches_wall.csv: how the preference showed in swimming - the ROI quarter against the three other quarters of the same size (speed, resting, time to swim through), the speed around every entry into the ROI, and what the tadpole did each time it swam up to an edge along the wall. Needs both sides of the ROI to be visible (green/light, or light/dark filmed with infrared).
  - "Plain report": pick up to 8 tadpoles and get heat maps, swim paths and all of the above as figures with axes in cm, mm per second and minutes (a sub-folder of the results, open summary.html).
  - <trial>\\<trial>.report.html: figures and all measures for one trial (double-click a trial in the list on the left).
  - timebins_all.csv: measures per minute, for time courses.
  - per-trial CSVs: every frame, every swim episode (<trial>.swim_episodes.csv: from a swim start to the next stop), every stall, every ROI visit (= swimming bout).
  - Warnings in each report point out problems (e.g. tracking gaps over the dark area, or zones that were auto-detected and should be checked on the arena picture).

COMPARING GROUPS ("Compare groups")
After the analysis, click "Compare groups" and choose the trial-sheet column with the groups (e.g. condition). For every key measure you get one sentence - the mean ± SEM of each group (as in the papers on this assay), whether the groups differ (and how strongly), and for time in the ROI whether each group is above or below chance - plus plots with one dot per trial. If the same tadpoles were tested twice (before/after a drug), also choose the column with the tadpole number: each tadpole is then compared with itself. Files: group_comparison_<column>.html (opens) and .xlsx (numbers for Excel / Prism), in the results folder. Tests as in the papers on this assay: Mann-Whitney and Kruskal-Wallis for different animals; for the same tadpoles before/after, a paired t-test when both days look normal (Shapiro-Wilk), otherwise Wilcoxon. "Corrected" p-values allow for testing many measures at once.

KEY MEASURES (full list: Help tab)
  - roi_frac_time: share of time in the ROI (= the "PI" of manual scoring; chance 0.25).
  - preference_index: area-corrected; 0 = chance, +1 = only in the ROI, -1 = never in the ROI.
  - roi_sampled_frac: the same, sampled once per minute (comparable to scoring by eye).
  - roi_n_visits (swimming bouts), roi_entries_per_min, roi_mean_visit_s (bout time), post_entry_speed_*, roi_border_rejection_frac.
  - How it stays in the ROI: roi_frac_visits_turned_back, roi_head_dip_frac, roi_quick_excursion_frac, roi_border_uturns, roi_stall_s.
  - frac_time_edge (thigmotaxis), n_swim_starts (started swimming after a stop), frac_time_hovering, frac_time_quiescent.""",
}

# ----------------------------------------------------------------------------- tooltips
FIELDS = {
    "compare": "Compare groups of trials (e.g. the conditions in your trial sheet) on every key measure: a "
               "sentence per measure (do the groups differ, and how much), plots with one dot per trial, and an "
               "Excel file with the numbers for Prism. Time in the ROI is also tested against chance.",
    "cmp_group": "The trial-sheet column that says which group each trial is in, e.g. condition (Dense / Sparse / "
                 "Individual) or treatment. You can also type a column name.",
    "plain_report": "Figures for a few tadpoles (up to 8) that anyone can read: heat maps, swim paths, time in the "
                    "ROI minute by minute, swimming measures, and how the preference showed in swimming (the ROI "
                    "quarter against the three other quarters: speed after entering, where it rested, U-turns at "
                    "the edges). Axes in cm, mm per second and minutes. Saved in a sub-folder of the results.",
    "plain_label": "The trial-sheet column used to name each tadpole in the figures (e.g. tadpole = 7). Empty = "
                   "the video name.",
    "cmp_pair": "Leave empty if every trial is a different tadpole. If the SAME tadpoles were tested in both "
                "groups (e.g. before and after a drug), choose the column with the tadpole's number: the test "
                "then compares each tadpole with itself (more sensitive). Only for exactly 2 groups.",
    "review": "Go through the times the computer was unsure about (it lost the tadpole, or the tadpole lay across "
              "the ROI edge), with pictures from the video, and say what really happened: in the ROI, outside, or "
              "leave out. Then 'Use my decisions' measures the tadpoles with new decisions again; the others keep "
              "their results. Your answers are kept in times_to_check.xlsx in the results folder.",
    "quick_videos": "The trial videos: click 'Folder...' to pick a folder (every video in it is analyzed) or "
                    "'File...' for a single video. They can stay on the external drive; keep it connected "
                    "until the app is done. Nothing is written into this folder.",
    "quick_diam": "The inside diameter of the dish, in millimeters. 138 = the lab's standard dish. Used only to "
                  "give distances and speeds in mm; time in the ROI does not depend on it.",
    "quick_out": "Where the run folders go. Leave empty: the project's 'results' folder. Each run makes its own "
                 "folder in here, named by date, test and videos (e.g. '2024-11-19 LvD - LabA-Tad476-478'). Videos "
                 "tracked before in a run folder here are not tracked again.",
    "quick_more": "Show the tracking-model choice. Leave it on 'automatic (best for each test)' unless you were told "
                  "otherwise.",
    "quick_runs": "The run folders in the results place, newest first (the run just made comes first). The buttons "
                  "open the one chosen here.",
    "home_expert": "Show the tabs for labeling, training, tracking, the dish and zones, and the analysis step by step "
                   "(tabs 1-5). Only needed to teach the app (new labels, a new model) or for special cases.",
    "home_backup": "TADPro copies the project folder to the backup drive by itself: once a day, and soon after new "
                   "results, while it is open and the drive is connected (uncheck 'Once a day by itself' to do it "
                   "only with 'Back up now'). In it: the results, the results database, the experiments, the trained "
                   "models and the history of every change. Only new or changed files are copied, and nothing in the "
                   "backup is ever deleted. The database and your decisions are also kept as dated copies (the folder "
                   "'Dated copies'), so an earlier state can be brought back. The VIDEOS ARE NOT in the backup: they "
                   "are too large. Once a recording is joined and its camera pieces are deleted, the joined video is "
                   "the only copy, so keep a second one on another drive. Nothing leaves this computer.",
    "db_dir": "The folder that holds the database (tadpole_results.sqlite) and its reports. Default: the project's "
              "'database' folder. Choose a shared folder to keep one database for the lab.",
    "db_test": "Show the trials of one test only (LvD = light/dark, GvL = green/light).",
    "db_search": "Type part of a trial name or of any value in the table.",
    "db_add": "Add the trials of a results folder made earlier (any folder with a summary.csv): a run folder, or an "
              "analysis folder from the expert tabs.",
    "db_set": "Give the selected trials a value in a column, e.g. group = control, clutch = 3, or exclude = yes to leave "
              "them out of every report. An empty value removes yours (the value read from the trial's name shows "
              "again).",
    "db_excel": "Write every trial's information (social group, drug, your own columns...) to an Excel sheet to fill "
                "in (add a column for something new, e.g. clutch); then 'Read it back from Excel'.",
    "db_import": "Read the information sheet back after editing it in Excel (save and close it first).",
    "db_remove": "Take the selected trials out of the database. Their results folders are not touched; adding the "
                 "folder again brings them back.",
    "db_cmp_factor": "The column whose groups are compared, e.g. drug_phase, origin or a column you added.",
    "db_social": "Single vs sparse vs dense, for the chosen test: every key measure, mean ± SEM, Kruskal-Wallis with "
                 "pairwise Mann-Whitney U, and each group's PI against chance (25%). Untreated tadpoles, one test per "
                 "tadpole (its first).",
    "db_age": "Age in days post fertilization (dpf) at testing, for the chosen test: every tadpole is tested at "
              "stage 48, so this asks whether the age in days still goes with the PI, its build-up or loss over "
              "the trial, or how it is shown. Untreated, naturally mated tadpoles, first test each; groups by "
              "age (mean ± SEM, Kruskal-Wallis) and the Spearman correlation of each measure with dpf. Opens "
              "the report page.",
    "db_drug": "The same tadpoles before vs after the drug (pCPA or FLX), for the chosen test: each tadpole's first "
               "test before and first test after, paired by tadpole (Shapiro-Wilk, then paired t-test or "
               "Wilcoxon signed-rank, as in Barrus et al. 2026). Tadpoles with only one of the two tests are "
               "left out and named. pCPA and FLX use naturally mated tadpoles only; 'pCPA, IVF' and 'FLX, IVF' make "
               "the IVF tadpoles' own report (IVF tadpoles are never mixed into the naturally mated pairs). Opens "
               "the report page.",
    "db_mating": "IVF vs naturally mated (every tadpole whose name does not say IVF), for the chosen test: every key "
                 "measure, mean ± SEM, Mann-Whitney U, and each group's PI against chance (25%). Untreated tadpoles, "
                 "one test per tadpole (its first).",
    "db_cmp_pair": "Leave empty if each trial is a different tadpole. If the same tadpoles are in both groups (e.g. "
                   "before and after a drug), choose 'tadpole': the paired test is used. Only for exactly 2 groups.",
    "db_factors": "The atlas: in the control tadpoles, every behavior and piece of trial information against the "
                  "preference index (PI), strongest links first, with q-values for testing many at once.",
    "db_repeat": "Control tadpoles (untreated, naturally mated) tested twice in the chosen test: their first two tests "
                 "as day 1 and day 2 (always from every trial of the test). "
                 "How well each tadpole's day 1 predicts its day 2 (ICC: two-way, absolute agreement, "
                 "single measure), the spread on each day (CV) and each tadpole's two days side by side; also per social "
                 "group.",
    "db_profiles": "Every tadpole of the chosen test (controls, IVF, after a drug, repeat tests), each read against "
                   "the control tadpoles: how its time in the ROI is made (many or long visits) and which of its "
                   "behaviors are like those of tadpoles that prefer or avoid the ROI. Web page (pick a tadpole) and "
                   "Excel (one row per tadpole, for graphs).",
    "db_timecourse": "Time in the ROI minute by minute over the 15 minutes, as mean ± SEM: the naturally mated tadpoles, the "
                     "LabA IVF tadpoles, and both together. It shows whether a preference is there from the start, "
                     "grows, or fades. Web page, figures and Excel. Always made from every trial of the test.",
    "db_pertadpole": "Excel files with one row per tadpole and every measure in its own column, with the test on its "
                     "own page: the naturally mated control tadpoles, the IVF tadpoles, and (LvD) the social groups. "
                     "For your own graphs and statistics. Always made from every trial.",
    "db_only_sel": "Use only the trials selected in the table for the report.",
    "db_workbook": "Give every tadpole listed in the lab's scoring workbook its social group (sheets 'Dense LvD', 'Sparse "
                   "LvD', 'Individual LvD'; a block per tadpole headed 'TAD 419'). Remembered: read again whenever "
                   "trials are added.",
    "db_export": "The whole database as one Excel file: per test, the key results with the factors, and every measure.",
    "quick_model": "The trained 'eye' of the app that finds the tadpole. 'automatic (best for each test)' is chosen "
                   "for you: the one named for each test in recommended_model.txt (check each against hand "
                   "scoring); change it only if you were told to.",
    "an_protocol": "Which part of each video is analyzed, and how. 'Lab protocol' = the lab's 15-min test: video "
                   "time 1:00 to 16:00 (exactly 900 s, like the hand scoring), 138 mm dish, the head decides "
                   "whether the tadpole is in the ROI, and on light/dark videos the dark part counts as hidden. "
                   "'Whole video' = everything, general settings. 'My settings file' = the file chosen below.",
    "label_project": "Optional: an existing SLEAP project (.slp) to open directly. Leave empty to start SLEAP "
                     "with no project (then File > New Project / Open Project).",
    "train_labels": "A merged training file (labels\\train_<model>.slp) or a SLEAP project of your own from step 1. "
                    "Not a versioned labeling project (my_labels.vNNN.slp): merge that first with "
                    "tracking\\scripts\\merge_training_labels.py (it keeps the test frames out and checks the labels).",
    "train_name": "Name for this model: the next free name is filled in. Use a new name every time you retrain "
                  "so older models are kept: an installed model, or one named in recommended_model.txt, is never "
                  "trained over. Letters, numbers, _ and - only.",
    "train_epochs": "Upper limit of training rounds. Training normally stops earlier by itself when the model "
                    "stops improving. 200 is a safe default; use 5 for a quick test that everything works.",
    "train_tune": "Recommended. Applies settings designed for one small tadpole seen from above on light, dark "
                  "and green screens (all-direction rotation, brightness/contrast variation, grayscale, gut "
                  "anchor, focus on hard points). Uncheck only to compare with SLEAP's plain defaults.",
    "train_init": "Start from an earlier model's learned weights instead of from zero (fine-tuning). The new "
                  "model already knows what a tadpole looks like, so training needs far fewer rounds (roughly "
                  "half the time or less) and usually ends at least as accurate. The newest model is chosen for "
                  "you. If its skeleton differs (other points), only its image features are reused and the "
                  "point outputs are learned anew. Choose '(none - start from scratch)' for a completely new "
                  "camera setup or to compare.",
    "join_folder": "The folder with the video pieces (e.g. a GoPro session: GX01xxxx, GX02xxxx, GX03xxxx). Only this folder, not its subfolders.",
    "join_free": "Each recording's pieces are deleted only after its joined video was compared with them and is exactly the same, every bit of video and sound. They do not go to the Recycle Bin. Uncheck to keep them.",
    "join_pattern": "The name each joined trial gets, with {n} where the tadpole number goes, e.g. NM_{n}_LvD_11-24-24 or LabAIVF_{n}_LvD_11-24-24.",
    "join_first": "The tadpole number of the first recording filmed (the recordings are numbered in the order they were filmed).",
    "join_skip": "Tadpole numbers that have no recording in this folder (e.g. 503 if it was taken out), separated by commas. They are skipped when numbering.",
    "join_out": "Where the joined videos go. When their pieces are deleted: the session's own folder. When the pieces are kept (always in the classic window): the project's joined_videos folder. From the camera's card: a new folder, named for the session, beside the sessions joined before.",
    "track_videos": "One video file, or a folder: every video in that folder is tracked.",
    "track_model": "Which trained model to use. Models appear here after step 2 finishes. 'automatic (best for each "
                   "test)' uses each test's validated model (tracking\\runs\\recommended_model.txt); a higher version is not "
                   "always better.",
    "track_out": "Where the .predictions.slp files are written. Default: results\\<video folder name>\\tracking in the project folder (never inside the video folder).",
    "track_skip": "Skip videos that already have a predictions file in the output folder (saves time when you "
                  "add new videos to a folder). Uncheck to re-track everything, e.g. with a better model.",
    "track_analyze": "After tracking, run the analysis (step 5) on the new predictions using the settings "
                     "currently filled in on the Analyze tab.",
    "arena_video": "A trial video. The app builds a 'background' picture (the median of many frames, so the "
                   "moving tadpole disappears) and finds the dish and the stimulus zones on it.",
    "arena_diam": "Inner diameter of the dish in millimeters (at the water line). Enables results in mm and "
                  "mm/s. The lab's 14 cm dishes are 138 mm inside (the lab protocol's value). Leave empty for body-length units only.",
    "arena_from": "Optional: a layout (.arena.yaml) from a well-lit video of the SAME session/camera position "
                  "(e.g. an all-white screen). Its dish circle is reused and only the zones are detected. Use "
                  "this for dark-screen videos where the wall is hard to see.",
    "arena_out": "Where to save the layout. Default: next to the video as <video>.arena.yaml - the Analyze "
                 "step then finds it automatically. If the video folder is read-only (e.g. a lab drive), the tab "
                 "says so and suggests results\\layouts in the project folder: choose that folder as 'Layouts "
                 "folder' on the Analyze tab.",
    "an_preds": "A single .predictions.slp (or SLEAP .analysis.h5) file, or the folder that contains them.",
    "an_videos": "Normally leave empty: videos that were moved are found by themselves on every connected drive. "
                 "Only if a video is not found: the app looks for each video by its file name in this folder.",
    "an_config": "Only needed for your own settings (normally leave empty and use the Lab protocol above). "
                 "'New settings from preset...' makes a settings file and opens it in Notepad; every setting is "
                 "explained inside it. Choosing a file here switches the protocol to 'My settings file'.",
    "an_meta": "Optional trial sheet (CSV). First column = trial name (video name without extension); other "
               "columns (assay, condition, stage, clutch...) are copied into summary.csv. Use 'Create trial "
               "sheet...' to get a pre-filled template.",
    "an_layouts_dir": "Optional: a folder of checked layouts named <trial>.arena.yaml (e.g. the 'layouts' folder "
                      "of an experiment). A trial's layout there is used instead of automatic detection.",
    "an_layout": "Optional: ONE layout file used for every trial (only if the camera, dish and stimulus were "
                 "identical for all). Normally leave empty: each video gets its own (auto or step 4).",
    "an_arena_from": "Optional: reuse only the dish circle from this layout for every trial (zones are still "
                     "detected per video). Handy for dark-screen sessions with a white calibration clip.",
    "an_diam": "Dish inner diameter in mm. Overrides the settings file. Empty = use the settings file value.",
    "an_out": "Folder for all results: overview.html (open in a browser), results.xlsx (Excel), summary.csv, "
              "timebins_all.csv and one sub-folder per trial.",
}

# ----------------------------------------------------------------------------- reference
# (pre-formatted, monospace: shown in the Help tab and the TXT file)
METRICS = """\
WHAT THE MAIN MEASURES MEAN
(BL = body length of THAT tadpole, measured from its own video: eye midpoint -> gut -> tail tip,
 taken at the 90th percentile over the trial, because a bent or head-down tadpole looks
 shorter. 1 BL/s = swimming its own length each second. The tadpoles in the lab's videos are
 about 7-8 mm long. mm values need
 the dish diameter.)

PREFERENCE / ROI (25% ROI: light on dark, or green on light)
  roi_frac_time ............ share of tracked time with the head (eye midpoint) in the ROI.
                             Same as the 'PI' in the papers on this assay. Chance = roi_area_frac (0.25).
  roi_frac_time_min / _max . the range roi_frac_time could really have: frames where the tadpole
                             was lost in the visible area counted as all outside / all inside the
                             ROI. A narrow range (< 0.1 apart) = trustworthy; a wide one comes
                             with an "ROI time is UNCERTAIN" warning: check that video.
  preference_index ......... area-corrected index, (time/area of ROI - time/area of rest) /
                             (sum). 0 = chance, + = prefers ROI, - = avoids ROI.
                             For 25/75 zones: index = (4p - 1) / (2p + 1), p = roi_frac_time.
  preference_index_raw ..... uncorrected (t_ROI - t_rest)/(t_ROI + t_rest); chance = -0.5 here.
  roi_sampled_frac ......... ROI share when looking once per minute, like scoring by eye.
  roi_entries_per_min ...... how often the tadpole enters the ROI (cross-over frequency).
  roi_n_visits ............. swimming bouts: how many times it went into the ROI (in -> out),
                             the "bouts" of hand scoring and the papers on this assay.
  roi_median_visit_s ....... middle (median) stay per ROI visit.
  post_entry_speed_*_roi ... speed during the 10 s after entering the ROI. *_control is the
                             same for the equal-size area opposite the ROI. Slower in the ROI
                             than in the control = "slows down in the stimulus".
  control_frac_time ........ time in that opposite area (expected near 0.25 if no bias).
  roi_border_rejection_frac  of the approaches to the ROI border from outside, the share that
                             turned back (U-turn) instead of entering.
  roi_border_return_frac ... of the approaches to the border from inside, the share that
                             turned back into the ROI instead of leaving.
                             An approach starts when the eyes come within 0.5 BL of the border
                             and ends only once they are 1.5 BL away again, so resting at the
                             border is one approach; turned back needs a U-turn (body turned
                             >= 90 deg), so a straight swim past the ROI corner is neither.
                             (In earlier versions every stay in the 0.5 BL band counted, which
                             gave more returns.)
  roi_n_visits, roi_mean_visit_s  number / mean length of ROI visits (entry to exit); the mean is the lab's 'bout time'.
  roi_median_entry_speed_bl_s, roi_median_exit_speed_bl_s  speed in the first / last second
                             of a visit (how the tadpole enters and leaves).
  roi_median_max_depth_bl .. how far into the ROI a visit typically goes (from the border).
  roi_frac_time_near_border  share of ROI time spent within 0.5 BL of the stimulus border.
  roi_frac_time_swimming / _wall  swimming and wall-hugging inside the ROI.
  analysis_scope ........... light/dark videos: 'visible area only' (see qc_inferred_dark_s,
                             qc_tracking_failure_s).
  visible_time_s ........... light/dark videos: seconds the tadpole was actually seen. Below 60 s
                             (zones.min_visible_s) a warning says the movement measures rest on
                             too few frames; occupancy is still valid.
  latency_s_<zone> ......... time until the first visit; n_entries_<zone>, mean_visit_s_<zone>.
  pref_ratio_<zone> ........ time share / area share (1 = chance).

HOW THE TADPOLE KEEPS ITSELF IN THE ROI (or out of it)
Time in the ROI can come from different behaviors. A tadpole swimming around the dish along
the wall passes through the quadrant once per lap without any preference; one that prefers
the ROI turns around inside it, turns back at its border, goes out and straight back in, or
stalls in it. A quadrant has two straight borders, named by where they meet the dish wall
in the picture (e.g. "6 o'clock" and "9 o'clock" for a lower-left quadrant).
  roi_visits_pass_through .. visits that came in by one border and left by the other.
  roi_visits_turned_back ... visits that left by the border they came in by: the tadpole turned
                             round inside the ROI.
  roi_frac_visits_turned_back  turned back / (turned back + pass-through). Visits whose border
                             is unclear (tracking gap at the entry or exit, roi_visits_unclear)
                             and the visits cut by the start/end of the window are left out.
  roi_peeks ................ turned-back visits of 2 s or less (zones.peek_max_s): a look in and
                             straight back out. Not counted when the time outside just before or
                             after is a head dip: then the head is only going back and forth
                             across the border.
  roi_quick_reentries ...... times the tadpole left and came back in within 5 s
                             (zones.reentry_max_s). They are of two kinds:
  roi_head_dips ............ back within 1 s (zones.head_dip_max_s). Checked on the video: the
                             head crosses the border while the body stays in the ROI, then the
                             tadpole hooks back in (a fish-hook across the border). By the "head
                             in the ROI" rule this is an exit and a re-entry, so it is part of
                             roi_n_visits, but it is not a trip out.
  roi_quick_excursions ..... back after 1 to 5 s: a real short trip out of the ROI.
  roi_quick_reentry_frac, roi_head_dip_frac, roi_quick_excursion_frac  each of these / exits.
  roi_head_dips_per_min_in_roi  head dips per minute spent in the ROI.
  roi_median_time_outside_s  typical time between leaving the ROI and coming back.
  roi_border_turnbacks ..... the tadpole swam from deeper in the ROI (>= 1.5 BL from the border,
                             zones.turnback_from_bl) up to the border (<= 0.5 BL) and went back in
                             without crossing.
  roi_border_uturns ........ the turn-backs in which the body turned by 90 deg or more
                             (zones.uturn_min_deg): a U-turn / fish-hook at the border.
  roi_border_turnback_frac . turn-backs / (turn-backs + approaches that crossed out).
  roi_border_turnbacks_per_min_in_roi  turn-backs per minute spent in the ROI.
  roi_outside_turnaways / roi_outside_uturns / roi_outside_turnaway_frac  the same seen from
                             outside: the tadpole came up to the ROI border and turned away
                             (avoidance). Green/light only; the dark side cannot be seen.
  roi_n_stalls, roi_stall_s  stalls (still for >= 1 s) inside the ROI and their total time.
  roi_frac_stall_at_border . share of that stall time within 1 BL of the border
                             (zones.near_border_bl).
  roi_stall_share .......... share of ALL stall time that was in the ROI (green/light only).
                             Above roi_frac_time = the tadpole stalls in the ROI more than
                             elsewhere.
Each visit and each approach is listed with its video time (roi_visits.csv,
border_approaches.csv), so examples can be checked in the video.

PREFERENCE OVER TIME (does it change during the trial?)
  roi_frac_time_part1/2/3 .. share of time in the ROI in the first, middle and last third of the
                             trial (5 min each with the lab protocol).
  roi_frac_change_last_vs_first  part3 - part1: + = more time in the ROI toward the end
                             (preference grows), - = less (habituation / losing interest).
  roi_frac_slope_per_min ... straight-line trend of the minute-by-minute ROI share (per minute).

HOW THE PREFERENCE SHOWED IN SWIMMING (how_...; both sides of the ROI must be visible)
The dish is split into four equal quarters by the ROI's two edges (each continued through the
ROI's corner): the ROI quarter and three CONTROL quarters of the same size and shape. Where
two control quarters meet is a "plain line": nothing changes there. Everything the tadpole
does at the ROI is compared with what it does there. Green/light always; light/dark only when
the dark side can be seen (e.g. infrared light, see qc_hidden_zone_seen).
  how_roi_pct_of_moving_time  share of the time it was MOVING spent in the ROI quarter (25% =
                             chance): a preference while swimming.
  how_roi_pct_of_resting_time share of the time it sat STILL spent in the ROI quarter: where it
                             chose to rest. (how_resting_s = how long it rested at all.)
  how_roi_swim_speed_mm_s / how_ctrl_swim_speed_mm_s  speed while swimming in the ROI quarter /
                             in the other three. Slower in the ROI = it slows down there.
  how_ctrl_minus_roi_swim_speed_mm_s  the two above subtracted (other three minus ROI quarter), same test:
                             + = it swims faster outside the ROI (green/light: in the light).
  how_exit_swim_speed_after_mm_s / how_ctrl_swim_speed_rest_mm_s  speed while swimming in the first 10 s
                             back outside after leaving the ROI / in the rest of its time outside.
  how_ctrl_next_swim_speed_mm_s / how_ctrl_across_swim_speed_mm_s  speed while swimming in the two
                             quarters next to the ROI / in the one across from it.
  how_roi_swim_speed_part1-3_mm_s / how_ctrl_swim_speed_part1-3_mm_s  speed while swimming in the ROI
                             quarter / the other three, first, middle and last 5 min. Each of these
                             speeds needs at least 2 s of swimming there, or it is left blank.
  how_roi_still_pct / how_ctrl_still_pct  % of its time in the ROI / elsewhere spent still.
  how_roi_pass_through_s / how_ctrl_pass_through_s  median time to swim through a quarter (in
                             by one edge, out by the other); how_pass_through_p compares them.
  how_entry_speed_before / _after_mm_s  speed in the 5 s before and 10 s after entering the ROI
                             (median over entries); how_ctrl_cross_... the same for crossing a
                             plain line (the control); how_entry_vs_ctrl_speed_after_p compares
                             them. how_entry_stop10_pct = % of entries followed by stopping.
  how_edge_in_turned_away_pct  swimming along the wall into the last 3 cm before the ROI edge,
                             the % of times it turned away instead of going in (U-turn along the
                             wall or turning off into the dish). _edge_out_ = at the exit, from
                             inside; _ctrl_line_ = at a plain line (the control).
  how_dir_switch_uturn_at_wall / _across_dish  how it changed circling direction.
  how_most_rest_quarter ..... the quarter where it rested most.
The p-values compare events of ONE tadpole (not animals): read them as descriptive; compare
animals with 'Compare groups'. Per trial: quarters.csv, crossings.csv,
edge_approaches_wall.csv, quarter_visits.csv and a figure in the report.

CIRCLING AND EXPLORATION (green/light; on light/dark the dark part cannot be seen, so empty)
  wall_laps ................ net laps around the dish while swimming along the wall: swimming
                             back and forth along the wall cancels out (in earlier versions, all
                             turning was added up, now wall_turning_laps).
  wall_turning_laps ........ all turning around the dish along the wall, both ways added up.
  wall_laps_clockwise / _anticlockwise  the net laps by direction, AS SEEN IN THE VIDEO (some
                             videos are stored mirrored or upside down: compare within a setup).
  circling_index ........... (counterclockwise - clockwise) / all laps: +1 = always counterclockwise,
                             -1 = always clockwise, 0 = no preferred direction.
  arena_coverage ........... share of the dish visited at least once (cells of 1 body length).
  spatial_evenness ......... how evenly time was spread over the dish: 0 = all in one spot,
                             1 = equally everywhere.

TIMES TO CHECK
  n_times_to_check, seconds_to_check  stretches (and their total seconds) where the computer had
                             to guess; listed with video times in times_to_check.xlsx.
  n_decisions_applied, seconds_decided_by_person  how many of them a person decided ("Check
                             unsure times") and how many seconds that covered.

THIGMOTAXIS (wall hugging)
  frac_time_edge ........... share of time in the outer ring next to the wall (ring area =
                             inner disc area, so random swimming gives ~0.5).
  mean_dist_wall_bl/_mm .... average distance from the wall.
  frac_time_edge_<zone> .... wall hugging inside each zone (an ROI along the wall gets extra
                             time from wall-huggers - compare zones).

SWIMMING
  (Not the lab's "swimming bouts": those are ROI visits, roi_n_visits.)
  n_swim_starts, swim_starts_per_min  times the tadpole started swimming after a stop. Each
                             start begins a swim episode: faster than 1 BL/s until < 0.5 BL/s.
                             (Called n_bouts / bout_rate_per_min in earlier versions.)
  mean_swim_episode_s, mean_swim_episode_distance_bl, mean_swim_episode_peak_speed_bl_s,
  median_pause_between_swims_s, mean_swim_episode_straightness (1 = straight line).
  total_distance_bl/_mm, mean_speed_bl_s/_mm_s, frac_time_swimming.
  Light vs dark: these describe the light only. If the tadpole was seen there for under
  zones.min_visible_s (60 s), the rates rest on a few seconds (3 starts in 4 s = "45 per
  minute"): the plain report leaves them blank and Compare groups leaves those trials out.

STALLING / HOVERING
  frac_time_stalled ........ slower than 0.25 BL/s for at least 1 s, of the time it was seen or rested
                             unseen (see rest_unseen_s).
  rest_unseen_s ............ seconds the model lost the tadpole while the video shows it lying still
                             where it was last seen (cleaning.check_rest_in_video);
                             counted as still, speed 0.
  rest_zone_s .............. of those, seconds the analysis had left without a zone (out of the ROI
                             share) that now take the zone where the tadpole lies (cleaning.rest_gives_zone).
  frac_time_hovering ....... stalled but the tail keeps moving (typical head-down hovering).
  frac_time_quiescent ...... stalled and the tail is still too.
  n_stalls, mean_stall_s, max_stall_s, latency_first_stall_s.
  qc_long_immobility ....... TRUE if one quiescent period lasted >= 10 min (exclusion check).

TURNING
  n_left_turns / n_right_turns  heading change >= 30 deg within a swim episode (seen from above).
  turn_laterality_index .... (L - R)/(L + R): + = left-biased, - = right-biased.

HEAD AND TAIL
  mean_abs_bend_deg ........ how bent the body is (0 = straight).
  mean_abs_tail_curve_deg .. how curved the tail itself is: angle between its front half (gut -> tail mid)
                             and back half (tail mid -> tail end), 0 = straight. Needs a model whose
                             skeleton has the "tail mid" point (tadpole_auto_v2, tadpole_v3 and
                             later); empty for tadpole_auto_v1.
  mean_swim_episode_tail_curve_amp_deg  how far the tail swings into a curve while
                             swimming (half the 5-95% range of tail_curve_deg per swim episode, averaged).
  head_yaw_sd_deg .......... how much the head swings relative to the body.
  bend_osc_freq_hz_apparent  how often the tail beats while it swims (per s). Empty
                             with less than 10 s of swimming or no clear beat. In a video of 24-30
                             frames per second a beat above 12-15 per s looks slower than it is.

HEAD MOVEMENTS (from the two eyes; the line between the eyes = where the head points)
  n_head_turns ............. quick head turns: >= 20 deg in one direction within 1 s (list in
                             NAME.head_turns.csv with time, size, left/right, zone).
  frac_head_turns_head_only  share of head turns where the body axis stayed (mostly) put.
  n_head_scans ............. head turns while the body is stalled (looking around while still).
  head_scans_per_stalled_min, mean_head_scan_deg, head_scan_laterality_index ((L - R)/(L + R)).
  mean_abs_head_turn_rate_deg_s / head_turn_rate_stalled_deg_s  how fast the head turns
                             (overall / while stalled).
  frac_time_head_tilted .... eyes look < 80% of their usual distance apart: head pitched
                             head-down or rolled.
  Per frame (frames.csv): head_dir_deg, head_turn_rate_deg_s, head_speed_bl_s, eye_sep_rel.
  These need precise eye labels: click the center of each dark eye dot.

BODY SIZE (morphology.py)
  body_length_mm ........... body length: eyes -> gut -> tracked tail end (where the dark tail
                             muscle ends; the clear fin beyond it is not in it), the 90th percentile
                             over the detections (bending only shortens it). Blank when it could not be
                             measured (the tadpole was almost never seen: then BL is a nominal 7 mm
                             for the BL units only, see body_length_note).
  eye_distance_mm .......... distance between the eyes (interocular distance): eye center to eye
                             center, the median over detections with the head level (eyes at least
                             80% of their usual distance apart).
  body_length_eye_ratio .... body length in eye distances (usually 2.5-3.6): the tadpole's
                             proportions, the same in any camera mode. Far off = a narrow head,
                             a short tail, or the tail tip or eyes placed wrong: look at the tadpole.
  body_length_video_mm ..... body length to the tail fin tip, measured on enhanced close-ups of the
                             video (size_video.py): the frame divided by the trial's background
                             (the dish sits on the screen, so the tadpole is backlit and reads alike on
                             white and on green), enlarged 4x, and its outline followed from the gut
                             to the end of the clear fin; eyes -> gut -> fin tip, the median of up to
                             40 frames per zone (slow and away from the wall first). About 25% longer
                             than body_length_mm. Light/dark: measured in the light only (the dark is
                             not backlit). Blank under 8 frames.
  body_length_video_eye_ratio  the same in tracked eye distances, frame by frame (usually 3-4).
  qc_size_video_frames ..... the frames it is from; they are kept in NAME.size_video.csv and reused
                             while the track at those frames is unchanged (~30-60 s of video reading
                             a trial the first time; morphology.video_sizes: false = not measured).
  Both sizes have the GoPro Wide lens bend taken out (2.7K 4:3 videos, morphology.lens_k): there
  the eyes read ~10% too close together before. The 16:9 videos need no correction. Speeds and
  distances in mm use the dish scale as before (mm_per_bl = mm per body length unit); the lens
  changes them by under 2%, because tadpoles swim along the wall where the dish sets the scale.
  qc_frac_shape_odd ........ share of the detections with an odd body shape (usually under 1%).
  qc_lens_k / qc_body_length_detections / qc_eye_distance_detections  what the sizes come from.
  The anomaly scan flags sizes beyond 3 robust SD of
  all trials, proportions outside 2.2-3.6, more than 5% odd shapes, and a tadpole whose body length
  and eye distance both changed by more than 12% the same way from a trial 1-3 days before (the
  same tadpole?); in light/dark it adds the PI change.
  Sizes in mm change a little with how the tadpole was seen, body and eyes alike, as if it were
  nearer the camera: they can read larger on green than on white. The proportions (body length
  in eye distances) cancel that. So compare proportions when groups differ in PI or test, and
  read mm differences of a few % with care.

QUALITY CONTROL (check these before trusting a trial)
  qc_frac_frames_tracked ... share of frames where the tadpole was found (aim > 0.95).
  qc_frac_missing_<zone> ... tracking gaps per zone. Light vs dark: high on 'dark' is normal (the tadpole
                             cannot be seen there). High in another zone = the model struggles there:
                             label more frames of it.
  qc_mean_point_score ...... SLEAP's average confidence (0-1).
  qc_frac_time_unassigned .. share of the window with no zone (tracking lost where the tadpole
                             should be visible). Above 0.1 the ROI time is flagged UNCERTAIN.
  qc_window_short_s ........ seconds of the requested window (1:00-16:00 with the preset) that
                             the video does not have because it stops early. 0 = full 900 s.
  qc_picture_froze_s ....... the video time (s) at which the camera's picture froze: one still
                             image from there to the end while the sound runs on. The trial ends
                             there and is left out of group comparisons. Empty = it did not.
  qc_not_filmed_s .......... the camera hung and came back: seconds in which it wrote one still image.
                             They count in no zone and no movement measure; more than 20 s in all =
                             left out of group comparisons.
  qc_frac_frames_excursions_removed  frames where the track jumped away and back within 0.5 s
                             (cleaning.max_excursion_s): a look-alike, e.g. a reflection on the
                             rim, briefly beat the real tadpole. Those frames are dropped, so
                             they cannot create fake high-speed "swims".
  qc_zone_gaps_bridged_s ... seconds of tracking gaps that got the zone seen on both sides of
                             them: up to 3 s in any zone (zones.bridge_gap_s), so a brief dropout
                             does not split one ROI visit into two, and up to 30 s with the ROI
                             (zones.bridge_roi_gap_s) or one zone outside it, e.g. the light
                             (zones.bridge_outside_gap_s), on both sides.
  qc_frac_detections_dropped_low_confidence  detections removed because SLEAP was unsure the
                             whole time (median confidence of the run < cleaning.min_run_score,
                             0.6). These are look-alikes such as a scratch or bubble on the dish
                             rim; a real tadpole scores ~0.95. A continuous, confident stretch
                             inside such a run (>= 0.5 s, median >= 0.85) is the tadpole and is
                             kept. Above 5% a warning asks you to check the trajectory picture.
  qc_frac_detections_outside_dish  detections left out because they lay more than 1 BL outside
                             the dish edge (cleaning.max_outside_dish_bl): an object or printed
                             mark beside the dish, glare on the rim, or the tadpole's mirror image
                             in the wall. A real tadpole against the sloping wall shows up to
                             ~0.8 BL past the bottom edge, so it is kept.
  qc_resting_unseen_s ...... seconds of tracking gaps counted as resting in place: the tadpole was
                             found again at the same spot facing the same way (zones.stay_put_bl,
                             stay_put_max_turn_deg), with confident sightings at both ends and the
                             eyes not right at the ROI border, often nose against the wall. On light/dark
                             videos this stops a tadpole resting in the light next to the border
                             from being counted as gone into the dark. Gaps of 5 s or more are
                             listed in times_to_check.xlsx ("Resting unseen").
                             qc_resting_unseen_gaps = how many such gaps.
  qc_inferred_<zone>_s ..... light/dark: seconds out of sight counted as the dark (the last and next
                             sightings were at the ROI border, the only way into the dark).
                             qc_tracking_failure_s / qc_tracking_failure_gaps: time (and gaps) out
                             of sight that began or ended away from the border, i.e. the tadpole was
                             lost where it should have been visible; these frames get no zone.
  qc_stuck_spot_s, qc_stuck_frames_dropped_s  seconds a mark on the dish held the track at one spot,
                             and seconds of it corrected (treated as the tadpole out of sight).
  qc_video_spots_checked ... spots where the track sat 10 s or more in all, compared in the video
                             with the same place while the tadpole was elsewhere.
                             qc_video_lookalike_s = seconds at spots that looked the same either way:
                             a mark, treated as the tadpole out of sight.
  qc_islands_checked ....... short still bursts of detections out of nowhere (10 s or less, unseen
                             before and after) looked at in the video.
                             qc_island_lookalikes / qc_island_lookalike_s = how many were a mark,
                             and their seconds (treated as not seen).
  qc_second_inside_dish_s .. seconds where the stronger detection lay outside the dish (an object
                             beside it) and the second one inside, so the second was used (videos
                             tracked with two per frame).
  qc_video_fill_s .......... seconds of unseen frames filled from the video: the
                             tadpole's dark shape against the empty dish, followed from the sightings
                             at both ends, kept only where both directions found the same shape.
                             qc_video_fill_stretches = stretches filled; qc_video_fill_unfilled_s =
                             seconds looked at but not filled; qc_video_fill_head_err_bl = how far
                             the head put this way lay from the model's on this video's seen frames
                             (median, body lengths). <trial>.video_fill.csv lists every stretch.
  qc_jump_bursts_checked ... short bursts (0.5 s or less) the track jumped to or from faster than a
                             tadpole swims, and did not jump back to where it left; qc_jump_bursts_dropped / qc_jump_burst_s = the still ones: a mark,
                             treated as not seen. <trial>.jump_check.csv lists every burst.
  qc_small_lookalikes ...... stretches far too small to be the tadpole (eye distance and length under
                             0.6x its own, low confidence, reached by a jump it could not swim, still):
                             a speck or bubbles, treated as not seen;
                             qc_small_lookalike_s = their seconds. <trial>.small_check.csv lists them.
  qc_second_detection_s .... tracked with two detections per frame: seconds where the first sat on a
                             look-alike and the second, away from it, was used as the tadpole.
  qc_scene_changes ......... stretches where more than 3% of the picture changed (hands, the
                             whiteboard, the dish moved, the lights); qc_scene_changed_s = their
                             seconds. Listed in the times to check; the numbers are not changed.
  qc_dish_moved_mm ......... how far the dish or the camera moved during the trial and stayed there
                             (mm). Up to 0.7 is normal. From 1 mm on, the analysis follows the move
                             (qc_camera_followed = true): the dish outline and the ROI fit all the
                             time. Above 1.5 mm and not followed: the trial is marked.
  qc_light_changed ......... how much the brightness under the dish changed for good (a share);
                             qc_color_changed = its color (of 255). Above 0.10 or 6: marked.
  qc_not_on_tadpole_s ...... once a second the video is looked at without the model: seconds where no
                             tadpole-like shape lies under the track (of qc_seconds_compared).
  qc_two_shapes_s .......... ... where a second shape like a tadpole was in the dish (a bubble?).
  qc_seen_elsewhere_s ...... ... where the model saw no tadpole but such a shape lay in another zone
                             than the one counted.
  qc_window_clock .......... how 1:00-16:00 was found: 'video timestamps' (the video's own frame
                             times) or 'frame / fps' (a steady frame rate assumed).
  qc_eye_label_convention .. 'anatomical' (left eye = the tadpole's own left) or 'mirrored' (named by
                             the image side; head direction still works).
  qc_hidden_zone_seen ...... light/dark: TRUE when the tadpole was clearly visible over the dark
                             (>= 25% of detections there, >= 10% more than 2 BL inside it), e.g.
                             filmed with infrared light. Then nothing is inferred: the dark side
                             is analyzed like any zone, with all movement measures
                             (zones.hidden_zone_auto). qc_frac_detections_in_hidden_zone = that share.
  qc_flicker_spot_frac ..... share of detections that flicker on and off at ONE fixed spot with
                             low confidence: a mark on the dish that the model now and then takes
                             for a tadpole (e.g. specks on the dish wall in the light). A tadpole resting in one place is detected without
                             flicker, so it is not affected. The lab protocol leaves these
                             detections out (cleaning.drop_flicker_spots: true); other settings only warn. qc_flicker_spot_dropped
                             = TRUE when they were left out.
  qc_head_dir_noise_deg .... how much the head direction jitters while the tadpole is still
                             (eye-point precision). Above 5 deg the head-turn counts are
                             unreliable: label the eye centers more precisely."""

GLOSSARY = """\
WORDS USED IN THIS APP (in plain words)
  ROI ...................... "region of interest": the stimulus part of the dish, here the light
                             quarter (light vs dark test) or the green quarter (green vs light).
  PI, share of time in ROI . time in the ROI divided by the trial time (seconds in which its place is
                             not known are left out). 0.25 = chance (the ROI is a quarter of the dish); higher = the tadpole prefers it.
  Bout (swimming bout) ..... one stay in the ROI, from going in to coming out (a "visit" in the
                             column names; the lab's hand scoring and papers call it a bout).
  Swim start ............... something else: each time the tadpole starts swimming after a stop.
  Tracking ................. finding the tadpole's body parts (eyes, gut, tail) in every frame of
                             a video. Slow: about as long as the video.
  Model .................... what the app has learned about how a tadpole looks, from the frames
                             people clicked by hand ("labeled"). Trained once, used for all videos.
  Labeling ................. clicking the eyes, gut and tail on example frames, so a model can
                             learn from them (tab 1).
  Predictions .............. the tracking result: the body-part positions in every frame
                             (files ending in .predictions.slp).
  Layout / arena ........... where the dish wall and the stimulus quarter are in the picture.
                             Found automatically; can be checked or drawn by hand (tab 4).
  BL (body length) ......... distances measured in tadpole lengths, so big and small tadpoles
                             and different camera zooms can be compared. Measured from each
                             video (eyes -> gut -> tail tip, 90th percentile over the trial).
                             "BL/s" = body lengths per second. mm values need the dish diameter.
  Stall .................... the tadpole stays (almost) still for at least 1 second.
  Thigmotaxis .............. staying near the wall of the dish.
  U-turn ................... the tadpole swims up to the edge of the ROI and turns around.
  Head dip ................. only the head goes over the ROI edge and comes back within 1 s.
  Unsure time .............. a stretch of video where the computer had to guess (it lost the
                             tadpole, or the tadpole lay across the ROI edge). Listed with its
                             video time in times_to_check.xlsx; a person can decide it
                             ("Check unsure times") and the results are recomputed.
  Trial sheet .............. an Excel-readable table (CSV) with one row per video, where you write
                             the tadpole number, group, date... These columns are then copied
                             into the results, so you can sort and compare groups.
  CSV ...................... a plain table file; Excel opens it.
  YAML (.yaml) ............. a settings file; Notepad opens it. Only needed for special settings.
  Validation ............... checking the app's numbers against hand scoring of the same videos."""

from .glossary import key_text as _key_text  # noqa: E402

GLOSSARY = GLOSSARY + "\n\n" + _key_text()

TROUBLESHOOTING = """\
TROUBLESHOOTING
  "Videos not found" / "drive not connected"  plug in the external drive (e.g. the MyDrive
                                 drive) and try again.
  "Close these files first" .... a file of this run (for example results.xlsx or times_to_check.xlsx)
                                 is open in Excel. Save and close it there, then start again.
  "results.xlsx is open" ...... it was opened while the analysis ran. Close it and analyze again
                                 (the overview page and summary.csv were updated anyway).
  "times_to_check.xlsx is open"  close it in Excel. The new list was saved as
                                 "times_to_check (new).xlsx" with your decisions carried over:
                                 delete the old file and rename the new one.
  "Cannot save" in the Check unsure times window  the list is open in Excel: close it there.
  "The video ... was last on a drive that is not connected now"  connect the drive it names. You can move or rename
                                 analyzed videos freely: the app remembers what each one looks like inside and
                                 finds it again on any connected drive. There is nothing to set up.
  "SLEAP missing" or "SLEAP not found"  double-click "Set up this computer.bat" in the project folder
                                 (it installs SLEAP); details in docs\\ENVIRONMENT.md.
  "The results database cannot be reached"  its drive is probably not connected. Plug it in and click
                                 "Look again", or choose another folder. Until then nothing can be
                                 analyzed or looked up.
  "Backup drive not connected"  plug in the backup drive, then click "Back up now" on Home.
  The camera hung or froze ..... the video shows one still image for a while or to the end (the GoPro
                                 HERO7 does this). That time was not filmed and is not counted; a trial
                                 that lost more than 20 s, or froze to the end, is left out of group
                                 comparisons. Test the tadpole again if you can. Nothing on the camera's
                                 card brings that time back.
  Training stops immediately ... read the last lines of the log. Common: labels file moved,
                                 or a video in the project was moved (open the project in SLEAP
                                 and fix the video path), or the skeleton has no node "gut".
  Out of GPU memory ............ close other GPU programs; train again (batch sizes are modest).
  Tracking finds nothing ....... wrong model, or the model is undertrained: label more frames.
  "tracking stopped early" ..... fewer frames could be read than the video has, so nothing was
                                 saved as done. Track it again: a second run often goes through. If it stops at the
                                 same place again, check that the video plays to the end.
  A hot spot where the tadpole cannot be (heatmap), or a PI far from the video  a mark on the
                                 dish taken for the tadpole. Most are found by themselves (times
                                 to check: "Tracking held on one spot", "Short detection out of
                                 nowhere"); if not, write it into the trial's checked layout under
                                 look_alikes (Help: "Check unsure times", More detail).
  Zones look wrong ............. step 4: draw by hand and save; the layout file is used for
                                 that video from then on.
  Dish not found on dark video . use a white-screen clip + "Reuse dish circle from".
  Report says 'auto-detected' .. normal - open <trial>.arena.png once to confirm it is right.
  Numbers in BL only ........... enter the dish's inside diameter (Analyze videos, or the mm field of
                                 the expert tabs).
  App does not start ........... run "Start TADPro (with console).bat" in the project
                                 folder: the console window shows the error message.
  Everything else .............. "Show the full messages" under the progress shows the full error: copy it
                                 for whoever looks after the computer."""

_LIST = re.compile(r"^(\s*)(\d+\.\s+|-\s+|\d+ - )")


def wrap(text: str, width: int = 90) -> str:
    """Hard-wrap one-line-per-paragraph text for monospace display, keeping list indents."""
    out = []
    for line in text.split("\n"):
        if len(line) <= width:
            out.append(line)
            continue
        m = _LIST.match(line)
        lead = len(line) - len(line.lstrip())
        hang = " " * (len(m.group(1)) + len(m.group(2))) if m else " " * lead
        out.append(textwrap.fill(line.strip(), width=width, initial_indent=" " * lead, subsequent_indent=hang,
                                 break_long_words=False, break_on_hyphens=False))
    return "\n".join(out)


def full_text(width: int = 90) -> str:
    parts = [APP_TITLE, "=" * len(APP_TITLE), "",
             "Start it by double-clicking 'TADPro.exe' in the project folder.", "",
             wrap(START, width), "", "-" * width, GLOSSARY, ""]
    for key in ("join", "quick", "database", "label", "train", "track", "arena", "analyze"):
        parts += ["-" * width, wrap(STEPS[key], width), ""]
    parts += ["-" * width, "FIELD-BY-FIELD HELP (also shown as tooltips in the app)"]
    for k, v in FIELDS.items():
        parts.append(wrap(f"  - [{k}] {v}", width))
    parts += ["", "-" * width, METRICS, "", "-" * width, TROUBLESHOOTING, ""]
    return "\n".join(parts)


def export_txt(path: str | Path) -> Path:
    Path(path).write_text(full_text(), encoding="utf-8")
    return Path(path)
