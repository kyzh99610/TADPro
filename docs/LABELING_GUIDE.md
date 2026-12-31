# Recording, labeling, training and validation guide

## 1. Recording protocol

The assay follows the published protocol: 14 cm dish, 75 mL Steinberg's, ~6 mm deep, black
paper around the wall, monitor under the dish, 1 min acclimation + 15 min trial, stage
48/49 (Udoh et al. 2023; Barrus et al. 2026). For reliable automated tracking, also:

- **Camera** straight overhead, clamped, same height every session. A tilted camera turns the
  dish into an ellipse and biases wall distances. Lock exposure, ISO and white balance
  if the camera allows it.
- **Frame rate**: 60 fps is fine for occupancy, ROI visits (the papers' "bouts"), speed and swim
  starts (the papers used 60).
  60 fps also shows the tail beat (9–12 per second); 24–30 fps does not always. More than 100 fps is
  only worth it for escape (C-start) studies.
- **Resolution**: the dish should be at least ~1000 px across. Crop to the dish if you can.
- **Room**: dark room and no reflections of lamps or screens in the water. Glare causes tracking errors.
- **Calibration clip**: record ~5 s of an all-white screen before each session without moving
  the camera or dish. `tadpole arena white.mp4` finds the dish wall reliably on it. Then use
  `--arena-from white.arena.yaml` for the dark-dominated light/dark trials.
- **Light/dark caution**: the tadpole cannot be seen over the 75% dark area. Time out of sight that
  starts and ends at the ROI border counts as time in the dark; `qc_tracking_failure_s` in the report
  says how long it was lost where it should have been visible. To see it over the dark you need
  near-infrared lighting (850–940 nm) with an IR-sensitive camera; check with a control that it
  doesn't change behavior.
- **Counterbalance** the ROI position (rotate the quadrant between trials). The papers kept
  it in one quadrant, which confounds side bias.
- **Log per trial**: date, clock time, stage/dpf, clutch, water temperature, assay, ROI
  position, monitor brightness setting, animal ID (for re-tests) and any drug treatment.
  - Clock time matters because light preference changes over the day (Bruno et al. 2022):
    test in a fixed window, e.g. 12:00–17:00.
  - If possible, measure the luminance (cd/m²) of each stimulus color. "Green" and
    "light" also differ in brightness.
- **File names** = trial names used by the analysis (e.g. `tad9_LvD_12-23-24.mp4`: tadpole number, test, date). A
  `trials.csv` with the same names in its first column adds all logged fields to the results.

## 2. Skeleton

Skeleton v2 (`skeleton_v2.json`: `left eye`,
`right eye`, `gut`, `tail mid`, `tail end`; edges eyes → gut → tail mid → tail end.

| point | what it gives |
|---|---|
| eyes | head position (zones, like the manual eye rule), head direction, head turns / scans, head tilt |
| gut | position, speed, swim starts / swim episodes, stalls, thigmotaxis; anchor of the model |
| tail mid + tail end | body length, body bend, tail activity (hovering vs quiescent), tail curvature |

Why five points and not more, at this resolution (2.7K, 14 cm dish: the tadpole is ~70 px
long, the tail ~45 px, translucent, and blurred during fast beats at 60 fps):
- one point per landmark that a person can place the same way every time beats many points
  that are guessed: guessed points teach the model to guess;
- a second tail point (`tail mid`) is what makes the tail's shape measurable; more tail
  points would mostly sit in motion blur, and how often the tail beats (9–12 per second) is
  already seen from the three points at 60 fps.
- `snout` was not added: the eyes already give
  head position and direction, and the snout edge is faint on the translucent head.

The analysis reads skeletons with or without `tail mid` (older predictions simply have no
tail-curvature values).

Rules while labeling:
- left/right = the **tadpole's own** left/right. The analysis copes with either convention,
  but it must be consistent.
- **Eyes**: from above they are two small dark dots on the left and right edges of the clear
  head, in front of the dark gut, about 0.3 body lengths apart (~25 px at 2.7K). Click the
  **center** of each dot. Head direction, head turns / scans and head tilt are all measured
  from these two points; 1 px of error is ~2–3° of head direction.
- **Tail end** = the very tip, including the faint end. **Tail mid** = on the middle line of
  the tail, halfway between the gut and the tail end measured along the tail (on the curve
  when the tail is bent).
- If the tail tip cannot be seen (e.g. over the dark area), mark the node **not visible**
  instead of guessing. Guessed points teach the model to hallucinate. In SLEAP 1.6, after
  double-clicking the gray skeleton, **right-click a point** to hide it (right-click again to
  show it); points the gray skeleton did not have start hidden.
- **Half-visible tadpole at the light/dark border** (light/dark videos): when the tadpole swims
  into the light, its head and gut are in the light while its tail is still over the dark area.
  Label the eyes and gut as usual; label tail mid / tail end only if you can actually see them
  (the tail is often faintly visible just past the border), otherwise leave them hidden. Do not
  delete the skeleton because the tail is missing: these frames teach the model to find a
  half-visible tadpole (`tadpole_auto_v2` missed every one of them, ~0.14 s at each entry).
- Label the gut at the same spot every time (center of the dark gut coil). It is the
  anchor for both models.

## 3. Building the training set

1. `sleap-label` → New project → add videos from **several sessions, tadpoles, and both
   assays**.
2. Labeling Suggestions → method "image features" (or random), ~20 frames per video across
   5–10 videos, for **100–150 frames** to start.
3. Include on purpose: tadpole over the dark area, at the ROI border, against the wall,
   hovering head-down, fast swimming (motion blur), and sharp bends.
4. Label every tadpole that is visible in a labeled frame. A frame where an animal is left
   unlabeled teaches the model to ignore tadpoles.
5. **Empty frames** (no tadpole): delete the gray skeleton and keep the frame. Only when the WHOLE frame
   shows no tadpole anywhere: an empty frame of a tadpole that is there but hard to see teaches the model
   to miss it. Empty frames count a quarter in training, so that
   empty frames of marks do not teach the model to doubt a real tadpole resting at the wall. Marks on the dish are better left to the
   analysis's checks (the video check of spots and of bursts out of nowhere) than taught as empty frames.
6. Human in the loop: train v1 → *Predict on suggested frames* → fix mistakes → add those
   frames → retrain. Two or three rounds usually reach **200–400 frames** and few errors.

## 4. Training

```powershell
.\tracking\scripts\train_topdown.ps1 -Labels labels\tadpole_single.v001.slp -Name tadpole_v1
```

This runs sleap-nn's auto-config, then applies the single-tadpole settings in
`tracking/scripts/tune_config.py`:
- full ±180° rotation and brightness/contrast augmentation;
- grayscale input and the gut as anchor;
- hard-keypoint mining;
- a disk image cache with 4 loader workers, and longer early-stopping patience;
- frames with no tadpole (empty frames) trained on at a quarter of the weight (see section 3).

Then it trains the centroid model and the centered-instance model on the GPU. From scratch,
~300 labeled 2.7K frames take about 2–2.5 h on the RTX 2080 Ti.

After the first model, start each new one from the previous one (fine-tuning):
```powershell
.\tracking\scripts\train_topdown.ps1 -Labels <labels.slp> -Name tadpole_v12 -InitFrom tadpole_v10
```
The network then starts from what the earlier model learned rather than from zero, and
training takes about 1 h:
- the centroid model is taken over whole;
- the centered-instance model keeps its feature layers. Its point outputs are taken over too
  when the skeleton is the same; otherwise they are learned anew.

The app's Train tab does the same ("Start from model", the newest model pre-selected).

Check accuracy:
```powershell
& "$env:APPDATA\uv\tools\sleap\Scripts\sleap-nn.exe" info tracking\runs\tadpole_v10_centered_instance
```
Aim for a typical (median) error of a few pixels, under ~0.1 body length, for the eyes and
gut. The tail end is usually worse. If one node is poor, label more frames where it fails.

`sleap-nn info` measures against the training project's own validation split. When that is
mostly automatic labels it says little about real accuracy. The fair check is against
hand-corrected frames the model never trained on:
```powershell
& "$env:APPDATA\uv\tools\sleap\Scripts\python.exe" -I tracking\scripts\skeleton_error.py `
    --labels experiments\my_experiment\labels\test_tadpole_v10.slp --models tadpole_v3 tadpole_v10
```
It prints, per point and assay:
- the median and 90th-percentile distance in pixels;
- the median as % of the tadpole's length;
- the frames where no tadpole was found, and the frames with the eyes swapped.

`merge_training_labels.py --holdout 6` keeps about 1 in 6 corrected frames out of training: always the same frames, chosen by a hash
of the video name and frame number, so models from different rounds can be compared on them.

Training from the GUI also works (Predict → Run Training → top-down). Copy the settings
listed in `tune_config.py`.

## 5. Tracking

```powershell
.\tracking\scripts\track_videos.ps1 -Videos "D:\tadpole\session" -Model tadpole_v1 -Analyze -DiameterMm 138 -Config analysis.yaml
```
- Two detections per frame (`-n 2`; the first is the track, the same as `-n 1`; the
  analysis uses the second only where the first sits on a mark). Writes `results\<videos folder>\tracking\<video>.predictions.slp`, then
  analyzes all of them (`results\<videos folder>\analysis\summary.csv` + one HTML report per trial).
- Spot-check: open a predictions file in `sleap-label` and step through low-score frames.
  The report's QC section shows missing frames per zone.

## 6. Validate against manual scoring (before trusting results)

Score 5–10 trials by eye with the lab rule: in the ROI = both eyes, or one eye plus most
of the head, sampled once per minute. Compare with `roi_sampled_frac` (same sampling)
and `roi_frac_time` (every frame). Agreement should be high (e.g. ICC > 0.9). If not,
check zone geometry (`*.arena.png`) and tracking dropouts first.

## 7. When is a new model worth training?

**A model can only fix a real tadpole that it misses.** Marks, bubbles, reflections, a frozen or hanging camera and a dish
that moves are caught by TADPro's own checks, which look at the video without the model. Training on such "edge cases" and on
empty dishes can make a model
miss more resting tadpoles. A new model also changes every trial, so all of them have to be measured and compared with
your hand scores again.

Train a new one when **both** are true:
1. New videos lose real tadpoles that the checks do not get back. The numbers to watch are in every trial's results:
   `qc_tracking_failure_s` (light/dark: lost where it should be visible), `qc_wall_gaps_light_s` (found at the wall by the
   video), and the rows "a tadpole-like shape the tracking missed" in `times_to_check.xlsx`. More than about 20 s in several
   trials of one session is a reason to look.
2. At least 50 frames of such moments can be labeled, from several tadpoles, none of them among your validation videos.

What to label: the tadpole at the wall beside a dark streak or mark,
pale tadpoles, a new camera or a new dish. What to leave out: more empty dishes, marks and bubbles. Then compare
both models on your own hand-scored videos, and use the new one only if it is at least as close to hand.
