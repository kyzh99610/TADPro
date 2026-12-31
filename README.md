<p align="center">
  <img src="docs/images/banner.png" alt="TADPro: Tadpole Automated Detection Profiler" width="100%">
</p>

<p align="center">
  <a href="../../actions/workflows/tests.yml"><img src="https://github.com/kyzh99610/TADPro/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="../../releases/latest"><img src="https://img.shields.io/github/v/release/kyzh99610/TADPro?color=d97757&label=release" alt="Latest release"></a>
  <img src="https://img.shields.io/badge/Python-3.11%E2%80%933.13-3776ab" alt="Python 3.11 to 3.13">
  <img src="https://img.shields.io/badge/app-Windows%2010%20%7C%2011-0078d4" alt="Windows 10 and 11">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-2e7d32" alt="License: GPL-3.0"></a>
</p>

<p align="center">
  <a href="#get-started">Get started</a> ·
  <a href="#what-you-get">What you get</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="docs/LABELING_GUIDE.md">Train a model</a> ·
  <a href="#methods-and-citation">Methods</a>
</p>

TADPro measures the **visual preference assay** in single *Xenopus laevis* tadpoles. Give it the videos; it tracks the
tadpole with [SLEAP](https://sleap.ai), measures where it went and how it swam, and writes the figures, tables and
group comparisons. Everything runs on your own computer: no video or result is uploaded.

<p align="center">
  <img src="docs/images/app-database.png" alt="The results database in TADPro, with simulated tadpoles" width="92%">
</p>

<p align="center"><sub>Every tadpole on this page is simulated by TADPro's own demo. No real animal data is shown or included.</sub></p>

## The two tests

A quarter of a round dish, the region of interest (ROI), is lit from below by a monitor.

| Test | ROI (25% of the dish) | Rest of the dish |
|---|---|---|
| **LvD**, light vs dark | light | dark |
| **GvL**, green vs light | green | light |

A tadpole that ignores the stimulus spends 25% of its time in the ROI, so a **preference index (PI) of 0.25 is chance**.

## What you get

<table>
<tr>
<td width="50%"><img src="docs/images/heatmap.png" alt="Heatmap of where a simulated tadpole spent its time"></td>
<td width="50%"><img src="docs/images/path.png" alt="Path of a simulated tadpole, colored by speed"></td>
</tr>
<tr>
<td align="center"><sub>Where it spent its time</sub></td>
<td align="center"><sub>The path it swam, colored by speed</sub></td>
</tr>
</table>

**For each tadpole**
- **Preference:** the PI, and a class from extreme avoider to extreme preferrer
- **Swimming bouts:** each visit to the ROI, and how long it lasted
- **Swimming:** speed, distance, swim starts, rests, time along the wall, turns at the ROI border
- **Body size:** body length and the distance between the eyes
- **Minute by minute:** how all of this changes during the trial

**For the whole experiment**
- **Group comparisons:** mean ± SEM, with the test chosen by normality, and paired tests for tadpoles tested twice
- **A results database:** search, sort, add groups and notes, and copy to Excel or Prism
- **Reports** that remake themselves when a trial changes

<details>
<summary><b>See the minute-by-minute figure</b></summary>
<br>
<p align="center"><img src="docs/images/timecourse.png" alt="Time course of a simulated trial, minute by minute" width="80%"></p>
</details>

<details>
<summary><b>See the page where videos are analyzed</b></summary>
<br>
<p align="center"><img src="docs/images/app-analyze.png" alt="The Analyze videos page of TADPro" width="92%"></p>
</details>

## How it works

```mermaid
flowchart LR
    A["Camera<br>pieces"] --> B["Join into<br>one video"]
    B --> C["Find the dish<br>and the ROI"]
    C --> D["Track with<br>SLEAP"]
    D --> E["Check doubtful<br>moments"]
    E --> F["Measure<br>behavior"]
    F --> G["Reports and<br>database"]
```

Marks on the dish, glare and shadows can look like a tadpole to a tracking model. TADPro goes back to the video to tell
them apart, and lists the moments that a person should check.

Every analysis also checks the video itself, once a second and without the model: did the camera hang, did the dish move,
did the light change, is the track on a tadpole, is there a second one? A trial with a problem gets a mark in the results
database, and a recording that froze is left out of the group comparisons.

## Get started

### What you need
- **Windows 10 or 11.** The analysis also runs on Linux; the app and the setup are made for Windows.
- **An NVIDIA graphics card** for tracking and training. Videos that are already tracked can be measured without one.
- **A tracking model of your own.** This repository has the software only, with no trained model.
  [The labeling guide](docs/LABELING_GUIDE.md) takes you from your first labeled frame to a trained model.

### Install
1. Download the [latest release](../../releases/latest) (**Source code, zip**) and unpack it.
2. Double-click **`Set up this computer.bat`**. It installs SLEAP and the analysis, builds `TADPro.exe`, and checks the
   computer. You can run it again at any time.
3. Double-click **`TADPro.exe`**.

If the app does not open, `Start TADPro (with console).bat` shows the error. [More about installing](docs/ENVIRONMENT.md).

### Try it without a video
On the app's Home page, click **Run demo (simulated tadpole)**. It simulates a tadpole, measures it and opens the
report. Without the app:

```powershell
uv run --project tadpole_behavior tadpole demo
```

This writes the report to `demo_output/`.

> [!IMPORTANT]
> **Check TADPro against your own hand scoring before you trust its numbers.** Its settings were tuned on one setup: a
> 14 cm dish (138 mm inside) on a monitor, filmed from above, with stage 47–49 tadpoles. Another camera, dish or stage
> can need other settings, and every new model needs its own check. Never train on the trials you check with.

## Find your way around

| Where | What |
|---|---|
| [`tadpole_behavior/`](tadpole_behavior) | the app and the analysis, with their tests |
| [`tracking/scripts/`](tracking/scripts) | tracking, training and labeling tools that run in SLEAP's Python |
| [`docs/`](docs) | installing, labeling and training |
| [`launcher/`](launcher) | the source of `TADPro.exe` |
| [`shared_models/`](shared_models) | where your model files go |
| [`HOW TO USE - TADPro.txt`](HOW%20TO%20USE%20-%20TADPro.txt) | the full guide, also in the app under Help |

Your videos stay where they are. Results are written to `results/` and `database/`, which git ignores.

<details>
<summary><b>Names in the examples, and using your own</b></summary>
<br>

Trial names, tadpole numbers and lab names (`LabA`, `LabB`) in the code, tests and guide are
examples, not real trials. TADPro reads the
group, test, drug, date and tadpole number from a trial's name. To make it recognize your own animal sources, change
`_ORIGINS` in [`database.py`](tadpole_behavior/src/tadpole_behavior/database.py).
</details>

<details>
<summary><b>Running the tests</b></summary>
<br>

```powershell
cd tadpole_behavior
uv sync
uv run python -m pytest -q
```

They use simulated tadpoles, and run on every push on Windows and Linux with Python 3.11 and 3.13.
</details>

## Methods and citation

The measures and their names follow the visual preference assay of Hunt et al. 2020, Udoh et al. 2023 and Barrus et al.
2026. The limits of the extreme classes come from Barrus et al. 2026.

Tracking uses SLEAP. If you use TADPro's tracking, please cite it: Pereira et al. 2022, *SLEAP: A deep learning system
for multi-animal pose tracking*, Nature Methods 19, 486–495.

## License

[GNU General Public License v3.0](LICENSE). You can use, change and share TADPro. A changed version that you share must
keep the same license. It comes without any warranty.
