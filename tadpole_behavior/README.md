# tadpole-behavior

The analysis package behind TADPro: from SLEAP pose data of single *Xenopus* tadpoles to the preference index (PI),
swimming bouts and swimming measures, with reports, an Excel workbook and a results database.

```powershell
uv sync                               # install (Python 3.11 to 3.13)
uv run tadpro-gui                     # the app
uv run tadpole --help                 # the same steps on the command line
uv run tadpole demo                   # simulated tadpoles: no videos or models needed
uv run python -m pytest -q            # the tests (simulated tadpoles)
```

| module | what it does |
|---|---|
| `pipeline.py` | one trial or a folder of trials, from tracking file to report |
| `arena.py` | finds the dish and the stimulus quarter in the video |
| `preprocess.py`, `lookalike.py`, `video_fill.py`, `light_gaps.py` | clean the track; tell marks from the tadpole with the video |
| `metrics.py`, `kinematics.py`, `preference.py`, `morphology.py` | the measures |
| `compare_groups.py`, `database.py`, `profiles.py`, `timecourse.py` | groups, the results database and its reports |
| `joining.py`, `backup.py` | camera pieces, backups |
| `frozen.py`, `keyframes.py`, `video_health.py`, `scene_check.py` | check the video itself once a second: a camera that hangs or moves, light that changes, a track that is not on a tadpole |
| `webapp.py`, `web/`, `gui.py` | the app window and the expert tools |

Every setting is explained in `config.py` and `default_config.yaml`, every measure in the app's Help
(the same text as `HOW TO USE - TADPro.txt`).
