# What TADPro installs and where

`Set up this computer.bat` (`setup.ps1`) does all of this. It is safe to run again, and it only adds what is missing.

## SLEAP 1.6.6 (tracking)
Installed as an isolated `uv` tool, following SLEAP's own instructions:
```powershell
uv tool install --python 3.13 "sleap[nn]==1.6.6" --with "sleap-io==0.9.3" --with "sleap-nn==0.3.4" --torch-backend auto
```
- `sleap-label`, `sleap-track` and the other commands are in `%USERPROFILE%\.local\bin`; `sleap doctor` checks the
  graphics card.
- `sleap-nn` (settings, training) is in `%APPDATA%\uv\tools\sleap\Scripts`; the scripts in `tracking\scripts` call it.
- Keep one fixed version during a study. To change it, run the command with new versions and `--force`.

TADPro was made and tested with an NVIDIA RTX 2080 Ti (11 GB) on Windows 11.

## The analysis (`tadpole_behavior\.venv`)
`uv sync` in `tadpole_behavior` makes it, with the exact versions in `uv.lock`. Run anything in it with `uv run ...`.
OpenCV is held below 5.1: 5.1 decodes every frame a little darker, which moves the dish fit and the numbers slightly.
After changing a version, measure the same tracked trials again and compare the output files.

## The app
- The window (`webapp.py`, page in `web/`) runs on the Edge WebView2 runtime that comes with Windows 11. The expert
  tools are the classic window (`gui.py`), which also opens by itself if the new one cannot.
- `TADPro.exe` is a small launcher. Setup builds it from `launcher\TADPro.cs` with the C# compiler in Windows; to build
  it again: `powershell -ExecutionPolicy Bypass -File launcher\build_launcher.ps1`. Keep it in the project folder.
- The help text is in `gui_help.py` and `help_topics.py`.

## ffmpeg
Needed to join camera pieces and to look at videos. Setup installs it when it is missing (`-SkipFfmpeg` leaves it out).
