"""Helper programs (ffmpeg, ffprobe, robocopy, nvidia-smi, ...) start without a console window.

The app has no console of its own (TADPro.exe starts tadpole-gui.exe), so on Windows every console program it
starts opens its own black window unless told not to. Joining videos flashed one window per ffprobe/ffmpeg call
(several per piece, and more for the exact-copy check); closing one by mistake cut that step short. So every subprocess call in the package passes creationflags=NO_WINDOW (test_no_console_windows
checks it), and hide_consoles() makes it the default in the app for anything else that starts a program.
"""
from __future__ import annotations

import subprocess
import sys

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def hide_consoles() -> None:
    """From now on, in this process, a program started without its own creationflags (e.g. by a library) starts
    without a console window too. Called once when the app starts; does nothing outside Windows."""
    if not NO_WINDOW or getattr(subprocess.Popen, "_tadpro_hidden", False):
        return
    start = subprocess.Popen.__init__

    def __init__(self, *args, **kw):
        if not kw.get("creationflags"):
            kw["creationflags"] = NO_WINDOW
        start(self, *args, **kw)

    subprocess.Popen.__init__ = __init__
    subprocess.Popen._tadpro_hidden = True
