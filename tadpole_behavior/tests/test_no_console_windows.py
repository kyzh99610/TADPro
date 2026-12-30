"""No black console windows from the app (joining videos flashed one per ffprobe/ffmpeg
call, and closing one by mistake cut that step short)."""
import ast
import subprocess
import sys
from pathlib import Path

import pytest

from tadpole_behavior import hidden

PKG = Path(__file__).resolve().parents[1] / "src" / "tadpole_behavior"
STARTS = {"run", "Popen", "call", "check_call", "check_output"}


def test_every_program_the_package_starts_is_started_without_a_console_window():
    missing = []
    for p in sorted(PKG.glob("*.py")):
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            f = getattr(node, "func", None)
            if (isinstance(node, ast.Call) and isinstance(f, ast.Attribute) and f.attr in STARTS
                    and isinstance(f.value, ast.Name) and f.value.id == "subprocess"
                    and not any(k.arg == "creationflags" for k in node.keywords)):
                missing.append(f"{p.name}:{node.lineno}")
    assert not missing, "start these with creationflags=NO_WINDOW (tadpole_behavior.hidden): " + ", ".join(missing)


@pytest.mark.skipif(sys.platform != "win32", reason="console windows are a Windows thing")
def test_in_the_app_a_library_starting_a_program_gets_no_console_window_either(monkeypatch):
    seen = []

    def record(self, *args, **kw):
        seen.append(kw.get("creationflags"))

    monkeypatch.setattr(subprocess.Popen, "__init__", record)
    monkeypatch.delattr(subprocess.Popen, "_tadpro_hidden", raising=False)
    hidden.hide_consoles()
    subprocess.Popen(["ffprobe", "-version"])  # as a library would: no creationflags
    subprocess.Popen(["x"], creationflags=subprocess.CREATE_NEW_CONSOLE)  # asked for its own window: kept
    monkeypatch.delattr(subprocess.Popen, "_tadpro_hidden", raising=False)
    assert seen == [subprocess.CREATE_NO_WINDOW, subprocess.CREATE_NEW_CONSOLE]
