"""The tests never search this computer's drives for videos, and never write to the project's memory of them or to the
app's settings."""
import pytest

from tadpole_behavior import app_core, videofind


@pytest.fixture(autouse=True)
def _no_real_videos(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("TADPRO_VIDEO_MEMORY", str(tmp_path_factory.mktemp("memory") / "video_memory.sqlite"))
    monkeypatch.setattr(videofind, "places", lambda: [])
    monkeypatch.setattr(videofind, "_index", None)
    monkeypatch.setattr(videofind, "_last_scan", None)
    monkeypatch.setattr(app_core, "SETTINGS_FILE", str(tmp_path_factory.mktemp("settings") / "app_settings.json"))
