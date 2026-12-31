"""The tests never search this computer's drives for videos, and never touch the project's memory of them, the app's
settings or the results database."""
import pytest

from tadpole_behavior import app_core, database, videofind


@pytest.fixture(autouse=True, scope="session")
def _no_real_database(tmp_path_factory):
    """Without a folder given, the database is an empty one of the tests' own (the whole run: some trials are analyzed
    once for a file of tests)."""
    folder = tmp_path_factory.mktemp("database")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(database, "default_dir", lambda: folder)
        yield


@pytest.fixture(autouse=True)
def _no_real_videos(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("TADPRO_VIDEO_MEMORY", str(tmp_path_factory.mktemp("memory") / "video_memory.sqlite"))
    monkeypatch.setattr(videofind, "places", lambda: [])
    monkeypatch.setattr(videofind, "_index", None)
    monkeypatch.setattr(videofind, "_last_scan", None)
    monkeypatch.setattr(app_core, "SETTINGS_FILE", str(tmp_path_factory.mktemp("settings") / "app_settings.json"))
