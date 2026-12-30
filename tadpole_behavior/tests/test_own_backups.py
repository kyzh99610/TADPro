"""The backup TADPro makes by itself (webapp.KeepBackup), the Home card that goes with it, and choosing its place. Nobody
watches it: it must never write onto a drive that is not the backup drive, and never slow an analysis down."""
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from tadpole_behavior import backup as bk
from tadpole_behavior import joining, webapp


@pytest.fixture
def keep(monkeypatch):
    """KeepBackup with a clock and a backup drive the test sets."""
    api = webapp.Api()
    k = webapp.KeepBackup(api)
    k.on, k.there, k.busy, k.made, k.told, k.hours = True, True, [], [], [], 30.0
    monkeypatch.setattr(webapp, "auto_backup", lambda: k.on)
    monkeypatch.setattr(bk, "last", lambda *a: None if k.hours is None else datetime.now() - timedelta(hours=k.hours))
    monkeypatch.setattr(bk, "status", lambda *a: {"there": k.there})
    monkeypatch.setattr(api._jobs, "running", lambda: list(k.busy))
    monkeypatch.setattr(api, "_back_up", lambda quiet=False: k.made.append(quiet) or 7)
    monkeypatch.setattr(webapp, "tell_page", lambda a, name, what: k.told.append(what["state"]))
    return k


def test_once_a_day_and_not_right_when_the_window_opens(keep):
    assert keep.tick(0) is None and keep.tick(60) is None  # the start of the program comes first
    assert keep.tick(130) == 7 and keep.made == [True] and keep.told == ["start"]
    keep.job, keep.hours = None, 5.0
    assert keep.tick(2000) is None  # made five hours ago


def test_soon_after_new_results(keep):
    keep.hours = 5.0
    keep.tick(0)
    assert keep.tick(130) is None
    keep.api._new_results = True
    assert keep.tick(200) is None  # it looks again every ten minutes only
    assert keep.tick(800) == 7
    keep.job, keep.hours, keep.made[:] = None, 0.5, []
    assert keep.tick(2000) is None and not keep.made  # one was made half an hour ago


def test_never_while_something_runs(keep):
    keep.tick(0)
    keep.busy = [3]
    assert keep.tick(130) is None and keep.tick(500) is None
    keep.busy = []
    assert keep.tick(520) is None  # the reports are made again first
    assert keep.tick(570) == 7


@pytest.mark.parametrize("change", [{"there": False}, {"on": False}])
def test_only_where_a_backup_is_already_and_when_switched_on(keep, change):
    for k, v in change.items():
        setattr(keep, k, v)
    keep.tick(0)
    assert keep.tick(130) is None and not keep.made


def test_one_that_fails_is_said_and_tried_again_much_later(keep):
    keep.tick(0)
    assert keep.tick(130) == 7
    keep.api._jobs._jobs[7] = SimpleNamespace(done=True, error={"message": "the drive is full"}, result=None)
    assert keep.tick(140) is None and keep.told[-1] == "done"
    assert keep.tick(3000) is None
    assert keep.tick(140 + keep.FAILED_S + 1) == 7


# ---------------------------------------------------------------- the card on the Home page
@pytest.fixture
def home(tmp_path, monkeypatch):
    src, drive = tmp_path / "TADPro", tmp_path / "drive"
    (src / "results").mkdir(parents=True)
    (src / "database").mkdir()
    (src / "results" / "a.csv").write_text("x")
    drive.mkdir()
    (src / bk.TARGET_FILE).write_text(f"{drive / 'TADPro backup'}\n# a remark of the lab\n", encoding="utf-8")
    monkeypatch.setattr(bk, "project_root", lambda: src)
    monkeypatch.setattr(webapp.ops, "project_root", lambda: src)
    monkeypatch.setattr(joining, "on_camera_card", lambda p: "DCIM" in str(p))
    return SimpleNamespace(api=webapp.Api(), src=src, drive=drive)


def done(api, jid):
    t = time.time()
    while time.time() - t < 20:
        r = api.poll(jid, 0)
        if r["done"]:
            return r
        time.sleep(0.02)
    raise AssertionError("the backup did not finish")


def test_the_card_says_when_and_where(home):
    st = home.api.backup_status()
    assert st["text"] == "Never" and st["connected"] and not st["there"] and st["auto"] is True and st["job"] is None
    r = done(home.api, home.api.backup())
    assert r["error"] is None and "1 new or changed file" in r["result"]["text"] or "copied" in r["result"]["text"]
    assert (home.drive / "TADPro backup" / "TADPro" / "results" / "a.csv").read_text() == "x"
    st = home.api.backup_status()
    assert st["text"].startswith("Today") and st["there"]


def test_another_drive_with_the_same_letter_is_asked_about(home):
    done(home.api, home.api.backup())
    (home.drive / "TADPro backup").rename(home.drive / "another drive now")
    r = home.api.backup()
    assert "another drive with the same letter" in r["ask"]
    assert not (home.drive / "TADPro backup").exists()
    assert done(home.api, home.api.backup(True))["error"] is None  # after "yes"


def test_a_drive_that_is_not_there_is_said(home, monkeypatch):
    monkeypatch.setattr(bk, "connected", lambda d: False)
    r = home.api.backup()
    assert r["error"]["title"] == "Backup drive not connected" and "Change place" in r["error"]["message"]


def test_choosing_another_place(home, tmp_path):
    new = tmp_path / "new place"
    new.mkdir()
    assert "same drive" in home.api.backup_to(str(new))["ask"]
    st = home.api.backup_to(str(new), True)
    assert st["to"] == str(new)
    lines = (home.src / bk.TARGET_FILE).read_text(encoding="utf-8").splitlines()
    assert lines == [str(new), "# a remark of the lab"]  # the remarks stay
    card = tmp_path / "DCIM"
    card.mkdir()
    assert home.api.backup_to(str(card))["error"]["title"] == "Choose another drive"
    assert "project folder itself" in home.api.backup_to(str(home.src / "results"), True)["error"]["message"]
    assert bk.target(home.src) == new  # nothing was changed by the refused ones
