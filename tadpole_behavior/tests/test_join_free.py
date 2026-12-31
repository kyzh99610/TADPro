"""Joining frees the camera's pieces, finds what is joined already, and names each video after the test it shows."""
import json
import os
import shutil
import subprocess
import sys
import threading

import numpy as np
import pytest

from tadpole_behavior import app_core as core
from tadpole_behavior import joining as J
from tadpole_behavior import sleap_ops as ops
from tadpole_behavior import videofind as F

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None or shutil.which("ffprobe") is None, reason="needs ffmpeg")


def piece(path, seconds=1.0, seed=1, start="2024-12-22T12:39:00"):
    """A small camera piece: moving noise and a tone, another recording for every seed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"color=gray:s=256x192:r=30:d={seconds},"
                    f"noise=alls=60:allf=t:all_seed={seed}", "-f", "lavfi", "-i",
                    f"sine=frequency={300 + 40 * seed}:duration={seconds}", "-c:v", "libx264", "-g", "15", "-bf", "0", "-sc_threshold", "0",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "-metadata", f"creation_time={start}", str(path)],
                   check=True)
    return path


@pytest.fixture
def small(monkeypatch):
    """Test clips are far smaller than a real video."""
    monkeypatch.setattr(F, "MIN_BYTES", 1)
    monkeypatch.setattr(J, "on_camera_card", lambda p: any(x.upper() == "DCIM" for x in getattr(p, "parts", ())))


def recording(folder, n=1, seconds=(1.0, 0.6), seed=1):
    for k, s in enumerate(seconds, 1):
        piece(folder / f"GH0{k}{n:04d}.MP4", s, seed=10 * seed + k)
    return next(r for r in J.find_recordings(folder) if r.key == f"GH{n:04d}")


# ---------------------------------------------------------------- deleting the pieces
@needs_ffmpeg
def test_pieces_are_deleted_once_the_joined_video_is_exactly_them(tmp_path, small):
    rec = recording(tmp_path / "s")
    size, parts = rec.size, list(rec.parts)
    os.chmod(parts[1], 0o444)  # write-protected, as copied from some cards
    state, seen = J.piece_state(rec), []
    out = J.join(rec, tmp_path / "s" / "tad1.mp4", progress=lambda step, share: seen.append((step, share)))
    assert seen[-1][0] == "check" and all(0 <= s <= 1 for _, s in seen)
    assert J.free_pieces(rec, out, state) == size
    assert out.is_file() and not any(p.exists() for p in parts)
    # what was measured from a piece is found in the joined video from now on: the first at its start, ...
    assert F.locate_piece(parts[0], 30) == (out, 0)
    assert F.locate_piece(parts[1]) == (out, 30)  # ... the second after the first one's 30 frames


@needs_ffmpeg
def test_pieces_stay_unless_the_joined_video_is_exactly_them(tmp_path, small):
    rec = recording(tmp_path / "s")
    kept = {p: p.read_bytes() for p in rec.parts}

    def refused(why, joined, r=rec, **k):
        with pytest.raises(J.NotFreed, match=why):
            J.free_pieces(r, joined, **k)
        assert {p: p.read_bytes() for p in rec.parts} == kept

    other = J.join(J.Recording("GH0001", rec.parts[::-1]), tmp_path / "wrong order.mp4", check=False)
    refused("not exactly its pieces", other)
    first = J.Recording("GH0001", rec.parts[:1])
    refused("s long, its pieces|not exactly its pieces", J.join(first, tmp_path / "one piece.mp4", check=False))
    refused("is not there", tmp_path / "gone.mp4")
    refused("one of the pieces", rec.parts[1])
    state = J.piece_state(rec)
    good = J.join(rec, tmp_path / "tad1.mp4")
    refused("changed in the meantime", good, state=[(a + 1, b) for a, b in state])
    F_no = pytest.MonkeyPatch()
    F_no.setattr(F, "remember_join", lambda *a: False)  # the database folder is write-protected
    refused("could not note", good, state=state)
    F_no.undo()


@needs_ffmpeg
def test_nothing_is_deleted_on_the_cameras_card_or_with_other_names(tmp_path, small):
    rec = recording(tmp_path / "DCIM" / "100GOPRO")
    out = J.join(rec, tmp_path / "tad1.mp4")
    with pytest.raises(J.NotFreed, match="card"):
        J.free_pieces(rec, out)
    two = tmp_path / "s"  # tad_1 and tad_2: one recording in two parts, or two tadpoles?
    piece(two / "tad_1.mp4", 0.6, 1), piece(two / "tad_2.mp4", 0.6, 2)
    rec2 = J.find_recordings(two)[0]
    with pytest.raises(J.NotFreed, match="camera's own files"):
        J.free_pieces(rec2, J.join(rec2, tmp_path / "tad.mp4"))
    assert all(p.exists() for p in rec.parts + rec2.parts)


@needs_ffmpeg
@pytest.mark.skipif(sys.platform != "win32", reason="Windows: a file open in a program cannot be deleted")
def test_no_piece_is_deleted_while_one_is_open_somewhere(tmp_path, small, monkeypatch):
    rec = recording(tmp_path / "s")
    out = J.join(rec, tmp_path / "tad1.mp4")
    waits = []
    monkeypatch.setattr(J.time, "sleep", waits.append)
    with open(rec.parts[1], "rb"), pytest.raises(J.NotFreed, match="GH020001.MP4 is in use"):
        J.free_pieces(rec, out)
    assert all(p.exists() for p in rec.parts) and sum(waits) >= 4  # it waited: a virus scanner lets go again
    assert J.free_pieces(rec, out) > 0 and not any(p.exists() for p in rec.parts)


def test_only_the_streams_own_header_may_be_added_to_a_keyframe():
    unit = lambda kind, body: (1 + len(body)).to_bytes(4, "big") + bytes([kind]) + body  # noqa: E731
    head = unit(0x67, b"\x64\x00\x33") + unit(0x68, b"\xee")  # H.264: sequence and picture parameter sets
    start, picture = unit(0x09, b"\x10"), unit(0x65, bytes(range(200)))
    small = start + picture
    assert J._inserted_header(start + head + picture, small, "h264") == head
    assert J._inserted_header(head + small, small, "h264") == head
    assert J._inserted_header(start + unit(0x65, b"xx") + picture, small, "h264") is None  # another picture
    assert J._inserted_header(start + head + picture[:-1] + b"\x00", small, "h264") is None  # the picture changed
    assert J._inserted_header(small, small, "h264") is None


def test_the_end_mark_of_a_hero9_recording_is_no_difference(tmp_path, monkeypatch):
    """Dec 30, 2024 (a HERO9): the last frame's unit ends with 00 00 00 01 0a 00 00 00 01 0b (end of
    sequence, end of stream); ffmpeg gives each mark its own length. TADPro called the join wrong and deleted it."""
    unit = lambda body: len(body).to_bytes(4, "big") + body  # noqa: E731
    start, picture, code = unit(b"\x09\x10"), b"\x41" + bytes(range(1, 200)), b"\0\0\0\1"
    camera = start + unit(picture + code + b"\x0a" + code + b"\x0b")
    joined = start + unit(picture) + unit(b"\x0a") + unit(b"\x0b")
    assert camera != joined and len(camera) == len(joined)
    assert J._byte_stream(camera) == J._byte_stream(joined)
    assert J._byte_stream(camera[:-1]) is None and J._byte_stream(b"") is None  # cut off; nothing

    def check(last):
        a, b = tmp_path / "GH010042.MP4", tmp_path / "tad.mp4"
        a.write_bytes(camera)
        b.write_bytes(last)
        packets = {f: {"video": [(f.stat().st_size, False, str(f.read_bytes()), 0)], "audio": [], "codec": "h264"} for f in (a, b)}
        monkeypatch.setattr(J, "_packets", lambda p, *k, **kw: packets[p])
        return J.check_join(J.Recording("GH0042", [a]), b)

    assert check(joined)["ok"] and check(joined)["recut"] == 1
    for wrong in (joined.replace(b"\x63\x64", b"\x63\x65"),  # one byte of the picture changed
                  start + unit(picture) + unit(b"\x0a"), start + unit(picture)):  # a mark lost
        assert wrong != joined and not check(wrong)["ok"]


# ---------------------------------------------------------------- joined already?
@needs_ffmpeg
def test_a_recording_joined_before_is_found_by_its_content(tmp_path, small, monkeypatch):
    drive = tmp_path / "MyDrive"
    monkeypatch.setattr(F, "places", lambda: [drive])
    monkeypatch.setattr(F, "RESCAN_S", 0)
    monkeypatch.setattr(F, "RESCAN_X", 0)
    rec, same_length = recording(tmp_path / "s", 1, seed=1), recording(tmp_path / "s", 2, seed=2)
    assert J.joined_video(rec, (tmp_path,)) == (None, "")
    out = J.join(rec, tmp_path / "joined" / "LabAIVF_549_GvL_12-22-24.mp4")
    assert J.joined_video(rec, (out.parent,)) == (out, "")
    assert J.joined_video(same_length, (out.parent,)) == (None, "")
    F.remember(out, fresh=True)  # then moved to another drive and renamed: found by what is in it
    new = drive / "a" / "tad 549.mp4"
    new.parent.mkdir(parents=True)
    shutil.move(out, new)
    assert J.joined_video(rec) == (new, "")
    assert J.joined_video(same_length) == (None, "")


# ---------------------------------------------------------------- names
FOLDERS = [  # session folders and the names a person would give their videos (tests: L = LvD, G = GvL)
    ("LabA-IVF549-554_GvL+LvD_12-22-24", "GLGLGL", ["LabAIVF_549_GvL_12-22-24", "LabAIVF_550_LvD_12-22-24",
                                                    "LabAIVF_551_GvL_12-22-24", "LabAIVF_552_LvD_12-22-24",
                                                    "LabAIVF_553_GvL_12-22-24", "LabAIVF_554_LvD_12-22-24"]),
    ("LabAIVF526+528_NM525+527_LvD_11-26-24", "LLLL", ["NM_525_LvD_11-26-24", "LabAIVF_526_LvD_11-26-24",
                                                       "NM_527_LvD_11-26-24", "LabAIVF_528_LvD_11-26-24"]),
    ("LabAIVF511+515-516_NM513-514_GvL_11-25-24", "GGGGG", ["LabAIVF_511_GvL_11-25-24", "NM_513_GvL_11-25-24",
                                                            "NM_514_GvL_11-25-24", "LabAIVF_515_GvL_11-25-24",
                                                            "LabAIVF_516_GvL_11-25-24"]),
    ("LabA-IVF529-532_LvD_preFLX_11-30-24", "LLLL", [f"LabAIVF_{n}_LvD_preFLX_11-30-24" for n in range(529, 533)]),
]


@pytest.mark.parametrize("folder, tests, names", FOLDERS, ids=[r[0] for r in FOLDERS])
def test_names_are_those_a_person_gave(folder, tests, names):
    recs = [J.Recording(f"GH{2100 + k}", []) for k in range(len(tests))]
    shown = [{"L": "LvD", "G": "GvL"}[t] for t in tests]
    assert J.guess_names(folder, recs, shown) == (names, "")


def test_the_video_decides_the_test_in_the_name():
    recs = [J.Recording(f"GH{2100 + k}", []) for k in range(2)]
    both = "LabA-IVF555-556_GvL+LvD_12-23-24"
    assert J.guess_names(both, recs)[0] == ["LabAIVF_555_12-23-24", "LabAIVF_556_12-23-24"]  # not looked at yet
    assert J.guess_names(both, recs, ["LvD", None])[0] == ["LabAIVF_555_LvD_12-23-24", "LabAIVF_556_12-23-24"]
    one = "LabA-IVF555-556_LvD_12-23-24"  # the folder says one test: used where the video was not recognized
    assert J.guess_names(one, recs, ["GvL", None])[0] == ["LabAIVF_555_GvL_12-23-24", "LabAIVF_556_LvD_12-23-24"]


def test_a_tadpole_taken_out_is_skipped_where_the_camera_skips_one():
    recs = [J.Recording(k, []) for k in ("GH2181", "GH2182", "GH2183", "GH2185", "GH2186")]
    names, warning = J.guess_names("LabA-IVF549-554_GvL_12-22-24", recs)
    assert [n.split("_")[1] for n in names] == ["549", "550", "551", "553", "554"]
    assert "No recording for tadpole 552" in warning


# ---------------------------------------------------------------- the whiteboard
def test_whiteboard_is_the_moment_with_the_board_the_right_way_up(monkeypatch):
    import cv2

    from tadpole_behavior import io

    def dish(corner):
        img = np.full((540, 960, 3), 90, np.uint8)
        x, y = {"tr": (480, 0), "bl": (0, 270)}[corner]
        cv2.rectangle(img, (x, y), (x + 479, y + 269), (60, 200, 60), -1)
        return img

    board = np.full((540, 960, 3), 90, np.uint8)
    cv2.rectangle(board, (200, 60), (800, 500), (235, 235, 235), -1)
    cv2.putText(board, "TAD 549", (560, 520), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 12)
    blurred = cv2.GaussianBlur(board, (0, 0), 15)
    rec = J.Recording("GH2181", ["x"])
    for corner in ("bl", "tr"):
        pics = [blurred, board, blurred] + [dish(corner)] * 9
        monkeypatch.setattr(io, "keyframes", lambda *a, p=pics, **k: p)
        got = J.whiteboard(rec)
        want = board if corner == "bl" else cv2.rotate(board, cv2.ROTATE_180)  # held the other way round
        assert np.array_equal(got, want), corner


@pytest.mark.parametrize("turned", [False, True])
def test_whiteboard_picture_shows_the_tadpoles_number(monkeypatch, turned):
    """The sharpest moment was one with the board's first line above the picture."""
    import cv2

    from tadpole_behavior import io

    def moment(top, blur=0.0):
        img = dish.copy()
        cv2.rectangle(img, (200, top), (800, top + 700), (235, 235, 235), -1)
        for k, line in enumerate(("TAD 552", "LabAIVF", "LvD 12/22/24", "15dpf 1:52 pm")):
            cv2.putText(img, line, (230, top + 110 + 120 * k), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 9)
        return cv2.GaussianBlur(img, (0, 0), blur) if blur else img

    dish = np.full((540, 960, 3), 90, np.uint8)
    cv2.rectangle(dish, (0, 270), (479, 539), (60, 200, 60), -1)
    coming, whole, cut = moment(430, 6), moment(90, 2), moment(-150)
    pics = [dish, coming, whole, cut, cut] + [dish] * 9
    given = [cv2.rotate(p, cv2.ROTATE_180) for p in pics] if turned else pics
    monkeypatch.setattr(io, "keyframes", lambda *a, **k: given)
    rec = J.Recording("GH2184", ["x"])
    assert np.array_equal(J.whiteboard(rec), whole)
    held, best = J.whiteboards(rec)
    assert np.array_equal(held[best], whole)
    assert not any(np.array_equal(p, dish) for p in held) and len(held) in (3, 4)  # only those with the board
    monkeypatch.setattr(io, "keyframes", lambda *a, **k: [g for g, p in zip(given, pics) if p is not whole and p is not coming])
    assert np.array_equal(J.whiteboard(rec), cut)  # nothing better: the sharpest one after all


# ---------------------------------------------------------------- the whole thing
@pytest.fixture
def session(tmp_path, small, monkeypatch):
    """A day with both tests: three recordings, one early stop."""
    if FFMPEG is None:
        pytest.skip("needs ffmpeg")
    home = tmp_path / "Social groups"
    d = home / "LabA-IVF549-551_GvL+LvD_12-22-24"
    for n in (2181, 2182, 2183):
        recording(d, n, seed=n - 2180)
    piece(d / "GH012184.MP4", 0.5, 99)
    shows = {"GH012181": "green_light", "GH012182": "light_dark", "GH012183": "green_light"}
    monkeypatch.setattr(ops, "quick_test", lambda v: shows.get(v.stem))
    monkeypatch.setattr(ops, "default_destination", lambda: tmp_path / "results")
    monkeypatch.setattr(ops, "project_root", lambda: tmp_path / "project")
    monkeypatch.setattr(core, "camera_cards", lambda: [])
    return d


def run(items, free=True, stop=None):
    seen, rows = [], {}

    def report(status=None, fraction=None, item=None, **info):
        if fraction is not None:
            seen.append(fraction)
        if item:
            rows.setdefault(item[0], {}).update(item[1])

    res = core.join_run(items, free, lambda s: None, stop or threading.Event(), report)
    assert seen == sorted(seen)
    return res, rows


def test_a_session_with_both_tests_is_named_joined_and_freed(session):
    s = core.open_session(session)
    assert [r.key for r in s.recs] == ["GH2181", "GH2182", "GH2183"] and [p.name for p in s.extra] == ["GH012184.MP4"]
    assert "single piece" in s.extra_note() and s.place(True) == session
    told = []
    core.look_at_session(s, lambda k, **what: told.append((k, what)))
    assert s.tests == ["GvL", "LvD", "GvL"] and s.joined == [None] * 3
    assert {k for k, w in told if w.get("picture")} == {0, 1, 2}
    names, warning = s.names()
    assert names == ["LabAIVF_549_GvL_12-22-24", "LabAIVF_550_LvD_12-22-24", "LabAIVF_551_GvL_12-22-24"] and not warning
    size = sum(r.size for r in s.recs)
    items = [core.JoinItem(str(k), r, session / f"{n}.mp4", None, s.tests[k]) for k, (r, n) in enumerate(zip(s.recs, names))]
    plan = core.join_plan(items, True)
    assert plan["yes"] == "Join and delete the pieces" and "cannot be undone" in plan["text"] and "6 camera pieces" in plan["text"]
    res, rows = run(items)
    assert (len(res["made"]), res["freed"], res["kept"], res["failed"]) == (3, size, [], [])
    assert all(r["state"] == "done" and "freed" in r["text"] for r in rows.values())
    assert sorted(p.name for p in session.iterdir()) == ["GH012184.MP4"] + [f"{n}.mp4" for n in names]
    # the analysis knows each video's test, and leaves the lone piece beside the joined videos out
    known = json.loads((ops.default_destination() / ".video_tests.json").read_text(encoding="utf-8"))
    assert len(known) >= 3
    vids, left = core.without_joined_pieces(ops.list_videos(session))
    assert [v.stem for v in vids] == names and [v.name for v in left] == ["GH012184.MP4"]


def test_what_a_joining_that_was_cut_off_left_is_shown(session, tmp_path):
    name = "LabAIVF_549_GvL_12-22-24.partial.mp4"
    left = tmp_path / "project" / "joined_videos" / session.name / name
    left.parent.mkdir(parents=True)
    left.write_bytes(b"x" * 1000)
    core.save_setting("join_places", [str(session.parent)])

    def shown():
        rows = {}
        core.find_sessions(lambda k, **what: rows.setdefault(k, {}).update(what))
        return rows[str(session)]

    assert shown()["half"] == name and shown()["half_bytes"] == 1000
    seen = []
    with J.joining_alone:  # being joined now (in another thread, as in the app): not a leftover
        t = threading.Thread(target=lambda: seen.append(shown()["half"]))
        t.start()
        t.join()
    assert seen == [""]


def test_sessions_joined_before_are_listed_and_freed_together(session):
    s = core.open_session(session)
    core.save_setting("join_places", [str(session.parent)])
    joined = [J.join(r, session.parent.parent / "MyDrive" / f"tad{k}.mp4") for k, r in enumerate(s.recs[:2])]
    for p in joined:
        F.remember(p, fresh=True)
    rows = {}
    found = core.find_sessions(lambda k, **what: rows.setdefault(k, {}).update(what))
    row = rows[str(session)]
    assert (row["n"], row["joined"], row["ready"]) == (3, 2, True)
    assert row["bytes_joined"] == s.recs[0].size + s.recs[1].size
    items = [core.JoinItem(str(k), r, None, p) for k, (r, p) in enumerate(found[str(session)]) if p]
    plan = core.join_plan(items, True)
    assert plan["title"] == "Delete joined camera pieces" and "joined before" in plan["text"]
    res, _ = run(items)
    assert not res["made"] and res["freed"] == row["bytes_joined"]
    assert sorted(p.name for p in session.iterdir()) == ["GH012183.MP4", "GH012184.MP4", "GH022183.MP4"]
    with pytest.raises(core.UserError, match="joined already"):
        core.join_plan(items, False)


def test_one_recording_that_cannot_be_joined_does_not_stop_the_others(session):
    s = core.open_session(session)
    bad = s.recs[1].parts[1]
    bad.write_bytes(bad.read_bytes()[: bad.stat().st_size // 2])  # half copied
    s = core.open_session(session)
    assert "GH022182.MP4 cannot be read" in s.problem(1) and not s.problem(0)
    items = [core.JoinItem(str(k), r, session / f"tad{k}.mp4") for k, r in enumerate(s.recs)]
    res, rows = run(items)
    assert [p.stem for p in res["made"]] == ["tad0", "tad2"] and [n for n, _ in res["failed"]] == ["tad1"]
    assert rows["1"]["state"] == "fail" and bad.exists() and s.recs[1].parts[0].exists()
    assert not list(session.glob("*.partial*")) and not list(session.glob("*.pieces.txt"))


def test_stopping_keeps_what_is_joined_and_the_other_pieces(session, monkeypatch):
    s, stop, real = core.open_session(session), threading.Event(), J.free_pieces
    monkeypatch.setattr(J, "free_pieces", lambda *a, **k: (real(*a, **k), stop.set())[0])
    items = [core.JoinItem(str(k), r, session / f"tad{k}.mp4") for k, r in enumerate(s.recs)]
    with pytest.raises(core.UserError, match="Joining stopped. 1 video joined"):
        run(items, stop=stop)
    assert (session / "tad0.mp4").exists() and all(p.exists() for r in s.recs[1:] for p in r.parts)


def test_a_recording_whose_next_piece_may_be_missing_is_doubted(session, monkeypatch):
    s = core.open_session(session)
    assert not s.doubt(0)
    monkeypatch.setattr(core, "FULL_PIECE", s.recs[0].parts[-1].stat().st_size)
    assert "GH022181.MP4 is a full piece" in s.doubt(0)
    monkeypatch.setattr(core, "FULL_PIECE", s.extra[0].stat().st_size)  # a first piece alone, but a full one
    assert "GH012184.MP4: a full piece" in s.extra_note() and "Copy the missing piece" in s.extra_note()


def test_the_plan_says_what_is_in_the_way(session, monkeypatch):
    s = core.open_session(session)
    items = [core.JoinItem(str(k), r, session / f"tad{k}.mp4") for k, r in enumerate(s.recs)]
    with pytest.raises(core.UserError, match="same name"):
        core.join_plan([items[0], core.JoinItem("1", s.recs[1], session / "tad0.mp4")], True)
    (session / "tad1.mp4").write_bytes(b"x")
    with pytest.raises(core.UserError, match="already another video called tad1.mp4"):
        core.join_plan(items, True)
    (session / "tad1.mp4").unlink()
    with pytest.raises(core.UserError, match="not saved on the camera's card"):
        core.join_plan([core.JoinItem("0", s.recs[0], session / "DCIM" / "tad0.mp4")], True)
    sizes, room = [r.size for r in s.recs], {}
    monkeypatch.setattr(shutil, "disk_usage", lambda p: type("U", (), {"free": room["now"]})())
    room["now"] = 1e9 + max(sizes)  # room for one recording at a time: enough when the pieces go
    core.join_plan(items, True)
    with pytest.raises(core.UserError, match="room for one recording at a time"):
        core.join_plan(items, False)
    room["now"] = 1e9
    with pytest.raises(core.UserError, match="Not enough space|needs"):
        core.join_plan(items, True)


def test_a_card_is_named_after_the_session_before(session, monkeypatch, tmp_path):
    core.open_session(session)  # its place is remembered
    card = tmp_path / "F" / "DCIM" / "100GOPRO"
    for n in (2187, 2188):
        recording(card, n, seed=n - 2180)
    s = core.open_session(card)
    assert s.card and s.name.startswith("LabA-IVF552-553") and s.place(True) == session.parent / s.name
    assert core.join_places() == [session.parent]  # the card is no place of sessions
    # copied to the computer already: named like that folder
    shutil.copytree(card, session.parent / "LabA-IVF555-556_LvD_12-23-24")
    assert core.open_session(card).name == "LabA-IVF555-556_LvD_12-23-24"
