"""Joining a recording's pieces (joining.py): finding GoPro / hand-named pieces, numbering, stream-copy join."""
import shutil
import subprocess

import pytest

from tadpole_behavior.joining import _piece, find_recordings, join, numbered_names

FFMPEG = shutil.which("ffmpeg")


def test_piece_names():
    assert _piece("GX012121") == ("GX2121", 1)
    assert _piece("GX032121") == ("GX2121", 3)
    assert _piece("GH021936") == ("GH1936", 2)
    assert _piece("44_2") == ("44", 2)
    assert _piece("video1_tad310_9-22") == ("tad310_9-22", 1)
    assert _piece("tad346_T2_lvd_01-14-24") is None  # a date at the end is not a piece number
    assert _piece("tad7gvl1_2_23") is None


def test_numbered_names_skip_a_missing_tadpole():
    recs = [object()] * 4
    assert numbered_names(recs, "LabAIVF_{n}_LvD", 499, [502]) == [
        "LabAIVF_499_LvD", "LabAIVF_500_LvD", "LabAIVF_501_LvD", "LabAIVF_503_LvD"]


def _clip(path, seconds, colour):
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"color=c={colour}:s=64x48:r=30:d={seconds}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(path)], check=True)


@pytest.mark.skipif(FFMPEG is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe")
def test_find_and_join_pieces(tmp_path):
    src = tmp_path / "card"
    src.mkdir()
    _clip(src / "GX010007.MP4", 2, "red")
    _clip(src / "GX020007.MP4", 1, "blue")
    _clip(src / "GX010008.MP4", 1, "green")  # a recording with one piece: nothing to join
    _clip(src / "GX030009.MP4", 1, "white")  # piece 3 without pieces 1 and 2: not joined automatically
    recs = find_recordings(src)
    assert [r.key for r in recs] == ["GX0007"]
    assert [p.name for p in recs[0].parts] == ["GX010007.MP4", "GX020007.MP4"]
    assert abs(recs[0].duration - 3.0) < 0.2
    out = join(recs[0], tmp_path / "joined" / "tad1.mp4")
    assert out.exists() and not list((tmp_path / "joined").glob("*.partial*"))
    from tadpole_behavior.joining import probe

    assert abs(probe(out)[0] - 3.0) < 0.2
    with pytest.raises(FileExistsError):
        join(recs[0], out)


def _clip_with_sound(path, seconds, colour):
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"color=c={colour}:s=64x48:r=30:d={seconds}", "-f", "lavfi", "-i",
                    f"sine=frequency=440:duration={seconds}", "-c:v", "libx264", "-g", "15", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(path)], check=True)


@pytest.mark.skipif(FFMPEG is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe")
def test_join_is_checked_packet_by_packet(tmp_path):
    """join() compares every video and sound packet of the joined file with the pieces'."""
    from tadpole_behavior.joining import check_join

    src = tmp_path / "card"
    src.mkdir()
    _clip_with_sound(src / "GX010011.MP4", 2, "red")
    _clip_with_sound(src / "GX020011.MP4", 2, "blue")
    rec = find_recordings(src)[0]
    said = []
    out = join(rec, tmp_path / "tad1.mp4", log=said.append)
    assert said and "identical to its pieces" in said[0]
    c = check_join(rec, out)
    assert c["ok"] and c["video"] == 120 and c["audio"] > 0 and c["identical"] + c["keyframes_rewritten"] == 120
    # the same pieces joined in the wrong order are not the recording
    lst = tmp_path / "wrong.txt"
    lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in reversed(rec.parts)), encoding="utf-8")
    wrong = tmp_path / "wrong.mp4"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-map", "0:v:0", "-map", "0:a?", "-c", "copy", str(wrong)], check=True)
    assert not check_join(rec, wrong)["ok"]


def test_the_share_compared_follows_the_slower_drive(tmp_path, monkeypatch):
    """Pieces on the fast C: drive, the joined video on a USB drive: the time left must not count the pieces' speed
    (on real checks it swung between 11 and 57 minutes)."""
    import threading

    from tadpole_behavior import joining

    joined = tmp_path / "tad1.mp4"
    parts = [tmp_path / "GX010011.MP4", tmp_path / "GX020011.MP4"]
    for p, n in ((joined, 1000), (parts[0], 600), (parts[1], 400)):
        p.write_bytes(b"x" * n)
    rec = joining.Recording("GX0011", parts)
    pieces_read, shares = threading.Event(), []

    def packets(p, so_far, stop):
        if p == joined:
            pieces_read.wait(10)  # all the pieces first
        for k in range(1, 5):
            so_far(p.stat().st_size * k // 4)
        if p == parts[1]:
            pieces_read.set()
        return {"video": [], "audio": [], "codec": "h264"}

    monkeypatch.setattr(joining, "_packets", packets)
    joining.check_join(rec, joined, progress=shares.append)
    assert shares[:8] == [0.0] * 8  # the pieces are read, nothing of the joined video yet
    assert shares[8:] == [0.25, 0.5, 0.75, 1.0]


def test_dates_in_names():
    from datetime import date

    from tadpole_behavior.joining import dates_in

    assert dates_in("NM_Tad495-498_LvD_11-24-24") == [date(2024, 11, 24)]
    assert dates_in("4.17.24LVD") == [date(2024, 4, 17)]
    assert dates_in("02_09_24tads366-370_19dpf") == [date(2024, 2, 9)]
    assert dates_in("4-16-24_4-17-24 LvD pCPA") == [date(2024, 4, 16), date(2024, 4, 17)]
    assert dates_in("LabA-IVF499-503") == []


def test_wrong_camera_clock_takes_the_date_from_the_name():
    from datetime import datetime

    from tadpole_behavior.joining import Recording, filmed_at

    rec = Recording("GX2121", [], start="2017-02-03T01:00:00.000000Z")  # clock reset
    when, note = filmed_at(rec, "NM_495_LvD_11-24-24")
    assert when == datetime(2024, 11, 24, 1, 0, 0) and "2017" in note  # the date in the name
    ok = Recording("GX1937", [], start="2024-02-09T16:30:00.000000Z")  # clock right: kept as it is
    assert filmed_at(ok, "tad366_GvL_02-9-24") == (datetime(2024, 2, 9, 16, 30, 0), "")
    assert filmed_at(rec, "no date here")[0] == datetime(2017, 2, 3, 1, 0, 0)
    two = filmed_at(rec, "4-16-24_4-17-24 LvD pCPA", "tad384_LvD_04-17-24")  # two dates: the next name decides
    assert two[0].date().isoformat() == "2024-04-17"


@pytest.mark.skipif(FFMPEG is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe")
def test_joined_video_carries_the_filming_date(tmp_path):
    import json
    from datetime import datetime

    src = tmp_path / "NM_Tad495-498_LvD_11-24-24"
    src.mkdir()
    for i, name in enumerate(["GX010007.MP4", "GX020007.MP4"]):
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "color=c=red:s=64x48:r=30:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-metadata", f"creation_time=2017-02-03T01:0{i}:00.000000Z", str(src / name)], check=True)
    rec = find_recordings(src)[0]
    out = join(rec, tmp_path / "out" / "NM_495_LvD_11-24-24.mp4")
    r = subprocess.run([shutil.which("ffprobe"), "-v", "error", "-show_entries", "format_tags=creation_time",
                        "-of", "json", str(out)], capture_output=True, text=True)
    utc = json.loads(r.stdout)["format"]["tags"]["creation_time"]
    local = datetime.fromisoformat(utc.replace("Z", "+00:00")).astimezone().replace(tzinfo=None)
    assert local == datetime(2024, 11, 24, 1, 0, 0)
    assert datetime.fromtimestamp(out.stat().st_mtime).date().isoformat() == "2024-11-24"


def test_known_clock_error_matches_the_whiteboards(monkeypatch):
    from datetime import datetime, timedelta

    from tadpole_behavior import joining
    from tadpole_behavior.joining import Recording, filmed_at

    monkeypatch.setattr(joining, "CLOCK_ERRORS", [timedelta(days=3650, hours=5)])
    when, note = filmed_at(Recording("GX", [], start="2014-12-07T08:30:00.000000Z"), "x_12-4-24")
    assert when == datetime(2024, 12, 4, 13, 30) and "known error" in note
    other, note = filmed_at(Recording("GX", [], start="2017-05-01T10:00:00.000000Z"), "x_11-24-24")
    assert other == datetime(2024, 11, 24, 10, 0) and "time of day is the camera" in note  # unknown error: days only


def test_hidden_mac_files_are_not_videos(tmp_path):
    from tadpole_behavior.sleap_ops import list_videos

    (tmp_path / "._tad336_lvd_11-24-23.mp4").write_bytes(b"\0" * 4096)  # Mac metadata next to a video
    (tmp_path / "concat.txt").write_text("file 'a.mp4'\n")
    (tmp_path / "tad336_lvd_11-24-23.mp4").write_bytes(b"\0" * 2_000_000)
    assert [v.name for v in list_videos(tmp_path)] == ["tad336_lvd_11-24-23.mp4"]
    (tmp_path / "._GX010001.MP4").write_bytes(b"\0" * 4096)
    (tmp_path / "._GX020001.MP4").write_bytes(b"\0" * 4096)
    assert find_recordings(tmp_path, with_probe=False) == []


def test_guessed_names_keep_the_drug_and_trial_tags():
    """The Join tab's names keep what the folder name says about the drug and the test (preFLX was
    dropped from 'LabA-IVF529-532_LvD_preFLX_11-30-24'), so the results database reads it from each trial name."""
    from types import SimpleNamespace

    from tadpole_behavior.database import factors_from_name
    from tadpole_behavior.joining import guess_names, name_tags

    recs = [SimpleNamespace(key=f"GH{k}") for k in (2156, 2157, 2158, 2159)]
    names, warning = guess_names("LabA-IVF529-532_LvD_preFLX_11-30-24", recs)
    assert names == [f"LabAIVF_{n}_LvD_preFLX_11-30-24" for n in (529, 530, 531, 532)] and warning == ""
    f = factors_from_name(names[0])
    assert (f["drug"], f["drug_phase"], f["tadpole"], f["mating"]) == ("FLX", "before", "529", "IVF")
    # names without a tag stay as before
    recs = [SimpleNamespace(key=f"GX{k}") for k in (2126, 2127, 2128, 2130)]
    assert guess_names("LabA-IVF499-503_LvD_11-24-24", recs)[0] == [
        "LabAIVF_499_LvD_11-24-24", "LabAIVF_500_LvD_11-24-24", "LabAIVF_501_LvD_11-24-24", "LabAIVF_503_LvD_11-24-24"]
    assert guess_names("NM_Tad495-498_LvD_11-24-24", recs[:3])[0][0] == "NM_495_LvD_11-24-24"
    # the lab's folder names, in their many spellings
    assert name_tags("LabA-IVF529-532_LvD_preFLX_11-30-24") == ["preFLX"]
    assert name_tags("PreFLX_5-18-24") == ["preFLX"]
    assert name_tags("postFLX-LvD-5-15-24") == ["postFLX"]
    assert name_tags("400-402_LightvsDark-5-21-24_FLX") == ["FLX"]
    assert name_tags("2-26-24_prepCPAtads_LvDTrial1") == ["prepCPA", "Trial1"]
    assert name_tags("2-27-24_postpCPAtads_LvDTrial2") == ["postpCPA", "Trial2"]
    assert name_tags("Tads384-386_pre-pcpa_lightvsdark_4-16-24") == ["prepCPA"]
    assert name_tags("5-3-24-Pre-pCPA test") == ["prepCPA"]
    assert name_tags("Post_pCPA_5-1-24") == ["postpCPA"]
    assert name_tags("4.15.24LVDpCPA") == ["pCPA"]
    assert name_tags("LvD_trial 2 403-405_6-5-24") == ["Trial2"]
    assert name_tags("LabAIVF526+528_NM525+527_LvD_11-26-24") == []
    # a tag is not taken into the group name
    assert guess_names("PreFLX_5-18-24", recs[:1])[0] == ["Tad_1_preFLX_5-18-24"]
    for tag in ("preFLX", "postFLX", "prepCPA", "postpCPA"):
        f = factors_from_name(f"LabAIVF_529_LvD_{tag}_11-30-24")
        assert f["drug"] == ("FLX" if tag.endswith("FLX") else "pCPA")
        assert f["drug_phase"] == ("before" if tag.startswith("pre") else "after")
    assert factors_from_name("tad5_LvD_Trial2_10-2-24")["trial_no"] == "2"
