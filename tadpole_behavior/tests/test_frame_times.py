"""Frame timestamps read from the MP4 index agree with ffprobe's packet timestamps."""

import shutil
import subprocess

import numpy as np
import pytest

from tadpole_behavior import io

ffmpeg = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(not (ffmpeg and shutil.which("ffprobe")), reason="ffmpeg/ffprobe not installed")


def _ffprobe_times(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    t = np.sort([float(x.strip().rstrip(",")) for x in r.stdout.splitlines() if x.strip()])
    return t - t[0]


def _make(path, vf, extra=()):
    subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=3:size=160x120:rate=30",
                    "-f", "lavfi", "-i", "sine=duration=3", "-vf", vf, *extra, "-c:v", "libx264", "-bf", "2",
                    "-c:a", "aac", "-shortest", str(path)], check=True)


@needs_ffmpeg
@pytest.mark.parametrize("vf,extra", [
    ("null", ()),  # steady rate, B-frames (composition offsets)
    ("select='not(between(n,40,45))',setpts=N/FRAME_RATE/TB", ()),  # frames cut out, timestamps renumbered
    ("select='not(between(n,40,45))'", ("-fps_mode", "passthrough")),  # a gap: dropped frames keep their time
])
def test_mp4_index_matches_ffprobe(tmp_path, vf, extra):
    p = tmp_path / "v.mp4"
    _make(p, vf, extra)
    got = io.mp4_frame_times(p)
    want = _ffprobe_times(p)
    assert got is not None and len(got) == len(want)
    np.testing.assert_allclose(got, want, atol=2e-6)


@needs_ffmpeg
def test_gap_is_seen(tmp_path):
    p = tmp_path / "gap.mp4"
    _make(p, "select='not(between(n,40,45))'", ("-fps_mode", "passthrough"))
    t = io.frame_times(p)
    assert len(t) == 84 and np.max(np.diff(t)) == pytest.approx(7 / 30, abs=1e-3)


def test_not_an_mp4(tmp_path):
    p = tmp_path / "x.avi"
    p.write_bytes(b"RIFF....AVI LIST")
    assert io.mp4_frame_times(p) is None


def test_ffprobe_result_cached(tmp_path, monkeypatch):
    """A video the index reader cannot read is read once by ffprobe, then from the cache."""
    monkeypatch.setenv("TADPOLE_CACHE_DIR", str(tmp_path / "cache"))
    p = tmp_path / "x.avi"
    p.write_bytes(b"not a video")
    calls = []

    class R:
        returncode = 0
        stdout = "0.0\n0.04\n0.08\n"

    def fake_run(*a, **k):
        calls.append(a)
        return R()

    monkeypatch.setattr(shutil, "which", lambda name: "ffprobe")
    monkeypatch.setattr(subprocess, "run", fake_run)
    first = io.frame_times(p)
    second = io.frame_times(p)
    assert len(calls) == 1
    np.testing.assert_allclose(first, [0, 0.04, 0.08])
    np.testing.assert_allclose(second, first)
