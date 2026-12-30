"""io.FrameSeeker: frame i of a video that dropped frames is found by its own timestamp, not by
OpenCV's seek to i / average fps, which lands up to ~30 frames away. OpenCV is replaced by a stand-in that behaves like its FFmpeg backend: a "frame number" is the
timestamp x average fps, a seek lands on the first frame at or after it, and CAP_PROP_POS_MSEC is the timestamp
of the frame last read."""
import cv2
import numpy as np
import pytest

from tadpole_behavior import io as tio


def _times(n=9000, nominal=59.94, drops=((2000, 1), (4000, 60), (6500, 3), (8000, 1))):
    """Timestamps of a 59.94 fps recording that dropped frames: (frame, how many dropped before it)."""
    step = np.ones(n - 1)
    for at, k in drops:
        step[at - 1] += k
    return np.concatenate([[0.0], np.cumsum(step)]) / nominal


class FakeCapture:
    def __init__(self, times):
        self.t = np.asarray(times, float)
        self.fps = (len(self.t) - 1) / self.t[-1]  # what OpenCV reports: the average
        self.pos = 0
        self.last = None

    def _seek_number(self, n):
        num = np.round(self.t * self.fps)
        hit = np.flatnonzero(num >= n)
        self.pos = int(hit[0]) if len(hit) else len(self.t)

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self._seek_number(int(value))
        elif prop == cv2.CAP_PROP_POS_MSEC:
            self._seek_number(int(value / 1000.0 * self.fps + 0.5))
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_POS_MSEC:
            return 0.0 if self.last is None else self.t[self.last] * 1000.0
        return 0.0

    def grab(self):
        if self.pos >= len(self.t):
            return False
        self.last, self.pos = self.pos, self.pos + 1
        return True

    def retrieve(self):
        im = np.zeros((2, 2, 3), np.uint8)
        im[0, 0, 0], im[0, 0, 1] = self.last // 256, self.last % 256  # the frame's number, written into the picture
        return True, im

    def read(self):
        return self.retrieve() if self.grab() else (False, None)

    def release(self):
        pass


def _number(im):
    return int(im[0, 0, 0]) * 256 + int(im[0, 0, 1])


@pytest.fixture
def fake(monkeypatch):
    t = _times()
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: FakeCapture(t))
    return t


def test_opencv_seek_by_frame_number_drifts(fake):
    cap = cv2.VideoCapture("v.mp4")
    off = []
    for i in (1000, 3000, 5000, 8500):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        off.append(_number(cap.read()[1]) - i)
    assert max(abs(o) for o in off) >= 20  # before the drop the seek lands late, after it early


def test_frame_seeker_reads_the_tracked_frame(fake):
    fs = tio.FrameSeeker("v.mp4", times=fake)
    for i in (5, 1999, 2000, 2001, 3999, 4000, 4001, 6499, 6500, 7000, 8999, 3000, 10, 4500):  # out of order too
        assert _number(fs.read(i)) == i
    assert fs.misses == 0
    # every frame, as the look-alike check may ask for any
    for i in range(0, len(fake), 7):
        assert _number(fs.read(i)) == i


def test_frame_seeker_reads_consecutive_frames_without_seeking(fake, monkeypatch):
    fs = tio.FrameSeeker("v.mp4", times=fake)
    fs.read(4000)
    seeks = []
    real = fs.cap.set
    monkeypatch.setattr(fs.cap, "set", lambda p, v: seeks.append(v) or real(p, v))
    assert [_number(fs.read(i)) for i in range(4001, 4010)] == list(range(4001, 4010))
    assert seeks == []


def test_a_seek_that_lands_too_late_starts_earlier(monkeypatch):
    """After a hole in the recording the video's own seek can land behind the frame that is wanted."""
    t = _times()

    class Late(FakeCapture):
        def _seek_number(self, n):
            super()._seek_number(n)
            if 6000 <= self.pos < 6400:
                self.pos = 6400

    monkeypatch.setattr(cv2, "VideoCapture", lambda path: Late(t))
    fs = tio.FrameSeeker("v.mp4", times=t)
    assert [_number(fs.read(i)) for i in (6100, 6399, 6010, 6400)] == [6100, 6399, 6010, 6400] and fs.misses == 0


def test_a_frame_a_little_ahead_is_read_without_seeking(fake, monkeypatch):
    fs = tio.FrameSeeker("v.mp4", times=fake)
    fs.read(4000)
    monkeypatch.setattr(fs.cap, "set", lambda p, v: pytest.fail("a seek"))
    assert _number(fs.read(4000 + fs.STEP_ON)) == 4000 + fs.STEP_ON


def test_without_timestamps_it_falls_back_to_opencv(monkeypatch):
    t = _times()
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: FakeCapture(t))
    monkeypatch.setattr(tio, "frame_times", lambda path: None)
    fs = tio.FrameSeeker("v.avi")
    assert fs.read(100) is not None  # read, by OpenCV's own seek
