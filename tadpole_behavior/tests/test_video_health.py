"""Faults put into a recording on purpose (video_health.py, keyframes.py): the camera hangs and comes
back, the dish slides, the light or the color changes, the track follows a bubble, the tadpole is in view but missed.
Each must be found, and a sound recording must raise none of them."""
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from tadpole_behavior import frozen, keyframes, scene_check
from tadpole_behavior import video_health as vh
from tadpole_behavior.arena import auto_zones
from tadpole_behavior.config import AnalysisParams
from tadpole_behavior.pipeline import _froze_at, _video_checks, analyze_pose
from tadpole_behavior.results_book import trial_checks
from tadpole_behavior.synthetic import simulate

FPS, SECONDS = 30, 110


@pytest.fixture(scope="module", params=["light_dark", "green_light"])
def trial(request):
    t = simulate(duration_s=SECONDS, fps=FPS, seed=5, size=480, bl_px=26, roi="quadrant", assay=request.param)
    t.arena.diameter_mm = 138.0
    return t


class Camera:
    """What a camera filmed of a simulated trial, with faults: read(i) = frame i in gray; pictures() = one per second."""

    def __init__(self, t, hang=(), shift=None, light=None, color=None, bubble=None, noise=1.5, sag=None):
        self.t, self.hang, self.shift, self.light, self.color, self.bubble = t, hang, shift, light, color, bubble
        self.sag = sag  # sag(i) = (x, y): how far the camera's view has slid in frame i
        self.noise = noise
        self.bg = t.background.mean(axis=2).astype(np.float32)
        self.yy, self.xx = np.mgrid[:self.bg.shape[0], :self.bg.shape[1]].astype(np.float32)

    def spot(self, im, at, r, dark):
        im[np.hypot(self.xx - at[0], self.yy - at[1]) < r] *= dark

    def read(self, i):
        i = int(i)
        for a, b in self.hang:
            i = a if a <= i < b else i
        im = self.bg.copy()
        if self.light and i >= self.light[0]:
            im *= self.light[1]
        self.spot(im, self.t.true_position[i], 5.0, 0.4)
        if self.bubble is not None:
            self.spot(im, self.bubble(i), 5.0, 0.4)
        if self.shift and i >= self.shift[0]:
            im = np.roll(im, self.shift[1], axis=1)
        if self.sag:
            import cv2

            im = cv2.warpAffine(im, np.float32([[1, 0, self.sag(i)[0]], [0, 1, self.sag(i)[1]]]), im.shape[::-1],
                                borderMode=cv2.BORDER_REPLICATE)
        im += np.random.default_rng(i).normal(0, self.noise, im.shape)
        return np.clip(im, 0, 255).astype(np.uint8)

    def pictures(self):
        at = np.arange(0, SECONDS * FPS, FPS)
        y = np.stack([self.read(i) for i in at])
        c = np.full((*y.shape, 2), 128, np.uint8)
        if self.color:
            c[at >= self.color[0]] += np.uint8(self.color[1])
        return vh.Pictures(y, c, at, 1.0)


def checked(t, camera, pose=None, holes=None):
    """The trial analyzed, with the checks of its video."""
    looked = camera.pictures()
    return analyze_pose(pose or t.pose, auto_zones(t.background, t.arena), AnalysisParams(arena_diameter_mm=138.0),
                        "T01", make_plots=False, not_filmed=holes,
                        before_writing=lambda r, o: _video_checks(r, looked, t.background))


ALARMS = ("moved", "light_changed", "not_tadpole", "two_shapes", "seen_elsewhere", "not_filmed", "scene_change")


def kinds(res):
    return set(res.checks["kind"]) & set(ALARMS) if len(res.checks) else set()


def test_a_sound_recording_raises_no_alarm(trial):
    res = checked(trial, Camera(trial))
    m = res.metrics
    assert kinds(res) == set() and not any("could not run" in w for w in res.warnings), (kinds(res), res.warnings)
    assert m["qc_not_filmed_s"] == 0 and m["qc_not_on_tadpole_s"] == 0 and m["qc_dish_moved_mm"] < 0.3
    assert m["qc_light_changed"] < 0.02 and m["qc_seconds_compared"] > 20


@pytest.mark.parametrize("a, b", [(1000, 1105), (2017, 2917), (31, 2600)])
def test_a_camera_that_hung_and_came_back(trial, a, b):
    cam = Camera(trial, hang=[(a, b)])
    froze, holes = _froze_at(trial.pose, cam.pictures(), cam.read, AnalysisParams(), 0.0, warn := [])
    assert froze is None and len(holes) == 1 and not warn
    assert abs(holes[0][0] - a) <= 1 and abs(holes[0][1] - b) <= 1
    res = checked(trial, cam, holes=holes)
    gone = res.frames["not_filmed"].to_numpy(bool)
    assert abs(gone.sum() - (b - a)) <= 2 and (res.frames.loc[gone, "zone"] == "").all()
    assert not res.frames.loc[gone, ["valid", "zone_inferred", "rest_unseen"]
                              if "zone_inferred" in res.frames else ["valid", "rest_unseen"]].any().any()
    assert "not_filmed" in kinds(res) and any("The camera hung" in w for w in res.warnings)
    lost = res.metrics["qc_not_filmed_s"]
    assert lost == pytest.approx((b - a) / FPS, abs=0.1) and frozen.left_out(np.nan, lost) == (lost > 20)
    assert "camera hung" in trial_checks(pd.Series({**res.metrics, "trial": "T01"}))


def test_a_camera_that_stays_stuck_ends_the_trial_there(trial):
    cam = Camera(trial, hang=[(600, 700), (2222, 10 ** 6)])
    froze, holes = _froze_at(trial.pose, cam.pictures(), cam.read, AnalysisParams(), 0.0, [])
    assert froze == pytest.approx(2222 / FPS, abs=0.05) and len(holes) == 1 and abs(holes[0][0] - 600) <= 1
    assert frozen.left_out(froze, 0) and not frozen.left_out(np.nan, 0) and not frozen.left_out(None, "")


def test_the_dish_slid(trial):
    px = 9  # of 480; the dish is 138 mm
    res = checked(trial, Camera(trial, shift=(1500, px)))
    mm = px / trial.arena.px_per_mm
    assert res.metrics["qc_dish_moved_mm"] == pytest.approx(mm, abs=0.35)
    row = res.checks[res.checks["kind"] == "moved"].iloc[0]
    assert abs(row["video_frame_from"] - 1500) <= 6 * FPS and any("CAMERA MOVED" in w for w in res.warnings)


def test_a_camera_that_sinks_in_its_mount_is_followed(trial):
    """The view slides by 14 of 480 pixels (4.8 mm) during the trial: with the movement taken out,
    the track lies where it lies in the dish, and nothing else is reported."""
    from tadpole_behavior.pipeline import _camera_path, _moved_back

    def sag(i):
        return 14 * min(1.0, i / 2400), -5 * min(1.0, i / 2400)

    lay = auto_zones(trial.background, trial.arena)
    cam, n = Camera(trial, sag=sag), trial.pose.n_frames
    looked = cam.pictures()
    path = _camera_path(looked, lay, trial.background, warn := [])
    true = np.array([sag(i) for i in looked.frame])
    assert not warn and np.abs(path - true).max() < 1.2 and np.abs(path - true).mean() < 0.4
    filmed = _moved_back(trial.pose, np.arange(n), -np.array([sag(i) for i in range(n)]))  # where the camera saw it
    back = _moved_back(filmed, looked.frame, path)
    assert np.nanmax(np.abs(back.points - trial.pose.points)) < 1.5
    read = vh.steady_reader(cam.read, looked.frame, path)
    assert np.abs(read(3000).astype(float) - Camera(trial).read(3000))[100:380, 100:380].mean() < 4
    res = analyze_pose(back, lay, AnalysisParams(arena_diameter_mm=138.0), "T01", make_plots=False,
                       before_writing=lambda r, o: _video_checks(r, looked, trial.background, path))
    want = checked(trial, Camera(trial)).metrics["roi_frac_time"]
    assert res.metrics["roi_frac_time"] == pytest.approx(want, abs=0.01)
    assert res.metrics["qc_camera_followed"] and kinds(res) == {"moved"} and "MOVED" not in trial_checks(
        pd.Series({**res.metrics, "trial": "T01"}))
    assert _camera_path(Camera(trial).pictures(), lay, trial.background, []) is None  # a camera that stands still


def test_the_light_or_the_color_changed(trial):
    dim = checked(trial, Camera(trial, light=(1500, 0.8)))
    assert "light_changed" in kinds(dim) and dim.metrics["qc_light_changed"] == pytest.approx(0.2, abs=0.05)
    tint = checked(trial, Camera(trial, color=(1800, 12)))
    assert "light_changed" in kinds(tint) and tint.metrics["qc_color_changed"] == pytest.approx(12, abs=1)


def spot_in_view(t):
    """A place on the floor of the visible zone, away from its borders and from where the tadpole swims most."""
    a = t.arena
    return a.cx + 0.45 * a.r, a.cy - 0.45 * a.r


def test_the_track_follows_nothing(trial):
    """The model is sure of a tadpole at an empty place for 40 s."""
    import copy

    pose = copy.deepcopy(trial.pose)
    at, on = np.array(spot_in_view(trial)), slice(1200, 2400)
    pose.points[on] = pose.points[on] - np.nanmean(pose.points[on], axis=1, keepdims=True) + at
    away = np.hypot(*(trial.true_position[on][::FPS] - at).T) > 40
    assert away.sum() > 15  # the simulated tadpole is elsewhere for most of it
    res = checked(trial, Camera(trial), pose)
    assert res.metrics["qc_not_on_tadpole_s"] > 0.6 * away.sum() and "not_tadpole" in kinds(res)
    assert any("no tadpole-like shape" in w for w in res.warnings)


def test_a_bubble_beside_the_tadpole_is_seen_as_a_second_shape(trial):
    at = np.array(spot_in_view(trial))
    res = checked(trial, Camera(trial, bubble=lambda i: at + [0.02 * (i % 900), 0.01 * (i % 900)]))
    assert res.metrics["qc_two_shapes_s"] + res.metrics["qc_seen_elsewhere_s"] > 5


def test_a_water_film_on_the_rim_is_no_second_tadpole(trial):
    """A dark patch on the rim that dries up after a minute, while the tadpole swims about."""
    a = trial.arena
    at = np.array([a.cx, a.cy]) + 0.95 * a.r * np.array([1, -1]) / np.sqrt(2)  # beside the visible zone's middle
    res = checked(trial, Camera(trial, bubble=lambda i: at if i < 60 * FPS else (-99, -99)))
    assert res.metrics["qc_two_shapes_s"] <= 2


def test_fixed_things():
    at = np.array([[10.0, 10.0]] * 6 + [[60.0, 60.0]] * 6 + [[200.0, 5.0]])
    second = np.r_[0:6, 6:12, 3]
    track = np.column_stack([np.r_[np.arange(6) * 30.0, np.full(6, 5.0)], np.zeros(12)])
    assert vh.fixed_things(at, second, track, 20).tolist() == [[10, 10]]  # the second one: the track did not move


def test_a_tadpole_that_rests_all_the_time_is_a_tadpole():
    """It lies at one spot from the first picture to the last and only turns a little: no "not on a tadpole"."""
    level = np.full((200, 40, 40), 200, np.float32)
    for i in range(200):
        level[i, 18:22, (14 if i % 50 < 40 else 20):(22 if i % 50 < 40 else 28)] = 60
    track = np.tile([20.0, 20.0], (200, 1))
    empty = vh.empty_dish(level, track, 10, np.ones((40, 40), bool))
    assert empty[20, 15] == 200 and empty[20, 27] == 200
    mark = np.full((200, 40, 40), 200, np.float32)
    mark[:, 18:22, 14:22] = 60
    assert vh.empty_dish(mark, track, 10, np.ones((40, 40), bool))[20, 18] == 60  # a mark never moves: it is the dish


def test_pieces_and_plain_videos_are_read_with_the_frame_reader(trial):
    cam = Camera(trial)
    p = vh.pictures([("no such file.mp4", SECONDS * FPS)], 60, SECONDS * FPS - 1, cam.read, FPS)
    assert p.color is None and p.frame[0] == 60 and len(p.frame) == SECONDS - 2
    assert vh.pictures([("no such file.mp4", 100)], 0, 99) is None


FFMPEG = shutil.which("ffmpeg")


@pytest.mark.skipif(FFMPEG is None, reason="needs ffmpeg")
@pytest.mark.parametrize("turn", [0, 180])
def test_the_keyframes_are_read_from_their_place_in_the_file(tmp_path, turn):
    import cv2

    video = tmp_path / "a.mp4"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x180:r=10:d=12", "-c:v", "libx264",
                    "-g", "10", "-sc_threshold", "0", "-pix_fmt", "yuv420p", str(video)], check=True)
    if turn:
        plain, video = video, tmp_path / "b.mp4"
        subprocess.run([FFMPEG, "-v", "error", "-y", "-display_rotation", str(turn), "-i", str(plain), "-c", "copy",
                        str(video)], check=True)
    ix = keyframes.index(video)
    assert list(ix["frame"]) == list(range(0, 120, 10)) and ix["turns"] == turn // 90 and ix["codec"] == "h264"
    im, t, frame = keyframes.read(video, frames=(25, 75), width=320)
    assert list(frame) == [30, 40, 50, 60, 70] and np.allclose(t, frame / 10)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 40)
    want = cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2YCrCb)
    assert np.abs(im[1, ..., 0].astype(int) * 1.164 - 18.6 - want[..., 0]).mean() < 4
    assert keyframes.index(tmp_path / "none.mp4") is None
    p = vh.pictures([(video, 120), (video, 120)], 100, 145)  # two pieces: the frames count on
    assert list(p.frame) == [100, 110, 120, 130, 140] and p.color is not None


def test_scene_samples_see_a_hand():
    bg = np.full((240, 320), 128, np.uint8)
    hand = bg.copy()
    hand[40:160, 40:200] = 250
    s = scene_check.samples(np.stack([bg, hand, bg]), np.array([1.0, 2.0, 3.0]), bg)
    st = scene_check.changed_stretches(s)
    assert len(st) == 1 and st[0]["start"] == 2.0 and st[0]["peak"] > 0.2
