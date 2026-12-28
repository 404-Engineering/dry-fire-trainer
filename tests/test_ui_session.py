"""Session controller and camera pipeline: no window, no real camera."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from dryfire.camera import FakeCamera
from dryfire.geometry import target_mm_to_screen
from dryfire.history import HistoryStore
from dryfire.types import DetectParams, Settings
from dryfire.ui.pipeline import (
    CameraPipeline,
    calibration_limit_px,
    calibration_problem,
    fake_calibration,
    make_fake_camera,
)
from dryfire.ui.session import (
    MODE_CAMERA,
    SessionController,
    fit_message,
    working_display,
)

SCREEN = (2560, 1440)


class Clock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def make_controller(tmp_path, mode="mouse", clock=None, **kw):
    settings = Settings()
    display, _ = working_display(settings, SCREEN, fullscreen=True)
    store = HistoryStore(tmp_path / "h.sqlite3")
    controller = SessionController(
        settings, display, SCREEN, store, mode=mode, clock=clock or Clock(), **kw
    )
    controller.start()
    return controller, store


# ---------------------------------------------------------------- display profile


def test_working_display_takes_pixels_from_the_surface_and_keeps_mm() -> None:
    settings = Settings()
    display, changed = working_display(settings, (3840, 2160), fullscreen=True)
    assert changed is True
    assert (display.width_px, display.height_px) == (3840, 2160)
    assert (display.width_mm, display.height_mm) == (597.0, 336.0)
    assert settings.displays["monitor"].width_px == 3840
    assert working_display(settings, (3840, 2160), fullscreen=True)[1] is False


def test_working_display_in_a_window_keeps_the_stored_profile_and_the_real_scale() -> None:
    settings = Settings()
    ppm = settings.display().px_per_mm
    display, changed = working_display(settings, (1280, 720), fullscreen=False)
    assert changed is False
    assert settings.displays["monitor"].width_px == 2560
    assert (display.width_px, display.height_px) == (1280, 720)
    assert display.px_per_mm == pytest.approx(ppm)


# ---------------------------------------------------------------- mouse scoring


def test_mouse_hits_are_scored_shown_and_saved_at_once(tmp_path) -> None:
    clock = Clock()
    c, store = make_controller(tmp_path, clock=clock)
    clock.t += 1.5
    centre = c.mouse_hit(c.centre)
    assert centre.shot.score.zone == "X" and centre.shot.score.points == 10
    assert centre.shot.source == "mouse"
    assert centre.shot.t == pytest.approx(1.5)
    # Ring 8 lies between 50 and 75 mm from the centre; y up in target mm.
    xy = target_mm_to_screen((0.0, 62.5), c.centre, c.scale)
    assert xy[1] < c.centre[1]
    eight = c.mouse_hit(xy)
    assert eight.shot.score.zone == "8"
    assert eight.shot.score.y_mm == pytest.approx(62.5)
    miss = c.mouse_hit((5.0, 5.0))
    assert miss.shot.score.hit is False

    saved = store.get_session(c.session_id)  # before end(): saved as they happen
    assert [s.score.zone for s in saved.shots] == ["X", "8", miss.shot.score.zone]
    assert saved.summary.ended_at is None
    tally = c.tally()
    assert (tally.shots, tally.hits, tally.points) == (3, 2, 18)
    assert c.group().extreme_spread_mm > 62.0
    assert c.test_only() is True
    c.end()
    c.end()
    assert store.get_session(c.session_id).summary.ended_at is not None
    assert store.list_sessions() == []  # mouse sessions are hidden by default
    assert len(store.list_sessions(include_test=True)) == 1


def test_new_string_clears_the_string_but_not_the_session(tmp_path) -> None:
    c, _ = make_controller(tmp_path)
    c.new_string()  # nothing fired yet: still string 1
    assert c.string == 1
    c.mouse_hit(c.centre)
    c.mouse_hit(c.centre)
    c.new_string()
    assert c.string == 2 and c.string_records() == []
    c.mouse_hit(c.centre)
    assert c.tally().shots == 1
    assert c.tally(whole_session=True).shots == 3
    assert [r.string for r in c.records] == [1, 1, 2]


def test_fit_message_names_the_range_that_fits(tmp_path) -> None:
    settings = Settings(target_id="silhouette", simulated_range_m=5.0)
    display, _ = working_display(settings, SCREEN, fullscreen=True)
    c = SessionController(settings, display, SCREEN, None)
    message = fit_message(c.target, c.fit, settings)
    assert message is not None and "does not fit" in message
    assert "6.8 m" in message  # 6.70 rounded UP
    settings.simulated_range_m = 7.0
    c = SessionController(settings, display, SCREEN, None)
    assert fit_message(c.target, c.fit, settings) is None


def test_unknown_target_id_falls_back_to_the_bullseye() -> None:
    settings = Settings(target_id="no-such-target")
    display, _ = working_display(settings, SCREEN, fullscreen=True)
    assert SessionController(settings, display, SCREEN, None).target.id == "bullseye"


# ---------------------------------------------------------------- simulated flash


def test_a_sim_flash_is_only_scored_where_the_camera_saw_it(tmp_path) -> None:
    clock = Clock()
    c, store = make_controller(tmp_path, mode=MODE_CAMERA, clock=clock)
    drawn = (c.centre[0] + 100.0, c.centre[1])
    c.sim_flash(drawn, 0.1, t_on=clock.t)
    assert c.records == []  # drawing it scores nothing
    seen = (drawn[0] + 3.0, drawn[1] - 4.0)
    record = c.camera_hit(seen, clock.t + 0.05)
    assert record.shot.source == "sim"
    assert (record.shot.screen_x, record.shot.screen_y) == seen
    assert record.sim_error_px == pytest.approx(5.0)
    assert record.sim_error_mm == pytest.approx(5.0 / c.display.px_per_mm)
    # A flash with no sim dot on screen is a real camera shot.
    real = c.camera_hit(c.centre, clock.t + 5.0)
    assert real.shot.source == "camera" and real.sim_error_px is None
    assert c.test_only() is False
    assert [s.source for s in store.get_session(c.session_id).shots] == ["sim", "camera"]


def test_a_sim_flash_the_camera_missed_is_counted_not_scored(tmp_path) -> None:
    clock = Clock()
    c, _ = make_controller(tmp_path, mode=MODE_CAMERA, clock=clock)
    c.sim_flash(c.centre, 0.1, t_on=clock.t)
    assert c.expire_sim(clock.t + 0.3) == []
    gone = c.expire_sim(clock.t + 3.0)
    assert len(gone) == 1 and c.sim_missed == 1 and c.records == []


def test_fake_camera_shots_are_stored_as_test_shots(tmp_path) -> None:
    c, store = make_controller(tmp_path, mode=MODE_CAMERA, test_camera=True)
    c.camera_hit(c.centre, 101.0)
    assert c.records[0].shot.source == "sim"
    assert store.list_sessions() == []


def test_random_points_stay_on_the_screen(tmp_path) -> None:
    c, _ = make_controller(tmp_path)
    for _ in range(50):
        x, y = c.random_point()
        assert 0 < x < SCREEN[0] and 0 < y < SCREEN[1]


# ---------------------------------------------------------------- pipeline end to end


def test_fake_camera_flashes_become_scored_shots_and_history_rows(tmp_path) -> None:
    camera = make_fake_camera(SCREEN, realtime=False)
    pipeline = CameraPipeline(camera, DetectParams(), fake_calibration(camera), fake=True)
    clock = Clock(camera.scenario.t0)
    c, store = make_controller(tmp_path, mode=MODE_CAMERA, clock=clock)
    # Known screen points: the centre, the middle of ring 8 (high), ring 5 (right), a miss.
    wanted = [
        (target_mm_to_screen((0.0, 0.0), c.centre, c.scale), "X"),
        (target_mm_to_screen((0.0, 62.5), c.centre, c.scale), "8"),
        (target_mm_to_screen((137.5, 0.0), c.centre, c.scale), "5"),
        ((300.0, 200.0), "miss"),
    ]
    for _ in range(12):
        assert pipeline.step()
    for xy, _zone in wanted:
        camera.fire_screen(*xy)
        for _ in range(15):
            pipeline.step()
    events = []
    while not pipeline.events.empty():
        events.append(pipeline.events.get())
    assert [e.kind for e in events] == ["shot"] * 4
    for event, (xy, zone) in zip(events, wanted, strict=True):
        record = c.camera_hit(event.screen_xy, event.detection.t)
        assert math.dist(event.screen_xy, xy) < 8.0  # one camera px is about 4 screen px
        assert record.shot.score.zone == zone
        assert record.shot.source == "camera"
    times = [r.shot.t for r in c.records]
    assert times == sorted(times) and times[1] - times[0] == pytest.approx(0.5, abs=0.05)
    saved = store.get_session(c.session_id)
    assert [s.score.zone for s in saved.shots] == ["X", "8", "5", "miss"]
    assert saved.summary.points == 10 + 8 + 5
    snap = pipeline.snapshot()
    assert snap["counters"]["detections"] == 4 and snap["frames"] == 72
    assert pipeline.debug_frame().shape == (720, 1280, 3)
    assert pipeline.brightness is not None and not pipeline.too_bright()


def test_hold_off_drops_a_flash_and_set_params_applies(tmp_path) -> None:
    camera = make_fake_camera(SCREEN, realtime=False)
    pipeline = CameraPipeline(camera, DetectParams(), fake_calibration(camera), fake=True)
    for _ in range(12):
        pipeline.step()
    pipeline._hold_until = camera.scenario.t0 + 10.0
    camera.fire_screen(1280, 720)
    for _ in range(10):
        pipeline.step()
    assert pipeline.events.empty() and pipeline.held_back == 1
    pipeline.set_params(DetectParams(sensitivity=0.9))
    assert pipeline.detector.params.sensitivity == 0.9


def test_a_camera_that_stops_is_reported_once_and_does_not_raise() -> None:
    frames = [np.zeros((72, 128, 3), np.uint8)] * 3
    pipeline = CameraPipeline(FakeCamera(frames), DetectParams(), max_failures=3)
    pipeline.start()
    deadline = time.monotonic() + 5.0
    while pipeline.status == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert pipeline.status == "lost"
    event = pipeline.events.get_nowait()
    assert event.kind == "lost" and "saved" in event.message
    pipeline.stop()
    assert pipeline.status == "lost" and pipeline.frames == 3


def test_commands_run_on_the_capture_side_and_frames_can_be_collected() -> None:
    camera = make_fake_camera((1280, 720), realtime=False)
    pipeline = CameraPipeline(camera, DetectParams(), fake=True)
    pipeline.set_controls(exposure="locked", focus="locked")
    collection = pipeline.collect(3)
    assert pipeline.fire_screen(640, 360)
    assert pipeline.show_on_fake_screen(None)
    for _ in range(4):
        pipeline.step()
    assert collection.done and len(collection.frames) == 3
    assert pipeline.controls == {"exposure": "locked", "focus": "locked"}
    assert pipeline.command_error == ""
    # Without a calibration a detection still arrives, but with no screen position.
    for _ in range(12):
        pipeline.step()
    assert pipeline.fire_screen(640, 360)  # the first one fell in the detector's warm-up
    for _ in range(8):
        pipeline.step()
    events = [pipeline.events.get_nowait() for _ in range(pipeline.events.qsize())]
    assert len(events) == 1 and events[0].screen_xy is None


def test_recording_writes_a_clip_with_time_stamps(tmp_path) -> None:
    camera = make_fake_camera((1280, 720), realtime=False)
    pipeline = CameraPipeline(camera, DetectParams(), fake=True)
    clip = tmp_path / "clips" / "test.avi"
    pipeline.start_recording(clip)
    assert pipeline.recording
    for _ in range(6):
        pipeline.step()
    result = pipeline.stop_recording()
    assert "error" not in result, result
    assert result["summary"]["frames"] == 6
    assert clip.exists() and clip.with_suffix(".json").exists()
    assert pipeline.stop_recording() == {}


# ---------------------------------------------------------------- calibration checks


def test_calibration_limit_scales_with_the_screen() -> None:
    assert calibration_limit_px((3840, 2160)) == pytest.approx(8.0)
    assert calibration_limit_px((2560, 1440)) == pytest.approx(8.0 * 2 / 3)
    assert calibration_limit_px((800, 600)) == 3.0


def test_calibration_problem_says_why() -> None:
    camera = make_fake_camera(SCREEN, realtime=False)
    cal = fake_calibration(camera)
    assert calibration_problem(cal, "monitor", SCREEN, (1280, 720)) is None
    assert "no calibration" in calibration_problem(None, "monitor", SCREEN, None)
    assert "another screen size" in calibration_problem(cal, "monitor", (1920, 1080), None)
    assert "1920x1080" in calibration_problem(cal, "monitor", SCREEN, (1920, 1080))
