"""The mode choice and the training screen with a moving or jumping target (dummy driver)."""

from __future__ import annotations

import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import pygame
import pytest

from dryfire import config, motion
from dryfire.app import CAMERA_FAKE, CAMERA_NONE, CAMERA_REAL, App, AppOptions
from dryfire.calibration import Calibration
from dryfire.camera import FakeCamera
from dryfire.history import HistoryStore
from dryfire.types import Settings
from dryfire.ui import theme, training
from dryfire.ui.camera_screens import CalibrateScreen
from dryfire.ui.screens import MenuScreen, ModeChoiceScreen, SettingsScreen, SummaryScreen
from dryfire.ui.session import COLOUR_TEST_OFF, FAKE_CAMERA_DELAY_S, MODE_CAMERA, MODE_MOUSE
from dryfire.ui.training import TrainingScreen, jump_rule_text

SIZE = (1280, 720)


def key(k: int, unicode: str = "") -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN, key=k, unicode=unicode, mod=0)


def click(pos, button: int = 1) -> pygame.event.Event:
    return pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, pos=(int(round(pos[0])), int(round(pos[1]))), button=button
    )


@pytest.fixture
def screen():
    pygame.display.init()
    pygame.font.init()
    surface = pygame.display.set_mode(SIZE)
    yield surface
    pygame.display.quit()


@pytest.fixture
def apps():
    made: list[App] = []
    yield made
    for app in made:
        app.shutdown()
        if app.store is not None:
            app.store.close()


def make_app(screen, apps, mode=CAMERA_NONE, **settings_kw) -> App:
    opener = settings_kw.pop("camera_opener", None)
    # Written when Jump used the chosen target: now Settings, Jump target, "selected".
    settings_kw.setdefault("jump_target", "selected")
    settings = Settings(safety_acknowledged=True, **settings_kw)
    app = App(screen, settings, HistoryStore(), AppOptions(camera_mode=mode), camera_opener=opener)
    apps.append(app)
    return app


def send(app: App, *events) -> None:
    for event in events:
        app.frame([event])


def pump(app: App, seconds: float, until=None) -> bool:
    """Run frames in real time for up to ``seconds``; stop early when ``until()`` is true."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.frame([])
        if until is not None and until():
            return True
        time.sleep(0.004)
    return until is None


def start(app: App, choice: int) -> TrainingScreen:
    send(app, key(pygame.K_t))
    assert isinstance(app.top, ModeChoiceScreen)
    send(app, key(choice))
    assert isinstance(app.top, TrainingScreen)
    return app.top


def picture(surface: pygame.Surface) -> bytes:
    return pygame.image.tobytes(surface, "RGB")


def same_as_a_whole_repaint(app: App, screen_: TrainingScreen) -> bool:
    """True if the screen, built up from partial repaints, equals one painted from nothing."""
    c = screen_.controller
    resume = c.resume_motion
    c.resume_motion = lambda now=None: None  # hold the target: both pictures show one moment
    try:
        c.pause_motion(app.now())
        app.frame([])
        built_up = picture(app.screen)
        screen_._drawn_pos = screen_._drawn_rects = None
        app.screen.fill((90, 0, 90))  # anything left of this would show
        app.frame([])
        fresh = picture(app.screen)
    finally:
        c.resume_motion = resume
    return built_up == fresh


# ---------------------------------------------------------------- choosing the mode


def test_start_training_asks_for_the_mode_and_remembers_it(screen, apps) -> None:
    app = make_app(screen, apps)
    send(app, key(pygame.K_t))
    choice = app.top
    assert isinstance(choice, ModeChoiceScreen)
    assert choice.remembered == "static" and choice.selected == 0 and not choice.camera
    app.frame([])
    assert "stays still" in choice.describe("static")
    assert "side to side, 10 cm/s" in choice.describe("moving")
    assert "every shot, hit or miss" in choice.describe("jump")
    send(app, key(pygame.K_ESCAPE))
    assert isinstance(app.top, MenuScreen)
    send(app, key(pygame.K_t), key(pygame.K_m))
    moving = app.top
    assert isinstance(moving, TrainingScreen)
    assert moving.controller.training_mode == "moving" and moving.controller.mode == MODE_MOUSE
    assert config.load_settings().training_mode == "moving"
    send(app, key(pygame.K_ESCAPE), key(pygame.K_RETURN))
    assert isinstance(app.top, MenuScreen)
    # Next time Moving is the marked one and Enter takes it.
    send(app, key(pygame.K_t))
    again = app.top
    assert again.remembered == "moving" and again.selected == 1
    send(app, key(pygame.K_RETURN))
    assert app.top.controller.training_mode == "moving"
    send(app, key(pygame.K_ESCAPE), key(pygame.K_RETURN), key(pygame.K_t))
    send(app, key(pygame.K_DOWN), key(pygame.K_RETURN))  # the arrows work too
    assert app.top.controller.training_mode == "jump"
    assert config.load_settings().training_mode == "jump"
    send(app, key(pygame.K_ESCAPE), key(pygame.K_RETURN), key(pygame.K_t))
    app.frame([])
    send(app, click(app.top._rects[0].center))  # and so does the mouse
    assert app.top.controller.training_mode == "static"
    sessions = app.store.list_sessions(include_test=True, include_empty=True)
    assert sorted(s.mode for s in sessions) == ["jump", "moving", "moving", "static"]


def test_the_choice_shows_the_present_settings(screen, apps) -> None:
    app = make_app(
        screen, apps, motion_pattern="drift", motion_speed="fast", jump_after_hits=3,
        training_mode="jump",
    )  # fmt: skip
    send(app, key(pygame.K_t))
    choice = app.top
    assert choice.selected == 2
    assert "random drift, 20 cm/s" in choice.describe("moving")
    assert "after 3 hits" in choice.describe("jump")
    app.settings.jump_after_hits = 1
    assert "after 1 hit." in choice.describe("jump")


def test_a_target_too_large_to_move_is_said_plainly_and_static_is_offered(screen, apps) -> None:
    app = make_app(screen, apps, simulated_range_m=3.2, training_mode="moving")
    send(app, key(pygame.K_t))
    choice = app.top
    assert isinstance(choice, ModeChoiceScreen)
    assert choice.selected == 0  # Moving was used last time but cannot be used now
    assert motion.TOO_LARGE_TO_MOVE in choice.describe("moving")
    assert motion.TOO_LARGE_TO_JUMP in choice.describe("jump")
    send(app, key(pygame.K_m))
    assert app.top is choice and "Moving is not possible" in choice.message
    assert "Press S" in choice.message
    send(app, key(pygame.K_j))
    assert app.top is choice and "Jump is not possible" in choice.message
    send(app, key(pygame.K_s))
    assert isinstance(app.top, TrainingScreen) and app.top.controller.training_mode == "static"


def test_the_choice_does_not_get_in_the_way_of_the_camera_screens(screen, apps) -> None:
    # No calibration: that screen comes first, exactly as before; the choice follows the mouse key.
    picture_ = np.full((72, 128, 3), 30, np.uint8)
    opener = lambda s: FakeCamera(lambda i, t: picture_, realtime=True, size=(128, 72))  # noqa: E731
    app = make_app(screen, apps, CAMERA_REAL, camera_opener=opener)
    send(app, key(pygame.K_t))
    assert app.top.title == "Calibration needed"
    send(app, key(pygame.K_m))
    assert isinstance(app.top, ModeChoiceScreen) and not app.top.camera
    send(app, key(pygame.K_j))
    assert app.top.controller.mode == MODE_MOUSE and app.top.controller.training_mode == "jump"


def test_the_colour_test_being_off_is_said_before_and_in_a_moving_camera_session(
    screen, apps
) -> None:
    app = make_app(screen, apps, CAMERA_FAKE)
    app.settings.detect.red_dominance = 0.0
    send(app, key(pygame.K_t))
    choice = app.top
    assert isinstance(choice, ModeChoiceScreen) and choice.camera
    app.frame([])
    send(app, key(pygame.K_m))
    assert app.top.colour_note == COLOUR_TEST_OFF
    send(app, key(pygame.K_ESCAPE), key(pygame.K_RETURN))
    assert start(app, pygame.K_s).colour_note == ""  # a still target does not need it


def test_the_settings_text_stays_readable_with_the_new_rows(screen, apps) -> None:
    app = make_app(screen, apps)
    send(app, key(pygame.K_s))
    settings = app.top
    assert isinstance(settings, SettingsScreen) and len(settings.editor.rows) == 29
    app.frame([])  # draws without error at 1280x720, where the text is smallest


# ---------------------------------------------------------------- moving, with the mouse


def test_a_moving_target_is_drawn_where_the_history_says_and_scored_there(screen, apps) -> None:
    app = make_app(screen, apps, motion_speed="fast")
    moving = start(app, pygame.K_m)
    c = moving.controller
    # The first frame showed the target at the centre; the motion started with it.
    assert len(c.history) == 1 and c.history.latest() == c.centre
    assert not c.motion_paused
    first = moving._drawn_pos
    assert pump(app, 2.0, until=lambda: moving._drawn_pos[0] - first[0] > 60)
    assert moving.flip_rects is not None and len(moving.flip_rects) >= 1  # partial repaints
    shown = c.history.latest()
    assert shown == moving._centre_for(moving._drawn_pos)
    assert shown[0] - c.centre[0] > 60 and shown[1] == c.centre[1]
    # The paper of the card is lit where the target is now, and black where it was.
    half = c.target_px[0] / 2
    lit = app.screen.get_at((int(shown[0] + half - 6), int(shown[1])))[:3]
    left_behind = app.screen.get_at((int(c.centre[0] - half + 6), int(c.centre[1])))[:3]
    assert max(lit) > 60 and max(left_behind) < 30
    send(app, click(shown))
    record = c.records[0]
    assert record.shot.score.zone == "X" and record.shot.mode == "moving"
    assert (record.shot.target_x, record.shot.target_y) == shown
    send(app, click((shown[0], 40.0)), click((40.0, 700.0)))  # two misses far from the target
    assert pump(app, 2.0, until=lambda: moving._drawn_pos[0] != moving._pos_for(shown)[0])
    assert len(moving._drawn_rects) >= 2  # marks outside the target have rectangles of their own
    assert same_as_a_whole_repaint(app, moving)
    send(app, key(pygame.K_SPACE))  # a new string clears the marks
    pump(app, 0.2)
    assert same_as_a_whole_repaint(app, moving)
    send(app, key(pygame.K_ESCAPE))
    assert isinstance(app.top, SummaryScreen)
    saved = app.store.get_session(c.session_id)
    assert saved.summary.mode == "moving" and saved.summary.pattern == "sweep"
    assert saved.summary.speed_mm_s == 200.0 and len(saved.shots) == 3


def test_pattern_and_speed_keys_change_the_motion_and_save_it(screen, apps) -> None:
    app = make_app(screen, apps)
    moving = start(app, pygame.K_m)
    c = moving.controller
    pump(app, 0.3)
    send(app, key(pygame.K_p))
    assert c.pattern == "drift" and config.load_settings().motion_pattern == "drift"
    assert "random drift" in moving.banner
    send(app, key(pygame.K_PLUS, "+"))
    assert config.load_settings().motion_speed == "fast" and "20 cm/s" in moving.banner
    send(app, key(pygame.K_MINUS, "-"), key(pygame.K_KP_MINUS), key(pygame.K_MINUS, "-"))
    assert config.load_settings().motion_speed == "slow" and c.speed_mm_s == 50.0
    send(app, key(pygame.K_EQUALS, "="))  # the unshifted + key
    assert config.load_settings().motion_speed == "medium"
    before = moving._drawn_pos
    app.frame([])
    after = moving._drawn_pos
    assert math.dist(before, after) < 12  # no leap when the pattern or the speed changes
    pump(app, 0.3)
    assert same_as_a_whole_repaint(app, moving)
    # A still target ignores these keys.
    send(app, key(pygame.K_ESCAPE), key(pygame.K_RETURN))
    still = start(app, pygame.K_s)
    send(app, key(pygame.K_p), key(pygame.K_PLUS, "+"))
    assert still.banner == "" and config.load_settings().motion_pattern == "drift"
    assert config.load_settings().motion_speed == "medium"


def test_a_still_target_is_painted_as_before(screen, apps) -> None:
    app = make_app(screen, apps)
    still = start(app, pygame.K_s)
    c = still.controller
    app.frame([])
    send(app, click(c.centre))
    assert still._base is None and still.flip_rects is None and len(c.history) == 0
    assert c.records[0].shot.mode == "static"
    # The same picture as the old way of painting it: black, target layer, marker, texts.
    expected = pygame.Surface(SIZE)
    still.render(expected)
    assert picture(app.screen) == picture(expected)
    assert still.layer_pos == still._pos_for(c.centre)


def test_frame_time_stays_far_inside_the_budget() -> None:
    path = Path(__file__).with_name("bench_training_frame.py")
    spec = importlib.util.spec_from_file_location("bench_training_frame", path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    theme.reset_fonts()
    result = bench.measure((3840, 2160), "moving", frames=60, shots=6)
    theme.reset_fonts()
    # 16.7 ms is the budget at 60 frames a second; measured about 2.5 and 4 ms.
    assert result["moving"]["median_ms"] < 10.0, result
    assert result["shot"]["median_ms"] < 12.0, result
    assert result["moving"]["repainted_px"] < 0.5 * 3840 * 2160


# ---------------------------------------------------------------- jump, with the mouse


def test_the_target_jumps_after_a_shot_and_the_marks_go_with_it(screen, apps) -> None:
    app = make_app(screen, apps)
    jump = start(app, pygame.K_j)
    c = jump.controller
    app.frame([])
    app.frame([])
    assert jump.flip_rects == []  # between jumps nothing is repainted
    send(app, click((c.centre[0] + 20, c.centre[1])))
    assert c.jump_due is not None and c.spot == c.centre
    assert pump(app, 0.4) and c.jumps == 0  # the result stays on the old spot for the hold time
    assert pump(app, 2.0, until=lambda: c.jumps == 1)
    app.frame([])
    spot = c.history.latest()
    assert math.dist(spot, c.spot) <= 1.0 and math.dist(spot, c.centre) > 100
    assert c.history.at(app.now() - 2.0) == c.centre  # the history remembers the old spot
    mark = c.marker_xy(c.records[0], spot)
    assert mark == pytest.approx((spot[0] + 20, spot[1]))
    assert same_as_a_whole_repaint(app, jump)
    send(app, click(spot))
    assert c.records[1].shot.score.zone == "X"
    assert (c.records[1].shot.target_x, c.records[1].shot.target_y) == spot
    assert pump(app, 2.0, until=lambda: c.jumps == 2)
    send(app, key(pygame.K_p))  # no pattern or speed in jump mode
    assert jump.banner == ""
    send(app, key(pygame.K_ESCAPE))
    assert app.store.get_session(c.session_id).summary.mode == "jump"


def test_the_hit_counter_is_shown_on_the_target_and_is_not_red(screen, apps) -> None:
    app = make_app(screen, apps, jump_after_hits=3)
    jump = start(app, pygame.K_j)
    c = jump.controller
    app.frame([])
    assert c.jump_counter == "0/3" and jump_rule_text(3) == "jump: after 3 hits on the spot"
    assert jump_rule_text(0).startswith("jump: after every shot") and "1 hit " in jump_rule_text(1)
    corner = jump._drawn_rects[0].topleft
    box = pygame.Rect(corner[0] + 4, corner[1] + 4, 60, 30)
    pixels = [app.screen.get_at((x, y))[:3] for x in range(box.left, box.right)
              for y in range(box.top, box.bottom)]  # fmt: skip
    assert any(g > 150 and b > 150 and r < 60 for r, g, b in pixels)  # cyan digits
    assert not any(r > 120 and r > 1.3 * max(g, b) for r, g, b in pixels)  # nothing red
    send(app, click(c.centre), click((5, 5)), click(c.centre))
    assert c.jump_counter == "2/3" and c.jump_due is None
    assert same_as_a_whole_repaint(app, jump)
    send(app, click(c.centre))
    assert pump(app, 2.0, until=lambda: c.jumps == 1)
    assert c.jump_counter == "0/3"


# ---------------------------------------------------------------- the whole chain, fake camera


def test_moving_session_on_the_fake_camera(screen, apps) -> None:
    app = make_app(screen, apps, CAMERA_FAKE)
    moving = start(app, pygame.K_m)
    c = moving.controller
    assert c.mode == MODE_CAMERA and c.test_camera and c.scoring_delay_s == FAKE_CAMERA_DELAY_S
    assert moving.settling and c.motion_paused
    pump(app, 0.2)
    assert c.target_centre_at(app.now()) == c.centre  # it waits at the centre while settling
    assert pump(app, 6.0, until=lambda: not moving.settling)
    setup = moving.exposure_result
    assert setup.locked_on_reference and setup.reached and setup.after is not None
    assert pump(app, 1.0, until=lambda: not c.motion_paused)
    with app.pipeline._lock:
        app.pipeline.detector.reset_counters()
    pump(app, 2.5)  # the target sweeps: the detector must not take it for shots
    assert c.records == []
    snap = app.pipeline.snapshot()
    assert snap["counters"]["detections"] == 0 and snap["counters"]["global_changes"] == 0
    assert snap["scene_px"] >= 0 and app.pipeline.command_error == ""
    assert abs(c.history.latest()[0] - c.centre[0]) > 30
    # The click is the "laser": at the middle of the target as it is on the screen now.
    aim = c.history.latest()
    send(app, click(aim))
    assert pump(app, 4.0, until=lambda: len(c.records) == 1)
    shot = c.records[0].shot
    assert shot.source == "sim" and shot.mode == "moving" and shot.speed_mm_s == 100.0
    off_mm = math.dist((shot.screen_x, shot.screen_y), (shot.target_x, shot.target_y)) / (
        c.display.px_per_mm
    )
    assert off_mm < 6.0, off_mm  # one camera frame of travel at 10 cm/s is 3.3 mm
    assert math.dist((shot.screen_x, shot.screen_y), aim) < 8  # the flash itself: where clicked
    # A simulated flash on the dark screen above the target.
    pump(app, 0.5)
    send(app, click((c.history.latest()[0], 25.0), button=3))
    assert pump(app, 4.0, until=lambda: len(c.records) == 2)
    assert c.records[1].sim_error_px < 8 and c.sim_missed == 0
    assert not c.records[1].shot.score.hit
    # Recalibration: the target waits, then carries on from where it was.
    pump(app, 0.4)
    send(app, key(pygame.K_c))
    calibrate = app.top
    assert isinstance(calibrate, CalibrateScreen) and c.motion_paused
    held = c.target_centre_at(app.now())
    assert pump(app, 10.0, until=lambda: calibrate.state == "result")
    assert calibrate.result is not None and calibrate.result.ok, calibrate.message
    send(app, key(pygame.K_RETURN))
    assert app.top is moving and moving.settling and c.motion_paused
    assert c.target_centre_at(app.now()) == held
    assert pump(app, 6.0, until=lambda: not moving.settling)
    assert pump(app, 1.0, until=lambda: not c.motion_paused)
    pump(app, 1.0)
    assert len(c.records) == 2  # nothing in all of that was taken for a shot
    assert same_as_a_whole_repaint(app, moving)
    send(app, key(pygame.K_ESCAPE))
    saved = app.store.get_session(c.session_id)
    assert [s.mode for s in saved.shots] == ["moving", "moving"]


def test_jump_session_on_the_fake_camera(screen, apps) -> None:
    app = make_app(screen, apps, CAMERA_FAKE)
    jump = start(app, pygame.K_j)
    c = jump.controller
    assert pump(app, 6.0, until=lambda: not jump.settling)
    assert pump(app, 1.0, until=lambda: not c.motion_paused)
    pump(app, 0.5)
    with app.pipeline._lock:
        app.pipeline.detector.reset_counters()
    send(app, click(c.centre))
    assert pump(app, 4.0, until=lambda: len(c.records) == 1)
    assert c.records[0].shot.score.zone == "X" and c.records[0].shot.mode == "jump"
    assert pump(app, 3.0, until=lambda: c.jumps == 1)
    pump(app, 0.1)  # about three camera frames after the jump
    spot = c.history.latest()
    assert math.dist(spot, c.centre) > 100
    send(app, click(spot))
    assert pump(app, 4.0, until=lambda: len(c.records) == 2), app.pipeline.snapshot()
    second = c.records[1].shot
    assert (second.target_x, second.target_y) == spot and second.score.zone == "X"
    assert pump(app, 3.0, until=lambda: c.jumps == 2)
    pump(app, 1.0)
    assert len(c.records) == 2  # the jumps themselves were not taken for shots
    assert app.pipeline.snapshot()["counters"]["global_changes"] == 0


def test_losing_the_camera_holds_the_target_until_the_mouse_takes_over(screen, apps) -> None:
    Calibration(np.diag([10.0, 10.0, 1.0]), SIZE, (128, 72), 1.0).save(
        config.calibration_path("monitor")
    )
    frame = np.full((72, 128, 3), 30, np.uint8)
    opener = lambda s: FakeCamera([frame] * 150, realtime=True)  # noqa: E731
    app = make_app(screen, apps, CAMERA_REAL, camera_opener=opener, lock_exposure=False)
    moving = start(app, pygame.K_m)
    c = moving.controller
    assert pump(app, 8.0, until=lambda: bool(moving.camera_lost))
    assert c.motion_paused
    held = c.target_centre_at(app.now())
    pump(app, 0.3)
    assert c.target_centre_at(app.now()) == held
    send(app, key(pygame.K_m))
    pump(app, 0.3)
    assert not c.motion_paused and c.mode == MODE_MOUSE
    assert c.target_centre_at(app.now()) != held
    assert training.PARTIAL_FLIP is True
