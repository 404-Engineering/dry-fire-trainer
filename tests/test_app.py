"""The app on SDL's dummy driver: screens, session flow, fall-backs, scripted smoke runs."""

from __future__ import annotations

import time

import numpy as np
import pygame
import pytest

from dryfire import config
from dryfire.app import (
    CAMERA_FAKE,
    CAMERA_NONE,
    CAMERA_REAL,
    App,
    AppOptions,
    choose_display,
    main,
)
from dryfire.calibration import Calibration
from dryfire.camera import CameraError, FakeCamera
from dryfire.history import HistoryStore
from dryfire.types import Settings
from dryfire.ui.camera_screens import CalibrateScreen, CameraTestScreen
from dryfire.ui.screens import (
    ChoiceScreen,
    MenuScreen,
    SafetyScreen,
    SettingsScreen,
    SummaryScreen,
)
from dryfire.ui.session import MODE_CAMERA, MODE_MOUSE
from dryfire.ui.training import TrainingScreen

SIZE = (1280, 720)
CENTRE = (640, 360)


def key(k: int, unicode: str = "") -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN, key=k, unicode=unicode, mod=0)


def click(pos: tuple[int, int], button: int = 1) -> pygame.event.Event:
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=button)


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


def make_app(screen, apps, mode=CAMERA_NONE, settings=None, **kw) -> App:
    settings = settings or Settings(safety_acknowledged=True)
    app = App(screen, settings, HistoryStore(), AppOptions(camera_mode=mode), **kw)
    apps.append(app)
    return app


def pump(app: App, seconds: float, until=None) -> bool:
    """Run frames in real time for up to ``seconds``; stop early when ``until()`` is true."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.frame([])
        if until is not None and until():
            return True
        time.sleep(0.005)
    return until is None


def send(app: App, *events) -> None:
    for event in events:
        app.frame([event])


# ---------------------------------------------------------------- safety screen


def test_safety_screen_blocks_everything_until_acknowledged(screen, apps) -> None:
    app = make_app(screen, apps, settings=Settings())
    assert isinstance(app.top, SafetyScreen)
    send(app, key(pygame.K_t), key(pygame.K_s), key(pygame.K_c), key(pygame.K_h), click(CENTRE))
    assert isinstance(app.top, SafetyScreen) and len(app.stack) == 2
    assert config.load_settings().safety_acknowledged is False
    send(app, key(pygame.K_RETURN))
    assert isinstance(app.top, MenuScreen)
    assert config.load_settings().safety_acknowledged is True
    # The next start goes straight to the menu; the check can be opened again from it.
    again = make_app(screen, apps, settings=config.load_settings())
    assert isinstance(again.top, MenuScreen)
    send(again, key(pygame.K_f))
    assert isinstance(again.top, SafetyScreen)
    send(again, key(pygame.K_ESCAPE))
    assert isinstance(again.top, MenuScreen) and again.running


def test_escape_on_the_first_run_safety_screen_quits_without_acknowledging(screen, apps) -> None:
    app = make_app(screen, apps, settings=Settings())
    send(app, key(pygame.K_ESCAPE))
    assert app.running is False
    assert config.load_settings().safety_acknowledged is False


def test_no_text_suggests_live_ammunition(screen, apps) -> None:
    from dryfire.ui import screens

    text = " ".join((screens.SAFETY_TITLE, *screens.SAFETY_RULES, screens.SAFETY_CONFIRM)).lower()
    for needed in ("unloaded", "chamber", "magazine", "no ammunition in the room", "laser"):
        assert needed in text
    assert "live" not in text


# ---------------------------------------------------------------- mouse session


def test_mouse_session_from_menu_to_summary(screen, apps) -> None:
    app = make_app(screen, apps)
    send(app, key(pygame.K_t), key(pygame.K_RETURN))  # Enter: the mode choice, Static
    training = app.top
    assert isinstance(training, TrainingScreen) and training.controller.mode == MODE_MOUSE
    send(app, click(CENTRE), click((700, 360)))
    c = training.controller
    assert [r.shot.source for r in c.records] == ["mouse", "mouse"]
    assert c.records[0].shot.score.zone == "X"
    assert app.store.get_session(c.session_id).summary.shots == 2  # saved before the end
    send(app, key(pygame.K_f))  # a simulated flash needs the camera
    assert "need the camera" in training.banner and c.sim_drawn == 0
    send(app, key(pygame.K_SPACE), click(CENTRE))
    assert c.string == 2 and c.tally().shots == 1 and c.tally(True).shots == 3
    send(app, key(pygame.K_ESCAPE))
    summary = app.top
    assert isinstance(summary, SummaryScreen)
    assert any("press X" in str(line) for line in summary.notes())
    send(app, key(pygame.K_RETURN))
    assert isinstance(app.top, MenuScreen)
    sessions = app.store.list_sessions(include_test=True)
    assert len(sessions) == 1 and sessions[0].shots == 3 and sessions[0].finished


def test_display_profile_follows_the_real_surface(screen, apps) -> None:
    app = make_app(screen, apps)
    assert (app.display_profile.width_px, app.display_profile.height_px) == SIZE
    saved = config.load_settings().displays["monitor"]
    assert (saved.width_px, saved.height_px, saved.width_mm) == (1280, 720, 597.0)


# ---------------------------------------------------------------- camera fall-backs


def steady_camera(size=(128, 72), frames: int | None = None) -> FakeCamera:
    picture = np.full((size[1], size[0], 3), 30, np.uint8)
    if frames is not None:
        return FakeCamera([picture] * frames, realtime=True)
    return FakeCamera(lambda i, t: picture, realtime=True, size=size)


def test_missing_calibration_blocks_camera_training_with_a_message(screen, apps) -> None:
    app = make_app(screen, apps, CAMERA_REAL, camera_opener=lambda s: steady_camera())
    send(app, key(pygame.K_t))
    choice = app.top
    assert isinstance(choice, ChoiceScreen) and choice.title == "Calibration needed"
    assert "no calibration" in choice.lines[0] and "1280x720" in choice.lines[0]
    assert pygame.K_c in choice.choices and pygame.K_m in choice.choices
    send(app, key(pygame.K_m), key(pygame.K_RETURN))
    assert isinstance(app.top, TrainingScreen) and app.top.controller.mode == MODE_MOUSE


def test_a_calibration_for_another_camera_size_is_refused(screen, apps) -> None:
    Calibration(np.eye(3), SIZE, (640, 360), 1.0).save(config.calibration_path("monitor"))
    app = make_app(screen, apps, CAMERA_REAL, camera_opener=lambda s: steady_camera())
    send(app, key(pygame.K_t))
    assert isinstance(app.top, ChoiceScreen)
    assert "640x360" in app.top.lines[0] and "128x72" in app.top.lines[0]
    assert app.pipeline.calibration is None


def test_missing_camera_says_so_and_offers_the_mouse(screen, apps) -> None:
    def opener(settings):
        raise CameraError(
            'No camera with "HD Pro Webcam C920" in its name. '
            'Cameras found: "MacBook Pro Camera".'
        )

    app = make_app(screen, apps, CAMERA_REAL, camera_opener=opener)
    send(app, key(pygame.K_t))
    choice = app.top
    assert isinstance(choice, ChoiceScreen) and choice.title == "The camera is not available"
    assert '"MacBook Pro Camera"' in choice.lines[0]
    assert "No other camera" in " ".join(choice.lines)
    assert app.pipeline is None
    send(app, key(pygame.K_m), key(pygame.K_RETURN))
    assert isinstance(app.top, TrainingScreen) and app.top.controller.mode == MODE_MOUSE
    # The camera screens say the same instead of crashing.
    send(app, key(pygame.K_ESCAPE), key(pygame.K_RETURN), key(pygame.K_v))
    assert isinstance(app.top, CameraTestScreen) and "MacBook Pro Camera" in app.top.error
    send(app, key(pygame.K_ESCAPE), key(pygame.K_c))
    assert isinstance(app.top, CalibrateScreen) and "MacBook Pro Camera" in app.top.message


def test_no_camera_mode_explains_itself(screen, apps) -> None:
    app = make_app(screen, apps)
    send(app, key(pygame.K_c))
    assert isinstance(app.top, ChoiceScreen) and "--no-camera" in app.top.lines[0]
    send(app, key(pygame.K_ESCAPE), key(pygame.K_v))
    assert isinstance(app.top, ChoiceScreen)


def test_losing_the_camera_mid_session_keeps_the_session(screen, apps) -> None:
    Calibration(np.diag([10.0, 10.0, 1.0]), SIZE, (128, 72), 1.0).save(
        config.calibration_path("monitor")
    )
    app = make_app(
        screen, apps, CAMERA_REAL, camera_opener=lambda s: steady_camera(frames=20)
    )
    send(app, key(pygame.K_t), key(pygame.K_RETURN))  # Enter: the mode choice, Static
    training = app.top
    assert isinstance(training, TrainingScreen) and training.controller.mode == MODE_CAMERA
    send(app, click(CENTRE))  # with a real camera a click is a mouse shot
    assert pump(app, 5.0, until=lambda: bool(training.camera_lost))
    assert "saved" in training.camera_lost
    assert app.top is training and len(training.controller.records) == 1
    send(app, key(pygame.K_m), click(CENTRE))
    c = training.controller
    assert c.mode == MODE_MOUSE and len(c.records) == 2 and training.camera_lost == ""
    send(app, key(pygame.K_ESCAPE))
    assert isinstance(app.top, SummaryScreen)
    assert app.store.get_session(c.session_id).summary.shots == 2


# ---------------------------------------------------------------- fake camera: whole chain


def test_fake_camera_session_scores_through_detection_and_calibration(screen, apps) -> None:
    app = make_app(screen, apps, CAMERA_FAKE)
    # Open the camera first and wait for real frames. The set-up's waits are 0.15 to 0.3 s
    # of wall clock: on a slow CPU (an Intel Mac) the first frame came later than
    # that, so exposure read "unsupported" and nothing was measured. Not a logic fault.
    assert app.ensure_camera() is None
    assert pump(app, 20.0, until=lambda: app.pipeline.frames >= 5)
    send(app, key(pygame.K_t), key(pygame.K_RETURN))  # Enter: the mode choice, Static
    training = app.top
    assert isinstance(training, TrainingScreen) and training.controller.mode == MODE_CAMERA
    c = training.controller
    assert training.settling  # reference field, lock, then the target is measured
    assert pump(app, 5.0, until=lambda: not training.settling)
    setup = training.exposure_result
    assert setup.locked_on_reference and setup.reached
    assert setup.after is not None and setup.after <= 190
    pump(app, 0.5)
    send(app, click(CENTRE))  # the click is the "laser": nothing is scored directly
    assert c.records == []
    assert pump(app, 4.0, until=lambda: len(c.records) == 1)
    first = c.records[0]
    assert first.shot.source == "sim" and first.shot.score.zone == "X"
    assert abs(first.shot.screen_x - 640) < 6 and abs(first.shot.screen_y - 360) < 6

    pump(app, 0.5)  # past the detector's one-shot-per-pull time
    send(app, click((500, 300), button=3))  # a simulated flash at a clicked point
    assert pump(app, 4.0, until=lambda: len(c.records) == 2)
    second = c.records[1]
    assert second.sim_xy == (500.0, 300.0) and second.sim_error_px < 8
    assert c.sim_drawn == 1 and c.sim_missed == 0
    assert training.flash_on is None or pump(app, 1.0, until=lambda: training.flash_on is None)

    # C recalibrates from inside the session, and the session carries on.
    send(app, key(pygame.K_c))
    calibrate = app.top
    assert isinstance(calibrate, CalibrateScreen)
    assert pump(app, 10.0, until=lambda: calibrate.state == "result")
    assert calibrate.result is not None and calibrate.result.ok, calibrate.message
    assert calibrate.result.markers_seen == 15 and calibrate.saved is False
    assert not config.calibration_path("monitor").exists()  # fake runs never save one
    pump(app, 0.1)
    send(app, key(pygame.K_RETURN))
    assert app.top is training and len(c.records) == 2
    assert pump(app, 5.0, until=lambda: not training.settling)
    pump(app, 0.6)
    send(app, click((700, 400)))
    assert pump(app, 4.0, until=lambda: len(c.records) == 3)
    third = c.records[2]
    assert abs(third.shot.screen_x - 700) < 8 and abs(third.shot.screen_y - 400) < 8

    send(app, key(pygame.K_ESCAPE))
    assert isinstance(app.top, SummaryScreen)
    pump(app, 0.05)
    saved = app.store.get_session(c.session_id)
    assert [s.source for s in saved.shots] == ["sim", "sim", "sim"]
    assert app.store.list_sessions() == []  # a fake-camera session is a test session


def test_camera_test_screen_tunes_saves_and_records(screen, apps, data_dir) -> None:
    app = make_app(screen, apps, CAMERA_FAKE)
    send(app, key(pygame.K_v))
    test = app.top
    assert isinstance(test, CameraTestScreen) and test.error == ""
    assert pump(app, 3.0, until=lambda: app.pipeline.frames > 10)
    send(app, key(pygame.K_RIGHT), key(pygame.K_UP))
    loaded = config.load_settings()
    assert loaded.detect.sensitivity == pytest.approx(0.55)
    assert loaded.target_brightness == pytest.approx(0.65)
    assert app.pipeline.detector.params.sensitivity == pytest.approx(0.55)
    send(app, key(pygame.K_s))
    assert len(list((data_dir / "debug").glob("debug-*.png"))) == 1
    send(app, key(pygame.K_r))
    assert app.pipeline.recording
    pump(app, 0.3)
    send(app, key(pygame.K_r))
    clips = list((data_dir / "clips").glob("clip-*.avi"))
    assert len(clips) == 1 and clips[0].with_suffix(".json").exists()
    assert "Saved" in test.message
    send(app, key(pygame.K_l))
    pump(app, 0.2)
    assert app.pipeline.controls == {"exposure": "locked", "focus": "locked"}
    send(app, key(pygame.K_v))
    assert test.view == "target"
    pump(app, 0.8)
    send(app, click((400, 200)))
    assert pump(app, 4.0, until=lambda: test.sim_seen == 1)
    assert test.detections[-1][3] < 8  # sim error in px
    assert test.detections[-1][4].frames >= 1  # the detector's record comes along
    send(app, key(pygame.K_v), key(pygame.K_x))
    pump(app, 0.2)
    send(app, key(pygame.K_ESCAPE))
    assert isinstance(app.top, MenuScreen)


# ---------------------------------------------------------------- settings, history, menu


def test_settings_screen_edits_are_saved(screen, apps) -> None:
    app = make_app(screen, apps, camera_lister=lambda: ["HD Pro Webcam C920", "Other"])
    send(app, key(pygame.K_s))
    settings = app.top
    assert isinstance(settings, SettingsScreen)
    send(app, key(pygame.K_DOWN), key(pygame.K_RIGHT))
    assert config.load_settings().simulated_range_m == 7.5
    send(app, key(pygame.K_RETURN), key(pygame.K_1, "1"), key(pygame.K_2, "2"))
    assert settings.typing == "12"
    send(app, key(pygame.K_RETURN))
    assert settings.typing is None and config.load_settings().simulated_range_m == 12.0
    send(app, key(pygame.K_RETURN), key(pygame.K_x, "x"), key(pygame.K_RETURN))
    assert "number" in settings.message and settings.typing == "x"
    send(app, key(pygame.K_ESCAPE), key(pygame.K_n), key(pygame.K_t, "t"), key(pygame.K_v, "v"))
    send(app, key(pygame.K_RETURN))
    assert config.load_settings().active_display == "tv" and app.display_profile.name == "tv"
    for _ in range(3):
        app.frame([])
    send(app, key(pygame.K_ESCAPE))
    assert isinstance(app.top, MenuScreen)
    assert any("12 m" in line for line in app.status_lines())


def test_menu_keys_mouse_and_status(screen, apps) -> None:
    app = make_app(screen, apps)
    menu = app.top
    app.frame([])
    send(app, key(pygame.K_DOWN), key(pygame.K_DOWN), key(pygame.K_UP))
    assert menu.selected == 1
    send(app, click(menu._rects[4].center))
    assert isinstance(app.top, SettingsScreen)
    send(app, key(pygame.K_ESCAPE), key(pygame.K_ESCAPE))
    assert app.running and menu.selected == len(menu.items) - 1  # Esc only moves to Quit
    send(app, key(pygame.K_RETURN))
    assert app.running is False


def test_history_opens_from_the_menu_in_a_scripted_run(screen, apps) -> None:
    app = make_app(screen, apps)
    script = [[key(pygame.K_h)], [], [key(pygame.K_ESCAPE)], [], [key(pygame.K_q)], []]
    assert app.run(events=script) == 0
    assert app.running is False and app.stack == []


def test_quit_event_ends_the_session_cleanly(screen, apps) -> None:
    app = make_app(screen, apps)
    start = [[key(pygame.K_t)], [key(pygame.K_RETURN)]]
    script = [*start, [click(CENTRE)], [pygame.event.Event(pygame.QUIT)], []]
    assert app.run(events=script) == 0
    sessions = app.store.list_sessions(include_test=True)
    assert len(sessions) == 1 and sessions[0].finished and sessions[0].shots == 1


# ---------------------------------------------------------------- command line


def test_choose_display() -> None:
    sizes = [(1800, 1130), (3840, 2160)]
    assert choose_display(None, -1, sizes) == 1  # the largest
    assert choose_display(None, 0, sizes) == 0  # the remembered one
    assert choose_display(None, 5, sizes) == 1  # remembered one is gone
    assert choose_display(0, 1, sizes) == 0  # asked for on the command line
    with pytest.raises(ValueError, match="no display 2"):
        choose_display(2, -1, sizes)


def test_main_smoke_windowed_no_camera() -> None:
    script = [
        [key(pygame.K_RETURN)],  # safety check
        [key(pygame.K_t)],
        [key(pygame.K_RETURN)],  # the mode choice: Static
        [click(CENTRE)],
        [click((660, 380))],
        [key(pygame.K_ESCAPE)],  # summary
        [],
        [key(pygame.K_RETURN)],  # menu
        [key(pygame.K_s)],
        [],
        [key(pygame.K_ESCAPE)],
        [key(pygame.K_q)],
    ]
    assert main(["--windowed", "--no-camera"], events=script, max_frames=50) == 0
    assert config.load_settings().safety_acknowledged is True
    with HistoryStore() as store:
        sessions = store.list_sessions(include_test=True)
        assert len(sessions) == 1 and sessions[0].shots == 2


def test_main_full_screen_fake_camera_stops_at_the_frame_limit() -> None:
    config.save_settings(Settings(safety_acknowledged=True))
    assert main(["--fake-camera", "--display", "0"], events=lambda: [], max_frames=5) == 0
    assert config.load_settings().display_index == 0


def test_main_refuses_a_display_that_does_not_exist(capsys) -> None:
    assert main(["--display", "7", "--no-camera"], events=[], max_frames=1) == 2
    assert "no display 7" in capsys.readouterr().err
