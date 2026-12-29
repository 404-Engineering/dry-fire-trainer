"""The app when the TV turns off, the input is switched or the Mac sleeps (dummy driver).

The list of screens, the window opener and the wall clock are fakes; the rest
is the real app.
"""

from __future__ import annotations

import time

import numpy as np
import pygame
import pytest

from dryfire import config
from dryfire.app import CAMERA_FAKE, CAMERA_NONE, CAMERA_REAL, App, AppOptions
from dryfire.calibration import Calibration
from dryfire.camera import FakeCamera
from dryfire.history import HistoryStore
from dryfire.types import Settings
from dryfire.ui.pipeline import PipelineEvent
from dryfire.ui.screens import MenuScreen, Screen, SummaryScreen
from dryfire.ui.training import LOST_TITLE, PAUSE_BACK, PAUSE_LOST, RESUME_TITLE, TrainingScreen

SIZE = (1280, 720)
CENTRE = (640, 360)


def key(k: int) -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN, key=k, unicode="", mod=0)


def click(pos: tuple[int, int], button: int = 1) -> pygame.event.Event:
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=button)


class Screens:
    """The connected screens, as the fake ``get_desktop_sizes`` gives them."""

    def __init__(self) -> None:
        self.sizes = [SIZE]

    def __call__(self):
        return list(self.sizes)


class Opener:
    """Stands in for ``pacing.open_display``: counts calls, may fail or give another size."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.fail = 0
        self.size = SIZE

    def __call__(self, size, fullscreen, index):
        self.calls.append((tuple(size), fullscreen, index))
        if self.fail:
            self.fail -= 1
            raise pygame.error("No video mode")
        return pygame.display.set_mode(self.size), {"driver": "dummy"}


class Wall:
    """A wall clock that can jump forward, as it does across a sleep."""

    def __init__(self) -> None:
        self.offset = 0.0

    def __call__(self) -> float:
        return time.time() + self.offset


@pytest.fixture
def screen():
    pygame.display.init()
    pygame.font.init()
    surface = pygame.display.set_mode(SIZE)
    yield surface
    pygame.display.quit()


@pytest.fixture
def rig(screen):
    made: list[App] = []
    screens, opener, wall = Screens(), Opener(), Wall()

    def make(mode=CAMERA_NONE, settings=None, **kw) -> App:
        options = AppOptions(
            camera_mode=mode, fullscreen=False, display_sizes=(SIZE,),
            watch_displays=True, display_index=0,
        )  # fmt: skip
        app = App(
            screen, settings or Settings(safety_acknowledged=True), HistoryStore(), options,
            display_lister=screens, window_opener=opener, wall_clock=wall, **kw,
        )  # fmt: skip
        made.append(app)
        return app

    yield make, screens, opener, wall
    for app in made:
        app.shutdown()
        if app.store is not None:
            app.store.close()


def pump(app: App, seconds: float, until=None) -> bool:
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


def start_mouse_session(app: App) -> TrainingScreen:
    send(app, key(pygame.K_t), key(pygame.K_RETURN))
    training = app.top
    assert isinstance(training, TrainingScreen)
    return training


def wait_for_space(app: App, training: TrainingScreen) -> None:
    assert training.paused == PAUSE_BACK
    pump(app, 0.6)  # Space is taken only after a moment


def test_the_watch_is_off_unless_asked_for(screen) -> None:
    app = App(screen, Settings(safety_acknowledged=True), None, AppOptions(camera_mode=CAMERA_NONE))
    try:
        assert app.watch is None
    finally:
        app.shutdown()


def test_one_screen_that_stays_changes_nothing(rig) -> None:
    make, screens, opener, wall = rig
    app = make()
    training = start_mouse_session(app)
    send(app, click(CENTRE))
    pump(app, 1.2)
    send(app, click((700, 360)))
    assert training.paused == "" and opener.calls == []
    assert len(training.controller.records) == 2
    assert not app.watch.lost


def test_tv_off_pauses_the_session_and_on_again_waits_for_space(rig) -> None:
    make, screens, opener, wall = rig
    app = make()
    training = start_mouse_session(app)
    send(app, click(CENTRE))
    c = training.controller
    screens.sizes = []  # the TV is off: macOS drops it
    assert pump(app, 2.0, until=lambda: training.paused == PAUSE_LOST)
    assert "1280x720" in training.pause_reason and not training.wants_smooth_frames
    send(app, click(CENTRE), click(CENTRE, button=3), key(pygame.K_f), key(pygame.K_SPACE))
    assert len(c.records) == 1 and training.paused == PAUSE_LOST  # nothing counts
    assert opener.calls == []
    screens.sizes = [SIZE]
    assert pump(app, 2.0, until=lambda: training.paused == PAUSE_BACK)
    assert len(opener.calls) == 1 and opener.calls[0][2] == 0  # opened again on screen 0
    send(app, key(pygame.K_SPACE))  # too soon after it came back: not taken
    assert training.paused == PAUSE_BACK
    wait_for_space(app, training)
    send(app, key(pygame.K_SPACE))
    assert training.paused == "" and c.string == 1  # Space resumed, it did not start a string
    send(app, click(CENTRE))
    assert len(c.records) == 2
    send(app, key(pygame.K_ESCAPE))
    assert isinstance(app.top, SummaryScreen)
    assert app.store.get_session(c.session_id).summary.shots == 2


def test_the_pause_picture_says_what_to_do(rig) -> None:
    make, screens, opener, wall = rig
    app = make()
    training = start_mouse_session(app)
    shown: list[str] = []
    from dryfire.ui import theme

    real_text = theme.text

    def spy(surface, message, *args, **kw):
        shown.append(message)
        return real_text(surface, message, *args, **kw)

    theme.text = spy
    try:
        screens.sizes = []
        assert pump(app, 2.0, until=lambda: training.paused == PAUSE_LOST)
        pump(app, 0.05)
        assert LOST_TITLE in shown
        shown.clear()
        screens.sizes = [SIZE]
        assert pump(app, 2.0, until=lambda: training.paused == PAUSE_BACK)
        pump(app, 0.05)
        assert RESUME_TITLE in shown
        assert RESUME_TITLE == "Screen came back - press SPACE to resume"
    finally:
        theme.text = real_text


def test_sleep_and_wake_pauses_without_opening_the_window_again(rig) -> None:
    make, screens, opener, wall = rig
    app = make()
    training = start_mouse_session(app)
    send(app, click(CENTRE))
    wall.offset += 600.0  # ten minutes asleep; time.monotonic() did not count them
    send(app, click(CENTRE))  # the first frame after waking: the click is not counted
    assert training.paused == PAUSE_BACK and "asleep" in training.pause_reason
    assert len(training.controller.records) == 1 and opener.calls == []
    send(app, key(pygame.K_ESCAPE))  # Esc ends the session while paused, shots saved
    assert isinstance(app.top, SummaryScreen)
    saved = app.store.get_session(training.controller.session_id)
    assert saved.summary.shots == 1


def test_the_menu_only_gets_its_window_back(rig) -> None:
    make, screens, opener, wall = rig
    app = make()
    assert isinstance(app.top, MenuScreen)
    screens.sizes = []
    pump(app, 0.7)
    assert app.watch.lost and app.running
    screens.sizes = [SIZE]
    assert pump(app, 1.0, until=lambda: not app.watch.lost)
    assert len(opener.calls) == 1 and isinstance(app.top, MenuScreen) and len(app.stack) == 1
    wall.offset += 100.0
    pump(app, 0.1)
    assert isinstance(app.top, MenuScreen) and len(opener.calls) == 1


def test_first_run_safety_check_stays_after_the_screen_comes_back(rig) -> None:
    make, screens, opener, wall = rig
    app = make(settings=Settings())
    screens.sizes = []
    pump(app, 0.7)
    screens.sizes = [SIZE]
    assert pump(app, 1.0, until=lambda: not app.watch.lost)
    from dryfire.ui.screens import SafetyScreen

    assert isinstance(app.top, SafetyScreen) and len(app.stack) == 2


def test_a_window_that_cannot_be_opened_again_is_retried_and_the_app_stays_alive(rig) -> None:
    make, screens, opener, wall = rig
    app = make()
    training = start_mouse_session(app)
    opener.fail = 2
    screens.sizes = []
    assert pump(app, 2.0, until=lambda: training.paused == PAUSE_LOST)
    screens.sizes = [SIZE]
    assert pump(app, 4.0, until=lambda: training.paused == PAUSE_BACK)
    assert len(opener.calls) == 3 and app.running  # two failures, then it worked


def test_a_window_that_cannot_be_shown_counts_as_the_screen_lost(rig) -> None:
    make, screens, opener, wall = rig
    app = make()
    training = start_mouse_session(app)
    real_flip = app._flip
    fails = {"left": 1}

    def flip(rects=None):
        if fails["left"]:
            fails["left"] -= 1
            raise pygame.error("display Surface quit")
        real_flip(rects)

    app._flip = flip
    send(app, click(CENTRE))  # the frame whose flip fails: the shot was already counted
    assert app.watch is not None
    assert pump(app, 2.0, until=lambda: training.paused == PAUSE_BACK)
    assert len(opener.calls) == 1 and app.running


def test_the_screen_back_at_another_size_ends_the_session_saved(rig) -> None:
    make, screens, opener, wall = rig
    app = make()
    training = start_mouse_session(app)
    send(app, click(CENTRE))
    session_id = training.controller.session_id
    screens.sizes = []
    assert pump(app, 2.0, until=lambda: training.paused == PAUSE_LOST)
    opener.size = (1024, 600)
    screens.sizes = [(1024, 600)]  # the list itself reports the new size, as macOS does
    assert pump(app, 2.0, until=lambda: isinstance(app.top, MenuScreen))
    assert app.size == (1024, 600) and "1024x600" in app.options.screen_note
    assert app.watch.target_size == (1024, 600)
    assert "ended" in app.options.screen_note
    assert app.store.get_session(session_id).summary.shots == 1
    listed = [s for s in app.store.list_sessions(include_test=True) if s.id == session_id]
    assert listed and listed[0].finished
    pump(app, 0.1)  # the menu draws at the new size without trouble
    pump(app, 1.2)  # and the watch does not report the screen lost again
    assert not app.watch.lost and len(opener.calls) == 1


def test_any_error_from_reopening_the_window_is_survived(rig) -> None:
    make, screens, opener, wall = rig
    app = make()
    training = start_mouse_session(app)
    screens.sizes = []
    assert pump(app, 2.0, until=lambda: training.paused == PAUSE_LOST)
    real_call = Opener.__call__
    left = {"n": 2}

    def odd(self, size, fullscreen, index):
        if left["n"]:
            left["n"] -= 1
            raise RuntimeError("something the window server never said before")
        return real_call(self, size, fullscreen, index)

    Opener.__call__ = odd
    try:
        screens.sizes = [SIZE]
        assert pump(app, 4.0, until=lambda: training.paused == PAUSE_BACK)
    finally:
        Opener.__call__ = real_call
    assert app.running and left["n"] == 0


def test_a_long_frame_of_the_app_own_is_not_a_sleep(rig) -> None:
    make, screens, opener, wall = rig
    app = make()
    clock = {"mono": 1000.0}
    app.now = lambda: clock["mono"]

    class Slow(Screen):
        def handle_event(self, event):
            clock["mono"] += 10.0  # as opening the camera can take (monotonic counts it)
            wall.offset += 10.0

    slow = Slow(app)
    app.push(slow)
    seen: list[str] = []
    slow.display_interrupted = lambda change: seen.append(change.kind)
    app.frame([])
    app.frame([key(pygame.K_x)])
    app.frame([])
    assert seen == []
    wall.offset += 30.0  # only the wall clock moved: the Mac slept
    app.frame([])
    assert seen == ["slept"]


# ---------------------------------------------------------------- camera


def test_camera_events_during_the_pause_are_dropped_and_the_camera_settles_again(rig) -> None:
    make, screens, opener, wall = rig
    app = make(CAMERA_FAKE)
    send(app, key(pygame.K_t), key(pygame.K_RETURN))
    training = app.top
    assert isinstance(training, TrainingScreen)
    c = training.controller
    assert pump(app, 5.0, until=lambda: not training.settling)
    pump(app, 0.5)
    send(app, click(CENTRE))  # the fake "laser"
    assert pump(app, 4.0, until=lambda: len(c.records) == 1)
    pump(app, 0.5)
    send(app, click(CENTRE, button=3))  # a simulated flash is on the screen ...
    pump(app, 0.02)
    wall.offset += 120.0  # ... when the Mac sleeps
    app.frame([])
    assert training.paused == PAUSE_BACK and training.flash_on is None
    assert c.pending_sim == [] and c.sim_missed == 0
    # A shot that the camera delivers late (a frame from before or during the gap).
    app.pipeline.events.put(PipelineEvent("shot", None, CENTRE))
    send(app, click(CENTRE))
    pump(app, 1.0)
    assert len(c.records) == 1 and app.pipeline.events.empty()
    wait_for_space(app, training)
    send(app, key(pygame.K_SPACE))
    assert training.paused == "" and training.settling  # exposure set again, no shots yet
    assert pump(app, 5.0, until=lambda: not training.settling)
    pump(app, 0.6)
    send(app, click((700, 400)))
    assert pump(app, 4.0, until=lambda: len(c.records) == 2)
    assert opener.calls == []


class StoppingCamera(FakeCamera):
    """A camera that stops giving frames (as one may after the Mac slept), without an error."""

    def __init__(self) -> None:
        picture = np.full((72, 128, 3), 30, np.uint8)
        super().__init__(lambda i, t: picture, realtime=True, size=(128, 72))
        self.stopped = False

    def read(self):
        if self.stopped:
            time.sleep(0.2)
            return False, None, time.monotonic()
        return super().read()


def test_a_camera_that_stopped_while_asleep_is_opened_again_on_space(rig, monkeypatch) -> None:
    import dryfire.app as app_module

    monkeypatch.setattr(app_module, "CAMERA_STALE_S", 0.3)
    Calibration(np.diag([10.0, 10.0, 1.0]), SIZE, (128, 72), 1.0).save(
        config.calibration_path("monitor")
    )
    cameras: list[StoppingCamera] = []

    def opener(settings):
        cameras.append(StoppingCamera())
        return cameras[-1]

    make, screens, window, wall = rig
    app = make(CAMERA_REAL, camera_opener=opener)
    send(app, key(pygame.K_t), key(pygame.K_RETURN))
    training = app.top
    assert isinstance(training, TrainingScreen)
    assert pump(app, 8.0, until=lambda: not training.settling)
    first = app.pipeline
    cameras[0].stopped = True
    wall.offset += 300.0
    app.frame([])
    assert training.paused == PAUSE_BACK
    pump(app, 0.6)
    send(app, key(pygame.K_SPACE))
    assert len(cameras) == 2 and app.pipeline is not first  # opened again
    assert training.camera_lost == "" and training.settling
    assert pump(app, 8.0, until=lambda: not training.settling)


def test_a_camera_that_still_runs_is_kept_on_space(rig) -> None:
    Calibration(np.diag([10.0, 10.0, 1.0]), SIZE, (128, 72), 1.0).save(
        config.calibration_path("monitor")
    )
    cameras: list[StoppingCamera] = []

    def opener(settings):
        cameras.append(StoppingCamera())
        return cameras[-1]

    make, screens, window, wall = rig
    app = make(CAMERA_REAL, camera_opener=opener)
    send(app, key(pygame.K_t), key(pygame.K_RETURN))
    training = app.top
    assert pump(app, 8.0, until=lambda: not training.settling)
    wall.offset += 300.0
    app.frame([])
    pump(app, 0.6)
    send(app, key(pygame.K_SPACE))
    assert len(cameras) == 1 and training.settling and training.paused == ""
