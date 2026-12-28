"""Checks of the joins between modules, and the bugs found there.

Each module was written against an agreed interface. These tests go across two or
more modules the way the running app does.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pygame
import pytest

from dryfire import config
from dryfire.app import CAMERA_FAKE, CAMERA_REAL, App, AppOptions
from dryfire.calibration import Calibration
from dryfire.camera import FakeCamera
from dryfire.history import HistoryStore
from dryfire.types import DetectParams, Settings
from dryfire.ui.camera_screens import CameraTestScreen
from dryfire.ui.pipeline import CameraPipeline
from dryfire.ui.session import MODE_CAMERA, SessionController, working_display
from dryfire.ui.training import TrainingScreen

SIZE = (1280, 720)


def key(k: int) -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN, key=k, unicode="", mod=0)


@pytest.fixture
def screen():
    pygame.display.init()
    pygame.font.init()
    surface = pygame.display.set_mode(SIZE)
    yield surface
    pygame.display.quit()


def pump(app: App, seconds: float, until) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.frame([])
        if until():
            return True
        time.sleep(0.005)
    return False


class CountingCamera(FakeCamera):
    """A steady dark picture; counts how often it was closed."""

    def __init__(self, size=(128, 72)) -> None:
        picture = np.full((size[1], size[0], 3), 30, np.uint8)
        super().__init__(lambda i, t: picture, realtime=True, size=size)
        self.closes = 0

    def close(self) -> None:
        self.closes += 1
        super().close()


# ---------------------------------------------------------------- units and time


def test_a_detection_above_the_centre_is_stored_with_positive_y_and_the_flash_time() -> None:
    """Screen px (y down) from the camera -> target mm (y up) in the history file."""
    settings = Settings()
    display, _ = working_display(settings, SIZE, True)
    store = HistoryStore()
    # The session starts at 50.0 on the clock; shot times come from Detection.t.
    c = SessionController(settings, display, SIZE, store, mode=MODE_CAMERA, clock=lambda: 50.0)
    c.start()
    # 30 px right of the centre and 60 px ABOVE it on the screen, flash seen at t = 52.5.
    record = c.camera_hit((640 + 30, 360 - 60), 52.5)
    saved = store.get_session(c.session_id).shots[0]
    assert saved.source == "camera" and saved.t == pytest.approx(2.5)
    assert saved.score.x_mm == pytest.approx(30 / c.scale)
    assert saved.score.y_mm == pytest.approx(+60 / c.scale)  # high shot: positive y
    assert (saved.screen_x, saved.screen_y) == (670.0, 300.0)
    assert record.shot.score == saved.score
    store.close()


def test_drawing_and_scoring_use_the_same_centre_and_scale(screen) -> None:
    """The pixel the target draws as its centre scores as the centre; the ring edge agrees."""
    settings = Settings(safety_acknowledged=True, target_id="circle-150", target_brightness=1.0)
    app = App(screen, settings, HistoryStore(), AppOptions(camera_mode="none"))
    try:
        app.start_training(force_mouse=True)
        app.frame([key(pygame.K_RETURN)])  # the mode choice: Static
        training = app.top
        assert isinstance(training, TrainingScreen)
        app.frame([])
        c = training.controller
        edge = 75.0 * c.scale  # the circle's radius in px
        cx, cy = c.centre
        inside = screen.get_at((int(cx + edge - 3), int(cy)))[:3]
        outside = screen.get_at((int(cx + edge + 3), int(cy)))[:3]
        assert max(inside) > 100 and max(outside) < 30  # drawn edge is where scoring puts it
        assert c.mouse_hit((cx + edge - 3, cy)).shot.score.hit
        hole = c.target.bullet_diameter_mm / 2 * c.scale
        assert not c.mouse_hit((cx + edge + hole + 3, cy)).shot.score.hit
    finally:
        app.shutdown()
        app.store.close()


# ---------------------------------------------------------------- threads and shutdown


def test_capture_thread_failure_is_reported_as_a_lost_camera() -> None:
    """Bug found: an exception in the capture thread killed it silently (status "running")."""
    camera = CountingCamera()
    pipeline = CameraPipeline(camera, DetectParams())

    def broken(frame, t):
        raise RuntimeError("frame of the wrong shape")

    pipeline.detector.process = broken
    pipeline.start()
    deadline = time.monotonic() + 2.0
    while pipeline.status == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert pipeline.status == "lost"
    event = pipeline.events.get_nowait()
    assert event.kind == "lost" and "wrong shape" in event.message
    pipeline.stop()
    assert camera.closes == 1


def test_window_close_in_a_session_ends_it_and_releases_the_camera(screen) -> None:
    Calibration(np.diag([10.0, 10.0, 1.0]), SIZE, (128, 72), 1.0).save(
        config.calibration_path("monitor")
    )
    camera = CountingCamera()
    store = HistoryStore()
    app = App(
        screen, Settings(safety_acknowledged=True), store, AppOptions(camera_mode=CAMERA_REAL),
        camera_opener=lambda s: camera,
    )  # fmt: skip
    script = [[key(pygame.K_t)], [key(pygame.K_RETURN)], [], [pygame.event.Event(pygame.QUIT)], []]
    assert app.run(events=script) == 0
    assert camera.closes == 1 and app.pipeline is None
    sessions = store.list_sessions(include_test=True, include_empty=True)
    assert len(sessions) == 1 and sessions[0].finished
    store.close()


def test_a_crash_in_a_screen_still_releases_the_camera(screen) -> None:
    Calibration(np.diag([10.0, 10.0, 1.0]), SIZE, (128, 72), 1.0).save(
        config.calibration_path("monitor")
    )
    camera = CountingCamera()
    store = HistoryStore()
    app = App(
        screen, Settings(safety_acknowledged=True), store, AppOptions(camera_mode=CAMERA_REAL),
        camera_opener=lambda s: camera,
    )  # fmt: skip

    def events():
        if isinstance(app.top, TrainingScreen):
            raise RuntimeError("boom")
        return [key(pygame.K_t)] if app.pipeline is None else [key(pygame.K_RETURN)]

    with pytest.raises(RuntimeError):
        app.run(events=events)
    assert camera.closes == 1
    assert store.list_sessions(include_test=True, include_empty=True)[0].finished
    store.close()


# ---------------------------------------------------------------- camera test screen


def test_camera_lost_during_exposure_setup_in_camera_test_does_not_get_stuck(screen) -> None:
    """Bug found: losing the camera while key B was working left the screen without keys."""
    app = App(
        screen, Settings(safety_acknowledged=True), HistoryStore(),
        AppOptions(camera_mode=CAMERA_FAKE),
    )  # fmt: skip
    try:
        app.frame([key(pygame.K_v)])
        test = app.top
        assert isinstance(test, CameraTestScreen)
        assert pump(app, 3.0, lambda: app.pipeline.frames > 3)
        app.frame([key(pygame.K_b)])
        assert test.exposure is not None and test.reference_level is not None
        app.pipeline.camera.close()  # the cable comes out
        assert pump(app, 5.0, lambda: bool(test.error))
        assert test.exposure is None and test.reference_level is None
        app.frame([key(pygame.K_r)])  # R opens the camera again and the keys work
        assert test.error == ""
        app.frame([key(pygame.K_b)])
        assert pump(app, 6.0, lambda: test.exposure is None and test.exposure_result is not None)
        assert test.exposure_result.locked_on_reference
        assert config.load_settings().target_brightness == 0.6  # a fake camera saves nothing
    finally:
        app.shutdown()
        app.store.close()


# ---------------------------------------------------------------- safety, privacy, documents


PROJECT = Path(__file__).resolve().parent.parent
SOURCES = sorted((PROJECT / "dryfire").rglob("*.py"))
DOCUMENTS = [PROJECT / "docs" / "user-guide.md", PROJECT / "docs" / "first-cartridge-session.md"]


def test_no_network_code_anywhere() -> None:
    assert len(SOURCES) > 20
    banned = re.compile(
        r"^\s*(?:import|from)\s+(socket|urllib|http|requests|ftplib|smtplib|ssl|aiohttp|"
        r"httpx|websockets?|xmlrpc|subprocess)\b",
        re.MULTILINE,
    )
    for path in SOURCES:
        found = banned.findall(path.read_text(encoding="utf-8"))
        assert not found, f"{path.name} imports {found}"


def test_no_text_anywhere_suggests_live_ammunition() -> None:
    """Every mention of ammunition says there is none; nothing says to load anything."""
    allowed = ("no ammunition", "never suggests live ammunition", "take all of it out")
    for path in [*SOURCES, *DOCUMENTS]:
        text = " ".join(path.read_text(encoding="utf-8").lower().split())
        for match in re.finditer(r"ammunition|ammo\b", text):
            near = text[max(0, match.start() - 40) : match.end() + 60]
            assert any(phrase in near for phrase in allowed), f"{path.name}: ...{near}..."
        for phrase in ("live round", "live fire", "loaded firearm", "load the firearm",
                       "load the pistol", "load the gun", "real ammunition"):  # fmt: skip
            assert phrase not in text.replace("unloaded firearm", ""), f"{path.name}: {phrase}"


def test_documents_carry_the_safety_rules_and_the_silhouette_note() -> None:
    readme, checklist = (" ".join(p.read_text(encoding="utf-8").split()) for p in DOCUMENTS)
    for text in (readme, checklist):
        assert "Unloaded firearm" in text and "No ammunition in the room" in text
    assert "USPSA-style silhouette" in readme
    assert "C and D zone boundaries are approximate" in readme
    assert "IPSC cardboard target" not in readme
    # Keys and settings the documents name exist in the app.
    assert "| B |" in readme and "Press **B**" in checklist
    assert "Set exposure on a grey reference picture" in readme
    assert "Set exposure on a grey reference picture" in checklist
