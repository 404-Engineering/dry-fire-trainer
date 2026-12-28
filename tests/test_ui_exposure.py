"""Exposure set-up: reference lock and the dimming loop, against a simulated camera response.

``ResponsiveCamera`` is a small model of a webcam looking at the screen: what it
sees is the picture that was last "drawn" times an exposure gain. On auto the
gain follows the picture (a dark picture is brightened), locked it stays.
"""

from __future__ import annotations

import time

import numpy as np
import pygame
import pytest

from dryfire import config
from dryfire.app import CAMERA_REAL, App, AppOptions
from dryfire.calibration import Calibration
from dryfire.history import HistoryStore
from dryfire.types import DetectParams, Settings
from dryfire.ui import selftest
from dryfire.ui.exposure import (
    BRIGHT_AIM_HIGH,
    BRIGHT_WARNING,
    BRIGHTNESS_FLOOR,
    MAX_SENSITIVITY_ROUNDS,
    PICTURE_REFERENCE,
    REFERENCE_FLOOR,
    ExposureSetup,
    next_brightness,
    reference_level,
)
from dryfire.ui.pipeline import CameraPipeline, make_fake_camera
from dryfire.ui.training import TrainingScreen

CAM = (320, 180)
PAPER = (120, 50, 80, 80)  # x, y, w, h of the target's white paper, screen px = camera px here


class ResponsiveCamera:
    """A camera whose picture depends on what is drawn and on its exposure."""

    def __init__(
        self,
        ae_level: float = 200.0,
        gain_range: tuple[float, float] = (0.25, 4.0),
        can_lock: bool = True,
        paper: tuple[int, int, int, int] = PAPER,
        realtime: bool = False,
    ) -> None:
        self.size = CAM
        self.name = "responsive"
        self.ae_level = ae_level  # auto exposure brings the mean of the screen to this
        self.gain_range = gain_range
        self.can_lock = can_lock
        self.paper = paper
        self.realtime = realtime
        self.mode = "auto"
        self.gain = 1.0
        self.scene = np.zeros((CAM[1], CAM[0]), np.float32)
        self.shown: list[tuple[str, float]] = []
        self.t = 100.0
        self.closed = False

    def draw(self, picture: str, level: float) -> None:
        """The screen now shows the reference field, or the target at ``level``."""
        self.shown.append((picture, level))
        scene = np.zeros((CAM[1], CAM[0]), np.float32)
        if picture == PICTURE_REFERENCE:
            scene[:] = 255.0 * level
        else:
            x, y, w, h = self.paper
            scene[y : y + h, x : x + w] = 255.0 * level
        self.scene = scene

    def set_controls(self, controls) -> dict[str, str]:
        result = {}
        for name, value in controls.items():
            if value == "locked" and not self.can_lock:
                result[name] = "unsupported"
                continue
            result[name] = value
            if name == "exposure":
                self.mode = value
        return result

    def read(self):
        if self.realtime:
            time.sleep(0.01)
            self.t = time.monotonic()
        else:
            self.t += 1 / 30
        if self.mode == "auto":
            mean = max(1.0, float(self.scene.mean()))
            self.gain = float(np.clip(self.ae_level / mean, *self.gain_range))
        grey = np.clip(self.scene * self.gain, 0, 255).astype(np.uint8)
        return not self.closed, np.dstack([grey, grey, grey]), self.t

    def close(self) -> None:
        self.closed = True


def identity_calibration() -> Calibration:
    return Calibration(np.eye(3), CAM, CAM, 0.0)


def run_setup(camera: ResponsiveCamera, brightness: float = 0.6, **kw):
    """Run an ExposureSetup to the end on a fake clock; return (result, setup)."""
    pipeline = CameraPipeline(camera, DetectParams(), identity_calibration())
    setup = ExposureSetup(pipeline, brightness, show=camera.draw, region=PAPER, fast=True, **kw)
    now = 0.0
    setup.start(now)
    for _ in range(400):
        pipeline.step()
        pipeline.step()
        now += 0.05
        setup.update(now)
        if setup.done:
            return setup.result, setup
    raise AssertionError("the exposure set-up did not finish")


# ---------------------------------------------------------------- the two levers


def test_reference_lock_alone_brings_the_paper_into_the_band() -> None:
    camera = ResponsiveCamera(ae_level=200.0)
    result, _ = run_setup(camera)
    # Shown: grey field first (brighter than the target), then the target as asked.
    assert camera.shown[0] == (PICTURE_REFERENCE, pytest.approx(0.72))
    assert camera.shown[1:] == [("training", 0.6)]
    assert result.used_reference and result.locked_on_reference and camera.mode == "locked"
    assert result.reference_reading == pytest.approx(200, abs=2)
    assert result.steps == 0 and result.brightness_used == 0.6
    assert 150 <= result.before <= BRIGHT_AIM_HIGH and result.after == result.before
    assert result.reached and result.warning is None


def test_without_the_reference_a_dark_picture_clips_the_paper() -> None:
    """What the live self-test showed: exposure settled on the black picture, paper at 255."""
    camera = ResponsiveCamera(ae_level=200.0)
    result, _ = run_setup(camera, use_reference=False)
    assert not result.used_reference and not result.locked_on_reference
    assert result.exposure == "locked" and result.before == 255
    # Locked on the long exposure, dimming to the floor is not enough.
    assert result.brightness_used == BRIGHTNESS_FLOOR and not result.reached
    assert result.warning == BRIGHT_WARNING


def test_dimming_loop_steps_down_until_under_the_limit() -> None:
    # This camera exposes the reference field brighter, so the paper starts over the limit.
    camera = ResponsiveCamera(ae_level=245.0)
    result, _ = run_setup(camera)
    assert BRIGHT_AIM_HIGH < result.before < 250
    assert result.steps == 1 and result.reached
    assert BRIGHTNESS_FLOOR <= result.brightness_used < 0.6
    assert 150 <= result.after <= BRIGHT_AIM_HIGH
    assert camera.shown[-1] == ("training", result.brightness_used)


def test_dimming_loop_from_a_clipped_start_takes_fixed_steps_first() -> None:
    camera = ResponsiveCamera(ae_level=255.0, gain_range=(2.0, 4.0))  # cannot expose short
    result, _ = run_setup(camera)
    assert result.before == 255 and result.reached
    assert result.steps >= 3
    levels = [level for picture, level in camera.shown if picture == "training"]
    assert levels[:3] == [0.6, 0.5, 0.4] and levels == sorted(levels, reverse=True)
    assert result.after <= BRIGHT_AIM_HIGH and result.brightness_used == levels[-1]


def test_cannot_reach_the_limit_stops_at_the_floor_with_the_plain_warning() -> None:
    camera = ResponsiveCamera(ae_level=255.0, gain_range=(3.0, 4.0))
    result, _ = run_setup(camera)
    assert result.brightness_used == BRIGHTNESS_FLOOR
    assert result.after > BRIGHT_AIM_HIGH and not result.reached
    assert result.warning == BRIGHT_WARNING
    text = "\n".join(result.lines())
    assert "WARNING" in text and "before 255" in text and "0.30" in text


def test_a_camera_that_cannot_lock_is_reported_and_still_measured() -> None:
    camera = ResponsiveCamera(can_lock=False)
    result, _ = run_setup(camera)
    assert result.exposure == "unsupported" and not result.locked_on_reference
    # Back on auto with the dark picture the paper clips, and no dimming can help.
    assert not result.reached
    assert "taken on the reference picture: NO" in "\n".join(result.lines())


def test_lock_setting_off_only_measures_and_dims() -> None:
    camera = ResponsiveCamera()
    result, _ = run_setup(camera, lock=False)
    assert camera.mode == "auto" and result.exposure == "auto" and not result.used_reference
    assert all(picture == "training" for picture, _ in camera.shown)


def test_reading_too_low_is_corrected_with_a_darker_reference_field() -> None:
    # Target 0.3 read through a field at 0.36: 144 * 0.3 / 0.36 = 120, under the band of 150.
    camera = ResponsiveCamera(ae_level=144.0)
    result, _ = run_setup(camera, brightness=0.3)
    assert result.before == pytest.approx(120, abs=2)
    assert result.sensitivity_rounds == 1 and result.sensitivity_stop == "in band"
    assert result.reference_level_first == pytest.approx(0.36)
    assert result.reference_level < 0.36 and result.reference_level == camera.shown[-2][1]
    assert 150 <= result.after <= BRIGHT_AIM_HIGH and not result.too_dim
    assert result.steps == 0 and result.brightness_used == 0.3 and result.reached
    assert result.locked_on_reference and camera.mode == "locked"
    pictures = [picture for picture, _ in camera.shown]
    assert pictures == [PICTURE_REFERENCE, "training", PICTURE_REFERENCE, "training"]
    text = "\n".join(result.lines())
    assert "more sensitive: 1 darker reference" in text and "WARNING" not in text
    data = result.to_dict()
    assert data["sensitivity_rounds"] == 1 and data["too_dim"] is False
    import json

    json.dumps(data)


def test_reference_field_may_go_below_the_target_floor() -> None:
    camera = ResponsiveCamera(ae_level=100.0)  # reads 100 * 0.3 / 0.36 = 83
    result, _ = run_setup(camera, brightness=0.3)
    assert result.reference_level < BRIGHTNESS_FLOOR
    assert result.reference_level >= REFERENCE_FLOOR


def test_sensitivity_ceiling_stops_the_loop() -> None:
    # Gain cannot exceed 1.5, so no darker field helps: 255 * 0.3 * 1.5 = 115 whatever the field.
    camera = ResponsiveCamera(ae_level=140.0, gain_range=(0.25, 1.5))
    result, _ = run_setup(camera, brightness=0.3)
    assert result.sensitivity_stop == "ceiling" and result.sensitivity_rounds == 1
    # One darker field was tried and did not lift the reading: that is how the ceiling is known.
    assert result.too_dim and result.after == pytest.approx(115, abs=2)
    assert result.reached  # not over the limit: the bright warning stays off
    text = "\n".join(result.lines())
    assert "auto exposure is at its limit" in text and "still reads under 150" in text


def test_sensitivity_rounds_are_capped() -> None:
    # Reads 50 at 0.36; each darker field lifts it, but the field floor of 0.1 caps the gain.
    camera = ResponsiveCamera(ae_level=60.0)
    result, _ = run_setup(camera, brightness=0.3)
    assert result.sensitivity_rounds <= MAX_SENSITIVITY_ROUNDS
    assert result.reference_level >= REFERENCE_FLOOR
    assert result.sensitivity_stop in ("limit", "in band", "ceiling")


def test_reading_too_high_still_dims_and_adds_no_sensitivity_round() -> None:
    result, _ = run_setup(ResponsiveCamera(ae_level=245.0))
    assert result.sensitivity_rounds == 0 and result.steps == 1 and result.sensitivity_stop is None


def test_lock_off_only_measures_even_when_the_reading_is_low() -> None:
    camera = ResponsiveCamera(ae_level=50.0)
    result, _ = run_setup(camera, brightness=0.3, lock=False)
    assert result.sensitivity_rounds == 0 and result.reference_level is None
    assert all(picture == "training" for picture, _ in camera.shown)
    assert camera.mode == "auto"


def test_result_lines_state_before_after_brightness_and_reference_lock() -> None:
    result, _ = run_setup(ResponsiveCamera(ae_level=245.0))
    lines = result.lines()
    assert f"before {result.before:.0f}, after {result.after:.0f}" in lines[0]
    assert f"Target brightness used: {result.brightness_used:.2f} (asked for 0.60" in lines[1]
    assert "Exposure lock taken on the reference picture: yes" in lines[2]
    data = result.to_dict()
    assert data["locked_on_reference"] is True and data["limit"] == BRIGHT_AIM_HIGH
    assert data["before"] == result.before and data["brightness_used"] == result.brightness_used


def test_next_brightness_and_reference_level() -> None:
    assert next_brightness(0.6, 255) == pytest.approx(0.5)
    assert next_brightness(0.6, 200) == pytest.approx(0.51)  # 0.6 * 170 / 200
    assert next_brightness(0.6, 191) == pytest.approx(0.53)
    assert next_brightness(0.5, 172) == pytest.approx(0.48)  # always at least 0.02 lower
    assert next_brightness(0.32, 255) == BRIGHTNESS_FLOOR
    assert reference_level(0.6) == pytest.approx(0.72)
    assert reference_level(1.0) == 1.0 and reference_level(0.1) == pytest.approx(0.36)


# ---------------------------------------------------------------- measuring


def test_a_small_target_is_measured_in_its_own_region() -> None:
    """A clipped target smaller than 1 % of the screen must not hide among the dark pixels."""
    small = (150, 80, 12, 12)  # 144 of 57600 px = 0.25 %
    camera = ResponsiveCamera(paper=small)
    pipeline = CameraPipeline(camera, DetectParams(), identity_calibration())
    assert pipeline.measure_brightness() is None  # no frame yet
    camera.draw("training", 1.0)
    pipeline.step()
    assert pipeline.measure_brightness() < 50  # the whole screen: the target is lost
    assert pipeline.measure_brightness(small) == 255
    assert pipeline.measure_brightness((0, 0, 2, 2)) < 50  # too small a region: whole screen


def test_measure_without_calibration_uses_the_whole_picture() -> None:
    camera = ResponsiveCamera()
    pipeline = CameraPipeline(camera, DetectParams(), None)
    camera.draw(PICTURE_REFERENCE, 0.5)
    camera.mode = "locked"
    pipeline.step()
    assert pipeline.measure_brightness(PAPER) == pytest.approx(127, abs=1)


# ---------------------------------------------------------------- the fake camera's exposure


def test_fake_camera_models_auto_exposure_and_lock() -> None:
    from dryfire.camera import CameraControls
    from dryfire.ui import render

    camera = make_fake_camera((1280, 720), realtime=False)
    pipeline = CameraPipeline(camera, DetectParams(), None, fake=True)
    dark = np.zeros((72, 128, 3), np.uint8)
    dark[20:50, 50:80] = 153  # the paper at target brightness 0.6
    camera.set_screen_image(dark)
    pipeline.step()
    assert pipeline.measure_brightness() == 255  # auto exposure on a dark picture clips it
    camera.set_screen_image(render.field_bgr((1280, 720), 0.72))
    assert camera.set_controls(CameraControls(exposure="locked", focus="locked")) == {
        "exposure": "locked",
        "focus": "locked",
    }
    camera.set_screen_image(dark)
    pipeline.step()
    assert 150 <= pipeline.measure_brightness() <= BRIGHT_AIM_HIGH


# ---------------------------------------------------------------- the training screen


SIZE = (1280, 720)


@pytest.fixture
def screen():
    pygame.display.init()
    pygame.font.init()
    surface = pygame.display.set_mode(SIZE)
    yield surface
    pygame.display.quit()


def start_camera_session(screen, monkeypatch, camera: ResponsiveCamera):
    """Open a camera training session on a "real" camera that responds to what is drawn."""
    scale = np.diag([SIZE[0] / CAM[0], SIZE[1] / CAM[1], 1.0])  # camera px -> screen px
    Calibration(scale, SIZE, CAM, 1.0).save(config.calibration_path("monitor"))
    original = TrainingScreen._show_picture

    def show_and_tell_camera(self, picture: str, level: float) -> None:
        original(self, picture, level)
        camera.draw(picture, level)

    monkeypatch.setattr(TrainingScreen, "_show_picture", show_and_tell_camera)
    settings = Settings(safety_acknowledged=True)
    app = App(
        screen, settings, HistoryStore(), AppOptions(camera_mode=CAMERA_REAL),
        camera_opener=lambda s: camera,
    )  # fmt: skip
    app.frame([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t, unicode="", mod=0)])
    # Enter on the mode choice: Static, the default.
    app.frame([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, unicode="", mod=0)])
    training = app.top
    assert isinstance(training, TrainingScreen) and training.settling
    return app, training


def pump_until(app: App, seconds: float, until) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.frame([])
        if until():
            return True
        time.sleep(0.005)
    return False


def test_session_start_dims_the_target_and_saves_the_value(screen, monkeypatch) -> None:
    monkeypatch.setattr("dryfire.ui.exposure.REFERENCE_SETTLE_S", 0.2)
    monkeypatch.setattr("dryfire.ui.exposure.LOCK_WAIT_S", 0.1)
    monkeypatch.setattr("dryfire.ui.exposure.MEASURE_WAIT_S", 0.1)
    camera = ResponsiveCamera(ae_level=245.0, realtime=True)
    app, training = start_camera_session(screen, monkeypatch, camera)
    try:
        assert training.reference_level == pytest.approx(0.72)  # the grey field is on screen
        assert screen.get_at((10, 10))[:3] == (184, 184, 184)
        assert pump_until(app, 5.0, lambda: not training.settling)
        result = training.exposure_result
        assert result.locked_on_reference and result.reached and result.steps >= 1
        assert result.after <= BRIGHT_AIM_HIGH < result.before
        assert training.brightness == result.brightness_used < 0.6
        assert config.load_settings().target_brightness == pytest.approx(result.brightness_used)
        assert "lowered" in training.banner and training.bright_note == ""
        assert screen.get_at((10, 10))[:3] == (0, 0, 0)  # back to the black training picture
    finally:
        app.shutdown()
        app.store.close()


def test_session_start_shows_one_line_when_the_limit_cannot_be_reached(
    screen, monkeypatch
) -> None:
    monkeypatch.setattr("dryfire.ui.exposure.REFERENCE_SETTLE_S", 0.2)
    monkeypatch.setattr("dryfire.ui.exposure.LOCK_WAIT_S", 0.1)
    monkeypatch.setattr("dryfire.ui.exposure.MEASURE_WAIT_S", 0.1)
    camera = ResponsiveCamera(ae_level=255.0, gain_range=(3.0, 4.0), realtime=True)
    app, training = start_camera_session(screen, monkeypatch, camera)
    try:
        assert pump_until(app, 6.0, lambda: not training.settling)
        assert not training.exposure_result.reached
        assert "screen too bright for the camera" in training.bright_note
        assert "\n" not in training.bright_note
        assert config.load_settings().target_brightness == pytest.approx(BRIGHTNESS_FLOOR)
        training.dirty = True
        app.frame([])  # the note is drawn without error
    finally:
        app.shutdown()
        app.store.close()


# ---------------------------------------------------------------- the self-test report


def test_selftest_reports_brightness_before_and_after(tmp_path) -> None:
    out = tmp_path / "selftest"
    code = selftest.run_selftest(8, out, fake=True, windowed=True, watchdog=False)
    text = (out / "selftest.txt").read_text()
    assert code == 0, text
    import json

    data = json.loads((out / "selftest.json").read_text())
    setup = data["exposure_setup"]
    assert setup["locked_on_reference"] is True and setup["reached"] is True
    assert setup["before"] is not None and setup["after"] <= BRIGHT_AIM_HIGH
    assert data["target"]["brightness"] == setup["brightness_used"]
    assert "before " in text and ", after " in text
    assert "Target brightness used: " in text
    assert "Exposure lock taken on the reference picture: yes" in text
