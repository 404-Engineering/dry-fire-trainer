"""Setting the camera exposure and the target brightness before shots are taken.

The detector looks for a *rise* of red. Where the camera already sees the
screen as clipped white (255 of 255) there is no room for a rise and a laser
hit is lost. A webcam's auto exposure brightens a dark scene, so if exposure is
left to settle on the training picture (mostly black) the white paper of a
target clips. :class:`ExposureSetup` gets this right without the user tuning
anything, with two levers:

1. **Reference picture.** With exposure on auto, the whole screen is filled
   with a light grey field for a moment. Auto exposure settles on a short
   exposure, and exposure and focus are locked there. The field is a little
   brighter than the target will be drawn, so that the target's white then
   reads inside the aim band.
2. **Dimming loop.** With exposure locked the training picture is shown and
   the brightest part of the target is measured in the camera picture. While it
   reads above the limit, the target is drawn darker and measured again, down
   to a floor that keeps the target visible to the shooter.

3. **Sensitivity loop.** A real laser dot on an LCD is far weaker than a
   simulated flash, so the camera must be as sensitive as the target's white
   allows. If, after the lock, the target reads *under* the aim band, exposure is
   freed, a darker reference field is shown (auto exposure settles more
   sensitive on a darker field), exposure is locked again and the target is
   measured again: a few rounds at most, and until the reading is in the band
   or stops improving (auto exposure has a ceiling).

If the limit cannot be reached the result carries a plain warning.

The class has no window and no camera of its own: it is driven with
``update(now)`` by whichever screen is showing, asks that screen to draw
through the ``show`` callback, and talks to the camera through the pipeline.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

BRIGHT_AIM_LOW = 150
BRIGHT_AIM_HIGH = 190
"""The brightest part of the target should read between these in the camera (0..255)."""
BRIGHT_AIM = 170
CLIPPED_LEVEL = 250
"""At or above this the reading says nothing about how far over the limit the screen is."""
BRIGHTNESS_FLOOR = 0.3
"""The target is never drawn darker than this (the lowest value Settings accepts)."""
REFERENCE_GAIN = 1.2
"""The reference field is this much brighter than the target is drawn (at most full white)."""
MAX_STEPS = 10
REFERENCE_FLOOR = 0.1
"""The reference field is never made darker than this while raising the sensitivity."""
MAX_SENSITIVITY_ROUNDS = 3
"""At most this many darker reference fields are tried (about 2.9 s each on a real camera)."""
MIN_IMPROVEMENT = 3.0
"""A round that raises the reading by less than this (0..255) counts as no improvement."""

REFERENCE_SETTLE_S = 2.0  # auto exposure settles on the reference field
LOCK_WAIT_S = 0.4  # for the lock to take effect before the picture changes
MEASURE_WAIT_S = 0.45  # monitor and camera delay after the picture changed
FAST_REFERENCE_SETTLE_S = 0.3  # the same three for a fake camera
FAST_LOCK_WAIT_S = 0.15
FAST_MEASURE_WAIT_S = 0.2

PICTURE_REFERENCE = "reference"
PICTURE_TRAINING = "training"

BRIGHT_WARNING = "screen too bright for the camera: lower target brightness or monitor brightness"


MIN_REGION_PX = 25
"""A screen region seen as fewer camera pixels than this is too small to measure alone."""


@dataclass(frozen=True)
class BrightnessReading:
    """One brightness measurement and what part of the camera picture it was taken on."""

    value: float | None  # 99th percentile of the brightest channel, 0..255; None: no frame
    region_px: int | None = None  # camera pixels of the region asked for; None: none asked
    on_region: bool = False  # True: measured inside the region asked for, not the whole screen

    @property
    def fell_back(self) -> bool:
        """True when a region was asked for but the whole screen was measured instead."""
        return self.region_px is not None and not self.on_region


def fallback_text(region_px: int | None) -> str:
    """Return, in plain words, that the target was too small to be measured by itself."""
    seen = "no" if not region_px else str(region_px)
    return (
        f"the target covers {seen} camera pixels, too few to measure by itself (at least "
        f"{MIN_REGION_PX} are needed), so the WHOLE SCREEN was measured instead; that says "
        "little about how bright the target is"
    )


def reference_level(brightness: float) -> float:
    """Return the grey level (0..1) of the reference field for a target brightness."""
    return min(1.0, max(BRIGHTNESS_FLOOR, brightness) * REFERENCE_GAIN)


def next_reference_level(level: float, reading: float) -> float:
    """Return the next, darker reference level to try after the target read ``reading`` (too low).

    Auto exposure brings the field to a fixed grey, so the camera's gain, and
    with it the target's reading, goes roughly as one over the field's level.
    The step aims at the middle of the band. Never below ``REFERENCE_FLOOR``,
    always at least 0.02 lower, rounded down to two decimals.
    """
    new = min(level * max(reading, 1.0) / BRIGHT_AIM, level - 0.02)
    return max(REFERENCE_FLOOR, math.floor(new * 100.0 + 1e-6) / 100.0)


def next_brightness(brightness: float, reading: float) -> float:
    """Return the next, lower target brightness to try after ``reading`` was over the limit.

    With exposure locked the reading follows the drawn level closely, so the
    step aims straight at the middle of the band. A clipped reading says only
    "too bright", so the step is a fixed 0.1. Never below the floor, always at
    least 0.02 lower, rounded down to two decimals.
    """
    if reading >= CLIPPED_LEVEL:
        new = brightness - 0.1
    else:
        new = min(brightness * BRIGHT_AIM / reading, brightness - 0.02)
    return max(BRIGHTNESS_FLOOR, math.floor(new * 100.0 + 1e-6) / 100.0)


@dataclass
class ExposureResult:
    """What :class:`ExposureSetup` did and measured."""

    used_reference: bool = False  # the reference field was shown while exposure settled
    reference_level: float | None = None  # its grey level, 0..1
    reference_reading: float | None = None  # how bright the camera saw it, 0..255
    exposure: str = "auto"  # what the camera reported: "locked", "auto" or "unsupported"
    brightness_start: float = 0.0  # target brightness asked for (Settings)
    brightness_used: float = 0.0  # target brightness after the dimming loop
    before: float | None = None  # brightest part of the target, first measurement, 0..255
    after: float | None = None  # the same after the dimming loop
    steps: int = 0  # dimming steps taken
    reached: bool = True  # False: still over the limit at the floor
    # Where the last measurement was taken. None: the pipeline did not say.
    region_px: int | None = None  # camera pixels of the target's rectangle
    measured_on_target: bool | None = None  # False: too small, the whole screen was measured
    sensitivity_rounds: int = 0  # darker reference fields tried because the target read too low
    reference_level_first: float | None = None  # the first reference field's grey level
    sensitivity_stop: str | None = None  # why the rounds ended: a key of _STOP_TEXT

    @property
    def fell_back(self) -> bool:
        """True when the target was too small to measure and the whole screen was used."""
        return self.measured_on_target is False

    @property
    def fallback_note(self) -> str | None:
        """One plain sentence when the whole screen was measured instead of the target."""
        if not self.fell_back:
            return None
        text = fallback_text(self.region_px)
        return f"{text[:1].upper()}{text[1:]}."

    @property
    def locked_on_reference(self) -> bool:
        """True when exposure was locked while the reference field was on screen."""
        return self.used_reference and self.exposure == "locked"

    @property
    def too_dim(self) -> bool:
        """True when the target still reads under the aim band after the last measurement."""
        return self.after is not None and self.after < BRIGHT_AIM_LOW

    @property
    def warning(self) -> str | None:
        """The plain warning when the limit could not be reached, else None."""
        return None if self.reached else BRIGHT_WARNING

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict (with the aim band and the two derived answers)."""
        out = asdict(self)
        out["locked_on_reference"] = self.locked_on_reference
        out["fell_back"] = self.fell_back
        out["too_dim"] = self.too_dim
        out["limit"] = BRIGHT_AIM_HIGH
        out["aim"] = [BRIGHT_AIM_LOW, BRIGHT_AIM_HIGH]
        out["floor"] = BRIGHTNESS_FLOOR
        return out

    def lines(self) -> list[str]:
        """Return the result in plain words, one fact per line."""

        def level(value: float | None) -> str:
            return "not measured" if value is None else f"{value:.0f}"

        lines = [
            f"Brightest part of the target as the camera sees it (0 to 255, aim "
            f"{BRIGHT_AIM_LOW} to {BRIGHT_AIM_HIGH}): before {level(self.before)}, "
            f"after {level(self.after)}",
            f"Target brightness used: {self.brightness_used:.2f} (asked for "
            f"{self.brightness_start:.2f}, {self.steps} dimming steps)",
        ]
        if self.used_reference:
            lines.append(
                f"Exposure lock taken on the reference picture: "
                f"{'yes' if self.locked_on_reference else 'NO'} (grey field at "
                f"{self.reference_level:.2f}, camera read {level(self.reference_reading)}, "
                f"exposure {self.exposure})"
            )
        else:
            lines.append(
                f"Exposure lock taken on the reference picture: no (reference not used; "
                f"exposure {self.exposure} on the training picture)"
            )
        if self.sensitivity_rounds:
            first = self.reference_level_first or 0.0
            last = self.reference_level or 0.0
            lines.append(
                f"Camera made more sensitive: {self.sensitivity_rounds} darker reference "
                f"field(s) tried (grey level {first:.2f} down to {last:.2f}); "
                f"{_STOP_TEXT.get(self.sensitivity_stop or '', 'stopped')}"
            )
        if self.too_dim:
            lines.append(
                f"WARNING: the target still reads under {BRIGHT_AIM_LOW} ({level(self.after)}); "
                "a real laser dot may be too faint to detect: raise monitor brightness"
            )
        if self.measured_on_target:
            lines.append(
                f"Measured on the target itself ({self.region_px} camera pixels of the "
                "camera picture)."
            )
        elif self.fell_back:
            lines.append(f"NOT measured on the target: {fallback_text(self.region_px)}.")
        if not self.reached:
            lines.append(f"WARNING: {BRIGHT_WARNING}")
        return lines


_STOP_TEXT = {
    "in band": "the target now reads inside the aim band",
    "ceiling": "the reading stopped improving (the camera's auto exposure is at its limit)",
    "limit": "stopped at the most rounds allowed or at the darkest field",
    "over": "the target then read over the limit and was dimmed",
}


class ExposureSetup:
    """Runs the reference lock and the dimming loop, one ``update(now)`` at a time.

    ``pipeline`` is the camera pipeline (``set_controls``, ``controls``,
    ``measure_brightness``, ``hold_off``). ``show(picture, level)`` must put
    the reference field (``"reference"``, grey level) or the training picture
    (``"training"``, target brightness) on the screen. ``region`` is the
    target's rectangle in screen px ``(x, y, w, h)``: the brightness is
    measured there. ``lock=False`` leaves exposure on auto and only measures and
    dims. ``fast`` uses the short waits meant for a fake camera.
    """

    def __init__(
        self,
        pipeline: Any,
        brightness: float,
        *,
        show: Callable[[str, float], None],
        lock: bool = True,
        use_reference: bool = True,
        region: tuple[float, float, float, float] | None = None,
        fast: bool = False,
    ) -> None:
        self.pipeline = pipeline
        self.show = show
        self.lock = lock
        self.use_reference = use_reference and lock
        self.region = region
        self.brightness = min(1.0, max(BRIGHTNESS_FLOOR, float(brightness)))
        self.settle_s = FAST_REFERENCE_SETTLE_S if fast else REFERENCE_SETTLE_S
        self.lock_wait_s = FAST_LOCK_WAIT_S if fast else LOCK_WAIT_S
        self.measure_wait_s = FAST_MEASURE_WAIT_S if fast else MEASURE_WAIT_S
        self.ref_level = reference_level(self.brightness)
        self.phase = "new"  # new, settle, lock, measure, done
        self.until = 0.0
        self._last_reading: float | None = None
        self.result = ExposureResult(
            used_reference=self.use_reference,
            brightness_start=self.brightness,
            brightness_used=self.brightness,
        )

    @property
    def done(self) -> bool:
        """True once the result is final."""
        return self.phase == "done"

    @property
    def showing_reference(self) -> bool:
        """True while the reference field should be on the screen."""
        return self.use_reference and self.phase in ("settle", "lock")

    def start(self, now: float) -> None:
        """Free the exposure and show the picture it is to settle on."""
        p = self.pipeline
        p.set_controls(exposure="auto", focus="auto")
        p.hold_off(self.settle_s + 1.0)
        if self.use_reference:
            self.result.reference_level = self.ref_level
            self.result.reference_level_first = self.ref_level
            self.show(PICTURE_REFERENCE, self.ref_level)
        else:
            self.show(PICTURE_TRAINING, self.brightness)
        self.phase = "settle"
        self.until = now + self.settle_s

    def update(self, now: float) -> None:
        """Advance; call every frame until ``done``."""
        if self.phase in ("new", "done") or now < self.until:
            return
        p = self.pipeline
        p.hold_off(1.0)  # the picture is changing: nothing seen now is a shot
        if self.phase == "settle":
            if self.use_reference:
                self.result.reference_reading = p.measure_brightness()
            if self.lock:
                p.set_controls(exposure="locked", focus="locked")
            self.phase = "lock"
            self.until = now + self.lock_wait_s
        elif self.phase == "lock":
            if self.lock:
                self.result.exposure = str(p.controls.get("exposure", "unsupported"))
            if self.use_reference:
                self.show(PICTURE_TRAINING, self.brightness)
            self.phase = "measure"
            self.until = now + self.measure_wait_s
        elif self.phase == "measure":
            self._measure(now)

    def _measure(self, now: float) -> None:
        result = self.result
        detailed = getattr(self.pipeline, "measure_brightness_in", None)
        if callable(detailed) and self.region is not None:
            measured = detailed(self.region)
            reading = measured.value
            result.region_px = measured.region_px
            result.measured_on_target = measured.on_region
        else:
            reading = self.pipeline.measure_brightness(self.region)
        if result.before is None:
            result.before = reading
        result.after = reading
        result.brightness_used = self.brightness
        previous, self._last_reading = self._last_reading, reading
        if reading is not None and reading < BRIGHT_AIM_LOW and self._can_raise():
            if previous is not None and reading < previous + MIN_IMPROVEMENT:
                result.sensitivity_stop = "ceiling"
                self._finish()
            else:
                self._raise_sensitivity(now, reading)
        elif reading is None or reading <= BRIGHT_AIM_HIGH:
            if result.sensitivity_rounds and result.sensitivity_stop is None:
                result.sensitivity_stop = "in band" if reading is not None else None
            self._finish()
        elif self.brightness <= BRIGHTNESS_FLOOR + 1e-9 or result.steps >= MAX_STEPS:
            result.reached = False
            self._finish()
        else:
            if result.sensitivity_rounds:
                result.sensitivity_stop = "over"
            self.brightness = next_brightness(self.brightness, reading)
            result.steps += 1
            self.show(PICTURE_TRAINING, self.brightness)
            self.until = now + self.measure_wait_s

    def _can_raise(self) -> bool:
        """True when a darker reference field is worth trying (locked on a reference field)."""
        result = self.result
        if not (self.use_reference and result.exposure == "locked"):
            return False
        at_floor = self.ref_level <= REFERENCE_FLOOR + 1e-9
        if result.sensitivity_rounds >= MAX_SENSITIVITY_ROUNDS or at_floor:
            if result.sensitivity_rounds:
                result.sensitivity_stop = "limit"
            return False
        return True

    def _raise_sensitivity(self, now: float, reading: float) -> None:
        """Free the exposure and let it settle again on a darker reference field."""
        result = self.result
        p = self.pipeline
        self.ref_level = next_reference_level(self.ref_level, reading)
        result.sensitivity_rounds += 1
        result.reference_level = self.ref_level
        p.set_controls(exposure="auto", focus="auto")
        p.hold_off(self.settle_s + 1.0)
        self.show(PICTURE_REFERENCE, self.ref_level)
        self.phase = "settle"
        self.until = now + self.settle_s

    def _finish(self) -> None:
        self.phase = "done"
        self.pipeline.hold_off(0.5)
