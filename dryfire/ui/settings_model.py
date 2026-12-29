"""The settings screen's logic: rows that can be stepped or typed into, saved at once.

No pygame here. Every change goes straight to ``config.save_settings`` so that
nothing is lost if the app stops.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from dryfire import config, displays
from dryfire.geometry import drawn_size_mm, fit_on_display
from dryfire.motion import speed_label
from dryfire.targets import all_targets
from dryfire.types import (
    JUMP_AFTER_HITS_MAX,
    JUMP_CIRCLE_MM_MAX,
    JUMP_CIRCLE_MM_MIN,
    JUMP_TARGETS,
    MOTION_DELAY_MS_MAX,
    MOTION_PATTERNS,
    MOTION_SPEEDS,
    TRAINING_MODES,
    DetectParams,
    DisplayProfile,
    Settings,
)
from dryfire.ui.session import fit_message, jump_circle_mm, load_target, working_display

CAMERA_SIZES: tuple[tuple[int, int], ...] = ((1280, 720), (1920, 1080), (640, 480))
SIM_FLASH_STEPS_MS: tuple[int, ...] = (17, 33, 50, 66, 100, 150, 200, 300)
MM_PER_INCH = 25.4

# What the user reads for the target movement choices.
MODE_NAMES: dict[str, str] = {"static": "Static", "moving": "Moving", "jump": "Jump"}
MODE_HINTS: dict[str, str] = {
    "static": "the target stays in the middle of the screen",
    "moving": "the target moves all the time; see Movement pattern and Movement speed",
    "jump": "the target waits at one spot, then jumps to another; see Jump after",
}
JUMP_TARGET_NAMES: dict[str, str] = {
    "circle": "Small circle",
    "selected": "The target chosen above",
}
JUMP_CIRCLE_WHY = "75 mm is about a 3 inch dot at 7 m, a common size for dot drills"
PATTERN_NAMES: dict[str, str] = {"sweep": "Side to side", "drift": "Random drift"}
SPEED_NAMES: dict[str, str] = {"slow": "Slow", "medium": "Medium", "fast": "Fast"}


@dataclass
class Row:
    """One line of the settings screen."""

    key: str
    label: str
    value: Callable[[], str]
    step: Callable[[int], None] | None = None  # Left / Right
    parse: Callable[[str], None] | None = None  # Enter, type, Enter; raises ValueError
    hint: str = ""
    heading: str = ""  # a section title drawn above this row
    live_hint: Callable[[], str] | None = None  # a hint that follows the value

    def hint_text(self) -> str:
        """Return the hint to show now."""
        return self.live_hint() if self.live_hint is not None else self.hint


def _number(text: str, low: float, high: float, what: str) -> float:
    try:
        value = float(text.strip().replace(",", "."))
    except ValueError:
        raise ValueError(f"{what}: type a number") from None
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{what} must be between {low:g} and {high:g}")
    return value


class SettingsEditor:
    """Edits a :class:`Settings` object row by row and saves every change."""

    def __init__(
        self,
        settings: Settings,
        *,
        screen_size: tuple[int, int],
        fullscreen: bool = True,
        camera_names: Sequence[str] = (),
        display_count: int = 1,
        display_sizes: Sequence[tuple[int, int]] = (),
        save: Callable[[Settings], None] = config.save_settings,
        on_change: Callable[[str], None] | None = None,
    ) -> None:
        self.settings = settings
        self.screen_size = screen_size
        self.fullscreen = fullscreen
        self.camera_names = list(camera_names)
        self.display_count = max(1, int(display_count))
        self.display_sizes = [(int(w), int(h)) for w, h in display_sizes]
        self._save = save
        self._on_change = on_change
        self.rows: list[Row] = self._build()

    # ------------------------------------------------------------------ public

    def row(self, key: str) -> Row:
        """Return the row with this key."""
        for row in self.rows:
            if row.key == key:
                return row
        raise KeyError(key)

    def adjust(self, key: str, direction: int) -> bool:
        """Step a row down (-1) or up (+1) and save. Returns False if it cannot be stepped."""
        row = self.row(key)
        if row.step is None:
            return False
        row.step(1 if direction > 0 else -1)
        self._changed(key)
        return True

    def set_text(self, key: str, text: str) -> str | None:
        """Set a row from typed text and save. Returns an error message, or None if accepted."""
        row = self.row(key)
        if row.parse is None:
            return "This setting is changed with the Left and Right keys."
        try:
            row.parse(text)
        except ValueError as exc:
            return str(exc)
        self._changed(key)
        return None

    def add_display(self, name: str) -> str | None:
        """Add a display profile (a copy of the current one) and make it active."""
        name = name.strip()
        if not name:
            return "Type a name for the display."
        if name in self.settings.displays:
            return f'There is already a display called "{name}".'
        profile = copy.copy(self.settings.display())
        profile.name = name
        self.settings.displays[name] = profile
        self.settings.active_display = name
        self._changed("display")
        return None

    def reset_detection(self) -> None:
        """Put every detection field back to its default."""
        self.settings.detect = DetectParams()
        self._changed("detect")

    def warning(self) -> str | None:
        """Return the "target does not fit" warning for the current choices, or None."""
        s = self.settings
        display, _ = working_display(copy.deepcopy(s), self.screen_size, self.fullscreen)
        target = load_target(s)
        try:
            fit = fit_on_display(
                target.size_mm, display, s.shooter_distance_m, s.simulated_range_m,
                max(displays.overscan_inset_px(self.screen_size, s.overscan_pct)),
            )  # fmt: skip
        except ValueError as exc:
            return str(exc)
        return fit_message(target, fit, s)

    # ------------------------------------------------------------------ building

    def _changed(self, key: str) -> None:
        self._save(self.settings)
        if self._on_change is not None:
            self._on_change(key)

    def _profile(self) -> DisplayProfile:
        s = self.settings
        profile = s.display()
        if profile.name not in s.displays:
            s.displays[profile.name] = profile
            s.active_display = profile.name
        return profile

    def _numeric(
        self,
        key: str,
        label: str,
        get: Callable[[], float],
        put: Callable[[float], None],
        step: float,
        low: float,
        high: float,
        fmt: str,
        hint: str = "",
        heading: str = "",
        integer: bool = False,
    ) -> Row:
        def set_value(value: float) -> None:
            value = min(high, max(low, value))
            put(int(round(value)) if integer else round(value, 4))

        def do_step(direction: int) -> None:
            # Snap to the step grid so that repeated steps give round numbers.
            set_value(round((get() + direction * step) / step) * step)

        return Row(
            key,
            label,
            lambda: fmt.format(get()),
            do_step,
            lambda text: set_value(_number(text, low, high, label)),
            hint,
            heading,
        )

    def _build(self) -> list[Row]:
        s = self.settings
        rows: list[Row] = []

        # Read ``s.detect`` afresh each time: "reset detection" replaces the object.
        def d_get(name: str) -> float:
            return getattr(s.detect, name)

        def d_set(name: str, value: float) -> None:
            setattr(s.detect, name, value)

        def cycle(options: Sequence, current, direction: int):
            if not options:
                return current
            index = options.index(current) if current in options else -1
            if index < 0:
                return options[0]
            return options[(index + direction) % len(options)]

        # ---- training
        ids = [t.id for t in all_targets()]
        names = {t.id: t.name for t in all_targets()}
        descriptions = {t.id: t.description for t in all_targets()}

        def step_target(direction: int) -> None:
            s.target_id = cycle(ids, s.target_id, direction)

        rows.append(
            Row("target", "Target", lambda: names.get(s.target_id, s.target_id), step_target,
                heading="Training", live_hint=lambda: descriptions.get(s.target_id, ""))
        )  # fmt: skip
        rows.append(
            self._numeric(
                "simulated_range_m", "Simulated range", lambda: s.simulated_range_m,
                lambda v: setattr(s, "simulated_range_m", float(v)), 0.5, 1.0, 100.0, "{:.1f} m",
                "how far away the target should look",
            )
        )  # fmt: skip
        rows.append(
            self._numeric(
                "shooter_distance_m", "Shooter distance from the screen",
                lambda: s.shooter_distance_m,
                lambda v: setattr(s, "shooter_distance_m", float(v)), 0.1, 0.5, 20.0, "{:.2f} m",
                "measure from the muzzle position to the glass",
            )
        )  # fmt: skip
        rows.append(
            self._numeric(
                "target_brightness", "Target brightness", lambda: s.target_brightness,
                lambda v: setattr(s, "target_brightness", float(v)), 0.05, 0.3, 1.0, "{:.2f}",
                "a camera session lowers it by itself if the camera sees the target too bright",
            )
        )  # fmt: skip
        rows.append(
            self._numeric(
                "bullet_diameter_mm", "Bullet diameter (line touches)",
                lambda: s.bullet_diameter_mm,
                lambda v: setattr(s, "bullet_diameter_mm", float(v)), 0.5, 0.0, 20.0, "{:.1f} mm",
            )
        )  # fmt: skip

        # ---- training: target movement
        def stepped(options: Sequence[str], current: str, direction: int) -> str:
            # Ordered choices stop at the ends instead of wrapping round.
            index = options.index(current) if current in options else 0
            return options[min(len(options) - 1, max(0, index + direction))]

        def step_mode(direction: int) -> None:
            s.training_mode = cycle(TRAINING_MODES, s.training_mode, direction)

        rows.append(
            Row("training_mode", "Target movement",
                lambda: MODE_NAMES.get(s.training_mode, MODE_NAMES["static"]), step_mode,
                live_hint=lambda: MODE_HINTS.get(s.training_mode, MODE_HINTS["static"]))
        )  # fmt: skip

        def jump_after() -> int:
            n = s.jump_after_hits
            return n if 0 <= n <= JUMP_AFTER_HITS_MAX else 0

        def jump_text() -> str:
            n = jump_after()
            if n == 0:
                return "every shot, hit or miss"
            return "1 hit" if n == 1 else f"{n} hits"

        def step_jump(direction: int) -> None:
            s.jump_after_hits = min(JUMP_AFTER_HITS_MAX, max(0, jump_after() + direction))

        def type_jump(text: str) -> None:
            value = _number(text, 0, JUMP_AFTER_HITS_MAX, "Jump after (hits)")
            if value != int(value):
                raise ValueError("Jump after (hits): type a whole number")
            s.jump_after_hits = int(value)

        rows.append(
            Row("jump_after_hits", "Jump after", jump_text, step_jump, type_jump,
                "Jump: the target moves on after this; misses do not count toward the hits")
        )  # fmt: skip

        def step_jump_target(direction: int) -> None:
            s.jump_target = cycle(JUMP_TARGETS, s.jump_target, direction)

        def jump_target_hint() -> str:
            if s.jump_target == "selected":
                return f"Jump: shoots at {names.get(s.target_id, s.target_id)}, as Static does"
            return "Jump: shoots at a small plain circle, hit or miss; see Jump circle size"

        rows.append(
            Row("jump_target", "Jump target",
                lambda: JUMP_TARGET_NAMES.get(s.jump_target, JUMP_TARGET_NAMES["circle"]),
                step_jump_target, live_hint=jump_target_hint)
        )  # fmt: skip

        def set_circle(value: float) -> None:
            s.jump_circle_mm = float(int(round(value)))  # whole mm: the size is part of its id

        def circle_hint() -> str:
            try:
                glass = drawn_size_mm(
                    jump_circle_mm(s), s.shooter_distance_m, s.simulated_range_m
                )
            except ValueError:
                return f"Jump: the circle's real size. {JUMP_CIRCLE_WHY}"
            return (
                f"Jump: the circle's real size; {glass:.0f} mm on the glass at a simulated "
                f"{s.simulated_range_m:g} m from {s.shooter_distance_m:g} m. {JUMP_CIRCLE_WHY}."
            )

        circle_row = self._numeric(
            "jump_circle_mm", "Jump circle size", lambda: float(jump_circle_mm(s)), set_circle,
            5.0, JUMP_CIRCLE_MM_MIN, JUMP_CIRCLE_MM_MAX, "{:.0f} mm",
        )  # fmt: skip
        circle_row.live_hint = circle_hint
        rows.append(circle_row)

        def step_pattern(direction: int) -> None:
            s.motion_pattern = cycle(MOTION_PATTERNS, s.motion_pattern, direction)

        rows.append(
            Row("motion_pattern", "Movement pattern",
                lambda: PATTERN_NAMES.get(s.motion_pattern, PATTERN_NAMES["sweep"]), step_pattern,
                hint="Moving: how the target travels")
        )  # fmt: skip

        def step_speed(direction: int) -> None:
            s.motion_speed = stepped(MOTION_SPEEDS, s.motion_speed, direction)

        rows.append(
            Row("motion_speed", "Movement speed",
                lambda: SPEED_NAMES.get(s.motion_speed, SPEED_NAMES["medium"]), step_speed,
                live_hint=lambda: f"Moving: {speed_label(s.motion_speed)} on the glass, "
                                  "the same on every screen")
        )  # fmt: skip
        rows.append(
            self._numeric(
                "motion_delay_ms", "Scoring delay", lambda: s.motion_delay_ms,
                lambda v: setattr(s, "motion_delay_ms", float(v)), 5.0, 0.0, MOTION_DELAY_MS_MAX,
                "{:.0f} ms",
                "camera and screen delay used to place a shot on a moving target; "
                "the self-test measures it",
            )
        )  # fmt: skip

        # ---- display
        def step_display(direction: int) -> None:
            s.active_display = cycle(list(s.displays), self._profile().name, direction)

        rows.append(
            Row("display", "Display profile", lambda: self._profile().name, step_display,
                hint="N adds a profile (for example the TV)", heading="Display")
        )  # fmt: skip
        rows.append(
            self._numeric(
                "width_mm", "Lit width of the screen", lambda: self._profile().width_mm,
                lambda v: setattr(self._profile(), "width_mm", float(v)), 1.0, 50.0, 5000.0,
                "{:.0f} mm", "measure the picture, not the frame",
            )
        )  # fmt: skip
        rows.append(
            self._numeric(
                "height_mm", "Lit height of the screen", lambda: self._profile().height_mm,
                lambda v: setattr(self._profile(), "height_mm", float(v)), 1.0, 50.0, 5000.0,
                "{:.0f} mm",
            )
        )  # fmt: skip

        def diagonal() -> float:
            return displays.diagonal_inches(self._profile())

        def set_diagonal(inches: float) -> None:
            p = self._profile()
            width_px, height_px = self.screen_size if self.fullscreen else (
                p.width_px, p.height_px
            )
            p.width_mm, p.height_mm = displays.lit_size_from_diagonal(inches, width_px, height_px)

        rows.append(
            Row(
                "diagonal_in", "... or type the diagonal",
                lambda: f"{diagonal():.1f} in",
                None,
                lambda text: set_diagonal(_number(text, 5.0, 200.0, "Diagonal in inches")),
                "Enter, the diagonal in inches, Enter: width and height follow the resolution",
            )
        )  # fmt: skip

        def index_text() -> str:
            if s.display_index < 0:
                return "automatic (largest)"
            size = (s.display_width_px, s.display_height_px)
            if min(size) > 0:
                return f"display {s.display_index} ({size[0]}x{size[1]})"
            return f"display {s.display_index}"

        def step_index(direction: int) -> None:
            options = list(range(-1, self.display_count))
            displays.remember_screen(
                s, cycle(options, s.display_index, direction), self.display_sizes
            )

        rows.append(
            Row("display_index", "Screen to use", index_text, step_index,
                hint="remembered by its size; takes effect the next time the app starts")
        )  # fmt: skip

        # ---- camera
        def camera_text() -> str:
            if self.camera_names and s.camera_name not in self.camera_names:
                return f"{s.camera_name} (not found)"
            return s.camera_name

        def step_camera(direction: int) -> None:
            if self.camera_names:
                s.camera_name = cycle(self.camera_names, s.camera_name, direction)

        def type_camera(text: str) -> None:
            if not text.strip():
                raise ValueError("Type a camera name")
            s.camera_name = text.strip()

        rows.append(
            Row("camera_name", "Camera", camera_text, step_camera, type_camera,
                "only this camera is ever opened", heading="Camera")
        )  # fmt: skip

        def step_size(direction: int) -> None:
            s.camera_width, s.camera_height = cycle(
                list(CAMERA_SIZES), (s.camera_width, s.camera_height), direction
            )

        rows.append(
            Row("camera_size", "Camera resolution",
                lambda: f"{s.camera_width}x{s.camera_height}", step_size,
                hint="calibrate again after changing it")
        )  # fmt: skip

        def step_lock(_direction: int) -> None:
            s.lock_exposure = not s.lock_exposure

        rows.append(
            Row("lock_exposure", "Lock exposure and focus in a session",
                lambda: "yes" if s.lock_exposure else "no", step_lock)
        )  # fmt: skip

        def step_reference(_direction: int) -> None:
            s.exposure_reference = not s.exposure_reference

        rows.append(
            Row("exposure_reference", "Set exposure on a grey reference picture",
                lambda: "yes" if s.exposure_reference else "no", step_reference,
                hint="keeps the white of the target from clipping; needs the lock above")
        )  # fmt: skip

        def step_sim(direction: int) -> None:
            steps = list(SIM_FLASH_STEPS_MS)
            nearest = min(steps, key=lambda v: abs(v - s.sim_flash_ms))
            index = min(len(steps) - 1, max(0, steps.index(nearest) + direction))
            s.sim_flash_ms = steps[index]

        rows.append(
            Row("sim_flash_ms", "Simulated flash length", lambda: f"{s.sim_flash_ms} ms", step_sim,
                lambda text: setattr(
                    s, "sim_flash_ms", int(_number(text, 10, 2000, "Flash length in ms"))),
                "test mode: the red dot the app draws for the camera")
        )  # fmt: skip

        # ---- detection
        rows.append(
            self._numeric(
                "sensitivity", "Sensitivity", lambda: d_get("sensitivity"),
                lambda v: d_set("sensitivity", float(v)), 0.05, 0.0, 1.0, "{:.2f}",
                "the first thing to change: higher finds weaker flashes", heading="Detection",
            )
        )  # fmt: skip
        rows.append(
            self._numeric(
                "min_brightness_jump", "Brightness jump", lambda: d_get("min_brightness_jump"),
                lambda v: d_set("min_brightness_jump", int(v)), 5, 5, 250, "{:.0f}",
                "rise of red a flash needs (0 to 255)", integer=True,
            )
        )  # fmt: skip
        rows.append(
            self._numeric(
                "red_dominance", "Red dominance", lambda: d_get("red_dominance"),
                lambda v: d_set("red_dominance", float(v)), 0.05, 0.0, 5.0, "{:.2f}",
                "0 turns the colour test off",
            )
        )  # fmt: skip
        rows.append(
            self._numeric(
                "min_area_px", "Smallest spot", lambda: d_get("min_area_px"),
                lambda v: d_set("min_area_px", int(v)), 1, 1, 500, "{:.0f} px", integer=True,
            )
        )  # fmt: skip
        rows.append(
            self._numeric(
                "max_area_px", "Largest spot", lambda: d_get("max_area_px"),
                lambda v: d_set("max_area_px", int(v)), 100, 100, 50000, "{:.0f} px", integer=True,
            )
        )  # fmt: skip
        rows.append(
            self._numeric(
                "refractory_s", "One shot per", lambda: d_get("refractory_s"),
                lambda v: d_set("refractory_s", float(v)), 0.05, 0.0, 3.0, "{:.2f} s",
                "raise it if one pull counts twice",
            )
        )  # fmt: skip
        rows.append(
            self._numeric(
                "max_flash_frames", "Longest flash", lambda: d_get("max_flash_frames"),
                lambda v: d_set("max_flash_frames", int(v)), 1, 1, 120, "{:.0f} frames",
                "a spot lit longer than this is not a shot", integer=True,
            )
        )  # fmt: skip
        return rows
