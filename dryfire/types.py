"""Shared data shapes for the dry-fire trainer.

Every module imports its dataclasses from here. This file must stay free of
pygame and cv2 imports so that it loads anywhere, including in tests with no
display and no camera.

``from_dict`` on the settings types (``DisplayProfile``, ``DetectParams``,
``Settings``) is tolerant: unknown keys are ignored, and missing or wrongly
typed values fall back to the defaults. ``from_dict`` on the record types
(``Detection``, ``ScoreResult``, ``Shot``) is strict and raises ``KeyError``
or ``ValueError`` on bad input, because a half-read shot is worse than an error.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any

# Placeholder for a 27 inch 16:9 panel. The app lets the user correct it.
OVERSCAN_PCT_MAX = 10.0  # the most overscan (percent per side) the setting allows
DEFAULT_DISPLAY_NAME = "monitor"
DEFAULT_DISPLAY_WIDTH_PX = 2560
DEFAULT_DISPLAY_HEIGHT_PX = 1440
DEFAULT_DISPLAY_WIDTH_MM = 597.0
DEFAULT_DISPLAY_HEIGHT_MM = 336.0

SHOT_SOURCES = ("camera", "mouse", "sim")

# Moving-target work: how the target behaves in a session.
TRAINING_MODES = ("static", "moving", "jump")
MOTION_PATTERNS = ("sweep", "drift")
MOTION_SPEEDS = ("slow", "medium", "fast")
JUMP_AFTER_HITS_MAX = 10
# Display lag plus camera time-stamp offset, in ms. Measured with the self-test on
# a 27 inch 4K monitor and the C920 on 2026-12-09: median 36 ms over 66 flashes
# (8 to 56 ms; a 30 frames a second camera cannot place a flash closer than that).
# Another screen or camera should be measured with the self-test
# (``dryfire --selftest 90``), which prints the figure to enter in Settings.
DEFAULT_MOTION_DELAY_MS = 35.0
MOTION_DELAY_MS_MAX = 1000.0
# Jump mode's own target: "circle" = a small plain circle of ``jump_circle_mm``;
# "selected" = the target chosen in Settings under Target.
JUMP_TARGETS = ("circle", "selected")
# 75 mm is about a 3 inch dot at 7 m, a common size for dot drills: clearly smaller
# than the 100 mm circle among the targets, and still about 30 mm on the glass at
# 7 m shot from 3 m, far above the 1 mm the camera chain resolves.
DEFAULT_JUMP_CIRCLE_MM = 75.0
JUMP_CIRCLE_MM_MIN = 20.0
JUMP_CIRCLE_MM_MAX = 300.0


def _coerce(value: Any, default: Any) -> Any:
    """Return ``value`` as the type of ``default``, or ``default`` if it does not fit."""
    if isinstance(default, bool):
        return value if isinstance(value, bool) else default
    if isinstance(default, int):
        if isinstance(value, bool):
            return default
        if isinstance(value, int):
            return value
        if isinstance(value, float) and math.isfinite(value) and value == int(value):
            return int(value)
        return default
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, int | float):
            return default
        return float(value) if math.isfinite(value) else default
    if isinstance(default, str):
        return value if isinstance(value, str) else default
    return default


def _scalar_fields_from(cls: type, data: Any, skip: tuple[str, ...] = ()) -> dict[str, Any]:
    """Pick the known scalar fields of dataclass ``cls`` out of ``data``, coerced to type."""
    if not isinstance(data, dict):
        return {}
    out: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name in skip or f.name not in data or f.default is dataclasses.MISSING:
            continue
        out[f.name] = _coerce(data[f.name], f.default)
    return out


@dataclass(frozen=True)
class Detection:
    """One laser flash found by the detector, in camera pixels."""

    t: float  # time.monotonic() of the frame
    cam_x: float
    cam_y: float
    strength: float  # 0..1 confidence-like value
    area: float  # blob area in camera px

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Detection:
        """Rebuild from ``to_dict`` output. Strict: raises on missing keys."""
        return cls(
            t=float(data["t"]),
            cam_x=float(data["cam_x"]),
            cam_y=float(data["cam_y"]),
            strength=float(data["strength"]),
            area=float(data["area"]),
        )


@dataclass(frozen=True)
class ScoreResult:
    """The score of one shot, produced by a Target. Positions are in target mm."""

    hit: bool  # inside any scoring zone
    zone: str  # e.g. "10", "X", "A", "C", "D", "miss"
    points: int
    x_mm: float  # target mm, x right
    y_mm: float  # target mm, y up
    radius_mm: float  # distance from target centre

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScoreResult:
        """Rebuild from ``to_dict`` output. Strict: raises on missing keys."""
        return cls(
            hit=bool(data["hit"]),
            zone=str(data["zone"]),
            points=int(data["points"]),
            x_mm=float(data["x_mm"]),
            y_mm=float(data["y_mm"]),
            radius_mm=float(data["radius_mm"]),
        )


@dataclass(frozen=True)
class Shot:
    """One recorded shot."""

    t: float  # seconds since session start
    screen_x: float  # screen px
    screen_y: float
    score: ScoreResult
    source: str  # "camera", "mouse" or "sim"
    # Added for the moving-target modes. Shots saved before them read as static.
    mode: str = "static"  # "static", "moving" or "jump"
    pattern: str = ""  # "sweep" or "drift" for moving, else ""
    speed_mm_s: float = 0.0  # nominal target speed on the glass; 0 for static and jump
    # Screen px of the target centre used for scoring (in jump mode: the spot).
    # None = the screen centre (old shots).
    target_x: float | None = None
    target_y: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict, with the score nested under ``score``."""
        return {
            "t": self.t,
            "screen_x": self.screen_x,
            "screen_y": self.screen_y,
            "score": self.score.to_dict(),
            "source": self.source,
            "mode": self.mode,
            "pattern": self.pattern,
            "speed_mm_s": self.speed_mm_s,
            "target_x": self.target_x,
            "target_y": self.target_y,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Shot:
        """Rebuild from ``to_dict`` output.

        Strict for the original keys: raises on a missing one. The moving-target
        keys are optional, so a dict written before they existed loads as a
        static shot at the screen centre.
        """
        target_x = data.get("target_x")
        target_y = data.get("target_y")
        return cls(
            t=float(data["t"]),
            screen_x=float(data["screen_x"]),
            screen_y=float(data["screen_y"]),
            score=ScoreResult.from_dict(data["score"]),
            source=str(data["source"]),
            mode=str(data.get("mode", "static")),
            pattern=str(data.get("pattern", "")),
            speed_mm_s=float(data.get("speed_mm_s", 0.0)),
            target_x=None if target_x is None else float(target_x),
            target_y=None if target_y is None else float(target_y),
        )


@dataclass
class DisplayProfile:
    """One physical display (the monitor, later the TV)."""

    name: str
    width_px: int
    height_px: int
    width_mm: float  # physical width of the lit area
    height_mm: float

    @property
    def px_per_mm(self) -> float:
        """Screen pixels per millimetre of glass (width_px / width_mm)."""
        return self.width_px / self.width_mm

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Any, name: str | None = None) -> DisplayProfile | None:
        """Rebuild from a dict, or return None if it is not a usable display.

        ``name`` (the key in the settings file) wins over a ``name`` inside ``data``.
        A profile needs all four sizes, each a positive number.
        """
        if not isinstance(data, dict):
            return None
        profile_name = name if name is not None else data.get("name")
        if not isinstance(profile_name, str) or not profile_name:
            return None
        width_px = _coerce(data.get("width_px"), 0)
        height_px = _coerce(data.get("height_px"), 0)
        width_mm = _coerce(data.get("width_mm"), 0.0)
        height_mm = _coerce(data.get("height_mm"), 0.0)
        if min(width_px, height_px) <= 0 or min(width_mm, height_mm) <= 0:
            return None
        return cls(profile_name, width_px, height_px, width_mm, height_mm)


def default_display() -> DisplayProfile:
    """Return a fresh copy of the placeholder ``monitor`` profile."""
    return DisplayProfile(
        name=DEFAULT_DISPLAY_NAME,
        width_px=DEFAULT_DISPLAY_WIDTH_PX,
        height_px=DEFAULT_DISPLAY_HEIGHT_PX,
        width_mm=DEFAULT_DISPLAY_WIDTH_MM,
        height_mm=DEFAULT_DISPLAY_HEIGHT_MM,
    )


def default_displays() -> dict[str, DisplayProfile]:
    """Return the default ``displays`` dict: one profile named ``monitor``."""
    return {DEFAULT_DISPLAY_NAME: default_display()}


@dataclass
class DetectParams:
    """Laser flash detection settings. Every field is tunable from the UI and saved."""

    sensitivity: float = 0.5  # 0 = least sensitive, 1 = most; maps onto the thresholds below
    min_brightness_jump: int = 40  # 0..255 rise over the background model
    red_dominance: float = 1.3  # R must exceed max(G,B) by this ratio; 0 turns the colour test off
    min_area_px: int = 2
    max_area_px: int = 1500
    refractory_s: float = 0.25  # one shot per pull: ignore new flashes for this long
    max_flash_frames: int = 12  # a spot lit longer than this is not a shot (reflection, lamp)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> DetectParams:
        """Rebuild from a dict. Tolerant: bad or missing values become defaults."""
        return cls(**_scalar_fields_from(cls, data))


@dataclass
class Settings:
    """Everything the app remembers between runs (stored as settings.json)."""

    camera_name: str = "HD Pro Webcam C920"
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30
    shooter_distance_m: float = 3.0  # shooter to screen; unknown, user sets it
    simulated_range_m: float = 7.0
    target_id: str = "bullseye"
    active_display: str = "monitor"
    displays: dict[str, DisplayProfile] = field(default_factory=default_displays)
    detect: DetectParams = field(default_factory=DetectParams)
    safety_acknowledged: bool = False
    # Added for the app. Old settings files without them load with these defaults.
    display_index: int = -1  # which screen to go full screen on; -1 = the largest one
    bullet_diameter_mm: float = 9.0  # size of the hole used for line touches
    sim_flash_ms: int = 100  # how long a simulated flash (test mode) stays on screen
    target_brightness: float = 0.6  # 0.3..1.0: dims the drawn target so the camera does not clip
    lock_exposure: bool = True  # lock camera exposure and focus when a session starts
    # Added later: take the exposure lock on a light grey reference field, not on the
    # dark training picture, so the white of a target does not clip in the camera.
    exposure_reference: bool = True
    # Added for the moving-target modes. Old settings files load with these defaults.
    training_mode: str = "static"  # one of TRAINING_MODES
    motion_pattern: str = "sweep"  # one of MOTION_PATTERNS
    motion_speed: str = "medium"  # one of MOTION_SPEEDS
    # Jump mode: 0 = jump after every shot, hit or miss; 1..10 = jump after that
    # many hits on the spot (misses do not count).
    jump_after_hits: int = 0
    # Display lag plus camera time-stamp offset: a camera shot is scored against
    # the target position drawn at ``Detection.t - motion_delay_ms``.
    motion_delay_ms: float = DEFAULT_MOTION_DELAY_MS
    # Added for Jump mode's small circle. Old settings files load with these defaults.
    jump_target: str = "circle"  # one of JUMP_TARGETS
    # Real diameter of the small circle in mm (whole mm are used), drawn like every
    # target at its true apparent size for the simulated range.
    jump_circle_mm: float = DEFAULT_JUMP_CIRCLE_MM
    # Added for a TV as the target screen. Old settings files load with these defaults.
    # The pixel size of the screen chosen in Settings or with --display (0 = none
    # remembered): displays reorder when a TV is plugged in, so the size finds it again.
    display_width_px: int = 0
    display_height_px: int = 0
    # Percent of the width and height a TV crops at each edge (overscan); 0 = none.
    overscan_pct: float = 0.0

    def display(self) -> DisplayProfile:
        """Return the active display profile.

        Falls back to the first stored profile, then to the placeholder, so a
        stale ``active_display`` name never raises.
        """
        if self.active_display in self.displays:
            return self.displays[self.active_display]
        if self.displays:
            return next(iter(self.displays.values()))
        return default_display()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict."""
        out: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            if f.name == "displays":
                out[f.name] = {name: p.to_dict() for name, p in self.displays.items()}
            elif f.name == "detect":
                out[f.name] = self.detect.to_dict()
            else:
                out[f.name] = getattr(self, f.name)
        return out

    @classmethod
    def from_dict(cls, data: Any) -> Settings:
        """Rebuild from a dict. Tolerant: bad or missing values become defaults.

        Display entries that are not usable are dropped; if none are left the
        default ``monitor`` profile is used.
        """
        if not isinstance(data, dict):
            return cls()
        settings = cls(**_scalar_fields_from(cls, data, skip=("displays", "detect")))
        if settings.training_mode not in TRAINING_MODES:
            settings.training_mode = "static"
        if settings.motion_pattern not in MOTION_PATTERNS:
            settings.motion_pattern = "sweep"
        if settings.motion_speed not in MOTION_SPEEDS:
            settings.motion_speed = "medium"
        if not 0 <= settings.jump_after_hits <= JUMP_AFTER_HITS_MAX:
            settings.jump_after_hits = 0
        if not 0.0 <= settings.motion_delay_ms <= MOTION_DELAY_MS_MAX:
            settings.motion_delay_ms = DEFAULT_MOTION_DELAY_MS
        if settings.jump_target not in JUMP_TARGETS:
            settings.jump_target = "circle"
        if not JUMP_CIRCLE_MM_MIN <= settings.jump_circle_mm <= JUMP_CIRCLE_MM_MAX:
            settings.jump_circle_mm = DEFAULT_JUMP_CIRCLE_MM
        if not 0.0 <= settings.overscan_pct <= OVERSCAN_PCT_MAX:
            settings.overscan_pct = 0.0
        if settings.display_width_px < 0 or settings.display_height_px < 0:
            settings.display_width_px = settings.display_height_px = 0
        settings.detect = DetectParams.from_dict(data.get("detect"))
        raw_displays = data.get("displays")
        if isinstance(raw_displays, dict):
            displays: dict[str, DisplayProfile] = {}
            for name, raw in raw_displays.items():
                profile = DisplayProfile.from_dict(raw, name=name)
                if profile is not None:
                    displays[name] = profile
            if displays:
                settings.displays = displays
        return settings
