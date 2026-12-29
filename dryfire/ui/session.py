"""The training session's logic: no window, no camera, so it can be tested alone.

A :class:`SessionController` owns the target, its place and scale on the screen,
the list of shots and the history row. Screen positions come in from three
places and all end in the same scoring call:

* a mouse click (``source="mouse"``),
* the camera pipeline (``source="camera"``),
* the camera pipeline seeing a *simulated flash* that the app drew itself
  (``source="sim"``). A simulated flash is never scored where it was drawn: only
  the camera's detection of it counts, and the distance between the two is kept
  so that the whole chain (camera, detection, calibration) can be checked
  without the laser cartridge.

The controller also owns the target's movement. ``training_mode`` is "static"
(the target stays at the screen centre, exactly as before), "moving" (it
follows a path from :mod:`dryfire.motion`) or "jump" (it sits on a spot and
jumps to another after a shot). The screen asks :meth:`target_centre_at` where
to draw, and tells the controller after every flip where the target was drawn
(:meth:`frame_flipped`). A shot is scored against where the target was **on the
glass at the moment of the flash**:

* a mouse click against the position in the latest flipped frame,
* a camera or simulated shot against the drawn position at
  ``Detection.t - delay``, where ``delay`` is ``Settings.motion_delay_ms`` for a
  real camera and :data:`FAKE_CAMERA_DELAY_S` for the fake one.

Jump mode: after a shot the result stays on the old spot for
``motion.JUMP_RESULT_HOLD_S``, then the target jumps. A second shot during that
hold is scored against the old spot and does not restart the hold. A shot whose
flash was before the jump is scored against the old spot even when the camera
reports it after the jump, and it does not count as a shot at the new spot.

Use with an unloaded firearm only, with no ammunition in the room.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass

from dryfire import motion
from dryfire.geometry import FitResult, fit_on_display, px_per_target_mm, target_mm_to_screen
from dryfire.history import HistoryError, HistoryStore
from dryfire.scoring import Tally, score_screen_hit, tally_for_target
from dryfire.stats import GroupStats, group_stats
from dryfire.targets import Circle, Target, circle_id, get_target
from dryfire.types import (
    DEFAULT_JUMP_CIRCLE_MM,
    JUMP_CIRCLE_MM_MAX,
    JUMP_CIRCLE_MM_MIN,
    MOTION_PATTERNS,
    MOTION_SPEEDS,
    DisplayProfile,
    Settings,
    Shot,
)

SIM_MATCH_BEFORE_S = 0.10
"""A detection may be stamped this long before the flash was drawn (clock jitter)."""
SIM_MATCH_AFTER_S = 0.60
"""...or this long after it went out (monitor and camera delay)."""

MODE_MOUSE = "mouse"
MODE_CAMERA = "camera"

TRAINING_STATIC = "static"
TRAINING_MOVING = "moving"
TRAINING_JUMP = "jump"

FAKE_CAMERA_DELAY_S = 0.040
"""Scoring delay of the fake camera: from a flash asked for to the stamp of the frame showing it.

A flash (and each new target position) is handed to the capture thread, which
takes it in when it has finished the frame in hand (about 12 ms after that
frame's stamp) and shows it in the next frame, stamped 33 ms after the last:
between about 20 and 55 ms, 40 ms in the middle (measured 2026-12-09: median
42 ms). ``tests/test_ui_motion.py`` measures it again. It says nothing about a
real camera: that is ``Settings.motion_delay_ms``.
"""

SAME_SPOT_PX = 2.0
"""Jump mode: a shot scored within this of the present spot counts as fired at it."""

FLASH_BESIDE_MIN_MM = 8.0
"""Jump mode's small circle: a simulated flash (F, A) is drawn at least this far, on the glass,
from the circle's edge: the 3 mm radius of the dot, the circle's edge line and some room."""

COLOUR_TEST_OFF = (
    "The colour test is off (Settings, Detection, red dominance 0). A target that moves or "
    "jumps is then taken for shots. Set red dominance above 0 for this mode."
)


def target_size_px(target: Target, scale: float) -> tuple[float, float]:
    """Return the drawn width and height of the whole target in screen px."""
    return (target.size_mm[0] * scale, target.size_mm[1] * scale)


def motion_bounds(
    target: Target,
    scale: float,
    screen_size: tuple[int, int],
    hud_margin_px: float = 0.0,
    inset: tuple[int, int] = (0, 0),
) -> motion.Bounds:
    """Return where the target centre may be: on screen and out of the calibration margins.

    With ``hud_margin_px`` the target also keeps that far from the top and
    bottom edges (the text of the training screen), but only if that still
    leaves it room to move up and down; otherwise the calibration margin
    alone is used. The room sideways is the same either way. ``inset`` (x, y px) is
    the strip a TV crops at each edge: the calibration margin is measured inside it.
    """
    size = target_size_px(target, scale)
    inset_x, inset_y = max(0, int(inset[0])), max(0, int(inset[1]))
    if inset_x or inset_y:
        inner = (int(screen_size[0]) - 2 * inset_x, int(screen_size[1]) - 2 * inset_y)
        margin = motion.calibration_margin_px(inner)
    else:
        margin = motion.calibration_margin_px(screen_size)
    margin_x, margin_y = margin + inset_x, margin + inset_y
    plain = motion.centre_bounds(screen_size, size, margin_x, margin_y)
    if hud_margin_px <= margin_y:
        return plain
    roomy = motion.centre_bounds(screen_size, size, margin_x, max(hud_margin_px, margin_y))
    return roomy if roomy.can_move_y else plain


def inset_for(settings: Settings, screen_size: tuple[int, int]) -> tuple[int, int]:
    """Return the strip (x, y px) kept clear at each edge for the TV's overscan setting."""
    from dryfire.displays import overscan_inset_px

    return overscan_inset_px(screen_size, settings.overscan_pct)


def mode_problem(
    settings: Settings, display: DisplayProfile, screen_size: tuple[int, int], mode: str
) -> str | None:
    """Return why ``mode`` cannot be used with the chosen target and distances, or None."""
    if mode == TRAINING_STATIC:
        return None
    target = session_target(settings, mode)
    scale = px_per_target_mm(display, settings.shooter_distance_m, settings.simulated_range_m)
    size = (int(screen_size[0]), int(screen_size[1]))
    bounds = motion_bounds(target, scale, size, 0.0, inset_for(settings, size))
    return motion.motion_problem(mode, settings.motion_pattern, bounds)


class GlidePath:
    """From where the target is now, straight to the start of a new path, then along it.

    Used when the pattern or the speed changes in a session, so the target
    never leaps: it travels at the new speed to the screen centre (where every
    path starts) and carries on from there. ``t0`` is the motion time of the change.
    """

    def __init__(
        self, start: motion.Point, path: motion.Path, speed_px_s: float, t0: float
    ) -> None:
        self.start = (float(start[0]), float(start[1]))
        self.path = path
        self.t0 = float(t0)
        self.join = path.position(0.0)
        distance = math.dist(self.start, self.join)
        self.glide_s = distance / speed_px_s if speed_px_s > 0.0 else 0.0

    def position(self, t: float) -> motion.Point:
        """Return the target centre at motion time ``t`` seconds."""
        dt = t - self.t0
        if dt >= self.glide_s:
            return self.path.position(dt - self.glide_s)
        f = max(0.0, dt) / self.glide_s
        return (
            self.start[0] + (self.join[0] - self.start[0]) * f,
            self.start[1] + (self.join[1] - self.start[1]) * f,
        )


def working_display(
    settings: Settings, screen_size: tuple[int, int], fullscreen: bool
) -> tuple[DisplayProfile, bool]:
    """Return the display profile to draw with, and whether the stored one was changed.

    The pixel size always comes from the real surface; the stored profile's job
    is the physical size in mm. Full screen: if the stored pixel size differs it
    is corrected in place (mm kept) and ``True`` is returned so the caller can
    save. In a window the stored profile is left alone and a temporary profile
    with the same pixels per mm is returned, so sizes on the glass stay right.
    """
    stored = settings.display()
    if stored.name not in settings.displays:
        settings.displays[stored.name] = stored
        settings.active_display = stored.name
    width, height = int(screen_size[0]), int(screen_size[1])
    if fullscreen:
        if (stored.width_px, stored.height_px) == (width, height):
            return stored, False
        stored.width_px, stored.height_px = width, height
        return stored, True
    ppm = stored.px_per_mm
    return DisplayProfile(stored.name, width, height, width / ppm, height / ppm), False


def load_target(settings: Settings) -> Target:
    """Return the chosen target, or the bullseye if the stored id is unknown."""
    try:
        return get_target(settings.target_id, settings.bullet_diameter_mm)
    except (KeyError, ValueError):
        return get_target("bullseye")


def jump_circle_mm(settings: Settings) -> int:
    """Return the diameter of Jump mode's small circle in whole mm (the default if unusable)."""
    size = settings.jump_circle_mm
    if not (
        isinstance(size, int | float)
        and math.isfinite(size)
        and JUMP_CIRCLE_MM_MIN <= size <= JUMP_CIRCLE_MM_MAX
    ):
        size = DEFAULT_JUMP_CIRCLE_MM
    return int(round(size))


def uses_jump_circle(settings: Settings, training_mode: str) -> bool:
    """True when a session in ``training_mode`` shoots at Jump mode's small circle."""
    return training_mode == TRAINING_JUMP and settings.jump_target != "selected"


def session_target(settings: Settings, training_mode: str) -> Target:
    """Return the target a session in ``training_mode`` uses.

    Static and Moving: the target chosen in Settings. Jump: the small circle of
    ``Settings.jump_circle_mm`` (id ``circle-<mm>``), unless ``jump_target`` is
    "selected", which gives the chosen target as well.
    """
    if not uses_jump_circle(settings, training_mode):
        return load_target(settings)
    return get_target(circle_id(jump_circle_mm(settings)), settings.bullet_diameter_mm)


def jump_target_text(settings: Settings) -> str:
    """Return what Jump mode shoots at, e.g. "small circle, 75 mm" or the chosen target's name."""
    if uses_jump_circle(settings, TRAINING_JUMP):
        return f"small circle, {jump_circle_mm(settings)} mm"
    return load_target(settings).name


def fit_message(target: Target, fit: FitResult, settings: Settings) -> str | None:
    """Return a plain warning when the target does not fit the screen, else None."""
    if fit.fits:
        return None
    return (
        f"{target.name} does not fit the screen at a simulated "
        f"{settings.simulated_range_m:g} m from {settings.shooter_distance_m:g} m. "
        f"The shortest simulated range that fits is {math.ceil(fit.nearest_range_m * 10) / 10:g} m."
    )


@dataclass(frozen=True)
class SimFlash:
    """A red dot the app drew to stand in for the laser."""

    number: int
    screen_xy: tuple[float, float]
    t_on: float  # time.monotonic() when it appeared
    duration_s: float


@dataclass(frozen=True)
class ShotRecord:
    """One scored shot with what the screen needs to show about it."""

    number: int  # 1 = first shot of the session
    string: int  # 1 = first string
    shot: Shot
    sim_error_px: float | None = None  # sim shots: drawn position to detected position
    sim_error_mm: float | None = None  # the same on the glass
    sim_xy: tuple[float, float] | None = None  # sim shots: where the dot was drawn
    counted: bool = True  # jump mode: False for a late report of a shot at an earlier spot

    @property
    def offset_px(self) -> tuple[float, float]:
        """Where the shot landed relative to the target centre it was scored against, px."""
        shot = self.shot
        if shot.target_x is None or shot.target_y is None:
            return (0.0, 0.0)
        return (shot.screen_x - shot.target_x, shot.screen_y - shot.target_y)


class SessionController:
    """One training session: scoring, strings, simulated flashes and the history row."""

    def __init__(
        self,
        settings: Settings,
        display: DisplayProfile,
        screen_size: tuple[int, int],
        store: HistoryStore | None,
        *,
        mode: str = MODE_MOUSE,
        test_camera: bool = False,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
        training_mode: str | None = None,
        hud_margin_px: float = 0.0,
        scoring_delay_s: float | None = None,
    ) -> None:
        """``test_camera`` marks a fake camera: its shots are stored as test (sim) shots.

        ``training_mode`` ("static", "moving", "jump") defaults to the one in
        ``settings``. ``hud_margin_px`` keeps a moving target clear of the
        screen's text at the top and bottom when there is room. ``scoring_delay_s``
        overrides the delay used for camera shots (None: the fake camera's own
        for ``test_camera``, else ``settings.motion_delay_ms``).
        """
        self.settings = settings
        self.display = display
        self.screen_size = (int(screen_size[0]), int(screen_size[1]))
        self.store = store
        self.mode = mode
        self.test_camera = test_camera
        self.clock = clock
        self.rng = rng or random.Random()
        wanted_mode = training_mode or settings.training_mode
        # Jump has a target of its own (the small circle) unless Settings says otherwise.
        self.target = session_target(settings, wanted_mode)
        self.jump_circle = uses_jump_circle(settings, wanted_mode)
        self.scale = px_per_target_mm(
            display, settings.shooter_distance_m, settings.simulated_range_m
        )
        self.centre = (self.screen_size[0] / 2.0, self.screen_size[1] / 2.0)
        self.inset = inset_for(settings, self.screen_size)
        self.fit = fit_on_display(
            self.target.size_mm, display, settings.shooter_distance_m, settings.simulated_range_m,
            max(self.inset),
        )
        self.records: list[ShotRecord] = []
        self.string = 1
        self.session_id: int | None = None
        self.t0 = clock()
        self.ended = False
        self.save_error: str | None = None
        self.pending_sim: list[SimFlash] = []
        self.sim_drawn = 0
        self.sim_missed = 0
        self._scoring_delay_s = scoring_delay_s
        self._setup_motion(wanted_mode, hud_margin_px)

    # ------------------------------------------------------------------ movement

    def _setup_motion(self, wanted: str, hud_margin_px: float) -> None:
        s = self.settings
        if wanted not in (TRAINING_STATIC, TRAINING_MOVING, TRAINING_JUMP):
            wanted = TRAINING_STATIC
        self.wanted_mode = wanted
        self.target_px = target_size_px(self.target, self.scale)
        self.bounds = motion_bounds(
            self.target, self.scale, self.screen_size, hud_margin_px, self.inset
        )
        # Why the target stays still although moving or jump was asked for, or None.
        self.motion_note = motion.motion_problem(wanted, s.motion_pattern, self.bounds)
        self.training_mode = TRAINING_STATIC if self.motion_note else wanted
        self.history = motion.PositionHistory()
        self.motion_clock = motion.MotionClock()
        self.path: motion.Path = motion.StillPath(self.centre)
        self.chooser: motion.JumpChooser | None = None
        self.spot: motion.Point = self.centre
        self.hits_at_spot: list[bool] = []
        self.jump_due: float | None = None
        self.jumps = 0
        if self.training_mode == TRAINING_MOVING:
            self.path = self._new_path()
        elif self.training_mode == TRAINING_JUMP:
            self.chooser = motion.JumpChooser(self.bounds, self.target_px, self.rng.getrandbits(32))
            self.spot = self.chooser.current

    def _new_path(self) -> motion.Path:
        s = self.settings
        speed = motion.speed_px_s(s.motion_speed, self.display.px_per_mm)
        return motion.make_path(s.motion_pattern, speed, self.bounds, self.rng.getrandbits(32))

    @property
    def animated(self) -> bool:
        """True when the target moves or jumps (the screen then draws it every frame)."""
        return self.training_mode != TRAINING_STATIC

    @property
    def pattern(self) -> str:
        """The pattern of a moving target ("sweep" or "drift"), "" in the other modes."""
        return self.settings.motion_pattern if self.training_mode == TRAINING_MOVING else ""

    @property
    def speed_mm_s(self) -> float:
        """The nominal speed of a moving target on the glass, 0 in the other modes."""
        if self.training_mode != TRAINING_MOVING:
            return 0.0
        return motion.speed_mm_s(self.settings.motion_speed)

    @property
    def scoring_delay_s(self) -> float:
        """Seconds between a flash on the glass and its camera time stamp, as used for scoring."""
        if self._scoring_delay_s is not None:
            return self._scoring_delay_s
        if self.test_camera:
            return FAKE_CAMERA_DELAY_S
        return max(0.0, self.settings.motion_delay_ms / 1000.0)

    @property
    def motion_paused(self) -> bool:
        """True while the target is held still (camera settling, calibration, camera lost)."""
        return self.motion_clock.paused

    def pause_motion(self, now: float | None = None) -> None:
        """Hold the target where it is; a jump that falls due waits too."""
        self.motion_clock.pause(self.clock() if now is None else now)

    def resume_motion(self, now: float | None = None) -> None:
        """Let the target move (or jump) again from where it stopped."""
        self.motion_clock.resume(self.clock() if now is None else now)

    def advance(self, now: float | None = None) -> bool:
        """Jump mode: make the jump that has fallen due. Returns True when the spot changed."""
        if self.training_mode != TRAINING_JUMP or self.jump_due is None or self.motion_paused:
            return False
        now = self.clock() if now is None else now
        if now < self.jump_due or self.chooser is None:
            return False
        self.jump_due = None
        self.spot = self.chooser.next()
        self.hits_at_spot = []
        self.jumps += 1
        return True

    def target_centre_at(self, now: float | None = None) -> motion.Point:
        """Return where the target centre is to be drawn at app time ``now`` (screen px)."""
        if self.training_mode == TRAINING_MOVING:
            now = self.clock() if now is None else now
            return self.path.position(self.motion_clock.time(now))
        if self.training_mode == TRAINING_JUMP:
            return self.spot
        return self.centre

    def frame_flipped(self, t: float, xy: motion.Point | None = None) -> None:
        """Note that the frame flipped at app time ``t`` showed the target centre at ``xy``.

        Call it after every flip while the target moves or jumps. ``xy`` is the
        centre as drawn (None: where :meth:`target_centre_at` puts it at ``t``).
        """
        if not self.animated:
            return
        xy = self.target_centre_at(t) if xy is None else (float(xy[0]), float(xy[1]))
        last = self.history.latest()
        jumped = self.training_mode == TRAINING_JUMP and last is not None and last != xy
        self.history.add(t, xy, jump=jumped)

    def present_centre(self) -> motion.Point:
        """Return where the target is on the screen now: the latest flipped frame."""
        if not self.animated:
            return self.centre
        return self.history.latest() or self.target_centre_at()

    def scoring_centre(self, t: float, source: str) -> motion.Point:
        """Return the target centre a shot is scored against.

        ``t`` is the flash time (camera and sim shots: ``Detection.t``). A mouse
        click is scored against the latest flipped frame; a camera or sim shot
        against the frame that was on the glass at ``t`` minus the scoring delay.
        """
        if not self.animated:
            return self.centre
        if source == "mouse":
            found = self.history.latest()
        else:
            found = self.history.at(t - self.scoring_delay_s)
        return found if found is not None else self.target_centre_at()

    def set_motion(
        self, pattern: str | None = None, speed: str | None = None, now: float | None = None
    ) -> str | None:
        """Moving mode: change the pattern or the speed in the session.

        The new values are written to ``settings`` (the caller saves them). The
        target glides from where it is to the start of the new path, so it never
        leaps. Returns a plain message if the change cannot be made, else None.
        """
        if self.training_mode != TRAINING_MOVING:
            return "The pattern and the speed only apply to a moving target."
        s = self.settings
        pattern = s.motion_pattern if pattern is None else pattern
        speed = s.motion_speed if speed is None else speed
        if pattern not in MOTION_PATTERNS or speed not in MOTION_SPEEDS:
            return "Unknown pattern or speed."
        problem = motion.motion_problem(TRAINING_MOVING, pattern, self.bounds)
        if problem:
            return f"Cannot change the pattern: {problem}."
        if (pattern, speed) == (s.motion_pattern, s.motion_speed):
            return None
        now = self.clock() if now is None else now
        t = self.motion_clock.time(now)
        here = self.path.position(t)
        s.motion_pattern, s.motion_speed = pattern, speed
        px_s = motion.speed_px_s(speed, self.display.px_per_mm)
        self.path = GlidePath(here, self._new_path(), px_s, t)
        return None

    def step_speed(self, direction: int, now: float | None = None) -> str | None:
        """Moving mode: one speed step faster (+1) or slower (-1); stops at the ends."""
        index = MOTION_SPEEDS.index(self.settings.motion_speed)
        index = min(len(MOTION_SPEEDS) - 1, max(0, index + (1 if direction > 0 else -1)))
        return self.set_motion(speed=MOTION_SPEEDS[index], now=now)

    def next_pattern(self, now: float | None = None) -> str | None:
        """Moving mode: switch to the next pattern (side to side, random drift, ...)."""
        index = MOTION_PATTERNS.index(self.settings.motion_pattern)
        return self.set_motion(pattern=MOTION_PATTERNS[(index + 1) % len(MOTION_PATTERNS)], now=now)

    @property
    def jump_counter(self) -> str:
        """Jump mode with "jump after N hits": the hits on this spot, for example "2/3"; else ""."""
        if self.training_mode != TRAINING_JUMP:
            return ""
        return motion.jump_decision(self.settings.jump_after_hits, self.hits_at_spot).counter

    def _jump_rule(self, centre: motion.Point, hit: bool, reported: float) -> bool:
        """Apply the jump rule to a shot scored against ``centre``; return whether it counted."""
        if math.dist(centre, self.spot) > SAME_SPOT_PX:
            return False  # fired at a spot the target has left: scored there, not counted here
        self.hits_at_spot.append(hit)
        decision = motion.jump_decision(self.settings.jump_after_hits, self.hits_at_spot)
        if decision.jump and self.jump_due is None and self.chooser is not None:
            if self.chooser.can_jump:
                self.jump_due = reported + motion.JUMP_RESULT_HOLD_S
        return True

    def marker_xy(self, record: ShotRecord, centre: motion.Point) -> tuple[float, float]:
        """Return where to draw the marker of ``record`` with the target centre at ``centre``.

        Markers are kept in target coordinates, so the marks of a string travel
        with the target. With a still target this is where the flash was.
        """
        shot = record.shot
        if not self.animated:
            return (shot.screen_x, shot.screen_y)
        dx, dy = record.offset_px
        return (centre[0] + dx, centre[1] + dy)

    def sim_marker_xy(self, record: ShotRecord, centre: motion.Point) -> tuple[float, float] | None:
        """Return where to draw the "dot was drawn here" ring of a sim shot, or None."""
        if record.sim_xy is None:
            return None
        if not self.animated:
            return record.sim_xy
        x, y = self.marker_xy(record, centre)
        shot = record.shot
        return (x + record.sim_xy[0] - shot.screen_x, y + record.sim_xy[1] - shot.screen_y)

    # ------------------------------------------------------------------ life cycle

    def start(self) -> None:
        """Open the history row. Safe to call once; shots are saved as they happen."""
        self.t0 = self.clock()
        if self.store is None or self.session_id is not None:
            return
        notes = ""
        if self.mode == MODE_MOUSE:
            notes = "mouse practice"
        elif self.test_camera:
            notes = "fake camera test"
        try:
            self.session_id = self.store.start_session(
                self.target.id,
                self.settings.simulated_range_m,
                self.settings.shooter_distance_m,
                self.display.name,
                target_name=self.target.name,
                notes=notes,
                mode=self.training_mode,
                pattern=self.pattern,
                speed_mm_s=self.speed_mm_s,
            )
        except HistoryError as exc:
            self.save_error = str(exc)

    def end(self) -> None:
        """Close the history row. Ending twice is harmless."""
        if self.ended:
            return
        self.ended = True
        if self.store is not None and self.session_id is not None:
            try:
                self.store.end_session(self.session_id)
            except HistoryError as exc:
                self.save_error = str(exc)

    def new_string(self) -> None:
        """Start a new string: the markers are cleared, the session goes on."""
        if self.string_records():
            self.string += 1

    # ------------------------------------------------------------------ hits

    def mouse_hit(self, screen_xy: tuple[float, float], now: float | None = None) -> ShotRecord:
        """Score a mouse click at ``screen_xy``."""
        t = self.clock() if now is None else now
        return self._add(screen_xy, t, "mouse", reported=t)

    def camera_hit(self, screen_xy: tuple[float, float], t: float) -> ShotRecord:
        """Score a flash the camera saw at ``screen_xy``; ``t`` is the flash start.

        If the app drew a simulated flash at that moment the shot is a ``sim``
        shot and carries the distance from where the dot was drawn.
        """
        flash = self._match_sim(t)
        if flash is None:
            return self._add(screen_xy, t, "sim" if self.test_camera else "camera")
        error = math.dist(screen_xy, flash.screen_xy)
        return self._add(screen_xy, t, "sim", error, flash.screen_xy)

    def _add(
        self,
        screen_xy: tuple[float, float],
        t: float,
        source: str,
        sim_error_px: float | None = None,
        sim_xy: tuple[float, float] | None = None,
        reported: float | None = None,
    ) -> ShotRecord:
        centre = self.scoring_centre(t, source)
        shot = score_screen_hit(
            self.target, screen_xy, centre, self.scale, max(0.0, t - self.t0), source,
            mode=self.training_mode, pattern=self.pattern, speed_mm_s=self.speed_mm_s,
        )  # fmt: skip
        counted = True
        if self.training_mode == TRAINING_JUMP:
            reported = self.clock() if reported is None else reported
            counted = self._jump_rule(centre, shot.score.hit, reported)
        record = ShotRecord(
            number=len(self.records) + 1,
            string=self.string,
            shot=shot,
            sim_error_px=sim_error_px,
            sim_error_mm=None if sim_error_px is None else sim_error_px / self.display.px_per_mm,
            sim_xy=sim_xy,
            counted=counted,
        )
        self.records.append(record)
        if self.store is not None and self.session_id is not None:
            try:
                self.store.add_shot(self.session_id, shot)
            except HistoryError as exc:  # keep training; the screen shows the problem
                self.save_error = str(exc)
        return record

    # ------------------------------------------------------------------ simulated flash

    def sim_flash(
        self, screen_xy: tuple[float, float], duration_s: float, t_on: float | None = None
    ) -> SimFlash:
        """Note that a simulated flash has just been drawn at ``screen_xy``."""
        self.sim_drawn += 1
        flash = SimFlash(
            number=self.sim_drawn,
            screen_xy=(float(screen_xy[0]), float(screen_xy[1])),
            t_on=self.clock() if t_on is None else t_on,
            duration_s=float(duration_s),
        )
        self.pending_sim.append(flash)
        return flash

    def _match_sim(self, t: float) -> SimFlash | None:
        for flash in self.pending_sim:
            if flash.t_on - SIM_MATCH_BEFORE_S <= t <= flash.t_on + flash.duration_s + (
                SIM_MATCH_AFTER_S
            ):
                self.pending_sim.remove(flash)
                return flash
        return None

    def expire_sim(self, now: float | None = None) -> list[SimFlash]:
        """Drop simulated flashes the camera never reported; return them."""
        now = self.clock() if now is None else now
        # A detection is reported one frame after the flash ends, so allow a little more.
        limit = SIM_MATCH_AFTER_S + 0.4
        gone = [f for f in self.pending_sim if now > f.t_on + f.duration_s + limit]
        for flash in gone:
            self.pending_sim.remove(flash)
        self.sim_missed += len(gone)
        return gone

    def random_point(self) -> tuple[float, float]:
        """Return a random screen point on or near the target where it is now, inside the screen.

        Jump mode's small circle: a point on the dark beside it (see
        :meth:`point_beside_circle`), because a simulated flash on the bright
        circle itself cannot be seen by the camera.
        """
        if self.jump_circle and self.training_mode == TRAINING_JUMP:
            return self.point_beside_circle()
        half_w = self.target.size_mm[0] / 2.0
        half_h = self.target.size_mm[1] / 2.0
        x_mm = self.rng.uniform(-half_w, half_w) * 0.9
        y_mm = self.rng.uniform(-half_h, half_h) * 0.9
        x, y = target_mm_to_screen((x_mm, y_mm), self.present_centre(), self.scale)
        margin = 20.0
        x = min(max(x, margin), self.screen_size[0] - margin)
        y = min(max(y, margin), self.screen_size[1] - margin)
        return x, y

    def circle_radius_px(self) -> float | None:
        """Return the drawn radius of a plain circle target in screen px, else None."""
        shape = self.target.zones[0].shape
        if len(self.target.zones) != 1 or not isinstance(shape, Circle):
            return None
        return shape.r_mm * self.scale

    def point_beside_circle(self) -> tuple[float, float]:
        """Return a random point on the dark beside the small circle, where it is now.

        The point is between ``FLASH_BESIDE_MIN_MM`` on the glass and about one
        circle diameter from the circle's edge, in any direction, and inside the
        screen. A flash there is a miss close to the circle: it shows that the
        camera sees flashes and how far from the centre they are scored.
        """
        radius = self.circle_radius_px() or max(self.target_px) / 2.0
        near = FLASH_BESIDE_MIN_MM * self.display.px_per_mm
        far = max(2.0 * radius, 2.0 * near)
        cx, cy = self.present_centre()
        margin = 20.0
        width, height = self.screen_size
        best: tuple[float, float] | None = None
        for _ in range(40):
            angle = self.rng.uniform(0.0, 2.0 * math.pi)
            reach = radius + self.rng.uniform(near, far)
            x, y = cx + reach * math.cos(angle), cy + reach * math.sin(angle)
            if margin <= x <= width - margin and margin <= y <= height - margin:
                return x, y
            best = (x, y)
        # No room on any side tried (a circle that fills the screen): as near as the screen lets.
        x, y = best if best is not None else (cx, cy)
        return min(max(x, margin), width - margin), min(max(y, margin), height - margin)

    # ------------------------------------------------------------------ figures

    def string_records(self) -> list[ShotRecord]:
        """Return the shots of the current string."""
        return [r for r in self.records if r.string == self.string]

    def last(self) -> ShotRecord | None:
        """Return the latest shot, or None."""
        return self.records[-1] if self.records else None

    def tally(self, whole_session: bool = False) -> Tally:
        """Shots, hits and points of the current string (or of the whole session)."""
        records = self.records if whole_session else self.string_records()
        return tally_for_target([r.shot for r in records], self.target)

    def group(self, whole_session: bool = False) -> GroupStats:
        """Group statistics of the current string (or of the whole session), target mm."""
        records = self.records if whole_session else self.string_records()
        points = [(r.shot.score.x_mm, r.shot.score.y_mm) for r in records]
        return group_stats(points, self.settings.simulated_range_m)

    def test_only(self) -> bool:
        """True when the session has shots and all are mouse or sim shots."""
        return bool(self.records) and all(r.shot.source != "camera" for r in self.records)
