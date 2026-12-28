"""Where a moving or jumping target is, as a function of time.

Pure Python: no pygame, no cv2, no numpy. Everything here is deterministic, so
the position at any past time can be worked out again and tested.

How the pieces fit (the session does the wiring)::

    margin = calibration_margin_px(screen_size)
    bounds = centre_bounds(screen_size, target_size_px, margin)
    problem = motion_problem(settings.training_mode, settings.motion_pattern, bounds)
    path = make_path(pattern, speed_px_s(settings.motion_speed, display.px_per_mm), bounds, seed)
    clock = MotionClock()            # starts paused: the target waits at the screen centre
    history = PositionHistory()

    clock.resume(now)                # camera settled: start moving
    xy = path.position(clock.time(now))     # each frame, then draw the target at xy
    history.add(flip_time, xy)              # after the flip
    spot = history.at(detection.t - delay)  # scoring: where the target was at the flash

Coordinates are screen pixels, x right and y down, as everywhere in the UI.
Times are seconds; ``PositionHistory`` takes the app clock (``time.monotonic()``),
paths take *motion time* from a ``MotionClock`` (which stops while paused).
"""

from __future__ import annotations

import bisect
import math
import random
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from dryfire.types import JUMP_AFTER_HITS_MAX, MOTION_PATTERNS, MOTION_SPEEDS

Point = tuple[float, float]

# Speed of the target on the glass, mm per second. See ``speed_mm_s``.
SPEEDS_MM_S: dict[str, float] = {"slow": 50.0, "medium": 100.0, "fast": 200.0}

# Sweep: time taken to turn round at a bound (from full speed one way to full
# speed the other way), with constant deceleration. Shortened by itself when the
# room to move is very small.
SWEEP_TURN_S = 0.3

# Drift: the direction changes after a random time in this range, seconds.
DRIFT_LEG_MIN_S = 2.0
DRIFT_LEG_MAX_S = 5.0
# Drift: each change turns the heading by an angle in this range, either way, so a
# change is always visible and never a plain reversal.
DRIFT_TURN_MIN_DEG = 30.0
DRIFT_TURN_MAX_DEG = 150.0

# An axis counts as free to move only if the target centre can travel at least this
# fraction of the target's own size on that axis (and at least MIN_TRAVEL_PX).
MIN_TRAVEL_FRACTION = 0.1
MIN_TRAVEL_PX = 2.0

# Jump mode: how long the result of a shot stays on the old spot before the target
# jumps (the session does the timing).
JUMP_RESULT_HOLD_S = 0.7
# Jump mode: a new spot is at least this fraction of the bounds diagonal away ...
JUMP_MIN_DIAGONAL_FRACTION = 1.0 / 3.0
# ... and at least one target size away when there is room, but never more than
# this fraction of the diagonal, so that a far enough spot exists from anywhere.
JUMP_MAX_DIAGONAL_FRACTION = 0.4

TOO_LARGE_TO_MOVE = "target too large to move at this range"
TOO_LARGE_TO_JUMP = "target too large to jump at this range"

# Seconds of drawn positions kept for scoring. Scoring looks back by the camera and
# screen delay (about a tenth of a second), so a few seconds is plenty.
HISTORY_KEEP_S = 5.0

# Formula constants copied from ``calibration.marker_layout`` (which imports cv2 and
# so cannot be imported here). ``tests/test_motion.py`` checks the two agree.
_MARKER_CELLS = 6
_MARKER_HEIGHT_FRACTION = 0.17
_MARKER_WIDTH_FRACTION = 0.115


# --------------------------------------------------------------------------------------
# Speed
# --------------------------------------------------------------------------------------


def speed_mm_s(speed: str) -> float:
    """Return the target speed on the glass in mm per second for "slow", "medium" or "fast".

    An unknown name gives the medium speed.
    """
    return SPEEDS_MM_S.get(speed, SPEEDS_MM_S["medium"])


def speed_px_s(speed: str, px_per_mm: float) -> float:
    """Return the target speed in screen px per second on a display with this px per mm."""
    return speed_mm_s(speed) * float(px_per_mm)


def speed_label(speed: str) -> str:
    """Return the speed in plain words for the user, for example "10 cm/s"."""
    return f"{speed_mm_s(speed) / 10.0:g} cm/s"


# --------------------------------------------------------------------------------------
# Bounds
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Bounds:
    """The rectangle the target **centre** may be in, in screen px.

    On an axis the target cannot move along, the two limits are equal (the screen
    centre) and ``can_move_x`` / ``can_move_y`` is False.
    """

    left: float
    top: float
    right: float
    bottom: float
    can_move_x: bool
    can_move_y: bool

    @property
    def width(self) -> float:
        """Room for the centre to travel sideways, px (0 if it cannot)."""
        return self.right - self.left

    @property
    def height(self) -> float:
        """Room for the centre to travel up and down, px (0 if it cannot)."""
        return self.bottom - self.top

    @property
    def centre(self) -> Point:
        """The middle of the rectangle: always the screen centre."""
        return ((self.left + self.right) / 2.0, (self.top + self.bottom) / 2.0)

    @property
    def diagonal(self) -> float:
        """Length of the rectangle's diagonal, px."""
        return math.hypot(self.width, self.height)

    @property
    def can_move(self) -> bool:
        """True if the target can move on at least one axis."""
        return self.can_move_x or self.can_move_y

    def contains(self, xy: Point, tolerance: float = 1e-6) -> bool:
        """Return True if ``xy`` is inside the rectangle (within ``tolerance`` px)."""
        return (
            self.left - tolerance <= xy[0] <= self.right + tolerance
            and self.top - tolerance <= xy[1] <= self.bottom + tolerance
        )

    def clamp(self, xy: Point) -> Point:
        """Return the point of the rectangle nearest to ``xy``."""
        return (
            min(self.right, max(self.left, xy[0])),
            min(self.bottom, max(self.top, xy[1])),
        )


def calibration_margin_px(screen_size: tuple[int, int]) -> int:
    """Return the width of the strip between the screen edge and the outer calibration markers.

    The same number ``calibration.marker_layout`` uses, without importing cv2:
    a third of the marker side, at least 4 px. Pass the result to ``centre_bounds``.
    """
    width, height = int(screen_size[0]), int(screen_size[1])
    side = int(min(height * _MARKER_HEIGHT_FRACTION, width * _MARKER_WIDTH_FRACTION))
    side -= side % _MARKER_CELLS
    side = max(side, _MARKER_CELLS * 2)
    return max(side // 3, 4)


def centre_bounds(
    screen_size: tuple[int, int],
    target_size_px: tuple[float, float],
    margin_px: float,
    margin_y_px: float | None = None,
) -> Bounds:
    """Return the rectangle the target centre may be in.

    The whole target (``target_size_px`` = drawn width and height) stays on the
    screen and at least ``margin_px`` from every edge. ``margin_y_px``, when
    given, is used for the top and bottom edges instead (the training screen
    has text there). On an axis where the target has no real room (less than a
    tenth of its own size, or under 2 px) it stays at the screen centre. The
    rectangle is always centred on the screen.
    """
    width, height = float(screen_size[0]), float(screen_size[1])
    margin_x = max(0.0, float(margin_px))
    margin_y = margin_x if margin_y_px is None else max(0.0, float(margin_y_px))
    cx, cy = width / 2.0, height / 2.0

    def axis(screen: float, target: float, mid: float, margin: float) -> tuple[float, float, bool]:
        target = max(0.0, float(target))
        low = margin + target / 2.0
        high = screen - margin - target / 2.0
        if high - low < max(MIN_TRAVEL_PX, MIN_TRAVEL_FRACTION * target):
            return mid, mid, False
        return low, high, True

    left, right, move_x = axis(width, target_size_px[0], cx, margin_x)
    top, bottom, move_y = axis(height, target_size_px[1], cy, margin_y)
    return Bounds(left, top, right, bottom, move_x, move_y)


def motion_problem(mode: str, pattern: str, bounds: Bounds) -> str | None:
    """Return a plain message if the target cannot move as asked, else None.

    - "static": never a problem.
    - "moving", "sweep": needs room sideways.
    - "moving", "drift": needs room on at least one axis (with one axis only, it
      drifts along that axis).
    - "jump": needs room on at least one axis.

    When there is a problem the paths and the jump chooser still work: they keep
    the target at the screen centre, so a session can show the message and go on.
    """
    if mode == "moving":
        if pattern == "sweep" and not bounds.can_move_x:
            return TOO_LARGE_TO_MOVE
        if not bounds.can_move:
            return TOO_LARGE_TO_MOVE
    elif mode == "jump" and not bounds.can_move:
        return TOO_LARGE_TO_JUMP
    return None


# --------------------------------------------------------------------------------------
# Paths: position as a function of motion time
# --------------------------------------------------------------------------------------


class Path(Protocol):
    """A target path. ``position(t)`` is exact and repeatable for any ``t``."""

    def position(self, t: float) -> Point:
        """Return the target centre at motion time ``t`` seconds (``t <= 0``: the start)."""
        ...


class StillPath:
    """A target that stays where it is (static mode, or no room to move)."""

    def __init__(self, xy: Point) -> None:
        self._xy = (float(xy[0]), float(xy[1]))

    def position(self, t: float) -> Point:
        """Return the fixed position, whatever the time."""
        return self._xy


class SweepPath:
    """Side to side through the screen centre height at constant speed.

    Starts at the screen centre moving right, runs to the right bound, turns,
    runs to the left bound, and so on: it touches both bounds exactly. Near a
    bound it slows down and speeds up again with constant deceleration (the
    whole turn takes ``SWEEP_TURN_S``, less when the room is very small);
    everywhere else the speed is exactly ``speed_px_s``.
    """

    def __init__(self, speed_px_s: float, bounds: Bounds) -> None:
        self.bounds = bounds
        self.speed_px_s = max(0.0, float(speed_px_s))
        self._centre = bounds.centre
        self._half = bounds.width / 2.0 if bounds.can_move_x else 0.0
        self._moving = self._half > 0.0 and self.speed_px_s > 0.0
        if self._moving:
            v = self.speed_px_s
            # Distance covered while slowing from v to 0 is v * turn / 4.
            self._turn = min(SWEEP_TURN_S, 4.0 * self._half / v)
            self._ease = v * self._turn / 4.0
            self._cruise_s = 2.0 * (self._half - self._ease) / v
            self._half_period = self._cruise_s + self._turn

    @property
    def period_s(self) -> float:
        """Seconds for one full trip (right, left and back to the start); 0 if it cannot move."""
        return 2.0 * self._half_period if self._moving else 0.0

    def position(self, t: float) -> Point:
        """Return the target centre at motion time ``t`` seconds."""
        if not self._moving or t <= 0.0:
            return self._centre
        v = self.speed_px_s
        # ``s`` = time since the start of a rightward cruise at x = -half + ease.
        s = (t + self._cruise_s / 2.0) % (2.0 * self._half_period)
        sign = 1.0
        if s >= self._half_period:
            s -= self._half_period
            sign = -1.0
        if s <= self._cruise_s:
            offset = -self._half + self._ease + v * s
        else:
            w = s - self._cruise_s
            offset = self._half - self._ease + v * w - v * w * w / self._turn
        offset = min(self._half, max(-self._half, offset))
        return (self._centre[0] + sign * offset, self._centre[1])


def _fold(value: float, low: float, high: float) -> float:
    """Reflect ``value`` back and forth between ``low`` and ``high`` (a triangle wave)."""
    span = high - low
    if span <= 0.0:
        return low
    u = (value - low) % (2.0 * span)
    return low + (u if u <= span else 2.0 * span - u)


def _fold_sign(value: float, low: float, high: float) -> float:
    """Return +1 where ``_fold`` runs forwards at ``value`` and -1 where it runs backwards."""
    span = high - low
    if span <= 0.0:
        return 1.0
    return 1.0 if (value - low) % (2.0 * span) <= span else -1.0


class DriftPath:
    """Constant speed, a new direction every few seconds, reflecting off the bounds.

    Seeded: the same seed, speed and bounds give the same path, and
    ``position(t)`` may be asked for any time in any order. Starts at the screen
    centre. With room on one axis only it drifts along that axis.
    """

    def __init__(self, speed_px_s: float, bounds: Bounds, seed: int | None = None) -> None:
        self.bounds = bounds
        self.speed_px_s = max(0.0, float(speed_px_s))
        self._rng = random.Random(seed)
        self._moving = bounds.can_move and self.speed_px_s > 0.0
        self._centre = bounds.centre
        # Legs: start time, start point (unfolded), unit direction. ``_starts`` mirrors
        # the start times for bisect.
        self._starts: list[float] = []
        self._legs: list[tuple[Point, Point]] = []
        self._end_t = 0.0
        self._end_xy: Point = self._centre
        self._heading = self._rng.uniform(0.0, 2.0 * math.pi)

    def _direction(self) -> Point:
        b = self.bounds
        if b.can_move_x and b.can_move_y:
            return (math.cos(self._heading), math.sin(self._heading))
        # One free axis: full speed along it, the sign taken from the heading.
        if b.can_move_x:
            return (1.0 if math.cos(self._heading) >= 0.0 else -1.0, 0.0)
        return (0.0, 1.0 if math.sin(self._heading) >= 0.0 else -1.0)

    def _extend(self, t: float) -> None:
        while self._end_t <= t:
            start_t, start_xy = self._end_t, self._end_xy
            direction = self._direction()
            duration = self._rng.uniform(DRIFT_LEG_MIN_S, DRIFT_LEG_MAX_S)
            self._starts.append(start_t)
            self._legs.append((start_xy, direction))
            self._end_t = start_t + duration
            self._end_xy = self._at(start_xy, direction, duration)
            turn = math.radians(self._rng.uniform(DRIFT_TURN_MIN_DEG, DRIFT_TURN_MAX_DEG))
            if self.bounds.can_move_x and self.bounds.can_move_y:
                # Turn from the way the target is really going at the end of the leg
                # (bounces off the bounds may have flipped it).
                b = self.bounds
                d = self.speed_px_s * duration
                going = math.atan2(
                    direction[1] * _fold_sign(start_xy[1] + direction[1] * d, b.top, b.bottom),
                    direction[0] * _fold_sign(start_xy[0] + direction[0] * d, b.left, b.right),
                )
                self._heading = going + (turn if self._rng.random() < 0.5 else -turn)
            else:
                # On one axis a "new direction" can only be a reversal or none.
                self._heading = self._rng.uniform(0.0, 2.0 * math.pi)

    def _at(self, start_xy: Point, direction: Point, dt: float) -> Point:
        b = self.bounds
        d = self.speed_px_s * dt
        return (
            _fold(start_xy[0] + direction[0] * d, b.left, b.right),
            _fold(start_xy[1] + direction[1] * d, b.top, b.bottom),
        )

    def position(self, t: float) -> Point:
        """Return the target centre at motion time ``t`` seconds."""
        if not self._moving or t <= 0.0:
            return self._centre
        self._extend(t)
        index = bisect.bisect_right(self._starts, t) - 1
        start_xy, direction = self._legs[index]
        return self._at(start_xy, direction, t - self._starts[index])


def make_path(pattern: str, speed_px_s: float, bounds: Bounds, seed: int | None = None) -> Path:
    """Return the path for a pattern name ("sweep" or "drift").

    An unknown pattern gives the sweep. If the target has no room for the
    pattern (see ``motion_problem``) the path stays at the screen centre.
    """
    if pattern not in MOTION_PATTERNS:
        pattern = "sweep"
    if pattern == "drift":
        return DriftPath(speed_px_s, bounds, seed)
    return SweepPath(speed_px_s, bounds)


# --------------------------------------------------------------------------------------
# Pausing
# --------------------------------------------------------------------------------------


class MotionClock:
    """Motion time: runs with the app clock, stands still while paused.

    Starts paused at 0, so the target waits at the screen centre until the first
    ``resume``. Feed ``time(now)`` to ``Path.position``. Pausing and resuming
    never makes the target jump: it carries on from where it stopped.
    """

    def __init__(self) -> None:
        self._elapsed = 0.0
        self._running_since: float | None = None

    @property
    def paused(self) -> bool:
        """True while the target is held still."""
        return self._running_since is None

    def time(self, now: float) -> float:
        """Return the motion time at app time ``now``."""
        if self._running_since is None:
            return self._elapsed
        return self._elapsed + max(0.0, now - self._running_since)

    def pause(self, now: float) -> None:
        """Hold the target still from app time ``now``. Harmless if already paused."""
        if self._running_since is not None:
            self._elapsed = self.time(now)
            self._running_since = None

    def resume(self, now: float) -> None:
        """Let the target move again from app time ``now``. Harmless if already running."""
        if self._running_since is None:
            self._running_since = float(now)

    def reset(self) -> None:
        """Go back to motion time 0, paused (a new session)."""
        self._elapsed = 0.0
        self._running_since = None


# --------------------------------------------------------------------------------------
# Position history: where the target was drawn, for scoring
# --------------------------------------------------------------------------------------


class PositionHistory:
    """The target positions of the last few seconds of flipped frames.

    ``add(t, xy)`` after each flip; ``at(t)`` gives the position at any time,
    interpolated between frames and clamped to the oldest and newest entry.
    An entry added with ``jump=True`` is a step: up to that moment ``at`` gives
    the old spot, from it on the new one, never a point in between.
    """

    def __init__(self, keep_s: float = HISTORY_KEEP_S) -> None:
        self.keep_s = max(0.0, float(keep_s))
        self._t: list[float] = []
        self._xy: list[Point] = []
        self._jump: list[bool] = []

    def __len__(self) -> int:
        return len(self._t)

    def clear(self) -> None:
        """Forget everything (a new session)."""
        self._t.clear()
        self._xy.clear()
        self._jump.clear()

    def add(self, t: float, xy: Point, jump: bool = False) -> None:
        """Record that the frame flipped at app time ``t`` showed the target centre at ``xy``.

        ``jump=True`` says the target jumped to ``xy`` with this frame. Times
        must not go backwards: an entry older than the newest is ignored, and
        one with the same time replaces it.
        """
        t = float(t)
        point = (float(xy[0]), float(xy[1]))
        if self._t:
            if t < self._t[-1]:
                return
            if t == self._t[-1]:
                self._xy[-1] = point
                self._jump[-1] = self._jump[-1] or bool(jump)
                return
        self._t.append(t)
        self._xy.append(point)
        self._jump.append(bool(jump))
        # Drop what is too old, in chunks so this stays cheap.
        cut = bisect.bisect_left(self._t, t - self.keep_s)
        if cut > 64 or (cut and len(self._t) > 4096):
            del self._t[:cut], self._xy[:cut], self._jump[:cut]

    def latest(self) -> Point | None:
        """Return the newest position (what a mouse click is scored against), or None if empty."""
        return self._xy[-1] if self._xy else None

    def at(self, t: float) -> Point | None:
        """Return where the target was at app time ``t``, or None if nothing was added yet."""
        if not self._t:
            return None
        index = bisect.bisect_right(self._t, t)  # entries [0, index) have time <= t
        if index == 0:
            return self._xy[0]
        if index == len(self._t):
            return self._xy[-1]
        t0, t1 = self._t[index - 1], self._t[index]
        p0, p1 = self._xy[index - 1], self._xy[index]
        if self._jump[index] or t1 <= t0:
            return p0
        f = (t - t0) / (t1 - t0)
        return (p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f)


# --------------------------------------------------------------------------------------
# Jump mode
# --------------------------------------------------------------------------------------


def min_jump_distance(bounds: Bounds, target_size_px: tuple[float, float]) -> float:
    """Return the least distance, px, between one jump spot and the next.

    A third of the bounds diagonal, raised to one target size (the larger of
    width and height, so the old and new target do not overlap) when there is
    room for that, and never more than 0.4 of the diagonal: from any spot the
    farthest corner is at least half a diagonal away, so a spot always exists.
    """
    diagonal = bounds.diagonal
    wanted = max(
        JUMP_MIN_DIAGONAL_FRACTION * diagonal,
        float(max(target_size_px[0], target_size_px[1])),
    )
    return min(wanted, JUMP_MAX_DIAGONAL_FRACTION * diagonal)


class JumpChooser:
    """Chooses the spots of jump mode: seeded, inside the bounds, each well away from the last.

    The first spot (``current`` before any ``next``) is the screen centre.
    With no room at all (``can_jump`` False) every spot is the screen centre.
    """

    _TRIES = 200

    def __init__(
        self,
        bounds: Bounds,
        target_size_px: tuple[float, float],
        seed: int | None = None,
    ) -> None:
        self.bounds = bounds
        self.min_distance = min_jump_distance(bounds, target_size_px)
        self._rng = random.Random(seed)
        self._current: Point = bounds.centre

    @property
    def can_jump(self) -> bool:
        """False if the target has no room to jump at all."""
        return self.bounds.can_move

    @property
    def current(self) -> Point:
        """The spot the target is on now."""
        return self._current

    def next(self) -> Point:
        """Choose the next spot, make it the current one and return it."""
        b = self.bounds
        if not self.can_jump:
            return self._current
        here = self._current
        for _ in range(self._TRIES):
            spot = (self._rng.uniform(b.left, b.right), self._rng.uniform(b.top, b.bottom))
            if math.dist(spot, here) >= self.min_distance:
                self._current = spot
                return spot
        # Not reached in practice: the farthest corner is always far enough.
        corners = [(b.left, b.top), (b.right, b.top), (b.left, b.bottom), (b.right, b.bottom)]
        self._current = max(corners, key=lambda c: math.dist(c, here))
        return self._current


@dataclass(frozen=True)
class JumpDecision:
    """What the jump rule says after the shots fired at the present spot."""

    jump: bool  # True: the target should jump now
    hits: int  # hits counted at this spot (capped at ``needed`` when that is not 0)
    needed: int  # hits needed for a jump; 0 = every shot jumps
    counter: str  # what to show on the target, for example "2/3"; "" when every shot jumps


def jump_decision(jump_after_hits: int, hits_at_spot: Iterable[bool]) -> JumpDecision:
    """Apply the jump rule.

    ``hits_at_spot`` has one entry for each shot fired at the present spot so
    far, True for a hit and False for a miss (empty before the first shot).
    With ``jump_after_hits`` 0 any shot makes the target jump, hit or miss.
    With N (1 to 10) only the Nth hit does; misses do not count.
    """
    shots = [bool(h) for h in hits_at_spot]
    needed = int(jump_after_hits)
    if not 0 <= needed <= JUMP_AFTER_HITS_MAX:
        needed = 0
    if needed == 0:
        return JumpDecision(jump=bool(shots), hits=sum(shots), needed=0, counter="")
    hits = min(sum(shots), needed)
    return JumpDecision(jump=hits >= needed, hits=hits, needed=needed, counter=f"{hits}/{needed}")


__all__ = [
    "DRIFT_LEG_MAX_S",
    "DRIFT_LEG_MIN_S",
    "HISTORY_KEEP_S",
    "JUMP_RESULT_HOLD_S",
    "MOTION_SPEEDS",
    "SPEEDS_MM_S",
    "SWEEP_TURN_S",
    "TOO_LARGE_TO_JUMP",
    "TOO_LARGE_TO_MOVE",
    "Bounds",
    "DriftPath",
    "JumpChooser",
    "JumpDecision",
    "MotionClock",
    "Path",
    "Point",
    "PositionHistory",
    "StillPath",
    "SweepPath",
    "calibration_margin_px",
    "centre_bounds",
    "jump_decision",
    "make_path",
    "min_jump_distance",
    "motion_problem",
    "speed_label",
    "speed_mm_s",
    "speed_px_s",
]
