"""Turn a screen position into a scored Shot, and tally a session."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from dryfire.geometry import screen_to_target_mm
from dryfire.targets import Target
from dryfire.types import SHOT_SOURCES, TRAINING_MODES, Shot


def score_screen_hit(
    target: Target,
    screen_xy: tuple[float, float],
    target_centre_px: tuple[float, float],
    scale: float,
    t: float,
    source: str,
    *,
    mode: str = "static",
    pattern: str = "",
    speed_mm_s: float = 0.0,
) -> Shot:
    """Score a hit at ``screen_xy`` (screen px) against ``target`` and return the Shot.

    ``target_centre_px`` and ``scale`` (px per target mm) must be the ones the
    target was drawn with: for a target that moves or jumps, the centre it had
    on the glass at the moment of the flash. That centre is kept in the Shot as
    ``target_x``, ``target_y``. ``t`` is seconds since the session started.
    ``source`` is "camera", "mouse" or "sim". ``mode`` is "static", "moving" or
    "jump"; ``pattern`` and ``speed_mm_s`` describe a moving target (left at
    their defaults otherwise). Line touches use ``target.bullet_diameter_mm``.
    """
    if source not in SHOT_SOURCES:
        raise ValueError(f"source must be one of {SHOT_SOURCES}, got {source!r}")
    if mode not in TRAINING_MODES:
        raise ValueError(f"mode must be one of {TRAINING_MODES}, got {mode!r}")
    x_mm, y_mm = screen_to_target_mm(screen_xy, target_centre_px, scale)
    return Shot(
        t=float(t),
        screen_x=float(screen_xy[0]),
        screen_y=float(screen_xy[1]),
        score=target.score(x_mm, y_mm),
        source=source,
        mode=mode,
        pattern=pattern,
        speed_mm_s=float(speed_mm_s),
        target_x=float(target_centre_px[0]),
        target_y=float(target_centre_px[1]),
    )


@dataclass(frozen=True)
class Tally:
    """Running totals for a session."""

    shots: int
    hits: int
    points: int
    max_points: int  # shots times the most one shot can score on the target

    @property
    def misses(self) -> int:
        """Shots that hit no scoring zone."""
        return self.shots - self.hits

    @property
    def hit_rate(self) -> float:
        """Hits divided by shots, 0.0 to 1.0; 0.0 when no shot has been fired."""
        return self.hits / self.shots if self.shots else 0.0

    @property
    def points_rate(self) -> float:
        """Points divided by the most possible, 0.0 to 1.0; 0.0 when no shot has been fired."""
        return self.points / self.max_points if self.max_points else 0.0


def tally(shots: Iterable[Shot], max_points_per_shot: int) -> Tally:
    """Total up ``shots``. Pass ``target.max_points`` as ``max_points_per_shot``."""
    if max_points_per_shot < 0:
        raise ValueError("max_points_per_shot must be zero or positive")
    count = hits = points = 0
    for shot in shots:
        count += 1
        hits += 1 if shot.score.hit else 0
        points += shot.score.points
    return Tally(shots=count, hits=hits, points=points, max_points=count * max_points_per_shot)


def tally_for_target(shots: Iterable[Shot], target: Target) -> Tally:
    """Total up ``shots`` fired at ``target``."""
    return tally(shots, target.max_points)
