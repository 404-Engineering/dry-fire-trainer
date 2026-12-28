"""Group statistics for a set of shot positions in target mm.

No pygame, cv2 or numpy here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from dryfire.geometry import MOA, MRAD, angular_size


@dataclass(frozen=True)
class GroupStats:
    """Size and position of a group of shots.

    Lengths are real target mm. ``centre_x_mm`` and ``centre_y_mm`` are the
    offset of the group's centre (the mean shot position) from the target
    centre: positive x is right, positive y is HIGH.

    With no shots every number is 0.0. With one shot the spread and mean radius
    are 0.0 and the centre is that shot. Use ``has_group`` (two or more shots)
    before showing a group size.

    The angular fields are None unless a range was given. ``centre_x_*`` and
    ``centre_y_*`` keep their sign.
    """

    n: int
    extreme_spread_mm: float  # largest centre-to-centre distance between two shots
    mean_radius_mm: float  # average distance of the shots from the group centre
    centre_x_mm: float
    centre_y_mm: float
    centre_offset_mm: float  # distance of the group centre from the target centre
    range_m: float | None = None
    extreme_spread_moa: float | None = None
    mean_radius_moa: float | None = None
    centre_x_moa: float | None = None
    centre_y_moa: float | None = None
    centre_offset_moa: float | None = None
    extreme_spread_mrad: float | None = None
    mean_radius_mrad: float | None = None
    centre_x_mrad: float | None = None
    centre_y_mrad: float | None = None
    centre_offset_mrad: float | None = None

    @property
    def has_group(self) -> bool:
        """True when there are at least two shots, so a group size means something."""
        return self.n >= 2

    @property
    def centre_mm(self) -> tuple[float, float]:
        """The group centre as an (x, y) offset from the target centre."""
        return (self.centre_x_mm, self.centre_y_mm)


def extreme_spread(points_mm: Sequence[tuple[float, float]]) -> float:
    """Return the largest distance between any two points (0.0 for fewer than two)."""
    best = 0.0
    for i, (x1, y1) in enumerate(points_mm):
        for x2, y2 in points_mm[i + 1 :]:
            best = max(best, math.hypot(x2 - x1, y2 - y1))
    return best


def group_stats(
    points_mm: Sequence[tuple[float, float]], range_m: float | None = None
) -> GroupStats:
    """Return group statistics for shot positions given in target mm.

    ``range_m`` is the simulated range. When given, the sizes are also reported
    in MOA and mrad at that range. Handles zero, one and two shots.
    """
    points = [(float(x), float(y)) for x, y in points_mm]
    for x, y in points:
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"shot positions must be finite, got ({x!r}, {y!r})")
    n = len(points)
    if n == 0:
        centre_x = centre_y = mean_radius = 0.0
    else:
        centre_x = math.fsum(x for x, _ in points) / n
        centre_y = math.fsum(y for _, y in points) / n
        mean_radius = math.fsum(math.hypot(x - centre_x, y - centre_y) for x, y in points) / n
    lengths = {
        "extreme_spread": extreme_spread(points),
        "mean_radius": mean_radius,
        "centre_x": centre_x,
        "centre_y": centre_y,
        "centre_offset": math.hypot(centre_x, centre_y),
    }
    angles: dict[str, float] = {}
    if range_m is not None:
        for unit in (MOA, MRAD):
            for name, value in lengths.items():
                angles[f"{name}_{unit}"] = angular_size(value, range_m, unit)
        range_m = float(range_m)
    return GroupStats(
        n=n,
        **{f"{name}_mm": value for name, value in lengths.items()},
        range_m=range_m,
        **angles,
    )
