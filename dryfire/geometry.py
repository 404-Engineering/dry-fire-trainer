"""Real-size scaling and coordinate conversion.

Three coordinate systems meet here:

* **Screen px**: origin top-left, x right, y DOWN.
* **Target mm**: offset from the target's centre in real millimetres at the
  real target's size, x right, y UP (a high shot has positive y).
* **Scale**: screen pixels per target millimetre.

A real feature of size ``S`` mm, meant to be shot at a simulated range of ``R``
metres, has to subtend the same angle for a shooter standing ``D`` metres from
the screen. So it is drawn ``S * D / R`` mm wide on the glass, which is
``S * D / R * px_per_mm`` screen pixels.

Pixels are assumed square: the display's ``px_per_mm`` (from its width) is used
on both axes.

No pygame, cv2 or numpy here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from dryfire.types import DisplayProfile

MOA = "moa"
MRAD = "mrad"
ANGLE_UNITS = (MOA, MRAD)


def _require_positive(value: float, name: str) -> float:
    """Return ``value`` as a float, or raise ValueError if it is not a positive finite number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    return number


def _display_px_per_mm(display: DisplayProfile) -> float:
    """Return the display's pixels per mm after checking its sizes are usable."""
    width_px = _require_positive(display.width_px, "display.width_px")
    width_mm = _require_positive(display.width_mm, "display.width_mm")
    return width_px / width_mm


def drawn_size_mm(
    real_size_mm: float, shooter_distance_m: float, simulated_range_m: float
) -> float:
    """Return the size on the glass, in mm, of a real feature ``real_size_mm`` wide.

    ``real_size_mm * shooter_distance_m / simulated_range_m``. Example: a 150 mm
    plate at a simulated 7 m, seen from 3 m, is drawn 64.29 mm wide.
    """
    distance = _require_positive(shooter_distance_m, "shooter_distance_m")
    range_m = _require_positive(simulated_range_m, "simulated_range_m")
    return float(real_size_mm) * distance / range_m


def px_per_target_mm(
    display: DisplayProfile, shooter_distance_m: float, simulated_range_m: float
) -> float:
    """Return the scale: screen pixels per real target millimetre.

    Example: on a 597 mm wide, 2560 px display, from 3 m with a simulated range
    of 7 m, the scale is 2560 / 597 * 3 / 7 = 1.8378 px per target mm, so a
    150 mm plate is 275.7 px across.
    """
    return _display_px_per_mm(display) * drawn_size_mm(1.0, shooter_distance_m, simulated_range_m)


def screen_to_target_mm(
    screen_xy: tuple[float, float], target_centre_px: tuple[float, float], scale: float
) -> tuple[float, float]:
    """Convert a screen position (px, y down) to target mm (y up) about the target centre."""
    scale = _require_positive(scale, "scale")
    x_mm = (screen_xy[0] - target_centre_px[0]) / scale
    y_mm = (target_centre_px[1] - screen_xy[1]) / scale
    return (x_mm, y_mm)


def target_mm_to_screen(
    xy_mm: tuple[float, float], target_centre_px: tuple[float, float], scale: float
) -> tuple[float, float]:
    """Convert target mm (y up) to a screen position (px, y down)."""
    scale = _require_positive(scale, "scale")
    return (target_centre_px[0] + xy_mm[0] * scale, target_centre_px[1] - xy_mm[1] * scale)


@dataclass(frozen=True)
class FitResult:
    """Whether a target fits on a display at a given shooter distance and simulated range."""

    fits: bool
    scale: float  # px per target mm at the requested range
    drawn_px: tuple[float, float]  # width and height of the target on screen at that range
    available_px: tuple[float, float]  # display size less the margin on every side
    nearest_range_m: float  # the requested range if it fits, else the closest range that does


def min_range_to_fit(
    size_mm: tuple[float, float],
    display: DisplayProfile,
    shooter_distance_m: float,
    margin_px: float = 0.0,
) -> float:
    """Return the shortest simulated range (m) at which a target fits on the display.

    The target is drawn larger as the simulated range gets shorter, so any range
    at or beyond the returned value fits. ``margin_px`` is kept clear on every side.
    """
    width_mm = _require_positive(size_mm[0], "target width")
    height_mm = _require_positive(size_mm[1], "target height")
    distance = _require_positive(shooter_distance_m, "shooter_distance_m")
    ppm = _display_px_per_mm(display)
    avail_w, avail_h = _available_px(display, margin_px)
    # drawn px = size_mm * ppm * D / R  <=  available px   =>   R >= size_mm * ppm * D / available
    return max(width_mm * ppm * distance / avail_w, height_mm * ppm * distance / avail_h)


def _available_px(display: DisplayProfile, margin_px: float) -> tuple[float, float]:
    """Return the display size less ``margin_px`` on every side, or raise if nothing is left."""
    if not math.isfinite(margin_px) or margin_px < 0:
        raise ValueError(f"margin_px must be zero or positive, got {margin_px!r}")
    avail_w = _require_positive(display.width_px, "display.width_px") - 2 * margin_px
    avail_h = _require_positive(display.height_px, "display.height_px") - 2 * margin_px
    if avail_w <= 0 or avail_h <= 0:
        raise ValueError(f"margin_px {margin_px!r} leaves no room on the display")
    return (avail_w, avail_h)


def fit_on_display(
    size_mm: tuple[float, float],
    display: DisplayProfile,
    shooter_distance_m: float,
    simulated_range_m: float,
    margin_px: float = 0.0,
) -> FitResult:
    """Check whether a target of real size ``size_mm`` fits on ``display``.

    If it does not fit at ``simulated_range_m``, ``nearest_range_m`` is the
    nearest (shortest) simulated range at which it does.
    """
    scale = px_per_target_mm(display, shooter_distance_m, simulated_range_m)
    min_range = min_range_to_fit(size_mm, display, shooter_distance_m, margin_px)
    range_m = float(simulated_range_m)
    # A hair of tolerance so that asking for exactly the minimum range counts as a fit.
    fits = range_m >= min_range * (1 - 1e-12)
    return FitResult(
        fits=fits,
        scale=scale,
        drawn_px=(size_mm[0] * scale, size_mm[1] * scale),
        available_px=_available_px(display, margin_px),
        nearest_range_m=range_m if fits else min_range,
    )


def angular_size(size_mm: float, range_m: float, unit: str = MOA) -> float:
    """Return the angle subtended by ``size_mm`` at ``range_m``, in MOA or mrad.

    Uses the exact angle ``2 * atan(size / (2 * range))``. For small sizes
    1 mrad is 1 mm per metre and 1 MOA is 0.2909 mm per metre (29.09 mm at 100 m).
    A negative size gives a negative angle, so signed offsets keep their sign.
    """
    range_mm = _require_positive(range_m, "range_m") * 1000.0
    if unit not in ANGLE_UNITS:
        raise ValueError(f"unit must be one of {ANGLE_UNITS}, got {unit!r}")
    radians = 2.0 * math.atan(float(size_mm) / (2.0 * range_mm))
    if unit == MRAD:
        return radians * 1000.0
    return math.degrees(radians) * 60.0
