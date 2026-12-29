"""Which screen to use, how big it is, and how much of it the TV shows.

Pure logic (no pygame import at module level), so a fake list of screens is
enough to test it. Added for a large TV as the target screen:

* ``choose_screen``: pick a screen by the pixel size that was remembered, with
  the index as a tie-break, and say so when the remembered one is gone.
* ``lit_size_from_diagonal``: a screen's lit width and height from its diagonal.
* ``overscan_inset_px``: the strip a TV may crop at every edge.
* ``pixel_shape_problem`` and ``new_screen_hint``: plain-words checks.
* ``draw_edge_pattern``: a picture that shows how much of each edge the TV hides.

Everything defaults to "as before": no remembered size, no overscan.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from dryfire.types import (
    DEFAULT_DISPLAY_HEIGHT_MM,
    DEFAULT_DISPLAY_WIDTH_MM,
    DEFAULT_DISPLAY_WIDTH_PX,
    OVERSCAN_PCT_MAX,
    DisplayProfile,
    Settings,
)

MM_PER_INCH = 25.4
OVERSCAN_PCT_STEP = 0.5
PIXEL_SHAPE_TOLERANCE = 0.05
"""Pixels per mm along the width and along the height may differ by this much (5%)."""
LARGE_SCREEN_MM = 900.0
"""A lit width over this is a TV-size screen (a 40 inch 16:9 TV is about 886 mm)."""


def largest_display(sizes: Sequence[tuple[int, int]]) -> int:
    """Return the index of the screen with the most pixels (0 if there are none)."""
    if not sizes:
        return 0
    return max(range(len(sizes)), key=lambda i: sizes[i][0] * sizes[i][1])


def choose_screen(
    asked: int | None,
    stored_index: int,
    stored_size: tuple[int, int],
    sizes: Sequence[tuple[int, int]],
) -> tuple[int, str]:
    """Pick the screen to use. Returns ``(index, message)``; ``message`` is "" when all is well.

    * ``asked`` (``--display N``) wins; a number that does not exist raises ``ValueError``.
    * With a remembered pixel size (``stored_size``, ``(0, 0)`` = none): the screen of
      that size. If several have it, the remembered index when it is one of them,
      else the first. If none has it, the largest screen, and a message says so.
    * Without one: the remembered index if it exists, else the largest (as always).
    """
    count = len(sizes)
    if asked is not None:
        if not 0 <= asked < count:
            raise ValueError(
                f"There is no display {asked}: this Mac has {count} (numbered from 0)."
            )
        return asked, ""
    width, height = int(stored_size[0]), int(stored_size[1])
    if width > 0 and height > 0 and stored_index >= 0:
        matches = [i for i, s in enumerate(sizes) if (int(s[0]), int(s[1])) == (width, height)]
        if matches:
            return (stored_index if stored_index in matches else matches[0]), ""
        pick = largest_display(sizes)
        got = f"{sizes[pick][0]}x{sizes[pick][1]}" if count else "none"
        return pick, (
            f"The screen you chose ({width}x{height}) is not connected. Using the largest "
            f"one ({got}, display {pick}). Choose the screen again in Settings if that is "
            "not the TV."
        )
    if 0 <= stored_index < count:
        return stored_index, ""
    return largest_display(sizes), ""


def remember_screen(settings: Settings, index: int, sizes: Sequence[tuple[int, int]]) -> bool:
    """Store ``index`` and that screen's pixel size in ``settings``. True if anything changed."""
    if 0 <= index < len(sizes):
        size = (int(sizes[index][0]), int(sizes[index][1]))
    else:
        size = (0, 0)
    before = (settings.display_index, settings.display_width_px, settings.display_height_px)
    settings.display_index = index
    settings.display_width_px, settings.display_height_px = size
    return before != (index, *size)


def lit_size_from_diagonal(
    inches: float, width_px: int, height_px: int
) -> tuple[float, float]:
    """Return ``(width_mm, height_mm)`` of a screen from its diagonal and its pixel shape.

    A 55 inch 16:9 screen (3840x2160 or 1920x1080): about 1217.6 x 684.9 mm, the size
    of a TV whose picture is 1219 x 686 mm (48 in wide).
    """
    if not (math.isfinite(inches) and inches > 0):
        raise ValueError("The diagonal must be a positive number of inches.")
    if width_px <= 0 or height_px <= 0:
        raise ValueError("The pixel size must be positive.")
    diagonal_px = math.hypot(width_px, height_px)
    return (
        round(inches * MM_PER_INCH * width_px / diagonal_px, 1),
        round(inches * MM_PER_INCH * height_px / diagonal_px, 1),
    )


def diagonal_inches(profile: DisplayProfile) -> float:
    """Return the diagonal of a profile's lit area in inches."""
    return math.hypot(profile.width_mm, profile.height_mm) / MM_PER_INCH


def overscan_inset_px(screen_size: tuple[int, int], pct: float) -> tuple[int, int]:
    """Return ``(inset_x, inset_y)``: the strip in px to keep clear at each side.

    ``pct`` is the share of the width (and of the height) a TV crops per side.
    Out-of-range or non-finite values count as 0 or the maximum.
    """
    try:
        value = float(pct)
    except (TypeError, ValueError):
        return (0, 0)
    if not math.isfinite(value) or value <= 0:
        return (0, 0)
    value = min(value, OVERSCAN_PCT_MAX)
    return (round(screen_size[0] * value / 100.0), round(screen_size[1] * value / 100.0))


def is_placeholder(profile: DisplayProfile) -> bool:
    """True while the profile still has the stock 27 inch monitor size (597 x 336 mm)."""
    return (profile.width_mm, profile.height_mm) == (
        DEFAULT_DISPLAY_WIDTH_MM,
        DEFAULT_DISPLAY_HEIGHT_MM,
    )


def tv_shaped(screen_size: tuple[int, int]) -> bool:
    """True for a TV-like picture: at least 1920 px wide and 16:9 (within 3 %).

    A MacBook's own screen (3024x1964, 1512x982: about 1.54:1) is not, so the TV
    advice never shows on it.
    """
    width, height = int(screen_size[0]), int(screen_size[1])
    if width < 1920 or height <= 0:
        return False
    return abs(width / height - 16 / 9) <= 16 / 9 * 0.03


def menu_screen_notes(profile: DisplayProfile, screen_size: tuple[int, int]) -> list[str]:
    """Return the full-screen notes for the menu: shape problem, new-screen hint, large screen.

    The stock placeholder profile on a screen that is not TV-shaped (a MacBook) gets
    none of them: the pixel shape is only wrong there because the size was never set.
    A profile the user entered is always checked.
    """
    notes: list[str | None] = []
    if not is_placeholder(profile) or tv_shaped(screen_size):
        notes.append(pixel_shape_problem(profile))
    notes.append(new_screen_hint(profile, screen_size))
    notes.extend(large_screen_notes(profile, screen_size))
    return [note for note in notes if note]


def pixel_shape_problem(profile: DisplayProfile) -> str | None:
    """Return a warning if the pixels are not square on the glass, else None.

    The app takes pixels per mm from the width and assumes square pixels. If the
    stored lit height does not fit the pixel shape (a different resolution mode
    with another shape than the TV's picture), sizes on the glass are off by the
    difference.
    """
    if min(profile.width_px, profile.height_px, profile.width_mm, profile.height_mm) <= 0:
        return None
    across = profile.width_px / profile.width_mm
    down = profile.height_px / profile.height_mm
    if abs(across - down) / max(across, down) <= PIXEL_SHAPE_TOLERANCE:
        return None
    return (
        f"The lit width and height do not fit the {profile.width_px}x{profile.height_px} "
        "picture (pixels would not be square). Re-enter the diagonal in Settings."
    )


def new_screen_hint(profile: DisplayProfile, screen_size: tuple[int, int]) -> str | None:
    """Return a hint to set the screen's size when it still has the placeholder, else None.

    The placeholder is the 27 inch monitor (597 x 336 mm, 2560 px wide). If the
    screen in use has another pixel width, its real size has never been entered.
    """
    if (
        not is_placeholder(profile)
        or int(screen_size[0]) == DEFAULT_DISPLAY_WIDTH_PX
        or not tv_shaped(screen_size)
    ):
        return None
    return (
        "This screen's size is not set yet: in Settings type its diagonal "
        "(a 16:9 TV whose picture is 1219 mm (48 in) wide is a 55 in screen), "
        "or add a profile for it."
    )


def large_screen_notes(profile: DisplayProfile, screen_size: tuple[int, int]) -> list[str]:
    """Return notes for a TV-size screen: what to check. Empty for a normal monitor."""
    if profile.width_mm <= LARGE_SCREEN_MM:
        return []
    notes = []
    if int(screen_size[0]) > 2600:
        notes.append(
            f"{screen_size[0]}x{screen_size[1]} px: the app draws at this size; "
            "a scaled mode (for example 1920x1080 on a 4K TV) is fine and faster."
        )
    return notes


# --------------------------------------------------------------------------------------
# The edge pattern
# --------------------------------------------------------------------------------------


def edge_frames(
    screen_size: tuple[int, int], steps: Sequence[float] | None = None
) -> list[tuple[float, tuple[int, int, int, int]]]:
    """Return ``(pct, (left, top, right, bottom))`` frames, from the screen edge inward.

    ``pct`` is the share of width and height cut per side. The last frame whose
    four sides are all visible tells how much the TV crops.
    """
    if steps is None:
        steps = [i * 1.0 for i in range(0, int(OVERSCAN_PCT_MAX) + 1)]
    width, height = int(screen_size[0]), int(screen_size[1])
    frames = []
    for pct in steps:
        ix, iy = overscan_inset_px(screen_size, pct)
        frames.append((float(pct), (ix, iy, width - 1 - ix, height - 1 - iy)))
    return frames


def suggested_overscan_pct(seen_pct: float) -> float:
    """Return the setting for the outermost frame with four visible sides, ``seen_pct``."""
    return min(OVERSCAN_PCT_MAX, max(0.0, float(seen_pct)))


def draw_edge_pattern(surface: Any, current_pct: float = 0.0) -> None:
    """Draw the edge test picture: nested labelled frames, 0 % at the very edge."""
    import pygame

    from dryfire.ui import theme

    width, height = surface.get_size()
    surface.fill((0, 0, 0))
    u = theme.unit(height)
    for pct, (left, top, right, bottom) in edge_frames((width, height)):
        shade = 255 if int(pct) % 2 == 0 else 150
        pygame.draw.rect(
            surface, (shade, shade, shade), (left, top, right - left + 1, bottom - top + 1), 2
        )
        label = f"{pct:g}%"
        theme.text(surface, label, (width / 2, top + 4), max(10, u // 2), anchor="midtop")
        theme.text(surface, label, (left + 6, height / 2), max(10, u // 2), anchor="midleft")
        theme.text(surface, label, (right - 6, height / 2), max(10, u // 2), anchor="midright")
        theme.text(surface, label, (width / 2, bottom - 4), max(10, u // 2), anchor="midbottom")
    lines = [
        "Screen edge check",
        "Find the outermost frame whose four sides you can all see.",
        "Set that number here with Left / Right. If 0% is fully visible: nothing is cropped.",
        "If numbers are cut off, set the TV to PC / Game / Just Scan mode first.",
        f"Overscan setting now: {current_pct:g}%     Any other key leaves.",
    ]
    top = int(height * 0.3)
    for i, line in enumerate(lines):
        theme.text(surface, line, (width / 2, top + i * u * 1.5), u, anchor="midtop")
