"""Shared look of the app's screens: colours, fonts and small text helpers.

The colours come from ``history_view`` so that the history screens and the rest
of the app look like one program. Nothing here is saturated red: the camera
looks for a red flash, so the app never draws one except the simulated flash.
"""

from __future__ import annotations

from collections.abc import Sequence

import pygame

from dryfire.history_view import (
    COLOUR_BG,
    COLOUR_GRID,
    COLOUR_PANEL,
    COLOUR_SELECTED,
    COLOUR_TEXT,
    COLOUR_TEXT_DIM,
    COLOUR_WARNING,
    FONT_MAX_PX,
    FONT_MIN_PX,
    FONT_NAME,
    FONT_SCALE,
)

__all__ = [
    "COLOUR_BG",
    "COLOUR_BLACK",
    "COLOUR_GRID",
    "COLOUR_HUD",
    "COLOUR_MARK",
    "COLOUR_MARK_OLD",
    "COLOUR_OK",
    "COLOUR_PANEL",
    "COLOUR_SELECTED",
    "COLOUR_SIM_FLASH",
    "COLOUR_TEXT",
    "COLOUR_TEXT_DIM",
    "COLOUR_TRAIN_NOTE",
    "COLOUR_WARNING",
    "draw_lines",
    "font",
    "reset_fonts",
    "text",
    "unit",
    "wrap",
]

Colour = tuple[int, int, int]

COLOUR_BLACK: Colour = (0, 0, 0)
COLOUR_OK: Colour = (70, 200, 120)  # green: pass, latest hit
COLOUR_MARK: Colour = (0, 210, 220)  # cyan: the latest hit marker
COLOUR_MARK_OLD: Colour = (0, 120, 130)  # earlier hits of the string
COLOUR_HUD: Colour = (120, 120, 120)  # text on the training screen, kept dim for the camera
COLOUR_TRAIN_NOTE: Colour = (215, 205, 70)  # yellow for notes on the training screen: the
# amber COLOUR_WARNING is red enough (R/G 1.4) to pass the detector's colour test, this is not
COLOUR_SIM_FLASH: Colour = (255, 0, 0)  # the ONLY saturated red the app draws

_fonts: dict[int, pygame.font.Font] = {}


def font(size: int) -> pygame.font.Font:
    """Return the app font at ``size`` px (cached; survives a pygame restart)."""
    if not pygame.font.get_init():
        pygame.font.init()
        _fonts.clear()
    size = max(8, int(size))
    cached = _fonts.get(size)
    if cached is not None:
        try:
            cached.get_height()
            return cached
        except pygame.error:
            _fonts.clear()
    _fonts[size] = pygame.font.Font(FONT_NAME, size)
    return _fonts[size]


def reset_fonts() -> None:
    """Forget the cached fonts. Call after pygame (or its font module) has been restarted.

    Also empties the target module's own font cache, which only notices a
    restart if it is the first to ask for a font afterwards. This matters when
    pygame is quit and started again in one process (the tests do that).
    """
    from dryfire import targets

    _fonts.clear()
    getattr(targets, "_fonts", {}).clear()


def unit(height: int) -> int:
    """Body text size for a surface of the given height (same rule as the history screens)."""
    return int(max(FONT_MIN_PX, min(FONT_MAX_PX, round(height * FONT_SCALE))))


def text(
    surface: pygame.Surface,
    message: str,
    pos: tuple[float, float],
    size: int,
    colour: Colour = COLOUR_TEXT,
    anchor: str = "topleft",
) -> pygame.Rect:
    """Draw one line of text with ``anchor`` (a pygame Rect attribute) at ``pos``."""
    image = font(size).render(message, True, colour)
    box = image.get_rect()
    setattr(box, anchor, (round(pos[0]), round(pos[1])))
    surface.blit(image, box)
    return box


def wrap(message: str, size: int, max_width: int) -> list[str]:
    """Break ``message`` into lines no wider than ``max_width`` px. Keeps blank lines."""
    f = font(size)
    lines: list[str] = []
    for paragraph in message.split("\n"):
        line = ""
        for word in paragraph.split():
            trial = f"{line} {word}" if line else word
            if line and f.size(trial)[0] > max_width:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return lines


def draw_lines(
    surface: pygame.Surface,
    lines: Sequence[str | tuple[str, Colour]],
    pos: tuple[float, float],
    size: int,
    colour: Colour = COLOUR_TEXT,
    max_width: int = 0,
    spacing: float = 1.35,
) -> int:
    """Draw lines of text downwards from ``pos``; return the y below the last line.

    A line may be ``(text, colour)`` to override the colour. With ``max_width``
    long lines are wrapped.
    """
    x, y = pos
    step = int(size * spacing)
    for entry in lines:
        message, line_colour = entry if isinstance(entry, tuple) else (entry, colour)
        parts = wrap(message, size, max_width) if max_width else [message]
        for part in parts:
            if part:
                text(surface, part, (x, y), size, line_colour)
            y += step
    return int(y)
