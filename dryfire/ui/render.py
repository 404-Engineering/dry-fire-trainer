"""Drawing helpers shared by the training screen, the camera test and the self-test."""

from __future__ import annotations

import cv2
import numpy as np
import pygame

from dryfire.calibration import render_markers
from dryfire.targets import Target
from dryfire.ui import theme

SIM_DOT_DIAMETER_MM = 6.0
"""Size of the simulated flash on the glass: a little larger than a real laser dot."""


def target_layer(
    target: Target,
    centre: tuple[float, float],
    scale: float,
    brightness: float,
    screen_size: tuple[int, int],
) -> tuple[pygame.Surface, tuple[int, int]]:
    """Render the target once, dimmed, and return ``(surface, top-left on the screen)``.

    The target is drawn at real scale by ``Target.draw`` and then dimmed by
    multiplying with ``brightness`` (0.3 to 1.0), so the camera does not see
    clipped white. Only the part that is on the screen is kept, so blitting it
    each frame stays cheap on a 3840x2160 display.
    """
    width, height = screen_size
    half_w = target.size_mm[0] * scale / 2.0 + 4
    half_h = target.size_mm[1] * scale / 2.0 + 4
    left = max(0, int(centre[0] - half_w))
    top = max(0, int(centre[1] - half_h))
    right = min(width, int(centre[0] + half_w) + 1)
    bottom = min(height, int(centre[1] + half_h) + 1)
    size = (max(1, right - left), max(1, bottom - top))
    layer = pygame.Surface(size)
    layer.fill(theme.COLOUR_BLACK)
    target.draw(layer, (centre[0] - left, centre[1] - top), scale)
    level = int(round(255 * min(1.0, max(0.0, brightness))))
    if level < 255:
        layer.fill((level, level, level), special_flags=pygame.BLEND_RGB_MULT)
    return layer, (left, top)


FAKE_PICTURE_WIDTH = 960
"""Pictures handed to a fake camera are reduced to this width: it has no use for more."""


def _reduced(screen_size: tuple[int, int]) -> tuple[int, int]:
    width, height = screen_size
    factor = min(1.0, FAKE_PICTURE_WIDTH / max(1, width))
    return max(1, int(round(width * factor))), max(1, int(round(height * factor)))


def field_bgr(screen_size: tuple[int, int], level: float) -> np.ndarray:
    """Return a plain grey field (``level`` 0..1) as a BGR image, for a fake camera's screen."""
    width, height = _reduced(screen_size)
    value = int(round(255 * min(1.0, max(0.0, level))))
    return np.full((height, width, 3), value, dtype=np.uint8)


def training_picture_bgr(
    screen_size: tuple[int, int], layer: pygame.Surface, layer_pos: tuple[int, int]
) -> np.ndarray:
    """Return the training picture (black, target layer) as a BGR image for a fake camera."""
    picture = pygame.Surface(screen_size)
    picture.fill(theme.COLOUR_BLACK)
    picture.blit(layer, layer_pos)
    rgb = pygame.surfarray.array3d(picture).swapaxes(0, 1)
    small = cv2.resize(rgb, _reduced(screen_size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_RGB2BGR)


def layer_bgr(layer: pygame.Surface) -> np.ndarray:
    """Return a target layer as a BGR picture: the sprite a fake camera moves about."""
    return pygame.surfarray.array3d(layer).swapaxes(0, 1)[:, :, ::-1].copy()


def draw_reference_field(surface: pygame.Surface, level: float) -> None:
    """Fill the screen with the grey field the camera sets its exposure on."""
    value = int(round(255 * min(1.0, max(0.0, level))))
    surface.fill((value, value, value))
    u = theme.unit(surface.get_height())
    ink = (0, 0, 0) if value > 110 else (200, 200, 200)
    theme.text(
        surface, "Setting the camera exposure: wait a moment before the first shot.",
        (surface.get_width() / 2, surface.get_height() - u * 2), u, ink, "midbottom",
    )  # fmt: skip


def sim_dot_radius(px_per_mm: float) -> int:
    """Radius in screen px of the simulated flash dot."""
    return max(4, int(round(SIM_DOT_DIAMETER_MM * px_per_mm / 2.0)))


def draw_sim_dot(surface: pygame.Surface, xy: tuple[float, float], px_per_mm: float) -> None:
    """Draw the simulated laser flash: the only saturated red the app ever draws."""
    pos = (int(round(xy[0])), int(round(xy[1])))
    pygame.draw.circle(surface, theme.COLOUR_SIM_FLASH, pos, sim_dot_radius(px_per_mm))


def draw_hit_marker(
    surface: pygame.Surface, xy: tuple[float, float], radius: int, latest: bool
) -> None:
    """Draw a hit marker: a cyan ring (never red), brighter for the latest shot."""
    pos = (int(round(xy[0])), int(round(xy[1])))
    radius = max(5, radius)
    pygame.draw.circle(surface, (10, 10, 10), pos, radius + 2, 5 if latest else 4)
    colour = theme.COLOUR_MARK if latest else theme.COLOUR_MARK_OLD
    pygame.draw.circle(surface, colour, pos, radius, 3 if latest else 2)
    if latest:
        pygame.draw.circle(surface, colour, pos, 2)


def marker_reach(radius: int) -> int:
    """Return how far from its centre a hit marker (and a sim shot's ring) can paint, px."""
    return max(8, max(5, radius) + 6) + 3


def draw_counter(
    surface: pygame.Surface, message: str, topleft: tuple[int, int], size: int
) -> pygame.Rect:
    """Draw the jump mode's hit counter ("2/3") in a small dark box; return the box.

    Cyan on near black, never red, so the camera's colour test takes it for
    part of the picture.
    """
    image = theme.font(size).render(message, True, theme.COLOUR_MARK)
    pad = max(3, size // 4)
    box = image.get_rect(topleft=topleft).inflate(2 * pad, 2 * pad)
    box.topleft = topleft
    pygame.draw.rect(surface, (10, 10, 10), box, border_radius=pad)
    surface.blit(image, (box.left + pad, box.top + pad))
    return box


def counter_size(message: str, size: int) -> tuple[int, int]:
    """Return the width and height of the box :func:`draw_counter` draws for ``message``."""
    # Rendered, not ``Font.size``: the two can differ by a pixel or two in height.
    width, height = theme.font(size).render(message, True, theme.COLOUR_MARK).get_size()
    pad = max(3, size // 4)
    return (width + 2 * pad, height + 2 * pad)


COUNTER_ROOM = 3.0
"""The counter sits on the target's corner only if the target is this many times the
counter's box in width and in height; a smaller target has the counter beside it."""


def counter_place(
    target_rect: pygame.Rect, box_size: tuple[int, int], screen_size: tuple[int, int]
) -> tuple[int, int]:
    """Return the top-left of the jump counter's box for a target drawn in ``target_rect``.

    A large target: on its top-left corner, as before. A small one (the small
    circle): beside it, level with its middle, so that it covers none of it; on
    the right when the screen has room there, else on the left.
    """
    box_w, box_h = box_size
    if target_rect.width >= COUNTER_ROOM * box_w and target_rect.height >= COUNTER_ROOM * box_h:
        return (target_rect.left + 4, target_rect.top + 4)
    gap = max(6, box_h // 3)
    top = target_rect.centery - box_h // 2
    top = min(max(0, top), max(0, screen_size[1] - box_h))
    left = target_rect.right + gap
    if left + box_w > screen_size[0]:
        left = max(0, target_rect.left - gap - box_w)
    return (left, top)


def markers_bgr(screen_size: tuple[int, int], inset: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Return the calibration marker pattern as a BGR image (for the fake camera's screen)."""
    return cv2.cvtColor(render_markers(screen_size, inset), cv2.COLOR_GRAY2BGR)


def frame_to_surface(frame_bgr: np.ndarray, max_size: tuple[int, int]) -> pygame.Surface:
    """Scale a BGR camera picture to fit ``max_size`` and return it as a pygame surface."""
    h, w = frame_bgr.shape[:2]
    factor = min(max_size[0] / w, max_size[1] / h)
    new = (max(1, int(w * factor)), max(1, int(h * factor)))
    interpolation = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    small = cv2.resize(frame_bgr, new, interpolation=interpolation)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return pygame.image.frombuffer(rgb.tobytes(), new, "RGB")
