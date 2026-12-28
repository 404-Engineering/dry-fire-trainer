"""History screens: the session list, a shot plot per session and trend charts.

Everything is drawn with pygame primitives. ``draw_session_plot`` and
``draw_trends`` only draw into the rect they are given; ``run_history_screen``
is the one function here with an event loop.

Fonts and colours are the constants just below, so the rest of the app can match.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import pygame

from dryfire.history import (
    MODE_FILTER_ALL,
    MODE_FILTERS,
    HistoryStore,
    SessionDetail,
    SessionNotFoundError,
    SessionSummary,
    TrendPoint,
    parse_iso,
)

# -- look ---------------------------------------------------------------------
FONT_NAME: str | None = None  # None: pygame's built-in font
FONT_SCALE = 1 / 36  # body text height as a share of the area's height
FONT_MIN_PX = 16
FONT_MAX_PX = 44

COLOUR_BG = (25, 25, 25)
COLOUR_PANEL = (36, 36, 36)
COLOUR_TEXT = (239, 239, 239)
COLOUR_TEXT_DIM = (156, 156, 156)
COLOUR_GRID = (62, 62, 62)
COLOUR_AXIS = (110, 110, 110)
COLOUR_SELECTED = (30, 62, 100)
COLOUR_SERIES_1 = (51, 140, 237)  # hit rate; extreme spread
COLOUR_SERIES_2 = (231, 102, 36)  # mean radius
COLOUR_SHOT_HIT = (51, 140, 237)
COLOUR_SHOT_MISS = (235, 98, 99)
COLOUR_SHOT_EDGE = (15, 15, 15)
COLOUR_GROUP = (242, 166, 0)
COLOUR_WARNING = (251, 179, 21)

FRAME_RATE = 30
NUMBER_SHOTS_UP_TO = 60  # above this the plot stops numbering shots
PLOT_MAX_TARGET_MULTIPLE = 3.0  # shots further out than this are drawn at the plot edge
DASH = "–"

# Moving-target modes, in plain words. The key that steps through all / static /
# moving / jump on the list and on the trends is M.
MODE_FILTER_KEY = pygame.K_m
PATTERN_NAMES = {"sweep": "side to side", "drift": "random drift"}
MODE_KEY_HINT = "M: all / static / moving / jump"

_fonts: dict[int, pygame.font.Font] = {}

EventSource = Callable[[], Iterable[Any]] | Iterable[Iterable[Any]]


# -- small drawing helpers ----------------------------------------------------


def _font(size: int) -> pygame.font.Font:
    if not pygame.font.get_init():
        pygame.font.init()
        _fonts.clear()
    size = max(8, int(size))
    cached = _fonts.get(size)
    if cached is not None:
        try:
            cached.get_height()
            return cached
        except pygame.error:  # pygame was quit and started again: the old fonts are dead
            _fonts.clear()
    _fonts[size] = pygame.font.Font(FONT_NAME, size)
    return _fonts[size]


def _unit(height: int) -> int:
    """Body font size for an area of the given height."""
    return int(max(FONT_MIN_PX, min(FONT_MAX_PX, round(height * FONT_SCALE))))


def _fit(text: str, size: int, max_width: int) -> str:
    """Shorten ``text`` with an ellipsis until it fits ``max_width`` pixels."""
    font = _font(size)
    if max_width <= 0 or font.size(text)[0] <= max_width:
        return text
    while len(text) > 1 and font.size(text + "…")[0] > max_width:
        text = text[:-1]
    return text + "…"


def _text(
    surface: pygame.Surface,
    text: str,
    pos: tuple[float, float],
    size: int,
    colour: tuple[int, int, int] = COLOUR_TEXT,
    anchor: str = "topleft",
    max_width: int = 0,
) -> pygame.Rect:
    """Draw one line of text with ``anchor`` (a pygame Rect attribute) at ``pos``."""
    if max_width:
        text = _fit(text, size, max_width)
    image = _font(size).render(text, True, colour)
    box = image.get_rect()
    setattr(box, anchor, (round(pos[0]), round(pos[1])))
    surface.blit(image, box)
    return box


def _format_date(iso: str, with_time: bool = True) -> str:
    parsed = parse_iso(iso)
    if parsed is None:
        return str(iso)
    if with_time:
        return f"{parsed.day} {parsed:%b %Y %H:%M}"
    return f"{parsed.day} {parsed:%b}"


def _number(value: float | None, digits: int = 0, suffix: str = "") -> str:
    if value is None or not math.isfinite(value):
        return DASH
    return f"{value:.{digits}f}{suffix}"


def speed_text(speed_mm_s: float) -> str:
    """A target speed in plain words: mm per second shown as cm per second ("10 cm/s")."""
    if not math.isfinite(speed_mm_s):
        return DASH
    return f"{round(speed_mm_s / 10, 1):g} cm/s"


def mode_text(mode: str, pattern: str = "", speed_mm_s: float = 0.0) -> str:
    """How a session's target behaved, in plain words.

    "static", "jump", or for a moving target the pattern and the speed, for
    example "moving: side to side, 10 cm/s". A word this version does not know
    is shown as it is.
    """
    if mode != "moving":
        return str(mode) if mode else "static"
    parts = []
    if pattern:
        parts.append(PATTERN_NAMES.get(pattern, str(pattern).replace("_", " ")))
    if speed_mm_s and math.isfinite(speed_mm_s):
        parts.append(speed_text(speed_mm_s))
    return "moving: " + ", ".join(parts) if parts else "moving"


def _nice_step(span: float, steps: int = 4) -> float:
    """A round step (1, 2, 2.5 or 5 times a power of ten) giving about ``steps`` steps."""
    if span <= 0 or not math.isfinite(span):
        return 1.0
    raw = span / steps
    power = 10 ** math.floor(math.log10(raw))
    for multiple in (1, 2, 2.5, 5, 10):
        if raw <= multiple * power:
            return multiple * power
    return 10 * power


def _find_target(target_id: str) -> Any | None:
    """Return the target with this id, or None if it or the module is missing."""
    try:
        from dryfire.targets import get_target

        return get_target(target_id)
    except Exception:  # noqa: BLE001 - history must still show without the target art
        return None


def _farthest_pair(
    points: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    if not 2 <= len(points) <= 400:
        return None
    best = max(
        ((points[i], points[j]) for i in range(len(points)) for j in range(i + 1, len(points))),
        key=lambda pair: math.dist(pair[0], pair[1]),
    )
    return best


# -- session plot -------------------------------------------------------------


def draw_session_plot(
    surface: pygame.Surface, rect: pygame.Rect | Sequence[int], detail: SessionDetail
) -> None:
    """Draw one session: the target with every shot on it, and a summary beside it.

    Shots sit at their target-mm positions (y up), numbered in firing order;
    misses use a cross. The group centre and the extreme spread are marked.
    """
    rect = pygame.Rect(rect)
    old_clip = surface.get_clip()
    surface.set_clip(rect.clip(old_clip))
    try:
        surface.fill(COLOUR_BG, rect)
        if rect.width < 60 or rect.height < 60:
            return
        unit = _unit(rect.height)
        pad = unit // 2
        side_width = min(int(rect.width * 0.36), unit * 17)
        plot = pygame.Rect(
            rect.left + pad,
            rect.top + pad,
            rect.width - side_width - 3 * pad,
            rect.height - 2 * pad,
        )
        side = pygame.Rect(plot.right + pad, plot.top, side_width, plot.height)
        off_plot = _draw_plot_area(surface, plot, detail, unit)
        _draw_summary(surface, side, detail, unit, off_plot)
    finally:
        surface.set_clip(old_clip)


def _draw_plot_area(
    surface: pygame.Surface, plot: pygame.Rect, detail: SessionDetail, unit: int
) -> int:
    """Draw target, shots and group marks. Returns how many shots were beyond the edge."""
    pygame.draw.rect(surface, COLOUR_PANEL, plot, border_radius=6)
    legend_height = unit + unit // 2
    area = pygame.Rect(plot.left, plot.top, plot.width, plot.height - legend_height)
    if area.width < 20 or area.height < 20:
        return 0
    points = [(s.score.x_mm, s.score.y_mm) for s in detail.shots]
    target = _find_target(detail.summary.target_id)

    half_x = half_y = 0.0
    if target is not None:
        try:
            half_x, half_y = float(target.size_mm[0]) / 2, float(target.size_mm[1]) / 2
        except Exception:  # noqa: BLE001
            target = None
    shot_x = max((abs(p[0]) for p in points), default=0.0)
    shot_y = max((abs(p[1]) for p in points), default=0.0)
    if half_x > 0 and half_y > 0:
        half_x = min(max(half_x, shot_x), half_x * PLOT_MAX_TARGET_MULTIPLE)
        half_y = min(max(half_y, shot_y), half_y * PLOT_MAX_TARGET_MULTIPLE)
    else:
        target = None
        half_x = half_y = max(shot_x, shot_y, 50.0)
    marker = max(4, unit // 3)
    margin = marker * 3
    scale = min(
        max(1.0, area.width / 2 - margin) / half_x, max(1.0, area.height / 2 - margin) / half_y
    )
    centre = area.center

    old_clip = surface.get_clip()
    surface.set_clip(area.clip(old_clip))
    try:
        drawn = False
        if target is not None:
            try:
                target.draw(surface, (float(centre[0]), float(centre[1])), scale)
                drawn = True
            except Exception:  # noqa: BLE001 - fall back to plain guides
                pygame.draw.rect(surface, COLOUR_PANEL, area, border_radius=6)
        if not drawn:
            _draw_guides(surface, area, centre, scale, max(half_x, half_y), unit)

        inner = area.inflate(-2 * marker, -2 * marker)
        off_plot = 0
        pixels: list[tuple[int, int]] = []
        for x_mm, y_mm in points:
            px = centre[0] + x_mm * scale
            py = centre[1] - y_mm * scale
            if not inner.collidepoint(px, py):
                off_plot += 1
                px = min(max(px, inner.left), inner.right)
                py = min(max(py, inner.top), inner.bottom)
            pixels.append((round(px), round(py)))

        pair = _farthest_pair(pixels) if off_plot == 0 else None
        if pair is not None:
            pygame.draw.line(surface, COLOUR_SHOT_EDGE, pair[0], pair[1], 4)
            pygame.draw.line(surface, COLOUR_GROUP, pair[0], pair[1], 2)

        number_them = len(pixels) <= NUMBER_SHOTS_UP_TO
        small = max(12, int(unit * 0.7))
        for index, (shot, pos) in enumerate(zip(detail.shots, pixels, strict=True), start=1):
            _draw_shot_marker(surface, pos, marker, shot.score.hit)
            if number_them:
                label = _font(small).render(str(index), True, COLOUR_TEXT)
                box = label.get_rect(midleft=(pos[0] + marker + 3, pos[1] - marker))
                pygame.draw.rect(surface, COLOUR_SHOT_EDGE, box.inflate(4, 2), border_radius=3)
                surface.blit(label, box)

        group_centre = detail.summary.group_centre_mm
        if group_centre is not None and len(points) >= 2:
            gx = round(centre[0] + group_centre[0] * scale)
            gy = round(centre[1] - group_centre[1] * scale)
            _draw_group_centre(surface, (gx, gy), marker)
    finally:
        surface.set_clip(old_clip)

    _draw_plot_legend(surface, plot, legend_height, unit, marker)
    return off_plot


def _draw_guides(
    surface: pygame.Surface,
    area: pygame.Rect,
    centre: tuple[int, int],
    scale: float,
    half_mm: float,
    unit: int,
) -> None:
    """Plain concentric circles and a crosshair, used when the target cannot be drawn."""
    step = _nice_step(half_mm, 4)
    small = max(12, int(unit * 0.7))
    ring = 1
    while ring * step <= half_mm * 1.5 and ring <= 12:
        radius = round(ring * step * scale)
        if radius > 1:
            pygame.draw.circle(surface, COLOUR_GRID, centre, radius, 1)
            _text(
                surface,
                f"{ring * step:g} mm",
                (centre[0] + 4, centre[1] - radius),
                small,
                COLOUR_TEXT_DIM,
                "bottomleft",
            )
        ring += 1
    pygame.draw.line(surface, COLOUR_GRID, (area.left, centre[1]), (area.right, centre[1]), 1)
    pygame.draw.line(surface, COLOUR_GRID, (centre[0], area.top), (centre[0], area.bottom), 1)


def _draw_shot_marker(
    surface: pygame.Surface, pos: tuple[int, int], radius: int, hit: bool
) -> None:
    if hit:
        pygame.draw.circle(surface, COLOUR_SHOT_EDGE, pos, radius + 2)
        pygame.draw.circle(surface, COLOUR_SHOT_HIT, pos, radius)
        return
    x, y = pos
    for colour, width in ((COLOUR_SHOT_EDGE, 6), (COLOUR_SHOT_MISS, 3)):
        pygame.draw.line(surface, colour, (x - radius, y - radius), (x + radius, y + radius), width)
        pygame.draw.line(surface, colour, (x - radius, y + radius), (x + radius, y - radius), width)


def _draw_group_centre(surface: pygame.Surface, pos: tuple[int, int], radius: int) -> None:
    x, y = pos
    arm = radius + 4
    for colour, width in ((COLOUR_SHOT_EDGE, 6), (COLOUR_GROUP, 2)):
        pygame.draw.line(surface, colour, (x - arm, y), (x + arm, y), width)
        pygame.draw.line(surface, colour, (x, y - arm), (x, y + arm), width)


def _draw_plot_legend(
    surface: pygame.Surface, plot: pygame.Rect, height: int, unit: int, marker: int
) -> None:
    small = max(12, int(unit * 0.75))
    y = plot.bottom - height // 2
    x = plot.left + unit
    gap = unit
    _draw_shot_marker(surface, (x, y), marker, True)
    x = _text(surface, "hit", (x + marker + 6, y), small, COLOUR_TEXT_DIM, "midleft").right + gap
    _draw_shot_marker(surface, (x, y), marker, False)
    x = _text(surface, "miss", (x + marker + 6, y), small, COLOUR_TEXT_DIM, "midleft").right + gap
    _draw_group_centre(surface, (x + 4, y), marker)
    x = (
        _text(
            surface, "group centre", (x + marker + 12, y), small, COLOUR_TEXT_DIM, "midleft"
        ).right
        + gap
    )
    pygame.draw.line(surface, COLOUR_GROUP, (x, y), (x + unit, y), 2)
    _text(surface, "extreme spread", (x + unit + 6, y), small, COLOUR_TEXT_DIM, "midleft")


def _centre_offset_text(centre: tuple[float, float] | None) -> str:
    if centre is None:
        return DASH
    x, y = centre
    parts = []
    if abs(x) >= 0.5:
        parts.append(f"{abs(x):.0f} mm {'right' if x > 0 else 'left'}")
    if abs(y) >= 0.5:
        parts.append(f"{abs(y):.0f} mm {'high' if y > 0 else 'low'}")
    return ", ".join(parts) if parts else "on centre"


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def _summary_rows(summary: SessionSummary) -> list[tuple[str, str]]:
    """The label and value pairs of the side summary."""
    moa = summary.extreme_spread_moa
    group = _number(summary.extreme_spread_mm, 0, " mm")
    if summary.extreme_spread_mm is not None and moa is not None:
        group += f"  ({moa:.1f} MOA)"
    hit_rate = summary.hit_rate
    return [
        ("Date", _format_date(summary.started_at)),
        ("Target", summary.target_name),
        ("Mode", _capital(mode_text(summary.mode, summary.pattern, summary.speed_mm_s))),
        (
            "Range",
            f"{summary.simulated_range_m:g} m simulated, "
            f"shooter at {summary.shooter_distance_m:g} m",
        ),
        ("Display", summary.display_name),
        ("Shots", str(summary.shots)),
        ("Hits", str(summary.hits)),
        ("Points", str(summary.points)),
        ("Hit rate", _number(None if hit_rate is None else hit_rate * 100, 0, " %")),
        ("Group size", group),
        ("Mean radius", _number(summary.mean_radius_mm, 0, " mm")),
        ("Group centre", _centre_offset_text(summary.group_centre_mm)),
    ]


def _draw_summary(
    surface: pygame.Surface, side: pygame.Rect, detail: SessionDetail, unit: int, off_plot: int
) -> None:
    summary = detail.summary
    pygame.draw.rect(surface, COLOUR_PANEL, side, border_radius=6)
    old_clip = surface.get_clip()
    surface.set_clip(side.clip(old_clip))
    try:
        pad = unit // 2
        x = side.left + pad
        width = side.width - 2 * pad
        y = side.top + pad
        small = max(12, int(unit * 0.72))
        y = _text(surface, "Session", (x, y), int(unit * 1.2), COLOUR_TEXT).bottom + pad
        for label, value in _summary_rows(summary):
            y = _text(surface, label.upper(), (x, y), small, COLOUR_TEXT_DIM).bottom + 1
            y = _text(surface, value, (x, y), unit, COLOUR_TEXT, max_width=width).bottom + pad // 2
        notes: list[tuple[str, tuple[int, int, int]]] = []
        if not summary.finished:
            notes.append(("Unfinished: the session was never ended", COLOUR_WARNING))
        if summary.test_only:
            notes.append(("Test shots only (mouse or simulated)", COLOUR_WARNING))
        if off_plot:
            plural = "shot is" if off_plot == 1 else "shots are"
            notes.append((f"{off_plot} {plural} beyond the plot edge", COLOUR_TEXT_DIM))
        if summary.notes:
            notes.append((summary.notes, COLOUR_TEXT_DIM))
        y += pad // 2
        for text, colour in notes:
            y = _text(surface, text, (x, y), small, colour, max_width=width).bottom + 3
    finally:
        surface.set_clip(old_clip)


# -- trend charts -------------------------------------------------------------


@dataclass(frozen=True)
class _Series:
    name: str
    colour: tuple[int, int, int]
    values: list[float | None]


def _draw_mode_marker(
    surface: pygame.Surface,
    pos: tuple[int, int],
    size: int,
    mode: str,
    colour: tuple[int, int, int],
    edge: tuple[int, int, int] = COLOUR_PANEL,
) -> None:
    """Draw one trend point: a dot for static, a triangle for moving, a square for jump."""
    x, y = pos

    def triangle(r: float) -> list[tuple[int, int]]:
        base = round(y + r * 0.8)
        return [(x, round(y - r)), (round(x + r), base), (round(x - r), base)]

    if mode == "moving":
        pygame.draw.polygon(surface, edge, triangle(size * 1.5 + 3))
        pygame.draw.polygon(surface, colour, triangle(size * 1.5))
    elif mode == "jump":
        outer = size + 2
        pygame.draw.rect(surface, edge, (x - outer, y - outer, 2 * outer + 1, 2 * outer + 1))
        pygame.draw.rect(surface, colour, (x - size, y - size, 2 * size + 1, 2 * size + 1))
    else:
        pygame.draw.circle(surface, edge, pos, size + 2)
        pygame.draw.circle(surface, colour, pos, size)


def _modes_shown(modes: Sequence[str]) -> list[str]:
    """The different modes among the points, the known ones first and in a fixed order."""
    known = [m for m in MODE_FILTERS if m != MODE_FILTER_ALL and m in modes]
    return known + sorted({m for m in modes if m not in MODE_FILTERS})


def draw_trends(
    surface: pygame.Surface,
    rect: pygame.Rect | Sequence[int],
    trends: Sequence[TrendPoint],
    mode_filter: str | None = None,
) -> None:
    """Draw two line charts over sessions in date order: hit rate and group size.

    ``trends`` is oldest first, as ``HistoryStore.trends()`` returns it. Works
    with no sessions, one session or many.

    Each point's marker shows its session's mode: a dot for static, a triangle
    for moving, a square for jump. When more than one mode is on the charts a
    key to the markers is drawn beside each title. ``mode_filter`` is only used
    to word the message of an empty chart ("No moving sessions yet").
    """
    rect = pygame.Rect(rect)
    old_clip = surface.get_clip()
    surface.set_clip(rect.clip(old_clip))
    try:
        surface.fill(COLOUR_BG, rect)
        if rect.width < 80 or rect.height < 80:
            return
        unit = _unit(rect.height)
        pad = unit // 2
        chart_height = (rect.height - 3 * pad) // 2
        top = pygame.Rect(rect.left + pad, rect.top + pad, rect.width - 2 * pad, chart_height)
        bottom = pygame.Rect(top.left, top.bottom + pad, top.width, chart_height)
        dates = [_format_date(p.started_at, with_time=False) for p in trends]
        modes = [p.mode for p in trends]
        none_yet = "No sessions yet"
        if mode_filter not in (None, MODE_FILTER_ALL):
            none_yet = f"No {mode_filter} sessions yet"
        _draw_chart(
            surface,
            top,
            "Hit rate (%)",
            dates,
            [_Series("Hit rate", COLOUR_SERIES_1, [p.hit_rate * 100 for p in trends])],
            unit,
            y_max=100.0,
            empty_text=none_yet,
            modes=modes,
        )
        _draw_chart(
            surface,
            bottom,
            "Group size (mm)",
            dates,
            [
                _Series("Extreme spread", COLOUR_SERIES_1, [p.extreme_spread_mm for p in trends]),
                _Series("Mean radius", COLOUR_SERIES_2, [p.mean_radius_mm for p in trends]),
            ],
            unit,
            y_max=None,
            empty_text=(none_yet if not trends else "Needs a session with two or more shots"),
            modes=modes,
        )
    finally:
        surface.set_clip(old_clip)


def _draw_chart(
    surface: pygame.Surface,
    rect: pygame.Rect,
    title: str,
    dates: Sequence[str],
    series: Sequence[_Series],
    unit: int,
    y_max: float | None,
    empty_text: str,
    modes: Sequence[str] = (),
) -> None:
    pygame.draw.rect(surface, COLOUR_PANEL, rect, border_radius=6)
    small = max(12, int(unit * 0.75))
    pad = unit // 2
    title_box = _text(surface, title, (rect.left + pad, rect.top + pad), unit, COLOUR_TEXT)
    dot = max(4, unit // 6)
    modes = [modes[i] if i < len(modes) else "static" for i in range(len(dates))]

    x = rect.right - pad
    if len(series) > 1:  # legend, right of the title
        for item in reversed(series):
            box = _text(
                surface, item.name, (x, title_box.centery), small, COLOUR_TEXT_DIM, "midright"
            )
            pygame.draw.line(
                surface,
                item.colour,
                (box.left - unit - 6, box.centery),
                (box.left - 6, box.centery),
                3,
            )
            x = box.left - unit - 6 - unit

    shown = _modes_shown(modes)
    if len(shown) > 1:  # key to the markers, after the title; left out if there is no room
        room_ends = x
        x = title_box.right + unit * 2
        for mode in shown:
            width = 2 * dot + 8 + _font(small).size(mode)[0]
            if x + width > room_ends:
                break
            _draw_mode_marker(surface, (x + dot, title_box.centery), dot, mode, COLOUR_TEXT_DIM)
            label_at = (x + 2 * dot + 8, title_box.centery)
            _text(surface, mode, label_at, small, COLOUR_TEXT_DIM, "midleft")
            x += width + unit

    values = [v for item in series for v in item.values if v is not None and math.isfinite(v)]
    if y_max is None:
        step = _nice_step(max(values, default=0.0) * 1.05, 4)
        top_value = step * max(1, math.ceil(max(values, default=0.0) * 1.05 / step))
    else:
        top_value, step = y_max, y_max / 4

    label_width = _font(small).size(f"{top_value:g}")[0]
    value_room = _font(small).size("0000.0")[0] + 8
    plot = pygame.Rect(
        rect.left + pad + label_width + 8,
        title_box.bottom + pad,
        rect.width - 2 * pad - label_width - 8 - value_room,
        rect.bottom - (title_box.bottom + pad) - (small + pad + 6),
    )
    if plot.width < 20 or plot.height < 20:
        return

    ticks = round(top_value / step)
    for tick in range(ticks + 1):
        y = plot.bottom - round(plot.height * tick / ticks)
        colour = COLOUR_AXIS if tick == 0 else COLOUR_GRID
        pygame.draw.line(surface, colour, (plot.left, y), (plot.right, y), 1)
        _text(surface, f"{tick * step:g}", (plot.left - 8, y), small, COLOUR_TEXT_DIM, "midright")

    count = len(dates)
    if not values:
        _text(surface, empty_text, plot.center, unit, COLOUR_TEXT_DIM, "center")
        return

    inset = min(plot.width // 12, unit)

    def x_at(index: int) -> int:
        if count <= 1:
            return plot.centerx
        return round(plot.left + inset + (plot.width - 2 * inset) * index / (count - 1))

    def y_at(value: float) -> int:
        return round(plot.bottom - plot.height * min(max(value, 0.0), top_value) / top_value)

    # x labels: as many dates as fit without touching, always the first and last
    widest = max(_font(small).size(d)[0] for d in dates) + unit
    slots = max(1, (plot.width - 2 * inset) // max(1, widest))
    stride = max(1, math.ceil((count - 1) / slots)) if count > 1 else 1
    labelled = set(range(0, count, stride))
    if count > 1 and (count - 1) % stride:
        labelled.discard(max(labelled))
        labelled.add(count - 1)
    for index in sorted(labelled):
        x = x_at(index)
        pygame.draw.line(surface, COLOUR_AXIS, (x, plot.bottom), (x, plot.bottom + 4), 1)
        _text(surface, dates[index], (x, plot.bottom + 6), small, COLOUR_TEXT_DIM, "midtop")

    show_markers = count <= 60
    end_labels: list[tuple[int, int, str]] = []
    for item in series:
        run: list[tuple[int, int]] = []
        last: tuple[int, int, float] | None = None
        for index, value in enumerate(item.values):
            if value is None or not math.isfinite(value):
                if len(run) > 1:
                    pygame.draw.lines(surface, item.colour, False, run, 2)
                run = []
                continue
            point = (x_at(index), y_at(value))
            run.append(point)
            last = (point[0], point[1], value)
        if len(run) > 1:
            pygame.draw.lines(surface, item.colour, False, run, 2)
        if show_markers:
            for index, value in enumerate(item.values):
                if value is not None and math.isfinite(value):
                    point = (x_at(index), y_at(value))
                    _draw_mode_marker(surface, point, dot, modes[index], item.colour)
        if last is not None:
            end_labels.append((last[1], last[0], f"{last[2]:.0f}"))

    # value of the latest point of each line, kept from overlapping
    end_labels.sort()
    previous_bottom = -(10**9)
    for y, x, label in end_labels:
        y = max(y, previous_bottom + small // 2 + 1)
        box = _text(surface, label, (x + 10, y), small, COLOUR_TEXT, "midleft")
        previous_bottom = box.bottom


# -- the history screen -------------------------------------------------------

_COLUMNS: tuple[tuple[str, float, str], ...] = (
    # heading, x as a share of the list width, anchor
    ("Date", 0.015, "midleft"),
    ("Target", 0.13, "midleft"),
    ("Mode", 0.355, "midleft"),
    ("Range", 0.59, "midright"),
    ("Shots", 0.655, "midright"),
    ("Hits", 0.715, "midright"),
    ("Hit rate", 0.80, "midright"),
    ("Points", 0.88, "midright"),
    ("Group", 0.985, "midright"),
)
_TARGET_COLUMN = 1  # index of "Target" in _COLUMNS
_MODE_COLUMN = 2  # index of "Mode" in _COLUMNS


@dataclass
class _State:
    mode: str = "list"  # which screen: "list", "plot" or "trends"
    back_to: str = "list"  # where Esc on the trends screen returns
    include_test: bool = False
    mode_filter: str = MODE_FILTER_ALL  # sessions shown: one of history.MODE_FILTERS
    sessions: list[SessionSummary] = field(default_factory=list)
    hidden_test: int = 0
    selected: int = 0
    top: int = 0
    confirm_delete: bool = False
    detail: SessionDetail | None = None
    trends: list[TrendPoint] = field(default_factory=list)


def _reload(state: _State, store: HistoryStore) -> None:
    keep_id = state.sessions[state.selected].id if state.sessions else None
    state.sessions = store.list_sessions(include_test=state.include_test, mode=state.mode_filter)
    state.hidden_test = 0 if state.include_test else store.count_test_only_sessions()
    state.selected = 0
    for index, session in enumerate(state.sessions):
        if session.id == keep_id:
            state.selected = index
    state.trends = store.trends(include_test=state.include_test, mode=state.mode_filter)


def _next_mode_filter(current: str) -> str:
    """The filter after ``current`` in the order all, static, moving, jump, all..."""
    if current not in MODE_FILTERS:
        return MODE_FILTER_ALL
    return MODE_FILTERS[(MODE_FILTERS.index(current) + 1) % len(MODE_FILTERS)]


def _filter_note(state: _State) -> str:
    """What the title adds while only one mode is shown."""
    if state.mode_filter == MODE_FILTER_ALL:
        return ""
    return f": {state.mode_filter} sessions only"


def _list_layout(screen_rect: pygame.Rect) -> tuple[int, pygame.Rect, int, int]:
    """Return (font unit, list rect, row height, rows that fit)."""
    unit = _unit(screen_rect.height)
    header = unit * 4
    footer = unit * 2
    row_height = int(unit * 1.5)
    margin = unit
    list_rect = pygame.Rect(
        screen_rect.left + margin,
        screen_rect.top + header + row_height,
        screen_rect.width - 2 * margin,
        screen_rect.height - header - row_height - footer,
    )
    return unit, list_rect, row_height, max(1, list_rect.height // row_height)


def _content_rect(screen_rect: pygame.Rect) -> pygame.Rect:
    unit = _unit(screen_rect.height)
    return pygame.Rect(
        screen_rect.left,
        screen_rect.top + unit * 3,
        screen_rect.width,
        screen_rect.height - unit * 5,
    )


def _keep_selection_visible(state: _State, rows: int) -> None:
    state.selected = min(max(state.selected, 0), max(0, len(state.sessions) - 1))
    if state.selected < state.top:
        state.top = state.selected
    if state.selected >= state.top + rows:
        state.top = state.selected - rows + 1
    state.top = min(max(state.top, 0), max(0, len(state.sessions) - rows))


def _open_selected(state: _State, store: HistoryStore) -> None:
    if not state.sessions:
        return
    try:
        state.detail = store.get_session(state.sessions[state.selected].id)
        state.mode = "plot"
    except SessionNotFoundError:
        _reload(state, store)
        state.mode = "list"


def _row_flags(session: SessionSummary) -> str:
    """What follows the target's name in the list: unfinished, test shots only."""
    flags = ""
    if not session.finished:
        flags += "  (unfinished)"
    if session.test_only:
        flags += "  (test)"
    return flags


def _row_cells(session: SessionSummary) -> list[str]:
    flags = _row_flags(session)
    hit_rate = session.hit_rate
    return [
        _format_date(session.started_at),
        session.target_name + flags,
        mode_text(session.mode, session.pattern, session.speed_mm_s),
        f"{session.simulated_range_m:g} m",
        str(session.shots),
        str(session.hits),
        _number(None if hit_rate is None else hit_rate * 100, 0, " %"),
        str(session.points),
        _number(session.extreme_spread_mm, 0, " mm"),
    ]


def _cell_room(list_rect: pygame.Rect, unit: int, column: int, cells: Sequence[str]) -> int:
    """Pixels a left-aligned cell may use before it would touch the next column (0: no limit)."""
    _, share, anchor = _COLUMNS[column]
    if anchor != "midleft" or column + 1 >= len(_COLUMNS):
        return 0
    _, next_share, next_anchor = _COLUMNS[column + 1]
    next_left = list_rect.width * next_share
    if next_anchor == "midright":
        next_left -= _font(unit).size(cells[column + 1])[0]
    return max(1, int(next_left - list_rect.width * share - unit // 2))


def _draw_list(screen: pygame.Surface, state: _State) -> None:
    screen_rect = screen.get_rect()
    unit, list_rect, row_height, rows = _list_layout(screen_rect)
    _keep_selection_visible(state, rows)
    small = max(12, int(unit * 0.75))

    if not state.sessions:
        centre = screen_rect.center
        heading, advice = "No history yet", "Shoot a session and it will be listed here."
        if state.mode_filter != MODE_FILTER_ALL:
            heading = f"No {state.mode_filter} sessions yet"
            advice = "Press M to show the other sessions."
        _text(screen, heading, centre, int(unit * 1.6), COLOUR_TEXT, "midbottom")
        _text(
            screen,
            advice,
            (centre[0], centre[1] + unit // 2),
            unit,
            COLOUR_TEXT_DIM,
            "midtop",
        )
        if state.hidden_test:
            plural = "session" if state.hidden_test == 1 else "sessions"
            _text(
                screen,
                f"{state.hidden_test} test {plural} (mouse or simulated shots) hidden."
                " Press X to show.",
                (centre[0], centre[1] + unit * 2),
                unit,
                COLOUR_TEXT_DIM,
                "midtop",
            )
        return

    heading_y = list_rect.top - row_height // 2
    for heading, share, anchor in _COLUMNS:
        x = list_rect.left + list_rect.width * share
        _text(screen, heading.upper(), (x, heading_y), small, COLOUR_TEXT_DIM, anchor)
    pygame.draw.line(
        screen,
        COLOUR_AXIS,
        (list_rect.left, list_rect.top - 1),
        (list_rect.right, list_rect.top - 1),
    )

    for offset, session in enumerate(state.sessions[state.top : state.top + rows]):
        index = state.top + offset
        row = pygame.Rect(
            list_rect.left, list_rect.top + offset * row_height, list_rect.width, row_height
        )
        if index == state.selected:
            pygame.draw.rect(screen, COLOUR_SELECTED, row, border_radius=4)
        cells = _row_cells(session)
        for column, ((_, share, anchor), cell) in enumerate(zip(_COLUMNS, cells, strict=True)):
            x = list_rect.left + list_rect.width * share
            limit = _cell_room(list_rect, unit, column, cells) if column else 0
            flags = _row_flags(session)
            if column == _TARGET_COLUMN and flags and limit:
                # A long name gives way, so "(unfinished)" and "(test)" are never cut off.
                name_room = max(1, limit - _font(unit).size(flags)[0])
                cell = _fit(session.target_name, unit, name_room) + flags
                limit = 0  # already fitted
            # A still target is the usual case: it is dimmed so the others stand out.
            dim = column == _MODE_COLUMN and session.mode == "static"
            colour = COLOUR_TEXT_DIM if dim else COLOUR_TEXT
            _text(screen, cell, (x, row.centery), unit, colour, anchor, max_width=limit)

    if len(state.sessions) > rows:
        last = min(state.top + rows, len(state.sessions))
        _text(
            screen,
            f"{state.top + 1}{DASH}{last} of {len(state.sessions)}",
            (list_rect.right, list_rect.top - row_height - 4),
            small,
            COLOUR_TEXT_DIM,
            "bottomright",
        )


def _draw_screen(screen: pygame.Surface, state: _State) -> None:
    screen_rect = screen.get_rect()
    unit = _unit(screen_rect.height)
    small = max(12, int(unit * 0.8))
    screen.fill(COLOUR_BG)
    test_note = "  (test sessions shown)" if state.include_test else ""

    if state.mode == "plot" and state.detail is not None:
        title = f"Session {state.selected + 1} of {len(state.sessions)}"
        hints = "Left / Right: newer / older    T: trends    Esc: back to the list"
        draw_session_plot(screen, _content_rect(screen_rect), state.detail)
    elif state.mode == "trends":
        title = "Trends" + _filter_note(state) + test_note
        hints = f"{MODE_KEY_HINT}    X: show or hide test sessions    Esc: back"
        draw_trends(screen, _content_rect(screen_rect), state.trends, state.mode_filter)
    else:
        title = "History" + _filter_note(state) + test_note
        hints = (
            f"Up / Down: choose    Enter: shot plot    T: trends    {MODE_KEY_HINT}    "
            "X: show or hide test sessions    Del: delete    Esc: back"
        )
        _draw_list(screen, state)
        if state.confirm_delete and state.sessions:
            session = state.sessions[state.selected]
            hints = (
                f"Delete the session of {_format_date(session.started_at)} "
                f"({session.shots} shots) for good?    Y: delete    any other key: keep"
            )

    _text(screen, title, (unit, unit), int(unit * 1.6), COLOUR_TEXT)
    colour = COLOUR_WARNING if state.confirm_delete else COLOUR_TEXT_DIM
    _text(
        screen,
        hints,
        (unit, screen_rect.bottom - unit),
        small,
        colour,
        "midleft",
        max_width=screen_rect.width - 2 * unit,
    )


def _handle_key(state: _State, store: HistoryStore, key: int, rows: int) -> bool:
    """Apply one key press. Returns False when the screen should close."""
    if state.confirm_delete:
        state.confirm_delete = False
        if key == pygame.K_y and state.sessions:
            store.delete_session(state.sessions[state.selected].id)
            _reload(state, store)
        return True

    if state.mode == "trends":
        if key in (pygame.K_ESCAPE, pygame.K_BACKSPACE, pygame.K_t):
            state.mode = state.back_to if state.detail is not None else "list"
        elif key in (pygame.K_x, MODE_FILTER_KEY):
            if key == pygame.K_x:
                state.include_test = not state.include_test
            else:
                state.mode_filter = _next_mode_filter(state.mode_filter)
            _reload(state, store)
            state.mode, state.back_to = "trends", "list"
        return True

    if state.mode == "plot":
        if key in (pygame.K_ESCAPE, pygame.K_BACKSPACE):
            state.mode = "list"
        elif key == pygame.K_t:
            state.mode, state.back_to = "trends", "plot"
        elif key in (pygame.K_LEFT, pygame.K_UP) and state.selected > 0:
            state.selected -= 1
            _open_selected(state, store)
        elif key in (pygame.K_RIGHT, pygame.K_DOWN) and state.selected < len(state.sessions) - 1:
            state.selected += 1
            _open_selected(state, store)
        return True

    if key == pygame.K_ESCAPE:
        return False
    moves = {
        pygame.K_UP: -1,
        pygame.K_DOWN: 1,
        pygame.K_PAGEUP: -rows,
        pygame.K_PAGEDOWN: rows,
        pygame.K_HOME: -len(state.sessions),
        pygame.K_END: len(state.sessions),
    }
    if key in moves:
        state.selected = min(max(state.selected + moves[key], 0), max(0, len(state.sessions) - 1))
    elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
        _open_selected(state, store)
    elif key == pygame.K_t:
        state.mode, state.back_to = "trends", "list"
    elif key == pygame.K_x:
        state.include_test = not state.include_test
        _reload(state, store)
    elif key == MODE_FILTER_KEY:
        state.mode_filter = _next_mode_filter(state.mode_filter)
        _reload(state, store)
    elif key in (pygame.K_DELETE, pygame.K_BACKSPACE) and state.sessions:
        state.confirm_delete = True
    return True


def _handle_event(state: _State, store: HistoryStore, event: Any, screen: pygame.Surface) -> bool:
    """Apply one event. Returns False when the screen should close."""
    _, list_rect, row_height, rows = _list_layout(screen.get_rect())
    if event.type == pygame.QUIT:
        pygame.event.post(pygame.event.Event(pygame.QUIT))  # let the app see it too
        return False
    if event.type == pygame.KEYDOWN:
        return _handle_key(state, store, event.key, rows)
    if state.mode != "list" or state.confirm_delete or not state.sessions:
        return True
    if event.type == pygame.MOUSEWHEEL:
        state.selected = min(max(state.selected - event.y, 0), len(state.sessions) - 1)
    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        if list_rect.collidepoint(event.pos):
            index = state.top + (event.pos[1] - list_rect.top) // row_height
            if 0 <= index < len(state.sessions):
                if index == state.selected:
                    _open_selected(state, store)
                else:
                    state.selected = index
    return True


def _event_batches(events: EventSource | None) -> Iterator[Iterable[Any]]:
    if events is None:
        while True:
            yield pygame.event.get()
    elif callable(events):
        while True:
            yield events()
    else:
        yield from events


def run_history_screen(
    screen: pygame.Surface,
    store: HistoryStore,
    events: EventSource | None = None,
    max_frames: int | None = None,
) -> None:
    """Show the session list; Enter opens a shot plot, T the trends, Esc goes back.

    M steps through which sessions are shown, on the list and on the trends:
    all, static only, moving only, jump only.

    Returns when Esc is pressed on the list, on a window-close event (which is
    posted again so the caller's loop sees it), after ``max_frames`` frames, or
    when a scripted ``events`` source runs out.

    ``events`` is for tests and for callers with their own event pump: either a
    function that returns the events of one frame, or an iterable holding one
    batch of events per frame. By default the pygame event queue is read.

    A session is only deleted after Del and then Y on the confirmation line.
    """
    state = _State()
    _reload(state, store)
    clock = pygame.time.Clock()
    frames = 0
    for batch in _event_batches(events):
        if max_frames is not None and frames >= max_frames:
            return
        for event in batch:
            if not _handle_event(state, store, event, screen):
                return
        _draw_screen(screen, state)
        if pygame.display.get_init() and pygame.display.get_surface() is screen:
            pygame.display.flip()
        frames += 1
        if events is None:
            clock.tick(FRAME_RATE)
