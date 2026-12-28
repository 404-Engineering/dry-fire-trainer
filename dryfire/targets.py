"""Target definitions, drawing and scoring.

Targets are data: a list of scoring zones, each a shape in real millimetres
about the target centre (x right, y UP), with points and colours. Drawing and
scoring both read that one list, so what is drawn is what is scored.

Adding a target is a few lines: build a ``Target`` from ``Circle``, ``rect`` or
``Polygon`` zones and add it to ``_TARGETS`` at the bottom of this file.

Scoring rule, all targets: zones are listed best first, and a shot scores the
first zone it touches. "Touches" means the edge of a bullet hole of
``bullet_diameter_mm`` (default 9 mm) reaches the zone, so a shot whose hole
touches a scoring line gets the higher value, as on the real ISSF and IPSC
targets. Set the diameter to 0 to score the centre point only.

WHERE THE DIMENSIONS COME FROM. They were written from memory of the published
rules and have not been re-checked against the rule books. See
``ISSF_SOURCE`` and ``IPSC_SOURCE`` below for which numbers are well known and
which are a reconstruction. The silhouette is therefore called "USPSA-style": its
overall size, head and A zones match the USPSA metric target, but its C and D
zone boundaries are approximate.

Colours are black, off-white, grey and tan only, with no large saturated red
area, so a red laser dot stays detectable.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Protocol

import pygame

from dryfire.types import ScoreResult

Colour = tuple[int, int, int]

DEFAULT_BULLET_DIAMETER_MM = 9.0

PAPER: Colour = (238, 238, 232)
BLACK: Colour = (16, 16, 16)
CARDBOARD: Colour = (200, 176, 136)
CARDBOARD_LINE: Colour = (150, 128, 92)
STEEL: Colour = (205, 208, 212)
STEEL_RIM: Colour = (110, 114, 120)
PAPER_EDGE: Colour = (130, 130, 130)

MIN_LABEL_PX = 9  # labels smaller than this are unreadable and are skipped
_EPS_MM = 1e-9  # a shot exactly on a line counts as touching despite float rounding


# --------------------------------------------------------------------------- shapes


def _to_px(
    x_mm: float, y_mm: float, centre_px: tuple[float, float], scale: float
) -> tuple[float, float]:
    """Target mm (y up) to screen px (y down)."""
    return (centre_px[0] + x_mm * scale, centre_px[1] - y_mm * scale)


class Shape(Protocol):
    """A closed region in target mm that can be tested and drawn."""

    def signed_distance(self, x_mm: float, y_mm: float) -> float:
        """Distance in mm from the point to the edge: negative inside, positive outside."""
        ...

    def bounds(self) -> tuple[float, float, float, float]:
        """Return (min x, min y, max x, max y) in target mm."""
        ...

    def fill(
        self,
        surface: pygame.Surface,
        centre_px: tuple[float, float],
        scale: float,
        colour: Colour,
    ) -> None:
        """Fill the shape on ``surface``."""
        ...

    def outline(
        self,
        surface: pygame.Surface,
        centre_px: tuple[float, float],
        scale: float,
        colour: Colour,
        width_px: int,
    ) -> None:
        """Draw the shape's edge, on or just inside its boundary."""
        ...


@dataclass(frozen=True)
class Circle:
    """A disc of radius ``r_mm`` centred on (``cx_mm``, ``cy_mm``)."""

    r_mm: float
    cx_mm: float = 0.0
    cy_mm: float = 0.0

    def __post_init__(self) -> None:
        if not self.r_mm > 0:
            raise ValueError(f"circle radius must be positive, got {self.r_mm!r}")

    def signed_distance(self, x_mm: float, y_mm: float) -> float:
        """Distance from the point to the circle's edge, negative inside."""
        return math.hypot(x_mm - self.cx_mm, y_mm - self.cy_mm) - self.r_mm

    def bounds(self) -> tuple[float, float, float, float]:
        """Return the bounding box in target mm."""
        return (
            self.cx_mm - self.r_mm,
            self.cy_mm - self.r_mm,
            self.cx_mm + self.r_mm,
            self.cy_mm + self.r_mm,
        )

    def fill(
        self,
        surface: pygame.Surface,
        centre_px: tuple[float, float],
        scale: float,
        colour: Colour,
    ) -> None:
        """Fill the disc."""
        centre = _to_px(self.cx_mm, self.cy_mm, centre_px, scale)
        radius = max(1.0, self.r_mm * scale)
        # aacircle honours fractional centres and radii; draw.circle truncates both.
        pygame.draw.aacircle(surface, colour, centre, radius)

    def outline(
        self,
        surface: pygame.Surface,
        centre_px: tuple[float, float],
        scale: float,
        colour: Colour,
        width_px: int,
    ) -> None:
        """Draw the ring line. Its outer edge is the circle, as ring sizes are measured."""
        centre = _to_px(self.cx_mm, self.cy_mm, centre_px, scale)
        radius = self.r_mm * scale
        if radius < 2:
            return
        pygame.draw.aacircle(surface, colour, centre, radius, max(1, min(width_px, int(radius))))


@dataclass(frozen=True)
class Polygon:
    """A simple polygon given by its corners in target mm, in order."""

    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if len(self.points) < 3:
            raise ValueError("a polygon needs at least three corners")

    def _contains(self, x: float, y: float) -> bool:
        """Even-odd ray cast. Points exactly on an edge may land either side."""
        inside = False
        pts = self.points
        for i, (x1, y1) in enumerate(pts):
            x2, y2 = pts[i - 1]
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                inside = not inside
        return inside

    def signed_distance(self, x_mm: float, y_mm: float) -> float:
        """Distance from the point to the nearest edge, negative inside."""
        best = math.inf
        pts = self.points
        for i, (x1, y1) in enumerate(pts):
            x2, y2 = pts[i - 1]
            dx, dy = x2 - x1, y2 - y1
            length_sq = dx * dx + dy * dy
            if length_sq == 0:
                t = 0.0
            else:
                t = max(0.0, min(1.0, ((x_mm - x1) * dx + (y_mm - y1) * dy) / length_sq))
            best = min(best, math.hypot(x_mm - (x1 + t * dx), y_mm - (y1 + t * dy)))
        return -best if self._contains(x_mm, y_mm) else best

    def bounds(self) -> tuple[float, float, float, float]:
        """Return the bounding box in target mm."""
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return (min(xs), min(ys), max(xs), max(ys))

    def _px(self, centre_px: tuple[float, float], scale: float) -> list[tuple[float, float]]:
        return [_to_px(x, y, centre_px, scale) for x, y in self.points]

    def fill(
        self,
        surface: pygame.Surface,
        centre_px: tuple[float, float],
        scale: float,
        colour: Colour,
    ) -> None:
        """Fill the polygon."""
        pts = self._px(centre_px, scale)
        pygame.draw.polygon(surface, colour, pts)
        pygame.draw.aalines(surface, colour, True, pts)

    def outline(
        self,
        surface: pygame.Surface,
        centre_px: tuple[float, float],
        scale: float,
        colour: Colour,
        width_px: int,
    ) -> None:
        """Draw the polygon's edge."""
        pts = self._px(centre_px, scale)
        if width_px <= 1:
            pygame.draw.aalines(surface, colour, True, pts)
        else:
            pygame.draw.lines(surface, colour, True, pts, width_px)


def rect(width_mm: float, height_mm: float, cx_mm: float = 0.0, cy_mm: float = 0.0) -> Polygon:
    """Return an axis-aligned rectangle of the given size centred on (cx, cy)."""
    if not (width_mm > 0 and height_mm > 0):
        raise ValueError("rectangle sides must be positive")
    hw, hh = width_mm / 2.0, height_mm / 2.0
    return Polygon(
        (
            (cx_mm - hw, cy_mm - hh),
            (cx_mm + hw, cy_mm - hh),
            (cx_mm + hw, cy_mm + hh),
            (cx_mm - hw, cy_mm + hh),
        )
    )


# --------------------------------------------------------------------------- zones and targets


@dataclass(frozen=True)
class Label:
    """Text printed on the target, centred on a point in target mm."""

    text: str
    x_mm: float
    y_mm: float
    height_mm: float
    colour: Colour


@dataclass(frozen=True)
class Zone:
    """One scoring zone: the shape, what it is worth, and how it is drawn."""

    name: str  # goes into ScoreResult.zone, e.g. "10", "X", "A", "hit"
    points: int
    shape: Shape
    fill: Colour
    line: Colour | None = None  # colour of the line drawn on the zone's edge, if any
    labels: tuple[Label, ...] = ()


@dataclass(frozen=True)
class Target:
    """A target: zones best first, plus non-scoring backdrop shapes.

    ``size_mm`` is the real width and height of everything drawn, centred on the
    target centre (0, 0), which is also the centre the app places on screen.
    """

    id: str
    name: str
    zones: tuple[Zone, ...]
    source: str = ""
    description: str = ""
    backdrop: tuple[tuple[Shape, Colour], ...] = ()
    line_width_mm: float = 0.4
    bullet_diameter_mm: float = DEFAULT_BULLET_DIAMETER_MM
    size_mm: tuple[float, float] = field(init=False)

    def __post_init__(self) -> None:
        if not self.zones:
            raise ValueError(f"target {self.id!r} has no zones")
        if not (math.isfinite(self.bullet_diameter_mm) and self.bullet_diameter_mm >= 0):
            raise ValueError(
                f"bullet_diameter_mm must be zero or positive, got {self.bullet_diameter_mm!r}"
            )
        boxes = [z.shape.bounds() for z in self.zones] + [s.bounds() for s, _ in self.backdrop]
        half_w = max(max(abs(b[0]), abs(b[2])) for b in boxes)
        half_h = max(max(abs(b[1]), abs(b[3])) for b in boxes)
        object.__setattr__(self, "size_mm", (2.0 * half_w, 2.0 * half_h))

    @property
    def max_points(self) -> int:
        """The most one shot can score on this target."""
        return max(z.points for z in self.zones)

    def with_bullet_diameter(self, bullet_diameter_mm: float) -> Target:
        """Return a copy that scores line touches with a different bullet diameter."""
        return dataclasses.replace(self, bullet_diameter_mm=float(bullet_diameter_mm))

    # ------------------------------------------------------------------ scoring

    def zone_at(self, x_mm: float, y_mm: float) -> Zone | None:
        """Return the best zone the bullet hole centred here touches, or None for a miss."""
        if not (math.isfinite(x_mm) and math.isfinite(y_mm)):
            raise ValueError(f"shot position must be finite, got ({x_mm!r}, {y_mm!r})")
        reach = self.bullet_diameter_mm / 2.0 + _EPS_MM
        for zone in self.zones:
            if zone.shape.signed_distance(x_mm, y_mm) <= reach:
                return zone
        return None

    def score(self, x_mm: float, y_mm: float) -> ScoreResult:
        """Score a shot at (x_mm, y_mm) in target mm (x right, y up, about the centre)."""
        zone = self.zone_at(x_mm, y_mm)
        radius = math.hypot(x_mm, y_mm)
        if zone is None:
            return ScoreResult(False, "miss", 0, float(x_mm), float(y_mm), radius)
        return ScoreResult(True, zone.name, zone.points, float(x_mm), float(y_mm), radius)

    # ------------------------------------------------------------------ drawing

    def _fill_zones(
        self,
        surface: pygame.Surface,
        centre_px: tuple[float, float],
        scale: float,
        colours: list[Colour],
    ) -> None:
        """Paint every zone, worst first so better zones end up on top, as scoring ranks them."""
        for zone, colour in reversed(list(zip(self.zones, colours, strict=True))):
            zone.shape.fill(surface, centre_px, scale, colour)

    def draw(self, surface: pygame.Surface, centre_px: tuple[float, float], scale: float) -> None:
        """Draw the target with its centre at ``centre_px``; ``scale`` is px per target mm."""
        _check_scale(scale)
        for shape, colour in self.backdrop:
            shape.fill(surface, centre_px, scale, colour)
        self._fill_zones(surface, centre_px, scale, [z.fill for z in self.zones])
        width_px = max(1, round(self.line_width_mm * scale))
        for zone in reversed(self.zones):
            if zone.line is not None:
                zone.shape.outline(surface, centre_px, scale, zone.line, width_px)
        for zone in self.zones:
            for label in zone.labels:
                _draw_label(surface, label, centre_px, scale)

    def draw_zone_map(
        self, surface: pygame.Surface, centre_px: tuple[float, float], scale: float
    ) -> dict[Colour, Zone]:
        """Paint each zone in its own flat colour, with no lines or labels.

        Uses the same painting routine as ``draw``. Returns colour -> zone, so a
        test or a debug view can read a pixel and know which zone was painted there.
        Pixels on a zone's edge are blended and match no entry.
        """
        _check_scale(scale)
        colours = [zone_map_colour(i) for i in range(len(self.zones))]
        self._fill_zones(surface, centre_px, scale, colours)
        return dict(zip(colours, self.zones, strict=True))


def zone_map_colour(index: int) -> Colour:
    """Return the flat colour ``draw_zone_map`` uses for the zone at ``index``."""
    step = (index % 12) + 1
    return (step * 20, 255 - step * 20, (index * 67) % 256)


def _check_scale(scale: float) -> None:
    if not (isinstance(scale, int | float) and math.isfinite(scale) and scale > 0):
        raise ValueError(f"scale must be a positive number, got {scale!r}")


_fonts: dict[int, pygame.font.Font] = {}


def _font(size_px: int) -> pygame.font.Font:
    """Return pygame's built-in font at ``size_px``, cached (survives a pygame restart)."""
    if not pygame.font.get_init():
        pygame.font.init()
        _fonts.clear()
    cached = _fonts.get(size_px)
    if cached is not None:
        try:
            cached.get_height()  # raises if the font module was restarted since
            return cached
        except pygame.error:
            _fonts.clear()
    _fonts[size_px] = pygame.font.Font(None, size_px)
    return _fonts[size_px]


def _draw_label(
    surface: pygame.Surface, label: Label, centre_px: tuple[float, float], scale: float
) -> None:
    """Draw one label if it is large enough to read."""
    height_px = int(label.height_mm * scale)
    if height_px < MIN_LABEL_PX:
        return
    # The built-in font's digits and capitals are about 0.65 of the nominal size.
    text = _font(min(int(height_px / 0.65), 400)).render(label.text, True, label.colour)
    surface.blit(text, text.get_rect(center=_to_px(label.x_mm, label.y_mm, centre_px, scale)))


# --------------------------------------------------------------------------- bullseye

ISSF_SOURCE = (
    "ISSF General Technical Rules, 6.3.4 '25 m Precision Pistol and 50 m Pistol Target': "
    "10 ring 50 mm, each lower ring 50 mm wider in diameter down to the 1 ring at 500 mm, "
    "inner ten 25 mm, black aiming mark = rings 7 to 10 (200 mm), ring lines 0.2 to 0.5 mm, "
    "numbers 1 to 9 printed, card at least 550 mm wide by 520 mm high. A shot hole touching "
    "a ring line scores the higher ring. Ring sizes are the widely published ones; the card "
    "size and the rule number were written from memory and not re-read."
)

# Ring number -> outside diameter in mm.
ISSF_25M_PRECISION_RING_DIAMETERS_MM: dict[int, float] = {
    10: 50.0,
    9: 100.0,
    8: 150.0,
    7: 200.0,
    6: 250.0,
    5: 300.0,
    4: 350.0,
    3: 400.0,
    2: 450.0,
    1: 500.0,
}
ISSF_25M_PRECISION_INNER_TEN_MM = 25.0
ISSF_25M_PRECISION_BLACK_FROM_RING = 7  # rings 7 to 10 are black
ISSF_25M_PRECISION_CARD_MM = (550.0, 520.0)


def _ring_target(
    target_id: str,
    name: str,
    ring_diameters_mm: dict[int, float],
    inner_mm: float | None,
    black_from_ring: int,
    card_mm: tuple[float, float],
    unnumbered: tuple[int, ...],
    source: str,
    description: str,
) -> Target:
    """Build a ring target from a table of ring number -> outside diameter."""
    rings = sorted(ring_diameters_mm.items(), key=lambda item: item[1])  # smallest first
    best = rings[0][0]
    zones: list[Zone] = []
    if inner_mm is not None:
        # The inner ten sits inside the best ring, which is black here.
        zones.append(Zone("X", best, Circle(inner_mm / 2.0), BLACK, PAPER))
    inner_radius = 0.0
    for number, diameter in rings:
        radius = diameter / 2.0
        black = number >= black_from_ring
        fill, ink = (BLACK, PAPER) if black else (PAPER, BLACK)
        # No line on the edge of the black: the change of colour is the line.
        line = None if number == black_from_ring else ink
        labels: tuple[Label, ...] = ()
        if number not in unnumbered:
            mid = (radius + inner_radius) / 2.0
            height = (radius - inner_radius) * 0.5
            labels = tuple(
                Label(str(number), x, y, height, ink)
                for x, y in ((-mid, 0.0), (mid, 0.0), (0.0, mid), (0.0, -mid))
            )
        zones.append(Zone(str(number), number, Circle(radius), fill, line, labels))
        inner_radius = radius
    return Target(
        id=target_id,
        name=name,
        zones=tuple(zones),
        source=source,
        description=description,
        backdrop=((rect(*card_mm), PAPER),),
        line_width_mm=0.35,
    )


BULLSEYE = _ring_target(
    "bullseye",
    "Bullseye (ISSF 25 m precision pistol)",
    ISSF_25M_PRECISION_RING_DIAMETERS_MM,
    ISSF_25M_PRECISION_INNER_TEN_MM,
    ISSF_25M_PRECISION_BLACK_FROM_RING,
    ISSF_25M_PRECISION_CARD_MM,
    unnumbered=(10,),
    source=ISSF_SOURCE,
    description="Ten rings, 1 to 10 points, inner ten shown as X (10 points). Made for 25 m.",
)


# --------------------------------------------------------------------------- silhouette

IPSC_SOURCE = (
    "USPSA-style silhouette: modelled on the USPSA 'metric' target (the IPSC cardboard "
    "target; IPSC Handgun Competition Rules, Appendix B2). It is not an official target. "
    "Matches the real one, from memory: overall scoring area 18 x 30 in (45 cm wide by 75 cm "
    "high); head 15 x 15 cm; body an octagon 45 x 60 cm with 15 cm corner cuts; body A zone "
    "15 x 28 cm; head A zone 10 x 5 cm, centred in the head; C zone 30 cm wide. "
    "The C and D zone boundaries are approximate: they were RECONSTRUCTED and could not be "
    "confirmed against the rule book drawing. That covers the C zone's height (45 cm, from "
    "the base of the head down), its 7.5 cm corner cuts, and the body A zone's height on "
    "the target (its top 5 cm below the base of the head). The 0.5 cm non-scoring border "
    "of the real target is left out. Points are minor power factor: A 5, C 3, D 1. The "
    "head outside its A zone scores as C (USPSA calls it B, same points). A hit touching "
    "a scoring line scores the higher zone (IPSC rule 9.5.2)."
)

# All in mm, measured from the bottom centre of the scoring area (y up); shifted to the
# centre of the 450 x 750 mm scoring area below.
_IPSC_HEIGHT_MM = 750.0
_IPSC_BODY = ((-75, 0), (75, 0), (225, 150), (225, 450), (75, 600), (-75, 600), (-225, 450),
              (-225, 150))  # fmt: skip
_IPSC_C_BODY = ((-75, 150), (75, 150), (150, 225), (150, 525), (75, 600), (-75, 600),
                (-150, 525), (-150, 225))  # fmt: skip
_IPSC_A_BODY = ((-75, 270), (75, 270), (75, 550), (-75, 550))
_IPSC_HEAD = ((-75, 600), (75, 600), (75, 750), (-75, 750))
_IPSC_A_HEAD = ((-50, 650), (50, 650), (50, 700), (-50, 700))
IPSC_POINTS_MINOR = {"A": 5, "C": 3, "D": 1}


def _ipsc_poly(points: tuple[tuple[float, float], ...]) -> Polygon:
    """Shift bottom-centre coordinates so the scoring area's centre is (0, 0)."""
    return Polygon(tuple((float(x), y - _IPSC_HEIGHT_MM / 2.0) for x, y in points))


def _silhouette() -> Target:
    def letter(text: str, y_from_bottom: float) -> tuple[Label, ...]:
        return (Label(text, 0.0, y_from_bottom - _IPSC_HEIGHT_MM / 2.0, 30.0, CARDBOARD_LINE),)

    pts = IPSC_POINTS_MINOR
    zones = (
        Zone("A", pts["A"], _ipsc_poly(_IPSC_A_HEAD), CARDBOARD, CARDBOARD_LINE),
        Zone("A", pts["A"], _ipsc_poly(_IPSC_A_BODY), CARDBOARD, CARDBOARD_LINE, letter("A", 410)),
        Zone("C", pts["C"], _ipsc_poly(_IPSC_HEAD), CARDBOARD, CARDBOARD_LINE),
        Zone("C", pts["C"], _ipsc_poly(_IPSC_C_BODY), CARDBOARD, CARDBOARD_LINE, letter("C", 210)),
        Zone("D", pts["D"], _ipsc_poly(_IPSC_BODY), CARDBOARD, CARDBOARD_LINE, letter("D", 75)),
    )
    return Target(
        id="silhouette",
        name="USPSA-style silhouette",
        zones=zones,
        source=IPSC_SOURCE,
        description=(
            "Head and body with A, C and D zones: 5, 3 and 1 points (minor). Overall size, "
            "head and A zones as the USPSA metric target; the C and D zone boundaries are "
            "approximate."
        ),
        line_width_mm=1.0,
    )


SILHOUETTE = _silhouette()


# --------------------------------------------------------------------------- plain shapes

PLAIN_SOURCE = "Plain shape of the stated real size. Hit or miss, 1 point per hit."
PLATE_SOURCE = (
    "Round steel plate of a common real size (8 in = 203.2 mm, 12 in = 304.8 mm). "
    "Hit or miss, 1 point per hit."
)


def _plain(
    target_id: str, name: str, shape: Shape, fill: Colour, line: Colour, source: str
) -> Target:
    return Target(
        id=target_id,
        name=name,
        zones=(Zone("hit", 1, shape, fill, line),),
        source=source,
        description="Hit or miss, 1 point per hit.",
        line_width_mm=1.5,
    )


_TARGETS: dict[str, Target] = {
    t.id: t
    for t in (
        BULLSEYE,
        SILHOUETTE,
        _plain("circle-100", "Circle 100 mm", Circle(50.0), PAPER, PAPER_EDGE, PLAIN_SOURCE),
        _plain("circle-150", "Circle 150 mm", Circle(75.0), PAPER, PAPER_EDGE, PLAIN_SOURCE),
        _plain("circle-200", "Circle 200 mm", Circle(100.0), PAPER, PAPER_EDGE, PLAIN_SOURCE),
        _plain("square-150", "Square 150 mm", rect(150.0, 150.0), PAPER, PAPER_EDGE, PLAIN_SOURCE),
        _plain("plate-8in", "Steel plate 8 in (203 mm)", Circle(101.6), STEEL, STEEL_RIM,
               PLATE_SOURCE),  # fmt: skip
        _plain("plate-12in", "Steel plate 12 in (305 mm)", Circle(152.4), STEEL, STEEL_RIM,
               PLATE_SOURCE),  # fmt: skip
    )
}


def all_targets() -> list[Target]:
    """Return every built-in target, in menu order."""
    return list(_TARGETS.values())


def target_ids() -> list[str]:
    """Return the ids of every built-in target, in menu order."""
    return list(_TARGETS)


CIRCLE_ID_PREFIX = "circle-"
CIRCLE_MM_MAX = 2000
"""The largest plain circle ``get_target`` builds from an id such as ``circle-75``."""


def circle_id(diameter_mm: float) -> str:
    """Return the id of the plain circle of this diameter in whole mm, e.g. ``circle-75``."""
    if not math.isfinite(diameter_mm):
        raise ValueError(f"circle diameter must be a number, got {diameter_mm!r}")
    whole = int(round(diameter_mm))
    if not 1 <= whole <= CIRCLE_MM_MAX:
        raise ValueError(f"circle diameter must be 1 to {CIRCLE_MM_MAX} mm, got {diameter_mm!r}")
    return f"{CIRCLE_ID_PREFIX}{whole}"


_sized_circles: dict[str, Target] = {}


def _sized_circle(target_id: str) -> Target | None:
    """Return the plain circle an id such as ``circle-75`` names, or None if it names none.

    Any whole diameter from 1 to ``CIRCLE_MM_MAX`` mm, written without a sign or
    leading zeros, so that every circle has one id. It is the same plain circle
    as the fixed ones (hit or miss, 1 point), only of another size.
    """
    known = _sized_circles.get(target_id)
    if known is not None:
        return known
    digits = target_id[len(CIRCLE_ID_PREFIX) :] if target_id.startswith(CIRCLE_ID_PREFIX) else ""
    if not (digits.isascii() and digits.isdigit()) or digits.startswith("0") or len(digits) > 4:
        return None
    diameter = int(digits)
    if diameter > CIRCLE_MM_MAX:
        return None
    target = _plain(
        target_id, f"Circle {diameter} mm", Circle(diameter / 2.0), PAPER, PAPER_EDGE, PLAIN_SOURCE
    )
    _sized_circles[target_id] = target
    return target


def get_target(target_id: str, bullet_diameter_mm: float | None = None) -> Target:
    """Return the target with this id; unknown ids raise KeyError naming the known ids.

    Besides the built-in targets, ``circle-<n>`` gives a plain circle of ``n``
    whole mm (Jump mode's small circle is saved in history under such an id).
    ``bullet_diameter_mm`` overrides the 9 mm default used for line-touch scoring.
    """
    target = _TARGETS.get(target_id) if isinstance(target_id, str) else None
    if target is None and isinstance(target_id, str):
        target = _sized_circle(target_id)
    if target is None:
        known = ", ".join(_TARGETS)
        raise KeyError(
            f"unknown target id {target_id!r}; known ids: {known}, and circle-<whole mm>"
        )
    if bullet_diameter_mm is None:
        return target
    return target.with_bullet_diameter(bullet_diameter_mm)
