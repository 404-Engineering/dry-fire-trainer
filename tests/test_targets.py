"""Tests for dryfire.targets: zone geometry, line-touch scoring, drawing agrees with scoring."""

import math

import pygame
import pytest

from dryfire import targets
from dryfire.geometry import screen_to_target_mm
from dryfire.targets import Circle, Polygon, get_target, rect

BG = (0, 0, 60)  # a colour no target uses


def point_target(target_id: str) -> targets.Target:
    """The target scoring the centre point only (bullet diameter 0)."""
    return get_target(target_id, bullet_diameter_mm=0.0)


# --------------------------------------------------------------------------- registry


def test_registry_has_the_required_targets():
    ids = [t.id for t in targets.all_targets()]
    assert ids == targets.target_ids()
    assert len(ids) == len(set(ids))
    for required in ("bullseye", "silhouette", "circle-100", "circle-150", "circle-200",
                     "square-150", "plate-8in", "plate-12in"):  # fmt: skip
        assert required in ids
        assert get_target(required).id == required


def test_default_settings_target_exists():
    from dryfire.types import Settings

    assert get_target(Settings().target_id).id == "bullseye"


def test_unknown_id_raises_keyerror_with_known_ids():
    with pytest.raises(KeyError) as info:
        get_target("nope")
    message = str(info.value)
    assert "nope" in message
    for known in targets.target_ids():
        assert known in message


def test_every_target_names_its_source_and_size():
    for target in targets.all_targets():
        assert target.source
        assert target.name
        assert target.size_mm[0] > 0 and target.size_mm[1] > 0
        assert target.bullet_diameter_mm == 9.0


def test_sizes():
    assert get_target("bullseye").size_mm == (550.0, 520.0)  # the card
    assert get_target("silhouette").size_mm == (450.0, 750.0)
    assert get_target("circle-150").size_mm == (150.0, 150.0)
    assert get_target("square-150").size_mm == (150.0, 150.0)
    assert get_target("plate-8in").size_mm == pytest.approx((203.2, 203.2))


def test_bullet_diameter_override_does_not_change_the_shared_target():
    custom = get_target("bullseye", bullet_diameter_mm=5.6)
    assert custom.bullet_diameter_mm == 5.6
    assert get_target("bullseye").bullet_diameter_mm == 9.0
    with pytest.raises(ValueError, match="bullet_diameter_mm"):
        get_target("bullseye", bullet_diameter_mm=-1)


def test_non_finite_position_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        get_target("bullseye").score(float("nan"), 0.0)


# --------------------------------------------------------------------------- shapes


def test_circle_signed_distance():
    circle = Circle(50.0, 10.0, -5.0)
    assert circle.signed_distance(10.0, -5.0) == pytest.approx(-50.0)
    assert circle.signed_distance(70.0, -5.0) == pytest.approx(10.0)
    assert circle.bounds() == (-40.0, -55.0, 60.0, 45.0)


def test_rect_signed_distance():
    box = rect(100.0, 40.0)
    assert box.signed_distance(0.0, 0.0) == pytest.approx(-20.0)
    assert box.signed_distance(60.0, 0.0) == pytest.approx(10.0)
    assert box.signed_distance(0.0, -25.0) == pytest.approx(5.0)
    # Off a corner the distance is to the corner itself: 3-4-5 triangle.
    assert box.signed_distance(53.0, 24.0) == pytest.approx(5.0)
    assert box.bounds() == (-50.0, -20.0, 50.0, 20.0)


def test_shapes_reject_nonsense():
    with pytest.raises(ValueError):
        Circle(0.0)
    with pytest.raises(ValueError):
        rect(10.0, 0.0)
    with pytest.raises(ValueError):
        Polygon(((0.0, 0.0), (1.0, 1.0)))


# --------------------------------------------------------------------------- bullseye

ISSF_RADII = {10: 25, 9: 50, 8: 75, 7: 100, 6: 125, 5: 150, 4: 175, 3: 200, 2: 225, 1: 250}


def test_bullseye_uses_the_issf_dimensions():
    assert targets.ISSF_25M_PRECISION_RING_DIAMETERS_MM == {
        ring: 2.0 * radius for ring, radius in ISSF_RADII.items()
    }
    assert targets.ISSF_25M_PRECISION_INNER_TEN_MM == 25.0
    bullseye = get_target("bullseye")
    assert [z.name for z in bullseye.zones] == ["X"] + [str(n) for n in range(10, 0, -1)]
    assert bullseye.max_points == 10
    # Rings 7 to 10 and the X are black, 1 to 6 are white.
    for zone in bullseye.zones:
        black = zone.name == "X" or int(zone.name) >= 7
        assert zone.fill == (targets.BLACK if black else targets.PAPER)


def test_bullseye_centre_is_x_worth_ten():
    result = point_target("bullseye").score(0.0, 0.0)
    assert (result.hit, result.zone, result.points, result.radius_mm) == (True, "X", 10, 0.0)


def test_bullseye_inner_ten_boundary():
    bullseye = point_target("bullseye")
    assert bullseye.score(12.49, 0.0).zone == "X"
    inside = bullseye.score(12.51, 0.0)
    assert (inside.zone, inside.points) == ("10", 10)


@pytest.mark.parametrize("ring", range(10, 0, -1))
@pytest.mark.parametrize("angle_deg", [0, 90, 217])
def test_bullseye_every_ring_boundary(ring, angle_deg):
    bullseye = point_target("bullseye")
    radius = ISSF_RADII[ring]
    ux, uy = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))

    just_inside = bullseye.score((radius - 0.01) * ux, (radius - 0.01) * uy)
    assert (just_inside.zone, just_inside.points, just_inside.hit) == (str(ring), ring, True)
    assert just_inside.radius_mm == pytest.approx(radius - 0.01)

    just_outside = bullseye.score((radius + 0.01) * ux, (radius + 0.01) * uy)
    if ring == 1:
        assert (just_outside.zone, just_outside.points, just_outside.hit) == ("miss", 0, False)
    else:
        assert (just_outside.zone, just_outside.points) == (str(ring - 1), ring - 1)


def test_bullseye_exactly_on_the_line_scores_the_higher_ring():
    assert point_target("bullseye").score(50.0, 0.0).zone == "9"
    assert point_target("bullseye").score(0.0, -250.0).zone == "1"


def test_bullseye_line_touch_with_bullet_diameter():
    bullseye = get_target("bullseye")  # 9 mm bullet: the hole reaches 4.5 mm
    # Centre 4.4 mm outside the 9 ring line (radius 50): the hole touches it, so 9.
    assert bullseye.score(54.4, 0.0).zone == "9"
    # 4.6 mm outside: clear of the line, so 8.
    assert bullseye.score(54.6, 0.0).zone == "8"
    # Same just outside the target: the hole touching the 1 ring is a 1, clear of it is a miss.
    assert bullseye.score(0.0, 254.4).points == 1
    assert bullseye.score(0.0, 254.6).hit is False
    # Inner ten: radius 12.5 + 4.5.
    assert bullseye.score(16.9, 0.0).zone == "X"
    assert bullseye.score(17.1, 0.0).zone == "10"


def test_bullseye_other_bullet_diameters():
    small = get_target("bullseye", bullet_diameter_mm=5.6)  # .22
    assert small.score(52.7, 0.0).zone == "9"
    assert small.score(52.9, 0.0).zone == "8"


def test_score_result_keeps_position_and_sign():
    result = get_target("bullseye").score(-30.0, 40.0)
    assert (result.x_mm, result.y_mm) == (-30.0, 40.0)
    assert result.radius_mm == pytest.approx(50.0)


# --------------------------------------------------------------------------- silhouette
# Scoring area 450 x 750 mm, centre (0, 0): bottom edge y = -375, head base y = 225, top y = 375.


@pytest.mark.parametrize(
    ("x", "y", "zone", "points"),
    [
        # Body A zone: 150 wide, y from -105 to 175.
        (0, 35, "A", 5),
        (74.9, 174.9, "A", 5),
        (-74.9, -104.9, "A", 5),
        # Just outside each A edge is C.
        (75.1, 35, "C", 3),
        (-75.1, 35, "C", 3),
        (0, 175.1, "C", 3),
        (0, -105.1, "C", 3),
        # Body C zone: 300 wide, y from -225 to 225, 75 mm corner cuts.
        (149.9, 0, "C", 3),
        (150.1, 0, "D", 1),
        (-149.9, 0, "C", 3),
        (-150.1, 0, "D", 1),
        (0, -224.9, "C", 3),
        (0, -225.1, "D", 1),
        # C corner cut bottom right runs from (75, -225) to (150, -150): midpoint (112.5, -187.5).
        (112.0, -187.0, "C", 3),
        (113.0, -188.0, "D", 1),
        # C corner cut top right runs from (150, 150) to (75, 225). That is the same line as
        # the shoulder (x + y = 300), so in this reconstruction C meets the edge there: no D.
        (112.0, 187.0, "C", 3),
        (113.0, 188.0, "miss", 0),
        # D zone: the whole body, 450 wide, y from -375 to 225, 150 mm corner cuts.
        (224.9, 0, "D", 1),
        (225.1, 0, "miss", 0),
        (-224.9, 0, "D", 1),
        (-225.1, 0, "miss", 0),
        (0, -374.9, "D", 1),
        (0, -375.1, "miss", 0),
        # D corner cut bottom right runs from (75, -375) to (225, -225): midpoint (150, -300).
        (149.5, -299.5, "D", 1),
        (150.5, -300.5, "miss", 0),
        # Shoulder, top right, runs from (225, 75) to (75, 225). Its outer half is D.
        (187.0, 112.0, "D", 1),
        (188.0, 113.0, "miss", 0),
        (-187.0, 112.0, "D", 1),
        (-188.0, 113.0, "miss", 0),
        # Head: 150 x 150, y from 225 to 375. A zone 100 x 50, y from 275 to 325.
        (0, 300, "A", 5),
        (49.9, 324.9, "A", 5),
        (50.1, 300, "C", 3),
        (0, 325.1, "C", 3),
        (0, 274.9, "C", 3),
        (74.9, 374.9, "C", 3),
        (75.1, 300, "miss", 0),
        (0, 375.1, "miss", 0),
        (-75.1, 300, "miss", 0),
        # Beside the head, above the shoulder.
        (150, 300, "miss", 0),
        # The neck: just under the head base is still C (the C zone meets the head).
        (0, 224.0, "C", 3),
    ],
)
def test_silhouette_zones_and_edges(x, y, zone, points):
    result = point_target("silhouette").score(x, y)
    assert (result.zone, result.points) == (zone, points)
    assert result.hit is (zone != "miss")


def test_silhouette_points_are_minor_power_factor():
    assert targets.IPSC_POINTS_MINOR == {"A": 5, "C": 3, "D": 1}
    assert get_target("silhouette").max_points == 5


def test_silhouette_line_touch_scores_the_higher_zone():
    silhouette = get_target("silhouette")  # 9 mm bullet
    assert silhouette.score(79.4, 35).zone == "A"  # 4.4 mm outside the A line
    assert silhouette.score(79.6, 35).zone == "C"
    assert silhouette.score(154.4, 0).zone == "C"
    assert silhouette.score(154.6, 0).zone == "D"
    assert silhouette.score(229.4, 0).zone == "D"  # hole touches the edge of the target
    assert silhouette.score(229.6, 0).zone == "miss"
    # Diagonal shoulder: 4.5 mm reach measured square to the edge, i.e. 3.18 mm in x and y.
    assert silhouette.score(190.5, 115.5).zone == "D"  # 4.24 mm off the shoulder at (187.5, 112.5)
    assert silhouette.score(190.9, 115.9).zone == "miss"  # 4.81 mm off


# --------------------------------------------------------------------------- plain shapes


@pytest.mark.parametrize(
    ("target_id", "radius"),
    [("circle-100", 50.0), ("circle-150", 75.0), ("circle-200", 100.0), ("plate-8in", 101.6),
     ("plate-12in", 152.4)],  # fmt: skip
)
def test_round_targets_hit_or_miss(target_id, radius):
    target = point_target(target_id)
    assert target.max_points == 1
    centre = target.score(0.0, 0.0)
    assert (centre.hit, centre.zone, centre.points) == (True, "hit", 1)
    assert target.score(radius - 0.01, 0.0).hit
    edge = target.score(0.0, -(radius + 0.01))
    assert (edge.hit, edge.zone, edge.points) == (False, "miss", 0)
    # With the 9 mm bullet an edge hit counts up to 4.5 mm out.
    assert get_target(target_id).score(radius + 4.4, 0.0).hit
    assert not get_target(target_id).score(radius + 4.6, 0.0).hit


def test_square_hit_or_miss():
    square = point_target("square-150")
    assert square.score(74.9, -74.9).hit
    assert not square.score(75.1, 0.0).hit
    assert not square.score(0.0, 75.1).hit
    # A circle of the same size would miss this corner; the square hits.
    assert square.score(70.0, 70.0).hit
    with_bullet = get_target("square-150")
    assert with_bullet.score(79.4, 0.0).hit
    assert not with_bullet.score(79.6, 0.0).hit
    # Off the corner the reach is measured to the corner: 3 mm + 3 mm is 4.24 mm away.
    assert with_bullet.score(78.0, 78.0).hit
    assert not with_bullet.score(78.5, 78.5).hit


# --------------------------------------------------------------------------- drawing


def _fit_scale(target: targets.Target, size_px: int) -> float:
    return (size_px - 20) / max(target.size_mm)


def _near_any_edge(target: targets.Target, x_mm: float, y_mm: float, tol_mm: float) -> bool:
    shapes = [z.shape for z in target.zones] + [s for s, _ in target.backdrop]
    return any(abs(s.signed_distance(x_mm, y_mm)) < tol_mm for s in shapes)


def _zone_for_colour(colour_to_zone: dict, rgb: tuple) -> targets.Zone | None:
    """Look a pixel up in the zone map.

    pygame's smoothed circle leaves a faint seam about 2.5 px inside its edge, up to 8 levels
    off the fill colour, so allow 9. Zone map colours are at least 20 levels apart.
    """
    for colour, zone in colour_to_zone.items():
        if max(abs(a - b) for a, b in zip(colour, rgb, strict=True)) <= 9:
            return zone
    return None


def test_zone_map_colours_are_far_apart():
    colours = [targets.zone_map_colour(i) for i in range(12)]
    for i, first in enumerate(colours):
        assert max(abs(a - b) for a, b in zip(first, BG, strict=True)) > 10
        for second in colours[i + 1 :]:
            assert max(abs(a - b) for a, b in zip(first, second, strict=True)) >= 20


@pytest.mark.parametrize("target_id", targets.target_ids())
@pytest.mark.parametrize("size_px", [240, 601])
def test_zone_map_pixels_match_scored_zone(target_id, size_px):
    """What is painted at a pixel is the zone that a shot at that pixel scores."""
    target = point_target(target_id)
    surface = pygame.Surface((size_px, size_px))
    surface.fill(BG)
    centre = (size_px / 2.0, size_px / 2.0)
    scale = _fit_scale(target, size_px)
    colour_to_zone = target.draw_zone_map(surface, centre, scale)
    assert len(colour_to_zone) == len(target.zones)

    checked = 0
    seen: set[int] = set()
    for px in range(1, size_px, 3):
        for py in range(1, size_px, 3):
            x_mm, y_mm = screen_to_target_mm((px + 0.5, py + 0.5), centre, scale)
            if _near_any_edge(target, x_mm, y_mm, 2.5 / scale):
                continue  # within 2.5 px of a boundary: rounding may go either way
            painted = _zone_for_colour(colour_to_zone, tuple(surface.get_at((px, py))[:3]))
            scored = target.zone_at(x_mm, y_mm)
            assert painted is scored, f"pixel {(px, py)} = {(x_mm, y_mm)} mm"
            checked += 1
            if scored is not None:
                seen.add(target.zones.index(scored))
    assert checked > 1000
    if size_px > 500:
        assert seen == set(range(len(target.zones)))  # every zone was sampled


@pytest.mark.parametrize("target_id", targets.target_ids())
def test_drawn_colours_match_scored_zone(target_id):
    """The real drawing shows each zone's own fill where a shot scores that zone."""
    size_px = 601
    target = point_target(target_id)
    surface = pygame.Surface((size_px, size_px))
    surface.fill(BG)
    centre = (size_px / 2.0, size_px / 2.0)
    scale = _fit_scale(target, size_px)
    target.draw(surface, centre, scale)

    labels = [label for zone in target.zones for label in zone.labels]
    checked = 0
    for px in range(1, size_px, 3):
        for py in range(1, size_px, 3):
            x_mm, y_mm = screen_to_target_mm((px + 0.5, py + 0.5), centre, scale)
            if _near_any_edge(target, x_mm, y_mm, 3.0 / scale + target.line_width_mm):
                continue
            if any(
                math.hypot(x_mm - lb.x_mm, y_mm - lb.y_mm) < 1.5 * lb.height_mm for lb in labels
            ):
                continue  # text is printed here
            zone = target.zone_at(x_mm, y_mm)
            if zone is not None:
                expected = zone.fill
            else:
                expected = BG
                for shape, colour in target.backdrop:
                    if shape.signed_distance(x_mm, y_mm) < 0:
                        expected = colour
            got = tuple(surface.get_at((px, py))[:3])
            # Smoothed fills can be a shade off; anything further is the wrong colour.
            assert max(abs(g - e) for g, e in zip(got, expected, strict=True)) <= 3, (
                f"pixel {(px, py)}: {got} is not {expected}"
            )
            checked += 1
    assert checked > 1000


def test_bullseye_ring_numbers_are_drawn_when_large_and_skipped_when_small():
    bullseye = get_target("bullseye")
    label = next(lb for z in bullseye.zones if z.name == "5" for lb in z.labels if lb.x_mm > 0)

    def ink_pixels(scale: float) -> int:
        size = int(520 * scale) + 20
        surface = pygame.Surface((size, size))
        centre = (size / 2.0, size / 2.0)
        bullseye.draw(surface, centre, scale)
        cx, cy = centre[0] + label.x_mm * scale, centre[1] - label.y_mm * scale
        half = int(label.height_mm * scale / 2)
        count = 0
        for px in range(int(cx) - half, int(cx) + half + 1):
            for py in range(int(cy) - half, int(cy) + half + 1):
                if sum(surface.get_at((px, py))[:3]) < 300:  # dark ink on the white 5 ring
                    count += 1
        return count

    assert ink_pixels(2.0) > 10  # 12.5 mm label is 25 px: drawn
    assert ink_pixels(0.5) == 0  # 6 px: too small, skipped


def test_ten_ring_is_not_numbered():
    bullseye = get_target("bullseye")
    numbered = {z.name for z in bullseye.zones if z.labels}
    assert numbered == {str(n) for n in range(1, 10)}


def test_draw_at_tiny_and_offscreen_scales_does_not_raise():
    surface = pygame.Surface((200, 150))
    for target in targets.all_targets():
        target.draw(surface, (100.0, 75.0), 0.01)  # a few pixels across
        target.draw(surface, (100.0, 75.0), 5.0)  # far larger than the surface
        target.draw(surface, (-500.0, 900.0), 1.0)  # centre off the surface


def test_draw_rejects_bad_scale():
    surface = pygame.Surface((50, 50))
    with pytest.raises(ValueError, match="scale"):
        get_target("bullseye").draw(surface, (25, 25), 0)
    with pytest.raises(ValueError, match="scale"):
        get_target("bullseye").draw_zone_map(surface, (25, 25), -1.0)


def test_no_large_saturated_red_area():
    """A red laser dot must stay detectable: no target colour is strongly red."""
    for target in targets.all_targets():
        colours = [z.fill for z in target.zones] + [c for _, c in target.backdrop]
        colours += [z.line for z in target.zones if z.line is not None]
        for red, green, blue in colours:
            colour = (red, green, blue)
            assert red <= 1.3 * max(green, blue, 1) or red < 40, f"{target.id}: {colour}"


# --------------------------------------------------------------------------- cross-module checks


def test_silhouette_is_named_uspsa_style_and_says_c_and_d_are_approximate():
    silhouette = get_target("silhouette")
    assert silhouette.id == "silhouette"
    assert silhouette.name == "USPSA-style silhouette"
    for text in (silhouette.description, silhouette.source):
        assert "C and D zone boundaries are approximate" in text
    assert silhouette.size_mm == (450.0, 750.0)  # 18 x 30 in overall, unchanged


def test_label_font_survives_a_font_module_restart():
    """Another module may restart pygame's fonts first; a cached font is then dead."""
    import pygame

    pygame.font.init()
    targets._font(20).render("7", True, (0, 0, 0))
    pygame.font.quit()
    pygame.font.init()  # somebody else re-initialised it: the cache does not notice
    assert targets._font(20).render("7", True, (0, 0, 0)).get_width() > 0
