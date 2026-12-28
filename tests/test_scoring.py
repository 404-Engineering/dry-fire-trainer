"""Tests for dryfire.scoring: screen position to Shot, and the session tally."""

import pytest

from dryfire import scoring
from dryfire.geometry import px_per_target_mm, target_mm_to_screen
from dryfire.targets import get_target
from dryfire.types import DisplayProfile, ScoreResult, Shot

CENTRE = (1280.0, 720.0)


def test_score_screen_hit_at_centre():
    shot = scoring.score_screen_hit(get_target("bullseye"), CENTRE, CENTRE, 2.0, 1.5, "mouse")
    assert isinstance(shot, Shot)
    assert (shot.t, shot.screen_x, shot.screen_y, shot.source) == (1.5, 1280.0, 720.0, "mouse")
    assert (shot.score.zone, shot.score.points, shot.score.hit) == ("X", 10, True)
    assert (shot.score.x_mm, shot.score.y_mm) == (0.0, 0.0)


def test_score_screen_hit_keeps_the_target_centre_and_the_mode():
    target = get_target("bullseye")
    still = scoring.score_screen_hit(target, CENTRE, CENTRE, 2.0, 1.5, "mouse")
    assert (still.mode, still.pattern, still.speed_mm_s) == ("static", "", 0.0)
    assert (still.target_x, still.target_y) == CENTRE
    # A moving target: the same flash is a 10 or a miss depending on where the target was.
    spot = (2000.0, 300.0)
    moving = scoring.score_screen_hit(
        target, spot, spot, 2.0, 1.5, "camera", mode="moving", pattern="drift", speed_mm_s=100.0
    )
    assert (moving.mode, moving.pattern, moving.speed_mm_s) == ("moving", "drift", 100.0)
    assert (moving.target_x, moving.target_y) == spot and moving.score.zone == "X"
    assert (moving.screen_x, moving.screen_y) == spot
    missed = scoring.score_screen_hit(target, spot, CENTRE, 2.0, 1.5, "camera", mode="jump")
    assert missed.mode == "jump" and not missed.score.hit
    with pytest.raises(ValueError, match="mode must be one of"):
        scoring.score_screen_hit(target, spot, spot, 2.0, 0.0, "camera", mode="wobble")


def test_score_screen_hit_flips_y_and_scales():
    # 2 px per mm. 120 px right and 160 px ABOVE the centre is (+60, +80) mm: radius 100.
    target = get_target("bullseye", bullet_diameter_mm=0.0)
    shot = scoring.score_screen_hit(target, (1400.0, 560.0), CENTRE, 2.0, 0.0, "sim")
    assert (shot.score.x_mm, shot.score.y_mm) == pytest.approx((60.0, 80.0))
    assert shot.score.radius_mm == pytest.approx(100.0)
    assert shot.score.zone == "7"  # exactly on the 7 ring line


def test_score_screen_hit_real_display_example():
    # Monitor 2560 px over 597 mm, shooter 3 m, simulated 7 m: 1.83776 px per target mm.
    # A 150 mm circle is 275.66 px across, so its edge is 137.83 px from the centre.
    display = DisplayProfile("monitor", 2560, 1440, 597.0, 336.0)
    scale = px_per_target_mm(display, 3.0, 7.0)
    circle = get_target("circle-150", bullet_diameter_mm=0.0)
    inside = scoring.score_screen_hit(circle, (1417.0, 720.0), CENTRE, scale, 0.0, "camera")
    outside = scoring.score_screen_hit(circle, (1419.0, 720.0), CENTRE, scale, 0.0, "camera")
    assert inside.score.hit and inside.score.points == 1
    assert not outside.score.hit and outside.score.zone == "miss"


def test_score_screen_hit_round_trip_from_target_mm():
    silhouette = get_target("silhouette")
    scale = 0.9
    screen = target_mm_to_screen((0.0, 300.0), CENTRE, scale)  # the head A zone
    assert screen[1] < CENTRE[1]  # the head is towards the top of the screen
    shot = scoring.score_screen_hit(silhouette, screen, CENTRE, scale, 2.0, "camera")
    assert (shot.score.zone, shot.score.points) == ("A", 5)
    assert (shot.score.x_mm, shot.score.y_mm) == pytest.approx((0.0, 300.0))


def test_score_screen_hit_uses_the_targets_bullet_diameter():
    scale = 2.0
    screen = target_mm_to_screen((54.0, 0.0), CENTRE, scale)
    with_bullet = scoring.score_screen_hit(get_target("bullseye"), screen, CENTRE, scale, 0, "sim")
    point_only = scoring.score_screen_hit(
        get_target("bullseye", bullet_diameter_mm=0.0), screen, CENTRE, scale, 0, "sim"
    )
    assert with_bullet.score.zone == "9"
    assert point_only.score.zone == "8"


def test_score_screen_hit_rejects_bad_source_and_scale():
    with pytest.raises(ValueError, match="source"):
        scoring.score_screen_hit(get_target("bullseye"), CENTRE, CENTRE, 2.0, 0.0, "keyboard")
    with pytest.raises(ValueError, match="scale"):
        scoring.score_screen_hit(get_target("bullseye"), CENTRE, CENTRE, 0.0, 0.0, "mouse")


def _shot(points: int, hit: bool = True) -> Shot:
    zone = str(points) if hit else "miss"
    return Shot(0.0, 0.0, 0.0, ScoreResult(hit, zone, points, 0.0, 0.0, 0.0), "sim")


def test_tally_empty():
    result = scoring.tally([], 10)
    assert (result.shots, result.hits, result.points, result.max_points) == (0, 0, 0, 0)
    assert result.hit_rate == 0.0
    assert result.points_rate == 0.0
    assert result.misses == 0


def test_tally_counts():
    shots = [_shot(10), _shot(8), _shot(0, hit=False), _shot(7)]
    result = scoring.tally(shots, 10)
    assert (result.shots, result.hits, result.points, result.max_points) == (4, 3, 25, 40)
    assert result.misses == 1
    assert result.hit_rate == pytest.approx(0.75)
    assert result.points_rate == pytest.approx(0.625)


def test_tally_for_target_uses_the_targets_best_zone():
    silhouette = get_target("silhouette")
    shots = [
        scoring.score_screen_hit(
            silhouette, target_mm_to_screen(xy, CENTRE, 1.0), CENTRE, 1.0, i, "sim"
        )
        for i, xy in enumerate([(0, 35), (0, 300), (120, 0), (200, 0), (300, 0)])
    ]
    assert [s.score.zone for s in shots] == ["A", "A", "C", "D", "miss"]
    result = scoring.tally_for_target(shots, silhouette)
    assert (result.shots, result.hits, result.points, result.max_points) == (5, 4, 14, 25)
    assert result.hit_rate == pytest.approx(0.8)


def test_tally_accepts_a_generator_and_rejects_negative_max():
    assert scoring.tally((s for s in [_shot(1), _shot(1)]), 1).points == 2
    with pytest.raises(ValueError):
        scoring.tally([], -1)
