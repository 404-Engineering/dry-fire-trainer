"""Tests for dryfire.geometry: real-size scale, coordinate flips, fit check, angles."""

import math

import pytest

from dryfire import geometry
from dryfire.types import DisplayProfile


@pytest.fixture
def monitor() -> DisplayProfile:
    return DisplayProfile("monitor", 2560, 1440, 597.0, 336.0)


def test_drawn_size_worked_example():
    # 150 mm plate, simulated 7 m, shooter at 3 m: 150 * 3 / 7 = 64.2857 mm on the glass.
    assert geometry.drawn_size_mm(150, 3, 7) == pytest.approx(64.2857, abs=1e-4)


def test_same_distance_and_range_is_life_size():
    assert geometry.drawn_size_mm(200, 5, 5) == pytest.approx(200)


def test_scale_worked_example(monitor):
    # 2560 px / 597 mm = 4.28811 px per mm of glass; times 3 / 7 = 1.83776 px per target mm.
    scale = geometry.px_per_target_mm(monitor, 3.0, 7.0)
    assert scale == pytest.approx(1.83776, abs=1e-5)
    # So the 150 mm plate is 1152000 / 4179 = 275.66 px across.
    assert 150 * scale == pytest.approx(275.66, abs=0.01)


def test_scale_halves_when_range_doubles(monitor):
    near = geometry.px_per_target_mm(monitor, 3.0, 7.0)
    far = geometry.px_per_target_mm(monitor, 3.0, 14.0)
    assert far == pytest.approx(near / 2)


def test_angular_size_is_preserved(monitor):
    # The drawn target seen from the shooter subtends the same angle as the real one at range.
    real = geometry.angular_size(150, 7.0)
    drawn = geometry.angular_size(geometry.drawn_size_mm(150, 3.0, 7.0), 3.0)
    assert drawn == pytest.approx(real)


@pytest.mark.parametrize(
    ("distance", "range_m"),
    [(0, 7), (-1, 7), (3, 0), (3, -2), (float("nan"), 7), (3, float("inf")), ("x", 7)],
)
def test_scale_rejects_bad_distances(monitor, distance, range_m):
    with pytest.raises(ValueError, match="must be"):
        geometry.px_per_target_mm(monitor, distance, range_m)


def test_scale_rejects_bad_display():
    with pytest.raises(ValueError, match="display.width_mm"):
        geometry.px_per_target_mm(DisplayProfile("bad", 2560, 1440, 0.0, 336.0), 3, 7)


def test_screen_to_target_flips_y():
    centre = (1280.0, 720.0)
    # 100 px right and 50 px ABOVE the centre (smaller screen y) at 2 px/mm.
    assert geometry.screen_to_target_mm((1380.0, 670.0), centre, 2.0) == pytest.approx((50.0, 25.0))
    # Below the centre is negative y.
    assert geometry.screen_to_target_mm((1280.0, 820.0), centre, 2.0) == pytest.approx((0.0, -50.0))


def test_target_to_screen_flips_y():
    assert geometry.target_mm_to_screen((50.0, 25.0), (1280.0, 720.0), 2.0) == pytest.approx(
        (1380.0, 670.0)
    )


@pytest.mark.parametrize("xy", [(0.0, 0.0), (12.5, -40.0), (-250.0, 375.0), (0.3, 0.7)])
@pytest.mark.parametrize("scale", [0.37, 1.83776, 4.288])
def test_round_trip_mm_px_mm(xy, scale):
    centre = (1280.0, 700.5)
    px = geometry.target_mm_to_screen(xy, centre, scale)
    assert geometry.screen_to_target_mm(px, centre, scale) == pytest.approx(xy, abs=1e-9)


def test_round_trip_px_mm_px():
    centre = (640.0, 360.0)
    mm = geometry.screen_to_target_mm((17.0, 903.0), centre, 1.25)
    assert geometry.target_mm_to_screen(mm, centre, 1.25) == pytest.approx((17.0, 903.0))


@pytest.mark.parametrize("scale", [0, -1.0, float("nan")])
def test_conversions_reject_bad_scale(scale):
    with pytest.raises(ValueError, match="scale"):
        geometry.screen_to_target_mm((0, 0), (0, 0), scale)
    with pytest.raises(ValueError, match="scale"):
        geometry.target_mm_to_screen((0, 0), (0, 0), scale)


def test_fit_small_target_fits(monitor):
    result = geometry.fit_on_display((150, 150), monitor, 3.0, 7.0)
    assert result.fits
    assert result.nearest_range_m == 7.0
    assert result.drawn_px == pytest.approx((275.66, 275.66), abs=0.01)
    assert result.available_px == (2560, 1440)


def test_fit_tall_target_does_not_fit_and_gives_nearest_range(monitor):
    # 450 x 750 mm silhouette from 3 m. Height limits: 750 * 4.28811 * 3 / 1440 = 6.700 m.
    result = geometry.fit_on_display((450, 750), monitor, 3.0, 5.0)
    assert not result.fits
    assert result.nearest_range_m == pytest.approx(6.700, abs=0.001)
    # At the nearest range it fits exactly, and just short of it, it does not.
    at_limit = geometry.fit_on_display((450, 750), monitor, 3.0, result.nearest_range_m)
    assert at_limit.fits
    assert at_limit.drawn_px[1] == pytest.approx(1440)
    assert not geometry.fit_on_display((450, 750), monitor, 3.0, result.nearest_range_m - 0.01).fits


def test_fit_width_can_be_the_limit(monitor):
    # A wide banner: 2000 x 100 mm. Width limits: 2000 * 4.28811 * 3 / 2560 = 10.05 m.
    assert geometry.min_range_to_fit((2000, 100), monitor, 3.0) == pytest.approx(
        2000 * 3 / 597, abs=1e-9
    )


def test_fit_margin_pushes_range_out(monitor):
    plain = geometry.min_range_to_fit((450, 750), monitor, 3.0)
    with_margin = geometry.min_range_to_fit((450, 750), monitor, 3.0, margin_px=70)
    assert with_margin == pytest.approx(plain * 1440 / 1300)


def test_fit_rejects_bad_input(monitor):
    with pytest.raises(ValueError):
        geometry.fit_on_display((0, 100), monitor, 3.0, 7.0)
    with pytest.raises(ValueError):
        geometry.fit_on_display((100, 100), monitor, 3.0, 0)
    with pytest.raises(ValueError, match="margin_px"):
        geometry.min_range_to_fit((100, 100), monitor, 3.0, margin_px=-1)
    with pytest.raises(ValueError, match="no room"):
        geometry.min_range_to_fit((100, 100), monitor, 3.0, margin_px=720)


def test_angular_size_mrad_is_mm_per_metre():
    assert geometry.angular_size(7.0, 7.0, "mrad") == pytest.approx(1.0, abs=1e-6)
    assert geometry.angular_size(100.0, 25.0, "mrad") == pytest.approx(4.0, abs=1e-4)


def test_angular_size_moa():
    # 1 MOA is 29.089 mm at 100 m.
    assert geometry.angular_size(29.0888, 100.0, "moa") == pytest.approx(1.0, abs=1e-5)
    # 50 mm at 25 m: atan-exact 2 * atan(0.001) rad = 6.8755 MOA.
    assert geometry.angular_size(50.0, 25.0) == pytest.approx(
        math.degrees(2 * math.atan(0.001)) * 60
    )
    assert geometry.angular_size(50.0, 25.0) == pytest.approx(6.8755, abs=1e-4)


def test_angular_size_keeps_sign_and_zero():
    assert geometry.angular_size(0.0, 7.0) == 0.0
    assert geometry.angular_size(-7.0, 7.0, "mrad") == pytest.approx(-1.0, abs=1e-6)


def test_angular_size_rejects_bad_input():
    with pytest.raises(ValueError, match="range_m"):
        geometry.angular_size(10, 0)
    with pytest.raises(ValueError, match="unit"):
        geometry.angular_size(10, 7, "degrees")
