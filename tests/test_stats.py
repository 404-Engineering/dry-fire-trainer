"""Tests for dryfire.stats against hand-computed values."""

import math

import pytest

from dryfire.stats import extreme_spread, group_stats


def test_no_shots():
    stats = group_stats([])
    assert stats.n == 0
    assert not stats.has_group
    assert stats.extreme_spread_mm == 0.0
    assert stats.mean_radius_mm == 0.0
    assert stats.centre_mm == (0.0, 0.0)
    assert stats.centre_offset_mm == 0.0
    assert stats.range_m is None
    assert stats.extreme_spread_moa is None
    assert stats.centre_offset_mrad is None


def test_no_shots_with_range():
    stats = group_stats([], range_m=7.0)
    assert stats.n == 0
    assert stats.extreme_spread_moa == 0.0
    assert stats.mean_radius_mrad == 0.0


def test_one_shot():
    stats = group_stats([(30.0, -40.0)])
    assert stats.n == 1
    assert not stats.has_group
    assert stats.extreme_spread_mm == 0.0
    assert stats.mean_radius_mm == 0.0
    assert stats.centre_mm == (30.0, -40.0)
    assert stats.centre_offset_mm == pytest.approx(50.0)


def test_two_shots():
    # (0, 0) and (30, 40): 50 mm apart, centre (15, 20), each 25 mm from it.
    stats = group_stats([(0.0, 0.0), (30.0, 40.0)])
    assert stats.n == 2
    assert stats.has_group
    assert stats.extreme_spread_mm == pytest.approx(50.0)
    assert stats.mean_radius_mm == pytest.approx(25.0)
    assert stats.centre_mm == pytest.approx((15.0, 20.0))
    assert stats.centre_offset_mm == pytest.approx(25.0)


def test_four_shots_on_a_rectangle():
    # Corners of a 60 x 80 rectangle centred on (10, -5): diagonal 100, each corner 50 out.
    points = [(-20.0, -45.0), (40.0, -45.0), (40.0, 35.0), (-20.0, 35.0)]
    stats = group_stats(points)
    assert stats.n == 4
    assert stats.extreme_spread_mm == pytest.approx(100.0)
    assert stats.mean_radius_mm == pytest.approx(50.0)
    assert stats.centre_mm == pytest.approx((10.0, -5.0))
    assert stats.centre_offset_mm == pytest.approx(math.sqrt(125.0))


def test_three_shots_uneven():
    # (0,0), (6,0), (0,8). Centre (2, 8/3).
    # Radii: sqrt(4 + 64/9) = 3.3333, sqrt(16 + 64/9) = 4.8074, sqrt(4 + 256/9) = 5.6960.
    # Mean radius (3.3333 + 4.8074 + 5.6960) / 3 = 4.6123. Extreme spread is (6,0)-(0,8) = 10.
    stats = group_stats([(0, 0), (6, 0), (0, 8)])
    assert stats.extreme_spread_mm == pytest.approx(10.0)
    assert stats.centre_mm == pytest.approx((2.0, 8.0 / 3.0))
    assert stats.mean_radius_mm == pytest.approx(4.6123, abs=1e-4)
    assert stats.centre_offset_mm == pytest.approx(10.0 / 3.0)


def test_high_left_group_has_negative_x_positive_y():
    stats = group_stats([(-12.0, 20.0), (-8.0, 24.0), (-10.0, 22.0)])
    assert stats.centre_x_mm == pytest.approx(-10.0)
    assert stats.centre_y_mm == pytest.approx(22.0)


def test_same_hole_group():
    stats = group_stats([(5.0, 5.0)] * 5)
    assert stats.n == 5
    assert stats.extreme_spread_mm == 0.0
    assert stats.mean_radius_mm == pytest.approx(0.0)


def test_order_does_not_matter():
    points = [(1.0, 2.0), (-30.0, 4.0), (12.0, -18.0), (0.5, 40.0), (22.0, 22.0)]
    forward = group_stats(points)
    backward = group_stats(list(reversed(points)))
    assert backward.extreme_spread_mm == pytest.approx(forward.extreme_spread_mm)
    assert backward.mean_radius_mm == pytest.approx(forward.mean_radius_mm)
    assert backward.centre_mm == pytest.approx(forward.centre_mm)


def test_angular_units_at_range():
    # At 7 m, 1 mrad is 7 mm and 1 MOA is 7000 * tan(1/60 deg) = 2.0362 mm.
    stats = group_stats([(-14.0, 7.0), (14.0, 7.0)], range_m=7.0)
    assert stats.range_m == 7.0
    assert stats.extreme_spread_mm == pytest.approx(28.0)
    assert stats.extreme_spread_mrad == pytest.approx(4.0, abs=1e-4)
    assert stats.extreme_spread_moa == pytest.approx(28.0 / 2.0362, abs=1e-3)  # 13.751
    assert stats.mean_radius_mrad == pytest.approx(2.0, abs=1e-4)
    assert stats.centre_x_mrad == pytest.approx(0.0)
    assert stats.centre_y_mrad == pytest.approx(1.0, abs=1e-4)
    assert stats.centre_offset_mrad == pytest.approx(1.0, abs=1e-4)
    assert stats.centre_y_moa == pytest.approx(3.4377, abs=1e-3)


def test_angular_offsets_keep_their_sign():
    stats = group_stats([(-7.0, -14.0)], range_m=7.0)
    assert stats.centre_x_mrad == pytest.approx(-1.0, abs=1e-4)
    assert stats.centre_y_mrad == pytest.approx(-2.0, abs=1e-4)
    assert stats.centre_offset_mrad > 0


def test_bad_input():
    with pytest.raises(ValueError, match="range_m"):
        group_stats([(0, 0), (1, 1)], range_m=0)
    with pytest.raises(ValueError, match="finite"):
        group_stats([(0.0, float("nan"))])


def test_accepts_tuples_and_generators_of_pairs():
    assert group_stats(((0, 0), (3, 4))).extreme_spread_mm == pytest.approx(5.0)
    assert group_stats(tuple((x, 0) for x in range(4))).extreme_spread_mm == pytest.approx(3.0)


def test_extreme_spread_helper():
    assert extreme_spread([]) == 0.0
    assert extreme_spread([(1.0, 1.0)]) == 0.0
    assert extreme_spread([(0, 0), (1, 0), (0, 1), (10, 10)]) == pytest.approx(math.hypot(10, 10))
