"""Target motion: speeds, bounds, sweep and drift paths, pausing, position history, jumps."""

from __future__ import annotations

import math
import subprocess
import sys

import pytest

from dryfire import motion
from dryfire.calibration import marker_layout
from dryfire.motion import (
    Bounds,
    DriftPath,
    JumpChooser,
    MotionClock,
    PositionHistory,
    StillPath,
    SweepPath,
    calibration_margin_px,
    centre_bounds,
    jump_decision,
    make_path,
    min_jump_distance,
    motion_problem,
    speed_label,
    speed_mm_s,
    speed_px_s,
)
from dryfire.types import MOTION_PATTERNS, MOTION_SPEEDS, DisplayProfile

SAMSUNG = DisplayProfile("samsung", 3840, 2160, 597.0, 336.0)  # about 6.4 px per mm
TV = DisplayProfile("tv", 1920, 1080, 1210.0, 680.0)  # about 1.6 px per mm
SCREEN = (3840, 2160)
TARGET = (400.0, 400.0)
DT = 1.0 / 60.0


def bounds_for(screen: tuple[int, int] = SCREEN, target: tuple[float, float] = TARGET) -> Bounds:
    return centre_bounds(screen, target, calibration_margin_px(screen))


def measured_speed(path: motion.Path, t: float, dt: float = 1e-4) -> float:
    return math.dist(path.position(t), path.position(t + dt)) / dt


# ---------------------------------------------------------------- module


def test_motion_module_does_not_import_pygame_cv2_or_numpy() -> None:
    code = (
        "import sys, dryfire.motion; "
        "bad = [m for m in ('pygame', 'cv2', 'numpy') if m in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


# ---------------------------------------------------------------- speed


def test_speed_table() -> None:
    assert set(motion.SPEEDS_MM_S) == set(MOTION_SPEEDS)
    assert [speed_mm_s(s) for s in MOTION_SPEEDS] == [50.0, 100.0, 200.0]
    assert speed_mm_s("warp") == speed_mm_s("medium")
    assert [speed_label(s) for s in MOTION_SPEEDS] == ["5 cm/s", "10 cm/s", "20 cm/s"]
    # At the fast speed the target moves about 7 mm between two camera frames at 30 fps.
    assert speed_mm_s("fast") / 30.0 == pytest.approx(6.7, abs=0.05)


@pytest.mark.parametrize("display", [SAMSUNG, TV])
@pytest.mark.parametrize("speed", MOTION_SPEEDS)
@pytest.mark.parametrize("pattern", MOTION_PATTERNS)
def test_speed_on_the_glass_is_the_same_on_every_display(
    display: DisplayProfile, speed: str, pattern: str
) -> None:
    v = speed_px_s(speed, display.px_per_mm)
    assert v == pytest.approx(speed_mm_s(speed) * display.width_px / display.width_mm)
    screen = (display.width_px, display.height_px)
    path = make_path(pattern, v, bounds_for(screen, (100.0, 100.0)), seed=3)
    if pattern == "sweep":
        # Mid-cruise, well away from a turn: one second from the centre start.
        got_mm_s = measured_speed(path, 1.0) / display.px_per_mm
        assert got_mm_s == pytest.approx(speed_mm_s(speed), rel=1e-6)
    else:
        # Drift: constant speed everywhere except across a bounce or a change of
        # direction, where a chord is shorter. Most samples are exact.
        samples = [measured_speed(path, 0.5 + 0.37 * i) / display.px_per_mm for i in range(200)]
        exact = [s for s in samples if s == pytest.approx(speed_mm_s(speed), rel=1e-6)]
        assert len(exact) >= 195
        assert max(samples) <= speed_mm_s(speed) * (1 + 1e-6)


# ---------------------------------------------------------------- bounds


@pytest.mark.parametrize("screen", [(3840, 2160), (2560, 1440), (1920, 1080), (1280, 720)])
def test_calibration_margin_matches_the_marker_layout(screen: tuple[int, int]) -> None:
    layout = marker_layout(screen)
    margin = calibration_margin_px(screen)
    assert margin == min(spot.x for spot in layout.values())
    assert margin == min(spot.y for spot in layout.values())
    assert max(spot.x + spot.side for spot in layout.values()) == screen[0] - margin
    assert max(spot.y + spot.side for spot in layout.values()) == screen[1] - margin


def test_bounds_keep_the_whole_target_on_screen_and_out_of_the_margin() -> None:
    margin = calibration_margin_px(SCREEN)
    assert margin == 122
    b = centre_bounds(SCREEN, (400.0, 300.0), margin)
    assert (b.left, b.right) == (margin + 200.0, 3840 - margin - 200.0)
    assert (b.top, b.bottom) == (margin + 150.0, 2160 - margin - 150.0)
    assert b.can_move_x and b.can_move_y and b.can_move
    assert b.centre == (1920.0, 1080.0)
    assert b.width == 3840 - 2 * margin - 400 and b.height == 2160 - 2 * margin - 300
    assert b.diagonal == pytest.approx(math.hypot(b.width, b.height))
    assert b.contains((b.left, b.bottom)) and not b.contains((b.left - 1, b.top))
    assert b.clamp((0.0, 5000.0)) == (b.left, b.bottom)
    assert b.clamp((2000.0, 1000.0)) == (2000.0, 1000.0)


def test_a_target_too_tall_moves_sideways_only_and_too_large_does_not_move() -> None:
    margin = calibration_margin_px(SCREEN)
    tall = centre_bounds(SCREEN, (900.0, 2100.0), margin)
    assert tall.can_move_x and not tall.can_move_y
    assert tall.top == tall.bottom == 1080.0 and tall.height == 0.0
    assert tall.centre == (1920.0, 1080.0)
    wide = centre_bounds(SCREEN, (3700.0, 500.0), margin)
    assert not wide.can_move_x and wide.can_move_y
    assert wide.left == wide.right == 1920.0
    huge = centre_bounds(SCREEN, (3800.0, 2100.0), margin)
    assert not huge.can_move and huge.diagonal == 0.0
    assert huge.centre == (1920.0, 1080.0)
    # Room for less than a tenth of the target's own size does not count as room.
    barely = centre_bounds((1000, 1000), (780.0, 100.0), 100.0)
    assert not barely.can_move_x and barely.can_move_y
    enough = centre_bounds((1000, 1000), (720.0, 100.0), 100.0)
    assert enough.can_move_x and enough.width == pytest.approx(80.0)


def test_motion_problem_messages() -> None:
    margin = calibration_margin_px(SCREEN)
    free = centre_bounds(SCREEN, TARGET, margin)
    tall = centre_bounds(SCREEN, (900.0, 2100.0), margin)
    wide = centre_bounds(SCREEN, (3700.0, 500.0), margin)
    huge = centre_bounds(SCREEN, (3800.0, 2100.0), margin)
    for mode in ("static", "moving", "jump"):
        for pattern in MOTION_PATTERNS:
            assert motion_problem(mode, pattern, free) is None
            assert motion_problem("static", pattern, huge) is None
    assert motion_problem("moving", "sweep", tall) is None
    assert motion_problem("moving", "sweep", wide) == "target too large to move at this range"
    assert motion_problem("moving", "drift", wide) is None
    assert motion_problem("moving", "drift", huge) == motion.TOO_LARGE_TO_MOVE
    assert motion_problem("moving", "sweep", huge) == motion.TOO_LARGE_TO_MOVE
    assert motion_problem("jump", "", wide) is None
    assert motion_problem("jump", "", huge) == "target too large to jump at this range"
    assert "too large to jump" in motion.TOO_LARGE_TO_JUMP


# ---------------------------------------------------------------- paths


def test_every_path_starts_at_the_screen_centre() -> None:
    b = bounds_for()
    for pattern in MOTION_PATTERNS:
        for seed in range(5):
            path = make_path(pattern, 640.0, b, seed)
            assert path.position(0.0) == (1920.0, 1080.0)
            assert path.position(-3.0) == (1920.0, 1080.0)
            # No leap in the first frame.
            assert math.dist(path.position(DT), (1920.0, 1080.0)) <= 640.0 * DT + 1e-6
    assert isinstance(make_path("sweep", 100.0, b), SweepPath)
    assert isinstance(make_path("drift", 100.0, b, 1), DriftPath)
    assert isinstance(make_path("spiral", 100.0, b), SweepPath)
    assert StillPath((5, 6)).position(99.0) == (5.0, 6.0)


@pytest.mark.parametrize("display", [SAMSUNG, TV])
@pytest.mark.parametrize("speed", MOTION_SPEEDS)
@pytest.mark.parametrize("pattern", MOTION_PATTERNS)
def test_the_target_never_leaves_the_bounds_in_a_long_run(
    display: DisplayProfile, speed: str, pattern: str
) -> None:
    screen = (display.width_px, display.height_px)
    v = speed_px_s(speed, display.px_per_mm)
    seeds = range(25) if pattern == "drift" else range(1)
    for target in ((300.0, 300.0), (500.0, 900.0)):
        b = bounds_for(screen, target)
        for seed in seeds:
            path = make_path(pattern, v, b, seed)
            last = path.position(0.0)
            # Ten minutes, sampled at an odd step so that turns are hit at every phase.
            for i in range(1, 4000):
                t = i * 0.1503
                xy = path.position(t)
                assert b.contains(xy), (pattern, speed, seed, t, xy)
                assert math.dist(xy, last) <= v * 0.1503 + 1e-6
                last = xy


def test_sweep_covers_the_full_width_at_the_centre_height() -> None:
    b = bounds_for()
    v = speed_px_s("medium", SAMSUNG.px_per_mm)
    path = SweepPath(v, b)
    period = path.period_s
    assert period > 0
    xs = []
    for i in range(int(period / 0.001) + 2):
        x, y = path.position(i * 0.001)
        assert y == 1080.0
        xs.append(x)
    assert min(xs) == pytest.approx(b.left, abs=0.01)
    assert max(xs) == pytest.approx(b.right, abs=0.01)
    assert min(xs) >= b.left and max(xs) <= b.right
    # It goes right first, and comes back to the start after one period.
    assert path.position(0.5)[0] > 1920.0
    assert path.position(period)[0] == pytest.approx(1920.0, abs=1e-6)
    assert path.position(7 * period + 1.234)[0] == pytest.approx(path.position(1.234)[0], abs=1e-6)
    # The period is the constant-speed trip plus the two eased turns.
    assert period == pytest.approx(2 * (b.width / v + motion.SWEEP_TURN_S / 2), rel=1e-9)


def test_sweep_speed_is_constant_between_turns_and_eases_at_them() -> None:
    b = bounds_for()
    v = 640.0
    path = SweepPath(v, b)
    cruise_s = b.width / v - motion.SWEEP_TURN_S / 2
    # First turn (at the right bound) lasts from t_turn to t_turn + SWEEP_TURN_S.
    t_turn = cruise_s / 2
    for t in (0.01, t_turn * 0.5, t_turn - 0.01, t_turn + motion.SWEEP_TURN_S + 0.01):
        assert measured_speed(path, t) == pytest.approx(v, rel=1e-6)
    middle = t_turn + motion.SWEEP_TURN_S / 2
    assert path.position(middle)[0] == pytest.approx(b.right, abs=1e-6)
    assert measured_speed(path, middle - 0.0001, 0.0002) < v * 0.01
    # Never faster than the nominal speed, and continuous through the turn.
    steps = [path.position(t_turn - 0.05 + i * 0.001)[0] for i in range(400)]
    assert max(abs(a - c) for a, c in zip(steps, steps[1:], strict=False)) <= v * 0.001 + 1e-9


def test_sweep_in_very_little_room_and_with_no_room() -> None:
    small = centre_bounds((1000, 1000), (720.0, 100.0), 100.0)  # 80 px of travel
    path = SweepPath(2000.0, small)
    xs = [path.position(i * 0.0005)[0] for i in range(4000)]
    assert min(xs) == pytest.approx(small.left, abs=0.05)
    assert max(xs) == pytest.approx(small.right, abs=0.05)
    assert all(small.left <= x <= small.right for x in xs)
    stuck = centre_bounds((1000, 1000), (900.0, 100.0), 100.0)
    still = SweepPath(500.0, stuck)
    assert still.period_s == 0.0
    assert {still.position(t) for t in (0.0, 1.0, 50.0)} == {(500.0, 500.0)}
    assert SweepPath(0.0, bounds_for()).position(10.0) == (1920.0, 1080.0)


def test_drift_is_repeatable_for_a_seed_and_differs_between_seeds() -> None:
    b = bounds_for()
    times = [0.3, 2.0, 7.7, 31.0, 120.5, 600.0]
    a = DriftPath(640.0, b, seed=11)
    again = DriftPath(640.0, b, seed=11)
    forwards = [a.position(t) for t in times]
    backwards = [again.position(t) for t in reversed(times)][::-1]
    assert forwards == backwards  # any time, in any order
    assert forwards == [a.position(t) for t in times]
    other = DriftPath(640.0, b, seed=12)
    assert [other.position(t) for t in times] != forwards


def test_drift_changes_direction_now_and_then_and_uses_the_whole_area() -> None:
    b = bounds_for()
    v = speed_px_s("fast", SAMSUNG.px_per_mm)
    for seed in range(10):
        path = DriftPath(v, b, seed)
        cells = set()
        headings = []
        for i in range(1, 36000):  # ten minutes at 60 fps
            t = i * DT
            x, y = path.position(t)
            column = int(3 * (x - b.left) / (b.width + 1))
            cells.add((column, int(2 * (y - b.top) / (b.height + 1))))
            if i % 30 == 0:
                x2, y2 = path.position(t + 1e-4)
                headings.append(round(math.degrees(math.atan2(y2 - y, x2 - x)) / 5))
        assert len(cells) == 6, seed
        assert len(set(headings)) > 30, seed


def test_drift_with_room_on_one_axis_moves_along_it_at_full_speed() -> None:
    margin = calibration_margin_px(SCREEN)
    tall = centre_bounds(SCREEN, (900.0, 2100.0), margin)
    for seed in range(10):
        path = DriftPath(640.0, tall, seed)
        xs = [path.position(i * 0.1)[0] for i in range(1, 3000)]
        assert {path.position(i * 0.1)[1] for i in range(1, 300)} == {1080.0}
        assert min(xs) >= tall.left and max(xs) <= tall.right
        assert max(xs) - min(xs) > 0.9 * tall.width
        assert measured_speed(path, 0.5) == pytest.approx(640.0, rel=1e-6)
    huge = centre_bounds(SCREEN, (3800.0, 2100.0), margin)
    assert DriftPath(640.0, huge, 1).position(100.0) == (1920.0, 1080.0)


# ---------------------------------------------------------------- pausing


def test_clock_starts_paused_and_pause_and_resume_make_no_jump() -> None:
    b = bounds_for()
    for pattern in MOTION_PATTERNS:
        path = make_path(pattern, 640.0, b, seed=4)
        clock = MotionClock()
        assert clock.paused and clock.time(100.0) == 0.0
        assert path.position(clock.time(105.0)) == b.centre  # waits at the centre
        clock.resume(110.0)
        assert not clock.paused
        assert clock.time(112.5) == pytest.approx(2.5)
        before = path.position(clock.time(112.5))
        clock.pause(112.5)
        clock.pause(113.0)  # a second pause changes nothing
        assert clock.paused
        assert path.position(clock.time(112.5)) == before
        assert path.position(clock.time(140.0)) == before  # held still
        clock.resume(140.0)
        clock.resume(141.0)  # a second resume changes nothing
        assert path.position(clock.time(140.0)) == before  # carries on from the same place
        assert math.dist(path.position(clock.time(140.0 + DT)), before) <= 640.0 * DT + 1e-6
        assert clock.time(141.5) == pytest.approx(4.0)
        assert path.position(clock.time(141.5)) == pytest.approx(path.position(4.0))
        clock.reset()
        assert clock.paused and clock.time(500.0) == 0.0


def test_clock_never_runs_backwards() -> None:
    clock = MotionClock()
    clock.resume(10.0)
    assert clock.time(9.0) == 0.0
    clock.pause(12.0)
    assert clock.time(11.0) == 2.0


# ---------------------------------------------------------------- history


def test_history_interpolates_and_clamps() -> None:
    h = PositionHistory()
    assert h.at(1.0) is None and h.latest() is None and len(h) == 0
    h.add(10.0, (100, 200))
    assert h.at(0.0) == h.at(10.0) == h.at(99.0) == (100.0, 200.0)
    h.add(10.1, (110.0, 200.0))
    h.add(10.2, (130.0, 180.0))
    assert h.at(10.05) == pytest.approx((105.0, 200.0))
    assert h.at(10.1) == pytest.approx((110.0, 200.0))
    assert h.at(10.175) == pytest.approx((125.0, 185.0))
    assert h.at(9.0) == (100.0, 200.0)  # clamped to the oldest
    assert h.at(11.0) == (130.0, 180.0) == h.latest()  # clamped to the newest
    assert len(h) == 3


def test_history_ignores_time_going_backwards_and_replaces_the_same_time() -> None:
    h = PositionHistory()
    h.add(5.0, (1.0, 1.0))
    h.add(4.0, (9.0, 9.0))
    assert len(h) == 1 and h.latest() == (1.0, 1.0)
    h.add(5.0, (2.0, 2.0))
    assert len(h) == 1 and h.latest() == (2.0, 2.0)
    h.clear()
    assert len(h) == 0 and h.at(5.0) is None


def test_history_is_bounded_in_memory() -> None:
    h = PositionHistory(keep_s=3.0)
    for i in range(60 * 600):  # ten minutes at 60 fps
        h.add(i * DT, (float(i), 0.0))
    assert len(h) <= 3 * 60 + 70
    newest = (60 * 600 - 1) * DT
    assert h.at(newest - 2.9) == pytest.approx(((newest - 2.9) * 60, 0.0), abs=1e-6)
    assert h.at(0.0)[0] >= (newest - 3.0) * 60 - 70  # the old entries are gone


def test_history_follows_a_path_to_well_under_a_millimetre() -> None:
    b = bounds_for()
    v = speed_px_s("fast", SAMSUNG.px_per_mm)
    for pattern in MOTION_PATTERNS:
        path = make_path(pattern, v, b, seed=8)
        clock = MotionClock()
        clock.resume(1000.0)
        h = PositionHistory()
        errors = []
        for i in range(60 * 30):
            now = 1000.0 + i * DT
            h.add(now, path.position(clock.time(now)))
            if i > 30:
                t = now - 0.0801  # a shot looked up one delay ago, between two frames
                errors.append(math.dist(h.at(t), path.position(clock.time(t))))
        # Exact on straight runs; a chord across a bounce or a turn is the worst case.
        assert sorted(errors)[len(errors) // 2] < 1e-6
        assert max(errors) < v * DT / 2 + 1e-6
        assert max(errors) / SAMSUNG.px_per_mm < 2.0  # mm on the glass


def test_history_takes_a_jump_as_a_step() -> None:
    old, new = (500.0, 400.0), (3000.0, 1700.0)
    h = PositionHistory()
    for i in range(10):
        h.add(20.0 + i * DT, old)
    t_jump = 20.0 + 10 * DT
    h.add(t_jump, new, jump=True)
    for i in range(11, 20):
        h.add(20.0 + i * DT, new)
    # A shot a few milliseconds either side of the jump.
    assert h.at(t_jump - 0.003) == old
    assert h.at(t_jump - 1e-9) == old
    assert h.at(t_jump) == new
    assert h.at(t_jump + 0.003) == new
    # Anywhere in the frame before the jump: the old spot, never a point in between.
    for k in range(1, 100):
        assert h.at(t_jump - DT * k / 100) == old
    # Without the flag the same entries would be blended: the flag is what matters.
    blended = PositionHistory()
    blended.add(1.0, old)
    blended.add(1.1, new)
    assert blended.at(1.05) not in (old, new)
    # The flag survives a second add at the same time.
    again = PositionHistory()
    again.add(1.0, old)
    again.add(1.1, new, jump=True)
    again.add(1.1, new)
    assert again.at(1.05) == old


# ---------------------------------------------------------------- jump mode


def test_jump_spots_are_inside_far_enough_and_spread_out() -> None:
    b = bounds_for()
    least = min_jump_distance(b, TARGET)
    assert least == pytest.approx(b.diagonal / 3)
    assert least >= max(TARGET)  # old and new target do not overlap
    cells: dict[tuple[int, int], int] = {}
    firsts = set()
    for seed in range(200):
        chooser = JumpChooser(b, TARGET, seed)
        assert chooser.can_jump and chooser.min_distance == least
        assert chooser.current == (1920.0, 1080.0)  # the first spot is the screen centre
        last = chooser.current
        for n in range(30):
            spot = chooser.next()
            assert chooser.current == spot
            assert b.contains(spot, tolerance=0.0)
            assert math.dist(spot, last) >= least
            cell = (int(4 * (spot[0] - b.left) / (b.width + 1)),
                    int(3 * (spot[1] - b.top) / (b.height + 1)))  # fmt: skip
            cells[cell] = cells.get(cell, 0) + 1
            if n == 0:
                firsts.add((round(spot[0]), round(spot[1])))
            last = spot
    # All of a 4 x 3 grid is used, no cell is starved, and the spots are not a fixed few.
    assert len(cells) == 12
    total = sum(cells.values())
    assert min(cells.values()) > total / 12 / 4
    assert len(firsts) > 190


def test_jump_spots_are_repeatable_for_a_seed() -> None:
    b = bounds_for()
    one, two = JumpChooser(b, TARGET, 5), JumpChooser(b, TARGET, 5)
    other = JumpChooser(b, TARGET, 6)
    a = [one.next() for _ in range(20)]
    assert a == [two.next() for _ in range(20)]
    assert a != [other.next() for _ in range(20)]


def test_jump_falls_back_when_the_bounds_are_small() -> None:
    # A large target: one target width is more than the room allows, so the least
    # distance is capped and a spot is still found every time.
    screen = (1920, 1080)
    target = (900.0, 700.0)
    b = bounds_for(screen, target)
    assert b.can_move_x and b.can_move_y
    least = min_jump_distance(b, target)
    assert least == pytest.approx(0.4 * b.diagonal) and least < 900.0
    for seed in range(50):
        chooser = JumpChooser(b, target, seed)
        last = chooser.current
        for _ in range(40):
            spot = chooser.next()
            assert b.contains(spot) and math.dist(spot, last) >= least
            last = spot
    # Room on one axis only: it jumps along that axis.
    tall = bounds_for(SCREEN, (900.0, 2100.0))
    chooser = JumpChooser(tall, (900.0, 2100.0), 2)
    last = chooser.current
    for _ in range(40):
        spot = chooser.next()
        assert spot[1] == 1080.0 and tall.left <= spot[0] <= tall.right
        assert abs(spot[0] - last[0]) >= chooser.min_distance > 0
        last = spot


def test_jump_with_no_room_at_all_stays_at_the_centre() -> None:
    huge = bounds_for(SCREEN, (3800.0, 2100.0))
    chooser = JumpChooser(huge, (3800.0, 2100.0), 1)
    assert not chooser.can_jump
    assert chooser.current == chooser.next() == chooser.next() == (1920.0, 1080.0)
    assert motion_problem("jump", "", huge) == motion.TOO_LARGE_TO_JUMP


def test_jump_rule_every_shot() -> None:
    d = jump_decision(0, [])
    assert (d.jump, d.hits, d.needed, d.counter) == (False, 0, 0, "")
    assert jump_decision(0, [False]).jump is True  # a miss jumps too
    assert jump_decision(0, [True]).jump is True
    assert jump_decision(0, [True]).counter == ""


def test_jump_rule_after_n_hits() -> None:
    assert jump_decision(3, []).counter == "0/3"
    assert jump_decision(3, []).jump is False
    d = jump_decision(3, [True, False, True])
    assert (d.jump, d.hits, d.needed, d.counter) == (False, 2, 3, "2/3")
    assert jump_decision(3, [False, False, False, False]).jump is False  # misses do not count
    assert jump_decision(3, [False, False, False, False]).counter == "0/3"
    d = jump_decision(3, [True, False, True, False, True])
    assert (d.jump, d.counter) == (True, "3/3")
    assert jump_decision(3, [True] * 5).counter == "3/3"  # never "5/3"
    assert jump_decision(1, [False]).jump is False
    assert jump_decision(1, [False, True]).jump is True
    assert jump_decision(10, [True] * 9).counter == "9/10"
    assert jump_decision(10, [True] * 10).jump is True
    # A value out of range behaves as "every shot".
    assert jump_decision(11, [False]) == jump_decision(0, [False])
    assert jump_decision(-2, [True]) == jump_decision(0, [True])


def test_result_hold_time() -> None:
    assert 0.3 <= motion.JUMP_RESULT_HOLD_S <= 1.5
