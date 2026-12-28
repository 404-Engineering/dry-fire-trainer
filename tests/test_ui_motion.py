"""Moving and jump modes in the session controller: a fake clock, no window, no camera."""

from __future__ import annotations

import math
import random
import statistics
import time

import pytest

from dryfire import motion
from dryfire.geometry import target_mm_to_screen
from dryfire.history import HistoryStore
from dryfire.types import DetectParams, Settings
from dryfire.ui import session
from dryfire.ui.pipeline import CameraPipeline, fake_calibration, make_fake_camera
from dryfire.ui.session import (
    FAKE_CAMERA_DELAY_S,
    MODE_CAMERA,
    MODE_MOUSE,
    SessionController,
    mode_problem,
    motion_bounds,
    working_display,
)

SCREEN = (3840, 2160)
FRAME = 1.0 / 60.0


class Clock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def make(tmp_path, clock=None, mode=MODE_CAMERA, seed=7, **settings_kw):
    """Return ``(controller, store, clock)`` for a session on the 4K screen."""
    # Written when Jump used the chosen target: now Settings, Jump target, "selected".
    kw = {"training_mode": "moving", "motion_speed": "fast", "jump_target": "selected"}
    kw.update(settings_kw)
    extra = {k: kw.pop(k) for k in ("test_camera", "scoring_delay_s", "hud_margin_px") if k in kw}
    settings = Settings(**kw)
    display, _ = working_display(settings, SCREEN, fullscreen=True)
    tmp_path.mkdir(parents=True, exist_ok=True)
    store = HistoryStore(tmp_path / "h.sqlite3")
    clock = clock or Clock()
    c = SessionController(
        settings, display, SCREEN, store, mode=mode, clock=clock, rng=random.Random(seed), **extra
    )
    c.start()
    return c, store, clock


def run_frames(c: SessionController, clock: Clock, seconds: float) -> None:
    """Draw and flip frames at 60 a second for ``seconds``, as the training screen does."""
    for _ in range(max(1, round(seconds / FRAME))):
        clock.t += FRAME
        c.advance(clock.t)
        c.frame_flipped(clock.t, c.target_centre_at(clock.t))


# ---------------------------------------------------------------- static stays as it was


def test_static_mode_scores_at_the_screen_centre_and_keeps_no_history(tmp_path) -> None:
    c, store, clock = make(tmp_path, training_mode="static", mode=MODE_MOUSE)
    assert c.training_mode == "static" and not c.animated and c.motion_note is None
    c.resume_motion()
    run_frames(c, clock, 0.5)
    assert len(c.history) == 0 and c.advance(clock.t) is False
    assert c.target_centre_at(clock.t) == c.centre == (1920.0, 1080.0)
    xy = target_mm_to_screen((0.0, 62.5), c.centre, c.scale)
    record = c.mouse_hit(xy)
    shot = record.shot
    assert shot.score.zone == "8" and shot.mode == "static"
    assert (shot.pattern, shot.speed_mm_s) == ("", 0.0)
    assert (shot.target_x, shot.target_y) == c.centre
    assert c.marker_xy(record, (5.0, 5.0)) == xy  # where the flash was, whatever is asked
    camera = c.camera_hit(xy, clock.t - 3.0)  # an old time stamp changes nothing
    assert camera.shot.score.zone == "8" and camera.counted
    saved = store.get_session(c.session_id)
    assert (saved.summary.mode, saved.summary.pattern, saved.summary.speed_mm_s) == (
        "static", "", 0.0,
    )  # fmt: skip
    assert [s.mode for s in saved.shots] == ["static", "static"]
    assert c.set_motion(speed="slow") is not None  # nothing to change on a still target
    for _ in range(20):
        x, y = c.random_point()
        assert abs(x - c.centre[0]) <= c.target_px[0] / 2 and abs(y - c.centre[1]) <= (
            c.target_px[1] / 2
        )


# ---------------------------------------------------------------- moving


def test_a_camera_shot_is_scored_against_where_the_target_was_at_the_flash(tmp_path) -> None:
    c, store, clock = make(tmp_path, motion_delay_ms=80.0)  # real camera rules: the setting
    assert c.training_mode == "moving" and c.animated
    assert c.scoring_delay_s == pytest.approx(0.080)
    assert c.motion_paused and c.target_centre_at(clock.t + 5.0) == c.centre  # waits at the centre
    c.resume_motion(clock.t)
    run_frames(c, clock, 0.5)
    flash_t = clock.t  # the flash is on the glass with this frame
    was = c.target_centre_at(flash_t)
    assert was[0] > c.centre[0] + 600 and was[1] == c.centre[1]  # sweeping right, fast
    aim = target_mm_to_screen((0.0, 62.5), was, c.scale)  # ring 8, straight above the centre
    run_frames(c, clock, 0.3)  # the report comes later; the target has moved on
    now = c.target_centre_at(clock.t)
    assert now[0] - was[0] > 300
    record = c.camera_hit(aim, flash_t + 0.080)  # the camera stamps the flash 80 ms late
    shot = record.shot
    assert shot.score.zone == "8"
    assert shot.score.x_mm == pytest.approx(0.0, abs=0.01)
    assert shot.score.y_mm == pytest.approx(62.5, abs=0.01)
    assert (shot.target_x, shot.target_y) == pytest.approx(was, abs=0.01)
    assert (shot.screen_x, shot.screen_y) == aim  # the flash itself is stored where it was
    assert (shot.mode, shot.pattern, shot.speed_mm_s) == ("moving", "sweep", 200.0)
    # Without the delay the same flash would be scored 16 mm (0.08 s at 200 mm/s) off.
    late = c.scoring_centre(flash_t + 0.080 + 0.080, "camera")
    assert (late[0] - was[0]) / c.display.px_per_mm == pytest.approx(16.0, abs=0.2)
    # The marker travels with the target and stays on the same spot of the target.
    marker = c.marker_xy(record, now)
    assert marker == pytest.approx(target_mm_to_screen((0.0, 62.5), now, c.scale), abs=0.01)
    saved = store.get_session(c.session_id)
    assert (saved.summary.mode, saved.summary.pattern, saved.summary.speed_mm_s) == (
        "moving", "sweep", 200.0,
    )  # fmt: skip
    assert saved.shots[0].target_x == pytest.approx(was[0], abs=0.01)
    assert saved.shots[0].mode == "moving" and saved.shots[0].speed_mm_s == 200.0


def test_the_default_scoring_delay_is_the_measured_one(tmp_path) -> None:
    c, _, _ = make(tmp_path)
    assert Settings().motion_delay_ms == 35.0  # 27 inch 4K monitor and C920, self-test
    assert c.scoring_delay_s == pytest.approx(0.035)


def test_a_mouse_click_is_scored_against_the_latest_flipped_frame(tmp_path) -> None:
    c, _, clock = make(tmp_path, mode=MODE_MOUSE)
    c.resume_motion(clock.t)
    run_frames(c, clock, 0.8)
    shown = c.history.latest()
    assert shown == c.present_centre() and shown[0] > c.centre[0] + 500
    clock.t += 0.004  # the click comes between two frames: what is on the glass is ``shown``
    record = c.mouse_hit(shown)
    assert record.shot.score.zone == "X"
    assert (record.shot.target_x, record.shot.target_y) == shown
    assert record.shot.source == "mouse" and record.shot.mode == "moving"
    for _ in range(20):  # random points (simulated flashes) follow the target too
        x, _y = c.random_point()
        assert abs(x - shown[0]) <= c.target_px[0] / 2


def test_fake_camera_shots_use_the_fake_cameras_own_delay(tmp_path) -> None:
    c, _, clock = make(tmp_path, test_camera=True)
    assert c.scoring_delay_s == FAKE_CAMERA_DELAY_S
    c.resume_motion(clock.t)
    run_frames(c, clock, 1.0)
    was = c.target_centre_at(clock.t)
    flash_t = clock.t
    run_frames(c, clock, 0.2)
    record = c.camera_hit(was, flash_t + FAKE_CAMERA_DELAY_S)
    assert record.shot.source == "sim" and record.shot.score.zone == "X"
    assert record.shot.target_x == pytest.approx(was[0], abs=0.01)
    other, _, _ = make(tmp_path / "b", scoring_delay_s=0.0)
    assert other.scoring_delay_s == 0.0


def test_the_fake_cameras_delay_constant_matches_what_the_pipeline_does() -> None:
    """Real time, about 3 s: fire, wait for the detection, compare the two times."""
    camera = make_fake_camera((2560, 1440), realtime=True)
    pipeline = CameraPipeline(camera, DetectParams(), fake_calibration(camera), fake=True)
    pipeline.start()
    try:
        time.sleep(0.6)
        rng = random.Random(3)
        delays = []
        for i in range(9):
            time.sleep(0.29 + rng.uniform(0.0, 0.04))
            fired = time.monotonic()
            pipeline.fire_screen(600 + 150 * i, 400 + 60 * i, frames=3)
            deadline = fired + 1.0
            while time.monotonic() < deadline and pipeline.events.empty():
                time.sleep(0.002)
            if not pipeline.events.empty():
                delays.append(pipeline.events.get().detection.t - fired)
    finally:
        pipeline.stop()
    assert len(delays) >= 7
    assert statistics.median(delays) == pytest.approx(FAKE_CAMERA_DELAY_S, abs=0.020)
    assert 0.0 < min(delays) and max(delays) < 0.120


def test_the_target_waits_while_paused_and_carries_on_from_the_same_place(tmp_path) -> None:
    c, _, clock = make(tmp_path)
    c.resume_motion(clock.t)
    run_frames(c, clock, 0.5)
    here = c.target_centre_at(clock.t)
    c.pause_motion(clock.t)  # recalibration, camera lost, exposure set-up
    run_frames(c, clock, 3.0)
    assert c.target_centre_at(clock.t) == here and c.motion_paused
    assert c.camera_hit(here, clock.t - 1.0).shot.score.zone == "X"
    c.resume_motion(clock.t)
    run_frames(c, clock, FRAME)
    moved = c.target_centre_at(clock.t)
    assert 0 < moved[0] - here[0] < 30  # one frame further, no leap


def test_pattern_and_speed_change_in_a_session_without_a_leap(tmp_path) -> None:
    c, store, clock = make(tmp_path, motion_speed="medium")
    c.resume_motion(clock.t)
    run_frames(c, clock, 1.3)
    before = c.target_centre_at(clock.t)
    assert c.next_pattern(clock.t) is None
    assert c.settings.motion_pattern == "drift" and c.pattern == "drift"
    assert c.target_centre_at(clock.t) == pytest.approx(before)
    assert c.step_speed(+1, clock.t) is None and c.settings.motion_speed == "fast"
    assert c.step_speed(+1, clock.t) is None and c.settings.motion_speed == "fast"  # at the end
    px_s = motion.speed_px_s("fast", c.display.px_per_mm)
    last = c.target_centre_at(clock.t)
    assert last == pytest.approx(before)
    for _ in range(600):  # ten seconds: the glide to the centre, then the drift
        clock.t += FRAME
        xy = c.target_centre_at(clock.t)
        assert math.dist(xy, last) <= px_s * FRAME * 1.02 + 1e-6
        assert c.bounds.contains(xy, tolerance=1e-3)
        c.frame_flipped(clock.t, xy)
        last = xy
    record = c.camera_hit(last, clock.t + c.scoring_delay_s)
    assert (record.shot.pattern, record.shot.speed_mm_s) == ("drift", 200.0)
    assert record.shot.score.zone == "X"
    assert c.step_speed(-1, clock.t) is None and c.step_speed(-1, clock.t) is None
    assert c.settings.motion_speed == "slow" and c.step_speed(-1, clock.t) is None
    assert c.set_motion(pattern="zigzag") == "Unknown pattern or speed."
    # The session row keeps what the session started with; each shot carries its own.
    assert store.get_session(c.session_id).summary.pattern == "sweep"


# ---------------------------------------------------------------- jump


def test_jump_after_every_shot_with_the_result_held_on_the_old_spot(tmp_path) -> None:
    c, store, clock = make(tmp_path, training_mode="jump", mode=MODE_MOUSE)
    assert c.training_mode == "jump" and c.spot == c.centre and c.jump_counter == ""
    c.resume_motion(clock.t)
    run_frames(c, clock, 0.2)
    first = c.mouse_hit((10.0, 10.0))  # a miss jumps too
    assert not first.shot.score.hit and first.counted
    assert c.jump_due == pytest.approx(clock.t + motion.JUMP_RESULT_HOLD_S)
    due = c.jump_due
    run_frames(c, clock, 0.3)
    assert c.spot == c.centre and c.jumps == 0  # the result stays on the old spot
    second = c.mouse_hit(c.centre)  # a second shot during the hold: old spot, hold not restarted
    assert second.shot.score.zone == "X" and (second.shot.target_x, second.shot.target_y) == (
        c.centre
    )
    assert c.jump_due == due
    run_frames(c, clock, 0.5)
    assert c.jumps == 1 and c.jump_due is None
    spot = c.spot
    assert math.dist(spot, c.centre) >= c.chooser.min_distance and c.bounds.contains(spot)
    assert c.history.latest() == spot and c.present_centre() == spot
    third = c.mouse_hit(spot)
    assert third.shot.score.zone == "X" and (third.shot.target_x, third.shot.target_y) == spot
    assert third.shot.mode == "jump" and (third.shot.pattern, third.shot.speed_mm_s) == ("", 0.0)
    # The marks of the string travel with the target.
    assert c.marker_xy(second, spot) == pytest.approx(spot)
    assert c.marker_xy(first, spot) == pytest.approx(
        (spot[0] + 10.0 - c.centre[0], spot[1] + 10.0 - c.centre[1])
    )
    saved = store.get_session(c.session_id)
    assert (saved.summary.mode, saved.summary.pattern, saved.summary.speed_mm_s) == ("jump", "", 0)
    assert [(s.target_x, s.target_y) for s in saved.shots] == [c.centre, c.centre, spot]


def test_a_shot_fired_before_the_jump_but_reported_after_it_counts_for_the_old_spot(
    tmp_path,
) -> None:
    c, _, clock = make(tmp_path, training_mode="jump", scoring_delay_s=0.080)
    c.resume_motion(clock.t)
    run_frames(c, clock, 0.2)
    c.camera_hit(c.centre, clock.t - 0.1)
    run_frames(c, clock, 0.69)
    assert c.jumps == 0
    flash_t = clock.t  # on the glass just before the jump, aimed at the old spot
    run_frames(c, clock, 0.1)
    assert c.jumps == 1 and c.jump_due is None
    new_spot = c.spot
    late = c.camera_hit(c.centre, flash_t + 0.080)  # the report arrives after the jump
    assert late.shot.score.zone == "X"
    assert (late.shot.target_x, late.shot.target_y) == c.centre
    assert late.counted is False and c.jump_due is None and c.hits_at_spot == []
    run_frames(c, clock, 1.0)
    assert c.spot == new_spot and c.jumps == 1  # it did not send the target off again
    # A flash stamped just after the new spot was flipped is scored against the new spot.
    fresh = c.camera_hit(new_spot, clock.t + 0.080)
    assert (fresh.shot.target_x, fresh.shot.target_y) == new_spot and fresh.counted
    assert c.jump_due is not None


def test_jump_after_n_hits_counts_hits_only_and_shows_the_counter(tmp_path) -> None:
    c, _, clock = make(tmp_path, training_mode="jump", mode=MODE_MOUSE, jump_after_hits=3)
    c.resume_motion(clock.t)
    run_frames(c, clock, 0.1)
    assert c.jump_counter == "0/3"
    c.mouse_hit((10.0, 10.0))
    assert c.jump_counter == "0/3" and c.jump_due is None  # a miss does not count
    c.mouse_hit(c.centre)
    c.mouse_hit(c.centre)
    run_frames(c, clock, 2.0)
    assert c.jump_counter == "2/3" and c.jumps == 0 and c.jump_due is None
    c.mouse_hit(c.centre)
    assert c.jump_counter == "3/3" and c.jump_due is not None
    c.mouse_hit(c.centre)  # one more during the hold: still 3/3, still one jump
    assert c.jump_counter == "3/3"
    run_frames(c, clock, 0.8)
    assert c.jumps == 1 and c.jump_counter == "0/3" and c.spot != c.centre


def test_a_jump_that_falls_due_while_paused_waits_for_the_resume(tmp_path) -> None:
    c, _, clock = make(tmp_path, training_mode="jump", mode=MODE_MOUSE)
    c.resume_motion(clock.t)
    run_frames(c, clock, 0.1)
    c.mouse_hit(c.centre)
    c.pause_motion(clock.t)
    run_frames(c, clock, 3.0)
    assert c.jumps == 0 and c.spot == c.centre
    c.resume_motion(clock.t)
    run_frames(c, clock, FRAME)
    assert c.jumps == 1


def test_jump_spots_differ_between_sessions_and_never_repeat_in_place(tmp_path) -> None:
    spots = []
    for seed in (1, 2):
        c, _, clock = make(tmp_path / str(seed), training_mode="jump", mode=MODE_MOUSE, seed=seed)
        c.resume_motion(clock.t)
        last = c.spot
        for _ in range(12):
            run_frames(c, clock, 0.05)
            c.mouse_hit(c.present_centre())
            run_frames(c, clock, 0.75)
            assert math.dist(c.spot, last) >= c.chooser.min_distance
            last = c.spot
            spots.append((seed, c.spot))
        assert c.jumps == 12
    one = {xy for seed, xy in spots if seed == 1}
    assert not one & {xy for seed, xy in spots if seed == 2}


# ---------------------------------------------------------------- room to move


def test_a_target_too_large_to_move_or_jump_stays_still_and_says_so(tmp_path) -> None:
    # The bullseye card at a simulated 3.2 m from 3 m nearly fills the screen.
    for wanted in ("moving", "jump"):
        c, store, clock = make(
            tmp_path / wanted, training_mode=wanted, simulated_range_m=3.2, shooter_distance_m=3.0
        )
        assert c.motion_note in (motion.TOO_LARGE_TO_MOVE, motion.TOO_LARGE_TO_JUMP)
        assert c.wanted_mode == wanted and c.training_mode == "static" and not c.animated
        c.resume_motion(clock.t)
        run_frames(c, clock, 0.3)
        record = c.mouse_hit(c.centre)
        assert record.shot.mode == "static" and c.jump_due is None
        assert store.get_session(c.session_id).summary.mode == "static"


def test_mode_problem_names_what_cannot_be_done() -> None:
    settings = Settings(jump_target="selected")
    display, _ = working_display(settings, SCREEN, fullscreen=True)
    for mode in ("static", "moving", "jump"):
        assert mode_problem(settings, display, SCREEN, mode) is None
    settings.simulated_range_m = 5.0  # the bullseye card is taller than the room, not wider
    assert mode_problem(settings, display, SCREEN, "static") is None
    assert mode_problem(settings, display, SCREEN, "moving") is None  # side to side still works
    assert mode_problem(settings, display, SCREEN, "jump") is None  # it can still go sideways
    settings.simulated_range_m = 3.2  # nearly fills the screen: no room either way
    assert mode_problem(settings, display, SCREEN, "moving") == motion.TOO_LARGE_TO_MOVE
    assert mode_problem(settings, display, SCREEN, "jump") == motion.TOO_LARGE_TO_JUMP


def test_the_hud_margin_is_used_only_when_it_leaves_room(tmp_path) -> None:
    c, _, _ = make(tmp_path, hud_margin_px=220.0)
    margin = motion.calibration_margin_px(SCREEN)
    assert margin == 122
    half_w, half_h = c.target_px[0] / 2, c.target_px[1] / 2
    assert c.bounds.top == pytest.approx(220.0 + half_h) and c.bounds.can_move_y
    assert c.bounds.left == pytest.approx(margin + half_w)  # the sides keep the calibration margin
    assert c.bounds.centre == c.centre
    plain = motion_bounds(c.target, c.scale, SCREEN)
    assert plain.top == pytest.approx(margin + half_h)
    # A target with too little room above and below keeps the calibration margin alone.
    assert motion_bounds(c.target, c.scale * 1.3, SCREEN, 220.0) == motion_bounds(
        c.target, c.scale * 1.3, SCREEN
    )
    # motion.centre_bounds itself: the second margin is for top and bottom only.
    b = motion.centre_bounds((1000, 800), (200.0, 100.0), 50.0, 150.0)
    assert (b.left, b.right, b.top, b.bottom) == (150.0, 850.0, 200.0, 600.0)
    assert motion.centre_bounds((1000, 800), (200.0, 100.0), 50.0, None) == motion.centre_bounds(
        (1000, 800), (200.0, 100.0), 50.0
    )


def test_the_colour_test_warning_is_plain() -> None:
    assert "red dominance" in session.COLOUR_TEST_OFF and "moves or" in session.COLOUR_TEST_OFF
