"""Tests for the synthetic camera frames (no camera, no display)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from dryfire import synth
from dryfire.synth import (
    Flash,
    Marker,
    MovingTarget,
    Scenario,
    SteadyLight,
    SynthCamera,
    SynthScene,
)

SMALL = (320, 180)


def base(**fields) -> Scenario:
    return Scenario(size=SMALL, n_frames=10, seed=3, **fields)


def test_frame_shape_and_type():
    frame = SynthScene(base()).render(0)
    assert frame.shape == (180, 320, 3)
    assert frame.dtype == np.uint8


def test_same_seed_gives_same_frames_in_any_order():
    a, b = SynthScene(base()), SynthScene(base())
    first = [a.render(i) for i in range(4)]
    second = [b.render(i) for i in reversed(range(4))][::-1]
    for x, y in zip(first, second, strict=True):
        assert np.array_equal(x, y)


def test_different_seed_or_frame_gives_different_noise():
    a = SynthScene(base()).render(0)
    assert not np.array_equal(a, SynthScene(replace(base(), seed=4)).render(0))
    assert not np.array_equal(a, SynthScene(base()).render(1))


def test_screen_is_brighter_than_room_and_mask_matches_quad():
    sc = base(background="white", noise_sigma=0.0)
    scene = SynthScene(sc)
    frame = scene.render(0)
    mask = synth.screen_mask(sc)
    assert mask.shape == (180, 320) and mask.dtype == np.uint8
    assert frame[mask > 0].mean() > 150
    assert frame[mask == 0].mean() < 40
    share = (mask > 0).mean()
    assert 0.15 < share < 0.4  # screen about half the frame width


def test_quad_and_homography_agree():
    sc = base()
    quad = synth.scenario_quad(sc)
    assert np.allclose(quad, synth.default_quad(SMALL), atol=1e-3)
    h = synth.quad_homography(quad, sc.screen_size)
    by_matrix = replace(sc, quad=None, homography=h.tolist())
    assert np.allclose(synth.scenario_quad(by_matrix), quad, atol=1e-3)
    assert synth.screen_to_cam(sc, 0, 0) == pytest.approx(tuple(quad[0]), abs=1e-3)
    assert synth.screen_point(sc, 1.0, 1.0) == pytest.approx(tuple(quad[2]), abs=1e-3)


def test_flash_is_red_only_in_its_frames_and_at_its_place():
    x, y = synth.screen_point(base(), 0.2, 0.25)
    sc = base(noise_sigma=0.0, flashes=(Flash(frame=3, x=x, y=y, frames=2),))
    scene = SynthScene(sc)
    quiet = scene.render(2).astype(int)
    lit = scene.render(3).astype(int)
    after = scene.render(5).astype(int)
    assert np.array_equal(quiet, after)
    rise = lit - quiet
    iy, ix = np.unravel_index(np.argmax(rise[:, :, 2]), rise.shape[:2])
    assert abs(ix - x) <= 1 and abs(iy - y) <= 1
    assert rise[iy, ix, 2] > 150
    assert rise[iy, ix, 2] > 3 * rise[iy, ix, 1]


def test_partial_first_frame_is_weaker():
    x, y = synth.screen_point(base(), 0.2, 0.25)
    flash = Flash(frame=3, x=x, y=y, frames=3, first_frame_strength=0.3, last_frame_strength=0.5)
    assert flash.strength_at(2) == 0.0
    assert flash.strength_at(3) == pytest.approx(0.3)
    assert flash.strength_at(4) == pytest.approx(1.0)
    assert flash.strength_at(5) == pytest.approx(0.5)
    assert flash.strength_at(6) == 0.0
    one = Flash(frame=3, x=x, y=y, frames=1, first_frame_strength=0.4)
    assert one.strength_at(3) == pytest.approx(0.4)
    scene = SynthScene(base(noise_sigma=0.0, flashes=(flash,)))
    assert scene.render(3)[:, :, 2].max() < scene.render(4)[:, :, 2].max()


def test_saturated_flash_has_white_core_and_red_halo():
    x, y = (round(v) for v in synth.screen_point(base(), 0.2, 0.25))
    sc = base(noise_sigma=0.0, flashes=(Flash(frame=1, x=x, y=y, saturated=True, radius=3.0),))
    lit = SynthScene(sc).render(1)
    assert tuple(lit[y, x]) == (255, 255, 255)
    halo = lit[y, x + 8].astype(int)
    assert halo[2] > halo[1] + 10


def test_ghost_is_weaker_and_offset():
    x, y = (round(v) for v in synth.screen_point(base(), 0.2, 0.25))
    sc = base(noise_sigma=0.0, flashes=(Flash(frame=1, x=x, y=y, ghost_offset=(12.0, 0.0)),))
    scene = SynthScene(sc)
    rise = scene.render(1).astype(int) - scene.render(0).astype(int)
    assert 20 < rise[y, x + 12, 2] < 0.6 * rise[y, x, 2]


def test_steady_light_stays_on():
    x, y = (round(v) for v in synth.screen_point(base(), 0.6, 0.6))
    sc = base(noise_sigma=0.0, steady_lights=(SteadyLight(x, y, start_frame=2),))
    scene = SynthScene(sc)
    assert scene.render(1)[y, x, 2] < 60
    assert all(scene.render(i)[y, x, 2] > 150 for i in (2, 5, 9, 50))


def test_background_change_drift_and_marker():
    sc = base(noise_sigma=0.0, background_change_frame=4)
    scene = SynthScene(sc)
    mask = scene.mask > 0
    assert scene.render(3)[mask].mean() < 80 < scene.render(4)[mask].mean()

    drifting = SynthScene(
        base(noise_sigma=0.0, background="white", white_level=150, drift_per_frame=0.002)
    )
    assert drifting.render(50)[mask].mean() > drifting.render(0)[mask].mean() + 5
    assert np.array_equal(drifting.render(50)[~mask], drifting.render(0)[~mask])

    x, y = (round(v) for v in synth.screen_point(base(), 0.2, 0.25))
    marked = SynthScene(base(noise_sigma=0.0, markers=(Marker(x, y, start_frame=2, frames=3),)))
    assert marked.render(1)[y, x, 1] < 60
    assert marked.render(2)[y, x, 1] > 200
    assert marked.render(5)[y, x, 1] < 60


def test_frames_generator_gives_times():
    sc = base()
    out = list(synth.frames(sc))
    assert len(out) == 10
    assert out[0][1] == pytest.approx(sc.t0)
    assert out[3][1] - out[2][1] == pytest.approx(1 / 30)


def test_synth_camera_reads_fires_and_ends():
    cam = SynthCamera(base(noise_sigma=0.0), max_frames=6)
    assert cam.size == SMALL
    ok, quiet, t0 = cam.read()
    assert ok and quiet is not None
    x, y = (round(v) for v in synth.screen_point(cam.scenario, 0.4, 0.4))
    cam.fire(x, y, frames=1)
    ok, lit, t1 = cam.read()
    assert ok and t1 > t0
    assert int(lit[y, x, 2]) - int(quiet[y, x, 2]) > 100
    ok, dark, _ = cam.read()
    assert np.array_equal(dark, quiet)
    cam.fire_screen(0, 0, frames=1)
    assert cam.read()[0] and cam.read()[0] and cam.read()[0]
    ok, frame, _ = cam.read()  # the seventh read is past max_frames
    assert not ok and frame is None
    cam.close()
    assert cam.read()[0] is False


def test_synth_camera_set_screen_image_changes_the_screen():
    cam = SynthCamera(base(noise_sigma=0.0))
    before = cam.read()[1]
    cam.set_screen_image(np.full((90, 160, 3), 180, dtype=np.uint8))
    after = cam.read()[1]
    mask = cam.mask > 0
    assert after[mask].mean() > before[mask].mean() + 80


def test_named_scenarios_are_complete():
    named = synth.named_scenarios(SMALL)
    for name in ("single", "ten", "ghost", "saturated", "dim", "steady", "bgchange", "drift"):
        assert name in named
    assert named["ten"].expected_shots == 10 and len(named["ten"].scenario.flashes) == 10
    mask = synth.screen_mask(named["ten"].scenario)
    for ns in named.values():
        for f in ns.scenario.flashes:
            assert mask[int(f.y), int(f.x)] > 0


# ------------------------------------------------------------------ a target that moves

WIDE = Scenario(size=(640, 360), screen_size=(1920, 1080), background="blank", noise_sigma=0.0)


def lit_centre(frame: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Centre of everything clearly brighter than the dark screen, camera px."""
    ys, xs = np.nonzero((frame[:, :, 1] > 80) & (mask > 0))
    return float(xs.mean()), float(ys.mean())


def test_sweep_path_turns_at_the_ends_and_keeps_its_speed():
    path = synth.sweep_path(100, 500, 300, speed=30)
    assert path(0) == (300.0, 300.0)  # starts in the middle, moving right
    xs = [path(t)[0] for t in range(60)]
    assert min(xs) >= 100 and max(xs) <= 500
    assert max(xs) >= 490 and min(xs) <= 110  # reaches both ends
    steps = np.abs(np.diff(xs))
    assert np.all(steps <= 30 + 1e-9) and np.median(steps) == pytest.approx(30)
    assert synth.sweep_path(100, 500, 300, 30, start_x=480)(1)[0] == pytest.approx(490)


def test_drift_path_stays_inside_is_repeatable_and_changes_direction():
    bounds = (200.0, 150.0, 900.0, 600.0)
    path = synth.drift_path(bounds, speed=12, seed=4, change_every=20)
    again = synth.drift_path(bounds, speed=12, seed=4, change_every=20)
    pts = np.array([path(t) for t in range(400)])
    assert np.array_equal(pts, np.array([again(t) for t in reversed(range(400))])[::-1])
    assert pts[:, 0].min() >= 200 and pts[:, 0].max() <= 900
    assert pts[:, 1].min() >= 150 and pts[:, 1].max() <= 600
    steps = np.hypot(*np.diff(pts, axis=0).T)
    assert steps.max() <= 12 + 1e-6 and np.median(steps) == pytest.approx(12, abs=1e-6)
    other = synth.drift_path(bounds, speed=12, seed=5, change_every=20)
    assert not np.allclose(pts[50], other(50))
    assert tuple(pts[0]) == (550.0, 375.0)  # starts at the centre of the bounds


def test_jump_path_is_a_step():
    path = synth.jump_path([(0, 100, 100), (10, 800, 500)])
    assert path(-3) == (100.0, 100.0) and path(9.99) == (100.0, 100.0)
    assert path(10) == (800.0, 500.0) and path(50) == (800.0, 500.0)
    with pytest.raises(ValueError):
        synth.jump_path([])


def test_target_sprites():
    for kind in synth.TARGET_SPRITES:
        sprite = synth.target_sprite(kind, (120, 100), level=170)
        assert sprite.shape == (100, 120, 3) and sprite.dtype == np.uint8
        assert 140 <= sprite.max() <= 172
    bull = synth.target_sprite("bullseye", (120, 114)).astype(int)
    assert abs(bull[5, 5, 2] - bull[5, 5, 1]) <= 1  # the card is near white
    assert bull[57, 60].max() < 30  # black centre
    card = synth.target_sprite("silhouette", (90, 150)).astype(int)
    assert card[100, 45, 2] > 1.1 * card[100, 45, 1] > 1.1 * card[100, 45, 0]  # cardboard
    assert card[2, 2].max() == 0  # black around the shape
    with pytest.raises(ValueError):
        synth.target_sprite("nope")


def test_moving_target_placements():
    path = synth.sweep_path(0, 1000, 300, speed=40, start_x=100)
    sharp = MovingTarget(synth.target_sprite("plate", (40, 40)), path, exposure=0.0)
    assert len(sharp.placements(5)) == 1 and sharp.placements(5)[0][2] == 1.0
    target = MovingTarget(synth.target_sprite("plate", (40, 40)), path)  # 60 Hz, half shutter
    places = target.placements(5)
    assert sum(w for _, _, w in places) == pytest.approx(1.0)
    assert len(places) == 2  # the shutter time spans two pictures of the display
    assert places[0][0] > places[1][0] and target.position(5) == places[0][:2]
    assert places[0][0] <= path(5)[0]  # the display is never ahead of the path
    smooth = MovingTarget(target.sprite, path, exposure=1.0, refresh_per_frame=0.0)
    assert len(smooth.placements(5)) == 4
    # A jump inside the shutter time: both spots show in that one frame.
    spots = synth.jump_path([(0, 100, 100), (5, 900, 500)])
    jumping = MovingTarget(target.sprite, spots, phase=0.0)
    assert set(p[:2] for p in jumping.placements(5.25)) == set(((100.0, 100.0), (900.0, 500.0)))
    assert [p[:2] for p in jumping.placements(7)] == [(900.0, 500.0)]


def test_scene_shows_the_target_where_the_path_puts_it():
    sprite = synth.target_sprite("plate", (60, 60), level=180)
    path = synth.sweep_path(300, 1600, 540, speed=50, start_x=400)
    sc = replace(WIDE, target=MovingTarget(sprite, path, size=(240, 240), exposure=0.0))
    scene = SynthScene(sc)
    for i in (0, 7, 30):
        want = synth.screen_to_cam(sc, *sc.target.position(i))
        got = lit_centre(scene.render(i), scene.mask)
        assert got == pytest.approx(want, abs=1.5)
    assert np.array_equal(scene.render(7), SynthScene(sc).render(7))  # order does not matter
    quad = scene.target_quad(960, 540)
    assert quad.shape == (4, 2) and 30 < quad[1, 0] - quad[0, 0] < 50
    # No target, blank background: a plain dark screen.
    plain = SynthScene(WIDE).render(0)
    assert plain[scene.mask > 0].max() < 40


def test_moving_target_is_smeared_by_the_shutter_and_has_no_colour_of_its_own():
    sprite = synth.target_sprite("plate", (60, 60), level=180)
    path = synth.sweep_path(300, 1600, 540, speed=60, start_x=400)
    sharp = SynthScene(replace(WIDE, target=MovingTarget(sprite, path, (240, 240), 0.0)))
    smear = SynthScene(replace(WIDE, target=MovingTarget(sprite, path, (240, 240), 1.0, 0.0)))
    a, b = sharp.render(9).astype(int), smear.render(9).astype(int)
    lit_a = (a[:, :, 1] > 40).sum()
    lit_b = (b[:, :, 1] > 40).sum()
    assert lit_b > lit_a * 1.1  # wider
    assert b.max() <= a.max() and b.sum() == pytest.approx(a.sum(), rel=0.05)  # same light
    assert np.abs(b[:, :, 2] - b[:, :, 1]).max() <= 6  # a grey plate stays grey at its edges
    fringe = MovingTarget(sprite, path, (240, 240), 0.0, fringe_px=1.0)
    fringed = SynthScene(replace(WIDE, target=fringe)).render(9).astype(int)
    assert np.abs(fringed[:, :, 2] - fringed[:, :, 1]).max() > 30  # a red and a cyan fringe


def test_synth_camera_target_follows_move_target():
    cam = SynthCamera(WIDE)
    quiet = cam.read()[1]
    layer = synth.target_sprite("plate", (960, 960), level=180)  # as fine as the app's layer
    cam.set_target(layer, size=(240, 240))
    assert cam.scene._sprite.shape[0] < 200  # reduced once, to about camera size
    assert np.array_equal(cam.read()[1], quiet)  # nothing shows before the first move
    cam.move_target(500, 400)
    first = cam.read()[1]
    want = synth.screen_to_cam(cam.scenario, 500, 400)
    assert lit_centre(first, cam.mask) == pytest.approx(want, abs=1.5)
    assert np.array_equal(cam.read()[1], first)  # no new move: it stays
    cam.move_target(500, 400)
    cam.move_target(1300, 400)  # two drawn frames for one of the camera's: seen doubled
    both = cam.read()[1]
    full = int(first.max())
    for sx in (500, 1300):  # each place at half strength
        x, y = (round(v) for v in synth.screen_to_cam(cam.scenario, sx, 400))
        assert 0.4 * full < int(both[y, x, 1]) < 0.7 * full
    assert both.max() < first.max() * 0.7
    after = cam.read()[1]  # then only the newest place
    want = synth.screen_to_cam(cam.scenario, 1300, 400)
    assert lit_centre(after, cam.mask) == pytest.approx(want, abs=1.5)
    cam.set_target(None)
    assert np.array_equal(cam.read()[1], quiet)
    with pytest.raises(ValueError):
        cam.set_target(np.zeros((10, 10), dtype=np.uint8))


def test_synth_camera_exposure_gain_applies_to_the_moving_target():
    cam = SynthCamera(WIDE, auto_exposure=True)
    cam.set_screen_image(np.full((90, 160, 3), 100, dtype=np.uint8))  # grey field: gain 2
    assert cam.exposure_gain == pytest.approx(2.0)
    cam.set_controls(dict(exposure="locked"))
    cam.set_screen_image(np.zeros((90, 160, 3), dtype=np.uint8))
    plate = synth.target_sprite("plate", (60, 60), level=100)
    cam.set_target(plate, size=(240, 240))
    cam.move_target(960, 540)
    assert cam.exposure_gain == pytest.approx(2.0)  # locked: the target does not change it
    frame = cam.read()[1]
    x, y = (round(v) for v in synth.screen_to_cam(cam.scenario, 960, 540))
    assert frame[y, x, 1] == pytest.approx(2 * int(plate[30, 30, 1]), abs=4)
