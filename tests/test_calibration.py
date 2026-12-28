"""Calibration tests: a rendered marker screen is warped into a made-up camera frame.

No camera and no display: the pattern is drawn on an off-screen pygame surface.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pygame
import pytest

from dryfire import calibration as cal
from dryfire.calibration import (
    MARKER_COUNT,
    Calibration,
    annotate_frame,
    calibrate_frame,
    calibrate_frames,
    detect_markers,
    draw_markers,
    find_calibration,
    marker_layout,
    render_markers,
)

SCREEN = (2560, 1440)
CAMERA = (1280, 720)

# Where the screen's corners (TL, TR, BR, BL) land in the camera frame: seen from
# the left, so the left edge is nearer and taller, and the screen is about half
# the frame wide.
CAM_QUAD = np.array([[330, 170], [950, 215], [945, 520], [325, 590]], dtype=np.float64)


def screen_corners(size=SCREEN) -> np.ndarray:
    w, h = size
    return np.array(
        [[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]], dtype=np.float64
    )


def true_homography(size=SCREEN, quad=CAM_QUAD) -> np.ndarray:
    """Screen px -> camera px."""
    return cv2.getPerspectiveTransform(
        screen_corners(size).astype(np.float32), quad.astype(np.float32)
    ).astype(np.float64)


def to_cam(matrix: np.ndarray, x: float, y: float) -> tuple[float, float]:
    p = matrix @ np.array([x, y, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def screen_picture(size=SCREEN, hide: tuple[int, ...] = ()) -> np.ndarray:
    """Render the pattern through pygame, as BGR; optionally blank some markers."""
    surface = pygame.Surface(size)
    draw_markers(surface)
    rgb = pygame.surfarray.array3d(surface).transpose(1, 0, 2)
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    layout = marker_layout(size)
    for marker_id in hide:
        s = layout[marker_id]
        bgr[s.y - 2 : s.y + s.side + 2, s.x - 2 : s.x + s.side + 2] = 255
    return bgr


def camera_view(
    picture: np.ndarray,
    seed: int = 0,
    size=SCREEN,
    quad=CAM_QUAD,
    camera=CAMERA,
    noise: float = 4.0,
) -> np.ndarray:
    """What a webcam would see: the screen at an angle in a dim room, soft and noisy."""
    rng = np.random.default_rng(seed)
    matrix = true_homography(size, quad)
    soft = cv2.GaussianBlur(picture, (0, 0), 2.0)  # stands in for the lens when shrinking 4x
    warped = cv2.warpPerspective(soft, matrix, camera, flags=cv2.INTER_LINEAR)
    inside = cv2.warpPerspective(
        np.full(picture.shape[:2], 255, np.uint8), matrix, camera, flags=cv2.INTER_LINEAR
    )
    alpha = (inside.astype(np.float32) / 255.0)[:, :, None]
    background = np.full((camera[1], camera[0], 3), 35.0, np.float32)
    background[:, : camera[0] // 3] += 20.0  # uneven room light
    frame = warped.astype(np.float32) * 0.85 * alpha + background * (1.0 - alpha)
    frame = cv2.GaussianBlur(frame, (0, 0), 1.0)
    frame += rng.normal(0.0, noise, frame.shape)
    return np.clip(frame, 0, 255).astype(np.uint8)


def check_points(size=SCREEN) -> list[tuple[float, float]]:
    w, h = size
    return [(w / 2, h / 2), (0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]


def worst_error(calibration: Calibration, size=SCREEN, quad=CAM_QUAD) -> float:
    matrix = true_homography(size, quad)
    worst = 0.0
    for sx, sy in check_points(size):
        cx, cy = to_cam(matrix, sx, sy)
        gx, gy = calibration.cam_to_screen(cx, cy)
        worst = max(worst, float(np.hypot(gx - sx, gy - sy)))
    return worst


@pytest.fixture(scope="module")
def full_view() -> np.ndarray:
    return camera_view(screen_picture())


@pytest.fixture(scope="module")
def full_calibration(full_view) -> Calibration:
    found = find_calibration(full_view, SCREEN)
    assert found is not None
    return found


# ---------------------------------------------------------------------------- the pattern


SCREEN_SIZES = [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160), (1440, 900)]


@pytest.mark.parametrize("size", SCREEN_SIZES)
def test_layout_fits_the_screen_with_margins_and_reads_back(size):
    layout = marker_layout(size)
    assert sorted(layout) == list(range(MARKER_COUNT))
    sides = {spot.side for spot in layout.values()}
    assert len(sides) == 1
    side = sides.pop()
    assert side % 6 == 0 and side >= size[1] * 0.12
    for spot in layout.values():
        assert spot.x >= side // 3 and spot.y >= side // 3
        assert spot.x + side <= size[0] - side // 3
        assert spot.y + side <= size[1] - side // 3
    # Corners of the pattern are in the corners of the screen.
    assert layout[0].x < size[0] * 0.1 and layout[0].y < size[1] * 0.1
    assert layout[MARKER_COUNT - 1].x + side > size[0] * 0.9
    assert layout[MARKER_COUNT - 1].y + side > size[1] * 0.9
    # Neighbours keep a white gap of at least a third of a marker.
    assert layout[1].x - (layout[0].x + side) >= side // 3
    assert layout[5].y - (layout[0].y + side) >= side // 3

    found = detect_markers(render_markers(size))
    assert sorted(found) == list(range(MARKER_COUNT))
    for marker_id, quad in found.items():
        assert np.abs(quad - layout[marker_id].corners()).max() < 1.0


def test_layout_refuses_a_tiny_screen():
    with pytest.raises(ValueError):
        marker_layout((100, 80))


def test_draw_markers_fills_the_surface_with_the_pattern():
    surface = pygame.Surface((1280, 720))
    surface.fill((10, 200, 30))
    draw_markers(surface)
    rgb = pygame.surfarray.array3d(surface).transpose(1, 0, 2)
    expected = render_markers((1280, 720))
    for channel in range(3):
        assert np.array_equal(rgb[:, :, channel], expected)
    assert tuple(surface.get_at((0, 0)))[:3] == (255, 255, 255)
    assert tuple(surface.get_at((1279, 719)))[:3] == (255, 255, 255)
    spot = marker_layout((1280, 720))[0]
    assert tuple(surface.get_at((spot.x + 1, spot.y + 1)))[:3] == (0, 0, 0)  # black border


# ----------------------------------------------------------------------- finding the screen


def test_oblique_view_is_recovered_within_three_screen_pixels(full_view, full_calibration):
    assert full_calibration.markers_used == MARKER_COUNT
    assert full_calibration.screen_size == SCREEN
    assert full_calibration.camera_size == CAMERA
    assert full_calibration.reproj_error_px < 3.0
    assert worst_error(full_calibration) < 3.0


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_recovery_holds_for_other_noise_draws(seed):
    found = find_calibration(camera_view(screen_picture(), seed=seed), SCREEN)
    assert found is not None
    assert worst_error(found) < 3.0


def test_steeper_and_smaller_view_still_calibrates():
    quad = np.array([[420, 200], [860, 262], [856, 470], [414, 560]], dtype=np.float64)
    frame = camera_view(screen_picture(), seed=4, quad=quad)
    result = calibrate_frame(frame, SCREEN)
    assert result.ok, result.message
    assert result.calibration.markers_used >= 12
    assert worst_error(result.calibration, quad=quad) < 4.0


def test_some_markers_hidden_still_calibrates():
    hidden = (0, 4, 7, 13)  # two corners, the middle, one bottom edge
    frame = camera_view(screen_picture(hide=hidden), seed=5)
    result = calibrate_frame(frame, SCREEN)
    assert result.ok, result.message
    assert result.markers_seen == MARKER_COUNT - len(hidden)
    assert result.calibration.markers_used == MARKER_COUNT - len(hidden)
    assert not set(hidden) & set(result.corners)
    assert worst_error(result.calibration) < 3.0
    assert "11 of 15" in result.message


def test_too_few_markers_gives_none_and_says_why():
    keep = (2, 6, 12)
    hidden = tuple(i for i in range(MARKER_COUNT) if i not in keep)
    frame = camera_view(screen_picture(hide=hidden), seed=6)
    assert find_calibration(frame, SCREEN) is None
    result = calibrate_frame(frame, SCREEN)
    assert not result.ok and result.calibration is None
    assert result.markers_seen == 3
    assert result.message == (
        "Only 3 of 15 markers seen: move the camera so the whole screen is in view."
    )


def test_markers_on_one_side_only_are_refused():
    keep = (0, 1, 5, 6, 10, 11)  # the left two columns: the right half would be a guess
    hidden = tuple(i for i in range(MARKER_COUNT) if i not in keep)
    result = calibrate_frame(camera_view(screen_picture(hide=hidden), seed=7), SCREEN)
    assert not result.ok
    assert result.markers_seen == 6
    assert "one part of the screen" in result.message


def test_no_markers_at_all():
    blank = np.full((720, 1280, 3), 90, np.uint8)
    assert find_calibration(blank, SCREEN) is None
    result = calibrate_frame(blank, SCREEN)
    assert result.markers_seen == 0
    assert result.message.startswith("No markers seen")


def test_a_poor_fit_is_refused(full_view):
    result = calibrate_frame(full_view, SCREEN, max_error_px=0.01)
    assert not result.ok
    assert "fit is poor" in result.message
    assert result.markers_seen == MARKER_COUNT


def test_wrong_corners_are_outvoted():
    """A marker read in the wrong place must not drag the mapping with it."""
    corners = detect_markers(camera_view(screen_picture(), seed=8))
    corners[7] = corners[7] + 25.0  # 25 camera px off: about 100 screen px
    result = cal._fit(corners, SCREEN, CAMERA, None)
    assert result.ok, result.message
    assert result.calibration.markers_used == MARKER_COUNT - 1
    assert worst_error(result.calibration) < 3.0


def test_mirrored_view_is_refused():
    mirrored = cv2.flip(camera_view(screen_picture(), seed=9), 1)
    # ArUco markers do not decode mirrored, so nothing usable is found.
    assert find_calibration(mirrored, SCREEN) is None


def test_combining_frames_is_at_least_as_good_and_fills_gaps():
    frames = [camera_view(screen_picture(), seed=20 + i, noise=8.0) for i in range(5)]
    combined = calibrate_frames(frames, SCREEN)
    assert combined.ok, combined.message
    assert "5 frames combined" in combined.message
    assert worst_error(combined.calibration) < 3.0

    # A marker missing from one frame is supplied by the other.
    a = camera_view(screen_picture(hide=(0, 1, 2)), seed=30)
    b = camera_view(screen_picture(hide=(12, 13, 14)), seed=31)
    both = calibrate_frames([a, b], SCREEN)
    assert both.ok and both.calibration.markers_used == MARKER_COUNT

    assert not calibrate_frames([], SCREEN).ok
    with pytest.raises(ValueError):
        calibrate_frames([frames[0], frames[0][:360, :640]], SCREEN)


def test_grey_frames_are_accepted(full_view):
    grey = cv2.cvtColor(full_view, cv2.COLOR_BGR2GRAY)
    found = find_calibration(grey, SCREEN)
    assert found is not None and worst_error(found) < 3.0


# --------------------------------------------------------------------- Calibration object


def test_round_trip_between_camera_and_screen(full_calibration):
    for sx, sy in [*check_points(), (317.25, 1201.5), (2001.0, 77.0)]:
        cx, cy = full_calibration.screen_to_cam(sx, sy)
        bx, by = full_calibration.cam_to_screen(cx, cy)
        assert (bx, by) == pytest.approx((sx, sy), abs=1e-6)
    # And the camera position itself is right, not just self-consistent.
    matrix = true_homography()
    cx, cy = full_calibration.screen_to_cam(1280, 720)
    assert (cx, cy) == pytest.approx(to_cam(matrix, 1280, 720), abs=1.0)


def test_save_and_load(tmp_path, full_calibration):
    path = tmp_path / "nested" / "calibration-monitor.json"
    full_calibration.save(path)
    data = json.loads(path.read_text())
    assert data["screen_size"] == [2560, 1440]
    assert data["camera_size"] == [1280, 720]
    assert len(data["matrix"]) == 3 and len(data["matrix"][0]) == 3
    assert data["reproj_error_px"] == pytest.approx(full_calibration.reproj_error_px)
    assert "T" in data["created"] and data["created"][-6] in "+-"  # ISO with offset
    assert not path.with_name(path.name + ".tmp").exists()

    loaded = Calibration.load(path)
    assert loaded is not None
    assert np.allclose(loaded.matrix, full_calibration.matrix)
    assert loaded.screen_size == SCREEN and loaded.camera_size == CAMERA
    assert loaded.markers_used == full_calibration.markers_used
    assert loaded.created == full_calibration.created
    assert loaded.cam_to_screen(640, 360) == pytest.approx(full_calibration.cam_to_screen(640, 360))

    assert Calibration.load(path, SCREEN) is not None
    assert Calibration.load(path, (1920, 1080)) is None  # made for another resolution


def test_load_missing_or_broken_file_gives_none(tmp_path):
    assert Calibration.load(tmp_path / "missing.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json")
    assert Calibration.load(bad) is None
    bad.write_text(json.dumps({"matrix": [[1, 0], [0, 1]], "screen_size": [1, 1]}))
    assert Calibration.load(bad) is None
    bad.write_text(
        json.dumps(
            {
                "matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                "screen_size": [2560, 1440],
                "camera_size": [1280, 720],
                "reproj_error_px": 1.0,
            }
        )
    )
    assert Calibration.load(bad) is None  # cannot be inverted
    bad.write_text("[1, 2, 3]")
    assert Calibration.load(bad) is None


def test_screen_mask_covers_the_screen_quad(full_calibration):
    mask = full_calibration.screen_mask(CAMERA)
    assert mask.shape == (720, 1280) and mask.dtype == np.uint8
    assert set(np.unique(mask)) == {0, 255}
    truth = np.zeros((720, 1280), np.uint8)
    cv2.fillConvexPoly(truth, np.round(CAM_QUAD).astype(np.int32), 255)
    overlap = np.logical_and(mask > 0, truth > 0).sum()
    union = np.logical_or(mask > 0, truth > 0).sum()
    assert overlap / union > 0.985
    matrix = true_homography()
    cx, cy = to_cam(matrix, 1280, 720)
    assert mask[round(cy), round(cx)] == 255
    for sx, sy in [(40, 40), (2520, 40), (2520, 1400), (40, 1400)]:  # just inside each corner
        cx, cy = to_cam(matrix, sx, sy)
        assert mask[round(cy), round(cx)] == 255
    assert mask[20, 20] == 0 and mask[700, 1260] == 0 and mask[360, 1100] == 0

    assert np.array_equal(full_calibration.screen_mask(), mask)  # default: calibrated size
    wider = full_calibration.screen_mask(CAMERA, margin_px=60)
    tighter = full_calibration.screen_mask(CAMERA, margin_px=-60)
    assert (tighter > 0).sum() < (mask > 0).sum() < (wider > 0).sum()
    assert np.all(wider[mask > 0] == 255)

    half = full_calibration.screen_mask((640, 360))  # same shape of frame, half the size
    assert half.shape == (360, 640)
    assert (half > 0).sum() == pytest.approx((mask > 0).sum() / 4, rel=0.03)


def test_screen_corners_in_camera_match_the_truth(full_calibration):
    corners = full_calibration.screen_corners_cam()
    assert corners.shape == (4, 2)
    assert np.abs(corners - CAM_QUAD).max() < 1.5


def test_annotate_frame_draws_on_a_copy(full_view):
    result = calibrate_frame(full_view, SCREEN)
    before = full_view.copy()
    out = annotate_frame(full_view, result)
    assert out.shape == full_view.shape
    assert np.array_equal(full_view, before)
    assert not np.array_equal(out, full_view)
    failed = calibrate_frame(np.full((720, 1280, 3), 90, np.uint8), SCREEN)
    assert annotate_frame(np.full((720, 1280), 90, np.uint8), failed).shape == (720, 1280, 3)
