"""The colour test must keep a real laser dot on a light, warm picture (pink, not pure red)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dryfire.detect import ShotDetector
from dryfire.types import DetectParams

DATA = Path(__file__).parent / "data" / "real_laser_pink_dots.npz"

# Camera pixel of the dots in the clip the crop was cut from (680, 357), crop is 96 x 96 around it.
CROP_CENTRE = (48.0, 48.0)


def _run(frames: np.ndarray, times: np.ndarray, params: DetectParams) -> list:
    det = ShotDetector(params)
    return [d for f, t in zip(frames, times, strict=True) if (d := det.process(f, float(t)))]


@pytest.mark.parametrize("jump", [20, 30, 40])
def test_real_pink_dots_are_found_once_each_with_the_colour_test_on(jump):
    data = np.load(DATA)
    params = DetectParams(min_brightness_jump=jump)  # red_dominance stays at its default, 1.3
    assert params.red_dominance == pytest.approx(1.3)
    found = _run(data["frames"], data["times"], params)
    assert len(found) == 3
    for d in found:
        assert np.hypot(d.cam_x - CROP_CENTRE[0], d.cam_y - CROP_CENTRE[1]) < 15.0
        assert d.area >= 8  # a dot, not a 2 px remnant


def test_real_pink_dots_same_positions_with_the_colour_test_off():
    data = np.load(DATA)
    on = _run(data["frames"], data["times"], DetectParams(min_brightness_jump=30))
    off = _run(
        data["frames"], data["times"], DetectParams(min_brightness_jump=30, red_dominance=0.0)
    )
    assert len(on) == len(off) == 3
    for a, b in zip(on, off, strict=True):
        assert np.hypot(a.cam_x - b.cam_x, a.cam_y - b.cam_y) <= 3.0


def _warm_picture(n: int, size=(120, 200), seed: int = 5) -> np.ndarray:
    """A light cardboard-coloured picture (red is the strongest channel) with a little noise."""
    rng = np.random.default_rng(seed)
    base = np.array([83.0, 86.0, 115.0])  # BGR
    frames = base + rng.normal(0.0, 1.5, (n, *size, 3))
    return np.clip(frames, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("lifetime", [2, 40])
@pytest.mark.parametrize("jump", [20, 30, 40])
def test_grey_text_patch_appearing_in_a_corner_is_not_a_shot(lifetime, jump):
    frames = _warm_picture(70)
    # A text-like patch (lighter, grey-ish in the picture's own colour) in the top left corner.
    frames[20 : 20 + lifetime, 4:10, 6:30] = np.clip(
        frames[20 : 20 + lifetime, 4:10, 6:30].astype(int) + [70, 70, 70], 0, 255
    )
    times = np.arange(len(frames)) / 30.0
    assert _run(frames, times, DetectParams(min_brightness_jump=jump)) == []

