"""Synthetic camera frames: a lit screen in a dim room with laser flashes.

Used by the detector tests, by ``dryfire.tools.replay`` and by the app's fake
mode. Nothing here needs a camera, a display or ``calibration.py``: the place
of the screen in the camera image is given as plain numbers, either a quad
(four corner points in camera pixels, order top-left, top-right, bottom-right,
bottom-left) or a 3x3 homography from screen pixels to camera pixels.

Everything is deterministic: frame ``i`` of a scenario with a given seed is
always the same image, whatever order the frames are rendered in.

All positions of flashes, lights and markers are in **camera pixels**. Use
:func:`screen_to_cam` to place something by its screen position.

A target that moves
-------------------
A :class:`MovingTarget` is a small picture of the target (a "sprite", black where
there is no target) and a path: the place of its centre on the screen, in screen
pixels, as a function of the frame time. Only the sprite is warped into the camera
view for each frame, so a moving target costs a fraction of a millisecond, not a
new full-screen picture. The camera's shutter time is modelled (the target is
smeared or doubled along its way, as a 30 fps camera sees a 60 Hz display), and a
jump is one step. Paths: :func:`sweep_path`, :func:`drift_path`, :func:`jump_path`.
Pictures: :func:`target_sprite`. For the app's fake camera see
:meth:`SynthCamera.set_target` and :meth:`SynthCamera.move_target`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

Quad = Sequence[Sequence[float]]

# Size of the picture "shown on the monitor" before it is warped into the camera view.
SCREEN_SIZE: tuple[int, int] = (960, 540)


@dataclass(frozen=True)
class Flash:
    """One trigger pull: a red dot that is lit for a few frames."""

    frame: int  # index of the first frame that shows the flash
    x: float  # camera px
    y: float
    frames: int = 2  # how many camera frames show it
    radius: float = 2.5  # Gaussian sigma of the dot, camera px
    brightness: float = 180.0  # peak rise of the red channel, 0..255 scale (may exceed 255)
    first_frame_strength: float = 1.0  # < 1: the flash began part way through the exposure
    last_frame_strength: float = 1.0  # < 1: the flash ended part way through the exposure
    saturated: bool = False  # sensor clips: white core with a red halo
    bleed: float = 0.2  # share of the red rise that also shows in green and blue
    ghost_offset: tuple[float, float] | None = None  # reflection in the glass, px from the dot
    ghost_strength: float = 0.35  # brightness of the ghost relative to the dot

    def strength_at(self, frame_index: int) -> float:
        """Return the 0..1 strength of this flash in the given frame (0 when not lit)."""
        k = frame_index - self.frame
        if k < 0 or k >= self.frames:
            return 0.0
        strength = 1.0
        if k == 0:
            strength *= self.first_frame_strength
        if k == self.frames - 1:
            strength *= self.last_frame_strength
        return strength


@dataclass(frozen=True)
class SteadyLight:
    """A red light that stays on (a standby LED, a lamp reflection). Not a shot."""

    x: float
    y: float
    start_frame: int = 0
    frames: int | None = None  # None: stays on to the end
    radius: float = 2.5
    brightness: float = 180.0
    bleed: float = 0.2


@dataclass(frozen=True)
class Marker:
    """Something the app draws after a shot: a hit marker or a block of score text."""

    x: float  # camera px, centre
    y: float
    start_frame: int
    frames: int | None = None  # None: stays to the end
    width: float = 8.0  # camera px; a small square is a hit marker, a wide one is score text
    height: float = 8.0
    color_bgr: tuple[int, int, int] = (235, 235, 235)


TargetPath = Callable[[float], tuple[float, float]]
"""Frame time (in camera frames, may be fractional) -> target centre in screen pixels."""


@dataclass(frozen=True, eq=False)
class MovingTarget:
    """A target picture that moves across the synthetic screen.

    ``sprite`` is a BGR picture of the target as the camera sees it (already dimmed),
    black where there is no target; its light is added to the dark screen. ``path``
    gives the centre for a frame time; ``size`` is its width and height on the screen
    in screen pixels (None: one sprite pixel is one screen pixel).

    The camera model: the shutter is open for ``exposure`` of a frame, ending at the
    frame's time stamp; the display shows a new position ``refresh_per_frame`` times
    a camera frame (2 = a 60 Hz display and a 30 fps camera; 0 = continuous motion)
    and ``phase`` (0..1) is where in the display's cycle the camera frame ends. So a
    fast target is seen doubled or smeared along its way, and a jump that falls
    inside the shutter time shows both spots at part strength for one frame.
    ``fringe_px`` shifts the red channel sideways by that many camera pixels: the
    colour fringe a real lens and video compression leave on a sharp edge.
    """

    sprite: np.ndarray
    path: TargetPath
    size: tuple[float, float] | None = None
    exposure: float = 0.5
    refresh_per_frame: float = 2.0
    phase: float = 0.25
    fringe_px: float = 0.0

    def placements(self, frame_index: float) -> list[tuple[float, float, float]]:
        """Return ``(x, y, weight)`` for every place the target shows at in a frame.

        The weights add up to 1. The first entry is the newest position.
        """
        steps = 4 if self.exposure > 0 else 1
        found: dict[tuple[float, float], float] = {}
        for k in range(steps):
            t = float(frame_index) - self.exposure * (k + 0.5) / steps
            if self.refresh_per_frame > 0:
                r = self.refresh_per_frame
                t = (np.floor(t * r - self.phase) + self.phase) / r
            x, y = self.path(float(t))
            key = (float(x), float(y))
            found[key] = found.get(key, 0.0) + 1.0 / steps
        return [(x, y, w) for (x, y), w in found.items()]

    def position(self, frame_index: float) -> tuple[float, float]:
        """Return the newest position shown in a frame (screen pixels)."""
        x, y, _ = self.placements(frame_index)[0]
        return x, y


def sweep_path(
    x0: float, x1: float, y: float, speed: float, start_x: float | None = None
) -> TargetPath:
    """Side to side between ``x0`` and ``x1`` at height ``y``, turning at once at the ends.

    ``speed`` is in screen pixels per camera frame. The target starts at ``start_x``
    (default: the middle) moving right.
    """
    lo, hi = min(x0, x1), max(x0, x1)
    span = max(1e-9, hi - lo)
    begin = (lo + hi) / 2.0 if start_x is None else float(start_x)

    def path(t: float) -> tuple[float, float]:
        s = (begin - lo + speed * t) % (2.0 * span)
        return (lo + (s if s <= span else 2.0 * span - s), float(y))

    return path


def drift_path(
    bounds: tuple[float, float, float, float],
    speed: float,
    seed: int = 0,
    change_every: float = 45.0,
    start: tuple[float, float] | None = None,
) -> TargetPath:
    """Constant speed in a direction that changes every ``change_every`` frames.

    ``bounds`` is ``(x0, y0, x1, y1)`` for the centre; the target reflects off it.
    ``speed`` is in screen pixels per camera frame. The same seed gives the same path.
    """
    x0, y0, x1, y1 = (float(v) for v in bounds)
    sx, sy = start if start is not None else ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    legs: list[tuple[float, float]] = []  # unfolded position at the start of each leg
    angles: list[float] = []

    def angle(k: int) -> float:
        while len(angles) <= k:
            rng = np.random.default_rng([seed, len(angles)])
            angles.append(float(rng.uniform(0.0, 2.0 * np.pi)))
        return angles[k]

    def leg_start(k: int) -> tuple[float, float]:
        if not legs:
            legs.append((sx - x0, sy - y0))
        while len(legs) <= k:
            a = angle(len(legs) - 1)
            px, py = legs[-1]
            step = speed * change_every
            legs.append((px + step * np.cos(a), py + step * np.sin(a)))
        return legs[k]

    def fold(v: float, span: float) -> float:
        if span <= 0:
            return 0.0
        s = v % (2.0 * span)
        return s if s <= span else 2.0 * span - s

    def path(t: float) -> tuple[float, float]:
        t = max(0.0, float(t))
        k = int(t // change_every)
        px, py = leg_start(k)
        a = angle(k)
        d = speed * (t - k * change_every)
        return (
            x0 + fold(px + d * np.cos(a), x1 - x0),
            y0 + fold(py + d * np.sin(a), y1 - y0),
        )

    return path


def jump_path(spots: Sequence[tuple[float, float, float]]) -> TargetPath:
    """The target sits still and jumps: ``spots`` is ``(from_frame, x, y)``, in order.

    The first spot also holds before its frame. A jump is a step, nothing in between.
    """
    steps = sorted((float(f), float(x), float(y)) for f, x, y in spots)
    if not steps:
        raise ValueError("jump_path needs at least one spot")

    def path(t: float) -> tuple[float, float]:
        x, y = steps[0][1], steps[0][2]
        for f, sx, sy in steps:
            if t >= f:
                x, y = sx, sy
        return x, y

    return path


TARGET_SPRITES: tuple[str, ...] = ("bullseye", "silhouette", "plate")


def target_sprite(
    kind: str = "bullseye", size: tuple[int, int] = (200, 190), level: float = 170.0
) -> np.ndarray:
    """Draw a target picture for :class:`MovingTarget` (BGR uint8, black around it).

    ``level`` is how bright the camera sees paper white (0..255; the session aims
    for 150 to 190); the other colours are in proportion to it. Kinds: "bullseye"
    (near-white card, black centre, ring lines and a few number-sized marks),
    "silhouette" (cardboard brown, not grey: red is its strongest channel) and
    "plate" (a grey disc).
    """
    w, h = int(size[0]), int(size[1])
    k = float(level) / 238.0

    def col(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
        return (rgb[2] * k, rgb[1] * k, rgb[0] * k)

    big = 4  # drawn larger and reduced, so that edges are smooth
    img = np.zeros((h * big, w * big, 3), dtype=np.uint8)
    cx, cy = w * big // 2, h * big // 2
    if kind == "bullseye":
        paper, black = col((238, 238, 232)), col((16, 16, 16))
        img[:] = paper  # the card fills the sprite
        r1 = 0.455 * min(w, h) * big  # ring 1 of ten, as on the 550 x 520 mm card
        for n in range(1, 11):
            r = r1 * (11 - n) / 10.0
            if n == 7:
                cv2.circle(img, (cx, cy), int(r), black, -1, cv2.LINE_AA)
            else:
                ink = paper if n > 7 else black
                cv2.circle(img, (cx, cy), int(r), ink, max(1, big // 2), cv2.LINE_AA)
            if n < 9:  # a number-sized mark in each ring, left and right
                ink = paper if n >= 7 else black
                m = int(r - r1 / 20.0)
                s = max(big, int(r1 / 50.0))
                for side in (-1, 1):
                    corner = (cx + side * m - s, cy - 2 * s)
                    cv2.rectangle(img, corner, (cx + side * m + s, cy + 2 * s), ink, -1)
    elif kind == "silhouette":
        card, line = col((200, 176, 136)), col((150, 128, 92))
        u, v = w * big / 450.0, h * big / 750.0
        body = ((-75, 0), (75, 0), (225, 150), (225, 450), (75, 600), (75, 750), (-75, 750),
                (-75, 600), (-225, 450), (-225, 150))  # fmt: skip
        pts = np.array([[cx + x * u, h * big - y * v] for x, y in body], dtype=np.int32)
        cv2.fillPoly(img, [pts], card, cv2.LINE_AA)
        a_zone = ((-75, 270), (75, 270), (75, 550), (-75, 550))
        zone = np.array([[cx + x * u, h * big - y * v] for x, y in a_zone], dtype=np.int32)
        cv2.polylines(img, [zone], True, line, max(1, big // 2), cv2.LINE_AA)
    elif kind == "plate":
        radius = int(0.48 * min(w, h) * big)
        cv2.circle(img, (cx, cy), radius, col((205, 208, 212)), -1, cv2.LINE_AA)
    else:
        raise ValueError(f"kind must be one of {TARGET_SPRITES}, not {kind!r}")
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


@dataclass(frozen=True)
class Scenario:
    """A complete synthetic clip. Render it with :func:`frames` or :class:`SynthScene`."""

    size: tuple[int, int] = (640, 360)  # camera frame, width x height
    fps: float = 30.0
    n_frames: int = 60
    seed: int = 0
    quad: Quad | None = None  # screen corners in camera px; None: default_quad(size)
    homography: Sequence[Sequence[float]] | None = None  # screen px -> camera px, instead of quad
    screen_size: tuple[int, int] = SCREEN_SIZE  # screen px that the homography maps from
    background: str = "dark"  # "dark" or "white" target picture, "blank": a dark screen
    screen_image: np.ndarray | None = None  # BGR picture to show instead of the built-in target
    white_level: int = 200  # how bright the camera sees screen white (255 = clipped)
    room_level: int = 22  # brightness of the room around the screen
    noise_sigma: float = 2.5  # sensor noise, 0..255 scale
    drift_per_frame: float = 0.0  # slow change of screen brightness, e.g. 0.001 = 0.1 % a frame
    background_change_frame: int | None = None  # the screen switches to the other picture here
    flashes: tuple[Flash, ...] = ()
    steady_lights: tuple[SteadyLight, ...] = ()
    markers: tuple[Marker, ...] = ()
    target: MovingTarget | None = None  # a target that moves over the picture
    t0: float = 100.0  # time stamp of frame 0, seconds

    def time_of(self, frame_index: int) -> float:
        """Return the time stamp of a frame."""
        return self.t0 + frame_index / self.fps


def default_quad(size: tuple[int, int]) -> np.ndarray:
    """Return a plausible screen quad for a camera that sits back and to the left.

    The screen takes about half the frame width and its near (left) edge looks taller.
    """
    w, h = size
    return np.array(
        [[0.26 * w, 0.20 * h], [0.75 * w, 0.29 * h], [0.75 * w, 0.71 * h], [0.26 * w, 0.82 * h]],
        dtype=np.float32,
    )


def quad_homography(quad: Quad, screen_size: tuple[int, int] = SCREEN_SIZE) -> np.ndarray:
    """Return the 3x3 matrix that maps screen pixels to camera pixels for a quad."""
    sw, sh = screen_size
    src = np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], dtype=np.float32)
    dst = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    return cv2.getPerspectiveTransform(src, dst)


def scenario_homography(scenario: Scenario) -> np.ndarray:
    """Return the screen-to-camera homography of a scenario."""
    if scenario.homography is not None:
        return np.asarray(scenario.homography, dtype=np.float64).reshape(3, 3)
    quad = scenario.quad if scenario.quad is not None else default_quad(scenario.size)
    return quad_homography(quad, scenario.screen_size)


def scenario_quad(scenario: Scenario) -> np.ndarray:
    """Return the four screen corners of a scenario in camera pixels."""
    sw, sh = scenario.screen_size
    corners = np.array([[[0, 0], [sw, 0], [sw, sh], [0, sh]]], dtype=np.float64)
    return cv2.perspectiveTransform(corners, scenario_homography(scenario))[0]


def quad_mask(quad: Quad, size: tuple[int, int]) -> np.ndarray:
    """Return a uint8 mask (255 inside the quad) of a camera frame of ``size`` (w, h)."""
    w, h = size
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.round(np.asarray(quad, dtype=np.float64).reshape(4, 2)).astype(np.int32)
    cv2.fillConvexPoly(mask, pts, 255)
    return mask


def screen_mask(scenario: Scenario) -> np.ndarray:
    """Return the screen mask of a scenario, as the calibration would give it."""
    return quad_mask(scenario_quad(scenario), scenario.size)


def screen_to_cam(scenario: Scenario, x: float, y: float) -> tuple[float, float]:
    """Map a screen position (in ``scenario.screen_size`` pixels) to camera pixels."""
    pt = np.array([[[x, y]]], dtype=np.float64)
    out = cv2.perspectiveTransform(pt, scenario_homography(scenario))[0, 0]
    return float(out[0]), float(out[1])


def screen_point(scenario: Scenario, u: float, v: float) -> tuple[float, float]:
    """Map a relative screen position (u, v in 0..1 from the top-left) to camera pixels."""
    sw, sh = scenario.screen_size
    return screen_to_cam(scenario, u * sw, v * sh)


def target_image(
    background: str = "dark", white_level: int = 200, size: tuple[int, int] = SCREEN_SIZE
) -> np.ndarray:
    """Draw a simple ring target as the camera would see it on the screen (BGR uint8)."""
    w, h = size
    white = int(np.clip(white_level, 0, 255))
    dark = 28
    if background == "white":
        back, ink = white, dark
    elif background in ("dark", "blank"):
        back, ink = dark, white
    else:
        raise ValueError(f"background must be 'dark', 'white' or 'blank', not {background!r}")
    img = np.full((h, w, 3), back, dtype=np.uint8)
    if background == "blank":
        return img
    centre = (w // 2, h // 2)
    for i in range(1, 6):
        cv2.circle(img, centre, int(i * h * 0.085), (ink, ink, ink), 2, cv2.LINE_AA)
    cv2.circle(img, centre, int(h * 0.03), (ink, ink, ink), -1, cv2.LINE_AA)
    return img


def _add_spot(
    img: np.ndarray,
    x: float,
    y: float,
    radius: float,
    red: float,
    other: float,
) -> None:
    """Add a Gaussian spot of light to a float32 BGR image, in place."""
    h, w = img.shape[:2]
    reach = int(np.ceil(radius * 4.5)) + 1
    x0, x1 = max(0, int(np.floor(x)) - reach), min(w, int(np.floor(x)) + reach + 2)
    y0, y1 = max(0, int(np.floor(y)) - reach), min(h, int(np.floor(y)) + reach + 2)
    if x0 >= x1 or y0 >= y1:
        return
    xs = np.arange(x0, x1, dtype=np.float32) - np.float32(x)
    ys = np.arange(y0, y1, dtype=np.float32) - np.float32(y)
    g = np.exp(-(ys[:, None] ** 2 + xs[None, :] ** 2) / np.float32(2.0 * radius * radius))
    roi = img[y0:y1, x0:x1]
    roi[:, :, 0] += other * g
    roi[:, :, 1] += other * g
    roi[:, :, 2] += red * g


class SynthScene:
    """Renders the frames of a :class:`Scenario`. ``render(i)`` depends only on ``i``."""

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.mask = screen_mask(scenario)
        self._screen_images: dict[bool, np.ndarray] = {}
        self._bases: dict[bool, np.ndarray] = {}
        self._room = self._make_room()
        self._mask_f = (self.mask.astype(np.float32) / 255.0)[:, :, None]
        self._sprite: np.ndarray | None = None  # float32, reduced to about camera size
        self._sprite_size: tuple[float, float] = (0.0, 0.0)  # on the screen, screen px
        self.target_gain = 1.0  # exposure gain applied to the target's light
        if scenario.target is not None:
            self.set_target(scenario.target.sprite, scenario.target.size)

    def _make_room(self) -> np.ndarray:
        w, h = self.scenario.size
        level = float(self.scenario.room_level)
        ramp = np.linspace(0.8, 1.2, w, dtype=np.float32)[None, :, None]
        return np.full((h, w, 3), level, dtype=np.float32) * ramp

    def set_screen_image(self, image_bgr: np.ndarray) -> None:
        """Show a different picture on the synthetic screen from now on (fake mode)."""
        self.scenario = replace(self.scenario, screen_image=image_bgr)
        self._screen_images.clear()
        self._bases.clear()

    def set_target(
        self, sprite_bgr: np.ndarray | None, size: tuple[float, float] | None = None
    ) -> None:
        """Use a target picture (or none) for the moving target. See :class:`MovingTarget`.

        A sprite much finer than the camera can see (the app's target layer on a
        3840 px screen) is reduced once, here, so that each frame stays cheap.
        """
        if sprite_bgr is None:
            self._sprite = None
            return
        sprite = np.asarray(sprite_bgr)
        if sprite.ndim != 3 or sprite.shape[2] != 3:
            raise ValueError("the target sprite must be a BGR picture (height x width x 3)")
        sh, sw = sprite.shape[:2]
        w, h = (float(sw), float(sh)) if size is None else (float(size[0]), float(size[1]))
        self._sprite_size = (w, h)
        # How many camera pixels the target is wide and high, at the screen centre.
        sc = self.scenario
        cam = self.target_quad(sc.screen_size[0] / 2.0, sc.screen_size[1] / 2.0)
        cam_w = float(max(np.hypot(*(cam[1] - cam[0])), np.hypot(*(cam[2] - cam[3]))))
        cam_h = float(max(np.hypot(*(cam[3] - cam[0])), np.hypot(*(cam[2] - cam[1]))))
        new_w, new_h = max(2, int(np.ceil(cam_w))), max(2, int(np.ceil(cam_h)))
        if sw > 1.5 * new_w or sh > 1.5 * new_h:
            small = (min(sw, new_w), min(sh, new_h))
            sprite = cv2.resize(sprite, small, interpolation=cv2.INTER_AREA)
        self._sprite = sprite.astype(np.float32)

    def target_quad(self, x: float, y: float) -> np.ndarray:
        """Return the target's four corners (camera px) with its centre at screen x, y."""
        w, h = self._sprite_size
        box = np.array(
            [[[x - w / 2, y - h / 2], [x + w / 2, y - h / 2],
              [x + w / 2, y + h / 2], [x - w / 2, y + h / 2]]],
            dtype=np.float64,
        )  # fmt: skip
        return cv2.perspectiveTransform(box, scenario_homography(self.scenario))[0]

    def _draw_target(
        self, img: np.ndarray, places: Sequence[tuple[float, float, float]], fringe_px: float
    ) -> None:
        """Add the target's light to a float32 frame, once for each ``(x, y, weight)``."""
        sprite = self._sprite
        if sprite is None:
            return
        sh, sw = sprite.shape[:2]
        w, h = self._sprite_size
        fh, fw = img.shape[:2]
        hom = scenario_homography(self.scenario)
        for x, y, weight in places:
            quad = self.target_quad(x, y)
            x0, y0 = int(np.floor(quad[:, 0].min())) - 2, int(np.floor(quad[:, 1].min())) - 2
            x1, y1 = int(np.ceil(quad[:, 0].max())) + 3, int(np.ceil(quad[:, 1].max())) + 3
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(fw, x1), min(fh, y1)
            if x0 >= x1 or y0 >= y1:
                continue
            to_screen = np.array(
                [[w / sw, 0.0, x - w / 2.0], [0.0, h / sh, y - h / 2.0], [0.0, 0.0, 1.0]]
            )
            shift = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
            layer = cv2.warpPerspective(
                sprite, shift @ hom @ to_screen, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR
            )
            if fringe_px:
                move = np.array([[1.0, 0.0, float(fringe_px)], [0.0, 1.0, 0.0]])
                layer[:, :, 2] = cv2.warpAffine(
                    np.ascontiguousarray(layer[:, :, 2]),
                    move,
                    (x1 - x0, y1 - y0),
                    flags=cv2.INTER_LINEAR,
                )
            roi = img[y0:y1, x0:x1]
            roi += layer * (np.float32(weight * self.target_gain) * self._mask_f[y0:y1, x0:x1])

    def _screen_picture(self, changed: bool) -> np.ndarray:
        if changed not in self._screen_images:
            sc = self.scenario
            other = "white" if sc.background == "dark" else "dark"
            if changed:
                img = target_image(other, sc.white_level, sc.screen_size)
            elif sc.screen_image is not None:
                img = cv2.resize(sc.screen_image, sc.screen_size, interpolation=cv2.INTER_AREA)
            else:
                img = target_image(sc.background, sc.white_level, sc.screen_size)
            self._screen_images[changed] = img
        return self._screen_images[changed]

    def _base(self, changed: bool) -> np.ndarray:
        """Room plus warped screen picture, float32, before drift, lights and noise."""
        if changed not in self._bases:
            sc = self.scenario
            warped = cv2.warpPerspective(
                self._screen_picture(changed),
                scenario_homography(sc),
                sc.size,
                flags=cv2.INTER_LINEAR,
            ).astype(np.float32)
            self._bases[changed] = self._room * (1.0 - self._mask_f) + warped * self._mask_f
        return self._bases[changed]

    def render(
        self,
        frame_index: int,
        extra_flashes: Sequence[Flash] = (),
        target_at: Sequence[tuple[float, float]] | None = None,
    ) -> np.ndarray:
        """Return frame ``frame_index`` as a BGR uint8 image.

        ``target_at`` (screen px) shows the target of :meth:`set_target` at these
        places with equal weight, instead of where the scenario's path puts it.
        """
        sc = self.scenario
        changed = (
            sc.background_change_frame is not None and frame_index >= sc.background_change_frame
        )
        img = self._base(changed).copy()
        if sc.drift_per_frame:
            gain = 1.0 + sc.drift_per_frame * frame_index
            img = img * (1.0 + (gain - 1.0) * self._mask_f)
        if self._sprite is not None:
            if target_at is not None:
                places = [(x, y, 1.0 / len(target_at)) for x, y in target_at]
                self._draw_target(img, places, 0.0)
            elif sc.target is not None:
                self._draw_target(img, sc.target.placements(frame_index), sc.target.fringe_px)
        for m in sc.markers:
            if frame_index < m.start_frame:
                continue
            if m.frames is not None and frame_index >= m.start_frame + m.frames:
                continue
            x0, x1 = int(round(m.x - m.width / 2)), int(round(m.x + m.width / 2))
            y0, y1 = int(round(m.y - m.height / 2)), int(round(m.y + m.height / 2))
            img[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)] = m.color_bgr
        for light in sc.steady_lights:
            if frame_index < light.start_frame:
                continue
            if light.frames is not None and frame_index >= light.start_frame + light.frames:
                continue
            other = light.brightness * light.bleed
            _add_spot(img, light.x, light.y, light.radius, light.brightness, other)
        for f in (*sc.flashes, *extra_flashes):
            s = f.strength_at(frame_index)
            if s <= 0.0:
                continue
            if f.saturated:
                # Far more light than the sensor can hold: every channel clips in the
                # core (white) and only the skirt of the spot still looks red.
                red = max(f.brightness, 255.0) * 4.0 * s
                other = red * 0.5
            else:
                red = f.brightness * s
                other = red * f.bleed
            _add_spot(img, f.x, f.y, f.radius, red, other)
            if f.ghost_offset is not None:
                gx, gy = f.x + f.ghost_offset[0], f.y + f.ghost_offset[1]
                _add_spot(
                    img, gx, gy, f.radius * 1.2, red * f.ghost_strength, other * f.ghost_strength
                )
        if sc.noise_sigma > 0:
            rng = np.random.default_rng([sc.seed, frame_index])
            noise = rng.standard_normal(img.shape, dtype=np.float32)
            img += noise * np.float32(sc.noise_sigma)
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def frames(scenario: Scenario) -> Iterator[tuple[np.ndarray, float]]:
    """Yield ``(frame_bgr, t)`` for every frame of a scenario."""
    scene = SynthScene(scenario)
    for i in range(scenario.n_frames):
        yield scene.render(i), scenario.time_of(i)


AE_TARGET_LEVEL = 200.0
"""Modelled auto exposure brings the mean of the screen picture to this (0..255)."""
AE_GAIN_RANGE = (0.5, 4.0)


class SynthCamera:
    """A synthetic camera with the same ``read`` / ``close`` / ``size`` as a real one.

    It plays the scenario and then keeps going with the plain background, so the
    app's fake mode can run for as long as it likes and call :meth:`fire` (camera
    pixels) or :meth:`fire_screen` (screen pixels) to make a flash on the next frame.

    ``realtime=True`` paces ``read`` at the scenario's frame rate and stamps frames
    with ``time.monotonic()``; otherwise frames come as fast as they are asked for
    and the stamps are ``t0 + i / fps``. ``max_frames`` makes ``read`` report the
    end of the clip (``ok`` false) after that many frames.
    """

    def __init__(
        self,
        scenario: Scenario | None = None,
        realtime: bool = False,
        max_frames: int | None = None,
        auto_exposure: bool = False,
    ) -> None:
        """``auto_exposure`` turns on a simple model of a webcam's exposure.

        It acts on pictures given with :meth:`set_screen_image`: on "auto" the
        gain follows the picture (a dark picture is brightened until its lit
        parts clip, a light one is brought to about 200); "locked" keeps the
        gain of that moment. Off by default: the picture is shown as given.
        """
        self.auto_exposure = auto_exposure
        self.exposure_mode = "auto"
        self.exposure_gain = 1.0
        self._raw_image: np.ndarray | None = None
        self.scenario = scenario if scenario is not None else Scenario(size=(1280, 720))
        self.scene = SynthScene(self.scenario)
        self.size: tuple[int, int] = tuple(self.scenario.size)  # type: ignore[assignment]
        self.realtime = realtime
        self.max_frames = max_frames
        self._index = 0
        self._fired: list[Flash] = []
        self._next_due: float | None = None
        self._closed = False
        self._raw_target: np.ndarray | None = None
        self._target_area = 0.0  # share of the screen the target covers
        self._target_pos: tuple[float, float] | None = None
        self._moves: list[tuple[float, float]] = []  # places given since the last frame

    @property
    def mask(self) -> np.ndarray:
        """The screen mask of the synthetic view."""
        return self.scene.mask

    def fire(self, cam_x: float, cam_y: float, **flash_fields: object) -> None:
        """Flash at a camera position, starting with the next frame that is read."""
        flash = Flash(frame=self._index, x=cam_x, y=cam_y, **flash_fields)  # type: ignore[arg-type]
        self._fired.append(flash)

    def fire_screen(self, screen_x: float, screen_y: float, **flash_fields: object) -> None:
        """Flash at a screen position given in ``scenario.screen_size`` pixels."""
        cx, cy = screen_to_cam(self.scenario, screen_x, screen_y)
        self.fire(cx, cy, **flash_fields)

    def set_screen_image(self, image_bgr: np.ndarray) -> None:
        """Change the picture on the synthetic screen (seen as a background change).

        This redraws the whole screen picture (several milliseconds) and the
        detector sees a new picture. For a target that moves, give the picture
        without the target here once (a black field) and use :meth:`set_target`
        and :meth:`move_target`.
        """
        self._raw_image = image_bgr
        self._apply_exposure()

    def set_target(
        self, sprite_bgr: np.ndarray | None, size: tuple[float, float] | None = None
    ) -> None:
        """Give the picture of a target that moves (None: no moving target).

        ``sprite_bgr`` is the target alone, black around it (the app's target
        layer as a BGR picture); ``size`` is its width and height on the screen
        in screen pixels (None: one sprite pixel is one screen pixel). Call it
        once, and again only when the picture itself changes (brightness, target).
        The target shows from the first :meth:`move_target` on.
        """
        self._raw_target = sprite_bgr
        self._target_area = 0.0
        if sprite_bgr is None:
            self._target_pos = None
            self._moves = []
        else:
            h, w = sprite_bgr.shape[:2]
            tw, th = (float(w), float(h)) if size is None else size
            sw, sh = self.scenario.screen_size
            self._target_area = min(1.0, tw * th / max(1.0, float(sw * sh)))
        self.scene.set_target(sprite_bgr, size)
        self._apply_exposure()

    def move_target(self, x: float, y: float) -> None:
        """Put the centre of the target at a screen position (screen pixels).

        Cheap: call it for every frame the app draws. The next camera frame shows
        the target at every place given since the previous camera frame (at most
        the last four), each at part strength: the doubled or smeared picture a
        30 fps camera has of a 60 Hz display. With no new call the target stays.
        A frame stamped ``t`` therefore shows the target where the app last put it
        before ``t``: a fake camera adds no delay of its own to the picture.
        """
        self._target_pos = (float(x), float(y))
        self._moves.append(self._target_pos)
        del self._moves[:-4]

    def _apply_exposure(self) -> None:
        image = self._raw_image
        if self.auto_exposure and self.exposure_mode == "auto":
            mean = 0.0 if image is None else float(image.mean())
            if self._raw_target is not None:
                mean += float(self._raw_target.mean()) * self._target_area
            if image is not None or self._raw_target is not None:
                gain = AE_TARGET_LEVEL / max(1.0, mean)
                self.exposure_gain = float(np.clip(gain, *AE_GAIN_RANGE))
        self.scene.target_gain = self.exposure_gain if self.auto_exposure else 1.0
        if image is None:
            return
        if self.auto_exposure:
            image = np.clip(image.astype(np.float32) * self.exposure_gain, 0, 255).astype(np.uint8)
        self.scene.set_screen_image(image)
        self.scenario = self.scene.scenario

    def set_controls(self, controls: object) -> dict[str, str]:
        """Lock or free the modelled exposure (same call as a real camera's).

        Without ``auto_exposure`` every setting is reported "unsupported".
        """
        result: dict[str, str] = {}
        for name, value in controls.items():  # type: ignore[attr-defined]
            if not self.auto_exposure or name == "white_balance":
                result[name] = "unsupported"
                continue
            result[name] = value
            if name == "exposure" and value != self.exposure_mode:
                self.exposure_mode = value
                self._apply_exposure()
        return result

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Return ``(ok, frame_bgr, t)`` like a real camera."""
        if self._closed or (self.max_frames is not None and self._index >= self.max_frames):
            return False, None, time.monotonic() if self.realtime else self._stamp()
        if self.realtime:
            now = time.monotonic()
            if self._next_due is None:
                self._next_due = now
            if now < self._next_due:
                time.sleep(self._next_due - now)
            self._next_due = max(self._next_due, time.monotonic() - 0.5) + 1.0 / self.scenario.fps
            t = time.monotonic()
        else:
            t = self._stamp()
        if self._target_pos is not None:
            places = self._moves or [self._target_pos]
            frame = self.scene.render(self._index, self._fired, target_at=places)
            self._moves = []
        else:
            frame = self.scene.render(self._index, self._fired)
        self._index += 1
        self._fired = [f for f in self._fired if f.frame + f.frames > self._index]
        return True, frame, t

    def _stamp(self) -> float:
        return self.scenario.time_of(self._index)

    def close(self) -> None:
        """Stop the camera; later reads report failure."""
        self._closed = True


@dataclass(frozen=True)
class NamedScenario:
    """A ready-made scenario with what the detector should make of it."""

    name: str
    description: str
    scenario: Scenario
    expected_shots: int
    params: dict[str, float] = field(default_factory=dict)  # DetectParams overrides, if any


def named_scenarios(size: tuple[int, int] = (1280, 720), seed: int = 1) -> dict[str, NamedScenario]:
    """Return the built-in scenarios used by ``dryfire.tools.replay synth:<name>``."""
    base = Scenario(size=size, seed=seed, n_frames=60)
    k = size[0] / 640.0  # scale spot sizes with the frame
    r = 2.5 * k

    def at(u: float, v: float) -> tuple[float, float]:
        return screen_point(base, u, v)

    x, y = at(0.5, 0.5)
    x2, y2 = at(0.3, 0.6)
    # A bullseye card 300 x 284 screen px, drawn at about the size the camera sees it.
    card = target_sprite("bullseye", (max(8, round(102 * k)), max(8, round(97 * k))))
    ten = tuple(
        Flash(frame=10 + 12 * i, x=at(0.2 + 0.06 * i, 0.3 + 0.04 * i)[0],
              y=at(0.2 + 0.06 * i, 0.3 + 0.04 * i)[1], frames=2, radius=r)
        for i in range(10)
    )  # fmt: skip
    out = [
        NamedScenario(
            "single", "one 2-frame flash", replace(base, flashes=(Flash(20, x, y, radius=r),)), 1
        ),
        NamedScenario(
            "one-frame",
            "a flash that is in one frame only, at 40 % strength",
            replace(
                base, flashes=(Flash(20, x, y, frames=1, first_frame_strength=0.4, radius=r),)
            ),
            1,
        ),
        NamedScenario(
            "long",
            "a 150 ms flash (5 frames, partial first and last)",
            replace(
                base,
                flashes=(
                    Flash(20, x, y, frames=5, first_frame_strength=0.5,
                          last_frame_strength=0.5, radius=r),
                ),
            ),
            1,
        ),  # fmt: skip
        NamedScenario("ten", "ten shots 0.4 s apart", replace(base, n_frames=140, flashes=ten), 10),
        NamedScenario(
            "white",
            "white target background, three shots",
            replace(
                base,
                background="white",
                n_frames=80,
                flashes=(
                    Flash(15, x, y, radius=r),
                    Flash(35, x2, y2, radius=r),
                    Flash(55, x2 + 30 * k, y2 - 20 * k, radius=r, saturated=True),
                ),
            ),
            3,
        ),
        NamedScenario(
            "ghost",
            "flash with a weaker reflection 14 px away",
            replace(
                base,
                flashes=(Flash(20, x, y, frames=3, radius=r, ghost_offset=(14 * k, 6 * k)),),
            ),
            1,
        ),
        NamedScenario(
            "saturated",
            "flash that clips the sensor: white core, red halo",
            replace(base, flashes=(Flash(20, x, y, frames=3, radius=r, saturated=True),)),
            1,
        ),
        NamedScenario(
            "dim",
            "a weak flash: found only at high sensitivity",
            replace(base, flashes=(Flash(20, x, y, radius=r, brightness=32.0),)),
            0,
        ),
        NamedScenario(
            "steady", "a red light that stays on", replace(base, steady_lights=(
                SteadyLight(x2, y2, start_frame=15, radius=r),)), 0
        ),  # fmt: skip
        NamedScenario(
            "bgchange",
            "the screen switches from the dark to the white target, then one shot",
            replace(base, n_frames=80, background_change_frame=20,
                    flashes=(Flash(55, x, y, radius=r),)),
            1,
        ),  # fmt: skip
        NamedScenario(
            "drift", "screen brightness creeps up 0.1 % a frame", replace(
                base, background="white", white_level=150, n_frames=150, drift_per_frame=0.001), 0
        ),  # fmt: skip
        NamedScenario("noise", "nothing but sensor noise", replace(base, noise_sigma=4.0), 0),
        NamedScenario(
            "moving",
            "a target sweeping side to side: a shot on the black, on its way and below it",
            replace(
                base,
                background="blank",
                n_frames=120,
                target=MovingTarget(card, sweep_path(170, 790, 270, speed=14.0), size=(300, 284)),
                flashes=(
                    Flash(30, *at(0.5, 0.06), radius=r),
                    Flash(60, *at(0.3, 0.5), radius=r),
                    Flash(95, *at(0.75, 0.92), frames=3, radius=r),
                ),
            ),
            3,
        ),
        NamedScenario(
            "jump",
            "a target that jumps twice: a shot as it jumps, one on it, one where it was",
            replace(
                base,
                background="blank",
                n_frames=120,
                target=MovingTarget(
                    card, jump_path([(0, 250, 270), (40, 710, 270), (80, 250, 270)]), (300, 284)
                ),
                flashes=(
                    Flash(40, *at(0.5, 0.06), radius=r),
                    Flash(60, *at(0.85, 0.3), radius=r),
                    Flash(82, *at(0.85, 0.3), radius=r),
                ),
            ),
            3,
        ),
        NamedScenario(
            "markers",
            "a shot, then the app draws a hit marker and score text",
            replace(
                base,
                n_frames=90,
                flashes=(Flash(15, x, y, radius=r), Flash(60, x2, y2, radius=r)),
                markers=(
                    Marker(x, y, start_frame=20, width=8 * k, height=8 * k),
                    Marker(x2, y - 60 * k, start_frame=20, width=90 * k, height=16 * k),
                ),
            ),
            2,
        ),
    ]
    return {ns.name: ns for ns in out}
