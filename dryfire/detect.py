"""Laser flash detection: find the short red dot of a training cartridge on a lit screen.

How it works, frame by frame
----------------------------
1. Only the bounding box of the screen mask is looked at (all of the frame with no mask).
2. A per-pixel **background model** follows the picture slowly. The **rise** of each
   pixel over that model is taken, the red channel of the rise is smoothed a little
   (3x3) and every pixel whose red rise is over the brightness threshold is "hot".
   The background is frozen under hot pixels, so a flash never fades into it.
3. **The picture changing is not a shot.** A hot pixel that rose in every channel, in
   the colour of the picture itself, is the target moving or jumping, or something the
   app drew: it is taken into the background at once, pixel by pixel, and is never
   part of a blob. "In the colour of the picture" means red under
   max(red margin, 1.15 x the picture's own tint) times the stronger of green and
   blue, looked up one pixel around; the tint is measured on the lit picture, so the
   cardboard silhouette (red is its strongest channel) is covered. A pixel the sensor
   clipped is left to the dot. Pixels that got darker are taken over before the rise
   is measured. So a target that moves at any speed, or jumps, costs no blind frames
   and a flash on it, at its edge or beside it is still found. This needs the colour
   test: with ``red_dominance`` 0 it is off and a moving target is seen as before.
   If more than 2 % of the screen is hot and is not the picture's colour, or more than
   half of the screen changed at all (a new picture, the camera's exposure jumping),
   it is a **whole-screen change**: nothing is reported and the background is learnt
   again at once (three frames in which a shot would be lost).
4. Hot pixels are grouped into blobs. A blob bigger than ``max_area_px`` is not a shot
   and is taken into the background straight away. Every other blob is followed from
   frame to frame as a **track**.
5. A track that stays lit for more than ``max_flash_frames`` is a steady light or
   something the app drew: rejected, and taken into the background.
6. When a flash has gone dark again it is judged: big enough, red enough (measured on
   the rise, and ignoring pixels the sensor clipped, so a white core with a red halo
   passes), and not inside ``refractory_s`` of the previous shot. Flashes that were lit
   at the same time compete: the strongest is the shot and the others (the reflection
   in the glass) are dropped as ghosts.

So there is exactly one :class:`~dryfire.types.Detection` per trigger pull, and it is
reported on **the first frame after the flash has ended** (one frame, 33 ms, after a
short flash; about six frames after a 150 ms one). Its ``t`` is the time stamp of the
first frame that showed the flash, so shot timing is not delayed by this. Its position
is the brightness-weighted centroid in the **first frame in which the flash reached
half of its peak strength**: the earliest good look at the dot, before the muzzle has
moved during a long flash. ``strength`` and ``area`` come from the brightest frame.

Sensitivity
-----------
``DetectParams.sensitivity`` (0..1) is the one knob. 0.5 uses the detailed fields
exactly as they are set. See :func:`effective_thresholds` for the mapping:

==============  =======================  =====================  ===================
sensitivity     brightness threshold     red margin             noise guard
==============  =======================  =====================  ===================
0.0 (least)     2 x min_brightness_jump  1.5 x (red_dominance   7.0 x noise
                                         - 1) above 1
0.5 (neutral)   1 x min_brightness_jump  red_dominance as set   5.5 x noise
1.0 (most)      0.5 x                    0.5 x (red_dominance   4.0 x noise
                min_brightness_jump      - 1) above 1
==============  =======================  =====================  ===================

The noise guard keeps a high sensitivity from firing on sensor noise: the threshold
actually used never drops below that many times the measured noise of the picture.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from dryfire.types import Detection, DetectParams

# Reasons a candidate can be turned down (keys of ``ShotDetector.counters["rejects"]``).
REJECT_REASONS: tuple[str, ...] = (
    "too_small",  # fewer hot pixels than min_area_px
    "too_big",  # more hot pixels than max_area_px
    "not_red",  # the rise is not red enough (red_dominance)
    "too_long",  # lit for more than max_flash_frames
    "ghost",  # a stronger flash was lit at the same time
    "refractory",  # too soon after the previous shot
    "global_change",  # the whole screen changed while it was lit
)


_LEARNING = "learning the background"


@dataclass(frozen=True)
class Thresholds:
    """The thresholds in force after ``sensitivity`` has been applied."""

    brightness_jump: float  # red rise a pixel needs, 0..255
    red_dominance: float  # rise of red / rise of the stronger of green and blue; 0 = off
    noise_k: float  # the threshold never drops below noise_k x measured noise
    min_area_px: int
    max_area_px: int
    refractory_s: float
    max_flash_frames: int


def effective_thresholds(params: DetectParams) -> Thresholds:
    """Map ``sensitivity`` onto the thresholds (the table in the module docstring).

    ``sensitivity`` 0.5 leaves the detailed fields as they are; 0 doubles the
    brightness threshold and widens the red margin by half; 1 halves both. Area,
    refractory time and the longest flash are never touched by ``sensitivity``.
    """
    s = min(1.0, max(0.0, float(params.sensitivity)))
    jump = float(params.min_brightness_jump) * 2.0 ** (1.0 - 2.0 * s)
    jump = min(250.0, max(3.0, jump))
    red = float(params.red_dominance)
    if red > 0:
        red = max(1.0, 1.0 + (red - 1.0) * (1.5 - s))
    else:
        red = 0.0
    return Thresholds(
        brightness_jump=jump,
        red_dominance=red,
        noise_k=7.0 - 3.0 * s,
        min_area_px=max(1, int(params.min_area_px)),
        max_area_px=max(1, int(params.max_area_px)),
        refractory_s=max(0.0, float(params.refractory_s)),
        max_flash_frames=max(1, int(params.max_flash_frames)),
    )


@dataclass(frozen=True)
class Candidate:
    """One flash the detector looked at, kept for the tuning screen."""

    t: float  # time stamp of its first frame
    cam_x: float
    cam_y: float
    area: float  # hot pixels in the brightest frame, camera px
    peak: float  # highest (smoothed) red rise, 0..255
    red_ratio: float  # rise of red / rise of the stronger other channel (0 if not measurable)
    saturated_px: int  # pixels the sensor clipped
    frames: int  # how many frames it was lit
    accepted: bool
    reason: str  # "shot" or one of REJECT_REASONS

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict."""
        return asdict(self)


@dataclass
class _Blob:
    """One hot blob in one frame. Positions in processing pixels of the cropped image."""

    x: float
    y: float
    area: int
    peak: float
    red_ratio: float
    saturated_px: int
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in the cropped image
    energy: float = 0.0  # red rise summed over the blob; a clipped pixel counts as 255
    on_step: bool = False  # the picture changed under it (a target's edge): position less sure


@dataclass
class _Track:
    first_t: float
    first_index: int
    last_index: int
    blobs: list[_Blob] = field(default_factory=list)

    @property
    def frames(self) -> int:
        return len(self.blobs)

    @property
    def best(self) -> _Blob:
        return max(self.blobs, key=lambda b: b.energy)

    @property
    def located(self) -> _Blob:
        """The first look that reached half of the peak: where the shot is placed.

        Once the picture has changed under the dot (the edge of a moving target
        reached it) the later looks are less sure: only the looks up to that
        moment are used.
        """
        first_step = next((i for i, b in enumerate(self.blobs) if b.on_step), None)
        clean = self.blobs if first_step is None else self.blobs[: first_step + 1]
        half = 0.5 * max(b.energy for b in clean)
        for b in clean:
            if b.energy >= half:
                return b
        return clean[0]


def _new_counters() -> dict[str, Any]:
    return {
        "frames": 0,
        "candidates": 0,
        "detections": 0,
        "global_changes": 0,
        "rejects": dict.fromkeys(REJECT_REASONS, 0),
    }


class ShotDetector:
    """Turns camera frames into at most one :class:`Detection` per laser flash.

    Call :meth:`process` with every camera frame, in order. ``mask`` is a uint8
    image the size of the camera frame, non-zero on the screen (from
    ``Calibration.screen_mask``); anything outside it is ignored.

    Extra options, all with safe defaults:

    ``scale``
        Process at reduced resolution (for example 0.5) if a frame takes too long.
        Positions and areas are still reported in full camera pixels.
    ``history``
        How many past candidates to keep in :attr:`candidates`.
    ``learn_rate``
        Share of each new frame that goes into the background model (0.05 = it
        follows a slow change in about 20 frames).
    ``max_changed_fraction``
        If more than this share of the screen is hot at once, it is a whole-screen
        change, not a shot.
    ``warmup_frames``
        Frames used to learn the background before anything can be detected.
    ``scene_margin``
        A rise is "the picture changing" while its red is under this many times the
        picture's own tint (and under the red margin) against green and blue.
    ``max_scene_fraction``
        If more than this share of the screen changes in the picture's own colour
        at once, it is a whole-screen change. A target that jumps stays under it.

    ``scene_px`` (pixels of the last frame taken as the picture changing) and
    ``scene_tint`` (red against green and blue in the lit picture, 1.0 = grey) can
    be read for the tuning screen.
    """

    def __init__(
        self,
        params: DetectParams,
        mask: np.ndarray | None = None,
        *,
        scale: float = 1.0,
        history: int = 20,
        learn_rate: float = 0.05,
        max_changed_fraction: float = 0.02,
        warmup_frames: int = 5,
        scene_margin: float = 1.15,
        max_scene_fraction: float = 0.5,
        rim_core_px: int = 1,
        rim_seed: float = 1.08,
    ) -> None:
        if not 0.1 <= scale <= 1.0:
            raise ValueError("scale must be between 0.1 and 1.0")
        self.scale = float(scale)
        self.learn_rate = float(learn_rate)
        self.max_changed_fraction = float(max_changed_fraction)
        self.warmup_frames = int(warmup_frames)
        self.scene_margin = float(scene_margin)
        self.max_scene_fraction = float(max_scene_fraction)
        self.rim_core_px = int(rim_core_px)
        self.rim_seed = float(rim_seed)
        self.scene_px: int = 0  # pixels of the last frame taken as the picture changing
        self.scene_tint: float = 1.0  # red against green and blue in the lit picture
        self.candidates: deque[Candidate] = deque(maxlen=max(1, history))
        self.counters: dict[str, Any] = _new_counters()
        self.last_ms: float = 0.0  # time the last process() call took
        self.mean_ms: float = 0.0  # running average
        self.noise_level: float = 0.0  # measured noise of the smoothed rise image
        self.threshold_in_use: float = 0.0  # brightness threshold after the noise guard
        self._params = params
        self._thr = effective_thresholds(params)
        self._mask_full = self._clean_mask(mask)
        self._last_shot_t: float | None = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._kernel3 = np.ones((3, 3), dtype=np.uint8)
        self._kernel9 = np.ones((9, 9), dtype=np.uint8)
        self._reset_model()

    # ------------------------------------------------------------------ settings

    @property
    def params(self) -> DetectParams:
        """The parameters in use."""
        return self._params

    @property
    def thresholds(self) -> Thresholds:
        """The thresholds after ``sensitivity`` has been applied."""
        return self._thr

    @property
    def blobs_in_view(self) -> int:
        """How many hot blobs the last frame had (0 when the picture is quiet)."""
        return len(self._dbg_blobs)

    def set_params(self, params: DetectParams) -> None:
        """Use new parameters from the next frame on. The background model is kept."""
        self._params = params
        self._thr = effective_thresholds(params)

    def set_mask(self, mask: np.ndarray | None) -> None:
        """Use a new screen mask (or none). The background is learnt again."""
        self._mask_full = self._clean_mask(mask)
        self._reset_model()

    def reset(self) -> None:
        """Forget the background, any flash in progress, the counters and the history."""
        self._reset_model()
        self._last_shot_t = None
        self.candidates.clear()
        self.counters = _new_counters()

    def reset_counters(self) -> None:
        """Zero the counters and the candidate history only."""
        self.candidates.clear()
        self.counters = _new_counters()

    @staticmethod
    def _clean_mask(mask: np.ndarray | None) -> np.ndarray | None:
        if mask is None:
            return None
        m = np.asarray(mask)
        if m.ndim == 3:
            m = m[:, :, 0]
        return np.ascontiguousarray((m > 0).astype(np.uint8) * 255)

    def _reset_model(self) -> None:
        self._frame_shape: tuple[int, int] | None = None
        self._crop: tuple[int, int, int, int] = (0, 0, 0, 0)  # x0, y0, x1, y1 in the frame
        self._mask: np.ndarray | None = None  # mask of the processed (cropped, scaled) image
        self._mask_area = 0
        self._outline: list[np.ndarray] = []
        self._bg: np.ndarray | None = None  # float32 background model
        self._bg_u8: np.ndarray | None = None
        self._index = 0  # frames since the model was started
        self._relearn = 0  # frames left in which the background is simply copied
        self._tracks: list[_Track] = []
        self._pending: list[_Track] = []
        self._noise_ema: float | None = None
        self._active: np.ndarray | None = None  # coarse map: the picture changed here last frame
        self._tint_index: int | None = None  # frame the picture's tint was last measured in
        self._dbg_frame: np.ndarray | None = None
        self._dbg_rise: np.ndarray | None = None
        self._dbg_blobs: list[tuple[_Blob, str]] = []
        self._dbg_note = _LEARNING

    # ------------------------------------------------------------------ geometry

    def _setup_geometry(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        self._frame_shape = (h, w)
        mask = self._mask_full
        if mask is not None and mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        if mask is not None and cv2.countNonZero(mask) > 0:
            x, y, bw, bh = cv2.boundingRect(mask)
            self._crop = (x, y, x + bw, y + bh)
            small = mask[y : y + bh, x : x + bw]
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            self._outline = list(contours)
        else:
            self._crop = (0, 0, w, h)
            small = None
            self._outline = []
            if mask is not None:  # an empty mask: nothing can be detected
                small = np.zeros((h, w), dtype=np.uint8)
        if small is not None and self.scale != 1.0:
            small = cv2.resize(small, self._scaled_size(small), interpolation=cv2.INTER_NEAREST)
        self._mask = None if small is None else np.ascontiguousarray(small)
        if self._mask is not None:
            self._mask_area = int(cv2.countNonZero(self._mask))
        else:
            cw, ch = self._scaled_size(frame[self._crop[1] : self._crop[3],
                                             self._crop[0] : self._crop[2]])  # fmt: skip
            self._mask_area = cw * ch

    def _scaled_size(self, img: np.ndarray) -> tuple[int, int]:
        h, w = img.shape[:2]
        if self.scale == 1.0:
            return w, h
        return max(1, int(round(w * self.scale))), max(1, int(round(h * self.scale)))

    def _view(self, frame: np.ndarray) -> np.ndarray:
        """Return the part of the frame that is processed, at processing resolution."""
        x0, y0, x1, y1 = self._crop
        view = frame[y0:y1, x0:x1]
        if self.scale != 1.0:
            return cv2.resize(view, self._scaled_size(view), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(view)

    def _to_cam(self, x: float, y: float) -> tuple[float, float]:
        """Processing-pixel position to full camera pixels."""
        s = self.scale
        return (x + 0.5) / s - 0.5 + self._crop[0], (y + 0.5) / s - 0.5 + self._crop[1]

    # ------------------------------------------------------------------ main step

    def process(self, frame_bgr: np.ndarray, t: float) -> Detection | None:
        """Look at one camera frame; return a Detection when a flash has just ended."""
        started = time.perf_counter()
        try:
            return self._process(frame_bgr, t)
        finally:
            self.last_ms = (time.perf_counter() - started) * 1000.0
            n = self.counters["frames"]
            self.mean_ms += (self.last_ms - self.mean_ms) / max(1, min(n, 300))

    def _process(self, frame: np.ndarray, t: float) -> Detection | None:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("process() needs a BGR frame (height x width x 3)")
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        if self._frame_shape != frame.shape[:2]:
            keep = self._last_shot_t
            self._reset_model()
            self._last_shot_t = keep
            self._setup_geometry(frame)
        self.counters["frames"] += 1
        self._dbg_frame = frame
        view = self._view(frame)
        thr = self._thr

        if self._bg is None or self._relearn > 0:
            self._bg = view.astype(np.float32)
            self._bg_u8 = view.copy()
            self._relearn = max(0, self._relearn - 1)
            self._index += 1
            self._dbg_rise = None
            self._dbg_blobs = []
            return None
        assert self._bg_u8 is not None

        # Noise guard, from the noise measured in earlier frames (so that a sudden
        # change of the whole picture cannot raise the threshold against itself).
        level = max(thr.brightness_jump, thr.noise_k * (self._noise_ema or 0.0))
        self.threshold_in_use = level

        colour = thr.red_dominance > 0
        fell = self._take_falls(view, level, colour)
        rise = cv2.subtract(view, self._bg_u8)  # per channel, 0 where the pixel got darker
        other: np.ndarray | None = None
        if colour:
            blue, green, red = cv2.split(cv2.blur(rise, (3, 3)))
            other = cv2.max(blue, green)
        else:
            red = cv2.blur(cv2.extractChannel(rise, 2), (3, 3))

        _, hot = cv2.threshold(red, max(0.0, np.ceil(level) - 1.0), 255, cv2.THRESH_BINARY)
        if self._mask is not None:
            hot = cv2.bitwise_and(hot, self._mask)
        n_hot = cv2.countNonZero(hot)

        # Hot pixels whose rise has the colour of the picture itself are the picture
        # changing (a target that moves or jumps), never a laser dot.
        # The other channels are taken at their strongest within a pixel around: on a
        # real camera the colours of an edge do not line up exactly (lens, compression),
        # and red a fraction of a pixel ahead of green and blue is still the edge.
        other_near = cv2.dilate(other, self._kernel3) if other is not None and n_hot else None
        scene = self._scenery(view, red, other_near, hot) if other_near is not None else None
        n_scene = cv2.countNonZero(scene) if scene is not None else 0
        area = max(1, self._mask_area)
        if (
            n_hot - n_scene > self.max_changed_fraction * area
            or n_scene > self.max_scene_fraction * area
        ):
            return self._global_change(view)
        self.scene_px = n_scene
        if n_scene:
            assert scene is not None
            keep = cv2.bitwise_not(scene)
            self._take_scenery(view, scene, cv2.bitwise_and(hot, keep), red, t)
            hot = cv2.bitwise_and(hot, keep)
            red = cv2.bitwise_and(red, keep)
            n_hot -= n_scene
        self._remember_activity(scene if n_scene else None, fell)
        self._dbg_rise = red

        # The positive half of zero-mean noise averages 0.4 sigma. Flash pixels are
        # capped at the threshold so that they hardly count. Where the picture is
        # changing (the edges of a moving target) is left out, or the guard would
        # rise with every movement and hide weak flashes.
        sample = np.minimum(red[::6, ::6], np.uint8(min(255.0, level)))
        if self._active is None:
            noise: float | None = float(sample.mean()) / 0.4
        else:
            ah, aw = self._active.shape[:2]
            ys = np.minimum(np.arange(0, red.shape[0], 6) // 8, ah - 1)
            xs = np.minimum(np.arange(0, red.shape[1], 6) // 8, aw - 1)
            quiet = self._active[np.ix_(ys, xs)] == 0
            noise = float(sample[quiet].mean()) / 0.4 if int(quiet.sum()) >= 200 else None
        if noise is not None:
            self._noise_ema = (
                noise if self._noise_ema is None else 0.9 * self._noise_ema + 0.1 * noise
            )
        self.noise_level = self._noise_ema or 0.0

        if n_hot:
            changed = scene if n_scene else None
            blobs = self._find_blobs(view, rise, red, hot, level, t, other, changed)
        else:
            blobs = []
        self._dbg_blobs = [(b, "") for b in blobs]
        warm = self._index >= self.warmup_frames
        if other is not None and other_near is None and self._tracks:
            other_near = cv2.dilate(other, self._kernel3)
        self._update_tracks(blobs, t, warm, red, level, other_near, view)
        detection = self._close_tracks(view, t) if warm else None
        self._update_background(view, hot, n_hot)
        self._index += 1
        return detection

    # ------------------------------------------------------------------ the picture changing

    def _tint(self, view: np.ndarray) -> float:
        """How much stronger red is than green and blue in the lit parts of the picture.

        1.0 for a white or grey target, about 1.15 for the cardboard silhouette, more
        if the camera's white balance is warm. Measured on a thin sample of the
        picture every few frames.
        """
        if self._tint_index is not None and self._index - self._tint_index < 15:
            return self.scene_tint
        self._tint_index = self._index
        sample = view[::8, ::8]
        if self._mask is not None:
            sample = sample[self._mask[::8, ::8] > 0]
        px = sample.reshape(-1, 3).astype(np.float32)
        tint = 1.0
        if len(px) >= 50:
            dark = np.percentile(px, 5.0, axis=0)
            lit_other = np.maximum(px[:, 0] - dark[0], px[:, 1] - dark[1])
            lit = (lit_other > 30.0) & (px[:, 2] < 250.0)
            if int(lit.sum()) >= 12:
                ratio = (px[lit, 2] - dark[2]) / lit_other[lit]
                tint = float(np.clip(np.percentile(ratio, 75.0), 1.0, 1.6))
        self.scene_tint = tint
        return tint

    def _scene_ratio(self, view: np.ndarray) -> float:
        """A rise with red under this many times green and blue has the picture's colour."""
        return max(self._thr.red_dominance, self.scene_margin * self._tint(view))

    def _take_falls(self, view: np.ndarray, level: float, colour: bool) -> np.ndarray | None:
        """Take pixels that got clearly darker into the background at once.

        A darker pixel can never be a shot, and a stale bright background would hide
        the next one. Done before the rise is measured, and red that stands out of
        the new, darker picture is left out: a flash on the strip a moving target
        has just left is then seen in full instead of being taken for the picture.
        Returns the mask of those pixels, or None when there are none.
        """
        assert self._bg is not None and self._bg_u8 is not None
        fall = cv2.cvtColor(cv2.subtract(self._bg_u8, view), cv2.COLOR_BGR2GRAY)
        _, fell = cv2.threshold(fall, max(10.0, level), 255, cv2.THRESH_BINARY)
        if not cv2.countNonZero(fell):
            return None
        x, y, w, h = cv2.boundingRect(fell)
        box = (slice(y, y + h), slice(x, x + w))
        new = view[box]
        if colour:
            # Green and blue at their strongest within a pixel around, as in _scenery.
            base = cv2.dilate(cv2.max(new[:, :, 0], new[:, :, 1]), self._kernel3)
            base = base.astype(np.float32)
            red = new[:, :, 2].astype(np.float32)
            flash = red - self._scene_ratio(view) * base >= 0.5 * level
            if flash.any():
                new = new.copy()
                new[:, :, 2] = np.where(flash, np.minimum(red, self.scene_tint * base), red)
        self._copy_in(new, fell[box], box)
        return fell

    def _copy_in(
        self, new: np.ndarray, mask: np.ndarray, box: tuple[slice, slice] | None = None
    ) -> None:
        """Copy the masked pixels of ``new`` into the background model (inside ``box``)."""
        assert self._bg is not None and self._bg_u8 is not None
        if box is None:
            x, y, w, h = cv2.boundingRect(mask)
            box = (slice(y, y + h), slice(x, x + w))
            new, mask = new[box], mask[box]
        where = (mask > 0)[:, :, None]
        np.copyto(self._bg[box], new, where=where)
        np.copyto(self._bg_u8[box], new, where=where)

    def _scenery(
        self, view: np.ndarray, red: np.ndarray, other: np.ndarray, hot: np.ndarray
    ) -> np.ndarray | None:
        """Return the mask of hot pixels that are the picture changing, or None.

        Such a pixel rose in every channel, in the colour of the picture. A pixel the
        sensor clipped is left alone (its colour cannot be judged), so the white core
        of a strong dot stays a dot.
        """
        margin = 2.0 + 3.0 * (self._noise_ema or 0.0)
        limit = cv2.addWeighted(other, self._scene_ratio(view), other, 0.0, margin)
        scene = cv2.bitwise_and(cv2.compare(red, limit, cv2.CMP_LT), hot)
        if not cv2.countNonZero(scene):
            return None
        _, clipped = cv2.threshold(cv2.extractChannel(view, 2), 249, 255, cv2.THRESH_BINARY)
        scene = cv2.bitwise_and(scene, cv2.bitwise_not(clipped))
        return self._give_back_rim(view, scene, red, other, hot)

    def _give_back_rim(
        self,
        view: np.ndarray,
        scene: np.ndarray,
        red: np.ndarray,
        other: np.ndarray,
        hot: np.ndarray,
    ) -> np.ndarray | None:
        """Hand the blurred rim of a laser dot back to the dot.

        A real dot is brightest in its core, where red clearly beats the picture's
        colour. Its rim is weaker, and there the sensor and the 3x3 smoothing lift
        green and blue too (a red dot on a light, warm picture is pink), so the rim
        reads as "the picture's colour" and the dot would be eaten down to a remnant.
        A hot pixel that is within a few pixels of a dot core and still adds more red
        than the picture's own colour explains is part of the dot. The core has to be
        at least ``rim_core_px`` pixels, so a lone speck at the edge of a moving
        target cannot carry the edge along with it.
        """
        dots = cv2.bitwise_and(hot, cv2.bitwise_not(scene))
        # Core: clearly redder than the picture, with a smaller safety margin than the
        # one that decides what is certainly a dot.
        tint = self._tint(view)
        margin = 2.0 + 3.0 * (self._noise_ema or 0.0)
        ratio = max(self._thr.red_dominance, self.rim_seed * tint)
        seed_limit = cv2.addWeighted(other, ratio, other, 0.0, margin)
        core = cv2.bitwise_or(dots, cv2.bitwise_and(cv2.compare(red, seed_limit, cv2.CMP_GE), hot))
        if cv2.countNonZero(core) < self.rim_core_px:
            return scene if cv2.countNonZero(scene) else None
        # Rim: still redder than the colour test asks for (and than 0.9 x the tint).
        rim_ratio = max(self._thr.red_dominance, 0.9 * tint)
        explained = cv2.addWeighted(other, rim_ratio, other, 0.0, 2.0)
        extra = cv2.bitwise_and(cv2.compare(red, explained, cv2.CMP_GT), scene)
        grown = core
        for _ in range(3):
            grown = cv2.bitwise_and(cv2.dilate(grown, self._kernel3), cv2.bitwise_or(extra, core))
        scene = cv2.bitwise_and(scene, cv2.bitwise_not(grown))
        return scene if cv2.countNonZero(scene) else None

    def _take_scenery(
        self, view: np.ndarray, scene: np.ndarray, dots: np.ndarray, red: np.ndarray, t: float
    ) -> None:
        """Take the changed picture into the background, pixel by pixel, at once.

        Where the picture was quiet a frame ago, each new piece is noted once as a
        candidate ("too_big", or "not_red" for one of a dot's size). The edges of a
        target that keeps moving are not: they would only flood the history.
        """
        assert self._bg is not None and self._bg_u8 is not None
        fresh = scene
        if self._active is not None:
            h, w = scene.shape[:2]
            active = cv2.resize(self._active, (w, h), interpolation=cv2.INTER_NEAREST)
            fresh = cv2.bitwise_and(scene, cv2.bitwise_not(active))
        if self._index >= self.warmup_frames and cv2.countNonZero(fresh):
            self._note_fresh_scenery(scene, fresh, dots, red, t)
        self._copy_in(view, scene)

    def _note_fresh_scenery(
        self, scene: np.ndarray, fresh: np.ndarray, dots: np.ndarray, red: np.ndarray, t: float
    ) -> None:
        thr = self._thr
        count, labels, stats, _ = cv2.connectedComponentsWithStats(scene, connectivity=8)
        size = np.bincount(labels[scene > 0], minlength=count)
        new = np.bincount(labels[fresh > 0], minlength=count)
        area_scale = self.scale * self.scale
        noted = 0
        fresh_ids = [i for i in range(1, count) if new[i] >= size[i]]  # the others touch
        # where the picture moved a frame ago. When something big shows (a target
        # appearing at a new spot) its small parts are not noted one by one.
        big = [i for i in fresh_ids if stats[i, cv2.CC_STAT_AREA] / area_scale > thr.max_area_px]
        if not big and fresh_ids and cv2.countNonZero(dots):
            # The colourless rim of a dot is not a piece of its own.
            beside = np.bincount(labels[cv2.dilate(dots, self._kernel) > 0], minlength=count)
            fresh_ids = [i for i in fresh_ids if not beside[i]]
        for i in big or fresh_ids:
            if noted >= 8:
                break
            bx, by, bw, bh, area = (int(v) for v in stats[i])
            if area / area_scale < max(thr.min_area_px, 9):  # a speck at the threshold
                continue
            reason = "too_big" if area / area_scale > thr.max_area_px else "not_red"
            cx, cy = self._to_cam(bx + bw / 2.0, by + bh / 2.0)
            peak = float(red[by : by + bh, bx : bx + bw].max())
            self.candidates.append(
                Candidate(t, cx, cy, area / area_scale, peak, 0.0, 0, 1, False, reason)
            )
            self.counters["candidates"] += 1
            self.counters["rejects"][reason] += 1
            self._dbg_note = f"rejected {reason}: the picture changed, area {area / area_scale:.0f}"
            noted += 1

    def _remember_activity(self, scene: np.ndarray | None, fell: np.ndarray | None) -> None:
        """Keep a coarse map of where the picture changed in this frame."""
        if scene is None and fell is None:
            self._active = None
            return
        both = scene if fell is None else fell if scene is None else cv2.bitwise_or(scene, fell)
        # One cell for 8 x 8 pixels, set if anything in or next to it changed.
        small = np.ascontiguousarray(cv2.dilate(both, self._kernel9)[4::8, 4::8])
        self._active = cv2.dilate(small, self._kernel3)

    def _global_change(self, view: np.ndarray) -> None:
        """A large part of the screen changed: drop everything and learn again."""
        self.counters["global_changes"] += 1
        for track in (*self._tracks, *self._pending):
            self._record(track, False, "global_change")
        self._tracks = []
        self._pending = []
        self._bg = view.astype(np.float32)
        self._bg_u8 = view.copy()
        self._relearn = 3  # the new picture may arrive over more than one frame
        self._noise_ema = None
        self._index += 1
        self._dbg_blobs = []
        self._dbg_note = "whole-screen change: learning the background again"
        return None

    # ------------------------------------------------------------------ blobs

    def _find_blobs(
        self,
        view: np.ndarray,
        rise: np.ndarray,
        red: np.ndarray,
        hot: np.ndarray,
        level: float,
        t: float,
        grey: np.ndarray | None = None,
        scene: np.ndarray | None = None,
    ) -> list[_Blob]:
        thr = self._thr
        count, labels, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
        h, w = hot.shape[:2]
        area_scale = self.scale * self.scale
        order = sorted(range(1, count), key=lambda i: -int(stats[i, cv2.CC_STAT_AREA]))[:32]
        blobs: list[_Blob] = []
        for i in order:
            bx, by, bw, bh, area = (int(v) for v in stats[i])
            if area / area_scale > thr.max_area_px:
                # Too big to be a laser dot. Take it into the background now.
                self._absorb(view, (bx, by, bx + bw, by + bh))
                self.counters["candidates"] += 1
                self.counters["rejects"]["too_big"] += 1
                cx, cy = self._to_cam(bx + bw / 2.0, by + bh / 2.0)
                peak = float(red[by : by + bh, bx : bx + bw].max())
                self.candidates.append(
                    Candidate(t, cx, cy, area / area_scale, peak, 0.0, 0, 1, False, "too_big")
                )
                self._dbg_note = f"rejected too_big: area {area / area_scale:.0f} px"
                continue
            pad = 2
            x0, y0 = max(0, bx - pad), max(0, by - pad)
            x1, y1 = min(w, bx + bw + pad), min(h, by + bh + pad)
            inside = labels[y0:y1, x0:x1] == i
            patch = red[y0:y1, x0:x1].astype(np.float32)
            clipped = view[y0:y1, x0:x1, 2] >= 250
            on_step = scene is not None and bool(scene[y0:y1, x0:x1].any())
            pure = False
            if grey is not None:
                # A dot on a step of the picture (the edge of a target that moved
                # under it): weigh it by its red alone, or the step would pull the
                # position towards the lit side.
                # Only where the picture did change: the pink rim of a dot is not a step.
                step = grey[y0:y1, x0:x1].astype(np.float32) * self.scene_tint
                if scene is None or int(cv2.countNonZero(scene[y0:y1, x0:x1])) < int(inside.sum()):
                    # no band of changed picture as big as the dot beside it
                    step = step * 0.0
                else:
                    step = step * (cv2.dilate(scene[y0:y1, x0:x1], self._kernel3) > 0)
                seen = inside & ~clipped
                if float(step[seen].sum()) > 0.4 * float(patch[seen].sum()):
                    patch = np.maximum(patch - step, 0.0)
                    on_step = pure = True
            # Centroid weighted by the rise. Only the upper half of the spot counts, so
            # a weaker reflection that has run into the dot does not pull the position
            # towards itself. The true rise of a pixel the sensor clipped is unknown: it
            # is taken to be as high as the brightest pixel that did not clip.
            near = cv2.dilate(inside.astype(np.uint8), self._kernel) > 0
            core = inside & clipped
            open_px = inside & ~clipped
            top = float(patch[open_px].max()) if open_px.any() else 255.0
            shown = np.where(core, np.maximum(patch, top), patch)
            floor = max(0.5 * level, 0.5 * float(shown[inside].max()))
            weight = np.where(near, np.maximum(shown - floor, 0.0), 0.0)
            if int(core.sum()) >= 12:
                # A clipped core: its middle is the deepest point of the clipped area.
                padded = cv2.copyMakeBorder(core.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT)
                depth = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
                deepest = float(depth.max())
                if deepest >= 2.5:
                    weight = np.maximum(depth - 0.7 * deepest, 0.0)
            total = float(weight.sum())
            if total <= 0.0:
                continue
            ys, xs = np.mgrid[y0:y1, x0:x1]
            cx = float((weight * xs).sum()) / total
            cy = float((weight * ys).sum()) / total
            # Colour of the rise, measured where the sensor did not clip.
            rise_roi = rise[y0:y1, x0:x1].astype(np.float32)
            usable = inside & ~clipped
            n_clipped = int((inside & clipped).sum())
            if int(usable.sum()) >= 2:
                r = float(rise_roi[:, :, 2][usable].sum())
                other = max(
                    float(rise_roi[:, :, 1][usable].sum()), float(rise_roi[:, :, 0][usable].sum())
                )
                ratio = r / max(other, 1e-3 * max(r, 1.0))
            else:
                ratio = 0.0  # every pixel clipped: the colour cannot be judged
            energy = float(patch[usable].sum()) + 255.0 * n_clipped
            peak = float(patch[inside].max())
            if pure and not n_clipped and peak < 0.75 * level:
                continue  # the skirt of a dot lifted over the threshold by the step: no dot
            box = (x0, y0, x1, y1)
            blobs.append(_Blob(cx, cy, area, peak, ratio, n_clipped, box, energy, on_step))
        return blobs

    def _absorb(self, view: np.ndarray, box: tuple[int, int, int, int]) -> None:
        """Copy a region of the current frame into the background model."""
        assert self._bg is not None and self._bg_u8 is not None
        h, w = view.shape[:2]
        x0, y0 = max(0, box[0] - 3), max(0, box[1] - 3)
        x1, y1 = min(w, box[2] + 3), min(h, box[3] + 3)
        self._bg[y0:y1, x0:x1] = view[y0:y1, x0:x1]
        self._bg_u8[y0:y1, x0:x1] = view[y0:y1, x0:x1]

    # ------------------------------------------------------------------ tracks

    def _qualifies(self, blob: _Blob) -> str:
        """Return "" if a blob looks like a laser dot, else the reason it does not."""
        thr = self._thr
        if blob.area / (self.scale * self.scale) < thr.min_area_px:
            return "too_small"
        if thr.red_dominance > 0 and blob.red_ratio > 0 and blob.red_ratio < thr.red_dominance:
            return "not_red"
        return ""

    def _update_tracks(
        self,
        blobs: list[_Blob],
        t: float,
        warm: bool,
        red: np.ndarray,
        level: float,
        other: np.ndarray | None = None,
        view: np.ndarray | None = None,
    ) -> None:
        self._match_blobs(blobs, t, warm)
        # Hysteresis: a spot that has dipped just under the threshold is still the same
        # spot. Without this a light that hovers at the threshold would blink in and
        # out and each blink would look like a short flash.
        for track in self._tracks:
            if track.last_index == self._index:
                continue
            last = track.blobs[-1]
            x0, y0, x1, y1 = last.box
            lit = red[y0:y1, x0:x1]
            if other is not None and view is not None:
                # Only red counts: the edge of a moving target passing through the
                # place, still under the threshold, must not keep a dot alive.
                grey = other[y0:y1, x0:x1].astype(np.float32) * self._scene_ratio(view)
                lit = np.where(lit >= grey + 2.0, lit, 0)
            glow = float(lit.max())
            if glow >= 0.6 * level:
                track.blobs.append(
                    _Blob(last.x, last.y, last.area, glow, last.red_ratio, 0, last.box, glow)
                )
                track.last_index = self._index

    def _match_blobs(self, blobs: list[_Blob], t: float, warm: bool) -> None:
        taken: set[int] = set()
        for blob in sorted(blobs, key=lambda b: -b.energy):
            gate = max(6.0, 1.5 * float(np.sqrt(blob.area)))
            # Of the tracks in reach the nearest one, unless another in reach is much
            # stronger: a speck beside a dot must not take the dot over.
            reach: list[tuple[float, int]] = []
            for j, track in enumerate(self._tracks):
                last = track.blobs[-1]
                d = float(np.hypot(blob.x - last.x, blob.y - last.y))
                if d <= gate:
                    reach.append((d, j))
            free = [item for item in reach if item[1] not in taken]
            if free:
                best_j = min(free)[1]
                strongest = max(free, key=lambda item: self._tracks[item[1]].best.energy)[1]
                if self._tracks[strongest].best.energy >= 4.0 * self._tracks[best_j].best.energy:
                    best_j = strongest
                taken.add(best_j)
                self._tracks[best_j].blobs.append(blob)
                self._tracks[best_j].last_index = self._index
            elif reach or self._beside_a_taken_track(blob, taken):
                pass  # a second piece of a spot that is taken already: ignored
            elif warm:
                self._tracks.append(_Track(t, self._index, self._index, [blob]))
                taken.add(len(self._tracks) - 1)

    def _beside_a_taken_track(self, blob: _Blob, taken: set[int]) -> bool:
        """True for a small piece within reach of a larger spot seen in this frame.

        The edge of a moving target can cut a sliver off a dot; it is the same dot.
        """
        for j in taken:
            last = self._tracks[j].blobs[-1]
            reach = max(6.0, 1.5 * float(np.sqrt(last.area)))
            if blob.area < last.area and np.hypot(blob.x - last.x, blob.y - last.y) <= reach:
                return True
        return False

    def _close_tracks(self, view: np.ndarray, t: float) -> Detection | None:
        thr = self._thr
        live: list[_Track] = []
        for track in self._tracks:
            if track.last_index < self._index:  # dark again: the flash is over
                reason = self._qualifies(track.best)
                if reason:
                    self._record(track, False, reason)
                else:
                    self._pending.append(track)
            elif track.frames > thr.max_flash_frames:  # still lit: not a shot
                self._record(track, False, "too_long")
                self._absorb(view, track.blobs[-1].box)
            else:
                live.append(track)
        self._tracks = live
        if not self._pending:
            return None
        # Wait while anything that could still be the real dot is lit, so the weaker
        # reflection is never reported ahead of it.
        if any(not self._qualifies(track.best) for track in live):
            return None
        pending = sorted(self._pending, key=lambda tr: -tr.best.energy)
        self._pending = []
        winner = pending[0]
        for track in pending[1:]:
            self._record(track, False, "ghost")
        if self._last_shot_t is not None and 0 <= winner.first_t - self._last_shot_t < (
            thr.refractory_s
        ):
            self._record(track=winner, accepted=False, reason="refractory")
            return None
        candidate = self._record(winner, True, "shot")
        self._last_shot_t = winner.first_t
        self.counters["detections"] += 1
        return Detection(
            t=winner.first_t,
            cam_x=candidate.cam_x,
            cam_y=candidate.cam_y,
            # A dot that clipped the sensor is as strong as the camera can show.
            strength=1.0 if candidate.saturated_px else min(1.0, candidate.peak / 255.0),
            area=candidate.area,
        )

    def _record(self, track: _Track, accepted: bool, reason: str) -> Candidate:
        best, located = track.best, track.located
        cx, cy = self._to_cam(located.x, located.y)
        candidate = Candidate(
            t=track.first_t,
            cam_x=cx,
            cam_y=cy,
            area=best.area / (self.scale * self.scale),
            peak=best.peak,
            red_ratio=best.red_ratio,
            saturated_px=best.saturated_px,
            frames=track.frames,
            accepted=accepted,
            reason=reason,
        )
        self.candidates.append(candidate)
        self.counters["candidates"] += 1
        if not accepted:
            self.counters["rejects"][reason] += 1
        verdict = "ACCEPTED" if accepted else f"rejected {reason}"
        self._dbg_note = (
            f"{verdict}: peak {candidate.peak:.0f}  area {candidate.area:.0f}  "
            f"red {candidate.red_ratio:.2f}  frames {candidate.frames}"
        )
        return candidate

    # ------------------------------------------------------------------ background

    def _update_background(self, view: np.ndarray, hot: np.ndarray, n_hot: int) -> None:
        assert self._bg is not None and self._bg_u8 is not None
        if n_hot:
            frozen = cv2.dilate(hot, self._kernel)
            learn = cv2.bitwise_not(frozen)
            cv2.accumulateWeighted(view, self._bg, self.learn_rate, mask=learn)
        else:
            cv2.accumulateWeighted(view, self._bg, self.learn_rate)
        cv2.convertScaleAbs(self._bg, dst=self._bg_u8)

    # ------------------------------------------------------------------ debug

    def debug_frame(self) -> np.ndarray | None:
        """Return a BGR picture of what the detector sees, or None before the first frame.

        It shows the camera image, the outline of the screen mask (green), the rise
        over the background as a heat overlay, a ring and the measurements (area,
        peak rise, red ratio) for every blob in the last frame, a cross on the last
        candidate with ACCEPTED or the reason it was rejected, and the counters.
        """
        if self._dbg_frame is None:
            return None
        out = self._dbg_frame.copy()
        x0, y0, x1, y1 = self._crop
        if self._dbg_rise is not None:
            rise = self._dbg_rise
            if self.scale != 1.0:
                rise = cv2.resize(rise, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
            gain = 255.0 / max(1.0, 2.0 * self.threshold_in_use)
            heat = cv2.applyColorMap(cv2.convertScaleAbs(rise, alpha=gain), cv2.COLORMAP_JET)
            show = rise >= max(2.0, 0.4 * self.threshold_in_use)
            roi = out[y0:y1, x0:x1]
            roi[show] = heat[show]
        if self._outline:
            cv2.drawContours(out, self._outline, -1, (0, 255, 0), 1)
        else:
            cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 0), 1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        size = max(0.4, out.shape[1] / 1600.0)
        for n, (blob, _) in enumerate(self._dbg_blobs):
            cx, cy = self._to_cam(blob.x, blob.y)
            radius = int(max(6.0, 2.0 * np.sqrt(blob.area) / self.scale))
            why = self._qualifies(blob)
            colour = (0, 255, 255) if not why else (255, 0, 255)
            cv2.circle(out, (int(round(cx)), int(round(cy))), radius, colour, 1, cv2.LINE_AA)
            label = (
                f"a{blob.area / (self.scale * self.scale):.0f} p{blob.peak:.0f} "
                f"r{blob.red_ratio:.1f}"
            )
            if why:
                label += f" {why}"
            # Labels of neighbouring blobs (a dot and its reflection) go on separate lines.
            org = (int(cx) + radius + 3, int(cy) + 4 + int(n * 30 * size))
            cv2.putText(out, label, org, font, size, colour, 1, cv2.LINE_AA)
        if self.candidates:
            last = self.candidates[-1]
            colour = (0, 255, 0) if last.accepted else (0, 0, 255)
            cv2.drawMarker(
                out, (int(round(last.cam_x)), int(round(last.cam_y))), colour,
                cv2.MARKER_CROSS, 18, 1,
            )  # fmt: skip
        rejects = self.counters["rejects"]
        shown = " ".join(f"{k}={v}" for k, v in rejects.items() if v)
        note = self._dbg_note
        if note == _LEARNING and self._index > self.warmup_frames:
            note = "no candidate yet"
        lines = [
            f"last: {note}",
            f"frames {self.counters['frames']}  shots {self.counters['detections']}  "
            f"candidates {self.counters['candidates']}  rejects: {shown or 'none'}",
            f"threshold {self.threshold_in_use:.0f} (set {self._thr.brightness_jump:.0f}, "
            f"noise {self.noise_level:.1f})  red>={self._thr.red_dominance:.2f}  "
            f"sens {self._params.sensitivity:.2f}  {self.last_ms:.1f} ms",
        ]
        line_h = int(26 * size / 0.6)
        bar = out[: line_h * len(lines) + line_h // 2]
        bar[:] = bar // 3  # darken a strip so that the text can be read on any picture
        for i, text in enumerate(lines):
            org = (8, line_h * (i + 1))
            cv2.putText(out, text, org, font, size, (255, 255, 255), 1, cv2.LINE_AA)
        return out
