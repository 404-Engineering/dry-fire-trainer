"""The camera pipeline: a capture thread that turns camera frames into screen hits.

The thread reads frames, runs the shot detector and maps each detection through
the calibration to a screen position. Results arrive on ``pipeline.events``; the
user interface only ever reads that queue and small snapshots, so it never waits
for the camera. Everything that touches the camera object itself (exposure
lock, a fake camera's ``fire_screen``) is handed to the capture thread with
:meth:`CameraPipeline.call`, so the camera is used from one thread only.

``step()`` processes exactly one frame and is what the thread calls in a loop;
tests call it directly, with no thread.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dryfire import config
from dryfire.calibration import MARKER_COUNT, Calibration
from dryfire.camera import CameraControls
from dryfire.detect import ShotDetector
from dryfire.types import Detection, DetectParams
from dryfire.ui.exposure import BRIGHT_WARNING as BRIGHT_WARNING  # shared wording
from dryfire.ui.exposure import MIN_REGION_PX as MIN_REGION_PX
from dryfire.ui.exposure import BrightnessReading

BRIGHT_WARN_LEVEL = 200
"""Above this the camera sees the screen too bright for a flash to show."""

_REFERENCE_DIAGONAL = math.hypot(3840, 2160)
_REFERENCE_LIMIT_PX = 8.0


def calibration_limit_px(screen_size: tuple[int, int]) -> float:
    """Largest calibration error (screen px) that counts as a pass.

    About 8 px on a 3840x2160 screen (the live check gave 5.35 px), scaled with
    the screen diagonal, never below 3 px.
    """
    return max(3.0, _REFERENCE_LIMIT_PX * math.hypot(*screen_size) / _REFERENCE_DIAGONAL)


def load_calibration(display_name: str, screen_size: tuple[int, int]) -> Calibration | None:
    """Load the saved calibration of a display, or None if missing or for another size."""
    return Calibration.load(config.calibration_path(display_name), screen_size)


def calibration_problem(
    calibration: Calibration | None,
    display_name: str,
    screen_size: tuple[int, int],
    camera_size: tuple[int, int] | None,
) -> str | None:
    """Return why camera training cannot start with this calibration, or None if it can."""
    if calibration is None:
        return (
            f'There is no calibration for display "{display_name}" at '
            f"{screen_size[0]}x{screen_size[1]}. Calibrate first (key C)."
        )
    if tuple(calibration.screen_size) != (int(screen_size[0]), int(screen_size[1])):
        return "The calibration was made for another screen size. Calibrate again (key C)."
    if camera_size is not None and tuple(calibration.camera_size) != tuple(camera_size):
        return (
            f"The calibration was made with the camera at {calibration.camera_size[0]}x"
            f"{calibration.camera_size[1]}; it now gives {camera_size[0]}x{camera_size[1]}. "
            "Calibrate again (key C)."
        )
    return None


def make_fake_camera(screen_size: tuple[int, int], fps: float = 30.0, realtime: bool = True) -> Any:
    """Return the synthetic camera looking at a dark screen of ``screen_size``."""
    from dryfire.synth import Scenario, SynthCamera

    scenario = Scenario(size=(1280, 720), fps=fps, screen_size=tuple(screen_size))
    return SynthCamera(scenario, realtime=realtime, auto_exposure=True)


def fake_calibration(camera: Any) -> Calibration:
    """Return the exact calibration of a synthetic camera (from its own scenario)."""
    from dryfire.synth import scenario_homography

    screen_to_cam = scenario_homography(camera.scenario)
    return Calibration(
        matrix=np.linalg.inv(screen_to_cam),
        screen_size=tuple(camera.scenario.screen_size),
        camera_size=tuple(camera.size),
        reproj_error_px=0.0,
        markers_used=MARKER_COUNT,
    )


@dataclass(frozen=True)
class PipelineEvent:
    """Something the capture thread wants the screen to know."""

    kind: str  # "shot" or "lost"
    detection: Detection | None = None
    screen_xy: tuple[float, float] | None = None  # None when there is no calibration
    message: str = ""
    candidate: Any = None  # the detector's own record of the shot: peak, red_ratio, frames


@dataclass
class FrameCollection:
    """Frames being gathered for a calibration. ``done`` when ``wanted`` have arrived."""

    wanted: int
    not_before: float
    frames: list[np.ndarray] = field(default_factory=list)

    @property
    def done(self) -> bool:
        """True once enough frames have been gathered."""
        return len(self.frames) >= self.wanted


class _Tap:
    """Looks like a camera to ``record_clip`` but is fed by the capture thread."""

    def __init__(self) -> None:
        self.frames: queue.Queue[tuple[np.ndarray, float]] = queue.Queue()
        self.closed = threading.Event()

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        while True:
            try:
                frame, t = self.frames.get(timeout=0.1)
                return True, frame, t
            except queue.Empty:
                if self.closed.is_set():
                    return False, None, time.monotonic()

    def close(self) -> None:
        self.closed.set()


class CameraPipeline:
    """Camera, detector and calibration running on a capture thread."""

    def __init__(
        self,
        camera: Any,
        params: DetectParams,
        calibration: Calibration | None = None,
        *,
        name: str = "",
        fake: bool = False,
        max_failures: int = 5,
    ) -> None:
        self.camera = camera
        self.name = name or getattr(camera, "name", "camera")
        self.fake = fake
        self.max_failures = max_failures
        self.size: tuple[int, int] = tuple(camera.size)  # type: ignore[assignment]
        self.detector = ShotDetector(params)
        self.calibration: Calibration | None = None
        self.events: queue.Queue[PipelineEvent] = queue.Queue()
        self.status = "idle"  # idle, running, lost, stopped
        self.lost_message = ""
        self.frames = 0
        self.held_back = 0
        self.brightness: float | None = None  # 99th percentile inside the mask, 0..255
        self.controls: dict[str, str] = {}
        self.command_error = ""
        self._lock = threading.RLock()
        self._commands: queue.Queue[Callable[[Any], None]] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame: np.ndarray | None = None
        self._frame_t = 0.0
        self._times: deque[float] = deque(maxlen=60)
        self._fails = 0
        self._hold_until = 0.0
        self._collections: list[FrameCollection] = []
        self._mask: np.ndarray | None = None
        self._tap: _Tap | None = None
        self._record_thread: threading.Thread | None = None
        self._record_result: dict[str, Any] = {}
        self.recording_path: Path | None = None
        self.set_calibration(calibration)

    # ------------------------------------------------------------------ thread

    def start(self) -> None:
        """Start the capture thread (once)."""
        if self._thread is not None:
            return
        self.status = "running"
        self._thread = threading.Thread(target=self._run, name="dryfire-capture", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set() and self.status == "running":
            try:
                self.step()
            except Exception as exc:  # noqa: BLE001 - the thread must not die without a word
                self.command_error = str(exc)
                self._lose(
                    f'The camera "{self.name}" stopped: {exc}. The shots so far are saved.'
                )

    def stop(self) -> None:
        """Stop the thread, finish any recording and close the camera."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self.stop_recording()
        try:
            self.camera.close()
        except Exception:  # noqa: BLE001 - closing must never raise into the UI
            pass
        if self.status != "lost":
            self.status = "stopped"

    def call(self, fn: Callable[[Any], None]) -> None:
        """Run ``fn(camera)`` on the capture thread before the next frame is read."""
        self._commands.put(fn)

    def _run_commands(self) -> None:
        while True:
            try:
                fn = self._commands.get_nowait()
            except queue.Empty:
                return
            try:
                fn(self.camera)
            except Exception as exc:  # noqa: BLE001 - shown on the camera test screen
                self.command_error = str(exc)

    def step(self) -> bool:
        """Read and process one frame. Returns False when no frame came."""
        self._run_commands()
        try:
            ok, frame, t = self.camera.read()
        except Exception as exc:  # noqa: BLE001 - a dead camera must not kill the session
            ok, frame, t = False, None, time.monotonic()
            self.command_error = str(exc)
        if not ok or frame is None:
            self._fails += 1
            if self._fails >= self.max_failures:
                self._lose(
                    f'The camera "{self.name}" stopped giving pictures. '
                    "Check the USB cable. The shots so far are saved."
                )
            else:
                time.sleep(0.005)
            return False
        self._fails = 0
        with self._lock:
            self._frame, self._frame_t = frame, t
            self.frames += 1
            self._times.append(t)
            detection = self.detector.process(frame, t)
            candidate = None
            if detection is not None and self.detector.candidates:
                last = self.detector.candidates[-1]
                if last.accepted and last.t == detection.t:
                    candidate = last
            calibration = self.calibration
            for collection in self._collections:
                if not collection.done and t >= collection.not_before:
                    collection.frames.append(frame.copy())
            self._collections = [c for c in self._collections if not c.done]
            if self._tap is not None:
                self._tap.frames.put((frame, t))
            if self.frames % 6 == 1:
                self._measure_brightness(frame)
        if detection is not None:
            if detection.t < self._hold_until:
                self.held_back += 1
            else:
                xy = None
                if calibration is not None:
                    xy = calibration.cam_to_screen(detection.cam_x, detection.cam_y)
                self.events.put(PipelineEvent("shot", detection, xy, candidate=candidate))
        return True

    def _lose(self, message: str) -> None:
        self.status = "lost"
        self.lost_message = message
        self.events.put(PipelineEvent("lost", message=message))

    # ------------------------------------------------------------------ settings

    def set_params(self, params: DetectParams) -> None:
        """Use new detection parameters from the next frame on."""
        with self._lock:
            self.detector.set_params(params)

    def set_calibration(self, calibration: Calibration | None) -> None:
        """Use a new calibration (or none): the detector only looks at the screen area."""
        with self._lock:
            self.calibration = calibration
            self._mask = None
            if calibration is not None:
                self._mask = calibration.screen_mask(self.size)
            self.detector.set_mask(self._mask)
            self.brightness = None

    def relearn(self) -> None:
        """Learn the background afresh (after a pause: the screen may have been off)."""
        with self._lock:
            self.detector.set_mask(self._mask)

    def hold_off(self, seconds: float) -> None:
        """Ignore flashes that start within the next ``seconds`` (the picture is changing)."""
        self._hold_until = time.monotonic() + seconds

    def set_controls(self, exposure: str | None = None, focus: str | None = None) -> None:
        """Ask the camera to lock or free exposure and focus ("locked" or "auto")."""
        controls = CameraControls(exposure=exposure, focus=focus)

        def apply(camera: Any) -> None:
            setter = getattr(camera, "set_controls", None)
            if setter is None:
                self.controls = {name: "unsupported" for name, _ in controls.items()}
            else:
                self.controls = dict(setter(controls))

        self.call(apply)

    def fire_screen(self, x: float, y: float, **flash_fields: Any) -> bool:
        """Fake camera only: make a flash at a screen position. Returns False for a real one."""
        if not hasattr(self.camera, "fire_screen"):
            return False
        self.call(lambda camera: camera.fire_screen(x, y, **flash_fields))
        return True

    def show_on_fake_screen(self, image_bgr: np.ndarray | None) -> bool:
        """Fake camera only: change the picture on its synthetic screen (None: dark target)."""
        if not hasattr(self.camera, "set_screen_image"):
            return False

        def apply(camera: Any) -> None:
            if image_bgr is None:
                from dryfire.synth import target_image

                sc = camera.scenario
                camera.set_screen_image(target_image("dark", sc.white_level, sc.screen_size))
            else:
                camera.set_screen_image(image_bgr)

        self.call(apply)
        return True

    def show_target_on_fake_screen(
        self, sprite_bgr: np.ndarray | None, size: tuple[float, float] | None = None
    ) -> bool:
        """Fake camera only: give the picture of a target that moves (None: take it away).

        ``sprite_bgr`` is the target alone (the app's target layer as a BGR
        picture) and ``size`` its width and height in screen px. Call it once,
        and again when the picture itself changes; the target shows from the
        first :meth:`move_target_on_fake_screen` on. Returns False for a real camera.
        """
        if not hasattr(self.camera, "set_target"):
            return False
        self.call(lambda camera: camera.set_target(sprite_bgr, size))
        return True

    def move_target_on_fake_screen(self, x: float, y: float) -> bool:
        """Fake camera only: put the centre of the moving target's picture at a screen position.

        Cheap (two numbers): call it for every frame drawn. Returns False for a real camera.
        """
        if not hasattr(self.camera, "move_target"):
            return False
        self.call(lambda camera: camera.move_target(x, y))
        return True

    # ------------------------------------------------------------------ looking in

    @property
    def fps(self) -> float:
        """Measured frames per second over the last frames (0.0 until known)."""
        with self._lock:
            if len(self._times) < 2:
                return 0.0
            span = self._times[-1] - self._times[0]
            return (len(self._times) - 1) / span if span > 0 else 0.0

    def latest_frame(self) -> tuple[np.ndarray | None, float]:
        """Return the newest camera frame (do not modify it) and its time."""
        with self._lock:
            return self._frame, self._frame_t

    def debug_frame(self) -> np.ndarray | None:
        """Return the detector's debug picture of the newest frame."""
        with self._lock:
            return self.detector.debug_frame()

    def snapshot(self) -> dict[str, Any]:
        """Return counters and thresholds for the camera test screen (JSON-ready)."""
        with self._lock:
            d = self.detector
            counters = dict(d.counters)
            counters["rejects"] = dict(d.counters["rejects"])
            return {
                "status": self.status,
                "frames": self.frames,
                "fps": round(self.fps, 2),
                "counters": counters,
                "threshold_in_use": round(float(d.threshold_in_use), 1),
                "noise_level": round(float(d.noise_level), 2),
                "mean_ms": round(float(d.mean_ms), 2),
                "scene_px": int(getattr(d, "scene_px", 0)),
                "scene_tint": round(float(getattr(d, "scene_tint", 1.0)), 2),
                "brightness": self.brightness,
                "held_back": self.held_back,
                "candidates": [c.to_dict() for c in d.candidates],
            }

    def collect(self, wanted: int, delay_s: float = 0.0) -> FrameCollection:
        """Gather the next ``wanted`` frames (after ``delay_s``) for a calibration."""
        with self._lock:
            # "Now" is the newest frame's own time stamp, whatever clock the camera uses.
            collection = FrameCollection(wanted, self._frame_t + delay_s)
            self._collections.append(collection)
        return collection

    def _measure_brightness(self, frame: np.ndarray) -> None:
        small = frame[::4, ::4].max(axis=2)
        if self._mask is not None:
            mask = self._mask[::4, ::4]
            if mask.shape == small.shape:
                small = small[mask > 0]
        if small.size:
            self.brightness = float(np.percentile(small, 99))

    def measure_brightness(
        self, screen_rect: tuple[float, float, float, float] | None = None
    ) -> float | None:
        """Measure the newest frame now: 99th percentile (0..255) of the brightest channel.

        Inside the screen mask; with ``screen_rect`` (x, y, w, h in screen px) and a
        calibration, only inside that part of the screen, so that a small target
        is not lost among the dark pixels around it. None before the first frame.

        A region seen as fewer than ``MIN_REGION_PX`` camera pixels is too small
        to measure alone and the whole screen is measured instead;
        :meth:`measure_brightness_in` says when that happened.
        """
        return self.measure_brightness_in(screen_rect).value

    def measure_brightness_in(
        self, screen_rect: tuple[float, float, float, float] | None = None
    ) -> BrightnessReading:
        """Measure as :meth:`measure_brightness`, and say what was measured.

        ``region_px`` is how many camera pixels the rectangle covers (0 without
        a calibration); ``on_region`` is False when the whole screen had to be
        measured instead.
        """
        with self._lock:
            frame, mask, calibration = self._frame, self._mask, self.calibration
        region_px: int | None = None if screen_rect is None else 0
        on_region = False
        if frame is None:
            return BrightnessReading(None, region_px, False)
        value = frame.max(axis=2)
        region = mask if mask is not None and mask.shape == value.shape else None
        if screen_rect is not None and calibration is not None:
            x, y, w, h = screen_rect
            corners = [
                calibration.screen_to_cam(px, py)
                for px, py in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
            ]
            part = np.zeros(value.shape, dtype=np.uint8)
            cv2.fillConvexPoly(part, np.round(np.array(corners)).astype(np.int32), 255)
            if region is not None:
                part = cv2.bitwise_and(part, region)
            region_px = int(np.count_nonzero(part))
            if region_px >= MIN_REGION_PX:
                region = part
                on_region = True
        pixels = value if region is None else value[region > 0]
        if not pixels.size:
            return BrightnessReading(None, region_px, False)
        return BrightnessReading(float(np.percentile(pixels, 99)), region_px, on_region)

    def too_bright(self) -> bool:
        """True when the camera sees the screen's brightest area above the warning level."""
        return self.brightness is not None and self.brightness > BRIGHT_WARN_LEVEL

    # ------------------------------------------------------------------ recording

    @property
    def recording(self) -> bool:
        """True while a raw clip is being recorded."""
        return self._tap is not None

    def start_recording(self, path: Path, codec: str = "ffv1") -> None:
        """Record every frame to ``path`` (the lossless clip format) until stopped."""
        from dryfire.tools.record import record_clip

        if self._tap is not None:
            return
        tap = _Tap()
        result: dict[str, Any] = {}
        fps = float(getattr(self.camera, "fps", 0.0) or 30.0)

        def work() -> None:
            try:
                result["summary"] = record_clip(
                    tap, path, max_frames=10**9, fps=fps, codec=codec, camera_name=self.name
                )
            except Exception as exc:  # noqa: BLE001 - shown on the camera test screen
                result["error"] = str(exc)

        thread = threading.Thread(target=work, name="dryfire-record", daemon=True)
        self._record_result = result
        self._record_thread = thread
        self.recording_path = Path(path)
        with self._lock:
            self._tap = tap
        thread.start()

    def stop_recording(self) -> dict[str, Any]:
        """Stop recording; return ``{"summary": ...}`` or ``{"error": ...}`` ({} if none ran)."""
        with self._lock:
            tap, self._tap = self._tap, None
        if tap is None:
            return {}
        tap.close()
        if self._record_thread is not None:
            self._record_thread.join(timeout=30.0)
            self._record_thread = None
        return self._record_result
