"""Cameras: the real webcam opened by NAME, plus fake and video-file cameras.

Why by name: on macOS the camera index is not stable from one process to the
next, and this Mac has several cameras. ``open_camera`` finds the device whose
name contains the text asked for and captures from exactly that device through
AVFoundation (pyobjc), selected by its unique id. No index is involved, so the
wrong camera cannot be opened by accident. An OpenCV backend exists as an
explicit fallback (``backend="opencv"``); it is never chosen silently.

Every camera has the same shape::

    ok, frame_bgr, t = camera.read()   # t is time.monotonic() of the frame
    camera.size                        # (width, height) of the frames
    camera.fps                         # nominal frames per second
    camera.close()

``read()`` on a real camera always returns a frame newer than the one returned
before: frames that arrive while the caller is busy are dropped, never queued.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import cmp_to_key
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "AVFoundationCamera",
    "Camera",
    "CameraControls",
    "CameraError",
    "CameraInfo",
    "FakeCamera",
    "OpenCVCamera",
    "VideoFileCamera",
    "list_cameras",
    "open_camera",
]

BACKENDS = ("avfoundation", "opencv")

# AVFoundation mode numbers (the same for exposure, focus and white balance).
_MODE_LOCKED = 0
_MODE_AUTO_ONCE = 1
_MODE_CONTINUOUS = 2
_CONTROL_VALUES = ("auto", "locked")

# AVAuthorizationStatus
_AUTH_NOT_DETERMINED = 0
_AUTH_RESTRICTED = 1
_AUTH_DENIED = 2
_AUTH_AUTHORIZED = 3

_PERMISSION_HELP = (
    "Allow the camera for the app that runs this program (for example iTerm) in "
    "System Settings > Privacy & Security > Camera, then start it again."
)


class CameraError(RuntimeError):
    """The camera could not be found, opened or read. The message says why."""


@dataclass(frozen=True)
class CameraInfo:
    """One camera as seen by this process."""

    name: str
    unique_id: str
    index: int | None = None
    """OpenCV's AVFoundation index for this device in THIS process only, or None
    if OpenCV would not list it. Never store it: it changes between processes."""
    model_id: str = ""
    device_type: str = ""


@dataclass(frozen=True)
class CameraControls:
    """Optional camera settings. ``None`` leaves a setting as it is.

    Each of ``exposure``, ``focus`` and ``white_balance`` is ``"auto"``
    (continuous automatic) or ``"locked"`` (freeze at the current value). A fixed
    exposure time in milliseconds cannot be set through macOS for a UVC webcam;
    locking after the camera has settled on the lit screen is what is possible.
    """

    exposure: str | None = None
    focus: str | None = None
    white_balance: str | None = None

    def items(self) -> list[tuple[str, str]]:
        """Return the settings that were asked for as ``(name, value)`` pairs."""
        pairs = (
            ("exposure", self.exposure),
            ("focus", self.focus),
            ("white_balance", self.white_balance),
        )
        return [(k, v) for k, v in pairs if v is not None]


@runtime_checkable
class Camera(Protocol):
    """What every camera offers."""

    size: tuple[int, int]
    fps: float

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Return ``(ok, BGR frame, time.monotonic() of the frame)``."""
        ...

    def close(self) -> None:
        """Release the camera. Safe to call twice."""
        ...


class _CameraBase:
    """Shared behaviour: ``with`` support and default controls answers."""

    size: tuple[int, int] = (0, 0)
    fps: float = 0.0

    def __enter__(self):
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:  # pragma: no cover - overridden
        """Release the camera."""

    def capabilities(self) -> dict[str, list[str]]:
        """Return which values each control accepts; empty lists mean none."""
        return {"exposure": [], "focus": [], "white_balance": []}

    def set_controls(self, controls: CameraControls) -> dict[str, str]:
        """Apply optional settings; return ``{name: "auto" | "locked" | "unsupported"}``."""
        return {name: "unsupported" for name, _ in controls.items()}


# --------------------------------------------------------------------------------------
# Latest-frame slot shared by the real cameras
# --------------------------------------------------------------------------------------


class _FrameSlot:
    """Holds only the newest frame; a slow reader skips frames instead of lagging."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._t = 0.0
        self.seq = 0
        self.error: str | None = None

    def put(self, frame: np.ndarray, t: float) -> None:
        with self._cond:
            self._frame = frame
            self._t = t
            self.seq += 1
            self._cond.notify_all()

    def fail(self, message: str) -> None:
        with self._cond:
            self.error = message
            self._cond.notify_all()

    def get_newer(self, last_seq: int, timeout: float) -> tuple[int, np.ndarray, float] | None:
        """Wait for a frame with a sequence number above ``last_seq``."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self.seq <= last_seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
            assert self._frame is not None
            return self.seq, self._frame, self._t


# --------------------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------------------


def _opencv_order(devices: list[Any]) -> list[Any]:
    """Sort devices the way OpenCV's AVFoundation backend does: by unique id.

    Checked against the installed OpenCV 5.1 binary: it lists
    ``devicesWithMediaType:`` (video, then muxed) and sorts with
    ``[d1.uniqueID compare:d2.uniqueID]``.
    """
    from Foundation import NSString

    def compare(a: Any, b: Any) -> int:
        return int(NSString.stringWithString_(a.uniqueID()).compare_(b.uniqueID()))

    return sorted(devices, key=cmp_to_key(compare))


def _discover() -> list[tuple[CameraInfo, Any]]:
    """Return ``(info, AVCaptureDevice)`` for every video device. Opens nothing."""
    try:
        import AVFoundation as AVF
    except ImportError as exc:  # pragma: no cover - only off macOS
        raise CameraError(f"AVFoundation (pyobjc) is not available: {exc}") from exc

    found: dict[str, Any] = {}
    type_names = (
        "AVCaptureDeviceTypeExternal",
        "AVCaptureDeviceTypeExternalUnknown",
        "AVCaptureDeviceTypeBuiltInWideAngleCamera",
        "AVCaptureDeviceTypeContinuityCamera",
    )
    types = list(dict.fromkeys(getattr(AVF, n) for n in type_names if hasattr(AVF, n)))
    try:
        session = (
            AVF.AVCaptureDeviceDiscoverySession.discoverySessionWithDeviceTypes_mediaType_position_(
                types, AVF.AVMediaTypeVideo, AVF.AVCaptureDevicePositionUnspecified
            )
        )
        for device in session.devices() or []:
            found[str(device.uniqueID())] = device
    except Exception:  # noqa: BLE001 - fall through to the older call below
        pass

    legacy: list[Any] = []
    for media in (AVF.AVMediaTypeVideo, AVF.AVMediaTypeMuxed):
        try:
            legacy.extend(AVF.AVCaptureDevice.devicesWithMediaType_(media) or [])
        except Exception:  # noqa: BLE001
            pass
    index_of: dict[str, int] = {}
    for i, device in enumerate(_opencv_order(legacy)):
        uid = str(device.uniqueID())
        index_of.setdefault(uid, i)
        found.setdefault(uid, device)

    out = []
    for uid, device in found.items():
        info = CameraInfo(
            name=str(device.localizedName()),
            unique_id=uid,
            index=index_of.get(uid),
            model_id=str(device.modelID() or ""),
            device_type=str(device.deviceType() or ""),
        )
        out.append((info, device))
    out.sort(key=lambda pair: (pair[0].index is None, pair[0].index or 0, pair[0].name))
    return out


def list_cameras() -> list[CameraInfo]:
    """List the cameras this process can see. Does not open any of them."""
    return [info for info, _ in _discover()]


def _match(name: str, found: list[tuple[CameraInfo, Any]]) -> tuple[CameraInfo, Any]:
    """Pick the one device whose name contains ``name`` (case-insensitive)."""
    names = ", ".join(f'"{info.name}"' for info, _ in found) or "none"
    wanted = name.strip().casefold()
    if not wanted:
        raise CameraError(f"No camera name given. Cameras found: {names}.")
    by_id = [pair for pair in found if pair[0].unique_id.casefold() == wanted]
    if len(by_id) == 1:
        return by_id[0]
    matches = [pair for pair in found if wanted in pair[0].name.casefold()]
    exact = [pair for pair in matches if pair[0].name.casefold() == wanted]
    if len(exact) == 1:
        return exact[0]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise CameraError(
            f'No camera with "{name}" in its name. Cameras found: {names}. '
            "Check the USB cable, or change the camera name in the settings."
        )
    listed = ", ".join(f'"{info.name}" (id {info.unique_id})' for info, _ in matches)
    raise CameraError(
        f'"{name}" matches more than one camera: {listed}. '
        "Give a longer name, or the unique id of the one you want."
    )


def open_camera(
    name: str,
    width: int,
    height: int,
    fps: int,
    *,
    backend: str = "avfoundation",
    controls: CameraControls | None = None,
) -> Camera:
    """Open the camera whose name contains ``name`` (case-insensitive).

    Raises ``CameraError`` with a plain message if there is no such camera (the
    message lists the names found), if the name is ambiguous, if camera access
    is not allowed, or if no frame arrives. It never opens a different camera
    instead. The size and fps actually delivered are in ``camera.size`` and
    ``camera.fps``; they can differ from what was asked for.
    """
    if backend not in BACKENDS:
        raise CameraError(f'Unknown camera backend "{backend}". Use one of: {", ".join(BACKENDS)}.')
    info, device = _match(name, _discover())
    opener = _OPENERS[backend]
    return opener(info, device, int(width), int(height), int(fps), controls)


def _open_avfoundation(
    info: CameraInfo,
    device: Any,
    width: int,
    height: int,
    fps: int,
    controls: CameraControls | None,
) -> Camera:
    return AVFoundationCamera(info, device, width, height, fps, controls=controls)


def _open_opencv(
    info: CameraInfo,
    device: Any,
    width: int,
    height: int,
    fps: int,
    controls: CameraControls | None,
) -> Camera:
    return OpenCVCamera(info, width, height, fps, controls=controls)


_OPENERS: dict[str, Callable[..., Camera]] = {
    "avfoundation": _open_avfoundation,
    "opencv": _open_opencv,
}


# --------------------------------------------------------------------------------------
# AVFoundation capture (the default)
# --------------------------------------------------------------------------------------


def _pixel_buffer_to_bgr(pixel_buffer: Any) -> np.ndarray:
    """Copy a CVPixelBuffer (BGRA, or NV12 '420v'/'420f') into a BGR array."""
    import cv2
    import Quartz

    read_only = Quartz.kCVPixelBufferLock_ReadOnly
    Quartz.CVPixelBufferLockBaseAddress(pixel_buffer, read_only)
    try:
        fmt = Quartz.CVPixelBufferGetPixelFormatType(pixel_buffer)
        if fmt == Quartz.kCVPixelFormatType_32BGRA:
            w = Quartz.CVPixelBufferGetWidth(pixel_buffer)
            h = Quartz.CVPixelBufferGetHeight(pixel_buffer)
            row = Quartz.CVPixelBufferGetBytesPerRow(pixel_buffer)
            base = Quartz.CVPixelBufferGetBaseAddress(pixel_buffer)
            raw = np.frombuffer(base.as_buffer(row * h), np.uint8).reshape(h, row)
            return np.ascontiguousarray(raw[:, : w * 4].reshape(h, w, 4)[:, :, :3])
        if fmt in (
            Quartz.kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            Quartz.kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        ):
            planes = []
            for plane, channels in ((0, 1), (1, 2)):
                w = Quartz.CVPixelBufferGetWidthOfPlane(pixel_buffer, plane)
                h = Quartz.CVPixelBufferGetHeightOfPlane(pixel_buffer, plane)
                row = Quartz.CVPixelBufferGetBytesPerRowOfPlane(pixel_buffer, plane)
                base = Quartz.CVPixelBufferGetBaseAddressOfPlane(pixel_buffer, plane)
                raw = np.frombuffer(base.as_buffer(row * h), np.uint8).reshape(h, row)
                raw = raw[:, : w * channels]
                planes.append(raw if channels == 1 else raw.reshape(h, w, 2))
            return cv2.cvtColorTwoPlane(
                np.ascontiguousarray(planes[0]),
                np.ascontiguousarray(planes[1]),
                cv2.COLOR_YUV2BGR_NV12,
            )
        code = int(fmt).to_bytes(4, "big").decode("ascii", "replace")
        raise CameraError(f'The camera delivered an unexpected pixel format "{code}".')
    finally:
        Quartz.CVPixelBufferUnlockBaseAddress(pixel_buffer, read_only)


def _sample_time(sample_buffer: Any) -> float:
    """Return the frame's capture time on the ``time.monotonic()`` clock.

    On macOS the capture clock (host time) and ``time.monotonic()`` count the
    same seconds, so the frame's own timestamp is used when it is plausible:
    it is closer to the true moment than the time the frame reached Python.
    """
    now = time.monotonic()
    try:
        import CoreMedia

        pts = CoreMedia.CMTimeGetSeconds(
            CoreMedia.CMSampleBufferGetPresentationTimeStamp(sample_buffer)
        )
        clock = CoreMedia.CMClockGetHostTimeClock()
        host = CoreMedia.CMTimeGetSeconds(CoreMedia.CMClockGetTime(clock))
        age = host - pts
        if 0.0 <= age <= 0.5:
            return now - age
    except Exception:  # noqa: BLE001 - any doubt: use the arrival time
        pass
    return now


_delegate_cls: Any = None


def _frame_delegate_class() -> Any:
    """Create (once) the Objective-C class that receives frames."""
    global _delegate_cls
    if _delegate_cls is None:
        import AVFoundation  # noqa: F401 - loads the protocol
        import CoreMedia
        import objc
        from Foundation import NSObject

        protocol = objc.protocolNamed("AVCaptureVideoDataOutputSampleBufferDelegate")

        class DryfireFrameDelegate(NSObject, protocols=[protocol]):
            def captureOutput_didOutputSampleBuffer_fromConnection_(
                self, output, sample_buffer, connection
            ):
                slot = getattr(self, "slot", None)
                if slot is None:
                    return
                try:
                    image = CoreMedia.CMSampleBufferGetImageBuffer(sample_buffer)
                    if image is None:
                        return
                    slot.put(_pixel_buffer_to_bgr(image), _sample_time(sample_buffer))
                except Exception as exc:  # noqa: BLE001 - never raise into AVFoundation
                    slot.fail(f"{type(exc).__name__}: {exc}")

        _delegate_cls = DryfireFrameDelegate
    return _delegate_cls


def _make_dispatch_queue(label: bytes) -> Any:
    """Create a serial dispatch queue (pyobjc's libdispatch wrapper is not installed)."""
    import ctypes

    import objc

    lib = ctypes.CDLL("/usr/lib/libSystem.dylib")
    lib.dispatch_queue_create.restype = ctypes.c_void_p
    lib.dispatch_queue_create.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
    pointer = lib.dispatch_queue_create(label, None)
    if not pointer:
        raise CameraError("Could not create the capture queue.")
    return objc.objc_object(c_void_p=pointer)


def _ensure_camera_permission(wait_s: float = 60.0) -> None:
    """Raise ``CameraError`` unless this process may use the camera."""
    import AVFoundation as AVF

    status = AVF.AVCaptureDevice.authorizationStatusForMediaType_(AVF.AVMediaTypeVideo)
    if status == _AUTH_AUTHORIZED:
        return
    if status == _AUTH_NOT_DETERMINED:
        answered = threading.Event()
        result: dict[str, bool] = {}

        def handler(granted: bool) -> None:
            result["granted"] = bool(granted)
            answered.set()

        AVF.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
            AVF.AVMediaTypeVideo, handler
        )
        if answered.wait(wait_s) and result.get("granted"):
            return
        raise CameraError("Camera access was not granted. " + _PERMISSION_HELP)
    reason = "restricted on this Mac" if status == _AUTH_RESTRICTED else "denied"
    raise CameraError(f"Camera access is {reason}. " + _PERMISSION_HELP)


def _format_table(device: Any) -> list[dict[str, Any]]:
    """Describe the device's formats: size, pixel code and frame-rate ranges."""
    import CoreMedia

    table = []
    for fmt in device.formats() or []:
        desc = fmt.formatDescription()
        dims = CoreMedia.CMVideoFormatDescriptionGetDimensions(desc)
        code = int(CoreMedia.CMFormatDescriptionGetMediaSubType(desc))
        ranges = list(fmt.videoSupportedFrameRateRanges() or [])
        table.append(
            {
                "format": fmt,
                "width": int(dims.width),
                "height": int(dims.height),
                "code": code.to_bytes(4, "big").decode("ascii", "replace"),
                "ranges": ranges,
                "max_fps": max((float(r.maxFrameRate()) for r in ranges), default=0.0),
            }
        )
    return table


def _choose_format(table: list[dict[str, Any]], width: int, height: int, fps: int) -> dict | None:
    """Pick the format closest to the size asked for that can reach ``fps``.

    Size comes first, then frame rate: a C920 offers 1280x720 both as raw video
    limited to 10 fps and as a compressed stream at 30 fps, and only the second
    is of use.
    """
    if not table:
        return None

    def cost(entry: dict[str, Any]) -> tuple[float, float, float]:
        size_miss = abs(entry["width"] - width) + abs(entry["height"] - height)
        fps_short = max(0.0, fps - 0.5 - entry["max_fps"])
        return (size_miss, fps_short, -entry["max_fps"])

    return min(table, key=cost)


def _choose_frame_duration(ranges: list[Any], fps: int) -> Any | None:
    """Return the CMTime frame duration that gives ``fps``, or the nearest the format has."""
    import CoreMedia

    if not ranges:
        return None
    for r in ranges:
        if abs(float(r.maxFrameRate()) - fps) < 0.5:
            return r.minFrameDuration()
    for r in ranges:
        if float(r.minFrameRate()) <= fps <= float(r.maxFrameRate()):
            return CoreMedia.CMTimeMake(1, int(fps))
    best = min(ranges, key=lambda r: abs(float(r.maxFrameRate()) - fps))
    return best.minFrameDuration()


class AVFoundationCamera(_CameraBase):
    """A real camera captured through AVFoundation, selected by unique id."""

    backend = "avfoundation"

    def __init__(
        self,
        info: CameraInfo,
        device: Any,
        width: int,
        height: int,
        fps: int,
        *,
        controls: CameraControls | None = None,
        open_timeout_s: float = 8.0,
        read_timeout_s: float = 1.0,
    ) -> None:
        import AVFoundation as AVF
        import Quartz

        self.info = info
        self.name = info.name
        self.requested = (width, height, fps)
        self.read_timeout_s = read_timeout_s
        self.format_code = ""
        self.notes: list[str] = []
        self._device = device
        self._slot = _FrameSlot()
        self._last_seq = 0
        self._session: Any = None
        self._output: Any = None
        self._delegate: Any = None
        self._queue: Any = None

        _ensure_camera_permission()

        device_input, error = AVF.AVCaptureDeviceInput.deviceInputWithDevice_error_(device, None)
        if device_input is None:
            detail = error.localizedDescription() if error is not None else "no reason given"
            raise CameraError(f'Could not open "{info.name}": {detail}.')
        session = AVF.AVCaptureSession.alloc().init()
        if not session.canAddInput_(device_input):
            raise CameraError(
                f'"{info.name}" cannot be used for capture (is another app using it?).'
            )
        session.addInput_(device_input)

        output = AVF.AVCaptureVideoDataOutput.alloc().init()
        output.setAlwaysDiscardsLateVideoFrames_(True)
        if not session.canAddOutput_(output):
            raise CameraError(f'Could not attach a frame output to "{info.name}".')
        session.addOutput_(output)
        try:
            output.setVideoSettings_(
                {str(Quartz.kCVPixelBufferPixelFormatTypeKey): Quartz.kCVPixelFormatType_32BGRA}
            )
        except Exception as exc:  # noqa: BLE001 - NV12 frames are converted instead
            self.notes.append(f"BGRA output refused ({exc}); converting from the native format")

        self._delegate = _frame_delegate_class().alloc().init()
        self._delegate.slot = self._slot
        self._queue = _make_dispatch_queue(b"dryfire.camera.frames")
        output.setSampleBufferDelegate_queue_(self._delegate, self._queue)
        self._session = session
        self._output = output

        self.fps = float(fps)
        try:
            self._start(width, height, fps)
        except Exception as exc:
            self.close()
            raise CameraError(f'Could not start "{info.name}": {exc}') from exc

        first = self._slot.get_newer(0, open_timeout_s)
        if first is None:
            reason = self._slot.error or "no frame arrived"
            self.close()
            raise CameraError(
                f'"{info.name}" opened but gave no picture within '
                f"{open_timeout_s:.0f} s ({reason}). "
                "Unplug and replug it, and close other apps that use the camera."
            )
        frame = first[1]
        self.size = (int(frame.shape[1]), int(frame.shape[0]))
        if self.size != (width, height):
            self.notes.append(
                f"asked for {width}x{height}, the camera delivers {self.size[0]}x{self.size[1]}"
            )
        self.applied_controls: dict[str, str] = {}
        if controls is not None:
            self.applied_controls = self.set_controls(controls)

    def _start(self, width: int, height: int, fps: int) -> None:
        """Choose the format and frame rate, then start the session."""
        import CoreMedia

        device = self._device
        chosen = None
        try:
            chosen = _choose_format(_format_table(device), width, height, fps)
        except Exception as exc:  # noqa: BLE001
            self.notes.append(f"could not read the camera's formats ({exc})")
        locked = False
        if chosen is not None:
            ok, _error = device.lockForConfiguration_(None)
            locked = bool(ok)
        if locked and chosen is not None:
            try:
                device.setActiveFormat_(chosen["format"])
                self.format_code = chosen["code"]
                duration = _choose_frame_duration(chosen["ranges"], fps)
                if duration is not None:
                    device.setActiveVideoMinFrameDuration_(duration)
                    device.setActiveVideoMaxFrameDuration_(duration)
                    seconds = float(CoreMedia.CMTimeGetSeconds(duration))
                    if seconds > 0:
                        self.fps = 1.0 / seconds
            except Exception as exc:  # noqa: BLE001
                self.notes.append(f"could not set the format or frame rate ({exc})")
        elif chosen is not None:
            self.notes.append("could not lock the camera to set its format; using its default")
        # Start before unlocking, so the session keeps the format chosen above.
        self._session.startRunning()
        if locked:
            device.unlockForConfiguration()
        if abs(self.fps - fps) > 0.5:
            self.notes.append(f"asked for {fps} fps, the camera format gives {self.fps:.1f}")

    @property
    def frames_delivered(self) -> int:
        """How many frames the camera has delivered so far (read or not)."""
        return self._slot.seq

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Wait for the next new frame; ``(False, None, now)`` if none comes in time."""
        got = self._slot.get_newer(self._last_seq, self.read_timeout_s)
        if got is None:
            return False, None, time.monotonic()
        self._last_seq, frame, t = got
        return True, frame, t

    def capabilities(self) -> dict[str, list[str]]:
        """Return which of "auto" and "locked" the device accepts for each control."""
        device = self._device
        checks = {
            "exposure": device.isExposureModeSupported_,
            "focus": device.isFocusModeSupported_,
            "white_balance": device.isWhiteBalanceModeSupported_,
        }
        out: dict[str, list[str]] = {}
        for name, supported in checks.items():
            values = []
            try:
                if supported(_MODE_CONTINUOUS) or supported(_MODE_AUTO_ONCE):
                    values.append("auto")
                if supported(_MODE_LOCKED):
                    values.append("locked")
            except Exception:  # noqa: BLE001
                values = []
            out[name] = values
        return out

    def set_controls(self, controls: CameraControls) -> dict[str, str]:
        """Apply what the device supports; report each as applied or "unsupported"."""
        device = self._device
        table = {
            "exposure": (device.isExposureModeSupported_, device.setExposureMode_),
            "focus": (device.isFocusModeSupported_, device.setFocusMode_),
            "white_balance": (device.isWhiteBalanceModeSupported_, device.setWhiteBalanceMode_),
        }
        wanted = controls.items()
        result: dict[str, str] = {}
        for name, value in wanted:
            if value not in _CONTROL_VALUES:
                raise CameraError(f'{name} must be "auto" or "locked", not "{value}".')
        if not wanted:
            return result
        ok, _error = device.lockForConfiguration_(None)
        if not ok:
            return {name: "unsupported" for name, _ in wanted}
        try:
            for name, value in wanted:
                supported, setter = table[name]
                auto_modes = (_MODE_CONTINUOUS, _MODE_AUTO_ONCE)
                modes = (_MODE_LOCKED,) if value == "locked" else auto_modes
                result[name] = "unsupported"
                for mode in modes:
                    try:
                        if supported(mode):
                            setter(mode)
                            result[name] = value
                            break
                    except Exception:  # noqa: BLE001
                        continue
        finally:
            device.unlockForConfiguration()
        return result

    def close(self) -> None:
        """Stop capture and release the device."""
        session, output = self._session, self._output
        self._session = None
        self._output = None
        if output is not None:
            try:
                output.setSampleBufferDelegate_queue_(None, None)
            except Exception:  # noqa: BLE001
                pass
        if session is not None:
            try:
                session.stopRunning()
            except Exception:  # noqa: BLE001
                pass
        if self._delegate is not None:
            self._delegate.slot = None


# --------------------------------------------------------------------------------------
# OpenCV capture (explicit fallback only)
# --------------------------------------------------------------------------------------


class OpenCVCamera(_CameraBase):
    """A real camera read through OpenCV by index (``backend="opencv"`` only).

    The index is worked out in this process from the same device list, in the
    same order, that OpenCV uses. Unlike the AVFoundation camera there is no way
    to confirm afterwards which device OpenCV really opened, which is why this
    is not the default. A reader thread keeps only the newest frame.
    """

    backend = "opencv"

    def __init__(
        self,
        info: CameraInfo,
        width: int,
        height: int,
        fps: int,
        *,
        controls: CameraControls | None = None,
        open_timeout_s: float = 8.0,
        read_timeout_s: float = 1.0,
    ) -> None:
        import cv2

        if info.index is None:
            raise CameraError(
                f'OpenCV does not list "{info.name}", '
                "so it cannot be opened with the opencv backend."
            )
        _ensure_camera_permission()
        self.info = info
        self.name = info.name
        self.requested = (width, height, fps)
        self.read_timeout_s = read_timeout_s
        self.notes: list[str] = [f"opened through OpenCV index {info.index} (device not verified)"]
        self._slot = _FrameSlot()
        self._last_seq = 0
        self._stop = threading.Event()
        self._cap = cv2.VideoCapture(info.index, cv2.CAP_AVFOUNDATION)
        if not self._cap.isOpened():
            raise CameraError(f'OpenCV could not open "{info.name}" (index {info.index}).')
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        reported = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = reported if reported > 0 else float(fps)
        self._thread = threading.Thread(
            target=self._pump, name="dryfire-opencv-camera", daemon=True
        )
        self._thread.start()
        first = self._slot.get_newer(0, open_timeout_s)
        if first is None:
            self.close()
            raise CameraError(f'"{info.name}" gave no picture through OpenCV (index {info.index}).')
        frame = first[1]
        self.size = (int(frame.shape[1]), int(frame.shape[0]))
        self.applied_controls: dict[str, str] = {}
        if controls is not None:
            self.applied_controls = self.set_controls(controls)

    def _pump(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            t = time.monotonic()
            if ok and frame is not None:
                self._slot.put(frame, t)
            else:
                time.sleep(0.005)

    @property
    def frames_delivered(self) -> int:
        """How many frames the camera has delivered so far (read or not)."""
        return self._slot.seq

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Wait for the next new frame; ``(False, None, now)`` if none comes in time."""
        got = self._slot.get_newer(self._last_seq, self.read_timeout_s)
        if got is None:
            return False, None, time.monotonic()
        self._last_seq, frame, t = got
        return True, frame, t

    def set_controls(self, controls: CameraControls) -> dict[str, str]:
        """Try OpenCV's properties; on macOS they are normally all refused."""
        import cv2

        props = {
            "exposure": cv2.CAP_PROP_AUTO_EXPOSURE,
            "focus": cv2.CAP_PROP_AUTOFOCUS,
            "white_balance": cv2.CAP_PROP_AUTO_WB,
        }
        result = {}
        for name, value in controls.items():
            if value not in _CONTROL_VALUES:
                raise CameraError(f'{name} must be "auto" or "locked", not "{value}".')
            accepted = bool(self._cap.set(props[name], 1 if value == "auto" else 0))
            result[name] = value if accepted else "unsupported"
        return result

    def close(self) -> None:
        """Stop the reader thread and release the device."""
        self._stop.set()
        thread = getattr(self, "_thread", None)
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None


# --------------------------------------------------------------------------------------
# Cameras that need no hardware
# --------------------------------------------------------------------------------------

FrameSource = Iterable[np.ndarray] | Callable[[int, float], np.ndarray | None]


class FakeCamera(_CameraBase):
    """A camera fed from memory, for tests and ``--fake`` runs.

    ``frames`` is a list of BGR frames, any iterator or generator of frames, or
    a callable ``fn(index, t)`` that returns the frame for that index and time
    (``None`` to end). With ``realtime=False`` (the default) ``read()`` never
    waits and frame ``n`` is stamped ``start + n / fps``, so tests are fast and
    exact. With ``realtime=True`` frames are paced at ``fps`` and stamped with
    the real ``time.monotonic()``. ``loop=True`` replays a list for ever.
    """

    def __init__(
        self,
        frames: FrameSource,
        fps: float = 30.0,
        *,
        realtime: bool = False,
        loop: bool = False,
        size: tuple[int, int] | None = None,
        start_time: float | None = None,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be above zero")
        self.fps = float(fps)
        self.realtime = realtime
        self.name = "fake"
        self.notes: list[str] = []
        self._start = time.monotonic() if start_time is None else float(start_time)
        self._index = 0
        self._closed = False
        self._pending: list[np.ndarray] = []
        self._fn: Callable[[int, float], np.ndarray | None] | None = None
        self._iter: Iterator[np.ndarray] | None = None
        self._loop_frames: list[np.ndarray] | None = None
        if callable(frames):
            if loop:
                raise ValueError("loop only applies to a list of frames")
            self._fn = frames
        elif loop:
            self._loop_frames = list(frames)
            if not self._loop_frames:
                raise ValueError("cannot loop an empty list of frames")
        else:
            self._iter = iter(frames)
        if size is not None:
            self.size = (int(size[0]), int(size[1]))
        else:
            first = self._produce(0)
            if first is not None:
                self._pending.append(first)
                self.size = (int(first.shape[1]), int(first.shape[0]))

    def _frame_time(self, index: int) -> float:
        return self._start + index / self.fps

    def _produce(self, index: int) -> np.ndarray | None:
        if self._fn is not None:
            return self._fn(index, self._frame_time(index))
        if self._loop_frames is not None:
            return self._loop_frames[index % len(self._loop_frames)]
        assert self._iter is not None
        return next(self._iter, None)

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Return the next frame, or ``(False, None, t)`` when there are no more."""
        if self._closed:
            return False, None, time.monotonic()
        frame = self._pending.pop() if self._pending else self._produce(self._index)
        if frame is None:
            self._closed = True
            return False, None, self._frame_time(self._index)
        t = self._frame_time(self._index)
        self._index += 1
        if self.realtime:
            delay = t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            t = time.monotonic()
        return True, frame, t

    def close(self) -> None:
        """End the stream; later reads return ``(False, None, t)``."""
        self._closed = True


class VideoFileCamera(_CameraBase):
    """Plays a recorded clip as if it were a camera.

    ``realtime=True`` (the default) paces frames at the clip's frame rate and
    stamps them with the real ``time.monotonic()``; ``realtime=False`` returns
    them as fast as they decode, stamped ``start + n / fps``. ``fps`` overrides
    the rate stored in the file. ``loop=True`` starts again at the end.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        realtime: bool = True,
        loop: bool = False,
        fps: float | None = None,
    ) -> None:
        import cv2

        self.path = Path(path)
        if not self.path.is_file():
            raise CameraError(f"Video file not found: {self.path}")
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise CameraError(f"Could not open the video file: {self.path}")
        file_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = float(fps) if fps else (file_fps if 1.0 <= file_fps <= 1000.0 else 30.0)
        self.size = (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.realtime = realtime
        self.loop = loop
        self.name = self.path.name
        self.notes: list[str] = []
        self._start = time.monotonic()
        self._index = 0

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Return the next frame of the clip, or ``(False, None, t)`` at the end."""
        import cv2

        t = self._start + self._index / self.fps
        if self._cap is None:
            return False, None, t
        ok, frame = self._cap.read()
        if not ok and self.loop and self._index > 0:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None, t
        self._index += 1
        if self.realtime:
            delay = t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            t = time.monotonic()
        return True, frame, t

    def close(self) -> None:
        """Close the file."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
