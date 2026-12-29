"""Camera tests. No real camera is opened: discovery is replaced, frames are made up."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import pytest

from dryfire import camera
from dryfire.camera import (
    Camera,
    CameraControls,
    CameraError,
    CameraInfo,
    FakeCamera,
    VideoFileCamera,
    open_camera,
)


def _frame(value: int, size: tuple[int, int] = (64, 48)) -> np.ndarray:
    return np.full((size[1], size[0], 3), value, np.uint8)


# ----------------------------------------------------------------------------- FakeCamera


def test_fake_camera_plays_a_list_in_order_with_exact_times():
    cam = FakeCamera([_frame(1), _frame(2), _frame(3)], fps=50, start_time=100.0)
    assert cam.size == (64, 48)
    assert cam.fps == 50
    assert isinstance(cam, Camera)
    seen = []
    while True:
        ok, frame, t = cam.read()
        if not ok:
            assert frame is None
            break
        seen.append((int(frame[0, 0, 0]), t))
    assert [v for v, _ in seen] == [1, 2, 3]
    assert [t for _, t in seen] == pytest.approx([100.0, 100.02, 100.04])
    assert cam.read()[0] is False


def test_fake_camera_accepts_a_generator():
    def gen():
        for i in range(4):
            yield _frame(10 + i, (32, 20))

    cam = FakeCamera(gen(), fps=30)
    assert cam.size == (32, 20)
    values = []
    for _ in range(4):
        ok, frame, _t = cam.read()
        assert ok
        values.append(int(frame[0, 0, 0]))
    assert values == [10, 11, 12, 13]
    assert cam.read()[0] is False


def test_fake_camera_accepts_a_callable_given_index_and_time():
    calls = []

    def make(index: int, t: float):
        calls.append((index, t))
        return _frame(index) if index < 3 else None

    cam = FakeCamera(make, fps=10, start_time=5.0)
    frames = [cam.read() for _ in range(4)]
    assert [ok for ok, _, _ in frames] == [True, True, True, False]
    assert [int(f[0, 0, 0]) for ok, f, _ in frames if ok] == [0, 1, 2]
    assert [t for ok, _, t in frames if ok] == pytest.approx([5.0, 5.1, 5.2])
    # Each index is asked for once, with the time its frame will carry.
    assert [i for i, _ in calls] == [0, 1, 2, 3]
    assert [t for _, t in calls] == pytest.approx([5.0, 5.1, 5.2, 5.3])


def test_fake_camera_loop_and_close():
    cam = FakeCamera([_frame(1), _frame(2)], loop=True)
    values = [int(cam.read()[1][0, 0, 0]) for _ in range(5)]
    assert values == [1, 2, 1, 2, 1]
    cam.close()
    assert cam.read()[0] is False
    cam.close()  # twice is fine


def test_fake_camera_empty_and_bad_arguments():
    cam = FakeCamera([])
    assert cam.size == (0, 0)
    assert cam.read()[0] is False
    with pytest.raises(ValueError):
        FakeCamera([_frame(1)], fps=0)
    with pytest.raises(ValueError):
        FakeCamera([], loop=True)


def test_fake_camera_explicit_size_does_not_touch_the_source():
    calls = []

    def make(index: int, t: float):
        calls.append(index)
        return _frame(0)

    cam = FakeCamera(make, size=(640, 360))
    assert cam.size == (640, 360)
    assert calls == []


def test_fake_camera_realtime_paces_and_stamps_with_the_clock():
    cam = FakeCamera([_frame(i) for i in range(4)], fps=50, realtime=True)
    start = time.monotonic()
    stamps = []
    for _ in range(4):
        ok, _frame_, t = cam.read()
        assert ok
        stamps.append(t)
    elapsed = time.monotonic() - start
    assert elapsed >= 0.05  # three gaps of 20 ms, less the head start of creating it
    assert all(start <= t <= time.monotonic() for t in stamps)
    assert stamps == sorted(stamps)


def test_fake_camera_works_as_a_context_manager():
    with FakeCamera([_frame(1)]) as cam:
        assert cam.read()[0]
    assert cam.read()[0] is False


# ------------------------------------------------------------------------ VideoFileCamera


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (96, 64))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write an MJPG test clip")
    for i in range(6):
        writer.write(_frame(30 * (i + 1), (96, 64)))
    writer.release()
    return path


def test_video_file_camera_fast_playback(clip):
    cam = VideoFileCamera(clip, realtime=False)
    assert cam.size == (96, 64)
    assert cam.fps == pytest.approx(20.0)
    assert isinstance(cam, Camera)
    values, stamps = [], []
    while True:
        ok, frame, t = cam.read()
        if not ok:
            break
        assert frame.shape == (64, 96, 3)
        values.append(float(frame.mean()))
        stamps.append(t)
    assert len(values) == 6
    assert values == pytest.approx([30, 60, 90, 120, 150, 180], abs=4)
    assert np.diff(stamps) == pytest.approx([0.05] * 5)
    cam.close()
    assert cam.read()[0] is False
    cam.close()


def test_video_file_camera_realtime_paces(clip):
    cam = VideoFileCamera(clip, realtime=True, fps=50)
    start = time.monotonic()
    count = 0
    while cam.read()[0]:
        count += 1
    assert count == 6
    assert time.monotonic() - start >= 0.08  # five gaps of 20 ms, with slack


def test_video_file_camera_loops(clip):
    cam = VideoFileCamera(clip, realtime=False, loop=True)
    values = []
    for _ in range(8):
        ok, frame, _t = cam.read()
        assert ok
        values.append(float(frame.mean()))
    assert values[6] == pytest.approx(values[0], abs=1)
    assert values[7] == pytest.approx(values[1], abs=1)


def test_video_file_camera_missing_or_bad_file(tmp_path):
    with pytest.raises(CameraError, match="not found"):
        VideoFileCamera(tmp_path / "nope.mp4")
    bad = tmp_path / "bad.avi"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(CameraError, match="Could not open"):
        VideoFileCamera(bad)


# ---------------------------------------------------------------- open_camera (no devices)

C920 = CameraInfo("HD Pro Webcam C920", "0x144000046d08e5", 0, "UVC Camera", "External")
MACBOOK = CameraInfo("MacBook Pro Camera", "BUILTIN-0001", 1, "MacBook Pro Camera", "BuiltIn")
IPHONE = CameraInfo("Example iPhone Camera", "IPHONE-1", None, "iPhone", "Continuity")


@pytest.fixture
def fake_devices(monkeypatch):
    """Replace discovery and both openers; return the list of opener calls."""
    devices = [(C920, "dev-c920"), (MACBOOK, "dev-macbook"), (IPHONE, "dev-iphone")]
    monkeypatch.setattr(camera, "_discover", lambda: list(devices))
    calls = []

    def opener(backend):
        def _open(info, device, width, height, fps, controls):
            calls.append((backend, info, device, width, height, fps, controls))
            return FakeCamera([_frame(0, (width, height))], fps=fps)

        return _open

    monkeypatch.setitem(camera._OPENERS, "avfoundation", opener("avfoundation"))
    monkeypatch.setitem(camera._OPENERS, "opencv", opener("opencv"))
    return calls


def test_list_cameras_returns_the_infos(fake_devices):
    assert camera.list_cameras() == [C920, MACBOOK, IPHONE]


def test_open_camera_unknown_name_lists_what_was_found(fake_devices):
    with pytest.raises(CameraError) as excinfo:
        open_camera("Brio 4K", 1280, 720, 30)
    message = str(excinfo.value)
    assert "Brio 4K" in message
    for name in ("HD Pro Webcam C920", "MacBook Pro Camera", "iPhone Camera"):
        assert name in message
    assert fake_devices == []  # nothing was opened instead


def test_open_camera_with_no_cameras_at_all(monkeypatch):
    monkeypatch.setattr(camera, "_discover", lambda: [])
    with pytest.raises(CameraError, match="Cameras found: none"):
        open_camera("C920", 1280, 720, 30)


def test_open_camera_matches_a_case_insensitive_substring(fake_devices):
    cam = open_camera("c920", 1280, 720, 30)
    assert cam.size == (1280, 720)
    assert len(fake_devices) == 1
    backend, info, device, width, height, fps, controls = fake_devices[0]
    assert (backend, info, device) == ("avfoundation", C920, "dev-c920")
    assert (width, height, fps, controls) == (1280, 720, 30, None)


def test_open_camera_passes_backend_and_controls(fake_devices):
    controls = CameraControls(exposure="locked")
    open_camera("HD Pro Webcam C920", 640, 480, 15, backend="opencv", controls=controls)
    assert fake_devices[0][0] == "opencv"
    assert fake_devices[0][6] is controls
    with pytest.raises(CameraError, match="Unknown camera backend"):
        open_camera("C920", 640, 480, 15, backend="quicktime")


def test_open_camera_refuses_an_ambiguous_name(fake_devices):
    with pytest.raises(CameraError, match="more than one camera"):
        open_camera("camera", 1280, 720, 30)  # MacBook and iPhone both match
    assert fake_devices == []


def test_open_camera_prefers_an_exact_name_and_accepts_a_unique_id(monkeypatch, fake_devices):
    short = CameraInfo("C920", "SHORT-1", 2)
    monkeypatch.setattr(
        camera, "_discover", lambda: [(C920, "dev-c920"), (short, "dev-short")]
    )
    open_camera("c920", 1280, 720, 30)
    assert fake_devices[-1][2] == "dev-short"
    open_camera("0x144000046D08E5", 1280, 720, 30)
    assert fake_devices[-1][2] == "dev-c920"


def test_open_camera_empty_name(fake_devices):
    with pytest.raises(CameraError, match="No camera name"):
        open_camera("  ", 1280, 720, 30)


def test_camera_controls_items_and_default_answers():
    controls = CameraControls(exposure="locked", focus="auto")
    assert controls.items() == [("exposure", "locked"), ("focus", "auto")]
    cam = FakeCamera([_frame(1)])
    assert cam.set_controls(controls) == {"exposure": "unsupported", "focus": "unsupported"}
    assert cam.capabilities() == {"exposure": [], "focus": [], "white_balance": []}


# ------------------------------------------------------------------- newest-frame-only slot


def test_frame_slot_returns_only_the_newest_frame():
    slot = camera._FrameSlot()
    assert slot.get_newer(0, 0.01) is None
    for i in range(1, 6):
        slot.put(_frame(i), float(i))
    seq, frame, t = slot.get_newer(0, 0.01)
    assert (seq, int(frame[0, 0, 0]), t) == (5, 5, 5.0)  # frames 1 to 4 were skipped
    assert slot.get_newer(seq, 0.01) is None  # nothing newer yet: never the same frame twice


def test_frame_slot_wakes_a_waiting_reader():
    slot = camera._FrameSlot()
    threading.Timer(0.05, lambda: slot.put(_frame(9), 1.5)).start()
    start = time.monotonic()
    got = slot.get_newer(0, 2.0)
    assert got is not None and got[0] == 1 and got[2] == 1.5
    assert time.monotonic() - start < 1.0


# -------------------------------------------------------------- format choice (plain data)


class _Range:
    def __init__(self, low: float, high: float) -> None:
        self._low, self._high = low, high

    def minFrameRate(self):  # noqa: N802 - mirrors the AVFoundation name
        return self._low

    def maxFrameRate(self):  # noqa: N802
        return self._high

    def minFrameDuration(self):  # noqa: N802
        return ("duration", self._high)


def _entry(width, height, code, rates):
    ranges = [_Range(r, r) for r in rates]
    return {
        "format": f"{width}x{height}-{code}",
        "width": width,
        "height": height,
        "code": code,
        "ranges": ranges,
        "max_fps": max(rates),
    }


C920_FORMATS = [
    _entry(640, 480, "yuvs", [30, 24, 15]),
    _entry(640, 480, "420v", [30, 24, 15]),
    _entry(1280, 720, "yuvs", [10, 7.5, 5]),  # raw 720p only reaches 10 fps on a C920
    _entry(1280, 720, "420v", [30.00003, 24, 15]),
    _entry(1920, 1080, "420v", [30.00003, 24, 15]),
]


def test_choose_format_takes_the_size_asked_for_at_a_usable_frame_rate():
    chosen = camera._choose_format(C920_FORMATS, 1280, 720, 30)
    assert chosen["format"] == "1280x720-420v"
    assert camera._choose_format(C920_FORMATS, 1920, 1080, 30)["format"] == "1920x1080-420v"
    # A size the camera does not have: the nearest one, not an error.
    assert camera._choose_format(C920_FORMATS, 1300, 700, 30)["format"] == "1280x720-420v"
    assert camera._choose_format([], 1280, 720, 30) is None


def test_choose_frame_duration_picks_the_matching_rate():
    ranges = C920_FORMATS[3]["ranges"]
    assert camera._choose_frame_duration(ranges, 30) == ("duration", 30.00003)
    assert camera._choose_frame_duration(ranges, 24) == ("duration", 24)
    assert camera._choose_frame_duration(ranges, 60) == ("duration", 30.00003)  # nearest
    assert camera._choose_frame_duration([], 30) is None


# ------------------------------------- macOS frame conversion, on buffers made in memory

Quartz = pytest.importorskip("Quartz")
CoreMedia = pytest.importorskip("CoreMedia")


def _bgra_buffer(width: int, height: int, bgr: np.ndarray):
    err, pb = Quartz.CVPixelBufferCreate(
        None, width, height, Quartz.kCVPixelFormatType_32BGRA, None, None
    )
    assert err == 0
    Quartz.CVPixelBufferLockBaseAddress(pb, 0)
    row = Quartz.CVPixelBufferGetBytesPerRow(pb)
    base = Quartz.CVPixelBufferGetBaseAddress(pb)
    raw = np.frombuffer(base.as_buffer(row * height), np.uint8).reshape(height, row)
    raw[:] = 77  # padding bytes must not leak into the picture
    view = raw[:, : width * 4].reshape(height, width, 4)
    view[:, :, :3] = bgr
    view[:, :, 3] = 255
    Quartz.CVPixelBufferUnlockBaseAddress(pb, 0)
    return pb


def test_pixel_buffer_bgra_becomes_the_same_bgr_picture():
    rng = np.random.default_rng(1)
    width, height = 322, 200  # a width that forces padded rows
    picture = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    out = camera._pixel_buffer_to_bgr(_bgra_buffer(width, height, picture))
    assert out.shape == (height, width, 3)
    assert out.flags["C_CONTIGUOUS"]
    assert np.array_equal(out, picture)


def test_pixel_buffer_nv12_is_converted_to_bgr():
    width, height = 320, 240
    err, pb = Quartz.CVPixelBufferCreate(
        None, width, height, Quartz.kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, None, None
    )
    assert err == 0
    Quartz.CVPixelBufferLockBaseAddress(pb, 0)
    for plane, value in ((0, 81), (1, None)):
        h = Quartz.CVPixelBufferGetHeightOfPlane(pb, plane)
        row = Quartz.CVPixelBufferGetBytesPerRowOfPlane(pb, plane)
        base = Quartz.CVPixelBufferGetBaseAddressOfPlane(pb, plane)
        raw = np.frombuffer(base.as_buffer(row * h), np.uint8).reshape(h, row)
        if value is not None:
            raw[:] = value  # luma of a saturated red
        else:
            raw[:, 0::2] = 90  # Cb
            raw[:, 1::2] = 240  # Cr
    Quartz.CVPixelBufferUnlockBaseAddress(pb, 0)
    out = camera._pixel_buffer_to_bgr(pb)
    assert out.shape == (height, width, 3)
    b, g, r = (float(out[:, :, i].mean()) for i in range(3))
    assert r > 200 and g < 60 and b < 60  # red, in BGR order


def test_frame_delegate_puts_a_converted_frame_in_the_slot():
    picture = np.zeros((48, 64, 3), np.uint8)
    picture[10, 20] = (1, 2, 3)
    pb = _bgra_buffer(64, 48, picture)
    err, desc = CoreMedia.CMVideoFormatDescriptionCreateForImageBuffer(None, pb, None)
    assert err == 0
    timing = CoreMedia.CMSampleTimingInfo()
    timing.duration = CoreMedia.CMTimeMake(1, 30)
    # The frame is stamped here. The check below is against this moment, not against the
    # call further down: building the sample buffer and the delegate class took over 50 ms
    # on an Intel Mac, which failed a window taken from the later call.
    stamped = time.monotonic()
    timing.presentationTimeStamp = CoreMedia.CMClockGetTime(CoreMedia.CMClockGetHostTimeClock())
    timing.decodeTimeStamp = CoreMedia.kCMTimeInvalid
    err, sample = CoreMedia.CMSampleBufferCreateReadyWithImageBuffer(None, pb, desc, timing, None)
    assert err == 0

    delegate = camera._frame_delegate_class().alloc().init()
    slot = camera._FrameSlot()
    delegate.slot = slot
    delegate.captureOutput_didOutputSampleBuffer_fromConnection_(None, sample, None)
    after = time.monotonic()
    got = slot.get_newer(0, 0.1)
    assert got is not None and slot.error is None
    _seq, frame, t = got
    assert np.array_equal(frame, picture)
    assert stamped - 0.05 <= t <= after  # the frame's own capture time, on the monotonic clock

    delegate.slot = None  # after close(): late frames are ignored, not an error
    delegate.captureOutput_didOutputSampleBuffer_fromConnection_(None, sample, None)
    assert slot.seq == 1


def test_dispatch_queue_can_be_created():
    queue = camera._make_dispatch_queue(b"dryfire.test")
    assert "dispatch_queue" in type(queue).__name__ or "dispatch_queue" in repr(queue)
