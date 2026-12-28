"""camcheck tests: the tool is driven with fake cameras and a fake marker window."""

from __future__ import annotations

import json

import numpy as np
import pytest
from test_calibration import SCREEN, camera_view, screen_picture

from dryfire.calibration import MARKER_COUNT, Calibration
from dryfire.camera import CameraError, CameraInfo, FakeCamera
from dryfire.tools import camcheck

C920 = CameraInfo("HD Pro Webcam C920", "0x144000046d08e5", 0, "UVC Camera", "External")


def _list():
    return [C920, CameraInfo("MacBook Pro Camera", "BUILTIN-0001", 1)]


def _opener(frame: np.ndarray, fps: float = 200.0, calls: list | None = None):
    def open_fn(name, width, height, fps_asked, *, backend="avfoundation"):
        if calls is not None:
            calls.append((name, width, height, fps_asked, backend))
        return FakeCamera(lambda i, t: frame, fps=fps, realtime=True)

    return open_fn


def _fake_show(shown: list):
    def show(display: int):
        shown.append(("open", display))
        return SCREEN, lambda: shown.append("pump"), lambda: shown.append("close")

    return show


def _read(out):
    return json.loads((out / "camcheck.json").read_text()), (out / "camcheck.txt").read_text()


def test_parser_defaults_name_the_c920():
    args = camcheck.build_parser().parse_args(["--out", "x"])
    assert args.camera == "HD Pro Webcam C920"
    assert (args.width, args.height, args.fps) == (1280, 720, 30)
    assert args.seconds == 3.0 and not args.calibrate and args.backend == "avfoundation"


def test_plain_check_measures_and_writes_everything(tmp_path):
    out = tmp_path / "result"
    calls: list = []
    frame = np.full((72, 128, 3), 120, np.uint8)
    code = camcheck.run(
        ["--out", str(out), "--camera", "c920", "--seconds", "0.3"],
        open_fn=_opener(frame, calls=calls),
        list_fn=_list,
        watchdog=False,
    )
    assert code == 0
    assert calls == [("c920", 1280, 720, 30, "avfoundation")]
    data, text = _read(out)
    assert data["ok"] is True and data["error"] is None and data["stage"] == "done"
    assert [c["name"] for c in data["cameras"]] == ["HD Pro Webcam C920", "MacBook Pro Camera"]
    assert data["opened"]["size"] == [128, 72]
    assert data["measure"]["size"] == [128, 72]
    assert 120 < data["measure"]["fps"] < 260  # the fake camera runs at 200 fps
    assert data["measure"]["frames"] > 20
    assert data["measure"]["mean_brightness"] == pytest.approx(120, abs=1)
    for name in ("frame_first.jpg", "frame_middle.jpg", "frame_last.jpg"):
        assert name in data["measure"]["saved"]
        assert (out / name).stat().st_size > 0
    assert "calibration" not in data
    assert "Result:   OK" in text
    assert "HD Pro Webcam C920" in text and "128x72" in text


def test_unknown_camera_is_written_to_the_files(tmp_path):
    def open_fn(*args, **kwargs):
        raise CameraError('No camera with "Brio" in its name. Cameras found: "MacBook Pro Camera".')

    code = camcheck.run(
        ["--out", str(tmp_path), "--camera", "Brio"], open_fn=open_fn, list_fn=_list, watchdog=False
    )
    assert code == 1
    data, text = _read(tmp_path)
    assert data["ok"] is False
    assert 'No camera with "Brio"' in data["error"]
    assert data["finished"] and data["stage"].startswith("opening")
    assert "Result:   FAILED" in text and 'No camera with "Brio"' in text
    assert "MacBook Pro Camera" in text  # the list of cameras is still there


def test_unexpected_crash_is_written_with_details(tmp_path):
    def list_fn():
        raise RuntimeError("boom")

    code = camcheck.run(["--out", str(tmp_path)], list_fn=list_fn, watchdog=False)
    assert code == 1
    data, text = _read(tmp_path)
    assert data["error"] == "RuntimeError: boom"
    assert "Traceback" in data["traceback"]
    assert "boom" in text


def test_camera_that_gives_no_frames_fails_cleanly(tmp_path):
    code = camcheck.run(
        ["--out", str(tmp_path), "--seconds", "0.2"],
        open_fn=lambda *a, **k: FakeCamera([], size=(1280, 720)),
        list_fn=_list,
        watchdog=False,
    )
    assert code == 1
    data, _text = _read(tmp_path)
    assert "cannot measure" in data["error"]


def test_calibrate_saves_frames_and_a_loadable_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(camcheck, "SETTLE_S", 0.05)
    shown: list = []
    view = camera_view(screen_picture(), seed=3)
    code = camcheck.run(
        ["--out", str(tmp_path), "--seconds", "0.2", "--calibrate", "--display", "1", "--lock"],
        open_fn=_opener(view),
        list_fn=_list,
        show=_fake_show(shown),
        watchdog=False,
    )
    data, text = _read(tmp_path)
    assert code == 0, data["error"]
    calib = data["calibration"]
    assert calib["ok"] and calib["display"] == 1 and calib["screen_size"] == list(SCREEN)
    assert calib["markers_seen"] == MARKER_COUNT and calib["attempts"] == 1
    assert calib["reproj_error_px"] < 3.0
    assert len(calib["screen_corners_cam"]) == 4
    for name in ("calibration_frame.jpg", "calibration_annotated.jpg", "calibration.json"):
        assert name in calib["saved"] and (tmp_path / name).stat().st_size > 0
    loaded = Calibration.load(tmp_path / "calibration.json", SCREEN)
    assert loaded is not None and loaded.camera_size == (1280, 720)
    assert shown[0] == ("open", 1) and shown[-1] == "close" and "pump" in shown
    # A fake camera has no controls: --lock reports that rather than failing.
    assert data["opened"]["locked"] == {"exposure": "unsupported", "focus": "unsupported"}
    assert "Calibration on display 1 (2560x1440 px): OK" in text
    assert "exposure: unsupported" in text


def test_calibrate_failure_closes_the_window_and_reports_why(tmp_path, monkeypatch):
    monkeypatch.setattr(camcheck, "SETTLE_S", 0.02)
    shown: list = []
    blank = np.full((720, 1280, 3), 80, np.uint8)
    code = camcheck.run(
        ["--out", str(tmp_path), "--seconds", "0.2", "--calibrate"],
        open_fn=_opener(blank),
        list_fn=_list,
        show=_fake_show(shown),
        watchdog=False,
    )
    assert code == 1
    data, text = _read(tmp_path)
    assert data["error"].startswith("Calibration failed: No markers seen")
    assert data["calibration"]["attempts"] == camcheck.CALIBRATION_ATTEMPTS
    assert not (tmp_path / "calibration.json").exists()
    assert (tmp_path / "calibration_annotated.jpg").exists()  # evidence of what was seen
    assert shown.count("close") == 1
    assert "FAILED" in text and "No markers seen" in text
    assert data["measure"]["frames"] > 0  # the earlier stage's result is kept


def test_window_closes_even_if_the_camera_dies_mid_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(camcheck, "SETTLE_S", 0.0)
    shown: list = []
    with pytest.raises(CameraError, match="stopped giving frames"):
        camcheck.calibrate(FakeCamera([], size=(1280, 720)), tmp_path, 0, _fake_show(shown))
    assert shown[-1] == "close"


def test_marker_window_opens_draws_and_closes_on_the_dummy_display():
    import pygame

    size, pump, close = camcheck.show_markers_fullscreen(0)
    try:
        assert size[0] >= 200 and size[1] >= 120
        pump()
        surface = pygame.display.get_surface()
        assert tuple(surface.get_at((0, 0)))[:3] == (255, 255, 255)
    finally:
        close()
    assert not pygame.display.get_init()
    with pytest.raises(CameraError, match="no display 9"):
        camcheck.show_markers_fullscreen(9)


def test_watchdog_writes_the_reason_and_ends_the_process(tmp_path, monkeypatch):
    exits: list[int] = []
    monkeypatch.setattr(camcheck.os, "_exit", exits.append)
    report = {"started": "now", "stage": 'opening "HD Pro Webcam C920"', "error": None}
    timer = camcheck._start_watchdog(tmp_path, report, 0.05)
    timer.join(2.0)
    assert exits == [camcheck.EXIT_TIMEOUT]
    data, text = _read(tmp_path)
    assert data["error"].startswith("Timed out after 0 s during: opening")
    assert "Timed out" in text and "FAILED" in text


def test_unfinished_report_says_where_it_stopped(tmp_path):
    """If the process is killed outright, the files from the last stage must tell the story."""
    report = {"started": "now", "finished": None, "error": None, "stage": "measuring for 3.0 s"}
    camcheck.write_report(tmp_path, report)
    text = (tmp_path / "camcheck.txt").read_text()
    assert "NOT FINISHED (last stage: measuring for 3.0 s)" in text
