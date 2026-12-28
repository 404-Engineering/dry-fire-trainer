"""The unattended self-test: planning, matching, and a whole run on the fake camera."""

from __future__ import annotations

import json
import time

import pytest

from dryfire import config
from dryfire.app import main
from dryfire.camera import CameraError
from dryfire.history import HistoryStore
from dryfire.types import Settings
from dryfire.ui import selftest
from dryfire.ui.selftest import (
    FLASH_DURATIONS_MS,
    SIM_FLASH_NOTE,
    flash_plan,
    match_flashes,
    plan_run,
    run_selftest,
    spread_points,
    summarise,
)

# ---------------------------------------------------------------- planning


def test_plan_run_scales_with_the_time_left() -> None:
    quiet, count = plan_run(11.0)
    assert quiet == pytest.approx(1.65) and count == 10
    quiet, count = plan_run(100.0)
    assert quiet == 5.0 and count == 40  # capped
    quiet, count = plan_run(4.5)  # too short: the quiet interval gives way first
    assert quiet == 0.5 and count == 4
    assert plan_run(0.5) == (0.5, 0)


def test_flash_plan_cycles_durations_and_keeps_lit_points_apart() -> None:
    dark = [(10.0, 10.0), (20.0, 20.0), (30.0, 30.0), (40.0, 40.0)]
    lit = [(500.0, 300.0), (520.0, 320.0)]
    plan = flash_plan(10, dark, lit)
    assert len(plan) == 10
    assert [item["on_bright"] for item in plan] == [False] * 8 + [True] * 2
    first_lap = [item["duration_ms"] for item in plan[:4]]
    second_lap = [item["duration_ms"] for item in plan[4:8]]
    assert sorted(first_lap) == sorted(FLASH_DURATIONS_MS)
    assert first_lap != second_lap  # the same point gets another duration next time
    assert all(item["xy"] in lit for item in plan[8:])
    short = flash_plan(4, dark, lit)  # a short run spends nothing on lit points
    assert all(not item["on_bright"] for item in short)
    assert flash_plan(5, dark, []) == flash_plan(5, dark, lit)
    assert all(item["on_bright"] for item in flash_plan(3, [], lit))
    assert flash_plan(3, [], []) == []


def test_spread_points_covers_the_area_and_is_repeatable() -> None:
    grid = [(float(x), float(y)) for y in range(0, 50, 10) for x in range(0, 100, 10)]
    chosen = spread_points(grid, 4)
    assert chosen[0] == (0.0, 0.0) and chosen[1] == (90.0, 40.0)
    assert len(set(chosen)) == 4 and chosen == spread_points(grid, 4)
    assert spread_points(grid[:2], 5) == grid[:2] and spread_points([], 3) == []


def _flash(n: int, x: float, t_on: float, bright: bool = False, ms: int = 100) -> dict:
    return {
        "n": n, "x": x, "y": 100.0, "duration_ms": ms, "on_screen_ms": float(ms),
        "on_bright": bright, "t_on": t_on, "t_off": t_on + ms / 1000.0,
    }  # fmt: skip


def _detection(t: float, x: float, y: float = 100.0) -> dict:
    return {"t": t, "x": x, "y": y, "strength": 0.8, "area": 12.0, "zone": "miss"}


def test_match_flashes_finds_errors_double_counts_misses_and_strays() -> None:
    flashes = [_flash(1, 100.0, 10.0), _flash(2, 200.0, 11.0), _flash(3, 300.0, 12.0, True)]
    detections = [
        _detection(10.02, 103.0, 104.0),  # flash 1, 5 px off
        _detection(10.45, 101.0),  # flash 1 again: a double count
        _detection(13.5, 50.0),  # belongs to nothing
    ]
    stray = match_flashes(flashes, detections, px_per_mm=2.0)
    assert [d["t"] for d in stray] == [13.5]
    one, two, three = flashes
    assert one["detected"] and one["double_counts"] == 1
    assert one["error_px"] == pytest.approx(5.0) and one["error_mm"] == pytest.approx(2.5)
    assert one["seen_after_ms"] == pytest.approx(20.0)
    assert two["detected"] is False and "error_px" not in two
    assert three["detected"] is False

    report = {
        "flashes": flashes, "stray_detections": stray,
        "quiet": {"seconds": 1.0, "detections": [_detection(0.3, 5.0)]},
        "calibration": {"limit_px": 8.0},
    }  # fmt: skip
    summarise(report)
    summary = report["summary"]
    assert summary["dark"] == {
        "drawn": 2, "detected": 1, "double_counts": 1, "error_px_median": 5.0,
        "error_px_max": 5.0, "error_mm_median": 2.5, "error_mm_max": 2.5,
    }  # fmt: skip
    assert summary["bright"] == {"drawn": 1, "detected": 0, "double_counts": 0}
    verdict = report["verdict"]
    assert verdict.startswith("ATTENTION")
    for part in ("1 of 2 flashes", "1 double counts", "1 false detections", "1 detections that"):
        assert part in verdict
    assert "lit" not in verdict  # a miss on a lit area is not a fault


def test_a_clean_run_passes() -> None:
    flashes = [_flash(1, 100.0, 10.0, ms=33), _flash(2, 200.0, 11.0, True)]
    stray = match_flashes(flashes, [_detection(10.0, 101.0)], px_per_mm=2.0)
    report = {"flashes": flashes, "stray_detections": stray, "quiet": {"detections": []}}
    summarise(report)
    assert report["verdict"].startswith("PASS: all 1 flashes")
    assert report["summary"]["dark_by_duration_ms"]["33"]["detected"] == 1


# ---------------------------------------------------------------- whole runs


def test_selftest_runs_on_the_fake_camera_and_writes_its_files(tmp_path, data_dir) -> None:
    config.save_settings(Settings(safety_acknowledged=True))
    before = config.settings_path().read_text()
    out = tmp_path / "result"
    started = time.monotonic()
    code = main(["--selftest", "10", "--out", str(out), "--fake-camera", "--windowed"])
    elapsed = time.monotonic() - started
    report = json.loads((out / "selftest.json").read_text())
    text = (out / "selftest.txt").read_text()
    assert code == 0, text
    assert elapsed < 10.0
    assert report["finished"] and report["stage"] == "done" and report["error"] is None
    assert report["fake_camera"] is True
    assert report["display"]["width_px"] == 1280 and report["display"]["fullscreen"] is False

    cal = report["calibration"]
    assert cal["ok"] and cal["markers_seen"] == 15 and cal["error_px"] < cal["limit_px"]
    assert cal["saved"] is False and not config.calibration_path("monitor").exists()

    flashes = report["flashes"]
    dark = [f for f in flashes if not f["on_bright"]]
    assert len(dark) >= 4 and {f["duration_ms"] for f in dark} == set(FLASH_DURATIONS_MS)
    for f in dark:
        assert f["detected"], f
        assert f["error_px"] < 8 and f["double_counts"] == 0
        assert f["on_screen_ms"] >= f["duration_ms"] - 1
        assert f["frames"] >= 1 and f["rise"] > 20
    assert report["quiet"]["detections"] == [] and report["stray_detections"] == []
    assert report["summary"]["dark"]["detected"] == len(dark)
    assert report["verdict"].startswith("PASS")
    assert report["camera"]["fps"] > 20 and report["camera"]["frames"] > 100
    assert report["detector"]["counters"]["detections"] >= len(dark)

    # Nothing the app keeps was touched: no history file, settings unchanged.
    assert report["history"] == {"temporary": True, "rows": len(flashes)}
    assert not config.history_path().exists()
    assert config.settings_path().read_text() == before
    with HistoryStore() as store:
        assert store.list_sessions(include_test=True) == []

    for name in ("calibration_annotated.jpg", "camera_training_view.jpg", "debug_detection_1.png"):
        assert name in report["saved"] and (out / name).stat().st_size > 1000
    assert "PASS" in text and "Calibration: passed" in text and SIM_FLASH_NOTE in text
    assert "FAKE CAMERA" in text and "33 ms:" in text and "150 ms:" in text
    assert "live" not in text.lower()


def test_selftest_writes_the_error_when_the_camera_is_missing(tmp_path, monkeypatch) -> None:
    def opener(settings):
        raise CameraError('No camera with "HD Pro Webcam C920" in its name. Cameras found: none.')

    monkeypatch.setattr(selftest, "_open_camera", opener)
    out = tmp_path / "result"
    assert run_selftest(8, out, windowed=True, watchdog=False) == 1
    report = json.loads((out / "selftest.json").read_text())
    assert "No camera with" in report["error"] and report["finished"]
    assert report["stage"] == "opening the camera"
    text = (out / "selftest.txt").read_text()
    assert "ERROR: No camera with" in text and "Finished:" in text


def test_selftest_writes_the_error_for_a_display_that_does_not_exist(tmp_path) -> None:
    out = tmp_path / "result"
    assert run_selftest(8, out, display=7, fake=True, watchdog=False) == 1
    assert "no display 7" in json.loads((out / "selftest.json").read_text())["error"]


def test_selftest_reports_a_crash_with_its_traceback(tmp_path, monkeypatch) -> None:
    def boom(self) -> None:
        raise ZeroDivisionError("boom")

    monkeypatch.setattr(selftest._SelfTest, "calibrate", boom)
    out = tmp_path / "result"
    assert run_selftest(8, out, fake=True, windowed=True, watchdog=False) == 1
    report = json.loads((out / "selftest.json").read_text())
    assert "crashed: boom" in report["error"] and "ZeroDivisionError" in report["traceback"]
    assert "Details for an engineer" in (out / "selftest.txt").read_text()


def test_selftest_needs_an_output_folder_and_a_camera(tmp_path) -> None:
    with pytest.raises(SystemExit):
        main(["--selftest", "10"])
    with pytest.raises(SystemExit):
        main(["--selftest", "10", "--out", str(tmp_path), "--no-camera"])
