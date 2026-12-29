"""The self-test's moving and jump stages: planning, sums, wording, and whole runs (fake camera)."""

from __future__ import annotations

import json
import platform
import time

import pytest

from dryfire import config
from dryfire.app import main
from dryfire.history import HistoryStore
from dryfire.types import Settings
from dryfire.ui import selftest_motion as sm
from dryfire.ui.selftest import summarise
from dryfire.ui.session import FAKE_CAMERA_DELAY_S

# ---------------------------------------------------------------- planning


def test_the_time_is_shared_between_the_old_and_the_new_stages() -> None:
    assert sm.motion_budget(60.0, sm.STAGES_BASIC) == 0.0
    assert sm.motion_budget(12.0, sm.STAGES_MOTION) == 12.0
    assert sm.motion_budget(8.0, sm.STAGES_ALL) == 0.0  # the 10 s run stays as it was
    assert sm.motion_budget(20.0, sm.STAGES_ALL) == 0.0
    assert sm.motion_budget(40.0, sm.STAGES_ALL) == pytest.approx(22.0)
    assert sm.motion_budget(80.0, sm.STAGES_ALL) == pytest.approx(44.0)
    assert sm.motion_budget(300.0, sm.STAGES_ALL) == sm.MOTION_FULL_S  # the rest: more flashes


def test_the_plan_fits_its_budget() -> None:
    full = sm.plan_motion(sm.motion_budget(sm.FULL_RUN_SECONDS - 6.0, sm.STAGES_ALL))
    assert full["runs"] == 5 and full["speeds"] == ["slow", "medium", "fast"]
    assert full["other_target_speeds"] == ["medium", "fast"]
    assert full["flashes_per_run"] >= 4 and full["jump_rounds"] >= 2  # every flash length
    for budget in (6.0, 14.0, 22.0, 30.0, 44.0, 52.0):
        plan = sm.plan_motion(budget)
        runs = len(plan["speeds"]) + len(plan["other_target_speeds"])
        assert runs == plan["runs"]
        assert runs * plan["run_s"] + plan["jump_s"] <= budget + 1e-6
        if runs:
            used = plan["quiet_s"] + plan["flashes_per_run"] * sm.FLASH_COST_S + sm.FINAL_WAIT_S
            assert used <= plan["run_s"] + 1e-6 or plan["flashes_per_run"] == 1
    short = sm.plan_motion(22.0)
    assert short["speeds"] == ["slow", "medium", "fast"] and short["other_target_speeds"] == []
    assert sm.plan_motion(6.0)["speeds"] == ["fast"]


# ---------------------------------------------------------------- sums


def _flash(**fields) -> dict:
    flash = {
        "stage": "moving", "speed": "fast", "kind": "above", "duration_ms": 66,
        "on_bright": False, "x": 500.0, "y": 300.0, "offset_x": 0.0, "offset_y": -60.0,
        "spot_x": 500.0, "spot_y": 360.0, "detected": True, "double_counts": 0,
        "detected_x": 500.0, "detected_y": 300.0, "seen_after_ms": 40.0,
    }  # fmt: skip
    flash.update(fields)
    return flash


def test_score_flash_gives_the_error_with_and_without_the_delay_correction() -> None:
    # Drawn 60 px above a target at x=500. By the time the camera reported it the
    # target was at 520; the delay rule found 502.
    moving = _flash(target_x=502.0, target_y=360.0)
    sm.score_flash(moving, px_per_mm=2.0)
    assert "right_spot" not in moving  # only a jump has spots
    flash = _flash(stage="jump", target_x=502.0, target_y=360.0, plain_x=520.0, plain_y=360.0)
    sm.score_flash(flash, px_per_mm=2.0)
    assert (flash["scored_offset_x"], flash["scored_offset_y"]) == (-2.0, -60.0)
    assert flash["score_error_mm"] == pytest.approx(1.0)
    assert flash["score_error_plain_mm"] == pytest.approx(10.0)
    assert flash["right_spot"] is True  # within 2 px of the frame it was drawn in
    # Scored against where the target jumped to:
    wrong = _flash(stage="jump", target_x=900.0, target_y=360.0)
    sm.score_flash(wrong, px_per_mm=2.0)
    assert wrong["right_spot"] is False and wrong["score_error_mm"] == pytest.approx(200.0)
    assert "score_error_plain_mm" not in wrong
    missed = _flash(detected=False)
    sm.score_flash(missed, px_per_mm=2.0)
    assert "score_error_mm" not in missed
    summary = sm.run_summary([flash, wrong, missed])
    assert summary["drawn"] == 3 and summary["detected"] == 2 and summary["wrong_spot"] == 1
    assert summary["score_error_mm"] == {"count": 2, "median": 100.5, "min": 1.0, "max": 200.0}


def test_the_measured_delay_is_compared_with_the_setting() -> None:
    flashes = [
        _flash(duration_ms=33, seen_after_ms=50.0),
        _flash(duration_ms=33, seen_after_ms=70.0),
        _flash(duration_ms=100, seen_after_ms=62.0),
        _flash(detected=False),
    ]
    delay = sm.delay_summary(flashes, setting_ms=80.0, used_ms=80.0, fake=False)
    assert delay["all"] == {"count": 3, "median": 62.0, "min": 50.0, "max": 70.0}
    assert delay["by_duration_ms"]["33"]["median"] == 60.0
    assert delay["measured_ms"] == 62.0 and delay["setting_minus_measured_ms"] == 18.0
    text = "\n".join(sm.delay_lines(delay))
    assert "median 62 ms, from 50 to 70 ms, over 3 flashes" in text
    assert "18 ms longer than measured" in text and "Scoring delay to 62 ms" in text
    close = sm.delay_summary(flashes, setting_ms=60.0, used_ms=60.0, fake=False)
    assert "leave it" in "\n".join(sm.delay_lines(close))
    fake = sm.delay_summary(flashes, setting_ms=80.0, used_ms=40.0, fake=True)
    assert "say nothing about the real camera" in "\n".join(sm.delay_lines(fake))
    none = sm.delay_summary([], 80.0, 80.0, False)
    assert "measured_ms" not in none and "nothing to measure" in sm.delay_lines(none)[0]


def _run(**fields) -> dict:
    run = {
        "target": "bullseye", "target_name": "Bullseye", "speed": "fast", "speed_mm_s": 200.0,
        "quiet_s": 1.0, "false_quiet": 0, "stray": 0, "false_detections": 0,
        "global_changes": 0, "flashes": [], "frames": {"count": 0},
        "summary": {"drawn": 4, "detected": 4, "double_counts": 0, "wrong_spot": 0},
    }  # fmt: skip
    run.update(fields)
    return run


def _jump(**fields) -> dict:
    jump = {
        "target": "bullseye", "target_name": "Bullseye", "jumps": 3, "stray": 0,
        "false_detections": 0, "global_changes": 0, "flashes": [], "frames": {"count": 0},
        "summary": {"drawn": 6, "detected": 6, "double_counts": 0, "wrong_spot": 0},
    }  # fmt: skip
    jump.update(fields)
    return jump


def test_the_verdict_names_what_went_wrong_in_the_new_stages() -> None:
    def report(moving: list[dict], jump: dict | None, **more) -> dict:
        out = {
            "stages": "motion", "stray_detections": [], "quiet": {"detections": []},
            "motion": {"scoring_delay_ms_used": 80.0, "moving": moving, "jump": jump, "notes": []},
        }  # fmt: skip
        out.update(more)
        return out

    good = report([_run()], _jump())
    summarise(good)
    assert good["verdict"].startswith("PASS: Moving target: all 4 flashes detected")
    assert "all 6 flashes scored against the right spot, 3 jumps" in good["verdict"]

    bad = report(
        [
            _run(false_detections=2, global_changes=1),
            _run(summary={"drawn": 4, "detected": 3, "double_counts": 1, "wrong_spot": 0}),
            _run(skipped="too large"),
        ],
        _jump(
            false_detections=1, global_changes=2,
            summary={"drawn": 6, "detected": 5, "double_counts": 0, "wrong_spot": 2},
        ),  # fmt: skip
        scoring_delay={
            "setting_ms": 80.0, "measured_ms": 40.0, "setting_minus_measured_ms": 40.0,
            "fake_camera": False,
        },  # fmt: skip
    )
    summarise(bad)
    verdict = bad["verdict"]
    assert verdict.startswith("ATTENTION")
    for part in (
        "2 false detections while the target moved",
        "taken for a whole-screen change 1 times",
        "1 of 8 flashes beside the moving target not detected",
        "1 double counts with the moving target",
        "1 false detections in the jump stage",
        "a jump was taken for a whole-screen change 2 times",
        "1 of 6 flashes around a jump not detected",
        "2 flashes scored against the wrong spot",
        "is far from the measured 40 ms",
    ):
        assert part in verdict, part
    text = "\n".join(sm.motion_lines(bad))
    assert "skipped: too large" in text and "MOVING TARGET" in text and "JUMP" in text

    nothing = report([_run(skipped="too large")], _jump(skipped="too large"))
    summarise(nothing)
    assert "the moving stage could not run" in nothing["verdict"]
    assert sm.motion_problems({}) == [] and sm.motion_lines({}) == []


# ---------------------------------------------------------------- whole runs


def _settings() -> Settings:
    # A range at which the target has room to move in the 1280x720 test window.
    return Settings(safety_acknowledged=True, simulated_range_m=15.0)


def _run_selftest(tmp_path, seconds: int, *more: str) -> tuple[int, dict, str, float]:
    out = tmp_path / "result"
    started = time.monotonic()
    code = main(
        ["--selftest", str(seconds), "--out", str(out), "--fake-camera", "--windowed", *more]
    )
    elapsed = time.monotonic() - started
    report = json.loads((out / "selftest.json").read_text())
    return code, report, (out / "selftest.txt").read_text(), elapsed


def test_the_moving_and_jump_stages_run_on_the_fake_camera(tmp_path, data_dir) -> None:
    config.save_settings(_settings())
    before = config.settings_path().read_text()
    code, report, text, elapsed = _run_selftest(tmp_path, 34, "--stages", "motion")
    assert code == 0, text
    assert elapsed < 34.0
    assert report["stage"] == "done" and report["error"] is None and report["stages"] == "motion"
    assert "flashes" not in report and "quiet" not in report  # the older stages were left out
    assert report["verdict"].startswith("PASS: Moving target"), text

    stages = report["motion"]
    assert stages["scoring_delay_ms_used"] == pytest.approx(FAKE_CAMERA_DELAY_S * 1000.0)
    moving = stages["moving"]
    assert [run["speed"] for run in moving[:3]] == ["slow", "medium", "fast"]
    px_per_mm = report["display"]["px_per_mm"]
    for run in moving:
        assert "skipped" not in run, run
        assert run["false_detections"] == 0 and run["global_changes"] == 0
        assert run["summary"]["drawn"] >= 2 and run["frames"]["count"] > 100
        for flash in run["flashes"]:
            assert flash["detected"] and flash["double_counts"] == 0, flash
            assert flash["score_error_mm"] < 12.0, flash
            assert flash["kind"] in ("above", "below", "behind", "centre")
    fast = [f for run in moving if run["speed"] == "fast" for f in run["flashes"]]
    assert len(fast) >= 4
    travel_mm = 200.0 * FAKE_CAMERA_DELAY_S  # how far a fast target goes in the delay
    assert travel_mm * px_per_mm > 2.0  # ...is more than "the same spot": the rule matters
    # Without the correction the fast target's error is clearly larger. Each flash is stamped
    # anywhere inside a camera frame and a half, so one flash proves nothing: all the fast
    # ones are taken together and the margin is a fifth of the travel (the expected gap is
    # about two thirds of it). tests/test_qa_motion.py shows the rule itself, to the mm.
    plain = [f["score_error_plain_mm"] for f in fast]
    with_rule = [f["score_error_mm"] for f in fast]
    assert sum(plain) / len(plain) > sum(with_rule) / len(with_rule) + 0.2 * travel_mm

    jump = stages["jump"]
    assert "skipped" not in jump, jump
    assert jump["jumps"] >= 2 and jump["false_detections"] == 0 and jump["global_changes"] == 0
    phases = [f["phase"] for f in jump["flashes"]]
    assert "after" in phases and "before" in phases
    for flash in jump["flashes"]:
        assert flash["detected"] and flash["right_spot"] is True, flash
        assert flash["score_error_mm"] < 12.0, flash
    after = next(f for f in jump["flashes"] if f["phase"] == "after")
    start = next(f for f in jump["flashes"] if f["phase"] == "start")
    assert (after["spot_x"], after["spot_y"]) != (start["spot_x"], start["spot_y"])

    delay = report["scoring_delay"]
    assert delay["fake_camera"] is True and delay["setting_ms"] == 35.0  # the measured default
    assert 15.0 <= delay["measured_ms"] <= 70.0
    assert delay["all"]["count"] == sum(len(r["flashes"]) for r in moving) + len(jump["flashes"])

    assert "MOVING TARGET" in text and "JUMP" in text and "Measured scoring delay" in text
    assert "without the correction" in text and "live" not in text.lower()
    assert any(name.startswith("debug_moving_") for name in report["saved"])
    assert "debug_jump.png" in report["saved"]  # put aside while frames were timed, then written

    # Frame pacing: 60 frames a second, where Clock.tick(60) gave about 45 here.
    for run in [*moving, jump]:
        frames = run["frames"]
        assert 15.5 <= frames["median_ms"] <= 18.5, frames
        assert frames["p95_ms"] >= frames["median_ms"] and frames["worst_ms"] >= frames["p95_ms"]
        # "late" counts frames over 25 ms of wall clock: an Intel i7 Mac saw 7,
        # so other CPUs get twice the arm64 allowance. The median band above is unchanged.
        late_limit = 6 if platform.machine() == "arm64" else 12
        assert frames["late"] <= late_limit
        assert "waiting for the next frame" in frames["parts_median_ms"]
    opened = report["display"]["opened"]
    assert opened["vsync_asked"] is False and opened["vsync_seen"] is False
    assert "Screen opened with: driver dummy" in text and "vsync off" in text
    assert text.count("Time between frames: median") == len(moving) + 1
    assert "95 of 100 under" in text and "over 25 ms" in text

    # Nothing the app keeps was touched.
    assert not config.history_path().exists()
    assert config.settings_path().read_text() == before
    with HistoryStore() as store:
        assert store.list_sessions(include_test=True) == []


def test_a_short_whole_run_skips_the_new_stages_and_says_so(tmp_path, data_dir) -> None:
    config.save_settings(_settings())
    code, report, text, _elapsed = _run_selftest(tmp_path, 10)
    assert code == 0, text
    assert "motion" not in report and report["verdict"].startswith("PASS: all ")
    assert sm.TOO_SHORT_NOTE in report["notes"] and "--selftest 90" in text
    assert report["scoring_delay"]["all"]["count"] == len(
        [f for f in report["flashes"] if not f["on_bright"]]
    )


def test_basic_stages_alone_leave_the_new_ones_out_without_a_note(tmp_path, data_dir) -> None:
    config.save_settings(_settings())
    code, report, text, _elapsed = _run_selftest(tmp_path, 9, "--stages", "basic")
    assert code == 0, text
    assert "motion" not in report and report["stages"] == "basic"
    assert sm.TOO_SHORT_NOTE not in report.get("notes", [])


def test_a_target_too_large_to_move_is_reported_not_crashed(tmp_path, data_dir) -> None:
    config.save_settings(Settings(safety_acknowledged=True))  # fills the small test window
    code, report, text, _elapsed = _run_selftest(tmp_path, 14, "--stages", "motion")
    assert code == 0, text
    skipped = [run for run in report["motion"]["moving"] if run.get("skipped")]
    if skipped:  # the default target at the default range has no room in 1280x720
        assert "longer simulated range" in skipped[0]["skipped"] and "skipped:" in text
        assert report["verdict"].startswith("ATTENTION")
