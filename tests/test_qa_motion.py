"""Checks of the Moving and Jump modes: the whole chain, and the edges nobody else tried.

Written against what was asked for, separately from the modes' code:
a shot is scored against where the target was on the glass at the moment of the
flash, whatever happens around it (a report that comes late, a new string, the
end of the session, a lost camera, a change of settings).
"""

from __future__ import annotations

import json
import math
import statistics
import time

import numpy as np
import pygame
import pytest

from dryfire import config, motion
from dryfire.app import CAMERA_FAKE, CAMERA_NONE, CAMERA_REAL, App, AppOptions
from dryfire.calibration import Calibration
from dryfire.camera import FakeCamera
from dryfire.history import HistoryStore
from dryfire.types import Settings
from dryfire.ui.screens import MenuScreen, ModeChoiceScreen, SettingsScreen, SummaryScreen
from dryfire.ui.session import FAKE_CAMERA_DELAY_S, MODE_CAMERA, MODE_MOUSE
from dryfire.ui.training import TrainingScreen

SMALL = (1280, 720)
SAMSUNG = (3840, 2160)


def key(k: int, unicode: str = "") -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN, key=k, unicode=unicode, mod=0)


def click(pos, button: int = 1) -> pygame.event.Event:
    return pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, pos=(int(round(pos[0])), int(round(pos[1]))), button=button
    )


@pytest.fixture
def apps():
    made: list[App] = []
    pygame.display.init()
    pygame.font.init()
    yield made
    for app in made:
        app.shutdown()
        if app.store is not None:
            app.store.close()
    pygame.display.quit()


def make_app(apps, size=SMALL, mode=CAMERA_NONE, **settings_kw) -> App:
    opener = settings_kw.pop("camera_opener", None)
    # Written when Jump used the chosen target: now Settings, Jump target, "selected".
    settings_kw.setdefault("jump_target", "selected")
    settings = Settings(safety_acknowledged=True, **settings_kw)
    screen = pygame.display.set_mode(size)
    app = App(screen, settings, HistoryStore(), AppOptions(camera_mode=mode), camera_opener=opener)
    apps.append(app)
    return app


def send(app: App, *events) -> None:
    for event in events:
        app.frame([event])


def pump(app: App, seconds: float, until=None) -> bool:
    """Run frames in real time for up to ``seconds``; stop early when ``until()`` is true."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.frame([])
        if until is not None and until():
            return True
        time.sleep(0.004)
    return until is None


def start(app: App, choice: int) -> TrainingScreen:
    send(app, key(pygame.K_t))
    assert isinstance(app.top, ModeChoiceScreen)
    send(app, key(choice))
    assert isinstance(app.top, TrainingScreen)
    return app.top


# ---------------------------------------------------------------- the whole chain, fast


def test_a_fast_target_is_scored_where_it_was_at_the_flash_not_where_it_is_at_the_report(
    apps,
) -> None:
    """Fake camera, a 27 inch 4K monitor's size, 20 cm/s. Flashes at a known offset from the centre.

    Each is scored within a camera frame's travel of that offset. Scored against
    where the target is when the camera reports the shot (after the flash has
    ended), the same shots would be centimetres off.
    """
    app = make_app(apps, SAMSUNG, CAMERA_FAKE, motion_speed="fast")
    moving = start(app, pygame.K_m)
    c = moving.controller
    assert c.mode == MODE_CAMERA and c.speed_mm_s == 200.0 and c.pattern == "sweep"
    assert c.scoring_delay_s == FAKE_CAMERA_DELAY_S
    assert pump(app, 10.0, until=lambda: not moving.settling and not c.motion_paused)
    ppm = c.display.px_per_mm
    margin = motion.calibration_margin_px(SAMSUNG)
    half_w, half_h = c.target_px[0] / 2.0, c.target_px[1] / 2.0
    outside: list[tuple[float, float]] = []

    def watch() -> None:
        """Note every drawn frame in which the target itself is off its allowed area."""
        if moving._drawn_pos is None:
            return
        x, y = moving._centre_for(moving._drawn_pos)  # as drawn, in whole pixels
        inside = (
            margin - 1 <= x - half_w and x + half_w <= SAMSUNG[0] - margin + 1
            and margin - 1 <= y - half_h and y + half_h <= SAMSUNG[1] - margin + 1
        )  # fmt: skip
        if not inside:
            outside.append((x, y))

    def steady() -> bool:
        """At full speed, heading for the middle with half the screen still ahead."""
        watch()
        now = app.now()
        then, here = c.history.at(now - 0.10), c.history.latest()
        speed = (here[0] - then[0]) / 0.10 / ppm
        from_middle = (here[0] - c.centre[0]) / ppm
        return abs(abs(speed) - 200.0) < 20.0 and from_middle * speed < 0 and abs(from_middle) > 40

    offset_mm = (25.0, -15.0)  # on the glass: 25 mm right of the centre and 15 mm above it
    scored, at_report = [], []
    for _ in range(5):
        assert pump(app, 6.0, until=steady)
        centre = c.history.latest()  # what is on the glass now
        aim = (centre[0] + offset_mm[0] * ppm, centre[1] + offset_mm[1] * ppm)
        count = len(c.records)
        app.pipeline.fire_screen(aim[0], aim[1], frames=2)  # the "laser": two camera frames
        assert pump(app, 3.0, until=lambda n=count: len(c.records) == n + 1)
        now_at = c.history.latest()  # where the target is when the shot is reported
        shot = c.records[-1].shot
        assert shot.source == "sim" and shot.mode == "moving" and shot.speed_mm_s == 200.0
        assert math.dist((shot.screen_x, shot.screen_y), aim) < 1.0 * ppm  # the flash itself
        scored.append((shot.score.x_mm, shot.score.y_mm, shot.target_x))
        at_report.append((shot.screen_x - now_at[0]) / ppm)
        pump(app, 0.5, until=watch)

    # Target mm (y up): the offset on the glass, scaled to the target's real size.
    to_target = ppm / c.scale
    want_x, want_y = offset_mm[0] * to_target, -offset_mm[1] * to_target
    errors_glass = [abs(x - want_x) / to_target for x, _y, _t in scored]
    # One camera frame is 33 ms: 6.7 mm at 20 cm/s. The fake camera's delay varies 20 to 55 ms
    # around the 40 ms used, so a single shot may be up to about 4 mm out along the travel.
    assert max(errors_glass) < 7.0, errors_glass
    assert statistics.median(errors_glass) < 4.0, errors_glass
    for _x, y, _t in scored:
        assert y == pytest.approx(want_y, abs=1.5 * to_target)  # across the travel: no error
    # Scored against the position at report time the same shots are far off, all the same way.
    wrong = [abs(x - offset_mm[0]) for x in at_report]
    assert min(wrong) > 12.0, at_report  # 0.1 s and more at 20 cm/s
    assert min(wrong) > 2.0 * max(errors_glass)
    print(
        f"\n  fast target, fake camera: scored {statistics.median(errors_glass):.1f} mm "
        f"(median) and {max(errors_glass):.1f} mm (worst) from where it was fired; against "
        f"the place at report time it would be {min(wrong):.0f} to {max(wrong):.0f} mm"
    )
    assert not outside, outside[:3]  # never off the screen or in the calibration margin
    send(app, key(pygame.K_ESCAPE))
    saved = app.store.get_session(c.session_id)
    assert saved.summary.mode == "moving" and saved.summary.speed_mm_s == 200.0
    assert [round(s.target_x) for s in saved.shots] == [round(t) for _x, _y, t in scored]
    assert moving.frame_figures["count"] > 300  # and the session left its frame figures


# ---------------------------------------------------------------- jump: around the hold


def test_a_new_string_and_quick_shots_inside_the_hold_before_a_jump(apps) -> None:
    app = make_app(apps)
    jump = start(app, pygame.K_j)
    c = jump.controller
    pump(app, 0.1)
    send(app, click(c.centre))
    due = c.jump_due
    assert due is not None and c.string == 1
    send(app, click((c.centre[0] + 12, c.centre[1])), click((c.centre[0] - 12, c.centre[1])))
    assert c.jump_due == due and len(c.records) == 3  # two quick ones: same spot, same jump
    assert all((r.shot.target_x, r.shot.target_y) == c.centre and r.counted for r in c.records)
    send(app, key(pygame.K_SPACE))  # a new string in the middle of the hold
    assert c.string == 2 and c.string_records() == [] and c.jump_due == due
    assert pump(app, 2.0, until=lambda: c.jumps == 1)  # the jump still comes, once
    pump(app, 0.3)
    assert c.jumps == 1 and c.jump_due is None
    spot = c.history.latest()
    send(app, click(spot))
    assert c.records[-1].string == 2 and c.records[-1].shot.score.zone == "X"
    assert c.tally().shots == 1 and c.tally(True).shots == 4
    assert len(jump._drawn_rects) >= 1 and jump.banner == ""


def test_ending_the_session_inside_the_hold_saves_it_and_nothing_jumps_afterwards(apps) -> None:
    app = make_app(apps, jump_after_hits=1)
    jump = start(app, pygame.K_j)
    c = jump.controller
    pump(app, 0.1)
    send(app, click(c.centre))
    assert c.jump_due is not None and c.jump_counter == "1/1"
    send(app, key(pygame.K_ESCAPE))
    summary = app.top
    assert isinstance(summary, SummaryScreen) and c.ended
    pump(app, 1.0)  # past the hold: the summary is still the summary
    assert app.top is summary and c.jumps == 0
    saved = app.store.get_session(c.session_id)
    assert saved.summary.finished and saved.summary.mode == "jump" and len(saved.shots) == 1
    send(app, key(pygame.K_RETURN))
    assert isinstance(app.top, MenuScreen)


# ---------------------------------------------------------------- settings between sessions


def test_mode_pattern_speed_and_jump_rule_changed_in_settings_apply_to_the_next_session(
    apps,
) -> None:
    app = make_app(apps)
    first = start(app, pygame.K_m).controller
    assert (first.pattern, first.speed_mm_s) == ("sweep", 100.0)
    send(app, key(pygame.K_ESCAPE), key(pygame.K_RETURN), key(pygame.K_s))
    settings = app.top
    assert isinstance(settings, SettingsScreen)
    rows = [row.key for row in settings.editor.rows]

    def change(name: str, presses: int) -> None:
        settings.selected = rows.index(name)
        send(app, *[key(pygame.K_RIGHT)] * presses)

    change("motion_pattern", 1)
    change("motion_speed", 1)
    change("jump_after_hits", 3)
    change("training_mode", 1)  # moving -> jump
    send(app, key(pygame.K_ESCAPE))
    stored = config.load_settings()
    assert (stored.motion_pattern, stored.motion_speed) == ("drift", "fast")
    assert (stored.jump_after_hits, stored.training_mode) == (3, "jump")
    send(app, key(pygame.K_t))
    choice = app.top
    assert choice.remembered == "jump" and "after 3 hits" in choice.describe("jump")
    assert "random drift, 20 cm/s" in choice.describe("moving")
    send(app, key(pygame.K_RETURN))  # the remembered one: Jump
    jump = app.top.controller
    assert jump.training_mode == "jump" and jump.jump_counter == "0/3"
    send(app, key(pygame.K_ESCAPE), key(pygame.K_RETURN))
    second = start(app, pygame.K_m).controller
    assert (second.pattern, second.speed_mm_s) == ("drift", 200.0)
    sessions = app.store.list_sessions(include_test=True, include_empty=True)
    assert [(s.mode, s.pattern, s.speed_mm_s) for s in reversed(sessions)] == [
        ("moving", "sweep", 100.0), ("jump", "", 0.0), ("moving", "drift", 200.0),
    ]  # fmt: skip
    # The first session's row was not rewritten by the later change.
    assert app.store.get_session(first.session_id).summary.pattern == "sweep"


# ---------------------------------------------------------------- the camera goes away


def _dying_camera_app(apps, frames: int, **settings_kw) -> App:
    Calibration(np.diag([10.0, 10.0, 1.0]), SMALL, (128, 72), 1.0).save(
        config.calibration_path("monitor")
    )
    picture = np.full((72, 128, 3), 30, np.uint8)
    opened = []

    def opener(_settings):
        # The first camera stops after ``frames`` pictures; the one R opens keeps going.
        source = [picture] * frames if not opened else (lambda i, t: picture)
        opened.append(1)
        return FakeCamera(source, realtime=True, size=(128, 72))

    app = make_app(apps, SMALL, CAMERA_REAL, camera_opener=opener, lock_exposure=False,
                   **settings_kw)  # fmt: skip
    app.cameras_opened = opened
    return app


def test_camera_lost_in_a_jump_session_then_the_mouse_carries_on(apps) -> None:
    app = _dying_camera_app(apps, 150)
    jump = start(app, pygame.K_j)
    c = jump.controller
    assert pump(app, 8.0, until=lambda: not jump.settling and not c.motion_paused)
    # A shot just before the camera goes: the jump it asked for must wait, not be lost.
    c.camera_hit(c.centre, app.now() - 0.035)
    assert c.jump_due is not None
    assert pump(app, 8.0, until=lambda: bool(jump.camera_lost))
    assert c.motion_paused
    pump(app, 1.0)
    held = c.jumps
    send(app, key(pygame.K_m))
    assert c.mode == MODE_MOUSE and jump.camera_lost == ""
    assert pump(app, 2.0, until=lambda: c.jumps == max(1, held + 1) or c.jumps == 1)
    pump(app, 0.1)
    spot = c.history.latest()
    send(app, click(spot))
    last = c.records[-1].shot
    assert last.source == "mouse" and last.mode == "jump" and last.score.zone == "X"
    assert (last.target_x, last.target_y) == spot
    assert pump(app, 2.0, until=lambda: c.jumps == 2)


def test_camera_lost_in_a_moving_session_then_r_brings_it_back_without_a_leap(apps) -> None:
    app = _dying_camera_app(apps, 150)
    moving = start(app, pygame.K_m)
    c = moving.controller
    assert pump(app, 8.0, until=lambda: bool(moving.camera_lost))
    assert c.motion_paused
    held = c.target_centre_at(app.now())
    send(app, key(pygame.K_r))
    assert moving.camera_lost == "" and "Camera is back" in moving.banner
    assert len(app.cameras_opened) == 2 and c.mode == MODE_CAMERA
    assert c.target_centre_at(app.now()) == held  # it waits while the camera settles again
    assert pump(app, 8.0, until=lambda: not moving.settling and not c.motion_paused)
    app.frame([])
    after = c.target_centre_at(app.now())
    assert math.dist(after, held) < 40  # carries on from where it stood
    pump(app, 0.4)
    assert c.target_centre_at(app.now()) != after and c.records == []


# ---------------------------------------------------------------- files from before the modes


def test_an_old_settings_file_and_a_red_dominance_of_zero_start_cleanly(apps, data_dir) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    old = {"safety_acknowledged": True, "target_id": "silhouette", "simulated_range_m": 12.0,
           "detect": {"red_dominance": 0.0}}  # fmt: skip
    config.settings_path().write_text(json.dumps(old), encoding="utf-8")
    settings = config.load_settings()
    assert (settings.training_mode, settings.motion_pattern, settings.motion_speed) == (
        "static", "sweep", "medium",
    )  # fmt: skip
    assert settings.jump_after_hits == 0 and settings.motion_delay_ms == 35.0
    screen = pygame.display.set_mode(SMALL)
    app = App(screen, settings, HistoryStore(), AppOptions(camera_mode=CAMERA_FAKE))
    apps.append(app)
    send(app, key(pygame.K_t))
    choice = app.top
    assert isinstance(choice, ModeChoiceScreen) and choice.remembered == "static"
    app.frame([])  # the warning about the colour test is drawn without error
    send(app, key(pygame.K_m))
    moving = app.top
    assert isinstance(moving, TrainingScreen) and "colour test is off" in moving.colour_note
    c = moving.controller
    assert pump(app, 8.0, until=lambda: not moving.settling and not c.motion_paused)
    pump(app, 0.5)  # it runs; what the detector makes of it is the warning's business
    assert c.target_centre_at(app.now()) != c.centre
    send(app, key(pygame.K_ESCAPE))
    assert isinstance(app.top, SummaryScreen)


# ---------------------------------------------------------------- the documents


def test_the_documents_name_keys_settings_and_figures_that_exist_in_the_app() -> None:
    """What the user guide and the checklist say about the new modes is what the app has."""
    from pathlib import Path

    from dryfire.history_view import MODE_KEY_HINT
    from dryfire.ui import pacing, selftest_motion
    from dryfire.ui.settings_model import SettingsEditor

    project = Path(__file__).resolve().parent.parent
    readme = " ".join((project / "docs" / "user-guide.md").read_text(encoding="utf-8").split())
    checklist = " ".join(
        (project / "docs" / "first-cartridge-session.md").read_text(encoding="utf-8").split()
    )
    assert "## Moving and Jump modes" in readme
    # The safety rule stands in the new section itself, in the allowed words.
    section = readme.split("## Moving and Jump modes")[1].split("## Test mode")[0]
    assert "unloaded firearm, no ammunition in the room" in section
    # Keys of the choice screen, and the setting rows by the names the app shows.
    assert [k for _m, k, _l in ModeChoiceScreen.OPTIONS] == [pygame.K_s, pygame.K_m, pygame.K_j]
    for row in ("| S | Static |", "| M | Moving |", "| J | Jump |", "| P |", "| + and - |"):
        assert row in readme, row
    editor = SettingsEditor(Settings(), screen_size=(2560, 1440), camera_names=["x"])
    for name in ("training_mode", "jump_after_hits", "motion_pattern", "motion_speed",
                 "motion_delay_ms"):  # fmt: skip
        assert f"| {editor.row(name).label} |" in readme, name
    assert editor.row("motion_delay_ms").value() == "35 ms" and "35 ms to start with" in readme
    # Speeds in cm a second, and the limit of the camera at each of them.
    assert [motion.speed_label(s) for s in ("slow", "medium", "fast")] == [
        "5 cm/s", "10 cm/s", "20 cm/s",
    ]  # fmt: skip
    assert "Slow 5 cm/s, Medium 10 cm/s, Fast 20 cm/s" in readme
    spread_s = 0.048  # the camera stamps a flash 8 to 56 ms late
    either_way = [motion.speed_mm_s(s) * spread_s / 2 for s in ("slow", "medium", "fast")]
    assert either_way == pytest.approx([1.2, 2.4, 4.8])
    assert "1 mm either way at Slow, 2.5 mm at Medium and 5 mm at Fast" in readme
    # History, self-test and files.
    assert MODE_KEY_HINT.startswith("M:") and "**M** steps the list" in readme
    assert "--selftest 90" in readme and "--stages basic" in readme
    assert "--stages motion" in readme
    assert pacing.VSYNC_ENV in readme and "frame_times.txt" in readme
    assert f"over {selftest_motion.FRAME_GAP_LIMIT_MS:.0f} ms" in readme
    for path in ("dryfire/motion.py", "selftest_motion.py", "pacing.py"):
        assert path in readme, path
    assert "is not a shot" in readme and "Red dominance above 0" in readme
    assert "False shots while the target moves" in readme
    assert "ahead of a moving target" in readme
    # The checklist: one step, after the real session, in both modes.
    assert "12. **Moving and Jump.**" in checklist and "5 cm/s" in checklist
    assert "ahead of the moving target or behind it" in checklist
    assert "then **S** for a still target" in checklist
