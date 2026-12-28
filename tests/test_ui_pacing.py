"""Frame pacing: exact frame times although every sleep runs long, and honest frame figures."""

from __future__ import annotations

import time

import pygame
import pytest

from dryfire.app import App, AppOptions
from dryfire.history import HistoryStore
from dryfire.types import Settings
from dryfire.ui import pacing
from dryfire.ui.pacing import FramePacer, frame_figures
from dryfire.ui.screens import MenuScreen
from dryfire.ui.training import FRAME_TIMES_FILE, TrainingScreen


class SlowSleeps:
    """A clock whose sleeps take half as long again as asked, as measured on the Mac."""

    def __init__(self, factor: float = 1.5, extra: float = 0.0) -> None:
        self.t = 1000.0
        self.factor = factor
        self.extra = extra
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += max(seconds * self.factor + self.extra, 20e-6)  # sleep(0) costs a little too


def make(fake: SlowSleeps, rate: float = 60.0) -> FramePacer:
    return FramePacer(rate, clock=fake.clock, sleep=fake.sleep)


def test_frames_come_at_exactly_sixty_a_second_although_every_sleep_runs_long() -> None:
    fake = SlowSleeps()
    pacer = make(fake)
    times = []
    for _ in range(601):
        fake.t += 0.003  # the frame's own work
        pacer.wait()
        times.append(fake.t)
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    assert max(gaps) < 1 / 60 + 0.0005 and min(gaps) > 1 / 60 - 0.0005
    assert times[-1] - times[0] == pytest.approx(10.0, abs=0.0005)  # no drift over ten seconds
    assert max(fake.sleeps) <= pacing.SLEEP_STEP_S  # never one long sleep
    # What the old loop did: one sleep for the rest of the frame, half as long again.
    old = SlowSleeps()
    coarse = make(old)
    began = old.t
    for _ in range(60):
        coarse.wait(precise=False)
        coarse.reset()  # Clock.tick has no due time to make up for
    assert (old.t - began) / 60 > 0.024


def test_a_late_frame_is_made_up_for_and_a_long_stop_is_not() -> None:
    fake = SlowSleeps()
    pacer = make(fake)
    pacer.wait()
    first = fake.t
    fake.t += 0.022  # a frame that took 22 ms: 5 ms late
    assert pacer.wait() == 0.0  # no waiting: it is due already
    pacer.wait()
    assert fake.t - first == pytest.approx(2 / 60, abs=0.0005)  # back in step: 22 + 11 ms
    fake.t += 0.5  # a calibration screen, a stall: do not rush sixty frames to catch up
    assert pacer.wait() == 0.0
    before = fake.t
    pacer.wait()
    assert fake.t - before == pytest.approx(1 / 60, abs=0.0005)


def test_a_menu_waits_with_one_plain_sleep() -> None:
    fake = SlowSleeps(factor=1.0)
    pacer = make(fake)
    pacer.wait(precise=False)
    pacer.wait(precise=False)
    assert len(fake.sleeps) == 2 and fake.sleeps[1] == pytest.approx(1 / 60)
    assert FramePacer(0).period == pytest.approx(1 / 60)  # a rate of nothing: the usual one


def test_the_real_pacer_holds_the_rate_on_this_machine() -> None:
    pacer = FramePacer(60.0)
    pacer.wait()
    start = time.monotonic()
    for _ in range(30):
        pacer.wait()
    assert time.monotonic() - start == pytest.approx(0.5, abs=0.02)


def test_frame_figures_give_median_p95_worst_late_and_what_made_frames_late() -> None:
    assert frame_figures([]) == {"count": 0}
    gaps = [0.0167] * 96 + [0.018, 0.019, 0.030, 0.040]
    parts = [{"drawing": 0.002, "showing": 0.001, "waiting for the next frame": 0.0137}] * 98
    parts += [{"drawing": 0.002, "showing": 0.020, "waiting for the next frame": 0.008}]
    parts += [{"drawing": 0.030, "showing": 0.001, "waiting for the next frame": 0.009}]
    figures = frame_figures(gaps, parts)
    assert figures["count"] == 100 and figures["median_ms"] == 16.7
    assert figures["p95_ms"] == 16.7 and figures["worst_ms"] == 40.0 and figures["late"] == 2
    assert figures["late_parts"] == {"showing": 1, "drawing": 1}
    assert figures["parts_worst_ms"]["drawing"] == 30.0
    text = pacing.figures_text(figures)
    assert "median 16.7 ms" in text and "95 of 100 under 16.7 ms" in text
    assert "worst 40.0 ms, 2 over 25 ms" in text and "showing 1" in text
    assert pacing.figures_text({"count": 0}) == "-"
    assert "0 over 25 ms" in pacing.figures_text(frame_figures([0.0167] * 10))


def test_the_display_note_says_plainly_whether_flips_wait_for_the_screen() -> None:
    off = {"driver": "cocoa", "refresh_hz": 60, "vsync_asked": False, "flip_ms": 4.2,
           "update_ms": 0.4, "vsync_seen": False}  # fmt: skip
    text = pacing.display_text(off)
    assert "refresh rate 60 a second" in text and "not asked for" in text
    assert "whole screen takes 4.2 ms" in text and "vsync off" in text
    assert pacing.pacer_for(off).period == pytest.approx(1 / 60)
    on = dict(off, vsync_asked=True, update_ms=16.6, vsync_seen=True)
    assert "vsync on" in pacing.display_text(on)
    assert pacing.pacer_for(on).period == pytest.approx(1 / 120)  # the display paces the frames
    assert pacing.pacer_for(None).period == pytest.approx(1 / 60)
    assert pacing.pacer_for({"refresh_hz": 100000}).period == pytest.approx(1 / 60)
    assert "not recorded" in pacing.display_text(None)
    assert "red" not in f"{text} {pacing.display_text(on)}".lower().replace("measured", "")


def test_opening_and_probing_the_display_without_a_real_screen(monkeypatch) -> None:
    monkeypatch.delenv(pacing.VSYNC_ENV, raising=False)
    monkeypatch.delenv(pacing.SDL_VSYNC_HINT, raising=False)
    pygame.display.init()
    try:
        surface, info = pacing.open_display((640, 360), False, 0)
        assert surface.get_size() == (640, 360) and info["vsync_asked"] is False
        pacing.probe_display(surface, info, flips=4)
        assert info["vsync_seen"] is False and info["flip_ms"] < 5.0  # the dummy driver is instant
        import os

        assert pacing.SDL_VSYNC_HINT not in os.environ  # vsync is only asked for on request
        monkeypatch.setenv(pacing.VSYNC_ENV, "1")
        _, asked = pacing.open_display((640, 360), False, 0)
        assert asked["vsync_asked"] is True and os.environ[pacing.SDL_VSYNC_HINT] == "1"
    finally:
        monkeypatch.delenv(pacing.SDL_VSYNC_HINT, raising=False)
        pygame.display.quit()


def key(k: int) -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN, key=k, unicode="", mod=0)


def test_a_moving_session_asks_for_exact_frames_and_leaves_its_frame_figures(data_dir) -> None:
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((1280, 720))
    app = App(screen, Settings(safety_acknowledged=True), HistoryStore(), AppOptions("none"))
    try:
        assert isinstance(app.top, MenuScreen) and app.top.wants_smooth_frames is False
        app.frame([key(pygame.K_t)])
        app.frame([key(pygame.K_s)])
        still = app.top
        assert isinstance(still, TrainingScreen) and still.wants_smooth_frames is False
        app.frame([key(pygame.K_ESCAPE)])
        app.frame([key(pygame.K_RETURN)])
        app.frame([key(pygame.K_t)])
        app.frame([key(pygame.K_m)])
        moving = app.top
        assert isinstance(moving, TrainingScreen) and moving.wants_smooth_frames is True
        pacer = FramePacer(240.0)  # quicker than the real thing: the figures are what matters
        first = None
        for i in range(150):
            app.frame([])
            app.frame_wait = pacer.wait()
            if i == 20:
                first = moving._drawn_pos
        assert moving._drawn_pos != first  # the position comes from the clock, whatever the rate
        assert len(moving._gaps) >= 140 and set(moving._gap_parts[-1]) == {
            "keys and shots", "drawing", "showing", "waiting for the next frame", "other",
        }  # fmt: skip
        app.frame([key(pygame.K_ESCAPE)])
        figures = moving.frame_figures
        assert figures["count"] >= 140 and 3.0 < figures["median_ms"] < 6.0
        line = (data_dir / "debug" / FRAME_TIMES_FILE).read_text(encoding="utf-8")
        assert line.count("\n") == 1 and "moving: side to side, 10 cm/s, mouse" in line
        assert "Time between frames: median" in line and "over 25 ms" in line
        # A still target leaves no line: nothing moved.
        assert still.frame_figures == {}
    finally:
        app.shutdown()
        app.store.close()
        pygame.display.quit()
