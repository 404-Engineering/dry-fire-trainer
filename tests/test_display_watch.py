"""The display watch: long frame gaps, the chosen screen going away and coming back."""

from __future__ import annotations

from dryfire.display_watch import (
    LOST,
    RETURNED,
    SLEPT,
    ClockGap,
    DisplayWatch,
    size_present,
)

TV = (1920, 1080)
MAC = (1536, 960)


class Screens:
    """A fake list of screens that counts how often it is read."""

    def __init__(self, *sizes) -> None:
        self.sizes = list(sizes)
        self.reads = 0

    def __call__(self):
        self.reads += 1
        return list(self.sizes)


def kinds(changes) -> list[str]:
    return [c.kind for c in changes]


def test_clock_gap_ignores_normal_frames_and_finds_a_long_one() -> None:
    gap = ClockGap(3.0)
    assert gap.check(100.0, 5000.0) == 0.0  # the first frame: nothing to compare
    t = 100.0
    for _ in range(200):
        t += 1 / 60
        assert gap.check(t, 5000.0 + (t - 100.0)) == 0.0
    assert gap.check(t + 2.9, 5000.0 + (t - 100.0) + 2.9) == 0.0  # a slow moment: not a gap
    assert gap.check(t + 2.9 + 10.0, 5000.0 + (t - 100.0) + 12.9) > 9.9


def test_clock_gap_sees_sleep_on_the_wall_clock_when_monotonic_stopped() -> None:
    # On macOS time.monotonic() does not count while the Mac sleeps.
    gap = ClockGap(3.0)
    gap.check(10.0, 1000.0)
    assert gap.check(10.02, 1000.02 + 600.0) > 599.0


def test_clock_gap_ignores_a_wall_clock_set_backwards_and_a_reset() -> None:
    gap = ClockGap(3.0)
    gap.check(10.0, 1000.0)
    assert gap.check(10.02, 900.0) == 0.0
    gap.reset(30.0, 920.0)  # the app waited on purpose (opening the camera)
    assert gap.check(30.02, 920.02) == 0.0


def test_size_present() -> None:
    assert size_present(TV, [MAC, TV])
    assert not size_present(TV, [MAC])
    assert not size_present(TV, [])
    assert not size_present(TV, None)


def test_one_screen_that_never_goes_away_gives_no_change() -> None:
    screens = Screens(MAC)
    watch = DisplayWatch(MAC, poll_s=0.5)
    t = 0.0
    for _ in range(600):  # ten seconds of frames
        assert watch.observe(t, 1000.0 + t, screens) == []
        t += 1 / 60
    assert not watch.lost
    assert 18 <= screens.reads <= 22  # read twice a second, not every frame


def test_tv_off_then_on() -> None:
    screens = Screens(TV)
    watch = DisplayWatch(TV, poll_s=0.5)
    assert watch.observe(0.0, 0.0, screens) == []
    screens.sizes = []  # TV turned off: macOS drops the display
    assert watch.observe(0.2, 0.2, screens) == []  # not read yet
    changes = watch.observe(0.6, 0.6, screens)
    assert kinds(changes) == [LOST] and "1920x1080" in changes[0].reason
    assert watch.lost
    assert watch.observe(1.2, 1.2, screens) == []  # still lost: said once only
    screens.sizes = [TV]
    changes = watch.observe(1.8, 1.8, screens)
    assert kinds(changes) == [RETURNED] and "went away" in changes[0].reason
    assert not watch.lost


def test_another_screen_left_pauses_then_moves_to_the_one_that_is_listed() -> None:
    # Lid open, TV switched to another input: only the built-in screen is listed.
    screens = Screens(TV, MAC)
    watch = DisplayWatch(TV, poll_s=0.5)
    watch.observe(0.0, 0.0, screens)
    screens.sizes = [MAC]
    assert kinds(watch.observe(0.6, 0.6, screens)) == [LOST]
    # The TV's size is absent but a screen is listed: treated as back at a new size.
    assert kinds(watch.observe(1.2, 1.2, screens)) == [RETURNED]
    assert not watch.lost


def test_a_screen_back_at_another_size_is_returned() -> None:
    screens = Screens(TV)
    watch = DisplayWatch(TV, poll_s=0.5)
    watch.observe(0.0, 0.0, screens)
    screens.sizes = []
    assert kinds(watch.observe(0.6, 0.6, screens)) == [LOST]
    screens.sizes = [(1280, 720)]  # the TV came back at 720p
    assert kinds(watch.observe(1.2, 1.2, screens)) == [RETURNED]
    watch.target_size = (1280, 720)  # what the app does after it reopened the window
    assert watch.observe(1.8, 1.8, screens) == [] and not watch.lost


def test_a_failing_surface_does_not_read_the_screens_every_frame() -> None:
    screens = Screens(TV)
    watch = DisplayWatch(TV, poll_s=0.5)
    clock = 0.0
    watch.observe(clock, clock, screens)
    for _ in range(600):  # ten seconds at 60 frames a second, every frame's flip fails
        clock += 1 / 60
        watch.surface_failed("flip failed")
        for change in watch.observe(clock, clock, screens):
            if change.kind == RETURNED:
                watch.reopen_failed("no mode")  # the window server refuses
    assert screens.reads <= 25, screens.reads  # about one read per 0.5 s, not 600


def test_a_list_that_cannot_be_read_counts_as_no_screen() -> None:
    def broken():
        raise RuntimeError("video system not initialised")

    watch = DisplayWatch(TV)
    assert kinds(watch.observe(0.0, 0.0, broken)) == [LOST]


def test_sleep_and_wake_with_the_screen_there_is_slept_only() -> None:
    screens = Screens(TV)
    watch = DisplayWatch(TV)
    watch.observe(0.0, 0.0, screens)
    watch.observe(0.02, 0.02, screens)
    changes = watch.observe(0.04, 300.0, screens)
    assert kinds(changes) == [SLEPT] and changes[0].gap_s > 299
    assert not watch.lost


def test_sleep_with_the_screen_gone_then_back() -> None:
    screens = Screens(TV)
    watch = DisplayWatch(TV)
    watch.observe(0.0, 0.0, screens)
    screens.sizes = []
    assert kinds(watch.observe(0.04, 300.0, screens)) == [SLEPT, LOST]
    screens.sizes = [TV]
    assert kinds(watch.observe(0.6, 300.6, screens)) == [RETURNED]


def test_a_window_that_cannot_be_shown_counts_as_lost_and_is_retried() -> None:
    screens = Screens(TV)
    watch = DisplayWatch(TV, poll_s=0.5)
    watch.observe(0.0, 0.0, screens)
    watch.surface_failed("display Surface quit")
    changes = watch.observe(0.02, 0.02, screens)  # looked at again at once
    assert kinds(changes) == [LOST] and changes[0].reason == "display Surface quit"
    # The screen is listed, so the next poll says it is back: the app opens the window.
    assert kinds(watch.observe(0.6, 0.6, screens)) == [RETURNED]
    watch.reopen_failed()  # ... and that failed: lost again, without a second LOST
    assert watch.lost
    assert watch.observe(0.7, 0.7, screens) == []
    assert kinds(watch.observe(1.2, 1.2, screens)) == [RETURNED]
    watch.reopened()
    assert watch.observe(1.8, 1.8, screens) == [] and not watch.lost
