"""Noticing that the target screen went away or the Mac slept, and that it came back.

For a Mac that drives a TV with its lid closed: when the TV is turned off or
switched to another input, macOS may drop the display; a Mac with no display
may sleep. The app must then stop counting shots and, when the screen is back,
open its window on it again.

Pure logic (no pygame), so fake lists of screens and fake clocks are enough to
test it:

* :class:`ClockGap`: a long gap between two frames. It watches two clocks,
  because on macOS ``time.monotonic()`` stops while the Mac sleeps and only
  the wall clock (``time.time()``) shows the time that passed.
* :class:`DisplayWatch`: reads the list of screen sizes now and then and says
  ``LOST`` when the chosen screen (known by its pixel size) is no longer in it,
  or the window could not be shown, ``RETURNED`` when it is back, and
  ``SLEPT`` after a long gap between frames.

The app decides what each change means for the screen on show (a training
session pauses, the menu only gets its window back).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

GAP_S = 3.0
"""A gap between two frames longer than this: the Mac slept or the app was stopped.

Frames come 60 times a second; the app's own waits (opening the camera, the
history screen) restart the clock first, so they never count."""
POLL_S = 0.5
"""How often the list of screens is read."""

LOST = "lost"
RETURNED = "returned"
SLEPT = "slept"

STATE_RUNNING = "running"
STATE_LOST = "lost"


class ClockGap:
    """Finds a long gap between two frames on either of two clocks."""

    def __init__(self, limit_s: float = GAP_S) -> None:
        self.limit_s = float(limit_s)
        self._mono: float | None = None
        self._wall: float | None = None

    def reset(self, mono: float, wall: float) -> None:
        """Start counting from now (after a wait the app made itself)."""
        self._mono, self._wall = float(mono), float(wall)

    def check(self, mono: float, wall: float) -> float:
        """Note a frame at these times; return the gap in seconds if it was long, else 0.0.

        The longer of the two clocks' gaps counts. A wall clock set backwards
        gives no gap.
        """
        gap = 0.0
        if self._mono is not None and self._wall is not None:
            gap = max(float(mono) - self._mono, float(wall) - self._wall, 0.0)
        self.reset(mono, wall)
        return gap if gap > self.limit_s else 0.0


@dataclass(frozen=True)
class DisplayChange:
    """What the watch noticed: ``kind`` is LOST, RETURNED or SLEPT."""

    kind: str
    reason: str = ""
    gap_s: float = 0.0


def size_present(target: tuple[int, int], sizes: Sequence[Sequence[int]] | None) -> bool:
    """True when a screen of ``target`` pixel size is in ``sizes``."""
    if not sizes:
        return False
    want = (int(target[0]), int(target[1]))
    return any((int(s[0]), int(s[1])) == want for s in sizes)


class DisplayWatch:
    """Running or lost: is the chosen screen there to show the window on?

    Call :meth:`observe` once a frame with both clocks and a way to read the
    screen sizes (read at most every ``poll_s`` seconds). Call
    :meth:`surface_failed` when drawing or showing the window failed, and
    :meth:`reopened` when the window was opened again.
    """

    def __init__(
        self,
        target_size: tuple[int, int],
        *,
        poll_s: float = POLL_S,
        gap_s: float = GAP_S,
    ) -> None:
        self.target_size = (int(target_size[0]), int(target_size[1]))
        self.poll_s = float(poll_s)
        self.gap = ClockGap(gap_s)
        self.state = STATE_RUNNING
        self.reason = ""
        self._next_poll: float | None = None
        self._surface_bad = False

    @property
    def lost(self) -> bool:
        """True while the window has no screen to be shown on."""
        return self.state == STATE_LOST

    def reset_clock(self, mono: float, wall: float) -> None:
        """The app waited on purpose: do not count the wait as a gap."""
        self.gap.reset(mono, wall)

    def surface_failed(self, reason: str = "") -> None:
        """Drawing or showing the window failed: the screen counts as lost."""
        if not self._surface_bad:
            self._next_poll = None  # look again at the next frame, once; then every poll_s
        self._surface_bad = True
        self.reason = reason or self.reason

    def reopened(self) -> None:
        """The window was opened again on the screen."""
        self._surface_bad = False

    def reopen_failed(self, reason: str = "") -> None:
        """The screen is listed again but the window could not be opened: still lost.

        The next try comes after the next poll.
        """
        self.state = STATE_LOST
        self._surface_bad = True
        self.reason = reason or self.reason or "the window could not be opened again"

    def observe(
        self, mono: float, wall: float, read_sizes: Callable[[], Sequence[Sequence[int]] | None]
    ) -> list[DisplayChange]:
        """Note one frame; return what changed (oldest first, usually nothing).

        ``read_sizes()`` returns the pixel sizes of the connected screens; it is
        called only every ``poll_s`` seconds and when something went wrong. An
        exception from it counts as "no screens".
        """
        changes: list[DisplayChange] = []
        gap = self.gap.check(mono, wall)
        if gap:
            changes.append(DisplayChange(SLEPT, f"no frame for {gap:.0f} s", gap))
            self._next_poll = None
        if self._next_poll is not None and mono < self._next_poll:
            return changes
        self._next_poll = mono + self.poll_s
        try:
            sizes = read_sizes()
        except Exception:  # noqa: BLE001 - a screen list that cannot be read: no screen
            sizes = None
        present = size_present(self.target_size, sizes)
        if self.state == STATE_RUNNING:
            if not present or self._surface_bad:
                self.state = STATE_LOST
                if not present:
                    self.reason = (
                        f"the screen ({self.target_size[0]}x{self.target_size[1]}) went away"
                    )
                elif not self.reason:
                    self.reason = "the window could not be shown"
                changes.append(DisplayChange(LOST, self.reason))
        elif present:
            self.state = STATE_RUNNING
            changes.append(DisplayChange(RETURNED, self.reason))
            self.reason = ""
        elif sizes:
            # The screen is back, but at another pixel size (a TV that came back at
            # another resolution): the app reopens on another listed screen and
            # sets ``target_size`` to what it got.
            self.state = STATE_RUNNING
            changes.append(DisplayChange(RETURNED, self.reason))
            self.reason = ""
        return changes


__all__ = [
    "GAP_S",
    "LOST",
    "POLL_S",
    "RETURNED",
    "SLEPT",
    "ClockGap",
    "DisplayChange",
    "DisplayWatch",
    "size_present",
]
