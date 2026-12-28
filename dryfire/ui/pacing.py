"""Frame pacing: when the next frame is due, how the display was opened, how smooth it was.

Why this exists (measured 2026-12-09): ``pygame.time.Clock.tick(60)`` sleeps, and
on this Mac every sleep takes longer than asked, by up to half: a 16 ms sleep
takes 18 ms in the front app and 22 ms in a session without a window. A moving
target was therefore drawn 55 times a second on a screen that shows 60, and the
picture stuttered. :class:`FramePacer` waits with many short sleeps and a last
stretch of under 2 ms without sleeping, towards a due time that advances by
exactly one period, so the rate is exact and a late frame is made up for.

The pacer says nothing about *where* the target is: the position always comes
from the clock (``SessionController.target_centre_at(now)``), never from
counting frames, so the motion is right whatever the pacing.

Pure Python but for :func:`open_display` and :func:`probe_display`, which need
pygame and are imported by the app and the self-test only.
"""

from __future__ import annotations

import os
import statistics
import time
from collections.abc import Callable, Sequence
from typing import Any

FRAME_RATE_HZ = 60.0
SLEEP_STEP_S = 0.001
"""One short sleep. On this Mac it takes about 1.5 ms, now and then 4."""
SPIN_S = 0.002
"""The last stretch before a frame is due is waited out without sleeping."""
LATE_FRAME_MS = 25.0
"""A gap between two frames longer than this is a visible hitch at 60 a second."""

VSYNC_ENV = "DRYFIRE_VSYNC"
"""Set to 1 to ask the display to wait for the screen's refresh (not the default: see docs)."""
SDL_VSYNC_HINT = "SDL_RENDER_VSYNC"
PROBE_FLIPS = 12
VSYNC_SEEN_FRACTION = 0.6
"""Flips in a row that take this much of a refresh period each are waiting for the screen."""


class FramePacer:
    """Waits until the next frame is due.

    ``wait()`` returns when the frame is due. Due times advance by exactly one
    period, so sleeping a little long on one frame does not slow the rate. After
    a frame that took more than a whole period too long, pacing starts afresh
    from now instead of rushing to catch up.

    ``precise=False`` waits with one plain sleep, as ``Clock.tick`` does: enough
    for a menu, and it leaves the processor alone.
    """

    def __init__(
        self,
        rate_hz: float = FRAME_RATE_HZ,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.period = 1.0 / float(rate_hz) if rate_hz and rate_hz > 0 else 1.0 / FRAME_RATE_HZ
        self._clock = clock
        self._sleep = sleep
        self._due: float | None = None

    def reset(self) -> None:
        """Forget the rhythm: the next ``wait`` returns one period from now."""
        self._due = None

    def wait(self, precise: bool = True) -> float:
        """Wait until the next frame is due; return the time waited, in seconds."""
        clock = self._clock
        start = clock()
        if self._due is None or start - self._due > 2.0 * self.period:
            due = start + self.period if self._due is None else start
        else:
            due = self._due + self.period
        self._due = due
        if not precise:
            if due > start:
                self._sleep(due - start)
            return clock() - start
        while True:
            left = due - clock()
            if left <= 0.0:
                break
            if left > SPIN_S:
                self._sleep(min(SLEEP_STEP_S, left - SPIN_S))
            else:
                self._sleep(0.0)  # gives other threads a turn; returns at once
        return clock() - start


def frame_figures(
    gaps_s: Sequence[float], parts: Sequence[dict[str, float]] | None = None
) -> dict[str, Any]:
    """Return how smooth a run of frames was, from the times between its flips.

    ``median_ms``, ``p95_ms`` (95 of 100 gaps were shorter), ``worst_ms`` and
    ``late`` (the number of gaps over :data:`LATE_FRAME_MS`). With ``parts``
    (for each gap, the seconds spent in each named part of the frame) also
    ``late_parts``: for the late gaps, how often each part was the longest.
    """
    if not gaps_s:
        return {"count": 0}
    gaps = sorted(float(g) * 1000.0 for g in gaps_s)
    count = len(gaps)
    out: dict[str, Any] = {
        "count": count,
        "median_ms": round(statistics.median(gaps), 1),
        "p95_ms": round(gaps[min(count - 1, int(0.95 * count))], 1),
        "worst_ms": round(gaps[-1], 1),
        "late": sum(1 for g in gaps if g > LATE_FRAME_MS),
    }
    if parts is not None and len(parts) == len(gaps_s):
        blame: dict[str, int] = {}
        for gap, part in zip(gaps_s, parts, strict=True):
            if gap * 1000.0 > LATE_FRAME_MS and part:
                name = max(part, key=lambda k: part[k])
                blame[name] = blame.get(name, 0) + 1
        out["late_parts"] = dict(sorted(blame.items(), key=lambda item: -item[1]))
        names = sorted({name for part in parts for name in part})
        out["parts_median_ms"] = {
            name: round(statistics.median(p.get(name, 0.0) for p in parts) * 1000.0, 2)
            for name in names
        }
        out["parts_worst_ms"] = {
            name: round(max(p.get(name, 0.0) for p in parts) * 1000.0, 1) for name in names
        }
    return out


def figures_text(figures: dict[str, Any]) -> str:
    """Return frame figures in plain words, for example for ``selftest.txt``."""
    if not figures or not figures.get("count"):
        return "-"
    text = (
        f"median {figures['median_ms']:.1f} ms, 95 of 100 under {figures['p95_ms']:.1f} ms, "
        f"worst {figures['worst_ms']:.1f} ms, {figures['late']} over {LATE_FRAME_MS:.0f} ms"
    )
    blame = figures.get("late_parts")
    if blame:
        text += " (longest part of those: " + ", ".join(
            f"{name} {count}" for name, count in blame.items()
        ) + ")"
    return text


# --------------------------------------------------------------------------------------
# The display (pygame)
# --------------------------------------------------------------------------------------


def vsync_wanted() -> bool:
    """True when ``DRYFIRE_VSYNC`` asks for flips that wait for the screen's refresh."""
    return os.environ.get(VSYNC_ENV, "").strip().lower() in ("1", "yes", "true", "on")


def open_display(
    size: tuple[int, int], fullscreen: bool, index: int
) -> tuple[Any, dict[str, Any]]:
    """Open the window; return the surface and a note of how it was opened.

    The window is opened as it always was (a plain software surface). With
    ``DRYFIRE_VSYNC=1`` in the environment SDL is asked to wait for the
    screen's refresh when a frame is shown; whether it really does is measured
    by :func:`probe_display`, never taken on trust.
    """
    import pygame

    asked = vsync_wanted()
    if asked:
        os.environ.setdefault(SDL_VSYNC_HINT, "1")
    if fullscreen:
        surface = pygame.display.set_mode((0, 0), pygame.FULLSCREEN, display=index)
    else:
        surface = pygame.display.set_mode(size, display=index)
    refresh = 0
    try:
        refresh = int(pygame.display.get_current_refresh_rate())
    except (AttributeError, pygame.error):  # an older pygame, or no window
        refresh = 0
    info: dict[str, Any] = {
        "driver": pygame.display.get_driver(),
        "vsync_asked": asked,
        "refresh_hz": refresh if refresh > 0 else None,
    }
    return surface, info


def probe_display(surface: Any, info: dict[str, Any], flips: int = PROBE_FLIPS) -> dict[str, Any]:
    """Measure what showing a frame costs on this display, and whether it waits for the refresh.

    Shows the present picture ``flips`` times in a row, whole, and then a small
    corner of it as often, with no pause. Adds to ``info``: ``flip_ms`` (a
    whole-screen flip), ``update_ms`` (a small rectangle), and ``vsync_seen``:
    True when the small updates took most of a refresh period each, which means
    the display made them wait for the screen's refresh.
    """
    import pygame

    def timed(show: Callable[[], None]) -> float:
        times = []
        for _ in range(max(3, flips)):
            t = time.perf_counter()
            show()
            times.append(time.perf_counter() - t)
        return statistics.median(times[1:]) * 1000.0  # the first one may set things up

    corner = pygame.Rect(0, 0, 8, 8)
    info["flip_ms"] = round(timed(pygame.display.flip), 2)
    info["update_ms"] = round(timed(lambda: pygame.display.update(corner)), 2)
    period_ms = 1000.0 / float(info.get("refresh_hz") or FRAME_RATE_HZ)
    info["vsync_seen"] = bool(info["update_ms"] >= VSYNC_SEEN_FRACTION * period_ms)
    return info


def pacer_for(info: dict[str, Any] | None) -> FramePacer:
    """Return the pacer that suits a display opened by :func:`open_display`.

    Normally: the screen's refresh rate as reported (60 when it is not). When
    the display itself was seen to wait for the refresh, each shown frame is
    paced by it already; the pacer then only keeps frames that show nothing
    from running away (twice the refresh rate).
    """
    info = info or {}
    rate = float(info.get("refresh_hz") or FRAME_RATE_HZ)
    if not 30.0 <= rate <= 240.0:
        rate = FRAME_RATE_HZ
    if info.get("vsync_seen"):
        rate *= 2.0
    return FramePacer(rate)


def display_text(info: dict[str, Any] | None) -> str:
    """Return one plain line on how the display was opened and what a frame costs on it."""
    if not info:
        return "How the screen was opened: not recorded."
    refresh = info.get("refresh_hz")
    parts = [
        f"driver {info.get('driver', '?')}",
        f"refresh rate {refresh} a second" if refresh else "refresh rate not reported",
        "waiting for the refresh (vsync) asked for" if info.get("vsync_asked")
        else "waiting for the refresh (vsync) not asked for",
    ]  # fmt: skip
    text = "Screen opened with: " + ", ".join(parts) + "."
    if "flip_ms" in info:
        text += (
            f" Showing the whole screen takes {info['flip_ms']:.1f} ms, a small part "
            f"{info['update_ms']:.1f} ms: "
        )
        if info.get("vsync_seen"):
            text += "the display waits for the refresh (vsync on), and that paces the frames."
        else:
            text += (
                "the display does not wait for the refresh (vsync off); the app times its "
                "frames itself."
            )
    return text


__all__ = [
    "FRAME_RATE_HZ",
    "LATE_FRAME_MS",
    "VSYNC_ENV",
    "FramePacer",
    "display_text",
    "figures_text",
    "frame_figures",
    "open_display",
    "pacer_for",
    "probe_display",
    "vsync_wanted",
]
