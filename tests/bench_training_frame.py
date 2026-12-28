"""Frame time of the training screen with a moving target, on SDL's dummy driver.

    uv run python tests/bench_training_frame.py [WIDTH HEIGHT]

Not a test (pytest does not collect it): a small benchmark for developers.
It measures what the app does per frame without the display itself: update,
draw (and the hand-over to SDL, which does nothing on the dummy driver). On the
real screen the hand-over costs extra; see the note it prints.

``measure()`` is also used by ``tests/test_ui_training_motion.py`` with a loose limit.
"""

from __future__ import annotations

import os
import statistics
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402

from dryfire.app import App, AppOptions  # noqa: E402
from dryfire.types import Settings  # noqa: E402
from dryfire.ui.training import TrainingScreen  # noqa: E402


def _key(k: int) -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN, key=k, unicode="", mod=0)


def _stats(times: list[float]) -> dict[str, float]:
    times = sorted(times)
    return {
        "frames": len(times),
        "median_ms": round(statistics.median(times) * 1000.0, 2),
        "p99_ms": round(times[min(len(times) - 1, int(len(times) * 0.99))] * 1000.0, 2),
        "worst_ms": round(times[-1] * 1000.0, 2),
    }


def measure(
    size: tuple[int, int] = (3840, 2160),
    mode: str = "moving",
    frames: int = 240,
    target_id: str = "bullseye",
    shots: int = 10,
) -> dict[str, dict[str, float]]:
    """Run a mouse session in ``mode`` and time its frames.

    Returns three groups: ``moving`` (plain frames, the target redrawn where
    it now is), ``shot`` (frames in which a shot landed: every text is painted
    afresh) and ``still`` (frames of a static session with nothing changing).
    """
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode(size)
    try:
        settings = Settings(
            safety_acknowledged=True, training_mode=mode, motion_speed="fast", target_id=target_id
        )
        app = App(screen, settings, None, AppOptions(camera_mode="none"))
        app.frame([_key(pygame.K_t)])
        app.frame([_key(pygame.K_RETURN)])
        training = app.top
        assert isinstance(training, TrainingScreen), training
        c = training.controller
        plain: list[float] = []
        with_shot: list[float] = []
        every = max(2, frames // max(1, shots))
        for i in range(frames):
            events = []
            if shots and i % every == every - 1:
                x, y = c.present_centre()
                pos = (int(x) + 7 * (i % 9), int(y) - 5 * (i % 7))
                events = [pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=1)]
            started = time.perf_counter()
            app.frame(events)
            (with_shot if events else plain).append(time.perf_counter() - started)
            time.sleep(0.004)  # let the target travel between frames, as at 60 a second
        rects = training._drawn_rects or []  # noqa: SLF001 - a benchmark may look inside
        drawn_px = sum(r.width * r.height for r in rects)
        out = {"moving": _stats(plain), "shot": _stats(with_shot or [0.0])}
        out["moving"]["repainted_px"] = drawn_px
        app.shutdown()
        # A still target with nothing changing, for comparison (what the app did before).
        settings = Settings(safety_acknowledged=True, target_id=target_id)
        app = App(screen, settings, None, AppOptions(camera_mode="none"))
        app.frame([_key(pygame.K_t)])
        app.frame([_key(pygame.K_RETURN)])
        still: list[float] = []
        for _ in range(60):
            started = time.perf_counter()
            app.frame([])
            still.append(time.perf_counter() - started)
        out["still"] = _stats(still)
        app.shutdown()
        return out
    finally:
        pygame.display.quit()


def main(argv: list[str]) -> int:
    """Print the frame times for the moving and the jump mode at the given size."""
    size = (int(argv[1]), int(argv[2])) if len(argv) >= 3 else (3840, 2160)
    print(f"Training screen frame times at {size[0]}x{size[1]}, dummy video driver")
    print("(budget at 60 frames a second: 16.7 ms a frame)")
    for target in ("bullseye", "silhouette"):
        for mode in ("moving", "jump"):
            result = measure(size, mode, target_id=target)
            for group in ("moving", "shot", "still"):
                r = result[group]
                label = {"moving": "plain frame", "shot": "frame with a shot",
                         "still": "static, nothing changing"}[group]  # fmt: skip
                extra = ""
                if group == "moving":
                    extra = f", {r['repainted_px'] / 1e6:.2f} million px repainted"
                print(
                    f"  {target:<10} {mode:<6} {label:<26} median {r['median_ms']:6.2f} ms   "
                    f"99th {r['p99_ms']:6.2f} ms   worst {r['worst_ms']:6.2f} ms   "
                    f"({r['frames']} frames{extra})"
                )
    print(
        "Not measured here: handing the picture to the real display (the dummy driver has "
        "none). A still target hands over the whole screen every frame; a moving target "
        "hands over only the repainted rectangle."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
