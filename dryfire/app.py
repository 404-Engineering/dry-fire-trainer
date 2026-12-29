"""The dry-fire trainer app: window, screen stack and command line.

    uv run dryfire                      full screen on the largest display
    uv run dryfire --windowed           a normal window (development)
    uv run dryfire --display 1          full screen on display 1
    uv run dryfire --no-camera          mouse only
    uv run dryfire --fake-camera        synthetic camera: the whole pipeline, no hardware
    uv run dryfire --selftest 20 --out DIR [--display N] [--fake-camera]

Use with an unloaded firearm only, with no ammunition in the room.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pygame

from dryfire import config, displays
from dryfire.calibration import Calibration
from dryfire.display_watch import LOST, RETURNED, SLEPT, DisplayWatch
from dryfire.history import HistoryError, HistoryStore
from dryfire.history_view import run_history_screen
from dryfire.types import OVERSCAN_PCT_MAX, Settings
from dryfire.ui import pacing, theme
from dryfire.ui.pipeline import (
    CameraPipeline,
    calibration_problem,
    fake_calibration,
    load_calibration,
    make_fake_camera,
)
from dryfire.ui.screens import (
    ChoiceScreen,
    MenuScreen,
    ModeChoiceScreen,
    SafetyScreen,
    Screen,
    SettingsScreen,
)
from dryfire.ui.session import MODE_CAMERA, MODE_MOUSE, fit_message, load_target, working_display

FRAME_RATE = 60
WINDOW_SIZE = (1280, 720)
CAMERA_REAL = "real"
CAMERA_FAKE = "fake"
CAMERA_NONE = "none"
CAMERA_STALE_S = 1.5
"""After the Mac slept: a camera whose newest frame is older than this is opened again."""

EventSource = Callable[[], Iterable[Any]] | Iterable[Iterable[Any]]


@dataclass
class AppOptions:
    """How the app was started."""

    camera_mode: str = CAMERA_REAL
    fullscreen: bool = True
    display_count: int = 1
    # Pixel sizes of the connected screens (for remembering the chosen one), and a
    # note to show when the remembered screen was not found.
    display_sizes: tuple[tuple[int, int], ...] = ()
    screen_note: str = ""
    # Watch for the screen going away (TV off, input switched) and for the Mac
    # sleeping; ``display_index`` is the screen the window was opened on.
    watch_displays: bool = False
    display_index: int = 0


def _open_real_camera(settings: Settings) -> Any:
    from dryfire.camera import open_camera

    return open_camera(
        settings.camera_name, settings.camera_width, settings.camera_height, settings.camera_fps
    )


def _list_real_cameras() -> list[str]:
    from dryfire.camera import list_cameras

    return [info.name for info in list_cameras()]


class App:
    """The screen stack, the camera pipeline and the things screens ask for."""

    def __init__(
        self,
        screen: pygame.Surface,
        settings: Settings,
        store: HistoryStore | None,
        options: AppOptions | None = None,
        *,
        camera_opener: Callable[[Settings], Any] | None = None,
        camera_lister: Callable[[], list[str]] | None = None,
        display_lister: Callable[[], Sequence[tuple[int, int]]] | None = None,
        window_opener: Callable[..., tuple[Any, dict[str, Any]]] | None = None,
        wall_clock: Callable[[], float] | None = None,
    ) -> None:
        theme.reset_fonts()  # pygame may have been restarted since the last App
        self.screen = screen
        self.settings = settings
        self.store = store
        self.options = options or AppOptions()
        self.fullscreen = self.options.fullscreen
        self.display_count = self.options.display_count
        self.size: tuple[int, int] = screen.get_size()
        self._camera_opener = camera_opener
        self._camera_lister = camera_lister
        self.pipeline: CameraPipeline | None = None
        self.calibration: Calibration | None = None
        self.running = True
        self.stack: list[Screen] = []
        self.history_error = ""
        # How the window was opened and what a frame costs on it (pacing.open_display).
        self.display_info: dict[str, Any] = {}
        # Seconds the last frame spent in each part, and waiting before it (for frame figures).
        self.frame_parts: dict[str, float] = {}
        self.frame_wait = 0.0
        self._script: Iterator[Iterable[Any]] | None = None
        self._event_fn: Callable[[], Iterable[Any]] | None = None
        # The screen watch (see dryfire.display_watch); None: not watched (scripted tests).
        self._display_lister = display_lister or pygame.display.get_desktop_sizes
        self._window_opener = window_opener or pacing.open_display
        self.wall = wall_clock or time.time
        self.watch: DisplayWatch | None = None
        if self.options.watch_displays:
            self.watch = DisplayWatch(self._watched_size())
        self._camera_check = False  # after a sleep: is the camera still giving frames?
        self.display_profile, changed = working_display(settings, self.size, self.fullscreen)
        if changed:
            self.save_settings()
        self.push(MenuScreen(self))
        if not settings.safety_acknowledged:
            self.push(SafetyScreen(self, first_run=True))

    # ------------------------------------------------------------------ stack

    @property
    def top(self) -> Screen | None:
        """The screen on show."""
        return self.stack[-1] if self.stack else None

    def push(self, screen: Screen) -> None:
        """Show a new screen on top."""
        self.stack.append(screen)
        screen.dirty = True
        screen.on_enter()

    def pop(self) -> None:
        """Close the top screen; the one below resumes."""
        if not self.stack:
            return
        self.stack.pop().on_leave()
        if self.stack:
            self.stack[-1].on_resume()
        else:
            self.running = False

    def replace(self, screen: Screen) -> None:
        """Swap the top screen for another."""
        if self.stack:
            self.stack.pop().on_leave()
        self.push(screen)

    def quit(self) -> None:
        """Leave the app at the end of this frame."""
        self.running = False

    def now(self) -> float:
        """The clock the screens use."""
        return time.monotonic()

    # ------------------------------------------------------------------ screen watch

    def _watched_size(self) -> tuple[int, int]:
        """The pixel size of the screen the window is on (from the list at the start)."""
        sizes = self.options.display_sizes
        index = self.options.display_index
        if 0 <= index < len(sizes):
            return (int(sizes[index][0]), int(sizes[index][1]))
        return (int(self.size[0]), int(self.size[1]))

    def _watch_frame(self) -> None:
        """Look for a long gap since the last frame and for the screen going or coming back."""
        watch = self.watch
        if watch is None:
            return
        for change in watch.observe(self.now(), self.wall(), self._display_lister):
            if change.kind == RETURNED and not self._reopen_window():
                continue  # still no window: the screens stay as they are, tried again soon
            if change.kind in (LOST, SLEPT, RETURNED):
                self._camera_check = True  # the Mac may have slept: look at the camera
            for screen in list(self.stack):
                if screen in self.stack:
                    screen.display_interrupted(change)

    def _reopen_window(self) -> bool:
        """Open the window again, full screen on the remembered screen. False if it failed."""
        watch = self.watch
        assert watch is not None
        try:
            sizes = [(int(w), int(h)) for w, h in self._display_lister()]
            index, _ = displays.choose_screen(
                None, self.options.display_index, watch.target_size, sizes
            )
            screen, info = self._window_opener(self.size, self.fullscreen, index)
            new_size = tuple(screen.get_size())
        except Exception as exc:  # noqa: BLE001 - whatever the window server raises: stay lost
            watch.reopen_failed(str(exc))
            return False
        watch.reopened()
        self.screen = screen
        self.display_info = {**self.display_info, **info}
        if new_size != tuple(self.size):
            self._screen_size_changed((int(new_size[0]), int(new_size[1])))
        for screen_ in self.stack:
            screen_.dirty = True
        return True

    def _screen_size_changed(self, new_size: tuple[int, int]) -> None:
        """The screen came back with another pixel size: end the session, back to the menu."""
        old = self.size
        ended = False
        while any(s.needs_fixed_size for s in self.stack):
            self.pop()  # a training session saves its shots as it leaves
            ended = True
        self.size = new_size
        if self.watch is not None:
            self.watch.target_size = (int(new_size[0]), int(new_size[1]))
        self.display_profile, changed = working_display(self.settings, self.size, self.fullscreen)
        if changed:
            self.save_settings()
        self.close_camera()  # its calibration was for the old size; opened again when needed
        self.calibration = None
        note = (
            f"The screen came back at {new_size[0]}x{new_size[1]} px "
            f"instead of {old[0]}x{old[1]}"
        )
        self.options.screen_note = note + (
            ": the session was ended (shots so far saved)." if ended else "."
        )

    # ------------------------------------------------------------------ settings

    def save_settings(self) -> None:
        """Write the settings file now."""
        config.save_settings(self.settings)

    def acknowledge_safety(self) -> None:
        """Remember that the safety check was acknowledged."""
        self.settings.safety_acknowledged = True
        self.save_settings()

    def settings_changed(self, key: str) -> None:
        """Called by the settings screen after each saved change."""
        self.display_profile, _ = working_display(self.settings, self.size, self.fullscreen)
        if key in ("camera_name", "camera_size"):
            self.close_camera()
        elif key in ("display",):
            self.calibration = None
            if self.pipeline is not None and not self.pipeline.fake:
                self.calibration = load_calibration(self.display_profile.name, self.size)
                self.pipeline.set_calibration(self.calibration)
        else:
            self.apply_detect_params()

    def set_overscan(self, pct: float) -> None:
        """Set and save the overscan percent (0 to the maximum, in steps of half a percent)."""
        steps = round(min(OVERSCAN_PCT_MAX, max(0.0, pct)) / displays.OVERSCAN_PCT_STEP)
        self.settings.overscan_pct = steps * displays.OVERSCAN_PCT_STEP
        self.save_settings()

    def overscan_inset(self) -> tuple[int, int]:
        """The strip (x, y px) kept clear at each screen edge for a TV that crops its picture."""
        return displays.overscan_inset_px(self.size, self.settings.overscan_pct)

    def apply_detect_params(self) -> None:
        """Hand the current detection settings to the running detector."""
        if self.pipeline is not None:
            self.pipeline.set_params(copy.copy(self.settings.detect))

    def camera_names(self) -> list[str]:
        """Names of the cameras found (empty if they cannot be listed)."""
        if self.options.camera_mode != CAMERA_REAL and self._camera_lister is None:
            return []
        try:
            return list((self._camera_lister or _list_real_cameras)())
        except Exception:  # noqa: BLE001 - the settings screen still works without the list
            return []

    # ------------------------------------------------------------------ camera

    def ensure_camera(self) -> str | None:
        """Make sure the camera pipeline runs. Returns an error message, or None when it does."""
        mode = self.options.camera_mode
        if mode == CAMERA_NONE:
            return "The app was started with --no-camera. Start it without that option."
        if self.pipeline is not None:
            if self.pipeline.status == "running" and not self._camera_stale():
                return None
            self.close_camera()
        self._camera_check = False
        self._busy("Opening the camera ...")
        fake = mode == CAMERA_FAKE
        try:
            if fake:
                camera = make_fake_camera(self.size, realtime=True)
            else:
                camera = (self._camera_opener or _open_real_camera)(self.settings)
        except Exception as exc:  # noqa: BLE001 - CameraError carries a plain message
            return str(exc)
        if fake:
            self.calibration = fake_calibration(camera)
        else:
            self.calibration = load_calibration(self.display_profile.name, self.size)
        # A calibration made at another camera size must not mask the detector.
        usable = self.calibration if self.calibration_problem_for(camera.size) is None else None
        self.pipeline = CameraPipeline(
            camera,
            copy.copy(self.settings.detect),
            usable,
            name=str(getattr(camera, "name", self.settings.camera_name)),
            fake=fake,
        )
        self.pipeline.start()
        return None

    def _camera_stale(self) -> bool:
        """After a sleep or a lost screen: True when the camera has stopped giving frames."""
        if not self._camera_check or self.pipeline is None:
            return False
        frame, t = self.pipeline.latest_frame()
        if frame is not None and self.now() - t <= CAMERA_STALE_S:
            self._camera_check = False  # frames still come: nothing to do
            return False
        return True

    def calibration_problem_for(self, camera_size: Sequence[int] | None) -> str | None:
        """Why the current calibration cannot be used with a camera of this size, or None."""
        size = None if camera_size is None else (int(camera_size[0]), int(camera_size[1]))
        return calibration_problem(self.calibration, self.display_profile.name, self.size, size)

    def calibration_problem(self) -> str | None:
        """Why camera training cannot start (no calibration, wrong size), or None."""
        size = self.pipeline.size if self.pipeline is not None else None
        return self.calibration_problem_for(size)

    def set_calibration(self, calibration: Calibration) -> bool:
        """Use a new calibration. Saved per display profile; returns False if not saved (fake)."""
        self.calibration = calibration
        saved = False
        if self.pipeline is not None:
            self.pipeline.set_calibration(calibration)
            if not self.pipeline.fake:
                calibration.save(config.calibration_path(self.display_profile.name))
                saved = True
        return saved

    def close_camera(self) -> None:
        """Stop the pipeline and release the camera."""
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None

    # ------------------------------------------------------------------ opening screens

    def start_training(self, force_mouse: bool = False) -> None:
        """Start a session, or say plainly why the camera cannot be used.

        When nothing stands in the way, the choice of Static, Moving or Jump
        comes first and the training screen opens from it.
        """
        if force_mouse or self.options.camera_mode == CAMERA_NONE:
            self.choose_training_mode(MODE_MOUSE)
            return
        mouse = (pygame.K_m, ("Train with the mouse instead", lambda: self.start_training(True)))
        error = self.ensure_camera()
        if error:
            lines = [error, "", "No other camera is used in its place."]
            self.push(ChoiceScreen(self, "The camera is not available", lines, dict([mouse])))
            return
        problem = self.calibration_problem()
        if problem:
            calibrate = (
                pygame.K_c,
                ("Calibrate now", lambda: self.open_calibrate(on_done=self.start_training)),
            )
            lines = [problem, "", "Training with the camera needs a calibration for this screen."]
            self.push(ChoiceScreen(self, "Calibration needed", lines, dict([calibrate, mouse])))
            return
        self.choose_training_mode(MODE_CAMERA)

    def choose_training_mode(self, source: str) -> None:
        """Ask for Static, Moving or Jump, remember the answer and open the training screen.

        ``source`` is where the shots come from: ``MODE_CAMERA`` or ``MODE_MOUSE``.
        """
        from dryfire.ui.training import TrainingScreen

        def chosen(mode: str) -> None:
            if self.settings.training_mode != mode:
                self.settings.training_mode = mode
                self.save_settings()
            self.replace(TrainingScreen(self, source))

        self.push(ModeChoiceScreen(self, chosen, camera=source == MODE_CAMERA))

    def _needs_camera(self) -> bool:
        if self.options.camera_mode == CAMERA_NONE:
            self.push(ChoiceScreen(self, "No camera in this run", [self.ensure_camera() or ""]))
            return False
        return True

    def open_calibrate(self, on_done: Callable[[], None] | None = None) -> None:
        """Open the calibration screen."""
        from dryfire.ui.camera_screens import CalibrateScreen

        if self._needs_camera():
            self.push(CalibrateScreen(self, on_done))

    def open_camera_test(self) -> None:
        """Open the camera test screen."""
        from dryfire.ui.camera_screens import CameraTestScreen

        if self._needs_camera():
            self.push(CameraTestScreen(self))

    def open_settings(self) -> None:
        """Open the settings screen."""
        self.push(SettingsScreen(self))

    def open_safety(self) -> None:
        """Show the safety check again."""
        self.push(SafetyScreen(self, first_run=False))

    def open_history(self) -> None:
        """Run the history screen until Esc."""
        if self.store is None:
            self.push(ChoiceScreen(self, "History", [self.history_error or "No history file."]))
            return
        events: Any = None
        if self._script is not None:
            events = self._script  # scripted run: history reads the same script
        elif self._event_fn is not None:
            events = self._event_fn
        run_history_screen(self.screen, self.store, events=events)
        if self.top is not None:
            self.top.dirty = True

    def status_lines(self) -> list[str]:
        """Lines for the bottom of the menu: what is set up and what is missing."""
        s = self.settings
        d = self.display_profile
        target = load_target(s)
        lines = [
            f"Target: {target.name}, simulated {s.simulated_range_m:g} m, shooter at "
            f"{s.shooter_distance_m:g} m from the screen",
            f'Display "{d.name}": {self.size[0]}x{self.size[1]} px, {d.width_mm:.0f} x '
            f"{d.height_mm:.0f} mm" + ("" if self.fullscreen else " (window)"),
        ]
        mode = self.options.camera_mode
        if mode == CAMERA_NONE:
            lines.append("Camera: off (--no-camera), mouse practice only")
        elif mode == CAMERA_FAKE:
            lines.append("Camera: FAKE (--fake-camera), for testing: nothing counts as real shots")
        else:
            cal = self.calibration or load_calibration(d.name, self.size)
            if cal is None:
                state = "NOT calibrated for this screen (press C)"
            else:
                mm = cal.reproj_error_px / d.px_per_mm
                state = f"calibrated, error {cal.reproj_error_px:.1f} px = {mm:.1f} mm"
            lines.append(f"Camera: {s.camera_name}, {state}")
        if self.options.screen_note:
            lines.append(self.options.screen_note)
        if self.fullscreen:
            lines.extend(displays.menu_screen_notes(d, self.size))
        if s.overscan_pct > 0:
            lines.append(f"Overscan: {s.overscan_pct:g}% kept clear at every edge")
        try:
            from dryfire.geometry import fit_on_display

            fit = fit_on_display(
                target.size_mm, d, s.shooter_distance_m, s.simulated_range_m,
                max(displays.overscan_inset_px(self.size, s.overscan_pct)),
            )  # fmt: skip
            warning = fit_message(target, fit, s)
            if warning:
                lines.append(warning)
        except ValueError as exc:
            lines.append(str(exc))
        if self.history_error:
            lines.append(f"History problem: {self.history_error}")
        return lines

    # ------------------------------------------------------------------ loop

    def _busy(self, message: str) -> None:
        """Paint a one-line notice now, before something that takes a moment."""
        try:
            self.screen.fill(theme.COLOUR_BG)
            u = theme.unit(self.size[1])
            theme.text(self.screen, message, (self.size[0] / 2, self.size[1] / 2), int(u * 1.3),
                       anchor="center")  # fmt: skip
            self._flip()
        except pygame.error:
            if self.watch is None:
                raise
            self.watch.surface_failed()  # no screen to show it on: carry on without it
        if self.top is not None:
            self.top.dirty = True

    def _flip(self, rects: list[pygame.Rect] | None = None) -> None:
        """Show the frame: all of it, or only ``rects`` (an empty list: nothing changed)."""
        if pygame.display.get_init() and pygame.display.get_surface() is self.screen:
            if rects is None:
                pygame.display.flip()
            elif rects:
                pygame.display.update(rects)

    def frame(self, events: Iterable[Any], dt: float = 1.0 / FRAME_RATE) -> None:
        """Run one frame: events, update, draw."""
        t0 = self.now()
        try:
            self._frame(events, dt, t0)
        finally:
            if self.watch is not None and self.now() - t0 > self.watch.gap.limit_s / 2:
                # The frame itself took long (opening the camera, the history screen) on the
                # clock that stops while the Mac sleeps: that wait is not a gap.
                self.watch.reset_clock(self.now(), self.wall())

    def _frame(self, events: Iterable[Any], dt: float, t0: float) -> None:
        self._watch_frame()
        for event in events:
            if event.type == pygame.QUIT:
                self.running = False
            elif self.top is not None:
                self.top.handle_event(event)
        top = self.top
        if top is None or not self.running:
            return
        if not top.wants_camera_events and self.pipeline is not None:
            while not self.pipeline.events.empty():  # nobody is listening: do not pile up
                self.pipeline.events.get_nowait()
        top.update(dt, self.now())
        top = self.top
        if top is None:
            return
        top.flip_rects = None
        t1 = self.now()
        try:
            top.draw(self.screen)
            t2 = self.now()
            self._flip(top.flip_rects)
        except pygame.error as exc:
            if self.watch is None:
                raise
            # The window has no screen any more (TV off): the watch opens it again later.
            self.watch.surface_failed(str(exc))
            return
        t3 = self.now()
        self.frame_parts = {"keys and shots": t1 - t0, "drawing": t2 - t1, "showing": t3 - t2}
        top.after_flip(t3)

    def run(self, events: EventSource | None = None, max_frames: int | None = None) -> int:
        """Run until the user quits. ``events`` and ``max_frames`` are for scripted runs."""
        if events is not None and callable(events):
            self._event_fn = events
        elif events is not None:
            self._script = iter(events)
        pacer = pacing.pacer_for(self.display_info)
        frames = 0
        try:
            while self.running and self.stack:
                if max_frames is not None and frames >= max_frames:
                    break
                if self._script is not None:
                    batch = next(self._script, None)
                    if batch is None:
                        break
                elif self._event_fn is not None:
                    batch = self._event_fn()
                else:
                    batch = pygame.event.get()
                self.frame(batch)
                frames += 1
                if events is None:
                    # A target that moves needs exact frame times; a menu does not.
                    top = self.top
                    smooth = bool(top is not None and top.wants_smooth_frames)
                    self.frame_wait = pacer.wait(precise=smooth)
        finally:
            self.shutdown()
        return 0

    def shutdown(self) -> None:
        """End any open session and release the camera. Safe to call twice."""
        while self.stack:
            try:
                self.stack.pop().on_leave()
            except Exception:  # noqa: BLE001 - keep closing the rest
                pass
        self.close_camera()


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------


def choose_display(asked: int | None, stored: int, sizes: Sequence[tuple[int, int]]) -> int:
    """Pick the display: the one asked for, else the stored one, else the largest."""
    count = len(sizes)
    if asked is not None:
        if not 0 <= asked < count:
            raise ValueError(
                f"There is no display {asked}: this Mac has {count} (numbered from 0)."
            )
        return asked
    if 0 <= stored < count:
        return stored
    return max(range(count), key=lambda i: sizes[i][0] * sizes[i][1]) if count else 0


def build_parser() -> argparse.ArgumentParser:
    """Return the command line parser."""
    parser = argparse.ArgumentParser(
        prog="dryfire",
        description="Dry-fire laser trainer. Unloaded firearm only, no ammunition in the room.",
    )
    parser.add_argument("--windowed", action="store_true", help="a normal window (development)")
    parser.add_argument("--display", type=int, default=None, help="which screen to use (0, 1, ..)")
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument("--no-camera", action="store_true", help="mouse only")
    camera.add_argument(
        "--fake-camera", action="store_true",
        help="synthetic camera: the whole pipeline runs with no hardware",
    )  # fmt: skip
    parser.add_argument(
        "--selftest", type=float, default=None, metavar="SECONDS",
        help="unattended check of the camera chain; writes selftest.json and selftest.txt",
    )  # fmt: skip
    parser.add_argument("--out", type=Path, default=None, help="folder for the self-test files")
    parser.add_argument(
        "--stages", choices=("all", "basic", "motion"), default="all",
        help="self-test: all stages (use --selftest 90), only the older ones (basic), "
        "or only the moving and jump stages (motion)",
    )  # fmt: skip
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    events: EventSource | None = None,
    max_frames: int | None = None,
) -> int:
    """Entry point of ``dryfire``. ``events`` and ``max_frames`` are for scripted test runs."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.selftest is not None:
        if args.out is None:
            parser.error("--selftest needs --out DIR")
        if args.no_camera:
            parser.error("--selftest needs a camera (real, or --fake-camera)")
        from dryfire.ui.selftest import run_selftest

        return run_selftest(
            args.selftest, args.out, display=args.display, fake=args.fake_camera,
            windowed=args.windowed, stages=args.stages,
        )  # fmt: skip

    settings = config.load_settings()
    pygame.display.init()
    pygame.font.init()
    try:
        sizes = pygame.display.get_desktop_sizes()
        try:
            index, screen_note = displays.choose_screen(
                args.display,
                settings.display_index,
                (settings.display_width_px, settings.display_height_px),
                sizes,
            )
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
        if args.display is not None and displays.remember_screen(settings, args.display, sizes):
            config.save_settings(settings)
        screen, display_info = pacing.open_display(WINDOW_SIZE, not args.windowed, index)
        pacing.probe_display(screen, display_info)
        pygame.display.set_caption("Dry-fire trainer")
        pygame.key.set_repeat(350, 60)
        store: HistoryStore | None = None
        history_error = ""
        try:
            store = HistoryStore()
        except HistoryError as exc:
            history_error = str(exc)
        mode = CAMERA_NONE if args.no_camera else CAMERA_FAKE if args.fake_camera else CAMERA_REAL
        options = AppOptions(
            camera_mode=mode, fullscreen=not args.windowed, display_count=max(1, len(sizes)),
            display_sizes=tuple((int(w), int(h)) for w, h in sizes), screen_note=screen_note,
            watch_displays=True, display_index=index,
        )
        app = App(screen, settings, store, options)
        app.history_error = history_error
        app.display_info = display_info
        try:
            return app.run(events=events, max_frames=max_frames)
        finally:
            if store is not None:
                store.close()
    finally:
        pygame.quit()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
