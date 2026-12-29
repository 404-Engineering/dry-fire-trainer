"""The simple screens: safety check, main menu, messages, settings, session summary.

Every screen is a small class with ``handle_event``, ``update`` and ``draw``.
A screen only repaints when its ``dirty`` flag is set, which keeps a
3840x2160 display cheap to drive.

Nothing here ever suggests live ammunition: unloaded firearm, no ammunition in
the room.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pygame

from dryfire import displays
from dryfire.history_view import draw_session_plot, mode_text
from dryfire.motion import speed_mm_s
from dryfire.types import TRAINING_MODES
from dryfire.ui import theme
from dryfire.ui.session import COLOUR_TEST_OFF, jump_target_text, mode_problem
from dryfire.ui.settings_model import SettingsEditor

if TYPE_CHECKING:  # pragma: no cover
    from dryfire.app import App
    from dryfire.ui.session import SessionController

SAFETY_TITLE = "Safety check: every time, before you pick up the firearm"
SAFETY_RULES: tuple[str, ...] = (
    "1.  Unloaded firearm only. Remove the magazine, open the action, and look and "
    "feel that the chamber is empty.",
    "2.  Check the magazine is empty too, and leave it empty.",
    "3.  No ammunition in the room. Take all of it out before you start.",
    "4.  Laser training cartridge only. Nothing else goes in the chamber.",
    "5.  Never point the firearm at anything you would not shoot. Know what is "
    "behind the screen.",
    "6.  If you stop, leave the room or are interrupted: do the whole check again.",
)
SAFETY_CONFIRM = "Press Enter to confirm that you have done these checks."


class Screen:
    """Base class of every screen."""

    wants_camera_events = False  # True: the screen reads pipeline.events itself

    wants_smooth_frames = False
    """True while the screen shows something that moves: the app then times its frames exactly."""

    needs_fixed_size = False
    """True for a screen drawn for one screen size (a session): ended if the screen comes
    back at another size."""

    def __init__(self, app: App) -> None:
        self.app = app
        self.dirty = True
        # Set by ``draw``: None = the whole screen may have changed (the display is
        # flipped); a list = only these rectangles changed (an empty list: nothing).
        self.flip_rects: list[pygame.Rect] | None = None

    def on_enter(self) -> None:
        """Called when the screen is pushed."""

    def on_resume(self) -> None:
        """Called when a screen above this one has closed."""
        self.dirty = True

    def on_leave(self) -> None:
        """Called when the screen is popped (or the app stops)."""

    def display_interrupted(self, change: Any) -> None:
        """The screen went away, came back, or the Mac slept (a ``DisplayChange``).

        Most screens need nothing: the app opens the window again and they are
        repainted. A training session pauses.
        """

    def handle_event(self, event: Any) -> None:
        """Handle one pygame event."""

    def update(self, dt: float, now: float) -> None:
        """Advance by ``dt`` seconds; ``now`` is ``time.monotonic()``."""

    def draw(self, surface: pygame.Surface) -> None:
        """Repaint if something changed."""
        if self.dirty:
            self.dirty = False
            self.render(surface)

    def render(self, surface: pygame.Surface) -> None:
        """Paint the whole screen."""

    def after_flip(self, now: float) -> None:
        """Called right after the frame became visible."""

    # ---- helpers

    def _header(self, surface: pygame.Surface, title: str) -> tuple[int, int, int]:
        """Clear the screen and draw a title; return (unit, left margin, y below)."""
        surface.fill(theme.COLOUR_BG)
        u = theme.unit(surface.get_height())
        left = u * 2
        theme.text(surface, title, (left, u * 1.5), int(u * 1.5))
        return u, left, int(u * 4.2)

    def _footer(self, surface: pygame.Surface, message: str) -> None:
        u = theme.unit(surface.get_height())
        theme.text(
            surface, message, (u * 2, surface.get_height() - u * 1.2), int(u * 0.8),
            theme.COLOUR_TEXT_DIM, "bottomleft",
        )  # fmt: skip


class SafetyScreen(Screen):
    """The safety reminder. On first run nothing else opens until it is acknowledged."""

    def __init__(self, app: App, first_run: bool) -> None:
        super().__init__(app)
        self.first_run = first_run

    def handle_event(self, event: Any) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.app.acknowledge_safety()
            self.app.pop()
        elif event.key == pygame.K_ESCAPE:
            if self.first_run:
                self.app.quit()  # not acknowledged: the app does not open
            else:
                self.app.pop()

    def render(self, surface: pygame.Surface) -> None:
        u, left, y = self._header(surface, SAFETY_TITLE)
        width = surface.get_width() - 4 * u
        y = theme.draw_lines(surface, SAFETY_RULES, (left, y), u, max_width=width, spacing=1.6)
        y += u
        theme.text(surface, SAFETY_CONFIRM, (left, y), int(u * 1.2), theme.COLOUR_WARNING)
        self._footer(
            surface,
            "Enter: I have done these checks     Esc: quit"
            if self.first_run
            else "Enter: I have done these checks     Esc: back",
        )


class ChoiceScreen(Screen):
    """A message with optional key choices. Esc always goes back."""

    def __init__(
        self,
        app: App,
        title: str,
        lines: list[str],
        choices: dict[int, tuple[str, Callable[[], None]]] | None = None,
    ) -> None:
        super().__init__(app)
        self.title = title
        self.lines = lines
        self.choices = choices or {}

    def handle_event(self, event: Any) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_ESCAPE:
            self.app.pop()
        elif event.key in self.choices:
            action = self.choices[event.key][1]
            self.app.pop()
            action()

    def render(self, surface: pygame.Surface) -> None:
        u, left, y = self._header(surface, self.title)
        width = surface.get_width() - 4 * u
        y = theme.draw_lines(surface, self.lines, (left, y), u, max_width=width)
        y += u
        for key, (label, _action) in self.choices.items():
            name = pygame.key.name(key).upper()
            theme.text(surface, f"{name}:  {label}", (left, y), u, theme.COLOUR_WARNING)
            y += int(u * 1.5)
        self._footer(surface, "Esc: back")


class ModeChoiceScreen(Screen):
    """Shown when a session starts: a still target, a moving one or a jumping one.

    One key each (S, M, J); the mode used last time is marked and Enter takes
    it. Under each choice one line says what it does with the present settings.
    A mode the target is too large for says so and cannot be started. The
    choice is remembered in Settings by ``on_choice``'s caller.
    """

    OPTIONS: tuple[tuple[str, int, str], ...] = (
        ("static", pygame.K_s, "Static"),
        ("moving", pygame.K_m, "Moving"),
        ("jump", pygame.K_j, "Jump"),
    )

    def __init__(self, app: App, on_choice: Callable[[str], None], camera: bool = False) -> None:
        super().__init__(app)
        self.on_choice = on_choice
        self.camera = camera
        s = app.settings
        self.remembered = s.training_mode if s.training_mode in TRAINING_MODES else "static"
        self.problems = {
            mode: mode_problem(s, app.display_profile, app.size, mode)
            for mode, _key, _label in self.OPTIONS
        }
        modes = [mode for mode, _key, _label in self.OPTIONS]
        self.selected = modes.index(self.remembered)
        if self.problems[self.remembered]:
            self.selected = 0  # the remembered mode cannot be used now: offer Static
        self.message = ""
        self._rects: list[pygame.Rect] = []

    def describe(self, mode: str) -> str:
        """Return the line under a choice: what it does and its present settings."""
        s = self.app.settings
        problem = self.problems.get(mode)
        if problem:
            return (
                f"Not possible now: {problem}. Choose a longer simulated range in Settings, "
                "or Static."
            )
        if mode == "moving":
            words = mode_text("moving", s.motion_pattern, speed_mm_s(s.motion_speed))
            return (
                f"The target keeps moving ({words.removeprefix('moving: ')}). "
                "P and + or - change pattern and speed during the session."
            )
        if mode == "jump":
            n = s.jump_after_hits
            after = "every shot, hit or miss" if n <= 0 else "1 hit" if n == 1 else f"{n} hits"
            return (
                f"Target: {jump_target_text(s)} (Settings, Jump target). It sits on a spot "
                f"and jumps to another one after {after}."
            )
        return "The target stays still in the middle of the screen."

    def choose(self, index: int) -> None:
        """Start a session in the mode at ``index``, or say why that mode cannot be used."""
        mode, _key, label = self.OPTIONS[index]
        self.selected = index
        problem = self.problems.get(mode)
        if problem:
            self.message = f"{label} is not possible: {problem}. Press S for a still target."
            return
        self.on_choice(mode)

    def handle_event(self, event: Any) -> None:
        if event.type == pygame.KEYDOWN:
            self.dirty = True
            self.message = ""
            if event.key == pygame.K_ESCAPE:
                self.app.pop()
            elif event.key == pygame.K_UP:
                self.selected = (self.selected - 1) % len(self.OPTIONS)
            elif event.key == pygame.K_DOWN:
                self.selected = (self.selected + 1) % len(self.OPTIONS)
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.choose(self.selected)
            else:
                for index, (_mode, key, _label) in enumerate(self.OPTIONS):
                    if event.key == key:
                        self.choose(index)
                        break
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for index, rect in enumerate(self._rects):
                if rect.collidepoint(event.pos):
                    self.dirty = True
                    self.choose(index)
                    break

    def render(self, surface: pygame.Surface) -> None:
        u, left, y = self._header(surface, "Start training: how should the target behave?")
        width = surface.get_width() - 2 * left
        small = int(u * 0.85)
        self._rects = []
        for index, (mode, key, label) in enumerate(self.OPTIONS):
            lines = theme.wrap(self.describe(mode), small, width - u * 3)
            height = int(u * 2.1 + small * 1.35 * len(lines))
            rect = pygame.Rect(left - u // 2, y, width + u, height)
            if index == self.selected:
                pygame.draw.rect(surface, theme.COLOUR_SELECTED, rect, border_radius=6)
            name = pygame.key.name(key).upper()
            title = f"{name}:  {label}"
            if mode == self.remembered:
                title += "   (used last time)"
            colour = theme.COLOUR_TEXT_DIM if self.problems.get(mode) else theme.COLOUR_TEXT
            theme.text(surface, title, (left, y + u // 3), int(u * 1.2), colour)
            note = theme.COLOUR_WARNING if self.problems.get(mode) else theme.COLOUR_TEXT_DIM
            theme.draw_lines(surface, lines, (left + u * 2, y + int(u * 1.8)), small, note)
            self._rects.append(rect)
            y = rect.bottom + u // 2
        notes: list[str | tuple[str, tuple[int, int, int]]] = []
        if self.message:
            notes.append((self.message, theme.COLOUR_WARNING))
        if self.camera and self.app.settings.detect.red_dominance <= 0:
            notes.append((COLOUR_TEST_OFF, theme.COLOUR_WARNING))
        theme.draw_lines(surface, notes, (left, y + u // 2), small, max_width=width)
        self._footer(
            surface,
            "S, M or J: start in that mode   Enter: start in the marked one   Esc: back"
            "   (pattern, speed and jump rule: Settings)",
        )


class MenuScreen(Screen):
    """The main menu."""

    def __init__(self, app: App) -> None:
        super().__init__(app)
        self.items: list[tuple[str, int, Callable[[], None]]] = [
            ("Start training", pygame.K_t, app.start_training),
            ("Calibrate", pygame.K_c, app.open_calibrate),
            ("Camera test", pygame.K_v, app.open_camera_test),
            ("History", pygame.K_h, app.open_history),
            ("Settings", pygame.K_s, app.open_settings),
            ("Safety check", pygame.K_f, app.open_safety),
            ("Quit", pygame.K_q, app.quit),
        ]
        self.selected = 0
        self._rects: list[pygame.Rect] = []

    def handle_event(self, event: Any) -> None:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_UP:
                self.selected = (self.selected - 1) % len(self.items)
            elif event.key == pygame.K_DOWN:
                self.selected = (self.selected + 1) % len(self.items)
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.items[self.selected][2]()
            elif event.key == pygame.K_ESCAPE:
                self.selected = len(self.items) - 1  # Esc moves to Quit, it does not quit
            else:
                for index, (_label, key, action) in enumerate(self.items):
                    if event.key == key:
                        self.selected = index
                        action()
                        break
            self.dirty = True
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for index, rect in enumerate(self._rects):
                if rect.collidepoint(event.pos):
                    self.selected = index
                    self.dirty = True
                    self.items[index][2]()
                    break

    def render(self, surface: pygame.Surface) -> None:
        u, left, y = self._header(surface, "Dry-fire trainer")
        self._rects = []
        row = int(u * 1.9)
        for index, (label, key, _action) in enumerate(self.items):
            rect = pygame.Rect(left - u // 2, y, u * 16, row - 4)
            if index == self.selected:
                pygame.draw.rect(surface, theme.COLOUR_SELECTED, rect, border_radius=6)
            name = pygame.key.name(key).upper()
            theme.text(surface, label, (left, rect.centery), int(u * 1.2), anchor="midleft")
            theme.text(
                surface, name, (rect.right - u // 2, rect.centery), u, theme.COLOUR_TEXT_DIM,
                "midright",
            )  # fmt: skip
            self._rects.append(rect)
            y += row
        y += u
        width = surface.get_width() - 4 * u
        theme.draw_lines(
            surface, self.app.status_lines(), (left, y), int(u * 0.85), theme.COLOUR_TEXT_DIM,
            max_width=width,
        )  # fmt: skip
        self._footer(
            surface,
            "Up/Down and Enter, or the letter.   Unloaded firearm only, no ammunition in the room.",
        )


class SettingsScreen(Screen):
    """All settings in one list; every change is saved at once."""

    def __init__(self, app: App) -> None:
        super().__init__(app)
        self.editor = SettingsEditor(
            app.settings,
            screen_size=app.size,
            fullscreen=app.fullscreen,
            camera_names=app.camera_names(),
            display_count=app.display_count,
            display_sizes=app.options.display_sizes,
            on_change=app.settings_changed,
        )
        self.selected = 0
        self.typing: str | None = None  # text being typed, or None
        self.naming_display = False
        self.message = ""

    def _row(self):
        return self.editor.rows[self.selected]

    def handle_event(self, event: Any) -> None:
        if event.type != pygame.KEYDOWN:
            return
        self.dirty = True
        if self.typing is not None:
            self._type(event)
            return
        self.message = ""
        rows = len(self.editor.rows)
        if event.key == pygame.K_ESCAPE:
            self.app.pop()
        elif event.key == pygame.K_UP:
            self.selected = (self.selected - 1) % rows
        elif event.key == pygame.K_DOWN:
            self.selected = (self.selected + 1) % rows
        elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
            direction = 1 if event.key == pygame.K_RIGHT else -1
            if not self.editor.adjust(self._row().key, direction):
                self.message = "Press Enter and type a value for this setting."
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if self._row().parse is not None:
                self.typing = ""
            else:
                self.editor.adjust(self._row().key, +1)
        elif event.key == pygame.K_n:
            self.typing, self.naming_display = "", True
        elif event.key == pygame.K_e:
            self.app.push(EdgeCheckScreen(self.app))
        elif event.key == pygame.K_d:
            self.editor.reset_detection()
            self.message = "Detection settings are back to their defaults."

    def _type(self, event: Any) -> None:
        assert self.typing is not None
        if event.key == pygame.K_ESCAPE:
            self.typing, self.naming_display = None, False
        elif event.key == pygame.K_BACKSPACE:
            self.typing = self.typing[:-1]
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if self.naming_display:
                error = self.editor.add_display(self.typing)
            else:
                error = self.editor.set_text(self._row().key, self.typing)
            self.message = error or ""
            if error is None:
                self.typing, self.naming_display = None, False
        elif getattr(event, "unicode", "") and event.unicode.isprintable():
            self.typing += event.unicode

    def render(self, surface: pygame.Surface) -> None:
        u, left, top = self._header(surface, "Settings")
        height = surface.get_height()
        rows = self.editor.rows
        headings = sum(1 for r in rows if r.heading)
        room = height - top - u * 5
        size = int(min(u, room / (len(rows) + headings * 1.3) / 1.35))
        size = max(12, size)
        step = int(size * 1.35)
        value_x = left + size * 22
        hint_x = left + size * 36
        y = top
        for index, row in enumerate(rows):
            if row.heading:
                y += int(size * 0.3)
                theme.text(surface, row.heading, (left, y), size, theme.COLOUR_WARNING)
                y += step
            if index == self.selected:
                bar = pygame.Rect(left - size // 2, y - 2, surface.get_width() - 2 * left, step)
                pygame.draw.rect(surface, theme.COLOUR_SELECTED, bar, border_radius=4)
            theme.text(surface, row.label, (left + size, y), size)
            value = row.value()
            if index == self.selected and self.typing is not None and not self.naming_display:
                value = self.typing + "_"
            theme.text(surface, value, (value_x, y), size, theme.COLOUR_OK)
            hint = "" if row.live_hint is not None else row.hint
            if hint:
                theme.text(surface, hint, (hint_x, y), int(size * 0.8), theme.COLOUR_TEXT_DIM)
            y += step
        y = height - int(u * 4.6)
        lines: list[str | tuple[str, tuple[int, int, int]]] = []
        if self.naming_display and self.typing is not None:
            lines.append((f"Name of the new display profile: {self.typing}_", theme.COLOUR_OK))
        if self._row().live_hint is not None and self._row().hint_text():
            # Long, and it follows the value (the chosen target's description): shown in full.
            lines.append((self._row().hint_text(), theme.COLOUR_TEXT_DIM))
        if self.message:
            lines.append((self.message, theme.COLOUR_WARNING))
        warning = self.editor.warning()
        if warning:
            lines.append((warning, theme.COLOUR_WARNING))
        theme.draw_lines(
            surface, lines, (left, y), int(u * 0.85), max_width=surface.get_width() - 2 * left
        )
        self._footer(
            surface,
            "Up/Down: choose   Left/Right: change   Enter: type a value   N: new display profile"
            "   D: reset detection   E: TV edge check (overscan)   Esc: back   (saved at once)",
        )


class EdgeCheckScreen(Screen):
    """Shows nested frames so a TV's cropped edges (overscan) can be read off.

    Left/Right set the overscan percent (saved at once); any other key leaves.
    """

    def handle_event(self, event: Any) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
            step = displays.OVERSCAN_PCT_STEP
            self.app.set_overscan(
                self.app.settings.overscan_pct + (step if event.key == pygame.K_RIGHT else -step)
            )
            self.dirty = True
        else:
            self.app.pop()

    def render(self, surface: pygame.Surface) -> None:
        displays.draw_edge_pattern(surface, self.app.settings.overscan_pct)


class SummaryScreen(Screen):
    """Shown when a session ends: the shot plot and where to find it later."""

    def __init__(self, app: App, controller: SessionController) -> None:
        super().__init__(app)
        self.controller = controller
        self.detail = None
        self.error = controller.save_error
        if app.store is not None and controller.session_id is not None:
            try:
                self.detail = app.store.get_session(controller.session_id)
            except Exception as exc:  # noqa: BLE001 - show it instead of crashing
                self.error = str(exc)

    def handle_event(self, event: Any) -> None:
        if event.type == pygame.KEYDOWN and event.key in (
            pygame.K_ESCAPE,
            pygame.K_RETURN,
            pygame.K_KP_ENTER,
            pygame.K_SPACE,
        ):
            self.app.pop()

    def notes(self) -> list[str | tuple[str, tuple[int, int, int]]]:
        """Return the lines under the plot."""
        c = self.controller
        lines: list[str | tuple[str, tuple[int, int, int]]] = []
        if self.error:
            lines.append((f"History problem: {self.error}", theme.COLOUR_WARNING))
        if not c.records:
            lines.append("No shots in this session.")
        elif c.test_only():
            lines.append(
                (
                    "This was a test session (mouse or simulated shots). It is saved, but "
                    "History hides test sessions until you press X there.",
                    theme.COLOUR_WARNING,
                )
            )
        else:
            lines.append("Session saved. Find it under History.")
        if c.sim_drawn:
            seen = sum(1 for r in c.records if r.sim_error_px is not None)
            lines.append(f"Simulated flashes: {c.sim_drawn} drawn, {seen} detected by the camera.")
        return lines

    def render(self, surface: pygame.Surface) -> None:
        surface.fill(theme.COLOUR_BG)
        width, height = surface.get_size()
        u = theme.unit(height)
        plot = pygame.Rect(0, 0, width, height - u * 5)
        if self.detail is not None:
            draw_session_plot(surface, plot, self.detail)
        else:
            theme.text(surface, "Session summary", (u * 2, u * 1.5), int(u * 1.5))
        theme.draw_lines(
            surface, self.notes(), (u * 2, plot.bottom + u // 3), int(u * 0.9),
            max_width=width - 4 * u,
        )  # fmt: skip
        self._footer(surface, "Enter or Esc: back to the menu")
