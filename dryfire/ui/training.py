"""The training screen: the target at real scale, hits shown as they happen.

Hit sources: the camera pipeline, the mouse, and the simulated flash (a red dot
the app draws so that the real camera sees it; only the camera's detection of
it is scored). The background is black and the target is dimmed, because the
detector looks for a *rise* of red and cannot see one on clipped white. Hit
markers and text are cyan, green, yellow or grey, never red.

A camera session starts with :class:`dryfire.ui.exposure.ExposureSetup`: the
exposure is locked on a grey reference field and the target is dimmed until the
camera sees its brightest part under the limit.

Three training modes (the session controller owns the logic):

* **static**: the target stays at the screen centre. The screen is painted only
  when something changes, exactly as before the other modes existed.
* **moving**: the target follows a path. It is drawn every frame, but only the
  target's own rectangle is repainted: the text of the screen is kept on a
  cached picture (the "base"). When a text changes (a shot, a note) only the
  two strips that hold text, at the top and at the bottom, are painted afresh.
* **jump**: the target sits on a spot and jumps after a shot. Drawn like the
  moving target, and only when it has jumped or something else changed.

After every flip the drawn position goes into the controller's position
history with the flip time, so that a shot is scored against where the target
was on the glass at the moment of the flash. The motion waits while the camera
is settling, during a recalibration, while the camera is lost, and until the
first frame is on the screen.

While the target moves or jumps the app times its frames exactly
(``wants_smooth_frames``, see :mod:`dryfire.ui.pacing`), and the screen keeps
the time between frames. When the session ends one line with those figures is
added to ``debug/frame_times.txt`` in the data folder, so that "was it smooth"
can be answered with numbers from the real screen.
"""

from __future__ import annotations

import queue
from collections import deque
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pygame

from dryfire import config
from dryfire.display_watch import LOST, RETURNED, SLEPT
from dryfire.history_view import mode_text
from dryfire.ui import pacing, render, theme
from dryfire.ui.exposure import PICTURE_REFERENCE, ExposureSetup
from dryfire.ui.screens import Screen, SummaryScreen
from dryfire.ui.session import (
    COLOUR_TEST_OFF,
    MODE_CAMERA,
    MODE_MOUSE,
    TRAINING_JUMP,
    TRAINING_MOVING,
    SessionController,
    ShotRecord,
    fit_message,
)

if TYPE_CHECKING:  # pragma: no cover
    from dryfire.app import App

AUTO_SIM_EVERY_S = 2.0
NEW_STRING_HOLD_S = 0.15
OVERLAY_HOLD_S = 0.15  # after a hit is drawn: its marker and text must not start a "flash"

HUD_MARGIN_UNITS = 5.0
"""A moving or jumping target keeps this many text heights from the top and bottom edges
(where the screen's text is), when the target leaves room for that."""

PARTIAL_FLIP = True
"""Moving and jump modes: hand only the repainted rectangles to the display.

False sends the whole screen every frame, as a still target does. Try that if
the real screen ever shows a stale strip beside the moving target.
"""

FRAME_TIMES_FILE = "frame_times.txt"
"""In the data folder's ``debug/``: one line for each moving or jump session, how smooth it was."""
FRAME_TIMES_MIN_FRAMES = 120  # shorter than two seconds says nothing
FRAME_TIMES_KEEP = 36000  # the last ten minutes at 60 frames a second

PAUSE_LOST = "lost"  # the screen is gone: waiting for it
PAUSE_BACK = "back"  # the screen is there again: waiting for Space
RESUME_TITLE = "Screen came back - press SPACE to resume"
LOST_TITLE = "Screen lost - the session is paused"
RESUME_GUARD_S = 0.5
"""After the screen comes back, Space is taken only after this long (not a key from before)."""

SPEED_UP_KEYS = (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS)
SPEED_DOWN_KEYS = (pygame.K_MINUS, pygame.K_KP_MINUS)


def circle_result_text(number: int, hit: bool, radius_mm: float) -> str:
    """Return a shot at the small circle in plain words: hit or miss, and how far out.

    For example "Shot 4: hit, 12 mm from the centre". The distance is in real
    mm at the simulated range, the same units as the circle's size.
    """
    return f"Shot {number}: {'hit' if hit else 'miss'}, {radius_mm:.0f} mm from the centre"


def jump_rule_text(jump_after_hits: int) -> str:
    """Return the jump rule in plain words, for example "jump: after every shot"."""
    if jump_after_hits <= 0:
        return "jump: after every shot, hit or miss"
    if jump_after_hits == 1:
        return "jump: after 1 hit on the spot"
    return f"jump: after {jump_after_hits} hits on the spot"


class TrainingScreen(Screen):
    """One training session."""

    wants_camera_events = True
    needs_fixed_size = True

    def __init__(self, app: App, mode: str) -> None:
        super().__init__(app)
        pipeline = app.pipeline if mode == MODE_CAMERA else None
        self.controller = SessionController(
            app.settings,
            app.display_profile,
            app.size,
            app.store,
            mode=mode,
            test_camera=bool(pipeline is not None and pipeline.fake),
            hud_margin_px=HUD_MARGIN_UNITS * theme.unit(app.size[1]),
        )
        c = self.controller
        self.brightness = app.settings.target_brightness
        self._make_layer()
        self.fit_warning = fit_message(c.target, c.fit, app.settings)
        self.banner = ""
        self.camera_lost = ""
        self.exposure: ExposureSetup | None = None  # running at session start, else None
        self.exposure_result = None  # the last finished ExposureSetup's result
        self.reference_level: float | None = None  # the grey field is on screen
        self.bright_note = ""  # one line when the camera still sees the target too bright
        self.auto_sim = False
        self.next_auto = 0.0
        self.flash_request: tuple[float, float] | None = None  # to draw on the next frame
        self.flash_on: tuple[float, float] | None = None  # on screen now
        self.flash_new = False  # drawn but not yet flipped
        self.flash_until = 0.0
        # Moving and jump modes: the cached picture of everything but the target, and
        # what the last frame painted on top of it.
        self._base: pygame.Surface | None = None
        self._drawn_pos: tuple[int, int] | None = None  # top-left of the target layer
        self._drawn_rects: list[pygame.Rect] | None = None  # all that is painted over the base
        self._hud_strips: list[pygame.Rect] = []  # where the base has text
        self._fake_at: tuple[float, float] | None = None  # last place given to a fake camera
        # Time between frames while the target was free to move (moving and jump modes).
        self._last_flip: float | None = None
        self._gaps: deque[float] = deque(maxlen=FRAME_TIMES_KEEP)
        self._gap_parts: deque[dict[str, float]] = deque(maxlen=FRAME_TIMES_KEEP)
        self.frame_figures: dict[str, Any] = {}  # filled when the session ends
        self.motion_note = ""
        if c.motion_note:
            self.motion_note = (
                f"{c.motion_note[:1].upper()}{c.motion_note[1:]}: the target stays still "
                "in this session (static)."
            )
        # The screen went away or the Mac slept: PAUSE_LOST or PAUSE_BACK, "" while running.
        self.paused = ""
        self.pause_reason = ""
        self.resume_after = 0.0
        self.colour_note = ""
        if c.animated and mode == MODE_CAMERA and app.settings.detect.red_dominance <= 0:
            self.colour_note = COLOUR_TEST_OFF

    # ------------------------------------------------------------------ life cycle

    def on_enter(self) -> None:
        self.controller.start()
        self._settle()

    def on_resume(self) -> None:
        super().on_resume()
        self._drawn_pos = self._drawn_rects = None  # another screen was shown: paint it all
        if self.paused:
            return  # Space resumes, and settles the camera then
        # Back from a recalibration: the pipeline has the new calibration already.
        problem = self.app.calibration_problem() if self._camera_live() else None
        if problem:
            self.banner = problem
        self._settle()

    def on_leave(self) -> None:
        self.controller.end()
        self._save_frame_figures()

    @property
    def wants_smooth_frames(self) -> bool:
        """True while the target moves or jumps: the app then times its frames exactly."""
        return self.controller.animated and not self.paused

    # ------------------------------------------------------------------ screen lost, Mac asleep

    def display_interrupted(self, change: Any) -> None:
        """Pause when the screen goes or the Mac slept; wait for Space when it is back.

        While paused nothing is counted: camera events are thrown away, clicks and
        simulated flashes are ignored and the target stands still. Space then
        checks the camera (opened again if it stopped), learns the background
        afresh and settles the exposure as at the start of a session.
        """
        now = self.app.now()
        if change.kind == LOST:
            self._pause(PAUSE_LOST, f"Paused because {change.reason}.", now)
        elif change.kind == SLEPT:
            reason = (
                f"Paused because the Mac was asleep or the app was stopped "
                f"({change.gap_s:.0f} s without a frame)."
            )
            self._pause(PAUSE_LOST if self.paused == PAUSE_LOST else PAUSE_BACK, reason, now)
        elif change.kind == RETURNED and self.paused:
            self.paused = PAUSE_BACK
            self.resume_after = now + RESUME_GUARD_S
            self.dirty = True

    def _pause(self, state: str, reason: str, now: float) -> None:
        c = self.controller
        if not self.paused:
            c.pause_motion(now)
            self.auto_sim = False
            self.flash_request = self.flash_on = None
            self.flash_new = False
            # A simulated flash that was on the screen is not counted as missed.
            c.sim_drawn -= len(c.pending_sim)
            c.pending_sim.clear()
            self.exposure = None
            self.reference_level = None
            self._drain()
            self.pause_reason = reason
        elif state == PAUSE_LOST and self.paused != PAUSE_LOST:
            self.pause_reason = reason
        self.paused = state
        if state == PAUSE_BACK:
            self.resume_after = now + RESUME_GUARD_S
        self._drawn_pos = self._drawn_rects = None
        self._last_flip = None
        self.dirty = True

    def _resume(self) -> None:
        """Space after a pause: check the camera, settle it again, and carry on."""
        self.paused = ""
        self.pause_reason = ""
        self.banner = ""
        self._drawn_pos = self._drawn_rects = None
        self.dirty = True
        if self.controller.mode != MODE_CAMERA or self.camera_lost:
            return  # the mouse needs nothing; a lost camera keeps its own note (M or R)
        # A camera that stopped while the Mac slept is opened again here.
        error = self.app.ensure_camera() or self.app.calibration_problem()
        self._drawn_pos = self._drawn_rects = None  # "Opening the camera" may have been painted
        if error:
            self.camera_lost = f"The camera after the pause: {error}"
            return
        self.app.pipeline.relearn()  # the screen was dark or off: what it saw before is old
        self._settle()

    def _drop_while_paused(self) -> None:
        """Throw camera events away while paused; a lost camera is still noted."""
        p = self.app.pipeline
        if p is None:
            return
        while True:
            try:
                event = p.events.get_nowait()
            except queue.Empty:
                return
            if event.kind == "lost" and self.controller.mode == MODE_CAMERA:
                self.camera_lost = event.message
                self.dirty = True

    def _render_paused(self, surface: pygame.Surface) -> None:
        """The pause picture: what happened, and the key that carries on."""
        surface.fill(theme.COLOUR_BLACK)
        width, height = surface.get_size()
        u = theme.unit(height)
        ix, _ = self.app.overscan_inset()
        title = LOST_TITLE if self.paused == PAUSE_LOST else RESUME_TITLE
        theme.text(surface, title, (width / 2, height * 0.3), int(u * 1.5),
                   theme.COLOUR_TRAIN_NOTE, "midtop")  # fmt: skip
        lines = [self.pause_reason]
        if self.paused == PAUSE_LOST:
            lines.append("Waiting for the screen to come back.")
        lines.append("Nothing is counted while paused. The shots so far are saved.")
        if self.camera_lost:
            lines.append(self.camera_lost)
        lines.append("Esc: end the session." if self.paused == PAUSE_LOST
                     else "Space: carry on (the camera settles first).   Esc: end the session.")
        tally = self.controller.tally(True)
        lines.append(
            f"Session so far: {tally.shots} shots  {tally.hits} hits  {tally.points} points"
        )
        theme.draw_lines(surface, [line for line in lines if line],
                         (u * 2 + ix, height * 0.3 + u * 2.5), int(u * 0.9), theme.COLOUR_HUD,
                         max_width=width - 4 * u - 2 * ix)  # fmt: skip

    def _note_frame(self, now: float) -> None:
        """Keep the time since the last frame, while the target is free to move."""
        free = not self.controller.motion_paused and self.reference_level is None
        if free and self._last_flip is not None:
            gap = now - self._last_flip
            parts = dict(self.app.frame_parts)
            parts["waiting for the next frame"] = self.app.frame_wait
            parts["other"] = max(0.0, gap - sum(parts.values()))
            self._gaps.append(gap)
            self._gap_parts.append(parts)
        self._last_flip = now if free else None

    def _save_frame_figures(self) -> None:
        """Add this session's frame figures to ``debug/frame_times.txt``; never raise."""
        if len(self._gaps) < FRAME_TIMES_MIN_FRAMES:
            return
        c = self.controller
        self.frame_figures = pacing.frame_figures(list(self._gaps), list(self._gap_parts))
        self._gaps.clear()
        self._gap_parts.clear()
        source = "fake camera" if c.test_camera else c.mode
        line = (
            f"{datetime.now().astimezone().isoformat(timespec='seconds')}  "
            f"{mode_text(c.training_mode, c.pattern, c.speed_mm_s)}, {source}, "
            f"{self.frame_figures['count']} frames. Time between frames: "
            f"{pacing.figures_text(self.frame_figures)}. "
            f"{pacing.display_text(self.app.display_info)}"
        )
        try:
            folder = config.data_dir() / "debug"
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / FRAME_TIMES_FILE).open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            pass  # a note for looking into smoothness: never worth stopping for

    def _camera_live(self) -> bool:
        p = self.app.pipeline
        return (
            self.controller.mode == MODE_CAMERA
            and p is not None
            and p.status == "running"
            and not self.camera_lost
        )

    def _make_layer(self) -> None:
        c = self.controller
        self.layer, self.layer_pos = render.target_layer(
            c.target, c.centre, c.scale, self.brightness, self.app.size
        )
        # From the target centre to the layer's top-left: the same wherever the target is.
        self.layer_offset = (self.layer_pos[0] - c.centre[0], self.layer_pos[1] - c.centre[1])

    def _pos_for(self, centre: tuple[float, float]) -> tuple[int, int]:
        """Return the top-left of the target layer for a target centre (whole pixels)."""
        return (
            int(round(centre[0] + self.layer_offset[0])),
            int(round(centre[1] + self.layer_offset[1])),
        )

    def _centre_for(self, pos: tuple[int, int]) -> tuple[float, float]:
        """Return the target centre for a layer top-left: where the target really is drawn."""
        return (pos[0] - self.layer_offset[0], pos[1] - self.layer_offset[1])

    def _target_rect(self) -> pygame.Rect:
        """Return the rectangle the target layer covers now."""
        c = self.controller
        if not c.animated:
            return self.layer.get_rect(topleft=self.layer_pos)
        pos = self._drawn_pos or self._pos_for(c.target_centre_at(self.app.now()))
        return self.layer.get_rect(topleft=pos)

    @property
    def settling(self) -> bool:
        """True while exposure and target brightness are being set: no shots yet."""
        return self.exposure is not None

    def _settle(self) -> None:
        """Set the exposure (reference field, lock) and the target brightness for the camera."""
        if not self._camera_live():
            return
        p = self.app.pipeline
        s = self.app.settings
        self.controller.pause_motion(self.app.now())  # the target waits where it is
        self._drain()
        self.bright_note = ""
        self.brightness = s.target_brightness
        self.exposure = ExposureSetup(
            p,
            s.target_brightness,
            show=self._show_picture,
            lock=s.lock_exposure,
            use_reference=s.exposure_reference,
            region=tuple(self._target_rect()),
            fast=p.fake,
        )
        self.exposure.start(self.app.now())

    def _show_picture(self, picture: str, level: float) -> None:
        """Called by the exposure set-up: show the grey field, or the target at ``level``."""
        p = self.app.pipeline
        animated = self.controller.animated
        fake = p is not None and p.fake
        if picture == PICTURE_REFERENCE:
            self.reference_level = level
            if fake:
                if animated:
                    p.show_target_on_fake_screen(None)
                p.show_on_fake_screen(render.field_bgr(self.app.size, level))
        else:
            self.reference_level = None
            if abs(level - self.brightness) > 1e-9:
                self.brightness = level
                self._make_layer()
            if fake and animated:
                self._fake_target()
            elif fake:
                p.show_on_fake_screen(
                    render.training_picture_bgr(self.app.size, self.layer, self.layer_pos)
                )
        self.dirty = True

    def _fake_target(self) -> None:
        """Fake camera, moving or jump: a black screen and the target as a picture that moves."""
        p = self.app.pipeline
        p.show_on_fake_screen(render.field_bgr(self.app.size, 0.0))
        p.show_target_on_fake_screen(render.layer_bgr(self.layer), self.layer.get_size())
        self._fake_at = None
        self._fake_move(self._target_rect())

    def _fake_move(self, target_rect: pygame.Rect) -> None:
        """Fake camera: keep its picture of the target in step with the screen."""
        at = (
            target_rect.left + target_rect.width / 2.0,
            target_rect.top + target_rect.height / 2.0,
        )
        if at != self._fake_at:
            self._fake_at = at
            self.app.pipeline.move_target_on_fake_screen(*at)

    def _exposure_finished(self) -> None:
        result = self.exposure.result
        self.exposure = None
        self.exposure_result = result
        self.reference_level = None
        self.dirty = True
        p = self.app.pipeline
        s = self.app.settings
        if result.warning:
            self.bright_note = (
                f"Camera: {result.warning}. "
                "Hits on the light parts of the target may be missed."
            )
        elif result.fell_back:
            # Too small in the camera picture to measure: say so, do not pass it off as measured.
            self.bright_note = f"Camera: target brightness not checked. {result.fallback_note}"
        if result.steps and abs(result.brightness_used - s.target_brightness) > 1e-9:
            self.banner = (
                f"Target brightness lowered to {result.brightness_used:.2f} so the camera "
                "can see hits on the light parts of the target."
            )
            if p is not None and not p.fake:  # a fake camera says nothing about the real one
                s.target_brightness = result.brightness_used
                self.app.save_settings()

    def _drain(self) -> None:
        p = self.app.pipeline
        if p is None:
            return
        while True:
            try:
                p.events.get_nowait()
            except queue.Empty:
                return

    def finish(self) -> None:
        """End the session and show the summary."""
        self.controller.end()
        self.app.replace(SummaryScreen(self.app, self.controller))

    # ------------------------------------------------------------------ input

    def handle_event(self, event: Any) -> None:
        c = self.controller
        if self.paused:
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.finish()
                elif (
                    event.key == pygame.K_SPACE
                    and self.paused == PAUSE_BACK
                    and self.app.now() >= self.resume_after
                ):
                    self._resume()
            return  # nothing else counts while paused: no clicks, no flashes
        if event.type == pygame.KEYDOWN:
            self.dirty = True
            if event.key == pygame.K_ESCAPE:
                self.finish()
            elif event.key in (pygame.K_SPACE, pygame.K_n):
                c.new_string()
                self.banner = ""
                if self._camera_live():
                    self.app.pipeline.hold_off(NEW_STRING_HOLD_S)
            elif event.key == pygame.K_c and c.mode == MODE_CAMERA:
                c.pause_motion(self.app.now())  # the target waits during the recalibration
                self.app.open_calibrate()
            elif event.key == pygame.K_f:
                self._request_flash(c.random_point())
            elif event.key == pygame.K_a:
                if self._camera_live():
                    self.auto_sim = not self.auto_sim
                    self.next_auto = self.app.now() + 0.5
                else:
                    self.banner = "Simulated flashes need the camera."
            elif event.key == pygame.K_m and self.camera_lost:
                c.mode = MODE_MOUSE
                self.camera_lost = ""
                self.banner = "Mouse mode: click to place a shot."
            elif event.key == pygame.K_r and self.camera_lost:
                self._retry_camera()
            elif c.training_mode == TRAINING_MOVING:
                if event.key == pygame.K_p:
                    self._motion_changed(c.next_pattern(self.app.now()))
                elif event.key in SPEED_UP_KEYS:
                    self._motion_changed(c.step_speed(+1, self.app.now()))
                elif event.key in SPEED_DOWN_KEYS:
                    self._motion_changed(c.step_speed(-1, self.app.now()))
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                self._click(event.pos)
            elif event.button == 3:
                self._request_flash(event.pos)

    def _motion_changed(self, problem: str | None) -> None:
        """After P, + or -: save the new pattern and speed, or say why nothing changed."""
        c = self.controller
        if problem:
            self.banner = problem
            return
        self.app.save_settings()
        self.banner = f"Target now {mode_text(c.training_mode, c.pattern, c.speed_mm_s)}."

    def _click(self, pos: tuple[int, int]) -> None:
        p = self.app.pipeline
        if self._camera_live() and p.fake:
            # Fake camera: the click is the "laser". It goes through detection and calibration.
            p.fire_screen(float(pos[0]), float(pos[1]))
        else:
            self._show(self.controller.mouse_hit((float(pos[0]), float(pos[1]))))

    def _request_flash(self, xy: tuple[float, float]) -> None:
        if not self._camera_live():
            self.banner = "Simulated flashes need the camera."
            self.dirty = True
            return
        if self.settling:
            return
        if self.flash_on is None and self.flash_request is None:
            self.flash_request = (float(xy[0]), float(xy[1]))
            self.dirty = True

    def _retry_camera(self) -> None:
        error = self.app.ensure_camera() or self.app.calibration_problem()
        self._drawn_pos = self._drawn_rects = None  # "Opening the camera" was painted over us
        if error:
            self.banner = error
        else:
            self.camera_lost = ""
            self.banner = "Camera is back."
            self._settle()

    def _show(self, record: ShotRecord) -> None:
        self.banner = ""
        self.dirty = True
        if self._camera_live():
            # Shorter than the detector's one-shot-per-pull time, so no real shot is lost.
            self.app.pipeline.hold_off(OVERLAY_HOLD_S)

    # ------------------------------------------------------------------ update

    def update(self, dt: float, now: float) -> None:
        c = self.controller
        p = self.app.pipeline
        if self.paused:
            self._drop_while_paused()  # frames from during or right after the gap: no shots
            return
        if c.mode == MODE_CAMERA and p is not None:
            while True:
                try:
                    event = p.events.get_nowait()
                except queue.Empty:
                    break
                if event.kind == "lost":
                    self.camera_lost = event.message
                    self.auto_sim = False
                    self.dirty = True
                    c.pause_motion(now)
                elif event.kind == "shot" and event.screen_xy is not None:
                    self._show(c.camera_hit(event.screen_xy, event.detection.t))
        if self.exposure is not None:
            if self._camera_live():
                self.exposure.update(now)
                if self.exposure.done:
                    self._exposure_finished()
            else:  # the camera went away while settling
                self.exposure = None
                self.reference_level = None
                self.dirty = True
        if self.flash_on is not None and not self.flash_new and now >= self.flash_until:
            self.flash_on = None
            self.dirty = True
        missed = c.expire_sim(now)
        if missed:
            self.banner = (
                f"Simulated flash not detected ({c.sim_missed} missed so far). "
                "Try the camera test (menu) to see why."
            )
            self.dirty = True
        if self.auto_sim and self._camera_live() and now >= self.next_auto:
            if not self.settling:
                self._request_flash(c.random_point())
            self.next_auto = now + AUTO_SIM_EVERY_S
        c.advance(now)  # jump mode: the jump that has fallen due; the next frame shows it

    def after_flip(self, now: float) -> None:
        c = self.controller
        if self.paused:
            return  # the target waits; nothing was drawn that a shot could be scored against
        if c.animated:
            self._note_frame(now)
            if self._drawn_pos is not None and self.reference_level is None:
                # This frame is on the glass now: remember where it showed the target.
                c.frame_flipped(now, self._centre_for(self._drawn_pos))
                p = self.app.pipeline
                if p is not None and p.fake and self._camera_live():
                    self._fake_move(self.layer.get_rect(topleft=self._drawn_pos))
            if c.motion_paused and not self.settling and not self.camera_lost:
                c.resume_motion(now)  # first frame drawn, camera settled: off it goes
        if self.flash_new and self.flash_on is not None:
            # The dot has just become visible: this is the moment the "shot" was fired.
            self.flash_new = False
            duration = self.app.settings.sim_flash_ms / 1000.0
            self.flash_until = now + duration
            self.controller.sim_flash(self.flash_on, duration, t_on=now)
            p = self.app.pipeline
            if p is not None and p.fake:
                frames = max(1, round(duration * 30))
                p.fire_screen(self.flash_on[0], self.flash_on[1], frames=frames)

    # ------------------------------------------------------------------ drawing

    def draw(self, surface: pygame.Surface) -> None:
        """Repaint what changed. A still target: as every screen. Moving or jump: see the top."""
        c = self.controller
        if self.paused or not c.animated or self.reference_level is not None:
            if self.dirty:
                self._drawn_pos = self._drawn_rects = None  # the next moving frame starts afresh
            super().draw(surface)
            return
        pos = self._pos_for(c.target_centre_at(self.app.now()))
        old = self._drawn_rects
        changed: list[pygame.Rect] | None
        if old is None or self._base is None:  # first frame, or something else was on screen
            self.dirty = False
            self._paint_base(surface)
            surface.blit(self._base, (0, 0))
            changed = None
        elif self.dirty:  # a text changed: the strips that hold text, then the target
            self.dirty = False
            changed = self._repaint_hud() + old
            for rect in changed:
                surface.blit(self._base, rect, rect)
        elif pos == self._drawn_pos:
            self.flip_rects = []  # nothing moved, nothing changed
            return
        else:
            changed = old
            for rect in old:
                surface.blit(self._base, rect, rect)  # take the old target off again
        self._drawn_rects = self._draw_target(surface, pos)
        self._drawn_pos = pos
        if PARTIAL_FLIP and changed is not None:
            self.flip_rects = changed + self._drawn_rects

    def _paint_base(self, surface: pygame.Surface) -> None:
        """Paint everything but the target on the cached picture (moving and jump modes)."""
        if self._base is None or self._base.get_size() != surface.get_size():
            self._base = pygame.Surface(surface.get_size())
        self._base.fill(theme.COLOUR_BLACK)
        self._hud_strips = self._draw_hud(self._base)

    def _repaint_hud(self) -> list[pygame.Rect]:
        """Paint the text afresh on the cached picture; return the strips that changed."""
        before = self._hud_strips
        for strip in before:
            self._base.fill(theme.COLOUR_BLACK, strip)
        self._hud_strips = self._draw_hud(self._base)
        return [b.union(a) for b, a in zip(before, self._hud_strips, strict=True)]

    def _draw_target(self, surface: pygame.Surface, pos: tuple[int, int]) -> list[pygame.Rect]:
        """Draw the target at ``pos`` with its marks, counter and the flash.

        Returns the rectangles painted: the target's own first, then one for each
        mark that lies outside it and for the flash.
        """
        c = self.controller
        centre = self._centre_for(pos)
        screen = surface.get_rect()
        surface.blit(self.layer, pos)
        target_rect = self.layer.get_rect(topleft=pos)
        painted = [target_rect.clip(screen)]

        def note(x: float, y: float, reach: int) -> None:
            rect = pygame.Rect(int(round(x)) - reach, int(round(y)) - reach, 2 * reach, 2 * reach)
            if not target_rect.contains(rect) and rect.colliderect(screen):
                painted.append(rect.clip(screen))

        radius = int(round(c.target.bullet_diameter_mm * c.scale / 2.0))
        reach = render.marker_reach(radius)
        records = c.string_records()
        for record in records:
            ring = c.sim_marker_xy(record, centre)
            if ring is not None:
                at = (int(ring[0]), int(ring[1]))
                pygame.draw.circle(surface, theme.COLOUR_TRAIN_NOTE, at, max(8, radius + 6), 1)
                note(at[0], at[1], reach)
            x, y = c.marker_xy(record, centre)
            render.draw_hit_marker(surface, (x, y), radius, record is records[-1])
            note(x, y, reach)
        counter = c.jump_counter
        if counter:
            u = theme.unit(surface.get_height())
            # On the corner of a large target; beside a small one, so it is not covered.
            corner = render.counter_place(
                target_rect, render.counter_size(counter, u), surface.get_size()
            )
            box = render.draw_counter(surface, counter, corner, u)
            if not target_rect.contains(box):
                painted.append(box.clip(screen))
        if self._flash(surface):
            note(self.flash_on[0], self.flash_on[1], render.sim_dot_radius(c.display.px_per_mm) + 2)
        return painted

    def _flash(self, surface: pygame.Surface) -> bool:
        """Draw the simulated flash if one is asked for or on; return whether it is on."""
        if self.flash_request is not None:
            self.flash_on, self.flash_request = self.flash_request, None
            self.flash_new = True
        if self.flash_on is None:
            return False
        render.draw_sim_dot(surface, self.flash_on, self.controller.display.px_per_mm)
        return True

    def render(self, surface: pygame.Surface) -> None:
        """Paint the whole screen with the target where it stands (the still target's way)."""
        c = self.controller
        if self.paused:
            self._render_paused(surface)
            return
        if self.reference_level is not None:
            render.draw_reference_field(surface, self.reference_level)
            return
        surface.fill(theme.COLOUR_BLACK)
        surface.blit(self.layer, self.layer_pos)
        radius = int(round(c.target.bullet_diameter_mm * c.scale / 2.0))
        records = c.string_records()
        for record in records:
            latest = record is records[-1]
            if record.sim_xy is not None:
                pos = (int(record.sim_xy[0]), int(record.sim_xy[1]))
                pygame.draw.circle(surface, theme.COLOUR_TRAIN_NOTE, pos, max(8, radius + 6), 1)
            xy = (record.shot.screen_x, record.shot.screen_y)
            render.draw_hit_marker(surface, xy, radius, latest)
        self._draw_hud(surface)
        self._flash(surface)

    def _draw_hud(self, surface: pygame.Surface) -> list[pygame.Rect]:
        """Draw every text of the screen: what is shot at, the tally, the result, notes, keys.

        Returns the two strips that hold the text: across the top and across the bottom.
        """
        c = self.controller
        width, height = surface.get_size()
        u = theme.unit(height)
        small = int(u * 0.8)
        records = c.string_records()
        # A TV may crop its edges: keep the text inside the strip the overscan setting leaves.
        ix, iy = self.app.overscan_inset()

        # Top left: what is being shot at. Top right: the running tally.
        s = self.app.settings
        mode = {MODE_MOUSE: "mouse practice", MODE_CAMERA: "camera"}[c.mode]
        if c.test_camera and c.mode == MODE_CAMERA:
            mode = "fake camera (test)"
        lines = [
            c.target.name,
            f"simulated {s.simulated_range_m:g} m, shooter at {s.shooter_distance_m:g} m",
            f"{mode}, string {c.string}",
        ]
        if c.training_mode == TRAINING_MOVING:
            lines.append(mode_text(c.training_mode, c.pattern, c.speed_mm_s))
        elif c.training_mode == TRAINING_JUMP:
            lines.append(jump_rule_text(s.jump_after_hits))
        top = theme.draw_lines(surface, lines, (u + ix, u // 2 + iy), small, theme.COLOUR_HUD)
        y = u // 2 + iy
        for label, whole in (("String", False), ("Session", True)):
            tally, group = c.tally(whole), c.group(whole)
            size_text = f"{group.extreme_spread_mm:.0f} mm" if group.has_group else "-"
            line = (
                f"{label}: {tally.shots} shots  {tally.hits} hits  {tally.points} points  "
                f"group {size_text}"
            )
            theme.text(surface, line, (width - u - ix, y), small, theme.COLOUR_HUD, "topright")
            y += int(small * 1.35)

        last = records[-1] if records else None
        if last is not None:
            score = last.shot.score
            if c.jump_circle:
                message = circle_result_text(last.number, score.hit, score.radius_mm)
                colour = theme.COLOUR_OK if score.hit else theme.COLOUR_TRAIN_NOTE
            elif score.hit:
                message = f"Shot {last.number}:  {score.zone}   {score.points} points"
                colour = theme.COLOUR_OK
            else:
                message, colour = f"Shot {last.number}:  miss", theme.COLOUR_TRAIN_NOTE
            theme.text(surface, message, (width / 2, u // 2 + iy), int(u * 1.3), colour, "midtop")
            if last.sim_error_px is not None:
                theme.text(
                    surface,
                    f"simulated flash: detected {last.sim_error_mm:.1f} mm "
                    f"({last.sim_error_px:.0f} px) from where it was drawn",
                    (width / 2, u * 2 + iy), small, theme.COLOUR_HUD, "midtop",
                )  # fmt: skip
        top = max(top, y, u * 2 + iy + int(small * 1.35))

        notes: list[tuple[str, tuple[int, int, int]]] = []
        if self.camera_lost:
            notes.append((self.camera_lost, theme.COLOUR_TRAIN_NOTE))
            notes.append(("M: carry on with the mouse    R: try the camera again",
                          theme.COLOUR_TRAIN_NOTE))  # fmt: skip
        if self.settling:
            notes.append(("Camera settling: wait a moment before the first shot.",
                          theme.COLOUR_TRAIN_NOTE))  # fmt: skip
        if self.bright_note:
            notes.append((self.bright_note, theme.COLOUR_TRAIN_NOTE))
        if self.colour_note:
            notes.append((self.colour_note, theme.COLOUR_TRAIN_NOTE))
        if self.motion_note:
            notes.append((self.motion_note, theme.COLOUR_TRAIN_NOTE))
        if self.banner:
            notes.append((self.banner, theme.COLOUR_TRAIN_NOTE))
        if c.save_error:
            notes.append((f"History problem: {c.save_error}", theme.COLOUR_TRAIN_NOTE))
        if self.fit_warning:
            notes.append((self.fit_warning, theme.COLOUR_HUD))
        if self.auto_sim:
            notes.append(("Auto simulated flashes are ON (A turns them off).", theme.COLOUR_HUD))
        bottom = height - u * 2 - iy - int(small * 1.35) * len(notes)
        theme.draw_lines(surface, notes, (u + ix, bottom), small, max_width=width - 2 * u - 2 * ix)
        keys = "Space: new string   Esc: end session"
        if c.training_mode == TRAINING_MOVING:
            keys += "   P: pattern   + and -: speed"
        if c.mode == MODE_CAMERA:
            keys += "   C: recalibrate   F: simulated flash   A: auto flashes"
            keys += "   right click: flash there"
        else:
            keys += "   click: place a shot"
        theme.text(
            surface, keys, (u + ix, height - u // 2 - iy), int(u * 0.7),
            theme.COLOUR_HUD, "bottomleft",
        )  # fmt: skip
        bottom = max(0, min(bottom, height - u * 2 - iy))
        return [pygame.Rect(0, 0, width, top), pygame.Rect(0, bottom, width, height - bottom)]
