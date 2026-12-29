"""Screens that work with the camera: calibration and the camera test view."""

from __future__ import annotations

import datetime
import math
import queue
import random
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import pygame

from dryfire import config
from dryfire.calibration import (
    CalibrationResult,
    annotate_frame,
    calibrate_frames,
    draw_markers,
)
from dryfire.ui import render, theme
from dryfire.ui.exposure import PICTURE_REFERENCE, ExposureSetup
from dryfire.ui.pipeline import BRIGHT_WARN_LEVEL, BRIGHT_WARNING, calibration_limit_px
from dryfire.ui.screens import Screen
from dryfire.ui.session import SIM_MATCH_AFTER_S, SIM_MATCH_BEFORE_S, load_target

if TYPE_CHECKING:  # pragma: no cover
    from dryfire.app import App

CALIBRATE_SETTLE_S = 1.5  # markers on screen before frames are taken (exposure, monitor lag)
CALIBRATE_SETTLE_FAKE_S = 0.3
CALIBRATE_FRAMES = 5
CALIBRATE_TIMEOUT_S = 8.0
RECORD_LIMIT_S = 60.0


def _stamp() -> str:
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


class CalibrateScreen(Screen):
    """Shows the calibration markers, calibrates from a few frames and shows the result."""

    wants_camera_events = True  # it throws them away: the markers are not shots
    needs_fixed_size = True  # a calibration is for one screen size

    def __init__(self, app: App, on_done: Callable[[], None] | None = None) -> None:
        super().__init__(app)
        self.on_done = on_done
        self.state = "markers"  # markers, result
        self.result: CalibrationResult | None = None
        self.message = ""
        self.started = 0.0
        self.collection = None
        self.picture: pygame.Surface | None = None
        self.saved = False

    def on_enter(self) -> None:
        self._begin()

    def _begin(self) -> None:
        error = self.app.ensure_camera()
        self.result = None
        self.collection = None
        self.picture = None
        self.dirty = True
        if error:
            self.state, self.message = "result", error
            return
        p = self.app.pipeline
        self.state, self.message = "markers", ""
        self.started = self.app.now()
        p.set_controls(exposure="auto", focus="auto")  # unlock before a recalibration
        p.show_on_fake_screen(render.markers_bgr(self.app.size, self.app.overscan_inset()))

    def on_leave(self) -> None:
        p = self.app.pipeline
        if p is not None:
            p.show_on_fake_screen(None)
            p.hold_off(0.5)

    def handle_event(self, event: Any) -> None:
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_ESCAPE:
            self.app.pop()
        elif self.state == "result":
            if event.key == pygame.K_c:
                self._begin()
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                passed = self.result is not None and self.result.ok
                self.app.pop()
                if passed and self.on_done is not None:
                    self.on_done()

    def update(self, dt: float, now: float) -> None:
        p = self.app.pipeline
        if self.state != "markers" or p is None:
            return
        while True:  # throw away "shots" caused by the pattern appearing
            try:
                event = p.events.get_nowait()
            except queue.Empty:
                break
            if event.kind == "lost":
                self._fail(event.message)
                return
        settle = CALIBRATE_SETTLE_FAKE_S if p.fake else CALIBRATE_SETTLE_S
        if self.collection is None:
            if now - self.started >= settle:
                self.collection = p.collect(CALIBRATE_FRAMES)
        elif self.collection.done:
            self._calibrate(self.collection.frames)
        elif now - self.started > settle + CALIBRATE_TIMEOUT_S:
            self._fail("The camera gave no pictures to calibrate from.")

    def _fail(self, message: str) -> None:
        self.state, self.message, self.result = "result", message, None
        self.dirty = True

    def _calibrate(self, frames: list[np.ndarray]) -> None:
        size = self.app.size
        result = calibrate_frames(
            frames, size, max_error_px=calibration_limit_px(size), inset=self.app.overscan_inset()
        )
        self.result = result
        self.state = "result"
        self.message = result.message
        self.dirty = True
        self.saved = False
        if result.ok:
            self.saved = self.app.set_calibration(result.calibration)
        try:
            room = (int(size[0] * 0.42), int(size[1] * 0.5))
            self.picture = render.frame_to_surface(annotate_frame(frames[-1], result), room)
        except Exception:  # noqa: BLE001 - the picture is a nicety
            self.picture = None
        p = self.app.pipeline
        if p is not None:
            p.show_on_fake_screen(None)

    def render(self, surface: pygame.Surface) -> None:
        if self.state == "markers":
            draw_markers(surface, self.app.overscan_inset())
            return
        result = self.result
        passed = result is not None and result.ok
        u, left, y = self._header(
            surface, "Calibration passed" if passed else "Calibration did not work"
        )
        width = int(surface.get_width() * 0.5)
        lines: list[str | tuple[str, tuple[int, int, int]]] = []
        if result is not None:
            lines.append(f"Markers found: {result.markers_seen} of {result.markers_total}")
        if passed:
            cal = result.calibration
            mm = cal.reproj_error_px / self.app.display_profile.px_per_mm
            limit = calibration_limit_px(self.app.size)
            lines.append(
                (
                    f"Error: {cal.reproj_error_px:.1f} screen px = {mm:.1f} mm on the glass "
                    f"(pass limit {limit:.1f} px)",
                    theme.COLOUR_OK,
                )
            )
            name = self.app.display_profile.name
            if self.saved:
                lines.append(f'Saved for display "{name}".')
            else:
                lines.append("Fake camera: kept for this run only, nothing was saved.")
        lines.append("")
        lines.append((self.message, theme.COLOUR_TEXT if passed else theme.COLOUR_WARNING))
        if not passed:
            lines.append("")
            lines.append("The whole screen must be in the camera picture, with no glare on it.")
            lines.append("Keep the camera still while the pattern shows.")
        theme.draw_lines(surface, lines, (left, y), u, max_width=width - left)
        if self.picture is not None:
            x = surface.get_width() - self.picture.get_width() - left
            surface.blit(self.picture, (x, y))
        self._footer(
            surface,
            ("Enter: continue   " if passed else "") + "C: try again   Esc: back",
        )


class CameraTestScreen(Screen):
    """"What the camera sees": the live picture, the detector's view and live tuning."""

    wants_camera_events = True

    def __init__(self, app: App) -> None:
        super().__init__(app)
        self.error = ""
        self.view = "debug"  # debug: the camera picture; target: the training picture
        # (time, detection, screen position, sim error in px, the detector's candidate record)
        self.detections: deque[tuple[float, Any, tuple[float, float] | None, float | None, Any]] = (
            deque(maxlen=8)
        )
        self.flash_border_until = 0.0
        self.message = ""
        self.locked = False
        self.record_started = 0.0
        self.next_paint = 0.0
        self.sim: tuple[tuple[float, float], float, float] | None = None  # xy, t_on, duration
        self.flash_request: tuple[float, float] | None = None
        self.flash_on: tuple[float, float] | None = None
        self.flash_new = False
        self.flash_until = 0.0
        self.sim_drawn = 0
        self.sim_seen = 0
        self.layer: pygame.Surface | None = None
        self.layer_pos = (0, 0)
        self.rng = random.Random()
        self.exposure: ExposureSetup | None = None  # key B: running now
        self.exposure_result = None
        self.reference_level: float | None = None

    # ------------------------------------------------------------------ life cycle

    def on_enter(self) -> None:
        self.error = self.app.ensure_camera() or ""
        if not self.error:
            self.app.pipeline.set_controls(exposure="auto", focus="auto")
        self._make_layer()

    def on_resume(self) -> None:
        super().on_resume()
        self.error = self.app.ensure_camera() or ""

    def on_leave(self) -> None:
        p = self.app.pipeline
        if p is not None and p.recording:
            p.stop_recording()

    def _make_layer(self, brightness: float | None = None) -> None:
        app = self.app
        s = app.settings
        target = load_target(s)
        from dryfire.geometry import px_per_target_mm

        scale = px_per_target_mm(app.display_profile, s.shooter_distance_m, s.simulated_range_m)
        centre = (app.size[0] / 2.0, app.size[1] / 2.0)
        level = s.target_brightness if brightness is None else brightness
        self.layer, self.layer_pos = render.target_layer(target, centre, scale, level, app.size)

    # ------------------------------------------------------------------ exposure (key B)

    def _start_exposure(self) -> None:
        """Do what a session does at its start: reference lock, then dim the target."""
        p = self.app.pipeline
        s = self.app.settings
        self.view = "target"
        self._make_layer()
        self.exposure = ExposureSetup(
            p,
            s.target_brightness,
            show=self._show_picture,
            lock=s.lock_exposure,
            use_reference=s.exposure_reference,
            region=tuple(self.layer.get_rect(topleft=self.layer_pos)),
            fast=p.fake,
        )
        self.exposure.start(self.app.now())
        self.message = "Setting exposure and target brightness ..."

    def _show_picture(self, picture: str, level: float) -> None:
        p = self.app.pipeline
        if picture == PICTURE_REFERENCE:
            self.reference_level = level
            if p.fake:
                p.show_on_fake_screen(render.field_bgr(self.app.size, level))
        else:
            self.reference_level = None
            self._make_layer(level)
            if p.fake:
                p.show_on_fake_screen(
                    render.training_picture_bgr(self.app.size, self.layer, self.layer_pos)
                )
        self.dirty = True
        self.next_paint = 0.0

    def _exposure_finished(self) -> None:
        result = self.exposure.result
        self.exposure = None
        self.exposure_result = result
        self.reference_level = None
        self.locked = result.exposure == "locked"
        p = self.app.pipeline
        s = self.app.settings
        if not p.fake and abs(result.brightness_used - s.target_brightness) > 1e-9:
            s.target_brightness = result.brightness_used
            self.app.save_settings()
        self._make_layer(result.brightness_used)

        def level(value: float | None) -> str:
            return "?" if value is None else f"{value:.0f}"

        self.message = (
            f"Exposure {result.exposure}; target seen at {level(result.before)}, now "
            f"{level(result.after)} of 255 with target brightness {result.brightness_used:.2f}."
        )
        if result.warning:
            self.message += " Still too bright: lower the monitor brightness."
        self.dirty = True
        self.next_paint = 0.0

    # ------------------------------------------------------------------ input

    def handle_event(self, event: Any) -> None:
        app = self.app
        p = app.pipeline
        if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
            if self.view == "target":
                self._request_flash((float(event.pos[0]), float(event.pos[1])))
            return
        if event.type != pygame.KEYDOWN:
            return
        self.dirty = True
        self.next_paint = 0.0
        if event.key == pygame.K_ESCAPE:
            app.pop()
            return
        if self.error or p is None:
            if event.key == pygame.K_r:
                self.error = app.ensure_camera() or ""
            return
        if self.exposure is not None:
            return  # a few seconds: the keys are back when it has finished
        s = app.settings
        if event.key == pygame.K_b:
            self._start_exposure()
            return
        if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
            step = 0.05 if event.key == pygame.K_RIGHT else -0.05
            s.detect.sensitivity = round(min(1.0, max(0.0, s.detect.sensitivity + step)), 2)
            app.save_settings()
            app.apply_detect_params()
        elif event.key in (pygame.K_UP, pygame.K_DOWN):
            step = 0.05 if event.key == pygame.K_UP else -0.05
            s.target_brightness = round(min(1.0, max(0.3, s.target_brightness + step)), 2)
            app.save_settings()
            self._make_layer()
        elif event.key == pygame.K_v:
            self.view = "target" if self.view == "debug" else "debug"
            p.hold_off(0.5)
        elif event.key == pygame.K_l:
            self.locked = not self.locked
            mode = "locked" if self.locked else "auto"
            p.set_controls(exposure=mode, focus=mode)
        elif event.key == pygame.K_s:
            self._save_png()
        elif event.key == pygame.K_r:
            self._toggle_recording()
        elif event.key == pygame.K_x:
            with p._lock:  # noqa: SLF001 - same package
                p.detector.reset_counters()
            self.detections.clear()
            self.sim_drawn = self.sim_seen = 0
        elif event.key == pygame.K_c:
            app.open_calibrate()
        elif event.key == pygame.K_f:
            if self.view != "target":
                self.view = "target"
                p.hold_off(0.5)
                self.message = "Target view: press F again for a simulated flash."
            else:
                w, h = app.size
                x, y = self.rng.uniform(0.1, 0.9) * w, self.rng.uniform(0.15, 0.85) * h
                self._request_flash((x, y))

    def _request_flash(self, xy: tuple[float, float]) -> None:
        if self.exposure is not None:
            return
        if self.flash_on is None and self.flash_request is None and not self.error:
            self.flash_request = xy
            self.dirty = True
            self.next_paint = 0.0

    def _save_png(self) -> None:
        frame = self.app.pipeline.debug_frame()
        if frame is None:
            self.message = "No camera picture yet."
            return
        folder = config.data_dir() / "debug"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"debug-{_stamp()}.png"
        ok = cv2.imwrite(str(path), frame)
        self.message = f"Saved {path}" if ok else f"Could not write {path}"

    def _toggle_recording(self) -> None:
        p = self.app.pipeline
        if p.recording:
            result = p.stop_recording()
            if "error" in result:
                self.message = f"Recording failed: {result['error']}"
            else:
                summary = result.get("summary", {})
                self.message = (
                    f"Saved {summary.get('frames', 0)} frames to {p.recording_path} "
                    f"(replay: python -m dryfire.tools.replay <that file>)"
                )
        else:
            folder = config.data_dir() / "clips"
            path = folder / f"clip-{_stamp()}.avi"
            p.start_recording(path)
            self.record_started = self.app.now()
            self.message = f"Recording to {path} ... R stops (at most {RECORD_LIMIT_S:.0f} s)."

    # ------------------------------------------------------------------ update

    def update(self, dt: float, now: float) -> None:
        p = self.app.pipeline
        if p is None or self.error:
            return
        while True:
            try:
                event = p.events.get_nowait()
            except queue.Empty:
                break
            if event.kind == "lost":
                self.error = event.message
                self.exposure = None  # it cannot finish; R opens the camera again
                self.reference_level = None
            elif event.kind == "shot":
                error_px = None
                det = event.detection
                if self.sim is not None and event.screen_xy is not None:
                    xy, t_on, duration = self.sim
                    if t_on - SIM_MATCH_BEFORE_S <= det.t <= t_on + duration + SIM_MATCH_AFTER_S:
                        error_px = math.dist(xy, event.screen_xy)
                        self.sim = None
                        self.sim_seen += 1
                self.detections.append((det.t, det, event.screen_xy, error_px, event.candidate))
                self.flash_border_until = now + 0.35
            self.dirty = True
        if self.exposure is not None:
            self.exposure.update(now)
            if self.exposure.done:
                self._exposure_finished()
        if p.recording and now - self.record_started > RECORD_LIMIT_S:
            self._toggle_recording()
        if self.flash_on is not None and not self.flash_new and now >= self.flash_until:
            self.flash_on = None
            self.dirty = True
            self.next_paint = 0.0
        if now >= self.next_paint:
            self.dirty = True
            self.next_paint = now + (1 / 15 if self.view == "debug" else 1 / 4)

    def after_flip(self, now: float) -> None:
        if self.flash_new and self.flash_on is not None:
            self.flash_new = False
            duration = self.app.settings.sim_flash_ms / 1000.0
            self.flash_until = now + duration
            self.sim = (self.flash_on, now, duration)
            self.sim_drawn += 1
            p = self.app.pipeline
            if p is not None and p.fake:
                frames = max(1, round(duration * 30))
                p.fire_screen(self.flash_on[0], self.flash_on[1], frames=frames)

    # ------------------------------------------------------------------ drawing

    def _status_lines(self) -> list[str | tuple[str, tuple[int, int, int]]]:
        app = self.app
        p = app.pipeline
        snap = p.snapshot()
        counters = snap["counters"]
        s = app.settings
        lines: list[str | tuple[str, tuple[int, int, int]]] = [
            f"{p.name}  {p.size[0]}x{p.size[1]}  {snap['fps']:.1f} fps"
            + ("  (fake camera)" if p.fake else ""),
            f"frames {snap['frames']}   shots {counters['detections']}   "
            f"candidates {counters['candidates']}   screen changes {counters['global_changes']}",
        ]
        rejects = "  ".join(f"{k} {v}" for k, v in counters["rejects"].items() if v)
        lines.append(f"rejected: {rejects or 'none'}")
        lines.append(
            f"sensitivity {s.detect.sensitivity:.2f} (Left/Right)   threshold "
            f"{snap['threshold_in_use']:.0f}   noise {snap['noise_level']:.1f}   "
            f"{snap['mean_ms']:.1f} ms a frame"
        )
        # Above 0 while the target moves or has just jumped; tint 1.0 = a grey picture.
        lines.append(
            f"picture changing: {snap.get('scene_px', 0)} px   "
            f"picture tint {snap.get('scene_tint', 1.0):.2f}"
        )
        bright = snap["brightness"]
        where = "screen area" if p.calibration is not None else "whole picture (not calibrated)"
        if bright is not None:
            lines.append(
                f"brightest {where}: {bright:.0f} of 255   target brightness "
                f"{s.target_brightness:.2f} (Up/Down)"
            )
            if bright > BRIGHT_WARN_LEVEL:
                lines.append((BRIGHT_WARNING, theme.COLOUR_WARNING))
        if self.view == "debug":
            lines.append(
                ("This view lights the screen itself: press V to measure with the target shown.",
                 theme.COLOUR_TEXT_DIM)
            )  # fmt: skip
        if p.calibration is None:
            lines.append(("Not calibrated: no screen positions. C calibrates.",
                          theme.COLOUR_WARNING))  # fmt: skip
        controls = ", ".join(f"{k} {v}" for k, v in p.controls.items()) or "not set"
        lines.append(f"exposure and focus (L): {controls}")
        if self.sim_drawn:
            lines.append(f"simulated flashes: {self.sim_drawn} drawn, {self.sim_seen} detected")
        if p.recording:
            lines.append(("RECORDING (R stops)", theme.COLOUR_WARNING))
        if p.command_error:
            lines.append((f"camera: {p.command_error}", theme.COLOUR_WARNING))
        if self.message:
            lines.append((self.message, theme.COLOUR_OK))
        lines.append("")
        lines.append("Last detections (newest first):")
        if not self.detections:
            lines.append(("  none yet", theme.COLOUR_TEXT_DIM))
        for _t, det, xy, error_px, cand in reversed(self.detections):
            text = f"  strength {det.strength:.2f}  area {det.area:.0f} px"
            if cand is not None:
                text += f"  rise {cand.peak:.0f}  red {cand.red_ratio:.1f}  {cand.frames} frames"
            if xy is not None:
                text += f"  screen ({xy[0]:.0f}, {xy[1]:.0f})"
            if error_px is not None:
                mm = error_px / app.display_profile.px_per_mm
                text += f"  sim error {error_px:.0f} px = {mm:.1f} mm"
            lines.append(text)
        rejected = [c for c in snap["candidates"] if not c["accepted"]][-3:]
        if rejected:
            lines.append("Last rejected:")
            for c in reversed(rejected):
                lines.append(
                    (f"  {c['reason']}  area {c['area']:.0f}  rise {c['peak']:.0f}  "
                     f"red {c['red_ratio']:.1f}  {c['frames']} frames", theme.COLOUR_TEXT_DIM)
                )  # fmt: skip
        return lines

    def render(self, surface: pygame.Surface) -> None:
        width, height = surface.get_size()
        u = theme.unit(height)
        keys = (
            "Left/Right: sensitivity   Up/Down: target brightness   V: target view / camera view"
            "   F: simulated flash   B: set exposure and brightness as a session does"
            "   L: lock exposure   S: save picture   R: record clip"
            "   X: zero counters   C: calibrate   Esc: back"
        )
        p = self.app.pipeline
        if self.error or p is None:
            _u, left, y = self._header(surface, "Camera test")
            theme.draw_lines(
                surface,
                [(self.error or "No camera.", theme.COLOUR_WARNING), "", "R: try again"],
                (left, y), u, max_width=width - 2 * left,
            )  # fmt: skip
            self._footer(surface, "R: try again   Esc: back")
            return
        small = int(u * 0.75)
        if self.reference_level is not None:
            render.draw_reference_field(surface, self.reference_level)
            return
        if self.view == "target":
            surface.fill(theme.COLOUR_BLACK)
            if self.layer is not None:
                surface.blit(self.layer, self.layer_pos)
            theme.draw_lines(surface, self._status_lines()[:10], (u, u // 2), small,
                             theme.COLOUR_HUD)  # fmt: skip
            keys = "V: back to the camera picture   F or click: simulated flash   B: set exposure"
            theme.text(surface, keys,
                       (u, height - u // 2), small, theme.COLOUR_HUD, "bottomleft")  # fmt: skip
            if self.flash_request is not None:
                self.flash_on, self.flash_request = self.flash_request, None
                self.flash_new = True
            if self.flash_on is not None:
                render.draw_sim_dot(surface, self.flash_on, self.app.display_profile.px_per_mm)
            return
        surface.fill(theme.COLOUR_BG)
        theme.text(surface, "Camera test: what the camera sees", (u, u // 2), int(u * 1.2))
        top = int(u * 2.2)
        room = (int(width * 0.6), height - top - u * 3)
        frame = p.debug_frame()
        if frame is not None:
            if p.calibration is not None:
                outline = np.round(p.calibration.screen_corners_cam()).astype(np.int32)
                cv2.polylines(frame, [outline], True, (255, 0, 255), 1)
            picture = render.frame_to_surface(frame, room)
            surface.blit(picture, (u, top))
            if self.app.now() < self.flash_border_until:
                pygame.draw.rect(surface, theme.COLOUR_OK, picture.get_rect(topleft=(u, top)), 6)
        else:
            theme.text(surface, "Waiting for the first picture ...", (u, top), u,
                       theme.COLOUR_TEXT_DIM)  # fmt: skip
        theme.draw_lines(
            surface, self._status_lines(), (u * 2 + room[0], top), small,
            max_width=width - room[0] - u * 3,
        )  # fmt: skip
        theme.draw_lines(surface, [keys], (u, height - int(u * 2.4)), int(u * 0.7),
                         theme.COLOUR_TEXT_DIM, max_width=width - 2 * u)  # fmt: skip
