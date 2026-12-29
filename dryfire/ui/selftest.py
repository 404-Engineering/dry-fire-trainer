"""Unattended self-test of the whole camera chain, for the project manager.

    dryfire --selftest 20 --out DIR [--display N] [--fake-camera] [--windowed]

It opens the screen, shows the calibration markers, calibrates, shows the
training picture, waits through a quiet interval (anything detected there is a
false shot), then draws simulated flashes of several durations at known points
and records what the camera pipeline made of each one. It writes
``selftest.json`` and ``selftest.txt`` (and a few pictures) to DIR.

It changes nothing the app keeps: settings are only read, the calibration is
not saved, and shots go to a temporary history file that is thrown away. It
always ends by itself inside the time limit; if it cannot, a watchdog stops the
process and the result files say where it was.

A simulated flash is drawn by the monitor, so it can only raise red where the
screen is not already bright. The flashes are therefore placed on dark areas;
a few on the lit part of the target are reported separately and a miss there
is expected, not a fault. The real laser adds light and does not have this limit.
"""

from __future__ import annotations

import copy
import json
import math
import os
import queue
import statistics
import tempfile
import threading
import time
import traceback
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import pygame

from dryfire import config
from dryfire.calibration import annotate_frame, calibrate_frames, draw_markers
from dryfire.history import HistoryStore
from dryfire.types import Settings
from dryfire.ui import pacing, render, selftest_motion, theme
from dryfire.ui.exposure import PICTURE_REFERENCE, ExposureSetup
from dryfire.ui.pipeline import (
    BRIGHT_WARN_LEVEL,
    BRIGHT_WARNING,
    CameraPipeline,
    calibration_limit_px,
    make_fake_camera,
)
from dryfire.ui.session import (
    FAKE_CAMERA_DELAY_S,
    MODE_CAMERA,
    SessionController,
    working_display,
)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_TIMEOUT = 3

WINDOW_SIZE = (1280, 720)
FLASH_DURATIONS_MS: tuple[int, ...] = (33, 66, 100, 150)
FLASH_GAP_S = 0.75  # dark time after each flash: report delay plus the one-shot-per-pull time
MATCH_BEFORE_S = 0.10  # a detection may be stamped this long before the dot was drawn
MATCH_AFTER_S = 0.60  # ...or this long after it went out
RESERVE_S = 1.0  # kept free at the end for closing the camera and writing the files
FINAL_WAIT_S = 0.6  # after the last flash, for its detection to arrive
MARKER_SETTLE_S = 1.5
FAKE_SETTLE_S = 0.3
CALIBRATE_FRAMES = 5
CALIBRATE_TIMEOUT_S = 6.0
DARK_LEVEL = 40  # a screen pixel under this (0..255) counts as dark
MAX_FLASHES = 40
BRIGHT_FLASHES = 2
MAX_DEBUG_PICTURES = 2  # of each kind (detection, miss)

DARK_POINT_COUNT = 12
GRID_COLUMNS = 15
GRID_ROWS = 9
"""Dark flash positions are picked from this grid over the screen, spread as widely as possible."""

SIM_FLASH_NOTE = (
    "A simulated flash is drawn by the monitor, so it can only add red where the screen is "
    "dark. On a lit part of the target the camera cannot see it; a miss there is expected "
    "and is not a fault. The real laser adds its own light and does not have this limit."
)


class SelfTestError(RuntimeError):
    """The self-test cannot go on; the message is plain enough for the result file."""


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _open_camera(settings: Settings) -> Any:
    from dryfire.camera import open_camera

    return open_camera(
        settings.camera_name, settings.camera_width, settings.camera_height, settings.camera_fps
    )


def plan_run(remaining_s: float) -> tuple[float, int]:
    """Split the time left into ``(quiet seconds, number of flashes)``.

    The quiet interval takes about 15 % (1 to 5 s). One flash costs its
    duration plus the dark gap. When the time is too short for one flash of
    each duration the quiet interval is cut to half a second first.
    """
    cost = statistics.fmean(FLASH_DURATIONS_MS) / 1000.0 + FLASH_GAP_S
    quiet = min(5.0, max(1.0, 0.15 * remaining_s))
    count = int((remaining_s - quiet - FINAL_WAIT_S) / cost)
    if count < len(FLASH_DURATIONS_MS):
        quiet = 0.5
        count = int((remaining_s - quiet - FINAL_WAIT_S) / cost)
    return quiet, max(0, min(MAX_FLASHES, count))


def spread_points(points: Sequence[tuple[float, float]], count: int) -> list[tuple[float, float]]:
    """Pick up to ``count`` of ``points`` that lie as far from each other as possible.

    Starts with the first point and keeps adding the one farthest from all
    chosen so far, so the result covers the screen and is the same every run.
    """
    left = list(points)
    chosen: list[tuple[float, float]] = []
    while left and len(chosen) < count:
        if not chosen:
            best = left[0]
        else:
            best = max(left, key=lambda p: min(math.dist(p, c) for c in chosen))
        chosen.append(best)
        left.remove(best)
    return chosen


def flash_plan(
    count: int,
    dark: Sequence[tuple[float, float]],
    bright: Sequence[tuple[float, float]],
) -> list[dict[str, Any]]:
    """Return ``count`` flashes: position, duration, and whether on a lit area.

    Durations and points both cycle, shifted against each other so that every
    point gets every duration in a long run. With room for it (8 or more) the
    last flashes go on lit parts of the target; they are reported separately.
    """
    plan: list[dict[str, Any]] = []
    n_bright = min(BRIGHT_FLASHES, len(bright)) if count >= 8 else 0
    n_dark = count - n_bright if dark else 0
    for i in range(n_dark):
        lap = i // len(dark)
        duration = FLASH_DURATIONS_MS[(i + lap) % len(FLASH_DURATIONS_MS)]
        plan.append({"xy": dark[i % len(dark)], "duration_ms": duration, "on_bright": False})
    for i in range(count - n_dark if bright else 0):
        plan.append({"xy": bright[i % len(bright)], "duration_ms": 100, "on_bright": True})
    return plan


def match_flashes(
    flashes: list[dict[str, Any]], detections: list[dict[str, Any]], px_per_mm: float
) -> list[dict[str, Any]]:
    """Fill each flash with what was detected for it; return the detections that fit none.

    A detection belongs to a flash when its time (the start of the flash as the
    camera saw it) lies between just before the dot was drawn and a little
    after it went out. The first one is the shot; more are double counts.
    """
    stray = list(detections)
    for flash in flashes:
        mine = [
            d
            for d in stray
            if flash["t_on"] - MATCH_BEFORE_S <= d["t"] <= flash["t_off"] + MATCH_AFTER_S
        ]
        stray = [d for d in stray if d not in mine]
        flash["detected"] = bool(mine)
        flash["double_counts"] = max(0, len(mine) - 1)
        if not mine:
            continue
        first = mine[0]
        flash["seen_after_ms"] = round((first["t"] - flash["t_on"]) * 1000.0, 1)
        flash["strength"] = first["strength"]
        flash["area"] = first["area"]
        flash["zone"] = first.get("zone")
        for name in (
            "rise", "red_ratio", "frames", "target_x", "target_y", "plain_x", "plain_y", "counted",
        ):  # fmt: skip
            if name in first:
                flash[name] = first[name]
        if first.get("x") is not None:
            error = math.dist((first["x"], first["y"]), (flash["x"], flash["y"]))
            flash["detected_x"] = first["x"]
            flash["detected_y"] = first["y"]
            flash["error_px"] = round(error, 2)
            flash["error_mm"] = round(error / px_per_mm, 2)
    return stray


def _group(flashes: list[dict[str, Any]]) -> dict[str, Any]:
    errors = [f["error_px"] for f in flashes if "error_px" in f]
    errors_mm = [f["error_mm"] for f in flashes if "error_mm" in f]
    out: dict[str, Any] = {
        "drawn": len(flashes),
        "detected": sum(1 for f in flashes if f.get("detected")),
        "double_counts": sum(f.get("double_counts", 0) for f in flashes),
    }
    if errors:
        out["error_px_median"] = round(statistics.median(errors), 2)
        out["error_px_max"] = round(max(errors), 2)
        out["error_mm_median"] = round(statistics.median(errors_mm), 2)
        out["error_mm_max"] = round(max(errors_mm), 2)
    return out


def summarise(report: dict[str, Any]) -> None:
    """Add ``summary`` and ``verdict`` to a report whose flashes have been matched."""
    flashes = report.get("flashes", [])
    dark = [f for f in flashes if not f["on_bright"]]
    bright = [f for f in flashes if f["on_bright"]]
    by_duration = {
        str(ms): _group([f for f in dark if f["duration_ms"] == ms])
        for ms in sorted({f["duration_ms"] for f in dark})
    }
    quiet_false = len(report.get("quiet", {}).get("detections", []))
    stray = len(report.get("stray_detections", []))
    summary = {
        "dark": _group(dark),
        "dark_by_duration_ms": by_duration,
        "bright": _group(bright),
        "false_in_quiet_interval": quiet_false,
        "stray_detections": stray,
    }
    report["summary"] = summary
    d = summary["dark"]
    problems: list[str] = []
    basic = report.get("stages", selftest_motion.STAGES_ALL) != selftest_motion.STAGES_MOTION
    if not dark and basic:
        problems.append("no flash could be placed on a dark area")
    missed = d["drawn"] - d["detected"]
    if missed:
        problems.append(f"{missed} of {d['drawn']} flashes on dark areas were not detected")
    if d["double_counts"]:
        problems.append(f"{d['double_counts']} double counts")
    if quiet_false:
        problems.append(f"{quiet_false} false detections in the quiet interval")
    if stray:
        problems.append(f"{stray} detections that belong to no flash")
    limit = report.get("calibration", {}).get("limit_px")
    if limit and d.get("error_px_max", 0.0) > 3 * limit:
        problems.append(
            f"worst position error {d['error_px_max']:.0f} px is far above the calibration "
            f"limit of {limit:.0f} px"
        )
    problems.extend(selftest_motion.motion_problems(report))
    if problems:
        report["verdict"] = "ATTENTION: " + "; ".join(problems) + "."
        return
    parts: list[str] = []
    if basic:
        parts.append(
            f"all {d['drawn']} flashes on dark areas were detected once each, worst "
            f"position error {d.get('error_px_max', 0.0):.1f} px "
            f"({d.get('error_mm_max', 0.0):.1f} mm), no false detections."
        )
    if report.get("motion"):
        parts.append(selftest_motion.motion_pass_text(report))
    report["verdict"] = "PASS: " + " ".join(parts)


# --------------------------------------------------------------------------------------
# The two result files
# --------------------------------------------------------------------------------------


def _summary_text(report: dict[str, Any]) -> str:
    lines = ["Dry-fire trainer self-test", ""]
    lines.append(f"Started:  {report.get('started', '?')}")
    if report.get("finished"):
        lines.append(f"Finished: {report['finished']}")
    else:
        lines.append(f"NOT FINISHED (last stage: {report.get('stage', '?')})")
    lines.append(f"Time limit: {report.get('seconds_limit', 0):g} s")
    if report.get("fake_camera"):
        lines.append("FAKE CAMERA: synthetic pictures, no hardware was used.")
    lines.append("")
    if report.get("error"):
        lines.append(f"ERROR: {report['error']}")
        lines.append("")
    if report.get("verdict"):
        lines.append(report["verdict"])
        lines.append("")
    display = report.get("display")
    if display:
        lines.append(
            f"Display {display['index']}: {display['width_px']}x{display['height_px']} px"
            + ("" if display["fullscreen"] else " (window)")
            + f', profile "{display["profile"]}" {display["width_mm"]:.0f} x '
            f"{display['height_mm']:.0f} mm ({display['px_per_mm']:.2f} px per mm). "
            "The mm figures below depend on this size being entered correctly in Settings."
        )
        if display.get("opened"):
            lines.append(pacing.display_text(display["opened"]))
    camera = report.get("camera")
    if camera:
        lines.append(
            f"Camera: {camera['name']}, {camera['width']}x{camera['height']}"
            + (f", {camera['fps']:.1f} frames per second" if camera.get("fps") else "")
            + (f", {camera['frames']} frames read" if camera.get("frames") else "")
        )
        if camera.get("controls"):
            controls = ", ".join(f"{k} {v}" for k, v in camera["controls"].items())
            lines.append(f"Exposure and focus after settling: {controls}")
        if report.get("exposure_lines"):
            lines.append("")
            lines.append("Exposure and target brightness (set as a camera session sets them):")
            lines.extend("  " + line for line in report["exposure_lines"])
            lines.append(
                "  The reference picture is a light grey field shown for about 2 s; exposure "
                "is locked on it, then the target is dimmed while the camera sees it too bright."
            )
        elif camera.get("brightness") is not None:
            lines.append(
                f"Brightest screen area as the camera sees the training picture: "
                f"{camera['brightness']:.0f} of 255"
            )
            if camera.get("too_bright"):
                lines.append(f"WARNING: {BRIGHT_WARNING}")
    cal = report.get("calibration")
    if cal:
        lines.append("")
        lines.append(f"Calibration: {'passed' if cal['ok'] else 'FAILED'}. {cal['message']}")
        lines.append(f"Markers found: {cal['markers_seen']} of {cal['markers_total']}")
        if cal.get("error_px") is not None:
            lines.append(
                f"Error: {cal['error_px']:.2f} screen px = {cal['error_mm']:.2f} mm on the "
                f"glass (pass limit {cal['limit_px']:.1f} px). Not saved: the app keeps its own."
            )
    quiet = report.get("quiet")
    if quiet:
        lines.append("")
        lines.append(
            f"Quiet interval of {quiet['seconds']:.1f} s with nothing drawn: "
            f"{len(quiet['detections'])} false detections."
        )
    flashes = report.get("flashes")
    summary = report.get("summary")
    if flashes and summary:
        lines.append("")
        lines.append("Simulated flashes on dark areas, by duration:")
        for ms, group in summary["dark_by_duration_ms"].items():
            line = f"  {ms:>3} ms: {group['detected']} of {group['drawn']} detected"
            if "error_px_median" in group:
                line += (
                    f", error median {group['error_px_median']:.1f} px, worst "
                    f"{group['error_px_max']:.1f} px ({group['error_mm_max']:.1f} mm)"
                )
            if group["double_counts"]:
                line += f", {group['double_counts']} double counts"
            lines.append(line)
        bright = summary["bright"]
        if bright["drawn"]:
            lines.append(
                f"On lit parts of the target (reported apart): {bright['detected']} of "
                f"{bright['drawn']} detected."
            )
        lines.append(SIM_FLASH_NOTE)
        if summary["stray_detections"]:
            lines.append(
                f"Detections that belong to no flash: {summary['stray_detections']} "
                "(see stray_detections in selftest.json)."
            )
        lines.append("")
        lines.append("Each flash (screen px):")
        lines.append("   #  where         ms  on screen  area    result")
        for f in flashes:
            where = f"({f['x']:.0f},{f['y']:.0f})"
            area = "lit " if f["on_bright"] else "dark"
            if f.get("detected"):
                result = "detected"
                if "error_px" in f:
                    result += f", error {f['error_px']:.1f} px = {f['error_mm']:.1f} mm"
                if "seen_after_ms" in f:
                    result += f", seen after {f['seen_after_ms']:.0f} ms"
                if "frames" in f:
                    result += f", {f['frames']} frames, rise {f['rise']:.0f}"
                if f.get("double_counts"):
                    result += f", {f['double_counts']} DOUBLE COUNT"
            else:
                result = "NOT detected" + (" (expected on a lit area)" if f["on_bright"] else "")
            lines.append(
                f"  {f['n']:>2}  {where:<12} {f['duration_ms']:>3}  {f['on_screen_ms']:>6.0f} ms"
                f"  {area}    {result}"
            )
    lines.extend(selftest_motion.motion_lines(report))
    if report.get("scoring_delay"):
        lines.append("")
        lines.extend(selftest_motion.delay_lines(report["scoring_delay"]))
    if report.get("notes"):
        lines.append("")
        lines.extend(report["notes"])
    history = report.get("history")
    if history:
        rows = history["rows"] + history.get("motion_rows", 0)
        lines.append("")
        lines.append(
            f"History: {rows} shots written to a temporary file and thrown away. "
            "The real history was not touched."
        )
    detector = report.get("detector")
    if detector:
        counters = detector["counters"]
        rejects = "  ".join(f"{k} {v}" for k, v in counters["rejects"].items() if v) or "none"
        lines.append("")
        lines.append(
            f"Detector: threshold in use {detector['threshold_in_use']:.0f}, noise "
            f"{detector['noise_level']:.1f}, {detector['mean_ms']:.1f} ms a frame, "
            f"{counters['candidates']} candidates, {counters['global_changes']} whole-screen "
            f"changes, rejected: {rejects}"
        )
    if report.get("saved"):
        lines.append("")
        lines.append("Pictures saved: " + ", ".join(report["saved"]))
    if report.get("traceback"):
        lines.append("")
        lines.append("Details for an engineer:")
        lines.append(report["traceback"].rstrip())
    lines.append("")
    return "\n".join(lines)


def write_report(out: Path, report: dict[str, Any]) -> None:
    """Write ``selftest.json`` and ``selftest.txt``; never raise."""
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / "selftest.json").write_text(
            json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
        )
        (out / "selftest.txt").write_text(_summary_text(report), encoding="utf-8")
    except Exception:  # noqa: BLE001 - the report must not be what crashes the run
        traceback.print_exc()


def _start_watchdog(out: Path, report: dict[str, Any], limit_s: float) -> threading.Timer:
    """End the process at the time limit, leaving the reason in the result files."""

    def expire() -> None:
        report["error"] = (
            f"Timed out after {limit_s:.0f} s during: {report.get('stage', '?')}. "
            "The program was stopped."
        )
        report["finished"] = _now_iso()
        write_report(out, report)
        print("selftest: " + report["error"], flush=True)
        os._exit(EXIT_TIMEOUT)

    timer = threading.Timer(limit_s, expire)
    timer.daemon = True
    timer.start()
    return timer


# --------------------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------------------


class _SelfTest:
    """One self-test run. ``run()`` fills ``report`` stage by stage."""

    def __init__(
        self,
        seconds: float,
        out: Path,
        report: dict[str, Any],
        display: int | None,
        fake: bool,
        windowed: bool,
        stages: str = selftest_motion.STAGES_ALL,
    ) -> None:
        self.out = out
        self.report = report
        self.stages = stages
        self.base: pygame.Surface | None = None  # the screen without a target (moving stages)
        self.brightness_used = 1.0
        self.basic_detections: list[dict[str, Any]] = []
        self.basic_controller: SessionController | None = None
        self.display_arg = display
        self.fake = fake
        self.windowed = windowed
        self.deadline = time.monotonic() + seconds - RESERVE_S
        self.settings = config.load_settings()  # read only: nothing is saved
        self.screen: pygame.Surface | None = None
        self.size = (0, 0)
        self.pipeline: CameraPipeline | None = None
        self.background: pygame.Surface | None = None
        self.detections: list[dict[str, Any]] = []
        self.controller: SessionController | None = None
        self.saved: list[str] = report.setdefault("saved", [])
        self.pictures = {"detection": 0, "miss": 0}
        self.defer_pictures = False  # True in the moving and jump stages: frames are timed
        self.waiting_pictures: list[tuple[str, Any]] = []
        self.display_info: dict[str, Any] = {}
        self.px_per_mm = 1.0

    # ------------------------------------------------------------------ small helpers

    def stage(self, name: str) -> None:
        self.report["stage"] = name
        write_report(self.out, self.report)
        print(f"selftest: {name}", flush=True)

    def flip(self) -> None:
        pygame.display.flip()

    def save_picture(self, name: str, image: Any) -> None:
        """Write a picture to the result folder; while frames are being timed, write it later."""
        if image is None:
            return
        if self.defer_pictures:
            self.waiting_pictures.append((name, image))  # writing a PNG takes 20 ms and more
        elif cv2.imwrite(str(self.out / name), image):
            self.saved.append(name)

    def write_waiting_pictures(self) -> None:
        """Write the pictures put aside while frames were being timed."""
        waiting, self.waiting_pictures = self.waiting_pictures, []
        for name, image in waiting:
            if cv2.imwrite(str(self.out / name), image):
                self.saved.append(name)

    def wait(self, until: float, keep: bool = True) -> None:
        """Keep the window alive and gather detections until ``until`` (monotonic)."""
        while True:
            self.pump_events()
            self.gather(keep)
            now = time.monotonic()
            if now >= until:
                return
            time.sleep(min(0.004, until - now))

    def pump_events(self) -> None:
        """Keep the window alive; Esc or closing it stops the run."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                raise SelfTestError("Stopped from the keyboard (Esc) before it finished.")

    def match(
        self, flashes: list[dict[str, Any]], detections: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return match_flashes(flashes, detections, self.px_per_mm)

    def gather(self, keep: bool = True) -> None:
        p = self.pipeline
        if p is None:
            return
        while True:
            try:
                event = p.events.get_nowait()
            except queue.Empty:
                return
            if event.kind == "lost":
                raise SelfTestError(event.message)
            if event.kind != "shot" or not keep:
                continue
            det = event.detection
            entry: dict[str, Any] = {
                "t": det.t,
                "x": None,
                "y": None,
                "strength": round(float(det.strength), 3),
                "area": round(float(det.area), 1),
                "cam_x": round(float(det.cam_x), 2),
                "cam_y": round(float(det.cam_y), 2),
            }
            if event.candidate is not None:
                entry["rise"] = round(float(event.candidate.peak), 1)
                entry["red_ratio"] = round(float(event.candidate.red_ratio), 2)
                entry["frames"] = int(event.candidate.frames)
            if event.screen_xy is not None:
                entry["x"] = round(float(event.screen_xy[0]), 2)
                entry["y"] = round(float(event.screen_xy[1]), 2)
                if self.controller is not None:
                    record = self.controller.camera_hit(event.screen_xy, det.t)
                    entry["zone"] = record.shot.score.zone
                    # What the shot was scored against, and what it would have been
                    # scored against with no delay correction (moving and jump stages).
                    entry["target_x"] = round(float(record.shot.target_x), 2)
                    entry["target_y"] = round(float(record.shot.target_y), 2)
                    entry["counted"] = bool(record.counted)
                    history = getattr(self.controller, "history", None)
                    plain = history.at(det.t) if history is not None else None
                    if plain is not None:
                        entry["plain_x"] = round(float(plain[0]), 2)
                        entry["plain_y"] = round(float(plain[1]), 2)
            self.detections.append(entry)
            if self.pictures["detection"] < MAX_DEBUG_PICTURES:
                self.pictures["detection"] += 1
                name = f"debug_detection_{self.pictures['detection']}.png"
                self.save_picture(name, p.debug_frame())

    def time_left(self) -> float:
        return self.deadline - time.monotonic()

    # ------------------------------------------------------------------ stages

    def open_screen(self) -> None:
        from dryfire.displays import choose_screen

        self.stage("opening the screen")
        pygame.display.init()
        pygame.font.init()
        theme.reset_fonts()
        sizes = pygame.display.get_desktop_sizes()
        try:
            index, _note = choose_screen(
                self.display_arg,
                self.settings.display_index,
                (self.settings.display_width_px, self.settings.display_height_px),
                sizes,
            )
        except ValueError as exc:
            raise SelfTestError(str(exc)) from exc
        self.screen, self.display_info = pacing.open_display(
            WINDOW_SIZE, not self.windowed, index
        )
        pygame.display.set_caption("Dry-fire trainer: self-test")
        pygame.mouse.set_visible(False)
        self.screen.fill(theme.COLOUR_BLACK)
        pacing.probe_display(self.screen, self.display_info)
        self.size = self.screen.get_size()
        self.profile, _ = working_display(self.settings, self.size, not self.windowed)
        self.px_per_mm = self.profile.px_per_mm
        self.report["display"] = {
            "index": index,
            "width_px": self.size[0],
            "height_px": self.size[1],
            "fullscreen": not self.windowed,
            "profile": self.profile.name,
            "width_mm": round(self.profile.width_mm, 1),
            "height_mm": round(self.profile.height_mm, 1),
            "px_per_mm": round(self.px_per_mm, 4),
            "opened": dict(self.display_info),
        }
        self.screen.fill(theme.COLOUR_BLACK)
        self.flip()

    def open_camera(self) -> None:
        self.stage("opening the camera")
        if self.fake:
            camera = make_fake_camera(self.size, realtime=True)
        else:
            try:
                camera = _open_camera(self.settings)
            except Exception as exc:  # noqa: BLE001 - CameraError carries a plain message
                raise SelfTestError(str(exc)) from exc
        name = str(getattr(camera, "name", self.settings.camera_name))
        self.pipeline = CameraPipeline(
            camera, copy.copy(self.settings.detect), None, name=name, fake=self.fake
        )
        self.report["camera"] = {
            "name": "synthetic (fake)" if self.fake else name,
            "width": int(camera.size[0]),
            "height": int(camera.size[1]),
        }
        self.report["detect_params"] = self.settings.detect.to_dict()
        self.pipeline.start()

    def calibrate(self) -> None:
        self.stage("calibrating (markers on screen)")
        p = self.pipeline
        p.set_controls(exposure="auto", focus="auto")
        draw_markers(self.screen)
        self.flip()
        p.show_on_fake_screen(render.markers_bgr(self.size))
        self.wait(time.monotonic() + (FAKE_SETTLE_S if self.fake else MARKER_SETTLE_S), False)
        collection = p.collect(CALIBRATE_FRAMES)
        give_up = time.monotonic() + CALIBRATE_TIMEOUT_S
        while not collection.done:
            if time.monotonic() > give_up:
                raise SelfTestError("The camera gave no pictures to calibrate from.")
            self.wait(time.monotonic() + 0.03, False)
        limit = calibration_limit_px(self.size)
        result = calibrate_frames(collection.frames, self.size, max_error_px=limit)
        cal = result.calibration
        self.report["calibration"] = {
            "ok": result.ok,
            "message": result.message,
            "markers_seen": result.markers_seen,
            "markers_total": result.markers_total,
            "limit_px": round(limit, 2),
            "error_px": None if cal is None else round(float(cal.reproj_error_px), 3),
            "error_mm": None if cal is None else round(cal.reproj_error_px / self.px_per_mm, 3),
            "saved": False,
        }
        try:
            annotated = annotate_frame(collection.frames[-1], result)
            self.save_picture("calibration_annotated.jpg", annotated)
        except Exception:  # noqa: BLE001 - the picture is a nicety
            pass
        if cal is None:
            raise SelfTestError(f"Calibration failed: {result.message}")
        p.set_calibration(cal)

    def show_training_picture(self) -> None:
        self.stage("settling on the training picture")
        p = self.pipeline
        store_dir = self.tmp_dir
        self.store = HistoryStore(Path(store_dir) / "history.sqlite3")
        self.controller = SessionController(
            self.settings, self.profile, self.size, self.store, mode=MODE_CAMERA,
            test_camera=True,
        )  # fmt: skip
        c = self.controller
        c.start()
        screen = self.screen
        u = theme.unit(self.size[1])
        layer0, pos0 = render.target_layer(c.target, c.centre, c.scale, 1.0, self.size)
        self.layer_rect = layer0.get_rect(topleft=pos0)

        def show(picture: str, level: float) -> None:
            """Put the grey reference field, or the training picture at ``level``, on screen."""
            if picture == PICTURE_REFERENCE:
                render.draw_reference_field(screen, level)
                self.flip()
                p.show_on_fake_screen(render.field_bgr(self.size, level))
                return
            layer, pos = render.target_layer(c.target, c.centre, c.scale, level, self.size)
            screen.fill(theme.COLOUR_BLACK)
            screen.blit(layer, pos)
            theme.text(
                screen, "Self-test running. It ends by itself. Esc stops it.",
                (u, self.size[1] - u // 2), int(u * 0.7), theme.COLOUR_HUD, "bottomleft",
            )  # fmt: skip
            self.background = screen.copy()
            self.flip()
            p.show_on_fake_screen(render.training_picture_bgr(self.size, layer, pos))

        # Exactly what a camera session does at its start (nothing is saved here).
        setup = ExposureSetup(
            p,
            self.settings.target_brightness,
            show=show,
            lock=self.settings.lock_exposure,
            use_reference=self.settings.exposure_reference,
            region=tuple(self.layer_rect),
            fast=self.fake,
        )
        setup.start(time.monotonic())
        while not setup.done:
            self.wait(time.monotonic() + 0.02, False)
            setup.update(time.monotonic())
        result = setup.result
        self.brightness_used = result.brightness_used
        self.wait(time.monotonic() + 0.3, False)  # the detector relearns the final picture
        self.report["target"] = {
            "id": c.target.id,
            "name": c.target.name,
            "simulated_range_m": self.settings.simulated_range_m,
            "shooter_distance_m": self.settings.shooter_distance_m,
            "brightness": result.brightness_used,
            "brightness_in_settings": self.settings.target_brightness,
        }
        self.report["exposure_setup"] = result.to_dict()
        self.report["exposure_lines"] = result.lines()
        camera = self.report["camera"]
        camera["controls"] = dict(p.controls)
        camera["brightness_before"] = None if result.before is None else round(result.before, 1)
        camera["brightness"] = None if result.after is None else round(result.after, 1)
        camera["too_bright"] = not result.reached
        camera["bright_warn_level"] = BRIGHT_WARN_LEVEL
        camera["whole_screen_brightness"] = p.measure_brightness()
        frame, _t = p.latest_frame()
        self.save_picture("camera_training_view.jpg", frame)

    def _levels(self, xy: tuple[float, float], radius: int) -> list[int]:
        """Brightness (0..255) of the training picture at ``xy`` and four points around it."""
        w, h = self.size
        levels = []
        for dx, dy in ((0, 0), (radius, 0), (-radius, 0), (0, radius), (0, -radius)):
            x = min(w - 1, max(0, int(xy[0] + dx)))
            y = min(h - 1, max(0, int(xy[1] + dy)))
            levels.append(max(self.background.get_at((x, y))[:3]))
        return levels

    def _is_dark(self, xy: tuple[float, float], radius: int) -> bool:
        return max(self._levels(xy, radius)) < DARK_LEVEL

    def choose_points(self) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Return the flash positions on dark areas and a few on lit parts of the target."""
        w, h = self.size
        radius = render.sim_dot_radius(self.px_per_mm) + 3
        grid = [
            (w * (0.06 + 0.88 * ix / (GRID_COLUMNS - 1)), h * (0.08 + 0.84 * iy / (GRID_ROWS - 1)))
            for iy in range(GRID_ROWS)
            for ix in range(GRID_COLUMNS)
        ]
        dark = spread_points([xy for xy in grid if self._is_dark(xy, radius)], DARK_POINT_COUNT)
        lit: list[tuple[float, float]] = []
        rect = self.layer_rect.clip(pygame.Rect(0, 0, w, h))
        for iy in range(1, 8):
            for ix in range(1, 8):
                x = rect.left + rect.width * ix / 8.0
                y = rect.top + rect.height * iy / 8.0
                if min(self._levels((x, y), radius)) >= 2 * DARK_LEVEL:
                    lit.append((float(x), float(y)))
        if len(lit) > BRIGHT_FLASHES:
            lit = [lit[0], lit[len(lit) // 2]]
        return dark, lit

    def quiet_interval(self, seconds: float) -> None:
        self.stage("quiet interval (nothing drawn)")
        self.gather(keep=False)
        with self.pipeline._lock:  # noqa: SLF001 - same package
            self.pipeline.detector.reset_counters()  # count from here: not the marker pattern
        self.detections.clear()
        start = time.monotonic()
        self.wait(start + seconds)
        found = [dict(d, t=round(d["t"] - start, 3)) for d in self.detections]
        self.detections.clear()
        self.report["quiet"] = {"seconds": round(seconds, 2), "detections": found}

    def flash(self, n: int, item: dict[str, Any]) -> dict[str, Any]:
        screen = self.screen
        p = self.pipeline
        x, y = item["xy"]
        duration = item["duration_ms"] / 1000.0
        radius = render.sim_dot_radius(self.px_per_mm)
        seen_before = len(self.detections)
        render.draw_sim_dot(screen, (x, y), self.px_per_mm)
        self.flip()
        t_on = time.monotonic()
        if self.fake:
            p.fire_screen(x, y, frames=max(1, round(duration * 30)))
        self.wait(t_on + duration)
        patch = pygame.Rect(0, 0, radius * 2 + 4, radius * 2 + 4)
        patch.center = (int(round(x)), int(round(y)))
        screen.blit(self.background, patch, patch)
        self.flip()
        t_off = time.monotonic()
        self.wait(t_off + FLASH_GAP_S)
        if len(self.detections) == seen_before and self.pictures["miss"] < MAX_DEBUG_PICTURES:
            if not item["on_bright"]:
                self.pictures["miss"] += 1
                self.save_picture(f"debug_miss_{self.pictures['miss']}.png", p.debug_frame())
        return {
            "n": n,
            "x": round(x, 1),
            "y": round(y, 1),
            "duration_ms": item["duration_ms"],
            "on_screen_ms": round((t_off - t_on) * 1000.0, 1),
            "on_bright": item["on_bright"],
            "t_on": t_on,
            "t_off": t_off,
        }

    def flashes(self, count: int) -> None:
        self.stage("simulated flashes")
        dark, lit = self.choose_points()
        notes: list[str] = self.report.setdefault("notes", [])
        if not dark:
            notes.append(
                "No dark area was free for a flash: the lit part of the target covers the "
                "screen. Choose a longer simulated range in Settings and run again."
            )
        plan = flash_plan(count, dark, lit)
        if len({item["duration_ms"] for item in plan}) < len(FLASH_DURATIONS_MS):
            notes.append(
                "The time limit was too short to try every flash duration. Use 20 s or more."
            )
        done: list[dict[str, Any]] = []
        self.report["flashes"] = done
        for n, item in enumerate(plan, start=1):
            if self.time_left() < item["duration_ms"] / 1000.0 + FLASH_GAP_S:
                notes.append(f"Stopped after {n - 1} of {len(plan)} flashes: out of time.")
                break
            done.append(self.flash(n, item))
        self.wait(time.monotonic() + max(0.0, min(FINAL_WAIT_S, self.time_left())))

    def motion_stages(self, budget_s: float) -> None:
        """The moving and jump stages (see :mod:`dryfire.ui.selftest_motion`)."""
        screen = self.screen
        u = theme.unit(self.size[1])
        screen.fill(theme.COLOUR_BLACK)
        theme.text(
            screen, "Self-test running. It ends by itself. Esc stops it.",
            (u, self.size[1] - u // 2), int(u * 0.7), theme.COLOUR_HUD, "bottomleft",
        )  # fmt: skip
        self.base = screen.copy()
        self.report.setdefault("notes", [])
        self.defer_pictures = True
        try:
            selftest_motion.MotionStages(self).run(budget_s)
        finally:
            self.controller = None  # nothing after this is scored
            self.defer_pictures = False
            self.write_waiting_pictures()

    def finish(self) -> None:
        self.stage("writing the results")
        p = self.pipeline
        report = self.report
        flashes = report.get("flashes", [])
        stray = match_flashes(flashes, self.basic_detections, self.px_per_mm)
        start = flashes[0]["t_on"] if flashes else 0.0
        report["stray_detections"] = [dict(d, t=round(d["t"] - start, 3)) for d in stray]
        for flash in flashes:  # times relative to the first flash read better than raw clocks
            flash["t_on"] = round(flash["t_on"] - start, 3)
            flash["t_off"] = round(flash["t_off"] - start, 3)
        snapshot = p.snapshot()
        report["camera"]["fps"] = snapshot["fps"]
        report["camera"]["frames"] = snapshot["frames"]
        if p.command_error:
            report["camera"]["problem"] = p.command_error
        snapshot.pop("candidates", None)
        report["detector"] = snapshot
        basic = self.basic_controller
        if basic is not None and basic.session_id is not None:
            basic.end()
            rows = self.store.get_session(basic.session_id).summary.shots
            report["history"] = {"temporary": True, "rows": rows}
            if report.get("motion"):
                report["history"]["motion_rows"] = report["motion"].get("history_rows", 0)
        every = list(flashes)
        for run in (report.get("motion") or {}).get("moving", []):
            every += run.get("flashes", [])
        every += ((report.get("motion") or {}).get("jump") or {}).get("flashes", [])
        used_ms = (
            FAKE_CAMERA_DELAY_S * 1000.0 if self.fake else float(self.settings.motion_delay_ms)
        )
        report["scoring_delay"] = selftest_motion.delay_summary(
            [f for f in every if not f["on_bright"]],
            self.settings.motion_delay_ms,
            used_ms,
            self.fake,
        )
        report["sim_flash_note"] = SIM_FLASH_NOTE
        if self.fake:
            report.setdefault("notes", []).append(
                "Fake camera: its flashes add light the way a laser does, so the result on "
                "lit areas says nothing about what the real camera sees of the monitor."
            )
        summarise(report)

    def run(self) -> None:
        self.store: HistoryStore | None = None
        with tempfile.TemporaryDirectory(prefix="dryfire-selftest-") as self.tmp_dir:
            try:
                self.open_screen()
                self.open_camera()
                self.calibrate()
                self.show_training_picture()
                left = self.time_left()
                budget = selftest_motion.motion_budget(left, self.stages)
                if self.stages != selftest_motion.STAGES_MOTION:
                    quiet, count = plan_run(left - budget)
                    self.quiet_interval(quiet)
                    self.flashes(count)
                self.gather()
                self.basic_detections = list(self.detections)
                self.detections.clear()
                self.basic_controller = self.controller
                if budget > 0.0:
                    self.motion_stages(min(budget, self.time_left()))
                elif self.stages == selftest_motion.STAGES_ALL:
                    self.report.setdefault("notes", []).append(selftest_motion.TOO_SHORT_NOTE)
                self.finish()
            finally:
                if self.pipeline is not None:
                    self.pipeline.stop()
                if self.store is not None:
                    self.store.close()


def run_selftest(
    seconds: float,
    out: Path,
    *,
    display: int | None = None,
    fake: bool = False,
    windowed: bool = False,
    watchdog: bool = True,
    stages: str = selftest_motion.STAGES_ALL,
) -> int:
    """Run the self-test and write its files to ``out``.

    Returns 0 when the run completed (read the verdict for how well detection
    did), 1 when it could not run (camera, calibration, display); the watchdog
    ends the process with 3 if the time limit passes.
    """
    out = Path(out)
    seconds = max(5.0, float(seconds))
    report: dict[str, Any] = {
        "tool": "dryfire --selftest",
        "started": _now_iso(),
        "finished": None,
        "stage": "starting",
        "seconds_limit": seconds,
        "fake_camera": bool(fake),
        "error": None,
    }
    if stages not in selftest_motion.STAGE_CHOICES:
        stages = selftest_motion.STAGES_ALL
    if stages != selftest_motion.STAGES_ALL:
        report["stages"] = stages
    write_report(out, report)
    timer = _start_watchdog(out, report, seconds) if watchdog else None
    code = EXIT_OK
    try:
        _SelfTest(seconds, out, report, display, fake, windowed, stages).run()
    except SelfTestError as exc:
        report["error"] = str(exc)
        code = EXIT_FAILED
    except Exception as exc:  # noqa: BLE001 - everything goes into the result files
        report["error"] = f"The self-test crashed: {exc}"
        report["traceback"] = traceback.format_exc()
        code = EXIT_FAILED
    finally:
        try:
            pygame.quit()
        except Exception:  # noqa: BLE001 - closing must not hide the result
            pass
        if timer is not None:
            timer.cancel()
        report["finished"] = _now_iso()
        if code == EXIT_OK:
            report["stage"] = "done"
        write_report(out, report)
    print(f"selftest: {report.get('error') or report.get('verdict')}", flush=True)
    print(f"selftest: results in {out}", flush=True)
    return code
