"""The self-test's stages for a moving and a jumping target.

They prove, unattended and on the real chain (screen, camera, detection,
calibration, session scoring), that a shot at a target that moves or jumps is
scored against where the target was at the moment of the flash:

* **Moving**: the target sweeps side to side at each speed. First a while with
  no flash (anything detected then is a false shot, and the detector must not
  see a "whole-screen change"). Then simulated flashes at known offsets from
  the target's centre, on dark areas beside the target (and on its black
  centre when that is dark enough). For each flash the report says where it
  was scored relative to the target against where it was drawn relative to the
  target: the error in mm with the delay correction, and what it would have
  been without it.
* **Jump**: a flash at the target makes it jump (the session's own rule). One
  flash is drawn about two camera frames after a jump, at the new spot, and one
  just before the next jump, at the old spot. Each must be scored against the
  spot it was fired at.
* **Measured scoring delay**: for every detected flash, the camera's time stamp
  minus the time the dot was drawn. Its median is what ``Settings.motion_delay_ms``
  should be.

The pure parts (planning, sums, wording) are functions; the drawing is
:class:`TargetStage`, which paints the target the way the training screen does.
This module does not import ``selftest``: the running self-test is handed in.
"""

from __future__ import annotations

import copy
import math
import statistics
import time
from collections.abc import Callable, Sequence
from typing import Any

import pygame

from dryfire import motion
from dryfire.history_view import speed_text
from dryfire.targets import get_target
from dryfire.ui import exposure, pacing, render, theme
from dryfire.ui.session import (
    FAKE_CAMERA_DELAY_S,
    MODE_CAMERA,
    TRAINING_JUMP,
    TRAINING_MOVING,
    SessionController,
    jump_target_text,
)

STAGES_ALL = "all"
STAGES_BASIC = "basic"
STAGES_MOTION = "motion"
STAGE_CHOICES = (STAGES_ALL, STAGES_BASIC, STAGES_MOTION)

GAP_S = 0.75  # dark time after a flash; the same as selftest.FLASH_GAP_S
FINAL_WAIT_S = 0.6  # after the last flash of a run, for its detection to arrive
FLASH_COST_S = 0.09 + GAP_S  # a flash of average length and its gap
FLASH_DURATIONS_MS: tuple[int, ...] = (33, 66, 100, 150)
JUMP_FLASH_MS = 66
RUN_MIN_S = 3.4  # shortest useful moving run: a short quiet time and three flashes
RUN_MAX_S = 8.5
JUMP_MIN_S = 3.0
JUMP_MAX_S = 9.0
JUMP_ROUND_S = 2.8  # one round: a flash, the jump, a flash after it, a flash before the next
SETUP_S = 0.5
SETTLE_S = 0.4  # the target stands still this long at the start of a run (not counted)
MOTION_MIN_S = 3 * RUN_MIN_S + JUMP_MIN_S + SETUP_S
MOTION_FULL_S = 5 * RUN_MAX_S + JUMP_MAX_S + SETUP_S
BASIC_MIN_S = 8.0  # what the older stages need at least when both parts run
MOTION_SHARE = 0.55  # of the time left after calibration and exposure, when both parts run
FULL_RUN_SECONDS = 90
"""Time limit to ask for when every stage is to run in full."""

AFTER_JUMP_S = 0.067  # two camera frames at 30 a second
BEFORE_JUMP_S = 0.11  # a 66 ms flash drawn this long before a jump is off when it comes
FRAME_GAP_LIMIT_MS = pacing.LATE_FRAME_MS  # a longer gap between two frames is a visible hitch
DARK_LEVEL = 40
EDGE_PX = 30
SPOT_TOLERANCE_PX = 2.0
DELAY_FAR_MS = 25.0  # the setting is "far" from the measurement beyond this

TOO_SHORT_NOTE = (
    "The time limit was too short for the moving and jump stages, so they were skipped. "
    f"Use --selftest {FULL_RUN_SECONDS} for the whole test, or --stages motion for those "
    "stages alone (30 s or more)."
)


# --------------------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------------------


def motion_budget(left_s: float, stages: str) -> float:
    """Return how many of the ``left_s`` seconds go to the moving and jump stages.

    "basic": none. "motion": all. "all": a little over half, at most what the
    full plan needs; nothing if the time would not do for both parts.
    """
    if stages == STAGES_BASIC:
        return 0.0
    if stages == STAGES_MOTION:
        return max(0.0, left_s)
    if left_s < BASIC_MIN_S + MOTION_MIN_S:
        return 0.0
    return min(MOTION_FULL_S, max(MOTION_MIN_S, MOTION_SHARE * left_s))


def plan_motion(budget_s: float) -> dict[str, Any]:
    """Split the budget: how many moving runs, how long each, and how many jump rounds.

    Five runs when there is time (three speeds with the chosen target, two with
    the other one), else three, else as many as fit.
    """
    jump_s = min(JUMP_MAX_S, max(JUMP_MIN_S, 0.22 * budget_s))
    moving_s = budget_s - jump_s - SETUP_S
    if moving_s < RUN_MIN_S:  # very short: no jump stage, whatever fits of the moving one
        jump_s = 0.0
        moving_s = budget_s - SETUP_S
    runs = 5 if moving_s >= 5 * 4.0 else min(3, int(moving_s // RUN_MIN_S))
    run_s = min(RUN_MAX_S, moving_s / runs) if runs else 0.0
    quiet_s = min(2.0, max(0.8, 0.25 * run_s))
    flashes = max(1, min(8, int((run_s - quiet_s - FINAL_WAIT_S) / FLASH_COST_S))) if runs else 0
    speeds = {0: [], 1: ["fast"], 2: ["slow", "fast"]}.get(runs, ["slow", "medium", "fast"])
    return {
        "budget_s": round(budget_s, 1),
        "runs": runs,
        "run_s": round(run_s, 2),
        "quiet_s": round(quiet_s, 2),
        "flashes_per_run": flashes,
        "speeds": speeds,
        "other_target_speeds": ["medium", "fast"] if runs >= 5 else [],
        "jump_s": round(jump_s, 2),
        "jump_rounds": max(1, min(4, int(jump_s / JUMP_ROUND_S))) if jump_s else 0,
    }


# --------------------------------------------------------------------------------------
# Sums
# --------------------------------------------------------------------------------------


def score_flash(flash: dict[str, Any], px_per_mm: float) -> None:
    """Add the scoring figures to a matched flash (in place).

    ``offset_x/y``: where the dot was drawn relative to the target centre in
    the same frame. ``detected_x/y``: where the camera saw it. ``target_x/y``:
    the centre the session scored it against (delay applied). ``plain_x/y``: the
    centre without the delay correction. From these: where it was scored
    relative to the target, and how far that is from where it was drawn.
    """
    if not flash.get("detected") or flash.get("target_x") is None:
        return
    if flash.get("detected_x") is None:
        return
    drawn = (flash["offset_x"], flash["offset_y"])
    seen = (flash["detected_x"], flash["detected_y"])
    spot = (flash["spot_x"], flash["spot_y"])
    used = (flash["target_x"], flash["target_y"])
    scored = (seen[0] - used[0], seen[1] - used[1])
    flash["scored_offset_x"] = round(scored[0], 2)
    flash["scored_offset_y"] = round(scored[1], 2)
    flash["score_error_mm"] = round(math.dist(scored, drawn) / px_per_mm, 2)
    flash["spot_error_mm"] = round(math.dist(used, spot) / px_per_mm, 2)
    if flash.get("stage") == "jump":  # a spot is a place the target stands still at
        flash["right_spot"] = math.dist(used, spot) <= SPOT_TOLERANCE_PX
    if flash.get("plain_x") is not None:
        plain = (flash["plain_x"], flash["plain_y"])
        unscored = (seen[0] - plain[0], seen[1] - plain[1])
        flash["score_error_plain_mm"] = round(math.dist(unscored, drawn) / px_per_mm, 2)
        flash["spot_error_plain_mm"] = round(math.dist(plain, spot) / px_per_mm, 2)


def _spread(values: Sequence[float]) -> dict[str, Any]:
    values = sorted(values)
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "median": round(statistics.median(values), 2),
        "min": round(values[0], 2),
        "max": round(values[-1], 2),
    }


def run_summary(flashes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Return the counts and error figures of one run's flashes."""
    seen = [f for f in flashes if f.get("detected")]
    out: dict[str, Any] = {
        "drawn": len(flashes),
        "detected": len(seen),
        "double_counts": sum(f.get("double_counts", 0) for f in flashes),
        "wrong_spot": sum(1 for f in seen if f.get("right_spot") is False),
    }
    for name in ("score_error_mm", "score_error_plain_mm", "error_mm"):
        values = [f[name] for f in seen if name in f]
        if values:
            out[name] = _spread(values)
    return out


def delay_summary(
    flashes: Sequence[dict[str, Any]], setting_ms: float, used_ms: float, fake: bool
) -> dict[str, Any]:
    """Return the measured scoring delay: detection time minus the time the dot was drawn.

    Over all detected flashes, and by flash length. ``setting_ms`` is
    ``Settings.motion_delay_ms``; ``used_ms`` is what the session scored with
    in this run (the fake camera has its own).
    """
    seen = [f for f in flashes if f.get("detected") and "seen_after_ms" in f]
    out: dict[str, Any] = {
        "setting_ms": round(float(setting_ms), 1),
        "used_ms": round(float(used_ms), 1),
        "fake_camera": bool(fake),
        "all": _spread([f["seen_after_ms"] for f in seen]),
        "by_duration_ms": {
            str(ms): _spread([f["seen_after_ms"] for f in seen if f["duration_ms"] == ms])
            for ms in sorted({f["duration_ms"] for f in seen})
        },
    }
    if seen:
        median = out["all"]["median"]
        out["measured_ms"] = median
        out["setting_minus_measured_ms"] = round(float(setting_ms) - median, 1)
    return out


def delay_lines(delay: dict[str, Any]) -> list[str]:
    """Return the measured scoring delay in plain words."""
    if not delay.get("all", {}).get("count"):
        return ["Measured scoring delay: no flash was detected, so there is nothing to measure."]
    a = delay["all"]
    lines = [
        f"Measured scoring delay (from the dot being drawn to the camera's time stamp of it): "
        f"median {a['median']:.0f} ms, from {a['min']:.0f} to {a['max']:.0f} ms, over "
        f"{a['count']} flashes."
    ]
    for ms, group in delay["by_duration_ms"].items():
        lines.append(
            f"  {ms:>3} ms flashes: median {group['median']:.0f} ms, from {group['min']:.0f} to "
            f"{group['max']:.0f} ms ({group['count']})"
        )
    setting, diff = delay["setting_ms"], delay["setting_minus_measured_ms"]
    if delay["fake_camera"]:
        lines.append(
            f"Fake camera: its own delay ({delay['used_ms']:.0f} ms) was used for scoring, not "
            f"the setting ({setting:.0f} ms). These figures say nothing about the real camera."
        )
    elif abs(diff) < 5.0:
        lines.append(
            f"Scoring delay in Settings: {setting:.0f} ms. That matches the measurement: "
            "leave it."
        )
    else:
        way = "longer" if diff > 0 else "shorter"
        lines.append(
            f"Scoring delay in Settings: {setting:.0f} ms, which is {abs(diff):.0f} ms {way} "
            f"than measured. Set Settings, Training, Scoring delay to {a['median']:.0f} ms."
        )
    return lines


def motion_problems(report: dict[str, Any]) -> list[str]:
    """Return what the moving and jump stages found wrong, in plain words (empty: all well)."""
    stages = report.get("motion")
    if not stages:
        return []
    problems: list[str] = []
    runs = [r for r in stages.get("moving", []) if not r.get("skipped")]
    false = sum(r["false_detections"] for r in runs)
    changes = sum(r["global_changes"] for r in runs)
    drawn = sum(r["summary"]["drawn"] for r in runs)
    seen = sum(r["summary"]["detected"] for r in runs)
    doubles = sum(r["summary"]["double_counts"] for r in runs)
    if stages.get("moving") is not None and not runs:
        problems.append("the moving stage could not run")
    if false:
        problems.append(f"{false} false detections while the target moved")
    if changes:
        problems.append(f"the moving target was taken for a whole-screen change {changes} times")
    if drawn - seen:
        problems.append(f"{drawn - seen} of {drawn} flashes beside the moving target not detected")
    if doubles:
        problems.append(f"{doubles} double counts with the moving target")
    jump = stages.get("jump")
    if jump and not jump.get("skipped"):
        s = jump["summary"]
        if jump["false_detections"]:
            problems.append(f"{jump['false_detections']} false detections in the jump stage")
        if jump["global_changes"]:
            problems.append(
                f"a jump was taken for a whole-screen change {jump['global_changes']} times"
            )
        if s["drawn"] - s["detected"]:
            problems.append(
                f"{s['drawn'] - s['detected']} of {s['drawn']} flashes around a jump not detected"
            )
        if s["wrong_spot"]:
            problems.append(f"{s['wrong_spot']} flashes scored against the wrong spot")
        if not s["drawn"]:
            problems.append("the jump stage drew no flash")
    delay = report.get("scoring_delay", {})
    diff = delay.get("setting_minus_measured_ms")
    if diff is not None and not delay.get("fake_camera") and abs(diff) > DELAY_FAR_MS:
        problems.append(
            f"the scoring delay in Settings ({delay['setting_ms']:.0f} ms) is far from the "
            f"measured {delay['measured_ms']:.0f} ms"
        )
    return problems


def motion_pass_text(report: dict[str, Any]) -> str:
    """Return one sentence for the verdict when the moving and jump stages found nothing wrong."""
    stages = report.get("motion") or {}
    runs = [r for r in stages.get("moving", []) if not r.get("skipped")]
    drawn = sum(r["summary"]["drawn"] for r in runs)
    worst = [r["summary"]["score_error_mm"]["max"] for r in runs if "score_error_mm" in (
        r["summary"]
    )]  # fmt: skip
    text = f"Moving target: all {drawn} flashes detected, no false detections"
    if worst:
        text += f", worst scoring error {max(worst):.1f} mm"
    jump = stages.get("jump")
    if jump and not jump.get("skipped"):
        text += (
            f". Jump: all {jump['summary']['drawn']} flashes scored against the right spot, "
            f"{jump['jumps']} jumps, none taken for a shot"
        )
    return text + "."


# --------------------------------------------------------------------------------------
# Wording of the result file
# --------------------------------------------------------------------------------------


def _mm(group: dict[str, Any] | None) -> str:
    if not group or not group.get("count"):
        return "-"
    return f"{group['median']:.1f} / {group['max']:.1f} mm"


def _gaps(frames: dict[str, Any]) -> str:
    return pacing.figures_text(frames)


def jump_target_lines(jump: dict[str, Any]) -> list[str]:
    """Return what the jump stage shot at and how the camera saw it, in plain words."""
    seen = jump.get("target_seen")
    if not seen:
        return []
    lines = [
        f"  Target: {jump.get('target_name', jump.get('target', '?'))} (Settings, Jump "
        f"target: {seen['jump_target']})."
    ]
    size = (
        f"  Its size: {seen['width_mm_glass']:.0f} mm across on the glass "
        f"({seen['width_px']:.0f} screen px)"
    )
    if seen.get("width_cam_px") is not None:
        size += f", about {seen['width_cam_px']:.0f} px across in the camera picture"
    lines.append(size + ".")
    reading = seen.get("brightness")
    if reading is None:
        lines.append("  Brightness the camera saw on it: not measured (no camera picture).")
    elif seen.get("measured_on_target"):
        text = (
            f"  Brightness the camera saw on it (0 to 255, aim {exposure.BRIGHT_AIM_LOW} to "
            f"{exposure.BRIGHT_AIM_HIGH}): {reading:.0f}, measured on the target itself "
            f"({seen['region_cam_px']} camera pixels)"
        )
        if seen.get("dimming_steps"):
            text += (
                f"; first {seen['brightness_before']:.0f}, so it was drawn darker "
                f"({seen['level_used']:.2f}, {seen['dimming_steps']} steps)"
            )
        lines.append(text + ".")
        if seen.get("too_bright"):
            lines.append(f"  WARNING: {exposure.BRIGHT_WARNING}.")
    else:
        lines.append(
            f"  Brightness NOT measured on the target: "
            f"{exposure.fallback_text(seen.get('region_cam_px'))}. The whole screen read "
            f"{reading:.0f}."
        )
    return lines


def motion_lines(report: dict[str, Any]) -> list[str]:
    """Return the moving and jump stages for ``selftest.txt``, in plain words."""
    stages = report.get("motion")
    if not stages:
        return []
    ppm = report.get("display", {}).get("px_per_mm", 1.0) or 1.0
    lines = ["", "MOVING TARGET (side to side), simulated flashes at known places beside it"]
    lines.append(
        f"Scoring delay used: {stages['scoring_delay_ms_used']:.0f} ms. \"Scoring error\" is "
        "where a flash was scored relative to the target against where it was drawn relative "
        "to the target (median / worst). \"Without\" is the same with no delay correction."
    )
    for run in stages.get("moving", []):
        head = f"  {run['target_name']}, {run['speed']} ({speed_text(run['speed_mm_s'])})"
        if run.get("skipped"):
            lines.append(f"{head}: skipped: {run['skipped']}")
            continue
        if "summary" not in run:
            lines.append(f"{head}: not finished")
            continue
        s = run["summary"]
        lines.append(
            f"{head}: {run['quiet_s']:.1f} s with no flash: {run['false_quiet']} false "
            f"detections, {run['global_changes']} whole-screen changes. Flashes: "
            f"{s['detected']} of {s['drawn']} detected, scoring error "
            f"{_mm(s.get('score_error_mm'))}, without the correction "
            f"{_mm(s.get('score_error_plain_mm'))}."
        )
        if run["stray"]:
            lines.append(f"      {run['stray']} detections that belong to no flash.")
        lines.append(f"      Time between frames: {_gaps(run['frames'])}.")
    jump = stages.get("jump")
    if jump:
        lines.append("")
        lines.append("JUMP (the target jumps after a shot; flashes just after and just before)")
        if jump.get("skipped"):
            lines.append(f"  Skipped: {jump['skipped']}")
        elif "summary" not in jump:
            lines.extend(jump_target_lines(jump))
            lines.append("  Not finished.")
        else:
            lines.extend(jump_target_lines(jump))
            s = jump["summary"]
            lines.append(
                f"  {jump['jumps']} jumps. Flashes: {s['detected']} of {s['drawn']} detected, "
                f"{s['detected'] - s['wrong_spot']} scored against the right spot, "
                f"{s['wrong_spot']} against the wrong one. False detections: "
                f"{jump['false_detections']}. Whole-screen changes: {jump['global_changes']}."
            )
            lines.append(f"  Time between frames: {_gaps(jump['frames'])}.")
    every = [f for run in stages.get("moving", []) for f in run.get("flashes", [])]
    every += (jump or {}).get("flashes", [])
    if every:
        lines.append("")
        lines.append(
            "Each flash of these stages (offsets from the target centre, mm; x right, y down):"
        )
        lines.append(
            "  stage   speed    where     ms  result      seen after  drawn at        "
            "scored at       error  without"
        )
        for f in every:
            drawn = f"({f['offset_x'] / ppm:+.1f},{f['offset_y'] / ppm:+.1f})"
            if not f.get("detected"):
                result, rest = "NOT detected", f"            {drawn:<15}"
            else:
                result = "detected"
                scored = error = plain = "-"
                if "scored_offset_x" in f:
                    sx, sy = f["scored_offset_x"] / ppm, f["scored_offset_y"] / ppm
                    scored = f"({sx:+.1f},{sy:+.1f})"
                    error = f"{f['score_error_mm']:.1f}"
                if "score_error_plain_mm" in f:
                    plain = f"{f['score_error_plain_mm']:.1f}"
                rest = (
                    f"{f.get('seen_after_ms', 0):>7.0f} ms  {drawn:<15} {scored:<15} "
                    f"{error:>5}  {plain:>5}"
                )
                if f.get("right_spot") is False:
                    rest += "  WRONG SPOT"
                if f.get("double_counts"):
                    rest += f"  {f['double_counts']} DOUBLE COUNT"
            lines.append(
                f"  {f['stage']:<7} {f['speed']:<8} {f['kind']:<8} {f['duration_ms']:>3}  "
                f"{result:<12}{rest}"
            )
    for note in stages.get("notes", []):
        lines.append(note)
    return lines


# --------------------------------------------------------------------------------------
# Drawing a target that moves or jumps, with flashes
# --------------------------------------------------------------------------------------


class TargetStage:
    """Draws a moving or jumping target frame by frame, the way the training screen does.

    Each :meth:`step` is one frame: gather detections, draw the target where the
    session controller puts it (only the changed rectangles are repainted), flip,
    and tell the controller where the target was drawn and when. A flash asked
    for with :meth:`ask` appears with the next frame it can be placed in; its
    time is the time of that flip.
    """

    def __init__(
        self, test: Any, controller: SessionController, layer: pygame.Surface, stage: str
    ) -> None:
        self.test = test
        self.c = controller
        self.layer = layer
        self.stage = stage
        size = layer.get_size()
        self.offset = (-size[0] / 2.0, -size[1] / 2.0)  # the layer is centred on the target
        self.screen: pygame.Surface = test.screen
        self.base: pygame.Surface = test.base
        self.rects: list[pygame.Rect] | None = None
        self.pos: tuple[int, int] | None = None
        self.centre: tuple[float, float] = controller.centre  # as drawn in the last frame
        self.direction = 0  # +1 moving right, -1 left, 0 still
        self.flip_t = 0.0
        self.gaps: list[float] = []
        self.dot: tuple[float, float] | None = None
        self.dot_until = 0.0
        self.live: dict[str, Any] | None = None  # the flash on screen now
        self.request: dict[str, Any] | None = None
        self.flashes: list[dict[str, Any]] = []
        self.not_placed = 0
        self.jumps_seen = controller.jumps
        self.last_jump_t: float | None = None
        self.parts: list[dict[str, float]] = []  # for each gap: where its time went
        self.waited = 0.0
        self.pacer = pacing.pacer_for(getattr(test, "display_info", None))
        self.dot_radius = render.sim_dot_radius(test.px_per_mm)
        if test.fake:
            p = test.pipeline
            p.show_on_fake_screen(render.field_bgr(test.size, 0.0))
            p.show_target_on_fake_screen(render.layer_bgr(layer), size)

    def set_layer(self, layer: pygame.Surface) -> None:
        """Swap the target's picture for one of the same size (a dimmer one); the next frame
        draws it."""
        self.layer = layer
        self.pos = None  # paint the target again although it has not moved
        if self.test.fake:
            self.test.pipeline.show_target_on_fake_screen(render.layer_bgr(layer), layer.get_size())

    # ---- flashes

    @property
    def busy(self) -> bool:
        """True while a flash is asked for or on the screen."""
        return self.dot is not None or self.request is not None

    def ask(
        self,
        kinds: Sequence[str],
        duration_ms: int,
        speed: str,
        phase: str = "",
        wait_s: float = 1.5,
    ) -> None:
        """Ask for a flash at the first of ``kinds`` that can be placed (see :meth:`place`)."""
        self.request = {
            "kinds": list(kinds),
            "duration_ms": int(duration_ms),
            "speed": speed,
            "phase": phase,
            "give_up": time.monotonic() + wait_s,
        }

    def _dark(self, xy: tuple[float, float]) -> bool:
        """True if the screen without the target is dark at ``xy`` and around it."""
        w, h = self.screen.get_size()
        r = self.dot_radius + 3
        if not (EDGE_PX <= xy[0] <= w - EDGE_PX and EDGE_PX <= xy[1] <= h - EDGE_PX):
            return False
        for dx, dy in ((0, 0), (r, 0), (-r, 0), (0, r), (0, -r)):
            if max(self.base.get_at((int(xy[0] + dx), int(xy[1] + dy)))[:3]) >= DARK_LEVEL:
                return False
        return True

    def _centre_is_dark(self, travel_px: float) -> bool:
        """True if the target is dark around its middle, as far as it travels during a flash."""
        w, h = self.layer.get_size()
        cx, cy = w // 2, h // 2
        reach = int(self.dot_radius + travel_px + 6)
        if reach >= cx - 2:
            return False
        for dx in range(-reach, reach + 1, 3):
            for dy in (-self.dot_radius - 2, 0, self.dot_radius + 2):
                if max(self.layer.get_at((cx + dx, cy + dy))[:3]) >= DARK_LEVEL:
                    return False
        return True

    def place(
        self, kind: str, centre: tuple[float, float], travel_px: float
    ) -> tuple[float, float] | None:
        """Return where a flash of ``kind`` goes with the target at ``centre``, or None.

        "above", "below", "left", "right": just outside the target on that side.
        "behind": just outside the edge the target is moving away from.
        "centre": on the target's middle, if it is dark there.
        """
        w, h = self.layer.get_size()
        gap = self.dot_radius + 12
        cx, cy = centre
        if kind == "centre":
            return (cx, cy) if self._centre_is_dark(travel_px) else None
        if kind == "behind":
            if self.direction == 0:
                return None
            xy = (cx - self.direction * (w / 2.0 + gap), cy)
        else:
            dx, dy = {"above": (0, -1), "below": (0, 1), "left": (-1, 0), "right": (1, 0)}[kind]
            if dx and self.direction and dx == self.direction:
                return None  # the target is about to run over that place
            xy = (cx + dx * (w / 2.0 + gap), cy + dy * (h / 2.0 + gap))
        return xy if self._dark(xy) else None

    # ---- one frame

    def step(self) -> None:
        """Draw and flip one frame, then wait for the next (60 a second)."""
        test, c = self.test, self.c
        began = time.monotonic()
        test.pump_events()
        test.gather()
        now = time.monotonic()
        shown_from = None  # when the picture was handed to the display, if it was
        c.advance(now)
        centre = c.target_centre_at(now)
        pos = (int(round(centre[0] + self.offset[0])), int(round(centre[1] + self.offset[1])))
        drawn = (pos[0] - self.offset[0], pos[1] - self.offset[1])
        if self.pos is not None and pos[0] != self.pos[0]:
            self.direction = 1 if pos[0] > self.pos[0] else -1
        elif self.pos is not None and c.training_mode != TRAINING_MOVING:
            self.direction = 0
        off = self.dot is not None and self.live is not None and now >= self.dot_until
        new: dict[str, Any] | None = None
        if self.dot is None and self.request is not None:
            new = self._start_flash(drawn, now)
        if self.rects is None or pos != self.pos or new is not None or off:
            old = self.rects
            if old is None:
                self.screen.blit(self.base, (0, 0))
            else:
                for rect in old:
                    self.screen.blit(self.base, rect, rect)
            self.screen.blit(self.layer, pos)
            bounds = self.screen.get_rect()
            rects = [self.layer.get_rect(topleft=pos).clip(bounds)]
            if off:
                self.dot = None
            if self.dot is not None:
                render.draw_sim_dot(self.screen, self.dot, test.px_per_mm)
                r = self.dot_radius + 2
                x, y = int(round(self.dot[0])), int(round(self.dot[1]))
                rects.append(pygame.Rect(x - r, y - r, 2 * r, 2 * r).clip(bounds))
            shown_from = time.monotonic()
            if old is None:
                pygame.display.flip()
            else:
                pygame.display.update(old + rects)
            self.rects, self.pos = rects, pos
        t = time.monotonic()
        if self.flip_t:
            gap = t - self.flip_t
            shown_from = t if shown_from is None else shown_from
            parts = {
                "detections and scoring": now - began,
                "drawing": shown_from - now,
                "showing": t - shown_from,
                "waiting for the next frame": self.waited,
            }
            parts["other"] = max(0.0, gap - sum(parts.values()))
            self.gaps.append(gap)
            self.parts.append(parts)
        self.flip_t = t
        self.centre = drawn
        if c.jumps != self.jumps_seen:
            self.jumps_seen = c.jumps
            self.last_jump_t = t
        c.frame_flipped(t, drawn)
        if test.fake:
            test.pipeline.move_target_on_fake_screen(
                pos[0] + self.layer.get_width() / 2.0, pos[1] + self.layer.get_height() / 2.0
            )
        if new is not None:
            new["t_on"] = t
            self.dot_until = t + new["duration_ms"] / 1000.0
            if test.fake:
                frames = max(1, round(new["duration_ms"] / 1000.0 * 30))
                test.pipeline.fire_screen(new["x"], new["y"], frames=frames)
            self.flashes.append(new)
            self.live = new
            self.request = None
        if off and self.live is not None:
            self.live["t_off"] = t
            self.live["on_screen_ms"] = round((t - self.live["t_on"]) * 1000.0, 1)
            self.live = None
        self.waited = self.pacer.wait()

    def _start_flash(self, drawn: tuple[float, float], now: float) -> dict[str, Any] | None:
        request = self.request
        duration = request["duration_ms"] / 1000.0
        px_s = self.c.speed_mm_s * self.test.px_per_mm
        for kind in request["kinds"]:
            xy = self.place(kind, drawn, px_s * duration)
            if xy is None:
                continue
            self.dot = xy
            return {
                "n": len(self.flashes) + 1,
                "stage": self.stage,
                "speed": request["speed"],
                "kind": kind,
                "phase": request["phase"],
                "x": round(xy[0], 1),
                "y": round(xy[1], 1),
                "duration_ms": request["duration_ms"],
                "on_bright": False,
                "offset_x": round(xy[0] - drawn[0], 2),
                "offset_y": round(xy[1] - drawn[1], 2),
                "spot_x": round(drawn[0], 2),
                "spot_y": round(drawn[1], 2),
            }
        if now > request["give_up"]:
            self.not_placed += 1
            self.request = None
        return None

    # ---- running

    def run(self, until: float) -> None:
        """Draw frames until the app clock reaches ``until``."""
        while time.monotonic() < until:
            self.step()

    def run_until(self, done: Callable[[], bool], timeout_s: float) -> bool:
        """Draw frames until ``done()`` is true; False if ``timeout_s`` passed first."""
        give_up = time.monotonic() + timeout_s
        while not done():
            if time.monotonic() > give_up:
                return False
            self.step()
        return True

    def flash_and_wait(
        self, kinds: Sequence[str], duration_ms: int, speed: str, phase: str = ""
    ) -> dict[str, Any] | None:
        """Draw one flash and keep going until it is off; return its record (None: no room)."""
        count = len(self.flashes)
        self.ask(kinds, duration_ms, speed, phase)
        self.run_until(lambda: not self.busy, 3.0)
        return self.flashes[-1] if len(self.flashes) > count else None

    def frame_figures(self) -> dict[str, Any]:
        """Return the time between frames: how smooth the motion was on this screen."""
        return pacing.frame_figures(self.gaps, self.parts)

    def close(self) -> None:
        """Finish a flash that is still on, and tidy the times."""
        for flash in self.flashes:
            if "t_off" not in flash:
                flash["t_off"] = flash["t_on"] + flash["duration_ms"] / 1000.0
                flash["on_screen_ms"] = float(flash["duration_ms"])


# --------------------------------------------------------------------------------------
# The stages
# --------------------------------------------------------------------------------------


class MotionStages:
    """Runs the moving and jump stages of a self-test and fills ``report["motion"]``.

    ``test`` is the running self-test: its screen, pipeline, settings, display
    profile, temporary history store, ``gather``, ``detections``, ``match``,
    ``save_picture``, ``stage`` and ``time_left`` are used.
    """

    def __init__(self, test: Any) -> None:
        self.test = test
        self.delay_s = (
            FAKE_CAMERA_DELAY_S if test.fake else max(0.0, test.settings.motion_delay_ms / 1000.0)
        )
        self.out: dict[str, Any] = {
            "scoring_delay_ms_used": round(self.delay_s * 1000.0, 1),
            "moving": [],
            "jump": None,
            "notes": [],
        }
        self.rows = 0
        self.pictures: set[str] = set()

    # ---- helpers

    def _controller(self, mode: str, target_id: str, speed: str) -> SessionController:
        test = self.test
        settings = copy.copy(test.settings)  # the real settings are only read
        settings.training_mode = mode
        settings.motion_pattern = "sweep"
        settings.motion_speed = speed
        settings.jump_after_hits = 0
        settings.target_id = target_id
        c = SessionController(
            settings, test.profile, test.size, test.store, mode=MODE_CAMERA, test_camera=True,
            training_mode=mode, scoring_delay_s=self.delay_s,
        )  # fmt: skip
        c.start()
        return c

    def _layer(self, c: SessionController) -> pygame.Surface:
        # Drawn about the middle of a surface of its own: never cut off by the screen edge.
        w, h = int(c.target_px[0]) + 8, int(c.target_px[1]) + 8
        layer, _pos = render.target_layer(
            c.target, (w / 2.0, h / 2.0), c.scale, self.test.brightness_used, (w, h)
        )
        return layer

    def _measure_target(self, c: SessionController, stage: TargetStage) -> dict[str, Any]:
        """Measure how the camera sees the jump stage's target where it stands; dim it if needed.

        The exposure was locked, and the brightness chosen, on the target of the
        still part. The jump target may be another one (the small circle), so it
        is measured by itself here, inside its own rectangle, and drawn darker
        while the camera sees it over the limit: what a Jump session does at its
        start. If it is too small in the camera picture to be measured alone,
        that is said, and nothing is changed.
        """
        test = self.test
        p = test.pipeline
        wait_s = exposure.FAST_MEASURE_WAIT_S if test.fake else exposure.MEASURE_WAIT_S
        level = float(test.brightness_used)
        size = stage.layer.get_size()
        seen: dict[str, Any] = {
            "jump_target": jump_target_text(test.settings),
            "width_mm_glass": round(c.target_px[0] / test.px_per_mm, 1),
            "height_mm_glass": round(c.target_px[1] / test.px_per_mm, 1),
            "width_px": round(c.target_px[0], 1),
            "height_px": round(c.target_px[1], 1),
            "width_cam_px": None,
            "level_asked": round(level, 2),
        }
        cx, cy = stage.centre
        calibration = getattr(p, "calibration", None)
        if calibration is not None:
            left = calibration.screen_to_cam(cx - c.target_px[0] / 2.0, cy)
            right = calibration.screen_to_cam(cx + c.target_px[0] / 2.0, cy)
            seen["width_cam_px"] = round(math.dist(left, right), 1)
        steps = 0
        before: float | None = None
        while True:
            region = (cx - size[0] / 2.0, cy - size[1] / 2.0, float(size[0]), float(size[1]))
            reading = p.measure_brightness_in(region)
            if before is None:
                before = reading.value
            over = reading.value is not None and reading.value > exposure.BRIGHT_AIM_HIGH
            can_dim = (
                over
                and reading.on_region
                and level > exposure.BRIGHTNESS_FLOOR + 1e-9
                and steps < exposure.MAX_STEPS
                and test.time_left() > JUMP_MIN_S + wait_s
            )
            if not can_dim:
                break
            level = exposure.next_brightness(level, reading.value)
            steps += 1
            layer, _pos = render.target_layer(
                c.target, (size[0] / 2.0, size[1] / 2.0), c.scale, level, size
            )
            stage.set_layer(layer)
            stage.run(time.monotonic() + wait_s + SETTLE_S)  # shown, seen, learnt again
        seen.update(
            {
                "brightness_before": None if before is None else round(before, 1),
                "brightness": None if reading.value is None else round(reading.value, 1),
                "region_cam_px": reading.region_px,
                "measured_on_target": bool(reading.on_region),
                "level_used": round(level, 2),
                "dimming_steps": steps,
                "too_bright": bool(over and reading.on_region),
            }
        )
        return seen

    def _counters(self) -> dict[str, int]:
        counters = self.test.pipeline.snapshot()["counters"]
        return {"global_changes": counters["global_changes"], "candidates": counters["candidates"]}

    def _take(self) -> list[dict[str, Any]]:
        """Return the detections gathered so far and start a new list."""
        test = self.test
        test.gather()
        found = list(test.detections)
        test.detections.clear()
        return found

    def _finish(self, c: SessionController, stage: TargetStage) -> None:
        stage.close()
        c.end()
        write = getattr(self.test, "write_waiting_pictures", None)
        if write is not None:  # put aside while the frames were timed
            write()
        if c.session_id is not None:
            self.rows += self.test.store.get_session(c.session_id).summary.shots

    def _relative(self, flashes: list[dict[str, Any]], start: float) -> None:
        for flash in flashes:
            flash["t_on"] = round(flash["t_on"] - start, 3)
            flash["t_off"] = round(flash["t_off"] - start, 3)

    # ---- moving

    def moving_run(
        self, target_id: str, speed: str, run_s: float, quiet_s: float, count: int
    ) -> None:
        """One sweep at one speed: a while with no flash, then ``count`` flashes."""
        test = self.test
        c = self._controller(TRAINING_MOVING, target_id, speed)
        entry: dict[str, Any] = {
            "target": c.target.id,
            "target_name": c.target.name,
            "speed": speed,
            "speed_mm_s": motion.speed_mm_s(speed),
        }
        self.out["moving"].append(entry)
        if c.motion_note:
            entry["skipped"] = f"{c.motion_note} (choose a longer simulated range in Settings)"
            c.end()
            return
        test.stage(f"moving target: {c.target.name}, {speed}")
        test.controller = c
        stage = TargetStage(test, c, self._layer(c), "moving")
        stage.run(time.monotonic() + SETTLE_S)  # still: the detector learns the new picture
        self._take()  # nothing before this run counts
        before = self._counters()
        start = time.monotonic()
        c.resume_motion(start)
        stage.run(start + quiet_s / 2.0)
        if c.target.id not in self.pictures:  # one debug picture a target while it moves
            self.pictures.add(c.target.id)
            test.save_picture(f"debug_moving_{c.target.id}.png", test.pipeline.debug_frame())
        stage.run(start + quiet_s)
        quiet = self._take()
        entry["quiet_s"] = round(time.monotonic() - start, 2)
        entry["global_changes"] = self._counters()["global_changes"] - before["global_changes"]
        kinds = ["above", "below", "behind", "centre"]
        end = start + run_s - FINAL_WAIT_S
        for i in range(count):
            duration = FLASH_DURATIONS_MS[i % len(FLASH_DURATIONS_MS)]
            if time.monotonic() + duration / 1000.0 + GAP_S > end or test.time_left() < 1.0:
                break
            order = kinds[i % len(kinds) :] + kinds[: i % len(kinds)]
            flash = stage.flash_and_wait(order, duration, speed)
            if flash is not None:
                stage.run(time.monotonic() + GAP_S)
        stage.run(time.monotonic() + min(FINAL_WAIT_S, max(0.0, test.time_left() - 0.5)))
        self._finish(c, stage)
        after = self._counters()
        found = self._take()
        stray = test.match(stage.flashes, found)
        for flash in stage.flashes:
            score_flash(flash, test.px_per_mm)
        self._relative(stage.flashes, start)
        entry.update(
            {
                "false_quiet": len(quiet),
                "stray": len(stray),
                "false_detections": len(quiet) + len(stray),
                "global_changes": after["global_changes"] - before["global_changes"],
                "candidates": after["candidates"] - before["candidates"],
                "flashes": stage.flashes,
                "not_placed": stage.not_placed,
                "summary": run_summary(stage.flashes),
                "frames": stage.frame_figures(),
            }
        )
        if stage.not_placed:
            self.out["notes"].append(
                f"{c.target.name}, {speed}: {stage.not_placed} flashes found no dark place "
                "beside the target and were left out."
            )

    # ---- jump

    def jump_stage(self, rounds: int, budget_s: float) -> None:
        """Flashes around jumps: one to start each, one just after it, one just before the next."""
        test = self.test
        c = self._controller(TRAINING_JUMP, test.settings.target_id, "medium")
        entry: dict[str, Any] = {"target": c.target.id, "target_name": c.target.name}
        self.out["jump"] = entry
        if c.motion_note:
            entry["skipped"] = f"{c.motion_note} (choose a longer simulated range in Settings)"
            c.end()
            return
        test.stage("jump: flashes just after and just before a jump")
        test.controller = c
        stage = TargetStage(test, c, self._layer(c), "jump")
        stage.run(time.monotonic() + SETTLE_S)
        entry["target_seen"] = seen = self._measure_target(c, stage)
        if not seen["measured_on_target"] and seen["brightness"] is not None:
            self.out["notes"].append(
                f"Jump stage, {c.target.name}: brightness not measured on the target: "
                f"{exposure.fallback_text(seen['region_cam_px'])}."
            )
        if seen["too_bright"]:
            self.out["notes"].append(
                f"Jump stage, {c.target.name}: the camera still sees it too bright "
                f"({seen['brightness']:.0f} of 255 at the lowest target brightness)."
            )
        self._take()
        before = self._counters()
        start = time.monotonic()
        end = start + budget_s - FINAL_WAIT_S
        c.resume_motion(start)
        stage.run(start + 0.3)
        sides = ["above", "below", "left", "right", "centre"]
        saved = False

        def enough(seconds: float) -> bool:
            return time.monotonic() + seconds < end and test.time_left() > seconds + 0.5

        def jumped_since(count: int) -> Callable[[], bool]:
            return lambda: c.jumps > count

        def flash(phase: str, turn: int) -> dict[str, Any] | None:
            order = sides[turn % 4 :] + sides[: turn % 4]
            return stage.flash_and_wait(order, JUMP_FLASH_MS, "jump", phase)

        for turn in range(rounds):
            if not enough(JUMP_ROUND_S - 0.6):
                break
            # 1. A flash at the target: the session's rule sends it off after the hold time.
            if c.jump_due is None:
                if flash("start", turn) is None:
                    break
                if not stage.run_until(lambda: c.jump_due is not None, 1.0):
                    self.out["notes"].append(
                        "Jump stage: a flash at the target was not detected, so it did not jump."
                    )
                    stage.run(time.monotonic() + GAP_S)
                    continue
            if not stage.run_until(jumped_since(c.jumps), motion.JUMP_RESULT_HOLD_S + 1.0):
                break
            # 2. About two camera frames after the jump: a flash at the NEW spot.
            stage.run((stage.last_jump_t or time.monotonic()) + AFTER_JUMP_S)
            if not saved:
                saved = True
                test.save_picture("debug_jump.png", test.pipeline.debug_frame())
            if flash("after", turn + 1) is None:
                break
            if not stage.run_until(lambda: c.jump_due is not None, 1.0):
                stage.run(time.monotonic() + GAP_S)
                continue
            # 3. Just before the next jump: a flash at the OLD spot. It is reported after
            #    the jump and must still be scored against the spot it was fired at.
            later = jumped_since(c.jumps)
            stage.run(c.jump_due - BEFORE_JUMP_S)
            flash("before", turn + 2)
            stage.run_until(later, 1.0)
            stage.run(time.monotonic() + GAP_S)
        stage.run(time.monotonic() + min(FINAL_WAIT_S, max(0.0, test.time_left() - 0.5)))
        self._finish(c, stage)
        after = self._counters()
        found = self._take()
        stray = test.match(stage.flashes, found)
        for item in stage.flashes:
            score_flash(item, test.px_per_mm)
        self._relative(stage.flashes, start)
        entry.update(
            {
                "jumps": c.jumps,
                "stray": len(stray),
                "false_detections": len(stray),
                "global_changes": after["global_changes"] - before["global_changes"],
                "candidates": after["candidates"] - before["candidates"],
                "flashes": stage.flashes,
                "summary": run_summary(stage.flashes),
                "frames": stage.frame_figures(),
            }
        )

    # ---- all of it

    def run(self, budget_s: float) -> dict[str, Any]:
        """Run what fits into ``budget_s`` seconds; return the stages' part of the report."""
        test = self.test
        plan = plan_motion(budget_s)
        self.out["plan"] = plan
        test.report["motion"] = self.out
        own = test.settings.target_id
        try:
            own = get_target(own).id
        except (KeyError, ValueError):
            own = "bullseye"
        other = "silhouette" if own != "silhouette" else "bullseye"
        runs = [(own, speed) for speed in plan["speeds"]]
        runs += [(other, speed) for speed in plan["other_target_speeds"]]
        for target_id, speed in runs:
            if test.time_left() < plan["jump_s"] + RUN_MIN_S:
                self.out["notes"].append(
                    f"Out of time before the {speed} run with the {target_id} target."
                )
                break
            self.moving_run(
                target_id, speed, plan["run_s"], plan["quiet_s"], plan["flashes_per_run"]
            )
        if plan["jump_rounds"] and test.time_left() > JUMP_MIN_S:
            self.jump_stage(plan["jump_rounds"], min(plan["jump_s"], test.time_left() - 0.5))
        elif plan["jump_rounds"]:
            self.out["notes"].append("Out of time before the jump stage.")
        self.out["history_rows"] = self.rows
        # Put a plain picture back for whatever follows.
        test.screen.blit(test.base, (0, 0))
        pygame.display.flip()
        if test.fake:
            test.pipeline.show_target_on_fake_screen(None)
        return self.out


__all__ = [
    "FULL_RUN_SECONDS",
    "STAGES_ALL",
    "STAGES_BASIC",
    "STAGES_MOTION",
    "STAGE_CHOICES",
    "TOO_SHORT_NOTE",
    "MotionStages",
    "TargetStage",
    "delay_lines",
    "delay_summary",
    "jump_target_lines",
    "motion_budget",
    "motion_lines",
    "motion_pass_text",
    "motion_problems",
    "plan_motion",
    "run_summary",
    "score_flash",
    "theme",
]
