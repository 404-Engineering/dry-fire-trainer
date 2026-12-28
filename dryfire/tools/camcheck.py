"""Headless camera check, to be run from a terminal that has camera permission.

    python -m dryfire.tools.camcheck --out <dir> [--camera NAME] [--seconds N]
                                     [--calibrate] [--display I] [--lock]

It lists the cameras, opens the named one, measures the real frame size and
frame rate for N seconds, saves a few JPEG frames, and writes ``camcheck.json``
and a plain-text ``camcheck.txt`` into ``<dir>``. With ``--calibrate`` it also
shows the marker pattern full screen for a few seconds, calibrates from what
the camera sees, saves the raw and annotated frames and ``calibration.json``,
and closes the window by itself.

Nobody watches the terminal, so everything goes to the two files: they are
rewritten after every stage, any error is written into them, and a watchdog
ends the program (writing the reason) if it runs past ``--timeout``.
Exit code: 0 all good, 1 something failed, 3 timed out.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dryfire.calibration import (
    CalibrationResult,
    annotate_frame,
    calibrate_frame,
    calibrate_frames,
    draw_markers,
)
from dryfire.camera import (
    BACKENDS,
    Camera,
    CameraControls,
    CameraError,
    list_cameras,
    open_camera,
)
from dryfire.types import Settings

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_TIMEOUT = 3

SETTLE_S = 1.5
"""Time given to the camera's auto exposure after the white pattern appears."""
COLLECT_FRAMES = 8
CALIBRATION_ATTEMPTS = 3

ShowMarkers = Callable[[int], tuple[tuple[int, int], Callable[[], None], Callable[[], None]]]


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    defaults = Settings()
    parser = argparse.ArgumentParser(
        prog="python -m dryfire.tools.camcheck",
        description="Check the webcam (and optionally the screen calibration) without a UI.",
    )
    parser.add_argument("--out", required=True, type=Path, help="folder for the results")
    parser.add_argument(
        "--camera",
        default=defaults.camera_name,
        help=f'camera name, or part of it (default "{defaults.camera_name}")',
    )
    parser.add_argument("--seconds", type=float, default=3.0, help="how long to measure (3)")
    parser.add_argument("--width", type=int, default=defaults.camera_width)
    parser.add_argument("--height", type=int, default=defaults.camera_height)
    parser.add_argument("--fps", type=int, default=defaults.camera_fps)
    parser.add_argument("--backend", choices=BACKENDS, default="avfoundation")
    parser.add_argument(
        "--calibrate", action="store_true", help="show the markers full screen and calibrate"
    )
    parser.add_argument(
        "--display", type=int, default=0, help="which display shows the markers (0)"
    )
    parser.add_argument(
        "--lock",
        action="store_true",
        help="lock exposure and focus after the camera has settled, and report if it worked",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="hard limit in seconds for the whole run (default: seconds + 45, or + 75 "
        "with --calibrate)",
    )
    return parser


# --------------------------------------------------------------------------------------
# Writing the two result files
# --------------------------------------------------------------------------------------


def _summary_text(report: dict[str, Any]) -> str:
    """Turn the report into the plain-text summary."""
    lines = ["Dry-fire trainer camera check", f"Started:  {report.get('started', '')}"]
    if report.get("finished"):
        lines.append(f"Finished: {report['finished']}")
    if report.get("error"):
        status = "FAILED"
    elif report.get("finished"):
        status = "OK"
    else:
        status = f"NOT FINISHED (last stage: {report.get('stage', '?')})"
    lines.append(f"Result:   {status}")
    if report.get("error"):
        lines.append(f"Error:    {report['error']}")
    lines.append("")

    cameras = report.get("cameras")
    if cameras is not None:
        lines.append(f"Cameras found ({len(cameras)}):")
        for cam in cameras:
            index = "-" if cam.get("index") is None else cam["index"]
            lines.append(
                f'  "{cam["name"]}"  id {cam["unique_id"]}  OpenCV index in this run: {index}'
            )
        lines.append("")

    requested = report.get("requested") or {}
    if requested:
        lines.append(
            f'Asked for: "{requested.get("camera")}" at {requested.get("width")}x'
            f'{requested.get("height")}, {requested.get("fps")} fps, '
            f'backend {requested.get("backend")}'
        )
    opened = report.get("opened")
    if opened:
        lines.append(
            f'Opened:    "{opened.get("name")}" (id {opened.get("unique_id")}) giving '
            f'{opened["size"][0]}x{opened["size"][1]}, nominal {opened.get("fps"):.1f} fps'
            + (f', format {opened["format"]}' if opened.get("format") else "")
        )
        for note in opened.get("notes") or []:
            lines.append(f"  note: {note}")
        caps = opened.get("capabilities") or {}
        if caps:
            parts = [f"{k}: {'/'.join(v) if v else 'not settable'}" for k, v in caps.items()]
            lines.append("  controls the camera accepts: " + "; ".join(parts))
        if opened.get("locked"):
            parts = [f"{k}: {v}" for k, v in opened["locked"].items()]
            lines.append("  lock asked for (--lock): " + "; ".join(parts))
        lines.append("")

    measure = report.get("measure")
    if measure:
        lines.append(
            f'Measured over {measure["seconds"]:.1f} s: {measure["frames"]} frames, '
            f'{measure["fps"]:.2f} fps, frame size {measure["size"][0]}x{measure["size"][1]}'
        )
        lines.append(
            f'  time between frames: median {measure["interval_median_ms"]:.1f} ms, '
            f'shortest {measure["interval_min_ms"]:.1f}, longest {measure["interval_max_ms"]:.1f}; '
            f'{measure["long_gaps"]} gaps over 1.5x the median; '
            f'{measure["read_failures"]} failed reads'
        )
        lines.append(f'  mean brightness (0-255): {measure["mean_brightness"]:.0f}')
        lines.append("  frames saved: " + ", ".join(measure.get("saved") or []))
        lines.append("")

    calib = report.get("calibration")
    if calib:
        lines.append(
            f'Calibration on display {calib.get("display")} '
            f'({calib["screen_size"][0]}x{calib["screen_size"][1]} px): '
            + ("OK" if calib.get("ok") else "FAILED")
        )
        lines.append(f'  {calib.get("message")}')
        lines.append(f'  markers seen: {calib.get("markers_seen")} of {calib.get("markers_total")}')
        if calib.get("ok"):
            lines.append(f'  error: {calib["reproj_error_px"]:.2f} screen px (under 3 is good)')
            corners = ", ".join(f"({x:.0f}, {y:.0f})" for x, y in calib["screen_corners_cam"])
            lines.append(f"  screen corners in the camera frame (TL, TR, BR, BL): {corners}")
        if calib.get("single_frame_message"):
            lines.append(f'  one frame alone: {calib["single_frame_message"]}')
        lines.append(f'  attempts: {calib.get("attempts")}')
        lines.append("  files: " + ", ".join(calib.get("saved") or []))
        lines.append("")

    if report.get("traceback"):
        lines.append("Details for an engineer:")
        lines.append(report["traceback"].rstrip())
        lines.append("")
    return "\n".join(lines)


def write_report(out: Path, report: dict[str, Any]) -> None:
    """Write ``camcheck.json`` and ``camcheck.txt``; never raise."""
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / "camcheck.json").write_text(
            json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
        )
        (out / "camcheck.txt").write_text(_summary_text(report), encoding="utf-8")
    except Exception:  # noqa: BLE001 - the report must not be what crashes the run
        traceback.print_exc()


def _stage(out: Path, report: dict[str, Any], name: str) -> None:
    report["stage"] = name
    write_report(out, report)
    print(f"camcheck: {name}", flush=True)


def _start_watchdog(out: Path, report: dict[str, Any], limit_s: float) -> threading.Timer:
    """End the process at the time limit, leaving the reason in the result files."""

    def expire() -> None:
        report["error"] = (
            f"Timed out after {limit_s:.0f} s during: {report.get('stage', '?')}. "
            "The program was stopped."
        )
        report["finished"] = _now_iso()
        write_report(out, report)
        print("camcheck: " + report["error"], flush=True)
        os._exit(EXIT_TIMEOUT)

    timer = threading.Timer(limit_s, expire)
    timer.daemon = True
    timer.start()
    return timer


# --------------------------------------------------------------------------------------
# The stages
# --------------------------------------------------------------------------------------


def _save_jpeg(path: Path, frame: np.ndarray) -> bool:
    return bool(cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]))


def measure(camera: Camera, seconds: float, out: Path) -> dict[str, Any]:
    """Read frames for ``seconds``; return the measured numbers and save three frames."""
    stamps: list[float] = []
    failures = 0
    keep: dict[str, np.ndarray] = {}
    size = tuple(camera.size)
    brightness: list[float] = []
    start = time.monotonic()
    end = start + max(0.2, seconds)
    while time.monotonic() < end:
        ok, frame, t = camera.read()
        if not ok or frame is None:
            failures += 1
            if failures > 50:
                break
            continue
        stamps.append(t)
        size = (int(frame.shape[1]), int(frame.shape[0]))
        if "first" not in keep:
            keep["first"] = frame
        elif "middle" not in keep and time.monotonic() - start >= seconds / 2:
            keep["middle"] = frame
        keep["last"] = frame
        if len(stamps) % 10 == 1:
            brightness.append(float(frame.mean()))
    if len(stamps) < 2:
        raise CameraError(
            f"The camera gave {len(stamps)} frame(s) in {seconds:.1f} s; cannot measure it."
        )
    gaps = np.diff(np.array(stamps)) * 1000.0
    median = float(np.median(gaps))
    saved = []
    for label in ("first", "middle", "last"):
        if label in keep and _save_jpeg(out / f"frame_{label}.jpg", keep[label]):
            saved.append(f"frame_{label}.jpg")
    return {
        "seconds": float(stamps[-1] - stamps[0]),
        "frames": len(stamps),
        "fps": float((len(stamps) - 1) / (stamps[-1] - stamps[0])),
        "size": [size[0], size[1]],
        "interval_median_ms": median,
        "interval_min_ms": float(gaps.min()),
        "interval_max_ms": float(gaps.max()),
        "long_gaps": int((gaps > 1.5 * median).sum()),
        "read_failures": failures,
        "mean_brightness": float(np.mean(brightness)) if brightness else 0.0,
        "saved": saved,
    }


def show_markers_fullscreen(
    display: int,
) -> tuple[tuple[int, int], Callable[[], None], Callable[[], None]]:
    """Open a full-screen window showing the markers.

    Returns ``(screen_size, pump, close)``: call ``pump()`` regularly so macOS
    keeps the window alive, and ``close()`` when done.
    """
    import pygame

    pygame.display.init()
    count = pygame.display.get_num_displays()
    if not 0 <= display < count:
        pygame.display.quit()
        raise CameraError(f"There is no display {display}: this Mac has {count} (numbered from 0).")
    surface = pygame.display.set_mode((0, 0), pygame.FULLSCREEN, display=display)
    pygame.display.set_caption("Dry-fire trainer: calibration markers")
    pygame.mouse.set_visible(False)

    draw_markers(surface)

    def pump() -> None:
        pygame.event.pump()
        pygame.display.flip()

    pump()
    return surface.get_size(), pump, pygame.display.quit


def _read_for(camera: Camera, seconds: float, pump: Callable[[], None]) -> np.ndarray | None:
    """Keep reading (and pumping the window) for ``seconds``; return the last frame."""
    last = None
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        pump()
        ok, frame, _t = camera.read()
        if ok and frame is not None:
            last = frame
    return last


def calibrate(
    camera: Camera,
    out: Path,
    display: int,
    show: ShowMarkers = show_markers_fullscreen,
    settle_s: float | None = None,
) -> dict[str, Any]:
    """Show the markers, calibrate from the camera, save the evidence, close the window."""
    settle_s = SETTLE_S if settle_s is None else settle_s
    screen_size, pump, close = show(display)
    try:
        result: CalibrationResult | None = None
        frames: list[np.ndarray] = []
        attempts = 0
        for attempts in range(1, CALIBRATION_ATTEMPTS + 1):  # noqa: B007 - used after the loop
            _read_for(camera, settle_s, pump)
            frames = []
            misses = 0
            while len(frames) < COLLECT_FRAMES and misses < 20:
                pump()
                ok, frame, _t = camera.read()
                if ok and frame is not None:
                    frames.append(frame)
                else:
                    misses += 1
            if not frames:
                raise CameraError("The camera stopped giving frames during calibration.")
            result = calibrate_frames(frames, screen_size)
            if result.ok:
                break
    finally:
        close()
    assert result is not None
    last = frames[-1]
    single = calibrate_frame(last, screen_size)
    saved = []
    if _save_jpeg(out / "calibration_frame.jpg", last):
        saved.append("calibration_frame.jpg")
    if _save_jpeg(out / "calibration_annotated.jpg", annotate_frame(last, result)):
        saved.append("calibration_annotated.jpg")
    info: dict[str, Any] = {
        "display": display,
        "screen_size": [screen_size[0], screen_size[1]],
        "ok": result.ok,
        "message": result.message,
        "markers_seen": result.markers_seen,
        "markers_total": result.markers_total,
        "markers_seen_ids": sorted(result.corners),
        "attempts": attempts,
        "frames_combined": len(frames),
        "single_frame_message": single.message,
    }
    if result.calibration is not None:
        result.calibration.save(out / "calibration.json")
        saved.append("calibration.json")
        info["reproj_error_px"] = result.calibration.reproj_error_px
        info["markers_used"] = result.calibration.markers_used
        info["screen_corners_cam"] = result.calibration.screen_corners_cam().tolist()
        info["matrix"] = result.calibration.matrix.tolist()
    info["saved"] = saved
    return info


def run(
    argv: Sequence[str] | None = None,
    *,
    open_fn: Callable[..., Camera] = open_camera,
    list_fn: Callable[[], list] = list_cameras,
    show: ShowMarkers = show_markers_fullscreen,
    watchdog: bool = True,
) -> int:
    """Run the check and return the exit code. The keyword arguments are for tests."""
    args = build_parser().parse_args(argv)
    out: Path = args.out.expanduser().resolve()
    report: dict[str, Any] = {
        "tool": "dryfire.tools.camcheck",
        "started": _now_iso(),
        "finished": None,
        "ok": False,
        "error": None,
        "stage": "starting",
        "requested": {
            "camera": args.camera,
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
            "backend": args.backend,
            "seconds": args.seconds,
            "calibrate": args.calibrate,
            "display": args.display,
            "lock": args.lock,
        },
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
    }
    limit = args.timeout
    if limit is None:
        limit = args.seconds + (75.0 if args.calibrate else 45.0)
    timer = _start_watchdog(out, report, limit) if watchdog else None
    camera: Camera | None = None
    try:
        _stage(out, report, "listing cameras")
        report["cameras"] = [
            {
                "name": c.name,
                "unique_id": c.unique_id,
                "index": c.index,
                "model_id": c.model_id,
                "device_type": c.device_type,
            }
            for c in list_fn()
        ]

        _stage(out, report, f'opening "{args.camera}"')
        camera = open_fn(args.camera, args.width, args.height, args.fps, backend=args.backend)
        info = getattr(camera, "info", None)
        opened: dict[str, Any] = {
            "name": getattr(camera, "name", args.camera),
            "unique_id": getattr(info, "unique_id", ""),
            "backend": getattr(camera, "backend", args.backend),
            "size": [int(camera.size[0]), int(camera.size[1])],
            "fps": float(camera.fps),
            "format": getattr(camera, "format_code", ""),
            "notes": list(getattr(camera, "notes", [])),
        }
        capabilities = getattr(camera, "capabilities", None)
        if callable(capabilities):
            opened["capabilities"] = capabilities()
        report["opened"] = opened

        _stage(out, report, f"measuring for {args.seconds:.1f} s")
        report["measure"] = measure(camera, args.seconds, out)

        if args.lock:
            _stage(out, report, "locking exposure and focus")
            set_controls = getattr(camera, "set_controls", None)
            if callable(set_controls):
                opened["locked"] = set_controls(CameraControls(exposure="locked", focus="locked"))

        if args.calibrate:
            _stage(out, report, "showing markers and calibrating")
            report["calibration"] = calibrate(camera, out, args.display, show)
            if not report["calibration"]["ok"]:
                report["error"] = "Calibration failed: " + report["calibration"]["message"]

        report["stage"] = "done"
    except CameraError as exc:
        report["error"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - everything goes into the files
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        if camera is not None:
            try:
                camera.close()
            except Exception:  # noqa: BLE001
                pass
        if timer is not None:
            timer.cancel()
        report["finished"] = _now_iso()
        report["ok"] = report["error"] is None
        write_report(out, report)
    print(f"camcheck: {'OK' if report['ok'] else 'FAILED'}; results in {out}", flush=True)
    if report["error"]:
        print("camcheck: " + report["error"], flush=True)
    return EXIT_OK if report["ok"] else EXIT_FAILED


def main() -> None:
    """Command-line entry point."""
    sys.exit(run())


if __name__ == "__main__":
    main()
