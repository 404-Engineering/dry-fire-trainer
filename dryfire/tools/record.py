"""Record a raw clip from the camera, for tuning the detector offline.

    python -m dryfire.tools.record --out clip1.avi --seconds 20
    python -m dryfire.tools.record --out clip1.avi --seconds 20 --camera "C920"
    python -m dryfire.tools.record --out test.avi --seconds 3 --synth     (no camera needed)

The clip is written without loss (FFV1 in an .avi file) so that a short, faint laser
flash is kept exactly as the camera delivered it. The time stamp of every frame goes
into a side file next to the clip (``clip1.json``). Play it back through the detector
with ``python -m dryfire.tools.replay clip1.avi``.

Use with an unloaded firearm only, with no ammunition in the room.

The camera only works from a program that macOS has allowed to use it (your terminal).
The tool stops by itself after ``--seconds``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CODECS: dict[str, tuple[str, bool]] = {
    # name: (fourcc, lossless)
    "ffv1": ("FFV1", True),
    "mjpg": ("MJPG", False),
}


def side_file(clip: Path) -> Path:
    """Return the path of the time stamp file that belongs to a clip."""
    return clip.with_suffix(".json")


def record_clip(
    camera: Any,
    out: Path,
    seconds: float | None = None,
    max_frames: int | None = None,
    fps: float = 30.0,
    codec: str = "ffv1",
    camera_name: str = "",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Read frames from ``camera`` and write them to ``out`` plus a side file.

    ``camera`` is anything with ``read() -> (ok, frame_bgr, t)``. Recording stops
    after ``seconds`` (by the frames' own time stamps), after ``max_frames``, or
    when the camera fails to deliver 30 times in a row. Returns the summary that is
    also written to the side file. An existing clip is never replaced unless
    ``overwrite`` is set.
    """
    if seconds is None and max_frames is None:
        raise ValueError("give seconds or max_frames, or the recording would never stop")
    if codec not in CODECS:
        raise ValueError(f"codec must be one of {sorted(CODECS)}")
    out = Path(out)
    if out.suffix == "":
        out = out.with_suffix(".avi")
    meta_path = side_file(out)
    if not overwrite and (out.exists() or meta_path.exists()):
        raise FileExistsError(f"{out} (or its side file) already exists; choose another name")
    out.parent.mkdir(parents=True, exist_ok=True)

    fourcc, lossless = CODECS[codec]
    frames_q: queue.Queue[np.ndarray | None] = queue.Queue()
    writer_box: dict[str, Any] = {"writer": None, "error": None, "written": 0}

    def write_loop() -> None:
        # Encoding runs beside the capture loop so that a slow encoder never makes
        # the camera drop frames; the queue holds what is waiting.
        while True:
            frame = frames_q.get()
            if frame is None:
                break
            if writer_box["error"] is not None:
                continue
            try:
                if writer_box["writer"] is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
                    if not writer.isOpened():
                        raise OSError(f"could not open a {codec} video writer for {out}")
                    writer_box["writer"] = writer
                writer_box["writer"].write(frame)
                writer_box["written"] += 1
            except Exception as exc:  # noqa: BLE001 - reported to the caller below
                writer_box["error"] = exc

    thread = threading.Thread(target=write_loop, name="dryfire-record-writer", daemon=True)
    thread.start()

    times: list[float] = []
    size: tuple[int, int] | None = None
    failures = 0
    started_wall = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    try:
        while True:
            if max_frames is not None and len(times) >= max_frames:
                break
            ok, frame, t = camera.read()
            if not ok or frame is None:
                failures += 1
                if failures >= 30:
                    break
                continue
            failures = 0
            if seconds is not None and times and t - times[0] >= seconds:
                break
            if size is None:
                size = (int(frame.shape[1]), int(frame.shape[0]))
            times.append(float(t))
            frames_q.put(frame)
            if writer_box["error"] is not None:
                break
    finally:
        frames_q.put(None)
        thread.join()
        if writer_box["writer"] is not None:
            writer_box["writer"].release()
    if writer_box["error"] is not None:
        raise writer_box["error"]
    if not times:
        raise RuntimeError("the camera delivered no frames; nothing was recorded")

    span = times[-1] - times[0]
    measured_fps = (len(times) - 1) / span if span > 0 else 0.0
    gaps = np.diff(times) if len(times) > 1 else np.array([])
    summary: dict[str, Any] = {
        "version": 1,
        "clip": out.name,
        "camera": camera_name,
        "started": started_wall,
        "width": size[0] if size else 0,
        "height": size[1] if size else 0,
        "fps_nominal": fps,
        "fps_measured": round(measured_fps, 3),
        "codec": codec,
        "lossless": lossless,
        "frames": len(times),
        "longest_gap_s": round(float(gaps.max()), 4) if len(gaps) else 0.0,
        "late_frames": int((gaps > 1.5 / fps).sum()) if len(gaps) else 0,
        "times": times,
    }
    meta_path.write_text(json.dumps(summary, indent=1))
    return summary


def _open_real_camera(name: str | None, width: int | None, height: int | None, fps: int | None):
    """Open the camera named in the arguments or in the saved settings."""
    try:
        from dryfire.camera import open_camera
    except ImportError as exc:
        raise SystemExit(f"dryfire.camera is not available ({exc}). Use --synth to test.") from exc
    from dryfire.config import load_settings

    settings = load_settings()
    name = name or settings.camera_name
    width = width or settings.camera_width
    height = height or settings.camera_height
    fps = fps or settings.camera_fps
    return open_camera(name, width, height, fps), name, fps


def main(argv: list[str] | None = None) -> int:
    """Command line entry point. Returns the exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m dryfire.tools.record",
        description="Record a raw camera clip with frame time stamps (for tuning detection). "
        "Unloaded firearm only, no ammunition in the room.",
    )
    parser.add_argument("--out", required=True, type=Path, help="clip to write, e.g. clip1.avi")
    parser.add_argument("--seconds", required=True, type=float, help="how long to record")
    parser.add_argument("--camera", default=None, help="camera name (default: from settings)")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument(
        "--codec", choices=sorted(CODECS), default="ffv1",
        help="ffv1 = lossless (default, about 2 MB a frame at worst); mjpg = small but lossy",
    )  # fmt: skip
    parser.add_argument("--overwrite", action="store_true", help="replace an existing clip")
    parser.add_argument(
        "--synth", action="store_true", help="record synthetic frames instead of the camera"
    )
    args = parser.parse_args(argv)
    if args.seconds <= 0:
        parser.error("--seconds must be positive")

    if args.synth:
        from dryfire.synth import Flash, Scenario, SynthCamera, screen_point

        fps = args.fps or 30
        size = (args.width or 1280, args.height or 720)
        n = int(round(args.seconds * fps))
        scenario = Scenario(size=size, fps=fps, n_frames=n)
        x, y = screen_point(scenario, 0.25, 0.3)
        flashes = tuple(Flash(f, x, y, radius=size[0] / 256) for f in range(15, n - 3, 15))
        camera = SynthCamera(Scenario(size=size, fps=fps, n_frames=n, flashes=flashes))
        name = "synthetic"
    else:
        try:
            camera, name, fps = _open_real_camera(args.camera, args.width, args.height, args.fps)
        except Exception as exc:  # noqa: BLE001 - a clear message beats a traceback here
            print(f"Could not open the camera: {exc}", file=sys.stderr)
            return 2
    print(f"Recording {args.seconds:g} s from {name} to {args.out} ...", flush=True)
    started = time.monotonic()
    try:
        summary = record_clip(
            camera, args.out, seconds=args.seconds,
            max_frames=int(round(args.seconds * fps)) if args.synth else None,
            fps=float(fps), codec=args.codec, camera_name=name, overwrite=args.overwrite,
        )  # fmt: skip
    except (FileExistsError, OSError, RuntimeError, ValueError) as exc:
        print(f"Recording failed: {exc}", file=sys.stderr)
        return 1
    finally:
        camera.close()
    out = args.out if args.out.suffix else args.out.with_suffix(".avi")
    print(
        f"Saved {summary['frames']} frames, {summary['width']}x{summary['height']}, "
        f"{summary['fps_measured']:.1f} fps measured, {summary['late_frames']} late frames, "
        f"in {time.monotonic() - started:.1f} s."
    )
    print(f"Clip: {out}\nTime stamps: {side_file(out)}")
    print(f"Next: python -m dryfire.tools.replay {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
