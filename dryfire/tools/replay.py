"""Run the shot detector over a recorded clip or a synthetic scenario.

    python -m dryfire.tools.replay clip1.avi
    python -m dryfire.tools.replay clip1.avi --params sensitivity=0.8 red_dominance=1.1
    python -m dryfire.tools.replay clip1.avi --settings --out debug-frames
    python -m dryfire.tools.replay clip1.avi --calibration path/to/calibration-monitor.json
    python -m dryfire.tools.replay synth:list
    python -m dryfire.tools.replay synth:ten --out debug-frames

It prints every detection (time, position in camera pixels, strength, area), every
candidate that was turned down and why, and the counters. With ``--out`` it writes
annotated debug frames (what the detector saw) for every frame in which something
was going on, or for all frames with ``--all-frames``. It never opens a window or a
camera and always exits by itself.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dryfire.detect import ShotDetector
from dryfire.types import Detection, DetectParams

FrameSource = Iterable[tuple[np.ndarray, float]]


def read_clip(path: Path) -> Iterator[tuple[np.ndarray, float]]:
    """Yield ``(frame_bgr, t)`` from a clip written by ``dryfire.tools.record``.

    Time stamps come from the side file (``<clip>.json``) when there is one, else
    from the frame rate stored in the clip (30 fps if that is missing too).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no such clip: {path}")
    times: list[float] = []
    side = path.with_suffix(".json")
    if side.is_file():
        try:
            times = [float(t) for t in json.loads(side.read_text()).get("times", [])]
        except (ValueError, AttributeError, TypeError):
            times = []
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"could not open {path} as a video")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        if not 1.0 <= fps <= 1000.0:
            fps = 30.0
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            t = times[index] if index < len(times) else (times[0] if times else 0.0) + index / fps
            yield frame, t
            index += 1
    finally:
        capture.release()


def parse_params(pairs: list[str], base: DetectParams | None = None) -> DetectParams:
    """Apply ``name=value`` pairs to a DetectParams. Unknown names raise ValueError."""
    params = dataclasses.replace(base) if base is not None else DetectParams()
    fields = {f.name: f for f in dataclasses.fields(DetectParams)}
    for pair in pairs:
        name, sep, value = pair.partition("=")
        name = name.strip()
        if not sep or name not in fields:
            raise ValueError(
                f"bad parameter {pair!r}; use name=value with one of: {', '.join(fields)}"
            )
        kind = type(getattr(params, name))
        try:
            setattr(params, name, kind(float(value)) if kind is int else kind(value))
        except ValueError as exc:
            raise ValueError(f"bad value for {name}: {value!r}") from exc
    return params


def run_replay(
    source: FrameSource,
    params: DetectParams,
    mask: np.ndarray | None = None,
    scale: float = 1.0,
    out_dir: Path | None = None,
    all_frames: bool = False,
    echo: Any = print,
) -> dict[str, Any]:
    """Run the detector over ``source`` and report. Returns detections and counters."""
    detector = ShotDetector(params, mask, scale=scale, history=100000)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    detections: list[tuple[int, Detection]] = []
    t_first: float | None = None
    n = 0
    seen_candidates = 0
    written = 0
    total_ms = 0.0
    worst_ms = 0.0
    for index, (frame, t) in enumerate(source):
        if t_first is None:
            t_first = t
        detection = detector.process(frame, t)
        n += 1
        total_ms += detector.last_ms
        worst_ms = max(worst_ms, detector.last_ms) if index > 1 else worst_ms
        busy = detection is not None or len(detector.candidates) != seen_candidates
        busy = busy or detector.blobs_in_view > 0
        seen_candidates = len(detector.candidates)
        if detection is not None:
            detections.append((index, detection))
            echo(
                f"shot {len(detections):3d}  t={detection.t - t_first:8.3f} s  "
                f"reported at frame {index:5d}  x={detection.cam_x:8.2f}  "
                f"y={detection.cam_y:8.2f}  strength={detection.strength:.2f}  "
                f"area={detection.area:.0f}"
            )
        if out_dir is not None and (all_frames or busy):
            debug = detector.debug_frame()
            if debug is not None:
                tag = "-shot" if detection is not None else ""
                cv2.imwrite(str(out_dir / f"frame-{index:05d}{tag}.png"), debug)
                written += 1
    t_first = t_first or 0.0

    rejected = [c for c in detector.candidates if not c.accepted]
    if rejected:
        echo("")
        echo("candidates that were turned down:")
        for c in rejected:
            echo(
                f"  t={c.t - t_first:8.3f} s  x={c.cam_x:8.2f}  y={c.cam_y:8.2f}  "
                f"peak={c.peak:5.0f}  area={c.area:5.0f}  red={c.red_ratio:5.2f}  "
                f"frames={c.frames:3d}  {c.reason}"
            )
    counters = detector.counters
    thr = detector.thresholds
    echo("")
    echo(f"frames {n}   shots {len(detections)}   candidates {counters['candidates']}   "
         f"whole-screen changes {counters['global_changes']}")  # fmt: skip
    echo("rejects: " + ", ".join(f"{k} {v}" for k, v in counters["rejects"].items()))
    echo(
        f"thresholds in force: brightness jump {thr.brightness_jump:.1f} "
        f"(in use {detector.threshold_in_use:.1f}, picture noise {detector.noise_level:.1f}), "
        f"red dominance {thr.red_dominance:.2f}, area {thr.min_area_px}..{thr.max_area_px} px, "
        f"refractory {thr.refractory_s:.2f} s, longest flash {thr.max_flash_frames} frames"
    )
    mean_ms = total_ms / n if n else 0.0
    echo(f"speed: {mean_ms:.2f} ms a frame on average, {worst_ms:.2f} ms worst")
    result = {
        "frames": n,
        "detections": [
            {"frame": index, **d.to_dict(), "t_rel": d.t - t_first} for index, d in detections
        ],
        "candidates": [c.to_dict() for c in detector.candidates],
        "counters": counters,
        "params": dataclasses.asdict(params),
        "mean_ms": mean_ms,
        "worst_ms": worst_ms,
        "debug_frames_written": written,
    }
    if out_dir is not None:
        (out_dir / "replay.json").write_text(json.dumps(result, indent=1))
        echo(f"{written} debug frames and replay.json written to {out_dir}")
    return result


def _quad_mask(text: str, size: tuple[int, int]) -> np.ndarray:
    numbers = [float(v) for v in text.replace(";", ",").split(",")]
    if len(numbers) != 8:
        raise ValueError("--quad needs 8 numbers: x1,y1,x2,y2,x3,y3,x4,y4 (corners in order)")
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    pts = np.round(np.array(numbers).reshape(4, 2)).astype(np.int32)
    cv2.fillConvexPoly(mask, pts, 255)
    return mask


def _calibration_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    try:
        from dryfire.calibration import Calibration
    except ImportError as exc:
        raise ValueError(f"dryfire.calibration is not available ({exc})") from exc
    calibration = Calibration.load(path)
    if calibration is None:
        raise ValueError(f"no usable calibration in {path}")
    return calibration.screen_mask(size)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point. Returns the exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m dryfire.tools.replay",
        description="Run the laser flash detector over a recorded clip or a synthetic scenario.",
    )
    parser.add_argument("clip", help="a recorded clip, or synth:NAME, or synth:list")
    parser.add_argument(
        "--params", nargs="*", default=[], metavar="NAME=VALUE",
        help="detector settings, e.g. sensitivity=0.8 min_brightness_jump=25",
    )  # fmt: skip
    parser.add_argument(
        "--settings", action="store_true", help="start from the app's saved detection settings"
    )
    parser.add_argument("--out", type=Path, default=None, help="folder for annotated debug frames")
    parser.add_argument("--all-frames", action="store_true", help="write every frame to --out")
    parser.add_argument("--scale", type=float, default=1.0, help="process at reduced resolution")
    parser.add_argument("--quad", default=None, help="screen corners in camera px: 8 numbers")
    parser.add_argument("--calibration", type=Path, default=None, help="calibration file (mask)")
    parser.add_argument(
        "--size", default="1280x720", help="frame size of a synthetic scenario (default 1280x720)"
    )
    args = parser.parse_args(argv)

    base = None
    if args.settings:
        from dryfire.config import load_settings

        base = load_settings().detect
    try:
        params = parse_params(args.params, base)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    expected: int | None = None
    mask: np.ndarray | None = None
    try:
        if args.clip.startswith("synth:"):
            from dryfire import synth

            width, _, height = args.size.lower().partition("x")
            named = synth.named_scenarios((int(width), int(height)))
            name = args.clip.split(":", 1)[1]
            if name in ("", "list"):
                for ns in named.values():
                    print(f"synth:{ns.name:10s} {ns.description} (expect {ns.expected_shots})")
                return 0
            if name not in named:
                print(f"unknown scenario {name!r}; try synth:list", file=sys.stderr)
                return 2
            chosen = named[name]
            print(f"synthetic scenario {name}: {chosen.description}")
            if not args.params and not args.settings:
                expected = chosen.expected_shots
            source: FrameSource = synth.frames(chosen.scenario)
            mask = synth.screen_mask(chosen.scenario)
            size = chosen.scenario.size
        else:
            path = Path(args.clip)
            frames = read_clip(path)
            first = next(frames, None)
            if first is None:
                print(f"{path} has no frames", file=sys.stderr)
                return 1
            size = (first[0].shape[1], first[0].shape[0])
            print(f"clip {path}: {size[0]}x{size[1]}")

            def chain(head=first, rest=frames) -> Iterator[tuple[np.ndarray, float]]:
                yield head
                yield from rest

            source = chain()
        if args.quad:
            mask = _quad_mask(args.quad, size)
        elif args.calibration:
            mask = _calibration_mask(args.calibration, size)
        if mask is None:
            print("no screen mask: the whole frame is searched (use --calibration or --quad)")
        result = run_replay(source, params, mask, args.scale, args.out, args.all_frames)
    except (OSError, ValueError) as exc:
        print(f"replay failed: {exc}", file=sys.stderr)
        return 1
    if expected is not None:
        got = len(result["detections"])
        verdict = "as expected" if got == expected else "NOT as expected"
        print(f"expected {expected} shots, found {got}: {verdict}")
        return 0 if got == expected else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
