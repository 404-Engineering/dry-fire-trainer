"""Screen calibration: find where the monitor is in the camera picture.

The screen shows a pattern of ArUco markers (``draw_markers``). The camera
sees them at an angle. Each marker's id says where on the screen it was drawn,
so its four corners give four camera-to-screen point pairs. A homography fitted
through all of them (RANSAC, so a few bad corners do not matter) maps any
camera pixel to a screen pixel.

Screen pixels here are pixel indexes of the pygame surface: ``(0, 0)`` is the
centre of the top-left pixel.

For the app's one-click recalibration::

    result = calibrate_frame(frame_bgr, screen.get_size())
    if result.ok:
        result.calibration.save(path)
    else:
        show(result.message)      # e.g. "Only 3 of 15 markers seen: ..."
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

__all__ = [
    "Calibration",
    "CalibrationResult",
    "MARKER_COLS",
    "MARKER_COUNT",
    "MARKER_ROWS",
    "MIN_MARKERS",
    "MarkerSpot",
    "annotate_frame",
    "calibrate_frame",
    "calibrate_frames",
    "detect_markers",
    "draw_markers",
    "find_calibration",
    "marker_layout",
    "render_markers",
]

MARKER_COLS = 5
MARKER_ROWS = 3
MARKER_COUNT = MARKER_COLS * MARKER_ROWS
MIN_MARKERS = 4
"""Fewest markers a calibration may rest on (16 corner points)."""
MIN_SPREAD = 0.5
"""The markers used must span at least this share of the pattern, across and down."""

_DICTIONARY_ID = cv2.aruco.DICT_4X4_50
_CELLS = 6  # a 4x4 marker is 6 cells across with its black border
_FILE_VERSION = 1

MOVE_CAMERA_HINT = "move the camera so the whole screen is in view"


@dataclass(frozen=True)
class MarkerSpot:
    """Where one marker is drawn: top-left pixel and side length, in screen px."""

    marker_id: int
    x: int
    y: int
    side: int

    def corners(self) -> np.ndarray:
        """Return the four outer corners (TL, TR, BR, BL) in screen px, shape (4, 2).

        Pixel indexes name pixel centres, so the outer edge of the marker lies
        half a pixel outside its first and last pixel.
        """
        x0, y0 = self.x - 0.5, self.y - 0.5
        x1, y1 = x0 + self.side, y0 + self.side
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def marker_layout(
    screen_size: tuple[int, int], inset: tuple[int, int] = (0, 0)
) -> dict[int, MarkerSpot]:
    """Return where each marker id goes for a screen of this size.

    ``inset`` = (x, y) px kept empty at every edge (a TV that crops its picture,
    "overscan"): the pattern is laid out in what is left. (0, 0) is the full screen.

    Five columns by three rows: the four corners, more along every edge, and
    three across the middle. Markers are about a sixth of the screen height,
    which still decodes when the screen fills half of a 1280-wide camera frame
    seen at an angle. Each keeps a white margin of a third of its side.
    """
    full_width, full_height = int(screen_size[0]), int(screen_size[1])
    inset_x, inset_y = max(0, int(inset[0])), max(0, int(inset[1]))
    width, height = full_width - 2 * inset_x, full_height - 2 * inset_y
    if width < 200 or height < 120:
        raise ValueError(f"screen too small for the marker pattern: {width}x{height}")
    side = int(min(height * 0.17, width * 0.115))
    side -= side % _CELLS  # whole pixels per cell keeps the marker crisp
    side = max(side, _CELLS * 2)
    margin = max(side // 3, 4)
    xs = inset_x + np.linspace(margin, width - margin - side, MARKER_COLS)
    ys = inset_y + np.linspace(margin, height - margin - side, MARKER_ROWS)
    layout = {}
    for row in range(MARKER_ROWS):
        for col in range(MARKER_COLS):
            marker_id = row * MARKER_COLS + col
            layout[marker_id] = MarkerSpot(marker_id, round(xs[col]), round(ys[row]), side)
    return layout


def _dictionary() -> Any:
    return cv2.aruco.getPredefinedDictionary(_DICTIONARY_ID)


def render_markers(
    screen_size: tuple[int, int], inset: tuple[int, int] = (0, 0)
) -> np.ndarray:
    """Return the marker pattern as a grey image, shape (height, width), white field."""
    width, height = int(screen_size[0]), int(screen_size[1])
    image = np.full((height, width), 255, np.uint8)
    dictionary = _dictionary()
    for spot in marker_layout(screen_size, inset).values():
        marker = cv2.aruco.generateImageMarker(dictionary, spot.marker_id, spot.side)
        image[spot.y : spot.y + spot.side, spot.x : spot.x + spot.side] = marker
    return image


def draw_markers(surface: Any, inset: tuple[int, int] = (0, 0)) -> None:
    """Fill a pygame surface (the full screen) with the marker pattern (see ``marker_layout``)."""
    import pygame

    size = surface.get_size()
    grey = render_markers(size, inset)
    rgb = np.repeat(grey[:, :, None], 3, axis=2)
    picture = pygame.image.frombuffer(rgb.tobytes(), size, "RGB")
    surface.blit(picture, (0, 0))


# --------------------------------------------------------------------------------------
# The result
# --------------------------------------------------------------------------------------


@dataclass
class Calibration:
    """The camera-to-screen mapping and how good it is."""

    matrix: np.ndarray
    """3x3 homography taking camera px to screen px."""
    screen_size: tuple[int, int]
    camera_size: tuple[int, int]
    reproj_error_px: float
    """RMS distance, in screen px, between where the marker corners are and
    where the mapping puts them. Lower is better; under 3 is good."""
    markers_used: int = 0
    markers_total: int = MARKER_COUNT
    created: str = ""
    _inverse: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.matrix = np.asarray(self.matrix, dtype=np.float64).reshape(3, 3)
        self.screen_size = (int(self.screen_size[0]), int(self.screen_size[1]))
        self.camera_size = (int(self.camera_size[0]), int(self.camera_size[1]))
        self.reproj_error_px = float(self.reproj_error_px)
        if not self.created:
            self.created = datetime.now().astimezone().isoformat(timespec="seconds")
        self._inverse = np.linalg.inv(self.matrix)

    @staticmethod
    def _apply(matrix: np.ndarray, x: float, y: float) -> tuple[float, float]:
        px, py, pw = matrix @ np.array([x, y, 1.0])
        if abs(pw) < 1e-12:
            return math.inf, math.inf
        return float(px / pw), float(py / pw)

    def cam_to_screen(self, x: float, y: float) -> tuple[float, float]:
        """Map a camera pixel to the screen pixel it shows."""
        return self._apply(self.matrix, x, y)

    def screen_to_cam(self, x: float, y: float) -> tuple[float, float]:
        """Map a screen pixel to where it appears in the camera frame."""
        assert self._inverse is not None
        return self._apply(self._inverse, x, y)

    def screen_corners_cam(self, margin_px: float = 0.0) -> np.ndarray:
        """Return the screen's corners (TL, TR, BR, BL) in camera px, shape (4, 2).

        ``margin_px`` (screen px) grows the outline outward, or shrinks it if negative.
        """
        w, h = self.screen_size
        m = float(margin_px)
        corners = [(-0.5 - m, -0.5 - m), (w - 0.5 + m, -0.5 - m), (w - 0.5 + m, h - 0.5 + m),
                   (-0.5 - m, h - 0.5 + m)]
        return np.array([self.screen_to_cam(x, y) for x, y in corners], dtype=np.float64)

    def screen_mask(
        self, cam_size: tuple[int, int] | None = None, margin_px: float = 0.0
    ) -> np.ndarray:
        """Return a uint8 mask of the camera frame: 255 on the screen, 0 elsewhere.

        ``cam_size`` is ``(width, height)`` and defaults to the size calibrated
        with; another size with the same shape is scaled to. ``margin_px`` (in
        screen px) widens the area, for example to keep a flash on the very
        edge; a negative value trims the bezel.
        """
        width, height = cam_size if cam_size is not None else self.camera_size
        width, height = int(width), int(height)
        quad = self.screen_corners_cam(margin_px)
        if self.camera_size[0] > 0 and self.camera_size[1] > 0:
            quad = quad * [width / self.camera_size[0], height / self.camera_size[1]]
        mask = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
        return mask

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict."""
        return {
            "version": _FILE_VERSION,
            "matrix": [[float(v) for v in row] for row in self.matrix],
            "screen_size": list(self.screen_size),
            "camera_size": list(self.camera_size),
            "reproj_error_px": self.reproj_error_px,
            "markers_used": self.markers_used,
            "markers_total": self.markers_total,
            "created": self.created,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Calibration:
        """Build from ``to_dict()`` output; raises on a malformed dict."""
        matrix = np.asarray(data["matrix"], dtype=np.float64)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError("matrix must be 3x3 finite numbers")
        if abs(np.linalg.det(matrix)) < 1e-12:
            raise ValueError("matrix cannot be inverted")
        return cls(
            matrix=matrix,
            screen_size=(int(data["screen_size"][0]), int(data["screen_size"][1])),
            camera_size=(int(data["camera_size"][0]), int(data["camera_size"][1])),
            reproj_error_px=float(data["reproj_error_px"]),
            markers_used=int(data.get("markers_used", 0)),
            markers_total=int(data.get("markers_total", MARKER_COUNT)),
            created=str(data.get("created", "")),
        )

    def save(self, path: str | Path) -> None:
        """Write the calibration as JSON, replacing any old file in one step."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(
        cls, path: str | Path, screen_size: tuple[int, int] | None = None
    ) -> Calibration | None:
        """Read a saved calibration.

        Returns ``None`` if the file is missing or unreadable, or if
        ``screen_size`` is given and differs from the size calibrated for (a
        calibration made at another resolution would put shots in the wrong
        place).
        """
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            calibration = cls.from_dict(data)
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return None
        if screen_size is not None:
            if calibration.screen_size != (int(screen_size[0]), int(screen_size[1])):
                return None
        return calibration


@dataclass
class CalibrationResult:
    """What a calibration attempt found, with a message fit to show the user."""

    calibration: Calibration | None
    message: str
    markers_seen: int
    markers_total: int = MARKER_COUNT
    corners: dict[int, np.ndarray] = field(default_factory=dict)
    """Marker id -> its four corners in camera px, as detected."""

    @property
    def ok(self) -> bool:
        """True when a usable calibration was found."""
        return self.calibration is not None


# --------------------------------------------------------------------------------------
# Detection and fitting
# --------------------------------------------------------------------------------------


def _detector() -> Any:
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 4
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 45
    params.adaptiveThreshWinSizeStep = 8
    params.minMarkerPerimeterRate = 0.02
    return cv2.aruco.ArucoDetector(_dictionary(), params)


def _to_grey(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def detect_markers(frame_bgr: np.ndarray) -> dict[int, np.ndarray]:
    """Find the pattern's markers in a camera frame.

    Returns marker id -> corners (TL, TR, BR, BL) in camera px, shape (4, 2).
    If some are missing the frame is also searched at twice the size, which
    recovers small or soft markers on the far side of an angled screen.
    """
    grey = _to_grey(frame_bgr)
    detector = _detector()
    found: dict[int, np.ndarray] = {}

    def search(image: np.ndarray, scale: float) -> None:
        corners, ids, _rejected = detector.detectMarkers(image)
        if ids is None:
            return
        for quad, marker_id in zip(corners, ids.flatten(), strict=False):
            marker_id = int(marker_id)
            if 0 <= marker_id < MARKER_COUNT and marker_id not in found:
                points = np.asarray(quad, dtype=np.float64).reshape(4, 2)
                if scale != 1.0:
                    # Scale about pixel centres, the way cv2.resize maps them.
                    points = (points + 0.5) / scale - 0.5
                found[marker_id] = points

    search(grey, 1.0)
    if len(found) < MARKER_COUNT:
        bigger = cv2.resize(grey, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        search(bigger, 2.0)
    return found


def _fail(message: str, corners: dict[int, np.ndarray]) -> CalibrationResult:
    return CalibrationResult(None, message, len(corners), MARKER_COUNT, corners)


def _fit(
    corners: dict[int, np.ndarray],
    screen_size: tuple[int, int],
    camera_size: tuple[int, int],
    max_error_px: float | None,
    inset: tuple[int, int] = (0, 0),
) -> CalibrationResult:
    """Fit the homography from detected marker corners and judge it."""
    seen = len(corners)
    if seen == 0:
        return _fail(
            "No markers seen: check that the camera points at the screen and the "
            "marker pattern is showing.",
            corners,
        )
    if seen < MIN_MARKERS:
        return _fail(f"Only {seen} of {MARKER_COUNT} markers seen: {MOVE_CAMERA_HINT}.", corners)

    layout = marker_layout(screen_size, inset)
    ids = sorted(corners)
    cam = np.concatenate([corners[i] for i in ids]).astype(np.float64)
    screen = np.concatenate([layout[i].corners() for i in ids])
    diagonal = math.hypot(*screen_size)
    limit = float(max_error_px) if max_error_px is not None else max(4.0, 0.0025 * diagonal)
    ransac_px = max(4.0, 0.003 * diagonal)

    matrix, inlier_mask = cv2.findHomography(cam, screen, cv2.RANSAC, ransac_px)
    if matrix is None or inlier_mask is None or not np.all(np.isfinite(matrix)):
        return _fail(
            f"{seen} markers seen but they do not fit a flat screen: {MOVE_CAMERA_HINT}, "
            "and keep it still.",
            corners,
        )
    inliers = inlier_mask.reshape(-1).astype(bool).reshape(len(ids), 4)
    good = [marker_id for marker_id, row in zip(ids, inliers, strict=True) if row.sum() >= 3]
    if len(good) < MIN_MARKERS:
        return _fail(
            f"Only {len(good)} of {MARKER_COUNT} markers could be used: {MOVE_CAMERA_HINT}, "
            "and keep it still.",
            corners,
        )

    spots = [layout[i] for i in good]
    span_x = max(s.x for s in spots) - min(s.x for s in spots)
    span_y = max(s.y for s in spots) - min(s.y for s in spots)
    full_x = layout[MARKER_COUNT - 1].x - layout[0].x
    full_y = layout[MARKER_COUNT - 1].y - layout[0].y
    if span_x < MIN_SPREAD * full_x or span_y < MIN_SPREAD * full_y:
        return _fail(
            f"Only {len(good)} of {MARKER_COUNT} markers seen, all in one part of the "
            f"screen: {MOVE_CAMERA_HINT}.",
            corners,
        )

    flat = inliers.reshape(-1)
    projected = cv2.perspectiveTransform(cam[flat].reshape(-1, 1, 2), matrix).reshape(-1, 2)
    error = float(np.sqrt(np.mean(np.sum((projected - screen[flat]) ** 2, axis=1))))
    if error > limit:
        return _fail(
            f"Markers found but the fit is poor (error {error:.1f} px, limit {limit:.1f}): "
            "keep the camera still, reduce glare on the screen, and try again.",
            corners,
        )

    calibration = Calibration(
        matrix=matrix,
        screen_size=screen_size,
        camera_size=camera_size,
        reproj_error_px=error,
        markers_used=len(good),
        markers_total=MARKER_COUNT,
    )
    # The screen must lie the right way round and inside reason: a mirrored or
    # folded mapping means the fit latched onto something that is not the screen.
    quad = calibration.screen_corners_cam()
    nxt = np.roll(quad, -1, axis=0)
    # Shoelace sum: positive when TL, TR, BR, BL run clockwise as seen in the picture.
    signed_area = 0.5 * float(np.sum(quad[:, 0] * nxt[:, 1] - nxt[:, 0] * quad[:, 1]))
    if not np.all(np.isfinite(quad)) or signed_area <= 0:
        return _fail(
            "The markers were read as a mirrored or twisted screen. Is the camera "
            "looking at a reflection? Point it straight at the screen and try again.",
            corners,
        )
    message = (
        f"Calibrated: {len(good)} of {MARKER_COUNT} markers used, "
        f"error {error:.1f} screen px."
    )
    return CalibrationResult(calibration, message, seen, MARKER_COUNT, corners)


def _frame_size(frame: np.ndarray) -> tuple[int, int]:
    return int(frame.shape[1]), int(frame.shape[0])


def calibrate_frame(
    frame_bgr: np.ndarray,
    screen_size: tuple[int, int],
    *,
    max_error_px: float | None = None,
    inset: tuple[int, int] = (0, 0),
) -> CalibrationResult:
    """Calibrate from one camera frame showing the marker pattern.

    Always returns a ``CalibrationResult``: ``.calibration`` is ``None`` on
    failure and ``.message`` says why in plain words. ``max_error_px`` is the
    largest RMS error (screen px) accepted; the default is 0.25% of the
    screen diagonal (about 7 px on a 2560x1440 screen).
    """
    screen_size = (int(screen_size[0]), int(screen_size[1]))
    corners = detect_markers(frame_bgr)
    return _fit(corners, screen_size, _frame_size(frame_bgr), max_error_px, inset)


def calibrate_frames(
    frames: Iterable[np.ndarray],
    screen_size: tuple[int, int],
    *,
    max_error_px: float | None = None,
    inset: tuple[int, int] = (0, 0),
) -> CalibrationResult:
    """Calibrate from several frames of a still camera, for a steadier result.

    Each marker corner is the median of where it was found across the frames,
    which removes sensor noise and lets a marker missed in one frame count if
    another frame caught it.
    """
    screen_size = (int(screen_size[0]), int(screen_size[1]))
    per_marker: dict[int, list[np.ndarray]] = {}
    camera_size: tuple[int, int] | None = None
    count = 0
    for frame in frames:
        size = _frame_size(frame)
        if camera_size is None:
            camera_size = size
        elif size != camera_size:
            raise ValueError("all frames must be the same size")
        count += 1
        for marker_id, quad in detect_markers(frame).items():
            per_marker.setdefault(marker_id, []).append(quad)
    if camera_size is None:
        return CalibrationResult(None, "No camera frames to calibrate from.", 0)
    corners = {i: np.median(np.stack(quads), axis=0) for i, quads in per_marker.items()}
    result = _fit(corners, screen_size, camera_size, max_error_px, inset)
    if result.ok and count > 1:
        result.message += f" ({count} frames combined)"
    return result


def find_calibration(
    frame_bgr: np.ndarray,
    screen_size: tuple[int, int],
    *,
    max_error_px: float | None = None,
) -> Calibration | None:
    """Return the calibration seen in one frame, or ``None`` if there is none.

    ``None`` means too few markers were found or the fit was too poor. Use
    ``calibrate_frame`` to also get the reason as a message.
    """
    return calibrate_frame(frame_bgr, screen_size, max_error_px=max_error_px).calibration


def annotate_frame(frame_bgr: np.ndarray, result: CalibrationResult) -> np.ndarray:
    """Return a copy of the frame with the found markers and screen outline drawn on."""
    out = frame_bgr.copy() if frame_bgr.ndim == 3 else cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
    for marker_id, quad in result.corners.items():
        points = np.round(quad).astype(np.int32)
        cv2.polylines(out, [points], True, (0, 200, 0), 2)
        cv2.putText(
            out,
            str(marker_id),
            (int(points[:, 0].mean()) - 8, int(points[:, 1].mean()) + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )
    if result.calibration is not None:
        outline = np.round(result.calibration.screen_corners_cam()).astype(np.int32)
        cv2.polylines(out, [outline], True, (255, 0, 255), 2)
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(
        out, result.message[:110], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1
    )
    return out
