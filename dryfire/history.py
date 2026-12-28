"""Session history: every session and every shot, in one local SQLite file.

The file is ``history.sqlite3`` in ``config.data_dir()`` (by default
``~/Library/Application Support/DryFireTrainer``). Nothing leaves the Mac.

Each shot is committed as it is added, so a crash or a pulled power lead loses
nothing that was already on screen. A session that was never ended is still
listed, marked unfinished.

Shots whose source is ``"mouse"`` or ``"sim"`` are test shots. They are stored
like any other, but a session made up only of test shots is left out of
``list_sessions`` and ``trends`` unless ``include_test=True``, so practice with
the mouse does not pollute the real trends. The statistics of a session that
is shown always cover all of its shots.

Export from a terminal::

    uv run python -m dryfire.history --export shots.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sqlite3
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from dryfire import config
from dryfire.types import TRAINING_MODES, ScoreResult, Shot

try:  # the targets module; the private fallback below is used if it is missing.
    from dryfire.stats import group_stats as _shared_group_stats
except ImportError:  # pragma: no cover - depends on what else is installed
    _shared_group_stats = None

SCHEMA_VERSION = 2
TEST_SOURCES = frozenset({"mouse", "sim"})
MM_PER_MOA_PER_M = math.tan(math.radians(1 / 60)) * 1000  # 0.2909 mm at 1 m

# What ``list_sessions`` and ``trends`` accept as ``mode``: every session, or one mode.
MODE_FILTER_ALL = "all"
MODE_FILTERS = (MODE_FILTER_ALL, *TRAINING_MODES)

# The session's own columns come first, then the shot's. ``mode``, ``pattern``
# and ``speed_mm_s`` are the session's; the ``shot_`` ones are the shot's own
# copy; ``target_x`` and ``target_y`` are the screen px of the target centre the
# shot was scored against (empty for shots saved before the moving-target modes).
CSV_COLUMNS = (
    "session_id",
    "started_at",
    "ended_at",
    "target_id",
    "target_name",
    "simulated_range_m",
    "shooter_distance_m",
    "display_name",
    "mode",
    "pattern",
    "speed_mm_s",
    "seq",
    "t_s",
    "screen_x",
    "screen_y",
    "x_mm",
    "y_mm",
    "radius_mm",
    "hit",
    "zone",
    "points",
    "source",
    "shot_mode",
    "shot_pattern",
    "shot_speed_mm_s",
    "target_x",
    "target_y",
)


class HistoryError(Exception):
    """The history file could not be read or written as asked."""


class SessionNotFoundError(HistoryError, KeyError):
    """No session has the given id."""


@dataclass(frozen=True)
class SessionSummary:
    """One row of the session list."""

    id: int
    started_at: str  # ISO 8601 local time with offset
    ended_at: str | None  # None: the session was never ended (crash, power cut)
    target_id: str
    target_name: str
    simulated_range_m: float
    shooter_distance_m: float
    display_name: str
    notes: str
    shots: int
    hits: int
    points: int
    extreme_spread_mm: float | None  # None with fewer than two shots
    mean_radius_mm: float | None  # mean distance from the group centre; None below two shots
    group_centre_mm: tuple[float, float] | None  # target mm, y up; None with no shots
    test_only: bool  # has shots, and every one is a mouse or sim shot
    # Added for the moving-target modes. Sessions saved before them are static.
    mode: str = "static"  # "static", "moving" or "jump"
    pattern: str = ""  # "sweep" or "drift" for moving, else ""
    speed_mm_s: float = 0.0  # nominal target speed on the glass; 0 for static and jump

    @property
    def finished(self) -> bool:
        """True if the session was ended normally."""
        return self.ended_at is not None

    @property
    def hit_rate(self) -> float | None:
        """Hits divided by shots (0..1), or None with no shots."""
        return self.hits / self.shots if self.shots else None

    @property
    def points_per_shot(self) -> float | None:
        """Points divided by shots, or None with no shots."""
        return self.points / self.shots if self.shots else None

    @property
    def extreme_spread_moa(self) -> float | None:
        """Group size as an angle at the simulated range, in minutes of angle."""
        if self.extreme_spread_mm is None:
            return None
        return mm_to_moa(self.extreme_spread_mm, self.simulated_range_m)


@dataclass(frozen=True)
class SessionDetail:
    """One session with all of its shots, in the order they were fired."""

    summary: SessionSummary
    shots: list[Shot]


@dataclass(frozen=True)
class TrendPoint:
    """One session's figures for the trend charts."""

    session_id: int
    started_at: str
    shots: int
    hit_rate: float  # 0..1
    extreme_spread_mm: float | None  # None with fewer than two shots
    mean_radius_mm: float | None
    points_per_shot: float
    mode: str = "static"  # the session's mode: "static", "moving" or "jump"
    pattern: str = ""
    speed_mm_s: float = 0.0


def mm_to_moa(size_mm: float, range_m: float) -> float | None:
    """Convert a size at a range to minutes of angle; None if the range is not positive."""
    if range_m <= 0:
        return None
    return size_mm / (range_m * MM_PER_MOA_PER_M)


def now_iso() -> str:
    """Return the local time now as ISO 8601 with offset, to the second."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_iso(text: str) -> datetime | None:
    """Parse a stored date; None if it is not a usable ISO 8601 date."""
    try:
        parsed = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo is not None else parsed.astimezone()


def _fallback_group(
    points_mm: Sequence[tuple[float, float]],
) -> tuple[float | None, float | None, tuple[float, float] | None]:
    """Extreme spread, mean radius about the group centre, and the centre."""
    n = len(points_mm)
    if n == 0:
        return None, None, None
    cx = sum(p[0] for p in points_mm) / n
    cy = sum(p[1] for p in points_mm) / n
    if n < 2:
        return None, None, (cx, cy)
    spread = max(math.dist(points_mm[i], points_mm[j]) for i in range(n) for j in range(i + 1, n))
    mean_radius = sum(math.dist(p, (cx, cy)) for p in points_mm) / n
    return spread, mean_radius, (cx, cy)


def _group(
    points_mm: Sequence[tuple[float, float]],
) -> tuple[float | None, float | None, tuple[float, float] | None]:
    """Group figures for a session's shots, from ``stats.group_stats`` when it is there.

    The group centre is always the plain mean of the points. A group of fewer
    than two shots has no size, so both sizes are None.
    """
    spread, mean_radius, centre = _fallback_group(points_mm)
    if _shared_group_stats is None or len(points_mm) < 2:
        return spread, mean_radius, centre
    try:
        shared = _shared_group_stats(list(points_mm))
        return float(shared.extreme_spread_mm), float(shared.mean_radius_mm), centre
    except (AttributeError, TypeError, ValueError):
        return spread, mean_radius, centre


def _migrate_to_1(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            ended_at TEXT,
            target_id TEXT NOT NULL,
            target_name TEXT NOT NULL,
            simulated_range_m REAL NOT NULL,
            shooter_distance_m REAL NOT NULL,
            display_name TEXT NOT NULL,
            notes TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE shots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            seq INTEGER NOT NULL,
            t_s REAL NOT NULL,
            screen_x REAL NOT NULL,
            screen_y REAL NOT NULL,
            x_mm REAL NOT NULL,
            y_mm REAL NOT NULL,
            radius_mm REAL NOT NULL,
            hit INTEGER NOT NULL,
            zone TEXT NOT NULL,
            points INTEGER NOT NULL,
            source TEXT NOT NULL,
            UNIQUE (session_id, seq)
        )
        """
    )


def _migrate_to_2(conn: sqlite3.Connection) -> None:
    """Moving-target modes: mode, pattern and speed per session and per shot.

    Only adds columns with defaults, so every existing row stays as it is and
    reads as a static session. ``target_x`` and ``target_y`` stay NULL for old
    shots: the target was at the screen centre.
    """
    for table in ("sessions", "shots"):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN mode TEXT NOT NULL DEFAULT 'static'")
        conn.execute(f"ALTER TABLE {table} ADD COLUMN pattern TEXT NOT NULL DEFAULT ''")
        conn.execute(f"ALTER TABLE {table} ADD COLUMN speed_mm_s REAL NOT NULL DEFAULT 0")
    conn.execute("ALTER TABLE shots ADD COLUMN target_x REAL")
    conn.execute("ALTER TABLE shots ADD COLUMN target_y REAL")


# MIGRATIONS[n] takes a file from version n to version n + 1. To add columns in
# a later phase, append a function here and raise SCHEMA_VERSION by one; use
# ALTER TABLE ... ADD COLUMN with a default so existing rows stay valid.
MIGRATIONS: list[Callable[[sqlite3.Connection], None]] = [_migrate_to_1, _migrate_to_2]


def _check_mode_filter(mode: str | None) -> str | None:
    """Return the one mode to keep, or None for every mode. Raises on an unknown word."""
    if mode is None or mode == MODE_FILTER_ALL:
        return None
    if mode not in TRAINING_MODES:
        raise ValueError(f"Unknown mode filter {mode!r}: use one of {', '.join(MODE_FILTERS)}")
    return mode


class HistoryStore:
    """The SQLite history file. Safe to use from more than one thread."""

    def __init__(self, path: Path | None = None) -> None:
        """Open (and create or upgrade) the history file.

        ``path`` defaults to ``history.sqlite3`` in the data folder. Raises
        ``HistoryError`` if the file is not a history database or was written
        by a newer version of the app.
        """
        self.path = Path(path) if path is not None else config.history_path()
        self._lock = threading.RLock()
        try:
            self._conn = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        except sqlite3.Error as exc:
            raise HistoryError(f"Cannot open the history file {self.path}: {exc}") from exc
        try:
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            # FULL plus fullfsync: a committed shot survives a power cut on macOS.
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.execute("PRAGMA fullfsync=ON")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._migrate()
        except sqlite3.Error as exc:
            self._conn.close()
            raise HistoryError(f"Cannot open the history file {self.path}: {exc}") from exc
        except BaseException:
            self._conn.close()  # closing twice is harmless
            raise

    # -- set-up ---------------------------------------------------------------

    def _migrate(self) -> None:
        conn = self._conn
        conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
        version = self.schema_version()
        target = len(MIGRATIONS)
        if version > target:
            self._conn.close()
            raise HistoryError(
                f"The history file {self.path} is version {version}, newer than this "
                f"app understands (version {target}). Update the app; the file was not changed."
            )
        for step in range(version, target):
            # Each step is one transaction: it either lands whole, with the new
            # version number, or not at all.
            conn.execute("BEGIN IMMEDIATE")
            try:
                if self.schema_version() > step:  # another opener did this step meanwhile
                    conn.execute("ROLLBACK")
                    continue
                MIGRATIONS[step](conn)
                conn.execute("DELETE FROM schema_version")
                conn.execute("INSERT INTO schema_version (version) VALUES (?)", (step + 1,))
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    def schema_version(self) -> int:
        """Return the version of the open file (0 for a new, empty file)."""
        with self._lock:
            row = self._conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
        return int(row[0]) if row and row[0] is not None else 0

    def close(self) -> None:
        """Close the file. Everything added so far is already saved."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> HistoryStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- writing --------------------------------------------------------------

    def start_session(
        self,
        target_id: str,
        simulated_range_m: float,
        shooter_distance_m: float,
        display_name: str,
        started_at: str | datetime | None = None,
        *,
        target_name: str | None = None,
        notes: str = "",
        mode: str = "static",
        pattern: str = "",
        speed_mm_s: float = 0.0,
    ) -> int:
        """Save a new session and return its id.

        ``started_at`` defaults to now. ``target_name`` defaults to the name of
        the target with that id, or the id itself if the target is not known.

        ``mode`` is "static", "moving" or "jump". ``pattern`` ("sweep" or
        "drift") and ``speed_mm_s`` (the nominal target speed on the glass)
        describe a moving session; leave them at "" and 0 for the other two.
        Raises ``HistoryError`` for a mode that is none of the three.
        """
        if mode not in TRAINING_MODES:
            raise HistoryError(
                f"Unknown training mode {mode!r}: use one of {', '.join(TRAINING_MODES)}"
            )
        if started_at is None:
            started = now_iso()
        elif isinstance(started_at, datetime):
            started = started_at.astimezone().isoformat(timespec="seconds")
        else:
            started = str(started_at)
        name = target_name if target_name is not None else _target_name(target_id)
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO sessions (started_at, target_id, target_name, simulated_range_m,"
                " shooter_distance_m, display_name, notes, mode, pattern, speed_mm_s)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    started,
                    target_id,
                    name,
                    float(simulated_range_m),
                    float(shooter_distance_m),
                    display_name,
                    notes,
                    mode,
                    str(pattern),
                    float(speed_mm_s),
                ),
            )
            return int(cursor.lastrowid)

    def add_shot(self, session_id: int, shot: Shot) -> None:
        """Save one shot at once. Raises ``SessionNotFoundError`` for an unknown session.

        The shot's own ``mode``, ``pattern``, ``speed_mm_s``, ``target_x`` and
        ``target_y`` are saved with it, as given.
        """
        score = shot.score
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT INTO shots (session_id, seq, t_s, screen_x, screen_y, x_mm, y_mm,"
                    " radius_mm, hit, zone, points, source, mode, pattern, speed_mm_s,"
                    " target_x, target_y)"
                    " VALUES (?,"
                    " (SELECT COALESCE(MAX(seq), 0) + 1 FROM shots WHERE session_id = ?),"
                    " ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        session_id,
                        session_id,
                        float(shot.t),
                        float(shot.screen_x),
                        float(shot.screen_y),
                        float(score.x_mm),
                        float(score.y_mm),
                        float(score.radius_mm),
                        1 if score.hit else 0,
                        score.zone,
                        int(score.points),
                        shot.source,
                        str(shot.mode),
                        str(shot.pattern),
                        float(shot.speed_mm_s),
                        None if shot.target_x is None else float(shot.target_x),
                        None if shot.target_y is None else float(shot.target_y),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                if not self._session_exists(session_id):
                    raise SessionNotFoundError(f"No session with id {session_id}") from exc
                raise HistoryError(f"Could not save the shot: {exc}") from exc

    def end_session(self, session_id: int) -> None:
        """Mark a session as ended now. Ending it twice keeps the first time."""
        with self._lock:
            if not self._session_exists(session_id):
                raise SessionNotFoundError(f"No session with id {session_id}")
            self._conn.execute(
                "UPDATE sessions SET ended_at = ? WHERE id = ? AND ended_at IS NULL",
                (now_iso(), session_id),
            )

    def set_notes(self, session_id: int, notes: str) -> None:
        """Replace a session's notes."""
        with self._lock:
            if not self._session_exists(session_id):
                raise SessionNotFoundError(f"No session with id {session_id}")
            self._conn.execute("UPDATE sessions SET notes = ? WHERE id = ?", (notes, session_id))

    def delete_session(self, session_id: int) -> bool:
        """Delete a session and its shots for good. Returns False if there was none.

        Only call this from an explicit user action that has been confirmed in the UI.
        """
        with self._lock:
            cursor = self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cursor.rowcount > 0

    # -- reading --------------------------------------------------------------

    def list_sessions(
        self,
        include_test: bool = False,
        include_empty: bool = False,
        mode: str | None = None,
    ) -> list[SessionSummary]:
        """Return the sessions, newest first.

        Sessions with no shots are left out unless ``include_empty``; sessions
        with only mouse or sim shots are left out unless ``include_test``.
        ``mode`` keeps only the sessions of one mode ("static", "moving" or
        "jump"); None or "all" keeps every mode. Any other word raises
        ``ValueError``.
        """
        only = _check_mode_filter(mode)
        summaries = self._summaries()
        kept = [
            s
            for s in summaries
            if (include_empty or s.shots > 0)
            and (include_test or not s.test_only)
            and (only is None or s.mode == only)
        ]
        kept.sort(key=_date_key, reverse=True)
        return kept

    def count_test_only_sessions(self) -> int:
        """Return how many sessions hold only test shots (hidden from the default list)."""
        return sum(1 for s in self._summaries() if s.test_only)

    def get_session(self, session_id: int) -> SessionDetail:
        """Return one session with its shots in order. Raises ``SessionNotFoundError``."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if row is None:
                raise SessionNotFoundError(f"No session with id {session_id}")
            shot_rows = self._conn.execute(
                "SELECT * FROM shots WHERE session_id = ? ORDER BY seq", (session_id,)
            ).fetchall()
        shots = [
            Shot(
                t=r["t_s"],
                screen_x=r["screen_x"],
                screen_y=r["screen_y"],
                score=ScoreResult(
                    hit=bool(r["hit"]),
                    zone=r["zone"],
                    points=r["points"],
                    x_mm=r["x_mm"],
                    y_mm=r["y_mm"],
                    radius_mm=r["radius_mm"],
                ),
                source=r["source"],
                mode=r["mode"],
                pattern=r["pattern"],
                speed_mm_s=r["speed_mm_s"],
                target_x=r["target_x"],
                target_y=r["target_y"],
            )
            for r in shot_rows
        ]
        return SessionDetail(summary=_summarise(row, shot_rows), shots=shots)

    def trends(self, include_test: bool = False, mode: str | None = None) -> list[TrendPoint]:
        """Return one point per session that has shots, oldest first.

        ``mode`` works as in ``list_sessions``: one mode, or None or "all" for every mode.
        """
        sessions = self.list_sessions(include_test=include_test, mode=mode)
        sessions.reverse()
        return [
            TrendPoint(
                session_id=s.id,
                started_at=s.started_at,
                shots=s.shots,
                hit_rate=s.hits / s.shots,
                extreme_spread_mm=s.extreme_spread_mm,
                mean_radius_mm=s.mean_radius_mm,
                points_per_shot=s.points / s.shots,
                mode=s.mode,
                pattern=s.pattern,
                speed_mm_s=s.speed_mm_s,
            )
            for s in sessions
        ]

    def export_csv(self, path: Path | str) -> int:
        """Write every shot (test shots too) to a CSV file, one row each.

        Returns the number of shots written. Columns are ``CSV_COLUMNS``.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT s.id AS session_id, s.started_at, s.ended_at, s.target_id, s.target_name,"
                " s.simulated_range_m, s.shooter_distance_m, s.display_name, s.mode, s.pattern,"
                " s.speed_mm_s, h.seq, h.t_s,"
                " h.screen_x, h.screen_y, h.x_mm, h.y_mm, h.radius_mm, h.hit, h.zone, h.points,"
                " h.source, h.mode AS shot_mode, h.pattern AS shot_pattern,"
                " h.speed_mm_s AS shot_speed_mm_s, h.target_x, h.target_y"
                " FROM shots h JOIN sessions s ON s.id = h.session_id"
                " ORDER BY s.id, h.seq"
            ).fetchall()
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_COLUMNS)
            for row in rows:
                writer.writerow(["" if row[c] is None else row[c] for c in CSV_COLUMNS])
        return len(rows)

    # -- helpers --------------------------------------------------------------

    def _session_exists(self, session_id: int) -> bool:
        row = self._conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return row is not None

    def _summaries(self) -> list[SessionSummary]:
        with self._lock:
            session_rows = self._conn.execute("SELECT * FROM sessions ORDER BY id").fetchall()
            shot_rows = self._conn.execute(
                "SELECT session_id, x_mm, y_mm, hit, points, source FROM shots"
                " ORDER BY session_id, seq"
            ).fetchall()
        by_session: dict[int, list[sqlite3.Row]] = {}
        for row in shot_rows:
            by_session.setdefault(row["session_id"], []).append(row)
        return [_summarise(row, by_session.get(row["id"], [])) for row in session_rows]


def _summarise(session: sqlite3.Row, shots: Sequence[sqlite3.Row]) -> SessionSummary:
    spread, mean_radius, centre = _group([(r["x_mm"], r["y_mm"]) for r in shots])
    return SessionSummary(
        id=session["id"],
        started_at=session["started_at"],
        ended_at=session["ended_at"],
        target_id=session["target_id"],
        target_name=session["target_name"],
        simulated_range_m=session["simulated_range_m"],
        shooter_distance_m=session["shooter_distance_m"],
        display_name=session["display_name"],
        notes=session["notes"],
        shots=len(shots),
        hits=sum(1 for r in shots if r["hit"]),
        points=sum(r["points"] for r in shots),
        extreme_spread_mm=spread,
        mean_radius_mm=mean_radius,
        group_centre_mm=centre,
        test_only=bool(shots) and all(r["source"] in TEST_SOURCES for r in shots),
        mode=session["mode"],
        pattern=session["pattern"],
        speed_mm_s=session["speed_mm_s"],
    )


def _date_key(summary: SessionSummary) -> tuple[float, int]:
    parsed = parse_iso(summary.started_at)
    return (parsed.timestamp() if parsed is not None else 0.0, summary.id)


def _target_name(target_id: str) -> str:
    """Return the display name of a target, or its id if the target is not known."""
    try:
        from dryfire.targets import get_target

        return str(get_target(target_id).name)
    except Exception:  # noqa: BLE001 - a missing or broken target must not stop a session
        return target_id


def main(argv: Sequence[str] | None = None) -> int:
    """Command line: ``python -m dryfire.history --export shots.csv``."""
    parser = argparse.ArgumentParser(description="Dry-fire trainer history (local file only).")
    parser.add_argument("--export", metavar="CSV", help="write every shot to this CSV file")
    parser.add_argument("--db", metavar="PATH", help="history file (default: the app's own)")
    args = parser.parse_args(argv)
    with HistoryStore(Path(args.db) if args.db else None) as store:
        if args.export:
            count = store.export_csv(args.export)
            print(f"Wrote {count} shots to {args.export}")
        else:
            sessions = store.list_sessions(include_test=True)
            print(f"{store.path}: {len(sessions)} sessions with shots")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
