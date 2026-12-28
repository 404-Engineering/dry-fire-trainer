"""Tests for the SQLite history store (tmp database, no display)."""

from __future__ import annotations

import csv
import math
import sqlite3
from pathlib import Path

import pytest

from dryfire import history
from dryfire.history import HistoryError, HistoryStore, SessionNotFoundError
from dryfire.types import ScoreResult, Shot


def make_shot(
    x_mm: float,
    y_mm: float,
    *,
    hit: bool = True,
    points: int = 10,
    zone: str | None = None,
    source: str = "camera",
    t: float = 1.0,
) -> Shot:
    return Shot(
        t=t,
        screen_x=1280 + x_mm * 2,
        screen_y=720 - y_mm * 2,
        score=ScoreResult(
            hit=hit,
            zone=zone if zone is not None else (str(points) if hit else "miss"),
            points=points if hit else 0,
            x_mm=x_mm,
            y_mm=y_mm,
            radius_mm=math.hypot(x_mm, y_mm),
        ),
        source=source,
    )


def start(store: HistoryStore, started_at: str | None = None, **kwargs) -> int:
    return store.start_session(
        kwargs.pop("target_id", "bullseye"),
        kwargs.pop("simulated_range_m", 7.0),
        kwargs.pop("shooter_distance_m", 3.0),
        kwargs.pop("display_name", "monitor"),
        started_at,
        **kwargs,
    )


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "history.sqlite3"


@pytest.fixture
def store(db_path: Path):
    with HistoryStore(db_path) as opened:
        yield opened


def test_default_path_is_in_the_data_dir(data_dir: Path) -> None:
    with HistoryStore() as opened:
        assert opened.path == data_dir / "history.sqlite3"
    assert (data_dir / "history.sqlite3").exists()


def test_round_trip_survives_reopening(db_path: Path) -> None:
    shots = [
        make_shot(0.0, 0.0, points=10, zone="X", t=1.5),
        make_shot(30.0, 40.0, points=8, t=3.25),
        make_shot(-200.0, 15.5, hit=False, t=5.0),
    ]
    with HistoryStore(db_path) as first:
        sid = start(first, "2026-12-08T20:00:00+00:00", target_name="Bullseye", notes="first go")
        for shot in shots:
            first.add_shot(sid, shot)
        first.end_session(sid)

    with HistoryStore(db_path) as second:
        detail = second.get_session(sid)
        listed = second.list_sessions()

    assert detail.shots == shots
    summary = detail.summary
    assert summary == listed[0]
    assert summary.started_at == "2026-12-08T20:00:00+00:00"
    assert summary.finished and summary.ended_at is not None
    assert history.parse_iso(summary.ended_at).utcoffset() is not None
    assert (summary.target_id, summary.target_name) == ("bullseye", "Bullseye")
    assert (summary.simulated_range_m, summary.shooter_distance_m) == (7.0, 3.0)
    assert (summary.display_name, summary.notes) == ("monitor", "first go")
    assert (summary.shots, summary.hits, summary.points) == (3, 2, 18)
    assert summary.hit_rate == pytest.approx(2 / 3)
    assert summary.points_per_shot == pytest.approx(6.0)
    assert not summary.test_only


def test_each_shot_is_on_disk_at_once(store: HistoryStore, db_path: Path) -> None:
    sid = start(store)
    store.add_shot(sid, make_shot(1.0, 2.0))
    other = sqlite3.connect(db_path)
    try:
        rows = other.execute("SELECT session_id, seq, x_mm, y_mm FROM shots").fetchall()
    finally:
        other.close()
    assert rows == [(sid, 1, 1.0, 2.0)]


def test_unfinished_session_is_listed_and_marked(db_path: Path) -> None:
    with HistoryStore(db_path) as first:
        sid = start(first)
        first.add_shot(sid, make_shot(5.0, 5.0))
        # no end_session: as after a crash
    with HistoryStore(db_path) as second:
        (summary,) = second.list_sessions()
    assert summary.id == sid
    assert summary.ended_at is None
    assert not summary.finished
    assert summary.shots == 1


def test_end_session_twice_keeps_the_first_time(store: HistoryStore) -> None:
    sid = start(store)
    store.end_session(sid)
    with store._lock:
        store._conn.execute("UPDATE sessions SET ended_at = 'first' WHERE id = ?", (sid,))
    store.end_session(sid)
    assert store.get_session(sid).summary.ended_at == "first"


def test_empty_sessions_are_hidden_by_default(store: HistoryStore) -> None:
    empty = start(store)
    assert store.list_sessions() == []
    assert [s.id for s in store.list_sessions(include_empty=True)] == [empty]
    assert store.trends() == []
    summary = store.get_session(empty).summary
    assert summary.hit_rate is None and summary.extreme_spread_mm is None
    assert summary.group_centre_mm is None and not summary.test_only


def test_sessions_are_listed_newest_first(store: HistoryStore) -> None:
    middle = start(store, "2026-12-05T10:00:00+00:00")
    newest = start(store, "2026-12-08T10:00:00+00:00")
    # 09:30 at +02:00 is 07:30 UTC: the oldest, though its text sorts between the others.
    oldest = start(store, "2026-12-05T09:30:00+02:00")
    for sid in (middle, newest, oldest):
        store.add_shot(sid, make_shot(0.0, 0.0))
    assert [s.id for s in store.list_sessions()] == [newest, middle, oldest]
    assert [p.session_id for p in store.trends()] == [oldest, middle, newest]


def test_trend_maths_against_hand_computed_values(store: HistoryStore) -> None:
    sid = start(store, "2026-12-01T10:00:00+00:00", simulated_range_m=10.0)
    # A 30-40-50 triangle: centre (10, 40/3), radii 50/3, sqrt(5200)/3 and sqrt(7300)/3.
    store.add_shot(sid, make_shot(0.0, 0.0, points=10))
    store.add_shot(sid, make_shot(30.0, 0.0, points=7))
    store.add_shot(sid, make_shot(0.0, 40.0, hit=False))
    lone = start(store, "2026-12-02T10:00:00+00:00")
    store.add_shot(lone, make_shot(12.0, -3.0, points=9))

    first, second = store.trends()

    assert first.session_id == sid and first.shots == 3
    assert first.hit_rate == pytest.approx(2 / 3)
    assert first.points_per_shot == pytest.approx(17 / 3)
    assert first.extreme_spread_mm == pytest.approx(50.0)
    expected_mean_radius = (50 + math.sqrt(5200) + math.sqrt(7300)) / 9  # 23.06
    assert first.mean_radius_mm == pytest.approx(expected_mean_radius)

    summary = store.get_session(sid).summary
    assert summary.group_centre_mm == pytest.approx((10.0, 40 / 3))
    # 1 MOA at 10 m is 2.9089 mm, so 50 mm is 17.19 MOA.
    assert summary.extreme_spread_moa == pytest.approx(17.19, abs=0.01)

    # One shot has no group size, but it does have a hit rate.
    assert second.hit_rate == 1.0 and second.points_per_shot == 9.0
    assert second.extreme_spread_mm is None and second.mean_radius_mm is None


def test_mm_to_moa() -> None:
    assert history.mm_to_moa(29.089, 100.0) == pytest.approx(1.0, abs=1e-4)
    assert history.mm_to_moa(10.0, 0.0) is None


def test_fallback_group_matches_the_shared_one_when_present() -> None:
    points = [(0.0, 0.0), (30.0, 0.0), (0.0, 40.0)]
    spread, mean_radius, centre = history._fallback_group(points)
    assert spread == pytest.approx(50.0)
    assert centre == pytest.approx((10.0, 40 / 3))
    assert history._group(points)[0] == pytest.approx(spread)
    assert history._group(points)[1] == pytest.approx(mean_radius)


def test_test_shot_sessions_are_filtered(store: HistoryStore) -> None:
    real = start(store, "2026-12-01T10:00:00+00:00")
    store.add_shot(real, make_shot(1.0, 1.0, source="camera"))
    mouse = start(store, "2026-12-02T10:00:00+00:00")
    store.add_shot(mouse, make_shot(2.0, 2.0, source="mouse"))
    store.add_shot(mouse, make_shot(3.0, 3.0, source="sim"))
    mixed = start(store, "2026-12-03T10:00:00+00:00")
    store.add_shot(mixed, make_shot(4.0, 4.0, source="mouse"))
    store.add_shot(mixed, make_shot(5.0, 5.0, source="camera"))

    assert [s.id for s in store.list_sessions()] == [mixed, real]
    assert [s.id for s in store.list_sessions(include_test=True)] == [mixed, mouse, real]
    assert [p.session_id for p in store.trends()] == [real, mixed]
    assert [p.session_id for p in store.trends(include_test=True)] == [real, mouse, mixed]
    assert store.count_test_only_sessions() == 1
    assert store.get_session(mouse).summary.test_only
    assert [s.source for s in store.get_session(mouse).shots] == ["mouse", "sim"]


def test_migration_from_an_empty_file(db_path: Path) -> None:
    db_path.write_bytes(b"")
    with HistoryStore(db_path) as opened:
        assert opened.schema_version() == history.SCHEMA_VERSION == len(history.MIGRATIONS)
        sid = start(opened)
        opened.add_shot(sid, make_shot(0.0, 0.0))
        assert len(opened.list_sessions()) == 1


def test_a_later_migration_keeps_the_data(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    current = history.SCHEMA_VERSION
    with HistoryStore(db_path) as before:
        assert before.schema_version() == current
        sid = start(before)
        before.add_shot(sid, make_shot(7.0, -2.0, points=9))

    def add_split_time(conn: sqlite3.Connection) -> None:  # what a shot-timer phase might add
        conn.execute("ALTER TABLE shots ADD COLUMN split_s REAL")
        conn.execute("ALTER TABLE sessions ADD COLUMN drill_id TEXT NOT NULL DEFAULT ''")

    monkeypatch.setattr(history, "MIGRATIONS", [*history.MIGRATIONS, add_split_time])
    with HistoryStore(db_path) as after:
        assert after.schema_version() == current + 1
        detail = after.get_session(sid)
        assert detail.shots == [make_shot(7.0, -2.0, points=9)]
        columns = [r["name"] for r in after._conn.execute("PRAGMA table_info(shots)")]
        assert "split_s" in columns
        after.add_shot(sid, make_shot(1.0, 1.0))
        assert after.get_session(sid).summary.shots == 2
    # Opening again does not run the step twice.
    with HistoryStore(db_path) as again:
        assert again.schema_version() == current + 1


def test_failed_later_migration_changes_nothing(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = history.SCHEMA_VERSION
    with HistoryStore(db_path) as before:
        sid = start(before)
        before.add_shot(sid, make_shot(0.0, 0.0))

    def broken(conn: sqlite3.Connection) -> None:
        conn.execute("ALTER TABLE shots ADD COLUMN half_done REAL")
        conn.execute("ALTER TABLE no_such_table ADD COLUMN x REAL")

    monkeypatch.setattr(history, "MIGRATIONS", [*history.MIGRATIONS, broken])
    with pytest.raises(HistoryError):
        HistoryStore(db_path)
    monkeypatch.undo()
    with HistoryStore(db_path) as again:
        assert again.schema_version() == current
        columns = [r["name"] for r in again._conn.execute("PRAGMA table_info(shots)")]
        assert "half_done" not in columns
        assert again.get_session(sid).summary.shots == 1


def test_a_file_from_a_newer_app_is_refused_untouched(db_path: Path) -> None:
    with HistoryStore(db_path) as opened:
        with opened._lock:
            opened._conn.execute("UPDATE schema_version SET version = 99")
    with pytest.raises(HistoryError, match="newer"):
        HistoryStore(db_path)
    check = sqlite3.connect(db_path)
    try:
        assert check.execute("SELECT version FROM schema_version").fetchall() == [(99,)]
    finally:
        check.close()


# -- version 1 files (written before the moving-target modes) -------------------

# The version-1 schema, copied from the app as it was before version 2. Do not
# "tidy" this to match the current code: the point is to open a real old file.
V1_SCHEMA = """
CREATE TABLE schema_version (version INTEGER NOT NULL);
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
);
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
);
INSERT INTO schema_version (version) VALUES (1);
"""

V1_SESSIONS = [
    # id, started_at, ended_at, target_id, target_name, range, distance, display, notes
    (1, "2026-12-01T19:00:00+00:00", "2026-12-01T19:20:00+00:00", "bullseye", "Bullseye",
     7.0, 3.0, "monitor", "first evening"),
    (2, "2026-12-03T19:00:00+00:00", None, "ipsc", "IPSC", 10.0, 2.5, "tv", ""),
    (5, "2026-12-05T08:30:00+00:00", "2026-12-05T08:31:00+00:00", "bullseye", "Bullseye",
     7.0, 3.0, "monitor", "mouse practice"),
]  # fmt: skip
V1_SHOTS = [
    # session_id, seq, t_s, screen_x, screen_y, x_mm, y_mm, radius_mm, hit, zone, points, source
    (1, 1, 1.5, 1280.0, 720.0, 0.0, 0.0, 0.0, 1, "X", 10, "camera"),
    (1, 2, 3.25, 1340.5, 640.25, 30.0, 40.0, 50.0, 1, "8", 8, "camera"),
    (1, 3, 5.0, 880.0, 689.0, -200.0, 15.5, 200.6, 0, "miss", 0, "camera"),
    (2, 1, 0.8, 1300.0, 700.0, 12.0, -3.0, 12.37, 1, "A", 5, "camera"),
    (5, 1, 2.0, 100.0, 200.0, 5.0, 5.0, 7.07, 1, "9", 9, "mouse"),
    (5, 2, 4.0, 110.0, 210.0, 6.0, 4.0, 7.21, 1, "9", 9, "sim"),
]


def make_v1_file(path: Path) -> None:
    """Write a history file exactly as the version-1 app left it, with data in it."""
    conn = sqlite3.connect(path)
    try:
        conn.executescript(V1_SCHEMA)
        conn.executemany("INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", V1_SESSIONS)
        conn.executemany(
            "INSERT INTO shots (session_id, seq, t_s, screen_x, screen_y, x_mm, y_mm, radius_mm,"
            " hit, zone, points, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            V1_SHOTS,
        )
        conn.commit()
    finally:
        conn.close()


def raw_rows(path: Path, sql: str) -> list[tuple]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


OLD_SESSION_COLUMNS = (
    "id, started_at, ended_at, target_id, target_name, simulated_range_m,"
    " shooter_distance_m, display_name, notes"
)
OLD_SHOT_COLUMNS = (
    "session_id, seq, t_s, screen_x, screen_y, x_mm, y_mm, radius_mm, hit, zone, points, source"
)


def test_version_1_file_migrates_with_every_old_value_intact(db_path: Path) -> None:
    make_v1_file(db_path)
    shot_ids_before = raw_rows(db_path, "SELECT id, session_id, seq FROM shots ORDER BY id")

    with HistoryStore(db_path) as opened:
        assert opened.schema_version() == 2
        listed = opened.list_sessions(include_test=True)
        details = {s[0]: opened.get_session(s[0]) for s in V1_SESSIONS}

    # The stored rows: every old column as it was, every new one at its default.
    assert raw_rows(db_path, f"SELECT {OLD_SESSION_COLUMNS} FROM sessions ORDER BY id") == (
        V1_SESSIONS
    )
    assert raw_rows(db_path, f"SELECT {OLD_SHOT_COLUMNS} FROM shots ORDER BY id") == V1_SHOTS
    assert raw_rows(db_path, "SELECT id, session_id, seq FROM shots ORDER BY id") == (
        shot_ids_before
    )
    assert raw_rows(db_path, "SELECT DISTINCT mode, pattern, speed_mm_s FROM sessions") == [
        ("static", "", 0.0)
    ]
    assert raw_rows(
        db_path, "SELECT DISTINCT mode, pattern, speed_mm_s, target_x, target_y FROM shots"
    ) == [("static", "", 0.0, None, None)]
    assert raw_rows(db_path, "SELECT version FROM schema_version") == [(2,)]

    # The same through the store: old sessions read as static, newest first.
    assert [s.id for s in listed] == [5, 2, 1]
    for row in V1_SESSIONS:
        summary = details[row[0]].summary
        assert (
            summary.id,
            summary.started_at,
            summary.ended_at,
            summary.target_id,
            summary.target_name,
            summary.simulated_range_m,
            summary.shooter_distance_m,
            summary.display_name,
            summary.notes,
        ) == row
        assert (summary.mode, summary.pattern, summary.speed_mm_s) == ("static", "", 0.0)
        expected_shots = [
            Shot(
                t=s[2],
                screen_x=s[3],
                screen_y=s[4],
                score=ScoreResult(
                    hit=bool(s[8]), zone=s[9], points=s[10], x_mm=s[5], y_mm=s[6], radius_mm=s[7]
                ),
                source=s[11],
            )
            for s in V1_SHOTS
            if s[0] == row[0]
        ]
        assert details[row[0]].shots == expected_shots
        for shot in details[row[0]].shots:
            assert (shot.mode, shot.pattern, shot.speed_mm_s) == ("static", "", 0.0)
            assert shot.target_x is None and shot.target_y is None
    first = details[1].summary
    assert (first.shots, first.hits, first.points) == (3, 2, 18)
    assert not details[2].summary.finished
    assert details[5].summary.test_only


def test_version_1_file_takes_new_sessions_after_migrating(db_path: Path) -> None:
    make_v1_file(db_path)
    with HistoryStore(db_path) as opened:
        opened.add_shot(1, make_shot(1.0, 1.0))  # an old session can still take a shot
        new = start(opened, mode="moving", pattern="sweep", speed_mm_s=100.0)
        assert new > 5  # ids carry on after the old ones
        opened.add_shot(new, moving_shot(3.0, 4.0))
        assert opened.get_session(1).summary.shots == 4
        assert opened.get_session(new).summary.mode == "moving"
        assert [s.id for s in opened.list_sessions(include_test=True, mode="static")] == [5, 2, 1]


def test_opening_a_migrated_file_again_does_not_migrate_twice(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_v1_file(db_path)
    runs: list[int] = []
    real = history.MIGRATIONS[1]

    def counted(conn: sqlite3.Connection) -> None:
        runs.append(1)
        real(conn)

    monkeypatch.setattr(history, "MIGRATIONS", [history.MIGRATIONS[0], counted])
    for _ in range(3):
        with HistoryStore(db_path) as opened:
            assert opened.schema_version() == 2
    assert len(runs) == 1
    assert raw_rows(db_path, "SELECT version FROM schema_version") == [(2,)]
    assert raw_rows(db_path, f"SELECT {OLD_SHOT_COLUMNS} FROM shots ORDER BY id") == V1_SHOTS
    shot_columns = [r[1] for r in raw_rows(db_path, "PRAGMA table_info(shots)")]
    assert shot_columns.count("mode") == 1


def test_migration_to_2_that_fails_part_way_leaves_a_usable_version_1_file(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_v1_file(db_path)
    schema_before = raw_rows(db_path, "SELECT name, sql FROM sqlite_master ORDER BY name")

    def fails_part_way(conn: sqlite3.Connection) -> None:
        # The first real statements of the version-2 step, then a failure.
        conn.execute("ALTER TABLE sessions ADD COLUMN mode TEXT NOT NULL DEFAULT 'static'")
        conn.execute("ALTER TABLE shots ADD COLUMN mode TEXT NOT NULL DEFAULT 'static'")
        conn.execute("UPDATE shots SET x_mm = 999")
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(history, "MIGRATIONS", [history.MIGRATIONS[0], fails_part_way])
    with pytest.raises(HistoryError):
        HistoryStore(db_path)

    # Nothing of the half-done step is in the file: it is still a whole version-1 file.
    assert raw_rows(db_path, "SELECT name, sql FROM sqlite_master ORDER BY name") == schema_before
    assert raw_rows(db_path, "SELECT version FROM schema_version") == [(1,)]
    assert raw_rows(db_path, f"SELECT {OLD_SESSION_COLUMNS} FROM sessions ORDER BY id") == (
        V1_SESSIONS
    )
    assert raw_rows(db_path, f"SELECT {OLD_SHOT_COLUMNS} FROM shots ORDER BY id") == V1_SHOTS

    # Usable as version 1: the version-1 app (only the first step) opens and writes it...
    monkeypatch.setattr(history, "MIGRATIONS", [history.MIGRATIONS[0]])
    with HistoryStore(db_path) as v1_app:
        assert v1_app.schema_version() == 1
        v1_app._conn.execute(
            "INSERT INTO shots (session_id, seq, t_s, screen_x, screen_y, x_mm, y_mm, radius_mm,"
            " hit, zone, points, source) VALUES (2, 2, 1.0, 0, 0, 1.0, 1.0, 1.41, 1, 'A', 5,"
            " 'camera')"
        )
    # ...and the real step then migrates it cleanly at the next start.
    monkeypatch.undo()
    with HistoryStore(db_path) as opened:
        assert opened.schema_version() == 2
        assert opened.get_session(1).summary.shots == 3
        assert opened.get_session(2).summary.shots == 2
        assert opened.get_session(2).summary.mode == "static"


def test_migration_that_fails_with_a_plain_error_also_rolls_back(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_v1_file(db_path)

    def fails(conn: sqlite3.Connection) -> None:
        conn.execute("ALTER TABLE sessions ADD COLUMN mode TEXT NOT NULL DEFAULT 'static'")
        raise RuntimeError("not a database error")

    monkeypatch.setattr(history, "MIGRATIONS", [history.MIGRATIONS[0], fails])
    with pytest.raises(RuntimeError):
        HistoryStore(db_path)
    monkeypatch.undo()
    session_columns = [r[1] for r in raw_rows(db_path, "PRAGMA table_info(sessions)")]
    assert "mode" not in session_columns
    with HistoryStore(db_path) as opened:
        assert opened.schema_version() == 2
        assert len(opened.list_sessions(include_test=True)) == 3


def test_a_version_3_file_is_refused_untouched(db_path: Path) -> None:
    make_v1_file(db_path)
    with HistoryStore(db_path):
        pass
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("UPDATE schema_version SET version = 3")
        conn.execute("ALTER TABLE shots ADD COLUMN from_the_future TEXT")
        conn.commit()
    finally:
        conn.close()
    schema = raw_rows(db_path, "SELECT name, sql FROM sqlite_master ORDER BY name")
    with pytest.raises(HistoryError, match="newer"):
        HistoryStore(db_path)
    assert raw_rows(db_path, "SELECT version FROM schema_version") == [(3,)]
    assert raw_rows(db_path, "SELECT name, sql FROM sqlite_master ORDER BY name") == schema
    assert raw_rows(db_path, f"SELECT {OLD_SHOT_COLUMNS} FROM shots ORDER BY id") == V1_SHOTS


# -- moving and jump sessions ---------------------------------------------------


def moving_shot(
    x_mm: float,
    y_mm: float,
    *,
    mode: str = "moving",
    pattern: str = "sweep",
    speed_mm_s: float = 100.0,
    target: tuple[float, float] | None = (900.0, 500.0),
    **kwargs,
) -> Shot:
    base = make_shot(x_mm, y_mm, **kwargs)
    return Shot(
        t=base.t,
        screen_x=base.screen_x,
        screen_y=base.screen_y,
        score=base.score,
        source=base.source,
        mode=mode,
        pattern=pattern if mode == "moving" else "",
        speed_mm_s=speed_mm_s if mode == "moving" else 0.0,
        target_x=None if target is None else target[0],
        target_y=None if target is None else target[1],
    )


def test_start_session_defaults_to_static(store: HistoryStore) -> None:
    sid = start(store)
    store.add_shot(sid, make_shot(0.0, 0.0))
    summary = store.get_session(sid).summary
    assert (summary.mode, summary.pattern, summary.speed_mm_s) == ("static", "", 0.0)
    (shot,) = store.get_session(sid).shots
    assert (shot.mode, shot.pattern, shot.speed_mm_s) == ("static", "", 0.0)
    assert shot.target_x is None and shot.target_y is None


def test_moving_and_jump_sessions_round_trip(db_path: Path) -> None:
    moving_shots = [
        moving_shot(0.0, 0.0, pattern="drift", speed_mm_s=55.5, target=(400.25, 300.5), t=1.0),
        moving_shot(10.0, -5.0, pattern="drift", speed_mm_s=55.5, target=(1900.0, 310.0), t=2.0),
    ]
    jump_shots = [
        moving_shot(1.0, 2.0, mode="jump", target=(2000.0, 250.0), t=1.0),
        moving_shot(-3.0, 4.0, mode="jump", target=(600.0, 1100.0), hit=False, t=2.5),
    ]
    with HistoryStore(db_path) as first:
        moving = start(first, mode="moving", pattern="drift", speed_mm_s=55.5)
        jump = start(first, mode="jump")
        for shot in moving_shots:
            first.add_shot(moving, shot)
        for shot in jump_shots:
            first.add_shot(jump, shot)

    with HistoryStore(db_path) as second:
        moving_detail = second.get_session(moving)
        jump_detail = second.get_session(jump)
        listed = {s.id: s for s in second.list_sessions()}

    assert moving_detail.shots == moving_shots
    assert jump_detail.shots == jump_shots
    summary = moving_detail.summary
    assert (summary.mode, summary.pattern, summary.speed_mm_s) == ("moving", "drift", 55.5)
    assert listed[moving] == summary
    summary = jump_detail.summary
    assert (summary.mode, summary.pattern, summary.speed_mm_s) == ("jump", "", 0.0)
    assert listed[jump] == summary
    assert [(s.target_x, s.target_y) for s in jump_detail.shots] == [
        (2000.0, 250.0),
        (600.0, 1100.0),
    ]


def test_start_session_refuses_an_unknown_mode(store: HistoryStore) -> None:
    with pytest.raises(HistoryError, match="mode"):
        start(store, mode="Moving")
    assert store.list_sessions(include_empty=True) == []


def test_group_figures_ignore_where_the_target_was(store: HistoryStore) -> None:
    """Hit positions are target mm from the target centre, wherever the target was."""
    points = [(0.0, 0.0, True), (30.0, 0.0, True), (0.0, 40.0, False)]
    spots = [(300.0, 200.0), (2200.0, 1300.0), (1280.0, 720.0)]
    static = start(store, "2026-12-01T10:00:00+00:00")
    moving = start(store, "2026-12-02T10:00:00+00:00", mode="moving", pattern="sweep",
                   speed_mm_s=200.0)  # fmt: skip
    jump = start(store, "2026-12-03T10:00:00+00:00", mode="jump")
    for (x, y, hit), spot in zip(points, spots, strict=True):
        store.add_shot(static, make_shot(x, y, hit=hit))
        store.add_shot(moving, moving_shot(x, y, hit=hit, speed_mm_s=200.0, target=spot))
        store.add_shot(jump, moving_shot(x, y, hit=hit, mode="jump", target=spot))

    reference = store.get_session(static).summary
    assert reference.extreme_spread_mm == pytest.approx(50.0)
    assert reference.group_centre_mm == pytest.approx((10.0, 40 / 3))
    for sid in (moving, jump):
        summary = store.get_session(sid).summary
        assert summary.extreme_spread_mm == reference.extreme_spread_mm
        assert summary.mean_radius_mm == reference.mean_radius_mm
        assert summary.group_centre_mm == reference.group_centre_mm
        assert (summary.shots, summary.hits, summary.points) == (
            reference.shots,
            reference.hits,
            reference.points,
        )
        assert [(s.score.x_mm, s.score.y_mm) for s in store.get_session(sid).shots] == [
            (x, y) for x, y, _ in points
        ]


def fill_three_modes(store: HistoryStore) -> tuple[int, int, int, int]:
    static = start(store, "2026-12-01T10:00:00+00:00")
    moving = start(store, "2026-12-02T10:00:00+00:00", mode="moving", pattern="sweep",
                   speed_mm_s=100.0)  # fmt: skip
    jump = start(store, "2026-12-03T10:00:00+00:00", mode="jump")
    moving_test = start(store, "2026-12-04T10:00:00+00:00", mode="moving", pattern="drift",
                        speed_mm_s=50.0)  # fmt: skip
    store.add_shot(static, make_shot(1.0, 1.0))
    store.add_shot(moving, moving_shot(2.0, 2.0))
    store.add_shot(jump, moving_shot(3.0, 3.0, mode="jump"))
    store.add_shot(moving_test, moving_shot(4.0, 4.0, pattern="drift", source="mouse"))
    return static, moving, jump, moving_test


def test_list_sessions_filters_by_mode(store: HistoryStore) -> None:
    static, moving, jump, moving_test = fill_three_modes(store)

    def ids(**kwargs) -> list[int]:
        return [s.id for s in store.list_sessions(**kwargs)]

    assert ids() == ids(mode=None) == ids(mode="all") == [jump, moving, static]
    assert ids(mode="static") == [static]
    assert ids(mode="moving") == [moving]
    assert ids(mode="jump") == [jump]
    assert ids(mode="moving", include_test=True) == [moving_test, moving]
    empty_jump = start(store, mode="jump")
    assert ids(mode="jump", include_empty=True) == [empty_jump, jump]
    with pytest.raises(ValueError, match="mode"):
        store.list_sessions(mode="sideways")
    assert set(history.MODE_FILTERS) == {"all", "static", "moving", "jump"}


def test_trends_carry_the_mode_and_filter_by_it(store: HistoryStore) -> None:
    static, moving, jump, moving_test = fill_three_modes(store)

    points = store.trends()
    assert [(p.session_id, p.mode, p.pattern, p.speed_mm_s) for p in points] == [
        (static, "static", "", 0.0),
        (moving, "moving", "sweep", 100.0),
        (jump, "jump", "", 0.0),
    ]
    assert [p.session_id for p in store.trends(mode="all")] == [static, moving, jump]
    assert [p.session_id for p in store.trends(mode="static")] == [static]
    assert [p.session_id for p in store.trends(mode="jump")] == [jump]
    assert [p.session_id for p in store.trends(include_test=True, mode="moving")] == [
        moving,
        moving_test,
    ]
    with pytest.raises(ValueError):
        store.trends(mode="sideways")


def test_export_csv_has_the_mode_columns(store: HistoryStore, tmp_path: Path) -> None:
    static = start(store, "2026-12-01T10:00:00+00:00")
    store.add_shot(static, make_shot(1.0, 1.0))
    moving = start(store, "2026-12-02T10:00:00+00:00", mode="moving", pattern="sweep",
                   speed_mm_s=100.0)  # fmt: skip
    store.add_shot(moving, moving_shot(2.0, 2.0, target=(900.5, 500.0)))
    jump = start(store, "2026-12-03T10:00:00+00:00", mode="jump")
    store.add_shot(jump, moving_shot(3.0, 3.0, mode="jump", target=(2000.0, 250.0)))

    out = tmp_path / "shots.csv"
    assert store.export_csv(out) == 3
    with open(out, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = [dict(zip(header, line, strict=True)) for line in reader]

    assert header == list(history.CSV_COLUMNS)
    assert len(set(header)) == len(header)
    # The new columns close the session part and the shot part.
    assert header[header.index("display_name") + 1 : header.index("seq")] == [
        "mode",
        "pattern",
        "speed_mm_s",
    ]
    assert header[header.index("source") + 1 :] == [
        "shot_mode",
        "shot_pattern",
        "shot_speed_mm_s",
        "target_x",
        "target_y",
    ]
    old, moved, jumped = rows
    assert (old["mode"], old["pattern"], float(old["speed_mm_s"])) == ("static", "", 0.0)
    assert (old["shot_mode"], old["target_x"], old["target_y"]) == ("static", "", "")
    assert (moved["mode"], moved["pattern"], float(moved["speed_mm_s"])) == (
        "moving",
        "sweep",
        100.0,
    )
    assert (moved["shot_mode"], moved["shot_pattern"]) == ("moving", "sweep")
    assert float(moved["shot_speed_mm_s"]) == 100.0
    assert (float(moved["target_x"]), float(moved["target_y"])) == (900.5, 500.0)
    assert (jumped["mode"], jumped["shot_mode"], jumped["shot_pattern"]) == ("jump", "jump", "")
    assert (float(jumped["target_x"]), float(jumped["target_y"])) == (2000.0, 250.0)


def test_a_file_that_is_not_a_database_raises_history_error(db_path: Path) -> None:
    db_path.write_text("this is not a database, it is a text file " * 40)
    with pytest.raises(HistoryError):
        HistoryStore(db_path)


def test_export_csv(store: HistoryStore, tmp_path: Path) -> None:
    first = start(store, "2026-12-01T10:00:00+00:00", target_name="Bullseye")
    store.add_shot(first, make_shot(1.5, -2.5, points=9, t=0.75))
    store.add_shot(first, make_shot(300.0, 0.0, hit=False, source="mouse"))
    second = start(store, "2026-12-02T10:00:00+00:00", target_name="Bullseye")
    store.add_shot(second, make_shot(0.0, 0.0, zone="X", source="sim"))
    start(store)  # no shots: no rows

    out = tmp_path / "shots.csv"
    assert store.export_csv(out) == 3

    with open(out, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0].keys()) == list(history.CSV_COLUMNS)
    assert [(r["session_id"], r["seq"]) for r in rows] == [
        (str(first), "1"),
        (str(first), "2"),
        (str(second), "1"),
    ]
    assert rows[0]["started_at"] == "2026-12-01T10:00:00+00:00"
    assert rows[0]["ended_at"] == ""
    assert rows[0]["target_name"] == "Bullseye"
    assert (float(rows[0]["x_mm"]), float(rows[0]["y_mm"])) == (1.5, -2.5)
    assert (rows[0]["hit"], rows[0]["zone"], rows[0]["points"]) == ("1", "9", "9")
    assert float(rows[0]["t_s"]) == 0.75
    assert (rows[1]["hit"], rows[1]["zone"], rows[1]["source"]) == ("0", "miss", "mouse")
    assert (rows[2]["zone"], rows[2]["source"]) == ("X", "sim")


def test_export_command(db_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    with HistoryStore(db_path) as opened:
        opened.add_shot(start(opened), make_shot(0.0, 0.0))
    out = tmp_path / "out.csv"
    assert history.main(["--db", str(db_path), "--export", str(out)]) == 0
    assert "Wrote 1 shots" in capsys.readouterr().out
    assert len(out.read_text().splitlines()) == 2


def test_delete_session(store: HistoryStore, db_path: Path) -> None:
    keep = start(store)
    store.add_shot(keep, make_shot(0.0, 0.0))
    gone = start(store)
    store.add_shot(gone, make_shot(1.0, 1.0))
    store.add_shot(gone, make_shot(2.0, 2.0))

    assert store.delete_session(gone) is True
    assert store.delete_session(gone) is False
    assert [s.id for s in store.list_sessions()] == [keep]
    with pytest.raises(SessionNotFoundError):
        store.get_session(gone)
    with store._lock:
        left = store._conn.execute("SELECT DISTINCT session_id FROM shots").fetchall()
    assert [tuple(r) for r in left] == [(keep,)]
    # A new session never reuses the deleted id.
    assert start(store) > gone


def test_unknown_session_raises(store: HistoryStore) -> None:
    with pytest.raises(SessionNotFoundError):
        store.add_shot(999, make_shot(0.0, 0.0))
    with pytest.raises(SessionNotFoundError):
        store.end_session(999)
    with pytest.raises(SessionNotFoundError):
        store.get_session(999)
    with pytest.raises(SessionNotFoundError):
        store.set_notes(999, "x")


def test_set_notes_and_target_name_default(store: HistoryStore) -> None:
    sid = start(store, target_id="no-such-target")
    store.set_notes(sid, "grip felt loose")
    summary = store.get_session(sid).summary
    assert summary.notes == "grip felt loose"
    assert summary.target_name == "no-such-target"


def test_datetime_started_at_is_stored_with_an_offset(store: HistoryStore) -> None:
    from datetime import datetime

    sid = start(store, datetime(2026, 12, 8, 21, 5, 0))
    stored = store.get_session(sid).summary.started_at
    parsed = history.parse_iso(stored)
    assert parsed is not None and parsed.utcoffset() is not None
    assert (parsed.year, parsed.month, parsed.day, parsed.hour, parsed.minute) == (
        2026,
        12,
        8,
        21,
        5,
    )
