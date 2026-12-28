"""Tests for the history views: off-screen surfaces, dummy SDL driver, tmp database."""

from __future__ import annotations

import math
import os
import random
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402
import pytest  # noqa: E402

from dryfire import history_view  # noqa: E402
from dryfire.history import HistoryStore, TrendPoint  # noqa: E402
from dryfire.types import ScoreResult, Shot  # noqa: E402

SIZES = [(2560, 1440), (1920, 1080)]
MARK = (255, 0, 255)  # a colour the views never use


@pytest.fixture(autouse=True)
def _pygame():
    pygame.init()
    yield
    pygame.quit()


@pytest.fixture
def store(tmp_path: Path):
    with HistoryStore(tmp_path / "history.sqlite3") as opened:
        yield opened


def make_shot(x_mm: float, y_mm: float, hit: bool = True, source: str = "camera") -> Shot:
    return Shot(
        t=1.0,
        screen_x=0.0,
        screen_y=0.0,
        score=ScoreResult(
            hit=hit,
            zone="9" if hit else "miss",
            points=9 if hit else 0,
            x_mm=x_mm,
            y_mm=y_mm,
            radius_mm=math.hypot(x_mm, y_mm),
        ),
        source=source,
    )


def fill_sessions(
    store: HistoryStore, count: int, shots_each: int = 6, source: str = "camera"
) -> list[int]:
    rng = random.Random(5)
    ids = []
    for index in range(count):
        day = 1 + index % 28
        month = 11 + index // 28
        sid = store.start_session(
            "bullseye", 7.0, 3.0, "monitor", f"2026-{month:02d}-{day:02d}T19:30:00+00:00"
        )
        for number in range(shots_each):
            x, y = rng.gauss(0, 40), rng.gauss(0, 40)
            store.add_shot(sid, make_shot(x, y, hit=number % 4 != 3, source=source))
        if index % 5:
            store.end_session(sid)
        ids.append(sid)
    return ids


def changed_pixels(surface: pygame.Surface, rect: pygame.Rect) -> tuple[int, int]:
    """Count pixels no longer MARK inside ``rect`` and outside it."""
    pixels = pygame.surfarray.array3d(surface)
    is_mark = (pixels[:, :, 0] == 255) & (pixels[:, :, 1] == 0) & (pixels[:, :, 2] == 255)
    total_changed = int((~is_mark).sum())
    inside = ~is_mark[rect.left : rect.right, rect.top : rect.bottom]
    return int(inside.sum()), total_changed - int(inside.sum())


def distinct_colours(surface: pygame.Surface, rect: pygame.Rect) -> int:
    sub = pygame.surfarray.array3d(surface.subsurface(rect))
    return len({tuple(c) for c in sub.reshape(-1, 3)[::7]})


def key(key_code: int) -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN, key=key_code)


# -- draw_session_plot --------------------------------------------------------


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("shots", [0, 1, 30, 100])
def test_session_plot_draws_only_inside_its_rect(
    store: HistoryStore, size: tuple[int, int], shots: int
) -> None:
    (sid,) = fill_sessions(store, 1, shots_each=shots)
    detail = store.get_session(sid)
    surface = pygame.Surface(size)
    surface.fill(MARK)
    rect = pygame.Rect(100, 80, size[0] - 300, size[1] - 200)

    history_view.draw_session_plot(surface, rect, detail)

    inside, outside = changed_pixels(surface, rect)
    assert inside == rect.width * rect.height
    assert outside == 0
    assert distinct_colours(surface, rect) > 3


def test_session_plot_shows_each_shot(store: HistoryStore) -> None:
    empty = store.start_session("bullseye", 7.0, 3.0, "monitor")
    full = store.start_session("bullseye", 7.0, 3.0, "monitor")
    for x, y, hit in [(0, 0, True), (30, 40, True), (-60, 20, False)]:
        store.add_shot(full, make_shot(x, y, hit))
    rect = pygame.Rect(0, 0, 1280, 720)
    without, with_shots = pygame.Surface(rect.size), pygame.Surface(rect.size)
    history_view.draw_session_plot(without, rect, store.get_session(empty))
    history_view.draw_session_plot(with_shots, rect, store.get_session(full))

    def count(surface: pygame.Surface, colour: tuple[int, int, int]) -> int:
        pixels = pygame.surfarray.array3d(surface)
        return int((pixels == colour).all(axis=2).sum())

    # The empty plot has only the legend's markers; the full one adds the shots.
    assert count(with_shots, history_view.COLOUR_SHOT_HIT) > count(
        without, history_view.COLOUR_SHOT_HIT
    )
    assert count(with_shots, history_view.COLOUR_SHOT_MISS) > count(
        without, history_view.COLOUR_SHOT_MISS
    )
    assert count(with_shots, history_view.COLOUR_GROUP) > count(without, history_view.COLOUR_GROUP)


def test_session_plot_with_unknown_target_falls_back_to_guides(
    store: HistoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(history_view, "_find_target", lambda target_id: None)
    sid = store.start_session("no-such-target", 7.0, 3.0, "monitor")
    store.add_shot(sid, make_shot(10, 10, source="mouse"))
    store.add_shot(sid, make_shot(5000, -5000, hit=False, source="mouse"))
    surface = pygame.Surface((1280, 720))
    history_view.draw_session_plot(surface, surface.get_rect(), store.get_session(sid))
    pixels = pygame.surfarray.array3d(surface)
    assert int((pixels == history_view.COLOUR_GRID).all(axis=2).sum()) > 200


def test_session_plot_survives_a_target_whose_draw_fails(
    store: HistoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken:
        size_mm = (200.0, 200.0)

        def draw(self, surface, centre_px, scale) -> None:
            raise RuntimeError("boom")

    monkeypatch.setattr(history_view, "_find_target", lambda target_id: Broken())
    (sid,) = fill_sessions(store, 1)
    surface = pygame.Surface((1280, 720))
    history_view.draw_session_plot(surface, surface.get_rect(), store.get_session(sid))


def test_session_plot_uses_the_target_when_there_is_one(
    store: HistoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    class Fake:
        size_mm = (200.0, 300.0)

        def draw(self, surface, centre_px, scale) -> None:
            calls.append((centre_px, scale))
            pygame.draw.circle(surface, (250, 250, 250), centre_px, 100 * scale)

    monkeypatch.setattr(history_view, "_find_target", lambda target_id: Fake())
    (sid,) = fill_sessions(store, 1)
    surface = pygame.Surface((1920, 1080))
    history_view.draw_session_plot(surface, surface.get_rect(), store.get_session(sid))
    assert len(calls) == 1
    assert calls[0][1] > 0


def test_tiny_rects_do_not_raise(store: HistoryStore) -> None:
    (sid,) = fill_sessions(store, 1)
    surface = pygame.Surface((400, 300))
    for rect in [(0, 0, 10, 10), (0, 0, 90, 90), (0, 0, 400, 61), (0, 0, 0, 0)]:
        history_view.draw_session_plot(surface, rect, store.get_session(sid))
        history_view.draw_trends(surface, rect, store.trends())


# -- draw_trends --------------------------------------------------------------


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("count", [0, 1, 30])
def test_trends_draw_only_inside_their_rect(
    store: HistoryStore, size: tuple[int, int], count: int
) -> None:
    fill_sessions(store, count)
    trends = store.trends()
    assert len(trends) == count
    surface = pygame.Surface(size)
    surface.fill(MARK)
    rect = pygame.Rect(60, 120, size[0] - 120, size[1] - 240)

    history_view.draw_trends(surface, rect, trends)

    inside, outside = changed_pixels(surface, rect)
    assert inside == rect.width * rect.height
    assert outside == 0
    pixels = pygame.surfarray.array3d(surface)
    series_1 = int((pixels == history_view.COLOUR_SERIES_1).all(axis=2).sum())
    series_2 = int((pixels == history_view.COLOUR_SERIES_2).all(axis=2).sum())
    if count:
        assert series_1 > 20 and series_2 > 20
    else:
        assert series_1 < 200  # only the legend's swatch, no line or points


def test_trends_with_missing_group_sizes_and_many_sessions() -> None:
    points = [
        TrendPoint(
            session_id=i,
            started_at=f"2026-01-01T10:{i % 60:02d}:00+00:00",
            shots=1 if i % 3 == 0 else 5,
            hit_rate=(i % 11) / 10,
            extreme_spread_mm=None if i % 3 == 0 else 40.0 + i,
            mean_radius_mm=None if i % 3 == 0 else 15.0 + i / 2,
            points_per_shot=5.0,
        )
        for i in range(200)
    ]
    surface = pygame.Surface((1920, 1080))
    history_view.draw_trends(surface, surface.get_rect(), points)
    history_view.draw_trends(surface, surface.get_rect(), points[:1])  # one session, no group
    history_view.draw_trends(surface, surface.get_rect(), points[:2])


def test_nice_step() -> None:
    assert history_view._nice_step(100) == 25
    assert history_view._nice_step(37) == 10
    assert history_view._nice_step(0) == 1.0


# -- run_history_screen -------------------------------------------------------


def test_history_screen_with_no_history_exits_on_escape(store: HistoryStore) -> None:
    screen = pygame.display.set_mode((1280, 720))
    screen.fill(MARK)
    history_view.run_history_screen(screen, store, events=[[], [key(pygame.K_ESCAPE)], []])
    inside, _ = changed_pixels(screen, screen.get_rect())
    assert inside == 1280 * 720  # the empty-history screen was drawn


def test_history_screen_scripted_tour(store: HistoryStore) -> None:
    fill_sessions(store, 30)
    screen = pygame.display.set_mode((1920, 1080))
    seen: list[str] = []
    real_plot, real_trends = history_view.draw_session_plot, history_view.draw_trends

    def spy_plot(surface, rect, detail):
        seen.append(f"plot:{detail.summary.id}")
        real_plot(surface, rect, detail)

    def spy_trends(surface, rect, trends, mode_filter=None):
        seen.append(f"trends:{len(trends)}")
        real_trends(surface, rect, trends, mode_filter)

    history_view.draw_session_plot, history_view.draw_trends = spy_plot, spy_trends
    try:
        newest = store.list_sessions()[0].id
        third = store.list_sessions()[2].id
        script = [
            [],
            [key(pygame.K_RETURN)],  # plot of the newest
            [key(pygame.K_ESCAPE)],  # back to the list
            [key(pygame.K_DOWN), key(pygame.K_DOWN), key(pygame.K_RETURN)],  # third newest
            [key(pygame.K_t)],  # trends from the plot
            [key(pygame.K_ESCAPE)],  # back to the plot
            [key(pygame.K_ESCAPE)],  # back to the list
            [key(pygame.K_END), key(pygame.K_PAGEUP), key(pygame.K_HOME)],
            [key(pygame.K_ESCAPE)],  # leave
            [key(pygame.K_RETURN)],  # never reached
        ]
        history_view.run_history_screen(screen, store, events=iter(script))
    finally:
        history_view.draw_session_plot, history_view.draw_trends = real_plot, real_trends
    assert seen == [f"plot:{newest}", f"plot:{third}", "trends:30", f"plot:{third}"]


def test_history_screen_mouse_selects_then_opens(store: HistoryStore) -> None:
    ids = fill_sessions(store, 5)
    screen = pygame.display.set_mode((1920, 1080))
    _, list_rect, row_height, _ = history_view._list_layout(screen.get_rect())
    second_row = (list_rect.centerx, list_rect.top + row_height + row_height // 2)
    click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=second_row)
    wheel = pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-1)
    state = history_view._State()
    history_view._reload(state, store)

    assert history_view._handle_event(state, store, click, screen)
    assert (state.mode, state.selected) == ("list", 1)
    assert history_view._handle_event(state, store, wheel, screen)
    assert state.selected == 2
    assert history_view._handle_event(state, store, click, screen)
    assert state.selected == 1 and state.mode == "list"
    assert history_view._handle_event(state, store, click, screen)
    assert state.mode == "plot"
    assert state.detail is not None and state.detail.summary.id == sorted(ids)[-2]


def test_history_screen_test_sessions_are_hidden_until_x(store: HistoryStore) -> None:
    fill_sessions(store, 2, source="mouse")
    state = history_view._State()
    history_view._reload(state, store)
    assert state.sessions == [] and state.hidden_test == 2
    assert history_view._handle_key(state, store, pygame.K_x, 10)
    assert len(state.sessions) == 2 and state.include_test
    assert len(state.trends) == 2
    screen = pygame.display.set_mode((1280, 720))
    history_view._draw_screen(screen, state)


def test_delete_needs_confirmation(store: HistoryStore) -> None:
    fill_sessions(store, 3)
    screen = pygame.display.set_mode((1280, 720))
    # Del then any key but Y keeps everything.
    history_view.run_history_screen(
        screen,
        store,
        events=[[key(pygame.K_DELETE)], [key(pygame.K_RETURN)], [key(pygame.K_ESCAPE)]],
    )
    assert len(store.list_sessions()) == 3
    # Del then Esc cancels, and does not leave the screen or delete.
    history_view.run_history_screen(
        screen, store, events=[[key(pygame.K_DELETE)], [key(pygame.K_ESCAPE)]]
    )
    assert len(store.list_sessions()) == 3
    newest = store.list_sessions()[0].id
    history_view.run_history_screen(
        screen, store, events=[[key(pygame.K_DELETE)], [key(pygame.K_y)], [key(pygame.K_ESCAPE)]]
    )
    assert newest not in [s.id for s in store.list_sessions()]
    assert len(store.list_sessions()) == 2


def test_history_screen_stops_at_max_frames_and_on_quit(store: HistoryStore) -> None:
    fill_sessions(store, 2)
    screen = pygame.display.set_mode((1280, 720))
    calls = []

    def source():
        calls.append(1)
        return []

    history_view.run_history_screen(screen, store, events=source, max_frames=4)
    assert len(calls) == 5  # four frames drawn, then the limit is seen

    pygame.event.clear()
    history_view.run_history_screen(
        screen, store, events=[[pygame.event.Event(pygame.QUIT)], [key(pygame.K_RETURN)]]
    )
    assert pygame.event.peek(pygame.QUIT)  # passed on to the caller


def test_history_screen_works_on_a_plain_surface(store: HistoryStore) -> None:
    fill_sessions(store, 1)
    surface = pygame.Surface((1280, 720))
    history_view.run_history_screen(surface, store, events=[[]], max_frames=1)


# -- moving and jump sessions -------------------------------------------------

LIST_SIZES = [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)]
MOVING_TEXT = "moving: side to side, 10 cm/s"


def moved_shot(
    x_mm: float, y_mm: float, mode: str, target: tuple[float, float], hit: bool = True
) -> Shot:
    base = make_shot(x_mm, y_mm, hit)
    return Shot(
        t=base.t,
        screen_x=target[0] + x_mm * 2,
        screen_y=target[1] - y_mm * 2,
        score=base.score,
        source=base.source,
        mode=mode,
        pattern="sweep" if mode == "moving" else "",
        speed_mm_s=100.0 if mode == "moving" else 0.0,
        target_x=target[0],
        target_y=target[1],
    )


POINTS = [(0.0, 0.0, True), (30.0, 40.0, True), (-60.0, 20.0, False), (15.0, -35.0, True)]
SPOTS = [(300.0, 200.0), (2200.0, 1300.0), (1280.0, 720.0), (3000.0, 400.0)]


def fill_modes(store: HistoryStore) -> dict[str, int]:
    """One session of each mode with the same hit positions, static oldest, jump newest."""
    ids = {
        "static": store.start_session("bullseye", 7.0, 3.0, "monitor", "2026-12-01T19:30:00+00:00"),
        "moving": store.start_session(
            "bullseye",
            7.0,
            3.0,
            "monitor",
            "2026-12-02T19:30:00+00:00",
            mode="moving",
            pattern="sweep",
            speed_mm_s=100.0,
        ),
        "jump": store.start_session(
            "bullseye", 7.0, 3.0, "monitor", "2026-12-03T19:30:00+00:00", mode="jump"
        ),
    }
    for (x, y, hit), spot in zip(POINTS, SPOTS, strict=True):
        store.add_shot(ids["static"], make_shot(x, y, hit))
        store.add_shot(ids["moving"], moved_shot(x, y, "moving", spot, hit))
        store.add_shot(ids["jump"], moved_shot(x, y, "jump", spot, hit))
    for sid in ids.values():
        store.end_session(sid)
    return ids


@pytest.fixture
def drawn(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, pygame.Rect, tuple[int, int, int]]]:
    """Every line of text the views draw: (text as shown, where, colour)."""
    lines: list[tuple[str, pygame.Rect, tuple[int, int, int]]] = []
    real = history_view._text

    def spy(
        surface,
        text,
        pos,
        size,
        colour=history_view.COLOUR_TEXT,
        anchor="topleft",
        max_width=0,
    ):
        shown = history_view._fit(text, size, max_width) if max_width else text
        box = real(surface, text, pos, size, colour, anchor, max_width)
        lines.append((shown, box, colour))
        return box

    monkeypatch.setattr(history_view, "_text", spy)
    return lines


def test_speed_and_mode_in_plain_words() -> None:
    assert history_view.speed_text(100.0) == "10 cm/s"
    assert history_view.speed_text(55.0) == "5.5 cm/s"
    assert history_view.speed_text(250.0) == "25 cm/s"
    assert history_view.speed_text(0.0) == "0 cm/s"
    assert history_view.mode_text("static") == "static"
    assert history_view.mode_text("jump") == "jump"
    assert history_view.mode_text("jump", "", 0.0) == "jump"
    assert history_view.mode_text("moving", "sweep", 100.0) == MOVING_TEXT
    assert history_view.mode_text("moving", "drift", 125.0) == "moving: random drift, 12.5 cm/s"
    assert history_view.mode_text("moving") == "moving"
    assert history_view.mode_text("moving", "figure_eight", 50.0) == "moving: figure eight, 5 cm/s"
    assert history_view.mode_text("pop-up") == "pop-up"  # a later mode is shown as it is


def test_list_rows_say_which_sessions_were_moving(store: HistoryStore) -> None:
    fill_modes(store)
    jump, moving, static = store.list_sessions()
    mode_column = [c[0] for c in history_view._COLUMNS].index("Mode")
    assert mode_column == history_view._MODE_COLUMN
    for session in (jump, moving, static):
        assert len(history_view._row_cells(session)) == len(history_view._COLUMNS)
    assert history_view._row_cells(static)[mode_column] == "static"
    assert history_view._row_cells(moving)[mode_column] == MOVING_TEXT
    assert history_view._row_cells(jump)[mode_column] == "jump"


@pytest.mark.parametrize("size", LIST_SIZES)
def test_list_shows_the_mode_whole_and_nothing_overlaps(
    store: HistoryStore, drawn: list, size: tuple[int, int]
) -> None:
    ids = fill_modes(store)
    # The longest row the app can make: unfinished, a long target name, big numbers.
    long_row = store.start_session(
        "uspsa",
        100.0,
        3.0,
        "monitor",
        "2026-12-28T19:30:00+00:00",
        target_name="USPSA-style silhouette (a very long name for a target)",
        mode="moving",
        pattern="drift",
        speed_mm_s=125.0,
    )
    for index in range(12):
        store.add_shot(long_row, moved_shot(400.0 * index, 300.0, "moving", (500.0, 500.0)))
    state = history_view._State()
    history_view._reload(state, store)
    assert [s.id for s in state.sessions] == [long_row, ids["jump"], ids["moving"], ids["static"]]
    screen = pygame.Surface(size)

    history_view._draw_screen(screen, state)

    texts = [line[0] for line in drawn]
    assert MOVING_TEXT in texts
    assert "moving: random drift, 12.5 cm/s" in texts
    assert "jump" in texts and "static" in texts
    assert "MODE" in texts
    # A long target name gives way; the flag after it is never cut off.
    (long_target,) = [t for t in texts if t.startswith("USPSA")]
    assert long_target.endswith("  (unfinished)")
    # The still session's mode is dimmed, the others are not.
    colours = {text: colour for text, _, colour in drawn}
    assert colours["static"] == history_view.COLOUR_TEXT_DIM
    assert colours[MOVING_TEXT] == history_view.COLOUR_TEXT
    assert colours["jump"] == history_view.COLOUR_TEXT
    # Nothing drawn touches anything else or leaves the screen.
    boxes = [(text, box) for text, box, _ in drawn if text]
    for i, (text_a, a) in enumerate(boxes):
        assert screen.get_rect().contains(a), text_a
        for text_b, b in boxes[i + 1 :]:
            assert not a.colliderect(b), (text_a, text_b)


def test_detail_page_shows_mode_pattern_and_speed(store: HistoryStore, drawn: list) -> None:
    ids = fill_modes(store)
    rows = {
        mode: dict(history_view._summary_rows(store.get_session(sid).summary))
        for mode, sid in ids.items()
    }
    assert rows["static"]["Mode"] == "Static"
    assert rows["moving"]["Mode"] == "Moving: side to side, 10 cm/s"
    assert rows["jump"]["Mode"] == "Jump"

    for size in [(1280, 720), (1920, 1080), (3840, 2160)]:
        drawn.clear()
        surface = pygame.Surface(size)
        rect = history_view._content_rect(surface.get_rect())
        history_view.draw_session_plot(surface, rect, store.get_session(ids["moving"]))
        texts = [line[0] for line in drawn]
        assert "MODE" in texts
        assert "Moving: side to side, 10 cm/s" in texts  # whole, not cut short
        assert "GROUP CENTRE" in texts  # the last row still fits under the new one
        assert all(rect.contains(box) for _, box, _ in drawn)


def test_shot_plot_does_not_depend_on_where_the_target_was(store: HistoryStore) -> None:
    """Hit positions are target mm from the target centre: a moving plot needs no change."""
    ids = fill_modes(store)
    details = {mode: store.get_session(sid) for mode, sid in ids.items()}
    spots = [(s.target_x, s.target_y) for s in details["moving"].shots]
    assert spots == SPOTS and len(set(spots)) == len(spots)
    assert [(s.target_x, s.target_y) for s in details["jump"].shots] == SPOTS
    assert all(s.target_x is None for s in details["static"].shots)

    reference = details["static"].summary
    images = {}
    for mode, detail in details.items():
        summary = detail.summary
        assert summary.extreme_spread_mm == reference.extreme_spread_mm
        assert summary.mean_radius_mm == reference.mean_radius_mm
        assert summary.group_centre_mm == reference.group_centre_mm
        surface = pygame.Surface((1280, 720))
        off_plot = history_view._draw_plot_area(surface, pygame.Rect(20, 20, 800, 680), detail, 20)
        assert off_plot == 0
        images[mode] = pygame.image.tobytes(surface, "RGB")
    assert images["moving"] == images["static"]
    assert images["jump"] == images["static"]
    blank = pygame.Surface((1280, 720))
    assert images["static"] != pygame.image.tobytes(blank, "RGB")


def marker_mask(mode: str, size: int = 6) -> set[tuple[int, int]]:
    surface = pygame.Surface((60, 60))
    surface.fill(history_view.COLOUR_PANEL)
    history_view._draw_mode_marker(surface, (30, 30), size, mode, history_view.COLOUR_SERIES_1)
    pixels = pygame.surfarray.array3d(surface)
    hits = (pixels == history_view.COLOUR_SERIES_1).all(axis=2)
    return {(x, y) for x in range(60) for y in range(60) if hits[x, y]}


def test_each_mode_has_its_own_marker() -> None:
    static, moving, jump = marker_mask("static"), marker_mask("moving"), marker_mask("jump")
    assert min(len(static), len(moving), len(jump)) > 40
    # Clearly different shapes: each pair differs in a good share of its pixels.
    for a, b in [(static, moving), (static, jump), (moving, jump)]:
        assert len(a ^ b) > 0.2 * min(len(a), len(b))
    assert (35, 35) in jump and (35, 35) not in static  # a square has corners
    assert (30, 22) in moving and (30, 22) not in jump  # a triangle has a point on top
    assert marker_mask("something new") == static


def trend_point(index: int, mode: str) -> TrendPoint:
    return TrendPoint(
        session_id=index,
        started_at=f"2026-12-{index + 1:02d}T10:00:00+00:00",
        shots=5,
        hit_rate=0.5 + index / 20,
        extreme_spread_mm=40.0 + index,
        mean_radius_mm=15.0 + index,
        points_per_shot=5.0,
        mode=mode,
    )


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (3840, 2160)])
def test_trends_mark_the_modes_when_more_than_one_is_shown(
    drawn: list, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]
) -> None:
    markers: list[str] = []
    real = history_view._draw_mode_marker

    def spy(surface, pos, marker_size, mode, colour, *args):
        if colour != history_view.COLOUR_TEXT_DIM:  # a point on a chart, not the key
            markers.append(mode)
        real(surface, pos, marker_size, mode, colour, *args)

    monkeypatch.setattr(history_view, "_draw_mode_marker", spy)
    surface = pygame.Surface(size)
    rect = history_view._content_rect(surface.get_rect())
    modes = ["static", "moving", "jump", "moving", "static", "jump"]
    mixed = [trend_point(i, mode) for i, mode in enumerate(modes)]

    history_view.draw_trends(surface, rect, mixed)
    # Three lines (hit rate, extreme spread, mean radius), each point with its mode's marker.
    assert markers == modes * 3
    texts = [line[0] for line in drawn]
    for mode in ("static", "moving", "jump"):
        assert texts.count(mode) == 2  # the key, on both charts
    boxes = [(text, box) for text, box, _ in drawn]
    for i, (text_a, a) in enumerate(boxes):
        assert rect.contains(a), text_a
        for text_b, b in boxes[i + 1 :]:
            assert not a.colliderect(b), (text_a, text_b)
    with_key = pygame.image.tobytes(surface, "RGB")

    # One mode only: its marker, and no key.
    for mode in ("static", "moving", "jump"):
        markers.clear()
        drawn.clear()
        history_view.draw_trends(surface, rect, [trend_point(i, mode) for i in range(4)])
        assert markers == [mode] * 12
        assert not {"static", "moving", "jump"} & {line[0] for line in drawn}
    assert pygame.image.tobytes(surface, "RGB") != with_key


def test_trends_of_old_points_look_as_before(drawn: list) -> None:
    """Points made without a mode (old callers) are static: dots, no key."""
    points = [
        TrendPoint(
            session_id=i,
            started_at=f"2026-12-{i + 1:02d}T10:00:00+00:00",
            shots=5,
            hit_rate=0.5,
            extreme_spread_mm=40.0,
            mean_radius_mm=15.0,
            points_per_shot=5.0,
        )
        for i in range(3)
    ]
    assert {p.mode for p in points} == {"static"}
    surface = pygame.Surface((1280, 720))
    history_view.draw_trends(surface, surface.get_rect(), points)
    assert "static" not in [line[0] for line in drawn]


def test_empty_trends_name_the_filter(drawn: list) -> None:
    surface = pygame.Surface((1280, 720))
    history_view.draw_trends(surface, surface.get_rect(), [], "jump")
    assert [line[0] for line in drawn].count("No jump sessions yet") == 2
    drawn.clear()
    history_view.draw_trends(surface, surface.get_rect(), [], "all")
    assert [line[0] for line in drawn].count("No sessions yet") == 2


def test_m_steps_through_the_modes_on_the_list(store: HistoryStore, drawn: list) -> None:
    ids = fill_modes(store)
    screen = pygame.display.set_mode((1920, 1080))
    state = history_view._State()
    history_view._reload(state, store)
    seen = []
    for _ in range(5):
        drawn.clear()
        history_view._draw_screen(screen, state)
        texts = [line[0] for line in drawn]
        footer = texts[-1]
        assert "M: all / static / moving / jump" in footer
        for old_key in ("Enter", "T: trends", "X:", "Del", "Esc"):
            assert old_key in footer
        assert not footer.endswith("…")
        seen.append((state.mode_filter, [s.id for s in state.sessions], texts[-2]))
        assert history_view._handle_key(state, store, pygame.K_m, 10)
        assert state.mode == "list"
    assert seen == [
        ("all", [ids["jump"], ids["moving"], ids["static"]], "History"),
        ("static", [ids["static"]], "History: static sessions only"),
        ("moving", [ids["moving"]], "History: moving sessions only"),
        ("jump", [ids["jump"]], "History: jump sessions only"),
        ("all", [ids["jump"], ids["moving"], ids["static"]], "History"),
    ]


def test_m_steps_through_the_modes_on_the_trends(store: HistoryStore, drawn: list) -> None:
    ids = fill_modes(store)
    screen = pygame.display.set_mode((1280, 720))
    state = history_view._State()
    history_view._reload(state, store)
    assert history_view._handle_key(state, store, pygame.K_t, 10)
    seen = []
    for _ in range(5):
        assert state.mode == "trends"
        drawn.clear()
        history_view._draw_screen(screen, state)
        texts = [line[0] for line in drawn]
        assert "M: all / static / moving / jump" in texts[-1]
        assert "X:" in texts[-1] and "Esc" in texts[-1]
        seen.append((texts[-2], [p.session_id for p in state.trends]))
        assert history_view._handle_key(state, store, pygame.K_m, 10)
    assert seen == [
        ("Trends", [ids["static"], ids["moving"], ids["jump"]]),
        ("Trends: static sessions only", [ids["static"]]),
        ("Trends: moving sessions only", [ids["moving"]]),
        ("Trends: jump sessions only", [ids["jump"]]),
        ("Trends", [ids["static"], ids["moving"], ids["jump"]]),
    ]
    # Esc still leaves the trends, and the list then shows what the trends showed.
    assert state.mode_filter == "static"
    assert history_view._handle_key(state, store, pygame.K_ESCAPE, 10)
    assert state.mode == "list" and [s.id for s in state.sessions] == [ids["static"]]


def test_filter_with_nothing_to_show_says_so_and_m_leads_out(
    store: HistoryStore, drawn: list
) -> None:
    fill_sessions(store, 2)  # static only
    screen = pygame.display.set_mode((1280, 720))
    state = history_view._State()
    history_view._reload(state, store)
    for _ in range(2):  # all -> static -> moving
        history_view._handle_key(state, store, pygame.K_m, 10)
    assert state.mode_filter == "moving" and state.sessions == []
    history_view._draw_screen(screen, state)
    texts = [line[0] for line in drawn]
    assert "No moving sessions yet" in texts
    assert "No history yet" not in texts
    # Enter and Del do nothing harmful on the empty list; M carries on to the rest.
    assert history_view._handle_key(state, store, pygame.K_RETURN, 10)
    assert history_view._handle_key(state, store, pygame.K_DELETE, 10)
    assert state.mode == "list" and not state.confirm_delete
    for _ in range(2):  # moving -> jump -> all
        history_view._handle_key(state, store, pygame.K_m, 10)
    assert state.mode_filter == "all" and len(state.sessions) == 2


def test_existing_keys_still_work_with_a_filter_on(store: HistoryStore) -> None:
    ids = fill_modes(store)
    screen = pygame.display.set_mode((1280, 720))
    script = [
        [key(pygame.K_m), key(pygame.K_m)],  # moving only
        [key(pygame.K_RETURN)],  # its shot plot
        [key(pygame.K_m)],  # M does nothing on a plot
        [key(pygame.K_t)],  # trends
        [key(pygame.K_ESCAPE)],  # back to the plot
        [key(pygame.K_ESCAPE)],  # back to the list
        [key(pygame.K_x)],  # test sessions too
        [key(pygame.K_DELETE)],
        [key(pygame.K_y)],  # delete the moving session
        [key(pygame.K_ESCAPE)],
    ]
    history_view.run_history_screen(screen, store, events=iter(script))
    assert sorted(s.id for s in store.list_sessions()) == sorted([ids["static"], ids["jump"]])
