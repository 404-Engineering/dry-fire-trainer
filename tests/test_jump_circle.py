"""Jump mode's small circle: settings, the sized target, sessions, drawing, exposure, self-test.

Static and Moving must not notice any of it: they keep the target chosen in Settings.
"""

from __future__ import annotations

import json
import math
import random
import time

import numpy as np
import pygame
import pytest

from dryfire import config, history_view, motion
from dryfire.app import CAMERA_FAKE, CAMERA_NONE, App, AppOptions, main
from dryfire.history import HistoryStore
from dryfire.targets import PAPER, all_targets, circle_id, get_target, target_ids
from dryfire.types import DetectParams, DisplayProfile, Settings
from dryfire.ui import render, theme
from dryfire.ui import selftest_motion as sm
from dryfire.ui.exposure import (
    BRIGHT_AIM_HIGH,
    MIN_REGION_PX,
    PICTURE_REFERENCE,
    BrightnessReading,
    ExposureResult,
    ExposureSetup,
)
from dryfire.ui.pipeline import CameraPipeline, fake_calibration, make_fake_camera
from dryfire.ui.screens import ModeChoiceScreen, SummaryScreen
from dryfire.ui.session import (
    FLASH_BESIDE_MIN_MM,
    MODE_MOUSE,
    SessionController,
    fit_message,
    jump_target_text,
    mode_problem,
    session_target,
)
from dryfire.ui.settings_model import JUMP_CIRCLE_WHY, SettingsEditor
from dryfire.ui.training import TrainingScreen, circle_result_text

SIZE = (1280, 720)
# The test window keeps the default monitor's pixels per mm (2560 px over 597 mm).
DISPLAY = DisplayProfile("monitor", SIZE[0], SIZE[1], SIZE[0] * 597.0 / 2560.0, 336.0 / 2.0)


# ---------------------------------------------------------------- settings


def test_the_two_settings_have_their_defaults_and_round_trip() -> None:
    s = Settings()
    assert (s.jump_target, s.jump_circle_mm) == ("circle", 75.0)
    changed = Settings(jump_target="selected", jump_circle_mm=120.0)
    again = Settings.from_dict(json.loads(json.dumps(changed.to_dict())))
    assert (again.jump_target, again.jump_circle_mm) == ("selected", 120.0)
    # A settings file written before these settings existed loads with the defaults.
    old = Settings().to_dict()
    del old["jump_target"], old["jump_circle_mm"]
    loaded = Settings.from_dict(old)
    assert (loaded.jump_target, loaded.jump_circle_mm) == ("circle", 75.0)


@pytest.mark.parametrize("bad", ["square", "", "CIRCLE", 3, None, ["circle"]])
def test_an_unknown_jump_target_falls_back_to_the_circle(bad) -> None:
    assert Settings.from_dict({"jump_target": bad}).jump_target == "circle"


@pytest.mark.parametrize("bad", [19.9, 301, 0, -75, "big", None, float("nan"), float("inf"), True])
def test_a_circle_size_out_of_range_falls_back_to_75(bad) -> None:
    assert Settings.from_dict({"jump_circle_mm": bad}).jump_circle_mm == 75.0


def test_the_ends_of_the_size_range_are_allowed() -> None:
    assert Settings.from_dict({"jump_circle_mm": 20}).jump_circle_mm == 20.0
    assert Settings.from_dict({"jump_circle_mm": 300.0}).jump_circle_mm == 300.0


def editor(settings: Settings, saved: list) -> SettingsEditor:
    return SettingsEditor(settings, screen_size=SIZE, save=lambda s: saved.append(s.to_dict()))


def test_the_rows_sit_under_training_next_to_jump_after() -> None:
    s, saved = Settings(), []
    ed = editor(s, saved)
    keys = [row.key for row in ed.rows]
    at = keys.index("jump_after_hits")
    assert keys[at + 1 : at + 3] == ["jump_target", "jump_circle_mm"]
    assert len(ed.rows) == 29
    target, size = ed.row("jump_target"), ed.row("jump_circle_mm")
    assert (target.label, target.value()) == ("Jump target", "Small circle")
    assert (size.label, size.value()) == ("Jump circle size", "75 mm")
    assert "small plain circle" in target.hint_text()

    assert ed.adjust("jump_target", +1) and s.jump_target == "selected"
    assert target.value() == "The target chosen above"
    assert "Bullseye" in target.hint_text()
    assert saved[-1]["jump_target"] == "selected"
    assert ed.adjust("jump_target", +1) and s.jump_target == "circle"  # two choices, round


def test_the_size_row_steps_by_5_takes_typed_values_and_shows_the_size_on_the_glass() -> None:
    s, saved = Settings(), []
    ed = editor(s, saved)
    row = ed.row("jump_circle_mm")
    hint = row.hint_text()
    # 75 mm at a simulated 7 m, shot from 3 m, is 32 mm on the glass.
    assert "32 mm on the glass" in hint and "simulated 7 m from 3 m" in hint
    assert JUMP_CIRCLE_WHY in hint and "3 inch dot" in hint
    ed.adjust("jump_circle_mm", +1)
    assert s.jump_circle_mm == 80.0 and saved[-1]["jump_circle_mm"] == 80.0
    ed.adjust("jump_circle_mm", -1)
    ed.adjust("jump_circle_mm", -1)
    assert s.jump_circle_mm == 70.0
    assert ed.set_text("jump_circle_mm", "62") is None and s.jump_circle_mm == 62.0
    ed.adjust("jump_circle_mm", +1)
    assert s.jump_circle_mm == 65.0  # back on the grid of fives
    assert ed.set_text("jump_circle_mm", "33,4") is None and s.jump_circle_mm == 33.0  # whole mm
    for text in ("19", "301", "small", ""):
        assert ed.set_text("jump_circle_mm", text) is not None
    assert s.jump_circle_mm == 33.0
    assert ed.set_text("jump_circle_mm", "20") is None
    ed.adjust("jump_circle_mm", -1)
    assert s.jump_circle_mm == 20.0  # stops at the ends
    assert ed.set_text("jump_circle_mm", "300") is None
    ed.adjust("jump_circle_mm", +1)
    assert s.jump_circle_mm == 300.0
    # The hint follows the distances.
    s.jump_circle_mm, s.simulated_range_m, s.shooter_distance_m = 100.0, 10.0, 2.0
    assert "20 mm on the glass" in row.hint_text()
    # The "does not fit" warning of Settings is still about the chosen target.
    assert ed.warning() is None or "Bullseye" in ed.warning()


# ---------------------------------------------------------------- the sized circle


def test_get_target_builds_a_plain_circle_from_an_id_that_carries_its_size() -> None:
    circle = get_target("circle-75")
    assert (circle.id, circle.name) == ("circle-75", "Circle 75 mm")
    assert circle.size_mm == (75.0, 75.0) and circle.max_points == 1
    assert get_target("circle-75") is circle
    hit = circle.score(12.0, 0.0)
    assert (hit.hit, hit.zone, hit.points) == (True, "hit", 1)
    assert hit.radius_mm == pytest.approx(12.0)
    # A 9 mm hole that touches the edge is a hit, as with the other targets.
    assert circle.score(37.5 + 4.4, 0.0).hit and not circle.score(0.0, 37.5 + 4.6).hit
    miss = circle.score(-61.0, 0.0)
    assert (miss.hit, miss.zone, miss.points) == (False, "miss", 0)
    assert miss.radius_mm == pytest.approx(61.0)
    exact = get_target("circle-75", 0.0)
    assert exact.score(37.5, 0.0).hit and not exact.score(37.6, 0.0).hit
    assert exact.id == "circle-75"


@pytest.mark.parametrize("size", [1, 20, 33, 75, 101, 299, 2000])
def test_odd_sizes(size: int) -> None:
    circle = get_target(f"circle-{size}")
    assert circle.name == f"Circle {size} mm" and circle.size_mm == (float(size), float(size))
    assert circle_id(float(size)) == circle.id


@pytest.mark.parametrize(
    "bad",
    ["circle-0", "circle-075", "circle-2001", "circle--5", "circle-7.5", "circle-", "circle-abc",
     "circle-+5", "circle-99999", "circle-７５", "Circle-75", "circle-75 ", "circle"],
)  # fmt: skip
def test_ids_that_name_no_circle_are_unknown(bad: str) -> None:
    with pytest.raises(KeyError, match="unknown target id"):
        get_target(bad)


def test_the_fixed_targets_and_the_menu_are_as_they_were() -> None:
    before = target_ids()
    get_target("circle-75")
    get_target("circle-33")
    assert target_ids() == before == [
        "bullseye", "silhouette", "circle-100", "circle-150", "circle-200", "square-150",
        "plate-8in", "plate-12in",
    ]  # fmt: skip
    fixed = {t.id: t for t in all_targets()}
    for target_id in ("circle-100", "circle-150", "circle-200"):
        assert get_target(target_id) is fixed[target_id]
    assert circle_id(74.6) == "circle-75" and circle_id(20) == "circle-20"
    for bad in (0, -3, 2000.6, float("nan")):
        with pytest.raises(ValueError):
            circle_id(bad)


def test_the_circle_is_drawn_as_the_other_plain_circles() -> None:
    surface = pygame.Surface((200, 200))
    get_target("circle-75").draw(surface, (100.0, 100.0), 2.0)
    assert surface.get_at((100, 100))[:3] == PAPER and surface.get_at((100, 30))[:3] == PAPER
    assert surface.get_at((100, 20))[:3] == (0, 0, 0) and surface.get_at((10, 10))[:3] == (0, 0, 0)


# ---------------------------------------------------------------- which target a session uses


def controller(settings: Settings, mode: str, store=None, clock=None, seed: int = 1, **kw):
    return SessionController(
        settings, DISPLAY, SIZE, store, mode=MODE_MOUSE, training_mode=mode,
        rng=random.Random(seed), **({"clock": clock} if clock else {}), **kw,
    )  # fmt: skip


def test_jump_uses_the_small_circle_and_static_and_moving_the_chosen_target() -> None:
    for settings in (
        Settings(),
        Settings(jump_circle_mm=20.0),
        Settings(jump_target="selected", jump_circle_mm=300.0),
        Settings(target_id="silhouette", simulated_range_m=20.0, jump_circle_mm=40.0),
    ):
        plain = Settings(
            target_id=settings.target_id, simulated_range_m=settings.simulated_range_m,
            jump_target="selected",
        )  # fmt: skip
        for mode in ("static", "moving"):
            c, was = controller(settings, mode), controller(plain, mode)
            assert c.target.id == settings.target_id and not c.jump_circle
            assert c.target == was.target and c.bounds == was.bounds
            assert (c.target_px, c.fit, c.motion_note) == (was.target_px, was.fit, was.motion_note)
            assert session_target(settings, mode).id == settings.target_id
    c = controller(Settings(), "jump")
    assert (c.target.id, c.target.name, c.jump_circle) == ("circle-75", "Circle 75 mm", True)
    assert c.target_px[0] == pytest.approx(75.0 * c.scale) and c.training_mode == "jump"
    assert controller(Settings(jump_circle_mm=33.0), "jump").target.id == "circle-33"
    assert controller(Settings(jump_circle_mm=62.6), "jump").target.id == "circle-63"
    assert jump_target_text(Settings()) == "small circle, 75 mm"
    # The settings alone decide nothing: the mode of the session does.
    assert controller(Settings(training_mode="jump"), "static").target.id == "bullseye"
    assert SessionController(Settings(training_mode="jump"), DISPLAY, SIZE, None).jump_circle
    # A size that is not usable (set in code, not read from a file) gives the default.
    assert controller(Settings(jump_circle_mm=5.0), "jump").target.id == "circle-75"
    # The bullet diameter of Settings is used for the edge touch.
    assert controller(Settings(bullet_diameter_mm=0.0), "jump").target.bullet_diameter_mm == 0.0


def test_selected_gives_jump_the_chosen_target_as_before() -> None:
    settings = Settings(jump_target="selected", simulated_range_m=15.0)
    c = controller(settings, "jump")
    assert c.target == controller(settings, "static").target and not c.jump_circle
    assert c.target.id == "bullseye" and c.training_mode == "jump"
    assert jump_target_text(settings) == c.target.name
    c.frame_flipped(1.0)
    for _ in range(50):  # flashes on or near the target, as they always were
        x, y = c.random_point()
        assert abs(x - c.spot[0]) <= c.target_px[0] / 2 and abs(y - c.spot[1]) <= c.target_px[1] / 2
    shot = c.mouse_hit(c.spot, 2.0).shot
    assert (shot.score.zone, shot.score.points) == ("X", 10)


def test_room_to_jump_is_that_of_the_target_actually_used() -> None:
    near = Settings(simulated_range_m=3.2)  # the bullseye fills the small test window
    assert mode_problem(near, DISPLAY, SIZE, "moving") == motion.TOO_LARGE_TO_MOVE
    assert mode_problem(near, DISPLAY, SIZE, "jump") is None  # the small circle has room
    assert mode_problem(near, DISPLAY, SIZE, "static") is None
    near.jump_target = "selected"
    assert mode_problem(near, DISPLAY, SIZE, "jump") == motion.TOO_LARGE_TO_JUMP
    near.jump_target, near.jump_circle_mm = "circle", 300.0  # 1206 px across: no room either
    assert mode_problem(near, DISPLAY, SIZE, "jump") == motion.TOO_LARGE_TO_JUMP
    big = controller(near, "jump")
    assert big.motion_note == motion.TOO_LARGE_TO_JUMP and big.training_mode == "static"
    assert not big.fit.fits
    assert "Circle 300 mm does not fit" in fit_message(big.target, big.fit, near)

    far = Settings(simulated_range_m=15.0)
    circle, chosen = controller(far, "jump"), controller(far, "static")
    assert circle.fit.fits and fit_message(circle.target, circle.fit, far) is None
    assert circle.bounds.width > chosen.bounds.width + 100  # much more room
    least = motion.min_jump_distance(circle.bounds, circle.target_px)
    spots = [circle.spot]
    for _ in range(30):
        spots.append(circle.chooser.next())
    for a, b in zip(spots, spots[1:], strict=False):
        assert circle.bounds.contains(b) and math.dist(a, b) >= least - 1e-6


# ---------------------------------------------------------------- a session on the circle (mouse)


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def mm(c: SessionController, dx_mm: float, dy_mm: float = 0.0) -> tuple[float, float]:
    """A screen point ``dx_mm``, ``dy_mm`` (target mm, y up) from the spot the target is on."""
    return (c.spot[0] + dx_mm * c.scale, c.spot[1] - dy_mm * c.scale)


def test_hit_miss_distance_jumps_and_the_history_rows() -> None:
    clock = Clock()
    with HistoryStore() as store:
        c = controller(Settings(), "jump", store, clock)
        c.start()
        c.resume_motion(clock.t)  # a new session holds the target until the camera has settled
        c.frame_flipped(clock.t)
        first = c.spot
        hit = c.mouse_hit(mm(c, 12.0), clock.t)
        assert hit.shot.score.hit and hit.shot.score.radius_mm == pytest.approx(12.0)
        assert (hit.shot.score.zone, hit.shot.score.points) == ("hit", 1)
        assert circle_result_text(4, True, 12.2) == "Shot 4: hit, 12 mm from the centre"
        assert circle_result_text(5, False, 60.6) == "Shot 5: miss, 61 mm from the centre"
        assert c.jump_due == pytest.approx(clock.t + motion.JUMP_RESULT_HOLD_S)
        clock.t += 1.0
        assert c.advance(clock.t) and c.spot != first
        c.frame_flipped(clock.t)
        second = c.spot
        assert math.dist(first, second) >= motion.min_jump_distance(c.bounds, c.target_px) - 1e-6
        miss = c.mouse_hit(mm(c, 0.0, 61.0), clock.t)  # default rule: a miss sends it on too
        assert not miss.shot.score.hit and miss.shot.score.radius_mm == pytest.approx(61.0)
        clock.t += 1.0
        assert c.advance(clock.t) and c.jumps == 2
        c.frame_flipped(clock.t)
        edge = c.mouse_hit(mm(c, 37.5 + 4.4), clock.t)  # the hole touches the edge: a hit
        assert edge.shot.score.hit
        assert (c.tally(True).shots, c.tally(True).hits, c.tally(True).points) == (3, 2, 2)
        c.end()
        saved = store.get_session(c.session_id)
        summary = saved.summary
        assert (summary.target_id, summary.target_name) == ("circle-75", "Circle 75 mm")
        assert (summary.mode, summary.shots, summary.hits, summary.points) == ("jump", 3, 2, 2)
        assert [(s.target_x, s.target_y) for s in saved.shots] == [first, second, c.spot]
        assert [s.score.zone for s in saved.shots] == ["hit", "miss", "hit"]
        assert [s.mode for s in saved.shots] == ["jump", "jump", "jump"]
        # Read back later, whatever the setting is then: the id carries the size.
        assert get_target(summary.target_id).size_mm == (75.0, 75.0)
        listed = store.list_sessions(include_test=True)
        assert [row.target_name for row in listed] == ["Circle 75 mm"]


def test_jump_after_n_hits_on_the_circle_counts_hits_only() -> None:
    clock = Clock()
    c = controller(Settings(jump_after_hits=3, jump_circle_mm=40.0), "jump", None, clock)
    c.resume_motion(clock.t)
    c.frame_flipped(clock.t)
    assert c.target.id == "circle-40" and c.jump_counter == "0/3"
    for offset, counter in ((5.0, "1/3"), (60.0, "1/3"), (-10.0, "2/3"), (200.0, "2/3")):
        c.mouse_hit(mm(c, offset), clock.t)
        clock.t += 1.0
        assert not c.advance(clock.t) and c.jump_counter == counter
    c.mouse_hit(mm(c, 0.0, 19.0), clock.t)
    assert c.jump_due is not None
    clock.t += 1.0
    assert c.advance(clock.t) and c.jumps == 1 and c.jump_counter == "0/3"


def test_simulated_flashes_are_aimed_beside_the_circle_on_the_dark() -> None:
    for size, range_m in ((20.0, 7.0), (75.0, 7.0), (300.0, 15.0)):
        c = controller(Settings(jump_circle_mm=size, simulated_range_m=range_m), "jump")
        radius = c.circle_radius_px()
        assert radius == pytest.approx(size / 2.0 * c.scale)
        near = FLASH_BESIDE_MIN_MM * DISPLAY.px_per_mm
        far = max(2.0 * radius, 2.0 * near)
        angles = set()
        for _ in range(8):  # at several spots, some near the edges
            c.frame_flipped(1.0)
            for _ in range(60):
                x, y = c.random_point()
                reach = math.dist((x, y), c.spot) - radius
                assert near - 1e-6 <= reach <= far + 1e-6, (size, reach)  # never on the circle
                assert 20 <= x <= SIZE[0] - 20 and 20 <= y <= SIZE[1] - 20
                # Scored where it was drawn it is a miss: clear of the edge by more than a hole.
                assert not c.target.score((x - c.spot[0]) / c.scale, (c.spot[1] - y) / c.scale).hit
                angles.add(round(math.atan2(y - c.spot[1], x - c.spot[0]), 0))
            c.spot = c.chooser.next()
        assert len(angles) >= 5  # all round it, not on one side
    assert controller(Settings(), "static").circle_radius_px() is None  # the bullseye has rings


# ---------------------------------------------------------------- the counter's place


def test_the_counter_goes_beside_a_small_target_and_on_the_corner_of_a_large_one() -> None:
    box = (60, 30)
    large = pygame.Rect(300, 200, 400, 300)
    assert render.counter_place(large, box, SIZE) == (304, 204)  # as it always was
    small = pygame.Rect(600, 300, 140, 140)
    left, top = render.counter_place(small, box, SIZE)
    placed = pygame.Rect(left, top, *box)
    assert not placed.colliderect(small) and placed.left > small.right
    assert placed.centery == small.centery
    at_the_edge = pygame.Rect(SIZE[0] - 150, 300, 140, 140)
    left, top = render.counter_place(at_the_edge, box, SIZE)
    placed = pygame.Rect(left, top, *box)
    assert not placed.colliderect(at_the_edge) and placed.right < at_the_edge.left
    assert pygame.Rect(0, 0, *SIZE).contains(placed)
    pygame.font.init()
    theme.reset_fonts()
    surface = pygame.Surface((300, 200))
    drawn = render.draw_counter(surface, "2/3", (10, 10), 24)
    assert render.counter_size("2/3", 24) == drawn.size


# ---------------------------------------------------------------- the app (dummy driver)


def key(k: int, unicode: str = "") -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN, key=k, unicode=unicode, mod=0)


def click(pos, button: int = 1) -> pygame.event.Event:
    return pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, pos=(int(round(pos[0])), int(round(pos[1]))), button=button
    )


@pytest.fixture
def screen():
    pygame.display.init()
    pygame.font.init()
    surface = pygame.display.set_mode(SIZE)
    yield surface
    pygame.display.quit()


@pytest.fixture
def apps():
    made: list[App] = []
    yield made
    for app in made:
        app.shutdown()
        if app.store is not None:
            app.store.close()


def make_app(screen, apps, mode=CAMERA_NONE, **settings_kw) -> App:
    settings = Settings(safety_acknowledged=True, **settings_kw)
    app = App(screen, settings, HistoryStore(), AppOptions(camera_mode=mode))
    apps.append(app)
    return app


def send(app: App, *events) -> None:
    for event in events:
        app.frame([event])


def pump(app: App, seconds: float, until=None) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.frame([])
        if until is not None and until():
            return True
        time.sleep(0.004)
    return until is None


def start(app: App, choice: int) -> TrainingScreen:
    send(app, key(pygame.K_t))
    assert isinstance(app.top, ModeChoiceScreen)
    send(app, key(choice))
    assert isinstance(app.top, TrainingScreen)
    return app.top


def picture(surface: pygame.Surface) -> bytes:
    return pygame.image.tobytes(surface, "RGB")


def aim(c: SessionController, dx_mm: float, dy_mm: float = 0.0) -> tuple[float, float]:
    """A screen point ``dx_mm``, ``dy_mm`` (target mm, y up) from where the target is drawn now.

    The app draws the target at whole pixels and scores a click against the centre
    as drawn. A spot chosen at random has a fraction of a pixel, and in the test
    window one pixel is more than a millimetre, so a click in an app test is aimed
    from the drawn centre, not from the unrounded ``c.spot``.
    """
    x, y = c.present_centre()
    return (x + dx_mm * c.scale, y - dy_mm * c.scale)


@pytest.fixture
def words(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every text the screens draw, in order."""
    seen: list[str] = []
    real = theme.text

    def spy(surface, message, *args, **kwargs):
        seen.append(str(message))
        return real(surface, message, *args, **kwargs)

    real_plot = history_view._text

    def plot_spy(surface, message, *args, **kwargs):
        seen.append(str(message))
        return real_plot(surface, message, *args, **kwargs)

    monkeypatch.setattr(theme, "text", spy)
    monkeypatch.setattr(history_view, "_text", plot_spy)  # the shot plot writes with its own
    return seen


def is_cyan(pixel) -> bool:
    r, g, b = pixel[:3]
    return g > 150 and b > 150 and r < 60


def test_the_choice_screen_says_which_target_jump_will_use(screen, apps) -> None:
    app = make_app(screen, apps)
    send(app, key(pygame.K_t))
    choice = app.top
    assert "small circle, 75 mm" in choice.describe("jump")
    assert "every shot, hit or miss." in choice.describe("jump")
    assert "circle" not in choice.describe("static") + choice.describe("moving")
    app.settings.jump_circle_mm = 40.0
    assert "small circle, 40 mm" in choice.describe("jump")
    app.settings.jump_target = "selected"
    assert "Bullseye (ISSF 25 m precision pistol)" in choice.describe("jump")
    assert "small circle" not in choice.describe("jump")
    app.frame([])  # draws without error


def test_a_jump_session_shows_the_circle_its_name_and_the_distance(screen, apps, words) -> None:
    app = make_app(screen, apps)
    jump = start(app, pygame.K_j)
    c = jump.controller
    assert c.target.id == "circle-75" and c.training_mode == "jump"
    app.frame([])
    assert "Circle 75 mm" in words  # the line at the top left names the target actually used
    spot = c.spot
    radius = int(c.circle_radius_px())
    at = (int(spot[0]), int(spot[1]))
    level = app.screen.get_at(at)[:3]
    assert level[0] == level[1] > 100  # the dimmed paper of the circle
    assert app.screen.get_at((at[0] + radius + 12, at[1]))[:3] == (0, 0, 0)  # dark beside it
    assert jump._drawn_rects[0].width < 160  # a small layer, not the bullseye's
    words.clear()
    send(app, click(aim(c, 12.0)))
    assert "Shot 1: hit, 12 mm from the centre" in words
    assert pump(app, 2.0, until=lambda: c.jumps == 1)
    app.frame([])
    assert c.spot != spot and math.dist(c.present_centre(), c.spot) < 1.0  # drawn on the new spot
    words.clear()
    send(app, click(aim(c, 0.0, -61.0)))
    assert "Shot 2: miss, 61 mm from the centre" in words
    assert [(r.shot.score.hit, r.counted) for r in c.records] == [(True, True), (False, True)]
    assert pump(app, 2.0, until=lambda: c.jumps == 2)
    words.clear()
    send(app, key(pygame.K_ESCAPE))  # the end-of-session plot draws the circle
    summary = app.top
    assert isinstance(summary, SummaryScreen) and summary.detail is not None
    assert summary.detail.summary.target_id == "circle-75"
    app.frame([])
    assert summary.error is None and any("Circle 75 mm" in w for w in words)
    middle = app.screen.get_at((SIZE[0] // 2, SIZE[1] // 2))[:3]
    assert any(  # paper somewhere in the plot: the circle itself, not only the guides
        app.screen.get_at((x, y))[:3] == PAPER
        for x in range(0, SIZE[0], 7)
        for y in range(0, 560, 7)
    ), middle


@pytest.mark.parametrize("fraction", [0.0, 0.49, 0.51])
def test_the_distance_is_measured_from_where_the_circle_is_drawn(
    screen, apps, words, monkeypatch: pytest.MonkeyPatch, fraction: float
) -> None:
    """Whatever fraction of a pixel the chosen spot has, the circle is drawn at whole
    pixels and a click is scored against the centre as drawn: 56 px under it is 61 mm."""
    app = make_app(screen, apps)
    jump = start(app, pygame.K_j)
    c = jump.controller
    app.frame([])
    spot = (900.0 + fraction, 300.0 + fraction)
    assert c.bounds.contains(spot)
    monkeypatch.setattr(c.chooser, "next", lambda: spot)  # the next spot, not a random one
    send(app, click(aim(c, 12.0)))
    assert pump(app, 2.0, until=lambda: c.jumps == 1)
    app.frame([])
    assert c.spot == spot
    drawn = c.present_centre()
    assert drawn == (float(round(spot[0])), float(round(spot[1])))
    assert jump._drawn_rects[0].collidepoint(drawn)
    assert 55.5 < 61.0 * c.scale < 56.5  # at this scale a pixel is more than a millimetre
    words.clear()
    send(app, click((drawn[0], drawn[1] + 56)))
    shot = c.records[-1].shot
    assert (shot.target_x, shot.target_y) == drawn
    assert (shot.screen_x, shot.screen_y) == (drawn[0], drawn[1] + 56)
    assert not shot.score.hit and shot.score.radius_mm == pytest.approx(56.0 / c.scale)
    assert "Shot 2: miss, 61 mm from the centre" in words
    assert c.records[-1].counted and c.jump_due is not None  # it counts for this spot
    # One pixel further is a different distance: the line follows the pixels, as it must.
    words.clear()
    send(app, click((drawn[0], drawn[1] + 57)))
    assert "Shot 3: miss, 62 mm from the centre" in words


def test_with_selected_the_result_line_and_the_target_are_as_before(screen, apps, words) -> None:
    app = make_app(screen, apps, jump_target="selected", simulated_range_m=15.0)
    jump = start(app, pygame.K_j)
    c = jump.controller
    assert c.target.id == "bullseye" and not c.jump_circle
    app.frame([])
    send(app, click(c.spot))
    assert "Shot 1:  X   10 points" in words
    assert not any("from the centre" in w for w in words)
    send(app, key(pygame.K_ESCAPE))
    assert app.store.get_session(c.session_id).summary.target_id == "bullseye"


def test_the_hit_counter_stands_beside_the_small_circle_not_on_it(screen, apps) -> None:
    app = make_app(screen, apps, jump_after_hits=3)
    jump = start(app, pygame.K_j)
    c = jump.controller
    app.frame([])
    assert c.jump_counter == "0/3"
    target = jump._drawn_rects[0]
    beside = [r for r in jump._drawn_rects[1:] if not r.colliderect(target)]
    assert len(beside) == 1 and beside[0].centery == pytest.approx(target.centery, abs=2)
    box = beside[0]
    pixels = [app.screen.get_at((x, y)) for x in range(box.left, box.right)
              for y in range(box.top, box.bottom)]  # fmt: skip
    assert any(is_cyan(p) for p in pixels)  # the digits
    assert not any(p[0] > 120 and p[0] > 1.3 * max(p[1], p[2]) for p in pixels)  # never red
    on_target = [app.screen.get_at((x, y)) for x in range(target.left, target.right)
                 for y in range(target.top, target.bottom)]  # fmt: skip
    assert not any(is_cyan(p) for p in on_target)  # nothing covers the circle
    before = picture(app.screen)
    send(app, click(c.spot), click((5, 5)), click(mm(c, 10.0)))
    assert c.jump_counter == "2/3" and c.jump_due is None and picture(app.screen) != before
    # Hit marks are at bullet size, as before.
    assert int(round(c.target.bullet_diameter_mm * c.scale / 2.0)) == 4  # 9 mm at this scale
    # Built up from partial repaints it equals a picture painted from nothing.
    c.pause_motion(app.now())
    app.frame([])
    built_up = picture(app.screen)
    jump._drawn_pos = jump._drawn_rects = None
    app.screen.fill((90, 0, 90))
    app.frame([])
    assert picture(app.screen) == built_up
    c.resume_motion(app.now())
    send(app, click(c.spot))
    assert pump(app, 2.0, until=lambda: c.jumps == 1)
    app.frame([])
    assert c.jump_counter == "0/3"
    moved = jump._drawn_rects[0]
    again = [r for r in jump._drawn_rects[1:] if not r.colliderect(moved)]
    u = theme.unit(SIZE[1])
    size = render.counter_size("0/3", u)
    counter = pygame.Rect(render.counter_place(moved, size, SIZE), size)
    assert counter in again and pygame.Rect(0, 0, *SIZE).contains(counter)
    # The marks travel with the target, so the mark of the miss at (5, 5) may now be on the
    # screen, far from the circle (it depends on the spot, which is random). Nothing else is.
    others = [r for r in again if r != counter]
    far_miss = c.marker_xy(c.records[1], c.present_centre())
    assert len(others) <= 1
    assert all(math.dist(r.center, far_miss) <= 2 * render.marker_reach(4) for r in others)
    on_screen = pygame.Rect(0, 0, *SIZE).collidepoint(round(far_miss[0]), round(far_miss[1]))
    assert len(others) == 1 if on_screen else True


def test_static_and_moving_look_and_score_the_same_whatever_the_jump_settings(
    screen, apps
) -> None:
    pictures, rows = [], []
    for kw in ({}, {"jump_target": "selected"}, {"jump_circle_mm": 20.0}):
        app = make_app(screen, apps, **kw)
        still = start(app, pygame.K_s)
        c = still.controller
        assert c.target.id == "bullseye" and not c.jump_circle
        app.frame([])
        send(app, click((c.centre[0] + 30, c.centre[1] - 12)))
        pictures.append(picture(app.screen))
        send(app, key(pygame.K_ESCAPE), key(pygame.K_RETURN))
        saved = app.store.get_session(c.session_id)
        rows.append((saved.summary.target_id, saved.summary.mode, saved.shots[0].score))
    assert pictures[0] == pictures[1] == pictures[2]
    assert rows[0] == rows[1] == rows[2] and rows[0][0] == "bullseye"
    app = make_app(screen, apps, simulated_range_m=15.0, jump_circle_mm=20.0)
    moving = start(app, pygame.K_m)
    assert moving.controller.target.id == "bullseye" and moving.controller.pattern == "sweep"


# ---------------------------------------------------------------- history


def test_the_history_plot_draws_a_session_shot_at_a_sized_circle() -> None:
    pygame.font.init()
    theme.reset_fonts()
    assert history_view._find_target("circle-75").name == "Circle 75 mm"
    assert history_view._find_target("circle-0") is None
    pictures = {}
    with HistoryStore() as store:
        for target_id in ("circle-75", "circle-33", "circle-0"):
            c = controller(Settings(), "jump", store, Clock())
            sid = store.start_session(target_id, 7.0, 3.0, "monitor", mode="jump")
            store.add_shot(sid, c.mouse_hit(mm(c, 10.0, 5.0), 101.0).shot)
            store.add_shot(sid, c.mouse_hit(mm(c, -50.0, 0.0), 102.0).shot)
            detail = store.get_session(sid)
            surface = pygame.Surface((1280, 720))
            history_view.draw_session_plot(surface, surface.get_rect(), detail)
            paper = sum(
                1 for x in range(0, 1280, 4) for y in range(0, 720, 4)
                if surface.get_at((x, y))[:3] == PAPER
            )  # fmt: skip
            pictures[target_id] = paper
            if target_id != "circle-0":
                assert detail.summary.target_name == f"Circle {target_id[7:]} mm"
    assert pictures["circle-75"] > 200 and pictures["circle-33"] > 200  # the circle is drawn
    assert pictures["circle-0"] == 0  # an id that names no target: guides only, as before


# ---------------------------------------------------------------- exposure and brightness


def run_exposure(settings: Settings, region=None):
    """Run a session's exposure set-up on the fake camera with the Jump target at its spot."""
    c = controller(settings, "jump")
    camera = make_fake_camera(SIZE, realtime=False)
    pipeline = CameraPipeline(camera, DetectParams(), fake_calibration(camera), fake=True)

    def show(picture_: str, level: float) -> None:
        if picture_ == PICTURE_REFERENCE:
            pipeline.show_on_fake_screen(render.field_bgr(SIZE, level))
            return
        layer, pos = render.target_layer(c.target, c.spot, c.scale, level, SIZE)
        show.rect = tuple(layer.get_rect(topleft=pos))
        pipeline.show_on_fake_screen(render.training_picture_bgr(SIZE, layer, pos))

    layer, pos = render.target_layer(c.target, c.spot, c.scale, 1.0, SIZE)
    rect = tuple(layer.get_rect(topleft=pos)) if region is None else region
    setup = ExposureSetup(pipeline, 0.6, show=show, region=rect, fast=True)
    now = 0.0
    setup.start(now)
    for _ in range(400):
        pipeline.step()
        pipeline.step()
        now += 0.05
        setup.update(now)
        if setup.done:
            return setup.result, pipeline, c, rect
    raise AssertionError("the exposure set-up did not finish")


@pytest.mark.parametrize(("size", "range_m"), [(20.0, 7.0), (75.0, 7.0), (300.0, 15.0)])
def test_the_brightness_of_a_small_circle_is_measured_on_the_circle(size, range_m) -> None:
    settings = Settings(jump_circle_mm=size, simulated_range_m=range_m)
    result, pipeline, c, rect = run_exposure(settings)
    assert c.target.id == f"circle-{size:.0f}" and c.training_mode == "jump"
    assert result.measured_on_target is True and not result.fell_back
    assert result.region_px >= MIN_REGION_PX and result.fallback_note is None
    assert result.locked_on_reference and result.reached
    # The camera sees the circle's paper inside the aim band, not the dark around it.
    assert 120 <= result.after <= BRIGHT_AIM_HIGH, result
    whole = pipeline.measure_brightness()
    reading = pipeline.measure_brightness_in(rect)
    assert reading.on_region and reading.value == pytest.approx(result.after, abs=3)
    assert pipeline.measure_brightness(rect) == reading.value
    if size < 75.0:  # far under 1 % of the screen: the whole-screen figure misses it
        assert whole < reading.value - 50
    text = "\n".join(result.lines())
    assert f"Measured on the target itself ({result.region_px} camera pixels" in text
    assert "NOT measured" not in text and result.to_dict()["fell_back"] is False


def test_a_region_too_small_to_measure_is_said_not_hidden() -> None:
    tiny = (640.0, 360.0, 3.0, 3.0)
    result, pipeline, _c, _rect = run_exposure(Settings(jump_circle_mm=20.0), region=tiny)
    assert result.measured_on_target is False and result.fell_back
    assert result.region_px < MIN_REGION_PX
    reading = pipeline.measure_brightness_in(tiny)
    assert reading.fell_back and not reading.on_region
    assert reading.value == pipeline.measure_brightness()  # the whole screen's figure
    text = "\n".join(result.lines())
    assert "NOT measured on the target" in text and "WHOLE SCREEN" in text
    assert "at least 25 are needed" in text and "Measured on the target itself" not in text
    assert result.fallback_note.startswith("The target covers") and result.to_dict()["fell_back"]
    # Nothing asked for is no fallback; a pipeline that cannot say stays silent, as before.
    whole = pipeline.measure_brightness_in()
    assert whole.region_px is None and not whole.fell_back
    assert BrightnessReading(None).fell_back is False
    silent = ExposureResult()
    assert silent.measured_on_target is None and not silent.fell_back
    assert all("easured on the target" not in line for line in silent.lines())


def test_a_fake_camera_jump_session_measures_the_circle_and_f_lands_beside_it(
    screen, apps
) -> None:
    app = make_app(screen, apps, CAMERA_FAKE)
    jump = start(app, pygame.K_j)
    c = jump.controller
    assert c.target.id == "circle-75"
    assert pump(app, 6.0, until=lambda: not jump.settling)
    setup = jump.exposure_result
    assert setup.measured_on_target is True and setup.region_px >= MIN_REGION_PX
    assert setup.locked_on_reference and setup.reached and 120 <= setup.after <= BRIGHT_AIM_HIGH
    assert jump.bright_note == ""
    assert pump(app, 1.0, until=lambda: not c.motion_paused)
    pump(app, 0.5)
    with app.pipeline._lock:
        app.pipeline.detector.reset_counters()
    spot = c.history.latest()
    send(app, click(spot))  # the fake camera's "laser", on the circle
    assert pump(app, 4.0, until=lambda: len(c.records) == 1), app.pipeline.snapshot()
    first = c.records[0].shot
    assert first.score.hit and first.score.zone == "hit" and first.score.radius_mm < 6.0
    assert (first.target_x, first.target_y) == spot and first.mode == "jump"
    assert pump(app, 3.0, until=lambda: c.jumps == 1)
    pump(app, 0.6)
    spot = c.history.latest()
    radius = c.circle_radius_px()
    send(app, key(pygame.K_f))  # a simulated flash: beside the circle, on the dark
    drawn = jump.flash_request or jump.flash_on
    assert drawn is not None and math.dist(drawn, spot) > radius + 10
    assert math.dist(drawn, spot) <= 3 * radius + 1
    assert pump(app, 4.0, until=lambda: len(c.records) == 2), app.pipeline.snapshot()
    second = c.records[1]
    assert second.sim_error_px is not None and second.sim_error_px < 8 and c.sim_missed == 0
    assert not second.shot.score.hit and (second.shot.target_x, second.shot.target_y) == spot
    assert second.shot.score.radius_mm == pytest.approx(
        math.dist(drawn, spot) / c.scale, abs=8 / c.scale
    )
    assert pump(app, 3.0, until=lambda: c.jumps == 2)  # hit or miss: it jumps
    pump(app, 0.8)
    assert len(c.records) == 2  # the jumps themselves were not taken for shots
    assert app.pipeline.snapshot()["counters"]["global_changes"] == 0
    send(app, key(pygame.K_ESCAPE))
    saved = app.store.get_session(c.session_id)
    assert saved.summary.target_id == "circle-75" and [s.mode for s in saved.shots] == ["jump"] * 2


# ---------------------------------------------------------------- the self-test's jump stage


def test_jump_target_lines_say_what_was_shot_at_and_how_it_was_measured() -> None:
    seen = {
        "jump_target": "small circle, 75 mm", "width_mm_glass": 32.1, "width_px": 205.7,
        "width_cam_px": 49.6, "brightness_before": 201.0, "brightness": 168.0,
        "region_cam_px": 2400, "measured_on_target": True, "level_used": 0.5,
        "dimming_steps": 1, "too_bright": False,
    }  # fmt: skip
    jump = {"target": "circle-75", "target_name": "Circle 75 mm", "target_seen": seen}
    text = "\n".join(sm.jump_target_lines(jump))
    assert "Target: Circle 75 mm (Settings, Jump target: small circle, 75 mm)." in text
    assert "32 mm across on the glass (206 screen px), about 50 px across in the camera" in text
    assert "(0 to 255, aim 150 to 190): 168, measured on the target itself (2400 camera" in text
    assert "first 201, so it was drawn darker (0.50, 1 steps)" in text and "WARNING" not in text
    fell = dict(seen, measured_on_target=False, region_cam_px=9, brightness=12.0, dimming_steps=0)
    text = "\n".join(sm.jump_target_lines(dict(jump, target_seen=fell)))
    assert "Brightness NOT measured on the target" in text and "covers 9 camera pixels" in text
    assert "WHOLE SCREEN" in text and "The whole screen read 12." in text
    bright = dict(seen, too_bright=True, brightness=230.0)
    assert "WARNING" in "\n".join(sm.jump_target_lines(dict(jump, target_seen=bright)))
    none = dict(seen, brightness=None)
    assert "not measured (no camera picture)" in "\n".join(
        sm.jump_target_lines(dict(jump, target_seen=none))
    )
    assert sm.jump_target_lines({"target": "bullseye"}) == []  # an older report: nothing added


def _selftest(tmp_path, settings: Settings, seconds: int) -> tuple[int, dict, str]:
    config.save_settings(settings)
    out = tmp_path / "result"
    code = main(
        ["--selftest", str(seconds), "--out", str(out), "--fake-camera", "--windowed",
         "--stages", "motion"]
    )  # fmt: skip
    return code, json.loads((out / "selftest.json").read_text()), (out / "selftest.txt").read_text()


def test_the_selftest_jump_stage_uses_and_reports_the_small_circle(tmp_path, data_dir) -> None:
    settings = Settings(safety_acknowledged=True, simulated_range_m=15.0)
    code, report, text = _selftest(tmp_path, settings, 22)
    assert code == 0, text
    stages = report["motion"]
    assert {run["target"] for run in stages["moving"]} == {"bullseye"}  # the moving stage: as set
    jump = stages["jump"]
    assert "skipped" not in jump, jump
    assert (jump["target"], jump["target_name"]) == ("circle-75", "Circle 75 mm")
    seen = jump["target_seen"]
    ppm = report["display"]["px_per_mm"]
    assert seen["jump_target"] == "small circle, 75 mm"
    assert seen["width_mm_glass"] == pytest.approx(75.0 * 3.0 / 15.0, abs=0.1)  # 15 mm
    assert seen["width_px"] == pytest.approx(15.0 * ppm, abs=0.5)
    assert 5.0 < seen["width_cam_px"] < seen["width_px"]
    assert seen["measured_on_target"] is True and seen["region_cam_px"] >= MIN_REGION_PX
    assert 100 <= seen["brightness"] <= BRIGHT_AIM_HIGH and seen["too_bright"] is False
    assert jump["jumps"] >= 1 and jump["false_detections"] == 0 and jump["global_changes"] == 0
    assert jump["summary"]["drawn"] >= 2
    for flash in jump["flashes"]:
        assert flash["detected"] and flash["right_spot"] is True, flash
        assert flash["kind"] in ("above", "below", "left", "right")  # beside it, never on it
        assert flash["score_error_mm"] < 12.0, flash
    assert "Target: Circle 75 mm (Settings, Jump target: small circle, 75 mm)." in text
    assert "15 mm across on the glass" in text and "in the camera picture" in text
    assert "measured on the target itself" in text and "NOT measured" not in text
    assert report["verdict"].startswith("PASS"), text
    assert not config.history_path().exists()  # nothing the app keeps was touched


def test_the_selftest_jump_stage_uses_the_chosen_target_when_set_so(tmp_path, data_dir) -> None:
    settings = Settings(safety_acknowledged=True, simulated_range_m=15.0, jump_target="selected")
    code, report, text = _selftest(tmp_path, settings, 22)
    assert code == 0, text
    jump = report["motion"]["jump"]
    assert jump["target"] == "bullseye" and "skipped" not in jump
    assert jump["target_seen"]["jump_target"] == "Bullseye (ISSF 25 m precision pistol)"
    assert jump["target_seen"]["measured_on_target"] is True
    assert "Target: Bullseye (ISSF 25 m precision pistol) (Settings, Jump target:" in text
    for flash in jump["flashes"]:
        assert flash["detected"] and flash["right_spot"] is True, flash


def test_static_selftest_stages_do_not_mention_the_jump_target(tmp_path, data_dir) -> None:
    config.save_settings(Settings(safety_acknowledged=True, simulated_range_m=15.0))
    out = tmp_path / "result"
    code = main(["--selftest", "9", "--out", str(out), "--fake-camera", "--windowed",
                 "--stages", "basic"])  # fmt: skip
    report = json.loads((out / "selftest.json").read_text())
    text = (out / "selftest.txt").read_text()
    assert code == 0 and report["target"]["id"] == "bullseye" and "Jump target" not in text
    assert report["exposure_setup"]["measured_on_target"] is True
    assert "Measured on the target itself" in text
    assert np.isfinite(report["exposure_setup"]["after"])
