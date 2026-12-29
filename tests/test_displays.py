"""A TV as the target screen: choosing and remembering it, its size, overscan, 4K scaling.

Pure logic with fake screen lists: no TV, camera or real display needed.
"""

from __future__ import annotations

import cv2
import numpy as np
import pygame
import pytest

from dryfire import config, displays
from dryfire.calibration import calibrate_frame, marker_layout, render_markers
from dryfire.geometry import fit_on_display, px_per_target_mm
from dryfire.motion import calibration_margin_px
from dryfire.targets import all_targets
from dryfire.types import DisplayProfile, Settings
from dryfire.ui.session import motion_bounds, working_display
from dryfire.ui.settings_model import SettingsEditor

MAC = (3024, 1964)  # a MacBook's own screen
TV4K = (3840, 2160)
TV_HD = (1920, 1080)
TV_DISTANCE_M = 2.134  # the standing distance for the TV: 7 ft (the default 3 m is the monitor's)


# ------------------------------------------------------------------ choosing a screen


def test_tv_only_is_chosen_with_nothing_remembered() -> None:
    assert displays.choose_screen(None, -1, (0, 0), [TV4K]) == (0, "")


def test_remembered_tv_is_found_again_after_displays_reorder() -> None:
    # Remembered while the TV was display 1 (beside the Mac); now it comes first.
    assert displays.choose_screen(None, 1, TV4K, [MAC, TV4K]) == (1, "")
    assert displays.choose_screen(None, 1, TV4K, [TV4K, MAC]) == (0, "")


def test_remembered_tv_only_when_mac_screen_is_off() -> None:
    assert displays.choose_screen(None, 1, TV4K, [TV4K]) == (0, "")


def test_missing_remembered_screen_falls_back_to_the_largest_with_a_message() -> None:
    index, message = displays.choose_screen(None, 1, TV4K, [MAC])
    assert index == 0
    assert "3840x2160" in message and "not connected" in message and "3024x1964" in message
    # Largest of several.
    assert displays.choose_screen(None, 2, TV4K, [TV_HD, MAC, (1280, 800)])[0] == 1


def test_two_screens_of_one_size_keep_the_remembered_index() -> None:
    assert displays.choose_screen(None, 1, TV_HD, [TV_HD, TV_HD]) == (1, "")
    assert displays.choose_screen(None, 5, TV_HD, [MAC, TV_HD, TV_HD]) == (1, "")


def test_without_a_remembered_size_it_behaves_as_before() -> None:
    sizes = [(1440, 900), (2560, 1440)]
    assert displays.choose_screen(None, -1, (0, 0), sizes) == (1, "")
    assert displays.choose_screen(None, 0, (0, 0), sizes) == (0, "")
    assert displays.choose_screen(None, 5, (0, 0), sizes) == (1, "")
    assert displays.choose_screen(None, -1, (0, 0), []) == (0, "")


def test_automatic_ignores_a_stale_size() -> None:
    assert displays.choose_screen(None, -1, TV4K, [MAC, (1440, 900)]) == (0, "")


def test_display_argument_wins_and_is_checked() -> None:
    assert displays.choose_screen(0, 1, TV4K, [MAC, TV4K]) == (0, "")
    with pytest.raises(ValueError, match="no display 2"):
        displays.choose_screen(2, -1, (0, 0), [MAC, TV4K])


def test_remember_screen_stores_index_and_size() -> None:
    s = Settings()
    assert displays.remember_screen(s, 1, [MAC, TV4K])
    assert (s.display_index, s.display_width_px, s.display_height_px) == (1, 3840, 2160)
    assert not displays.remember_screen(s, 1, [MAC, TV4K])  # nothing new
    assert displays.remember_screen(s, -1, [MAC, TV4K])  # back to automatic
    assert (s.display_index, s.display_width_px, s.display_height_px) == (-1, 0, 0)


def test_settings_row_remembers_the_size_and_it_is_saved() -> None:
    editor = SettingsEditor(
        Settings(), screen_size=TV4K, display_count=2, display_sizes=[MAC, TV4K]
    )
    editor.adjust("display_index", +1)  # display 0
    editor.adjust("display_index", +1)  # display 1 = the TV
    assert editor.row("display_index").value() == "display 1 (3840x2160)"
    loaded = config.load_settings()
    assert (loaded.display_index, loaded.display_width_px, loaded.display_height_px) == (
        1,
        3840,
        2160,
    )
    editor.adjust("display_index", +1)  # back to automatic
    assert config.load_settings().display_width_px == 0


def test_old_settings_files_load_and_new_fields_validate() -> None:
    old = Settings.from_dict({"camera_name": "X", "display_index": 1})
    assert (old.display_width_px, old.display_height_px, old.overscan_pct) == (0, 0, 0.0)
    bad = Settings.from_dict({"overscan_pct": 50, "display_width_px": -3, "display_height_px": 9})
    assert (bad.overscan_pct, bad.display_width_px, bad.display_height_px) == (0.0, 0, 0)
    good = Settings.from_dict(
        {"overscan_pct": 2.5, "display_width_px": 3840, "display_height_px": 2160}
    )
    assert good.overscan_pct == 2.5 and good.display_width_px == 3840
    assert Settings.from_dict(good.to_dict()) == good


# ------------------------------------------------------------------ true size of a big TV


def test_56_inch_16_9_is_about_1240_mm_wide() -> None:
    for px in (TV4K, TV_HD):
        width, height = displays.lit_size_from_diagonal(56, *px)
        assert width == pytest.approx(1239.7, abs=0.2)
        assert height == pytest.approx(697.3, abs=0.2)
    profile = DisplayProfile("tv", *TV4K, 1239.7, 697.3)
    assert displays.diagonal_inches(profile) == pytest.approx(56, abs=0.01)
    with pytest.raises(ValueError):
        displays.lit_size_from_diagonal(0, *TV4K)


def test_diagonal_row_accepts_a_tv_and_lit_width_allows_1219_mm() -> None:
    """A 55 in TV: a 1219 mm (48 in) wide picture, a 55 in 16:9 screen."""
    editor = SettingsEditor(Settings(), screen_size=TV4K)
    assert editor.set_text("diagonal_in", "55") is None
    profile = editor.settings.display()
    assert profile.width_mm == pytest.approx(1217.6, abs=0.2)
    assert profile.height_mm == pytest.approx(684.9, abs=0.2)
    assert editor.set_text("width_mm", "1219") is None
    assert editor.settings.display().width_mm == 1219.0


def test_a_new_profile_per_display_keeps_its_own_size_and_calibration_file() -> None:
    editor = SettingsEditor(Settings(), screen_size=TV4K)
    assert editor.add_display("TV") is None
    editor.set_text("diagonal_in", "55")
    s = editor.settings
    assert s.displays["monitor"].width_mm == 597.0
    assert s.displays["TV"].width_mm > 1200
    assert config.calibration_path("TV") != config.calibration_path("monitor")


def test_pixel_size_comes_from_the_real_surface_in_any_mode() -> None:
    """4K, or a scaled 1920x1080 mode of the same TV: the same size on the glass."""
    sizes = {}
    for mode in (TV4K, TV_HD, (2560, 1440)):
        s = Settings()
        s.displays = {"tv": DisplayProfile("tv", 1, 1, 1219.0, 686.0)}
        s.active_display = "tv"
        profile, changed = working_display(s, mode, True)
        assert (profile.width_px, profile.height_px) == mode and changed
        scale = px_per_target_mm(profile, TV_DISTANCE_M, 7.0)
        sizes[mode] = 150.0 * scale / profile.px_per_mm  # the 150 mm plate, in mm on the glass
        assert displays.pixel_shape_problem(profile) is None
    assert set(round(v, 6) for v in sizes.values()) == {round(150.0 * TV_DISTANCE_M / 7.0, 6)}


def test_pixel_shape_problem_flags_a_wrong_aspect() -> None:
    assert displays.pixel_shape_problem(DisplayProfile("tv", 3840, 2160, 1219, 686)) is None
    odd = DisplayProfile("tv", 1280, 1024, 1219, 686)  # a 5:4 mode of a 16:9 picture
    assert "not be square" in (displays.pixel_shape_problem(odd) or "")


def test_new_screen_hint_only_for_the_untouched_placeholder() -> None:
    s = Settings()
    assert displays.new_screen_hint(s.display(), (2560, 1440)) is None
    assert "1219 mm" in (displays.new_screen_hint(s.display(), TV4K) or "")
    tv = DisplayProfile("tv", *TV4K, 1219.0, 686.0)
    assert displays.new_screen_hint(tv, TV4K) is None
    assert displays.large_screen_notes(tv, TV4K)
    assert displays.large_screen_notes(s.display(), TV4K) == []


@pytest.mark.parametrize("target", all_targets(), ids=lambda t: t.id)
def test_every_target_fits_the_1219_mm_tv_at_7_ft_with_5_percent_overscan(target) -> None:
    tv = DisplayProfile("tv", *TV4K, 1219.0, 686.0)
    assert fit_on_display(target.size_mm, tv, TV_DISTANCE_M, 7.0).fits
    # ... and with a 5% overscan margin on the TV there is still room.
    inset = displays.overscan_inset_px(TV4K, 5.0)
    assert fit_on_display(target.size_mm, tv, TV_DISTANCE_M, 7.0, max(inset)).fits


# ------------------------------------------------------------------ overscan


def test_overscan_inset() -> None:
    assert displays.overscan_inset_px(TV4K, 0) == (0, 0)
    assert displays.overscan_inset_px(TV4K, 2.5) == (96, 54)
    assert displays.overscan_inset_px(TV4K, 99) == displays.overscan_inset_px(TV4K, 10)
    assert displays.overscan_inset_px(TV4K, float("nan")) == (0, 0)
    assert displays.overscan_inset_px(TV4K, -3) == (0, 0)


def test_overscan_is_set_on_the_edge_check_screen_and_saved() -> None:
    from dryfire.app import App, AppOptions
    from dryfire.types import Settings as S
    from dryfire.ui.screens import EdgeCheckScreen

    settings = S()
    settings.safety_acknowledged = True
    pygame.display.init()
    pygame.font.init()
    app = App(pygame.display.set_mode((1280, 720)), settings, None, AppOptions(fullscreen=False))
    app.push(EdgeCheckScreen(app))
    right = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT, unicode="")
    left = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFT, unicode="")
    for _ in range(3):
        app.top.handle_event(right)
    assert config.load_settings().overscan_pct == 1.5
    assert app.overscan_inset() == (round(1280 * 0.015), round(720 * 0.015))
    for _ in range(40):
        app.top.handle_event(right)
    assert settings.overscan_pct == 10.0
    for _ in range(40):
        app.top.handle_event(left)
    assert settings.overscan_pct == 0.0 and app.overscan_inset() == (0, 0)
    app.top.render(app.screen)  # draws without error
    app.top.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a, unicode="a"))
    assert not isinstance(app.top, EdgeCheckScreen)
    pygame.quit()


def test_markers_stay_inside_the_inset_and_zero_inset_is_unchanged() -> None:
    assert marker_layout(TV_HD, (0, 0)) == marker_layout(TV_HD)
    inset = displays.overscan_inset_px(TV_HD, 5.0)
    layout = marker_layout(TV_HD, inset)
    for spot in layout.values():
        assert spot.x >= inset[0] and spot.y >= inset[1]
        assert spot.x + spot.side <= TV_HD[0] - inset[0]
        assert spot.y + spot.side <= TV_HD[1] - inset[1]
    image = render_markers(TV_HD, inset)
    assert image.shape == (TV_HD[1], TV_HD[0])
    assert image[: inset[1]].min() == 255 and image[:, : inset[0]].min() == 255


def test_calibration_works_with_an_inset_pattern() -> None:
    size = TV_HD
    inset = displays.overscan_inset_px(size, 5.0)
    grey = render_markers(size, inset)
    # View it from a camera: scale the screen picture into a 1280x720 frame.
    quad = np.array([[250, 130], [1010, 160], [1000, 600], [240, 630]], dtype=np.float32)
    corners = np.array([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]], np.float32)
    warp = cv2.getPerspectiveTransform(corners, quad)
    frame = cv2.warpPerspective(
        cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR), warp, (1280, 720), borderValue=(60, 60, 60)
    )
    result = calibrate_frame(frame, size, inset=inset)
    assert result.ok, result.message
    assert result.calibration is not None and result.calibration.markers_used >= 12


def test_motion_margin_follows_the_calibration_markers_inside_the_inset() -> None:
    from dryfire.targets import get_target

    target = get_target("bullseye")
    size = TV_HD
    inset = displays.overscan_inset_px(size, 5.0)
    layout = marker_layout(size, inset)
    scale = 1.0
    plain = motion_bounds(target, scale, size)
    cropped = motion_bounds(target, scale, size, 0.0, inset)
    half_w = target.size_mm[0] * scale / 2
    assert plain.left - half_w == calibration_margin_px(size)
    assert cropped.left - half_w == layout[0].x  # the left edge of the first marker
    assert cropped.left > plain.left and cropped.top > plain.top
    assert size[0] - cropped.right - half_w == pytest.approx(
        size[0] - (layout[14].x + layout[14].side), abs=1
    )
    # default inset = old behaviour
    assert motion_bounds(target, scale, size, 0.0, (0, 0)) == plain


# ------------------------------------------------------------------ edge pattern


def test_edge_frames_run_from_the_edge_inward() -> None:
    frames = displays.edge_frames(TV_HD)
    assert frames[0] == (0.0, (0, 0, 1919, 1079))
    assert [f[0] for f in frames] == [float(i) for i in range(11)]
    lefts = [f[1][0] for f in frames]
    assert lefts == sorted(lefts) and lefts[-1] == 192
    assert displays.suggested_overscan_pct(3) == 3.0
    assert displays.suggested_overscan_pct(40) == 10.0


def test_edge_pattern_draws_on_a_surface() -> None:
    pygame.font.init()
    surface = pygame.Surface(TV_HD)
    displays.draw_edge_pattern(surface)
    assert tuple(surface.get_at((0, 540))[:3]) == (255, 255, 255)  # the 0% frame at the edge
    assert surface.get_at((surface.get_width() // 2, 1))[:3] == (255, 255, 255)  # top edge line


# ------------------------------------------------------------------ MacBook defaults and the menu


@pytest.mark.parametrize("mac", [(3024, 1964), (1512, 982)])
def test_menu_has_no_tv_notes_on_a_macbook_with_default_settings(mac: tuple[int, int]) -> None:
    from dryfire.app import App, AppOptions

    settings = Settings()
    settings.safety_acknowledged = True
    profile, _ = working_display(settings, mac, True)  # the placeholder, at the real pixel size
    assert displays.menu_screen_notes(profile, mac) == []
    pygame.display.init()
    pygame.font.init()
    app = App(pygame.display.set_mode((1280, 720)), settings, None, AppOptions(fullscreen=False))
    app.fullscreen = True  # as on the Mac's own screen in full screen
    app.size = mac
    app.display_profile = profile
    lines = app.status_lines()
    assert not any("not be square" in n or "not set yet" in n for n in lines)
    pygame.quit()


@pytest.mark.parametrize("tv", [TV_HD, TV4K])
def test_menu_still_gives_the_tv_notes_for_a_tv(tv: tuple[int, int]) -> None:
    settings = Settings()
    profile, _ = working_display(settings, tv, True)
    assert any("not set yet" in n for n in displays.menu_screen_notes(profile, tv))
    entered = DisplayProfile("tv", tv[0], tv[1], 1219.0, 686.0)
    assert displays.menu_screen_notes(entered, tv) == (
        displays.large_screen_notes(entered, tv)
    )
    odd = DisplayProfile("tv", 1280, 1024, 1219.0, 686.0)  # an entered profile is always checked
    assert any("not be square" in n for n in displays.menu_screen_notes(odd, (1280, 1024)))


@pytest.mark.parametrize("tv", [TV_HD, TV4K])
def test_status_lines_give_the_tv_hint_through_the_app(tv: tuple[int, int]) -> None:
    from dryfire.app import App, AppOptions

    settings = Settings()
    settings.safety_acknowledged = True
    profile, _ = working_display(settings, tv, True)  # the placeholder at the TV's pixel size
    pygame.display.init()
    pygame.font.init()
    app = App(pygame.display.set_mode((1280, 720)), settings, None, AppOptions(fullscreen=False))
    app.fullscreen = True  # as on the TV in full screen
    app.size = tv
    app.display_profile = profile
    lines = app.status_lines()
    assert sum("not set yet" in n for n in lines) == 1  # said once; 16:9, so no shape warning
    assert not any("not be square" in n for n in lines)
    app.fullscreen = False  # a window is not the TV picture: no hints
    assert not any("not set yet" in n for n in app.status_lines())
    pygame.quit()


def test_selftest_picks_the_screen_like_the_app(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from dryfire.ui import pacing, selftest

    class Stop(Exception):
        pass

    asked: list[tuple] = []

    def fake_open_display(size, fullscreen, index):
        asked.append((size, fullscreen, index))
        raise Stop

    pygame.display.init()
    monkeypatch.setattr(pygame.display, "get_desktop_sizes", lambda: [(1512, 982), TV_HD])
    monkeypatch.setattr(pacing, "open_display", fake_open_display)
    run = selftest._SelfTest(30.0, tmp_path, {}, None, True, False)
    run.settings.display_width_px, run.settings.display_height_px = TV_HD
    run.settings.display_index = 0  # remembered index is wrong: the size decides
    with pytest.raises(Stop):
        run.open_screen()
    assert asked[0][2] == 1  # the TV, as the app would pick it
    asked.clear()
    run.display_arg = 0  # --display 0 wins over what is remembered
    with pytest.raises(Stop):
        run.open_screen()
    assert asked[0][2] == 0
    run.display_arg = 5  # a screen that does not exist is a plain error, not a crash
    with pytest.raises(selftest.SelfTestError):
        run.open_screen()
    pygame.display.quit()


def test_hud_text_stays_inside_the_overscan_inset() -> None:
    from dryfire.app import App, AppOptions
    from dryfire.ui.training import MODE_MOUSE, TrainingScreen

    def bright_rows(overscan: float) -> tuple[int, int, int, int]:
        settings = Settings()
        settings.safety_acknowledged = True
        settings.overscan_pct = overscan
        pygame.display.init()
        pygame.font.init()
        app = App(
            pygame.display.set_mode((1280, 720)), settings, None, AppOptions(fullscreen=False)
        )
        screen = TrainingScreen(app, MODE_MOUSE)
        surface = pygame.Surface((1280, 720))
        surface.fill((0, 0, 0))
        screen._draw_hud(surface)
        grey = pygame.surfarray.array3d(surface).sum(axis=2)  # [x][y]
        xs, ys = np.nonzero(grey)
        pygame.quit()
        return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())

    x0, x1, y0, y1 = bright_rows(0.0)
    inset_x, inset_y = displays.overscan_inset_px((1280, 720), 5.0)
    a0, a1, b0, b1 = bright_rows(5.0)
    assert a0 >= inset_x and a1 <= 1280 - 1 - inset_x
    assert b0 >= inset_y and b1 <= 720 - 1 - inset_y
    assert (a0, a1, b0, b1) != (x0, x1, y0, y1)
    assert x0 < inset_x and y0 < inset_y  # at 0 the text sits where it always did
