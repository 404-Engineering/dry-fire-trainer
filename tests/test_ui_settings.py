"""Settings edits: every change is saved at once and loads back."""

from __future__ import annotations

import math

import pytest

from dryfire import config
from dryfire.types import DetectParams, Settings
from dryfire.ui.settings_model import SettingsEditor


def make(settings: Settings | None = None, **kw) -> SettingsEditor:
    kw.setdefault("screen_size", (2560, 1440))
    kw.setdefault("camera_names", ["HD Pro Webcam C920", "MacBook Pro Camera"])
    return SettingsEditor(settings or Settings(), **kw)


def test_every_change_is_saved_at_once() -> None:
    editor = make()
    assert editor.adjust("simulated_range_m", +1)
    assert config.load_settings().simulated_range_m == 7.5
    assert editor.set_text("shooter_distance_m", "2,75") is None
    assert config.load_settings().shooter_distance_m == 2.75
    editor.adjust("target", +1)
    loaded = config.load_settings()
    assert loaded.target_id == editor.settings.target_id != "bullseye"
    editor.adjust("sensitivity", +1)
    editor.adjust("min_brightness_jump", -1)
    editor.set_text("refractory_s", "0.4")
    editor.adjust("lock_exposure", +1)
    loaded = config.load_settings()
    assert loaded.detect.sensitivity == pytest.approx(0.55)
    assert loaded.detect.min_brightness_jump == 35
    assert isinstance(loaded.detect.min_brightness_jump, int)
    assert loaded.detect.refractory_s == 0.4
    assert loaded.lock_exposure is False
    assert loaded == editor.settings


def test_values_are_clamped_and_bad_text_is_refused_without_saving() -> None:
    editor = make()
    for _ in range(40):
        editor.adjust("target_brightness", +1)
    assert editor.settings.target_brightness == 1.0
    for _ in range(40):
        editor.adjust("target_brightness", -1)
    assert editor.settings.target_brightness == pytest.approx(0.3)
    assert "number" in editor.set_text("simulated_range_m", "far")
    assert "between" in editor.set_text("simulated_range_m", "0")
    assert editor.settings.simulated_range_m == 7.0
    assert "Left and Right" in editor.set_text("target", "x")
    assert editor.adjust("diagonal_in", +1) is False


def test_display_size_by_mm_and_by_diagonal() -> None:
    editor = make(screen_size=(3840, 2160))
    assert editor.set_text("width_mm", "600") is None
    assert config.load_settings().displays["monitor"].width_mm == 600.0
    assert editor.set_text("diagonal_in", "27") is None
    profile = config.load_settings().displays["monitor"]
    assert profile.width_mm == pytest.approx(597.7, abs=0.1)
    assert profile.height_mm == pytest.approx(336.2, abs=0.1)
    assert math.hypot(profile.width_mm, profile.height_mm) / 25.4 == pytest.approx(27.0, abs=0.01)
    assert editor.row("diagonal_in").value() == "27.0 in"


def test_display_profiles_can_be_added_and_chosen() -> None:
    editor = make()
    assert editor.add_display("tv") is None
    assert editor.settings.active_display == "tv"
    editor.set_text("diagonal_in", "55")
    assert "already" in editor.add_display("tv")
    assert editor.add_display("  ") is not None
    loaded = config.load_settings()
    assert list(loaded.displays) == ["monitor", "tv"]
    assert loaded.displays["tv"].width_mm > 1000 and loaded.displays["monitor"].width_mm == 597.0
    editor.adjust("display", +1)
    assert config.load_settings().active_display == "monitor"


def test_camera_is_picked_from_the_names_found() -> None:
    editor = make()
    assert editor.row("camera_name").value() == "HD Pro Webcam C920"
    editor.adjust("camera_name", +1)
    assert config.load_settings().camera_name == "MacBook Pro Camera"
    editor.set_text("camera_name", "Some Other Cam")
    assert editor.row("camera_name").value() == "Some Other Cam (not found)"
    editor.adjust("camera_size", +1)
    loaded = config.load_settings()
    assert (loaded.camera_width, loaded.camera_height) == (1920, 1080)


def test_screen_index_and_sim_flash_steps() -> None:
    editor = make(display_count=2)
    assert editor.row("display_index").value() == "automatic (largest)"
    editor.adjust("display_index", +1)
    editor.adjust("display_index", +1)
    assert config.load_settings().display_index == 1
    editor.adjust("display_index", +1)
    assert editor.settings.display_index == -1
    editor.adjust("sim_flash_ms", -1)
    assert editor.settings.sim_flash_ms == 66
    editor.set_text("sim_flash_ms", "40")
    editor.adjust("sim_flash_ms", +1)
    assert config.load_settings().sim_flash_ms == 50


def test_warning_when_the_target_does_not_fit() -> None:
    editor = make()
    assert editor.warning() is None
    while editor.settings.target_id != "silhouette":
        editor.adjust("target", +1)
    editor.set_text("simulated_range_m", "5")
    warning = editor.warning()
    assert warning is not None and "does not fit" in warning and "6.8 m" in warning
    editor.set_text("simulated_range_m", "7")
    assert editor.warning() is None


def test_reset_detection_and_change_callback() -> None:
    seen: list[str] = []
    editor = make(on_change=seen.append)
    editor.adjust("sensitivity", +1)
    editor.adjust("max_area_px", +1)
    editor.reset_detection()
    assert editor.settings.detect == DetectParams()
    assert config.load_settings().detect == DetectParams()
    editor.adjust("sensitivity", -1)  # rows follow the new object
    assert editor.settings.detect.sensitivity == pytest.approx(0.45)
    assert seen == ["sensitivity", "max_area_px", "detect", "sensitivity"]


def test_every_row_shows_a_value() -> None:
    editor = make()
    keys = [row.key for row in editor.rows]
    assert len(keys) == len(set(keys))
    for row in editor.rows:
        assert isinstance(row.value(), str) and row.value()


# ---------------------------------------------------------------- later additions


def test_target_row_shows_the_description_of_the_chosen_target() -> None:
    editor = make()
    row = next(r for r in editor.rows if r.key == "target")
    assert "Ten rings" in row.hint_text()
    while editor.settings.target_id != "silhouette":
        editor.adjust("target", +1)
    assert row.value() == "USPSA-style silhouette"
    assert "C and D zone boundaries are approximate" in row.hint_text()


def test_exposure_reference_setting_is_saved_and_old_files_get_the_default() -> None:
    editor = make()
    assert editor.settings.exposure_reference is True
    editor.adjust("exposure_reference", +1)
    assert config.load_settings().exposure_reference is False
    assert Settings.from_dict(dict(camera_name="X")).exposure_reference is True


# ---------------------------------------------------------------- moving-target modes


def test_movement_rows_are_under_training() -> None:
    editor = make()
    keys = [row.key for row in editor.rows]
    movement = ["training_mode", "jump_after_hits", "jump_target", "jump_circle_mm",
                "motion_pattern", "motion_speed", "motion_delay_ms"]  # fmt: skip
    first = keys.index("training_mode")
    assert keys[first : first + 7] == movement
    assert keys.index("target") < first < keys.index("display")
    assert not any(editor.row(key).heading for key in movement)
    labels = [editor.row(key).label for key in movement]
    assert labels == ["Target movement", "Jump after", "Jump target", "Jump circle size",
                      "Movement pattern", "Movement speed", "Scoring delay"]  # fmt: skip


def test_target_movement_row_steps_through_the_three_modes_and_is_saved() -> None:
    editor = make()
    row = editor.row("training_mode")
    assert row.value() == "Static" and "stays" in row.hint_text()
    editor.adjust("training_mode", +1)
    assert row.value() == "Moving" and "Movement pattern" in row.hint_text()
    assert config.load_settings().training_mode == "moving"
    editor.adjust("training_mode", +1)
    assert row.value() == "Jump" and "Jump after" in row.hint_text()
    assert config.load_settings().training_mode == "jump"
    editor.adjust("training_mode", +1)
    assert row.value() == "Static"
    editor.adjust("training_mode", -1)
    assert config.load_settings().training_mode == "jump"
    assert "Left and Right" in editor.set_text("training_mode", "moving")


def test_jump_after_row() -> None:
    editor = make()
    row = editor.row("jump_after_hits")
    assert row.value() == "every shot, hit or miss"
    editor.adjust("jump_after_hits", -1)  # already at the lowest
    assert editor.settings.jump_after_hits == 0
    seen = []
    for _ in range(12):
        editor.adjust("jump_after_hits", +1)
        seen.append(row.value())
    assert seen[:3] == ["1 hit", "2 hits", "3 hits"]
    assert seen[9:] == ["10 hits", "10 hits", "10 hits"]
    assert config.load_settings().jump_after_hits == 10
    for _ in range(9):
        editor.adjust("jump_after_hits", -1)
    assert row.value() == "1 hit"
    editor.adjust("jump_after_hits", -1)  # left from 1 goes back to every shot
    assert row.value() == "every shot, hit or miss"
    assert config.load_settings().jump_after_hits == 0
    assert editor.set_text("jump_after_hits", "3") is None
    assert row.value() == "3 hits" and config.load_settings().jump_after_hits == 3
    assert isinstance(config.load_settings().jump_after_hits, int)
    assert "between" in editor.set_text("jump_after_hits", "11")
    assert "whole number" in editor.set_text("jump_after_hits", "2.5")
    assert editor.settings.jump_after_hits == 3
    assert "misses do not count" in row.hint_text()


def test_jump_after_outside_the_range_reads_as_every_shot() -> None:
    assert Settings.from_dict({"jump_after_hits": 11}).jump_after_hits == 0
    assert Settings.from_dict({"jump_after_hits": -1}).jump_after_hits == 0
    # Even if the object in memory holds a bad value, the row shows and steps sensibly.
    editor = make(Settings(jump_after_hits=99))
    assert editor.row("jump_after_hits").value() == "every shot, hit or miss"
    editor.adjust("jump_after_hits", +1)
    assert editor.settings.jump_after_hits == 1


def test_movement_pattern_and_speed_rows() -> None:
    editor = make()
    pattern, speed = editor.row("motion_pattern"), editor.row("motion_speed")
    assert pattern.value() == "Side to side"
    editor.adjust("motion_pattern", +1)
    assert pattern.value() == "Random drift"
    assert config.load_settings().motion_pattern == "drift"
    editor.adjust("motion_pattern", +1)
    assert pattern.value() == "Side to side"
    assert speed.value() == "Medium" and "10 cm/s" in speed.hint_text()
    editor.adjust("motion_speed", +1)
    assert speed.value() == "Fast" and "20 cm/s" in speed.hint_text()
    editor.adjust("motion_speed", +1)  # stops at the end
    assert speed.value() == "Fast"
    assert config.load_settings().motion_speed == "fast"
    editor.adjust("motion_speed", -1)
    editor.adjust("motion_speed", -1)
    editor.adjust("motion_speed", -1)
    assert speed.value() == "Slow" and "5 cm/s" in speed.hint_text()
    assert config.load_settings().motion_speed == "slow"


def test_scoring_delay_row_is_typed_or_stepped() -> None:
    editor = make()
    row = editor.row("motion_delay_ms")
    assert row.value() == "35 ms"  # measured on a 27 inch 4K monitor and the C920, 2026-12-09
    assert "self-test measures it" in row.hint_text()
    assert "camera and screen delay" in row.hint_text()
    editor.adjust("motion_delay_ms", +1)
    assert config.load_settings().motion_delay_ms == 40.0
    assert editor.set_text("motion_delay_ms", "62,5") is None
    assert config.load_settings().motion_delay_ms == 62.5
    editor.adjust("motion_delay_ms", -1)
    assert editor.settings.motion_delay_ms == 60.0
    assert "between" in editor.set_text("motion_delay_ms", "-1")
    assert "number" in editor.set_text("motion_delay_ms", "soon")
    for _ in range(20):
        editor.adjust("motion_delay_ms", -1)
    assert editor.settings.motion_delay_ms == 0.0
    assert config.load_settings() == editor.settings


def test_no_settings_text_is_about_live_fire() -> None:
    editor = make()
    for row in editor.rows:
        text = f"{row.label} {row.value()} {row.hint_text()}".lower()
        assert "ammunition" not in text and "live" not in text
