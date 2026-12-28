"""Settings file: data folder, round trips, tolerant loading."""

import json
import os
from pathlib import Path

import pygame

from dryfire import config
from dryfire.config import data_dir as get_data_dir
from dryfire.config import load_settings, save_settings
from dryfire.types import DetectParams, DisplayProfile, Settings


def test_sdl_dummy_drivers_are_set() -> None:
    assert os.environ["SDL_VIDEODRIVER"] == "dummy"
    assert os.environ["SDL_AUDIODRIVER"] == "dummy"
    pygame.display.init()
    try:
        assert pygame.display.get_driver() == "dummy"
    finally:
        pygame.display.quit()


def test_data_dir_follows_the_env_var_and_is_created(data_dir: Path) -> None:
    assert not data_dir.exists()
    assert get_data_dir() == data_dir
    assert data_dir.is_dir()


def test_data_dir_default_location(monkeypatch) -> None:
    monkeypatch.delenv("DRYFIRE_DATA_DIR")
    made: list[Path] = []
    monkeypatch.setattr(Path, "mkdir", lambda self, **kw: made.append(self))
    expected = Path.home() / "Library" / "Application Support" / "DryFireTrainer"
    assert get_data_dir() == expected
    assert made == [expected]


def test_file_paths_are_inside_the_data_dir(data_dir: Path) -> None:
    assert config.settings_path() == data_dir / "settings.json"
    assert config.history_path() == data_dir / "history.sqlite3"
    assert config.calibration_path("monitor") == data_dir / "calibration-monitor.json"
    assert config.calibration_path("../up/tv").parent == data_dir


def test_missing_file_gives_defaults_and_writes_nothing(data_dir: Path) -> None:
    assert load_settings() == Settings()
    assert not (data_dir / "settings.json").exists()


def test_default_displays_has_the_monitor_placeholder() -> None:
    monitor = load_settings().displays["monitor"]
    assert monitor == DisplayProfile("monitor", 2560, 1440, 597.0, 336.0)
    assert config.DEFAULT_DISPLAYS == {"monitor": monitor}


def test_save_then_load_round_trip(data_dir: Path) -> None:
    s = Settings(camera_name="Other Cam", shooter_distance_m=2.2, safety_acknowledged=True)
    s.active_display = "tv"
    s.displays["tv"] = DisplayProfile("tv", 3840, 2160, 1210.0, 680.0)
    s.displays["monitor"].width_mm = 600.0
    s.detect = DetectParams(sensitivity=0.9, refractory_s=0.4, max_flash_frames=6)
    save_settings(s)
    assert (data_dir / "settings.json").is_file()
    assert not (data_dir / "settings.json.tmp").exists()
    assert load_settings() == s


def test_save_replaces_the_previous_file(data_dir: Path) -> None:
    save_settings(Settings(target_id="silhouette"))
    save_settings(Settings(target_id="circle"))
    assert load_settings().target_id == "circle"


def test_load_tolerates_unknown_and_missing_keys(data_dir: Path) -> None:
    data_dir.mkdir()
    (data_dir / "settings.json").write_text(
        json.dumps(
            {
                "simulated_range_m": 25,
                "added_in_a_later_version": {"a": 1},
                "detect": {"min_brightness_jump": 60, "old_option": 3},
            }
        )
    )
    s = load_settings()
    assert s.simulated_range_m == 25.0
    assert s.detect.min_brightness_jump == 60
    assert s.detect.sensitivity == 0.5
    assert s.camera_name == "HD Pro Webcam C920"
    assert list(s.displays) == ["monitor"]


def test_load_of_broken_json_gives_defaults_and_keeps_a_copy(data_dir: Path) -> None:
    data_dir.mkdir()
    (data_dir / "settings.json").write_text('{"camera_name": "half written')
    assert load_settings() == Settings()
    assert (data_dir / "settings.json.bad").read_text() == '{"camera_name": "half written'


def test_load_of_empty_or_non_object_file_gives_defaults(data_dir: Path) -> None:
    data_dir.mkdir()
    for text in ("", "[1, 2, 3]", "null", '"text"'):
        (data_dir / "settings.json").write_text(text)
        assert load_settings() == Settings()
