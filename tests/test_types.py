"""Shared dataclasses: field names, round trips, tolerant settings parsing."""

import dataclasses
import json
import subprocess
import sys

import pytest

from dryfire.types import (
    DEFAULT_MOTION_DELAY_MS,
    MOTION_PATTERNS,
    MOTION_SPEEDS,
    TRAINING_MODES,
    Detection,
    DetectParams,
    DisplayProfile,
    ScoreResult,
    Settings,
    Shot,
    default_displays,
)


def _names(cls: type) -> list[str]:
    return [f.name for f in dataclasses.fields(cls)]


def test_field_names_match_the_agreed_shapes() -> None:
    assert _names(Detection) == ["t", "cam_x", "cam_y", "strength", "area"]
    assert _names(ScoreResult) == ["hit", "zone", "points", "x_mm", "y_mm", "radius_mm"]
    assert _names(Shot) == [
        "t", "screen_x", "screen_y", "score", "source",
        "mode", "pattern", "speed_mm_s", "target_x", "target_y",
    ]  # fmt: skip
    assert _names(DisplayProfile) == ["name", "width_px", "height_px", "width_mm", "height_mm"]
    assert _names(DetectParams) == [
        "sensitivity",
        "min_brightness_jump",
        "red_dominance",
        "min_area_px",
        "max_area_px",
        "refractory_s",
        "max_flash_frames",
    ]
    assert _names(Settings) == [
        "camera_name",
        "camera_width",
        "camera_height",
        "camera_fps",
        "shooter_distance_m",
        "simulated_range_m",
        "target_id",
        "active_display",
        "displays",
        "detect",
        "safety_acknowledged",
        "display_index",
        "bullet_diameter_mm",
        "sim_flash_ms",
        "target_brightness",
        "lock_exposure",
        "exposure_reference",
        "training_mode",
        "motion_pattern",
        "motion_speed",
        "jump_after_hits",
        "motion_delay_ms",
        "jump_target",
        "jump_circle_mm",
        "display_width_px",
        "display_height_px",
        "overscan_pct",
    ]


def test_app_fields_have_defaults_and_survive_a_round_trip() -> None:
    s = Settings()
    assert (s.display_index, s.bullet_diameter_mm, s.sim_flash_ms) == (-1, 9.0, 100)
    assert (s.target_brightness, s.lock_exposure) == (0.6, True)
    s.display_index, s.bullet_diameter_mm, s.sim_flash_ms = 1, 5.6, 66
    s.target_brightness, s.lock_exposure = 0.45, False
    again = Settings.from_dict(json.loads(json.dumps(s.to_dict())))
    assert again == s
    # A settings file written before these fields existed still loads.
    old = Settings.from_dict({"camera_name": "X", "target_brightness": "bright"})
    assert (old.camera_name, old.display_index, old.target_brightness) == ("X", -1, 0.6)


def test_defaults() -> None:
    s = Settings()
    assert s.camera_name == "HD Pro Webcam C920"
    assert (s.camera_width, s.camera_height, s.camera_fps) == (1280, 720, 30)
    assert s.shooter_distance_m == 3.0
    assert s.simulated_range_m == 7.0
    assert s.target_id == "bullseye"
    assert s.active_display == "monitor"
    assert s.safety_acknowledged is False
    assert s.detect == DetectParams()
    assert list(s.displays) == ["monitor"]
    d = s.displays["monitor"]
    assert (d.width_px, d.height_px, d.width_mm, d.height_mm) == (2560, 1440, 597.0, 336.0)
    p = DetectParams()
    assert (p.sensitivity, p.min_brightness_jump, p.red_dominance) == (0.5, 40, 1.3)
    assert (p.min_area_px, p.max_area_px, p.refractory_s, p.max_flash_frames) == (2, 1500, 0.25, 12)


def test_defaults_are_not_shared_between_instances() -> None:
    a, b = Settings(), Settings()
    a.displays["monitor"].width_mm = 1.0
    a.detect.sensitivity = 0.9
    assert b.displays["monitor"].width_mm == 597.0
    assert b.detect.sensitivity == 0.5
    assert default_displays()["monitor"].width_mm == 597.0


def test_frozen_records_cannot_be_changed() -> None:
    det = Detection(1.0, 2.0, 3.0, 0.5, 9.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        det.t = 2.0  # type: ignore[misc]


def test_px_per_mm() -> None:
    d = DisplayProfile("monitor", 2560, 1440, 640.0, 360.0)
    assert d.px_per_mm == pytest.approx(4.0)


def test_detection_round_trip() -> None:
    det = Detection(t=12.5, cam_x=640.25, cam_y=360.75, strength=0.8, area=14.0)
    assert Detection.from_dict(json.loads(json.dumps(det.to_dict()))) == det


def test_shot_round_trip_through_json() -> None:
    score = ScoreResult(hit=True, zone="X", points=10, x_mm=-3.5, y_mm=4.25, radius_mm=5.5)
    shot = Shot(t=1.25, screen_x=1280.0, screen_y=700.5, score=score, source="camera")
    again = Shot.from_dict(json.loads(json.dumps(shot.to_dict())))
    assert again == shot
    assert isinstance(again.score, ScoreResult)
    assert again.score.hit is True


def test_record_from_dict_is_strict() -> None:
    with pytest.raises(KeyError):
        ScoreResult.from_dict({"hit": True})


def test_settings_round_trip_through_json() -> None:
    s = Settings(
        camera_name="Other Cam",
        camera_width=1920,
        camera_height=1080,
        shooter_distance_m=2.4,
        simulated_range_m=15.0,
        target_id="silhouette",
        active_display="tv",
        safety_acknowledged=True,
    )
    s.displays["tv"] = DisplayProfile("tv", 3840, 2160, 1210.0, 680.0)
    s.detect = DetectParams(sensitivity=0.8, min_brightness_jump=25, red_dominance=0.0)
    again = Settings.from_dict(json.loads(json.dumps(s.to_dict())))
    assert again == s
    assert isinstance(again.displays["tv"], DisplayProfile)
    assert isinstance(again.detect, DetectParams)


def test_settings_from_dict_ignores_unknown_keys_and_fills_missing() -> None:
    s = Settings.from_dict(
        {
            "camera_name": "X",
            "from_the_future": 1,
            "detect": {"sensitivity": 0.7, "nonsense": True},
            "displays": {"monitor": {"width_px": 1920, "height_px": 1080, "width_mm": 527,
                                     "height_mm": 296, "extra": "x"}},
        }
    )
    assert s.camera_name == "X"
    assert s.camera_fps == 30
    assert s.detect.sensitivity == 0.7
    assert s.detect.max_area_px == 1500
    assert s.displays["monitor"].width_px == 1920
    assert s.displays["monitor"].width_mm == 527.0
    assert isinstance(s.displays["monitor"].width_mm, float)


def test_settings_from_dict_replaces_wrong_types_with_defaults() -> None:
    s = Settings.from_dict(
        {
            "camera_name": 5,
            "camera_width": "wide",
            "camera_fps": True,
            "shooter_distance_m": None,
            "simulated_range_m": 10,
            "safety_acknowledged": "yes",
            "detect": "not a dict",
            "displays": ["not", "a", "dict"],
        }
    )
    assert s.camera_name == "HD Pro Webcam C920"
    assert s.camera_width == 1280
    assert s.camera_fps == 30
    assert s.shooter_distance_m == 3.0
    assert s.simulated_range_m == 10.0
    assert isinstance(s.simulated_range_m, float)
    assert s.safety_acknowledged is False
    assert s.detect == DetectParams()
    assert s.displays == default_displays()


@pytest.mark.parametrize("data", [None, [], "text", 3])
def test_settings_from_dict_of_a_non_dict_gives_defaults(data: object) -> None:
    assert Settings.from_dict(data) == Settings()


def test_unusable_display_entries_are_dropped() -> None:
    s = Settings.from_dict(
        {
            "displays": {
                "zero": {"width_px": 1920, "height_px": 1080, "width_mm": 0, "height_mm": 296},
                "partial": {"width_px": 1920},
                "tv": {"width_px": 3840, "height_px": 2160, "width_mm": 1210, "height_mm": 680},
            }
        }
    )
    assert list(s.displays) == ["tv"]
    only_bad = Settings.from_dict({"displays": {"zero": {"width_px": 0}}})
    assert only_bad.displays == default_displays()


def test_display_falls_back_when_the_active_name_is_stale() -> None:
    s = Settings(active_display="gone")
    assert s.display().name == "monitor"
    s.displays = {}
    assert s.display().name == "monitor"
    s = Settings(active_display="monitor")
    assert s.display() is s.displays["monitor"]


def test_types_module_does_not_import_pygame_or_cv2() -> None:
    code = (
        "import sys, dryfire.types, dryfire.config; "
        "bad = [m for m in ('pygame', 'cv2', 'numpy') if m in sys.modules]; "
        "sys.exit(1 if bad else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], check=False)
    assert result.returncode == 0


# ---------------------------------------------------------------- moving-target modes

_MOTION_SETTINGS = (
    "training_mode",
    "motion_pattern",
    "motion_speed",
    "jump_after_hits",
    "motion_delay_ms",
)


def test_mode_constants() -> None:
    assert TRAINING_MODES == ("static", "moving", "jump")
    assert MOTION_PATTERNS == ("sweep", "drift")
    assert MOTION_SPEEDS == ("slow", "medium", "fast")


def _old_shot_dict() -> dict:
    score = ScoreResult(hit=True, zone="X", points=10, x_mm=-3.5, y_mm=4.25, radius_mm=5.5)
    return {
        "t": 1.25,
        "screen_x": 1280.0,
        "screen_y": 700.5,
        "score": score.to_dict(),
        "source": "camera",
    }


def test_an_old_shot_dict_loads_as_a_static_shot() -> None:
    shot = Shot.from_dict(_old_shot_dict())
    assert (shot.mode, shot.pattern, shot.speed_mm_s) == ("static", "", 0.0)
    assert shot.target_x is None and shot.target_y is None
    assert (shot.t, shot.screen_x, shot.screen_y, shot.source) == (1.25, 1280.0, 700.5, "camera")
    # Built the old way (five arguments) it is the same shot.
    assert shot == Shot(1.25, 1280.0, 700.5, shot.score, "camera")


@pytest.mark.parametrize("key", ["t", "screen_x", "screen_y", "score", "source"])
def test_shot_from_dict_is_still_strict_for_the_old_keys(key: str) -> None:
    data = _old_shot_dict()
    del data[key]
    with pytest.raises(KeyError):
        Shot.from_dict(data)


@pytest.mark.parametrize(
    ("mode", "pattern", "speed", "target"),
    [
        ("moving", "sweep", 100.0, (1900.5, 1080.0)),
        ("moving", "drift", 50.0, (12.25, 2000.0)),
        ("jump", "", 0.0, (3000.0, 400.0)),
        ("static", "", 0.0, (None, None)),
    ],
)
def test_shot_round_trip_of_the_motion_fields(
    mode: str, pattern: str, speed: float, target: tuple[float | None, float | None]
) -> None:
    score = ScoreResult(hit=False, zone="miss", points=0, x_mm=80.0, y_mm=-2.0, radius_mm=80.02)
    shot = Shot(
        2.5,
        100.0,
        200.0,
        score,
        "sim",
        mode=mode,
        pattern=pattern,
        speed_mm_s=speed,
        target_x=target[0],
        target_y=target[1],
    )
    data = json.loads(json.dumps(shot.to_dict()))
    assert set(data) == set(_names(Shot))
    again = Shot.from_dict(data)
    assert again == shot
    assert again.target_x is None or isinstance(again.target_x, float)


def test_an_old_settings_file_loads_as_static_with_the_motion_defaults() -> None:
    old = Settings().to_dict()
    for name in _MOTION_SETTINGS:
        del old[name]
    old["camera_name"] = "X"
    s = Settings.from_dict(json.loads(json.dumps(old)))
    assert s.camera_name == "X"
    assert (s.training_mode, s.motion_pattern, s.motion_speed) == ("static", "sweep", "medium")
    assert s.jump_after_hits == 0
    assert s.motion_delay_ms == DEFAULT_MOTION_DELAY_MS > 0
    assert s == Settings(camera_name="X")


def test_settings_round_trip_of_the_motion_fields() -> None:
    s = Settings(
        training_mode="jump",
        motion_pattern="drift",
        motion_speed="fast",
        jump_after_hits=3,
        motion_delay_ms=62.5,
    )
    again = Settings.from_dict(json.loads(json.dumps(s.to_dict())))
    assert again == s
    assert isinstance(again.jump_after_hits, int) and isinstance(again.motion_delay_ms, float)
    moving = Settings(training_mode="moving")
    assert Settings.from_dict(moving.to_dict()).training_mode == "moving"


def test_bad_motion_values_in_settings_fall_back_to_the_defaults() -> None:
    s = Settings.from_dict(
        {
            "training_mode": "teleport",
            "motion_pattern": "zigzag",
            "motion_speed": "ludicrous",
            "jump_after_hits": 11,
            "motion_delay_ms": -5,
        }
    )
    assert (s.training_mode, s.motion_pattern, s.motion_speed) == ("static", "sweep", "medium")
    assert (s.jump_after_hits, s.motion_delay_ms) == (0, DEFAULT_MOTION_DELAY_MS)
    s = Settings.from_dict(
        {
            "training_mode": 3,
            "motion_pattern": None,
            "motion_speed": ["fast"],
            "jump_after_hits": "3",
            "motion_delay_ms": "soon",
        }
    )
    assert s == Settings()
    assert Settings.from_dict({"jump_after_hits": -1}).jump_after_hits == 0
    assert Settings.from_dict({"jump_after_hits": 2.5}).jump_after_hits == 0
    assert Settings.from_dict({"jump_after_hits": True}).jump_after_hits == 0
    assert Settings.from_dict({"jump_after_hits": 10}).jump_after_hits == 10
    assert Settings.from_dict({"motion_delay_ms": 5000}).motion_delay_ms == DEFAULT_MOTION_DELAY_MS
    assert Settings.from_dict({"motion_delay_ms": 0}).motion_delay_ms == 0.0
