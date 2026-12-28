"""Tests for laser flash detection, all on synthetic frames (no camera, no display)."""

from __future__ import annotations

import json
import time
from dataclasses import replace

import numpy as np
import pytest

from dryfire import synth
from dryfire.detect import REJECT_REASONS, ShotDetector, effective_thresholds
from dryfire.synth import Flash, Marker, Scenario, SteadyLight
from dryfire.types import Detection, DetectParams

SIZE = (640, 360)
BASE = Scenario(size=SIZE, n_frames=45, seed=11)


def at(u: float, v: float) -> tuple[float, float]:
    """Camera position of a relative screen position."""
    return synth.screen_point(BASE, u, v)


# A spot on the dark part of the default target, away from the rings.
X, Y = at(0.2, 0.25)


def run(
    scenario: Scenario,
    params: DetectParams | None = None,
    use_mask: bool = True,
    **options,
) -> tuple[list[Detection], ShotDetector, list[int]]:
    """Run a scenario; return the detections, the detector and the frames they came on."""
    mask = synth.screen_mask(scenario) if use_mask else None
    det = ShotDetector(params or DetectParams(), mask, **options)
    found: list[Detection] = []
    when: list[int] = []
    for i, (frame, t) in enumerate(synth.frames(scenario)):
        d = det.process(frame, t)
        if d is not None:
            found.append(d)
            when.append(i)
    return found, det, when


def near(d: Detection, x: float, y: float, tol: float = 2.0) -> bool:
    return float(np.hypot(d.cam_x - x, d.cam_y - y)) <= tol


# ------------------------------------------------------------------ single flashes


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("background", ["dark", "white"])
def test_single_flash_found_once_within_2px(n, background):
    sc = replace(BASE, background=background, flashes=(Flash(20, X, Y, frames=n),))
    found, det, when = run(sc)
    assert len(found) == 1
    d = found[0]
    assert near(d, X, Y, 2.0)
    assert d.t == pytest.approx(sc.time_of(20))  # stamped with the first flash frame
    assert when == [20 + n]  # reported on the first dark frame after it
    assert 0.0 < d.strength <= 1.0
    assert d.area >= 2
    assert det.counters["detections"] == 1


def test_one_frame_flash_at_partial_strength():
    sc = replace(BASE, flashes=(Flash(20, X, Y, frames=1, first_frame_strength=0.35),))
    found, _, _ = run(sc)
    assert len(found) == 1 and near(found[0], X, Y)


def test_subpixel_position():
    x, y = X + 0.4, Y - 0.3
    found, _, _ = run(replace(BASE, flashes=(Flash(20, x, y, frames=2),)))
    assert len(found) == 1
    assert near(found[0], x, y, 0.3)


def test_long_150ms_flash_is_one_shot():
    flash = Flash(20, X, Y, frames=5, first_frame_strength=0.5, last_frame_strength=0.5)
    found, _, when = run(replace(BASE, flashes=(flash,)))
    assert len(found) == 1 and near(found[0], X, Y)
    assert when == [25]


def test_works_without_a_mask():
    found, _, _ = run(replace(BASE, flashes=(Flash(20, X, Y),)), use_mask=False)
    assert len(found) == 1 and near(found[0], X, Y)


def test_ten_shots_give_exactly_ten_detections():
    spots = [at(0.15 + 0.07 * i, 0.2 + 0.06 * i) for i in range(10)]
    flashes = tuple(Flash(10 + 12 * i, x, y, frames=2) for i, (x, y) in enumerate(spots))
    found, det, _ = run(replace(BASE, n_frames=135, flashes=flashes))
    assert len(found) == 10
    for d, (x, y), f in zip(found, spots, flashes, strict=True):
        assert near(d, x, y)
        assert d.t == pytest.approx(BASE.time_of(f.frame))
    assert det.counters["detections"] == 10
    assert sum(det.counters["rejects"].values()) == 0


def test_same_spot_twice_is_two_shots():
    flashes = (Flash(10, X, Y, frames=3), Flash(22, X, Y, frames=3))
    found, _, _ = run(replace(BASE, flashes=flashes))
    assert len(found) == 2 and all(near(d, X, Y) for d in found)


# ------------------------------------------------------------------ things that are not shots


def test_noise_only():
    found, det, _ = run(replace(BASE, n_frames=90, noise_sigma=5.0))
    assert found == []
    assert det.counters["candidates"] == 0


def test_noise_only_at_full_sensitivity():
    found, _, _ = run(
        replace(BASE, n_frames=90, noise_sigma=5.0, background="white"),
        DetectParams(sensitivity=1.0),
    )
    assert found == []


def test_background_change_is_not_a_shot_and_detection_recovers():
    sc = replace(BASE, n_frames=70, background_change_frame=20, flashes=(Flash(50, X, Y),))
    found, det, _ = run(sc)
    assert det.counters["global_changes"] >= 1
    assert len(found) == 1
    assert found[0].t == pytest.approx(sc.time_of(50)) and near(found[0], X, Y)


def test_background_change_to_dark_is_not_a_shot():
    sc = replace(BASE, n_frames=50, background="white", background_change_frame=20)
    assert run(sc)[0] == []


def test_slow_drift():
    sc = replace(BASE, n_frames=150, background="white", white_level=150, drift_per_frame=0.001)
    found, det, _ = run(sc)
    assert found == []
    assert det.counters["candidates"] == 0


def test_steady_red_light_is_not_a_shot_and_is_learnt():
    x2, y2 = at(0.7, 0.7)
    sc = replace(
        BASE,
        n_frames=80,
        steady_lights=(SteadyLight(x2, y2, start_frame=10),),
        flashes=(Flash(60, X, Y),),
    )
    found, det, _ = run(sc)
    assert len(found) == 1 and near(found[0], X, Y)  # the real shot, not the light
    assert det.counters["rejects"]["too_long"] == 1
    assert det.candidates[0].reason == "too_long"


def test_steady_light_that_goes_out_again_is_not_a_shot():
    x2, y2 = at(0.7, 0.7)
    sc = replace(BASE, n_frames=90, steady_lights=(SteadyLight(x2, y2, start_frame=10, frames=40),))
    assert run(sc)[0] == []


def test_light_one_frame_longer_than_max_flash_frames_is_rejected():
    params = DetectParams(max_flash_frames=4)
    ok, _, _ = run(replace(BASE, flashes=(Flash(15, X, Y, frames=4),)), params)
    too_long, det, _ = run(replace(BASE, flashes=(Flash(15, X, Y, frames=6),)), params)
    assert len(ok) == 1
    assert too_long == [] and det.counters["rejects"]["too_long"] == 1


def test_ghost_reflection_does_not_double_count():
    flash = Flash(20, X, Y, frames=3, ghost_offset=(14.0, 6.0), ghost_strength=0.5)
    found, det, _ = run(replace(BASE, flashes=(flash,)))
    assert len(found) == 1
    assert near(found[0], X, Y)  # the dot, not its reflection
    assert det.counters["rejects"]["ghost"] == 1


def test_ghost_that_fades_first_does_not_win():
    # In the partial frames the ghost is under the threshold, so it ends a frame early.
    flash = Flash(
        20, X, Y, frames=4, last_frame_strength=0.4, ghost_offset=(-15.0, 4.0), ghost_strength=0.4
    )
    found, _, _ = run(replace(BASE, flashes=(flash,)))
    assert len(found) == 1 and near(found[0], X, Y)


@pytest.mark.parametrize("background", ["dark", "white"])
def test_saturated_white_core_flash_is_found(background):
    flash = Flash(20, X, Y, frames=2, saturated=True, radius=3.0)
    found, det, _ = run(replace(BASE, background=background, flashes=(flash,)))
    assert len(found) == 1 and near(found[0], X, Y)
    assert found[0].strength == 1.0
    assert det.candidates[-1].saturated_px > 0


def test_white_flash_of_any_colour_needs_colour_test_off():
    white = Flash(20, X, Y, frames=2, bleed=1.0)  # rises the same in every channel
    found, det, _ = run(replace(BASE, flashes=(white,)))
    assert found == [] and det.counters["rejects"]["not_red"] == 1
    found, _, _ = run(replace(BASE, flashes=(white,)), DetectParams(red_dominance=0.0))
    assert len(found) == 1


def test_dim_flash_found_at_high_sensitivity_only():
    sc = replace(BASE, flashes=(Flash(20, X, Y, brightness=34.0),))
    assert run(sc, DetectParams(sensitivity=0.1))[0] == []
    assert run(sc, DetectParams(sensitivity=0.5))[0] == []
    found, _, _ = run(sc, DetectParams(sensitivity=0.95))
    assert len(found) == 1 and near(found[0], X, Y)
    assert found[0].strength < 0.2


def test_flash_outside_the_mask_is_ignored():
    outside = Flash(20, 40.0, 40.0)  # in the room, top-left of the frame
    edge_x, edge_y = at(0.0, 0.5)
    beside = Flash(30, edge_x - 12.0, edge_y)  # inside the mask's bounding box, off the screen
    found, det, _ = run(replace(BASE, flashes=(outside, beside)))
    assert found == []
    assert det.counters["candidates"] == 0
    assert len(run(replace(BASE, flashes=(outside,)), use_mask=False)[0]) == 1


def test_two_pulls_inside_refractory_count_once():
    x2, y2 = at(0.6, 0.6)
    flashes = (Flash(20, X, Y, frames=2), Flash(25, x2, y2, frames=2))  # 0.17 s apart
    found, det, _ = run(replace(BASE, flashes=flashes), DetectParams(refractory_s=0.25))
    assert len(found) == 1 and near(found[0], X, Y)
    assert det.counters["rejects"]["refractory"] == 1
    found, _, _ = run(replace(BASE, flashes=flashes), DetectParams(refractory_s=0.1))
    assert len(found) == 2


def test_hit_marker_and_score_text_are_not_shots():
    x2, y2 = at(0.6, 0.6)
    sc = replace(
        BASE,
        n_frames=90,
        flashes=(Flash(15, X, Y), Flash(60, x2, y2)),
        markers=(
            Marker(X, Y, start_frame=19, width=8, height=8),  # hit marker on the hit
            Marker(at(0.5, 0.1)[0], at(0.5, 0.1)[1], start_frame=19, width=60, height=12),
            Marker(at(0.8, 0.2)[0], at(0.8, 0.2)[1], start_frame=30, frames=3, width=6, height=6),
        ),
    )
    found, det, _ = run(sc)
    assert len(found) == 2
    assert near(found[0], X, Y) and near(found[1], x2, y2)
    assert det.counters["rejects"]["not_red"] >= 1  # the marker that blinked for 3 frames


def test_blob_larger_than_max_area_is_rejected():
    big = Flash(20, X, Y, frames=2, radius=9.0)
    found, det, _ = run(replace(BASE, flashes=(big,)), DetectParams(max_area_px=150))
    assert found == [] and det.counters["rejects"]["too_big"] >= 1
    assert len(run(replace(BASE, flashes=(big,)))[0]) == 1


def test_min_area():
    tiny = Flash(20, X, Y, frames=2, radius=0.8, brightness=250.0)
    found, det, _ = run(replace(BASE, flashes=(tiny,)), DetectParams(min_area_px=40))
    assert found == [] and det.counters["rejects"]["too_small"] == 1
    assert len(run(replace(BASE, flashes=(tiny,)), DetectParams(min_area_px=1))[0]) == 1


# ------------------------------------------------------------------ settings and options


def test_sensitivity_mapping_is_monotonic_and_neutral_at_half():
    p = DetectParams()
    mid = effective_thresholds(p)
    assert mid.brightness_jump == pytest.approx(p.min_brightness_jump)
    assert mid.red_dominance == pytest.approx(p.red_dominance)
    low = effective_thresholds(replace(p, sensitivity=0.0))
    high = effective_thresholds(replace(p, sensitivity=1.0))
    assert low.brightness_jump == pytest.approx(2 * p.min_brightness_jump)
    assert high.brightness_jump == pytest.approx(0.5 * p.min_brightness_jump)
    assert low.red_dominance > mid.red_dominance > high.red_dominance >= 1.0
    assert low.noise_k > mid.noise_k > high.noise_k
    levels = [replace(p, sensitivity=s / 10) for s in range(11)]
    steps = [effective_thresholds(level).brightness_jump for level in levels]
    assert steps == sorted(steps, reverse=True)
    assert effective_thresholds(replace(p, sensitivity=7.0)) == high  # clamped
    assert effective_thresholds(replace(p, red_dominance=0.0)).red_dominance == 0.0
    assert (mid.min_area_px, mid.max_area_px) == (p.min_area_px, p.max_area_px)
    assert (mid.refractory_s, mid.max_flash_frames) == (p.refractory_s, p.max_flash_frames)


def test_set_params_takes_effect_without_relearning():
    sc = replace(BASE, n_frames=60, flashes=(Flash(15, X, Y, brightness=34.0), Flash(40, X, Y,
                 brightness=34.0)))  # fmt: skip
    det = ShotDetector(DetectParams(sensitivity=0.1), synth.screen_mask(sc))
    found = []
    for i, (frame, t) in enumerate(synth.frames(sc)):
        if i == 30:
            det.set_params(DetectParams(sensitivity=0.95))
            assert det.params.sensitivity == 0.95
        d = det.process(frame, t)
        if d:
            found.append(d)
    assert len(found) == 1 and found[0].t == pytest.approx(sc.time_of(40))


def test_set_mask_and_frame_size_change_relearn():
    sc = replace(BASE, flashes=(Flash(20, X, Y),))
    det = ShotDetector(DetectParams(), np.zeros((360, 640), dtype=np.uint8))
    assert all(det.process(f, t) is None for f, t in synth.frames(sc))  # empty mask: nothing
    det.set_mask(synth.screen_mask(sc))
    assert sum(det.process(f, t) is not None for f, t in synth.frames(sc)) == 1
    det.set_mask(None)
    small = replace(sc, size=(320, 180), flashes=(Flash(20, X / 2, Y / 2, radius=1.5),))
    assert sum(det.process(f, t + 10) is not None for f, t in synth.frames(small)) == 1


def test_mask_of_another_size_is_resized():
    sc = replace(BASE, flashes=(Flash(20, X, Y),))
    half_mask = synth.screen_mask(replace(BASE, size=(320, 180)))
    det = ShotDetector(DetectParams(), half_mask)
    found = [d for f, t in synth.frames(sc) if (d := det.process(f, t))]
    assert len(found) == 1 and near(found[0], X, Y)


def test_bad_frame_and_bad_scale_raise():
    det = ShotDetector(DetectParams())
    with pytest.raises(ValueError):
        det.process(np.zeros((10, 10), dtype=np.uint8), 0.0)
    with pytest.raises(ValueError):
        ShotDetector(DetectParams(), scale=0.0)


@pytest.mark.parametrize("scale", [0.5, 0.75])
def test_reduced_resolution_still_within_2px(scale):
    big = replace(BASE, size=(1280, 720))
    x, y = synth.screen_point(big, 0.2, 0.25)
    sc = replace(big, n_frames=30, flashes=(Flash(15, x, y, frames=2, radius=4.0),))
    found, _, _ = run(sc, scale=scale)
    assert len(found) == 1
    assert near(found[0], x, y, 2.0)
    assert 30 < found[0].area < 600  # reported in full camera pixels


def test_startup_does_not_fire():
    # A flash in the very first frames, while the background is being learnt.
    found, _, _ = run(replace(BASE, flashes=(Flash(0, X, Y, frames=2),)))
    assert found == []


# ------------------------------------------------------------------ counters, history, debug


def test_counters_and_candidate_history():
    x2, y2 = at(0.6, 0.6)
    sc = replace(
        BASE,
        flashes=(Flash(12, X, Y), Flash(15, x2, y2), Flash(30, X, Y, ghost_offset=(14.0, 5.0))),
    )
    found, det, _ = run(sc, history=3)
    assert len(found) == 2
    c = det.counters
    assert c["frames"] == sc.n_frames
    assert c["detections"] == 2
    assert set(c["rejects"]) == set(REJECT_REASONS)
    assert c["rejects"]["refractory"] == 1 and c["rejects"]["ghost"] == 1
    assert c["candidates"] == 4 == c["detections"] + sum(c["rejects"].values())
    assert len(det.candidates) == 3  # only the last N are kept
    last = det.candidates[-1]
    assert last.accepted and last.reason == "shot" and last.frames == 2
    assert last.red_ratio > 1.3 and last.peak > 40
    json.dumps([cand.to_dict() for cand in det.candidates])
    json.dumps(c)
    assert det.last_ms > 0 and det.mean_ms > 0
    det.reset_counters()
    assert det.counters["frames"] == 0 and len(det.candidates) == 0
    det.reset()
    assert det.debug_frame() is None


def test_debug_frame():
    sc = replace(BASE, flashes=(Flash(20, X, Y, frames=3),))
    det = ShotDetector(DetectParams(), synth.screen_mask(sc))
    assert det.debug_frame() is None
    shots = {}
    for i, (frame, t) in enumerate(synth.frames(sc)):
        det.process(frame, t)
        if i in (0, 10, 21, 30):
            shots[i] = (frame, det.debug_frame())
    for frame, dbg in shots.values():
        assert dbg is not None and dbg.shape == frame.shape and dbg.dtype == np.uint8
        assert not np.array_equal(dbg, frame)  # annotated copy, the input is untouched
    # While the flash is lit the heat overlay and the ring are drawn around it.
    frame, dbg = shots[21]
    xi, yi = int(X), int(Y)
    patch = (slice(yi - 20, yi + 20), slice(xi - 20, xi + 20))
    assert np.abs(dbg[patch].astype(int) - frame[patch].astype(int)).sum() > 5000
    # The mask outline is green.
    green = (dbg[:, :, 1] == 255) & (dbg[:, :, 0] == 0) & (dbg[:, :, 2] == 0)
    assert green.sum() > 200


def test_debug_frame_without_mask_and_at_reduced_scale():
    sc = replace(BASE, flashes=(Flash(20, X, Y, frames=3),))
    det = ShotDetector(DetectParams(), None, scale=0.5)
    for i, (frame, t) in enumerate(synth.frames(sc)):
        det.process(frame, t)
        if i == 21:
            assert det.debug_frame().shape == frame.shape
    assert det.debug_frame().shape == (360, 640, 3)


# ------------------------------------------------------------------ speed


def test_speed_1280x720(capsys):
    """Budget is 33 ms a frame at 30 fps; fail well before that."""
    sc = replace(synth.named_scenarios((1280, 720))["ten"].scenario, n_frames=40)
    frames = list(synth.frames(sc))
    results = {}
    for label, mask, scale in (
        ("screen mask", synth.screen_mask(sc), 1.0),
        ("no mask (whole frame)", None, 1.0),
        ("no mask, scale 0.5", None, 0.5),
    ):
        det = ShotDetector(DetectParams(), mask, scale=scale)
        times = []
        for frame, t in frames:
            t0 = time.perf_counter()
            det.process(frame, t)
            times.append((time.perf_counter() - t0) * 1000)
        results[label] = (float(np.median(times)), float(np.max(times[2:])))
        assert det.counters["detections"] == 3
    with capsys.disabled():
        for label, (median, worst) in results.items():
            line = f"detect 1280x720, {label}: median {median:.2f} ms, worst {worst:.2f} ms"
            print(f"\n  {line}", end="")
    assert results["screen mask"][0] < 10.0
    assert results["no mask (whole frame)"][0] < 15.0


# ------------------------------------------------------------------ record and replay tools


def test_record_then_replay_round_trip(tmp_path, capsys):
    from dryfire.tools import record, replay

    sc = replace(BASE, n_frames=40, flashes=(Flash(15, X, Y), Flash(30, X + 30, Y + 20)))
    clip = tmp_path / "clips" / "test.avi"
    summary = record.record_clip(synth.SynthCamera(sc), clip, max_frames=40, camera_name="synth")
    assert clip.is_file() and record.side_file(clip).is_file()
    assert summary["frames"] == 40 and summary["lossless"] is True
    assert (summary["width"], summary["height"]) == SIZE
    saved = json.loads(record.side_file(clip).read_text())
    assert len(saved["times"]) == 40 and saved["times"][1] > saved["times"][0]

    # Lossless: what comes back is exactly what the camera gave, with its time stamps.
    back = list(replay.read_clip(clip))
    assert len(back) == 40
    for (frame, t), (want, want_t) in zip(back, synth.frames(sc), strict=True):
        assert np.array_equal(frame, want)
        assert t == pytest.approx(want_t)

    with pytest.raises(FileExistsError):  # never replaces a clip without being told to
        record.record_clip(synth.SynthCamera(sc), clip, max_frames=5)

    out = tmp_path / "debug"
    code = replay.main([str(clip), "--out", str(out), "--params", "sensitivity=0.6"])
    assert code == 0
    text = capsys.readouterr().out
    assert text.count("shot ") == 2 and "frames 40" in text and "rejects:" in text
    result = json.loads((out / "replay.json").read_text())
    assert len(result["detections"]) == 2
    assert result["detections"][0]["t_rel"] == pytest.approx(15 / 30)
    assert result["params"]["sensitivity"] == 0.6
    pngs = sorted(p.name for p in out.glob("frame-*.png"))
    assert 2 <= len(pngs) < 40 and sum("-shot" in p for p in pngs) == 2


def test_record_stops_after_seconds_and_when_the_camera_ends(tmp_path):
    from dryfire.tools import record

    sc = replace(BASE, size=(160, 90), n_frames=100)
    summary = record.record_clip(synth.SynthCamera(sc), tmp_path / "a", seconds=0.5)
    assert summary["frames"] == 15 and (tmp_path / "a.avi").is_file()
    ended = record.record_clip(synth.SynthCamera(sc, max_frames=7), tmp_path / "b.avi", seconds=60)
    assert ended["frames"] == 7
    with pytest.raises(RuntimeError):
        record.record_clip(synth.SynthCamera(sc, max_frames=0), tmp_path / "c.avi", seconds=1)
    with pytest.raises(ValueError):
        record.record_clip(synth.SynthCamera(sc), tmp_path / "d.avi")


def test_record_main_synth(tmp_path, capsys):
    from dryfire.tools import record, replay

    clip = tmp_path / "m.avi"
    args = ["--out", str(clip), "--seconds", "2", "--synth", "--width", "320", "--height", "180"]
    assert record.main(args) == 0
    assert "Saved 60 frames" in capsys.readouterr().out
    assert record.main(args) == 1  # exists already
    capsys.readouterr()
    assert replay.main([str(clip)]) == 0
    assert capsys.readouterr().out.count("shot ") == 3


def test_replay_synth_scenarios_and_errors(tmp_path, capsys):
    from dryfire.tools import replay

    assert replay.main(["synth:list"]) == 0
    assert "synth:ten" in capsys.readouterr().out
    assert replay.main(["synth:ghost", "--size", "640x360"]) == 0
    text = capsys.readouterr().out
    assert "expected 1 shots, found 1: as expected" in text and "ghost" in text
    assert replay.main(["synth:dim", "--size", "640x360", "--params", "sensitivity=1"]) == 0
    assert capsys.readouterr().out.count("shot ") == 1
    assert replay.main(["synth:nope"]) == 2
    assert replay.main(["synth:single", "--params", "bogus=1"]) == 2
    assert replay.main([str(tmp_path / "missing.avi")]) == 1
    capsys.readouterr()


def test_every_named_scenario_gives_its_expected_count():
    for ns in synth.named_scenarios(SIZE).values():
        found, _, _ = run(ns.scenario)
        assert len(found) == ns.expected_shots, ns.name


def test_replay_parse_params_and_quad_mask():
    from dryfire.tools import replay

    p = replay.parse_params(["sensitivity=0.9", "min_area_px=4", "refractory_s=0.4"])
    assert (p.sensitivity, p.min_area_px, p.refractory_s) == (0.9, 4, 0.4)
    assert isinstance(p.min_area_px, int)
    base = DetectParams(max_flash_frames=6)
    assert replay.parse_params(["sensitivity=0.2"], base).max_flash_frames == 6
    assert base.sensitivity == 0.5  # the base is not changed
    with pytest.raises(ValueError):
        replay.parse_params(["sensitivity"])
    mask = replay._quad_mask("10,10,50,10,50,40,10,40", (64, 48))
    assert mask.shape == (48, 64) and mask[20, 30] == 255 and mask[5, 5] == 0
