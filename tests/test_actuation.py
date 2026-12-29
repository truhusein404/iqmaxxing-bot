from __future__ import annotations

import math

import numpy as np
import pytest

import iqbot.actuation as actuation
from iqbot.actuation import (
    MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_MOVE,
    MOUSEEVENTF_VIRTUALDESK,
    Humanizer,
    Win32Actuator,
    damped_step,
    normalize_absolute,
)
from iqbot.config import ActuationSettings, HumanizeSettings
from iqbot.geometry import Rect


def test_damped_step_first_order_response_and_speed_cap() -> None:
    # First-order response: fraction 1 - exp(-dt / response_s).
    frac = 1.0 - math.exp(-0.05 / 0.05)
    np.testing.assert_allclose(
        damped_step((0.0, 0.0), (100.0, 0.0), 0.05, 1e9, 0.05),
        [100.0 * frac, 0.0],
    )
    # Speed cap wins when the response would move farther than vmax * dt.
    np.testing.assert_allclose(damped_step((0.0, 0.0), (100.0, 0.0), 0.1, 500.0, 0.0), [50.0, 0.0])
    # Cap is applied along the direction of travel, not clipped per axis.
    step = damped_step((10.0, 20.0), (110.0, 120.0), 0.1, 300.0, 0.0)
    delta = step - np.array([10.0, 20.0])
    assert np.linalg.norm(delta) == pytest.approx(30.0)
    np.testing.assert_allclose(delta, [30.0 / math.sqrt(2)] * 2)
    # Already at target: no movement; dt = 0 also holds position.
    np.testing.assert_allclose(damped_step((5.0, 6.0), (5.0, 6.0), 0.05, 650.0, 0.045), [5.0, 6.0])
    np.testing.assert_allclose(damped_step((1.0, 2.0), (100.0, 0.0), 0.0, 650.0, 0.045), [1.0, 2.0])
    # A large step never overshoots the target.
    np.testing.assert_allclose(damped_step((0.0, 0.0), (5.0, 0.0), 1.0, 1e6, 0.01), [5.0, 0.0])


def test_damped_step_is_frame_rate_independent() -> None:
    def simulate(fps: int, *, target_x: float, vmax: float, response_s: float) -> float:
        pos = np.zeros(2)
        dt = 1.0 / fps
        for _ in range(int(round(0.25 * fps))):
            pos = damped_step(pos, np.array([target_x, 0.0]), dt, vmax, response_s)
        return float(pos[0])

    # Capped regime: identical distance travelled (vmax * t) at every FPS.
    capped = [
        simulate(fps, target_x=1000.0, vmax=650.0, response_s=0.045) for fps in (60, 144, 240)
    ]
    assert capped == pytest.approx([162.5, 162.5, 162.5], abs=1e-9)

    # Pure exponential regime: remaining distance d0 * exp(-t / response_s).
    free = [simulate(fps, target_x=50.0, vmax=1e9, response_s=0.045) for fps in (60, 144, 240)]
    expected = 50.0 * (1.0 - math.exp(-0.25 / 0.045))
    assert free == pytest.approx([expected, expected, expected], abs=1e-9)


def test_normalize_absolute_maps_to_win32_range() -> None:
    vr = Rect(0, 0, 1920, 1080)
    assert normalize_absolute(0, 0, vr) == (0, 0)
    assert normalize_absolute(1919, 1079, vr) == (65535, 65535)
    # Outside coordinates clamp to the 0..65535 range.
    assert normalize_absolute(-500, 5000, vr) == (0, 65535)
    # Multi-monitor virtual desktop with negative origin and non-16:9 aspect.
    vr2 = Rect(-1280, -200, 1920, 880)  # 3200 x 1080
    assert normalize_absolute(-1280, -200, vr2) == (0, 0)
    assert normalize_absolute(1919, 879, vr2) == (65535, 65535)
    mid = normalize_absolute(320, 340, vr2)
    assert mid == (round(1600 * 65535 / 3199), round(540 * 65535 / 1079))


def _bare_actuator(mode: str, virtual_rect: Rect) -> Win32Actuator:
    # Build without touching ctypes/OS state so the coordinate logic can be
    # tested on any platform.
    act = object.__new__(Win32Actuator)
    act.settings = ActuationSettings(mode=mode)
    act.virtual_rect = virtual_rect
    act._last_position = (0, 0)
    return act


def test_win32_actuator_absolute_clamps_and_flags() -> None:
    act = _bare_actuator("absolute", Rect(0, 0, 1920, 1080))
    calls: list[tuple[int, int, int]] = []

    def fake_send(dx: int, dy: int, flags: int) -> tuple[int, int]:
        calls.append((dx, dy, flags))
        return (dx, dy)

    act._send = fake_send  # type: ignore[method-assign]
    act.move_to_screen(960.0, 540.0)
    expected_flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
    assert calls == [(*(normalize_absolute(960.0, 540.0, act.virtual_rect)), expected_flags)]
    # Out-of-bounds requests are clamped to the virtual desktop before mapping.
    act.move_to_screen(-50.0, 9999.0)
    assert calls[-1] == (0, 65535, expected_flags)


def test_win32_actuator_relative_uses_cursor_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    act = _bare_actuator("relative", Rect(0, 0, 1920, 1080))
    monkeypatch.setattr(actuation, "get_cursor_pos", lambda: (100, 100))
    calls: list[tuple[int, int, int]] = []

    def fake_send(dx: int, dy: int, flags: int) -> tuple[int, int]:
        calls.append((dx, dy, flags))
        return (dx, dy)

    act._send = fake_send  # type: ignore[method-assign]
    act.move_to_screen(130.4, 90.0)
    assert calls == [(30, -10, MOUSEEVENTF_MOVE)]
    # Exactly on the current pixel: no SendInput is issued.
    act.move_to_screen(100.2, 100.0)
    assert len(calls) == 1
    assert act._last_position == (100, 100)


def test_humanizer_disabled_is_an_exact_identity() -> None:
    h = Humanizer(HumanizeSettings(enabled=False), seed=1)
    target = np.array([100.0, 200.0])
    tgt, speed, response = h.modulate(target, 650.0, 0.045, 1.0 / 60.0)
    np.testing.assert_array_equal(tgt, target)
    assert tgt is not target
    assert speed == 650.0 and response == 0.045
    assert (h._offset == 0.0).all()


def test_humanizer_zero_noise_settings_are_identity() -> None:
    cfg = HumanizeSettings(enabled=True, jitter_px=0.0, speed_variation=0.0, response_variation=0.0)
    h = Humanizer(cfg, seed=7)
    for _ in range(5):
        tgt, speed, response = h.modulate(np.array([10.0, 20.0]), 650.0, 0.045, 1.0 / 120.0)
        np.testing.assert_array_equal(tgt, [10.0, 20.0])
        assert speed == 650.0 and response == 0.045


def test_humanizer_is_deterministic_and_bounded() -> None:
    cfg = HumanizeSettings()
    a = Humanizer(cfg, seed=1234)
    b = Humanizer(cfg, seed=1234)
    xs: list[float] = []
    ys: list[float] = []
    speeds: list[float] = []
    responses: list[float] = []
    target = np.array([330.0, 270.0])
    for _ in range(1200):  # 5 seconds at 240 FPS
        ta, va, ra = a.modulate(target, 650.0, 0.045, 1.0 / 240.0)
        tb, vb, rb = b.modulate(target, 650.0, 0.045, 1.0 / 240.0)
        np.testing.assert_array_equal(ta, tb)
        assert va == vb and ra == rb
        xs.append(ta[0] - 330.0)
        ys.append(ta[1] - 270.0)
        speeds.append(va)
        responses.append(ra)
    xs_arr, ys_arr = np.array(xs), np.array(ys)
    # Correlated OU noise with stationary std = jitter_px (1.25), and never
    # anywhere near the planner's 10 px safety margin.
    assert np.std(xs_arr) == pytest.approx(cfg.jitter_px, rel=0.25)
    assert np.std(ys_arr) == pytest.approx(cfg.jitter_px, rel=0.25)
    assert np.abs(xs_arr).max() < 6.0 and np.abs(ys_arr).max() < 6.0
    # Smoothness: frame-to-frame change is far smaller than the spread.
    assert np.abs(np.diff(xs_arr)).max() < 1.0
    # Speed and response modulation stay within the configured bands.
    assert min(speeds) >= 650.0 * (1.0 - cfg.speed_variation) - 1e-12
    assert max(speeds) <= 650.0 * (1.0 + cfg.speed_variation) + 1e-12
    assert min(responses) >= 0.045 * (1.0 - cfg.response_variation) - 1e-12
    assert max(responses) <= 0.045 * (1.0 + cfg.response_variation) + 1e-12
    # Modulation actually varies over time.
    assert len(set(speeds)) > 1 and len(set(responses)) > 1
    assert np.std(speeds) > 1e-4 and np.std(responses) > 1e-4


def test_humanizer_refreshes_on_schedule_and_reset_clears_state() -> None:
    cfg = HumanizeSettings(update_s=0.25)
    h = Humanizer(cfg, seed=5)
    speeds = [h.modulate(np.array([0.0, 0.0]), 650.0, 0.045, 0.1)[1] for _ in range(10)]
    # Initial refresh on call 1, then refreshes after 0.25 s of accumulated dt
    # (calls 4, 7, 10) => several distinct speed multipliers.
    assert len(set(speeds)) >= 3
    assert h._offset[0] != 0.0 or h._offset[1] != 0.0
    h.reset()
    assert (h._offset == 0.0).all()
    tgt, speed, response = h.modulate(np.array([0.0, 0.0]), 650.0, 0.045, 0.0)
    np.testing.assert_array_equal(tgt, [0.0, 0.0])
    assert 650.0 * (1 - cfg.speed_variation) <= speed <= 650.0 * (1 + cfg.speed_variation)
    assert 0.045 * (1 - cfg.response_variation) <= response <= 0.045 * (1 + cfg.response_variation)


def test_humanizer_dt_is_clamped_for_huge_stutters() -> None:
    cfg = HumanizeSettings(jitter_px=2.0, jitter_correlation_s=0.18)
    h = Humanizer(cfg, seed=9)
    h.modulate(np.array([0.0, 0.0]), 650.0, 0.045, 1.0 / 240.0)
    tgt, _, _ = h.modulate(np.array([0.0, 0.0]), 650.0, 0.045, 10.0)  # 10 s stutter
    # dt is clamped to 0.1 s, so the offset cannot teleport beyond roughly
    # jitter_px*3 standard deviations (plus previous state decay ~0.57).
    assert np.abs(tgt).max() < 15.0


def test_humanizer_urgency_suppresses_jitter_and_boosts_response() -> None:
    cfg = HumanizeSettings(
        enabled=True,
        jitter_px=3.0,
        speed_variation=0.0,
        response_variation=0.0,
        calm_speed_scale=0.78,
        panic_speed_scale=1.25,
        panic_response_scale=0.78,
    )
    calm = Humanizer(cfg, seed=42)
    panic = Humanizer(cfg, seed=42)
    target = np.array([300.0, 200.0])

    calm_devs: list[float] = []
    panic_devs: list[float] = []
    for _ in range(100):
        tc, sc, rc = calm.modulate(target, 650.0, 0.045, 1.0 / 60.0, urgency=0.0)
        tp, sp, rp = panic.modulate(target, 650.0, 0.045, 1.0 / 60.0, urgency=1.0)
        assert sc == pytest.approx(650.0 * 0.78)
        assert sp == pytest.approx(650.0 * 1.25)
        assert rc > 0.045
        assert rp == pytest.approx(0.045 * 0.78)
        calm_devs.append(float(np.linalg.norm(tc - target)))
        panic_devs.append(float(np.linalg.norm(tp - target)))

    assert np.mean(panic_devs) < np.mean(calm_devs) * 0.25


def test_humanizer_step_cursor_curves_when_calm_and_snaps_when_urgent() -> None:
    cfg = HumanizeSettings(enabled=True, inertia_s=0.025, arc_strength=0.15)
    calm = Humanizer(cfg, seed=7)
    calm.modulate(np.array([0.0, 0.0]), 650.0, 0.045, 0.0, urgency=0.0)
    calm._arc_bias = 1.0

    panic = Humanizer(cfg, seed=7)
    panic.modulate(np.array([0.0, 0.0]), 650.0, 0.045, 0.0, urgency=1.0)
    panic._arc_bias = 1.0

    pos_c = np.array([100.0, 200.0])
    pos_p = np.array([100.0, 200.0])
    goal = np.array([300.0, 200.0])
    max_lat_calm = 0.0
    max_lat_panic = 0.0
    burst_c = 0.0
    burst_p = 0.0
    for step in range(40):
        pos_c = calm.step_cursor(pos_c, goal, 1.0 / 120.0, 650.0, 0.045, urgency=0.0)
        pos_p = panic.step_cursor(pos_p, goal, 1.0 / 120.0, 650.0, 0.045, urgency=1.0)
        max_lat_calm = max(max_lat_calm, abs(float(pos_c[1] - 200.0)))
        max_lat_panic = max(max_lat_panic, abs(float(pos_p[1] - 200.0)))
        if step == 9:
            burst_c = float(pos_c[0])
            burst_p = float(pos_p[0])

    assert max_lat_calm > 1.0
    assert max_lat_panic < 1e-6
    assert burst_p > burst_c


def test_win32_actuator_move_relative_skips_zero_and_sends_delta() -> None:
    act = _bare_actuator("absolute", Rect(0, 0, 1920, 1080))
    calls: list[tuple[int, int, int]] = []

    def fake_send(dx: int, dy: int, flags: int) -> tuple[int, int]:
        calls.append((dx, dy, flags))
        return (500 + dx, 500 + dy)

    act._send = fake_send  # type: ignore[method-assign]
    act._last_position = (500, 500)
    assert act.move_relative(0.2, -0.3) == (500, 500)
    assert calls == []
    assert act.move_relative(12.6, -4.4) == (513, 496)
    assert calls == [(13, -4, MOUSEEVENTF_MOVE)]


def test_humanizer_target_smoothing_prevents_instant_jump() -> None:
    cfg = HumanizeSettings(enabled=True, inertia_s=0.005, target_smooth_s=0.04, arc_strength=0.0)
    h = Humanizer(cfg, seed=1)
    # Prime filtered target at (100, 100).
    p = h.step_cursor((100.0, 100.0), (100.0, 100.0), 0.01, 650.0, 0.045, urgency=0.0)
    # Sudden target jump to (200, 100) should filter smoothly over several ticks.
    p = h.step_cursor(p, (200.0, 100.0), 0.004, 650.0, 0.045, urgency=0.0)
    assert h._filtered_target is not None
    assert 100.0 < h._filtered_target[0] < 130.0
    assert p[0] > 100.0


def test_cursor_pacer_ticks_pauses_and_stops() -> None:
    import time

    from iqbot.actuation import CursorPacer

    ticks: list[float] = []
    pacer = CursorPacer(200, lambda dt: ticks.append(dt))
    pacer.start()
    time.sleep(0.06)
    assert len(ticks) >= 3
    pacer.set_active(False)
    time.sleep(0.01)
    count_paused = len(ticks)
    time.sleep(0.05)
    assert len(ticks) == count_paused
    pacer.stop()


def test_smoothdamp_accel_cap_prevents_teleporting_and_rounds_turns() -> None:
    cfg = HumanizeSettings(enabled=True, inertia_s=0.028, arc_strength=0.0, target_smooth_s=0.035)
    h = Humanizer(cfg, seed=11)
    dt = 1.0 / 240.0
    pos = np.array([100.0, 100.0])
    positions = [pos.copy()]
    # Move right first, then abruptly command a 90-degree turn straight down.
    for i in range(120):
        tgt = (300.0, 100.0) if i < 40 else (pos[0], 300.0)
        pos = h.step_cursor(pos, tgt, dt, 650.0, 0.045, urgency=0.2)
        positions.append(pos.copy())
    arr = np.asarray(positions)
    steps = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    # Bounded step per 240 Hz tick (no teleport jumps).
    assert float(steps.max()) <= 650.0 * dt + 0.25
    # Verify smooth acceleration ramp (first step is far smaller than peak step).
    assert steps[0] < steps.max() * 0.5
    # Verify zero overshoot when arriving along X before the turn.
    assert arr[40, 0] <= 300.0 + 1e-6


def test_humanizer_emergency_urgency_eliminates_jitter_and_inertia_lag() -> None:
    cfg = HumanizeSettings(
        enabled=True,
        jitter_px=4.0,
        speed_variation=0.2,
        response_variation=0.2,
        inertia_s=0.05,
        target_smooth_s=0.05,
        arc_strength=0.2,
    )
    h = Humanizer(cfg, seed=1)
    h._speed_mult = 0.8
    h._response_mult = 1.2
    h._offset[:] = [3.0, -3.0]
    target = np.array([200.0, 200.0])
    mt, spd, resp = h.modulate(target, 1000.0, 0.02, 1.0 / 60.0, urgency=0.95)
    # Zero jitter and never slower than nominal speed/response under danger.
    np.testing.assert_allclose(mt, target)
    assert spd >= 1000.0
    assert resp <= 0.02

    # step_cursor matches damped_step exactly at urgency >= 0.75.
    cur = np.array([100.0, 200.0])
    got = h.step_cursor(cur, target, 1.0 / 60.0, spd, resp, urgency=0.95)
    expected = damped_step(cur, target, 1.0 / 60.0, spd, resp)
    np.testing.assert_allclose(got, expected)
