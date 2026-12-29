from __future__ import annotations

import math

import pytest

from iqbot.config import TrackingSettings
from iqbot.tracking import BallTracker, _greedy_assignment
from iqbot.vision import Blob

DT60 = 1.0 / 60.0
DT120 = 1.0 / 120.0


def blob(x: float, y: float, radius: float = 12.0, edge: bool = False) -> Blob:
    return Blob(
        cx=x,
        cy=y,
        area=int(round(math.pi * radius * radius)),
        radius=radius,
        left=int(x - radius),
        top=int(y - radius),
        width=int(2 * radius),
        height=int(2 * radius),
        touches_edge=edge,
    )


def test_first_frame_is_tentative_then_velocity_is_seeded_and_ema_smoothed() -> None:
    tracker = BallTracker(TrackingSettings())
    first = tracker.update([blob(100, 100)], 1.0)
    assert len(first) == 1
    t = first[0]
    assert t.track_id == 1 and not t.confirmed
    assert (t.vx, t.vy) == (0.0, 0.0)
    assert t.hits == 1 and t.misses == 0

    # 10 px in 1/60 s => 600 px/s; the second observation confirms the track.
    second = tracker.update([blob(110, 100)], 1.0 + DT60)
    t = second[0]
    assert t.track_id == 1 and t.confirmed
    assert t.vx == pytest.approx(600.0)
    assert t.vy == pytest.approx(0.0)
    assert t.x == 110 and t.y == 100

    # 14 px in 1/60 s => 840 px/s raw, EMA alpha 0.4 => 0.4*840 + 0.6*600 = 696.
    third = tracker.update([blob(124, 100)], 1.0 + 2 * DT60)
    assert third[0].vx == pytest.approx(696.0)
    assert third[0].hits == 3
    assert third[0].age == 3

    # Fourth step with zero raw velocity drags the EMA down: 0.6*696.
    fourth = tracker.update([blob(124, 100)], 1.0 + 3 * DT60)
    assert fourth[0].vx == pytest.approx(0.6 * 696.0)


def test_radius_ema() -> None:
    tracker = BallTracker(TrackingSettings(radius_ema_alpha=0.35))
    tracker.update([blob(100, 100, radius=12)], 1.0)
    tracks = tracker.update([blob(104, 100, radius=20)], 1.0 + DT60)
    assert tracks[0].radius == pytest.approx(0.35 * 20 + 0.65 * 12)


def test_hungarian_matching_keeps_ids_when_detections_are_reordered() -> None:
    tracker = BallTracker(TrackingSettings())
    tracks = tracker.update([blob(100, 100), blob(400, 100)], 1.0)
    id_left, id_right = tracks[0].track_id, tracks[1].track_id
    assert (id_left, id_right) == (1, 2)

    # Detections arrive right-first.  Nearest-neighbour assignment must not
    # swap the identities.
    tracks = tracker.update([blob(395, 100), blob(105, 100)], 1.0 + DT60)
    by_id = {t.track_id: t for t in tracks}
    assert set(by_id) == {1, 2}
    assert by_id[id_left].x == 105 and by_id[id_left].vx == pytest.approx(300.0)
    assert by_id[id_right].x == 395 and by_id[id_right].vx == pytest.approx(-300.0)


def test_gate_scales_down_at_120_fps() -> None:
    # 50 px displacement in one frame: inside the 65 px 60 FPS gate, outside
    # the 32.5 px gate at 120 FPS.
    t60 = BallTracker(TrackingSettings())
    t60.update([blob(100, 100)], 1.0)
    out60 = t60.update([blob(150, 100)], 1.0 + DT60)
    assert len(out60) == 1 and out60[0].track_id == 1 and out60[0].confirmed

    t120 = BallTracker(TrackingSettings())
    t120.update([blob(100, 100)], 1.0)
    out120 = t120.update([blob(150, 100)], 1.0 + DT120)
    # Old track survives as unmatched (miss 1); far detection starts track 2.
    assert {t.track_id for t in out120} == {1, 2}
    old = next(t for t in out120 if t.track_id == 1)
    new = next(t for t in out120 if t.track_id == 2)
    assert old.misses == 1 and old.x == 100 and not old.confirmed
    assert new.misses == 0 and new.x == 150 and not new.confirmed


def test_gate_is_clamped_to_configured_bounds() -> None:
    cfg = TrackingSettings(gate_px_at_60fps=65.0, min_gate_px=20.0, max_gate_px=110.0)
    tracker = BallTracker(cfg)
    assert tracker._gate_for_dt(1.0 / 60.0) == pytest.approx(65.0)
    assert tracker._gate_for_dt(1.0 / 120.0) == pytest.approx(32.5)
    assert tracker._gate_for_dt(1.0 / 1000.0) == pytest.approx(20.0)
    assert tracker._gate_for_dt(0.25) == pytest.approx(65.0)  # capped at 1x


def test_missed_frames_grace_and_drop() -> None:
    tracker = BallTracker(TrackingSettings(max_missed_frames=2))
    tracker.update([blob(100, 100)], 1.0)
    t = 1.0
    for expected_misses in (1, 2):
        t += DT60
        tracks = tracker.update([], t)
        assert len(tracks) == 1
        assert tracks[0].misses == expected_misses
        assert tracks[0].hits == 1  # no phantom updates while invisible
    t += DT60
    assert tracker.update([], t) == []

    # A detection during the grace period resumes the same track.
    tracker = BallTracker(TrackingSettings(max_missed_frames=2))
    tracker.update([blob(100, 100)], 1.0)
    tracker.update([blob(104, 100)], 1.0 + DT60)  # confirmed, vx=240
    tracker.update([], 1.0 + 2 * DT60)  # miss 1
    resumed = tracker.update([blob(112, 100)], 1.0 + 3 * DT60)
    assert len(resumed) == 1 and resumed[0].track_id == 1
    assert resumed[0].misses == 0
    # Raw velocity spans the 2-frame gap since the last hit (8 px / 2/60 s).
    raw = 8.0 / (2 * DT60)
    assert resumed[0].vx == pytest.approx(0.4 * raw + 0.6 * 240.0)


def test_duplicate_timestamp_falls_back_to_frame_interval() -> None:
    tracker = BallTracker(TrackingSettings())
    tracker.update([blob(100, 100)], 1.0)
    # Same timestamp again with a moved detection: dt=0 must not divide by
    # ~1e-4 and explode the velocity; it uses the 60 FPS interval instead.
    tracks = tracker.update([blob(104, 100)], 1.0)
    assert len(tracks) == 1 and tracks[0].confirmed
    assert tracks[0].vx == pytest.approx(4.0 * 60.0)
    assert tracks[0].vy == pytest.approx(0.0)


def test_long_gap_resets_tracking_and_ids_stay_monotonic() -> None:
    tracker = BallTracker(TrackingSettings(reset_gap_s=0.15))
    tracker.update([blob(100, 100)], 1.0)
    tracks = tracker.update([blob(102, 100)], 1.0 + 0.2)
    assert len(tracks) == 1
    assert tracks[0].track_id == 2
    assert not tracks[0].confirmed
    assert tracks[0].x == 102

    tracker.reset()
    assert tracker.tracks == []
    tracks = tracker.update([blob(102, 100)], 1.0 + 0.2 + DT60)
    assert tracks[0].track_id == 3

    # Backwards timestamps are treated as a discontinuity, not negative dt.
    tracks = tracker.update([blob(104, 100)], 1.0)
    assert len(tracks) == 1 and tracks[0].track_id == 4


def test_new_unmatched_detections_spawn_tracks_with_edge_radius() -> None:
    tracker = BallTracker(TrackingSettings())
    tracks = tracker.update([blob(150, 100), blob(5, 50, radius=12.0, edge=True)], 2.0)
    assert [t.track_id for t in tracks] == [1, 2]
    assert tracks[1].radius == 12.0 and tracks[1].last_edge
    assert all(not t.confirmed for t in tracks)


def test_greedy_assignment_fallback_is_gated_and_one_to_one() -> None:
    import numpy as np

    cost = np.array(
        [
            [5.0, 1.0, 1e9],
            [2.0, 1e9, 1e9],
            [1e9, 1e9, 1e9],
        ]
    )
    pairs = sorted(_greedy_assignment(cost))
    assert pairs == [(0, 1), (1, 0)]


def test_predicted_matching_preserves_ids_for_crossing_balls() -> None:
    tracker = BallTracker(TrackingSettings(gate_px_at_60fps=65.0))
    # Ball 1 moves right from x=90 toward x=100; Ball 2 moves left from x=110 toward x=100.
    tracker.update([blob(90, 100), blob(110, 100)], 1.0)
    tracker.update([blob(98, 100), blob(102, 100)], 1.0 + DT60)  # +480 and -480 px/s
    # On frame 3 they cross past each other: Ball 1 -> x=106, Ball 2 -> x=94.
    tracks = tracker.update([blob(94, 100), blob(106, 100)], 1.0 + 2 * DT60)
    by_id = {t.track_id: t for t in tracks}
    assert by_id[1].x == pytest.approx(106.0)
    assert by_id[1].vx > 0.0
    assert by_id[2].x == pytest.approx(94.0)
    assert by_id[2].vx < 0.0


def test_radius_tie_breaker_keeps_normal_and_giant_ball_ids() -> None:
    tracker = BallTracker(TrackingSettings())
    tracker.update([blob(100, 100, radius=12.0), blob(100, 100, radius=24.0)], 1.0)
    # Next frame both appear at identical position in swapped order.
    tracks = tracker.update([blob(100, 100, radius=24.0), blob(100, 100, radius=12.0)], 1.0 + DT60)
    by_id = {t.track_id: t for t in tracks}
    assert by_id[1].radius == pytest.approx(12.0)
    assert by_id[2].radius == pytest.approx(24.0)


def test_wall_bounce_velocity_snaps_independently_per_axis() -> None:
    tracker = BallTracker(TrackingSettings(velocity_ema_alpha=0.4, bounce_snap_speed_px_s=220.0))
    tracker.update([blob(630, 100)], 1.0)
    # Moving right at +480 px/s, down at +240 px/s.
    tracker.update([blob(638, 104)], 1.0 + DT60)
    # Reverses on X (-480 px/s) after hitting right wall; Y keeps +240 px/s.
    tracks = tracker.update([blob(630, 108)], 1.0 + 2 * DT60)
    assert tracks[0].vx == pytest.approx(-480.0)
    assert tracks[0].vy == pytest.approx(240.0)

    # Now reverse on Y as well (-240 px/s) while X continues left (-480 px/s).
    tracks = tracker.update([blob(622, 104)], 1.0 + 3 * DT60)
    assert tracks[0].vx == pytest.approx(-480.0)
    assert tracks[0].vy == pytest.approx(-240.0)


def test_bounce_snap_ignores_jitter_and_speed_spikes_and_scales_gates() -> None:
    tracker = BallTracker(TrackingSettings(velocity_ema_alpha=0.4, bounce_snap_speed_px_s=220.0))
    tracker.update([blob(100, 100)], 1.0)
    tracker.update([blob(102, 100)], 1.0 + DT60)  # +120 px/s (< 220 snap threshold)
    # Reversal to -120 px/s is below threshold -> EMA, not instant snap.
    tracks = tracker.update([blob(100, 100)], 1.0 + 2 * DT60)
    assert tracks[0].vx == pytest.approx(0.4 * -120.0 + 0.6 * 120.0)

    # Mismatched magnitude ratio (> 2.2x) -> EMA, not snap.
    tracker2 = BallTracker(TrackingSettings(velocity_ema_alpha=0.4, bounce_snap_speed_px_s=220.0))
    tracker2.update([blob(100, 100)], 1.0)
    tracker2.update([blob(104, 100)], 1.0 + DT60)  # +240 px/s
    tracks2 = tracker2.update([blob(94, 100)], 1.0 + 2 * DT60)  # -600 px/s (2.5x ratio)
    assert tracks2[0].vx == pytest.approx(0.4 * -600.0 + 0.6 * 240.0)

    # Very short frame interval (< 8 ms) does not snap on 1-px jitter.
    tracker3 = BallTracker(TrackingSettings(velocity_ema_alpha=0.4, bounce_snap_speed_px_s=220.0))
    tracker3.update([blob(100, 100)], 1.0)
    tracker3.update([blob(102, 100)], 1.0 + 0.005)  # +400 px/s
    tracks3 = tracker3.update([blob(100, 100)], 1.0 + 0.010)  # -400 px/s, elapsed=0.005 < 0.008
    assert tracks3[0].vx > -400.0

    # Gate scales proportionally with canvas scale.
    scaled = BallTracker(TrackingSettings(gate_px_at_60fps=65.0), scale=2.0)
    assert scaled._gate_for_dt(DT60) == pytest.approx(130.0)
    assert scaled._gate_for_dt(1.0 / 1000.0) == pytest.approx(40.0)


def test_crossing_balls_do_not_corrupt_velocity_or_trigger_bounce_snap() -> None:
    tracker = BallTracker(TrackingSettings(velocity_ema_alpha=0.4, bounce_snap_speed_px_s=220.0))
    tracker.update([blob(200, 200), blob(240, 200)], 1.0)
    tracker.update([blob(208, 200), blob(232, 200)], 1.0 + DT60)  # +480 and -480 px/s
    # Sudden large opposite spike while crowded must be dampened, not snapped.
    tracks = tracker.update([blob(198, 200), blob(242, 200)], 1.0 + 2 * DT60)
    by_id = {t.track_id: t for t in tracks}
    assert by_id[1].vx > 0.0
    assert by_id[2].vx < 0.0


def test_wall_bounce_bounds_snaps_mid_frame_reversal_elastically() -> None:
    tracker = BallTracker(
        TrackingSettings(velocity_ema_alpha=0.4, bounce_snap_speed_px_s=220.0),
        bounce_bounds=(None, 660.0, None, None),
    )
    tracker.update([blob(635, 200)], 1.0)
    tracker.update([blob(645, 200)], 1.0 + DT60)  # +600 px/s approaching right wall
    # Mid-frame bounce returns small negative raw_vx (-60 px/s) that misses
    # the unassisted bounce_snap threshold; wall-aware snap flips elastically.
    tracks = tracker.update([blob(644, 200)], 1.0 + 2 * DT60)
    assert tracks[0].vx == pytest.approx(-600.0)


def test_edge_clipped_spawn_reseeds_velocity_on_first_interior_frame() -> None:
    tracker = BallTracker(TrackingSettings(velocity_ema_alpha=0.4))
    tracker.update([blob(4, 200, edge=True)], 1.0)
    tracker.update([blob(8, 200, edge=True)], 1.0 + DT60)  # biased 240 px/s
    # First fully visible interior frame moves 10 px -> 600 px/s; re-seeds cleanly.
    tracks = tracker.update([blob(18, 200, edge=False)], 1.0 + 2 * DT60)
    assert tracks[0].vx == pytest.approx(600.0)


def test_isolated_radius_jump_does_not_freeze_velocity_or_radius() -> None:
    tracker = BallTracker(TrackingSettings(velocity_ema_alpha=0.4))
    tracker.update([blob(200, 200, radius=12.0)], 1.0)
    tracker.update([blob(192, 200, radius=12.0)], 1.0 + DT60)  # -480 px/s
    # Isolated giant ball (no other track nearby) moves right-down -> must
    # immediately update radius and re-seed velocity instead of freezing.
    tracks = tracker.update([blob(196, 204, radius=20.4)], 1.0 + 2 * DT60)
    assert tracks[0].radius == pytest.approx(20.4)
    assert tracks[0].vx == pytest.approx(240.0)
    assert tracks[0].vy == pytest.approx(240.0)
    assert tracks[0].merged_frames == 0


def test_time_normalized_ema_matches_across_60_and_240_fps() -> None:
    def step_velocity(fps: int) -> float:
        tracker = BallTracker(TrackingSettings(velocity_ema_alpha=0.4, bounce_snap_speed_px_s=0.0))
        dt = 1.0 / fps
        tracker.update([blob(0.0, 0.0)], 0.0)
        tracker.update([blob(100.0 * dt, 0.0)], dt)  # seeded at 100 px/s
        t = dt
        x = 100.0 * dt
        # Run 1/60 s of constant 200 px/s observations.
        steps = max(1, round(fps / 60))
        for _ in range(steps):
            t += dt
            x += 200.0 * dt
            tracks = tracker.update([blob(x, 0.0)], t)
        return tracks[0].vx

    v60 = step_velocity(60)
    v240 = step_velocity(240)
    assert v60 == pytest.approx(140.0, abs=1e-6)
    assert v240 == pytest.approx(v60, abs=2.0)
