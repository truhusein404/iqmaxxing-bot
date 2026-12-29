from __future__ import annotations

import math

import numpy as np
import pytest

from iqbot.config import (
    ActuationSettings,
    BotConfig,
    PlanningSettings,
    PlayfieldSettings,
    PredictionSettings,
)
from iqbot.geometry import resolve_geometry
from iqbot.planner import Planner
from iqbot.playfield import resolve_playfield
from iqbot.prediction import BallPredictor, Prediction
from iqbot.tracking import Track


def geometry():
    return resolve_geometry(660, 540, BotConfig().geometry)


def half_playfield(mode: str = "right_half", width: int = 660, height: int = 540):
    geom = resolve_geometry(width, height, BotConfig().geometry)
    return resolve_playfield(PlayfieldSettings(mode=mode), geom)


def track(
    x: float,
    y: float,
    vx: float = 0.0,
    vy: float = 0.0,
    *,
    confirmed: bool = True,
    radius: float = 12.0,
    track_id: int = 1,
) -> Track:
    return Track(
        track_id=track_id,
        x=x,
        y=y,
        vx=vx,
        vy=vy,
        radius=radius,
        confirmed=confirmed,
        last_time=0.0,
    )


def predict(tracks, *, horizon=0.85, step=0.05, mode="despawn"):
    p = BallPredictor(PredictionSettings(horizon_s=horizon, step_s=step, bounce_mode=mode))
    return p.predict(tracks, 660.0, 540.0, 12.0)


def empty_prediction(times=(0.1, 0.2)) -> Prediction:
    arr = np.array(times, dtype=np.float64)
    return Prediction(
        times=arr,
        positions=np.empty((0, arr.size, 2)),
        valid=np.empty((0, arr.size), dtype=bool),
        radii=np.empty((0,)),
        confirmed=np.empty((0,), dtype=bool),
        track_ids=np.empty((0,), dtype=np.int64),
    )


def test_default_candidate_layout_and_clamping() -> None:
    cfg = PlanningSettings()
    planner = Planner(cfg, geometry())
    candidates = planner.build_candidates(np.array([330.0, 270.0]))
    assert candidates.shape == (63, 2)  # 1 stay + 18 + 20 + 24
    np.testing.assert_allclose(candidates[0], [330.0, 270.0])
    # Ring 1 has 18 evenly spaced candidates at radius 25.
    r1 = np.linalg.norm(candidates[1:19] - np.array([330.0, 270.0]), axis=1)
    np.testing.assert_allclose(r1, 25.0, atol=1e-9)
    r2 = np.linalg.norm(candidates[19:39] - np.array([330.0, 270.0]), axis=1)
    np.testing.assert_allclose(r2, 65.0, atol=1e-9)
    r3 = np.linalg.norm(candidates[39:63] - np.array([330.0, 270.0]), axis=1)
    np.testing.assert_allclose(r3, 120.0, atol=1e-9)

    # wall_pad default = max(player_radius + 6, 12) = 12 at scale 1.
    assert planner.wall_pad == pytest.approx(12.0)
    assert (candidates[:, 0] >= 12.0).all() and (candidates[:, 0] <= 648.0).all()
    assert (candidates[:, 1] >= 12.0).all() and (candidates[:, 1] <= 528.0).all()

    # Player outside the allowed box: stay candidate is clamped too.
    outside = planner.build_candidates(np.array([-50.0, 700.0]))
    np.testing.assert_allclose(outside[0], [12.0, 528.0])
    assert (outside[:, 0] >= 12.0).all() and (outside[:, 1] <= 528.0).all()


def test_geometry_scales_wall_pad_and_seconds_candidate_count() -> None:
    cfg = PlanningSettings(ring_radii=(30.0, 80.0), ring_angles=(10, 12), wall_pad_px=20.0)
    g = geometry()
    planner = Planner(cfg, g)
    assert planner.wall_pad == 20.0
    candidates = planner.build_candidates(np.array([330.0, 270.0]))
    assert candidates.shape == (23, 2)
    assert (candidates[:, 0] >= 20.0).all() and (candidates[:, 0] <= 640.0).all()

    # An absurdly large wall pad is capped to keep at least a 1 px interval.
    planner2 = Planner(PlanningSettings(wall_pad_px=10000.0), g)
    assert planner2.wall_pad == pytest.approx(269.0)


def test_no_threats_prefers_staying_at_center() -> None:
    planner = Planner(PlanningSettings(), geometry())
    plan = planner.plan(np.array([330.0, 270.0]), empty_prediction())
    assert plan.chosen_index == 0
    np.testing.assert_allclose(plan.target, [330.0, 270.0])
    assert plan.score == pytest.approx(plan.center_reward[0])
    assert plan.scores.shape == (63,)
    assert np.all(plan.threat_penalty == 0.0)
    assert np.all(np.isinf(plan.min_clearance))
    assert not plan.hard_collision.any()


def test_hit_radius_formula_giant_ball_and_tentative_margin() -> None:
    g = geometry()
    planner = Planner(PlanningSettings(safety_margin_px=10.0), g, uncertain_margin_px=14.0)
    tracks = [
        track(400.0, 100.0, radius=12.0),
        track(500.0, 100.0, radius=20.0, track_id=2),  # giant ball
        track(500.0, 200.0, radius=8.0, confirmed=False, track_id=3),  # clamps to R_ball
    ]
    pred = predict(tracks, horizon=0.1, step=0.05)
    plan = planner.plan(np.array([330.0, 270.0]), pred)
    expected = np.array(
        [
            6.0 + 12.0 + 10.0,
            6.0 + 20.0 + 10.0,
            6.0 + 12.0 + 10.0 + 14.0,
        ]
    )
    np.testing.assert_allclose(plan.hit_radii, expected)

    # Explicit observed player radius feeds R_hit directly.
    plan_small = planner.plan(np.array([330.0, 270.0]), pred, player_radius=5.0)
    np.testing.assert_allclose(plan_small.hit_radii, expected - 1.0)


def test_planner_avoids_ball_heading_straight_at_player() -> None:
    g = geometry()
    planner = Planner(PlanningSettings(), g)
    # Ball at (330,150) moving down at 400 px/s: it reaches the player's row
    # around tau=0.30, while the stay candidate is at (330,270).
    ball = track(330.0, 150.0, vx=0.0, vy=400.0)
    pred = predict([ball])
    plan = planner.plan(np.array([330.0, 270.0]), pred, previous_direction=None)
    assert plan.hard_collision[0]  # staying is lethal
    assert not plan.hard_collision[plan.chosen_index]
    assert plan.scores[plan.chosen_index] > plan.scores[0] + 1000.0
    assert plan.target[0] != pytest.approx(330.0, abs=25.0)  # steps sideways
    assert plan.min_clearance[plan.chosen_index] >= 0.0

    # Staying is fine once the ball has already passed below the player.
    passed = track(330.0, 500.0, vx=0.0, vy=400.0)
    plan_passed = planner.plan(np.array([330.0, 270.0]), predict([passed]))
    assert not plan_passed.hard_collision[0]


def test_all_candidates_lethal_receive_hard_penalty() -> None:
    g = geometry()
    cfg = PlanningSettings(ring_radii=(10.0,), ring_angles=(6,), center_weight=0.0)
    planner = Planner(cfg, g)
    ball = track(330.0, 270.0)  # stationary ball on top of the player
    pred = predict([ball], horizon=0.2, step=0.05)
    plan = planner.plan(np.array([330.0, 270.0]), pred)
    hits = plan.hit_radii[0]  # 6 + 12 + 10 = 28
    assert hits == pytest.approx(28.0)
    assert plan.hard_collision.all()
    assert (plan.scores < -cfg.hard_penalty + 100.0).all()
    assert plan.score == pytest.approx(plan.scores.max())


def test_threat_penalty_formula_and_time_decay() -> None:
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(100.0,),
        ring_angles=(4,),
        threat_weight=40.0,
        threat_decay_per_s=2.0,
        center_weight=0.0,
        wall_penalty_weight=0.0,
        continuity_weight=0.0,
    )
    # Instant arrival (huge speed, zero response) keeps this a pure scoring
    # formula test; realistic servo kinematics are covered separately below.
    planner = Planner(cfg, g, actuation=ActuationSettings(max_speed_px_s=1e9, response_s=0.0))
    times = np.array([0.1, 0.2])
    ball_pos = np.array([[[430.0, 270.0], [430.0, 270.0]]])
    pred = Prediction(
        times=times,
        positions=ball_pos,
        valid=np.ones((1, 2), dtype=bool),
        radii=np.array([12.0]),
        confirmed=np.array([True]),
        track_ids=np.array([1]),
    )
    plan = planner.plan(np.array([330.0, 270.0]), pred, player_radius=6.0)
    r_hit = 6.0 + 12.0 + 10.0
    gap = 100.0 - r_hit
    expected_stay = sum(math.exp(-2.0 * t) for t in times) / (gap * gap)
    assert plan.threat_penalty[0] == pytest.approx(expected_stay, rel=1e-12)
    assert plan.min_clearance[0] == pytest.approx(gap)
    # The candidate at (430,270) sits on the ball: gap clamps to 1 and it is lethal.
    on_ball = int(np.argmin(np.linalg.norm(plan.candidates - [430.0, 270.0], axis=1)))
    assert plan.hard_collision[on_ball]
    assert plan.threat_penalty[on_ball] == pytest.approx(sum(math.exp(-2.0 * t) for t in times))
    # The opposite candidate (230,270) is farthest and therefore chosen.
    assert plan.chosen_index == int(
        np.argmin(np.linalg.norm(plan.candidates - [230.0, 270.0], axis=1))
    )
    assert plan.score == pytest.approx(-cfg.threat_weight * plan.threat_penalty[plan.chosen_index])


def test_threat_penalty_uses_only_valid_prediction_samples() -> None:
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(100.0,),
        ring_angles=(4,),
        center_weight=0.0,
        wall_penalty_weight=0.0,
        continuity_weight=0.0,
    )
    planner = Planner(cfg, g)
    times = np.array([0.1, 0.2, 0.3])
    pred = Prediction(
        times=times,
        # Ball is at the stay point for the first two samples, then despawned.
        positions=np.array([[[330.0, 270.0]] * 3]),
        valid=np.array([[True, True, False]]),
        radii=np.array([12.0]),
        confirmed=np.array([True]),
        track_ids=np.array([1]),
    )
    plan = planner.plan(np.array([330.0, 270.0]), pred)
    assert plan.hard_collision[0]
    assert plan.min_clearance[0] == pytest.approx(-28.0)
    expected = math.exp(-0.2) + math.exp(-0.4)
    assert plan.threat_penalty[0] == pytest.approx(expected)


def test_planner_path_moves_at_capped_speed_and_then_holds() -> None:
    # A slow player speed makes the first sample see the player only partway
    # along the path; a candidate directly away from a ball must travel.
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(60.0,),
        ring_angles=(4,),
        threat_weight=0.0,
        center_weight=0.0,
        wall_penalty_weight=0.0,
        continuity_weight=0.0,
    )
    # Constant-speed ramp: 600 px/s = 30 px per 0.05 s.
    planner = Planner(cfg, g, actuation=ActuationSettings(max_speed_px_s=600.0, response_s=0.0))
    times = np.array([0.05, 0.10])
    # Candidate at angle 0 from (330,270) is (390,270); the player covers
    # 30 px by t=0.05 and reaches 60 px by t=0.10.  A ball at (450,270) is
    # 120 px from player start, 90 px from the midpoint, 60 px from the end.
    pred = Prediction(
        times=times,
        positions=np.array([[[450.0, 270.0], [450.0, 270.0]]]),
        valid=np.ones((1, 2), dtype=bool),
        radii=np.array([12.0]),
        confirmed=np.array([True]),
        track_ids=np.array([1]),
    )
    plan = planner.plan(np.array([330.0, 270.0]), pred, player_radius=6.0)
    cand = int(np.argmin(np.linalg.norm(plan.candidates - [390.0, 270.0], axis=1)))
    # R_hit=28: distances are 90 and 60 -> gaps 62 and 32.
    expected_threat = math.exp(-2.0 * 0.05) / (62.0**2) + math.exp(-2.0 * 0.10) / (32.0**2)
    assert plan.threat_penalty[cand] == pytest.approx(expected_threat)
    assert plan.min_clearance[cand] == pytest.approx(32.0)


def test_planner_rejects_candidate_crossing_ball_between_samples() -> None:
    # Regression for the "big moves" bug: with a 0.05 s sample grid and a fast
    # candidate 150 px away, the player can be clear of a ball at t=0, at
    # t=0.05 and at t=0.10, yet pass straight through it in between.  The
    # continuous segment check (capsule distance) must flag it as hard.
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(150.0,),
        ring_angles=(4,),
        threat_weight=0.0,
        center_weight=0.0,
        wall_penalty_weight=0.0,
        continuity_weight=0.0,
    )
    # 2000 px/s = 100 px per 0.05 s: player x = 330 -> 430 -> 480 (holds).
    planner = Planner(cfg, g, actuation=ActuationSettings(max_speed_px_s=2000.0, response_s=0.0))
    times = np.array([0.05, 0.10])
    # Static ball centered at x=400, R_hit = 6 + 12 + 10 = 28:
    #   t=0    distance 70  (> 28)
    #   t=0.05 distance 30  (> 28, clearance only 2 px)
    #   t=0.10 distance 50  (> 28)
    # The player still crosses x=400 during (0.05, 0.10).
    pred = Prediction(
        times=times,
        positions=np.array([[[400.0, 270.0], [400.0, 270.0]]]),
        valid=np.ones((1, 2), dtype=bool),
        radii=np.array([12.0]),
        confirmed=np.array([True]),
        track_ids=np.array([1]),
    )
    plan = planner.plan(np.array([330.0, 270.0]), pred, player_radius=6.0)
    right = int(np.argmin(np.linalg.norm(plan.candidates - [480.0, 270.0], axis=1)))
    assert plan.candidates[right][0] == pytest.approx(480.0)
    assert plan.hard_collision[right]
    assert plan.min_clearance[right] < 0.0
    # Staying put is 70 px from the ball centre (gap 42) and stays legal.
    assert not plan.hard_collision[0]
    assert plan.min_clearance[0] == pytest.approx(70.0 - 28.0)
    assert plan.chosen_index != right


def test_planner_uses_servo_response_time_on_first_interval() -> None:
    # A crossing that happens only in the first 0.05 s is caught too, and a
    # candidate right next to a ball is not "reached instantly".
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(100.0,),
        ring_angles=(4,),
        center_weight=0.0,
        wall_penalty_weight=0.0,
        continuity_weight=0.0,
    )
    planner = Planner(cfg, g, actuation=ActuationSettings(max_speed_px_s=650.0, response_s=0.045))
    times = np.array([0.05])
    # Ball sitting on the candidate at (430,270); player starts at (330,270).
    # Within 0.05 s the servo can cover at most 650*0.05 = 32.5 px, so the
    # player is still ~67.5 px away at the first sample instead of teleporting.
    pred = Prediction(
        times=times,
        positions=np.array([[[430.0, 270.0]]]),
        valid=np.ones((1, 1), dtype=bool),
        radii=np.array([12.0]),
        confirmed=np.array([True]),
        track_ids=np.array([1]),
    )
    plan = planner.plan(np.array([330.0, 270.0]), pred, player_radius=6.0)
    right = int(np.argmin(np.linalg.norm(plan.candidates - [430.0, 270.0], axis=1)))
    assert not plan.hard_collision[right]
    assert plan.min_clearance[right] == pytest.approx(100.0 - 32.5 - 28.0)
    # The far (left) candidate moves away and keeps ~full clearance.
    left = int(np.argmin(np.linalg.norm(plan.candidates - [230.0, 270.0], axis=1)))
    assert not plan.hard_collision[left]
    assert plan.min_clearance[left] == pytest.approx(100.0 - 28.0)


def test_wall_and_corner_penalties_match_formula() -> None:
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(500.0,),
        ring_angles=(8,),
        center_weight=0.0,
        continuity_weight=0.0,
        wall_clearance_px=78.0,
        wall_penalty_weight=8.0,
        corner_penalty_multiplier=2.0,
    )
    planner = Planner(cfg, g)
    player = np.array([30.0, 30.0])
    plan = planner.plan(player, empty_prediction())
    dx = np.minimum(plan.candidates[:, 0], 660.0 - plan.candidates[:, 0])
    dy = np.minimum(plan.candidates[:, 1], 540.0 - plan.candidates[:, 1])
    wx = np.clip((78.0 - dx) / 78.0, 0.0, 1.0)
    wy = np.clip((78.0 - dy) / 78.0, 0.0, 1.0)
    corner = (dx < 78.0) & (dy < 78.0)
    expected = 8.0 * (wx * wx + wy * wy) * np.where(corner, 2.0, 1.0)
    np.testing.assert_allclose(plan.wall_penalty, expected)

    corner_idx = int(np.argmin(np.linalg.norm(plan.candidates - [12.0, 12.0], axis=1)))
    np.testing.assert_allclose(plan.candidates[corner_idx], [12.0, 12.0])
    # At the wall pad (12 px from both walls): 2 * 8 * ((78-12)/78)^2 * 2.
    assert plan.wall_penalty[corner_idx] == pytest.approx(2.0 * 8.0 * (66.0 / 78.0) ** 2 * 2.0)
    # Candidate 0 is at the player (30, 30): also inside the corner zone but
    # closer to open space, so its penalty is smaller than the clamped corner.
    assert 0.0 < plan.wall_penalty[0] < plan.wall_penalty[corner_idx]
    # Without hazards or center reward, the planner picks a zero-penalty
    # interior candidate rather than staying in the corner or hugging a wall.
    assert plan.wall_penalty[plan.chosen_index] == pytest.approx(0.0)
    assert plan.chosen_index != corner_idx
    assert plan.wall_penalty[plan.chosen_index] < plan.wall_penalty[0]


def test_center_reward_matches_formula_and_attracts() -> None:
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(500.0,),
        ring_angles=(8,),
        wall_penalty_weight=0.0,
        continuity_weight=0.0,
        center_weight=0.6,
    )
    planner = Planner(cfg, g)
    player = np.array([30.0, 30.0])
    plan = planner.plan(player, empty_prediction())
    center = np.array([330.0, 270.0])
    half_diag = math.hypot(330.0, 270.0)
    expected = 0.6 * np.clip(
        1.0 - np.linalg.norm(plan.candidates - center, axis=1) / half_diag, 0.0, 1.0
    )
    np.testing.assert_allclose(plan.center_reward, expected)
    # With wall penalty disabled, the planner moves toward the center.
    best_idx = int(np.argmax(plan.center_reward))
    assert plan.chosen_index == best_idx
    assert np.linalg.norm(plan.target - center) < np.linalg.norm(player - center)

    # Exact center candidate gets the full reward.
    at_center = planner.plan(center, empty_prediction())
    assert at_center.center_reward[0] == pytest.approx(0.6)


def test_continuity_bonus_aligns_with_previous_direction() -> None:
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(100.0,),
        ring_angles=(16,),
        threat_weight=0.0,
        wall_penalty_weight=0.0,
        center_weight=0.0,
        continuity_weight=1.0,
    )
    planner = Planner(cfg, g)
    player = np.array([330.0, 270.0])

    right = planner.plan(player, empty_prediction(), previous_direction=np.array([1.0, 0.0]))
    np.testing.assert_allclose(right.target, [430.0, 270.0], atol=1e-6)
    assert right.continuity_bonus[0] == 0.0  # stay candidate has no direction
    assert right.continuity_bonus.max() == pytest.approx(1.0)
    np.testing.assert_allclose(
        right.continuity_bonus,
        np.where(
            np.linalg.norm(right.candidates - player, axis=1) > 1e-6,
            (right.candidates[:, 0] - 330.0)
            / np.maximum(np.linalg.norm(right.candidates - player, axis=1), 1e-9),
            0.0,
        ),
        atol=1e-9,
    )

    down = planner.plan(player, empty_prediction(), previous_direction=np.array([0.0, 2.0]))
    np.testing.assert_allclose(down.target, [330.0, 370.0], atol=1e-6)

    # A zero direction vector is ignored (uniform bonus).
    zero = planner.plan(player, empty_prediction(), previous_direction=np.array([0.0, 0.0]))
    assert np.all(zero.continuity_bonus == 0.0)


def test_continuity_steers_between_otherwise_symmetric_options() -> None:
    g = geometry()
    cfg = PlanningSettings()
    planner = Planner(cfg, g)
    player = np.array([330.0, 270.0])
    # No threats; both left and right rings are symmetric.  Continuity nudges
    # the choice toward the previous motion direction.
    pred = empty_prediction()
    plan = planner.plan(player, pred, previous_direction=np.array([1.0, 0.0]))
    assert plan.target[0] > 330.0
    plan_left = planner.plan(player, pred, previous_direction=np.array([-1.0, 0.0]))
    assert plan_left.target[0] < 330.0


def test_invalid_player_shape_raises() -> None:
    planner = Planner(PlanningSettings(), geometry())
    with pytest.raises(ValueError, match="shape"):
        planner.plan(np.array([330.0, 270.0, 1.0]), empty_prediction())


# --------------------------------------------------------------------- playfields
def test_full_playfield_remains_the_default() -> None:
    g = geometry()
    p_default = Planner(PlanningSettings(), g)
    assert p_default.playfield.mode == "full"
    p_explicit = Planner(PlanningSettings(), g, playfield=half_playfield("full"))
    for p in (p_default, p_explicit):
        assert (p.x0, p.y0, p.x1, p.y1) == (0.0, 0.0, 660.0, 540.0)
        assert p.width == 660.0 and p.height == 540.0
    np.testing.assert_allclose(
        p_default.build_candidates(np.array([330.0, 270.0])),
        p_explicit.build_candidates(np.array([330.0, 270.0])),
    )


def test_right_half_planner_uses_active_rect_for_candidates_walls_and_center() -> None:
    g = geometry()
    pf = half_playfield("right_half")  # active rect (330, 0) .. (660, 540)
    cfg = PlanningSettings(
        ring_radii=(300.0,),
        ring_angles=(12,),
        center_weight=0.6,
        wall_penalty_weight=8.0,
        wall_clearance_px=78.0,
        corner_penalty_multiplier=2.0,
        continuity_weight=0.0,
    )
    planner = Planner(cfg, g, playfield=pf)
    assert (planner.x0, planner.y0, planner.x1, planner.y1) == (330.0, 0.0, 660.0, 540.0)
    assert planner.width == 330.0 and planner.height == 540.0
    assert planner.frame_width == 660.0 and planner.frame_height == 540.0

    # Own-half centre (own logical 165,270) maps to frame-local (495,270).
    player = np.array([495.0, 270.0])
    plan = planner.plan(player, empty_prediction())
    cands = plan.candidates
    assert cands.shape == (13, 2)
    # The 300 px ring is clipped to the active half (plus wall pad 12), never
    # spilling into the opponent's left half.
    assert (cands[:, 0] >= 342.0 - 1e-9).all()
    assert (cands[:, 0] <= 648.0 + 1e-9).all()
    assert (cands[:, 1] >= 12.0 - 1e-9).all()
    assert (cands[:, 1] <= 528.0 + 1e-9).all()
    assert cands[:, 0].min() == pytest.approx(342.0)  # clamped at midline + pad
    np.testing.assert_allclose(cands[0], [495.0, 270.0])

    dx = np.minimum(cands[:, 0] - 330.0, 660.0 - cands[:, 0])
    dy = np.minimum(cands[:, 1] - 0.0, 540.0 - cands[:, 1])
    wx = np.clip((78.0 - dx) / 78.0, 0.0, 1.0)
    wy = np.clip((78.0 - dy) / 78.0, 0.0, 1.0)
    corner = (dx < 78.0) & (dy < 78.0)
    expected_wall = 8.0 * (wx * wx + wy * wy) * np.where(corner, 2.0, 1.0)
    np.testing.assert_allclose(plan.wall_penalty, expected_wall)

    center = np.array([495.0, 270.0])
    half_diag = math.hypot(330.0 / 2.0, 540.0 / 2.0)
    expected_center = 0.6 * np.clip(
        1.0 - np.linalg.norm(cands - center, axis=1) / half_diag, 0.0, 1.0
    )
    np.testing.assert_allclose(plan.center_reward, expected_center)

    # At the active centre, staying wins with the full centre reward and no
    # wall penalty (the old full-frame center would have been at x=330).
    assert plan.chosen_index == 0
    assert plan.score == pytest.approx(0.6)
    assert plan.wall_penalty[0] == pytest.approx(0.0)


def test_right_half_planner_pulls_player_toward_own_center_not_frame_center() -> None:
    g = geometry()
    planner = Planner(
        PlanningSettings(ring_radii=(100.0,), ring_angles=(8,)),
        g,
        playfield=half_playfield("right_half"),
    )
    # Player hugging the midline at frame-local x=336 (own logical x=6, the
    # game's clamp): every candidate is on the right of the midline pad and
    # the plan moves inward/right, not across the midline toward x=330.
    player = np.array([336.0, 270.0])
    plan = planner.plan(player, empty_prediction())
    assert plan.candidates[:, 0].min() == pytest.approx(342.0)
    np.testing.assert_allclose(plan.candidates[0], [342.0, 270.0])
    assert plan.target[0] > 342.0
    assert np.linalg.norm(plan.target - np.array([495.0, 270.0])) < np.linalg.norm(
        np.array([342.0, 270.0]) - np.array([495.0, 270.0])
    )
    # The frame center (330,270) is on the boundary only; centre reward must be
    # computed around (495,270), so a candidate at the midline has low reward.
    center = np.array([495.0, 270.0])
    half_diag = math.hypot(165.0, 270.0)
    expected = 0.6 * np.clip(
        1.0 - np.linalg.norm(plan.candidates - center, axis=1) / half_diag, 0.0, 1.0
    )
    np.testing.assert_allclose(plan.center_reward, expected)
    # Stay is clamped to (342,270): 153 px left of the own-half centre.
    assert plan.center_reward[0] == pytest.approx(0.6 * (1.0 - 153.0 / half_diag))


def test_right_half_planner_avoids_ball_within_own_half() -> None:
    g = geometry()
    pf = half_playfield("right_half")
    planner = Planner(PlanningSettings(), g, playfield=pf)
    pred = BallPredictor(PredictionSettings()).predict(
        [track(495.0, 150.0, vy=400.0)], 660.0, 540.0, 12.0, playfield=pf
    )
    plan = planner.plan(np.array([495.0, 270.0]), pred)
    assert plan.hard_collision[0]
    assert not plan.hard_collision[plan.chosen_index]
    assert 342.0 <= plan.target[0] <= 648.0
    assert 12.0 <= plan.target[1] <= 528.0
    assert abs(plan.target[0] - 495.0) >= 15.0  # sidesteps inside own half


def test_left_half_planner_uses_left_active_rect() -> None:
    g = geometry()
    planner = Planner(PlanningSettings(), g, playfield=half_playfield("left_half"))
    assert (planner.x0, planner.x1, planner.width) == (0.0, 330.0, 330.0)
    plan_center = planner.plan(np.array([165.0, 270.0]), empty_prediction())
    assert plan_center.chosen_index == 0
    assert plan_center.score == pytest.approx(0.6)
    assert (plan_center.candidates[:, 0] >= 12.0 - 1e-9).all()
    assert (plan_center.candidates[:, 0] <= 318.0 + 1e-9).all()

    # Near the midline the left-half plan moves left (inward), away from x=330.
    plan_edge = planner.plan(np.array([320.0, 270.0]), empty_prediction())
    assert plan_edge.target[0] < 320.0
    assert (plan_edge.candidates[:, 0] <= 318.0 + 1e-9).all()


def test_half_playfield_scales_wall_pad_candidates_and_center() -> None:
    # 2x zoom: 1320x1080 crop, active right half x=660..1320, radii double.
    g = resolve_geometry(1320, 1080, BotConfig().geometry)
    pf = half_playfield("right_half", 1320, 1080)
    planner = Planner(PlanningSettings(), g, playfield=pf)
    assert (planner.x0, planner.x1) == (660.0, 1320.0)
    assert planner.width == 660.0 and planner.height == 1080.0
    # wall_pad default = max(player_radius + 6, 12) = 12 + 6 = 18.
    assert planner.wall_pad == pytest.approx(18.0)
    cands = planner.build_candidates(np.array([990.0, 540.0]))
    assert (cands[:, 0] >= 678.0 - 1e-9).all() and (cands[:, 0] <= 1302.0 + 1e-9).all()
    assert (cands[:, 1] >= 18.0 - 1e-9).all() and (cands[:, 1] <= 1062.0 + 1e-9).all()

    plan = planner.plan(np.array([990.0, 540.0]), empty_prediction())
    assert plan.chosen_index == 0
    assert plan.score == pytest.approx(0.6)
    center = np.array([990.0, 540.0])
    half_diag = math.hypot(660.0 / 2.0, 1080.0 / 2.0)
    expected = 0.6 * np.clip(
        1.0 - np.linalg.norm(plan.candidates - center, axis=1) / half_diag, 0.0, 1.0
    )
    np.testing.assert_allclose(plan.center_reward, expected)


def test_planner_avoids_static_telegraph_hazards_with_no_moving_balls() -> None:
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(40.0, 80.0),
        ring_angles=(8, 12),
        center_weight=0.0,
        wall_penalty_weight=0.0,
        continuity_weight=0.0,
    )
    planner = Planner(cfg, g)
    player = np.array([330.0, 270.0])
    pred = empty_prediction()
    # Without static hazards staying put is fine.
    base = planner.plan(player, pred)
    assert not base.hard_collision[0]
    # Place a telegraph circle just to the right of the player (distance 42 > hit 36):
    # staying put is safe, moving directly right collides, and moving away wins.
    plan = planner.plan(player, pred, static_hazards=[(372.0, 270.0, 20.0)])
    right_idx = int(np.argmin(np.linalg.norm(plan.candidates - [370.0, 270.0], axis=1)))
    assert plan.hard_collision[right_idx]
    assert not plan.hard_collision[plan.chosen_index]
    assert plan.chosen_index != right_idx
    assert plan.target[0] < player[0]
    assert plan.hit_radii.shape == (1,)


def test_two_tier_collision_prefers_margin_graze_over_physical_hit() -> None:
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(20.0,),
        ring_angles=(4,),
        safety_margin_px=12.0,
        center_weight=0.0,
        wall_penalty_weight=0.0,
        continuity_weight=0.0,
    )
    planner = Planner(cfg, g, actuation=ActuationSettings(max_speed_px_s=1e9, response_s=0.0))
    player = np.array([330.0, 270.0])
    # Ball starts 50 px below and moves straight through (330, 270) at t=0.10.
    # Physical hit radius = 6 + 12 = 18; inflated hit radius = 30.
    # Staying at (330, 270) suffers a true physical hit (dist 0 < 18), while
    # stepping sideways to (350, 270) or (310, 270) only grazes the safety
    # margin (18 <= 20 < 30).
    ball = track(330.0, 320.0, vx=0.0, vy=-500.0)
    pred = predict([ball], horizon=0.1, step=0.05)
    plan = planner.plan(player, pred)
    assert plan.hard_collision.all()
    assert plan.chosen_index != 0
    assert plan.scores[plan.chosen_index] > plan.scores[0] + 0.5 * cfg.hard_penalty


def test_refine_plan_threads_tight_gap_with_precision_ring() -> None:
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(25.0, 65.0),
        ring_angles=(8, 8),
        safety_margin_px=10.0,
        center_weight=0.0,
        wall_penalty_weight=0.0,
        continuity_weight=0.0,
        refine_tight_clearance_px=80.0,
        escape_weight=0.0,
    )
    planner = Planner(cfg, g)
    player = np.array([330.0, 270.0])
    # Two balls flanking the right corridor so refinement adds precision points.
    balls = [
        track(380.0, 230.0, track_id=1),
        track(380.0, 310.0, track_id=2),
    ]
    pred = predict(balls, horizon=0.2, step=0.05)
    base = planner.plan(player, pred)
    refined = planner.refine_plan(player, pred, base)
    assert refined.candidates.shape[0] > base.candidates.shape[0]
    # Allow for the gentle minimal-movement effort bias (<= 0.12).
    assert refined.score >= base.score - 0.12
    np.testing.assert_allclose(refined.target, refined.candidates[refined.chosen_index])


def test_refine_plan_hysteresis_sticks_when_safe_and_breaks_when_threatened() -> None:
    g = geometry()
    cfg = PlanningSettings(target_hysteresis=0.25, escape_weight=0.0)
    planner = Planner(cfg, g)
    player = np.array([330.0, 270.0])
    prev_target = np.array([342.0, 270.0])

    # Calm frame: hysteresis keeps the safe previous target.
    empty = empty_prediction()
    base = planner.plan(player, empty)
    refined = planner.refine_plan(player, empty, base, previous_target=prev_target)
    np.testing.assert_allclose(refined.target, prev_target)

    # Threat sitting just past prev_target (35 px from player > R_hit=28,
    # 23 px from prev_target < R_hit=28): staying/escaping left is safe while
    # hysteresis MUST NOT hold the threatened prev_target.
    threat = predict([track(365.0, 270.0)], horizon=0.3, step=0.05)
    base_t = planner.plan(player, threat)
    refined_t = planner.refine_plan(player, threat, base_t, previous_target=prev_target)
    assert not refined_t.hard_collision[refined_t.chosen_index]
    assert np.linalg.norm(refined_t.target - prev_target) > 10.0


def test_refine_plan_escape_lookahead_avoids_trapped_corner_pocket() -> None:
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(40.0, 90.0),
        ring_angles=(8, 12),
        center_weight=0.0,
        wall_penalty_weight=0.0,
        continuity_weight=0.0,
        threat_weight=0.1,
        escape_weight=12.0,
        escape_probe_radius_px=40.0,
    )
    planner = Planner(cfg, g)
    # Player near top-left wall; staying or drifting deeper into corner leaves
    # fewer open escape probes than moving right/down toward open space.
    player = np.array([45.0, 45.0])
    balls = [
        track(130.0, 30.0, vx=-10.0, vy=0.0, track_id=1),
        track(30.0, 130.0, vx=0.0, vy=-10.0, track_id=2),
    ]
    pred = predict(balls, horizon=0.85, step=0.05)
    base = planner.plan(player, pred)
    refined = planner.refine_plan(player, pred, base)
    # Escape lookahead should reject the tight corner pocket (12, 12).
    assert np.linalg.norm(refined.target) > 60.0
    assert not refined.hard_collision[refined.chosen_index]


def test_planner_scales_rings_margins_and_speed_with_canvas_zoom() -> None:
    g1 = resolve_geometry(660, 540, BotConfig().geometry)
    g2 = resolve_geometry(1320, 1080, BotConfig().geometry)
    cfg = PlanningSettings(safety_margin_px=10.0, ring_radii=(25.0, 65.0), ring_angles=(8, 8))
    act = ActuationSettings(max_speed_px_s=650.0, response_s=0.045)
    p1 = Planner(cfg, g1, uncertain_margin_px=14.0, actuation=act)
    p2 = Planner(cfg, g2, uncertain_margin_px=14.0, actuation=act)
    assert p2.scale == pytest.approx(2.0)
    assert p2.ring_radii == pytest.approx(tuple(r * 2.0 for r in p1.ring_radii))
    assert p2.safety_margin_px == pytest.approx(p1.safety_margin_px * 2.0)
    assert p2.uncertain_margin_px == pytest.approx(p1.uncertain_margin_px * 2.0)
    assert p2.wall_clearance_px == pytest.approx(p1.wall_clearance_px * 2.0)
    assert p2.max_speed_px_s == pytest.approx(p1.max_speed_px_s * 2.0)


def test_refine_plan_calm_far_prev_target_returns_to_center() -> None:
    g = geometry()
    planner = Planner(PlanningSettings(target_hysteresis=0.25), g)
    player = np.array([500.0, 400.0])
    far_prev = np.array([500.0, 400.0])
    empty = empty_prediction()
    base = planner.plan(player, empty)
    refined = planner.refine_plan(player, empty, base, previous_target=far_prev)
    np.testing.assert_allclose(refined.target, [330.0, 270.0])


def test_refine_plan_adds_outer_emergency_ring_when_all_inner_collide() -> None:
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(25.0, 65.0),
        ring_angles=(8, 8),
        safety_margin_px=10.0,
        escape_weight=0.0,
    )
    planner = Planner(cfg, g)
    player = np.array([330.0, 270.0])
    # Huge giant ball covering the player and inner 65 px ring.
    giant = track(330.0, 270.0, radius=75.0)
    pred = predict([giant], horizon=0.2, step=0.05)
    base = planner.plan(player, pred)
    assert base.hard_collision.all()
    refined = planner.refine_plan(player, pred, base)
    # 17 base + 8 micro + 8 outer-micro + 8 tight + 8 mid + 8 outer emergency (180 px)
    assert refined.candidates.shape[0] > base.candidates.shape[0] + 8
    max_dist = float(np.max(np.linalg.norm(refined.candidates - player, axis=1)))
    assert max_dist == pytest.approx(180.0, abs=1.0)


def test_speed_proportional_hit_margin_inflates_fast_balls_only() -> None:
    g = geometry()
    planner = Planner(PlanningSettings(safety_margin_px=10.0), g)
    stationary = track(400.0, 270.0, vx=0.0, vy=0.0, track_id=1)
    fast = track(400.0, 120.0, vx=500.0, vy=0.0, track_id=2)
    pred = predict([stationary, fast], horizon=0.1, step=0.05)
    plan = planner.plan(np.array([330.0, 270.0]), pred)
    assert plan.hit_radii[0] == pytest.approx(6.0 + 12.0 + 10.0)
    assert plan.hit_radii[1] == pytest.approx(6.0 + 12.0 + 10.0 + 0.008 * 500.0)


def test_refine_plan_no_big_jumps_on_simple_single_ball_dodge() -> None:
    g = geometry()
    planner = Planner(PlanningSettings(), g)
    player = np.array([330.0, 270.0])
    ball = track(330.0, 130.0, vx=0.0, vy=420.0)
    pred = predict([ball], horizon=0.85, step=0.05)
    base = planner.plan(player, pred)
    refined = planner.refine_plan(player, pred, base)
    assert not refined.hard_collision[refined.chosen_index]
    assert float(np.linalg.norm(refined.target - player)) < 75.0


def test_severity_penalty_prefers_far_future_collision_over_imminent_graze() -> None:
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(40.0,),
        ring_angles=(4,),
        safety_margin_px=10.0,
        center_weight=0.0,
        wall_penalty_weight=0.0,
        continuity_weight=0.0,
        threat_weight=0.0,
    )
    planner = Planner(cfg, g, actuation=ActuationSettings(max_speed_px_s=1e9, response_s=0.0))
    player = np.array([330.0, 270.0])
    times = np.array([0.05, 0.35, 0.70])
    # Both stay and right suffer margin grazes (physical radius=18, hit radius=28):
    # Ball A grazes stay candidate at t=0.05s (dist=24 -> 4px pen) after passing
    # vertically from far away so right escapes it at tau=0.
    # Ball B grazes right candidate (370,270) at t=0.70s (dist=20 -> 8px pen).
    # Time-of-impact-dominant severity must strongly prefer the later graze.
    positions = np.array(
        [
            [[330.0, 294.0], [100.0, 100.0], [100.0, 100.0]],
            [[600.0, 600.0], [600.0, 600.0], [370.0, 290.0]],
        ]
    )
    # Also block left/up/down immediately at t=0.05 so only stay vs right compete.
    block = np.array(
        [
            [[290.0, 270.0], [100.0, 100.0], [100.0, 100.0]],
            [[330.0, 310.0], [100.0, 100.0], [100.0, 100.0]],
            [[330.0, 230.0], [100.0, 100.0], [100.0, 100.0]],
        ]
    )
    all_pos = np.concatenate([positions, block], axis=0)
    starts = np.array(
        [
            [330.0, 400.0],
            [600.0, 600.0],
            [290.0, 270.0],
            [330.0, 310.0],
            [330.0, 230.0],
        ]
    )
    pred = Prediction(
        times=times,
        positions=all_pos,
        valid=np.ones((all_pos.shape[0], 3), dtype=bool),
        radii=np.full((all_pos.shape[0],), 12.0),
        confirmed=np.ones((all_pos.shape[0],), dtype=bool),
        track_ids=np.arange(1, all_pos.shape[0] + 1),
        starts=starts,
    )
    plan = planner.plan(player, pred)
    right_idx = int(np.argmin(np.linalg.norm(plan.candidates - [370.0, 270.0], axis=1)))
    assert plan.hard_collision.all()
    assert plan.scores[right_idx] > plan.scores[0] + 500.0


def test_refine_plan_two_stage_mpc_escapes_when_all_single_stage_collide() -> None:
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(40.0, 80.0),
        ring_angles=(8, 8),
        safety_margin_px=8.0,
        center_weight=0.0,
        wall_penalty_weight=0.0,
        continuity_weight=0.0,
        escape_weight=0.0,
    )
    planner = Planner(cfg, g, actuation=ActuationSettings(max_speed_px_s=1500.0, response_s=0.01))
    player = np.array([330.0, 270.0])
    ball_tracks: list[Track] = []
    tid = 1
    for x in range(60, 620, 48):
        ball_tracks.append(track(float(x), 60.0, vx=0.0, vy=650.0, track_id=tid))
        tid += 1
    pred = BallPredictor(PredictionSettings(horizon_s=0.60, step_s=0.05)).predict(
        ball_tracks, 660.0, 540.0, 12.0
    )
    base = planner.plan(player, pred)
    refined = planner.refine_plan(player, pred, base)
    assert refined.candidates.shape[0] > base.candidates.shape[0]
    assert np.isfinite(refined.score)


def test_refine_plan_perpendicular_sidestep_dodges_diagonal_missile() -> None:
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(25.0,),
        ring_angles=(8,),
        safety_margin_px=10.0,
        escape_weight=0.0,
        center_weight=0.0,
        wall_penalty_weight=0.0,
        continuity_weight=0.0,
    )
    planner = Planner(cfg, g)
    player = np.array([330.0, 270.0])
    # Fast diagonal ball heading directly through (330, 270).
    ball = track(230.0, 170.0, vx=420.0, vy=420.0)
    pred = predict([ball], horizon=0.6, step=0.05)
    base = planner.plan(player, pred)
    refined = planner.refine_plan(player, pred, base)
    assert not refined.hard_collision[refined.chosen_index]
    # Moved clearly off the diagonal line (x - 330 == y - 270).
    dx, dy = refined.target - player
    assert abs(dx - dy) > 25.0


def test_refine_plan_minimal_movement_prefers_compact_safe_dodge() -> None:
    g = geometry()
    cfg = PlanningSettings(
        ring_radii=(35.0, 120.0),
        ring_angles=(8, 8),
        safety_margin_px=10.0,
        escape_weight=0.0,
        center_weight=0.0,
        wall_penalty_weight=0.0,
        continuity_weight=0.0,
        threat_weight=0.0,
    )
    planner = Planner(cfg, g)
    player = np.array([330.0, 270.0])
    # Distant ball poses zero threat to either ring; compact move beats 120 px leap.
    far_ball = track(600.0, 500.0, vx=0.0, vy=0.0)
    pred = predict([far_ball], horizon=0.2, step=0.05)
    base = planner.plan(player, pred)
    refined = planner.refine_plan(player, pred, base)
    assert float(np.linalg.norm(refined.target - player)) < 40.0
