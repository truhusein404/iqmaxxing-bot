from __future__ import annotations

import numpy as np
import pytest

from iqbot.config import BotConfig, PlayfieldSettings, PredictionSettings
from iqbot.geometry import resolve_geometry
from iqbot.playfield import resolve_playfield
from iqbot.prediction import BallPredictor, _reflect_axis, _reflect_high
from iqbot.tracking import Track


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


def test_horizon_grid() -> None:
    p = BallPredictor(PredictionSettings(horizon_s=0.85, step_s=0.05))
    assert p.times.shape == (17,)
    np.testing.assert_allclose(p.times, np.arange(1, 18) * 0.05)
    assert p.times[-1] == pytest.approx(0.85)


def test_empty_prediction_shapes() -> None:
    p = BallPredictor(PredictionSettings())
    pred = p.predict([], 660, 540, 12.0)
    assert pred.n_balls == 0 and pred.n_steps == 17
    assert pred.positions.shape == (0, 17, 2)
    assert pred.valid.shape == (0, 17)
    assert pred.radii.shape == (0,) and pred.confirmed.shape == (0,)


def test_despawn_mode_ignores_samples_outside_arena_plus_ball_radius() -> None:
    p = BallPredictor(PredictionSettings(horizon_s=0.3, step_s=0.05, bounce_mode="despawn"))
    # x(t) = 640 + 400*t; W + R = 660 + 12 = 672.  tau=0.05 -> 660 (valid),
    # tau=0.10 -> 680 (outside) and everything after stays invalid.
    tr = track(640.0, 100.0, vx=400.0)
    pred = p.predict([tr], 660.0, 540.0, 12.0)
    np.testing.assert_allclose(pred.positions[0, :, 0], [660.0, 680.0, 700.0, 720.0, 740.0, 760.0])
    np.testing.assert_allclose(pred.positions[0, :, 1], 100.0)
    np.testing.assert_array_equal(pred.valid[0], [True, False, False, False, False, False])

    # Exact boundary is still valid.
    boundary = track(671.0, 100.0, vx=20.0)
    pred_b = p.predict([boundary], 660.0, 540.0, 12.0)
    assert pred_b.valid[0, 0]  # x=672.0 == W + R
    assert not pred_b.valid[0, 1]

    # Left/top use symmetric -R bounds.
    left = track(3.0, 3.0, vx=-200.0, vy=-160.0)
    pred_l = p.predict([left], 660.0, 540.0, 12.0)
    assert pred_l.valid[0, 0]  # (-7, -5) is still inside [-12, ...]
    assert not pred_l.valid[0, 1]  # (-17, -13) is outside on both axes


def test_bounce_mode_reflects_at_walls() -> None:
    p = BallPredictor(PredictionSettings(horizon_s=0.2, step_s=0.05, bounce_mode="bounce"))
    # Right wall for ball centres is 660-12=648.  First step: 650+300*0.05=665
    # -> 2*648-665=631, vx flips to -300; second step: 631-15=616.
    tr = track(650.0, 100.0, vx=300.0, vy=0.0)
    pred = p.predict([tr], 660.0, 540.0, 12.0)
    assert pred.valid.all()
    np.testing.assert_allclose(pred.positions[0, :, 0], [631.0, 616.0, 601.0, 586.0])
    np.testing.assert_allclose(pred.positions[0, :, 1], 100.0)
    assert (pred.positions[0, :, 0] >= 12.0).all()
    assert (pred.positions[0, :, 0] <= 648.0).all()

    # A ball near the top-left corner bounces on both axes.
    corner = track(20.0, 15.0, vx=-300.0, vy=-200.0)
    pred_c = p.predict([corner], 660.0, 540.0, 12.0)
    assert pred_c.valid.all()
    assert (pred_c.positions[0, :, 0] >= 12.0).all()
    assert (pred_c.positions[0, :, 1] >= 12.0).all()


def test_giant_ball_uses_its_larger_radius_for_wall_bounds() -> None:
    # Giant ball radius 20 -> centre range [20, 640] in a 660-wide arena.
    p_bounce = BallPredictor(PredictionSettings(horizon_s=0.1, step_s=0.05, bounce_mode="bounce"))
    giant = track(645.0, 100.0, vx=300.0, radius=20.0)
    pred = p_bounce.predict([giant], 660.0, 540.0, 12.0)
    # Step 1: 645+15=660 -> 2*640-660=620, vx=-300; step 2: 620-15=605.
    np.testing.assert_allclose(pred.positions[0, :, 0], [620.0, 605.0])
    assert (pred.positions[0, :, 0] >= 20.0).all()
    assert (pred.positions[0, :, 0] <= 640.0).all()

    # Despawn bounds also widen with the tracked radius: x=675 is within
    # W+20=680 but outside W+12=672.
    p_despawn = BallPredictor(PredictionSettings(horizon_s=0.1, step_s=0.05, bounce_mode="despawn"))
    slower = track(670.0, 100.0, vx=100.0, radius=20.0)
    pred2 = p_despawn.predict([slower], 660.0, 540.0, 12.0)
    np.testing.assert_allclose(pred2.positions[0, :, 0], [675.0, 680.0])
    assert pred2.valid[0].tolist() == [True, True]

    # A normal ball at the same spot despawns one step earlier.
    normal = track(670.0, 100.0, vx=100.0, radius=12.0)
    pred3 = p_despawn.predict([normal], 660.0, 540.0, 12.0)
    assert pred3.valid[0].tolist() == [False, False]


def test_reflect_axis_handles_multiple_and_degenerate_bounces() -> None:
    pos = np.array([700.0, 651.0, 10.0, 500.0])
    vel = np.array([100.0, 100.0, -50.0, 0.0])
    _reflect_axis(pos, vel, 12.0, 648.0)
    np.testing.assert_allclose(pos, [596.0, 645.0, 14.0, 500.0])
    np.testing.assert_allclose(vel, [-100.0, -100.0, 50.0, 0.0])

    # Arena narrower than 2*margin (hi <= lo): centre the ball and reverse.
    pos = np.array([5.0])
    vel = np.array([30.0])
    _reflect_axis(pos, vel, 12.0, 8.0)
    assert pos[0] == pytest.approx(10.0)
    assert vel[0] == pytest.approx(-30.0)


def test_tentative_track_is_held_stationary_until_confirmed() -> None:
    p = BallPredictor(PredictionSettings(horizon_s=0.1, step_s=0.05))
    tr = track(100.0, 200.0, vx=500.0, vy=-300.0, confirmed=False)
    pred = p.predict([tr], 660.0, 540.0, 12.0)
    np.testing.assert_allclose(pred.positions[0, :, 0], 100.0)
    np.testing.assert_allclose(pred.positions[0, :, 1], 200.0)
    assert pred.confirmed.tolist() == [False]
    assert pred.track_ids.tolist() == [1]


def test_multiple_balls_and_giant_radii_are_kept_separate() -> None:
    p = BallPredictor(PredictionSettings(horizon_s=0.1, step_s=0.05))
    a = track(100.0, 100.0, vx=100.0, vy=0.0, radius=12.0, track_id=7)
    b = track(500.0, 300.0, vx=0.0, vy=-100.0, radius=16.2, track_id=9, confirmed=False)
    pred = p.predict([a, b], 660.0, 540.0, 12.0)
    assert pred.n_balls == 2 and pred.n_steps == 2
    np.testing.assert_allclose(pred.positions[0, :, 0], [105.0, 110.0])
    np.testing.assert_allclose(pred.positions[1, :, 1], [300.0, 300.0])
    np.testing.assert_allclose(pred.radii, [12.0, 16.2])
    np.testing.assert_array_equal(pred.confirmed, [True, False])
    np.testing.assert_array_equal(pred.track_ids, [7, 9])


def test_invalid_horizon_rejected() -> None:
    with pytest.raises(ValueError):
        BallPredictor(PredictionSettings(horizon_s=0.01, step_s=0.05))


# --------------------------------------------------------------------- half field
def _half(mode: str = "right_half", width: int = 660, height: int = 540):
    geom = resolve_geometry(width, height, BotConfig().geometry)
    return resolve_playfield(PlayfieldSettings(mode=mode), geom)


def test_reflect_high_only_flips_outward_velocity() -> None:
    pos = np.array([665.0, 650.0, 640.0, 700.0])
    vel = np.array([300.0, -300.0, 0.0, 600.0])
    _reflect_high(pos, vel, 648.0)
    # index 0: outward -> reflected; index 1: inward beyond edge -> clamped,
    # velocity unchanged; index 2: untouched; index 3: 700 -> 596.
    np.testing.assert_allclose(pos, [631.0, 648.0, 640.0, 596.0])
    np.testing.assert_allclose(vel, [-300.0, -300.0, 0.0, -600.0])


def test_half_field_reflects_at_outer_right_edge() -> None:
    # Ranked right half: active rect x=330..660, outer right edge at 660 so the
    # ball centre reflects at 660-12=648 (own logical x=318 + 330).
    p = BallPredictor(PredictionSettings(horizon_s=0.2, step_s=0.05))
    pf = _half()
    tr = track(650.0, 100.0, vx=300.0)
    pred = p.predict([tr], 660.0, 540.0, 12.0, playfield=pf)
    assert pred.valid.all()
    # 650+15=665 -> 2*648-665=631, vx=-300; then 616, 601, 586.
    np.testing.assert_allclose(pred.positions[0, :, 0], [631.0, 616.0, 601.0, 586.0])
    np.testing.assert_allclose(pred.positions[0, :, 1], 100.0)


def test_half_field_clamps_ball_beyond_right_edge_moving_inward() -> None:
    # The kernel only reflects when vx > 0; a ball already past the bounce line
    # with inward velocity is clamped to the edge and keeps its direction.
    p = BallPredictor(PredictionSettings(horizon_s=0.2, step_s=0.05))
    tr = track(655.0, 100.0, vx=-100.0)
    pred = p.predict([tr], 660.0, 540.0, 12.0, playfield=_half())
    assert pred.valid.all()
    np.testing.assert_allclose(pred.positions[0, :, 0], [648.0, 643.0, 638.0, 633.0])


def test_half_field_uses_ball_radius_at_right_edge_but_fixed_despawn_margin() -> None:
    p = BallPredictor(PredictionSettings(horizon_s=0.1, step_s=0.05))
    pf = _half()
    giant = track(645.0, 100.0, vx=300.0, radius=20.0)
    pred = p.predict([giant], 660.0, 540.0, 12.0, playfield=pf)
    assert pred.valid.all()
    # Bounce line for a radius-20 ball is 660-20=640 -> reflect to 620, 605.
    np.testing.assert_allclose(pred.positions[0, :, 0], [620.0, 605.0])

    # The game despawns at BALL_RADIUS + 40 = 52 px beyond the active field
    # regardless of the ball's own radius: frame-local left bound is
    # 330 - 52 = 278.  x=270 is outside for both normal and giant balls.
    for radius in (12.0, 20.0):
        outside = track(270.0, 100.0, radius=radius)
        pred_out = p.predict([outside], 660.0, 540.0, 12.0, playfield=pf)
        assert pred_out.valid[0].tolist() == [False, False]


def test_half_field_no_vertical_reflection_even_in_bounce_mode() -> None:
    # Half mode has no top/bottom bounce; [prediction].bounce_mode is ignored.
    p = BallPredictor(PredictionSettings(horizon_s=0.3, step_s=0.05, bounce_mode="bounce"))
    # vy=-100: 5 px per 0.05 s step, y = 10 - 5k.
    tr = track(500.0, 10.0, vx=0.0, vy=-100.0)
    pred = p.predict([tr], 660.0, 540.0, 12.0, playfield=_half())
    np.testing.assert_allclose(pred.positions[0, :, 1], [5.0, 0.0, -5.0, -10.0, -15.0, -20.0])
    assert pred.valid[0].tolist() == [True, True, True, True, True, True]
    # Even with bounce_mode="bounce" nothing reflects: once y < -52 the ball
    # is despawned for good.
    p2 = BallPredictor(PredictionSettings(horizon_s=0.7, step_s=0.05, bounce_mode="bounce"))
    pred2 = p2.predict([tr], 660.0, 540.0, 12.0, playfield=_half())
    ys = 10.0 - 5.0 * np.arange(1, 15)
    np.testing.assert_allclose(pred2.positions[0, :, 1], ys)
    expected = ys >= -52.0
    assert pred2.valid[0].tolist() == expected.tolist()
    assert expected[11] and not expected[12]  # y=-50 valid, y=-55 invalid


def test_half_field_despawn_bounds_left_top_bottom_with_52px_margin() -> None:
    p = BallPredictor(PredictionSettings(horizon_s=0.7, step_s=0.05, bounce_mode="bounce"))
    pf = _half()

    # A ball entering from the opponent side appears at x0 - 52 = 278 moving
    # right and must stay valid while it approaches, crosses the active half
    # (x >= 330), reflects at the outer right wall and travels back.
    entering = track(275.0, 100.0, vx=600.0)
    pred_in = p.predict([entering], 660.0, 540.0, 12.0, playfield=pf)
    # 30 px/step: 305, 335, ..., 635 at step 12, then 665 reflects around 648
    # to 631 and 601.  There is no right-side despawn in half mode.
    expected_x = [
        305.0,
        335.0,
        365.0,
        395.0,
        425.0,
        455.0,
        485.0,
        515.0,
        545.0,
        575.0,
        605.0,
        635.0,
        631.0,
        601.0,
    ]
    np.testing.assert_allclose(pred_in.positions[0, :, 0], expected_x)
    assert pred_in.valid.all()
    assert (pred_in.positions[0, :, 0] <= 648.0).all()

    # A ball leaving the active half past the midline despawns only once it is
    # more than 52 px beyond x0 (x < 278).
    leaving = track(285.0, 100.0, vx=-100.0)
    pred_out = p.predict([leaving], 660.0, 540.0, 12.0, playfield=pf)
    np.testing.assert_allclose(pred_out.positions[0, :, 0], 285.0 - 5.0 * np.arange(1, 15))
    # tau=0.05 -> 280 >= 278 (valid), tau=0.10 -> 275 (invalid), then stays invalid.
    assert pred_out.valid[0].tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]

    # Bottom margin: valid until y <= 540 + 52 = 592.
    bottom = track(500.0, 530.0, vx=0.0, vy=100.0)
    pred_b = p.predict([bottom], 660.0, 540.0, 12.0, playfield=pf)
    ys = 530.0 + 5.0 * np.arange(1, 15)
    np.testing.assert_allclose(pred_b.positions[0, :, 1], ys)
    assert pred_b.valid[0].tolist() == (ys <= 592.0).tolist()
    assert pred_b.valid[0, 11] and not pred_b.valid[0, 12]  # 590 valid, 595 invalid


def test_left_half_mirrors_the_active_rect() -> None:
    p = BallPredictor(PredictionSettings(horizon_s=0.2, step_s=0.05))
    pf = _half("left_half")  # active rect x=0..330, bounce edge x1=330
    # The bounce edge is the active right edge x1=330 -> ball centre 318.
    at_wall = track(320.0, 100.0, vx=300.0)
    pred_wall = p.predict([at_wall], 660.0, 540.0, 12.0, playfield=pf)
    assert pred_wall.valid.all()
    np.testing.assert_allclose(pred_wall.positions[0, :, 0], [301.0, 286.0, 271.0, 256.0])

    # Any ball past the bounce edge is clamped to it (kernel rule), whether it
    # moves outward or inward; there is no right-side despawn in half mode.
    past_inward = track(500.0, 100.0, vx=-100.0)
    pred_clamp = p.predict([past_inward], 660.0, 540.0, 12.0, playfield=pf)
    assert pred_clamp.valid.all()
    np.testing.assert_allclose(pred_clamp.positions[0, :, 0], [318.0, 313.0, 308.0, 303.0])
    past_outward = track(400.0, 100.0, vx=200.0)
    pred_out = p.predict([past_outward], 660.0, 540.0, 12.0, playfield=pf)
    assert pred_out.valid.all()
    # 400+10=410 -> 2*318-410=226, then 216, 206, 196.
    np.testing.assert_allclose(pred_out.positions[0, :, 0], [226.0, 216.0, 206.0, 196.0])

    # Left side despawn bound is x0 - 52 = -52; a ball beyond it is invalid.
    gone = track(-60.0, 100.0, vx=-100.0)
    pred_gone = p.predict([gone], 660.0, 540.0, 12.0, playfield=pf)
    assert not pred_gone.valid.any()
    # A ball entering from the left margin (-52 < x < 0) is still valid.
    entering = track(-40.0, 100.0, vx=200.0)
    pred_in = p.predict([entering], 660.0, 540.0, 12.0, playfield=pf)
    assert pred_in.valid.all()
    np.testing.assert_allclose(pred_in.positions[0, :, 0], [-30.0, -20.0, -10.0, 0.0], atol=1e-9)


def test_full_playfield_explicit_argument_matches_default() -> None:
    p = BallPredictor(PredictionSettings(horizon_s=0.2, step_s=0.05, bounce_mode="despawn"))
    tr = track(640.0, 100.0, vx=400.0)
    pf_full = _half("full")
    base = p.predict([tr], 660.0, 540.0, 12.0)
    with_full = p.predict([tr], 660.0, 540.0, 12.0, playfield=pf_full)
    np.testing.assert_allclose(base.positions, with_full.positions)
    np.testing.assert_array_equal(base.valid, with_full.valid)
    # Full despawn mode still uses the radius-dependent W + R = 672 bound.
    assert with_full.valid[0].tolist() == [True, False, False, False]


def test_missed_frame_advances_occluded_track_including_reflection() -> None:
    p = BallPredictor(PredictionSettings(horizon_s=0.1, step_s=0.05, bounce_mode="bounce"))
    # Confirmed track missed 2 frames (last seen at t=0.0, now=0.05).
    tr = Track(
        track_id=1,
        x=640.0,
        y=100.0,
        vx=400.0,
        vy=0.0,
        radius=12.0,
        confirmed=True,
        last_time=0.0,
        misses=2,
    )
    pred = p.predict([tr], 660.0, 540.0, 12.0, now=0.05)
    # Advance 0.05s: x = 640 + 20 = 660 -> reflects around 648 to 636, vx = -400.
    assert pred.starts is not None
    np.testing.assert_allclose(pred.starts[0], [636.0, 100.0])
    np.testing.assert_allclose(pred.positions[0, :, 0], [616.0, 596.0])


def test_latency_lead_projects_confirmed_tracks_forward() -> None:
    p = BallPredictor(PredictionSettings(horizon_s=0.1, step_s=0.05, latency_lead_s=0.02))
    confirmed = track(100.0, 100.0, vx=500.0, confirmed=True, track_id=1)
    tentative = track(200.0, 100.0, vx=500.0, confirmed=False, track_id=2)
    pred = p.predict([confirmed, tentative], 660.0, 540.0, 12.0)
    assert pred.starts is not None
    # Confirmed track shifts forward by 500 * 0.02 = 10 px before tau=0.
    np.testing.assert_allclose(pred.starts[0], [110.0, 100.0])
    np.testing.assert_allclose(pred.positions[0, :, 0], [135.0, 160.0])
    # Tentative track stays stationary.
    np.testing.assert_allclose(pred.starts[1], [200.0, 100.0])
    np.testing.assert_allclose(pred.positions[1, :, 0], [200.0, 200.0])
