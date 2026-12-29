from __future__ import annotations

import logging

import cv2
import numpy as np
import pytest

from iqbot.actuation import damped_step
from iqbot.capture import CapturedFrame
from iqbot.config import BotConfig
from iqbot.geometry import ArenaCalibration, MonitorInfo, Rect, resolve_geometry
from iqbot.loop import BotError, BotLoop

RED_BGR = (62, 46, 255)
BG_BGR = (20, 18, 18)
LEFT, TOP = 100, 50
WIDTH, HEIGHT = 660, 540


def make_calibration() -> ArenaCalibration:
    monitor = MonitorInfo(0, Rect(0, 0, 1920, 1080), True)
    return ArenaCalibration.create(
        Rect(LEFT, TOP, LEFT + WIDTH, TOP + HEIGHT), monitor, "manual", 1.0
    )


def make_cfg(*, humanize: bool = False) -> BotConfig:
    cfg = BotConfig()
    cfg.humanize.enabled = humanize
    return cfg


def arena_frame(
    balls: list[tuple[float, float]] = (),
    player: tuple[float, float] | None = (330.0, 270.0),
    ball_radius: float = 12.0,
) -> np.ndarray:
    frame = np.full((HEIGHT, WIDTH, 3), BG_BGR, dtype=np.uint8)
    for x, y in balls:
        cv2.circle(frame, (int(round(x)), int(round(y))), int(ball_radius), RED_BGR, -1)
    if player is not None:
        cv2.circle(
            frame,
            (int(round(player[0])), int(round(player[1]))),
            6,
            (255, 255, 255),
            -1,
        )
    return frame


class FakeActuator:
    def __init__(self, initial: tuple[int, int]):
        self.pos = (int(initial[0]), int(initial[1]))
        self.moves: list[tuple[float, float]] = []

    def position(self) -> tuple[int, int]:
        return self.pos

    def move_to_screen(self, x: float, y: float) -> tuple[int, int]:
        self.moves.append((float(x), float(y)))
        self.pos = (int(round(x)), int(round(y)))
        return self.pos


class FakeCapture:
    def __init__(self, frames: list[CapturedFrame | None]):
        self.frames = list(frames)
        self.grabbed = 0
        self.closed = False

    def grab(self) -> CapturedFrame | None:
        self.grabbed += 1
        return self.frames.pop(0) if self.frames else None

    def close(self) -> None:
        self.closed = True


class DynamicArenaCapture:
    """Generates frames from the current fake cursor position and a moving ball."""

    def __init__(
        self, actuator: FakeActuator, frames: int, *, vy: float = 500.0, dt: float = 1.0 / 240.0
    ):
        self.actuator = actuator
        self.frames = int(frames)
        self.vy = float(vy)
        self.dt = float(dt)
        self.i = 0
        self.grabbed = 0

    def grab(self) -> CapturedFrame | None:
        if self.i >= self.frames:
            return None
        i = self.i
        self.i += 1
        self.grabbed += 1
        # Draw the white player dot at the current OS cursor position.
        px = float(np.clip(self.actuator.pos[0] - LEFT, 0, WIDTH - 1))
        py = float(np.clip(self.actuator.pos[1] - TOP, 0, HEIGHT - 1))
        t = i * self.dt
        ball_x = 330.0
        ball_y = 80.0 + self.vy * t
        frame = arena_frame([(ball_x, ball_y)], player=(px, py))
        return CapturedFrame(frame=frame, timestamp=5.0 + t)

    def close(self) -> None:
        pass


def test_step_pipeline_detects_player_tracks_time_and_reports_stats() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 330, TOP + 270))
    loop = BotLoop(None, act, make_cfg(), cal, kill_switch=lambda: False)
    frame = arena_frame()

    out1 = loop.step(CapturedFrame(frame=frame, timestamp=10.0))
    assert out1 is not None
    assert not out1.player_fallback
    assert out1.player_pos == pytest.approx([330.0, 270.0], abs=0.6)
    assert out1.player_radius >= 5.5
    assert out1.plan.chosen_index == 0  # stay at center without threats
    assert out1.plan.target == pytest.approx([330.0, 270.0], abs=0.6)
    assert out1.dt_s is None
    assert set(out1.timings_ms) == {
        "capture_ms",
        "vision_ms",
        "tracking_ms",
        "prediction_ms",
        "planning_ms",
        "actuation_ms",
        "total_ms",
    }
    assert all(v >= 0.0 for v in out1.timings_ms.values())
    assert len(act.moves) == 1
    assert out1.next_cursor_screen == act.pos
    assert loop.stats.frames == 1
    assert loop.stats.fallback_frames == 0
    assert loop.stats.last_dt_s == 0.0
    assert loop.stats.capture_fps == 0.0
    assert loop.stats.hazards == 0 and loop.stats.balls == 0

    out2 = loop.step(CapturedFrame(frame=frame, timestamp=10.01))
    assert out2 is not None
    assert out2.dt_s == pytest.approx(0.01)
    assert loop.stats.last_dt_s == pytest.approx(0.01)
    assert loop.stats.capture_fps == pytest.approx(100.0)
    assert loop.stats.frames == 2
    assert loop.stats.average_ms("total_ms") > 0.0
    summary = loop.stats.summary_line()
    assert "frames=2" in summary and "avg_ms[total=" in summary
    assert "fallbacks=0/2" in summary


def test_step_with_none_capture_skips_and_counts() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 330, TOP + 270))
    cap = FakeCapture([None, CapturedFrame(frame=arena_frame(), timestamp=1.0)])
    loop = BotLoop(cap, act, make_cfg(), cal, kill_switch=lambda: False)
    assert loop.step() is None
    assert loop.stats.skipped_frames == 1 and loop.stats.frames == 0
    out = loop.step()
    assert out is not None
    assert loop.stats.frames == 1 and loop.stats.skipped_frames == 1
    assert cap.grabbed == 2


def test_step_rejects_frame_with_wrong_arena_dimensions() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 330, TOP + 270))
    loop = BotLoop(None, act, make_cfg(), cal, kill_switch=lambda: False)
    bad = np.zeros((100, 120, 3), dtype=np.uint8)
    with pytest.raises(BotError, match="Captured frame is 120x100"):
        loop.step(CapturedFrame(frame=bad, timestamp=1.0))
    assert loop.stats.frames == 0
    assert act.moves == []


def test_constructor_rejects_mismatched_geometry() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 330, TOP + 270))
    geometry = resolve_geometry(600, 500, BotConfig().geometry)
    with pytest.raises(ValueError, match="Geometry dimensions must match"):
        BotLoop(None, act, make_cfg(), cal, kill_switch=lambda: False, geometry=geometry)


def test_missing_white_dot_uses_last_cursor_position_fallback() -> None:
    cal = make_calibration()
    # Cursor starts at screen (300, 200) => arena-local (200, 150).
    act = FakeActuator((300, 200))
    loop = BotLoop(None, act, make_cfg(), cal, kill_switch=lambda: False)
    frame_without_player = arena_frame(player=None)
    out = loop.step(CapturedFrame(frame=frame_without_player, timestamp=1.0))
    assert out is not None
    assert out.player_fallback
    assert out.detections.player is not None and out.detections.player.fallback
    assert out.player_pos == pytest.approx([200.0, 150.0])
    # With no threats the gentle center reward pulls the plan toward the
    # middle of the arena from the fallback position.
    assert out.plan.target[0] > 230.0 and out.plan.target[1] > 180.0
    assert np.linalg.norm(out.plan.target - np.array([330.0, 270.0])) < np.linalg.norm(
        np.array([200.0, 150.0]) - np.array([330.0, 270.0])
    )
    # Time-based servo step toward the planned target, mapped back to screen.
    # The first frame has no previous timestamp and advances with dt = 1/60 s.
    cfg = make_cfg()
    expected_local = damped_step(
        np.array([200.0, 150.0]),
        out.plan.target,
        1.0 / 60.0,
        cfg.actuation.max_speed_px_s,
        cfg.actuation.response_s,
    )
    assert act.pos == (
        int(round(LEFT + expected_local[0])),
        int(round(TOP + expected_local[1])),
    )
    assert cfg.actuation.max_speed_px_s == 1500.0
    assert loop.stats.fallback_frames == 1
    assert loop.stats.frames == 1


def test_visible_white_dot_overrides_cursor_fallback() -> None:
    cal = make_calibration()
    act = FakeActuator((300, 200))  # local (200, 150)
    loop = BotLoop(None, act, make_cfg(), cal, kill_switch=lambda: False)
    # Dot is 30 px away from the cursor: still within the 90 px fallback jump.
    frame = arena_frame(player=(230.0, 160.0))
    out = loop.step(CapturedFrame(frame=frame, timestamp=1.0))
    assert out is not None
    assert not out.player_fallback
    assert out.player_pos == pytest.approx([230.0, 160.0], abs=0.7)
    assert loop.stats.fallback_frames == 0


def test_run_respects_max_frames_and_reports_capture_fps() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 330, TOP + 270))
    frames = [
        CapturedFrame(frame=arena_frame(player=(330.0, 270.0)), timestamp=2.0 + i * 0.01)
        for i in range(10)
    ]
    cap = FakeCapture(frames)  # type: ignore[arg-type]
    log = logging.getLogger("iqbot.tests.loop")
    loop = BotLoop(
        cap, act, make_cfg(), cal, kill_switch=lambda: False, log_every_s=0.0, logger_=log
    )
    stats = loop.run(max_frames=3)
    assert stats is loop.stats
    assert stats.frames == 3
    assert cap.grabbed == 3
    assert stats.capture_fps == pytest.approx(100.0)
    assert stats.ended_perf is not None and stats.elapsed_s >= 0.0
    assert len(act.moves) == 3

    # max_frames <= 0 is a no-op.
    again = loop.run(max_frames=0)
    assert again.frames == 3 and cap.grabbed == 3


def test_run_stops_immediately_when_kill_switch_is_down() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 330, TOP + 270))
    cap = FakeCapture([CapturedFrame(frame=arena_frame(), timestamp=1.0)])
    loop = BotLoop(cap, act, make_cfg(), cal, kill_switch=lambda: True, log_every_s=0.0)
    stats = loop.run()
    assert stats.frames == 0
    assert cap.grabbed == 0
    assert act.moves == []
    assert stats.ended_perf is not None


def test_run_checks_kill_switch_again_after_grab() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 330, TOP + 270))
    cap = FakeCapture([CapturedFrame(frame=arena_frame(), timestamp=1.0)] * 3)
    answers = iter([False, True, False, False, False])
    loop = BotLoop(
        cap, act, make_cfg(), cal, kill_switch=lambda: next(answers, False), log_every_s=0.0
    )
    stats = loop.run()
    # Checked once before grabbing and once after: the grabbed frame is dropped.
    assert cap.grabbed == 1
    assert stats.frames == 0
    assert act.moves == []


def test_run_ignores_empty_grabs_and_stops_on_kill_after_processing() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 330, TOP + 270))
    frames: list[CapturedFrame | None] = [
        CapturedFrame(frame=arena_frame(), timestamp=1.0),
        None,
        CapturedFrame(frame=arena_frame(), timestamp=1.01),
    ]
    cap = FakeCapture(frames)
    kill_calls = {"n": 0}

    def kill_switch() -> bool:
        # Return False for 6 checks (2 full frames * 2 checks + 2 for the
        # skipped frame) and then stop; max_frames=2 also bounds the loop.
        kill_calls["n"] += 1
        return kill_calls["n"] > 8

    loop = BotLoop(cap, act, make_cfg(), cal, kill_switch=kill_switch, log_every_s=0.0)
    stats = loop.run(max_frames=2)
    assert stats.frames == 2
    assert stats.skipped_frames == 1
    assert stats.capture_fps == pytest.approx(100.0)
    assert cap.grabbed == 3


def test_approaching_ball_makes_bot_move_cursor_sideways() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 330, TOP + 270))
    cap = DynamicArenaCapture(act, frames=10, vy=500.0, dt=1.0 / 240.0)
    cfg = make_cfg()
    loop = BotLoop(cap, act, cfg, cal, kill_switch=lambda: False, log_every_s=0.0)

    # Track objects are updated in place, so snapshot per-frame state inside
    # the loop instead of re-reading outcomes[0].tracks at the end.
    snapshots: list[dict] = []
    for _ in range(9):
        outcome = loop.step()
        assert outcome is not None
        # The chosen candidate is never in hard collision while an escape exists.
        assert not outcome.plan.hard_collision[outcome.plan.chosen_index]
        track = outcome.tracks[0] if outcome.tracks else None
        snapshots.append(
            {
                "confirmed": None if track is None else bool(track.confirmed),
                "vy": None if track is None else float(track.vy),
                "hard0": bool(outcome.plan.hard_collision[0]),
                "chosen": int(outcome.plan.chosen_index),
            }
        )

    # Frame 1 sees a stationary unconfirmed ball at y=80; frame 2 confirms a
    # ~500 px/s downward velocity toward the player at x=330.
    assert snapshots[0]["confirmed"] is False
    assert snapshots[1]["confirmed"] is True
    assert snapshots[1]["vy"] == pytest.approx(480.0, abs=16.0)  # one 1/240 s step
    assert snapshots[1]["hard0"] is True
    assert snapshots[1]["chosen"] != 0
    assert any(snap["chosen"] != 0 for snap in snapshots[1:])
    # The cursor (and thus the white player dot) actually dodged sideways:
    # 7 threat frames at 1/240 s with the 650 px/s cap gives at most ~19 px,
    # so require a clear fraction of that (and that it is genuine motion).
    final_local_x = act.pos[0] - LEFT
    assert abs(final_local_x - 330.0) > 12.0
    assert loop.stats.frames == 9
    assert loop.stats.fallback_frames == 0


def test_humanized_loop_is_reproducible_with_seed_and_moves_slightly() -> None:
    cal = make_calibration()
    log = logging.getLogger("iqbot.tests.humanized")

    def run_once(seed: int):
        act = FakeActuator((LEFT + 330, TOP + 270))
        frames = [CapturedFrame(frame=arena_frame(), timestamp=3.0 + i / 240.0) for i in range(30)]
        cap = FakeCapture(frames)  # type: ignore[arg-type]
        loop = BotLoop(
            cap,
            act,
            make_cfg(humanize=True),
            cal,
            kill_switch=lambda: False,
            humanizer_seed=seed,
            log_every_s=0.0,
            logger_=log,
        )
        targets = []
        for _ in range(30):
            out = loop.step()
            assert out is not None
            targets.append(out.commanded_local_target.copy())
        return act.moves, targets

    moves_a, targets_a = run_once(2024)
    moves_b, targets_b = run_once(2024)
    assert moves_a == moves_b
    for ta, tb in zip(targets_a, targets_b, strict=True):
        np.testing.assert_array_equal(ta, tb)
    # Humanisation is actually applied: commanded targets jitter around the
    # plan target (center) by a small amount rather than staying exact.
    deviations = np.array([t - np.array([330.0, 270.0]) for t in targets_a])
    assert np.abs(deviations).max() > 0.05
    assert np.abs(deviations).max() < 8.0

    moves_c, targets_c = run_once(99)
    assert moves_c != moves_a
    assert any(not np.array_equal(a, c) for a, c in zip(targets_a, targets_c, strict=True))


# --------------------------------------------------------------------- ranked half field
def make_half_cfg(mode: str = "right_half", *, humanize: bool = False) -> BotConfig:
    cfg = BotConfig()
    cfg.playfield.mode = mode
    cfg.humanize.enabled = humanize
    return cfg


def test_right_half_loop_uses_right_half_player_and_center() -> None:
    cal = make_calibration()  # 660x540 at scale 1: own half is frame x=330..660
    act = FakeActuator((LEFT + 495, TOP + 270))  # own-half centre
    loop = BotLoop(None, act, make_half_cfg(), cal, kill_switch=lambda: False)
    assert loop.playfield.mode == "right_half"
    assert loop._player_bounds == (330, 0, 660, 540)
    assert loop.planner.width == pytest.approx(330.0)
    assert loop.planner.x0 == pytest.approx(330.0)
    assert (loop.planner.x1, loop.planner.y0, loop.planner.y1) == (660.0, 0.0, 540.0)

    # Opponent's white dot in the left half plus our dot in the right half.
    frame = arena_frame(player=None)
    cv2.circle(frame, (150, 270), 6, (255, 255, 255), -1)
    cv2.circle(frame, (495, 270), 6, (255, 255, 255), -1)
    out = loop.step(CapturedFrame(frame=frame, timestamp=10.0))
    assert out is not None
    assert not out.player_fallback
    assert out.player_pos == pytest.approx([495.0, 270.0], abs=0.7)
    # No threats: stay at the own-half centre, not the frame centre (330,270).
    assert out.plan.chosen_index == 0
    assert out.plan.target == pytest.approx([495.0, 270.0], abs=0.7)
    assert out.commanded_local_target == pytest.approx([495.0, 270.0], abs=0.7)
    assert act.pos == (LEFT + 495, TOP + 270)


def test_right_half_loop_ignores_opponent_dot_near_midline_when_occluded() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 340, TOP + 270))  # our cursor near the midline
    loop = BotLoop(None, act, make_half_cfg(), cal, kill_switch=lambda: False)
    # Our white dot is missing (cursor-occluded); the opponent's white dot is
    # at (320,270), only 20 px from our cursor, in the left half.
    frame = arena_frame(player=None)
    cv2.circle(frame, (320, 270), 6, (255, 255, 255), -1)
    out = loop.step(CapturedFrame(frame=frame, timestamp=10.0))
    assert out is not None
    assert out.player_fallback
    assert out.detections.player is not None and out.detections.player.fallback
    # Fallback is our clamped cursor, never the opponent's dot at x=320.
    assert out.player_pos == pytest.approx([340.0, 270.0])
    # Plan cannot leave the own half: all candidates stay right of the midline.
    assert (out.plan.candidates[:, 0] >= 342.0 - 1e-9).all()
    assert out.commanded_local_target[0] >= 336.0


def test_right_half_loop_clamps_cursor_to_own_half_player_box() -> None:
    cal = make_calibration()
    # Cursor started in the left half (e.g. before the match started).  Only
    # own-logical x in [6, 324] is playable, i.e. frame-local x in [336, 654].
    act = FakeActuator((LEFT + 100, TOP + 270))
    loop = BotLoop(None, act, make_half_cfg(), cal, kill_switch=lambda: False)
    frame = arena_frame(player=(336.0, 270.0))  # own dot clamped at the midline
    out = loop.step(CapturedFrame(frame=frame, timestamp=10.0))
    assert out is not None
    assert out.player_pos == pytest.approx([336.0, 270.0], abs=0.7)
    assert out.commanded_local_target[0] >= 336.0
    # The servo starts from the clamped pointer position, so the very first
    # commanded screen position is already inside the own half, not x=110.
    assert act.moves[0][0] >= LEFT + 336.0
    assert act.moves[0][0] <= LEFT + 654.0 + 0.5
    assert loop._last_cursor_local[0] >= 336.0

    # An out-of-bounds cursor at the far right is clamped to x=654 in y too.
    act2 = FakeActuator((LEFT + 900, TOP - 100))
    loop2 = BotLoop(None, act2, make_half_cfg(), cal, kill_switch=lambda: False)
    frame2 = arena_frame(player=(654.0, 0.0))
    out2 = loop2.step(CapturedFrame(frame=frame2, timestamp=10.0))
    assert out2 is not None
    local = (out2.next_cursor_screen[0] - LEFT, out2.next_cursor_screen[1] - TOP)
    assert 336.0 <= local[0] <= 654.0
    assert 0.0 <= local[1] <= 539.0


def test_left_half_loop_uses_left_half_and_clamps_cursor() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 500, TOP + 270))  # starts in the other half
    loop = BotLoop(None, act, make_half_cfg("left_half"), cal, kill_switch=lambda: False)
    assert loop.playfield.mode == "left_half"
    assert loop._player_bounds == (0, 0, 330, 540)
    assert (loop.planner.x0, loop.planner.x1) == (0.0, 330.0)
    frame = arena_frame(player=None)
    cv2.circle(frame, (324, 270), 6, (255, 255, 255), -1)  # our clamped dot
    cv2.circle(frame, (500, 270), 6, (255, 255, 255), -1)  # opponent dot
    out = loop.step(CapturedFrame(frame=frame, timestamp=10.0))
    assert out is not None
    assert not out.player_fallback
    assert out.player_pos == pytest.approx([324.0, 270.0], abs=0.7)
    assert loop._last_cursor_local[0] <= 324.0
    assert 6.0 <= loop._last_cursor_local[0] <= 324.0
    assert out.plan.target[0] < 324.0  # pulled inward toward left-half centre 165
    assert out.plan.target[1] == pytest.approx(270.0, abs=60.0)


def test_half_field_loop_sets_padded_hazard_bounds() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 495, TOP + 270))
    loop = BotLoop(None, act, make_half_cfg("right_half"), cal, kill_switch=lambda: False)
    assert loop._hazard_bounds == (278, 0, 660, 540)
    loop_full = BotLoop(None, act, make_cfg(), cal, kill_switch=lambda: False)
    assert loop_full._hazard_bounds is None


def test_loop_pause_mode_toggle_and_replay_save_hotkeys(tmp_path) -> None:
    from iqbot.replay import ReplayRecorder, load_replay

    cal = make_calibration()
    act = FakeActuator((LEFT + 495, TOP + 270))
    frames = [
        CapturedFrame(frame=arena_frame(player=(495.0, 270.0)), timestamp=1.0 + i * 0.01)
        for i in range(6)
    ]
    cap = FakeCapture(frames)  # type: ignore[arg-type]
    pause_seq = iter([True, False, True, False])
    mode_seq = iter([False, False, True, False])
    save_seq = iter([False, False, False, True, False])
    replay_out = tmp_path / "out.replay.json"
    cfg = make_half_cfg("right_half")
    geo = resolve_geometry(WIDTH, HEIGHT, cfg.geometry)
    from iqbot.playfield import resolve_playfield

    pf = resolve_playfield(cfg.playfield, geo)
    rec = ReplayRecorder(WIDTH, HEIGHT, pf, geo, max_frames=50)
    loop = BotLoop(
        cap,
        act,
        cfg,
        cal,
        kill_switch=lambda: False,
        pause_switch=lambda: next(pause_seq, False),
        mode_switch=lambda: next(mode_seq, False),
        save_replay_switch=lambda: next(save_seq, False),
        recorder=rec,
        replay_path=replay_out,
        log_every_s=0.0,
    )
    stats = loop.run(max_frames=3)
    assert stats.frames == 3
    assert loop.paused is False
    # F7 toggled right_half -> full.
    assert loop.playfield.mode == "full"
    assert loop._player_bounds is None
    assert loop._hazard_bounds is None
    # Replay was saved on exit (and F10 didn't fail when empty).
    assert replay_out.is_file()
    data = load_replay(replay_out)
    assert len(data["frames"]) == 3


def test_subpixel_cursor_accumulator_reaches_target_at_240fps() -> None:
    cal = make_calibration()
    # Start 20 px left of arena center (outside the 12 px calm deadband); at
    # 240 FPS each damped step near the target is < 0.5 px, which would stall
    # without the sub-pixel accumulator.
    act = FakeActuator((LEFT + 310, TOP + 270))
    loop = BotLoop(None, act, make_cfg(humanize=False), cal, kill_switch=lambda: False)
    for i in range(180):
        px = float(act.pos[0] - LEFT)
        py = float(act.pos[1] - TOP)
        frame = arena_frame(player=(px, py))
        loop.step(CapturedFrame(frame=frame, timestamp=1.0 + i / 240.0))
    assert act.pos[0] - LEFT == pytest.approx(330, abs=1)
    assert act.pos[1] - TOP == pytest.approx(270, abs=1)


def test_humanized_loop_survives_dense_multi_ball_wave() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 330, TOP + 270))
    cfg = make_cfg(humanize=True)
    loop = BotLoop(None, act, cfg, cal, kill_switch=lambda: False, humanizer_seed=123)

    # Four incoming balls crossing near the center at staggered times.
    balls_spec = [
        (330.0, 80.0, 0.0, 420.0),
        (120.0, 270.0, 440.0, 0.0),
        (540.0, 260.0, -410.0, 20.0),
        (310.0, 470.0, 15.0, -390.0),
    ]
    dt = 1.0 / 120.0
    physical_hits = 0
    for i in range(100):
        t = i * dt
        px = float(np.clip(act.pos[0] - LEFT, 0, WIDTH - 1))
        py = float(np.clip(act.pos[1] - TOP, 0, HEIGHT - 1))
        ball_xy = []
        for bx0, by0, vx, vy in balls_spec:
            bx = bx0 + vx * t
            by = by0 + vy * t
            if 0.0 <= bx <= WIDTH and 0.0 <= by <= HEIGHT:
                ball_xy.append((bx, by))
                if i >= 2 and np.hypot(px - bx, py - by) < 18.0:
                    physical_hits += 1
        frame = arena_frame(ball_xy, player=(px, py))
        loop.step(CapturedFrame(frame=frame, timestamp=2.0 + t))

    assert physical_hits == 0
    assert loop.stats.frames == 100


def test_large_external_cursor_jump_resets_stale_target_and_velocity() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 330, TOP + 270))
    loop = BotLoop(None, act, make_cfg(humanize=True), cal, kill_switch=lambda: False)
    loop.step(CapturedFrame(frame=arena_frame(player=(330.0, 270.0)), timestamp=1.0))
    loop._prev_target = np.array([450.0, 270.0])
    loop._prev_direction = np.array([1.0, 0.0])
    loop.humanizer._velocity[:] = [300.0, -150.0]

    # Simulate the user moving the mouse 120 px away externally.
    act.pos = (LEFT + 210, TOP + 270)
    loop.step(CapturedFrame(frame=arena_frame(player=(210.0, 270.0)), timestamp=1.02))
    assert np.linalg.norm(loop._cursor_float_local - np.array([210.0, 270.0])) < 30.0
    # Previous stale target at x=450 was cleared before planning.
    assert loop._prev_target is not None and loop._prev_target[0] < 400.0


def test_async_sendinput_lag_does_not_reset_velocity_or_target() -> None:
    cal = make_calibration()

    class LaggyActuator(FakeActuator):
        def position(self) -> tuple[int, int]:
            # OS cursor still lags behind commanded pixel by 25 px.
            return (self.pos[0] - 25, self.pos[1])

    act = LaggyActuator((LEFT + 330, TOP + 270))
    loop = BotLoop(None, act, make_cfg(humanize=True), cal, kill_switch=lambda: False)
    loop.step(CapturedFrame(frame=arena_frame(player=(330.0, 270.0)), timestamp=1.0))
    loop._last_commanded_screen = (LEFT + 330, TOP + 270)
    loop._last_sent_screen = (LEFT + 355, TOP + 270)
    loop.humanizer._velocity[:] = [200.0, 0.0]
    # Laggy cursor reads (330, 270), matching _last_commanded_screen even though
    # _last_sent_screen was 25 px ahead -> must NOT zero velocity.
    loop.step(CapturedFrame(frame=arena_frame(player=(330.0, 270.0)), timestamp=1.01))
    assert abs(loop.humanizer._velocity[0]) > 50.0


def test_custom_sensitivity_closed_loop_relative_mode_and_gain_calibration() -> None:
    cal = make_calibration()

    class PointerLockActuator:
        def __init__(self, dot_local: tuple[float, float], true_gain: float) -> None:
            self.dot = np.array(dot_local, dtype=np.float64)
            self.true_gain = float(true_gain)
            self.rel_calls = 0

        def position(self) -> tuple[int, int]:
            # Browser pointer lock freezes OS cursor at screen center.
            return (LEFT + 330, TOP + 270)

        def move_to_screen(self, x: float, y: float) -> tuple[int, int]:
            raise AssertionError("custom sensitivity mode should use move_relative")

        def move_relative(self, dx: float, dy: float) -> tuple[int, int]:
            self.rel_calls += 1
            self.dot[0] = float(np.clip(self.dot[0] + dx * self.true_gain, 0.0, WIDTH - 1))
            self.dot[1] = float(np.clip(self.dot[1] + dy * self.true_gain, 0.0, HEIGHT - 1))
            return (LEFT + 330, TOP + 270)

    cfg = make_cfg(humanize=False)
    cfg.actuation.in_game_sensitivity = 0.5
    # Start off-center; true gain is 0.65 (slightly off from configured 0.5).
    act = PointerLockActuator((170.0, 270.0), true_gain=0.65)
    loop = BotLoop(None, act, cfg, cal, kill_switch=lambda: False)
    assert loop._custom_sensitivity is True
    for i in range(80):
        frame = arena_frame(player=(float(act.dot[0]), float(act.dot[1])))
        loop.step(CapturedFrame(frame=frame, timestamp=1.0 + i / 60.0))
    assert act.rel_calls > 10
    # Simulated dot moved cleanly to arena center (330, 270) despite frozen OS cursor.
    assert act.dot[0] == pytest.approx(330.0, abs=4.0)
    # Online gain estimator adapted upward toward the true gain 0.65.
    assert loop._effective_gain > 0.52


def test_unresponsive_cursor_logs_sensitivity_warning(caplog) -> None:
    cal = make_calibration()

    class FrozenActuator(FakeActuator):
        def move_to_screen(self, x: float, y: float) -> tuple[int, int]:
            # Pointer lock / blocked input: OS cursor never leaves its spot.
            return self.pos

    act = FrozenActuator((LEFT + 200, TOP + 270))
    log = logging.getLogger("iqbot.tests.frozen")
    loop = BotLoop(None, act, make_cfg(humanize=False), cal, kill_switch=lambda: False, logger_=log)
    with caplog.at_level(logging.WARNING, logger="iqbot.tests.frozen"):
        for i in range(32):
            loop.step(
                CapturedFrame(frame=arena_frame(player=(200.0, 270.0)), timestamp=1.0 + i / 60.0)
            )
    assert any("sensitivity" in rec.message.lower() for rec in caplog.records)


def test_anti_sabotage_holds_line_and_survives_external_yanks() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 330, TOP + 270))
    cfg = make_cfg(humanize=True)
    loop = BotLoop(None, act, cfg, cal, kill_switch=lambda: False, humanizer_seed=77)
    dt = 1.0 / 120.0

    # Two balls converging on center.
    balls_spec = [
        (330.0, 110.0, 0.0, 420.0),
        (160.0, 270.0, 410.0, 0.0),
    ]
    physical_hits = 0
    for i in range(90):
        t = i * dt
        # Repeatedly yank the real cursor 50 px toward center (into danger!)
        # simulating a user trying to make the bot lose.
        if i in (15, 25, 35, 45):
            act.pos = (LEFT + 330, TOP + 270)
        px = float(np.clip(act.pos[0] - LEFT, 0, WIDTH - 1))
        py = float(np.clip(act.pos[1] - TOP, 0, HEIGHT - 1))
        ball_xy = []
        for bx0, by0, vx, vy in balls_spec:
            bx = bx0 + vx * t
            by = by0 + vy * t
            if 0.0 <= bx <= WIDTH and 0.0 <= by <= HEIGHT:
                ball_xy.append((bx, by))
                if i >= 2 and i not in (15, 25, 35, 45) and np.hypot(px - bx, py - by) < 18.0:
                    physical_hits += 1
        frame = arena_frame(ball_xy, player=(px, py))
        loop.step(CapturedFrame(frame=frame, timestamp=2.0 + t))
        if i in (15, 25, 35, 45):
            assert loop._urgency >= 0.95
    assert physical_hits == 0


def test_dense_hard_mode_wave_survives_with_smooth_motion() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 330, TOP + 270))
    cfg = make_cfg(humanize=True)
    loop = BotLoop(None, act, cfg, cal, kill_switch=lambda: False, humanizer_seed=2026)
    dt = 1.0 / 120.0

    balls_spec = [
        (330.0, 60.0, 0.0, 520.0),
        (80.0, 270.0, 540.0, 0.0),
        (580.0, 250.0, -510.0, 40.0),
        (300.0, 500.0, 30.0, -490.0),
        (120.0, 90.0, 390.0, 330.0),
        (540.0, 100.0, -370.0, 310.0),
        (130.0, 460.0, 360.0, -320.0),
        (530.0, 460.0, -350.0, -300.0),
        (220.0, 50.0, 180.0, 470.0),
        (440.0, 510.0, -170.0, -460.0),
    ]
    physical_hits = 0
    step_sizes: list[float] = []
    prev_pos = np.array([330.0, 270.0])
    for i in range(150):
        t = i * dt
        px = float(np.clip(act.pos[0] - LEFT, 0, WIDTH - 1))
        py = float(np.clip(act.pos[1] - TOP, 0, HEIGHT - 1))
        ball_xy = []
        for bx0, by0, vx, vy in balls_spec:
            bx = bx0 + vx * t
            by = by0 + vy * t
            if 0.0 <= bx <= WIDTH and 0.0 <= by <= HEIGHT:
                ball_xy.append((bx, by))
                if i >= 2 and np.hypot(px - bx, py - by) < 18.0:
                    physical_hits += 1
        frame = arena_frame(ball_xy, player=(px, py))
        loop.step(CapturedFrame(frame=frame, timestamp=3.0 + t))
        cur_pos = np.array([act.pos[0] - LEFT, act.pos[1] - TOP], dtype=np.float64)
        step_sizes.append(float(np.linalg.norm(cur_pos - prev_pos)))
        prev_pos = cur_pos

    assert physical_hits == 0
    # Smooth capped step sizes (never teleporting across the screen).
    assert max(step_sizes) < 20.0


def test_ranked_right_half_dense_wave_zero_deaths() -> None:
    cal = make_calibration()
    act = FakeActuator((LEFT + 495, TOP + 270))
    cfg = make_half_cfg("right_half", humanize=True)
    loop = BotLoop(None, act, cfg, cal, kill_switch=lambda: False, humanizer_seed=999)
    dt = 1.0 / 120.0

    # Dense ranked right-half wave with wall bounces and giant balls.
    balls_spec = [
        [340.0, 120.0, 420.0, 210.0, 12.0],
        [350.0, 270.0, 520.0, 10.0, 12.0],
        [345.0, 410.0, 460.0, -240.0, 20.0],
        [495.0, 30.0, -40.0, 510.0, 12.0],
        [520.0, 510.0, -60.0, -490.0, 12.0],
        [630.0, 200.0, -390.0, 220.0, 12.0],
        [610.0, 370.0, -410.0, -180.0, 20.0],
        [430.0, 40.0, 210.0, 460.0, 12.0],
        [450.0, 500.0, 180.0, -470.0, 12.0],
        [380.0, 200.0, 360.0, 150.0, 12.0],
        [580.0, 110.0, -280.0, 380.0, 12.0],
        [560.0, 440.0, -250.0, -360.0, 12.0],
        [310.0, 250.0, 490.0, 60.0, 12.0],
        [300.0, 310.0, 470.0, -80.0, 12.0],
    ]
    physical_hits = 0
    prev_frame: CapturedFrame | None = None
    for i in range(150):
        t = i * dt
        px = float(np.clip(act.pos[0] - LEFT, 336.0, 654.0))
        py = float(np.clip(act.pos[1] - TOP, 0.0, HEIGHT - 1.0))
        ball_xy = []
        for b in balls_spec:
            b[0] += b[2] * dt
            b[1] += b[3] * dt
            r = b[4]
            if b[0] > WIDTH - r and b[2] > 0.0:
                b[0] = 2.0 * (WIDTH - r) - b[0]
                b[2] = -b[2]
            if 278.0 <= b[0] <= WIDTH + 52.0 and -52.0 <= b[1] <= HEIGHT + 52.0:
                ball_xy.append((b[0], b[1], r))
                if i >= 2 and np.hypot(px - b[0], py - b[1]) < 6.0 + r:
                    physical_hits += 1
        frame = np.full((HEIGHT, WIDTH, 3), BG_BGR, dtype=np.uint8)
        for bx, by, br in ball_xy:
            cv2.circle(frame, (int(round(bx)), int(round(by))), int(round(br)), RED_BGR, -1)
        cv2.circle(frame, (int(round(px)), int(round(py))), 6, (255, 255, 255), -1)
        cur_frame = CapturedFrame(frame=frame, timestamp=4.0 + t)
        # 1-frame capture latency.
        if prev_frame is not None:
            loop.step(prev_frame)
        prev_frame = cur_frame

    assert physical_hits == 0
