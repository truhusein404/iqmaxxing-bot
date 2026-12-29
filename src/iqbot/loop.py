"""The real-time sense -> track -> predict -> plan -> actuate loop."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .actuation import (
    ActuationError,
    CursorActuator,
    CursorPacer,
    Humanizer,
    Win32Actuator,
    damped_step,
)
from .capture import CaptureBackend, CapturedFrame, CaptureError
from .config import BotConfig
from .geometry import ArenaCalibration, ArenaGeometry, resolve_geometry
from .planner import Plan, Planner
from .playfield import Playfield, resolve_playfield
from .prediction import BallPredictor, Prediction
from .replay import ReplayRecorder, default_replay_path
from .tracking import BallTracker, Track
from .vision import FrameDetections, PlayerObservation, extract_frame
from .winapi import is_escape_down

logger = logging.getLogger(__name__)


class BotError(RuntimeError):
    """Fatal runtime problem (bad frame size, actuation/capture failure)."""


@dataclass
class LoopStats:
    frames: int = 0
    skipped_frames: int = 0
    fallback_frames: int = 0
    hazards: int = 0
    balls: int = 0
    plan_score: float = 0.0
    last_target: tuple[float, float] | None = None
    first_timestamp: float | None = None
    last_timestamp: float | None = None
    last_dt_s: float = 0.0
    stage_last: dict[str, float] = field(default_factory=dict)
    stage_sum: dict[str, float] = field(default_factory=dict)
    started_perf: float = field(default_factory=time.perf_counter)
    ended_perf: float | None = None

    def record(
        self,
        timestamp: float,
        dt: float | None,
        timings_ms: dict[str, float],
        hazards: int,
        balls: int,
        fallback: bool,
        plan_score: float,
        target: np.ndarray,
    ) -> None:
        self.frames += 1
        if self.first_timestamp is None:
            self.first_timestamp = timestamp
        self.last_timestamp = timestamp
        self.last_dt_s = float(dt) if dt is not None and dt > 0.0 else 0.0
        self.hazards = hazards
        self.balls = balls
        self.fallback_frames += int(bool(fallback))
        self.plan_score = float(plan_score)
        self.last_target = (float(target[0]), float(target[1]))
        for name, value in timings_ms.items():
            self.stage_last[name] = float(value)
            self.stage_sum[name] = self.stage_sum.get(name, 0.0) + float(value)
        self.ended_perf = time.perf_counter()

    @property
    def elapsed_s(self) -> float:
        end = self.ended_perf if self.ended_perf is not None else time.perf_counter()
        return max(0.0, end - self.started_perf)

    @property
    def capture_fps(self) -> float:
        if (
            self.frames >= 2
            and self.first_timestamp is not None
            and self.last_timestamp is not None
            and self.last_timestamp > self.first_timestamp
        ):
            return (self.frames - 1) / (self.last_timestamp - self.first_timestamp)
        return 0.0

    @property
    def wall_fps(self) -> float:
        elapsed = self.elapsed_s
        return self.frames / elapsed if elapsed > 0 else 0.0

    def average_ms(self, stage: str) -> float:
        return self.stage_sum.get(stage, 0.0) / max(1, self.frames)

    def summary_line(self) -> str:
        target = (
            f"({self.last_target[0]:.1f},{self.last_target[1]:.1f})"
            if self.last_target is not None
            else "n/a"
        )
        return (
            f"frames={self.frames} fps={self.capture_fps:.1f} balls={self.balls} "
            f"dt={self.last_dt_s * 1000.0:.2f}ms "
            f"avg_ms[total={self.average_ms('total_ms'):.2f} "
            f"vision={self.average_ms('vision_ms'):.2f} "
            f"track={self.average_ms('tracking_ms'):.2f} "
            f"predict={self.average_ms('prediction_ms'):.2f} "
            f"plan={self.average_ms('planning_ms'):.2f} "
            f"act={self.average_ms('actuation_ms'):.2f} "
            f"capture={self.average_ms('capture_ms'):.2f}] "
            f"target={target} score={self.plan_score:.2f} "
            f"fallbacks={self.fallback_frames}/{self.frames}"
        )


@dataclass
class StepOutcome:
    plan: Plan
    prediction: Prediction
    tracks: list[Track]
    detections: FrameDetections
    player_pos: np.ndarray
    player_radius: float
    player_fallback: bool
    commanded_local_target: np.ndarray  # planner target after humanisation
    next_cursor_screen: tuple[int, int]
    dt_s: float | None
    timings_ms: dict[str, float]


class BotLoop:
    def __init__(
        self,
        capture: CaptureBackend | None,
        actuator: CursorActuator,
        config: BotConfig,
        calibration: ArenaCalibration,
        *,
        kill_switch: Callable[[], bool] = is_escape_down,
        pause_switch: Callable[[], bool] | None = None,
        mode_switch: Callable[[], bool] | None = None,
        save_replay_switch: Callable[[], bool] | None = None,
        recorder: ReplayRecorder | None = None,
        replay_path: str | Path | None = None,
        geometry: ArenaGeometry | None = None,
        humanizer_seed: int | None = None,
        log_every_s: float = 2.0,
        logger_: logging.Logger | None = None,
        enable_pacer: bool | None = None,
    ) -> None:
        self.capture = capture
        self.actuator = actuator
        self.config = config
        self.calibration = calibration
        self.rect = calibration.rect
        self.geometry = geometry or resolve_geometry(
            self.rect.width, self.rect.height, config.geometry
        )
        self.kill_switch = kill_switch
        self.pause_switch = pause_switch
        self.mode_switch = mode_switch
        self.save_replay_switch = save_replay_switch
        self.recorder = recorder
        self.replay_path = Path(replay_path) if replay_path is not None else None
        self.log_every_s = float(log_every_s)
        self.log = logger_ or logger

        self.width = self.geometry.frame_width
        self.height = self.geometry.frame_height
        if self.width != self.rect.width or self.height != self.rect.height:
            raise ValueError("Geometry dimensions must match the calibrated arena")

        self.playfield = resolve_playfield(config.playfield, self.geometry)
        # In half-field play (ranked 1v1) the opponent's white dot is rendered
        # in the other half; only search for our own dot inside the active one.
        # Hazard search is padded by despawn_margin so approaching balls near
        # the midline are still seen early while distant opponent balls are skipped.
        self._player_bounds = (
            self.playfield.int_bounds(self.width, self.height) if self.playfield.is_half else None
        )
        self._hazard_bounds = (
            self.playfield.hazard_int_bounds(self.width, self.height)
            if self.playfield.is_half
            else None
        )
        self.tracker = BallTracker(
            config.tracking,
            scale=self.geometry.scale,
            bounce_bounds=self._tracker_bounce_bounds(),
        )
        self.predictor = BallPredictor(config.prediction)
        self.planner = Planner(
            config.planner,
            self.geometry,
            config.tracking.uncertain_margin_px,
            config.actuation,
            playfield=self.playfield,
        )
        self.humanizer = Humanizer(config.humanize, seed=humanizer_seed)
        self.stats = LoopStats()
        self.paused = False

        self._prev_frame_ts: float | None = None
        self._prev_direction: np.ndarray | None = None
        self._prev_target: np.ndarray | None = None
        self._urgency: float = 0.0
        self._last_player_radius = float(self.geometry.player_radius)

        cursor = self.actuator.position()
        self._last_cursor_local = self._clamp_local(self._screen_to_local(cursor))
        self._cursor_float_local = self._last_cursor_local.copy()
        self._last_sent_screen: tuple[int, int] | None = None
        self._last_commanded_screen: tuple[int, int] | None = None

        # Custom sensitivity (closed-loop relative mode for pointer lock / != 1.0).
        sens = float(config.actuation.in_game_sensitivity)
        self._custom_sensitivity = abs(sens - 1.0) > 1e-6
        self._nominal_sensitivity = sens
        self._effective_gain = sens
        self._rel_rem = np.zeros((2,), dtype=np.float64)
        self._sent_mouse_accum = np.zeros((2,), dtype=np.float64)
        self._prev_obs_player: np.ndarray | None = None
        self._missed_player_frames = 0

        # Background 240 Hz cursor pacer state.
        if enable_pacer is None:
            self._use_pacer = isinstance(actuator, Win32Actuator) and config.actuation.smooth_hz > 0
        else:
            self._use_pacer = bool(enable_pacer) and config.actuation.smooth_hz > 0
        self._motion_lock = threading.Lock()
        self._pacer_running = False
        self._pacer_goal: tuple[np.ndarray, float, float, float] | None = None

        # Runtime warning if cursor/player stops responding (e.g. pointer lock at sens != 1).
        self._unresponsive_frames = 0
        self._last_unresponsive_warn = 0.0
        self._prev_check_screen: tuple[int, int] | None = None
        self._prev_check_player: np.ndarray | None = None
        self._has_active_hazards = False

    # ------------------------------------------------------------------ mode helpers
    def _tracker_bounce_bounds(
        self,
    ) -> tuple[float | None, float | None, float | None, float | None] | None:
        if self.playfield.is_half:
            return (None, float(self.playfield.x1), None, None)
        if self.config.prediction.bounce_mode == "bounce":
            return (0.0, float(self.width), 0.0, float(self.height))
        return None

    def _reset_runtime_state(self) -> None:
        with self._motion_lock:
            self.tracker = BallTracker(
                self.config.tracking,
                scale=self.geometry.scale,
                bounce_bounds=self._tracker_bounce_bounds(),
            )
            self.humanizer.reset()
            self._prev_direction = None
            self._prev_target = None
            self._prev_frame_ts = None
            self._urgency = 0.0
            self._last_sent_screen = None
            self._last_commanded_screen = None
            self._pacer_goal = None
            self._rel_rem[:] = 0.0
            self._sent_mouse_accum[:] = 0.0
            self._prev_obs_player = None
            self._missed_player_frames = 0
            self._unresponsive_frames = 0
            self._prev_check_screen = None
            self._prev_check_player = None
            self._has_active_hazards = False

    def _send_local_step(self, prev_local: np.ndarray, next_local: np.ndarray) -> tuple[int, int]:
        """Dispatch one local cursor step (absolute 1:1 or closed-loop relative)."""

        if self._custom_sensitivity and hasattr(self.actuator, "move_relative"):
            dot_step = next_local - prev_local
            gain = max(0.05, float(self._effective_gain))
            mouse_f = dot_step / gain + self._rel_rem
            ix = round(float(mouse_f[0]))
            iy = round(float(mouse_f[1]))
            self._rel_rem[0] = float(mouse_f[0]) - ix
            self._rel_rem[1] = float(mouse_f[1]) - iy
            self._sent_mouse_accum[0] += ix
            self._sent_mouse_accum[1] += iy
            actual = self.actuator.move_relative(ix, iy)  # type: ignore[attr-defined]
            self._last_sent_screen = actual
            self._last_cursor_local = next_local.copy()
            return actual

        target_screen = (
            self.rect.left + float(next_local[0]),
            self.rect.top + float(next_local[1]),
        )
        self._last_commanded_screen = (round(target_screen[0]), round(target_screen[1]))
        actual_screen = self.actuator.move_to_screen(*target_screen)
        self._last_sent_screen = actual_screen
        self._last_cursor_local = self._clamp_local(self._screen_to_local(actual_screen))
        return actual_screen

    def _pacer_tick(self, dt: float) -> None:
        """Advance the cursor smoothly between vision frames on the pacer thread."""

        with self._motion_lock:
            goal = self._pacer_goal
            if goal is None:
                return
            desired_local, speed, response, urgency = goal
            prev_local = self._cursor_float_local.copy()
            if self.config.humanize.enabled:
                next_local = self._clamp_local(
                    self.humanizer.step_cursor(
                        prev_local, desired_local, dt, speed, response, urgency=urgency
                    )
                )
            else:
                next_local = self._clamp_local(
                    damped_step(prev_local, desired_local, dt, speed, response)
                )
            self._cursor_float_local = next_local.copy()

            if not self._custom_sensitivity:
                tx = round(self.rect.left + float(next_local[0]))
                ty = round(self.rect.top + float(next_local[1]))
                if (tx, ty) == self._last_commanded_screen:
                    if not self._has_active_hazards:
                        return
                    cur = self.actuator.position()
                    if math.hypot(cur[0] - tx, cur[1] - ty) <= 1.5:
                        return
            self._send_local_step(prev_local, next_local)

    def _compute_urgency(
        self,
        plan: Plan,
        prediction: Prediction,
        has_static: bool,
        dt: float,
    ) -> float:
        if prediction.n_balls == 0 and not has_static:
            raw = 0.0
        else:
            chosen = plan.chosen_index
            scale = float(self.geometry.scale)
            min_clr = min(float(plan.min_clearance[chosen]), float(plan.min_clearance[0]))
            in_danger = bool(plan.hard_collision[chosen]) or bool(plan.hard_collision[0])
            hi = 95.0 * scale
            lo = 35.0 * scale
            if in_danger or min_clr <= lo:
                raw = 1.0
            elif min_clr >= hi:
                raw = 0.0
            else:
                raw = (hi - min_clr) / max(hi - lo, 1e-6)
        decayed = self._urgency * math.exp(-max(0.0, float(dt)) / 0.35)
        self._urgency = max(raw, decayed)
        return self._urgency

    def set_playfield_mode(self, mode: str) -> Playfield:
        """Switch the active playfield at runtime and reset tracking state."""

        self.config.playfield.mode = mode
        self.playfield = resolve_playfield(self.config.playfield, self.geometry)
        self._player_bounds = (
            self.playfield.int_bounds(self.width, self.height) if self.playfield.is_half else None
        )
        self._hazard_bounds = (
            self.playfield.hazard_int_bounds(self.width, self.height)
            if self.playfield.is_half
            else None
        )
        self.planner = Planner(
            self.config.planner,
            self.geometry,
            self.config.tracking.uncertain_margin_px,
            self.config.actuation,
            playfield=self.playfield,
        )
        self._reset_runtime_state()
        self._last_cursor_local = self._clamp_local(self._last_cursor_local)
        self._cursor_float_local = self._last_cursor_local.copy()
        self.log.info(
            "Switched playfield to %s (active x=%.1f..%.1f)",
            self.playfield.mode,
            self.playfield.x0,
            self.playfield.x1,
        )
        return self.playfield

    def cycle_playfield_mode(self) -> Playfield:
        """Toggle between half-field and full-arena modes."""

        next_mode = "full" if self.playfield.is_half else "right_half"
        return self.set_playfield_mode(next_mode)

    def save_replay(self, path: str | Path | None = None) -> Path | None:
        """Save the rolling replay buffer if non-empty."""

        if self.recorder is None or len(self.recorder) == 0:
            return None
        target = Path(path) if path is not None else (self.replay_path or default_replay_path())
        saved = self.recorder.save(target)
        self.log.info("Saved replay (%d frames) to %s", len(self.recorder), saved)
        return saved

    # ------------------------------------------------------------------ helpers
    def _screen_to_local(self, screen_pos: tuple[int, int]) -> np.ndarray:
        return np.array(
            [
                float(screen_pos[0] - self.rect.left),
                float(screen_pos[1] - self.rect.top),
            ],
            dtype=np.float64,
        )

    def _clamp_local(self, local: np.ndarray) -> np.ndarray:
        x, y = self.playfield.clamp_cursor(float(local[0]), float(local[1]))
        return np.array([x, y], dtype=np.float64)

    def _fallback_local(self) -> tuple[float, float]:
        return (float(self._last_cursor_local[0]), float(self._last_cursor_local[1]))

    def _check_frame_shape(self, frame: np.ndarray) -> None:
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            raise BotError(
                f"Captured frame is {frame.shape[1]}x{frame.shape[0]}, but the arena "
                f"was calibrated as {self.width}x{self.height}. The page was resized "
                "or the wrong monitor/backend is in use; recalibrate."
            )

    # ------------------------------------------------------------------ one frame
    def step(
        self,
        captured: CapturedFrame | None = None,
        capture_ms: float | None = None,
    ) -> StepOutcome | None:
        """Process one frame.  If ``captured`` is None it is grabbed here."""

        total_start = time.perf_counter()
        if captured is None:
            if self.capture is None:
                raise BotError("BotLoop.step() needs a frame or a capture backend")
            cap_start = time.perf_counter()
            captured = self.capture.grab()
            capture_ms = (time.perf_counter() - cap_start) * 1000.0
            if captured is None:
                self.stats.skipped_frames += 1
                return None
        if capture_ms is None:
            capture_ms = 0.0

        frame = captured.frame
        self._check_frame_shape(frame)
        timestamp = float(captured.timestamp)
        dt: float | None = None
        if self._prev_frame_ts is not None:
            dt = timestamp - self._prev_frame_ts
        self._prev_frame_ts = timestamp
        timings: dict[str, float] = {"capture_ms": float(capture_ms)}

        # 1) Vision masks + blob extraction.
        t = time.perf_counter()
        fb_player: tuple[float, float] | None = self._fallback_local()
        if self._custom_sensitivity:
            if self._missed_player_frames >= 3:
                fb_player = None
            else:
                fb_player = (
                    float(self._cursor_float_local[0]),
                    float(self._cursor_float_local[1]),
                )
        detections = extract_frame(
            frame,
            self.config.vision,
            expected_ball_radius=self.geometry.ball_radius,
            expected_player_radius=self.geometry.player_radius,
            fallback_player=fb_player,
            fallback_radius=self._last_player_radius,
            player_bounds=self._player_bounds,
            hazard_bounds=self._hazard_bounds,
        )
        timings["vision_ms"] = (time.perf_counter() - t) * 1000.0

        # 2) Multi-object tracking.
        t = time.perf_counter()
        tracks = self.tracker.update(detections.hazards, timestamp)
        timings["tracking_ms"] = (time.perf_counter() - t) * 1000.0

        # 3) Constant-velocity look-ahead (with missed-frame occlusion & auto lead).
        t = time.perf_counter()
        pipeline_s = (float(capture_ms) + timings["vision_ms"] + timings["tracking_ms"]) / 1000.0
        if self._pacer_running:
            auto_lead_s = min(0.025, 0.012 + pipeline_s) + self.config.prediction.latency_lead_s
        else:
            auto_lead_s = min(0.015, pipeline_s) + self.config.prediction.latency_lead_s
        prediction = self.predictor.predict(
            tracks,
            self.width,
            self.height,
            self.geometry.ball_radius,
            playfield=self.playfield,
            now=timestamp,
            lead_s=auto_lead_s,
        )
        timings["prediction_ms"] = (time.perf_counter() - t) * 1000.0

        # 4) Player observation (with cursor-occlusion fallback).
        player: PlayerObservation | None = detections.player
        if player is not None:
            player_pos = np.array([player.x, player.y], dtype=np.float64)
            player_radius = float(player.radius)
            player_fallback = bool(player.fallback)
            if not player_fallback and player.touches_edge is False:
                self._last_player_radius = player_radius
        else:
            # Defensive: extract_frame normally returns the fallback itself.
            player_pos = (
                self._cursor_float_local.copy()
                if self._custom_sensitivity
                else self._last_cursor_local.copy()
            )
            player_radius = self._last_player_radius
            player_fallback = True

        # Active-hazard flag: governs anti-sabotage defense vs calm menu yielding.
        scale = float(self.geometry.scale)
        static_hazards = (
            [(z.cx, z.cy, z.radius) for z in detections.telegraphs]
            if detections.telegraphs
            else None
        )
        active_hazards = bool(static_hazards)
        if not active_hazards:
            speed_thresh = 40.0 * scale
            near_thresh = 200.0 * scale
            for tr in tracks:
                if tr.confirmed and math.hypot(tr.vx, tr.vy) >= speed_thresh:
                    active_hazards = True
                    break
                if math.hypot(tr.x - player_pos[0], tr.y - player_pos[1]) <= near_thresh:
                    active_hazards = True
                    break
        self._has_active_hazards = active_hazards

        # Custom sensitivity: re-sync dot position and calibrate gain online.
        if self._custom_sensitivity:
            with self._motion_lock:
                if not player_fallback:
                    if (
                        active_hazards
                        and float(np.linalg.norm(player_pos - self._cursor_float_local))
                        > 12.0 * scale
                    ):
                        self._urgency = 1.0
                    self._missed_player_frames = 0
                    self._cursor_float_local = self._clamp_local(player_pos)
                    if self._prev_obs_player is not None:
                        sent_sq = float(np.dot(self._sent_mouse_accum, self._sent_mouse_accum))
                        if sent_sq >= 16.0:
                            obs_delta = player_pos - self._prev_obs_player
                            proj_gain = float(np.dot(obs_delta, self._sent_mouse_accum)) / sent_sq
                            nom = self._nominal_sensitivity
                            if 0.25 * nom <= proj_gain <= 3.0 * nom:
                                updated = 0.15 * proj_gain + 0.85 * self._effective_gain
                                self._effective_gain = float(
                                    min(max(updated, 0.35 * nom), 2.5 * nom)
                                )
                            self._sent_mouse_accum[:] = 0.0
                    self._prev_obs_player = player_pos.copy()
                else:
                    self._missed_player_frames += 1

        # Read cursor position once before planning so an external mouse jump
        # clears stale target/heading/momentum when calm, or triggers instant
        # anti-sabotage recovery when hazards are active.
        current_screen = self.actuator.position()
        current_local = self._clamp_local(self._screen_to_local(current_screen))
        if not self._custom_sensitivity:
            with self._motion_lock:
                if self._last_sent_screen is None and self._last_commanded_screen is None:
                    self._cursor_float_local = current_local.copy()
                else:
                    refs = [
                        r
                        for r in (self._last_sent_screen, self._last_commanded_screen)
                        if r is not None
                    ]
                    ext_jump = min(
                        math.hypot(current_screen[0] - r[0], current_screen[1] - r[1]) for r in refs
                    )
                    if ext_jump > 15.0:
                        if active_hazards:
                            # Anti-sabotage: hold our safe line & velocity, spike reflex urgency.
                            self._urgency = 1.0
                        else:
                            # Calm / menu: yield cleanly to the user's cursor.
                            self._cursor_float_local = current_local.copy()
                            self._prev_target = None
                            self._prev_direction = None
                            self.humanizer.reset_velocity()
                    elif ext_jump > 1.5 and not self._pacer_running:
                        self._cursor_float_local = current_local.copy()

        # 5) Candidate scoring and selection.
        t = time.perf_counter()
        # Never let anti-aliasing / partial white-threshold area shrink the
        # player's hit radius below the geometry-derived reference.
        eff_player_radius = max(player_radius, self.geometry.player_radius)
        plan_player_pos = player_pos
        if (
            self._pacer_running
            and not self._custom_sensitivity
            and self._unresponsive_frames == 0
            and not player_fallback
            and float(np.linalg.norm(current_local - player_pos)) <= 45.0 * scale
        ):
            plan_player_pos = current_local
        # If we have already arrived within a couple pixels of the previous
        # target, ignore the stale heading so continuity_bonus cannot slingshot
        # the player past the destination it just reached.
        eff_prev_dir = self._prev_direction
        if (
            self._prev_target is not None
            and float(np.linalg.norm(self._prev_target - plan_player_pos)) <= 2.5
        ):
            eff_prev_dir = None
        base_plan = self.planner.plan(
            plan_player_pos,
            prediction,
            player_radius=eff_player_radius,
            previous_direction=eff_prev_dir,
            static_hazards=static_hazards,
        )
        plan = self.planner.refine_plan(
            plan_player_pos,
            prediction,
            base_plan,
            player_radius=eff_player_radius,
            previous_direction=eff_prev_dir,
            previous_target=self._prev_target,
            static_hazards=static_hazards,
        )
        timings["planning_ms"] = (time.perf_counter() - t) * 1000.0

        # Remember the previous target and direction for hysteresis / continuity.
        # Clear direction once arrived so continuity_bonus never slingshots the
        # player past the exact target it just reached.
        self._prev_target = plan.target.copy()
        plan_vec = plan.target - plan_player_pos
        plan_norm = float(np.linalg.norm(plan_vec))
        if plan_norm > 1.0:
            self._prev_direction = plan_vec / plan_norm
        else:
            self._prev_direction = None

        # 6) Humanisation + time-based cursor servo + OS-level actuation.
        t = time.perf_counter()
        # First frame (or duplicate capture timestamps): assume one 60 Hz frame
        # so the servo still advances instead of stalling.
        dt_move = dt if dt is not None and dt > 0.0 else 1.0 / 60.0
        urgency = self._compute_urgency(plan, prediction, bool(static_hazards), dt_move)
        base_speed = self.config.actuation.max_speed_px_s * self.geometry.scale
        modulated_target, speed, response = self.humanizer.modulate(
            plan.target,
            base_speed,
            self.config.actuation.response_s,
            dt_move,
            urgency=urgency,
        )
        desired_local = self._clamp_local(np.asarray(modulated_target, dtype=np.float64))
        if self._pacer_running:
            with self._motion_lock:
                self._pacer_goal = (desired_local.copy(), float(speed), float(response), urgency)
                actual_screen = (
                    self._last_sent_screen if self._last_sent_screen is not None else current_screen
                )
        else:
            with self._motion_lock:
                prev_local = self._cursor_float_local.copy()
                if self.config.humanize.enabled:
                    next_local = self._clamp_local(
                        self.humanizer.step_cursor(
                            prev_local,
                            desired_local,
                            dt_move,
                            speed,
                            response,
                            urgency=urgency,
                        )
                    )
                else:
                    next_local = self._clamp_local(
                        damped_step(
                            prev_local,
                            desired_local,
                            dt_move,
                            speed,
                            response,
                        )
                    )
                self._cursor_float_local = next_local.copy()
                actual_screen = self._send_local_step(prev_local, next_local)

        # Runtime check for pointer-lock / sensitivity != 1.0 mismatch.
        if not self._custom_sensitivity:
            want_dist = float(np.linalg.norm(desired_local - current_local))
            moved = False
            if want_dist > 12.0 * self.geometry.scale:
                if self._prev_check_screen is not None:
                    sd = math.hypot(
                        current_screen[0] - self._prev_check_screen[0],
                        current_screen[1] - self._prev_check_screen[1],
                    )
                    if sd >= 1.5:
                        moved = True
                if not moved and not player_fallback and self._prev_check_player is not None:
                    pd = float(np.linalg.norm(player_pos - self._prev_check_player))
                    if pd >= 1.5:
                        moved = True
                if moved:
                    self._unresponsive_frames = 0
                else:
                    self._unresponsive_frames += 1
                    now_perf = time.perf_counter()
                    if (
                        self._unresponsive_frames >= 30
                        and now_perf - self._last_unresponsive_warn >= 5.0
                    ):
                        self._last_unresponsive_warn = now_perf
                        self.log.warning(
                            "Cursor/player is not moving as expected. If your in-game mouse "
                            "sensitivity is not 1.0 (pointer lock active), either set in-game "
                            "sensitivity to 1.0 or set your sensitivity in the wizard / "
                            "--sensitivity."
                        )
            else:
                self._unresponsive_frames = 0
            self._prev_check_screen = current_screen
            self._prev_check_player = player_pos.copy() if not player_fallback else None
        timings["actuation_ms"] = (time.perf_counter() - t) * 1000.0
        timings["total_ms"] = (time.perf_counter() - total_start) * 1000.0

        self.stats.record(
            timestamp=timestamp,
            dt=dt,
            timings_ms=timings,
            hazards=len(detections.hazards),
            balls=len(tracks),
            fallback=player_fallback,
            plan_score=plan.score,
            target=plan.target,
        )
        outcome = StepOutcome(
            plan=plan,
            prediction=prediction,
            tracks=tracks,
            detections=detections,
            player_pos=player_pos,
            player_radius=player_radius,
            player_fallback=player_fallback,
            commanded_local_target=desired_local,
            next_cursor_screen=actual_screen,
            dt_s=dt,
            timings_ms=timings,
        )
        if self.recorder is not None:
            self.recorder.record(outcome, self.playfield)
        return outcome

    # ------------------------------------------------------------------ main loop
    def run(self, max_frames: int | None = None) -> LoopStats:
        capture = self.capture
        if capture is None:
            raise BotError("BotLoop.run() requires a capture backend")
        if max_frames is not None and max_frames <= 0:
            return self.stats
        self.stats.started_perf = time.perf_counter()
        last_log = time.perf_counter()
        processed = 0
        prev_pause = False
        prev_mode = False
        prev_save = False

        pacer: CursorPacer | None = None
        if self._use_pacer:
            pacer = CursorPacer(
                self.config.actuation.smooth_hz,
                self._pacer_tick,
                kill_switch=self.kill_switch,
            )
            self._pacer_running = True
            pacer.start()

        try:
            while max_frames is None or processed < max_frames:
                if self.kill_switch():
                    self.log.info("Kill switch pressed (ESC) - stopping.")
                    break

                if self.pause_switch is not None:
                    pause_down = bool(self.pause_switch())
                    if pause_down and not prev_pause:
                        self.paused = not self.paused
                        if self.paused:
                            if pacer is not None:
                                pacer.set_active(False)
                            self.log.info("Paused (F6 to resume, ESC to stop).")
                        else:
                            self._reset_runtime_state()
                            if pacer is not None:
                                pacer.set_active(True)
                            self.log.info("Resumed.")
                    prev_pause = pause_down

                if self.mode_switch is not None:
                    mode_down = bool(self.mode_switch())
                    if mode_down and not prev_mode:
                        self.cycle_playfield_mode()
                    prev_mode = mode_down

                if self.save_replay_switch is not None:
                    save_down = bool(self.save_replay_switch())
                    if save_down and not prev_save:
                        self.save_replay()
                    prev_save = save_down

                if self.paused:
                    time.sleep(0.02)
                    continue

                t_cap = time.perf_counter()
                try:
                    captured = capture.grab()
                except CaptureError as exc:
                    raise BotError(f"Capture failed: {exc}") from exc
                capture_ms = (time.perf_counter() - t_cap) * 1000.0

                if captured is None:
                    self.stats.skipped_frames += 1
                    # A blocking DXcam call only returns None on shutdown; avoid a
                    # hot spin in case a backend keeps doing it.
                    time.sleep(0.0005)
                    continue
                if self.kill_switch():
                    self.log.info("Kill switch pressed (ESC) - stopping.")
                    break

                try:
                    outcome = self.step(captured, capture_ms=capture_ms)
                except ActuationError as exc:
                    raise BotError(f"Cursor actuation failed: {exc}") from exc
                if outcome is None:
                    continue
                processed += 1

                now = time.perf_counter()
                if self.log_every_s > 0.0 and now - last_log >= self.log_every_s:
                    self.log.info("%s", self.stats.summary_line())
                    last_log = now
        finally:
            self._pacer_running = False
            if pacer is not None:
                pacer.stop()

        self.stats.ended_perf = time.perf_counter()
        if self.recorder is not None and self.replay_path is not None and len(self.recorder) > 0:
            self.save_replay(self.replay_path)
        self.log.info("Stopped. %s", self.stats.summary_line())
        return self.stats
