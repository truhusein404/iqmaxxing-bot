"""Deterministic, vectorised candidate-sampling decision engine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .config import ActuationSettings, PlanningSettings, PlayfieldSettings
from .geometry import ArenaGeometry
from .playfield import Playfield, resolve_playfield
from .prediction import Prediction


@dataclass
class Plan:
    """Result of scoring one candidate set."""

    target: np.ndarray  # (2,) arena-local pixels
    score: float
    chosen_index: int
    candidates: np.ndarray  # (C, 2)
    scores: np.ndarray  # (C,)
    hard_collision: np.ndarray  # (C,) bool
    threat_penalty: np.ndarray  # (C,) before threat_weight
    wall_penalty: np.ndarray  # (C,)
    center_reward: np.ndarray  # (C,)
    continuity_bonus: np.ndarray  # (C,)
    hit_radii: np.ndarray  # (B,) effective R_hit per ball
    min_clearance: np.ndarray  # (C,) min(d - R_hit) over valid ball/time pairs


def remaining_distance(
    d0: np.ndarray,
    t: np.ndarray,
    max_speed_px_s: float,
    response_s: float,
) -> np.ndarray:
    """Continuous player servo: remaining distance to the target at time ``t``.

    The servo moves toward the target with velocity ``min(d / response_s,
    max_speed_px_s)`` where ``d`` is the remaining distance.  With a start
    distance ``d0`` the solution is a linear ramp at the speed cap until the
    remaining distance drops to ``max_speed * response`` and an exponential
    tail afterwards.  All arguments broadcast; ``d0[..., None]`` is combined
    with ``t`` on the last axis.
    """

    d0 = np.asarray(d0, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    vmax = float(max_speed_px_s)
    r = float(response_s)
    d0e = d0[..., None]
    if r <= 0.0:
        return np.maximum(d0e - vmax * t, 0.0)
    tail = vmax * r
    t_lin = np.maximum(d0 - tail, 0.0) / vmax
    t_line = t_lin[..., None]
    linear = d0e - vmax * t
    exp_inside = d0e * np.exp(-t / r)
    exp_tail = tail * np.exp(-np.maximum(t - t_line, 0.0) / r)
    return np.where(
        t <= t_line,
        linear,
        np.where(d0e <= tail, exp_inside, exp_tail),
    )


def player_positions_to_target(
    player_pos: np.ndarray,
    candidates: np.ndarray,
    times: np.ndarray,
    max_speed_px_s: float,
    response_s: float,
) -> np.ndarray:
    """Player positions for every candidate at every time (incl. tau = 0).

    Shape ``(C, T, 2)``.  Each candidate is approached along a straight line
    using the same speed-limited, first-order servo that the runtime loop
    drives (``actuation.damped_step``); arrival holds at the candidate.
    """

    p = np.asarray(player_pos, dtype=np.float64)
    cand = np.asarray(candidates, dtype=np.float64)
    delta = cand - p[None, :]
    dist = np.linalg.norm(delta, axis=1)
    safe_dist = np.maximum(dist, 1e-12)
    d_now = remaining_distance(dist, times, max_speed_px_s, response_s)  # (C, T)
    frac = np.where(
        dist[:, None] > 1e-12,
        (dist[:, None] - d_now) / safe_dist[:, None],
        0.0,
    )
    return p[None, None, :] + delta[:, None, :] * frac[:, :, None]


class Planner:
    def __init__(
        self,
        cfg: PlanningSettings,
        geometry: ArenaGeometry,
        uncertain_margin_px: float = 0.0,
        actuation: ActuationSettings | None = None,
        playfield: Playfield | None = None,
    ) -> None:
        self.cfg = cfg
        self.geometry = geometry
        if playfield is None:
            playfield = resolve_playfield(PlayfieldSettings(), geometry)
        self.playfield = playfield
        self.frame_width = float(geometry.frame_width)
        self.frame_height = float(geometry.frame_height)
        # Active field in frame-local pixels.  Targets, candidate clamping,
        # wall/corner penalties and the center reward all use this rectangle;
        # for the default ``full`` playfield it is the whole frame.
        self.x0 = float(playfield.x0)
        self.y0 = float(playfield.y0)
        self.x1 = float(playfield.x1)
        self.y1 = float(playfield.y1)
        self.width = self.x1 - self.x0
        self.height = self.y1 - self.y0
        self.player_radius = float(geometry.player_radius)
        self.ball_radius = float(geometry.ball_radius)
        self.uncertain_margin_px = float(uncertain_margin_px)
        motion = actuation or ActuationSettings()
        self.max_speed_px_s = float(motion.max_speed_px_s)
        self.response_s = float(motion.response_s)
        requested_pad = (
            cfg.wall_pad_px
            if cfg.wall_pad_px is not None
            else max(geometry.player_radius + 6.0, 12.0)
        )
        # Keep at least a tiny valid interval even for an absurdly large pad.
        max_pad = max(0.0, 0.5 * min(self.width, self.height) - 1.0)
        self.wall_pad = float(min(max(0.0, requested_pad), max_pad))

    # ------------------------------------------------------------------ candidates
    def build_candidates(self, player_pos: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        p = np.asarray(player_pos, dtype=np.float64)
        lo = np.array([self.x0 + self.wall_pad, self.y0 + self.wall_pad], dtype=np.float64)
        hi = np.array([self.x1 - self.wall_pad, self.y1 - self.wall_pad], dtype=np.float64)
        points: list[np.ndarray] = [np.clip(p, lo, hi)]
        for radius, n_angles in zip(cfg.ring_radii, cfg.ring_angles, strict=True):
            n = int(n_angles)
            angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
            ring = p[None, :] + float(radius) * np.column_stack((np.cos(angles), np.sin(angles)))
            points.extend(ring)
        candidates = np.asarray(points, dtype=np.float64)
        candidates[:, 0] = np.clip(candidates[:, 0], lo[0], hi[0])
        candidates[:, 1] = np.clip(candidates[:, 1], lo[1], hi[1])
        return candidates

    # ------------------------------------------------------------------ scoring
    def _hit_radii(self, prediction: Prediction, player_radius: float | None) -> np.ndarray:
        if prediction.n_balls == 0:
            return np.empty((0,), dtype=np.float64)
        # Giant/split balls have a larger tracked radius; never shrink below the
        # standard ball radius.  A one-frame-old ball gets an extra buffer
        # because its velocity is not known yet.
        radii = self.player_radius if player_radius is None else float(player_radius)
        ball_r = np.maximum(self.ball_radius, prediction.radii)
        hit = radii + ball_r + self.cfg.safety_margin_px
        hit = hit + np.where(prediction.confirmed, 0.0, self.uncertain_margin_px)
        return hit

    @staticmethod
    def _ball_start_positions(prediction: Prediction) -> np.ndarray:
        pos = prediction.positions
        times = prediction.times
        if prediction.starts is not None:
            return np.asarray(prediction.starts, dtype=np.float64)
        # Hand-built Prediction without ``starts``: extrapolate backwards from
        # the first two samples (exact for constant velocity).
        if times.size >= 2 and times[1] > times[0]:
            slope = (pos[:, 1, :] - pos[:, 0, :]) / (times[1] - times[0])
            return pos[:, 0, :] - slope * times[0]
        return pos[:, 0, :].copy()

    def plan(
        self,
        player_pos: np.ndarray,
        prediction: Prediction,
        player_radius: float | None = None,
        previous_direction: np.ndarray | None = None,
        static_hazards: Sequence[tuple[float, float, float]] | None = None,
    ) -> Plan:
        cfg = self.cfg
        p = np.asarray(player_pos, dtype=np.float64)
        if p.shape != (2,):
            raise ValueError(f"player_pos must have shape (2,), got {p.shape}")
        r_player = self.player_radius if player_radius is None else float(player_radius)

        candidates = self.build_candidates(p)
        n_cand = candidates.shape[0]
        times = np.asarray(prediction.times, dtype=np.float64)
        n_intervals = int(times.size)
        hit_radii = self._hit_radii(prediction, r_player)

        threat_penalty = np.zeros((n_cand,), dtype=np.float64)
        hard_collision = np.zeros((n_cand,), dtype=bool)
        min_clearance = np.full((n_cand,), np.inf, dtype=np.float64)

        has_static = bool(static_hazards)
        if (prediction.n_balls or has_static) and n_intervals:
            # Player path from tau=0 through every prediction sample, using the
            # real servo limits (speed cap + response time) rather than a
            # teleport.  (C, T+1, 2)
            times_aug = np.concatenate(([0.0], times))
            player_path = player_positions_to_target(
                p,
                candidates,
                times_aug,
                self.max_speed_px_s,
                self.response_s,
            )

            path_parts: list[np.ndarray] = []
            valid_parts: list[np.ndarray] = []
            radius_parts: list[np.ndarray] = []

            if prediction.n_balls:
                # Ball path from tau=0 (current tracked position) onwards.  (B, T+1, 2)
                ball_start = self._ball_start_positions(prediction)
                path_parts.append(
                    np.concatenate([ball_start[:, None, :], prediction.positions], axis=1)
                )
                # Interval 0 is [tau=0, t_0]: the ball is alive at tau=0, so it
                # inherits t_0's validity.  Later intervals count only when the
                # ball is present at both endpoints (a sample marked invalid was
                # already gone / off-arena).
                valid_parts.append(
                    np.concatenate(
                        [
                            prediction.valid[:, :1],
                            prediction.valid[:, :-1] & prediction.valid[:, 1:],
                        ],
                        axis=1,
                    )
                )
                radius_parts.append(hit_radii)

            if has_static and static_hazards is not None:
                arr = np.asarray(static_hazards, dtype=np.float64)
                if arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] > 0:
                    s_count = arr.shape[0]
                    s_pos = np.broadcast_to(arr[:, None, :2], (s_count, n_intervals + 1, 2)).copy()
                    s_valid = np.ones((s_count, n_intervals), dtype=bool)
                    s_hit = r_player + arr[:, 2] + self.cfg.safety_margin_px
                    path_parts.append(s_pos)
                    valid_parts.append(s_valid)
                    radius_parts.append(s_hit)

            if path_parts:
                ball_path = path_parts[0] if len(path_parts) == 1 else np.concatenate(path_parts)
                valid_interval = (
                    valid_parts[0] if len(valid_parts) == 1 else np.concatenate(valid_parts)
                )
                hit_radii = (
                    radius_parts[0] if len(radius_parts) == 1 else np.concatenate(radius_parts)
                )
                # Relative motion per interval.  The minimum distance between two
                # linearly moving points over an interval is the distance from the
                # origin to the relative segment r0 -> r1.  This catches crossings
                # *between* samples (no tunnelling through a ball during a fast
                # sidestep).
                rel = player_path[:, None, :, :] - ball_path[None, :, :, :]
                r0 = rel[:, :, :-1, :]
                seg = rel[:, :, 1:, :] - r0
                seg_sq = np.einsum("...i,...i->...", seg, seg)
                proj = -np.einsum("...i,...i->...", r0, seg) / np.maximum(seg_sq, 1e-18)
                u = np.clip(proj, 0.0, 1.0)
                closest = r0 + u[..., None] * seg
                distances = np.linalg.norm(closest, axis=-1)  # (C, B+S, T)

                valid = valid_interval[None, :, :]  # (1, B+S, T)
                effective = distances - hit_radii[None, :, None]

                # Hard death check: any interval whose minimum centre distance is
                # inside a hazard's inflated collision radius disqualifies the
                # candidate.
                collision_samples = valid & (distances < hit_radii[None, :, None])
                hard_collision = np.any(collision_samples, axis=(1, 2))

                clearance_samples = np.where(valid, effective, np.inf)
                min_clearance = np.min(clearance_samples, axis=(1, 2))

                # Steep inverse-square clearance cost, exponentially discounted so
                # imminent threats dominate far-away ones.
                slack = np.maximum(effective, 1.0)
                inv_sq = 1.0 / (slack * slack)
                weights = np.exp(-cfg.threat_decay_per_s * times)  # (T,)
                inv_sq = np.where(valid, inv_sq, 0.0)
                threat_penalty = np.einsum("t,cbt->c", weights, inv_sq)

        # Wall / corner penalty, measured from the active field's edges (for
        # ranked half-field play the midline and the outer wall are the edges).
        dx = np.minimum(candidates[:, 0] - self.x0, self.x1 - candidates[:, 0])
        dy = np.minimum(candidates[:, 1] - self.y0, self.y1 - candidates[:, 1])
        clearance = cfg.wall_clearance_px
        wx = np.clip((clearance - dx) / clearance, 0.0, 1.0)
        wy = np.clip((clearance - dy) / clearance, 0.0, 1.0)
        corner = (dx < clearance) & (dy < clearance)
        corner_mult = np.where(corner, cfg.corner_penalty_multiplier, 1.0)
        wall_penalty = cfg.wall_penalty_weight * (wx * wx + wy * wy) * corner_mult

        # Gentle center gravity around the active field's center.
        center = np.array([(self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5], dtype=np.float64)
        half_diag = max(float(np.hypot(self.width * 0.5, self.height * 0.5)), 1.0)
        center_dist = np.linalg.norm(candidates - center[None, :], axis=1)
        center_reward = cfg.center_weight * np.clip(1.0 - center_dist / half_diag, 0.0, 1.0)

        # Continuity: favour candidates aligned with last frame's target vector.
        continuity_bonus = np.zeros((n_cand,), dtype=np.float64)
        if previous_direction is not None:
            prev = np.asarray(previous_direction, dtype=np.float64)
            prev_norm = float(np.linalg.norm(prev))
            if prev_norm > 1e-9:
                unit_prev = prev / prev_norm
                delta = candidates - p[None, :]
                dn = np.linalg.norm(delta, axis=1)
                alignment = np.where(dn > 1e-6, (delta @ unit_prev) / np.maximum(dn, 1e-9), 0.0)
                continuity_bonus = cfg.continuity_weight * alignment

        scores = (
            -cfg.hard_penalty * hard_collision.astype(np.float64)
            - cfg.threat_weight * threat_penalty
            + center_reward
            + continuity_bonus
            - wall_penalty
        )
        chosen = int(np.argmax(scores))
        return Plan(
            target=candidates[chosen].copy(),
            score=float(scores[chosen]),
            chosen_index=chosen,
            candidates=candidates,
            scores=scores,
            hard_collision=hard_collision,
            threat_penalty=threat_penalty,
            wall_penalty=wall_penalty,
            center_reward=center_reward,
            continuity_bonus=continuity_bonus,
            hit_radii=hit_radii,
            min_clearance=min_clearance,
        )
