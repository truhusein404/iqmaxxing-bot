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
        self.scale = float(geometry.scale)
        self.safety_margin_px = float(cfg.safety_margin_px) * self.scale
        self.wall_clearance_px = float(cfg.wall_clearance_px) * self.scale
        self.ring_radii = tuple(float(r) * self.scale for r in cfg.ring_radii)
        self.uncertain_margin_px = float(uncertain_margin_px) * self.scale
        motion = actuation or ActuationSettings()
        self.max_speed_px_s = float(motion.max_speed_px_s) * self.scale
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
        for radius, n_angles in zip(self.ring_radii, cfg.ring_angles, strict=True):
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
        hit = radii + ball_r + self.safety_margin_px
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

    def _build_hazards(
        self,
        prediction: Prediction,
        r_player: float,
        static_hazards: Sequence[tuple[float, float, float]] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Assemble combined moving + static hazard paths, validity, and radii.

        Returns ``(ball_path, valid_interval, hit_radii, physical_radii)`` or
        ``None`` when there are no hazards to check.
        """

        times = np.asarray(prediction.times, dtype=np.float64)
        n_intervals = int(times.size)
        if n_intervals == 0:
            return None

        path_parts: list[np.ndarray] = []
        valid_parts: list[np.ndarray] = []
        hit_parts: list[np.ndarray] = []
        phys_parts: list[np.ndarray] = []

        if prediction.n_balls:
            ball_start = self._ball_start_positions(prediction)
            path_parts.append(
                np.concatenate([ball_start[:, None, :], prediction.positions], axis=1)
            )
            valid_parts.append(
                np.concatenate(
                    [
                        prediction.valid[:, :1],
                        prediction.valid[:, :-1] & prediction.valid[:, 1:],
                    ],
                    axis=1,
                )
            )
            ball_r = np.maximum(self.ball_radius, prediction.radii)
            phys_r = r_player + ball_r
            hit_r = phys_r + self.safety_margin_px
            hit_r = hit_r + np.where(prediction.confirmed, 0.0, self.uncertain_margin_px)
            hit_parts.append(hit_r)
            phys_parts.append(phys_r)

        if static_hazards:
            arr = np.asarray(static_hazards, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] > 0:
                s_count = arr.shape[0]
                s_pos = np.broadcast_to(arr[:, None, :2], (s_count, n_intervals + 1, 2)).copy()
                s_valid = np.ones((s_count, n_intervals), dtype=bool)
                s_phys = r_player + arr[:, 2]
                s_hit = s_phys + self.safety_margin_px
                path_parts.append(s_pos)
                valid_parts.append(s_valid)
                hit_parts.append(s_hit)
                phys_parts.append(s_phys)

        if not path_parts:
            return None

        ball_path = path_parts[0] if len(path_parts) == 1 else np.concatenate(path_parts)
        valid_interval = valid_parts[0] if len(valid_parts) == 1 else np.concatenate(valid_parts)
        hit_radii = hit_parts[0] if len(hit_parts) == 1 else np.concatenate(hit_parts)
        physical_radii = phys_parts[0] if len(phys_parts) == 1 else np.concatenate(phys_parts)
        return ball_path, valid_interval, hit_radii, physical_radii

    def _score_candidates(
        self,
        p: np.ndarray,
        candidates: np.ndarray,
        prediction: Prediction,
        r_player: float,
        previous_direction: np.ndarray | None,
        static_hazards: Sequence[tuple[float, float, float]] | None,
        *,
        hazards: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        cfg = self.cfg
        n_cand = candidates.shape[0]
        times = np.asarray(prediction.times, dtype=np.float64)
        hit_radii = self._hit_radii(prediction, r_player)

        threat_penalty = np.zeros((n_cand,), dtype=np.float64)
        hard_collision = np.zeros((n_cand,), dtype=bool)
        true_collision = np.zeros((n_cand,), dtype=bool)
        severity_penalty = np.zeros((n_cand,), dtype=np.float64)
        min_clearance = np.full((n_cand,), np.inf, dtype=np.float64)

        if hazards is None and (prediction.n_balls or static_hazards) and times.size:
            hazards = self._build_hazards(prediction, r_player, static_hazards)

        if hazards is not None:
            ball_path, valid_interval, hit_radii, physical_radii = hazards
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

            # Tier 1: inflated hit radius (safety + uncertainty margins).
            collision_samples = valid & (distances < hit_radii[None, :, None])
            hard_collision = np.any(collision_samples, axis=(1, 2))
            # Tier 2: true physical collision radius (no safety/uncertainty margin).
            phys_samples = valid & (distances < physical_radii[None, :, None])
            true_collision = np.any(phys_samples, axis=(1, 2))

            if np.any(hard_collision):
                pen_arr = np.where(collision_samples, hit_radii[None, :, None] - distances, 0.0)
                max_pen = np.max(pen_arr, axis=(1, 2))
                horizon_pad = float(times[-1]) + 1.0
                hit_times = np.where(collision_samples, times[None, None, :], horizon_pad)
                earliest_hit = np.min(hit_times, axis=(1, 2))
                # Among colliding candidates, prefer shallower penetration and
                # later impact; safe candidates are strictly unaffected.
                severity_penalty = np.where(
                    hard_collision, 100.0 * max_pen - 50.0 * earliest_hit, 0.0
                )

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
        clearance = self.wall_clearance_px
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
            - cfg.hard_penalty * true_collision.astype(np.float64)
            - severity_penalty
            - cfg.threat_weight * threat_penalty
            + center_reward
            + continuity_bonus
            - wall_penalty
        )
        return (
            scores,
            hard_collision,
            threat_penalty,
            wall_penalty,
            center_reward,
            continuity_bonus,
            hit_radii,
            min_clearance,
        )

    def _escape_penalties(
        self,
        p: np.ndarray,
        candidates: np.ndarray,
        eval_indices: np.ndarray,
        times: np.ndarray,
        hazards: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> np.ndarray:
        """2-ply future mobility penalty for ``eval_indices`` candidates.

        Advances each candidate along the servo to a lookahead midpoint
        ``t_mid`` and checks how many of 8 surrounding escape directions remain
        in-bounds and collision-free over the rest of the horizon.
        """

        ball_path, valid_interval, _hit_radii, physical_radii = hazards
        n_times = int(times.size)
        target_mid = min(0.35, 0.5 * float(times[-1]))
        k_mid = int(np.argmin(np.abs(times - target_mid)))
        k_mid = max(1, min(n_times - 2, k_mid))
        t_mid = float(times[k_mid])

        sub_cands = candidates[eval_indices]
        k_count = int(sub_cands.shape[0])
        p_mid = player_positions_to_target(
            p,
            sub_cands,
            np.array([t_mid], dtype=np.float64),
            self.max_speed_px_s,
            self.response_s,
        )[:, 0, :]  # (K, 2)

        r_esc = self.cfg.escape_probe_radius_px * self.geometry.scale
        angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
        dirs = np.column_stack((np.cos(angles), np.sin(angles)))  # (8, 2)
        probes = p_mid[:, None, :] + r_esc * dirs[None, :, :]  # (K, 8, 2)

        lo_x = self.x0 + self.wall_pad
        hi_x = self.x1 - self.wall_pad
        lo_y = self.y0 + self.wall_pad
        hi_y = self.y1 - self.wall_pad
        in_bounds = (
            (probes[:, :, 0] >= lo_x)
            & (probes[:, :, 0] <= hi_x)
            & (probes[:, :, 1] >= lo_y)
            & (probes[:, :, 1] <= hi_y)
        )  # (K, 8)

        rem_times = np.concatenate(([0.0], times[k_mid + 1 :] - t_mid))
        # Path from p_mid to each probe over the remaining horizon. (K*8, R+1, 2)
        flat_starts = np.repeat(p_mid, 8, axis=0)
        flat_probes = probes.reshape(k_count * 8, 2)
        # ball_path index 0 is tau=0, so times[k_mid] sits at index k_mid + 1.
        rem_ball = ball_path[:, k_mid + 1 :, :]  # (B, R+1, 2)
        rem_valid = valid_interval[:, k_mid + 1 :]  # (B, R)
        delta = flat_probes - flat_starts
        dist = np.linalg.norm(delta, axis=1)
        safe_dist = np.maximum(dist, 1e-12)
        d_now = remaining_distance(dist, rem_times, self.max_speed_px_s, self.response_s)
        frac = np.where(dist[:, None] > 1e-12, (dist[:, None] - d_now) / safe_dist[:, None], 0.0)
        probe_paths = (
            flat_starts[:, None, :] + delta[:, None, :] * frac[:, :, None]
        )  # (K*8, R+1, 2)

        rel = probe_paths[:, None, :, :] - rem_ball[None, :, :, :]
        r0 = rel[:, :, :-1, :]
        seg = rel[:, :, 1:, :] - r0
        seg_sq = np.einsum("...i,...i->...", seg, seg)
        proj = -np.einsum("...i,...i->...", r0, seg) / np.maximum(seg_sq, 1e-18)
        u = np.clip(proj, 0.0, 1.0)
        closest = r0 + u[..., None] * seg
        distances = np.linalg.norm(closest, axis=-1)  # (K*8, B, R)

        esc_radii = physical_radii + 0.5 * self.safety_margin_px
        valid_r = rem_valid[None, :, :]
        probe_hit = np.any(valid_r & (distances < esc_radii[None, :, None]), axis=(1, 2))
        probe_hit = probe_hit.reshape(k_count, 8)
        escape_ratio = np.mean(in_bounds & ~probe_hit, axis=1)  # (K,)
        # Only penalize when fewer than 5/8 escape directions remain open.
        trap_severity = np.clip((0.625 - escape_ratio) / 0.625, 0.0, 1.0)
        return self.cfg.escape_weight * trap_severity

    def plan(
        self,
        player_pos: np.ndarray,
        prediction: Prediction,
        player_radius: float | None = None,
        previous_direction: np.ndarray | None = None,
        static_hazards: Sequence[tuple[float, float, float]] | None = None,
    ) -> Plan:
        p = np.asarray(player_pos, dtype=np.float64)
        if p.shape != (2,):
            raise ValueError(f"player_pos must have shape (2,), got {p.shape}")
        r_player = self.player_radius if player_radius is None else float(player_radius)

        candidates = self.build_candidates(p)
        (
            scores,
            hard_collision,
            threat_penalty,
            wall_penalty,
            center_reward,
            continuity_bonus,
            hit_radii,
            min_clearance,
        ) = self._score_candidates(
            p,
            candidates,
            prediction,
            r_player,
            previous_direction,
            static_hazards,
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

    def refine_plan(
        self,
        player_pos: np.ndarray,
        prediction: Prediction,
        base_plan: Plan,
        *,
        player_radius: float | None = None,
        previous_direction: np.ndarray | None = None,
        previous_target: np.ndarray | None = None,
        static_hazards: Sequence[tuple[float, float, float]] | None = None,
    ) -> Plan:
        """Refine ``base_plan`` with local precision rings, hysteresis and 2-ply lookahead.

        Extra candidates are always appended after ``base_plan.candidates`` so
        index 0 stays the stay candidate and ``plan.target == plan.candidates[chosen]``.
        """

        cfg = self.cfg
        p = np.asarray(player_pos, dtype=np.float64)
        if p.shape != (2,):
            raise ValueError(f"player_pos must have shape (2,), got {p.shape}")
        r_player = self.player_radius if player_radius is None else float(player_radius)
        scale = float(self.geometry.scale)

        lo = np.array([self.x0 + self.wall_pad, self.y0 + self.wall_pad], dtype=np.float64)
        hi = np.array([self.x1 - self.wall_pad, self.y1 - self.wall_pad], dtype=np.float64)
        center = np.clip(
            np.array([(self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5], dtype=np.float64),
            lo,
            hi,
        )

        has_static = bool(static_hazards)
        has_threats = bool(prediction.n_balls > 0 or has_static)

        if not has_threats:
            if (
                base_plan.chosen_index == 0
                and previous_target is None
                and float(np.linalg.norm(p - center)) <= 12.0 * scale
            ):
                return base_plan
            extras_list: list[np.ndarray] = [center]
            prev_idx_in_extras: int | None = None
            if previous_target is not None:
                prev_c = np.clip(np.asarray(previous_target, dtype=np.float64), lo, hi)
                prev_idx_in_extras = len(extras_list)
                extras_list.append(prev_c)
            extras = np.asarray(extras_list, dtype=np.float64)
            (
                e_scores,
                e_hard,
                e_threat,
                e_wall,
                e_center,
                e_cont,
                hit_radii,
                e_clr,
            ) = self._score_candidates(
                p,
                extras,
                prediction,
                r_player,
                previous_direction,
                static_hazards,
            )
            if (
                prev_idx_in_extras is not None
                and cfg.target_hysteresis > 0.0
                and float(np.linalg.norm(extras[prev_idx_in_extras] - center)) <= 20.0 * scale
            ):
                e_scores[prev_idx_in_extras] += cfg.target_hysteresis
            candidates = np.concatenate([base_plan.candidates, extras], axis=0)
            scores = np.concatenate([base_plan.scores, e_scores], axis=0)
            hard_collision = np.concatenate([base_plan.hard_collision, e_hard], axis=0)
            threat_penalty = np.concatenate([base_plan.threat_penalty, e_threat], axis=0)
            wall_penalty = np.concatenate([base_plan.wall_penalty, e_wall], axis=0)
            center_reward = np.concatenate([base_plan.center_reward, e_center], axis=0)
            continuity_bonus = np.concatenate([base_plan.continuity_bonus, e_cont], axis=0)
            min_clearance = np.concatenate([base_plan.min_clearance, e_clr], axis=0)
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

        # Active-threat path.
        base_chosen = base_plan.chosen_index
        extras_list = []
        prev_idx_in_extras = None
        if previous_target is not None:
            prev_c = np.clip(np.asarray(previous_target, dtype=np.float64), lo, hi)
            prev_idx_in_extras = len(extras_list)
            extras_list.append(prev_c)

        tight_threshold = cfg.refine_tight_clearance_px * scale
        base_is_colliding = bool(base_plan.hard_collision[base_chosen])
        base_clr = float(base_plan.min_clearance[base_chosen])
        if base_is_colliding or base_clr < tight_threshold:
            angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
            unit = np.column_stack((np.cos(angles), np.sin(angles)))
            ring = np.clip(base_plan.target[None, :] + (12.0 * scale) * unit, lo, hi)
            extras_list.extend(ring)
            if base_is_colliding:
                # Medium polish + outer emergency escape rings for dense waves.
                mid_ring = np.clip(base_plan.target[None, :] + (26.0 * scale) * unit, lo, hi)
                outer_ring = np.clip(p[None, :] + (180.0 * scale) * unit, lo, hi)
                extras_list.extend(mid_ring)
                extras_list.extend(outer_ring)

        # Explicit perpendicular sidesteps relative to the deadliest approaching ball.
        if prediction.n_balls > 0 and (base_is_colliding or base_clr < 55.0 * scale):
            pos_arr = np.asarray(prediction.positions, dtype=np.float64)
            valid_arr = np.asarray(prediction.valid, dtype=bool)
            d_mat = np.linalg.norm(pos_arr - p[None, None, :], axis=-1)
            d_mat = np.where(valid_arr, d_mat, np.inf)
            best_b = int(np.argmin(np.min(d_mat, axis=1)))
            if prediction.confirmed[best_b] and prediction.times.size >= 2:
                b_start = (
                    prediction.starts[best_b]
                    if prediction.starts is not None
                    else pos_arr[best_b, 0]
                )
                vel_est = pos_arr[best_b, 0] - b_start
                v_norm = float(np.hypot(float(vel_est[0]), float(vel_est[1])))
                if v_norm > 1e-3:
                    perp = np.array([-vel_est[1] / v_norm, vel_est[0] / v_norm], dtype=np.float64)
                    for dist_s in (35.0 * scale, 75.0 * scale, 130.0 * scale):
                        extras_list.append(np.clip(p + perp * dist_s, lo, hi))
                        extras_list.append(np.clip(p - perp * dist_s, lo, hi))

        if float(np.linalg.norm(base_plan.target - center)) > 15.0 * scale:
            extras_list.append(center)

        times = np.asarray(prediction.times, dtype=np.float64)
        hazards = self._build_hazards(prediction, r_player, static_hazards)

        if extras_list:
            extras = np.asarray(extras_list, dtype=np.float64)
            (
                e_scores,
                e_hard,
                e_threat,
                e_wall,
                e_center,
                e_cont,
                hit_radii,
                e_clr,
            ) = self._score_candidates(
                p,
                extras,
                prediction,
                r_player,
                previous_direction,
                static_hazards,
                hazards=hazards,
            )
            if (
                prev_idx_in_extras is not None
                and cfg.target_hysteresis > 0.0
                and not bool(e_hard[prev_idx_in_extras])
                and float(e_clr[prev_idx_in_extras]) >= 6.0 * scale
            ):
                e_scores[prev_idx_in_extras] += cfg.target_hysteresis
            candidates = np.concatenate([base_plan.candidates, extras], axis=0)
            scores = np.concatenate([base_plan.scores, e_scores], axis=0)
            hard_collision = np.concatenate([base_plan.hard_collision, e_hard], axis=0)
            threat_penalty = np.concatenate([base_plan.threat_penalty, e_threat], axis=0)
            wall_penalty = np.concatenate([base_plan.wall_penalty, e_wall], axis=0)
            center_reward = np.concatenate([base_plan.center_reward, e_center], axis=0)
            continuity_bonus = np.concatenate([base_plan.continuity_bonus, e_cont], axis=0)
            min_clearance = np.concatenate([base_plan.min_clearance, e_clr], axis=0)

            # Emergency reflex boost: if every nominal candidate physically
            # collides, re-score extras with 1.45x reflex speed headroom to
            # match panic actuation and find a real escape line.
            if base_is_colliding and np.all(hard_collision):
                saved_speed = self.max_speed_px_s
                try:
                    self.max_speed_px_s = saved_speed * 1.45
                    (
                        r_scores,
                        r_hard,
                        r_threat,
                        r_wall,
                        r_center,
                        r_cont,
                        _r_hit,
                        r_clr,
                    ) = self._score_candidates(
                        p,
                        extras,
                        prediction,
                        r_player,
                        previous_direction,
                        static_hazards,
                        hazards=hazards,
                    )
                finally:
                    self.max_speed_px_s = saved_speed
                if np.any(~r_hard) or float(np.max(r_scores)) > float(np.max(scores)):
                    n_base = base_plan.candidates.shape[0]
                    scores[n_base:] = r_scores
                    hard_collision[n_base:] = r_hard
                    threat_penalty[n_base:] = r_threat
                    wall_penalty[n_base:] = r_wall
                    center_reward[n_base:] = r_center
                    continuity_bonus[n_base:] = r_cont
                    min_clearance[n_base:] = r_clr
        else:
            candidates = base_plan.candidates.copy()
            scores = base_plan.scores.copy()
            hard_collision = base_plan.hard_collision.copy()
            threat_penalty = base_plan.threat_penalty.copy()
            wall_penalty = base_plan.wall_penalty.copy()
            center_reward = base_plan.center_reward.copy()
            continuity_bonus = base_plan.continuity_bonus.copy()
            hit_radii = base_plan.hit_radii.copy()
            min_clearance = base_plan.min_clearance.copy()

        # 2-ply escape-space lookahead only when multiple hazards threaten
        # nearby (trap detection), keeping open-space planning fast and crisp.
        if (
            cfg.escape_weight > 0.0
            and hazards is not None
            and (prediction.n_balls >= 2 or (prediction.n_balls >= 1 and has_static))
            and times.size >= 3
        ):
            safe_idx = np.flatnonzero(~hard_collision)
            pool = safe_idx if safe_idx.size > 0 else np.arange(candidates.shape[0])
            order = pool[np.argsort(scores[pool])[::-1]]
            top_idx = int(order[0])
            if bool(hard_collision[top_idx]) or float(min_clearance[top_idx]) < 85.0 * scale:
                best_score = float(scores[top_idx])
                within = int(np.sum(scores[order] >= best_score - cfg.escape_weight))
                k = min(order.size, max(min(6, order.size), min(8, within)))
                eval_idx = order[:k]
                esc_pen = self._escape_penalties(p, candidates, eval_idx, times, hazards)
                scores[eval_idx] -= esc_pen
                if k < order.size:
                    uneval = order[k:]
                    scores[uneval] = np.minimum(
                        scores[uneval], float(np.min(scores[eval_idx])) - 1e-6
                    )

        # Gentle movement-effort bias keeps calm dodges compact and human-like
        # instead of leaping across the arena when a nearby spot is equally safe.
        move_dist = np.linalg.norm(candidates - p[None, :], axis=1)
        scores -= 0.08 * np.minimum(move_dist / max(220.0 * scale, 1.0), 1.5)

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
