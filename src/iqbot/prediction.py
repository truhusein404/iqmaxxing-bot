"""Constant-velocity look-ahead trajectories for tracked hazard balls."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .config import PredictionSettings
from .tracking import Track

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids an import cycle
    from .playfield import Playfield


@dataclass
class Prediction:
    """Predicted ball positions for every look-ahead time step.

    Shapes: ``positions`` is (balls, times, 2), ``valid`` is (balls, times),
    ``radii`` / ``confirmed`` are (balls,).  Invalid entries mean a ball has
    despawned past the border (despawn mode); their positions are ignored.
    """

    times: np.ndarray
    positions: np.ndarray
    valid: np.ndarray
    radii: np.ndarray
    confirmed: np.ndarray
    track_ids: np.ndarray
    # Positions at tau = 0 (the tracked positions).  Used by the planner to
    # check the path from the current position to the first prediction sample
    # continuously instead of only at discrete future samples.
    starts: np.ndarray | None = None
    # Speed magnitudes (px/s) per tracked ball at tau = 0 (0.0 for tentative).
    speeds: np.ndarray | None = None

    @property
    def n_balls(self) -> int:
        return int(self.positions.shape[0])

    @property
    def n_steps(self) -> int:
        return int(self.positions.shape[1])


def _reflect_axis(pos: np.ndarray, vel: np.ndarray, lo, hi) -> None:
    """Reflect overshoot on one axis in place and negate velocity.

    ``lo``/``hi`` may be scalars or per-ball arrays (giant balls have a larger
    radius, so their allowed centre range is narrower).  ``pos``/``vel`` are
    modified in place, including when they are column views of a 2-D array.
    """

    pos = np.asarray(pos)
    vel = np.asarray(vel)
    lo_a = np.broadcast_to(np.asarray(lo, dtype=np.float64), pos.shape)
    hi_a = np.broadcast_to(np.asarray(hi, dtype=np.float64), pos.shape)
    degenerate = hi_a <= lo_a
    if np.any(degenerate):
        # Arena narrower than 2*margin: centre the ball and reverse velocity.
        pos[degenerate] = 0.5 * (lo_a[degenerate] + hi_a[degenerate])
        vel[degenerate] = -vel[degenerate]
    active = ~degenerate
    # Multiple reflections only matter for absurd speeds/steps; a few loops
    # make the helper exact even then.
    for _ in range(4):
        below = active & (pos < lo_a)
        above = active & (pos > hi_a)
        if not (np.any(below) or np.any(above)):
            break
        if np.any(below):
            pos[below] = 2.0 * lo_a[below] - pos[below]
            vel[below] = -vel[below]
        if np.any(above):
            pos[above] = 2.0 * hi_a[above] - pos[above]
            vel[above] = -vel[above]


def _reflect_high(pos: np.ndarray, vel: np.ndarray, hi) -> None:
    """Reflect only at an upper bound, in place (half-field right edge).

    Mirrors the game kernel's half-field rule: a ball beyond ``hi`` with an
    outward (positive) velocity is reflected and its velocity negated; a ball
    already beyond ``hi`` moving inward is simply clamped to the edge.
    """

    pos = np.asarray(pos)
    vel = np.asarray(vel)
    hi_a = np.broadcast_to(np.asarray(hi, dtype=np.float64), pos.shape)
    for _ in range(4):
        above = pos > hi_a
        if not np.any(above):
            break
        outward = above & (vel > 0.0)
        inward = above & ~outward
        if np.any(outward):
            pos[outward] = 2.0 * hi_a[outward] - pos[outward]
            vel[outward] = -vel[outward]
        if np.any(inward):
            pos[inward] = hi_a[inward]


class BallPredictor:
    def __init__(self, cfg: PredictionSettings) -> None:
        self.cfg = cfg
        if cfg.horizon_s < cfg.step_s:
            raise ValueError("prediction.horizon_s must be >= prediction.step_s")
        n_steps = max(1, int(np.floor(cfg.horizon_s / cfg.step_s + 1e-9)))
        self.times = cfg.step_s * np.arange(1, n_steps + 1, dtype=np.float64)

    def predict(
        self,
        tracks: Sequence[Track],
        arena_width: float,
        arena_height: float,
        ball_radius: float,
        *,
        playfield: Playfield | None = None,
        now: float | None = None,
        lead_s: float | None = None,
    ) -> Prediction:
        """Predict hazard paths.

        With the default ``full`` playfield (or ``playfield=None``) the
        configured ``despawn``/``bounce`` mode applies over the whole frame.
        For a half playfield (ranked 1v1) the game's half-field physics are
        used regardless of ``bounce_mode``: hazards reflect only at the active
        right edge (``playfield.x1 - r``) and despawn once they pass
        ``playfield.despawn_margin`` beyond the active left/top/bottom edges.

        When ``now`` is supplied, confirmed tracks with missed frames are
        advanced by ``now - track.last_time`` (clamped to 0.15 s) before
        ``tau = 0``.  ``lead_s`` (default ``cfg.latency_lead_s``) projects
        every confirmed track forward by an additional capture/render latency
        lead time.
        """

        n_balls = len(tracks)
        n_steps = int(self.times.size)
        positions = np.empty((n_balls, n_steps, 2), dtype=np.float64)
        valid = np.ones((n_balls, n_steps), dtype=bool)
        if n_balls == 0:
            return Prediction(
                times=self.times.copy(),
                positions=positions,
                valid=valid,
                radii=np.empty((0,), dtype=np.float64),
                confirmed=np.empty((0,), dtype=bool),
                track_ids=np.empty((0,), dtype=np.int64),
                starts=np.empty((0, 2), dtype=np.float64),
                speeds=np.empty((0,), dtype=np.float64),
            )

        radii = np.array([t.radius for t in tracks], dtype=np.float64)
        confirmed = np.array([t.confirmed for t in tracks], dtype=bool)
        ids = np.array([t.track_id for t in tracks], dtype=np.int64)
        cur = np.array([[t.x, t.y] for t in tracks], dtype=np.float64)
        vel = np.array([[t.vx, t.vy] for t in tracks], dtype=np.float64)
        # A one-frame-old ball has no trustworthy direction yet: hold it still
        # and let the planner inflate its safety margin until frame two.
        vel[~confirmed] = 0.0
        speeds = np.hypot(vel[:, 0], vel[:, 1])

        half = playfield is not None and playfield.is_half
        bounce = (not half) and self.cfg.bounce_mode == "bounce"
        # Per-ball effective radius: giant balls are larger than the standard
        # R_ball and therefore bounce/despawn slightly earlier near the walls.
        margin = np.maximum(float(ball_radius), radii)

        if half:
            assert playfield is not None
            x0 = float(playfield.x0)
            x1 = float(playfield.x1)
            # The game despawns half-field hazards a fixed BALL_RADIUS + 40 px
            # beyond the active field, not at a radius-dependent margin.
            despawn = max(float(playfield.despawn_margin), 0.0)

        # Advance confirmed tracks across missed-frame occlusion and/or latency lead.
        eff_lead = max(0.0, self.cfg.latency_lead_s if lead_s is None else float(lead_s))
        dt0 = np.zeros((n_balls,), dtype=np.float64)
        for i, tr in enumerate(tracks):
            if not confirmed[i]:
                continue
            extra = eff_lead
            if now is not None and tr.misses > 0:
                extra += min(max(0.0, float(now) - tr.last_time), 0.15)
            dt0[i] = extra
        if np.any(dt0 > 0.0):
            cur += vel * dt0[:, None]
            if half:
                _reflect_high(cur[:, 0], vel[:, 0], x1 - margin)
            elif bounce:
                _reflect_axis(cur[:, 0], vel[:, 0], margin, arena_width - margin)
                _reflect_axis(cur[:, 1], vel[:, 1], margin, arena_height - margin)

        starts = cur.copy()
        alive = np.ones((n_balls,), dtype=bool)
        prev_tau = 0.0

        for k, tau in enumerate(self.times):
            dt = float(tau - prev_tau)
            cur += vel * dt
            if half:
                # Half field: bounce at the outer right wall, open elsewhere.
                _reflect_high(cur[:, 0], vel[:, 0], x1 - margin)
                inside = (
                    (cur[:, 0] >= x0 - despawn)
                    & (cur[:, 0] <= x1 + despawn)
                    & (cur[:, 1] >= -despawn)
                    & (cur[:, 1] <= arena_height + despawn)
                )
                alive &= inside
                valid[:, k] = alive
            elif bounce:
                _reflect_axis(cur[:, 0], vel[:, 0], margin, arena_width - margin)
                _reflect_axis(cur[:, 1], vel[:, 1], margin, arena_height - margin)
            else:
                inside = (
                    (cur[:, 0] >= -margin)
                    & (cur[:, 0] <= arena_width + margin)
                    & (cur[:, 1] >= -margin)
                    & (cur[:, 1] <= arena_height + margin)
                )
                alive &= inside
                valid[:, k] = alive
            positions[:, k, :] = cur
            prev_tau = float(tau)

        return Prediction(
            times=self.times.copy(),
            positions=positions,
            valid=valid,
            radii=radii,
            confirmed=confirmed,
            track_ids=ids,
            starts=starts,
            speeds=speeds,
        )
