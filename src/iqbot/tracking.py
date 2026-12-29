"""Multi-object red-ball tracking with Hungarian matching and EMA velocity."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .config import TrackingSettings
from .vision import Blob

try:  # SciPy is listed in requirements.txt; keep a tiny fallback for odd envs.
    from scipy.optimize import linear_sum_assignment as _linear_sum_assignment
except Exception:  # pragma: no cover
    _linear_sum_assignment = None  # type: ignore[assignment]


def _greedy_assignment(cost: np.ndarray) -> list[tuple[int, int]]:
    pairs: list[tuple[float, int, int]] = []
    for row in range(cost.shape[0]):
        for col in range(cost.shape[1]):
            if cost[row, col] < 1e8:
                pairs.append((float(cost[row, col]), row, col))
    pairs.sort(key=lambda item: item[0])
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    result: list[tuple[int, int]] = []
    for _, row, col in pairs:
        if row in used_rows or col in used_cols:
            continue
        used_rows.add(row)
        used_cols.add(col)
        result.append((row, col))
    return result


@dataclass
class Track:
    """One tracked hazard ball.  Coordinates are arena-local pixels."""

    track_id: int
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    confirmed: bool
    last_time: float
    hits: int = 1
    misses: int = 0
    age: int = 1
    last_edge: bool = False
    merged_frames: int = 0

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)

    @property
    def velocity(self) -> np.ndarray:
        return np.array([self.vx, self.vy], dtype=np.float64)


class BallTracker:
    def __init__(
        self,
        cfg: TrackingSettings,
        *,
        scale: float = 1.0,
        bounce_bounds: tuple[float | None, float | None, float | None, float | None] | None = None,
    ) -> None:
        self.cfg = cfg
        self._scale = max(0.25, float(scale))
        self._bounce_bounds = bounce_bounds
        self._tracks: list[Track] = []
        self._next_id = 1
        self._last_update_time: float | None = None

    @property
    def tracks(self) -> list[Track]:
        return list(self._tracks)

    def reset(self) -> None:
        """Forget all tracks (IDs stay monotonic across resets)."""

        self._tracks.clear()
        self._last_update_time = None

    def _gate_for_dt(self, dt: float) -> float:
        # A 60 FPS ball moves about half as far per frame at 120 FPS, so shrink
        # the association gate accordingly; floor it to absorb centroid jitter.
        dt = max(dt, 1e-4)
        scale = min(1.0, dt * 60.0)
        gate = self.cfg.gate_px_at_60fps * self._scale * scale
        return float(
            np.clip(
                gate,
                self.cfg.min_gate_px * self._scale,
                self.cfg.max_gate_px * self._scale,
            )
        )

    def update(self, detections: Sequence[Blob], timestamp: float) -> list[Track]:
        cfg = self.cfg
        dt = 0.0
        if self._last_update_time is not None:
            dt = timestamp - self._last_update_time
            if dt < 0.0 or dt > cfg.reset_gap_s:
                # A large stutter makes constant-velocity extrapolation
                # meaningless; restart tracking rather than poison velocities.
                self._tracks.clear()
                dt = 0.0
        self._last_update_time = timestamp
        effective_dt = dt if dt > 0.0 else 1.0 / 60.0

        old_tracks = self._tracks
        n_old = len(old_tracks)
        n_new = len(detections)
        matched_old: set[int] = set()
        matched_new: set[int] = set()

        if n_old and n_new:
            pred_xy = np.empty((n_old, 2), dtype=np.float64)
            old_r = np.empty((n_old,), dtype=np.float64)
            for row, t in enumerate(old_tracks):
                if t.confirmed:
                    extrap_dt = min(max(timestamp - t.last_time, 0.0), cfg.reset_gap_s)
                    pred_xy[row, 0] = t.x + t.vx * extrap_dt
                    pred_xy[row, 1] = t.y + t.vy * extrap_dt
                else:
                    pred_xy[row, 0] = t.x
                    pred_xy[row, 1] = t.y
                old_r[row] = t.radius
            new_xy = np.array([[d.cx, d.cy] for d in detections], dtype=np.float64)
            new_r = np.array([d.radius for d in detections], dtype=np.float64)
            dist = np.linalg.norm(pred_xy[:, None, :] - new_xy[None, :, :], axis=2)
            base_gate = self._gate_for_dt(effective_dt)
            gates = np.array(
                [base_gate * (1.0 + 0.5 * t.misses) for t in old_tracks],
                dtype=np.float64,
            )
            big = 1e9
            cost = dist + 1.2 * np.abs(old_r[:, None] - new_r[None, :])
            gated_cost = np.where(dist <= gates[:, None], cost, big)
            if _linear_sum_assignment is not None:
                rows, cols = _linear_sum_assignment(gated_cost)
                pairs = list(zip(rows.tolist(), cols.tolist(), strict=True))
            else:  # pragma: no cover
                pairs = _greedy_assignment(gated_cost)

            for row, col in pairs:
                if gated_cost[row, col] >= big:
                    continue
                track = old_tracks[row]
                det = detections[col]
                elapsed = timestamp - track.last_time
                if elapsed < 1e-4:
                    # Duplicate or non-monotonic capture timestamp: fall back
                    # to the frame interval instead of dividing by ~1e-4 and
                    # spiking the velocity estimate.
                    elapsed = max(effective_dt, 1e-4)
                raw_vx = (det.cx - track.x) / elapsed
                raw_vy = (det.cy - track.y) / elapsed
                max_speed = 1800.0 * self._scale
                raw_speed = math.hypot(raw_vx, raw_vy)
                speed_clamped = raw_speed > max_speed
                if speed_clamped and raw_speed > 1e-9:
                    clamp_scale = max_speed / raw_speed
                    raw_vx *= clamp_scale
                    raw_vy *= clamp_scale

                was_edge = track.last_edge
                near_other_track = False
                for r2 in range(n_old):
                    if r2 == row:
                        continue
                    if math.hypot(
                        pred_xy[row, 0] - pred_xy[r2, 0],
                        pred_xy[row, 1] - pred_xy[r2, 1],
                    ) < 2.8 * (track.radius + old_tracks[r2].radius):
                        near_other_track = True
                        break
                near_other_det = False
                for c2 in range(n_new):
                    if c2 == col:
                        continue
                    if math.hypot(
                        new_xy[col, 0] - new_xy[c2, 0],
                        new_xy[col, 1] - new_xy[c2, 1],
                    ) < 2.6 * (det.radius + detections[c2].radius):
                        near_other_det = True
                        break

                radius_jump = track.confirmed and det.radius > 1.32 * track.radius
                merged_blob = radius_jump and near_other_track and track.merged_frames < 2
                crowded = merged_blob or near_other_track or near_other_det

                if merged_blob:
                    # Brief unsplit overlapping blob: hold velocity and radius frozen.
                    track.merged_frames += 1
                else:
                    track.merged_frames = 0
                    if radius_jump and not near_other_track:
                        # Isolated giant-ball swap or real radius change: re-seed cleanly.
                        track.radius = det.radius
                        track.vx = raw_vx
                        track.vy = raw_vy
                    elif not track.confirmed:
                        # Second observation: this raw difference is the first
                        # usable velocity estimate, so seed the EMA with it.
                        track.vx = raw_vx
                        track.vy = raw_vy
                        track.confirmed = True
                    elif was_edge and not det.touches_edge and not crowded and elapsed >= 0.008:
                        # Shed clipped-crescent velocity bias on first full interior frame.
                        track.vx = raw_vx
                        track.vy = raw_vy
                    else:
                        a = cfg.velocity_ema_alpha
                        # Time-normalized EMA so smoothing is consistent across FPS;
                        # equals cfg.velocity_ema_alpha exactly at 60 FPS (elapsed=1/60).
                        alpha_eff = 1.0 if a >= 1.0 else 1.0 - (1.0 - a) ** (elapsed * 60.0)
                        snap = cfg.bounce_snap_speed_px_s * self._scale
                        can_snap = (
                            snap > 0.0 and elapsed >= 0.008 and not crowded and not speed_clamped
                        )

                        snapped_x = False
                        snapped_y = False
                        if self._bounce_bounds is not None and not crowded and elapsed >= 0.008:
                            bx_lo, bx_hi, by_lo, by_hi = self._bounce_bounds
                            prox = 2.5 * max(track.radius, det.radius)
                            if (
                                bx_hi is not None
                                and max(track.x, det.cx) >= bx_hi - prox
                                and track.vx > 0.0
                                and raw_vx < 0.0
                            ):
                                if 0.7 * abs(track.vx) <= abs(raw_vx) <= 1.6 * abs(track.vx):
                                    track.vx = raw_vx
                                else:
                                    track.vx = -abs(track.vx)
                                snapped_x = True
                            elif (
                                bx_lo is not None
                                and min(track.x, det.cx) <= bx_lo + prox
                                and track.vx < 0.0
                                and raw_vx > 0.0
                            ):
                                if 0.7 * abs(track.vx) <= abs(raw_vx) <= 1.6 * abs(track.vx):
                                    track.vx = raw_vx
                                else:
                                    track.vx = abs(track.vx)
                                snapped_x = True

                            if (
                                by_hi is not None
                                and max(track.y, det.cy) >= by_hi - prox
                                and track.vy > 0.0
                                and raw_vy < 0.0
                            ):
                                if 0.7 * abs(track.vy) <= abs(raw_vy) <= 1.6 * abs(track.vy):
                                    track.vy = raw_vy
                                else:
                                    track.vy = -abs(track.vy)
                                snapped_y = True
                            elif (
                                by_lo is not None
                                and min(track.y, det.cy) <= by_lo + prox
                                and track.vy < 0.0
                                and raw_vy > 0.0
                            ):
                                if 0.7 * abs(track.vy) <= abs(raw_vy) <= 1.6 * abs(track.vy):
                                    track.vy = raw_vy
                                else:
                                    track.vy = abs(track.vy)
                                snapped_y = True

                        if not snapped_x and (
                            can_snap
                            and raw_vx * track.vx < 0.0
                            and abs(raw_vx) >= snap
                            and abs(track.vx) >= snap
                            and 0.45 <= abs(raw_vx) / abs(track.vx) <= 2.2
                        ):
                            track.vx = raw_vx
                            snapped_x = True
                        if not snapped_y and (
                            can_snap
                            and raw_vy * track.vy < 0.0
                            and abs(raw_vy) >= snap
                            and abs(track.vy) >= snap
                            and 0.45 <= abs(raw_vy) / abs(track.vy) <= 2.2
                        ):
                            track.vy = raw_vy
                            snapped_y = True

                        if not snapped_x or not snapped_y:
                            dv = math.hypot(raw_vx - track.vx, raw_vy - track.vy)
                            eff_a = alpha_eff
                            if crowded:
                                eff_a = 0.20 * alpha_eff
                            elif (
                                track.hits >= 3
                                and not (snapped_x or snapped_y)
                                and dv > 950.0 * self._scale
                            ):
                                eff_a = 0.15 * alpha_eff
                            if not snapped_x:
                                track.vx = eff_a * raw_vx + (1.0 - eff_a) * track.vx
                            if not snapped_y:
                                track.vy = eff_a * raw_vy + (1.0 - eff_a) * track.vy

                    if not (radius_jump and not near_other_track):
                        ar = cfg.radius_ema_alpha
                        track.radius = ar * det.radius + (1.0 - ar) * track.radius
                track.x = det.cx
                track.y = det.cy
                track.last_time = timestamp
                track.last_edge = det.touches_edge
                track.hits += 1
                track.age += 1
                track.misses = 0
                matched_old.add(row)
                matched_new.add(col)

        # Unmatched old tracks get a short grace period.
        survivors: list[Track] = []
        for row, track in enumerate(old_tracks):
            if row in matched_old:
                survivors.append(track)
                continue
            track.misses += 1
            if track.misses <= cfg.max_missed_frames:
                survivors.append(track)

        # Unmatched new blobs start as unconfirmed tracks (velocity unknown).
        for col, det in enumerate(detections):
            if col in matched_new:
                continue
            survivors.append(
                Track(
                    track_id=self._next_id,
                    x=det.cx,
                    y=det.cy,
                    vx=0.0,
                    vy=0.0,
                    radius=det.radius,
                    confirmed=False,
                    last_time=timestamp,
                    hits=1,
                    misses=0,
                    age=1,
                    last_edge=det.touches_edge,
                )
            )
            self._next_id += 1

        self._tracks = survivors
        return list(survivors)
