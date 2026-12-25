"""Fast colour masking and connected-component blob extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import VisionSettings

_PI_4 = math.pi / 4.0


class VisionError(ValueError):
    """Raised for unusable frame shapes or colour modes."""


@dataclass(frozen=True)
class Blob:
    """A connected foreground blob in arena-local pixel coordinates."""

    cx: float
    cy: float
    area: int
    radius: float
    left: int
    top: int
    width: int
    height: int
    touches_edge: bool


@dataclass(frozen=True)
class PlayerObservation:
    x: float
    y: float
    radius: float
    area: int
    touches_edge: bool = False
    fallback: bool = False


@dataclass
class FrameDetections:
    hazards: list[Blob]
    player: PlayerObservation | None


def _check_frame(frame: np.ndarray) -> None:
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
        raise VisionError(
            f"Expected an H x W x 3 BGR NumPy array, got {getattr(frame, 'shape', None)}"
        )


def red_mask_bgr(frame: np.ndarray, cfg: VisionSettings) -> np.ndarray:
    """Coral-red hazard mask using vectorised BGR channel math.

    Coral red has a strong R channel and much weaker G/B channels.  The
    default thresholds are equal, which lets us factor the rule as
    ``R > 165 and R > max(G, B) + 55``.  Working in uint8 avoids allocating
    three full-frame int16 copies; the overflow guard (``max(G, B) <= 200``)
    keeps the unsigned addition exact.  Unequal thresholds use a safe int16
    path so the function stays general.
    """

    _check_frame(frame)
    b = frame[:, :, 0]
    g = frame[:, :, 1]
    r = frame[:, :, 2]
    min_r = int(cfg.red_min_r)
    og = int(cfg.red_min_r_minus_g)
    ob = int(cfg.red_min_r_minus_b)
    if min_r > 255 or og > 255 or ob > 255:
        return np.zeros(frame.shape[:2], dtype=np.uint8)

    if og == ob:
        if og == 0:
            worst = np.maximum(g, b)
            mask = (r > min_r) & (r > worst)
        else:
            worst = np.maximum(g, b)
            # m + og must not wrap: m <= 255 - og.  At m + og == 255 the
            # strict comparison against R <= 255 is false anyway.
            limit = 255 - og
            mask = (r > min_r) & (worst <= limit) & (r > (worst + np.uint8(og)))
        return mask.astype(np.uint8, copy=False)

    r16 = r.astype(np.int16)
    mask = (r > min_r) & ((r16 - g.astype(np.int16)) > og) & ((r16 - b.astype(np.int16)) > ob)
    return mask.astype(np.uint8, copy=False)


def red_mask_hsv(frame: np.ndarray, cfg: VisionSettings) -> np.ndarray:
    """HSV alternative for the red hazard mask."""

    _check_frame(frame)
    hsv = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    hue_ok = (h <= cfg.hsv_h_low_max) | (h >= cfg.hsv_h_high_min)
    mask = hue_ok & (s > cfg.hsv_min_s) & (v > cfg.hsv_min_v)
    return mask.astype(np.uint8, copy=False)


def red_mask(frame: np.ndarray, cfg: VisionSettings) -> np.ndarray:
    if cfg.red_mode == "bgr":
        return red_mask_bgr(frame, cfg)
    if cfg.red_mode == "hsv":
        return red_mask_hsv(frame, cfg)
    raise VisionError(f"Unknown red_mode {cfg.red_mode!r}")


def white_mask(frame: np.ndarray, cfg: VisionSettings) -> np.ndarray:
    """Pure-white player mask; low-saturation halo/rings/watermarks fail it."""

    _check_frame(frame)
    threshold = int(cfg.white_min)
    shape = frame.shape[:2]
    if threshold >= 255:
        return np.zeros(shape, dtype=np.uint8)
    if threshold < 0:
        return np.full(shape, 255, dtype=np.uint8)
    # Strict ``B, G, R > threshold`` -> inclusive OpenCV range [threshold+1, 255].
    low = threshold + 1
    return cv2.inRange(frame[:, :, :3], (low, low, low), (255, 255, 255))


def extract_blobs(
    mask: np.ndarray,
    min_area: int,
    edge_radius: float | None = None,
) -> list[Blob]:
    """Extract centroids, areas and radii from a binary mask.

    ``edge_radius`` overrides the area-derived radius when a blob's bounding
    box touches the crop edge, because a partially visible ball would
    otherwise have an underestimated hitbox.
    """

    height, width = mask.shape[:2]
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    del labels  # only needed so OpenCV can label the components
    blobs: list[Blob] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        touches_edge = left <= 0 or top <= 0 or left + w >= width or top + h >= height
        radius = (
            float(edge_radius)
            if touches_edge and edge_radius is not None
            else math.sqrt(area / math.pi)
        )
        blobs.append(
            Blob(
                cx=float(centroids[label, 0]),
                cy=float(centroids[label, 1]),
                area=area,
                radius=radius,
                left=left,
                top=top,
                width=w,
                height=h,
                touches_edge=touches_edge,
            )
        )
    return blobs


def _fallback_player(
    fallback_player: tuple[float, float] | None,
    fallback_radius: float | None,
    expected_player_radius: float,
) -> PlayerObservation | None:
    if fallback_player is None:
        return None
    return PlayerObservation(
        x=float(fallback_player[0]),
        y=float(fallback_player[1]),
        radius=float(fallback_radius if fallback_radius is not None else expected_player_radius),
        area=0,
        touches_edge=False,
        fallback=True,
    )


def extract_player(
    mask: np.ndarray,
    cfg: VisionSettings,
    expected_player_radius: float,
    fallback_player: tuple[float, float] | None = None,
    fallback_radius: float | None = None,
    *,
    origin: tuple[int, int] = (0, 0),
    full_shape: tuple[int, int] | None = None,
) -> PlayerObservation | None:
    """Pick the player's solid white circular core.

    White popups/text inside the arena can also pass the brightness threshold,
    so candidates are filtered for roundness/fill and scored by how close
    their size is to the known player radius.  When a fallback (the last
    commanded cursor position) is known, blobs far away are ignored and the
    nearest plausible blob wins.  If the cursor occludes the dot completely,
    the fallback itself is returned.

    ``mask`` may be a region of the full frame: ``origin`` is its top-left
    offset and ``full_shape`` is the full ``(height, width)`` used to decide
    whether a blob touches the arena crop edge.  Returned coordinates are
    always full-frame arena-local pixels, and ``fallback_player`` is expected
    in those same coordinates.
    """

    height, width = mask.shape[:2]
    ox, oy = int(origin[0]), int(origin[1])
    if full_shape is None:
        full_h, full_w = oy + height, ox + width
    else:
        full_h, full_w = int(full_shape[0]), int(full_shape[1])
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    del labels

    best: tuple[float, float, float, float, float, int, bool] | None = None
    expected = max(float(expected_player_radius), 1e-6)
    max_jump = float(cfg.player_fallback_max_jump_px)

    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < cfg.min_player_area:
            continue
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        fill = area / float(max(w * h, 1))
        if fill < cfg.player_min_fill:
            continue
        aspect = w / float(max(h, 1))
        if abs(aspect - 1.0) > cfg.player_aspect_deviation:
            continue
        global_left = ox + left
        global_top = oy + top
        touches_edge = (
            global_left <= 0
            or global_top <= 0
            or global_left + w >= full_w
            or global_top + h >= full_h
        )
        radius = expected if touches_edge else math.sqrt(area / math.pi)
        if not touches_edge and not (0.35 * expected <= radius <= 2.2 * expected):
            continue

        cx = ox + float(centroids[label, 0])
        cy = oy + float(centroids[label, 1])
        # A full anti-aliased disc has fill close to pi/4.  Text glyphs tend to
        # be thinner, less square and/or the wrong radius.
        shape_cost = (
            abs(radius - expected) / expected
            + 2.5 * max(0.0, _PI_4 - fill)
            + 0.6 * abs(aspect - 1.0)
        )
        if fallback_player is not None:
            dist = math.hypot(cx - fallback_player[0], cy - fallback_player[1])
            if dist > max_jump:
                continue
            cost = dist / max(10.0, 4.0 * expected) + 0.8 * shape_cost
        else:
            cost = shape_cost
        if best is None or cost < best[0]:
            best = (cost, cx, cy, radius, fill, area, touches_edge)

    if best is None:
        return _fallback_player(fallback_player, fallback_radius, expected_player_radius)

    _, cx, cy, radius, _fill, area, touches_edge = best
    return PlayerObservation(
        x=cx,
        y=cy,
        radius=radius,
        area=area,
        touches_edge=touches_edge,
        fallback=False,
    )


def _extract_player_fast(
    frame: np.ndarray,
    cfg: VisionSettings,
    expected_player_radius: float,
    fallback_player: tuple[float, float] | None,
    fallback_radius: float | None,
    player_bounds: tuple[int, int, int, int] | None = None,
) -> PlayerObservation | None:
    """White-dot extraction, using a local ROI when the cursor is known.

    In the live game the white dot sits at the OS pointer, and the bot always
    has a fallback from the last commanded cursor position.  Any candidate
    farther than ``player_fallback_max_jump_px`` is rejected anyway, so only a
    window around that fallback can contain the player.  Running the white
    mask + connected components on that window instead of the whole arena
    saves roughly 0.8 ms per frame.  Without a fallback the full frame is
    scanned.

    ``player_bounds`` optionally restricts the search to a pixel rectangle
    ``(x0, y0, x1, y1)`` of the frame (the active half in ranked 1v1, where
    the opponent's white dot is rendered in the other half).  Blobs clipped by
    those bounds are not treated as touching the arena crop edge.
    """

    frame_h, frame_w = frame.shape[:2]
    if player_bounds is None:
        bx0, by0, bx1, by1 = 0, 0, frame_w, frame_h
    else:
        bx0 = max(0, min(frame_w, int(player_bounds[0])))
        by0 = max(0, min(frame_h, int(player_bounds[1])))
        bx1 = max(bx0, min(frame_w, int(player_bounds[2])))
        by1 = max(by0, min(frame_h, int(player_bounds[3])))
        if bx1 <= bx0 or by1 <= by0:
            return _fallback_player(fallback_player, fallback_radius, expected_player_radius)
    full_bounds = bx0 == 0 and by0 == 0 and bx1 == frame_w and by1 == frame_h

    if fallback_player is None:
        if full_bounds:
            mask = white_mask(frame, cfg)
            return extract_player(
                mask,
                cfg,
                expected_player_radius=expected_player_radius,
                fallback_player=None,
                fallback_radius=fallback_radius,
            )
        mask = white_mask(frame[by0:by1, bx0:bx1], cfg)
        return extract_player(
            mask,
            cfg,
            expected_player_radius=expected_player_radius,
            fallback_player=None,
            fallback_radius=fallback_radius,
            origin=(bx0, by0),
            full_shape=(frame_h, frame_w),
        )

    fx, fy = float(fallback_player[0]), float(fallback_player[1])
    margin = (
        float(cfg.player_fallback_max_jump_px) + 2.5 * max(float(expected_player_radius), 4.0) + 8.0
    )
    x0 = max(bx0, math.floor(fx - margin))
    y0 = max(by0, math.floor(fy - margin))
    x1 = min(bx1, math.ceil(fx + margin) + 1)
    y1 = min(by1, math.ceil(fy + margin) + 1)
    if x1 <= x0 or y1 <= y0:
        return _fallback_player(fallback_player, fallback_radius, expected_player_radius)
    # For a window that covers almost everything, skip the slice overhead.
    if full_bounds and (x1 - x0) * (y1 - y0) >= 0.8 * frame_w * frame_h:
        mask = white_mask(frame, cfg)
        return extract_player(
            mask,
            cfg,
            expected_player_radius=expected_player_radius,
            fallback_player=fallback_player,
            fallback_radius=fallback_radius,
            full_shape=(frame_h, frame_w),
        )
    roi_mask = white_mask(frame[y0:y1, x0:x1], cfg)
    return extract_player(
        roi_mask,
        cfg,
        expected_player_radius=expected_player_radius,
        fallback_player=fallback_player,
        fallback_radius=fallback_radius,
        origin=(x0, y0),
        full_shape=(frame_h, frame_w),
    )


def extract_frame(
    frame: np.ndarray,
    cfg: VisionSettings,
    expected_ball_radius: float,
    expected_player_radius: float,
    fallback_player: tuple[float, float] | None = None,
    fallback_radius: float | None = None,
    player_bounds: tuple[int, int, int, int] | None = None,
) -> FrameDetections:
    """Run both masks and extract hazards + the player from one BGR frame."""

    hazards = extract_blobs(
        red_mask(frame, cfg), cfg.min_blob_area, edge_radius=expected_ball_radius
    )
    player = _extract_player_fast(
        frame,
        cfg,
        expected_player_radius=expected_player_radius,
        fallback_player=fallback_player,
        fallback_radius=fallback_radius,
        player_bounds=player_bounds,
    )
    return FrameDetections(hazards=hazards, player=player)
