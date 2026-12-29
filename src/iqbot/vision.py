"""Fast colour masking and connected-component blob extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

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


@dataclass(frozen=True)
class TelegraphZone:
    """A faint hollow warning ring/telegraph marker before hazards spawn."""

    cx: float
    cy: float
    radius: float
    area: int


@dataclass
class FrameDetections:
    hazards: list[Blob]
    player: PlayerObservation | None
    telegraphs: list[TelegraphZone] = field(default_factory=list)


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


def _split_merged_component(
    sub_mask: np.ndarray,
    *,
    left: int,
    top: int,
    ox: int,
    oy: int,
    full_w: int,
    full_h: int,
    min_area: int,
    edge_radius: float,
) -> list[Blob] | None:
    """Split a large connected component using distance-transform peaks.

    Returns ``None`` when fewer than two distinct peaks are found so a single
    giant circular ball stays untouched.
    """

    dist = cv2.distanceTransform(sub_mask, cv2.DIST_L2, 5)
    k = max(3, int(round(0.65 * edge_radius)) | 1)
    kernel = np.ones((k, k), dtype=np.uint8)
    dilated = cv2.dilate(dist, kernel)
    peak_mask = ((dist == dilated) & (dist >= 0.45 * edge_radius)).astype(np.uint8)
    n_peaks, _peak_labels, _peak_stats, peak_centroids = cv2.connectedComponentsWithStats(
        peak_mask, connectivity=8
    )
    if n_peaks <= 2:
        return None

    candidates: list[tuple[float, float, float]] = []
    for p_label in range(1, n_peaks):
        px = float(peak_centroids[p_label, 0])
        py = float(peak_centroids[p_label, 1])
        iy = max(0, min(sub_mask.shape[0] - 1, int(round(py))))
        ix = max(0, min(sub_mask.shape[1] - 1, int(round(px))))
        peak_val = float(dist[iy, ix])
        if peak_val >= 0.45 * edge_radius:
            candidates.append((peak_val, px, py))
    if len(candidates) < 2:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    min_sep = 0.65 * edge_radius
    kept: list[tuple[float, float, float]] = []
    for peak_val, px, py in candidates:
        if all(math.hypot(px - kx, py - ky) >= min_sep for _, kx, ky in kept):
            kept.append((peak_val, px, py))
    if len(kept) < 2:
        return None

    blobs: list[Blob] = []
    for peak_val, px, py in kept:
        cx = ox + left + px
        cy = oy + top + py
        r_est = max(float(peak_val), 1.0)
        b_left = max(0, int(math.floor(cx - r_est)))
        b_top = max(0, int(math.floor(cy - r_est)))
        b_right = min(full_w, int(math.ceil(cx + r_est)))
        b_bottom = min(full_h, int(math.ceil(cy + r_est)))
        b_touches_edge = b_left <= 0 or b_top <= 0 or b_right >= full_w or b_bottom >= full_h
        radius = max(float(peak_val), float(edge_radius)) if b_touches_edge else float(peak_val)
        area = max(min_area, int(round(math.pi * radius * radius)))
        blobs.append(
            Blob(
                cx=cx,
                cy=cy,
                area=area,
                radius=radius,
                left=b_left,
                top=b_top,
                width=max(1, b_right - b_left),
                height=max(1, b_bottom - b_top),
                touches_edge=b_touches_edge,
            )
        )
    return blobs


def extract_blobs(
    mask: np.ndarray,
    min_area: int,
    edge_radius: float | None = None,
    *,
    origin: tuple[int, int] = (0, 0),
    full_shape: tuple[int, int] | None = None,
    split_merged: bool = False,
) -> list[Blob]:
    """Extract centroids, areas and radii from a binary mask.

    ``edge_radius`` overrides the area-derived radius when a blob's bounding
    box touches the crop edge, because a partially visible ball would
    otherwise have an underestimated hitbox.  When ``origin`` and
    ``full_shape`` are provided, returned coordinates and edge checks are in
    full-frame coordinates.  When ``split_merged`` is enabled, oversized
    components with multiple distance-transform peaks are split into separate
    blobs.
    """

    height, width = mask.shape[:2]
    ox, oy = int(origin[0]), int(origin[1])
    if full_shape is None:
        full_h, full_w = oy + height, ox + width
    else:
        full_h, full_w = int(full_shape[0]), int(full_shape[1])

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    split_area_threshold = (
        1.28 * math.pi * (float(edge_radius) ** 2)
        if split_merged and edge_radius is not None and edge_radius > 0
        else math.inf
    )
    blobs: list[Blob] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        if area >= split_area_threshold and edge_radius is not None:
            sub_mask = (labels[top : top + h, left : left + w] == label).astype(np.uint8)
            split_blobs = _split_merged_component(
                sub_mask,
                left=left,
                top=top,
                ox=ox,
                oy=oy,
                full_w=full_w,
                full_h=full_h,
                min_area=min_area,
                edge_radius=float(edge_radius),
            )
            if split_blobs is not None:
                blobs.extend(split_blobs)
                continue

        global_left = ox + left
        global_top = oy + top
        touches_edge = (
            global_left <= 0
            or global_top <= 0
            or global_left + w >= full_w
            or global_top + h >= full_h
        )
        radius = (
            float(edge_radius)
            if touches_edge and edge_radius is not None
            else math.sqrt(area / math.pi)
        )
        blobs.append(
            Blob(
                cx=ox + float(centroids[label, 0]),
                cy=oy + float(centroids[label, 1]),
                area=area,
                radius=radius,
                left=global_left,
                top=global_top,
                width=w,
                height=h,
                touches_edge=touches_edge,
            )
        )
    return blobs


def telegraph_mask(
    frame: np.ndarray,
    cfg: VisionSettings,
    *,
    solid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Faint-red telegraph mask excluding solid coral-red hazard balls."""

    _check_frame(frame)
    b = frame[:, :, 0]
    g = frame[:, :, 1]
    r = frame[:, :, 2]
    r16 = r.astype(np.int16)
    faint = (
        (r > int(cfg.telegraph_min_r))
        & ((r16 - g.astype(np.int16)) > int(cfg.telegraph_min_r_minus_g))
        & ((r16 - b.astype(np.int16)) > int(cfg.telegraph_min_r_minus_b))
    )
    solid = (red_mask(frame, cfg) if solid_mask is None else solid_mask) > 0
    return (faint & ~solid).astype(np.uint8)


def extract_telegraphs(
    frame: np.ndarray,
    cfg: VisionSettings,
    expected_ball_radius: float,
    bounds: tuple[int, int, int, int] | None = None,
    *,
    solid_mask: np.ndarray | None = None,
) -> list[TelegraphZone]:
    """Extract hollow faint-red warning ring/telegraph markers."""

    if not cfg.detect_telegraphs:
        return []
    frame_h, frame_w = frame.shape[:2]
    if bounds is None:
        bx0, by0, bx1, by1 = 0, 0, frame_w, frame_h
    else:
        bx0 = max(0, min(frame_w, int(bounds[0])))
        by0 = max(0, min(frame_h, int(bounds[1])))
        bx1 = max(bx0, min(frame_w, int(bounds[2])))
        by1 = max(by0, min(frame_h, int(bounds[3])))
        if bx1 <= bx0 or by1 <= by0:
            return []
    roi = (
        frame
        if (bx0 == 0 and by0 == 0 and bx1 == frame_w and by1 == frame_h)
        else frame[by0:by1, bx0:bx1]
    )
    mask = telegraph_mask(roi, cfg, solid_mask=solid_mask)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    zones: list[TelegraphZone] = []
    min_r = 0.5 * max(float(expected_ball_radius), 1.0)
    max_r = 6.0 * max(float(expected_ball_radius), 1.0)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < cfg.telegraph_min_area:
            continue
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        if h <= 0 or abs((w / float(h)) - 1.0) > 0.45:
            continue
        fill = area / float(max(w * h, 1))
        if fill > cfg.telegraph_max_fill:
            continue
        radius = 0.5 * max(w, h)
        if not (min_r <= radius <= max_r):
            continue
        zones.append(
            TelegraphZone(
                cx=bx0 + float(centroids[label, 0]),
                cy=by0 + float(centroids[label, 1]),
                radius=radius,
                area=area,
            )
        )
    return zones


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
    hazard_bounds: tuple[int, int, int, int] | None = None,
) -> FrameDetections:
    """Run both masks and extract hazards + the player from one BGR frame."""

    frame_h, frame_w = frame.shape[:2]
    if hazard_bounds is None:
        hx0, hy0, hx1, hy1 = 0, 0, frame_w, frame_h
    else:
        hx0 = max(0, min(frame_w, int(hazard_bounds[0])))
        hy0 = max(0, min(frame_h, int(hazard_bounds[1])))
        hx1 = max(hx0, min(frame_w, int(hazard_bounds[2])))
        hy1 = max(hy0, min(frame_h, int(hazard_bounds[3])))
    full_hazard = hx0 == 0 and hy0 == 0 and hx1 == frame_w and hy1 == frame_h
    if hx1 <= hx0 or hy1 <= hy0:
        hazards: list[Blob] = []
        telegraphs: list[TelegraphZone] = []
    else:
        hazard_roi = frame if full_hazard else frame[hy0:hy1, hx0:hx1]
        # Scale minimum blob area on zoomed screens to reject tiny red specks.
        eff_min_area = (
            max(
                cfg.min_blob_area,
                int(round(cfg.min_blob_area * (expected_ball_radius / 12.0) ** 2)),
            )
            if expected_ball_radius > 14.0
            else cfg.min_blob_area
        )
        use_stride = (
            expected_ball_radius >= 18.0
            and not cfg.detect_telegraphs
            and (hx1 - hx0) * (hy1 - hy0) >= 1_200_000
            and (hx1 - hx0) >= 64
            and (hy1 - hy0) >= 64
        )
        if use_stride:
            sub_roi = hazard_roi[::2, ::2]
            r_mask = red_mask(sub_roi, cfg)
            sub_blobs = extract_blobs(
                r_mask,
                max(5, eff_min_area // 4),
                edge_radius=expected_ball_radius * 0.5,
                origin=(0, 0),
                full_shape=(sub_roi.shape[0], sub_roi.shape[1]),
                split_merged=cfg.split_merged_blobs,
            )
            hazards: list[Blob] = []
            for b in sub_blobs:
                g_left = hx0 + b.left * 2
                g_top = hy0 + b.top * 2
                g_w = max(1, b.width * 2)
                g_h = max(1, b.height * 2)
                touches_edge = (
                    g_left <= 0 or g_top <= 0 or g_left + g_w >= frame_w or g_top + g_h >= frame_h
                )
                hazards.append(
                    Blob(
                        cx=hx0 + b.cx * 2.0,
                        cy=hy0 + b.cy * 2.0,
                        area=b.area * 4,
                        radius=float(expected_ball_radius) if touches_edge else b.radius * 2.0,
                        left=g_left,
                        top=g_top,
                        width=g_w,
                        height=g_h,
                        touches_edge=touches_edge,
                    )
                )
            telegraphs: list[TelegraphZone] = []
        else:
            r_mask = red_mask(hazard_roi, cfg)
            hazards = extract_blobs(
                r_mask,
                eff_min_area,
                edge_radius=expected_ball_radius,
                origin=(hx0, hy0),
                full_shape=(frame_h, frame_w),
                split_merged=cfg.split_merged_blobs,
            )
            telegraphs = (
                extract_telegraphs(
                    frame,
                    cfg,
                    expected_ball_radius=expected_ball_radius,
                    bounds=None if full_hazard else (hx0, hy0, hx1, hy1),
                    solid_mask=r_mask,
                )
                if cfg.detect_telegraphs
                else []
            )
    player = _extract_player_fast(
        frame,
        cfg,
        expected_player_radius=expected_player_radius,
        fallback_player=fallback_player,
        fallback_radius=fallback_radius,
        player_bounds=player_bounds,
    )
    return FrameDetections(hazards=hazards, player=player, telegraphs=telegraphs)
