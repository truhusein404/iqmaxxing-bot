"""Arena calibration: auto edge/contour detection and F8/F9 manual corners."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .capture import CapturedFrame, grab_single_frame
from .config import CalibrationSettings, CaptureSettings, GeometrySettings
from .geometry import (
    ArenaCalibration,
    MonitorInfo,
    Rect,
    find_monitor_for_rect,
)
from .winapi import (
    IS_WINDOWS,
    VK_ESCAPE,
    VK_F8,
    VK_F9,
    find_window_by_title,
    get_cursor_pos,
    wait_for_any_key,
    wait_for_key_release,
)

logger = logging.getLogger(__name__)


class CalibrationError(RuntimeError):
    """Raised when the arena cannot be located or validated."""


class CalibrationCancelled(CalibrationError):
    """Raised when the user presses ESC during manual calibration."""


@dataclass(frozen=True)
class ArenaDetection:
    rect: Rect  # final inset arena, in screen coordinates
    local_rect: Rect  # final inset arena, in the captured probe frame
    contour_rect: Rect  # un-inset contour bounding box, in screen coordinates
    aspect: float
    fill_ratio: float
    score: float


def detect_arena(
    frame_bgr: np.ndarray,
    origin: tuple[int, int] = (0, 0),
    *,
    expected_aspect: float = 660.0 / 540.0,
    aspect_tolerance: float = 0.08,
    inset_px: int = 3,
    canny_low: int = 40,
    canny_high: int = 120,
    min_arena_width: int = 160,
) -> ArenaDetection:
    """Locate the thin gray arena border and return the inner crop rectangle.

    Pipeline: grayscale -> slight blur -> Canny -> dilate (closes the 1 px
    border into a continuous band) -> external contours -> keep rectangular,
    correctly-proportioned candidates -> largest wins -> inset.
    """

    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        raise CalibrationError("Calibration frame is empty")
    if int(inset_px) < 0:
        raise CalibrationError("inset_px must be >= 0")
    if frame_bgr.ndim == 2:
        gray = frame_bgr
    elif frame_bgr.ndim == 3:
        if frame_bgr.shape[2] == 4:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(frame_bgr[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        raise CalibrationError(f"Unsupported calibration frame shape {frame_bgr.shape}")

    blurred = cv2.GaussianBlur(gray, (3, 3), 0.0)
    edges = cv2.Canny(blurred, canny_low, canny_high)
    kernel = np.ones((3, 3), dtype=np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    contours, _hierarchy = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    frame_h, frame_w = gray.shape[:2]
    min_height = max(40.0, min_arena_width / expected_aspect * 0.6)
    best: tuple[float, int, int, int, int, float, float] | None = None
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < min_arena_width or h < min_height:
            continue
        area = float(cv2.contourArea(contour))
        if area <= 0.0:
            continue
        aspect = w / float(h)
        rel_error = abs(aspect / expected_aspect - 1.0)
        if rel_error > aspect_tolerance:
            continue
        fill_ratio = area / float(w * h)
        # Axis-aligned rectangles fill their bounding box almost completely;
        # circles (~0.785) and irregular shapes fall below this threshold.
        if fill_ratio < 0.88:
            continue
        score = area * (1.0 - rel_error)
        if best is None or score > best[0]:
            best = (score, x, y, w, h, aspect, fill_ratio)

    if best is None:
        raise CalibrationError(
            "Could not find an arena rectangle with aspect "
            f"{expected_aspect:.3f} (+/-{aspect_tolerance:.0%}). Make sure the "
            "game field is fully visible, then try manual calibration."
        )

    score, x, y, w, h, aspect, fill_ratio = best
    if x <= 0 or y <= 0 or x + w >= frame_w or y + h >= frame_h:
        # A contour touching the probe frame edge is usually not the arena
        # border (which sits inside the canvas), so be cautious but still
        # allow it if it passed all checks above.
        logger.warning("Detected arena contour touches the probe frame edge; verify calibration")

    contour_local = Rect(x, y, x + w, y + h)
    inset = int(inset_px)
    if w - 2 * inset < 16 or h - 2 * inset < 16:
        raise CalibrationError("Detected arena rectangle is too small after inset")
    local_rect = contour_local.inset(inset)
    ox, oy = int(origin[0]), int(origin[1])
    contour_rect = Rect(ox + x, oy + y, ox + x + w, oy + y + h)
    final_rect = Rect(
        ox + local_rect.left,
        oy + local_rect.top,
        ox + local_rect.right,
        oy + local_rect.bottom,
    )
    return ArenaDetection(
        rect=final_rect,
        local_rect=local_rect,
        contour_rect=contour_rect,
        aspect=float(aspect),
        fill_ratio=float(fill_ratio),
        score=float(score),
    )


def make_manual_calibration(
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    monitors: Sequence[MonitorInfo],
    geometry: GeometrySettings | None = None,
    apply_inset: int = 0,
) -> ArenaCalibration:
    """Build a calibration from two cursor positions (inner arena corners)."""

    geometry = geometry or GeometrySettings()
    left, top = int(top_left[0]), int(top_left[1])
    right, bottom = int(bottom_right[0]), int(bottom_right[1])
    if right <= left or bottom <= top:
        raise CalibrationError(
            "Bottom-right corner must be right of and below the top-left corner "
            f"(got top-left=({left}, {top}), bottom-right=({right}, {bottom}))"
        )
    rect = Rect(left, top, right, bottom)
    if apply_inset:
        rect = rect.inset(int(apply_inset))
    monitor = next((m for m in monitors if m.rect.contains_rect(rect)), None)
    if monitor is None:
        raise CalibrationError("The two calibration corners are not on the same monitor")
    return ArenaCalibration.create(
        rect=rect,
        monitor=monitor,
        method="manual",
        game_scale=rect.width / geometry.reference_width,
    )


def run_manual_calibration(
    monitors: Sequence[MonitorInfo],
    geometry: GeometrySettings | None = None,
) -> ArenaCalibration:
    """Interactive two-hotkey manual calibration."""

    if not IS_WINDOWS:
        print("Global hotkeys are unavailable on this platform; enter coordinates manually.")
        try:
            tl = tuple(int(v) for v in input("Top-left inner corner (x,y): ").split(","))
            br = tuple(int(v) for v in input("Bottom-right inner corner (x,y): ").split(","))
        except (ValueError, EOFError) as exc:
            raise CalibrationError(f"Invalid coordinates: {exc}") from exc
        return make_manual_calibration(tl[:2], br[:2], monitors, geometry)

    print("Manual arena calibration")
    print("  1. Put the OS cursor on the TOP-LEFT inner corner of the gray arena border.")
    print("  2. Press F8.")
    print("  3. Put the cursor on the BOTTOM-RIGHT inner corner of the gray border.")
    print("  4. Press F9.  (ESC cancels at any time.)")

    while True:
        print("Waiting for F8 (top-left), ESC to cancel ...")
        vk = wait_for_any_key((VK_F8, VK_ESCAPE), wait_release=False)
        if vk == VK_ESCAPE:
            raise CalibrationCancelled("Calibration cancelled")
        p1 = get_cursor_pos()
        wait_for_key_release(VK_F8)
        print(f"  top-left recorded: {p1}")

        print("Waiting for F9 (bottom-right), ESC to cancel ...")
        vk = wait_for_any_key((VK_F9, VK_ESCAPE), wait_release=False)
        if vk == VK_ESCAPE:
            raise CalibrationCancelled("Calibration cancelled")
        p2 = get_cursor_pos()
        wait_for_key_release(VK_F9)
        print(f"  bottom-right recorded: {p2}")

        try:
            return make_manual_calibration(p1, p2, monitors, geometry)
        except CalibrationError as exc:
            print(f"  {exc}\n  Please try again (or press ESC to cancel).")


def auto_calibrate(
    monitors: Sequence[MonitorInfo],
    calibration_cfg: CalibrationSettings,
    capture_cfg: CaptureSettings,
    geometry_cfg: GeometrySettings,
    *,
    backend: str | None = None,
    monitor_index: int | None = None,
    window_title: str | None = None,
    use_window: bool = True,
    debug_image: str | Path | None = None,
) -> tuple[ArenaCalibration, ArenaDetection, CapturedFrame, Rect]:
    """Grab the browser window (or monitor), detect the arena, persist it.

    The returned detection uses screen coordinates, as does the calibration.
    """

    if monitor_index is not None and not 0 <= monitor_index < len(monitors):
        raise CalibrationError(
            f"Monitor {monitor_index} does not exist (available: 0..{len(monitors) - 1})"
        )

    chosen_monitor_index = monitor_index
    probe_rect: Rect | None = None
    grabbed_title: str | None = None
    title_query = window_title if window_title is not None else calibration_cfg.window_title

    if use_window and title_query:
        found = find_window_by_title(title_query)
        if found is not None:
            window_rect, found_title = found
            if chosen_monitor_index is None:
                containing = find_monitor_for_rect(monitors, window_rect)
                if containing is None:
                    raise CalibrationError("Could not map the browser window to a monitor")
                chosen_monitor_index = containing.index
            monitor_rect = monitors[chosen_monitor_index].rect
            inter = window_rect.intersect(monitor_rect)
            if (
                inter is not None
                and inter.width >= calibration_cfg.min_arena_width
                and inter.height >= 120
            ):
                probe_rect = inter
                grabbed_title = found_title
            else:
                logger.warning(
                    "Browser window '%s' is not on monitor %d; probing the full monitor instead",
                    found_title,
                    chosen_monitor_index,
                )
        else:
            logger.warning(
                "No visible window title containing '%s' found; probing the full monitor",
                title_query,
            )

    if chosen_monitor_index is None:
        chosen_monitor_index = 0
    monitor = monitors[chosen_monitor_index]
    if probe_rect is None:
        probe_rect = monitor.rect

    capture_backend = backend or capture_cfg.backend
    logger.info(
        "Calibration probe: monitor %d, region %s%s",
        chosen_monitor_index,
        probe_rect.to_tuple(),
        f", window '{grabbed_title}'" if grabbed_title else "",
    )
    captured = grab_single_frame(capture_backend, monitor, probe_rect, capture_cfg)
    expected_aspect = geometry_cfg.reference_width / geometry_cfg.reference_height
    detection = detect_arena(
        captured.frame,
        origin=(probe_rect.left, probe_rect.top),
        expected_aspect=expected_aspect,
        aspect_tolerance=calibration_cfg.aspect_tolerance,
        inset_px=calibration_cfg.inset_px,
        canny_low=calibration_cfg.canny_low,
        canny_high=calibration_cfg.canny_high,
        min_arena_width=calibration_cfg.min_arena_width,
    )
    if not monitor.rect.contains_rect(detection.rect):
        raise CalibrationError(
            f"Detected arena {detection.rect.to_tuple()} does not fit monitor "
            f"{chosen_monitor_index} {monitor.rect.to_tuple()}"
        )

    calibration = ArenaCalibration.create(
        rect=detection.rect,
        monitor=monitor,
        method="auto",
        game_scale=detection.rect.width / geometry_cfg.reference_width,
    )

    if debug_image is not None:
        debug = np.ascontiguousarray(captured.frame.copy())
        ox, oy = probe_rect.left, probe_rect.top
        # Contour box in yellow, final inner crop in green.
        cv2.rectangle(
            debug,
            (detection.contour_rect.left - ox, detection.contour_rect.top - oy),
            (detection.contour_rect.right - ox - 1, detection.contour_rect.bottom - oy - 1),
            (0, 220, 255),
            2,
        )
        cv2.rectangle(
            debug,
            (detection.local_rect.left, detection.local_rect.top),
            (detection.local_rect.right - 1, detection.local_rect.bottom - 1),
            (0, 255, 0),
            2,
        )
        cv2.putText(
            debug,
            f"arena {detection.rect.width}x{detection.rect.height} aspect={detection.aspect:.3f}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        target = Path(debug_image)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(target), debug):
            raise CalibrationError(f"Could not write debug image {target}")

    return calibration, detection, captured, probe_rect
