from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import iqbot.calibration as calibration_mod
from iqbot.calibration import (
    CalibrationError,
    detect_arena,
    make_manual_calibration,
)

RED_BGR = (62, 46, 255)
BORDER_BGR = (110, 110, 110)
BG_BGR = (20, 18, 18)

ARENA_X, ARENA_Y, ARENA_W, ARENA_H = 80, 70, 440, 360


def synthetic_world(w: int = 700, h: int = 600) -> np.ndarray:
    """Dark 700x600 frame with a thin gray 440x360 arena border and one ball."""

    frame = np.full((h, w, 3), BG_BGR, dtype=np.uint8)
    cv2.rectangle(
        frame,
        (ARENA_X, ARENA_Y),
        (ARENA_X + ARENA_W - 1, ARENA_Y + ARENA_H - 1),
        BORDER_BGR,
        1,
    )
    cv2.circle(frame, (ARENA_X + 200, ARENA_Y + 180), 12, RED_BGR, -1)
    return frame


def test_detect_arena_finds_border_and_insets() -> None:
    frame = synthetic_world()
    det = detect_arena(frame, origin=(100, 80), inset_px=3)
    # Canny + 3x3 dilation expands the 1 px border contour by one pixel on
    # each side; the default 3 px inset then moves the crop 2 px inside.
    local_contour = calibration_mod.Rect(
        ARENA_X - 2, ARENA_Y - 2, ARENA_X + ARENA_W + 2, ARENA_Y + ARENA_H + 2
    )
    assert det.contour_rect == calibration_mod.Rect(
        local_contour.left + 100,
        local_contour.top + 80,
        local_contour.right + 100,
        local_contour.bottom + 80,
    )
    assert det.local_rect == local_contour.inset(3)
    assert det.local_rect == calibration_mod.Rect(81, 71, 519, 429)
    assert det.rect == calibration_mod.Rect(181, 151, 619, 509)
    assert det.aspect == pytest.approx(444 / 364)
    assert det.fill_ratio > 0.99
    assert det.score > 0

    # Zero inset keeps the dilated contour rectangle and maps origin correctly.
    zero = detect_arena(frame, origin=(-20, 35), inset_px=0)
    assert zero.local_rect == local_contour
    assert zero.rect == calibration_mod.Rect(-20 + 78, 35 + 68, -20 + 522, 35 + 432)
    assert zero.rect == zero.contour_rect


def test_detect_arena_accepts_grayscale_and_bgra() -> None:
    frame = synthetic_world()
    ref = detect_arena(frame, inset_px=2).local_rect
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bgra = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
    assert detect_arena(gray, inset_px=2).local_rect == ref
    assert detect_arena(bgra, inset_px=2).local_rect == ref


def test_detect_arena_ignores_wrong_aspect_and_non_rectangular_decoys() -> None:
    frame = np.full((700, 900, 3), BG_BGR, dtype=np.uint8)
    # Disjoint decoys: a larger wrong-aspect rectangle and a big circle both
    # fail the filters.  (Overlapping edges would merge into one contour.)
    cv2.rectangle(frame, (540, 500), (880, 680), BORDER_BGR, 1)  # 341x181, aspect ~1.88
    cv2.circle(frame, (760, 260), 110, BORDER_BGR, 1)  # circular fill ratio ~0.785
    cv2.rectangle(
        frame, (ARENA_X, ARENA_Y), (ARENA_X + ARENA_W - 1, ARENA_Y + ARENA_H - 1), BORDER_BGR, 1
    )
    det = detect_arena(frame, inset_px=3)
    assert det.local_rect == calibration_mod.Rect(81, 71, 519, 429)


def test_detect_arena_errors() -> None:
    with pytest.raises(CalibrationError, match="empty"):
        detect_arena(np.zeros((0, 0, 3), dtype=np.uint8))
    with pytest.raises(CalibrationError, match="empty"):
        detect_arena(None)  # type: ignore[arg-type]
    with pytest.raises(CalibrationError, match="Unsupported"):
        detect_arena(np.zeros((4, 4, 3, 1), dtype=np.uint8))
    with pytest.raises(CalibrationError, match="inset_px"):
        detect_arena(synthetic_world(), inset_px=-1)
    blank = np.full((300, 400, 3), BG_BGR, dtype=np.uint8)
    with pytest.raises(CalibrationError, match="Could not find an arena"):
        detect_arena(blank)

    # An arena whose inset consumes the whole crop is rejected cleanly.
    small = np.full((240, 300, 3), BG_BGR, dtype=np.uint8)
    cv2.rectangle(small, (50, 40), (250, 203), BORDER_BGR, 1)  # 201x164 ~ 1.2256
    with pytest.raises(CalibrationError, match="too small after inset"):
        detect_arena(small, inset_px=100, min_arena_width=100)


def _monitors():
    return [calibration_mod.MonitorInfo(0, calibration_mod.Rect(0, 0, 1000, 800), True)]


def test_auto_calibrate_prefers_browser_window_client_rect(monkeypatch, tmp_path: Path) -> None:
    frame = synthetic_world()  # 700 x 600
    window_rect = calibration_mod.Rect(100, 80, 800, 680)  # exactly 700x600
    captured = calibration_mod.CapturedFrame(frame=frame, timestamp=12.5)
    grab_calls: list[tuple] = []

    def fake_find_window(title: str):
        assert title == "IQMAXXING"
        return window_rect, "IQMAXXING - Test Browser"

    def fake_grab(backend, monitor, region, settings, timeout_s=1.5):
        grab_calls.append((backend, monitor, region, settings, timeout_s))
        return captured

    monkeypatch.setattr(calibration_mod, "find_window_by_title", fake_find_window)
    monkeypatch.setattr(calibration_mod, "grab_single_frame", fake_grab)

    debug_path = tmp_path / "debug" / "cal.png"
    cal, det, cap, probe = calibration_mod.auto_calibrate(
        _monitors(),
        calibration_mod.CalibrationSettings(inset_px=3),
        calibration_mod.CaptureSettings(backend="mss"),
        calibration_mod.GeometrySettings(),
        backend="dxcam",
        debug_image=debug_path,
    )
    assert cap is captured
    assert probe == window_rect
    assert grab_calls == [
        ("dxcam", _monitors()[0], window_rect, calibration_mod.CaptureSettings(backend="mss"), 1.5)
    ]
    assert det.local_rect == calibration_mod.Rect(81, 71, 519, 429)
    assert det.rect == calibration_mod.Rect(181, 151, 619, 509)
    assert det.contour_rect == calibration_mod.Rect(178, 148, 622, 512)
    assert cal.rect == det.rect
    assert cal.monitor == 0
    assert cal.method == "auto"
    assert cal.monitor_rect == _monitors()[0].rect
    assert cal.game_scale == pytest.approx(438 / 660)
    assert cal.calibrated_at
    assert debug_path.is_file()
    annotated = cv2.imread(str(debug_path))
    assert annotated is not None and annotated.shape == frame.shape


def test_auto_calibrate_falls_back_to_full_monitor(monkeypatch) -> None:
    # Full monitor is 1000x800; arena drawn directly inside that frame.
    frame = np.full((800, 1000, 3), BG_BGR, dtype=np.uint8)
    cv2.rectangle(frame, (50, 40), (490, 400), BORDER_BGR, 1)  # 441x361 ~ 1.2216

    seen: list[object] = []

    def fake_grab(backend, monitor, region, settings, timeout_s=1.5):
        seen.append((region, monitor.index, backend))
        return calibration_mod.CapturedFrame(frame=frame, timestamp=1.0)

    monkeypatch.setattr(calibration_mod, "find_window_by_title", lambda _t: None)
    monkeypatch.setattr(calibration_mod, "grab_single_frame", fake_grab)
    cal, det, _cap, probe = calibration_mod.auto_calibrate(
        _monitors(),
        calibration_mod.CalibrationSettings(inset_px=2),
        calibration_mod.CaptureSettings(backend="auto"),
        calibration_mod.GeometrySettings(),
    )
    assert seen == [(_monitors()[0].rect, 0, "auto")]
    assert probe == _monitors()[0].rect
    assert det.rect == det.local_rect
    assert cal.rect.left == 48 + 2 and cal.rect.top == 38 + 2
    assert cal.method == "auto"


def test_auto_calibrate_rejects_window_on_another_monitor_and_uses_full_monitor(
    monkeypatch,
) -> None:
    # Two monitors: primary 0..1000 and secondary 1000..2000.  The browser
    # window is entirely on the secondary monitor, but monitor 0 was requested.
    mons = [
        calibration_mod.MonitorInfo(0, calibration_mod.Rect(0, 0, 1000, 800), True),
        calibration_mod.MonitorInfo(1, calibration_mod.Rect(1000, 0, 2000, 800), False),
    ]
    frame = np.full((800, 1000, 3), BG_BGR, dtype=np.uint8)
    cv2.rectangle(frame, (80, 70), (80 + 440 - 1, 70 + 360 - 1), BORDER_BGR, 1)
    seen: list[object] = []

    monkeypatch.setattr(
        calibration_mod,
        "find_window_by_title",
        lambda _t: (calibration_mod.Rect(1100, 100, 1600, 600), "IQMAXXING - secondary"),
    )

    def fake_grab(backend, monitor, region, settings, timeout_s=1.5):
        seen.append((monitor.index, region))
        return calibration_mod.CapturedFrame(frame=frame, timestamp=1.0)

    monkeypatch.setattr(calibration_mod, "grab_single_frame", fake_grab)
    cal, det, _cap, probe = calibration_mod.auto_calibrate(
        mons,
        calibration_mod.CalibrationSettings(inset_px=3),
        calibration_mod.CaptureSettings(backend="mss"),
        calibration_mod.GeometrySettings(),
        monitor_index=0,
    )
    assert seen == [(0, mons[0].rect)]
    assert probe == mons[0].rect
    assert cal.monitor == 0

    # Explicitly selecting the secondary monitor maps and probes its intersection.
    seen.clear()

    def fake_grab_secondary(backend, monitor, region, settings, timeout_s=1.5):
        seen.append((monitor.index, region))
        f = np.full((500, 500, 3), BG_BGR, dtype=np.uint8)
        cv2.rectangle(f, (40, 70), (40 + 440 - 1, 70 + 360 - 1), BORDER_BGR, 1)
        return calibration_mod.CapturedFrame(frame=f, timestamp=1.0)

    monkeypatch.setattr(calibration_mod, "grab_single_frame", fake_grab_secondary)
    cal2, det2, _cap2, probe2 = calibration_mod.auto_calibrate(
        mons,
        calibration_mod.CalibrationSettings(inset_px=3),
        calibration_mod.CaptureSettings(backend="mss"),
        calibration_mod.GeometrySettings(),
        monitor_index=1,
    )
    assert seen == [(1, calibration_mod.Rect(1100, 100, 1600, 600))]
    assert probe2 == calibration_mod.Rect(1100, 100, 1600, 600)
    assert cal2.monitor == 1
    # Contour local (38, 68, 482, 432); inset 3 => (41, 71, 479, 429).
    assert cal2.rect.left == 1100 + 38 + 3 and cal2.rect.top == 100 + 68 + 3
    assert det2.local_rect == calibration_mod.Rect(41, 71, 479, 429)


def test_auto_calibrate_monitor_index_validation_and_detection_failure(monkeypatch) -> None:
    with pytest.raises(CalibrationError, match="does not exist"):
        calibration_mod.auto_calibrate(
            _monitors(),
            calibration_mod.CalibrationSettings(),
            calibration_mod.CaptureSettings(),
            calibration_mod.GeometrySettings(),
            monitor_index=2,
        )
    monkeypatch.setattr(calibration_mod, "find_window_by_title", lambda _t: None)
    blank = np.full((800, 1000, 3), BG_BGR, dtype=np.uint8)
    monkeypatch.setattr(
        calibration_mod,
        "grab_single_frame",
        lambda *a, **k: calibration_mod.CapturedFrame(frame=blank, timestamp=1.0),
    )
    with pytest.raises(CalibrationError, match="Could not find an arena"):
        calibration_mod.auto_calibrate(
            _monitors(),
            calibration_mod.CalibrationSettings(),
            calibration_mod.CaptureSettings(),
            calibration_mod.GeometrySettings(),
        )


def test_manual_calibration_helper_is_still_available() -> None:
    cal = make_manual_calibration((120, 90), (780, 630), _monitors())
    assert cal.rect == calibration_mod.Rect(120, 90, 780, 630)
    assert cal.game_scale == pytest.approx(1.0)
    assert cal.method == "manual"
