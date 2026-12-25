from __future__ import annotations

import json
from pathlib import Path

import pytest

from iqbot.calibration import CalibrationError, make_manual_calibration
from iqbot.config import GeometrySettings
from iqbot.geometry import (
    ArenaCalibration,
    ArenaFileError,
    MonitorInfo,
    Rect,
    find_monitor_for_rect,
    resolve_geometry,
    validate_calibration,
)


def _monitors() -> list[MonitorInfo]:
    return [
        MonitorInfo(0, Rect(0, 0, 1920, 1080), True),
        MonitorInfo(1, Rect(-1280, 0, 0, 1024), False),
    ]


def test_rect_basics() -> None:
    r = Rect.from_xywh(10, 20, 100, 50)
    assert r.to_tuple() == (10, 20, 110, 70)
    assert r.width == 100 and r.height == 50
    assert r.center == (60.0, 45.0)
    assert r.contains_point(10, 20)
    assert not r.contains_point(110, 70)  # right/bottom are exclusive
    assert r.inset(3) == Rect(13, 23, 107, 67)
    assert Rect.from_sequence([1, 2, 3.4, 5.6]) == Rect(1, 2, 3, 6)
    assert r.intersect(Rect(100, 60, 200, 100)) == Rect(100, 60, 110, 70)
    assert r.intersect(Rect(200, 200, 300, 300)) is None
    with pytest.raises(ValueError):
        Rect(5, 5, 5, 10)
    with pytest.raises(ValueError):
        r.inset(-1)


def test_resolve_geometry_scales_with_width() -> None:
    g = resolve_geometry(1320, 1080, GeometrySettings())
    assert g.scale == pytest.approx(2.0)
    assert g.ball_radius == pytest.approx(24.0)
    assert g.player_radius == pytest.approx(12.0)

    custom = resolve_geometry(660, 540, GeometrySettings(ball_radius_px=15.0, player_radius_px=7.0))
    assert custom.ball_radius == 15.0
    assert custom.player_radius == 7.0


def test_manual_calibration_and_monitor_mapping() -> None:
    monitors = _monitors()
    cal = make_manual_calibration((100, 120), (760, 660), monitors)
    assert cal.rect == Rect(100, 120, 760, 660)
    assert cal.monitor == 0
    assert cal.method == "manual"
    assert cal.game_scale == pytest.approx(1.0)
    assert cal.calibrated_at
    assert validate_calibration(cal, monitors).index == 0

    # Left monitor has negative coordinates.
    cal_left = make_manual_calibration((-1000, 50), (-340, 590), monitors)
    assert cal_left.monitor == 1

    with pytest.raises(CalibrationError, match="right of and below"):
        make_manual_calibration((500, 500), (400, 600), monitors)
    with pytest.raises(CalibrationError, match="same monitor"):
        make_manual_calibration((-100, 100), (500, 500), monitors)


def test_find_monitor_for_rect_uses_center_fallback() -> None:
    monitors = _monitors()
    # Slightly overhanging the right edge is still attributed by its center.
    rect = Rect(1800, 100, 2000, 400)
    assert find_monitor_for_rect(monitors, rect).index == 0
    assert find_monitor_for_rect(monitors, Rect(5000, 5000, 5100, 5100)) is None


def test_calibration_round_trip_and_errors(tmp_path: Path) -> None:
    monitors = _monitors()
    cal = ArenaCalibration.create(
        Rect(100, 150, 760, 690), monitors[0], method="auto", game_scale=1.0
    )
    path = cal.save(tmp_path / "nested" / "arena.json")
    assert path.is_file()
    loaded = ArenaCalibration.load(path)
    assert loaded == cal
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert data["monitor_rect"] == [0, 0, 1920, 1080]

    with pytest.raises(ArenaFileError, match="not found"):
        ArenaCalibration.load(tmp_path / "missing.json")

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ArenaFileError, match="Could not read"):
        ArenaCalibration.load(bad)
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(ArenaFileError, match="JSON object"):
        ArenaCalibration.load(bad)
    bad.write_text(json.dumps({"left": 10, "top": 10, "right": 5, "bottom": 20}), encoding="utf-8")
    with pytest.raises(ArenaFileError, match="Invalid arena"):
        ArenaCalibration.load(bad)


def test_validate_calibration_detects_changed_monitor(tmp_path: Path) -> None:
    monitors = _monitors()
    cal = ArenaCalibration.create(Rect(100, 150, 760, 690), monitors[0], method="auto")
    # Same monitor index but different resolution/layout.
    moved = [MonitorInfo(0, Rect(0, 0, 2560, 1440), True), monitors[1]]
    with pytest.raises(ArenaFileError, match="Monitor geometry changed"):
        validate_calibration(cal, moved)
    with pytest.raises(ArenaFileError, match="only 2 monitor"):
        validate_calibration(ArenaCalibration(rect=Rect(10, 10, 200, 200), monitor=3), monitors)
    outside = ArenaCalibration(rect=Rect(1800, 900, 2000, 1000), monitor=0)
    with pytest.raises(ArenaFileError, match="lies outside monitor"):
        validate_calibration(outside, monitors)
