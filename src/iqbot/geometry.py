"""Geometry, monitor and persisted arena calibration helpers."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import GeometrySettings


class ArenaFileError(ValueError):
    """Raised when ``arena.json`` is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class Rect:
    """Axis-aligned integer pixel rectangle; ``right``/``bottom`` are exclusive."""

    left: int
    top: int
    right: int
    bottom: int

    def __post_init__(self) -> None:
        if self.right <= self.left or self.bottom <= self.top:
            raise ValueError(
                f"Rect must have positive size, got "
                f"({self.left}, {self.top}, {self.right}, {self.bottom})"
            )

    @classmethod
    def from_xywh(cls, x: int, y: int, w: int, h: int) -> Rect:
        return cls(int(x), int(y), int(x + w), int(y + h))

    @classmethod
    def from_sequence(cls, values: Sequence[float]) -> Rect:
        if len(values) != 4:
            raise ValueError(f"Expected 4 rectangle values, got {len(values)}")
        return cls(*(round(v) for v in values))

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def center(self) -> tuple[float, float]:
        return ((self.left + self.right) / 2.0, (self.top + self.bottom) / 2.0)

    @property
    def area(self) -> int:
        return self.width * self.height

    def inset(self, pixels: int) -> Rect:
        if pixels < 0:
            raise ValueError("inset must be >= 0")
        return Rect(
            self.left + pixels,
            self.top + pixels,
            self.right - pixels,
            self.bottom - pixels,
        )

    def contains_point(self, x: float, y: float) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom

    def contains_rect(self, other: Rect) -> bool:
        return (
            self.left <= other.left
            and self.top <= other.top
            and other.right <= self.right
            and other.bottom <= self.bottom
        )

    def intersect(self, other: Rect) -> Rect | None:
        left = max(self.left, other.left)
        top = max(self.top, other.top)
        right = min(self.right, other.right)
        bottom = min(self.bottom, other.bottom)
        if right <= left or bottom <= top:
            return None
        return Rect(left, top, right, bottom)

    def to_tuple(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.right, self.bottom)

    def to_list(self) -> list[int]:
        return [self.left, self.top, self.right, self.bottom]


@dataclass(frozen=True)
class MonitorInfo:
    index: int
    rect: Rect
    primary: bool = False

    @property
    def origin(self) -> tuple[int, int]:
        return (self.rect.left, self.rect.top)


@dataclass(frozen=True)
class ArenaGeometry:
    frame_width: int
    frame_height: int
    scale: float
    ball_radius: float
    player_radius: float


def resolve_geometry(width: int, height: int, settings: GeometrySettings) -> ArenaGeometry:
    """Scale known game radii to the calibrated crop's pixel size."""

    scale = width / settings.reference_width
    ball_radius = (
        settings.ball_radius_px
        if settings.ball_radius_px is not None
        else settings.reference_ball_radius * scale
    )
    player_radius = (
        settings.player_radius_px
        if settings.player_radius_px is not None
        else settings.reference_player_radius * scale
    )
    return ArenaGeometry(
        frame_width=width,
        frame_height=height,
        scale=scale,
        ball_radius=float(ball_radius),
        player_radius=float(player_radius),
    )


def find_monitor_for_rect(monitors: Iterable[MonitorInfo], rect: Rect) -> MonitorInfo | None:
    for monitor in monitors:
        if monitor.rect.contains_rect(rect):
            return monitor
    # Be forgiving if the user picked corners exactly on the monitor border.
    cx, cy = rect.center
    for monitor in monitors:
        if monitor.rect.contains_point(cx, cy):
            return monitor
    return None


@dataclass(frozen=True)
class ArenaCalibration:
    """Persisted arena rectangle in physical screen pixels."""

    rect: Rect
    monitor: int
    monitor_rect: Rect | None = None
    method: str = "manual"
    calibrated_at: str = ""
    game_scale: float | None = None

    @classmethod
    def create(
        cls,
        rect: Rect,
        monitor: MonitorInfo,
        method: str,
        game_scale: float | None = None,
    ) -> ArenaCalibration:
        return cls(
            rect=rect,
            monitor=monitor.index,
            monitor_rect=monitor.rect,
            method=method,
            calibrated_at=datetime.now(UTC).isoformat(timespec="seconds"),
            game_scale=game_scale,
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "version": 1,
            "left": self.rect.left,
            "top": self.rect.top,
            "right": self.rect.right,
            "bottom": self.rect.bottom,
            "monitor": self.monitor,
            "method": self.method,
            "calibrated_at": self.calibrated_at,
        }
        if self.monitor_rect is not None:
            data["monitor_rect"] = self.monitor_rect.to_list()
        if self.game_scale is not None:
            data["game_scale"] = self.game_scale
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArenaCalibration:
        try:
            rect = Rect(
                int(data["left"]),
                int(data["top"]),
                int(data["right"]),
                int(data["bottom"]),
            )
            monitor = int(data.get("monitor", 0))
        except (KeyError, TypeError, ValueError) as exc:
            raise ArenaFileError(f"Invalid arena calibration data: {exc}") from exc
        monitor_rect_data = data.get("monitor_rect")
        monitor_rect = None
        if monitor_rect_data is not None:
            try:
                monitor_rect = Rect.from_sequence(monitor_rect_data)
            except (TypeError, ValueError) as exc:
                raise ArenaFileError(f"Invalid monitor_rect: {exc}") from exc
        scale = data.get("game_scale")
        return cls(
            rect=rect,
            monitor=monitor,
            monitor_rect=monitor_rect,
            method=str(data.get("method", "unknown")),
            calibrated_at=str(data.get("calibrated_at", "")),
            game_scale=float(scale) if scale is not None else None,
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> ArenaCalibration:
        source = Path(path)
        if not source.is_file():
            raise ArenaFileError(
                f"Arena calibration not found at {source}. "
                f"Run `python -m iqbot calibrate --auto` or `--manual` first."
            )
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArenaFileError(f"Could not read {source}: {exc}") from exc
        if not isinstance(data, dict):
            raise ArenaFileError(f"{source} must contain a JSON object")
        return cls.from_dict(data)


def validate_calibration(
    calibration: ArenaCalibration, monitors: Sequence[MonitorInfo]
) -> MonitorInfo:
    """Check that a saved arena still fits the monitor it was calibrated on."""

    if not 0 <= calibration.monitor < len(monitors):
        raise ArenaFileError(
            f"Saved arena references monitor {calibration.monitor}, but only "
            f"{len(monitors)} monitor(s) are available. Recalibrate."
        )
    monitor = monitors[calibration.monitor]
    if calibration.monitor_rect is not None and calibration.monitor_rect != monitor.rect:
        raise ArenaFileError(
            "Monitor geometry changed since calibration "
            f"(saved {calibration.monitor_rect.to_tuple()}, now "
            f"{monitor.rect.to_tuple()}). Recalibrate the arena."
        )
    if not monitor.rect.contains_rect(calibration.rect):
        raise ArenaFileError(
            f"Arena {calibration.rect.to_tuple()} lies outside monitor "
            f"{calibration.monitor} {monitor.rect.to_tuple()}. Recalibrate."
        )
    return monitor
