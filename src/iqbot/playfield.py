"""Active playfield geometry for full-arena and ranked half-field modes.

The calibrated crop is always the full 660x540 game canvas.  In ranked 1v1
(and the ranked warm-up) the player's own half is rendered on the right half
of that canvas: the page subtracts ``HW = 330`` logical px from the pointer
before feeding it to the simulation and translates the player's world by
``HW`` when drawing.  Hazards in that mode live only in own logical
coordinates ``x in [0, 330]``: they reflect at the outer right wall
(``x = HW - r``, i.e. the right edge of the calibrated frame) and despawn
past the other three edges.  The player is clamped to own logical
``x in [6, 324]`` and ``y in [0, 540]``.

A :class:`Playfield` describes the active rectangle in frame-local pixels and
the frame-local cursor range the game accepts for it.  For ``full`` the active
rectangle is the whole frame and everything behaves exactly as before.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import VALID_PLAYFIELD_MODES, PlayfieldSettings
from .geometry import ArenaGeometry

# Game kernel constants (logical px, 660x540 reference canvas).
HALF_WIDTH = 330.0
PLAYER_CLAMP_X_MIN = 6.0  # PLAYER_HITBOX + 1
PLAYER_CLAMP_X_MAX = 324.0  # HW - PLAYER_HITBOX - 1
HALF_DESPAWN_MARGIN = 52.0  # BALL_RADIUS + 40, same for every ball

__all__ = [
    "HALF_DESPAWN_MARGIN",
    "HALF_WIDTH",
    "PLAYER_CLAMP_X_MAX",
    "PLAYER_CLAMP_X_MIN",
    "VALID_PLAYFIELD_MODES",
    "Playfield",
    "resolve_playfield",
]


@dataclass(frozen=True)
class Playfield:
    """Active arena rectangle in frame-local pixels (``x1``/``y1`` exclusive)."""

    mode: str
    x0: float
    y0: float
    x1: float
    y1: float
    cursor_x_min: float
    cursor_x_max: float
    cursor_y_min: float
    cursor_y_max: float
    despawn_margin: float = 0.0

    @property
    def is_half(self) -> bool:
        return self.mode in ("right_half", "left_half")

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) * 0.5, (self.y0 + self.y1) * 0.5)

    @property
    def rect(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)

    def clamp_cursor(self, x: float, y: float) -> tuple[float, float]:
        return (
            min(max(float(x), self.cursor_x_min), self.cursor_x_max),
            min(max(float(y), self.cursor_y_min), self.cursor_y_max),
        )

    def int_bounds(self, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
        """Integer pixel crop ``(x0, y0, x1, y1)`` of the active rectangle."""

        x0 = max(0, min(frame_width, round(self.x0)))
        y0 = max(0, min(frame_height, round(self.y0)))
        x1 = max(x0, min(frame_width, round(self.x1)))
        y1 = max(y0, min(frame_height, round(self.y1)))
        return (x0, y0, x1, y1)

    def hazard_int_bounds(self, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
        """Integer pixel crop for hazard detection, padded by ``despawn_margin``.

        In full mode this is the entire frame.  In half-field modes it covers
        the active half plus the opponent-side approach margin so incoming
        hazards are detected before crossing the midline while distant
        opponent-half pixels are skipped.
        """

        if not self.is_half:
            return (0, 0, frame_width, frame_height)
        pad = math.ceil(max(0.0, self.despawn_margin))
        x0 = max(0, min(frame_width, math.floor(self.x0) - pad))
        x1 = max(x0, min(frame_width, math.ceil(self.x1) + pad))
        return (x0, 0, x1, frame_height)


def resolve_playfield(settings: PlayfieldSettings, geometry: ArenaGeometry) -> Playfield:
    """Map the configured playfield mode onto the calibrated frame geometry."""

    mode = settings.mode
    if mode not in VALID_PLAYFIELD_MODES:
        raise ValueError(f"playfield.mode must be one of {VALID_PLAYFIELD_MODES}, got {mode!r}")
    width = float(geometry.frame_width)
    height = float(geometry.frame_height)
    if mode == "full":
        return Playfield(
            mode="full",
            x0=0.0,
            y0=0.0,
            x1=width,
            y1=height,
            cursor_x_min=0.0,
            cursor_x_max=width - 1.0,
            cursor_y_min=0.0,
            cursor_y_max=height - 1.0,
            despawn_margin=0.0,
        )

    scale = float(geometry.scale)
    half = HALF_WIDTH * scale
    x0 = width - half if mode == "right_half" else 0.0
    return Playfield(
        mode=mode,
        x0=x0,
        y0=0.0,
        x1=x0 + half,
        y1=height,
        cursor_x_min=x0 + PLAYER_CLAMP_X_MIN * scale,
        cursor_x_max=x0 + PLAYER_CLAMP_X_MAX * scale,
        cursor_y_min=0.0,
        cursor_y_max=height - 1.0,
        despawn_margin=HALF_DESPAWN_MARGIN * scale,
    )
