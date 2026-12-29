"""Typed configuration for the IQMAXXING bot.

Every tunable lives in a small dataclass so the runtime loop never reads magic
numbers.  Values come from ``config.toml`` (optional) and fall back to the
defaults below.
"""

from __future__ import annotations

import tomllib
import types
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

VALID_CAPTURE_BACKENDS = ("auto", "dxcam", "bettercam", "mss")
VALID_RED_MODES = ("bgr", "hsv")
VALID_BOUNCE_MODES = ("despawn", "bounce")
VALID_PLAYFIELD_MODES = ("full", "right_half", "left_half")
VALID_ACTUATION_MODES = ("absolute", "relative")


class ConfigError(ValueError):
    """Raised when a TOML config file is malformed or has unknown keys."""


@dataclass
class GeometrySettings:
    """How game units map to captured pixels.

    The unmodified game renders a 660x540 arena with 12 px balls and a 6 px
    visible player dot.  The browser scales that uniformly (``K``); deriving
    radii from the measured crop width keeps the bot correct at any zoom.
    """

    reference_width: float = 660.0
    reference_height: float = 540.0
    reference_ball_radius: float = 12.0
    reference_player_radius: float = 6.0
    ball_radius_px: float | None = None
    player_radius_px: float | None = None


@dataclass
class VisionSettings:
    red_mode: str = "bgr"  # "bgr" (fast) or "hsv"
    red_min_r: int = 165
    red_min_r_minus_g: int = 55
    red_min_r_minus_b: int = 55
    hsv_h_low_max: int = 12
    hsv_h_high_min: int = 168
    hsv_min_s: int = 110
    hsv_min_v: int = 120
    white_min: int = 225
    min_blob_area: int = 20
    min_player_area: int = 6
    player_min_fill: float = 0.62
    player_aspect_deviation: float = 0.5
    player_fallback_max_jump_px: float = 90.0
    split_merged_blobs: bool = True
    detect_telegraphs: bool = False
    telegraph_min_r: int = 110
    telegraph_min_r_minus_g: int = 30
    telegraph_min_r_minus_b: int = 30
    telegraph_min_area: int = 40
    telegraph_max_fill: float = 0.55


@dataclass
class TrackingSettings:
    gate_px_at_60fps: float = 65.0
    min_gate_px: float = 20.0
    max_gate_px: float = 110.0
    max_missed_frames: int = 2
    velocity_ema_alpha: float = 0.4
    radius_ema_alpha: float = 0.35
    reset_gap_s: float = 0.15
    uncertain_margin_px: float = 20.0
    bounce_snap_speed_px_s: float = 220.0


@dataclass
class PredictionSettings:
    horizon_s: float = 0.85
    step_s: float = 0.05
    bounce_mode: str = "despawn"  # "despawn" or "bounce"
    latency_lead_s: float = 0.0


@dataclass
class PlayfieldSettings:
    """Which part of the calibrated canvas is the player's active arena.

    ``full`` is the normal 660x540 solo arena.  ``right_half`` is ranked 1v1
    (and the ranked warm-up): the player's own half is rendered on the right
    half of the full canvas, hazards bounce at the outer right wall and despawn
    past the other three edges.  ``left_half`` is the mirrored DUAL/replay
    layout where the own half is on the left and the midline is the bounce
    edge.
    """

    mode: str = "full"  # "full", "right_half" or "left_half"


@dataclass
class PlanningSettings:
    safety_margin_px: float = 10.0
    ring_radii: tuple[float, ...] = (25.0, 65.0, 120.0)
    ring_angles: tuple[int, ...] = (18, 20, 24)
    wall_pad_px: float | None = None  # default: max(player_radius + 6, 12)
    hard_penalty: float = 1_000_000.0
    threat_weight: float = 40.0
    threat_decay_per_s: float = 2.0
    wall_clearance_px: float = 78.0
    wall_penalty_weight: float = 11.0
    corner_penalty_multiplier: float = 2.0
    center_weight: float = 0.6
    continuity_weight: float = 0.25
    target_hysteresis: float = 0.03
    escape_weight: float = 12.0
    escape_probe_radius_px: float = 48.0
    refine_tight_clearance_px: float = 38.0


@dataclass
class ActuationSettings:
    """Time-based cursor servo, shared with the planner's player model.

    Movement toward the target is a first-order response (time constant
    ``response_s``) clamped to ``max_speed_px_s``.  Both limits are per second,
    so the same config produces the same cursor speed at 60, 144 or 240 FPS.
    """

    mode: str = "absolute"  # "absolute" (recommended) or "relative"
    max_speed_px_s: float = 1500.0
    response_s: float = 0.016
    in_game_sensitivity: float = 1.0
    smooth_hz: int = 240


@dataclass
class HumanizeSettings:
    enabled: bool = True
    jitter_px: float = 0.8
    jitter_correlation_s: float = 0.18
    speed_variation: float = 0.04
    response_variation: float = 0.05
    update_s: float = 0.25
    inertia_s: float = 0.008
    arc_strength: float = 0.025
    calm_speed_scale: float = 0.95
    panic_speed_scale: float = 1.45
    panic_response_scale: float = 0.45
    idle_settle_px: float = 3.0
    target_smooth_s: float = 0.008


@dataclass
class CaptureSettings:
    backend: str = "auto"  # "auto", "dxcam", "bettercam" or "mss"
    target_fps: int = 240
    output_index: int | None = None  # explicit DXcam/BetterCam output, rarely needed


@dataclass
class CalibrationSettings:
    window_title: str = "IQMAXXING"
    aspect_tolerance: float = 0.08
    inset_px: int = 3
    canny_low: int = 40
    canny_high: int = 120
    min_arena_width: int = 160


@dataclass
class BotConfig:
    geometry: GeometrySettings = field(default_factory=GeometrySettings)
    vision: VisionSettings = field(default_factory=VisionSettings)
    tracking: TrackingSettings = field(default_factory=TrackingSettings)
    prediction: PredictionSettings = field(default_factory=PredictionSettings)
    playfield: PlayfieldSettings = field(default_factory=PlayfieldSettings)
    planner: PlanningSettings = field(default_factory=PlanningSettings)
    actuation: ActuationSettings = field(default_factory=ActuationSettings)
    humanize: HumanizeSettings = field(default_factory=HumanizeSettings)
    capture: CaptureSettings = field(default_factory=CaptureSettings)
    calibration: CalibrationSettings = field(default_factory=CalibrationSettings)

    def validate(self) -> None:
        errors: list[str] = []
        g, v, t, p, pl = (
            self.geometry,
            self.vision,
            self.tracking,
            self.prediction,
            self.planner,
        )
        a, h, c, cal = (
            self.actuation,
            self.humanize,
            self.capture,
            self.calibration,
        )

        if g.reference_width <= 0 or g.reference_height <= 0:
            errors.append("geometry.reference_width/height must be positive")
        if g.reference_ball_radius <= 0 or g.reference_player_radius <= 0:
            errors.append("geometry reference radii must be positive")
        for name in ("ball_radius_px", "player_radius_px"):
            value = getattr(g, name)
            if value is not None and value <= 0:
                errors.append(f"geometry.{name} must be positive when set")

        if v.red_mode not in VALID_RED_MODES:
            errors.append("vision.red_mode must be 'bgr' or 'hsv'")
        for name in (
            "red_min_r",
            "red_min_r_minus_g",
            "red_min_r_minus_b",
            "hsv_h_low_max",
            "hsv_h_high_min",
            "hsv_min_s",
            "hsv_min_v",
            "white_min",
            "min_blob_area",
            "min_player_area",
            "telegraph_min_r",
            "telegraph_min_r_minus_g",
            "telegraph_min_r_minus_b",
            "telegraph_min_area",
        ):
            if getattr(v, name) < 0:
                errors.append(f"vision.{name} must be >= 0")
        if not 0.0 <= v.player_min_fill <= 1.0:
            errors.append("vision.player_min_fill must be in [0, 1]")
        if not 0.0 <= v.player_aspect_deviation < 1.0:
            errors.append("vision.player_aspect_deviation must be in [0, 1)")
        if v.player_fallback_max_jump_px <= 0:
            errors.append("vision.player_fallback_max_jump_px must be > 0")
        if not 0.0 < v.telegraph_max_fill <= 1.0:
            errors.append("vision.telegraph_max_fill must be in (0, 1]")

        if t.gate_px_at_60fps <= 0 or t.min_gate_px <= 0 or t.max_gate_px < t.min_gate_px:
            errors.append("tracking gate distances are invalid")
        if t.max_missed_frames < 0:
            errors.append("tracking.max_missed_frames must be >= 0")
        if not 0.0 < t.velocity_ema_alpha <= 1.0:
            errors.append("tracking.velocity_ema_alpha must be in (0, 1]")
        if not 0.0 < t.radius_ema_alpha <= 1.0:
            errors.append("tracking.radius_ema_alpha must be in (0, 1]")
        if t.reset_gap_s <= 0 or t.uncertain_margin_px < 0:
            errors.append("tracking.reset_gap_s must be > 0 and uncertain_margin_px >= 0")
        if t.bounce_snap_speed_px_s < 0:
            errors.append("tracking.bounce_snap_speed_px_s must be >= 0")

        if p.horizon_s <= 0 or p.step_s <= 0 or p.horizon_s < p.step_s:
            errors.append("prediction.horizon_s and step_s must be > 0 and horizon_s >= step_s")
        if p.bounce_mode not in VALID_BOUNCE_MODES:
            errors.append("prediction.bounce_mode must be 'despawn' or 'bounce'")
        if p.latency_lead_s < 0:
            errors.append("prediction.latency_lead_s must be >= 0")

        if self.playfield.mode not in VALID_PLAYFIELD_MODES:
            errors.append("playfield.mode must be 'full', 'right_half' or 'left_half'")

        if pl.safety_margin_px < 0:
            errors.append("planner.safety_margin_px must be >= 0")
        if not pl.ring_radii or len(pl.ring_radii) != len(pl.ring_angles):
            errors.append("planner.ring_radii and ring_angles must have equal non-zero length")
        else:
            if any(r <= 0 for r in pl.ring_radii):
                errors.append("planner.ring_radii must be > 0")
            if any(int(n) != n or n < 3 for n in pl.ring_angles):
                errors.append("planner.ring_angles must be integers >= 3")
            if 1 + sum(int(n) for n in pl.ring_angles) < 2:
                errors.append("planner must generate at least one candidate")
        if pl.wall_pad_px is not None and pl.wall_pad_px < 0:
            errors.append("planner.wall_pad_px must be >= 0")
        if pl.hard_penalty <= 0:
            errors.append("planner.hard_penalty must be > 0")
        if pl.threat_weight < 0 or pl.threat_decay_per_s < 0:
            errors.append("planner threat weights must be >= 0")
        if pl.wall_clearance_px <= 0 or pl.wall_penalty_weight < 0:
            errors.append("planner wall settings are invalid")
        if pl.corner_penalty_multiplier < 1:
            errors.append("planner.corner_penalty_multiplier must be >= 1")
        if pl.center_weight < 0 or pl.continuity_weight < 0:
            errors.append("planner center/continuity weights must be >= 0")
        if pl.target_hysteresis < 0 or pl.escape_weight < 0:
            errors.append("planner.target_hysteresis and escape_weight must be >= 0")
        if pl.escape_probe_radius_px <= 0:
            errors.append("planner.escape_probe_radius_px must be > 0")
        if pl.refine_tight_clearance_px < 0:
            errors.append("planner.refine_tight_clearance_px must be >= 0")

        if a.mode not in VALID_ACTUATION_MODES:
            errors.append("actuation.mode must be 'absolute' or 'relative'")
        if a.max_speed_px_s <= 0:
            errors.append("actuation.max_speed_px_s must be > 0")
        if a.response_s < 0:
            errors.append("actuation.response_s must be >= 0")
        if not 0.0 < a.in_game_sensitivity <= 20.0:
            errors.append("actuation.in_game_sensitivity must be in (0, 20]")
        if (
            isinstance(a.smooth_hz, bool)
            or not isinstance(a.smooth_hz, int)
            or not (0 <= a.smooth_hz <= 1000)
        ):
            errors.append("actuation.smooth_hz must be an integer in [0, 1000]")

        if h.jitter_px < 0 or h.jitter_correlation_s <= 0 or h.update_s <= 0:
            errors.append("humanize jitter/time settings are invalid")
        if not 0.0 <= h.speed_variation < 1.0:
            errors.append("humanize.speed_variation must be in [0, 1)")
        if not 0.0 <= h.response_variation < 1.0:
            errors.append("humanize.response_variation must be in [0, 1)")
        if h.inertia_s < 0:
            errors.append("humanize.inertia_s must be >= 0")
        if not 0.0 <= h.arc_strength <= 0.5:
            errors.append("humanize.arc_strength must be in [0, 0.5]")
        if not 0.0 < h.calm_speed_scale <= 2.0:
            errors.append("humanize.calm_speed_scale must be in (0, 2]")
        if not 0.0 < h.panic_speed_scale <= 3.0 or h.panic_speed_scale < h.calm_speed_scale:
            errors.append("humanize.panic_speed_scale must be in [calm_speed_scale, 3]")
        if not 0.0 < h.panic_response_scale <= 2.0:
            errors.append("humanize.panic_response_scale must be in (0, 2]")
        if h.idle_settle_px < 0:
            errors.append("humanize.idle_settle_px must be >= 0")
        if h.target_smooth_s < 0:
            errors.append("humanize.target_smooth_s must be >= 0")

        if c.backend not in VALID_CAPTURE_BACKENDS:
            errors.append("capture.backend must be 'auto', 'dxcam', 'bettercam' or 'mss'")
        if not isinstance(c.target_fps, int) or c.target_fps < 0:
            errors.append("capture.target_fps must be an integer >= 0")
        if c.output_index is not None and (
            not isinstance(c.output_index, int) or c.output_index < 0
        ):
            errors.append("capture.output_index must be a non-negative integer")

        if cal.aspect_tolerance <= 0 or cal.inset_px < 0:
            errors.append("calibration.aspect_tolerance must be > 0 and inset_px >= 0")
        if not 0 < cal.canny_low < cal.canny_high:
            errors.append("calibration Canny thresholds must satisfy 0 < low < high")
        if cal.min_arena_width <= 0:
            errors.append("calibration.min_arena_width must be > 0")

        if errors:
            raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(errors))


def _coerce_scalar(section: str, key: str, value: Any, expected: Any) -> Any:
    """Validate one TOML scalar against the dataclass field's declared type."""

    if isinstance(expected, types.UnionType) or get_origin(expected) is not None:
        # Optional fields (``int | None`` / ``float | None``); tuple fields are
        # handled by the caller.
        args = [a for a in get_args(expected) if a is not type(None)]
        if value is None:
            return None
        return _coerce_scalar(section, key, value, args[0])

    if expected is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"[{section}].{key} must be a boolean")
        return value
    if expected is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"[{section}].{key} must be an integer")
        return value
    if expected is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"[{section}].{key} must be a number")
        return float(value)
    if expected is str:
        if not isinstance(value, str):
            raise ConfigError(f"[{section}].{key} must be a string")
        return value
    return value


def _coerce_tuple(section: str, key: str, value: Any, expected: Any) -> tuple[Any, ...]:
    if not isinstance(value, (list, tuple)):
        raise ConfigError(f"[{section}].{key} must be an array")
    args = get_args(expected)
    element_type = args[0] if args else float
    items = [_coerce_scalar(section, key, item, element_type) for item in value]
    return tuple(items)


def _set_section(obj: Any, section_name: str, values: dict[str, Any]) -> None:
    """Apply one TOML table, rejecting unknown keys and wrong value types."""

    known = {f.name for f in fields(obj)}
    hints = get_type_hints(type(obj))
    for key, value in values.items():
        if key not in known:
            raise ConfigError(f"Unknown key [{section_name}].{key}")
        expected = hints[key]
        if get_origin(expected) is tuple:
            coerced = _coerce_tuple(section_name, key, value, expected)
        else:
            coerced = _coerce_scalar(section_name, key, value, expected)
        setattr(obj, key, coerced)


def load_config(path: str | Path | None = None) -> BotConfig:
    """Load ``path`` (if given and existing) over the built-in defaults."""

    cfg = BotConfig()
    if path is not None:
        config_path = Path(path)
        if not config_path.is_file():
            raise ConfigError(f"Config file not found: {config_path}")
        try:
            data = tomllib.loads(config_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Could not parse {config_path}: {exc}") from exc
        sections: dict[str, Any] = {
            "geometry": cfg.geometry,
            "vision": cfg.vision,
            "tracking": cfg.tracking,
            "prediction": cfg.prediction,
            "playfield": cfg.playfield,
            "planner": cfg.planner,
            "actuation": cfg.actuation,
            "humanize": cfg.humanize,
            "capture": cfg.capture,
            "calibration": cfg.calibration,
        }
        for section_name, values in data.items():
            if section_name not in sections:
                raise ConfigError(f"Unknown config section [{section_name}]")
            if not isinstance(values, dict):
                raise ConfigError(f"[{section_name}] must be a table")
            _set_section(sections[section_name], section_name, values)
    cfg.validate()
    return cfg
