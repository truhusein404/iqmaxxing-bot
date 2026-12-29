from __future__ import annotations

from pathlib import Path

import pytest

from iqbot.config import (
    BotConfig,
    ConfigError,
    GeometrySettings,
    HumanizeSettings,
    load_config,
)


def test_defaults_validate_and_match_spec() -> None:
    cfg = BotConfig()
    cfg.validate()
    assert cfg.vision.red_min_r == 165
    assert cfg.vision.red_min_r_minus_g == 55
    assert cfg.vision.red_min_r_minus_b == 55
    assert cfg.vision.white_min == 225
    assert cfg.vision.min_blob_area == 20
    assert cfg.planner.safety_margin_px == pytest.approx(10.0)
    assert cfg.planner.ring_radii == (25.0, 65.0, 120.0)
    assert 1 + sum(cfg.planner.ring_angles) == 63
    assert cfg.actuation.max_speed_px_s == pytest.approx(1500.0)
    assert cfg.actuation.response_s == pytest.approx(0.016)
    assert cfg.prediction.bounce_mode == "despawn"


def test_shipped_config_toml_loads_without_overrides() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config.toml")
    defaults = BotConfig()
    # The shipped file intentionally selects ranked half-field play so the
    # user's 1v1 workflow works out of the box; every other value is default.
    assert cfg.playfield.mode == "right_half"
    assert defaults.playfield.mode == "full"
    cfg.playfield.mode = defaults.playfield.mode
    assert cfg == defaults


def test_toml_override_and_type_coercion(tmp_path: Path) -> None:
    path = tmp_path / "cfg.toml"
    path.write_text(
        """
[vision]
red_mode = "hsv"
white_min = 230

[prediction]
bounce_mode = "bounce"
horizon_s = 0.7
step_s = 0.05

[planner]
ring_radii = [20, 68.5]
ring_angles = [12, 16]
safety_margin_px = 12

[actuation]
max_speed_px_s = 700
response_s = 0.05

[capture]
backend = "mss"

[playfield]
mode = "left_half"
""",
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.playfield.mode == "left_half"
    assert cfg.vision.red_mode == "hsv"
    assert cfg.vision.white_min == 230
    assert cfg.prediction.bounce_mode == "bounce"
    assert cfg.prediction.horizon_s == pytest.approx(0.7)
    assert cfg.planner.ring_radii == (20.0, 68.5)
    assert cfg.planner.ring_angles == (12, 16)
    assert cfg.planner.safety_margin_px == 12.0
    assert cfg.actuation.max_speed_px_s == pytest.approx(700.0)
    assert cfg.actuation.response_s == pytest.approx(0.05)
    assert cfg.capture.backend == "mss"


@pytest.mark.parametrize(
    "text,needle",
    [
        ("[nope]\nx = 1\n", "Unknown config section"),
        ("[vision]\nnope = 1\n", "Unknown key"),
        ('[vision]\nred_mode = "blue"\n', "red_mode"),
        ("[planner]\nring_radii = [1, 2]\nring_angles = [10]\n", "equal non-zero length"),
        ("[planner]\nring_angles = [10, 2]\n", "ring_angles"),
        ("[actuation]\nmax_speed_px_s = 0.0\n", "max_speed_px_s"),
        ("[actuation]\nresponse_s = -0.1\n", "response_s"),
        ("[humanize]\nspeed_variation = 1.0\n", "speed_variation"),
        ("[humanize]\nresponse_variation = 1.0\n", "response_variation"),
        ("[prediction]\nhorizon_s = 0.02\nstep_s = 0.05\n", "horizon_s"),
        ("[capture]\ntarget_fps = 120.5\n", "target_fps"),
        ('[playfield]\nmode = "auto"\n', "playfield.mode"),
        ('[playfield]\nmode = "top_half"\n', "playfield.mode"),
        ("not toml = =", "Could not parse"),
    ],
)
def test_invalid_configs_raise(text: str, needle: str, tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=needle):
        load_config(path)


def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.toml")


def test_geometry_and_validation_edges() -> None:
    cfg = BotConfig()
    cfg.geometry = GeometrySettings(ball_radius_px=0.0)
    with pytest.raises(ConfigError, match="ball_radius_px"):
        cfg.validate()
    cfg = BotConfig()
    cfg.tracking.max_missed_frames = -1
    with pytest.raises(ConfigError, match="max_missed_frames"):
        cfg.validate()
    cfg = BotConfig()
    cfg.humanize = HumanizeSettings(enabled=False, jitter_px=5.0)
    cfg.validate()
