from __future__ import annotations

from pathlib import Path

import pytest

import iqbot.cli as cli
from iqbot.cli import build_parser, main
from iqbot.config import BotConfig

ROOT = Path(__file__).resolve().parents[1]


def test_parser_calibrate_run_doctor() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["calibrate", "--auto", "--arena", "a.json", "--monitor", "1", "--inset", "2"]
    )
    assert args.command == "calibrate" and args.auto and not args.manual
    assert args.arena == "a.json" and args.monitor == 1 and args.inset == 2
    assert args.config is None and args.log_level == "INFO"

    args = parser.parse_args(["calibrate", "--manual", "--no-window", "--window-title", "IQ"])
    assert args.manual and args.no_window and args.window_title == "IQ"

    args = parser.parse_args(
        [
            "run",
            "--arena",
            "cal.json",
            "--backend",
            "mss",
            "--countdown",
            "0",
            "--max-frames",
            "5",
            "--seed",
            "7",
            "--telemetry-interval",
            "0",
            "--config",
            "config.toml",
            "--log-level",
            "DEBUG",
        ]
    )
    assert args.command == "run"
    assert args.backend == "mss" and args.countdown == 0.0
    assert args.max_frames == 5 and args.seed == 7 and args.telemetry_interval == 0.0
    assert args.config == "config.toml" and args.log_level == "DEBUG"

    args = parser.parse_args(["doctor", "--arena", "x.json"])
    assert args.command == "doctor" and args.arena == "x.json"

    # Zero arguments selects the quickstart wizard instead of exiting.
    args = parser.parse_args([])
    assert args.command is None
    args = parser.parse_args(["start", "--arena", "custom.json", "--countdown", "0"])
    assert args.command == "start" and args.arena == "custom.json" and args.countdown == 0.0
    args = parser.parse_args(["run", "--record"])
    assert args.command == "run" and args.record == "auto" and args.record_frames == 360
    args = parser.parse_args(["run", "--record", "r.json", "--record-frames", "120"])
    assert args.record == "r.json" and args.record_frames == 120
    args = parser.parse_args(
        ["replay", "r.json", "--out", "v.mp4", "--out-dir", "frames", "--last", "5"]
    )
    assert args.command == "replay" and args.file == "r.json" and args.out == "v.mp4"
    assert args.out_dir == "frames" and args.last == 5

    with pytest.raises(SystemExit):
        parser.parse_args(["calibrate"])  # auto/manual required
    with pytest.raises(SystemExit):
        parser.parse_args(["calibrate", "--auto", "--manual"])  # mutually exclusive


def test_resolve_config_path_prefers_explicit_then_cwd(tmp_path: Path, monkeypatch) -> None:
    parser = build_parser()
    monkeypatch.chdir(tmp_path)
    args = parser.parse_args(["doctor"])
    assert cli._resolve_config_path(args) is None
    (tmp_path / "config.toml").write_text("[capture]\n", encoding="utf-8")
    assert cli._resolve_config_path(args) == "config.toml"
    args2 = parser.parse_args(["doctor", "--config", "other.toml"])
    assert cli._resolve_config_path(args2) == "other.toml"


def test_countdown_honours_zero_and_escape(monkeypatch) -> None:
    assert cli._countdown(0) is True
    assert cli._countdown(-1) is True
    monkeypatch.setattr(cli, "is_escape_down", lambda: True)
    assert cli._countdown(5.0) is False
    monkeypatch.setattr(cli, "is_escape_down", lambda: False)
    assert cli._countdown(0.02) is True


def test_main_doctor_missing_arena_returns_zero(capsys) -> None:
    rc = main(
        [
            "doctor",
            "--config",
            str(ROOT / "config.toml"),
            "--arena",
            "definitely_missing_arena.json",
            "--log-level",
            "ERROR",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "iqbot" in out
    assert "Monitors (0 = primary):" in out
    assert "Capture dependencies:" in out
    assert "Configured backend: auto" in out
    assert "Configured playfield: right_half" in out
    assert "definitely_missing_arena.json" in out
    assert "not found" in out or "Calibration" in out


def test_parser_accepts_playfield_override_choices() -> None:
    parser = build_parser()
    assert parser.parse_args(["run"]).playfield is None
    for mode in ("full", "right_half", "left_half"):
        args = parser.parse_args(["run", "--playfield", mode])
        assert args.command == "run" and args.playfield == mode
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--playfield", "auto"])


def test_cmd_run_applies_playfield_override_and_configured_default(
    tmp_path: Path, monkeypatch
) -> None:
    from iqbot.geometry import ArenaCalibration, MonitorInfo, Rect

    monitor = MonitorInfo(0, Rect(0, 0, 1920, 1080), True)
    calibration = ArenaCalibration.create(
        Rect(100, 50, 760, 590),
        monitor,
        "manual",  # 660x540, scale 1
    )
    arena_path = tmp_path / "arena.json"
    calibration.save(arena_path)

    captured: dict = {}

    class FakeCapture:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class FakeActuator:
        def __init__(self, settings) -> None:
            captured["actuation"] = settings

    class FakeLoop:
        def __init__(self, capture, actuator, cfg, cal, **kwargs) -> None:
            captured["capture"] = capture
            captured["cfg"] = cfg
            captured["geometry"] = kwargs.get("geometry")
            captured["seed"] = kwargs.get("humanizer_seed")

        def run(self, max_frames=None) -> None:
            captured["max_frames"] = max_frames

    class LogRecorder:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def info(self, msg, *args) -> None:
            self.messages.append(msg % args if args else str(msg))

        def error(self, msg, *args) -> None:
            self.messages.append(msg % args if args else str(msg))

    log = LogRecorder()
    monkeypatch.setattr(cli, "logger", log)
    monkeypatch.setattr(cli, "enumerate_monitors", lambda: [monitor])
    monkeypatch.setattr(cli, "is_escape_down", lambda: False)
    monkeypatch.setattr(cli, "create_capture", lambda *a, **k: FakeCapture())
    monkeypatch.setattr(cli, "Win32Actuator", FakeActuator)
    monkeypatch.setattr(cli, "BotLoop", FakeLoop)

    defaults = tmp_path / "defaults.toml"
    defaults.write_text("", encoding="utf-8")  # built-in defaults: playfield full
    rc = main(
        [
            "run",
            "--arena",
            str(arena_path),
            "--config",
            str(defaults),
            "--playfield",
            "right_half",
            "--countdown",
            "0",
            "--max-frames",
            "7",
            "--seed",
            "3",
            "--log-level",
            "ERROR",
        ]
    )
    assert rc == 0
    assert captured["cfg"].playfield.mode == "right_half"
    assert captured["geometry"].frame_width == 660
    assert (captured["max_frames"], captured["seed"]) == (7, 3)
    assert captured["capture"].closed is True
    assert any(
        "Playfield: right_half (active x=330.0..660.0, cursor x=336.0..654.0" in msg
        for msg in log.messages
    ), log.messages

    # Without --playfield the configured [playfield].mode is used.
    cfg_path = tmp_path / "left.toml"
    cfg_path.write_text('[playfield]\nmode = "left_half"\n', encoding="utf-8")
    captured.clear()
    log.messages.clear()
    rc = main(
        [
            "run",
            "--arena",
            str(arena_path),
            "--config",
            str(cfg_path),
            "--countdown",
            "0",
            "--log-level",
            "ERROR",
        ]
    )
    assert rc == 0
    assert captured["cfg"].playfield.mode == "left_half"
    assert captured["max_frames"] is None
    assert any(
        "Playfield: left_half (active x=0.0..330.0, cursor x=6.0..324.0" in msg
        for msg in log.messages
    ), log.messages


def test_main_missing_config_and_invalid_config_return_two(tmp_path: Path) -> None:
    rc = main(["doctor", "--config", str(tmp_path / "missing.toml"), "--log-level", "ERROR"])
    assert rc == 2
    bad = tmp_path / "bad.toml"
    bad.write_text("[planner]\nring_radii = [1, 2, 3]\nring_angles = [10, 10]\n", encoding="utf-8")
    rc = main(["doctor", "--config", str(bad), "--log-level", "ERROR"])
    assert rc == 2


def test_main_calibrate_auto_negative_inset_returns_two() -> None:
    rc = main(
        [
            "calibrate",
            "--auto",
            "--inset",
            "-1",
            "--config",
            str(ROOT / "config.toml"),
            "--log-level",
            "ERROR",
        ]
    )
    assert rc == 2


def test_main_run_missing_arena_returns_two(tmp_path: Path) -> None:
    rc = main(
        [
            "run",
            "--arena",
            str(tmp_path / "nope.json"),
            "--countdown",
            "0",
            "--config",
            str(ROOT / "config.toml"),
            "--log-level",
            "ERROR",
        ]
    )
    assert rc == 2


def test_shipped_config_is_valid() -> None:
    cfg = cli.load_config(ROOT / "config.toml")
    assert isinstance(cfg, BotConfig)
    cfg.validate()


def test_main_zero_args_invokes_wizard(monkeypatch) -> None:
    called: dict = {}

    def fake_wizard(cfg, **kwargs) -> int:
        called["cfg"] = cfg
        called.update(kwargs)
        return 0

    monkeypatch.setattr(cli, "run_quickstart_wizard", fake_wizard)
    rc = main([])
    assert rc == 0
    assert called["arena_path"] == "arena.json"
