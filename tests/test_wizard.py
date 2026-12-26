from __future__ import annotations

from pathlib import Path

from iqbot import wizard
from iqbot.calibration import CalibrationError
from iqbot.config import BotConfig
from iqbot.geometry import ArenaCalibration, MonitorInfo, Rect


def _make_monitor() -> MonitorInfo:
    return MonitorInfo(0, Rect(0, 0, 1920, 1080), True)


def _save_valid_arena(path: Path, monitor: MonitorInfo) -> ArenaCalibration:
    cal = ArenaCalibration.create(Rect(100, 50, 760, 590), monitor, "manual", 1.0)
    cal.save(path)
    return cal


def test_wizard_reuses_existing_calibration_and_defaults(tmp_path: Path, monkeypatch) -> None:
    monitor = _make_monitor()
    arena = tmp_path / "arena.json"
    _save_valid_arena(arena, monitor)
    monkeypatch.setattr(wizard, "enumerate_monitors", lambda: [monitor])

    # Enter, Enter, Enter, Enter -> default right_half, sens 1.0, reuse existing, no replay.
    answers = iter(["", "", "", ""])
    captured: dict = {}

    def fake_runner(cfg, cal, arena_path, replay_path, record_frames, countdown) -> int:
        captured["mode"] = cfg.playfield.mode
        captured["sens"] = cfg.actuation.in_game_sensitivity
        captured["cal"] = cal
        captured["replay_path"] = replay_path
        return 0

    cfg = BotConfig()
    cfg.playfield.mode = "right_half"
    rc = wizard.run_quickstart_wizard(
        cfg,
        arena_path=str(arena),
        input_fn=lambda _prompt: next(answers),
        print_fn=lambda _msg: None,
        runner=fake_runner,
    )
    assert rc == 0
    assert captured["mode"] == "right_half"
    assert captured["sens"] == 1.0
    assert captured["cal"].rect.width == 660
    assert captured["replay_path"] is None


def test_wizard_solo_bande_and_auto_fallback_to_manual(tmp_path: Path, monkeypatch) -> None:
    monitor = _make_monitor()
    arena = tmp_path / "arena.json"
    manual_cal = ArenaCalibration.create(Rect(50, 50, 710, 590), monitor, "manual", 1.0)

    monkeypatch.setattr(wizard, "enumerate_monitors", lambda: [monitor])

    def fail_auto(*args, **kwargs):
        raise CalibrationError("no border found")

    monkeypatch.setattr(wizard, "auto_calibrate", fail_auto)
    monkeypatch.setattr(wizard, "run_manual_calibration", lambda *a, **k: manual_cal)

    # Mode=2 (Solo), Wall=2 (BANDE), Sens=0.5, Cal=1 (Auto -> fails), Switch manual=y, Replay=y
    answers = iter(["2", "2", "0.5", "1", "y", "y"])
    captured: dict = {}

    def fake_runner(cfg, cal, arena_path, replay_path, record_frames, countdown) -> int:
        captured["mode"] = cfg.playfield.mode
        captured["bounce"] = cfg.prediction.bounce_mode
        captured["sens"] = cfg.actuation.in_game_sensitivity
        captured["cal"] = cal
        captured["replay_path"] = replay_path
        return 0

    rc = wizard.run_quickstart_wizard(
        BotConfig(),
        arena_path=str(arena),
        input_fn=lambda _prompt: next(answers),
        print_fn=lambda _msg: None,
        runner=fake_runner,
    )
    assert rc == 0
    assert captured["mode"] == "full"
    assert captured["bounce"] == "bounce"
    assert captured["sens"] == 0.5
    assert captured["cal"].method == "manual"
    assert captured["replay_path"] is not None
    assert arena.is_file()


def test_wizard_warns_and_defaults_to_auto_for_suspicious_calibration(
    tmp_path: Path, monkeypatch
) -> None:
    monitor = _make_monitor()
    arena = tmp_path / "arena.json"
    bad_cal = ArenaCalibration.create(Rect(100, 100, 332, 241), monitor, "manual", 0.35)
    bad_cal.save(arena)
    auto_cal = ArenaCalibration.create(Rect(100, 50, 760, 590), monitor, "auto", 1.0)
    monkeypatch.setattr(wizard, "enumerate_monitors", lambda: [monitor])

    class _Det:
        aspect = 660 / 540

    monkeypatch.setattr(
        wizard,
        "auto_calibrate",
        lambda *a, **k: (auto_cal, _Det(), None, None),
    )

    messages: list[str] = []
    # Enter (right_half), Enter (sens 1.0), Enter (defaults to 2 = Auto-detect!), Enter (no replay)
    answers = iter(["", "", "", ""])
    captured: dict = {}

    def fake_runner(cfg, cal, arena_path, replay_path, record_frames, countdown) -> int:
        captured["cal"] = cal
        return 0

    cfg = BotConfig()
    cfg.playfield.mode = "right_half"
    rc = wizard.run_quickstart_wizard(
        cfg,
        arena_path=str(arena),
        input_fn=lambda _prompt: next(answers),
        print_fn=messages.append,
        runner=fake_runner,
    )
    assert rc == 0
    assert any("looks off" in m for m in messages)
    assert captured["cal"].method == "auto"
    assert captured["cal"].rect.width == 660
