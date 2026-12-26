"""Interactive quickstart wizard for effortless setup and launch."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from . import __version__
from .calibration import (
    CalibrationCancelled,
    CalibrationError,
    auto_calibrate,
    run_manual_calibration,
)
from .config import BotConfig
from .geometry import ArenaCalibration, validate_calibration
from .replay import default_replay_path
from .winapi import enumerate_monitors


def _prompt(
    message: str,
    input_fn: Callable[[str], str],
    *,
    default: str = "",
) -> str:
    raw = input_fn(message).strip()
    return raw if raw else default


def _prompt_choice(
    title: str,
    options: list[str],
    default_index: int,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> int:
    print_fn(title)
    for idx, label in enumerate(options, start=1):
        marker = " (default)" if idx == default_index else ""
        print_fn(f"  [{idx}] {label}{marker}")
    valid = {str(i) for i in range(1, len(options) + 1)}
    while True:
        choice = _prompt(
            f"Choose [1-{len(options)}] ({default_index}): ", input_fn, default=str(default_index)
        )
        if choice in valid:
            return int(choice)
        print_fn(f"Please enter a number between 1 and {len(options)}.")


def _prompt_yes_no(
    message: str,
    *,
    default: bool,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> bool:
    hint = "[Y/n]" if default else "[y/N]"
    while True:
        ans = _prompt(f"{message} {hint}: ", input_fn, default="y" if default else "n").casefold()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print_fn("Please answer y or n.")


def _prompt_float(
    message: str,
    *,
    default: float,
    min_val: float,
    max_val: float,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> float:
    while True:
        raw = _prompt(message, input_fn, default=f"{default:g}")
        try:
            value = float(raw)
        except ValueError:
            print_fn(f"Please enter a number between > {min_val:g} and {max_val:g}.")
            continue
        if min_val < value <= max_val:
            return value
        print_fn(f"Please enter a number greater than {min_val:g} and at most {max_val:g}.")


def run_quickstart_wizard(
    cfg: BotConfig,
    *,
    arena_path: str = "arena.json",
    countdown: float = 2.0,
    record_frames: int = 360,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    runner: Callable[[BotConfig, ArenaCalibration, str, Path | None, int, float], int]
    | None = None,
) -> int:
    """Walk the user through mode, calibration, and replay choices, then start."""

    try:
        print_fn(f"iqbot v{__version__} - Quickstart")
        print_fn(
            "Make sure playiqmaxxing.com is open in windowed mode "
            "(works with any sensitivity; 1.0 uses direct 1:1 cursor mapping)."
        )
        print_fn("")

        default_mode_idx = {"right_half": 1, "full": 2, "left_half": 3}.get(cfg.playfield.mode, 1)
        mode_idx = _prompt_choice(
            "Which game mode are you playing?",
            [
                "Ranked 1v1 / Warm-up (right half)",
                "Solo / Normal arena (full screen)",
                "Mirror / Replay (left half)",
            ],
            default_mode_idx,
            input_fn,
            print_fn,
        )
        mode = {1: "right_half", 2: "full", 3: "left_half"}[mode_idx]
        cfg.playfield.mode = mode

        if mode == "full":
            print_fn("")
            default_bounce_idx = 2 if cfg.prediction.bounce_mode == "bounce" else 1
            bounce_idx = _prompt_choice(
                "Wall physics:",
                ["Normal (despawn at edges)", "BANDE (bounce off walls)"],
                default_bounce_idx,
                input_fn,
                print_fn,
            )
            cfg.prediction.bounce_mode = "bounce" if bounce_idx == 2 else "despawn"

        print_fn("")
        sens_default = float(cfg.actuation.in_game_sensitivity)
        sens = _prompt_float(
            f"In-game mouse sensitivity (default {sens_default:g}; "
            f"enter e.g. 0.5 or 1.5 if changed) [{sens_default:g}]: ",
            default=sens_default,
            min_val=0.0,
            max_val=20.0,
            input_fn=input_fn,
            print_fn=print_fn,
        )
        cfg.actuation.in_game_sensitivity = sens
        if abs(sens - 1.0) > 1e-6:
            print_fn(
                f"Custom sensitivity ({sens:g}) selected -> using relative closed-loop "
                "cursor tracking (supports pointer lock)."
            )

        print_fn("")
        monitors = enumerate_monitors()
        arena_file = Path(arena_path)
        existing: ArenaCalibration | None = None
        if arena_file.is_file():
            try:
                loaded = ArenaCalibration.load(arena_file)
                validate_calibration(loaded, monitors)
                existing = loaded
            except Exception as exc:
                print_fn(f"Existing calibration '{arena_file}' is invalid: {exc}")

        calibration: ArenaCalibration | None = None
        if existing is not None:
            aspect = existing.rect.width / max(existing.rect.height, 1)
            ref_aspect = cfg.geometry.reference_width / cfg.geometry.reference_height
            suspicious = (
                existing.rect.width < cfg.calibration.min_arena_width
                or abs(aspect - ref_aspect) / ref_aspect > 0.25
            )
            default_cal_idx = 2 if suspicious else 1
            if suspicious:
                print_fn(
                    f"Warning: saved calibration ({existing.rect.width}x{existing.rect.height}, "
                    f"aspect={aspect:.2f}) looks off (expected ~{ref_aspect:.2f}, "
                    f"width >= {cfg.calibration.min_arena_width}). Re-calibrating is recommended."
                )
            cal_idx = _prompt_choice(
                "Calibration:",
                [
                    (
                        f"Use existing calibration ({existing.rect.width}x{existing.rect.height}, "
                        f"monitor {existing.monitor})"
                    ),
                    "Auto-detect arena border",
                    "Manual calibration (F8 / F9 corners)",
                ],
                default_cal_idx,
                input_fn,
                print_fn,
            )
            if cal_idx == 1:
                calibration = existing
            elif cal_idx == 2:
                cal_action = "auto"
            else:
                cal_action = "manual"
        else:
            if not arena_file.is_file():
                print_fn(f"No calibration file found at '{arena_file}'.")
            cal_idx = _prompt_choice(
                "Calibration:",
                [
                    "Auto-detect arena border",
                    "Manual calibration (F8 / F9 corners)",
                ],
                1,
                input_fn,
                print_fn,
            )
            cal_action = "auto" if cal_idx == 1 else "manual"

        if calibration is None:
            if cal_action == "auto":
                try:
                    calibration, detection, _captured, _probe = auto_calibrate(
                        monitors,
                        cfg.calibration,
                        cfg.capture,
                        cfg.geometry,
                    )
                    print_fn(
                        f"Detected arena: {calibration.rect.width}x{calibration.rect.height} "
                        f"(aspect={detection.aspect:.4f}, monitor {calibration.monitor})"
                    )
                except CalibrationError as exc:
                    print_fn(f"Auto-detect failed: {exc}")
                    if _prompt_yes_no(
                        "Switch to manual calibration (F8/F9)?",
                        default=True,
                        input_fn=input_fn,
                        print_fn=print_fn,
                    ):
                        calibration = run_manual_calibration(monitors, cfg.geometry)
                    else:
                        return 2
            else:
                calibration = run_manual_calibration(monitors, cfg.geometry)

            saved_path = calibration.save(arena_file)
            print_fn(f"Saved calibration to {saved_path}")

        print_fn("")
        record_replay = _prompt_yes_no(
            "Record rolling replay on stop / F10?",
            default=False,
            input_fn=input_fn,
            print_fn=print_fn,
        )
        replay_path = default_replay_path() if record_replay else None

        print_fn("")
        print_fn("Controls: F6 = Pause/Resume | F7 = Switch Mode | F10 = Save Replay | ESC = Stop")
        if replay_path is not None:
            print_fn(f"Replay will save to: {replay_path}")
        print_fn("")

        if runner is not None:
            return runner(cfg, calibration, str(arena_file), replay_path, record_frames, countdown)

        from .cli import _run_with_calibration

        return _run_with_calibration(
            cfg,
            calibration,
            replay_path=replay_path,
            record_frames=record_frames,
            countdown=countdown,
        )
    except CalibrationCancelled as exc:
        print_fn(f"\n{exc}")
        return 130
    except (EOFError, KeyboardInterrupt):
        print_fn("\nCancelled.")
        return 130
