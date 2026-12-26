"""Command-line entry point: calibrate, run and doctor."""

from __future__ import annotations

import argparse
import importlib
import logging
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

from . import __version__
from .actuation import ActuationError, Win32Actuator
from .calibration import (
    CalibrationCancelled,
    CalibrationError,
    auto_calibrate,
    run_manual_calibration,
)
from .capture import CaptureError, create_capture
from .config import (
    VALID_CAPTURE_BACKENDS,
    VALID_PLAYFIELD_MODES,
    BotConfig,
    ConfigError,
    load_config,
)
from .geometry import (
    ArenaCalibration,
    ArenaFileError,
    resolve_geometry,
    validate_calibration,
)
from .loop import BotError, BotLoop
from .playfield import resolve_playfield
from .replay import ReplayError, ReplayRecorder, default_replay_path, render_replay
from .winapi import (
    IS_WINDOWS,
    VK_F6,
    VK_F7,
    VK_F10,
    enable_dpi_awareness,
    enumerate_monitors,
    get_cursor_pos,
    is_escape_down,
    is_key_down,
)
from .wizard import run_quickstart_wizard

logger = logging.getLogger("iqbot")


def _common_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        default=None,
        help="TOML config file (default: ./config.toml if present, else built-ins)",
    )
    common.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console log level (default: INFO)",
    )
    return common


def build_parser() -> argparse.ArgumentParser:
    common = _common_parser()
    parser = argparse.ArgumentParser(
        prog="python -m iqbot",
        description=(
            "Low-latency arena dodge bot for playiqmaxxing.com (Windows). "
            "Run without arguments to launch the interactive quickstart wizard."
        ),
    )
    parser.add_argument("--version", action="version", version=f"iqbot {__version__}")
    sub = parser.add_subparsers(dest="command", required=False)

    p_start = sub.add_parser(
        "start",
        parents=[common],
        help="Interactive quickstart wizard (same as running iqbot with no arguments)",
    )
    p_start.add_argument("--arena", default="arena.json", help="Calibration JSON file")
    p_start.add_argument(
        "--countdown",
        type=float,
        default=2.0,
        help="Seconds to wait before moving the cursor (default: 2.0)",
    )
    p_start.add_argument(
        "--record-frames",
        type=int,
        default=360,
        help="Rolling replay buffer size in frames (default: 360)",
    )

    p_cal = sub.add_parser(
        "calibrate",
        parents=[common],
        help="Locate the arena (auto edge detection or manual F8/F9 corners)",
    )
    mode = p_cal.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--auto",
        action="store_true",
        help="Grab the browser window/monitor and detect the gray border with Canny",
    )
    mode.add_argument(
        "--manual",
        action="store_true",
        help="Press F8 on the top-left inner corner and F9 on the bottom-right corner",
    )
    p_cal.add_argument("--arena", default="arena.json", help="Output calibration file")
    p_cal.add_argument("--monitor", type=int, default=None, help="Monitor index (0=primary)")
    p_cal.add_argument(
        "--backend",
        choices=VALID_CAPTURE_BACKENDS,
        default=None,
        help="Capture backend override for auto calibration",
    )
    p_cal.add_argument(
        "--window-title",
        default=None,
        help="Window title substring to probe (default: config calibration.window_title)",
    )
    p_cal.add_argument(
        "--no-window",
        action="store_true",
        help="Probe the full monitor instead of the browser window client area",
    )
    p_cal.add_argument(
        "--inset",
        type=int,
        default=None,
        help="Pixels to inset the detected contour (default: config calibration.inset_px)",
    )
    p_cal.add_argument(
        "--debug-image",
        default=None,
        help="Write an annotated image of the detected arena to this path",
    )

    p_run = sub.add_parser("run", parents=[common], help="Run the bot against the calibrated arena")
    p_run.add_argument("--arena", default="arena.json", help="Calibration JSON file")
    p_run.add_argument(
        "--backend",
        choices=VALID_CAPTURE_BACKENDS,
        default=None,
        help="Capture backend override",
    )
    p_run.add_argument(
        "--monitor",
        type=int,
        default=None,
        help="Override the monitor index stored in arena.json",
    )
    p_run.add_argument(
        "--playfield",
        choices=VALID_PLAYFIELD_MODES,
        default=None,
        help=(
            "Active arena layout override: 'full' = normal solo arena, "
            "'right_half' = ranked 1v1 / warm-up, 'left_half' = DUAL/replay "
            "(default: config [playfield].mode)"
        ),
    )
    p_run.add_argument(
        "--sensitivity",
        type=float,
        default=None,
        help=(
            "In-game mouse sensitivity override (default: config [actuation].in_game_sensitivity; "
            "values != 1.0 switch to closed-loop relative tracking for pointer lock)"
        ),
    )
    p_run.add_argument(
        "--countdown",
        type=float,
        default=2.0,
        help="Seconds to wait before moving the cursor (default: 2.0)",
    )
    p_run.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after this many processed frames (testing)",
    )
    p_run.add_argument(
        "--seed", type=int, default=None, help="Seed for the humaniser RNG (optional)"
    )
    p_run.add_argument(
        "--telemetry-interval",
        type=float,
        default=2.0,
        help="Seconds between telemetry log lines (default: 2.0, 0 disables)",
    )
    p_run.add_argument(
        "--record",
        nargs="?",
        const="auto",
        default=None,
        metavar="PATH",
        help=(
            "Save a rolling replay JSON on F10/stop (optional path; default: replays/replay_*.json)"
        ),
    )
    p_run.add_argument(
        "--record-frames",
        type=int,
        default=360,
        help="Rolling replay buffer size in frames (default: 360)",
    )

    p_rep = sub.add_parser(
        "replay",
        parents=[common],
        help="Inspect or render a saved replay JSON to MP4/PNG frames",
    )
    p_rep.add_argument("file", help="Path to a saved replay JSON file")
    p_rep.add_argument("--out", default=None, help="Output MP4 video path")
    p_rep.add_argument("--out-dir", default=None, help="Output directory for PNG frames")
    p_rep.add_argument("--fps", type=float, default=30.0, help="Video FPS (default: 30.0)")
    p_rep.add_argument(
        "--last",
        type=int,
        default=None,
        help="Only inspect/render the last N frames",
    )

    p_doc = sub.add_parser(
        "doctor",
        parents=[common],
        help="Show monitors, capture dependencies and calibration status",
    )
    p_doc.add_argument("--arena", default="arena.json", help="Calibration JSON file to check")
    return parser


def _resolve_config_path(args: argparse.Namespace) -> str | None:
    if args.config:
        return args.config
    default = Path("config.toml")
    return str(default) if default.is_file() else None


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def _cmd_calibrate(args: argparse.Namespace, cfg: BotConfig) -> int:
    monitors = enumerate_monitors()
    if args.manual:
        calibration = run_manual_calibration(monitors, cfg.geometry)
        if args.monitor is not None and calibration.monitor != args.monitor:
            raise CalibrationError(
                f"Corners were recorded on monitor {calibration.monitor}, "
                f"but --monitor {args.monitor} was requested."
            )
        print(
            f"Manual arena: left={calibration.rect.left} top={calibration.rect.top} "
            f"right={calibration.rect.right} bottom={calibration.rect.bottom} "
            f"({calibration.rect.width}x{calibration.rect.height}, monitor {calibration.monitor})"
        )
    else:
        if args.inset is not None:
            if args.inset < 0:
                raise CalibrationError("--inset must be >= 0")
            cfg.calibration.inset_px = int(args.inset)
        calibration, detection, _captured, probe = auto_calibrate(
            monitors,
            cfg.calibration,
            cfg.capture,
            cfg.geometry,
            backend=args.backend,
            monitor_index=args.monitor,
            window_title=args.window_title,
            use_window=not args.no_window,
            debug_image=args.debug_image,
        )
        print(
            f"Detected arena: contour={detection.contour_rect.to_tuple()} "
            f"aspect={detection.aspect:.4f} fill={detection.fill_ratio:.3f} "
            f"probe={probe.to_tuple()}"
        )
        print(
            f"Auto arena (inset {cfg.calibration.inset_px}px): "
            f"left={calibration.rect.left} top={calibration.rect.top} "
            f"right={calibration.rect.right} bottom={calibration.rect.bottom} "
            f"({calibration.rect.width}x{calibration.rect.height}, "
            f"monitor {calibration.monitor})"
        )
        if args.debug_image:
            print(f"Annotated calibration image: {args.debug_image}")
    path = calibration.save(args.arena)
    print(f"Saved calibration to {path}")
    return 0


def _countdown(seconds: float) -> bool:
    """Wait ``seconds``; return False if ESC cancels."""

    if seconds <= 0:
        return True
    print(
        f"Starting in {seconds:.1f}s - focus the game window and start a run. Press ESC to cancel."
    )
    deadline = time.perf_counter() + seconds
    last_shown: int | None = None
    while True:
        if is_escape_down():
            print("Cancelled.")
            return False
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return True
        shown = math.ceil(remaining)
        if shown != last_shown:
            print(f"  {shown}...")
            last_shown = shown
        time.sleep(0.01)


def _run_with_calibration(
    cfg: BotConfig,
    calibration: ArenaCalibration,
    *,
    monitor_index: int | None = None,
    replay_path: Path | None = None,
    record_frames: int = 360,
    countdown: float = 2.0,
    max_frames: int | None = None,
    seed: int | None = None,
    telemetry_interval: float = 2.0,
) -> int:
    monitors = enumerate_monitors()
    if monitor_index is not None:
        if not 0 <= monitor_index < len(monitors):
            raise ArenaFileError(
                f"--monitor {monitor_index} does not exist (available: 0..{len(monitors) - 1})"
            )
        monitor = monitors[monitor_index]
        if not monitor.rect.contains_rect(calibration.rect):
            raise ArenaFileError(
                f"Arena {calibration.rect.to_tuple()} is not on monitor "
                f"{monitor_index} {monitor.rect.to_tuple()}. Recalibrate."
            )
        calibration = replace(calibration, monitor=monitor_index, monitor_rect=monitor.rect)
    else:
        monitor = validate_calibration(calibration, monitors)

    geometry = resolve_geometry(calibration.rect.width, calibration.rect.height, cfg.geometry)
    playfield = resolve_playfield(cfg.playfield, geometry)

    logger.info(
        "Arena: %s (%dx%d, scale=%.3f, monitor %d, %s)",
        calibration.rect.to_tuple(),
        calibration.rect.width,
        calibration.rect.height,
        geometry.scale,
        monitor.index,
        calibration.method,
    )
    logger.info(
        "Playfield: %s (active x=%.1f..%.1f, cursor x=%.1f..%.1f, y=%.1f..%.1f)",
        playfield.mode,
        playfield.x0,
        playfield.x1,
        playfield.cursor_x_min,
        playfield.cursor_x_max,
        playfield.cursor_y_min,
        playfield.cursor_y_max,
    )
    logger.info(
        "Radii: ball=%.2fpx player=%.2fpx safety=%.1fpx; backend=%s; sens=%.2g; smooth_hz=%d; "
        "ESC=stop F6=pause F7=mode F10=replay",
        geometry.ball_radius,
        geometry.player_radius,
        cfg.planner.safety_margin_px,
        cfg.capture.backend,
        cfg.actuation.in_game_sensitivity,
        cfg.actuation.smooth_hz,
    )

    if not _countdown(float(countdown)):
        return 0
    if is_escape_down():
        print("ESC is held - not starting.")
        return 0

    recorder: ReplayRecorder | None = None
    if replay_path is not None:
        recorder = ReplayRecorder(
            geometry.frame_width,
            geometry.frame_height,
            playfield,
            geometry,
            max_frames=max(1, int(record_frames)),
        )

    capture = create_capture(cfg.capture.backend, monitor, calibration.rect, cfg.capture)
    try:
        actuator = Win32Actuator(cfg.actuation)
        loop = BotLoop(
            capture,
            actuator,
            cfg,
            calibration,
            geometry=geometry,
            humanizer_seed=seed,
            log_every_s=float(telemetry_interval),
            pause_switch=lambda: is_key_down(VK_F6),
            mode_switch=lambda: is_key_down(VK_F7),
            save_replay_switch=lambda: is_key_down(VK_F10),
            recorder=recorder,
            replay_path=replay_path,
        )
        loop.run(max_frames=max_frames)
        return 0
    finally:
        capture.close()


def _cmd_run(args: argparse.Namespace, cfg: BotConfig) -> int:
    calibration = ArenaCalibration.load(args.arena)
    if args.backend:
        cfg.capture.backend = args.backend
    if args.playfield:
        cfg.playfield.mode = args.playfield
    if args.sensitivity is not None:
        cfg.actuation.in_game_sensitivity = float(args.sensitivity)
        cfg.validate()
    replay_path: Path | None = None
    if args.record is not None:
        replay_path = default_replay_path() if args.record == "auto" else Path(args.record)
    return _run_with_calibration(
        cfg,
        calibration,
        monitor_index=args.monitor,
        replay_path=replay_path,
        record_frames=int(args.record_frames),
        countdown=float(args.countdown),
        max_frames=args.max_frames,
        seed=args.seed,
        telemetry_interval=float(args.telemetry_interval),
    )


def _cmd_replay(args: argparse.Namespace) -> int:
    summary = render_replay(
        args.file,
        out_video=args.out,
        out_dir=args.out_dir,
        fps=float(args.fps),
        last_n=args.last,
    )
    clr = f"{summary['min_clearance']:.2f}px" if summary["min_clearance"] is not None else "inf"
    print(
        f"Replay {args.file}: frames={summary['frames']} duration={summary['duration_s']:.3f}s "
        f"avg_fps={summary['avg_fps']:.1f} max_balls={summary['max_balls']} "
        f"fallbacks={summary['fallback_frames']} "
        f"hard_collisions={summary['hard_collision_frames']} "
        f"min_clearance={clr}"
    )
    if args.out:
        print(f"Rendered video: {args.out}")
    if args.out_dir:
        print(f"Rendered PNG frames: {args.out_dir}")
    return 0


def _cmd_doctor(args: argparse.Namespace, cfg: BotConfig) -> int:
    print(f"iqbot {__version__} | Python {sys.version.split()[0]} | Windows={IS_WINDOWS}")
    print("Monitors (0 = primary):")
    for monitor in enumerate_monitors():
        marker = " primary" if monitor.primary else ""
        print(
            f"  [{monitor.index}] rect={monitor.rect.to_tuple()} "
            f"{monitor.rect.width}x{monitor.rect.height}{marker}"
        )
    print("Capture dependencies:")
    for module_name in ("dxcam", "bettercam", "mss"):
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "installed")
            print(f"  {module_name}: {version}")
            if module_name == "dxcam":
                try:
                    info = module.output_info().strip().replace("\n", "\n      ")
                    print(f"    outputs:\n      {info}")
                except Exception as exc:
                    print(f"    output_info unavailable: {exc}")
        except Exception as exc:
            print(f"  {module_name}: not available ({exc})")
    print(f"Configured backend: {cfg.capture.backend}, target_fps={cfg.capture.target_fps}")
    print(f"Configured playfield: {cfg.playfield.mode}")
    if IS_WINDOWS:
        try:
            print(f"Cursor position: {get_cursor_pos()}")
        except Exception as exc:
            print(f"Cursor position unavailable: {exc}")
    arena_path = Path(args.arena)
    try:
        calibration = ArenaCalibration.load(arena_path)
        validate_calibration(calibration, enumerate_monitors())
        print(
            f"Calibration {arena_path}: OK rect={calibration.rect.to_tuple()} "
            f"monitor={calibration.monitor} method={calibration.method} "
            f"calibrated_at={calibration.calibrated_at}"
        )
    except Exception as exc:
        print(f"Calibration {arena_path}: {exc}")
    return 0


def main(argv: list[str] | None = None) -> int:
    enable_dpi_awareness()
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(getattr(args, "log_level", "INFO"))
    try:
        if args.command == "replay":
            return _cmd_replay(args)
        config_path = _resolve_config_path(args) if hasattr(args, "config") else None
        cfg = load_config(config_path)
        if args.command is None or args.command == "start":
            return run_quickstart_wizard(
                cfg,
                arena_path=getattr(args, "arena", "arena.json"),
                countdown=float(getattr(args, "countdown", 2.0)),
                record_frames=int(getattr(args, "record_frames", 360)),
            )
        if args.command == "calibrate":
            return _cmd_calibrate(args, cfg)
        if args.command == "run":
            return _cmd_run(args, cfg)
        if args.command == "doctor":
            return _cmd_doctor(args, cfg)
        parser.error(f"Unknown command {args.command!r}")
    except CalibrationCancelled as exc:
        print(f"\n{exc}")
        return 130
    except (
        ConfigError,
        ArenaFileError,
        CalibrationError,
        CaptureError,
        ActuationError,
        ReplayError,
        BotError,
    ) as exc:
        logger.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
