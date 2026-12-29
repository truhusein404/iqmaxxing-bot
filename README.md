# IQMAXXING Bot (iqbot) — Vision-Only AI Dodge Bot for playiqmaxxing.com

[![CI](https://github.com/truhusein404/iqmaxxing-bot/actions/workflows/ci.yml/badge.svg)](https://github.com/truhusein404/iqmaxxing-bot/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/truhusein404/iqmaxxing-bot)](https://github.com/truhusein404/iqmaxxing-bot/releases)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Windows 10/11](https://img.shields.io/badge/platform-Windows%2010%2F11-0078D6.svg)](https://github.com/truhusein404/iqmaxxing-bot)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**iqbot** is a real-time, **vision-only AI dodge bot for [IQMAXXING](https://playiqmaxxing.com)** on Windows. It captures the game arena at up to **240 Hz**, tracks every red hazard ball with Hungarian assignment and wall-aware bounce prediction, plans escapes with a **2-stage Model Predictive Control (MPC) trajectory planner**, and drives the real OS cursor via Win32 `SendInput`.

No memory reading. No JavaScript injection. No browser extension.

> **Disclaimer:** Use at your own risk. Check playiqmaxxing.com's rules on automation and third-party tools before running on your account. `iqbot` only moves the mouse cursor — it cannot click, shoot, or bypass game rules.

## Features

- **240 Hz Real-Time Vision & Cursor Pacing:** DXcam Desktop Duplication capture (with BetterCam and `mss` fallbacks) paired with a 1 ms Windows high-resolution timer and background 240 Hz cursor interpolation.
- **2-Stage MPC Dodge Engine (`v0.7.0`):** When every stationary candidate is crossed within the 0.85 s horizon, `iqbot` searches 2-leg receding-horizon pivot paths alongside global safe-haven anchors, dual-threat perpendicular sidesteps, and 2-ply corner-trap avoidance.
- **Bulletproof Hazard Tracking:** Constant-velocity predicted Hungarian matching with strong radius tie-breaking, distance-transform overlap splitting, wall-aware elastic bounce snapping, edge-spawn velocity re-seeding, and speed-proportional safety margins.
- **Zero-Lag Emergency Reflexes:** Urgency monitors both the chosen path and stay-put danger, automatically suppressing jitter, inertia, and target smoothing during close calls.
- **All Game Modes Supported:** Ranked 1v1 / warm-up (`right_half`), Solo normal (`full` despawn), Solo BANDE (`full` bounce), and mirrored DUAL / replay (`left_half`).
- **Any Mouse Sensitivity:** Direct 1:1 absolute mapping at sensitivity `1.0`, or automatic closed-loop relative tracking with online gain calibration for custom sensitivities and pointer lock.
- **Built-in Calibration, Hotkeys & Replays:** Interactive quickstart wizard, auto Canny border detection with manual `F8`/`F9` fallback, live hotkeys (`F6`/`F7`/`F10`/`ESC`), and rolling JSON replay inspector/MP4 renderer.

## Benchmarks (`v0.7.0`)

Measured with end-to-end 1-frame capture latency (12 trials × 5 s each, 60 Hz capture, giant balls included):

| Scenario | Ball Speed | Survival Rate |
| --- | --- | --- |
| Ranked 1v1 (`right_half`, 16 balls, right-wall bounce) | 300–620 px/s | **12/12 (100%)** |
| Solo BANDE (`full`, 20 balls, 4-wall bounce) | 320–680 px/s | **12/12 (100%)** |
| Solo Normal (`full`, 24 balls, despawn) | 320–680 px/s | **11/12 (91.7%)** |
| Extreme Ranked Stress (`right_half`, 24 balls) | 350–700 px/s | **9/12 (75.0%)** |

Average 25-ball `plan + refine` time: **~4.3 ms/frame** (including 2-ply escape lookahead and 2-stage MPC).

## Quickstart (2-Minute Setup on Windows)

### Requirements

- **Windows 10/11** and **Python 3.11+**
- [playiqmaxxing.com](https://playiqmaxxing.com) open in a **windowed** browser tab, fully visible on the calibrated monitor
- Core dependencies (installed automatically): `numpy`, `opencv-python-headless`, `scipy`, `mss`, `dxcam`

### Install

```powershell
git clone https://github.com/truhusein404/iqmaxxing-bot.git
cd iqmaxxing-bot
python -m pip install -r requirements.txt
python -m pip install -e .
```

Optional extras:
- BetterCam backend: `python -m pip install -e ".[bettercam]"`
- Development tools (`pytest`, `ruff`): `python -m pip install -e ".[dev]"`

### Run

Open [playiqmaxxing.com](https://playiqmaxxing.com) in windowed mode, then launch the interactive wizard:

```powershell
iqbot
```

*(Or `python -m iqbot`, or double-click [start.bat](start.bat).)*

The quickstart wizard prompts you for (press **Enter** to accept defaults):

1. **Game mode** — Ranked 1v1 (`right_half`), Solo (`full` — Normal or BANDE), or Mirror/Replay (`left_half`).
2. **Mouse sensitivity** — `1.0` for direct 1:1 cursor mapping, or any custom value for closed-loop relative tracking.
3. **Arena calibration** — Reuses a valid `arena.json` or runs auto-detection (with one-key fallback to manual `F8`/`F9`).
4. **Replay recording** — Optional rolling replay saved to `replays/` on `F10` or stop.

### Live Hotkeys

| Key | Action |
| --- | --- |
| `F6` | Pause / Resume (resets tracker cleanly on resume) |
| `F7` | Switch between Ranked half-field (`right_half`) and Solo (`full`) |
| `F10` | Save rolling replay buffer immediately |
| `ESC` | Stop immediately |

## Supported Game Modes

| Mode | Use For | Active Field & Wall Physics |
| --- | --- | --- |
| `right_half` | Ranked 1v1 / warm-up (`config.toml` default) | Right half; player clamped to own logical `x [6, 324]`; hazards bounce at the outer right wall and despawn past the other three edges |
| `full` | Normal solo arena (`despawn`) or `BANDE` (`bounce`) | Whole 660×540 canvas |
| `left_half` | Mirrored DUAL / replay layouts | Left half; hazards bounce at the active right/midline edge and despawn past the other three edges |

In half-field modes, player detection is strictly restricted to your own half and hazard detection adds the game's `52 px` (scaled) approach margin so incoming balls are tracked before crossing the midline.

## How the AI Dodge Engine Works

Each frame runs through a vectorized NumPy/OpenCV pipeline:

1. **Capture** — Grabs the calibrated arena crop via DXcam (fallback: BetterCam → `mss`).
2. **Vision** — Extracts coral-red hazard blobs (with distance-transform overlap splitting at `1.28 * pi * r^2`), optional faint-red telegraph rings, and the white player dot inside the active ROI. Full 1:1 resolution is preserved for all ROIs under 1.2M pixels.
3. **Tracking** — Matches detections with constant-velocity predicted Hungarian assignment (`1.2×` radius tie-breaker), clamps outlier speed spikes, protects overlapping crossings with crowded-scene dampening and brief merged-blob holds, re-seeds velocity when edge-spawned balls enter fully, and performs wall-aware elastic bounce snaps.
4. **Prediction** — Advances occluded tracks, applies auto pipeline latency lead (up to 25 ms with pacer), and projects constant-velocity trajectories 0.85 s ahead in 0.05 s steps.
5. **2-Stage MPC Planning** — Scores 63 base candidates with exact continuous segment-distance collision checks (preventing fast-move tunneling) and speed-proportional safety margins, refines with precision/micro/outer rings, 5 global safe-haven anchors, dual-threat perpendicular sidesteps, 2-ply trap avoidance with dead-end cliffs, and 2-stage receding-horizon MPC continuation when every stationary point is threatened.
6. **Actuation** — Drives the cursor via Win32 `SendInput` with a 240 Hz background pacer and 1 ms Windows timer. High urgency automatically zeros jitter, inertia, and target smoothing for instant reflexes.

## Direct CLI Reference

```powershell
# Check monitors, capture dependencies, and calibration status
iqbot doctor

# Calibrate the whole 660x540 arena border (auto or manual F8/F9)
iqbot calibrate --auto --debug-image calibration.png
iqbot calibrate --manual

# Run directly with overrides
iqbot run
iqbot run --playfield full --record
iqbot run --sensitivity 0.5 --backend dxcam

# Inspect or render a saved replay to MP4 / PNG frames
iqbot replay replays/replay_20261229_220000.json
iqbot replay replays/replay_20261229_220000.json --out replay.mp4 --out-dir replay_frames
```

| `run` Option | Description |
| --- | --- |
| `--arena PATH` | Calibration file (default `arena.json`) |
| `--playfield full\|right_half\|left_half` | Override `[playfield].mode` |
| `--sensitivity FLOAT` | Override `[actuation].in_game_sensitivity` |
| `--backend auto\|dxcam\|bettercam\|mss` | Override `[capture].backend` |
| `--monitor N` | Override monitor index stored in `arena.json` |
| `--countdown SECONDS` | Delay before moving cursor (default `2.0`; `0` disables) |
| `--record [PATH]` | Save rolling replay JSON on `F10`/stop |
| `--record-frames N` | Rolling replay buffer size (default `360`) |
| `--config PATH` | Alternate TOML config file |
| `--log-level DEBUG\|INFO\|WARNING\|ERROR` | Console log level |
| `--max-frames N`, `--seed N`, `--telemetry-interval S` | Testing and reproducibility flags |

## Calibration

Always calibrate the **whole 660×540 arena border**, including when playing Ranked 1v1. Recalibrate after resizing the browser window, changing zoom, switching monitors, or changing display scaling. Verify anytime with `iqbot doctor`.

- **Auto (`iqbot calibrate --auto`):** Detects the arena border via Canny edges inside the browser window (or monitor). Supports `--monitor N`, `--no-window`, `--inset N`, `--debug-image path.png`, `--window-title TEXT`.
- **Manual (`iqbot calibrate --manual`):** Hover the **top-left inner corner** and press **F8**, then the **bottom-right inner corner** and press **F9** (`ESC` cancels).

## Configuration (`config.toml`)

Every setting in [config.toml](config.toml) is optional and validated at startup. Key `v0.7.1` defaults:

| Section | Key(s) | Default | Purpose |
| --- | --- | --- | --- |
| `playfield` | `mode` | `"full"` (shipped: `"right_half"`) | Active arena layout |
| `vision` | `red_mode`, `red_min_r*`, `white_min` | `"bgr"`, 165/55/55, 225 | Hazard and player color thresholds |
| `vision` | `split_merged_blobs` | `true` | Distance-transform overlap splitting |
| `vision` | `detect_telegraphs`, `telegraph_*` | `false`, 110/30/30, 40, 0.55 | Opt-in faint-red warning ring detection |
| `tracking` | `gate_px_at_60fps`, `uncertain_margin_px`, `bounce_snap_speed_px_s` | 65, 16, 220 | Association gate, tentative buffer, bounce snap |
| `prediction` | `horizon_s`, `step_s`, `bounce_mode`, `latency_lead_s` | 0.85, 0.05, `"despawn"`, 0.0 | Look-ahead window, wall mode, extra lead |
| `planner` | `safety_margin_px`, `wall_penalty_weight`, `target_hysteresis`, `continuity_weight`, `escape_weight`, `escape_probe_radius_px`, `refine_tight_clearance_px` | 10, 8.5, 0.08, 0.30, 1.6, 40, 28 | Safety buffer, wall repulsion, calm commitment, trap-only lookahead |
| `actuation` | `max_speed_px_s`, `response_s`, `in_game_sensitivity`, `smooth_hz` | 780, 0.032, 1.0, 240 | Servo-matched responsive speed, sensitivity mode, 240 Hz pacer |
| `humanize` | `enabled`, `jitter_px`, `inertia_s`, `arc_strength`, `calm_speed_scale`, `panic_speed_scale`, `panic_response_scale`, `target_smooth_s` | `true`, 0.8, 0.012, 0.025, 0.94, 1.15, 0.78, 0.012 | Smooth calm motion with matched emergency reflexes |
| `capture` | `backend`, `target_fps` | `"auto"`, 240 | DXcam → BetterCam → `mss` capture rate |

Radii, gates, speeds, and margins scale automatically with the calibrated arena width (reference 660×540).

## Frequently Asked Questions (FAQ)

### Is iqbot a browser extension or userscript?
No. `iqbot` is a standalone Python desktop application for Windows that reads pixels via screen capture (`DXcam` / `BetterCam` / `mss`) and moves the real Windows cursor via `SendInput`. It never injects JavaScript or touches browser memory.

### Does iqbot work in IQMAXXING Ranked 1v1?
Yes. Ranked 1v1 (`right_half`) is the default mode in `config.toml`. It tracks your own half exclusively, reflects incoming hazards off the outer right wall, and clamps the cursor to the game's playable bounds.

### Does iqbot support custom in-game mouse sensitivity or pointer lock?
Yes. Sensitivity `1.0` uses direct 1:1 absolute cursor mapping; any other value automatically enables closed-loop relative tracking with online gain calibration.

### Why did the bot move slowly or lose on an older version?
Versions prior to `v0.7.0` capped cursor speed at `650 px/s` with `45 ms` response lag, stacked target smoothing/inertia, lacked 2-stage MPC continuation, and could freeze tracking during overlapping ball crossings. `v0.7.0` fixes all of these.

## Troubleshooting

- **No capture backend found:** Run `iqbot doctor`, try `--backend mss`, or install `bettercam`.
- **`SendInput failed`:** Run terminal and browser at the same privilege level and keep the desktop unlocked.
- **Calibration fails:** Keep the arena gray border visible, inspect `--debug-image`, or use `iqbot calibrate --manual`.
- **Frame size mismatch:** The browser window or zoom changed; run calibration again.
- **Bot sticks near the middle in Ranked 1v1:** Select Ranked (`right_half`) in the wizard, press `F7`, or pass `--playfield right_half`.

## Development & Tests

```powershell
python -m pip install -e ".[dev]"
python -m ruff check src tests
python -m ruff format --check src tests
python -m pytest
```

All tests use synthetic frames and fake capture/actuator objects, so running `pytest` never moves your real mouse.

## License

Licensed under the [MIT License](LICENSE).
