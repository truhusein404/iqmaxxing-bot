# iqbot

A low-latency, vision-only dodge bot for [IQMAXXING](https://playiqmaxxing.com).

`iqbot` watches the game arena through screen capture, finds the white player dot
and red hazards, predicts where the hazards are going, and moves the real Windows
cursor to the safest nearby spot. It does not read game memory, inject JavaScript,
or use a browser extension.

> **Disclaimer:** Use at your own risk. Check the site's rules on automation and
> third-party tools before using this on your account. The bot only moves the
> cursor; it cannot click, shoot, or play the game for you.

## Requirements

- Windows 10/11, Python 3.11+
- The game open in a browser window, fully visible on the calibrated monitor
- **Windowed mode** (works with any in-game sensitivity; `1.0` uses direct 1:1 cursor mapping, other values switch to closed-loop relative tracking for pointer lock)
- Runtime dependencies: `numpy`, `opencv-python-headless`, `scipy`, `mss`, `dxcam`

## Install

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

Optional extras:
- BetterCam capture backend: `python -m pip install -e ".[bettercam]"`
- Dev/test tools (`pytest`, `ruff`): `python -m pip install -e ".[dev]"`

## Quickstart (Recommended)

Open [playiqmaxxing.com](https://playiqmaxxing.com) in windowed mode, then run:

```powershell
iqbot
```

*(Or `python -m iqbot`, or double-click [start.bat](start.bat) on Windows.)*

The interactive wizard walks you through three short prompts (just press **Enter**
to accept the defaults):

1. **Game mode** — Ranked 1v1 (`right_half`), Solo (`full` — normal or BANDE), or Mirror/Replay (`left_half`).
2. **Calibration** — Reuses your existing `arena.json` if valid, or runs auto-detection (with one-key fallback to manual `F8`/`F9` if needed).
3. **Replay recording** — Optional rolling replay saved to `replays/` on `F10` or stop.

### Live hotkeys

| Key | Action |
| --- | --- |
| `F6` | Pause / Resume (resets tracker cleanly on resume) |
| `F7` | Switch between half-field (`right_half`) and full arena (`full`) |
| `F10` | Save the rolling replay buffer immediately |
| `ESC` | Stop immediately |

## Direct CLI commands

If you prefer skipping the wizard:

```powershell
# Check monitors, capture dependencies and calibration status
iqbot doctor

# Calibrate the whole 660x540 arena border (auto or manual F8/F9)
iqbot calibrate --auto --debug-image calibration.png
iqbot calibrate --manual

# Run directly (config.toml defaults to ranked right_half)
iqbot run
iqbot run --playfield full --record

# Inspect or render a saved replay
iqbot replay replays/replay_20261225_210000.json
iqbot replay replays/replay_20261225_210000.json --out replay.mp4 --out-dir replay_frames
```

| `run` option | Meaning |
| --- | --- |
| `--arena PATH` | Calibration file (default `arena.json`) |
| `--playfield full\|right_half\|left_half` | Override `[playfield].mode` for this run |
| `--backend auto\|dxcam\|bettercam\|mss` | Override `[capture].backend` |
| `--monitor N` | Override the monitor stored in `arena.json` |
| `--countdown SECONDS` | Delay before moving (default `2.0`; `0` disables) |
| `--record [PATH]` | Save rolling replay JSON on `F10`/stop (`replays/replay_*.json` by default) |
| `--record-frames N` | Rolling replay buffer length (default `360` frames) |
| `--config PATH` | Use another TOML config file |
| `--log-level DEBUG\|INFO\|WARNING\|ERROR` | Console log level |
| `--max-frames N`, `--seed N`, `--telemetry-interval S` | Testing and reproducibility options |

## Calibration

Recalibrate after resizing the window, changing zoom, moving monitors, or changing
display scaling/resolution. Always calibrate the **whole 660×540 arena border**,
including when playing ranked 1v1. Check the result with `iqbot doctor`.

- **Auto (`iqbot calibrate --auto`)**: Finds the arena border with Canny edge
  detection inside the browser window (or selected monitor). Useful flags:
  `--monitor N`, `--no-window`, `--inset N`, `--debug-image path.png`,
  `--window-title TEXT`.
- **Manual (`iqbot calibrate --manual`)**: Hover the **top-left inner corner** and
  press **F8**, then the **bottom-right inner corner** and press **F9** (`ESC` cancels).

## Playfields

| Mode | Use for | Active field & wall physics |
| --- | --- | --- |
| `full` | Normal solo arena | Whole frame; `despawn` or `bounce` (`BANDE`) |
| `right_half` | Ranked 1v1 / warm-up (`config.toml` default) | Right half; player clamped to own logical `x [6, 324]`; hazards bounce at outer right wall (`x1 - r`) and despawn past the other edges |
| `left_half` | Mirrored DUAL/replay layouts | Left half; active rect `x [0, 330]`; hazards bounce at active right/midline edge (`x1 - r`) and despawn past the other edges |

In half-field modes, player search is restricted to your active half and hazard
vision is cropped to your half plus the `52 px` (scaled) approach margin, skipping
distant opponent-half pixels while keeping incoming balls visible early.

## Configuration

Edit [config.toml](config.toml) in the working directory. Every key is optional
and validated at startup. Key settings:

| Section | Key(s) | Default | Effect |
| --- | --- | --- | --- |
| `playfield` | `mode` | `"full"` (shipped: `"right_half"`) | Active arena layout |
| `vision` | `red_mode`, `red_min_r*`, `white_min` | `"bgr"`, 165/55/55, 225 | Hazard and player color thresholds |
| `vision` | `split_merged_blobs` | `true` | Split overlapping red balls via distance-transform peaks |
| `vision` | `detect_telegraphs`, `telegraph_*` | `false`, 110/30/30, 40, 0.55 | Opt-in faint hollow warning-ring detection (avoids spawn bursts) |
| `tracking` | `gate_px_at_60fps`, `velocity_ema_alpha`, `bounce_snap_speed_px_s` | 65, 0.4, 220 | Association gate, time-normalized velocity smoothing, bounce snap |
| `prediction` | `horizon_s`, `step_s`, `bounce_mode`, `latency_lead_s` | 0.85, 0.05, `"despawn"`, 0.0 | Look-ahead length, resolution, wall behavior, latency lead |
| `planner` | `safety_margin_px`, `target_hysteresis`, `escape_weight` | 10, 0.06, 1.4 | Clearance buffer, hysteresis, trap-only 2-ply escape penalty |
| `actuation` | `max_speed_px_s`, `response_s`, `in_game_sensitivity`, `smooth_hz` | 650, 0.045, 1.0, 240 | Speed cap (scaled), servo response, sensitivity mode, 240 Hz pacer |
| `humanize` | `enabled`, `jitter_px`, `inertia_s`, `arc_strength`, `target_smooth_s` | `true`, 1.25, 0.028, 0.05, 0.035 | OU jitter, SmoothDamp accel-capped glide, arcs, target smoothing |
| `capture` | `backend`, `target_fps` | `"auto"`, 240 | DXcam → BetterCam → mss fallback and capture rate |

Radii scale automatically from the calibrated arena width (reference 660×540).

## How it works

Each frame goes through a vectorized NumPy/OpenCV pipeline:

1. **Capture** the calibrated crop with DXcam (BetterCam, then mss as fallback).
2. **Vision** finds red balls (with optional merged-blob splitting), optional
   faint-red telegraph rings, and the white player dot inside the active ROI.
3. **Tracking** matches detections using constant-velocity predicted Hungarian
   assignment with a radius tie-breaker, maintains a time-normalized EMA
   velocity with instant wall-bounce reversal snapping, and drops tracks after
   3 missed frames.
4. **Prediction** advances occluded tracks, applies optional latency lead, and
   projects constant-velocity paths 0.85 s ahead in 0.05 s steps.
5. **Planning** scores 63 candidate positions with two-tier collision checks,
   then refines tight gaps with local precision rings, target commitment
   hysteresis, and 2-ply escape-space lookahead.
6. **Actuation** moves the cursor with urgency-adaptive pacing, neuromuscular
   velocity smoothing, subtle wrist arcs, and sub-pixel tracking via Win32
   `SendInput`, checking hotkeys every frame.

## Limitations

- Telegraph ring detection is opt-in (`detect_telegraphs = false`) and tuned with
  conservative defaults; calibrate thresholds against a live screenshot/replay before
  relying on it in ranked.
- Fullscreen and in-game sensitivity below 1.0 use pointer lock and are not supported.
- Vision-only: overlays, unusual color filters, or heavy motion blur can hide hazards.
- Do not move the mouse manually while running; keep the game focused and unobstructed.
- If the browser runs elevated (administrator), run the terminal at the same privilege level.
- `mss` is a lower-FPS fallback, not intended for high-FPS play.

## Troubleshooting

- **No capture backend found:** run `iqbot doctor`, try `--backend mss`, or install `bettercam`.
- **`SendInput failed`:** match privilege level between terminal and browser and keep the desktop unlocked.
- **Calibration fails:** keep the gray border visible, inspect `--debug-image`, or use `iqbot calibrate --manual`.
- **Frame size mismatch / stale calibration:** the window or zoom changed; recalibrate.
- **Bot sticks to the middle in ranked:** select Ranked (`right_half`) in the wizard, press `F7`, or pass `--playfield right_half`.

## Development & Tests

```powershell
python -m pip install -e ".[dev]"
python -m ruff check src tests
python -m ruff format --check src tests
python -m pytest
```

The test suite uses synthetic frames and fake capture/actuator objects, so it never
moves your real mouse.

## License

Licensed under the MIT License. See [LICENSE](LICENSE).
