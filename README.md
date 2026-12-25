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
- **Windowed mode** and **in-game sensitivity ≥ 1.0** (the game must use a free
  pointer, not pointer lock)
- Runtime dependencies: `numpy`, `opencv-python-headless`, `scipy`, `mss`, `dxcam`

## Install

From the project root:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

Install the optional BetterCam backend with `python -m pip install -e ".[bettercam]"`.
Development tools (pytest, ruff) are available with `python -m pip install -e ".[dev]"`.
The package installs both the `iqbot` command and `python -m iqbot`.

## Quick start

```powershell
# 1. Check monitors, capture dependencies and calibration status
python -m iqbot doctor

# 2. Calibrate the arena (auto-detects the game border)
python -m iqbot calibrate --auto --debug-image calibration.png

# 3. Start the bot (2 s countdown to focus the game; ESC stops it)
python -m iqbot run
```

`config.toml` in the current directory is loaded automatically. The shipped file
sets `[playfield].mode = "right_half"` so **ranked 1v1** works out of the box.
For the normal solo arena use `python -m iqbot run --playfield full`.

## Calibration

Recalibrate after resizing the window, changing zoom, moving monitors, or changing
display scaling/resolution. Always calibrate the **whole 660×540 arena border**,
including when playing ranked 1v1. Check the result with `python -m iqbot doctor`.

### Auto

```powershell
python -m iqbot calibrate --auto
```

Finds the arena border with Canny edge detection inside the browser window (or the
selected monitor), then saves the inset crop to `arena.json`. Useful flags:
`--monitor N`, `--no-window`, `--inset N`, `--debug-image path.png`,
`--window-title TEXT`.

### Manual

Use this if auto-detection fails or the border is obscured:

```powershell
python -m iqbot calibrate --manual
```

1. Put the cursor on the **top-left inner corner** of the arena and press **F8**.
2. Put the cursor on the **bottom-right inner corner** and press **F9**.
3. Press **ESC** to cancel at any time.

Both corners must be on the same monitor. The crop is saved to `arena.json`
(change it with `--arena PATH`).

## Playfields

Choose the active field with `[playfield].mode` or `--playfield`. There is no
auto-detection; set it to match what is on screen.

| Mode | Use for | Active field |
| --- | --- | --- |
| `full` | Normal solo arena | Whole frame |
| `right_half` | Ranked 1v1 and ranked warm-up (shipped default) | Right half; player clamped to own logical x `[6, 324]` |
| `left_half` | Mirrored DUAL/replay layouts | Left half |

In half-field modes the bot searches for the player only in your half, treats the
midline as a wall, and uses the game's half-field ball physics (reflect at the
outer right/left wall, despawn past the other edges). `doctor` prints the
configured mode and `run` logs the active rectangle at startup.

## Running

```powershell
python -m iqbot run --countdown 2
```

Focus the game during the countdown. **Press or hold ESC to stop immediately**;
it also cancels calibration and the countdown. The bot only injects cursor
movement and logs telemetry (FPS, hazard count, stage timings, target) every 2 s.

| Option | Meaning |
| --- | --- |
| `--arena PATH` | Calibration file (default `arena.json`) |
| `--playfield full\|right_half\|left_half` | Override `[playfield].mode` for this run |
| `--backend auto\|dxcam\|bettercam\|mss` | Override `[capture].backend` |
| `--monitor N` | Override the monitor stored in `arena.json` |
| `--countdown SECONDS` | Delay before moving (default 2.0; 0 disables) |
| `--config PATH` | Use another TOML config file |
| `--log-level DEBUG\|INFO\|WARNING\|ERROR` | Console log level |
| `--max-frames N`, `--seed N`, `--telemetry-interval S` | Testing and reproducibility options |

## Configuration

Edit `config.toml` in the working directory. Every value is optional, unknown keys
and invalid values are rejected at startup, and the file is commented with the
full option list. The most useful settings:

| Section | Key(s) | Default | Effect |
| --- | --- | --- | --- |
| `playfield` | `mode` | `"full"` (shipped: `"right_half"`) | Active arena layout |
| `vision` | `red_mode`, `red_min_r*`, `white_min` | `"bgr"`, 165/55/55, 225 | Hazard and player color thresholds |
| `tracking` | `gate_px_at_60fps`, `velocity_ema_alpha` | 65, 0.4 | Association gate and velocity smoothing |
| `prediction` | `horizon_s`, `step_s`, `bounce_mode` | 0.85, 0.05, `"despawn"` | Look-ahead length, resolution, full-arena wall behavior (`"bounce"` for BANDE) |
| `planner` | `safety_margin_px` | 10 | Extra clearance added to player + ball radius |
| `actuation` | `max_speed_px_s`, `response_s` | 650, 0.045 | Cursor speed cap and servo response (shared with the planner) |
| `humanize` | `enabled`, `jitter_px` | true, 1.25 | Small cursor motion variation |
| `capture` | `backend`, `target_fps` | `"auto"`, 240 | DXcam → BetterCam → mss fallback and capture rate |

Radii scale automatically from the calibrated arena width (reference 660×540).
Tuning tips: raise `safety_margin_px` if fast hazards clip you, raise `response_s`
or disable humanization if the cursor jitters, and use `--playfield right_half`
for ranked and `--playfield full` for solo.

## How it works

Each frame goes through a vectorized NumPy/OpenCV pipeline:

1. **Capture** the calibrated crop with DXcam (BetterCam, then mss as fallback) and
   stamp it with a monotonic timestamp.
2. **Vision** finds red blobs and the white player dot with color masks and
   connected components; tracked radii scale with arena width.
3. **Tracking** matches detections with Hungarian assignment, keeps an EMA
   velocity, and drops tracks after 3 missed frames.
4. **Prediction** projects constant-velocity paths 0.85 s ahead in 0.05 s steps,
   using despawn/bounce rules or half-field rules.
5. **Planning** scores 63 candidate positions (stay + three rings) by simulating
   the same damped, speed-capped servo used for real movement, then penalizes
   collisions, future threat, walls and corners while rewarding center and
   continuity.
6. **Actuation** moves the cursor with Win32 `SendInput` and checks ESC every
   frame.

## Limitations

- Ring/spiral warning circles are not modelled until shells exist, so a burst can
  occasionally spawn on the player's position. This is the main cause of
  residual ranked deaths.
- Fullscreen and in-game sensitivity below 1.0 use pointer lock and are not
  supported. `[actuation].mode = "relative"` only changes how Win32 moves the
  cursor; it does not implement relative-aim pointer lock.
- Vision-only: overlays, unusual color filters, or heavy motion blur can hide
  hazards. The thresholds assume the default red/white palette.
- Do not move the mouse manually while the bot is running; keep the game focused
  and unobstructed on the calibrated monitor.
- If the game is elevated (administrator), run the terminal at the same privilege
  level or `SendInput` is blocked by Windows.
- `mss` is a lower-FPS fallback, not intended for high-FPS play. Real frame rate
  is usually limited by the game and display refresh rate.

## Troubleshooting

- **No capture backend found:** run `python -m iqbot doctor`, try `--backend mss`,
  or install `bettercam`. For multi-monitor/multi-GPU mismatches try
  `[capture].output_index` or `--backend mss`.
- **`SendInput failed`:** run the terminal and browser at the same privilege level
  and make sure the desktop is unlocked.
- **Calibration fails:** keep the gray arena border fully visible, inspect the
  `--debug-image` output, or use `calibrate --manual`.
- **Frame size mismatch / stale calibration:** the window or zoom changed;
  recalibrate.
- **Cursor does not match the game:** confirm windowed mode, sensitivity ≥ 1.0,
  and that the browser is on the calibrated monitor.
- **Bot sticks to the middle in ranked:** make sure `playfield.mode = "right_half"`
  or pass `--playfield right_half`; check the startup `Playfield:` log line.

## Tests and license

```powershell
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check src tests
```

The tests use synthetic frames and fake capture/actuator objects, so they never
move your real mouse. A synthetic 660×540 21-hazard stress test runs in roughly
5–6 ms of CPU per frame (around 3–4 ms with 8 hazards), before real capture costs.

Licensed under the MIT License. See [LICENSE](LICENSE).
