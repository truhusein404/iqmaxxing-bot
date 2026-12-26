# Changelog

## 0.5.0 - 2026-12-26

### Added
- **240 Hz background cursor pacer (`CursorPacer`)**: Smoothly interpolates cursor motion at `smooth_hz = 240` between lower-FPS screen captures for silky-smooth, human-like movement.
- **Urgency-adaptive target low-pass smoothing (`[humanize].target_smooth_s`)**: Eliminates frame-to-frame stair-stepping while snapping tightly in emergencies. Smoothly eases wrist-arc curvature bias over time.
- **Any in-game mouse sensitivity support**: Added `[actuation].in_game_sensitivity`, `--sensitivity`, and a quickstart wizard prompt. Values `!= 1.0` automatically switch to closed-loop relative actuation with online gain calibration (supports browser pointer lock).
- **Runtime pointer-lock / sensitivity warning**: In `1.0` mode, logs a clear warning if the cursor/player fails to respond for 30+ frames.
- **High-zoom 2x-stride vision fast path**: When `expected_ball_radius >= 18` and telegraphs are disabled, scans red hazards at half resolution and maps blobs back to full-frame coordinates for much lower vision latency.
- **Outer emergency escape ring (`180 * scale`)**: Added in `refine_plan` when all 63 inner candidates collide during dense waves.

### Fixed
- **Async `SendInput` false external-jump resets**: Compares cursor reads against both the returned position and the last commanded target pixel so OS injection lag never wipes velocity momentum or targets.

## 0.4.1 - 2026-12-26

### Fixed
- **Live-play responsiveness & paralysis fixes** (diagnosed from real replays):
  - Scaled `Planner` ring radii, safety margin, uncertain margin, wall clearance, actuation speed cap, and `BallTracker` gates/bounce threshold by `geometry.scale` so high-DPI / enlarged arenas (e.g. 1.84x on 1440p) match logical game kinematics instead of moving at half speed.
  - Retuned `target_hysteresis` (`0.20` -> `0.04`) and stopped calm hysteresis from freezing off-center targets, eliminating prolonged stuck-in-place stretches.
  - Made 2-ply escape lookahead trap-only (`escape_weight` `6.0` -> `0.8`, penalizing only when `< 4/8` directions stay open and firing only under nearby multi-hazard threats), and trimmed precision refinement to a single 8-point ring below `28 px` clearance.
  - Hardened per-axis wall-bounce velocity snap (`220 px/s`, `elapsed >= 8 ms`, elastic speed-ratio guard `0.45..2.2`) so 1-px centroid jitter never spikes velocity estimates.
  - Reset stale target, heading, and cursor momentum on large external mouse jumps (`> 15 px`).
  - Added a sanity warning in the quickstart wizard when a saved `arena.json` has a suspicious size or aspect ratio, defaulting to auto-detect instead of reusing it.
  - Softened `humanize` inertia/arcs and sharpened panic responsiveness (`calm_speed_scale=0.92`, `panic_speed_scale=1.35`, `panic_response_scale=0.72`, `inertia_s=0.010`).

## 0.4.0 - 2026-12-26

### Added
- **Smarter planning (`Planner.refine_plan`)**:
  - Two-tier collision scoring separating safety-margin grazes from true physical collisions, plus penetration-depth and time-to-impact tie-breaking when every candidate collides.
  - Local precision refinement rings around tight/colliding plans for gap threading.
  - Target commitment hysteresis (`[planner].target_hysteresis`) to prevent frame-to-frame twitching when a previous target remains safe.
  - 2-ply future-mobility / escape-space lookahead (`[planner].escape_weight`, `escape_probe_radius_px`) to avoid boxing yourself into pincers or walls.
- **More accurate tracking & prediction**:
  - Constant-velocity predicted Hungarian matching with a radius-similarity tie-breaker so crossing normal and giant balls keep their IDs.
  - Time-normalized velocity EMA (identical smoothing across 60/120/240 FPS) with instant axis-reversal snap on wall bounces (`[tracking].bounce_snap_speed_px_s`).
  - Missed-frame occlusion advancement (`BallPredictor.predict(..., now=...)`) and optional capture/render latency lead (`[prediction].latency_lead_s`).
  - Sub-pixel cursor accumulator in `BotLoop` that eliminates stalling near targets at 240 FPS while resyncing if the cursor moves externally.
- **More human-like motion (`Humanizer.step_cursor`)**:
  - Neuromuscular velocity momentum (`[humanize].inertia_s`) for smooth acceleration and rounded turns.
  - Subtle curved wrist arcs on calm sweeps (`[humanize].arc_strength`), automatically straightened under urgency.
  - Urgency-adaptive pacing (`calm_speed_scale`, `panic_speed_scale`, `panic_response_scale`), automatic jitter suppression under danger, and soft idle settling (`idle_settle_px`).

### Changed
- `vision.extract_frame` reuses the computed red mask for telegraph extraction (`solid_mask`), avoiding duplicate full-frame masking when `detect_telegraphs` is enabled.

## 0.3.0 - 2026-12-25

### Added
- Interactive quickstart wizard (`iqbot`, `python -m iqbot`, `iqbot start`, or `start.bat`) that asks for game mode, calibration (reusing valid `arena.json` or running auto/manual with fallback), and replay recording.
- Live hotkeys during runs: `F6` (pause/resume with clean tracker reset), `F7` (toggle half-field/full-arena mode), `F10` (save rolling replay), and `ESC` (stop).
- Rolling JSON replay recorder (`--record`, `--record-frames`) and offline inspector/renderer (`iqbot replay FILE --out video.mp4 --out-dir frames/`).
- Half-field hazard vision ROI (`Playfield.hazard_int_bounds`) padded by `despawn_margin` to skip distant opponent-half pixels while keeping approaching balls.
- Distance-transform splitting for merged overlapping hazard blobs (`[vision].split_merged_blobs`, enabled by default).
- Opt-in faint-red telegraph ring detection (`[vision].detect_telegraphs`) wired into `Planner.plan(..., static_hazards=...)`.
- GitHub Actions CI matrix across Linux (Python 3.11–3.13) and Windows (Python 3.12).

### Changed
- Package metadata, `LICENSE`, and `README.md` updated for publishing with a short Quickstart-first layout.
- Clarified `left_half` documentation in `README.md` to match the game kernel's active right-edge reflection rule.

## 0.2.0

- Initial public-ready release: DXcam/BetterCam/mss capture, vectorized BGR/HSV vision, Hungarian tracking, constant-velocity prediction with full and half-field rules, servo-matched candidate-sampling planner, Win32 `SendInput` actuation, calibration CLI, and `doctor`.
