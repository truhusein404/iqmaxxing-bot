# Changelog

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
