# Changelog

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
