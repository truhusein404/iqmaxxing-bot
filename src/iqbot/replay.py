"""Lightweight rolling replay recorder and offline renderer."""

from __future__ import annotations

import json
import math
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from .geometry import ArenaGeometry
from .playfield import Playfield

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids import cycles
    from .loop import StepOutcome


class ReplayError(RuntimeError):
    """Raised when a replay file cannot be read or rendered."""


def default_replay_path(directory: str | Path = "replays") -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(directory) / f"replay_{stamp}.json"


def _round(value: float, digits: int = 2) -> float:
    return round(float(value), digits)


class ReplayRecorder:
    """In-memory rolling ring buffer of compact per-frame bot state."""

    def __init__(
        self,
        width: int,
        height: int,
        playfield: Playfield,
        geometry: ArenaGeometry,
        max_frames: int = 360,
    ) -> None:
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")
        self.width = int(width)
        self.height = int(height)
        self.initial_playfield = playfield.mode
        self.geometry = geometry
        self.max_frames = int(max_frames)
        self._frames: deque[dict[str, Any]] = deque(maxlen=self.max_frames)

    def __len__(self) -> int:
        return len(self._frames)

    def record(self, outcome: StepOutcome, playfield: Playfield) -> None:
        chosen = int(outcome.plan.chosen_index)
        raw_clr = float(outcome.plan.min_clearance[chosen])
        min_clr = _round(raw_clr, 2) if math.isfinite(raw_clr) else None
        candidates = [
            [
                _round(outcome.plan.candidates[i, 0], 1),
                _round(outcome.plan.candidates[i, 1], 1),
                bool(outcome.plan.hard_collision[i]),
            ]
            for i in range(outcome.plan.candidates.shape[0])
        ]
        tracks = [
            [
                int(tr.track_id),
                _round(tr.x, 1),
                _round(tr.y, 1),
                _round(tr.vx, 1),
                _round(tr.vy, 1),
                _round(tr.radius, 1),
                bool(tr.confirmed),
            ]
            for tr in outcome.tracks
        ]
        telegraphs = [
            [_round(z.cx, 1), _round(z.cy, 1), _round(z.radius, 1)]
            for z in outcome.detections.telegraphs
        ]
        self._frames.append(
            {
                "t": _round(outcome.tracks[0].last_time if outcome.tracks else 0.0, 5),
                "dt_s": _round(outcome.dt_s, 5) if outcome.dt_s is not None else None,
                "playfield": {
                    "mode": playfield.mode,
                    "x0": _round(playfield.x0, 1),
                    "y0": _round(playfield.y0, 1),
                    "x1": _round(playfield.x1, 1),
                    "y1": _round(playfield.y1, 1),
                },
                "player": {
                    "x": _round(outcome.player_pos[0], 1),
                    "y": _round(outcome.player_pos[1], 1),
                    "r": _round(outcome.player_radius, 1),
                    "fallback": bool(outcome.player_fallback),
                },
                "target": [
                    _round(outcome.plan.target[0], 1),
                    _round(outcome.plan.target[1], 1),
                ],
                "commanded": [
                    _round(outcome.commanded_local_target[0], 1),
                    _round(outcome.commanded_local_target[1], 1),
                ],
                "score": _round(outcome.plan.score, 2),
                "hard_collision": bool(outcome.plan.hard_collision[chosen]),
                "min_clearance": min_clr,
                "tracks": tracks,
                "telegraphs": telegraphs,
                "candidates": candidates,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "width": self.width,
            "height": self.height,
            "initial_playfield": self.initial_playfield,
            "geometry": {
                "scale": _round(self.geometry.scale, 4),
                "ball_radius": _round(self.geometry.ball_radius, 2),
                "player_radius": _round(self.geometry.player_radius, 2),
            },
            "frames": list(self._frames),
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")
        return target


def load_replay(path: str | Path) -> dict[str, Any]:
    replay_path = Path(path)
    if not replay_path.is_file():
        raise ReplayError(f"Replay file not found: {replay_path}")
    try:
        data = json.loads(replay_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReplayError(f"Could not read replay {replay_path}: {exc}") from exc
    if not isinstance(data, dict) or "frames" not in data or not isinstance(data["frames"], list):
        raise ReplayError(f"Invalid replay format in {replay_path}")
    return data


def summarize_replay(data: dict[str, Any]) -> dict[str, Any]:
    frames: list[dict[str, Any]] = data.get("frames", [])
    n_frames = len(frames)
    if n_frames == 0:
        return {
            "frames": 0,
            "duration_s": 0.0,
            "avg_fps": 0.0,
            "max_balls": 0,
            "fallback_frames": 0,
            "hard_collision_frames": 0,
            "min_clearance": None,
        }
    dts = [float(f["dt_s"]) for f in frames if f.get("dt_s") is not None and float(f["dt_s"]) > 0.0]
    duration_s = sum(dts)
    avg_fps = (len(dts) / duration_s) if duration_s > 0.0 else 0.0
    max_balls = max(len(f.get("tracks", ())) for f in frames)
    fallback_frames = sum(1 for f in frames if f.get("player", {}).get("fallback"))
    hard_collision_frames = sum(1 for f in frames if f.get("hard_collision"))
    clearances = [float(f["min_clearance"]) for f in frames if f.get("min_clearance") is not None]
    min_clearance = min(clearances) if clearances else None
    return {
        "frames": n_frames,
        "duration_s": round(duration_s, 3),
        "avg_fps": round(avg_fps, 1),
        "max_balls": max_balls,
        "fallback_frames": fallback_frames,
        "hard_collision_frames": hard_collision_frames,
        "min_clearance": round(min_clearance, 2) if min_clearance is not None else None,
    }


def _draw_frame(
    frame_data: dict[str, Any], width: int, height: int, index: int, total: int
) -> np.ndarray:
    canvas = np.full((height, width, 3), (18, 16, 16), dtype=np.uint8)

    pf = frame_data.get("playfield", {})
    x0 = int(round(pf.get("x0", 0)))
    y0 = int(round(pf.get("y0", 0)))
    x1 = int(round(pf.get("x1", width)))
    y1 = int(round(pf.get("y1", height)))
    mode = pf.get("mode", "full")
    if mode in ("right_half", "left_half"):
        mid_x = x0 if mode == "right_half" else x1
        cv2.line(canvas, (mid_x, 0), (mid_x, height), (90, 90, 90), 1)
    cv2.rectangle(canvas, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), (75, 75, 75), 1)

    for cand in frame_data.get("candidates", ()):
        cx, cy, hard = int(round(cand[0])), int(round(cand[1])), bool(cand[2])
        color = (35, 35, 130) if hard else (45, 130, 45)
        cv2.circle(canvas, (cx, cy), 2, color, -1)

    for tel in frame_data.get("telegraphs", ()):
        tx, ty, tr = int(round(tel[0])), int(round(tel[1])), max(2, int(round(tel[2])))
        cv2.circle(canvas, (tx, ty), tr, (0, 165, 255), 2)

    for trk in frame_data.get("tracks", ()):
        _tid, bx, by, vx, vy, br, confirmed = trk
        pt = (int(round(bx)), int(round(by)))
        rad = max(2, int(round(br)))
        color = (62, 46, 255) if confirmed else (110, 110, 220)
        cv2.circle(canvas, pt, rad, color, -1)
        if confirmed and (abs(vx) > 1e-3 or abs(vy) > 1e-3):
            tip = (int(round(bx + vx * 0.25)), int(round(by + vy * 0.25)))
            cv2.arrowedLine(canvas, pt, tip, (140, 190, 255), 1, tipLength=0.25)

    target = frame_data.get("target")
    if target is not None:
        tx, ty = int(round(target[0])), int(round(target[1]))
        cv2.line(canvas, (tx - 6, ty), (tx + 6, ty), (255, 255, 0), 1)
        cv2.line(canvas, (tx, ty - 6), (tx, ty + 6), (255, 255, 0), 1)

    player = frame_data.get("player", {})
    px, py = int(round(player.get("x", 0))), int(round(player.get("y", 0)))
    pr = max(2, int(round(player.get("r", 6))))
    cv2.circle(canvas, (px, py), pr, (255, 255, 255), -1)
    if player.get("fallback"):
        cv2.circle(canvas, (px, py), pr + 3, (0, 255, 255), 1)

    clr = frame_data.get("min_clearance")
    clr_text = f"{clr:.1f}px" if clr is not None else "inf"
    score = float(frame_data.get("score", 0.0))
    n_balls = len(frame_data.get("tracks", ()))
    hud = (
        f"frame {index + 1}/{total} | balls={n_balls} | clr={clr_text} | score={score:.1f} | {mode}"
    )
    cv2.rectangle(canvas, (0, 0), (width, 22), (0, 0, 0), -1)
    cv2.putText(
        canvas, hud, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 235, 235), 1, cv2.LINE_AA
    )
    return canvas


def render_replay(
    replay_path: str | Path,
    *,
    out_video: str | Path | None = None,
    out_dir: str | Path | None = None,
    fps: float = 30.0,
    last_n: int | None = None,
) -> dict[str, Any]:
    """Summarize a replay file and optionally render PNG frames and/or MP4 video."""

    data = load_replay(replay_path)
    frames: list[dict[str, Any]] = data["frames"]
    if last_n is not None and last_n > 0:
        frames = frames[-int(last_n) :]
        data = {**data, "frames": frames}
    summary = summarize_replay(data)
    if (out_video is None and out_dir is None) or not frames:
        return summary

    width = int(data.get("width", 660))
    height = int(data.get("height", 540))
    writer: cv2.VideoWriter | None = None
    if out_video is not None:
        video_path = Path(out_video)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, max(1.0, float(fps)), (width, height))
        if not writer.isOpened():
            raise ReplayError(f"Could not open MP4 writer for {video_path}")

    frames_dir: Path | None = None
    if out_dir is not None:
        frames_dir = Path(out_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)

    try:
        total = len(frames)
        for i, frame_data in enumerate(frames):
            img = _draw_frame(frame_data, width, height, i, total)
            if writer is not None:
                writer.write(img)
            if frames_dir is not None:
                cv2.imwrite(str(frames_dir / f"frame_{i:04d}.png"), img)
    finally:
        if writer is not None:
            writer.release()

    return summary
