from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from iqbot.capture import CapturedFrame
from iqbot.config import BotConfig
from iqbot.geometry import ArenaCalibration, MonitorInfo, Rect, resolve_geometry
from iqbot.loop import BotLoop
from iqbot.playfield import resolve_playfield
from iqbot.replay import (
    ReplayError,
    ReplayRecorder,
    load_replay,
    render_replay,
    summarize_replay,
)

RED_BGR = (62, 46, 255)
BG_BGR = (20, 18, 18)


class _Act:
    def __init__(self, pos: tuple[int, int]) -> None:
        self.pos = pos

    def position(self) -> tuple[int, int]:
        return self.pos

    def move_to_screen(self, x: float, y: float) -> tuple[int, int]:
        self.pos = (int(round(x)), int(round(y)))
        return self.pos


def _make_frame(ball_x: int) -> np.ndarray:
    frame = np.full((540, 660, 3), BG_BGR, dtype=np.uint8)
    cv2.circle(frame, (ball_x, 270), 12, RED_BGR, -1)
    cv2.circle(frame, (495, 270), 6, (255, 255, 255), -1)
    return frame


def test_replay_recorder_ring_buffer_save_load_and_render(tmp_path: Path) -> None:
    monitor = MonitorInfo(0, Rect(0, 0, 1920, 1080), True)
    cal = ArenaCalibration.create(Rect(0, 0, 660, 540), monitor, "manual", 1.0)
    cfg = BotConfig()
    cfg.playfield.mode = "right_half"
    cfg.humanize.enabled = False
    geo = resolve_geometry(660, 540, cfg.geometry)
    pf = resolve_playfield(cfg.playfield, geo)
    rec = ReplayRecorder(660, 540, pf, geo, max_frames=3)
    loop = BotLoop(None, _Act((495, 270)), cfg, cal, kill_switch=lambda: False, recorder=rec)

    for i in range(5):
        loop.step(CapturedFrame(frame=_make_frame(420 + i * 5), timestamp=10.0 + i * 0.02))

    # Ring buffer capped at 3 frames.
    assert len(rec) == 3
    path = rec.save(tmp_path / "nested" / "test.json")
    data = load_replay(path)
    assert data["version"] == 1
    assert len(data["frames"]) == 3
    summary = summarize_replay(data)
    assert summary["frames"] == 3
    assert summary["max_balls"] == 1
    assert summary["duration_s"] == pytest.approx(0.06)

    frames_dir = tmp_path / "frames"
    video_path = tmp_path / "replay.mp4"
    rendered = render_replay(path, out_video=video_path, out_dir=frames_dir, fps=15.0, last_n=2)
    assert rendered["frames"] == 2
    pngs = sorted(frames_dir.glob("frame_*.png"))
    assert len(pngs) == 2
    assert video_path.is_file() and video_path.stat().st_size > 0


def test_load_replay_missing_or_invalid(tmp_path: Path) -> None:
    with pytest.raises(ReplayError, match="not found"):
        load_replay(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text('{"nope": 1}', encoding="utf-8")
    with pytest.raises(ReplayError, match="Invalid replay"):
        load_replay(bad)
