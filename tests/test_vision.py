from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from iqbot.config import VisionSettings
from iqbot.vision import (
    VisionError,
    extract_blobs,
    extract_frame,
    extract_player,
    red_mask,
    red_mask_bgr,
    red_mask_hsv,
    white_mask,
)

RED_BGR = (62, 46, 255)  # #ff2e3e from the game
DARK_BGR = (11, 11, 11)


def _frame(w: int = 660, h: int = 540) -> np.ndarray:
    return np.full((h, w, 3), DARK_BGR, dtype=np.uint8)


def _draw_ball(frame: np.ndarray, x: int, y: int, radius: float = 12.0) -> None:
    # Use a slightly bigger radius than standard so the thresholded area is
    # close to pi * r^2 after antialiasing.
    cv2.circle(frame, (int(x), int(y)), int(radius), RED_BGR, thickness=-1, lineType=cv2.LINE_8)


def _draw_player(frame: np.ndarray, x: int, y: int, radius: float = 6.0) -> None:
    cv2.circle(
        frame, (int(x), int(y)), int(radius), (255, 255, 255), thickness=-1, lineType=cv2.LINE_8
    )


def test_red_mask_bgr_matches_reference_rule_on_random_pixels() -> None:
    rng = np.random.default_rng(123)
    frame = rng.integers(0, 256, size=(64, 80, 3), dtype=np.uint8)
    cfg = VisionSettings()
    got = red_mask_bgr(frame, cfg) > 0
    b = frame[:, :, 0].astype(np.int16)
    g = frame[:, :, 1].astype(np.int16)
    r = frame[:, :, 2].astype(np.int16)
    expected = (r > 165) & ((r - g) > 55) & ((r - b) > 55)
    np.testing.assert_array_equal(got, expected)

    # Unequal thresholds take the general path and still match.
    cfg2 = VisionSettings(red_min_r_minus_g=20, red_min_r_minus_b=90, red_min_r=120)
    got2 = red_mask_bgr(frame, cfg2) > 0
    expected2 = (r > 120) & ((r - g) > 20) & ((r - b) > 90)
    np.testing.assert_array_equal(got2, expected2)

    # Thresholds at/above 255 can never be satisfied strictly.
    empty = VisionSettings(red_min_r=255)
    assert not red_mask_bgr(frame, empty).any()
    edge = VisionSettings(red_min_r_minus_g=255, red_min_r_minus_b=255)
    assert not red_mask_bgr(frame, edge).any()


def test_red_mask_boundary_values() -> None:
    cfg = VisionSettings()
    cases = [
        (166, 166 - 56, 166 - 56, True),  # just above every threshold
        (165, 0, 0, False),  # R > 165 is strict
        (166, 111, 100, False),  # R-G == 55 is not > 55
        (166, 110, 111, False),  # R-B == 55 is not > 55
        (255, 200, 0, False),  # R-G == 55
        (255, 0, 200, False),  # R-B == 55
        (255, 0, 0, True),
    ]
    # BGR order
    frame = np.zeros((2, len(cases), 3), dtype=np.uint8)
    for i, (r, g, b, _) in enumerate(cases):
        frame[0, i] = (b, g, r)
    got = red_mask_bgr(frame, cfg)[0, : len(cases)] > 0
    np.testing.assert_array_equal(got, [expected for *_rest, expected in cases])


def test_red_mask_hsv_and_mode_dispatch() -> None:
    frame = _frame(120, 80)
    _draw_ball(frame, 30, 40, 10)
    frame[20, 20] = (40, 200, 40)  # green: not red
    frame[20, 40] = (255, 255, 255)  # white: not red
    cfg_hsv = VisionSettings(red_mode="hsv")
    hsv = red_mask_hsv(frame, cfg_hsv)
    assert hsv[40, 30] > 0
    assert hsv[20, 20] == 0 and hsv[20, 40] == 0
    np.testing.assert_array_equal(red_mask(frame, cfg_hsv), hsv)
    bgr = red_mask(frame, VisionSettings(red_mode="bgr"))
    assert bgr[40, 30] > 0
    assert bgr[20, 20] == 0 and bgr[20, 40] == 0
    with pytest.raises(VisionError, match="Unknown red_mode"):
        red_mask(frame, VisionSettings(red_mode="lab"))


def test_white_mask_is_strict() -> None:
    cfg = VisionSettings()
    frame = np.zeros((1, 5, 3), dtype=np.uint8)
    frame[0, 0] = (226, 226, 226)  # BGR: all strictly above 225
    frame[0, 1] = (225, 225, 225)  # equal to threshold is not white
    frame[0, 2] = (255, 255, 225)  # blue channel fails
    frame[0, 3] = (255, 225, 255)  # green channel fails
    frame[0, 4] = (225, 255, 255)  # red channel fails
    mask = white_mask(frame, cfg)
    np.testing.assert_array_equal(mask[0] > 0, [True, False, False, False, False])
    assert not white_mask(frame, VisionSettings(white_min=255)).any()
    assert (white_mask(frame, VisionSettings(white_min=-1)) > 0).all()


def test_extract_blobs_centroid_area_radius_and_min_area() -> None:
    mask = np.zeros((200, 300), dtype=np.uint8)
    cv2.circle(mask, (100, 90), 12, 1, thickness=-1, lineType=cv2.LINE_8)
    # A 2x2 speck (area 4) must be dropped when min_area=20.
    mask[150:152, 150:152] = 1
    # A second disc right at the min-area threshold (3x3, area 9) is dropped
    # with min_area=20 but kept with a lower threshold.
    mask[50:53, 250:253] = 1
    blobs = extract_blobs(mask, min_area=20)
    assert len(blobs) == 1
    assert len(extract_blobs(mask, min_area=9)) == 2
    blob = blobs[0]
    assert blob.cx == pytest.approx(100.0, abs=0.6)
    assert blob.cy == pytest.approx(90.0, abs=0.6)
    assert blob.area >= 400
    assert blob.radius == pytest.approx(math.sqrt(blob.area / math.pi))
    assert 11.0 < blob.radius < 13.5
    assert not blob.touches_edge
    assert blob.width == blob.height == 25


def test_edge_clipped_blob_uses_standard_radius() -> None:
    mask = np.zeros((120, 160), dtype=np.uint8)
    # Ball centered almost on the crop border: clipped bbox touches the edge.
    cv2.circle(mask, (3, 60), 12, 1, thickness=-1)
    cv2.circle(mask, (80, 60), 12, 1, thickness=-1)
    blobs = extract_blobs(mask, min_area=20, edge_radius=12.0)
    assert len(blobs) == 2
    clipped = next(b for b in blobs if b.touches_edge)
    full = next(b for b in blobs if not b.touches_edge)
    assert clipped.radius == 12.0
    assert clipped.area < full.area
    assert clipped.left == 0
    assert full.radius == pytest.approx(math.sqrt(full.area / math.pi))
    assert full.radius < 12.0


def test_extract_player_prefers_round_dot_over_white_distractors() -> None:
    frame = _frame(660, 540)
    # A blocky white square and text-like strokes are white but not dot-like.
    cv2.rectangle(frame, (60, 60), (80, 80), (255, 255, 255), -1)
    cv2.putText(
        frame, "PERFECT", (180, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA
    )
    _draw_player(frame, 330, 270)
    mask = white_mask(frame, VisionSettings())
    cfg = VisionSettings()
    obs = extract_player(mask, cfg, expected_player_radius=6.0)
    assert obs is not None and not obs.fallback
    assert obs.x == pytest.approx(330.0, abs=0.7)
    assert obs.y == pytest.approx(270.0, abs=0.7)
    assert 5.0 <= obs.radius <= 7.0

    # With a fallback near the real dot the nearby blob wins even if the square
    # would score similarly on shape.
    obs2 = extract_player(mask, cfg, 6.0, fallback_player=(325.0, 275.0))
    assert obs2 is not None and not obs2.fallback
    assert obs2.x == pytest.approx(330.0, abs=0.7)


def test_extract_player_fallback_when_occluded_or_too_far() -> None:
    cfg = VisionSettings()
    empty = np.zeros((200, 300), dtype=np.uint8)
    assert extract_player(empty, cfg, 6.0) is None
    fb = extract_player(empty, cfg, 6.0, fallback_player=(120.0, 80.0), fallback_radius=5.5)
    assert fb is not None
    assert fb.fallback and fb.x == 120.0 and fb.y == 80.0 and fb.radius == 5.5

    frame = _frame(300, 200)
    _draw_player(frame, 40, 40)
    mask = white_mask(frame, cfg)
    # Far-away dot is rejected in favour of the cursor fallback.
    far = extract_player(mask, cfg, 6.0, fallback_player=(250.0, 150.0))
    assert far is not None and far.fallback
    assert (far.x, far.y) == (250.0, 150.0)
    # Without a fallback the dot is still found.
    found = extract_player(mask, cfg, 6.0)
    assert found is not None and not found.fallback
    assert found.x == pytest.approx(40.0, abs=0.7)


def test_player_touching_arena_edge_uses_expected_radius() -> None:
    frame = _frame(300, 200)
    _draw_player(frame, 2, 100, radius=6)
    cfg = VisionSettings()
    obs = extract_player(white_mask(frame, cfg), cfg, expected_player_radius=6.0)
    assert obs is not None
    assert obs.touches_edge
    assert obs.radius == 6.0
    assert obs.x < 6.0


def test_extract_frame_roi_matches_full_frame_and_reports_global_coords() -> None:
    cfg = VisionSettings()
    frame = _frame(660, 540)
    _draw_ball(frame, 500, 100, 12)
    _draw_ball(frame, 10, 535, 12)  # clipped at bottom-left crop corner
    _draw_player(frame, 332, 271, radius=6)
    # White popup far outside the cursor ROI should not matter.
    cv2.rectangle(frame, (40, 40), (56, 56), (255, 255, 255), -1)

    det = extract_frame(
        frame,
        cfg,
        expected_ball_radius=12.0,
        expected_player_radius=6.0,
        fallback_player=(330.0, 270.0),
        fallback_radius=6.0,
    )
    assert len(det.hazards) == 2
    edge = next(h for h in det.hazards if h.touches_edge)
    assert edge.radius == 12.0
    interior = next(h for h in det.hazards if not h.touches_edge)
    assert interior.cx == pytest.approx(500.0, abs=0.6)
    assert interior.cy == pytest.approx(100.0, abs=0.6)
    assert det.player is not None and not det.player.fallback
    assert det.player.x == pytest.approx(332.0, abs=0.5)
    assert det.player.y == pytest.approx(271.0, abs=0.5)
    assert 5.2 <= det.player.radius <= 6.8

    # If the dot is not where the cursor claims and is farther than max_jump,
    # ROI extraction falls back to the cursor position (as the full path does).
    det_far = extract_frame(
        frame,
        cfg,
        expected_ball_radius=12.0,
        expected_player_radius=6.0,
        fallback_player=(100.0, 400.0),
        fallback_radius=5.0,
    )
    assert det_far.player is not None and det_far.player.fallback
    assert det_far.player.x == 100.0 and det_far.player.y == 400.0
    assert det_far.player.radius == 5.0


def test_extract_frame_player_bounds_ignore_opponent_white_dot() -> None:
    cfg = VisionSettings()
    bounds = (330, 0, 660, 540)
    # Ranked 1v1: opponent's white dot in the left half, ours in the right
    # half, and a red hazard in the opponent's half (hazards stay full-frame).
    frame = _frame()
    _draw_ball(frame, 100, 100)
    _draw_player(frame, 300, 270)  # opponent's white dot (left half)
    _draw_player(frame, 500, 270)  # our white dot (right half)

    det = extract_frame(frame, cfg, 12.0, 6.0, fallback_player=None, player_bounds=bounds)
    assert det.player is not None and not det.player.fallback
    assert det.player.x == pytest.approx(500.0, abs=0.7)
    assert det.player.y == pytest.approx(270.0, abs=0.7)
    assert len(det.hazards) == 1  # full-frame hazard mask is unchanged
    assert det.hazards[0].cx == pytest.approx(100.0, abs=1.0)

    # Without bounds the opponent dot is a valid candidate too (baseline).
    det_full = extract_frame(frame, cfg, 12.0, 6.0, fallback_player=None)
    assert det_full.player is not None
    assert det_full.player.x in (pytest.approx(300.0, abs=1.0), pytest.approx(500.0, abs=1.0))


def test_player_bounds_reject_opponent_dot_within_fallback_jump() -> None:
    cfg = VisionSettings()
    bounds = (330, 0, 660, 540)
    # Our white dot is cursor-occluded (missing).  The opponent's white dot is
    # at (320,270), only 20 px from our fallback (340,270) and inside the
    # 90 px fallback jump window, so on the full frame it would be picked.
    frame = _frame()
    _draw_player(frame, 320, 270)

    det_full = extract_frame(
        frame, cfg, 12.0, 6.0, fallback_player=(340.0, 270.0), fallback_radius=6.0
    )
    assert det_full.player is not None and not det_full.player.fallback
    assert det_full.player.x == pytest.approx(320.0, abs=0.7)

    det = extract_frame(
        frame,
        cfg,
        12.0,
        6.0,
        fallback_player=(340.0, 270.0),
        fallback_radius=6.0,
        player_bounds=bounds,
    )
    assert det.player is not None and det.player.fallback
    assert det.player.x == pytest.approx(340.0)
    assert det.player.y == pytest.approx(270.0)


def test_player_bounds_use_full_frame_shape_for_edge_detection() -> None:
    cfg = VisionSettings()
    bounds = (330, 0, 660, 540)
    # Our dot sits right at the midline and is clipped by the bounds window;
    # that is not the arena crop edge, so touches_edge must stay False.
    frame = _frame()
    _draw_player(frame, 333, 270)
    det = extract_frame(
        frame,
        cfg,
        12.0,
        6.0,
        fallback_player=(333.0, 270.0),
        fallback_radius=6.0,
        player_bounds=bounds,
    )
    assert det.player is not None and not det.player.fallback
    assert det.player.touches_edge is False
    assert det.player.x == pytest.approx(333.0, abs=1.0)
    # Without fallback the bounded (non-full-frame) ROI path is used too.
    det2 = extract_frame(frame, cfg, 12.0, 6.0, fallback_player=None, player_bounds=bounds)
    assert det2.player is not None and not det2.player.fallback
    assert det2.player.touches_edge is False
    assert det2.player.x == pytest.approx(333.0, abs=1.0)


def test_extract_frame_without_fallback_scans_full_frame() -> None:
    cfg = VisionSettings()
    frame = _frame(320, 240)
    _draw_player(frame, 200, 150)
    det = extract_frame(frame, cfg, 12.0, 6.0)
    assert det.player is not None and not det.player.fallback
    assert det.player.x == pytest.approx(200.0, abs=0.7)
    assert det.player.y == pytest.approx(150.0, abs=0.7)
    assert det.hazards == []


def test_vision_rejects_bad_frame_shapes() -> None:
    with pytest.raises(VisionError):
        red_mask(np.zeros((10, 10), dtype=np.uint8), VisionSettings())
    with pytest.raises(VisionError):
        white_mask(np.zeros((10, 10, 4), dtype=np.uint8)[:, :, :2].copy(), VisionSettings())


def test_extract_blobs_roi_origin_and_full_shape() -> None:
    full = np.zeros((200, 300), dtype=np.uint8)
    # Blob inside ROI touching the ROI left edge (x=100), not the full frame.
    cv2.circle(full, (105, 100), 12, 1, thickness=-1)
    roi = full[:, 100:]
    blobs = extract_blobs(
        roi, min_area=20, edge_radius=12.0, origin=(100, 0), full_shape=(200, 300)
    )
    assert len(blobs) == 1
    # Clipped on the ROI left edge (x=100), so centroid shifts slightly right of 105.
    assert 105.0 < blobs[0].cx < 110.0
    assert blobs[0].cy == pytest.approx(100.0, abs=1.0)
    assert blobs[0].touches_edge is False
    assert blobs[0].left == 100


def test_extract_frame_hazard_bounds_skips_distant_opponent_balls() -> None:
    cfg = VisionSettings()
    frame = _frame(660, 540)
    _draw_ball(frame, 100, 270, 12)  # far opponent half: ignored
    _draw_ball(frame, 300, 270, 12)  # within 52px approach margin: kept
    _draw_ball(frame, 500, 270, 12)  # own half: kept
    _draw_player(frame, 495, 270)
    det = extract_frame(
        frame,
        cfg,
        12.0,
        6.0,
        fallback_player=(495.0, 270.0),
        player_bounds=(330, 0, 660, 540),
        hazard_bounds=(278, 0, 660, 540),
    )
    xs = sorted(round(b.cx) for b in det.hazards)
    assert len(xs) == 2
    assert xs[0] == pytest.approx(300, abs=2)
    assert xs[1] == pytest.approx(500, abs=2)


def test_split_merged_blobs_splits_overlapping_balls_and_keeps_single_giant() -> None:
    mask = np.zeros((200, 200), dtype=np.uint8)
    # Two overlapping radius-12 balls separated by 18 px (connected component).
    cv2.circle(mask, (60, 80), 12, 1, thickness=-1)
    cv2.circle(mask, (78, 80), 12, 1, thickness=-1)
    unsplit = extract_blobs(mask, min_area=20, edge_radius=12.0, split_merged=False)
    assert len(unsplit) == 1
    split = extract_blobs(mask, min_area=20, edge_radius=12.0, split_merged=True)
    assert len(split) == 2
    xs = sorted(b.cx for b in split)
    assert xs[0] == pytest.approx(60.0, abs=2.5)
    assert xs[1] == pytest.approx(78.0, abs=2.5)

    # A single giant circular ball (radius 20) has area > 1.75*pi*12^2 but only
    # one distance-transform peak, so it must stay a single blob.
    giant_mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(giant_mask, (100, 100), 20, 1, thickness=-1)
    giant_blobs = extract_blobs(giant_mask, min_area=20, edge_radius=12.0, split_merged=True)
    assert len(giant_blobs) == 1
    assert giant_blobs[0].radius > 18.0


def test_extract_telegraphs_opt_in_detects_hollow_ring_only() -> None:
    frame = _frame(320, 240)
    # Faint hollow warning ring (R=145, G=35, B=35 in BGR order).
    cv2.circle(frame, (120, 120), 28, (35, 35, 145), thickness=2)
    # Solid bright red ball must NOT be detected as a telegraph.
    _draw_ball(frame, 230, 120, 12)

    cfg_off = VisionSettings(detect_telegraphs=False)
    assert extract_frame(frame, cfg_off, 12.0, 6.0).telegraphs == []

    cfg_on = VisionSettings(detect_telegraphs=True)
    det = extract_frame(frame, cfg_on, 12.0, 6.0)
    assert len(det.hazards) == 1
    assert det.hazards[0].cx == pytest.approx(230.0, abs=1.0)
    assert len(det.telegraphs) == 1
    tel = det.telegraphs[0]
    assert tel.cx == pytest.approx(120.0, abs=2.0)
    assert tel.cy == pytest.approx(120.0, abs=2.0)
    assert tel.radius == pytest.approx(28.0, abs=3.0)


def test_extract_frame_high_zoom_2x_stride_fast_path_accuracy() -> None:
    cfg = VisionSettings(detect_telegraphs=False)
    frame = _frame(1200, 980)
    _draw_ball(frame, 420, 310, 22)
    _draw_ball(frame, 880, 620, 22)
    _draw_player(frame, 600, 490, 11)
    det = extract_frame(
        frame,
        cfg,
        expected_ball_radius=22.0,
        expected_player_radius=11.0,
        fallback_player=(600.0, 490.0),
    )
    assert len(det.hazards) == 2
    by_x = sorted(det.hazards, key=lambda b: b.cx)
    assert by_x[0].cx == pytest.approx(420.0, abs=2.0)
    assert by_x[0].cy == pytest.approx(310.0, abs=2.0)
    assert by_x[0].radius == pytest.approx(22.0, abs=2.5)
    assert by_x[1].cx == pytest.approx(880.0, abs=2.0)
    assert by_x[1].cy == pytest.approx(620.0, abs=2.0)
    assert det.player is not None and not det.player.fallback
    assert det.player.x == pytest.approx(600.0, abs=1.5)
