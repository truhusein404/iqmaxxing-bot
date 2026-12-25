from __future__ import annotations

import pytest

from iqbot.config import BotConfig, PlayfieldSettings
from iqbot.geometry import resolve_geometry
from iqbot.playfield import (
    HALF_DESPAWN_MARGIN,
    HALF_WIDTH,
    Playfield,
    resolve_playfield,
)


def geometry(width: int = 660, height: int = 540):
    return resolve_geometry(width, height, BotConfig().geometry)


def test_full_playfield_is_the_whole_frame() -> None:
    pf = resolve_playfield(PlayfieldSettings(), geometry())
    assert pf.mode == "full" and not pf.is_half
    assert pf.rect == (0.0, 0.0, 660.0, 540.0)
    assert pf.width == 660.0 and pf.height == 540.0
    assert pf.center == (330.0, 270.0)
    assert pf.despawn_margin == 0.0
    assert (pf.cursor_x_min, pf.cursor_x_max) == (0.0, 659.0)
    assert (pf.cursor_y_min, pf.cursor_y_max) == (0.0, 539.0)
    assert pf.clamp_cursor(-20.0, 900.0) == (0.0, 539.0)
    assert pf.int_bounds(660, 540) == (0, 0, 660, 540)


def test_right_half_is_the_ranked_own_half() -> None:
    # Scale 1: the 660x540 canvas is split at x=330; the bot plays the right
    # half with own logical coordinates x in [0, 330].
    pf = resolve_playfield(PlayfieldSettings(mode="right_half"), geometry())
    assert pf.is_half
    assert pf.rect == (330.0, 0.0, 660.0, 540.0)
    assert pf.width == 330.0 and pf.height == 540.0
    assert pf.center == (495.0, 270.0)
    # The game clamps own logical x to [6, 324] -> frame-local [336, 654].
    assert (pf.cursor_x_min, pf.cursor_x_max) == (336.0, 654.0)
    assert (pf.cursor_y_min, pf.cursor_y_max) == (0.0, 539.0)
    assert pf.despawn_margin == pytest.approx(HALF_DESPAWN_MARGIN)
    assert pf.clamp_cursor(100.0, -5.0) == (336.0, 0.0)
    assert pf.clamp_cursor(900.0, 600.0) == (654.0, 539.0)
    assert pf.int_bounds(660, 540) == (330, 0, 660, 540)
    # own logical centre (165, 270) maps to frame x = 330 + 165.
    assert pf.x0 + 0.5 * HALF_WIDTH == pytest.approx(pf.center[0])


def test_left_half_is_mirrored_and_keeps_its_own_cursor_range() -> None:
    pf = resolve_playfield(PlayfieldSettings(mode="left_half"), geometry())
    assert pf.is_half and pf.mode == "left_half"
    assert pf.rect == (0.0, 0.0, 330.0, 540.0)
    assert pf.center == (165.0, 270.0)
    assert (pf.cursor_x_min, pf.cursor_x_max) == (6.0, 324.0)
    assert pf.despawn_margin == pytest.approx(HALF_DESPAWN_MARGIN)
    assert pf.int_bounds(660, 540) == (0, 0, 330, 540)


def test_half_playfield_scales_with_calibrated_frame() -> None:
    # 2x zoom: 1320x1080 crop, half = 660 px, radii and margins scale by 2.
    pf = resolve_playfield(PlayfieldSettings(mode="right_half"), geometry(1320, 1080))
    assert pf.rect == (660.0, 0.0, 1320.0, 1080.0)
    assert (pf.cursor_x_min, pf.cursor_x_max) == (672.0, 1308.0)
    assert (pf.cursor_y_min, pf.cursor_y_max) == (0.0, 1079.0)
    assert pf.despawn_margin == pytest.approx(104.0)
    assert pf.int_bounds(1320, 1080) == (660, 0, 1320, 1080)

    # Odd sizes round to integer pixel bounds without escaping the frame.
    pf_odd = resolve_playfield(PlayfieldSettings(mode="right_half"), geometry(661, 540))
    x0, y0, x1, y1 = pf_odd.int_bounds(661, 540)
    assert 0 <= x0 < x1 <= 661 and y0 == 0 and y1 == 540
    assert x1 - x0 == pytest.approx(330.5, abs=1.0)


def test_invalid_playfield_mode_raises() -> None:
    with pytest.raises(ValueError, match="playfield.mode"):
        resolve_playfield(PlayfieldSettings(mode="auto"), geometry())


def test_playfield_clamp_and_bounds_helpers_are_consistent() -> None:
    pf = Playfield(
        mode="right_half",
        x0=330.0,
        y0=0.0,
        x1=660.0,
        y1=540.0,
        cursor_x_min=336.0,
        cursor_x_max=654.0,
        cursor_y_min=0.0,
        cursor_y_max=539.0,
        despawn_margin=52.0,
    )
    assert pf.width == 330.0 and pf.height == 540.0
    assert pf.int_bounds(660, 540) == (330, 0, 660, 540)
    # out-of-range bounds are clipped to the frame
    assert pf.int_bounds(500, 400) == (330, 0, 500, 400)


def test_hazard_int_bounds_pads_half_fields_and_preserves_full() -> None:
    pf_full = resolve_playfield(PlayfieldSettings(mode="full"), geometry())
    assert pf_full.hazard_int_bounds(660, 540) == (0, 0, 660, 540)

    pf_right = resolve_playfield(PlayfieldSettings(mode="right_half"), geometry())
    assert pf_right.hazard_int_bounds(660, 540) == (330 - 52, 0, 660, 540)

    pf_left = resolve_playfield(PlayfieldSettings(mode="left_half"), geometry())
    assert pf_left.hazard_int_bounds(660, 540) == (0, 0, 330 + 52, 540)

    # 2x zoom scales the 52 px approach margin to 104 px.
    pf_2x = resolve_playfield(PlayfieldSettings(mode="right_half"), geometry(1320, 1080))
    assert pf_2x.hazard_int_bounds(1320, 1080) == (660 - 104, 0, 1320, 1080)
