"""Damped cursor motion, light humanisation and native Win32 SendInput."""

from __future__ import annotations

import ctypes
import math
from ctypes import wintypes
from typing import Protocol

import numpy as np

from .config import ActuationSettings, HumanizeSettings
from .geometry import Rect
from .winapi import IS_WINDOWS, get_cursor_pos, get_virtual_screen_rect

INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000

if IS_WINDOWS:
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _ULONG_PTR = ctypes.c_size_t

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", _ULONG_PTR),
        ]

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("mi", _MOUSEINPUT)]

    class _INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

    _user32.SendInput.argtypes = [
        wintypes.UINT,
        ctypes.POINTER(_INPUT),
        ctypes.c_int,
    ]
    _user32.SendInput.restype = wintypes.UINT
else:  # pragma: no cover
    _user32 = None
    _INPUT = None


class ActuationError(RuntimeError):
    """Raised when the OS refuses a pointer injection."""


class CursorActuator(Protocol):
    """Anything the bot loop can read the cursor from and move it with."""

    def position(self) -> tuple[int, int]:
        """Return the current cursor position in physical screen pixels."""
        ...

    def move_to_screen(self, x: float, y: float) -> tuple[int, int]:
        """Move the cursor to ``(x, y)`` and return its new screen position."""
        ...


def response_fraction(dt: float, response_s: float) -> float:
    """Fraction of the remaining distance covered in ``dt`` seconds.

    A first-order (exponential) response with time constant ``response_s``.
    The fraction is derived from elapsed time, never from the frame count, so
    the cursor trajectory is identical at 60, 144 or 240 FPS.
    """

    if response_s <= 0.0:
        return 1.0
    dt = max(0.0, float(dt))
    return float(-math.expm1(-dt / float(response_s)))


def damped_step(
    current: np.ndarray | tuple[float, float],
    target: np.ndarray | tuple[float, float],
    dt: float,
    max_speed_px_s: float,
    response_s: float,
) -> np.ndarray:
    """Advance the cursor servo toward ``target`` for ``dt`` seconds.

    The step is the smaller of the first-order response and the speed cap
    (``max_speed_px_s * dt``).  Never overshoots the target.  This is the exact
    discrete counterpart of the continuous player-trajectory model used by the
    planner, so planned paths and real motion stay consistent.
    """

    cur = np.asarray(current, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    delta = tgt - cur
    dist = float(math.hypot(float(delta[0]), float(delta[1])))
    dt = float(dt)
    if dist <= 1e-12 or dt <= 0.0 or max_speed_px_s <= 0.0:
        return cur.copy()
    step = min(dist * response_fraction(dt, response_s), float(max_speed_px_s) * dt)
    if step >= dist:
        return tgt.copy()
    return cur + delta * (step / dist)


def normalize_absolute(x: float, y: float, virtual_rect: Rect) -> tuple[int, int]:
    """Map a screen pixel to Win32's 0..65535 absolute mouse coordinate space."""

    width = max(1, virtual_rect.width)
    height = max(1, virtual_rect.height)
    nx = 0 if width == 1 else round((float(x) - virtual_rect.left) * 65535.0 / (width - 1))
    ny = 0 if height == 1 else round((float(y) - virtual_rect.top) * 65535.0 / (height - 1))
    return (max(0, min(65535, nx)), max(0, min(65535, ny)))


class Win32Actuator:
    """Move the real OS pointer with ``SendInput``.

    Absolute mode is the default: the browser receives normal pointer events
    (``isTrusted === true``) and pointer acceleration cannot distort the
    mapping.  Relative mode is provided for completeness, but Windows pointer
    ballistics may require disabling "enhance pointer precision".
    """

    def __init__(
        self,
        settings: ActuationSettings | None = None,
        virtual_rect: Rect | None = None,
    ) -> None:
        if not IS_WINDOWS or _user32 is None:
            raise ActuationError(
                "Win32 SendInput actuation requires Windows. Screen capture can "
                "fall back to mss on other platforms, but cursor injection does not."
            )
        self.settings = settings or ActuationSettings()
        if self.settings.mode not in {"absolute", "relative"}:
            raise ActuationError(f"Unsupported actuation mode: {self.settings.mode}")
        self.virtual_rect = virtual_rect or get_virtual_screen_rect()
        self._last_position = get_cursor_pos()

    @property
    def mode(self) -> str:
        return self.settings.mode

    def position(self) -> tuple[int, int]:
        self._last_position = get_cursor_pos()
        return self._last_position

    def _send(self, dx: int, dy: int, flags: int) -> tuple[int, int]:
        if _user32 is None or _INPUT is None:  # pragma: no cover
            raise ActuationError("SendInput is unavailable on this platform")
        inp = _INPUT(
            type=INPUT_MOUSE,
            u=_INPUTUNION(
                mi=_MOUSEINPUT(
                    dx=int(dx),
                    dy=int(dy),
                    mouseData=0,
                    dwFlags=int(flags),
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )
        sent = _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))
        if sent != 1:
            err = ctypes.get_last_error()
            raise ActuationError(
                "SendInput failed "
                f"(WinError {err}: {ctypes.FormatError(err)}). "
                "Make sure the game window is not running elevated relative to "
                "this terminal and that the desktop is unlocked."
            )
        self._last_position = get_cursor_pos()
        return self._last_position

    def move_to_screen(self, x: float, y: float) -> tuple[int, int]:
        vr = self.virtual_rect
        tx = round(min(max(float(x), vr.left), vr.right - 1))
        ty = round(min(max(float(y), vr.top), vr.bottom - 1))
        if self.settings.mode == "absolute":
            nx, ny = normalize_absolute(tx, ty, vr)
            return self._send(
                nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
            )
        cur_x, cur_y = get_cursor_pos()
        dx, dy = tx - cur_x, ty - cur_y
        if dx == 0 and dy == 0:
            self._last_position = (cur_x, cur_y)
            return self._last_position
        return self._send(dx, dy, MOUSEEVENTF_MOVE)


class Humanizer:
    """Small, safety-margin-sized imperfections that avoid robotic motion.

    * Target jitter is a smooth Ornstein-Uhlenbeck process (correlated noise),
      not per-frame white noise, so motion stays fluid.
    * The servo's speed limit and response time are varied slightly and
      refreshed a few times per second.  The planner's safety margin absorbs
      the ~1 px jitter.
    """

    def __init__(self, cfg: HumanizeSettings, seed: int | None = None) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self._offset = np.zeros((2,), dtype=np.float64)
        self._speed_mult = 1.0
        self._response_mult = 1.0
        self._time_to_refresh = 0.0

    def reset(self) -> None:
        self._offset[:] = 0.0
        self._speed_mult = 1.0
        self._response_mult = 1.0
        self._time_to_refresh = 0.0

    def _refresh_motion(self) -> None:
        cfg = self.cfg
        self._speed_mult = 1.0 + float(self.rng.uniform(-cfg.speed_variation, cfg.speed_variation))
        self._response_mult = 1.0 + float(
            self.rng.uniform(-cfg.response_variation, cfg.response_variation)
        )
        self._time_to_refresh = cfg.update_s

    def modulate(
        self,
        target: np.ndarray,
        base_speed: float,
        base_response: float,
        dt: float,
    ) -> tuple[np.ndarray, float, float]:
        """Return (jittered target, speed limit px/s, response time s)."""

        tgt = np.asarray(target, dtype=np.float64).copy()
        if not self.cfg.enabled:
            return tgt, float(base_speed), float(base_response)

        dt = float(min(max(dt, 0.0), 0.1))
        cfg = self.cfg
        rho = math.exp(-dt / cfg.jitter_correlation_s)
        noise_scale = math.sqrt(max(0.0, 1.0 - rho * rho)) * cfg.jitter_px
        self._offset = rho * self._offset + noise_scale * self.rng.standard_normal(2)
        self._time_to_refresh -= dt
        if self._time_to_refresh <= 0.0:
            self._refresh_motion()
        speed = base_speed * self._speed_mult
        response = base_response * self._response_mult
        return tgt + self._offset, float(speed), float(response)
