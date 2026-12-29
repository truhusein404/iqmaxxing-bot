"""Damped cursor motion, light humanisation and native Win32 SendInput."""

from __future__ import annotations

import contextlib
import ctypes
import math
import threading
import time
from collections.abc import Callable
from ctypes import wintypes
from typing import Protocol

import numpy as np

from .config import ActuationSettings, HumanizeSettings
from .geometry import Rect
from .winapi import (
    IS_WINDOWS,
    begin_high_res_timer,
    end_high_res_timer,
    get_cursor_pos,
    get_virtual_screen_rect,
)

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

    def move_relative(self, dx: float, dy: float) -> tuple[int, int]:
        """Inject a relative mouse delta (used for custom in-game sensitivity)."""

        ix = round(float(dx))
        iy = round(float(dy))
        if ix == 0 and iy == 0:
            return self._last_position
        return self._send(ix, iy, MOUSEEVENTF_MOVE)


class CursorPacer:
    """High-frequency background cursor pacer (e.g., 240 Hz).

    Runs ``tick_fn(dt)`` smoothly between lower-FPS screen captures so cursor
    motion stays fluid even on 60 FPS capture streams.  Safe on all platforms.
    """

    def __init__(
        self,
        hz: int,
        tick_fn: Callable[[float], None],
        *,
        kill_switch: Callable[[], bool] | None = None,
    ) -> None:
        self.hz = max(1, int(hz))
        self._interval = 1.0 / float(self.hz)
        self._tick_fn = tick_fn
        self._kill_switch = kill_switch
        self._stop = threading.Event()
        self._active = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._active.set()
        self._thread = threading.Thread(target=self._run, name="iqbot-cursor-pacer", daemon=True)
        self._thread.start()

    def set_active(self, active: bool) -> None:
        if active:
            self._active.set()
        else:
            self._active.clear()

    def stop(self, timeout_s: float = 0.5) -> None:
        self._stop.set()
        self._active.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)
        self._thread = None

    def _run(self) -> None:
        timer_ok = begin_high_res_timer(1)
        last = time.perf_counter()
        next_tick = last + self._interval
        try:
            while not self._stop.is_set():
                if self._kill_switch is not None and self._kill_switch():
                    break
                now = time.perf_counter()
                if self._active.is_set():
                    dt = min(max(now - last, 1e-4), 0.05)
                    last = now
                    # Keep the pacer alive unless explicitly stopped.
                    with contextlib.suppress(Exception):
                        self._tick_fn(dt)
                else:
                    last = now
                wait = next_tick - time.perf_counter()
                if wait > 0.002:
                    self._stop.wait(wait - 0.0015)
                while not self._stop.is_set() and time.perf_counter() < next_tick:
                    time.sleep(0)
                if time.perf_counter() - next_tick > self._interval:
                    next_tick = time.perf_counter()
                next_tick += self._interval
        finally:
            if timer_ok:
                end_high_res_timer(1)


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
        self._arc_rng = np.random.default_rng(None if seed is None else seed + 1_000_003)
        self._offset = np.zeros((2,), dtype=np.float64)
        self._velocity = np.zeros((2,), dtype=np.float64)
        self._filtered_target: np.ndarray | None = None
        self._arc_bias = 0.0
        self._arc_target = 0.0
        self._speed_mult = 1.0
        self._response_mult = 1.0
        self._time_to_refresh = 0.0

    def reset(self) -> None:
        self._offset[:] = 0.0
        self._velocity[:] = 0.0
        self._filtered_target = None
        self._arc_bias = 0.0
        self._arc_target = 0.0
        self._speed_mult = 1.0
        self._response_mult = 1.0
        self._time_to_refresh = 0.0

    def reset_velocity(self) -> None:
        """Clear momentum and target filter after an external cursor jump."""

        self._velocity[:] = 0.0
        self._filtered_target = None

    def _refresh_motion(self) -> None:
        cfg = self.cfg
        self._speed_mult = 1.0 + float(self.rng.uniform(-cfg.speed_variation, cfg.speed_variation))
        self._response_mult = 1.0 + float(
            self.rng.uniform(-cfg.response_variation, cfg.response_variation)
        )
        self._arc_target = float(self._arc_rng.uniform(-1.0, 1.0))
        self._time_to_refresh = cfg.update_s

    def modulate(
        self,
        target: np.ndarray,
        base_speed: float,
        base_response: float,
        dt: float,
        *,
        urgency: float | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """Return (jittered target, speed limit px/s, response time s).

        When ``urgency`` in ``[0, 1]`` is provided, calm frames relax speed
        and add soft drift while urgent frames suppress jitter and unlock
        reflex flick headroom with a tighter response time.
        """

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

        if urgency is None:
            speed = base_speed * self._speed_mult
            response = base_response * self._response_mult
            return tgt + self._offset, float(speed), float(response)

        u = float(min(max(urgency, 0.0), 1.0))
        jitter_scale = 0.0 if u >= 0.70 else (1.0 - u / 0.70)
        if u <= 0.5:
            t = u * 2.0
            speed_scale = cfg.calm_speed_scale + (1.0 - cfg.calm_speed_scale) * t
            resp_scale = 1.15 + (1.0 - 1.15) * t
        else:
            t = (u - 0.5) * 2.0
            speed_scale = 1.0 + (cfg.panic_speed_scale - 1.0) * t
            resp_scale = 1.0 + (cfg.panic_response_scale - 1.0) * t

        eff_speed_mult = max(1.0, self._speed_mult) if u >= 0.65 else self._speed_mult
        eff_resp_mult = min(1.0, self._response_mult) if u >= 0.65 else self._response_mult
        speed = base_speed * eff_speed_mult * speed_scale
        response = base_response * eff_resp_mult * resp_scale
        return tgt + self._offset * jitter_scale, float(speed), float(response)

    def step_cursor(
        self,
        current: np.ndarray | tuple[float, float],
        target: np.ndarray | tuple[float, float],
        dt: float,
        max_speed_px_s: float,
        response_s: float,
        *,
        urgency: float = 0.0,
    ) -> np.ndarray:
        """Advance the cursor with neuromuscular velocity momentum and wrist arcs.

        Falls back to :func:`damped_step` when humanization or inertia is
        disabled.  Urgency tightens turn inertia and suppresses arc curvature
        so emergency dodges snap cleanly while calm sweeps stay fluid.
        """

        if not self.cfg.enabled or self.cfg.inertia_s <= 0.0:
            return damped_step(current, target, dt, max_speed_px_s, response_s)

        cur = np.asarray(current, dtype=np.float64)
        tgt = np.asarray(target, dtype=np.float64)
        dt = float(dt)
        if dt <= 0.0 or max_speed_px_s <= 0.0:
            return cur.copy()

        u = float(min(max(urgency, 0.0), 1.0))
        clamped_dt = min(dt, 0.1)

        # Emergency reflex mode: zero target smoothing and zero inertia lag.
        if u >= 0.75:
            self._filtered_target = tgt.copy()
            next_pos = damped_step(cur, tgt, clamped_dt, max_speed_px_s, response_s)
            self._velocity = (next_pos - cur) / max(clamped_dt, 1e-4)
            return next_pos

        # Smoothly ease arc curvature bias when a refresh updated _arc_target.
        if self._arc_target != 0.0:
            arc_alpha = -math.expm1(-clamped_dt / 0.15)
            self._arc_bias += (self._arc_target - self._arc_bias) * arc_alpha

        # Urgency-adaptive low-pass target filter removes frame-to-frame target
        # stair-stepping while keeping urgent dodge flicks snappy.
        if self.cfg.target_smooth_s > 0.0:
            if self._filtered_target is None:
                self._filtered_target = tgt.copy()
            else:
                tau_t = max(1e-4, self.cfg.target_smooth_s * (1.0 - 0.75 * u))
                alpha_t = -math.expm1(-clamped_dt / tau_t)
                self._filtered_target = (
                    self._filtered_target + (tgt - self._filtered_target) * alpha_t
                )
            eff_tgt = self._filtered_target
        else:
            eff_tgt = tgt

        delta = eff_tgt - cur
        dist = float(math.hypot(float(delta[0]), float(delta[1])))
        tau = max(1e-4, self.cfg.inertia_s * (1.0 - 0.65 * u))
        if dist <= 1e-9:
            self._velocity *= math.exp(-clamped_dt / tau)
            return cur.copy()

        if response_s > 0.0:
            v_mag = min(dist / max(float(response_s), 1e-4), float(max_speed_px_s))
        else:
            v_mag = min(dist / max(clamped_dt, 1e-4), float(max_speed_px_s))

        if u < 0.25 and self.cfg.idle_settle_px > 0.0 and dist < self.cfg.idle_settle_px:
            calm_blend = 1.0 - (u / 0.25)
            settle = 0.35 + 0.65 * (dist / self.cfg.idle_settle_px)
            v_mag *= 1.0 - calm_blend * (1.0 - settle)

        dir_u = delta / dist
        if dist > 18.0 and self.cfg.arc_strength > 0.0 and u < 0.45:
            arc = (
                self._arc_bias
                * self.cfg.arc_strength
                * (1.0 - u / 0.45)
                * min(1.0, (dist - 18.0) / 80.0)
            )
            perp = np.array([-dir_u[1], dir_u[0]], dtype=np.float64)
            dir_u = dir_u + perp * arc
            dir_norm = float(math.hypot(float(dir_u[0]), float(dir_u[1])))
            if dir_norm > 1e-12:
                dir_u = dir_u / dir_norm

        # Servo-matched 1st-order velocity blend with trapezoidal integration.
        blend = -math.expm1(-clamped_dt / tau)
        new_vel = self._velocity + (dir_u * v_mag - self._velocity) * blend
        vel_norm = float(math.hypot(float(new_vel[0]), float(new_vel[1])))
        if vel_norm > max_speed_px_s and vel_norm > 1e-12:
            new_vel = new_vel * (float(max_speed_px_s) / vel_norm)

        step = 0.5 * (self._velocity + new_vel) * clamped_dt
        step_norm = float(math.hypot(float(step[0]), float(step[1])))
        raw_delta = tgt - cur
        raw_dist = float(math.hypot(float(raw_delta[0]), float(raw_delta[1])))
        if raw_dist < 3.0 and step_norm >= raw_dist and float(np.dot(step, raw_delta)) > 0.0:
            self._velocity = new_vel * 0.3
            return tgt.copy()
        self._velocity = new_vel
        return cur + step
