"""Small Win32 layer: monitors, cursor, hotkeys and window lookup.

All coordinates returned here are physical screen pixels.  The CLI enables
per-monitor DPI awareness at startup so these agree with DXGI capture pixels.
On non-Windows systems only monitor enumeration (via mss) is available; the
hard kill switch then relies on Ctrl+C in the terminal.
"""

from __future__ import annotations

import contextlib
import ctypes
import sys
import time
from collections.abc import Iterable
from ctypes import wintypes

from .geometry import MonitorInfo, Rect

IS_WINDOWS = sys.platform == "win32"

VK_ESCAPE = 0x1B
VK_F6 = 0x75
VK_F7 = 0x76
VK_F8 = 0x77
VK_F9 = 0x78
VK_F10 = 0x79

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
MONITORINFOF_PRIMARY = 0x1

if IS_WINDOWS:
    _user32 = ctypes.WinDLL("user32", use_last_error=True)

    class _MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    _MONITORENUMPROC = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HANDLE,
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )
    _WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    _user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    _user32.GetCursorPos.restype = wintypes.BOOL
    _user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    _user32.GetAsyncKeyState.restype = ctypes.c_short
    _user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _user32.GetSystemMetrics.restype = ctypes.c_int
    _user32.EnumDisplayMonitors.argtypes = [
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        _MONITORENUMPROC,
        wintypes.LPARAM,
    ]
    _user32.EnumDisplayMonitors.restype = wintypes.BOOL
    _user32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_MONITORINFO)]
    _user32.GetMonitorInfoW.restype = wintypes.BOOL
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.restype = wintypes.BOOL
    _user32.IsIconic.argtypes = [wintypes.HWND]
    _user32.IsIconic.restype = wintypes.BOOL
    _user32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
    _user32.EnumWindows.restype = wintypes.BOOL
    _user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    _user32.GetWindowTextLengthW.restype = ctypes.c_int
    _user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetWindowTextW.restype = ctypes.c_int
    _user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetClientRect.restype = wintypes.BOOL
    _user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    _user32.ClientToScreen.restype = wintypes.BOOL
    _user32.GetForegroundWindow.argtypes = []
    _user32.GetForegroundWindow.restype = wintypes.HWND
else:  # pragma: no cover - exercised only on non-Windows hosts
    _user32 = None


def enable_dpi_awareness() -> None:
    """Make cursor/window/monitor coordinates use physical pixels.

    Must run before any window or capture object is created.  Safe to call
    more than once.
    """

    if not IS_WINDOWS or _user32 is None:
        return
    # PER_MONITOR_AWARE_V2 (-4) on Windows 10 1703+.
    with contextlib.suppress(Exception):
        set_ctx = _user32.SetProcessDpiAwarenessContext
        set_ctx.argtypes = [ctypes.c_void_p]
        set_ctx.restype = wintypes.BOOL
        if set_ctx(ctypes.c_void_p(-4)):
            return
    with contextlib.suppress(Exception):
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        if shcore.SetProcessDpiAwareness(2) == 0:  # PROCESS_PER_MONITOR_DPI_AWARE
            return
    with contextlib.suppress(Exception):
        _user32.SetProcessDPIAware()


def begin_high_res_timer(period_ms: int = 1) -> bool:
    """Request higher-resolution OS sleep timers on Windows (1 ms default)."""

    if not IS_WINDOWS:
        return False
    with contextlib.suppress(Exception):
        winmm = ctypes.WinDLL("winmm")
        winmm.timeBeginPeriod.argtypes = [wintypes.UINT]
        winmm.timeBeginPeriod.restype = wintypes.UINT
        return winmm.timeBeginPeriod(int(period_ms)) == 0
    return False


def end_high_res_timer(period_ms: int = 1) -> None:
    """Release a timer resolution request made by :func:`begin_high_res_timer`."""

    if not IS_WINDOWS:
        return
    with contextlib.suppress(Exception):
        winmm = ctypes.WinDLL("winmm")
        winmm.timeEndPeriod.argtypes = [wintypes.UINT]
        winmm.timeEndPeriod.restype = wintypes.UINT
        winmm.timeEndPeriod(int(period_ms))


def _mss_fallback_monitors() -> list[MonitorInfo]:
    try:
        import mss  # type: ignore

        with mss.mss() as sct:
            raw = list(sct.monitors[1:])
        if raw:
            # mss lists the monitors in OS order with the primary first.
            return [
                MonitorInfo(
                    index=i,
                    rect=Rect.from_xywh(
                        int(m["left"]), int(m["top"]), int(m["width"]), int(m["height"])
                    ),
                    primary=(i == 0),
                )
                for i, m in enumerate(raw)
            ]
    except Exception:
        pass
    width = 1920
    height = 1080
    if IS_WINDOWS and _user32 is not None:
        width = max(1, _user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
        height = max(1, _user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    return [MonitorInfo(index=0, rect=Rect(0, 0, width, height), primary=True)]


def enumerate_monitors() -> list[MonitorInfo]:
    """Return monitors with the primary one at index 0.

    Index 0 is always the primary display; other displays follow sorted by
    virtual-desktop position.  DXcam/BetterCam output indices are separate
    (see ``capture.output_index`` when the two orders differ).
    """

    if not IS_WINDOWS or _user32 is None:
        return _mss_fallback_monitors()

    found: list[tuple[Rect, bool]] = []

    def _callback(hmonitor, _hdc, _rect, _lparam):  # type: ignore[no-untyped-def]
        info = _MONITORINFO()
        info.cbSize = ctypes.sizeof(_MONITORINFO)
        if _user32.GetMonitorInfoW(hmonitor, ctypes.byref(info)):
            r = info.rcMonitor
            found.append(
                (
                    Rect(int(r.left), int(r.top), int(r.right), int(r.bottom)),
                    bool(info.dwFlags & MONITORINFOF_PRIMARY),
                )
            )
        return True

    callback = _MONITORENUMPROC(_callback)
    if not _user32.EnumDisplayMonitors(None, None, callback, 0) or not found:
        return _mss_fallback_monitors()

    found.sort(key=lambda item: (not item[1], item[0].top, item[0].left))
    # Guarantee a primary monitor is first even on odd virtual display drivers.
    if not found[0][1]:
        for i, (_rect, primary) in enumerate(found):
            if primary:
                found.insert(0, found.pop(i))
                break
    return [
        MonitorInfo(index=i, rect=rect, primary=primary) for i, (rect, primary) in enumerate(found)
    ]


def get_virtual_screen_rect() -> Rect:
    if IS_WINDOWS and _user32 is not None:
        left = _user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
        top = _user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
        width = _user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
        height = _user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
        if width > 0 and height > 0:
            return Rect(int(left), int(top), int(left + width), int(top + height))
    return enumerate_monitors()[0].rect


def get_cursor_pos() -> tuple[int, int]:
    """Physical-pixel position of the OS cursor."""

    if not IS_WINDOWS or _user32 is None:
        raise RuntimeError("Cursor reads via GetCursorPos are only available on Windows")
    point = wintypes.POINT()
    if not _user32.GetCursorPos(ctypes.byref(point)):
        raise ctypes.WinError(ctypes.get_last_error())
    return (int(point.x), int(point.y))


def is_key_down(vk: int) -> bool:
    if not IS_WINDOWS or _user32 is None:
        return False
    return bool(_user32.GetAsyncKeyState(vk) & 0x8000)


def is_escape_down() -> bool:
    return is_key_down(VK_ESCAPE)


def wait_for_key_release(vk: int, poll_s: float = 0.005) -> None:
    while is_key_down(vk):
        time.sleep(poll_s)


def wait_for_any_key(keys: Iterable[int], poll_s: float = 0.01, wait_release: bool = False) -> int:
    """Block until one of ``keys`` is pressed and return its virtual-key code."""

    if not IS_WINDOWS:
        raise RuntimeError("Global hotkeys are only available on Windows")
    keys = tuple(keys)
    while True:
        for vk in keys:
            if is_key_down(vk):
                if wait_release:
                    wait_for_key_release(vk, poll_s=poll_s * 0.5)
                return vk
        time.sleep(poll_s)


def find_window_by_title(substring: str) -> tuple[Rect, str] | None:
    """Find the largest visible, non-minimised top-level window whose title
    contains ``substring``.  Returns its client rectangle in screen pixels."""

    if not IS_WINDOWS or _user32 is None or not substring:
        return None
    needle = substring.casefold()
    foreground = _user32.GetForegroundWindow()
    candidates: list[tuple[int, int, Rect, str]] = []

    def _callback(hwnd, _lparam):  # type: ignore[no-untyped-def]
        if not _user32.IsWindowVisible(hwnd) or _user32.IsIconic(hwnd):
            return True
        length = _user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buffer = ctypes.create_unicode_buffer(length + 1)
        _user32.GetWindowTextW(hwnd, buffer, length + 1)
        title = buffer.value
        if needle not in title.casefold():
            return True
        rect = wintypes.RECT()
        point = wintypes.POINT(0, 0)
        if not _user32.GetClientRect(hwnd, ctypes.byref(rect)):
            return True
        if not _user32.ClientToScreen(hwnd, ctypes.byref(point)):
            return True
        width, height = int(rect.right), int(rect.bottom)
        if width < 100 or height < 100:
            return True
        candidates.append(
            (
                1 if hwnd == foreground else 0,
                width * height,
                Rect(int(point.x), int(point.y), int(point.x + width), int(point.y + height)),
                title,
            )
        )
        return True

    callback = _WNDENUMPROC(_callback)
    _user32.EnumWindows(callback, 0)
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, rect, title = candidates[0]
    return rect, title
