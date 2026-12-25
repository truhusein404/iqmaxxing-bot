"""Low-latency cropped screen capture backends.

Preference order on Windows is DXcam -> BetterCam -> python-mss.  Windows
backends capture the calibrated crop straight from the Desktop Duplication
API and return BGR NumPy arrays.  mss works cross-platform (BGRA -> BGR) and
is the automatic fallback.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import VALID_CAPTURE_BACKENDS, CaptureSettings
from .geometry import MonitorInfo, Rect
from .winapi import IS_WINDOWS, enumerate_monitors

logger = logging.getLogger(__name__)


class CaptureError(RuntimeError):
    """Raised when no capture backend can deliver frames."""


@dataclass
class CapturedFrame:
    frame: np.ndarray  # H x W x 3, BGR uint8
    timestamp: float  # seconds from a monotonic clock (DXGI present time or perf_counter)


def _to_monitor_local(region: Rect, monitor: MonitorInfo) -> tuple[int, int, int, int]:
    """DXcam/BetterCam regions are relative to the selected output."""

    if not monitor.rect.contains_rect(region):
        raise CaptureError(
            f"Capture region {region.to_tuple()} lies outside monitor "
            f"{monitor.index} {monitor.rect.to_tuple()}"
        )
    return (
        region.left - monitor.rect.left,
        region.top - monitor.rect.top,
        region.right - monitor.rect.left,
        region.bottom - monitor.rect.top,
    )


@dataclass(frozen=True)
class DxcamOutput:
    """One DXGI output as reported by DXcam/BetterCam ``output_info()``."""

    device_idx: int
    output_idx: int
    width: int
    height: int
    rotation: int
    primary: bool


_OUTPUT_INFO_RE = re.compile(
    r"Device\[(\d+)\]\s+Output\[(\d+)\]:\s+"
    r"Res:\((\d+),\s*(\d+)\)\s+Rot:(\d+)\s+Primary:(True|False)"
)


def parse_dxcam_output_info(text: str) -> list[DxcamOutput]:
    """Parse the human-readable table returned by ``dxcam.output_info()``.

    Multi-adapter machines expose several devices, each with its own
    zero-based output indices (e.g. ``Device[1] Output[0]``).  Parsing the
    table lets us pass the right ``(device_idx, output_idx)`` pair to
    ``create()`` instead of assuming every monitor lives on device 0.
    """

    outputs: list[DxcamOutput] = []
    for match in _OUTPUT_INFO_RE.finditer(text or ""):
        device, output, width, height, rotation, primary = match.groups()
        outputs.append(
            DxcamOutput(
                device_idx=int(device),
                output_idx=int(output),
                width=int(width),
                height=int(height),
                rotation=int(rotation),
                primary=primary == "True",
            )
        )
    return outputs


def _resolve_dxcam_output(
    module: Any,
    monitor: MonitorInfo,
    settings: CaptureSettings,
    monitors: Sequence[MonitorInfo] | None = None,
) -> tuple[int, int | None]:
    """Map one of our monitors to DXcam's ``(device_idx, output_idx)``.

    ``capture.output_index`` is an explicit manual override for device 0.
    Otherwise outputs are matched by primary flag and physical resolution,
    with the monitor's spatial ordinal as a tie-breaker for identical
    displays.  If the table cannot be read we fall back to the historical
    single-device behavior.
    """

    if settings.output_index is not None:
        return 0, int(settings.output_index)

    try:
        outputs = parse_dxcam_output_info(module.output_info())
    except Exception:
        outputs = []
    if not outputs:
        return 0, (None if monitor.index == 0 else int(monitor.index))

    mw, mh = monitor.rect.width, monitor.rect.height
    if monitor.primary or monitor.index == 0:
        primary_matches = [o for o in outputs if o.primary and (o.width, o.height) == (mw, mh)]
        primary_any = primary_matches or [o for o in outputs if o.primary]
        if primary_any:
            chosen = primary_any[0]
            return chosen.device_idx, chosen.output_idx

    non_primary = sorted(
        (o for o in outputs if not o.primary),
        key=lambda o: (o.device_idx, o.output_idx),
    )
    matching = [o for o in non_primary if (o.width, o.height) == (mw, mh)]
    if matching:
        ordinal = 0
        if monitors is None:
            try:
                monitors = enumerate_monitors()
            except Exception:
                monitors = None
        if monitors:
            same_size = sorted(
                (
                    m
                    for m in monitors
                    if not m.primary and m.rect.width == mw and m.rect.height == mh
                ),
                key=lambda m: m.index,
            )
            for position, candidate_monitor in enumerate(same_size):
                if candidate_monitor.index == monitor.index:
                    ordinal = position
                    break
        chosen = matching[min(ordinal, len(matching) - 1)]
        return chosen.device_idx, chosen.output_idx

    if non_primary:
        ordinal = max(0, monitor.index - 1)
        chosen = non_primary[min(ordinal, len(non_primary) - 1)]
        return chosen.device_idx, chosen.output_idx

    chosen = outputs[0]
    return chosen.device_idx, chosen.output_idx


def _create_dxcam_camera(module: Any, output: tuple[int, int | None]) -> Any:
    """Call ``module.create`` with adapter info, tolerating older forks."""

    device_idx, output_idx = output
    try:
        return module.create(device_idx=device_idx, output_idx=output_idx, output_color="BGR")
    except TypeError:
        # Older DXcam/BetterCam builds may not accept device_idx explicitly.
        return module.create(output_idx=output_idx, output_color="BGR")


class DxcamCapture:
    """Threaded DXcam/BetterCam capture of one fixed region.

    The camera thread polls the desktop at ``target_fps`` (up to 240+); the
    bot blocks on ``get_latest_frame`` which wakes when a genuinely new frame
    arrives, then uses the frame timestamp instead of assuming a fixed dt.
    """

    def __init__(
        self,
        monitor: MonitorInfo,
        region: Rect,
        settings: CaptureSettings,
        module_name: str,
    ) -> None:
        if not IS_WINDOWS:
            raise CaptureError(f"{module_name} is only available on Windows")
        self.name = module_name
        self.monitor = monitor
        self.region = region
        self.settings = settings
        self._closed = False
        self._started = False
        self._with_timestamp = True

        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            raise CaptureError(f"Python package '{module_name}' is not installed") from exc

        output = _resolve_dxcam_output(module, monitor, settings)
        camera = None
        try:
            camera = _create_dxcam_camera(module, output)
            local = _to_monitor_local(region, monitor)
            cam_w, cam_h = int(camera.width), int(camera.height)
            if local[2] > cam_w or local[3] > cam_h:
                raise CaptureError(
                    f"{module_name} output {output} is {cam_w}x{cam_h}, too small "
                    f"for region {local}; set [capture].output_index explicitly "
                    "or use backend='mss'"
                )
            target_fps = int(settings.target_fps)
            camera.start(region=local, target_fps=target_fps, video_mode=False)
            self._started = True
            self._camera = camera
        except Exception as exc:
            if camera is not None:
                with contextlib.suppress(Exception):
                    camera.release()
            if isinstance(exc, CaptureError):
                raise
            raise CaptureError(f"Could not start {module_name}: {exc}") from exc

    def grab(self) -> CapturedFrame | None:
        if self._closed:
            return None
        camera = self._camera
        try:
            if self._with_timestamp:
                try:
                    out = camera.get_latest_frame(with_timestamp=True)
                except TypeError:
                    # Older DXcam/BetterCam builds do not expose timestamps.
                    self._with_timestamp = False
                    frame = camera.get_latest_frame()
                    ts = time.perf_counter()
                else:
                    if isinstance(out, tuple) and len(out) >= 2:
                        frame, ts = out[0], out[1]
                    else:
                        frame = out
                        ts = time.perf_counter()
            else:
                frame = camera.get_latest_frame()
                ts = time.perf_counter()
        except Exception as exc:
            raise CaptureError(f"{self.name} grab failed: {exc}") from exc

        if frame is None:
            return None
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] < 3:
            raise CaptureError(
                f"{self.name} returned an unexpected frame shape {getattr(frame, 'shape', None)}"
            )
        # Take a caller-owned C-contiguous copy before spending milliseconds
        # planning: some DXcam/BetterCam builds may hand back a ring-buffer
        # view that the capture thread overwrites on its next frame.
        frame = np.array(frame, dtype=np.uint8, order="C", copy=True)
        return CapturedFrame(frame=frame, timestamp=float(ts))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        camera = getattr(self, "_camera", None)
        if camera is None:
            return
        try:
            if self._started:
                camera.stop()
        except Exception:
            logger.debug("Error stopping %s capture", self.name, exc_info=True)
        try:
            camera.release()
        except Exception:
            logger.debug("Error releasing %s capture", self.name, exc_info=True)


class MssCapture:
    """Cross-platform python-mss fallback (typically 30-75 FPS for a crop)."""

    def __init__(self, monitor: MonitorInfo, region: Rect) -> None:
        self.name = "mss"
        self.monitor = monitor
        self.region = region
        self._closed = False
        try:
            import mss  # type: ignore
        except Exception as exc:
            raise CaptureError("Python package 'mss' is not installed") from exc
        if not monitor.rect.contains_rect(region):
            raise CaptureError(
                f"Capture region {region.to_tuple()} lies outside monitor "
                f"{monitor.index} {monitor.rect.to_tuple()}"
            )
        self._sct = mss.mss()
        self._mss_region = {
            "left": int(region.left),
            "top": int(region.top),
            "width": int(region.width),
            "height": int(region.height),
        }

    def grab(self) -> CapturedFrame:
        if self._closed:
            raise CaptureError("mss capture is closed")
        try:
            shot = self._sct.grab(self._mss_region)
            timestamp = time.perf_counter()  # immediately on grab, before conversion
            buffer = np.frombuffer(shot.raw, dtype=np.uint8)
            bgra = buffer.reshape(shot.height, shot.width, 4)
            bgr = bgra[:, :, :3].copy()
        except Exception as exc:
            raise CaptureError(f"mss grab failed: {exc}") from exc
        return CapturedFrame(frame=bgr, timestamp=float(timestamp))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self._sct.close()


CaptureBackend = DxcamCapture | MssCapture


def _candidate_backend_names(backend: str) -> list[str]:
    if backend == "auto":
        return ["dxcam", "bettercam", "mss"] if IS_WINDOWS else ["mss"]
    return [backend]


def create_capture(
    backend: str,
    monitor: MonitorInfo,
    region: Rect,
    settings: CaptureSettings | None = None,
) -> CaptureBackend:
    """Create the best available backend for a fixed crop region."""

    settings = settings or CaptureSettings()
    if backend not in VALID_CAPTURE_BACKENDS:
        raise CaptureError(f"Unknown capture backend: {backend!r}")
    errors: list[str] = []
    for name in _candidate_backend_names(backend):
        try:
            if name in {"dxcam", "bettercam"}:
                cap = DxcamCapture(monitor, region, settings, module_name=name)
            else:
                cap = MssCapture(monitor, region)
            logger.info(
                "Capture backend: %s (requested=%s, %s)",
                cap.name,
                backend,
                f"{region.width}x{region.height} @ {region.left},{region.top}",
            )
            return cap
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            if backend == "auto":
                logger.warning("Capture backend %s unavailable: %s", name, exc)
    raise CaptureError("Could not create a capture backend. Tried: " + "; ".join(errors))


def _grab_single_dxcam(
    monitor: MonitorInfo,
    region: Rect,
    settings: CaptureSettings,
    module_name: str,
    timeout_s: float,
) -> CapturedFrame:
    if not IS_WINDOWS:
        raise CaptureError(f"{module_name} is only available on Windows")
    module = importlib.import_module(module_name)
    output = _resolve_dxcam_output(module, monitor, settings)
    local = _to_monitor_local(region, monitor)
    camera = _create_dxcam_camera(module, output)
    try:
        cam_w, cam_h = int(camera.width), int(camera.height)
        if local[2] > cam_w or local[3] > cam_h:
            raise CaptureError(
                f"{module_name} output is {cam_w}x{cam_h}, too small for region {local}"
            )
        deadline = time.perf_counter() + timeout_s
        while True:
            try:
                frame = camera.grab(region=local, new_frame_only=False)
            except TypeError:  # older DXcam/BetterCam grab signature
                frame = camera.grab(region=local)
            ts = time.perf_counter()
            if frame is not None:
                return CapturedFrame(frame=np.ascontiguousarray(frame), timestamp=float(ts))
            if time.perf_counter() >= deadline:
                raise CaptureError(f"{module_name} timed out waiting for a desktop frame")
            time.sleep(0.005)
    finally:
        with contextlib.suppress(Exception):
            camera.release()


def _grab_single_mss(monitor: MonitorInfo, region: Rect, timeout_s: float) -> CapturedFrame:
    try:
        import mss  # type: ignore
    except Exception as exc:
        raise CaptureError("Python package 'mss' is not installed") from exc
    if not monitor.rect.contains_rect(region):
        raise CaptureError(
            f"Capture region {region.to_tuple()} lies outside monitor "
            f"{monitor.index} {monitor.rect.to_tuple()}"
        )
    with mss.mss() as sct:
        shot = sct.grab(
            {
                "left": int(region.left),
                "top": int(region.top),
                "width": int(region.width),
                "height": int(region.height),
            }
        )
        timestamp = time.perf_counter()
        buffer = np.frombuffer(shot.raw, dtype=np.uint8)
        bgr = buffer.reshape(shot.height, shot.width, 4)[:, :, :3].copy()
    return CapturedFrame(frame=bgr, timestamp=float(timestamp))


def grab_single_frame(
    backend: str,
    monitor: MonitorInfo,
    region: Rect,
    settings: CaptureSettings | None = None,
    timeout_s: float = 1.5,
) -> CapturedFrame:
    """One-shot grab used by auto-calibration (no persistent capture thread)."""

    settings = settings or CaptureSettings()
    if backend not in VALID_CAPTURE_BACKENDS:
        raise CaptureError(f"Unknown capture backend: {backend!r}")
    errors: list[str] = []
    for name in _candidate_backend_names(backend):
        try:
            if name in {"dxcam", "bettercam"}:
                return _grab_single_dxcam(monitor, region, settings, name, timeout_s)
            return _grab_single_mss(monitor, region, timeout_s)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            if backend == "auto":
                logger.warning("One-shot backend %s unavailable: %s", name, exc)
    raise CaptureError("Could not capture a calibration frame. Tried: " + "; ".join(errors))
