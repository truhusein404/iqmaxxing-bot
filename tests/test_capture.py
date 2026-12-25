from __future__ import annotations

import sys
import time
import types

import numpy as np
import pytest

import iqbot.capture as capture_mod
from iqbot.capture import (
    CapturedFrame,
    CaptureError,
    DxcamCapture,
    MssCapture,
    _create_dxcam_camera,
    _grab_single_dxcam,
    _resolve_dxcam_output,
    _to_monitor_local,
    create_capture,
    grab_single_frame,
    parse_dxcam_output_info,
)
from iqbot.config import CaptureSettings
from iqbot.geometry import MonitorInfo, Rect

OUTPUT_TABLE = """Device[0] Output[0]: Res:(2560, 1440) Rot:0 Primary:True
Device[0] Output[1]: Res:(1080, 1920) Rot:90 Primary:False
Device[1] Output[0]: Res:(2560, 1600) Rot:0 Primary:False"""


def sample_monitors() -> list[MonitorInfo]:
    return [
        MonitorInfo(0, Rect(0, 0, 2560, 1440), True),
        MonitorInfo(1, Rect(-1080, -370, 0, 1550), False),
        MonitorInfo(2, Rect(2560, -151, 5120, 1449), False),
    ]


def fake_module(output_info: str = OUTPUT_TABLE, create_fn=None):
    mod = types.SimpleNamespace()
    mod.output_info = lambda: output_info
    mod.create = create_fn or (lambda **kwargs: kwargs)
    return mod


def test_parse_dxcam_output_info() -> None:
    outputs = parse_dxcam_output_info(OUTPUT_TABLE + "\n")
    assert [
        (o.device_idx, o.output_idx, o.width, o.height, o.rotation, o.primary) for o in outputs
    ] == [
        (0, 0, 2560, 1440, 0, True),
        (0, 1, 1080, 1920, 90, False),
        (1, 0, 2560, 1600, 0, False),
    ]
    assert parse_dxcam_output_info("") == []
    assert parse_dxcam_output_info("garbage") == []


def test_resolve_dxcam_output_across_adapters() -> None:
    mon = sample_monitors()
    mod = fake_module()
    settings = CaptureSettings()
    assert _resolve_dxcam_output(mod, mon[0], settings, mon) == (0, 0)
    assert _resolve_dxcam_output(mod, mon[1], settings, mon) == (0, 1)
    assert _resolve_dxcam_output(mod, mon[2], settings, mon) == (1, 0)


def test_resolve_dxcam_output_explicit_override_and_missing_info() -> None:
    mon = sample_monitors()
    mod = fake_module()
    assert _resolve_dxcam_output(mod, mon[2], CaptureSettings(output_index=1), mon) == (0, 1)
    assert _resolve_dxcam_output(mod, mon[0], CaptureSettings(output_index=0), mon) == (0, 0)

    broken = types.SimpleNamespace(
        output_info=lambda: (_ for _ in ()).throw(RuntimeError("no dxgi"))
    )
    # Historical single-device fallback.
    assert _resolve_dxcam_output(broken, mon[0], CaptureSettings(), mon) == (0, None)
    assert _resolve_dxcam_output(broken, mon[1], CaptureSettings(), mon) == (0, 1)
    assert _resolve_dxcam_output(fake_module(""), mon[2], CaptureSettings(), mon) == (0, 2)


def test_resolve_dxcam_output_tie_breaks_same_size_non_primary_outputs() -> None:
    mons = [
        MonitorInfo(0, Rect(0, 0, 1920, 1080), True),
        MonitorInfo(1, Rect(-1920, 0, 0, 1080), False),
        MonitorInfo(2, Rect(1920, 0, 3840, 1080), False),
    ]
    mod = fake_module(
        "Device[0] Output[0]: Res:(1920, 1080) Rot:0 Primary:True\n"
        "Device[0] Output[1]: Res:(1920, 1080) Rot:0 Primary:False\n"
        "Device[1] Output[0]: Res:(1920, 1080) Rot:0 Primary:False"
    )
    # monitor 0 primary -> Device 0 Output 0; non-primary identical displays
    # are matched by spatial ordinal among same-size monitors.
    assert _resolve_dxcam_output(mod, mons[0], CaptureSettings(), mons) == (0, 0)
    assert _resolve_dxcam_output(mod, mons[1], CaptureSettings(), mons) == (0, 1)
    assert _resolve_dxcam_output(mod, mons[2], CaptureSettings(), mons) == (1, 0)


def test_resolve_dxcam_output_falls_back_when_resolution_has_no_match() -> None:
    mons = [
        MonitorInfo(0, Rect(0, 0, 2560, 1440), True),
        MonitorInfo(1, Rect(-1080, -370, 0, 1550), False),
        MonitorInfo(2, Rect(2560, -151, 5120, 1449), False),
    ]
    # A monitor whose physical size is not in the DXGI table (e.g. mirrored
    # display): falls back to non-primary ordinal rather than crashing.
    mod = fake_module(
        "Device[0] Output[0]: Res:(1920, 1080) Rot:0 Primary:True\n"
        "Device[0] Output[1]: Res:(1280, 720) Rot:0 Primary:False"
    )
    chosen = _resolve_dxcam_output(mod, mons[2], CaptureSettings(), mons)
    assert chosen == (0, 1)  # non_primary[ordinal=max(0, 2-1)=1 clamped to 0]


def test_create_dxcam_camera_handles_old_signature() -> None:
    calls: list[dict] = []

    def new_create(**kwargs):
        calls.append(kwargs)
        return ("camera", kwargs)

    assert _create_dxcam_camera(fake_module(create_fn=new_create), (1, 0)) == (
        "camera",
        {"device_idx": 1, "output_idx": 0, "output_color": "BGR"},
    )

    def old_create(output_idx, output_color):
        calls.append({"old": True, "output_idx": output_idx, "output_color": output_color})
        return ("old", output_idx)

    old_mod = types.SimpleNamespace(output_info=lambda: "", create=old_create)
    assert _create_dxcam_camera(old_mod, (1, 0)) == ("old", 0)
    assert calls[-1] == {"old": True, "output_idx": 0, "output_color": "BGR"}


def test_to_monitor_local_translates_to_monitor_coordinates() -> None:
    mon = sample_monitors()[1]  # left monitor: origin (-1080, -370)
    region = Rect(-1000, -300, -800, -100)
    assert _to_monitor_local(region, mon) == (80, 70, 280, 270)
    with pytest.raises(CaptureError, match="lies outside monitor"):
        _to_monitor_local(Rect(-1200, -300, -800, -100), mon)


class FakeCamera:
    def __init__(self, width: int = 800, height: int = 600, timestamp_mode: str = "tuple"):
        self.width = width
        self.height = height
        self.timestamp_mode = timestamp_mode
        self.start_args: dict | None = None
        self.started = False
        self.stopped = False
        self.released = False
        self.frames: list[np.ndarray | None] = []
        self.frame_ts = 123.5
        self.grab_calls: list[tuple] = []
        self.grabs: list[object] = []
        self.grab_error: Exception | None = None

    def start(self, region=None, target_fps=60, video_mode=False, delay=0):
        self.start_args = {
            "region": region,
            "target_fps": target_fps,
            "video_mode": video_mode,
            "delay": delay,
        }
        self.started = True

    def get_latest_frame(self, *args, **kwargs):
        if "with_timestamp" in kwargs and self.timestamp_mode == "none":
            raise TypeError("unexpected keyword argument 'with_timestamp'")
        if self.grab_error is not None:
            raise self.grab_error
        frame = self.frames.pop(0) if self.frames else None
        if self.timestamp_mode == "tuple" and "with_timestamp" in kwargs:
            return frame, self.frame_ts
        if self.timestamp_mode == "old_tuple":
            return frame, self.frame_ts
        return frame

    def grab(self, region=None, new_frame_only=False):
        self.grab_calls.append((region, new_frame_only))
        if self.grabs:
            result = self.grabs.pop(0)
            if isinstance(result, Exception):
                raise result
            return result
        return None

    def stop(self):
        self.stopped = True

    def release(self):
        self.released = True


def test_dxcam_capture_threaded_lifecycle(monkeypatch) -> None:
    cam = FakeCamera()
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    cam.frames = [frame, frame, None]
    created: list[dict] = []

    def fake_create(**kwargs):
        created.append(kwargs)
        return cam

    mod = fake_module(
        "Device[0] Output[0]: Res:(800, 600) Rot:0 Primary:True", create_fn=fake_create
    )
    monkeypatch.setitem(sys.modules, "dxcam", mod)
    monkeypatch.setattr(capture_mod, "IS_WINDOWS", True)

    mon = MonitorInfo(0, Rect(0, 0, 800, 600), True)
    region = Rect(20, 30, 220, 130)
    cap = DxcamCapture(mon, region, CaptureSettings(target_fps=120), "dxcam")
    assert created == [{"device_idx": 0, "output_idx": 0, "output_color": "BGR"}]
    assert cam.started
    assert cam.start_args == {
        "region": (20, 30, 220, 130),
        "target_fps": 120,
        "video_mode": False,
        "delay": 0,
    }

    got = cap.grab()
    assert isinstance(got, CapturedFrame)
    assert got.frame.shape == (100, 200, 3)
    assert got.frame.flags["C_CONTIGUOUS"]
    assert got.timestamp == 123.5
    # The returned frame is a caller-owned copy, not the camera's buffer.
    assert got.frame is not frame
    assert not np.shares_memory(got.frame, frame)
    frame[0, 0, 0] = 99
    assert got.frame[0, 0, 0] == 0
    frame[0, 0, 0] = 0
    cam.frames.append(frame)
    assert cap.grab().timestamp == 123.5
    assert cap.grab() is None

    cam.frames = [frame]
    cam.frame_ts = 200.25
    assert cap.grab().timestamp == 200.25

    cap.close()
    assert cam.stopped and cam.released
    assert cap.grab() is None
    # Second close is idempotent.
    cam.stopped = False
    cap.close()
    assert not cam.stopped


def test_dxcam_capture_falls_back_when_timestamps_unsupported(monkeypatch) -> None:
    cam = FakeCamera(timestamp_mode="none")
    frame = np.zeros((40, 50, 3), dtype=np.uint8)
    cam.frames = [frame, frame]
    mod = fake_module(create_fn=lambda **kwargs: cam)
    monkeypatch.setitem(sys.modules, "dxcam", mod)
    monkeypatch.setattr(capture_mod, "IS_WINDOWS", True)

    cap = DxcamCapture(
        MonitorInfo(0, Rect(0, 0, 800, 600), True),
        Rect(0, 0, 50, 40),
        CaptureSettings(),
        "dxcam",
    )
    before = time.perf_counter()
    first = cap.grab()
    after = time.perf_counter()
    assert first is not None
    assert before <= first.timestamp <= after
    assert cap._with_timestamp is False
    second = cap.grab()
    assert second is not None and second.timestamp >= first.timestamp


def test_dxcam_capture_wraps_errors_and_releases_camera(monkeypatch) -> None:
    mon = MonitorInfo(0, Rect(0, 0, 800, 600), True)
    settings = CaptureSettings()

    # Region larger than the camera output: fails during construction and
    # releases the camera.
    small = FakeCamera(width=400, height=300)
    mod = fake_module(create_fn=lambda **kwargs: small)
    monkeypatch.setitem(sys.modules, "dxcam", mod)
    monkeypatch.setattr(capture_mod, "IS_WINDOWS", True)
    with pytest.raises(CaptureError, match="too small for region"):
        DxcamCapture(mon, Rect(0, 0, 600, 100), settings, "dxcam")
    assert small.released and not small.started

    # Grab exception is wrapped as CaptureError.
    cam = FakeCamera()
    cam.grab_error = RuntimeError("desktop switched")
    monkeypatch.setitem(sys.modules, "dxcam", fake_module(create_fn=lambda **kwargs: cam))
    cap = DxcamCapture(mon, Rect(0, 0, 100, 100), settings, "dxcam")
    with pytest.raises(CaptureError, match="dxcam grab failed: desktop switched"):
        cap.grab()
    # Unexpected frame shape is rejected.
    cam.grab_error = None
    cam.frames = [np.zeros((10, 10), dtype=np.uint8)]
    with pytest.raises(CaptureError, match="unexpected frame shape"):
        cap.grab()
    cap.close()

    # Missing module.
    with pytest.raises(CaptureError, match="not installed"):
        DxcamCapture(mon, Rect(0, 0, 100, 100), settings, "definitely_not_a_module_xyz")
    # Non-Windows guard.
    monkeypatch.setattr(capture_mod, "IS_WINDOWS", False)
    with pytest.raises(CaptureError, match="only available on Windows"):
        DxcamCapture(mon, Rect(0, 0, 100, 100), settings, "dxcam")


def test_grab_single_dxcam_retries_until_first_frame(monkeypatch) -> None:
    mon = MonitorInfo(0, Rect(0, 0, 800, 600), True)
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    cam = FakeCamera()
    cam.grabs = [None, None, frame]
    mod = fake_module(create_fn=lambda **kwargs: cam)
    monkeypatch.setitem(sys.modules, "dxcam", mod)
    monkeypatch.setattr(capture_mod, "IS_WINDOWS", True)

    got = _grab_single_dxcam(mon, Rect(40, 50, 120, 110), CaptureSettings(), "dxcam", 1.0)
    assert got.frame.shape == (60, 80, 3)
    assert got.timestamp > 0
    assert cam.grab_calls[:3] == [((40, 50, 120, 110), False)] * 3
    assert cam.released

    # Timeout when the first-frame query keeps returning None.
    timeout_cam = FakeCamera()
    timeout_cam.grabs = []
    monkeypatch.setitem(sys.modules, "dxcam", fake_module(create_fn=lambda **kwargs: timeout_cam))
    with pytest.raises(CaptureError, match="timed out waiting for a desktop frame"):
        _grab_single_dxcam(mon, Rect(40, 50, 120, 110), CaptureSettings(), "dxcam", 0.03)
    assert timeout_cam.released

    # Old grab signature without new_frame_only.
    class OldGrabCamera(FakeCamera):
        def grab(self, region=None):
            self.grab_calls.append((region, "old"))
            return frame

    old_cam = OldGrabCamera()
    old_cam.grabs = [RuntimeError("TypeError raised below")]
    # Use a camera whose first gated call raises TypeError for the keyword form.
    calls = {"n": 0}

    def grab_compat(region=None, **kwargs):
        calls["n"] += 1
        if "new_frame_only" in kwargs:
            raise TypeError("unexpected keyword argument 'new_frame_only'")
        return frame

    old_cam.grab = grab_compat  # type: ignore[method-assign]
    monkeypatch.setitem(sys.modules, "dxcam", fake_module(create_fn=lambda **kwargs: old_cam))
    got2 = _grab_single_dxcam(mon, Rect(0, 0, 80, 60), CaptureSettings(), "dxcam", 0.5)
    assert got2.frame.shape == (60, 80, 3)
    assert calls["n"] == 2
    assert old_cam.released


class FakeShot:
    def __init__(self, width: int, height: int, bgra: np.ndarray | None = None):
        self.width = width
        self.height = height
        if bgra is None:
            bgra = np.zeros((height, width, 4), dtype=np.uint8)
        self.raw = np.ascontiguousarray(bgra).tobytes()


class FakeMss:
    def __init__(self):
        self.regions: list[dict] = []
        self.closed = False
        self.shot: FakeShot | None = None

    def grab(self, region: dict):
        self.regions.append(region)
        return self.shot

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False


def _install_fake_mss(monkeypatch, fake: FakeMss):
    mod = types.SimpleNamespace(mss=lambda: fake)
    monkeypatch.setitem(sys.modules, "mss", mod)
    return mod


def test_mss_capture_converts_bgra_and_uses_global_coordinates(monkeypatch) -> None:
    fake = FakeMss()
    bgra = np.zeros((50, 100, 4), dtype=np.uint8)
    bgra[:, :] = (10, 20, 30, 255)  # B, G, R, A
    fake.shot = FakeShot(100, 50, bgra)
    _install_fake_mss(monkeypatch, fake)

    mon = MonitorInfo(1, Rect(-1080, -370, 0, 1550), False)
    region = Rect(-1000, -300, -900, -250)  # 100x50 screen rect
    cap = MssCapture(mon, region)
    got = cap.grab()
    assert isinstance(got, CapturedFrame)
    assert got.frame.shape == (50, 100, 3)
    assert fake.regions == [{"left": -1000, "top": -300, "width": 100, "height": 50}]
    assert tuple(got.frame[0, 0]) == (10, 20, 30)
    assert got.timestamp > 0

    # Frame is caller-owned: mutating the shot's raw buffer does not alias it.
    cap.close()
    assert fake.closed
    with pytest.raises(CaptureError, match="closed"):
        cap.grab()

    with pytest.raises(CaptureError, match="lies outside monitor"):
        MssCapture(mon, Rect(0, 0, 100, 100))

    # Fake shot shape mismatch is wrapped.
    fake2 = FakeMss()
    fake2.shot = FakeShot(30, 20, np.zeros((10, 10, 4), dtype=np.uint8))  # 10x10 data, 30x20 dims
    _install_fake_mss(monkeypatch, fake2)
    cap2 = MssCapture(mon, region)
    with pytest.raises(CaptureError, match="mss grab failed"):
        cap2.grab()


def test_grab_single_frame_mss_uses_context_manager(monkeypatch) -> None:
    fake = FakeMss()
    bgra = np.full((15, 25, 4), 200, dtype=np.uint8)
    bgra[:, :, 3] = 128
    fake.shot = FakeShot(25, 15, bgra)
    _install_fake_mss(monkeypatch, fake)
    mon = MonitorInfo(0, Rect(0, 0, 800, 600), True)
    got = grab_single_frame("mss", mon, Rect(5, 6, 30, 21), CaptureSettings())
    assert got.frame.shape == (15, 25, 3)
    assert tuple(got.frame[0, 0]) == (200, 200, 200)
    assert fake.regions == [{"left": 5, "top": 6, "width": 25, "height": 15}]
    assert fake.closed
    # mss ignores target fps, timeout args are accepted.
    with pytest.raises(CaptureError, match="lies outside monitor"):
        grab_single_frame("mss", mon, Rect(790, 590, 900, 700), CaptureSettings(), timeout_s=0.1)


def test_create_capture_auto_falls_back_in_order(monkeypatch) -> None:
    mon = MonitorInfo(0, Rect(0, 0, 800, 600), True)
    region = Rect(10, 10, 110, 110)
    attempts: list[str] = []

    class FakeCap:
        def __init__(self, name):
            self.name = name

        def close(self):
            pass

    def fake_dxcam(monitor, region, settings, module_name):
        attempts.append(module_name)
        raise CaptureError(f"{module_name} unavailable")

    def fake_mss(monitor, region):
        attempts.append("mss")
        return FakeCap("mss")

    monkeypatch.setattr(capture_mod, "DxcamCapture", fake_dxcam)
    monkeypatch.setattr(capture_mod, "MssCapture", fake_mss)
    monkeypatch.setattr(capture_mod, "IS_WINDOWS", True)
    cap = create_capture("auto", mon, region, CaptureSettings())
    assert cap.name == "mss"
    assert attempts == ["dxcam", "bettercam", "mss"]

    # Explicit backend never falls back; errors list all attempts.
    attempts.clear()
    with pytest.raises(CaptureError, match="Could not create a capture backend"):
        create_capture("dxcam", mon, region, CaptureSettings())
    assert attempts == ["dxcam"]

    # Non-Windows auto only tries mss.
    attempts.clear()
    monkeypatch.setattr(capture_mod, "IS_WINDOWS", False)
    cap = create_capture("auto", mon, region, CaptureSettings())
    assert cap.name == "mss" and attempts == ["mss"]

    with pytest.raises(CaptureError, match="Unknown capture backend"):
        create_capture("nope", mon, region, CaptureSettings())
    with pytest.raises(CaptureError, match="Unknown capture backend"):
        grab_single_frame("nope", mon, region, CaptureSettings())


def test_grab_single_frame_auto_fallback_uses_mss(monkeypatch) -> None:
    fake = FakeMss()
    fake.shot = FakeShot(10, 10, np.full((10, 10, 4), 77, dtype=np.uint8))
    _install_fake_mss(monkeypatch, fake)
    mon = MonitorInfo(0, Rect(0, 0, 800, 600), True)

    def fake_dx(monitor, region, settings, module_name, timeout_s):
        raise CaptureError("dxcam failed")

    monkeypatch.setattr(capture_mod, "_grab_single_dxcam", fake_dx)
    monkeypatch.setattr(capture_mod, "IS_WINDOWS", True)
    got = grab_single_frame("auto", mon, Rect(0, 0, 10, 10), CaptureSettings())
    assert got.frame.shape == (10, 10, 3)
    assert fake.regions[0]["width"] == 10

    calls: list[str] = []

    def failing_mss(monitor, region, timeout_s):
        calls.append("mss")
        raise CaptureError("mss failed")

    monkeypatch.setattr(capture_mod, "_grab_single_mss", failing_mss)
    with pytest.raises(CaptureError, match="Could not capture a calibration frame"):
        grab_single_frame("auto", mon, Rect(0, 0, 10, 10), CaptureSettings())
    assert calls == ["mss"]
