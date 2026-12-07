from __future__ import annotations

import ctypes as ct
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from ctypes import wintypes as wt
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from threading import Event, Lock
from time import monotonic, sleep

import numpy as np

from window_capture import WindowCapture

Point = tuple[int, int]
LOG = getLogger("starrail_farm.input")
VK_START_HOTKEY = 0x74  # F5
VK_PAUSE_HOTKEY = 0x76  # F7
VK_STOP_HOTKEY = 0x77   # F8
_GAME_TITLES = {"崩坏:星穹铁道", "崩壞:星穹鐵道", "星穹铁道", "星穹鐵道", "honkai:starrail"}
_SELF_PID = os.getpid()
_WINDOW_CACHE_LOCK = Lock()
_CACHED_GAME_HWND: int | None = None
_CACHED_ELEVATION: dict[int, bool | None] = {}
_CACHED_SELF_ELEVATED: bool | None = None
_SELF_ELEVATED_READY = False


class _MonitorInfo(ct.Structure):
    _fields_ = [
        ("cbSize", wt.DWORD),
        ("rcMonitor", wt.RECT),
        ("rcWork", wt.RECT),
        ("dwFlags", wt.DWORD),
    ]


@dataclass(frozen=True, slots=True)
class WindowStatus:
    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int
    minimized: bool
    foreground: bool
    game_elevated: bool | None
    self_elevated: bool | None

    @property
    def elevation_mismatch(self) -> bool:
        return self.game_elevated is True and self.self_elevated is False


class Stopped(Exception):
    pass


class _PauseInterrupt(Exception):
    """Internal signal to abort an in-progress mouse drag and release buttons before pausing."""
    pass


class _Mouse(ct.Structure):
    _fields_ = [
        ("dx", wt.LONG), ("dy", wt.LONG), ("data", wt.DWORD),
        ("flags", wt.DWORD), ("time", wt.DWORD), ("extra", wt.WPARAM),
    ]


class _Key(ct.Structure):
    _fields_ = [
        ("vk", wt.WORD), ("scan", wt.WORD), ("flags", wt.DWORD),
        ("time", wt.DWORD), ("extra", wt.WPARAM),
    ]


class _InputData(ct.Union):
    _fields_ = [("mouse", _Mouse), ("key", _Key)]


class _Input(ct.Structure):
    _fields_ = [("kind", wt.DWORD), ("data", _InputData)]


_win = ct.WinDLL("user32", use_last_error=True)
_dwm = ct.WinDLL("dwmapi", use_last_error=True)
_kernel = ct.WinDLL("kernel32", use_last_error=True)
_advapi = ct.WinDLL("advapi32", use_last_error=True)
_shell = ct.WinDLL("shell32", use_last_error=True)
_winmm = ct.WinDLL("winmm", use_last_error=True)
_winmm.timeBeginPeriod.argtypes = (wt.UINT,)
_winmm.timeBeginPeriod.restype = wt.UINT
_winmm.timeEndPeriod.argtypes = (wt.UINT,)
_winmm.timeEndPeriod.restype = wt.UINT
_shell.ShellExecuteW.argtypes = (wt.HWND, wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, ct.c_int)
_shell.ShellExecuteW.restype = wt.HINSTANCE
_WindowCallback = ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
_win.SetProcessDpiAwarenessContext.argtypes = (ct.c_void_p,)
_win.GetForegroundWindow.restype = wt.HWND
_win.EnumWindows.argtypes = (_WindowCallback, wt.LPARAM)
_win.IsWindow.argtypes = (wt.HWND,)
_win.IsWindow.restype = wt.BOOL
_win.IsWindowVisible.argtypes = (wt.HWND,)
_win.IsIconic.argtypes = (wt.HWND,)
_win.ShowWindowAsync.argtypes = (wt.HWND, ct.c_int)
_win.BringWindowToTop.argtypes = (wt.HWND,)
_win.SetForegroundWindow.argtypes = (wt.HWND,)
_win.GetWindowThreadProcessId.argtypes = (wt.HWND, ct.POINTER(wt.DWORD))
_win.GetWindowThreadProcessId.restype = wt.DWORD
_win.AttachThreadInput.argtypes = (wt.DWORD, wt.DWORD, wt.BOOL)
_win.GetWindowTextW.argtypes = (wt.HWND, wt.LPWSTR, ct.c_int)
_win.GetClientRect.argtypes = (wt.HWND, ct.POINTER(wt.RECT))
_win.GetWindowRect.argtypes = (wt.HWND, ct.POINTER(wt.RECT))
_win.ClientToScreen.argtypes = (wt.HWND, ct.POINTER(wt.POINT))
_win.SetCursorPos.argtypes = (ct.c_int, ct.c_int)
_win.GetCursorPos.argtypes = (ct.POINTER(wt.POINT),)
_win.SendInput.argtypes = (wt.UINT, ct.POINTER(_Input), ct.c_int)
_win.GetAsyncKeyState.restype = ct.c_short
_win.MonitorFromWindow.argtypes = (wt.HWND, wt.DWORD)
_win.MonitorFromWindow.restype = wt.HMONITOR
_win.GetMonitorInfoW.argtypes = (wt.HMONITOR, ct.POINTER(_MonitorInfo))
_win.GetMonitorInfoW.restype = wt.BOOL
_dwm.DwmGetWindowAttribute.argtypes = (wt.HWND, wt.DWORD, ct.c_void_p, wt.DWORD)
_kernel.GetCurrentThreadId.restype = wt.DWORD
_kernel.GetCurrentProcess.restype = wt.HANDLE
_kernel.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
_kernel.OpenProcess.restype = wt.HANDLE
_kernel.CloseHandle.argtypes = (wt.HANDLE,)
_advapi.OpenProcessToken.argtypes = (wt.HANDLE, wt.DWORD, ct.POINTER(wt.HANDLE))
_advapi.GetTokenInformation.argtypes = (wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD, ct.POINTER(wt.DWORD))


@contextmanager
def high_resolution_timer(period_ms: int = 1) -> Iterator[None]:
    """Request 1 ms Windows scheduler resolution so short sleeps don't quantize to 15.6 ms."""
    enabled = False
    try:
        enabled = _winmm.timeBeginPeriod(period_ms) == 0
    except Exception:
        enabled = False
    try:
        yield
    finally:
        if enabled:
            try:
                _winmm.timeEndPeriod(period_ms)
            except Exception:
                pass


def use_physical_pixels() -> None:
    # Set this before starting capture or reading any window coordinates.
    _win.SetProcessDpiAwarenessContext(ct.c_void_p(-4))  # Per-monitor DPI awareness v2.


def clear_stop_hotkey() -> None:
    """Clear any stale F7/F8 press latches from before a run starts."""
    _win.GetAsyncKeyState(VK_STOP_HOTKEY)
    _win.GetAsyncKeyState(VK_PAUSE_HOTKEY)


_MODIFIER_VKS = (0x10, 0x11, 0x12, 0x5B, 0x5C)  # Shift, Ctrl, Alt, LWin, RWin


def _any_modifier_pressed() -> bool:
    return any(_win.GetAsyncKeyState(mod) & 0x8000 for mod in _MODIFIER_VKS)


class GlobalHotkeyLatch:
    """Rising-edge + debounced Windows global hotkey poller (works across UIPI/elevation levels)."""

    _MODIFIER_VKS = _MODIFIER_VKS

    def __init__(self, vk_code: int, *, debounce_sec: float = 0.45, ignore_modifiers: bool = True) -> None:
        self._vk = vk_code
        self._debounce = debounce_sec
        self._ignore_modifiers = ignore_modifiers
        self._down = False
        self._last_fired = 0.0
        self.reset()

    def reset(self) -> None:
        state = _win.GetAsyncKeyState(self._vk)
        self._down = bool(state & 0x8000)
        self._last_fired = 0.0

    def poll(self) -> bool:
        state = _win.GetAsyncKeyState(self._vk)
        pressed_now = bool(state & 0x8000)
        was_pressed = bool(state & 0x0001)
        triggered = (pressed_now and not self._down) or (was_pressed and not self._down)
        self._down = pressed_now
        if not triggered:
            return False
        if self._ignore_modifiers and _any_modifier_pressed():
            return False
        now = monotonic()
        if now - self._last_fired < self._debounce:
            return False
        self._last_fired = now
        return True


class PauseState:
    """Thread-safe pause/resume coordinator with rising-edge F7 global hotkey support."""

    def __init__(self, *, allow_hotkey: bool = True) -> None:
        self._lock = Lock()
        self._paused = False
        self._reason = ""
        self._auto_paused_at: float = 0.0
        self._allow_hotkey = allow_hotkey
        self._resumed_event = Event()
        self._resumed_event.set()
        self._f7_down = False
        self._last_hotkey_at: float = 0.0
        if allow_hotkey:
            self.reset_hotkey()

    def reset_hotkey(self) -> None:
        with self._lock:
            state = _win.GetAsyncKeyState(VK_PAUSE_HOTKEY)
            self._f7_down = bool(state & 0x8000)
            self._last_hotkey_at = 0.0

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    @property
    def auto_paused_at(self) -> float:
        with self._lock:
            return self._auto_paused_at

    def pause(self, reason: str = "手动暂停", *, auto: bool = False) -> bool:
        with self._lock:
            if self._paused:
                return False
            self._paused = True
            self._reason = reason
            if auto:
                self._auto_paused_at = monotonic()
            self._resumed_event.clear()
            return True

    def resume(self) -> bool:
        with self._lock:
            if not self._paused:
                return False
            self._paused = False
            self._reason = ""
            self._resumed_event.set()
            return True

    def toggle(self, pause_reason: str = "手动暂停") -> bool:
        """Toggle pause state; returns True if now paused, False if now running."""
        with self._lock:
            if self._paused:
                self._paused = False
                self._reason = ""
                self._resumed_event.set()
                return False
            self._paused = True
            self._reason = pause_reason
            self._resumed_event.clear()
            return True

    def poll_hotkey(self) -> bool:
        """Poll global F7 key with rising-edge detection & debounce. Returns True if toggled."""
        if not self._allow_hotkey:
            return False
        with self._lock:
            state = _win.GetAsyncKeyState(VK_PAUSE_HOTKEY)
            pressed_now = bool(state & 0x8000)
            was_pressed = bool(state & 0x0001)
            triggered = (pressed_now and not self._f7_down) or (was_pressed and not self._f7_down)
            self._f7_down = pressed_now
            if not triggered:
                return False
            if _any_modifier_pressed():
                return False
            now = monotonic()
            if now - self._last_hotkey_at < 0.35:
                return False
            self._last_hotkey_at = now
            if self._paused:
                self._paused = False
                self._reason = ""
                self._resumed_event.set()
            else:
                self._paused = True
                self._reason = "按 F7 暂停"
                self._resumed_event.clear()
            return True

    def wait_resumed(self, timeout: float) -> bool:
        """Return True if resumed (or already running), False on timeout."""
        return self._resumed_event.wait(timeout)


def _find_game_matches() -> list[int]:
    matches: list[int] = []

    @_WindowCallback
    def collect(hwnd: int, _: int) -> bool:
        title = ct.create_unicode_buffer(256)
        if _win.IsWindowVisible(hwnd) and _win.GetWindowTextW(hwnd, title, len(title)):
            normalized = "".join(title.value.casefold().replace("：", ":").split())
            if normalized in _GAME_TITLES:
                matches.append(hwnd)
        return True

    if not _win.EnumWindows(collect, 0):
        raise Stopped("Windows 无法枚举窗口。")
    return matches


def find_game_now() -> int | None:
    """Return the game window HWND immediately if present, or None."""
    try:
        matches = _find_game_matches()
    except Stopped:
        return None
    if not matches:
        return None
    foreground = _win.GetForegroundWindow()
    return foreground if foreground in matches else matches[0]


def _is_game_window_handle(hwnd: int) -> tuple[bool, str]:
    if not hwnd or not _win.IsWindow(hwnd) or not _win.IsWindowVisible(hwnd):
        return False, ""
    title_buf = ct.create_unicode_buffer(256)
    if not _win.GetWindowTextW(hwnd, title_buf, len(title_buf)):
        return False, ""
    normalized = "".join(title_buf.value.casefold().replace("：", ":").split())
    return normalized in _GAME_TITLES, title_buf.value


def is_game_or_self_foreground(game_hwnd: int | None = None) -> bool:
    """Return True only when the active foreground window is the game or this assistant process."""
    fg = _win.GetForegroundWindow()
    if not fg:
        return False
    if game_hwnd and fg == game_hwnd:
        return True
    pid = wt.DWORD()
    _win.GetWindowThreadProcessId(fg, ct.byref(pid))
    if pid.value == _SELF_PID:
        return True
    if not game_hwnd:
        ok, _ = _is_game_window_handle(fg)
        return ok
    return False


def is_current_process_elevated() -> bool | None:
    global _CACHED_SELF_ELEVATED, _SELF_ELEVATED_READY
    with _WINDOW_CACHE_LOCK:
        if not _SELF_ELEVATED_READY:
            _CACHED_SELF_ELEVATED = _is_elevated(_kernel.GetCurrentProcess())
            _SELF_ELEVATED_READY = True
        return _CACHED_SELF_ELEVATED


def is_window_elevated(hwnd: int) -> bool | None:
    pid = wt.DWORD()
    _win.GetWindowThreadProcessId(hwnd, ct.byref(pid))
    if not pid.value:
        return None
    process = _kernel.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not process:
        return None
    try:
        return _is_elevated(process)
    finally:
        _kernel.CloseHandle(process)


def inspect_game_window(hwnd: int | None = None) -> WindowStatus | None:
    global _CACHED_GAME_HWND
    title_str = ""
    if hwnd is not None:
        target = hwnd
    else:
        target = None
        with _WINDOW_CACHE_LOCK:
            cached_hwnd = _CACHED_GAME_HWND
        if cached_hwnd is not None:
            ok, title_str = _is_game_window_handle(cached_hwnd)
            if ok:
                target = cached_hwnd
            else:
                with _WINDOW_CACHE_LOCK:
                    _CACHED_ELEVATION.pop(cached_hwnd, None)
                    if _CACHED_GAME_HWND == cached_hwnd:
                        _CACHED_GAME_HWND = None
        if target is None:
            target = find_game_now()
            with _WINDOW_CACHE_LOCK:
                _CACHED_GAME_HWND = target
    if target is None:
        return None
    if not title_str:
        title_buf = ct.create_unicode_buffer(256)
        _win.GetWindowTextW(target, title_buf, len(title_buf))
        title_str = title_buf.value
    minimized = bool(_win.IsIconic(target))
    rect, origin = wt.RECT(), wt.POINT()
    if not minimized and _win.GetClientRect(target, ct.byref(rect)) and _win.ClientToScreen(target, ct.byref(origin)):
        left, top, width, height = origin.x, origin.y, rect.right, rect.bottom
    else:
        left = top = width = height = 0
    with _WINDOW_CACHE_LOCK:
        has_elev = target in _CACHED_ELEVATION
        game_elevated = _CACHED_ELEVATION.get(target)
    if not has_elev:
        game_elevated = is_window_elevated(target)
        with _WINDOW_CACHE_LOCK:
            if len(_CACHED_ELEVATION) > 16:
                _CACHED_ELEVATION.clear()
            _CACHED_ELEVATION[target] = game_elevated
    return WindowStatus(
        hwnd=target,
        title=title_str or "崩坏：星穹铁道",
        left=left,
        top=top,
        width=width,
        height=height,
        minimized=minimized,
        foreground=_win.GetForegroundWindow() == target,
        game_elevated=game_elevated,
        self_elevated=is_current_process_elevated(),
    )


def relaunch_as_admin(script_path: Path, extra_args: tuple[str, ...] = ()) -> bool:
    """Relaunch the executable or source script via UAC elevation."""
    exe = Path(sys.executable)
    if getattr(sys, "frozen", False):
        launcher, directory = exe, exe.parent
        params = subprocess.list2cmdline(extra_args)
    else:
        pythonw = exe.with_name("pythonw.exe")
        launcher = pythonw if pythonw.exists() else exe
        directory = script_path.parent
        params = subprocess.list2cmdline(["-X", "utf8", str(script_path), *extra_args])
    result = _shell.ShellExecuteW(None, "runas", str(launcher), params, str(directory), 1)
    return int(result) > 32


def find_game(*, stop_event: Event | None = None) -> int:
    matches: list[int] = []
    for attempt in range(3):
        if stop_event is not None and stop_event.is_set():
            raise Stopped("已手动停止。")
        if (_win.GetAsyncKeyState(VK_STOP_HOTKEY) & 0x8001) and not _any_modifier_pressed():
            raise Stopped("已按 F8 停止。")
        matches = _find_game_matches()
        if matches:
            break
        if attempt < 2:
            LOG.debug("暂未找到游戏窗口，稍后重查（%s/2）。", attempt + 1)
            if stop_event is not None:
                if stop_event.wait(0.5):
                    raise Stopped("已手动停止。")
            else:
                sleep(0.5)
    else:
        raise Stopped("未找到《崩坏：星穹铁道》窗口，请先打开游戏。")
    foreground = _win.GetForegroundWindow()
    hwnd = foreground if foreground in matches else matches[0]
    if _win.IsIconic(hwnd):
        _win.ShowWindowAsync(hwnd, 4)  # Restore a minimized window without activating it.
        for _ in range(20):
            sleep(0.05)
            if not _win.IsIconic(hwnd):
                break
        else:
            raise Stopped("无法恢复最小化的游戏窗口，Windows 没有提供画面。")
    return hwnd


def _send(event: _Input) -> None:
    if _win.SendInput(1, ct.byref(event), ct.sizeof(event)) != 1:
        raise Stopped("Windows 未接受模拟输入。请检查游戏和终端是否以相同权限运行。")


def _is_elevated(process: int) -> bool | None:
    token = wt.HANDLE()
    if not _advapi.OpenProcessToken(process, 0x0008, ct.byref(token)):  # TOKEN_QUERY
        return None
    try:
        elevated, size = wt.DWORD(), wt.DWORD()
        if _advapi.GetTokenInformation(token, 20, ct.byref(elevated), ct.sizeof(elevated), ct.byref(size)):
            return bool(elevated.value)  # TokenElevation
        return None
    finally:
        _kernel.CloseHandle(token)


class GameWindow:
    def __init__(
        self,
        hwnd: int,
        capture: WindowCapture,
        *,
        stop_event: Event | None = None,
        pause_state: PauseState | None = None,
        pause_on_focus_loss: bool = False,
        on_pause_changed: Callable[[bool, str], None] | None = None,
    ) -> None:
        self.hwnd = hwnd
        self.capture = capture
        self.stop_event = stop_event
        self.pause_state = pause_state
        self.pause_on_focus_loss = bool(pause_on_focus_loss and pause_state is not None)
        self._on_pause_changed = on_pause_changed
        self.active = False
        self._atomic_depth = 0
        self._in_pause_wait = False
        self._paused_total = 0.0
        self.rect = self._bounds()
        self.left, self.top, self.width, self.height = self.rect

    @property
    def paused_total_seconds(self) -> float:
        return self._paused_total

    def active_monotonic(self) -> float:
        """Monotonic clock excluding accumulated paused durations for timeout accounting."""
        return monotonic() - self._paused_total

    @contextmanager
    def _atomic_input(self) -> Iterator[None]:
        self._atomic_depth += 1
        try:
            yield
        finally:
            self._atomic_depth -= 1

    def _bounds(self) -> tuple[int, int, int, int]:
        rect, origin = wt.RECT(), wt.POINT()
        if not (_win.GetClientRect(self.hwnd, ct.byref(rect)) and
                _win.ClientToScreen(self.hwnd, ct.byref(origin))):
            raise Stopped("无法读取游戏窗口。")
        return origin.x, origin.y, rect.right, rect.bottom

    def _foreground_is_game_or_self(self) -> bool:
        fg = _win.GetForegroundWindow()
        if not fg:
            return False
        if fg == self.hwnd:
            return True
        pid = wt.DWORD()
        _win.GetWindowThreadProcessId(fg, ct.byref(pid))
        return pid.value == _SELF_PID

    def _check_stop_only(self) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            raise Stopped("已手动停止。")
        if (_win.GetAsyncKeyState(VK_STOP_HOTKEY) & 0x8001) and not _any_modifier_pressed():
            # While paused, ignore F8 pressed in unrelated apps (e.g. IDE debugger / browser).
            if self._in_pause_wait and not self._foreground_is_game_or_self():
                return
            raise Stopped("已按 F8 停止。")

    def _check(self, *, allow_pause: bool = True) -> None:
        self._check_stop_only()
        if self.pause_state is not None:
            self.pause_state.poll_hotkey()
            if self.pause_state.is_paused:
                if self._atomic_depth > 0:
                    raise _PauseInterrupt()
                if allow_pause and not self._in_pause_wait:
                    self._wait_while_paused()
                return
        if self.active and _win.GetForegroundWindow() != self.hwnd:
            if self.pause_on_focus_loss and self.pause_state is not None:
                self.pause_state.pause("游戏失去焦点", auto=True)
                if self._atomic_depth > 0:
                    raise _PauseInterrupt()
                if allow_pause and not self._in_pause_wait:
                    self._wait_while_paused()
                return
            raise Stopped("游戏已失去焦点。")
        if self._bounds() != self.rect:
            raise Stopped("游戏窗口的位置或大小已改变，请重新启动脚本。")

    def _sync_bounds_after_resume(self) -> None:
        left, top, width, height = self._bounds()
        if width <= 0 or height <= 0:
            raise Stopped("无法读取游戏窗口画面区域，请确认游戏未最小化。")
        if (width, height) != (self.width, self.height):
            raise Stopped(
                f"暂停期间游戏窗口大小已改变（{self.width}×{self.height} → {width}×{height}），请重新启动脚本。"
            )
        if (left, top) != (self.left, self.top):
            LOG.info("游戏窗口位置已更新：(%s, %s) → (%s, %s)。", self.left, self.top, left, top)
            self.rect = (left, top, width, height)
            self.left, self.top, self.width, self.height = self.rect

    def _activate_window(self) -> None:
        if _is_elevated(_kernel.GetCurrentProcess()) is False:
            pid = wt.DWORD()
            _win.GetWindowThreadProcessId(self.hwnd, ct.byref(pid))
            process = _kernel.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
            if process:
                try:
                    if _is_elevated(process):
                        raise Stopped("游戏以管理员权限运行，当前终端没有。请以管理员身份打开 PowerShell，重新执行启动命令。")
                finally:
                    _kernel.CloseHandle(process)
        was_minimized = bool(_win.IsIconic(self.hwnd))
        if was_minimized:
            _win.ShowWindowAsync(self.hwnd, 9)  # SW_RESTORE
            for _ in range(30):
                self._check_stop_only()
                if not _win.IsIconic(self.hwnd):
                    break
                sleep(0.05)
            else:
                raise Stopped("无法恢复最小化的游戏窗口。")
            sleep(0.15)
        _win.BringWindowToTop(self.hwnd)
        if not _win.SetForegroundWindow(self.hwnd) and _win.GetForegroundWindow() != self.hwnd:
            thread = _kernel.GetCurrentThreadId()
            current = _win.GetWindowThreadProcessId(_win.GetForegroundWindow(), None)
            if current != thread and _win.AttachThreadInput(thread, current, True):
                try:
                    _win.BringWindowToTop(self.hwnd)
                    _win.SetForegroundWindow(self.hwnd)
                finally:
                    _win.AttachThreadInput(thread, current, False)
        for _ in range(24):
            self._check_stop_only()
            if _win.GetForegroundWindow() == self.hwnd:
                self.active = True
                return
            sleep(0.05)
        raise Stopped("Windows 未能把游戏切到前台，未发送任何游戏操作。")

    def _restore_and_reactivate(self) -> None:
        self._activate_window()
        self._sync_bounds_after_resume()
        sleep(0.12)

    def _wait_while_paused(self) -> None:
        assert self.pause_state is not None
        self._in_pause_wait = True
        paused_at = monotonic()
        reason = self.pause_state.reason or "手动暂停"
        LOG.info("已暂停（%s）。按 F7 或点击「继续运行」恢复，按 F8 可终止。", reason)
        if self._on_pause_changed is not None:
            self._on_pause_changed(True, reason)
        try:
            while True:
                while self.pause_state.is_paused:
                    self._check_stop_only()
                    if not _win.IsWindow(self.hwnd):
                        raise Stopped("游戏窗口已关闭。")
                    self.pause_state.poll_hotkey()
                    if not self.pause_state.is_paused:
                        break
                    if self.stop_event is not None:
                        if self.stop_event.wait(0.05):
                            raise Stopped("已手动停止。")
                    else:
                        self.pause_state.wait_resumed(0.05)

                self._check_stop_only()
                if not _win.IsWindow(self.hwnd):
                    raise Stopped("游戏窗口已关闭。")

                if self.active:
                    try:
                        self._restore_and_reactivate()
                    except Stopped as exc:
                        if (self.stop_event is not None and self.stop_event.is_set()) or (
                            (_win.GetAsyncKeyState(VK_STOP_HOTKEY) & 0x8001) and not _any_modifier_pressed()
                        ):
                            raise
                        msg = str(exc)
                        if any(k in msg for k in ("大小已改变", "已关闭", "无法读取", "管理员权限")):
                            raise
                        LOG.warning("恢复前台失败，保持暂停：%s", msg)
                        self.pause_state.pause(f"恢复失败：{msg}")
                        if self._on_pause_changed is not None:
                            self._on_pause_changed(True, self.pause_state.reason)
                        continue
                else:
                    self._sync_bounds_after_resume()

                self.pause_state.poll_hotkey()
                if self.pause_state.is_paused:
                    if self._on_pause_changed is not None:
                        self._on_pause_changed(True, self.pause_state.reason or "手动暂停")
                    continue
                break
        finally:
            paused_dur = max(0.0, monotonic() - paused_at)
            self._paused_total += paused_dur
            self._in_pause_wait = False
            # Clear any stale F8 press latched from other apps while paused.
            _win.GetAsyncKeyState(VK_STOP_HOTKEY)
        LOG.info("已恢复运行（本次暂停 %.1f 秒）。", paused_dur)
        if self._on_pause_changed is not None:
            self._on_pause_changed(False, "")

    def sleep(self, seconds: float) -> None:
        """Pause- and stop-responsive sleep whose remaining duration does not tick while paused."""
        if seconds <= 0:
            self._check()
            return
        remaining = seconds
        while remaining > 0:
            self._check()
            step = min(0.05, remaining)
            before = monotonic()
            if self.stop_event is not None:
                if self.stop_event.wait(step):
                    raise Stopped("已手动停止。")
            else:
                sleep(step)
            remaining -= max(0.0, monotonic() - before)
        self._check()

    @property
    def latest_frame_seq(self) -> int:
        return self.capture.latest_seq

    def _crop_client(self, image: np.ndarray) -> np.ndarray:
        if image.shape[:2] == (self.height, self.width):
            return image

        bounds = wt.RECT()
        result = _dwm.DwmGetWindowAttribute(self.hwnd, 9, ct.byref(bounds), ct.sizeof(bounds))
        if result < 0 or image.shape[:2] != (bounds.bottom - bounds.top, bounds.right - bounds.left):
            _win.GetWindowRect(self.hwnd, ct.byref(bounds))
        x, y = self.left - bounds.left, self.top - bounds.top
        if (x < 0 or y < 0 or x + self.width > image.shape[1] or y + self.height > image.shape[0] or
                image.shape[:2] != (bounds.bottom - bounds.top, bounds.right - bounds.left)):
            raise Stopped("窗口捕获的画面大小与游戏客户区不匹配。")
        return image[y:y + self.height, x:x + self.width]

    def frame_with_seq(
        self,
        *,
        after_seq: int | None = None,
        fresh_timeout: float = 0.12,
    ) -> tuple[np.ndarray, int]:
        self._check()
        image, seq = self.capture.frame_with_seq(
            self._check, wait_after_seq=after_seq, fresh_timeout=fresh_timeout,
        )
        return self._crop_client(image), seq

    def frame(
        self,
        *,
        after_seq: int | None = None,
        fresh_timeout: float = 0.12,
    ) -> np.ndarray:
        image, _ = self.frame_with_seq(after_seq=after_seq, fresh_timeout=fresh_timeout)
        return image

    def activate(self) -> None:
        self._check()
        self._activate_window()

    def _move(self, point: Point, *, strict: bool = True) -> bool:
        self._check()
        x, y = point
        if not (0 <= x < self.width and 0 <= y < self.height):
            if not strict:
                return False
            raise Stopped("识别到的鼠标位置超出游戏窗口。")
        x, y = self.left + x, self.top + y
        moved = wt.POINT()
        for attempt in range(3):
            ct.set_last_error(0)
            if not _win.SetCursorPos(x, y):
                error = ct.get_last_error()
                detail = f"（Windows 错误 {error}）" if error else ""
                raise Stopped(f"Windows 未移动鼠标到屏幕坐标 ({x}, {y}){detail}，请检查终端与游戏的权限。")
            if not _win.GetCursorPos(ct.byref(moved)):
                raise Stopped("无法读取鼠标位置，已停止输入。")
            if abs(moved.x - x) <= 2 and abs(moved.y - y) <= 2:
                return True
            if attempt < 2:
                LOG.debug("鼠标目标 (%s, %s)，实际到达 (%s, %s)，重新移动（%s/2）。",
                          x, y, moved.x, moved.y, attempt + 1)
                sleep(0.03)
                self._check()
        if not strict:
            LOG.debug("鼠标停靠偏差：目标 (%s, %s)，实际 (%s, %s)，继续运行。", x, y, moved.x, moved.y)
            return False
        raise Stopped(f"鼠标目标 ({x}, {y})，实际到达 ({moved.x}, {moved.y})，请检查该位置是否在可见屏幕内。")

    def _safe_park_point(self) -> Point:
        """Pick an unobstructed bottom-edge park point clamped inside the visible monitor bounds."""
        px = self.width // 2
        py = max(2, self.height - 6)
        try:
            hmon = _win.MonitorFromWindow(self.hwnd, 2)  # MONITOR_DEFAULTTONEAREST
            if hmon:
                info = _MonitorInfo()
                info.cbSize = ct.sizeof(_MonitorInfo)
                if _win.GetMonitorInfoW(hmon, ct.byref(info)):
                    mon = info.rcMonitor
                    vis_left = max(self.left + 4, mon.left + 4)
                    vis_right = min(self.left + self.width - 4, mon.right - 4)
                    vis_top = max(self.top + 4, mon.top + 4)
                    vis_bottom = min(self.top + self.height - 6, mon.bottom - 6)
                    if vis_right > vis_left and vis_bottom > vis_top:
                        sx = max(vis_left, min(vis_right, self.left + px))
                        sy = max(vis_top, min(vis_bottom, self.top + py))
                        return sx - self.left, sy - self.top
        except Exception:
            pass
        return px, py

    def park(self) -> None:
        # Move to a safe edge inside visible screen bounds so hover tooltips don't cover screenshots.
        self._move(self._safe_park_point(), strict=False)

    def escape(self) -> None:
        self._check()
        with self._atomic_input():
            _send(_Input(1, _InputData(key=_Key(scan=1, flags=0x0008))))
            try:
                sleep(0.06)
            finally:
                _send(_Input(1, _InputData(key=_Key(scan=1, flags=0x000A))))
        self._check()

    def click(self, point: Point, *, release_pause: float = 0.20) -> None:
        started = self.active_monotonic()
        self._move(point)
        self.sleep(0.025)
        self._check()
        with self._atomic_input():
            _send(_Input(0, _InputData(mouse=_Mouse(flags=0x0002))))
            try:
                sleep(0.08)
            finally:
                _send(_Input(0, _InputData(mouse=_Mouse(flags=0x0004))))
        # If pause was triggered while clicking, suspend immediately without pulling the user's cursor,
        # then park cleanly after resuming so no stale hover tooltip lingers on the button.
        if self.pause_state is not None:
            self.pause_state.poll_hotkey()
            if self.pause_state.is_paused:
                self._check()
                self.park()
                return
        # Let the game process the release while the pointer is still on the button.
        self.sleep(release_pause)
        self.park()
        LOG.debug("点击 %s：按住 80 ms，总计 %.0f ms", point, (self.active_monotonic() - started) * 1000)

    def drag(
        self,
        start: Point,
        finish: Point | Callable[[], Point],
        *,
        lift_for_sell: bool = False,
        park_after: bool = True,
        slow: bool = False,
    ) -> bool:
        """Drag from start to finish; returns False if interrupted cleanly by a pause request."""
        started = self.active_monotonic()
        dynamic_finish = callable(finish)
        sell_drag = lift_for_sell or dynamic_finish
        if sell_drag:
            hover_before = 0.045 if slow else 0.030
            hold_after = 0.070 if slow else 0.050
            lift_step_sleep = 0.024 if slow else 0.018
            post_lift_sleep = 0.040 if slow else 0.025
            steps = 6 if slow else 5
            move_step_sleep = 0.024 if slow else 0.017
            drop_mid_sleep = 0.024 if slow else 0.018
            drop_settle = 0.110 if slow else 0.075
            post_release = 0.085 if slow else 0.060
        else:
            # Frame-aligned copy drag (>= 1 frame at 60 FPS per stage) so Unity reliably registers
            # PointerEnter -> PointerDown -> OnBeginDrag -> OnDrop without swallowing or click-sticking.
            hover_before = 0.022
            hold_after = 0.025
            lift_step_sleep = 0.0
            post_lift_sleep = 0.0
            steps = 4
            move_step_sleep = 0.016
            drop_mid_sleep = 0.0
            drop_settle = 0.024
            post_release = 0.022

        self._move(start)
        self.sleep(hover_before)
        self._check()
        end: Point | None = None
        interrupted = False
        with self._atomic_input():
            _send(_Input(0, _InputData(mouse=_Mouse(flags=0x0002))))
            try:
                sleep(hold_after)
                self._check()
                x, y = start
                if sell_drag:
                    # Lift smoothly in 4 steps so Unity reliably triggers OnBeginDrag and opens the sell panel.
                    lift = round(self.height * 0.10)
                    for step in range(1, 5):
                        self._move((x, max(4, y - round(lift * step / 4))))
                        sleep(lift_step_sleep)
                    y = max(4, y - lift)
                    if dynamic_finish:
                        end = finish()
                    else:
                        sleep(post_lift_sleep)
                        end = finish
                    waypoint = end[0], y
                else:
                    end = waypoint = finish
                for step in range(1, steps + 1):
                    ratio = step / steps
                    self._move((round(x + (waypoint[0] - x) * ratio), round(y + (waypoint[1] - y) * ratio)))
                    sleep(move_step_sleep)
                if sell_drag:
                    # Enter the sell drop zone smoothly in 2 steps so Unity registers pointer hover cleanly.
                    self._move((end[0], round((y + end[1]) / 2)))
                    sleep(drop_mid_sleep)
                    self._move(end)
                sleep(drop_settle)
                self._check()
            except _PauseInterrupt:
                interrupted = True
            finally:
                _send(_Input(0, _InputData(mouse=_Mouse(flags=0x0004))))
        if interrupted:
            self._check()
            return False
        if self.pause_state is not None:
            self.pause_state.poll_hotkey()
            if self.pause_state.is_paused:
                self._check()
                self.park()
                return True
        self.sleep(post_release)
        if park_after:
            self.park()
        LOG.debug("拖动 %s → %s（%s）：总计 %.0f ms", start, end, "慢速" if sell_drag and slow else "标准", (self.active_monotonic() - started) * 1000)
        return True
