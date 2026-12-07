from __future__ import annotations

from collections.abc import Callable
from threading import Condition, Lock
from time import monotonic
from types import TracebackType
from typing import Self

import cv2
import numpy as np
from windows_capture import Frame, InternalCaptureControl, WindowsCapture


class WindowCapture:
    def __init__(self, hwnd: int) -> None:
        self._hwnd = hwnd
        self._lock = Lock()
        self._cond = Condition(self._lock)
        self._latest: np.ndarray | None = None
        self._seq: int = 0
        self._latest_at: float = 0.0
        self._closed = False

    @property
    def latest_seq(self) -> int:
        with self._lock:
            return self._seq

    def __enter__(self) -> Self:
        with self._lock:
            self._latest = None
            self._seq = 0
            self._latest_at = 0.0
            self._closed = False
        capture = WindowsCapture(cursor_capture=False, window_hwnd=self._hwnd)

        @capture.event
        def on_frame_arrived(frame: Frame, _: InternalCaptureControl) -> None:
            # The binding owns the mapped texture for as long as the array lives.
            buf = frame.frame_buffer
            with self._cond:
                self._latest = buf
                self._seq += 1
                self._latest_at = monotonic()
                self._cond.notify_all()

        @capture.event
        def on_closed() -> None:
            with self._cond:
                self._closed = True
                self._cond.notify_all()

        try:
            self._control = capture.start_free_threaded()
        except Exception as exc:
            raise RuntimeError(f"无法启动游戏窗口捕获：{exc}") from exc
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        try:
            self._control.stop()
        except Exception as stop_error:
            if exc_type is None:
                raise RuntimeError(f"无法关闭游戏窗口捕获：{stop_error}") from stop_error
        finally:
            with self._cond:
                self._closed = True
                self._latest = None
                self._cond.notify_all()

    def frame_with_seq(
        self,
        check: Callable[[], None],
        *,
        wait_after_seq: int | None = None,
        fresh_timeout: float = 0.12,
    ) -> tuple[np.ndarray, int]:
        deadline = monotonic() + 9.0
        fresh_deadline = monotonic() + max(0.0, fresh_timeout) if wait_after_seq is not None else 0.0
        while True:
            selected: np.ndarray | None = None
            selected_seq = 0
            with self._cond:
                closed = self._closed or self._control.is_finished()
                if closed:
                    raise RuntimeError("游戏窗口捕获已结束。")
                frame = self._latest
                seq = self._seq
                if frame is not None:
                    if wait_after_seq is None or seq > wait_after_seq or monotonic() >= fresh_deadline:
                        selected = frame
                        selected_seq = seq
                    else:
                        wait_step = min(0.05, max(0.005, fresh_deadline - monotonic()))
                        self._cond.wait(timeout=wait_step)
                else:
                    wait_step = min(0.25, max(0.005, deadline - monotonic()))
                    self._cond.wait(timeout=wait_step)

            if selected is not None:
                # Perform full-frame BGRA->BGR conversion outside the condition lock so WGC callbacks never stall.
                bgr = cv2.cvtColor(selected, cv2.COLOR_BGRA2BGR)
                return bgr, selected_seq

            before = monotonic()
            check()
            elapsed = monotonic() - before
            if elapsed > 0.2:
                deadline += elapsed
                if wait_after_seq is not None:
                    fresh_deadline += elapsed
            if frame is None and monotonic() >= deadline:
                raise RuntimeError("未收到游戏窗口画面，请确保窗口未最小化。")

    def frame(
        self,
        check: Callable[[], None],
        *,
        wait_after_seq: int | None = None,
        fresh_timeout: float = 0.12,
    ) -> np.ndarray:
        image, _ = self.frame_with_seq(check, wait_after_seq=wait_after_seq, fresh_timeout=fresh_timeout)
        return image
