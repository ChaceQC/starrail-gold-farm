from __future__ import annotations

import ctypes as ct
from argparse import ArgumentParser
from collections.abc import Callable
from ctypes import wintypes as wt
from time import sleep

import numpy as np

from board import find_market_entry
from desktop import GameWindow, Point, Stopped, _win, find_game, use_physical_pixels
from farm import ANIMATION_PAUSE, Interface, WaitTimeout, read_interface, wait_for
from window_capture import WindowCapture

WM_KEYDOWN, WM_KEYUP = 0x0100, 0x0101
WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP = 0x0200, 0x0201, 0x0202
VK_ESCAPE, MK_LBUTTON = 0x1B, 0x0001
_win.PostMessageW.argtypes = (wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
_win.PostMessageW.restype = wt.BOOL


class BackgroundGame(GameWindow):
    check_cursor = False

    def _check(self, *, allow_pause: bool = True) -> None:
        super()._check(allow_pause=allow_pause)
        if _win.IsIconic(self.hwnd) or _win.GetForegroundWindow() == self.hwnd:
            raise Stopped("请让游戏保持在后台，且不要最小化，再运行探针。")
        if self.check_cursor:
            cursor = wt.POINT()
            if not _win.GetCursorPos(ct.byref(cursor)):
                raise Stopped("无法读取真实鼠标的位置。")
            if (self.left <= cursor.x < self.left + self.width and
                    self.top <= cursor.y < self.top + self.height):
                raise Stopped("测试点击时，请把真实鼠标留在游戏客户区外，再运行探针。")

    def _post(self, message: int, wparam: int, lparam: int) -> None:
        if not _win.PostMessageW(self.hwnd, message, wparam, lparam):
            error = ct.get_last_error()
            hint = " 请以管理员身份打开 PowerShell，再运行本探针。" if error == 5 else ""
            raise Stopped(f"PostMessageW 投递消息 0x{message:04X} 失败（Windows 错误 {error}）。{hint}")

    def _tap(self, down: tuple[int, int, int], up: tuple[int, int, int], hold: float) -> None:
        self._check()
        self._post(*down)
        try:
            sleep(hold)
        finally:
            self._post(*up)

    def escape(self) -> None:
        self.check_cursor = False
        key = 1 | (0x01 << 16)  # One press, with the Escape scan code.
        self._tap((WM_KEYDOWN, VK_ESCAPE, key), (WM_KEYUP, VK_ESCAPE, key | (3 << 30)), 0.06)

    def click(self, point: Point, *, release_pause: float = 0.20) -> None:
        _ = release_pause
        self.check_cursor = True
        self._check()
        x, y = point
        position = (y << 16) | x
        self._post(WM_MOUSEMOVE, 0, position)
        sleep(0.03)
        self._tap((WM_LBUTTONDOWN, MK_LBUTTON, position), (WM_LBUTTONUP, 0, position), 0.10)


def probe(game: BackgroundGame, *, log_fn: Callable[[str], None] | None = None) -> None:
    emit = log_fn if log_fn is not None else (lambda msg: print(msg, flush=True))

    def read_board_entry(frame: np.ndarray) -> Point | None:
        state = read_interface(frame)
        return find_market_entry(frame) if state is not None and state[0] is None else None

    def read_destination(frame: np.ndarray) -> Interface | None:
        state = read_interface(frame)
        return state if state is not None and (state[0] is None) == close_market else None

    _, (title, _) = wait_for(game, read_interface, "黑市或 Lv.11 棋盘画面")
    market_open = title is not None
    emit(f"已识别后台游戏画面（{game.width} × {game.height}）：{'黑市' if market_open else '棋盘'}。")
    for close_market in (market_open, not market_open):
        if close_market:
            action, destination = "Escape", "棋盘"
            game.escape()
        else:
            _, entry = wait_for(game, read_board_entry, "棋盘上的黑市入口")
            emit(f"已定位黑市入口，客户区坐标 {entry}。")
            action, destination = "黑市入口点击", "黑市"
            game.click(entry)

        emit(f"Windows 已接受{action}消息，正在检查游戏画面。")
        try:
            wait_for(game, read_destination, f"{action}后的{destination}画面", 5, settle=ANIMATION_PAUSE)
        except WaitTimeout as exc:
            hint = " 可手动回到棋盘，再从棋盘开始测试点击。" if close_market else ""
            raise Stopped(f"{exc} 未从画面确认游戏响应。{hint}") from exc
        emit(f"画面已确认：{action}后进入{destination}。")

    emit("已恢复起始界面。本次只验证了黑市进出，未验证刷金币流程。")


def main() -> int:
    ArgumentParser(description="探测后台星穹铁道是否响应黑市进出的窗口消息").parse_args()
    use_physical_pixels()
    print("请保持游戏在后台且未最小化，真实鼠标留在游戏客户区外。按 F8 可停止。", flush=True)
    try:
        hwnd = find_game()
        with WindowCapture(hwnd) as capture:
            probe(BackgroundGame(hwnd, capture))
    except (Stopped, RuntimeError) as exc:
        print(f"停止：{exc}")
        return 1
    except KeyboardInterrupt:
        print("已停止。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
