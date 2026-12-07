"""Background worker controller bridging farm.py engine with PySide6 signals."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic

import cv2
import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QImage

from desktop import (
    VK_START_HOTKEY,
    GameWindow,
    GlobalHotkeyLatch,
    PauseState,
    Stopped,
    WindowStatus,
    clear_stop_hotkey,
    find_game,
    high_resolution_timer,
    inspect_game_window,
    is_current_process_elevated,
    is_game_or_self_foreground,
)
from farm import (
    DEFAULT_METRICS_PATH,
    LOG as FARM_LOG,
    FarmConfig,
    FarmObserver,
    FarmStats,
    FrameOverlay,
    MetricsStore,
    capture_refresh,
    configure_file_logging,
    inspect_frame,
    read_interface,
    run as run_farm_loop,
    set_file_log_debug,
    wait_for,
)
from probe_background_input import BackgroundGame, probe as run_bg_probe
from reserve import Slot
from ui.log_parser import HistoricalSession, farm_log_signature, parse_farm_log
from window_capture import WindowCapture

TZ_UTC8 = timezone(timedelta(hours=8))


@dataclass(frozen=True, slots=True)
class StatsSnapshot:
    elapsed: float
    buy_seconds: float
    sell_seconds: float
    phase_name: str
    initial_gold: int | None
    current_gold: int | None
    gold_change: int | None
    purchases: int
    refreshes: int
    copies: int
    sales: int
    rounds: int
    opening_projectors: int | None
    settled: bool
    projectors_per_purchase: int
    estimated_yield: int | None
    estimated_rate_per_min: float | None
    net_profit: int | None
    actual_rate_per_min: float | None
    combined_rate_per_min: float | None
    rate_source: str
    rate_source_label: str
    effective_gold_per_projector: float | None
    obs_gold_per_projector: float | None
    effective_sec_per_proj_sell: float | None
    round_start_projectors: int | None
    round_remaining_projectors: int | None
    round_projectors_used: int
    round_sell_gold_gain: int
    round_buy_seconds_eq: float
    buy_eta_sec: float | None
    sell_eta_sec: float | None
    est_sell_for_bought_sec: float | None
    est_sell_all_sec: float | None
    current_stage_rate_text: str
    paused_seconds: float
    is_paused: bool

    @classmethod
    def from_stats(cls, stats: FarmStats) -> StatsSnapshot:
        return cls(
            elapsed=stats.elapsed,
            buy_seconds=stats.buy_seconds_live,
            sell_seconds=stats.sell_seconds_live,
            phase_name=stats.phase_name,
            initial_gold=stats.initial_gold,
            current_gold=stats.current_gold,
            gold_change=stats.gold_change,
            purchases=stats.purchases,
            refreshes=stats.refreshes,
            copies=stats.copies,
            sales=stats.sales,
            rounds=stats.rounds,
            opening_projectors=stats.opening_projectors,
            settled=stats.settled,
            projectors_per_purchase=stats.projectors_per_purchase,
            estimated_yield=stats.estimated_yield,
            estimated_rate_per_min=stats.estimated_rate_per_min,
            net_profit=stats.net_profit,
            actual_rate_per_min=stats.actual_rate_per_min,
            combined_rate_per_min=stats.combined_rate_per_min,
            rate_source=stats.rate_source,
            rate_source_label=stats.rate_source_label,
            effective_gold_per_projector=stats.effective_gold_per_projector,
            obs_gold_per_projector=stats.obs_gold_per_projector,
            effective_sec_per_proj_sell=stats.effective_sec_per_proj_sell,
            round_start_projectors=stats.round_start_projectors,
            round_remaining_projectors=stats.round_remaining_projectors,
            round_projectors_used=stats.round_projectors_used,
            round_sell_gold_gain=stats.round_sell_gold_gain,
            round_buy_seconds_eq=stats.round_buy_seconds_eq,
            buy_eta_sec=stats.buy_eta_sec,
            sell_eta_sec=stats.sell_eta_sec,
            est_sell_for_bought_sec=stats.est_sell_for_bought_sec,
            est_sell_all_sec=stats.est_sell_all_sec,
            current_stage_rate_text=stats.current_stage_rate_text,
            paused_seconds=stats.paused_seconds_live,
            is_paused=stats.is_paused,
        )


@dataclass(frozen=True, slots=True)
class TelemetryPoint:
    timestamp: str
    elapsed_sec: float
    gold: int
    est_rate_per_min: float | None
    actual_rate_per_min: float | None
    combined_rate_per_min: float | None
    rate_source: str
    rate_source_label: str
    phase_name: str
    purchases: int
    rounds: int
    remaining_projectors: int | None
    gold_per_projector: float | None
    eta_sec: float | None


@dataclass(frozen=True, slots=True)
class FramePacket:
    image: QImage
    source_width: int
    source_height: int
    overlay: FrameOverlay
    captured_at: str


def _bgr_to_qimage(frame: np.ndarray, *, max_width: int = 1280) -> tuple[QImage, int, int]:
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / w
        preview = cv2.resize(frame, (max_width, max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        preview = frame
    rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
    ph, pw = rgb.shape[:2]
    qimg = QImage(rgb.data, pw, ph, int(rgb.strides[0]), QImage.Format.Format_RGB888).copy()
    return qimg, w, h


def _now_str() -> str:
    return datetime.now(TZ_UTC8).strftime("%H:%M:%S")


class _QtLogHandler(logging.Handler):
    """Thread-safe log forwarder that suppresses cross-thread DEBUG Qt signal storms unless DEBUG is viewed."""

    def __init__(self, emit_fn, *, emit_debug: bool = False) -> None:
        super().__init__(level=logging.DEBUG)
        self._emit_fn = emit_fn
        self._debug_lock = Lock()
        self._emit_debug = emit_debug
        self._recent_debug: deque[tuple[str, str, str]] = deque(maxlen=400)

    def set_emit_debug(self, enabled: bool) -> list[tuple[str, str, str]]:
        with self._debug_lock:
            was = self._emit_debug
            self._emit_debug = enabled
            if enabled and not was:
                buffered = list(self._recent_debug)
                self._recent_debug.clear()
                return buffered
            return []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            dt = datetime.fromtimestamp(record.created, TZ_UTC8)
            ts = f"{dt:%H:%M:%S}.{int(record.msecs):03d}"
            msg = record.getMessage()
            if record.levelno < logging.INFO:
                with self._debug_lock:
                    if not self._emit_debug:
                        self._recent_debug.append((ts, record.levelname, msg))
                        return
            self._emit_fn(ts, record.levelname, msg)
        except Exception:
            pass


class _BridgeObserver(FarmObserver):
    def __init__(self, controller: FarmController, *, preview_interval: float = 0.25) -> None:
        self._ctrl = controller
        self._preview_interval = preview_interval
        self._last_preview = 0.0
        self._last_telemetry_gold: int | None = None
        self._last_telemetry_rate: float | None = None
        self._last_telemetry_time = 0.0
        self.last_active_phase: tuple[str, str] = ("", "")

    def on_phase(self, phase: str, detail: str = "") -> None:
        if phase != "paused":
            self.last_active_phase = (phase, detail)
        self._ctrl.phase_changed.emit(phase, detail)

    def on_stats(self, stats: FarmStats) -> None:
        snap = StatsSnapshot.from_stats(stats)
        self._ctrl.stats_updated.emit(snap)
        now = monotonic()
        rate_changed = (
            snap.combined_rate_per_min is not None
            and (
                self._last_telemetry_rate is None
                or abs(snap.combined_rate_per_min - self._last_telemetry_rate) >= 1.5
            )
        )
        if snap.current_gold is not None and (
            snap.current_gold != self._last_telemetry_gold
            or rate_changed
            or now - self._last_telemetry_time >= 5.0
        ):
            self._last_telemetry_gold = snap.current_gold
            self._last_telemetry_rate = snap.combined_rate_per_min
            self._last_telemetry_time = now
            eta = snap.sell_eta_sec if snap.phase_name == "selling" else snap.buy_eta_sec
            self._ctrl.telemetry_added.emit(
                TelemetryPoint(
                    timestamp=_now_str(),
                    elapsed_sec=snap.elapsed,
                    gold=snap.current_gold,
                    est_rate_per_min=snap.estimated_rate_per_min,
                    actual_rate_per_min=snap.actual_rate_per_min,
                    combined_rate_per_min=snap.combined_rate_per_min,
                    rate_source=snap.rate_source,
                    rate_source_label=snap.rate_source_label,
                    phase_name=snap.phase_name,
                    purchases=snap.purchases,
                    rounds=snap.rounds,
                    remaining_projectors=snap.round_remaining_projectors,
                    gold_per_projector=(
                        snap.obs_gold_per_projector if snap.rate_source == "settled" else snap.effective_gold_per_projector
                    ),
                    eta_sec=eta,
                )
            )

    def on_board(
        self, slots: tuple[Slot, ...] | None, projector_qty: int | None, reserve_full: bool = False,
    ) -> None:
        self._ctrl.board_updated.emit(slots, projector_qty, reserve_full)

    def on_frame(self, frame: np.ndarray, overlay: FrameOverlay) -> None:
        if not self._ctrl.dashboard_visible:
            return
        now = monotonic()
        if now - self._last_preview < self._preview_interval:
            return
        self._last_preview = now
        qimg, sw, sh = _bgr_to_qimage(frame)
        self._ctrl.frame_ready.emit(FramePacket(qimg, sw, sh, overlay, _now_str()))

    def on_refresh_capture(self, path: Path, frame: np.ndarray, title, refresh, offer) -> None:
        self._ctrl.refresh_captured.emit(str(path), title is not None, refresh, offer)


class FarmController(QObject):
    # State signals
    mode_changed = Signal(str)  # "idle" | "watching" | "farming" | "paused" | "busy"
    window_status_changed = Signal(object)  # WindowStatus | None
    phase_changed = Signal(str, str)
    stats_updated = Signal(object)  # StatsSnapshot
    telemetry_added = Signal(object)  # TelemetryPoint
    board_updated = Signal(object, object, bool)  # slots, projector_qty, reserve_full
    frame_ready = Signal(object)  # FramePacket
    log_received = Signal(str, str, str)  # time, level, message
    run_finished = Signal(bool, str)  # success, summary message
    refresh_captured = Signal(str, bool, object, object)  # path, found_title, refresh_pt, offer_pt
    history_loaded = Signal(object)  # list[HistoricalSession]
    metrics_updated = Signal(object)  # MetricsStore
    start_hotkey_pressed = Signal()  # Global F5 start hotkey

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        debug_file: bool = False,
        ui_debug_enabled: bool = False,
        log_path: Path | None = None,
        metrics_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._custom_log_path = log_path is not None
        self.metrics_path = metrics_path or DEFAULT_METRICS_PATH
        self.log_path = configure_file_logging(log_path, with_console=False, debug_file=debug_file)
        self._log_handler = _QtLogHandler(self.log_received.emit, emit_debug=ui_debug_enabled)
        FARM_LOG.addHandler(self._log_handler)

        self._mode_lock = Lock()
        self._mode = "idle"
        self._shutting_down = False
        self._stop_event = Event()
        self._watch_stop = Event()
        self._pause_state: PauseState | None = None
        self._worker: Thread | None = None
        self._watch_thread: Thread | None = None
        self._window_status_lock = Lock()
        self._last_window_status: WindowStatus | None = None
        self._window_status_ready = False
        self._window_poll_stop = Event()
        self._window_poll_wake = Event()
        self._window_poll_thread: Thread | None = None

        self._dashboard_visible = True
        self._dashboard_visible_event = Event()
        self._dashboard_visible_event.set()

        self._history_lock = Lock()
        self._history_inflight = False
        self._history_pending = False
        self._history_pending_force = False
        self._last_history_sig: tuple[tuple[str, int, int], ...] | None = None

        self._metrics_lock = Lock()
        self._metrics_inflight = False
        self._metrics_sig: tuple[int, int] | None = None
        self._metrics_store_cache: MetricsStore | None = None

        self._self_elevated = is_current_process_elevated()
        self._start_hotkey = GlobalHotkeyLatch(VK_START_HOTKEY, debounce_sec=0.50)

        # Single persistent passive window-status poller (1.2s cadence; zero per-tick thread creation)
        self._window_poll_thread = Thread(target=self._window_poll_loop, name="starrail-win-poll", daemon=True)
        self._window_poll_thread.start()

        # Global F5 hotkey poller (60ms cadence; works even when game/other window has focus)
        self._hotkey_timer = QTimer(self)
        self._hotkey_timer.setInterval(60)
        self._hotkey_timer.timeout.connect(self._poll_global_hotkeys)
        self._hotkey_timer.start()

    @property
    def dashboard_visible(self) -> bool:
        return self._dashboard_visible

    def set_dashboard_visible(self, visible: bool) -> None:
        self._dashboard_visible = visible
        if visible:
            self._dashboard_visible_event.set()
        else:
            self._dashboard_visible_event.clear()

    @property
    def mode(self) -> str:
        with self._mode_lock:
            return self._mode

    @property
    def is_paused(self) -> bool:
        return self.mode == "paused"

    @property
    def self_elevated(self) -> bool | None:
        return self._self_elevated

    @property
    def last_window_status(self) -> WindowStatus | None:
        return self._last_window_status

    def _set_mode(self, mode: str) -> None:
        with self._mode_lock:
            if self._mode == mode:
                return
            self._mode = mode
        if mode == "idle":
            self._start_hotkey.reset()
        self.mode_changed.emit(mode)

    def _poll_global_hotkeys(self) -> None:
        if self._shutting_down:
            return
        # Always poll so stale F5 presses while running or in unrelated apps are drained and never fire later.
        if not self._start_hotkey.poll():
            return
        if self.mode not in ("idle", "watching"):
            return
        with self._window_status_lock:
            status = self._last_window_status
        game_hwnd = status.hwnd if status is not None else None
        # Only start when the game or this assistant window is foreground so F5 in browsers/IDEs never hijacks focus.
        if is_game_or_self_foreground(game_hwnd):
            self.start_hotkey_pressed.emit()

    def set_file_log_debug(self, enabled: bool) -> None:
        set_file_log_debug(enabled, self.log_path)

    def set_ui_debug_enabled(self, enabled: bool) -> list[tuple[str, str, str]]:
        return self._log_handler.set_emit_debug(enabled)

    def _publish_window_status(self, status: WindowStatus | None, *, force: bool = False) -> WindowStatus | None:
        with self._window_status_lock:
            changed = force or (not self._window_status_ready) or (status != self._last_window_status)
            self._last_window_status = status
            self._window_status_ready = True
        if changed and not self._shutting_down:
            try:
                self.window_status_changed.emit(status)
            except RuntimeError:
                pass
        return status

    def poll_window_status(self) -> WindowStatus | None:
        status = inspect_game_window()
        return self._publish_window_status(status)

    def _window_poll_loop(self) -> None:
        while not self._window_poll_stop.is_set():
            self._window_poll_wake.clear()
            try:
                status = inspect_game_window()
                if not self._shutting_down:
                    self._publish_window_status(status)
            except Exception:
                pass
            if self._window_poll_stop.is_set():
                break
            self._window_poll_wake.wait(1.2)

    def _poll_window_status_async(self) -> None:
        if not self._shutting_down:
            self._window_poll_wake.set()

    def _ensure_watch_stopped(self) -> None:
        if self._watch_thread is not None and self._watch_thread.is_alive():
            self._watch_stop.set()
            self._dashboard_visible_event.set()
            self._watch_thread.join(timeout=2.5)
        self._watch_thread = None

    def _try_enter_exclusive_mode(self, target_mode: str) -> bool:
        """Atomically transition from idle/watching into an exclusive worker mode under _mode_lock."""
        with self._mode_lock:
            if self._shutting_down or self._mode in ("farming", "paused", "busy"):
                return False
            was_watching = self._mode == "watching"
            self._mode = target_mode
        self.mode_changed.emit(target_mode)
        if was_watching:
            self._ensure_watch_stopped()
        return True

    def start_watch(self, fps: int = 4) -> None:
        with self._mode_lock:
            if self._shutting_down or self._mode in ("farming", "paused", "busy", "watching"):
                return
            self._mode = "watching"
        self.mode_changed.emit("watching")
        self._watch_stop.clear()
        self.phase_changed.emit("watching", "正在连接游戏窗口进行只读画面监视...")
        interval = 1.0 / max(1, min(15, fps))

        def _worker() -> None:
            clear_stop_hotkey()
            try:
                hwnd = find_game(stop_event=self._watch_stop)
                with WindowCapture(hwnd) as capture:
                    game = GameWindow(hwnd, capture, stop_event=self._watch_stop)
                    self.phase_changed.emit("watching", f"实时只读监视中（{game.width} × {game.height} · 无需前台）")
                    while not self._watch_stop.is_set():
                        # Pause expensive 10 FPS OpenCV + QImage conversion while user views Logs/History/Settings.
                        if not self._dashboard_visible:
                            self._dashboard_visible_event.wait(timeout=0.25)
                            continue
                        started = monotonic()
                        # In watch mode, recover gracefully if window moves/resizes by refreshing bounds
                        try:
                            game.rect = game._bounds()
                            game.left, game.top, game.width, game.height = game.rect
                            frame = game.frame()
                        except Stopped as exc:
                            if self._watch_stop.is_set():
                                break
                            self.phase_changed.emit("watching", f"监视暂停：{exc}")
                            if self._watch_stop.wait(0.8):
                                break
                            continue

                        if not self._dashboard_visible:
                            continue
                        overlay = inspect_frame(frame)
                        qimg, sw, sh = _bgr_to_qimage(frame)
                        self.frame_ready.emit(FramePacket(qimg, sw, sh, overlay, _now_str()))
                        if overlay.interface == "board":
                            self.board_updated.emit(overlay.slots, overlay.projector_qty, overlay.reserve_full)
                        remaining = interval - (monotonic() - started)
                        if remaining > 0 and self._watch_stop.wait(remaining):
                            break
            except (Stopped, RuntimeError) as exc:
                if not self._watch_stop.is_set():
                    FARM_LOG.warning("实时监视结束：%s", exc)
                    self.phase_changed.emit("idle", str(exc))
            finally:
                should_emit_idle = False
                with self._mode_lock:
                    if self._mode == "watching":
                        self._mode = "idle"
                        should_emit_idle = True
                if should_emit_idle:
                    self._start_hotkey.reset()
                    self.mode_changed.emit("idle")
                    self.phase_changed.emit("idle", "已停止画面监视")

        self._watch_thread = Thread(target=_worker, name="starrail-watch", daemon=True)
        self._watch_thread.start()

    def stop_watch(self) -> None:
        if self.mode != "watching":
            return
        self._watch_stop.set()
        self._dashboard_visible_event.set()

    def inspect_once(self) -> None:
        if not self._try_enter_exclusive_mode("busy"):
            return
        self._stop_event.clear()
        self.phase_changed.emit("detecting", "正在捕获单帧并识别界面元素...")

        def _worker() -> None:
            clear_stop_hotkey()
            FARM_LOG.info("启动：只识别（GUI）")
            try:
                hwnd = find_game(stop_event=self._stop_event)
                with WindowCapture(hwnd) as capture:
                    game = GameWindow(hwnd, capture, stop_event=self._stop_event)
                    FARM_LOG.info("已定位游戏客户区：%s × %s。", game.width, game.height)
                    frame = game.frame()
                    overlay = inspect_frame(frame)
                    qimg, sw, sh = _bgr_to_qimage(frame)
                    self.frame_ready.emit(FramePacket(qimg, sw, sh, overlay, _now_str()))
                    if overlay.interface == "shop":
                        FARM_LOG.info("已识别界面：黑市商店；金币：%s；完美投影仪：%s；刷新按钮：%s。",
                                      overlay.gold, overlay.offer, overlay.refresh)
                        summary = f"黑市商店 · 金币 {overlay.gold if overlay.gold is not None else '未识别'}"
                    elif overlay.interface == "board":
                        occ = sum(s.occupied for s in overlay.slots) if overlay.slots else 0
                        total = len(overlay.slots) if overlay.slots else 9
                        FARM_LOG.info("已识别界面：棋盘主界面；金币：%s；复制目标：%s；黑市入口：%s；待售行：%s/%s；投影仪：%s（数量 %s）。",
                                      overlay.gold, overlay.target, overlay.market_entry, occ, total,
                                      overlay.projector.center if overlay.projector else None, overlay.projector_qty)
                        self.board_updated.emit(overlay.slots, overlay.projector_qty, overlay.reserve_full)
                        summary = f"棋盘主界面 · 待售行 {occ}/{total} · 投影仪 {overlay.projector_qty if overlay.projector_qty is not None else '无'}"
                    else:
                        FARM_LOG.warning("未识别到黑市商店或 Lv.11 棋盘界面，当前金币识别：%s。", overlay.gold)
                        summary = "未识别到黑市商店或 Lv.11 棋盘"
                    self.run_finished.emit(True, f"单次识别完成：{summary}")
            except (Stopped, RuntimeError) as exc:
                FARM_LOG.error("停止：%s", exc)
                self.run_finished.emit(False, str(exc))
            finally:
                self._set_mode("idle")
                self.phase_changed.emit("idle", "待命")

        self._worker = Thread(target=_worker, name="starrail-inspect", daemon=True)
        self._worker.start()

    def start_farm(self, config: FarmConfig) -> None:
        if not self._try_enter_exclusive_mode("farming"):
            return
        self._stop_event.clear()
        pause_state = PauseState(allow_hotkey=True)
        self._pause_state = pause_state
        self.set_file_log_debug(config.file_log_debug)
        self.phase_changed.emit("detecting", "正在连接游戏窗口并准备自动运行...")

        def _worker() -> None:
            clear_stop_hotkey()
            pause_state.reset_hotkey()
            FARM_LOG.info("启动：自动运行")
            FARM_LOG.info("文件日志：%s", self.log_path)
            stats = FarmStats(
                metrics_path=self.metrics_path,
                projectors_per_purchase_override=config.projectors_per_purchase or None,
            )
            observer = _BridgeObserver(self)
            observer.on_stats(stats)

            def on_pause_changed(paused: bool, reason: str) -> None:
                if paused:
                    stats.pause()
                    self._set_mode("paused")
                    self.phase_changed.emit(
                        "paused",
                        f"已暂停（{reason}）· 按 F7 或点击「继续运行」恢复，按 F8 终止",
                    )
                    observer.on_stats(stats)
                else:
                    stats.resume()
                    self._set_mode("farming")
                    last_phase, last_detail = observer.last_active_phase
                    self.phase_changed.emit(
                        last_phase or "detecting",
                        last_detail or "已恢复运行，继续执行...",
                    )
                    observer.on_stats(stats)

            ok = True
            message = "自动刷金币已完成。"
            try:
                hwnd = find_game(stop_event=self._stop_event)
                FARM_LOG.info("已找到游戏窗口，正在捕获画面。按 F7 可暂停/继续，按 F8 或点击停止按钮可随时终止。")
                with WindowCapture(hwnd) as capture, high_resolution_timer(1):
                    game = GameWindow(
                        hwnd,
                        capture,
                        stop_event=self._stop_event,
                        pause_state=pause_state,
                        pause_on_focus_loss=config.pause_on_focus_loss,
                        on_pause_changed=on_pause_changed,
                    )
                    FARM_LOG.info("已定位游戏客户区：%s × %s。", game.width, game.height)
                    _, (title, _) = wait_for(
                        game, read_interface, "黑市商店或 Lv.11 棋盘", poll_interval=config.poll_interval,
                    )
                    FARM_LOG.info("已识别界面：%s。", "黑市商店" if title is not None else "棋盘主界面")
                    observer.on_phase("detecting", "正在激活游戏窗口到前台...")
                    game.activate()
                    _, (title, _) = wait_for(
                        game, read_interface, "切到前台后的界面", poll_interval=config.poll_interval,
                    )
                    run_farm_loop(game, title is not None, stats, config=config, observer=observer)
                    if stats.current_gold is not None:
                        message = f"循环结束 · 余额 {stats.current_gold:,} 金币 · 共完成 {stats.rounds} 轮"
            except (Stopped, RuntimeError) as exc:
                FARM_LOG.error("停止：%s", exc)
                ok = False
                message = str(exc)
            finally:
                self._pause_state = None
                stats.finalize_and_persist()
                stats.log("运行结束，刷金币效率（截至最近一次确认余额）")
                observer.on_stats(stats)
                sig = self._stat_metrics_file()
                with self._metrics_lock:
                    self._metrics_sig = sig
                    self._metrics_store_cache = stats.store
                self.metrics_updated.emit(stats.store)
                self._set_mode("idle")
                self.phase_changed.emit("idle", message)
                self.run_finished.emit(ok, message)

        self._worker = Thread(target=_worker, name="starrail-farm", daemon=True)
        self._worker.start()

    def capture_refresh_once(self, config: FarmConfig) -> None:
        if not self._try_enter_exclusive_mode("busy"):
            return
        self._stop_event.clear()
        self.phase_changed.emit("shopping", "正在准备执行单次刷新截图（--capture-refresh）...")

        def _worker() -> None:
            clear_stop_hotkey()
            FARM_LOG.info("启动：单次刷新截图")
            observer = _BridgeObserver(self, preview_interval=0.0)
            ok = True
            message = "刷新首帧已保存至 refresh-after.png"
            try:
                hwnd = find_game(stop_event=self._stop_event)
                with WindowCapture(hwnd) as capture, high_resolution_timer(1):
                    game = GameWindow(hwnd, capture, stop_event=self._stop_event)
                    game.activate()
                    _, (title, _) = wait_for(
                        game, read_interface, "切到前台后的界面", poll_interval=config.poll_interval,
                    )
                    path = capture_refresh(game, title is not None, config=config, observer=observer)
                    message = f"已保存刷新首帧：{path.name}"
            except (Stopped, RuntimeError) as exc:
                FARM_LOG.error("停止：%s", exc)
                ok = False
                message = str(exc)
            finally:
                self._set_mode("idle")
                self.phase_changed.emit("idle", message)
                self.run_finished.emit(ok, message)

        self._worker = Thread(target=_worker, name="starrail-refresh-capture", daemon=True)
        self._worker.start()

    def run_background_probe(self) -> None:
        if not self._try_enter_exclusive_mode("busy"):
            return
        self._stop_event.clear()
        self.phase_changed.emit("detecting", "后台输入探针运行中（请勿激活游戏，鼠标移出游戏窗口）...")

        def _worker() -> None:
            clear_stop_hotkey()
            FARM_LOG.info("开始运行后台输入探针：请保持游戏在后台且未最小化，鼠标留在游戏客户区外。")
            ok = True
            message = "后台输入探针通过：游戏响应后台黑市进出消息。"
            try:
                hwnd = find_game(stop_event=self._stop_event)
                with WindowCapture(hwnd) as capture:
                    bg = BackgroundGame(hwnd, capture, stop_event=self._stop_event)
                    run_bg_probe(bg, log_fn=lambda line: FARM_LOG.info("[后台探针] %s", line))
                FARM_LOG.info(message)
            except (Stopped, RuntimeError) as exc:
                FARM_LOG.error("后台探针停止：%s", exc)
                ok = False
                message = str(exc)
            finally:
                self._set_mode("idle")
                self.phase_changed.emit("idle", message)
                self.run_finished.emit(ok, message)

        self._worker = Thread(target=_worker, name="starrail-bg-probe", daemon=True)
        self._worker.start()

    def pause(self, reason: str = "手动暂停") -> bool:
        if self.mode not in ("farming", "paused") or self._pause_state is None:
            return False
        return self._pause_state.pause(reason)

    def resume(self) -> bool:
        if self.mode not in ("farming", "paused") or self._pause_state is None:
            return False
        return self._pause_state.resume()

    def toggle_pause(self, reason: str = "手动暂停") -> bool:
        cur = self.mode
        if cur == "paused":
            return self.resume()
        if cur == "farming":
            return self.pause(reason)
        return False

    def stop(self) -> None:
        self._stop_event.set()
        if self._pause_state is not None:
            self._pause_state.resume()
        self._watch_stop.set()
        self._dashboard_visible_event.set()

    def _stat_metrics_file(self) -> tuple[int, int]:
        try:
            st = self.metrics_path.stat()
            return st.st_mtime_ns, st.st_size
        except OSError:
            return -1, -1

    def load_metrics_store(self, *, force: bool = False) -> MetricsStore:
        sig = self._stat_metrics_file()
        with self._metrics_lock:
            if not force and self._metrics_store_cache is not None and sig == self._metrics_sig:
                return self._metrics_store_cache
        store = MetricsStore.load(self.metrics_path)
        with self._metrics_lock:
            self._metrics_sig = sig
            self._metrics_store_cache = store
        if not self._shutting_down:
            try:
                self.metrics_updated.emit(store)
            except RuntimeError:
                pass
        return store

    def load_metrics_store_async(self, *, force: bool = False) -> None:
        if self._shutting_down:
            return
        with self._metrics_lock:
            if self._metrics_inflight:
                return
            self._metrics_inflight = True

        def _worker() -> None:
            try:
                sig = self._stat_metrics_file()
                with self._metrics_lock:
                    unchanged = (
                        not force
                        and self._metrics_store_cache is not None
                        and sig == self._metrics_sig
                    )
                if unchanged:
                    return
                store = MetricsStore.load(self.metrics_path)
                with self._metrics_lock:
                    self._metrics_sig = sig
                    self._metrics_store_cache = store
                if not self._shutting_down:
                    try:
                        self.metrics_updated.emit(store)
                    except RuntimeError:
                        pass
            finally:
                with self._metrics_lock:
                    self._metrics_inflight = False

        Thread(target=_worker, name="starrail-metrics-loader", daemon=True).start()

    def reset_metrics_store(self) -> MetricsStore:
        store = MetricsStore.load(self.metrics_path)
        store.reset()
        FARM_LOG.info("已重置刷金速率基线与跨会话未结清库存账本。")
        sig = self._stat_metrics_file()
        with self._metrics_lock:
            self._metrics_sig = sig
            self._metrics_store_cache = store
        self.metrics_updated.emit(store)
        return store

    def load_history_async(self, *, force: bool = False) -> None:
        if self._shutting_down:
            return
        with self._history_lock:
            if self._history_inflight:
                self._history_pending = True
                if force:
                    self._history_pending_force = True
                return
            self._history_inflight = True
            self._history_pending = False
            self._history_pending_force = False

        def _worker(initial_force: bool) -> None:
            run_force = initial_force
            try:
                while not self._shutting_down:
                    sig = farm_log_signature(self.log_path)
                    if run_force or self._last_history_sig is None or sig != self._last_history_sig:
                        sessions = parse_farm_log(self.log_path)
                        self._last_history_sig = sig
                        if not self._shutting_down:
                            try:
                                self.history_loaded.emit(sessions)
                            except RuntimeError:
                                return
                    with self._history_lock:
                        if self._history_pending and not self._shutting_down:
                            self._history_pending = False
                            run_force = self._history_pending_force
                            self._history_pending_force = False
                            continue
                        self._history_inflight = False
                        return
            finally:
                with self._history_lock:
                    self._history_inflight = False

        Thread(target=_worker, args=(force,), name="starrail-log-parser", daemon=True).start()

    def shutdown(self) -> None:
        self._shutting_down = True
        self._hotkey_timer.stop()
        self._window_poll_stop.set()
        self._window_poll_wake.set()
        self.stop()
        if self._window_poll_thread is not None and self._window_poll_thread.is_alive():
            self._window_poll_thread.join(timeout=1.0)
        if self._watch_thread is not None and self._watch_thread.is_alive():
            self._watch_thread.join(timeout=2.5)
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=4.0)
        FARM_LOG.removeHandler(self._log_handler)
        if self._custom_log_path:
            resolved = self.log_path.resolve()
            for handler in list(FARM_LOG.handlers):
                if isinstance(handler, logging.FileHandler) and Path(handler.baseFilename).resolve() == resolved:
                    FARM_LOG.removeHandler(handler)
                    handler.close()
