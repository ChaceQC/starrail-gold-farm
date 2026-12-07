"""Main desktop window orchestrating dual-theme dashboard, live vision, telemetry, logs, history, and HUD."""

from __future__ import annotations

from collections import deque
from html import escape
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app_info import APP_DIR, APP_VERSION, DATA_DIR
from desktop import WindowStatus, relaunch_as_admin
from farm import inspect_frame
from metrics import format_eta
from ui.controller import FarmController, FramePacket, StatsSnapshot, TelemetryPoint, _bgr_to_qimage
from ui.icons import make_icon, render_pixmap
from ui.settings import SETTINGS_PATH, UiSettings
from ui.theme import THEME, Palette, apply_window_chrome, build_app_icon, build_stylesheet
from ui.widgets.chart import EfficiencyChartWidget
from ui.widgets.controls import SegmentedControl
from ui.widgets.floating_hud import FloatingHudWindow
from ui.widgets.history_page import HistoryPageWidget
from ui.widgets.kpi_card import KpiCard, PhaseStepperWidget, ReserveBenchWidget
from ui.widgets.log_panel import LogPanelWidget
from ui.widgets.settings_page import SettingsPageWidget
from ui.widgets.toggle import ToggleSwitch
from ui.widgets.viewport import GameViewportWidget

GUI_SCRIPT = APP_DIR / "gui.py"


def _fmt_clock(seconds: float) -> str:
    s = int(max(0.0, seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def _fmt_pt(pt: tuple[int, int] | None) -> str:
    return f"({pt[0]}, {pt[1]})" if pt is not None else "—"


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class MainWindow(QMainWindow):
    def __init__(
        self,
        *,
        settings_path: Path | None = None,
        log_path: Path | None = None,
        metrics_path: Path | None = None,
    ) -> None:
        super().__init__()
        self._settings_path = settings_path or SETTINGS_PATH
        self._settings = UiSettings.load(self._settings_path)
        THEME.set_mode(self._settings.theme_mode, emit=False)

        self._controller = FarmController(
            self,
            debug_file=self._settings.file_log_debug,
            ui_debug_enabled=(self._settings.log_min_level == "DEBUG"),
            log_path=log_path,
            metrics_path=metrics_path,
        )
        self._hud = FloatingHudWindow()
        self._hud.set_opacity_percent(self._settings.hud_opacity)
        self._hud.restore_position(self._settings.hud_x, self._settings.hud_y)
        self._hud.pause_requested.connect(self._on_hud_pause_clicked)
        self._hud.resume_requested.connect(self._on_resume_clicked)
        self._hud.stop_requested.connect(self._on_stop_clicked)
        self._hud.restore_requested.connect(self._restore_main_window)
        self._hud.position_changed.connect(self._on_hud_position_changed)

        self._active_run_seconds: float = 0.0
        self._active_segment_start: float | None = None
        self._pause_btn_intent: str | None = None
        self._recent_events: deque[tuple[str, str, str]] = deque(maxlen=5)
        self._active_page = -1
        self._sample_cursor = 0
        self._last_window_status: WindowStatus | None = None
        self._pending_frame_packet: FramePacket | None = None
        self._pending_stats_snap: StatsSnapshot | None = None
        self._pending_board_state: tuple[object, object, bool] | None = None
        self._pending_phase: tuple[str, str] | None = None
        self._feed_dirty = False
        self._pages_warmed = False
        self._last_priv_key: tuple[bool | None, bool] | None = None
        self._last_win_dot_color: str = ""
        self._last_diag_rendered: dict[str, tuple[bool, str]] = {}
        self._diag_state: dict[str, tuple[bool, str]] = {}

        self.setWindowTitle("黑市刷金助手 · 星穹铁道黑市投影仪")
        self.setWindowIcon(build_app_icon(64, dark=THEME.palette.is_dark))
        self.resize(1280, 820)
        self.setMinimumSize(1140, 680)

        self._feed_timer = QTimer(self)
        self._feed_timer.setSingleShot(True)
        self._feed_timer.setInterval(50)
        self._feed_timer.timeout.connect(self._flush_recent_feed)

        self._build_ui()
        self._connect_controller()
        self._setup_shortcuts()

        THEME.theme_changed.connect(self._on_theme_changed)
        self._apply_theme_to_chrome(THEME.palette)

        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(500)
        self._clock_timer.timeout.connect(self._tick_clock)
        self._clock_timer.start()

        self._controller._poll_window_status_async()
        self._controller.load_history_async()
        self._controller.load_metrics_store_async()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        apply_window_chrome(int(self.winId()), THEME.palette)
        if not self._pages_warmed:
            self._pages_warmed = True
            QTimer.singleShot(80, self._warmup_pages)

    def _warmup_pages(self) -> None:
        """Pre-polish hidden stacked pages during idle time after show() to smooth first tab visits."""
        for idx in range(self._pages.count()):
            if idx == self._active_page:
                continue
            page = self._pages.widget(idx)
            if page is None:
                continue
            page.ensurePolished()
            for child in page.findChildren(QWidget):
                child.ensurePolished()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._settings_page.flush_save()
        self._hud.close()
        self._controller.shutdown()
        self._settings.save(self._settings_path)
        super().closeEvent(event)

    # ── Theme Switching ──────────────────────────────────────────────────────────

    def _set_theme_mode(self, mode: str) -> None:
        self._settings.theme_mode = mode
        self._settings.save(self._settings_path)
        pal = THEME.set_mode(mode, emit=True)
        # Ensure chrome & toggles stay synced even if resolved theme didn't change (e.g. system -> dark)
        self._sidebar_theme_seg.set_value(pal.name, emit=False)
        self._settings_page.sync_theme_mode(mode)

    def _toggle_light_dark(self) -> None:
        next_mode = "light" if THEME.palette.is_dark else "dark"
        self._set_theme_mode(next_mode)

    def _on_theme_changed(self, pal: Palette) -> None:
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_stylesheet(pal))
            app.setWindowIcon(build_app_icon(64, dark=pal.is_dark))
        self.setWindowIcon(build_app_icon(64, dark=pal.is_dark))
        if self.isVisible():
            apply_window_chrome(int(self.winId()), pal)
        self._apply_theme_to_chrome(pal)

    def _apply_theme_to_chrome(self, pal: Palette) -> None:
        self._brand_icon.setPixmap(build_app_icon(34, dark=pal.is_dark).pixmap(34, 34))
        self._sidebar_theme_seg.set_value(pal.name, emit=False)
        self._hud_row_icon.setPixmap(render_pixmap("hud", pal.text_secondary, 15))

        # Nav icons
        for idx, (icon_name, btn) in enumerate(zip(self._nav_icon_names, self._nav_buttons)):
            c = pal.accent_text if idx == self._active_page else pal.text_secondary
            btn.setIcon(make_icon(icon_name, c, 16))
            btn.setIconSize(QSize(16, 16))

        # Top bar & dashboard button icons
        self._btn_inspect.setIcon(make_icon("scan", pal.text_primary, 15))
        self._btn_inspect.setIconSize(QSize(15, 15))
        watch_c = pal.accent_text if self._controller.mode == "watching" else pal.text_primary
        self._btn_watch.setIcon(make_icon("eye", watch_c, 15))
        self._btn_watch.setIconSize(QSize(15, 15))

        if self._controller.mode == "paused":
            self._btn_pause.setIcon(make_icon("play", pal.text_on_accent, 14))
        else:
            self._btn_pause.setIcon(make_icon("pause", pal.warning_text, 14))
        self._btn_pause.setIconSize(QSize(14, 14))

        if self._controller.mode in ("farming", "paused"):
            self._btn_primary.setIcon(make_icon("stop", "#FFFFFF", 14))
        else:
            self._btn_primary.setIcon(make_icon("play", pal.text_on_accent, 14))
        self._btn_primary.setIconSize(QSize(14, 14))

        overlay_c = pal.accent_text if self._btn_overlay_toggle.isChecked() else pal.text_secondary
        self._btn_overlay_toggle.setIcon(make_icon("layers", overlay_c, 13))
        self._btn_overlay_toggle.setIconSize(QSize(13, 13))
        self._btn_load_sample.setIcon(make_icon("image", pal.text_secondary, 13))
        self._btn_load_sample.setIconSize(QSize(13, 13))
        self._btn_all_logs.setIcon(make_icon("arrow_right", pal.text_secondary, 13))
        self._btn_all_logs.setIconSize(QSize(13, 13))
        self._banner_dismiss.setIcon(make_icon("close", pal.text_secondary, 13))
        self._banner_dismiss.setIconSize(QSize(13, 13))
        self._banner_icon.setPixmap(
            render_pixmap("alert", pal.error_text if self._banner.objectName() == "ErrorBanner" else pal.warning_text, 16)
        )

        # Refresh dynamic indicators
        self._update_priv_label(self._last_window_status, force=True)
        self._update_window_dot(self._last_window_status, force=True)
        self._refresh_diag_dots(force=True)
        self._render_recent_feed()

    # ── UI Construction ──────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("MainCanvas")
        self.setCentralWidget(root)

        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_sidebar())

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        right.addWidget(self._build_top_bar())

        content_wrap = QWidget()
        content_wrap.setStyleSheet("background: transparent;")
        cl = QVBoxLayout(content_wrap)
        cl.setContentsMargins(18, 16, 18, 16)
        cl.setSpacing(12)

        self._banner = self._build_banner()
        cl.addWidget(self._banner)

        self._pages = QStackedWidget()
        self._pages.addWidget(self._build_dashboard_page())
        self._log_panel = LogPanelWidget(self._controller.log_path, self._settings.log_min_level)
        self._log_panel.min_level_changed.connect(self._on_log_level_changed)
        self._pages.addWidget(self._log_panel)
        self._history_page = HistoryPageWidget(self._controller.log_path)
        self._history_page.refresh_requested.connect(lambda: self._controller.load_history_async(force=True))
        self._pages.addWidget(self._history_page)
        self._settings_page = SettingsPageWidget(self._settings, DATA_DIR, settings_path=self._settings_path)
        self._settings_page.settings_changed.connect(self._on_settings_changed)
        self._settings_page.theme_mode_requested.connect(self._set_theme_mode)
        self._settings_page.capture_refresh_requested.connect(self._on_capture_refresh)
        self._settings_page.background_probe_requested.connect(self._on_bg_probe)
        self._settings_page.relaunch_admin_requested.connect(self._on_relaunch_admin)
        self._settings_page.reset_metrics_requested.connect(self._controller.reset_metrics_store)
        self._pages.addWidget(self._settings_page)

        cl.addWidget(self._pages, 1)
        right.addWidget(content_wrap, 1)
        outer.addLayout(right, 1)

        self._switch_page(0)

    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(218)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(12, 16, 12, 14)
        layout.setSpacing(6)

        # Brand header
        brand = QHBoxLayout()
        brand.setContentsMargins(4, 0, 4, 0)
        brand.setSpacing(10)
        self._brand_icon = QLabel()
        self._brand_icon.setFixedSize(34, 34)
        self._brand_icon.setStyleSheet("border: none; background: transparent;")
        brand.addWidget(self._brand_icon)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        name_lbl = QLabel("黑市刷金助手")
        name_lbl.setProperty("role", "section-title")
        sub_lbl = QLabel(f"v{APP_VERSION}")
        sub_lbl.setProperty("role", "muted")
        title_col.addWidget(name_lbl)
        title_col.addWidget(sub_lbl)
        brand.addLayout(title_col)
        layout.addLayout(brand)
        layout.addSpacing(14)

        # Navigation items
        nav_defs = [
            ("dashboard", "总览与监视", 0),
            ("logs", "运行日志", 1),
            ("history", "历史统计", 2),
            ("settings", "参数与工具", 3),
        ]
        self._nav_buttons: list[QPushButton] = []
        self._nav_icon_names: list[str] = []
        for icon_name, text, idx in nav_defs:
            btn = QPushButton(f"  {text}")
            btn.setProperty("nav", True)
            btn.setIconSize(QSize(16, 16))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, i=idx: self._switch_page(i))
            layout.addWidget(btn)
            self._nav_buttons.append(btn)
            self._nav_icon_names.append(icon_name)

        layout.addStretch(1)

        # Quick Light / Dark Theme Switcher
        self._sidebar_theme_seg = SegmentedControl(
            [("light", "浅色", "sun"), ("dark", "深色", "moon")],
            initial=THEME.palette.name,
            compact=True,
            expand=True,
        )
        self._sidebar_theme_seg.setToolTip("快速切换浅色 / 深色模式 (Ctrl+Shift+T)")
        self._sidebar_theme_seg.value_changed.connect(self._set_theme_mode)
        layout.addWidget(self._sidebar_theme_seg)
        layout.addSpacing(4)

        # Floating HUD Toggle Row
        hud_card = QFrame()
        hud_card.setObjectName("SidebarDock")
        hl = QHBoxLayout(hud_card)
        hl.setContentsMargins(11, 8, 10, 8)
        hl.setSpacing(8)
        self._hud_row_icon = QLabel()
        self._hud_row_icon.setFixedSize(16, 16)
        self._hud_row_icon.setStyleSheet("border: none; background: transparent;")
        hl.addWidget(self._hud_row_icon)
        hud_lbl = QLabel("悬浮监控条")
        hud_lbl.setStyleSheet("font-size: 12px; font-weight: 600; border: none; background: transparent;")
        hl.addWidget(hud_lbl, 1)
        self._hud_switch = ToggleSwitch()
        self._hud_switch.toggled.connect(self._on_hud_toggled)
        hl.addWidget(self._hud_switch)
        layout.addWidget(hud_card)
        layout.addSpacing(4)

        # Unified Environment Status Card (Game Window + Privilege)
        env_card = QFrame()
        env_card.setObjectName("SidebarDock")
        el = QVBoxLayout(env_card)
        el.setContentsMargins(11, 10, 11, 10)
        el.setSpacing(7)

        win_row = QHBoxLayout()
        win_row.setSpacing(7)
        self._win_dot = QLabel()
        self._win_dot.setFixedSize(8, 8)
        self._win_title = QLabel("未检测到游戏")
        self._win_title.setStyleSheet("font-size: 12px; font-weight: 600; border: none; background: transparent;")
        win_row.addWidget(self._win_dot)
        win_row.addWidget(self._win_title, 1)
        el.addLayout(win_row)

        self._win_detail = QLabel("请打开《崩坏：星穹铁道》")
        self._win_detail.setProperty("role", "muted")
        self._win_detail.setWordWrap(True)
        el.addWidget(self._win_detail)

        sep = QFrame()
        sep.setObjectName("Hairline")
        el.addWidget(sep)

        priv_row = QHBoxLayout()
        priv_row.setSpacing(6)
        self._priv_icon = QLabel()
        self._priv_icon.setFixedSize(15, 15)
        self._priv_icon.setStyleSheet("border: none; background: transparent;")
        self._priv_lbl = QLabel("")
        self._priv_lbl.setWordWrap(True)
        priv_row.addWidget(self._priv_icon, 0, Qt.AlignmentFlag.AlignTop)
        priv_row.addWidget(self._priv_lbl, 1)
        el.addLayout(priv_row)

        self._btn_sidebar_admin = QPushButton("以管理员重启")
        self._btn_sidebar_admin.setProperty("variant", "warning")
        self._btn_sidebar_admin.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_sidebar_admin.setVisible(False)
        self._btn_sidebar_admin.clicked.connect(self._on_relaunch_admin)
        el.addWidget(self._btn_sidebar_admin)

        layout.addWidget(env_card)
        self._update_priv_label(None)
        return sidebar

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(58)

        row = QHBoxLayout(bar)
        row.setContentsMargins(18, 0, 18, 0)
        row.setSpacing(10)

        self._mode_badge = QLabel("● 待命中")
        self._mode_badge.setProperty("badge", "neutral")
        self._mode_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        row.addWidget(self._mode_badge, 0, Qt.AlignmentFlag.AlignVCenter)

        self._clock_lbl = QLabel("00:00:00")
        self._clock_lbl.setProperty("role", "mono")
        self._clock_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        row.addWidget(self._clock_lbl, 0, Qt.AlignmentFlag.AlignVCenter)

        start_hotkey_lbl = QLabel("F5 开始")
        start_hotkey_lbl.setProperty("role", "kbd")
        start_hotkey_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        start_hotkey_lbl.setToolTip("在游戏或助手窗口按 F5 立即启动自动刷金（其他软件中自动屏蔽防误触）")
        row.addWidget(start_hotkey_lbl, 0, Qt.AlignmentFlag.AlignVCenter)

        pause_hotkey_lbl = QLabel("F7 暂停/继续")
        pause_hotkey_lbl.setProperty("role", "kbd")
        pause_hotkey_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        pause_hotkey_lbl.setToolTip("任意界面按 F7 可随时暂停或继续自动刷金（暂停期间不计入耗时）")
        row.addWidget(pause_hotkey_lbl, 0, Qt.AlignmentFlag.AlignVCenter)

        hotkey_lbl = QLabel("F8 急停")
        hotkey_lbl.setProperty("role", "kbd")
        hotkey_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        hotkey_lbl.setToolTip("任意界面按 F8 可立即安全终止自动刷金")
        row.addWidget(hotkey_lbl, 0, Qt.AlignmentFlag.AlignVCenter)

        row.addStretch(1)

        self._top_mode_combo = QComboBox()
        self._top_mode_combo.setFixedWidth(112)
        self._top_mode_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        for key, label in (
            ("sell_first", "先清库存"),
            ("cycle", "完整循环"),
            ("sell_only", "仅变现"),
            ("buy_only", "仅采购"),
        ):
            self._top_mode_combo.addItem(label, key)
        idx = self._top_mode_combo.findData(self._settings.run_mode)
        if idx >= 0:
            self._top_mode_combo.setCurrentIndex(idx)
        self._top_mode_combo.setToolTip("选择运行策略：「先清库存」先卖掉现有投影仪再进黑市；「仅变现」只清背包不采购")
        self._top_mode_combo.currentIndexChanged.connect(self._on_top_run_mode_changed)
        row.addWidget(self._top_mode_combo, 0, Qt.AlignmentFlag.AlignVCenter)

        self._btn_inspect = QPushButton("单次识别")
        self._btn_inspect.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_inspect.setToolTip("抓取当前游戏单帧并验证所有识别锚点 (Ctrl+R)")
        self._btn_inspect.clicked.connect(self._on_inspect_clicked)
        row.addWidget(self._btn_inspect)

        self._btn_watch = QPushButton("实时监视")
        self._btn_watch.setCheckable(True)
        self._btn_watch.setProperty("toggle-accent", True)
        self._btn_watch.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_watch.setToolTip("只读窗口采集并实时绘制识别标注框，不激活游戏、不发送输入 (Ctrl+W)")
        self._btn_watch.clicked.connect(self._on_watch_clicked)
        row.addWidget(self._btn_watch)

        self._btn_pause = QPushButton("暂停 (F7)")
        self._btn_pause.setProperty("variant", "warning")
        self._btn_pause.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_pause.setMinimumWidth(116)
        self._btn_pause.setVisible(False)
        self._btn_pause.setToolTip("暂停自动刷金，暂停期间不计入刷金耗时，随时可继续 (全局热键 F7)")
        self._btn_pause.pressed.connect(self._on_pause_btn_pressed)
        self._btn_pause.clicked.connect(self._on_pause_btn_clicked)
        row.addWidget(self._btn_pause)

        self._btn_primary = QPushButton("开始刷金币 (F5)")
        self._btn_primary.setProperty("variant", "primary")
        self._btn_primary.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_primary.setMinimumWidth(148)
        self._btn_primary.setToolTip("激活游戏窗口并启动黑市购买 → 棋盘复制 → 自动出售循环 (在游戏或助手窗口按 F5 启动)")
        self._btn_primary.clicked.connect(self._on_primary_clicked)
        row.addWidget(self._btn_primary)

        return bar

    def _build_banner(self) -> QFrame:
        banner = QFrame()
        banner.setObjectName("AlertBanner")
        banner.setVisible(False)
        row = QHBoxLayout(banner)
        row.setContentsMargins(14, 9, 10, 9)
        row.setSpacing(10)

        self._banner_icon = QLabel()
        self._banner_icon.setFixedSize(16, 16)
        self._banner_icon.setStyleSheet("border: none; background: transparent;")
        row.addWidget(self._banner_icon)

        self._banner_text = QLabel("")
        self._banner_text.setWordWrap(True)
        self._banner_text.setStyleSheet("font-size: 12px; font-weight: 500; border: none; background: transparent;")
        row.addWidget(self._banner_text, 1)

        self._banner_action = QPushButton("以管理员身份重启")
        self._banner_action.setProperty("variant", "warning")
        self._banner_action.setCursor(Qt.CursorShape.PointingHandCursor)
        self._banner_action.setVisible(False)
        self._banner_action.clicked.connect(self._on_relaunch_admin)
        row.addWidget(self._banner_action)

        self._banner_dismiss = QPushButton()
        self._banner_dismiss.setProperty("variant", "ghost")
        self._banner_dismiss.setFixedSize(26, 26)
        self._banner_dismiss.setCursor(Qt.CursorShape.PointingHandCursor)
        self._banner_dismiss.clicked.connect(lambda: banner.setVisible(False))
        row.addWidget(self._banner_dismiss)
        return banner

    def _build_dashboard_page(self) -> QWidget:
        page = QWidget()
        page.setStyleSheet("background: transparent;")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # Row 1: 4 KPI stat tiles
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        self._kpi_gold = KpiCard("当前金币", hero=True)
        self._kpi_rate = KpiCard("刷金效率")
        self._kpi_purchases = KpiCard("累计购买投影仪")
        self._kpi_rounds = KpiCard("循环进度")
        for c in (self._kpi_gold, self._kpi_rate, self._kpi_purchases, self._kpi_rounds):
            kpi_row.addWidget(c, 1)
        layout.addLayout(kpi_row)

        # Row 2: Connected 4-stage pipeline stepper
        self._stepper = PhaseStepperWidget()
        layout.addWidget(self._stepper)

        # Row 3: Split workspace (Left: Live Vision + Anchors, Right: Bench + Chart + Feed)
        split = QHBoxLayout()
        split.setSpacing(12)

        # Left column: Viewport card
        vp_card = QFrame()
        vp_card.setObjectName("Card")
        vpl = QVBoxLayout(vp_card)
        vpl.setContentsMargins(15, 13, 15, 13)
        vpl.setSpacing(10)

        vp_hdr = QHBoxLayout()
        vp_hdr.setSpacing(8)
        vp_title = QLabel("实时窗口采集与识别")
        vp_title.setProperty("role", "card-title")
        vp_hdr.addWidget(vp_title)

        self._iface_chip = QLabel("未采集")
        self._iface_chip.setProperty("badge", "neutral")
        vp_hdr.addWidget(self._iface_chip)
        vp_hdr.addStretch(1)

        self._btn_overlay_toggle = QPushButton("标注框")
        self._btn_overlay_toggle.setCheckable(True)
        self._btn_overlay_toggle.setChecked(self._settings.show_overlays)
        self._btn_overlay_toggle.setProperty("chip", True)
        self._btn_overlay_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_overlay_toggle.toggled.connect(self._on_overlay_toggled)
        vp_hdr.addWidget(self._btn_overlay_toggle)

        self._btn_load_sample = QPushButton("离线示例")
        self._btn_load_sample.setProperty("chip", True)
        self._btn_load_sample.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_load_sample.setToolTip("载入本地刷新截图或内置示例，离线验证识别框")
        self._btn_load_sample.clicked.connect(self._load_local_snapshot)
        vp_hdr.addWidget(self._btn_load_sample)
        vpl.addLayout(vp_hdr)

        self._viewport = GameViewportWidget()
        self._viewport.set_show_overlays(self._settings.show_overlays)
        self._viewport.watch_requested.connect(self._on_watch_clicked)
        self._viewport.sample_requested.connect(self._load_local_snapshot)
        vpl.addWidget(self._viewport, 1)

        # Clean 2x3 Anchor Diagnostic Micro-Grid
        diag = QFrame()
        diag.setObjectName("InsetPanel")
        dg = QGridLayout(diag)
        dg.setContentsMargins(12, 9, 12, 9)
        dg.setHorizontalSpacing(14)
        dg.setVerticalSpacing(6)

        self._diag_dots: dict[str, QLabel] = {}
        self._diag_labels: dict[str, QLabel] = {}
        diag_fields = [
            ("offer", "完美投影仪"),
            ("refresh", "刷新按钮"),
            ("target", "复制目标"),
            ("market", "黑市入口"),
            ("projector", "背包投影仪"),
            ("gold", "金币 OCR"),
        ]
        for idx, (key, title_txt) in enumerate(diag_fields):
            r = idx // 3
            c = idx % 3
            cell = QHBoxLayout()
            cell.setContentsMargins(0, 0, 0, 0)
            cell.setSpacing(6)

            dot = QLabel()
            dot.setFixedSize(6, 6)
            k_lbl = QLabel(title_txt)
            k_lbl.setProperty("role", "muted")
            v_lbl = QLabel("—")
            v_lbl.setProperty("role", "mono")
            v_lbl.setStyleSheet("font-size: 11px; border: none; background: transparent;")
            cell.addWidget(dot)
            cell.addWidget(k_lbl)
            cell.addStretch(1)
            cell.addWidget(v_lbl)
            dg.addLayout(cell, r, c)

            self._diag_dots[key] = dot
            self._diag_labels[key] = v_lbl
            self._diag_state[key] = (False, "—")
        dg.setColumnStretch(0, 1)
        dg.setColumnStretch(1, 1)
        dg.setColumnStretch(2, 1)
        vpl.addWidget(diag)

        split.addWidget(vp_card, 57)

        # Right column: Bench + Chart + Compact Recent Activity
        right_col = QVBoxLayout()
        right_col.setSpacing(12)

        self._bench = ReserveBenchWidget()
        right_col.addWidget(self._bench)

        self._chart = EfficiencyChartWidget()
        self._chart.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        right_col.addWidget(self._chart, 1)

        feed_card = QFrame()
        feed_card.setObjectName("Card")
        fl = QVBoxLayout(feed_card)
        fl.setContentsMargins(15, 11, 15, 11)
        fl.setSpacing(6)

        fh = QHBoxLayout()
        ft = QLabel("最新动态")
        ft.setProperty("role", "card-title")
        fh.addWidget(ft)
        fh.addStretch(1)
        self._btn_all_logs = QPushButton("完整日志")
        self._btn_all_logs.setProperty("variant", "ghost")
        self._btn_all_logs.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self._btn_all_logs.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_all_logs.clicked.connect(lambda: self._switch_page(1))
        fh.addWidget(self._btn_all_logs)
        fl.addLayout(fh)

        self._feed_lbl = QLabel("暂无运行事件")
        self._feed_lbl.setTextFormat(Qt.TextFormat.RichText)
        self._feed_lbl.setWordWrap(False)
        self._feed_lbl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._feed_lbl.setMinimumHeight(86)
        self._feed_lbl.setProperty("role", "secondary")
        self._feed_lbl.setStyleSheet(
            "font-family: 'Cascadia Mono', Consolas, 'Microsoft YaHei UI', monospace; "
            "font-size: 11px; line-height: 1.55; border: none; background: transparent;"
        )
        fl.addWidget(self._feed_lbl)
        right_col.addWidget(feed_card)

        split.addLayout(right_col, 43)
        layout.addLayout(split, 1)
        return page

    # ── Signal Wiring ────────────────────────────────────────────────────────────

    def _connect_controller(self) -> None:
        c = self._controller
        c.mode_changed.connect(self._on_mode_changed)
        c.window_status_changed.connect(self._on_window_status)
        c.phase_changed.connect(self._on_phase_changed)
        c.stats_updated.connect(self._on_stats_updated)
        c.telemetry_added.connect(self._on_telemetry_added)
        c.board_updated.connect(self._on_board_updated)
        c.frame_ready.connect(self._on_frame_ready)
        c.log_received.connect(self._on_log_received)
        c.run_finished.connect(self._on_run_finished)
        c.history_loaded.connect(self._history_page.set_sessions)
        c.metrics_updated.connect(self._on_metrics_updated)
        c.start_hotkey_pressed.connect(self._on_global_start_hotkey)

    def _setup_shortcuts(self) -> None:
        # F5 is handled globally via FarmController._hotkey_timer (GlobalHotkeyLatch) so it works
        # both when the game is focused and when this window is focused without double-firing.
        QShortcut(QKeySequence("Ctrl+W"), self, activated=self._toggle_watch_shortcut)
        QShortcut(QKeySequence("Ctrl+R"), self, activated=self._on_inspect_clicked)
        QShortcut(QKeySequence("Ctrl+Shift+T"), self, activated=self._toggle_light_dark)

    # ── Navigation & Banner Helpers ──────────────────────────────────────────────

    def _switch_page(self, index: int) -> None:
        prev = self._active_page
        if index == prev:
            return
        self._active_page = index
        self._controller.set_dashboard_visible(index == 0)

        # Flush any deferred updates for the target page BEFORE revealing it to avoid double-repaints.
        if index == 0:
            self._flush_dashboard_pending()
        elif index == 1:
            self._log_panel.flush_pending()
        elif index == 2:
            self._history_page.ensure_rendered()
        self._pages.setCurrentIndex(index)

        pal = THEME.palette
        targets = range(len(self._nav_buttons)) if prev < 0 else (prev, index)
        for i in targets:
            if 0 <= i < len(self._nav_buttons):
                active = i == index
                btn = self._nav_buttons[i]
                btn.setProperty("active", active)
                _repolish(btn)
                btn.setIcon(make_icon(self._nav_icon_names[i], pal.accent_text if active else pal.text_secondary, 16))

        if index == 2:
            self._controller.load_history_async(force=False)
        elif index == 3:
            self._controller.load_metrics_store_async(force=False)

    def _flush_dashboard_pending(self) -> None:
        if self._pending_phase is not None:
            phase, detail = self._pending_phase
            self._pending_phase = None
            self._stepper.set_phase(phase, detail)
        if self._pending_stats_snap is not None:
            snap = self._pending_stats_snap
            self._pending_stats_snap = None
            self._apply_dashboard_stats(snap)
        if self._pending_board_state is not None:
            slots, projector_qty, reserve_full = self._pending_board_state
            self._pending_board_state = None
            self._bench.update_state(slots, projector_qty, reserve_full)
        if self._pending_frame_packet is not None:
            pkt = self._pending_frame_packet
            self._pending_frame_packet = None
            self._apply_frame_packet(pkt)
        self._chart.flush_pending()
        if self._feed_dirty:
            self._flush_recent_feed()

    def _show_banner(self, text: str, *, tone: str = "warning", show_admin_btn: bool = False) -> None:
        pal = THEME.palette
        self._banner.setObjectName("ErrorBanner" if tone == "error" else "AlertBanner")
        _repolish(self._banner)
        self._banner_icon.setPixmap(render_pixmap("alert", pal.error_text if tone == "error" else pal.warning_text, 16))
        self._banner_text.setText(text)
        self._banner_action.setVisible(show_admin_btn)
        self._banner.setVisible(True)

    # ── Actions ──────────────────────────────────────────────────────────────────

    def _toggle_watch_shortcut(self) -> None:
        if self._btn_watch.isEnabled():
            self._btn_watch.toggle()
            self._on_watch_clicked()

    def _on_watch_clicked(self) -> None:
        if self._controller.mode == "watching":
            self._controller.stop_watch()
        else:
            self._controller.start_watch(fps=self._settings.watch_fps)

    def _on_inspect_clicked(self) -> None:
        if self._controller.mode in ("farming", "paused", "busy"):
            return
        self._banner.setVisible(False)
        self._controller.inspect_once()

    def _on_global_start_hotkey(self) -> None:
        if self._controller.mode in ("idle", "watching"):
            self._on_primary_clicked()

    def _on_primary_clicked(self) -> None:
        if self._controller.mode in ("farming", "paused"):
            self._on_stop_clicked()
            return
        if self._controller.mode == "busy":
            return

        self._settings_page.flush_save()
        status = self._controller.poll_window_status()
        if status is not None and status.elevation_mismatch:
            self._show_banner(
                "检测到《崩坏：星穹铁道》正在以管理员权限运行，但当前界面为普通权限。Windows 会拦截模拟点击，请先以管理员身份重启本程序。",
                tone="warning",
                show_admin_btn=True,
            )
            return

        self._banner.setVisible(False)
        self._switch_page(0)
        self._reset_run_dashboard()
        self._active_run_seconds = 0.0
        self._active_segment_start = monotonic()
        self._clock_lbl.setText("00:00:00")
        if self._settings.show_hud_on_run:
            self._hud.show()
            self._hud_switch.setChecked(True)
        self._controller.start_farm(self._settings.to_farm_config())

    def _reset_run_dashboard(self) -> None:
        self._pending_stats_snap = None
        self._pending_board_state = None
        self._pending_phase = None
        self._pending_frame_packet = None
        self._chart.clear()
        self._bench.reset()
        self._hud.reset_stats()
        self._kpi_gold.set_data("—", "正在连接游戏并读取余额")
        self._kpi_rate.set_data("—", "开始采购或变现后自动计算全周期速率")
        self._kpi_purchases.set_title("累计购买投影仪")
        self._kpi_purchases.set_data("0 次", "准备就绪")
        self._kpi_rounds.set_data("第 0 轮", "等待开始")

    def _on_pause_btn_pressed(self) -> None:
        # Capture user intent before focus activation can trigger auto-pause on mouse down.
        self._pause_btn_intent = "resume" if self._controller.mode == "paused" else "pause"

    def _on_pause_btn_clicked(self) -> None:
        intent = self._pause_btn_intent
        self._pause_btn_intent = None
        if intent == "resume":
            self._controller.resume()
        elif intent == "pause":
            self._controller.pause("点击暂停按钮")
        elif self._controller.mode == "paused":
            self._controller.resume()
        elif self._controller.mode == "farming":
            self._controller.pause("点击暂停按钮")

    def _on_hud_pause_clicked(self) -> None:
        self._controller.pause("悬浮条暂停")

    def _on_resume_clicked(self) -> None:
        self._controller.resume()

    def _on_stop_clicked(self) -> None:
        self._controller.stop()

    def _on_capture_refresh(self) -> None:
        if self._controller.mode in ("farming", "paused", "busy"):
            return
        self._settings_page.flush_save()
        self._switch_page(0)
        self._controller.capture_refresh_once(self._settings.to_farm_config())

    def _on_bg_probe(self) -> None:
        if self._controller.mode in ("farming", "paused", "busy"):
            return
        self._switch_page(1)
        self._controller.run_background_probe()

    def _on_relaunch_admin(self) -> None:
        if self._controller.mode in ("farming", "paused"):
            self._controller.stop()
        if relaunch_as_admin(GUI_SCRIPT):
            self.close()
        else:
            QMessageBox.warning(self, "提权取消或失败", "未能以管理员身份重启程序（可能取消了 UAC 授权提示）。")

    def _on_hud_toggled(self, checked: bool) -> None:
        if checked:
            self._hud.show()
        else:
            self._hud.hide()

    def _on_hud_position_changed(self, x: int, y: int) -> None:
        self._settings.hud_x = x
        self._settings.hud_y = y
        self._settings.save(self._settings_path)

    def _on_log_level_changed(self, level: str) -> None:
        self._settings.log_min_level = level
        self._settings.save(self._settings_path)
        buffered = self._controller.set_ui_debug_enabled(level == "DEBUG")
        if buffered:
            self._log_panel.inject_buffered_debug(buffered)

    def _on_top_run_mode_changed(self, index: int) -> None:
        mode = self._top_mode_combo.itemData(index)
        if not mode:
            return
        self._settings.run_mode = str(mode)
        self._settings.save(self._settings_path)
        self._settings_page.sync_run_mode(str(mode))

    def _on_metrics_updated(self, store) -> None:
        self._settings_page.update_metrics_store(store)
        k = self._settings.projectors_per_purchase or store.baseline.projectors_per_purchase
        self._history_page.set_projectors_per_purchase(k)

    def _restore_main_window(self) -> None:
        if self._controller.mode == "farming":
            self._controller.pause("切换至主窗口")
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _on_overlay_toggled(self, checked: bool) -> None:
        self._viewport.set_show_overlays(checked)
        self._settings.show_overlays = checked
        self._settings.save(self._settings_path)
        pal = THEME.palette
        self._btn_overlay_toggle.setIcon(make_icon("layers", pal.accent_text if checked else pal.text_secondary, 13))

    def _on_settings_changed(self, settings: UiSettings) -> None:
        self._settings = settings
        self._viewport.set_show_overlays(settings.show_overlays)
        self._btn_overlay_toggle.setChecked(settings.show_overlays)
        self._hud.set_opacity_percent(settings.hud_opacity)
        idx = self._top_mode_combo.findData(settings.run_mode)
        if idx >= 0:
            self._top_mode_combo.blockSignals(True)
            self._top_mode_combo.setCurrentIndex(idx)
            self._top_mode_combo.blockSignals(False)
        self._controller.set_file_log_debug(settings.file_log_debug)
        if settings.projectors_per_purchase > 0:
            self._history_page.set_projectors_per_purchase(settings.projectors_per_purchase)

    def _load_local_snapshot(self) -> None:
        snapshots = (DATA_DIR / "refresh-after.png", APP_DIR / "samples" / "refresh-current.png")
        candidates = [path for path in snapshots if path.exists()]
        if not candidates:
            self._show_banner("暂未找到本地刷新截图或内置示例。", tone="warning")
            return
        path = candidates[self._sample_cursor % len(candidates)]
        self._sample_cursor += 1
        data = path.read_bytes()
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if arr is not None:
            overlay = inspect_frame(arr)
            qimg, sw, sh = _bgr_to_qimage(arr)
            self._on_frame_ready(FramePacket(qimg, sw, sh, overlay, f"离线:{path.name}"))

    # ── Controller Signal Handlers ───────────────────────────────────────────────

    def _set_badge(self, lbl: QLabel, text: str, tone: str) -> None:
        lbl.setText(text)
        if lbl.property("badge") != tone:
            lbl.setProperty("badge", tone)
            _repolish(lbl)

    def _on_mode_changed(self, mode: str) -> None:
        is_farming = mode == "farming"
        is_paused = mode == "paused"
        is_active_run = is_farming or is_paused
        is_watching = mode == "watching"
        is_busy = mode == "busy"
        pal = THEME.palette

        self._btn_watch.setEnabled(not is_active_run and not is_busy)
        self._btn_watch.setChecked(is_watching)
        self._btn_watch.setText("停止监视" if is_watching else "实时监视")
        self._btn_watch.setIcon(make_icon("eye", pal.accent_text if is_watching else pal.text_primary, 15))
        self._btn_inspect.setEnabled(not is_active_run and not is_busy)
        self._top_mode_combo.setEnabled(not is_active_run and not is_busy)
        self._settings_page.set_busy(is_active_run or is_busy)
        self._hud.set_run_state(mode)

        if is_farming:
            if self._active_segment_start is None:
                self._active_segment_start = monotonic()
            self._btn_pause.setVisible(True)
            self._btn_pause.setEnabled(True)
            self._btn_pause.setText("暂停 (F7)")
            self._btn_pause.setProperty("variant", "warning")
            self._btn_pause.setToolTip("暂停自动刷金，暂停期间不计入刷金耗时，随时可继续 (全局热键 F7)")
            self._btn_pause.setIcon(make_icon("pause", pal.warning_text, 14))
            _repolish(self._btn_pause)

            self._btn_primary.setText("停止运行 (F8)")
            self._btn_primary.setProperty("variant", "danger")
            self._btn_primary.setEnabled(True)
            self._btn_primary.setIcon(make_icon("stop", "#FFFFFF", 14))
            self._set_badge(self._mode_badge, "● 自动运行中", "good")
        elif is_paused:
            if self._active_segment_start is not None:
                self._active_run_seconds += max(0.0, monotonic() - self._active_segment_start)
                self._active_segment_start = None
                self._clock_lbl.setText(_fmt_clock(self._active_run_seconds))
            self._btn_pause.setVisible(True)
            self._btn_pause.setEnabled(True)
            self._btn_pause.setText("继续运行 (F7)")
            self._btn_pause.setProperty("variant", "primary")
            self._btn_pause.setToolTip("自动恢复并激活游戏窗口到前台，继续刷金 (全局热键 F7)")
            self._btn_pause.setIcon(make_icon("play", pal.text_on_accent, 14))
            _repolish(self._btn_pause)

            self._btn_primary.setText("停止运行 (F8)")
            self._btn_primary.setProperty("variant", "danger")
            self._btn_primary.setEnabled(True)
            self._btn_primary.setIcon(make_icon("stop", "#FFFFFF", 14))
            self._set_badge(self._mode_badge, "● 已暂停", "warning")
        else:
            if self._active_segment_start is not None:
                self._active_run_seconds += max(0.0, monotonic() - self._active_segment_start)
                self._active_segment_start = None
                self._clock_lbl.setText(_fmt_clock(self._active_run_seconds))
            self._btn_pause.setVisible(False)
            self._btn_primary.setText("开始刷金币 (F5)")
            self._btn_primary.setProperty("variant", "primary")
            self._btn_primary.setEnabled(not is_busy)
            self._btn_primary.setIcon(make_icon("play", pal.text_on_accent, 14))
            if is_watching:
                self._set_badge(self._mode_badge, "● 实时监视中", "accent")
            elif is_busy:
                self._set_badge(self._mode_badge, "● 执行任务中", "warning")
            else:
                self._set_badge(self._mode_badge, "● 待命中", "neutral")

        _repolish(self._btn_primary)

    def _update_window_dot(self, status: WindowStatus | None, *, force: bool = False) -> None:
        pal = THEME.palette
        if status is None:
            c = pal.text_muted
        elif status.minimized:
            c = pal.warning
        else:
            c = pal.good_text
        if force or c != self._last_win_dot_color:
            self._last_win_dot_color = c
            self._win_dot.setStyleSheet(f"background-color: {c}; border-radius: 4px; border: none;")

    def _update_priv_label(self, status: WindowStatus | None, *, force: bool = False) -> None:
        pal = THEME.palette
        elevated = self._controller.self_elevated
        mismatch = bool(status is not None and status.elevation_mismatch)
        key = (elevated, mismatch)
        if not force and key == self._last_priv_key:
            return
        self._last_priv_key = key
        if elevated is True:
            self._priv_icon.setPixmap(render_pixmap("shield", pal.good_text, 14))
            self._priv_lbl.setText("管理员权限（可控制提权游戏）")
            self._priv_lbl.setStyleSheet(f"color: {pal.good_text}; font-size: 11px; font-weight: 600; border: none; background: transparent;")
            self._btn_sidebar_admin.setVisible(False)
        elif mismatch:
            self._priv_icon.setPixmap(render_pixmap("shield_alert", pal.warning_text, 14))
            self._priv_lbl.setText("权限不足：游戏为管理员权限")
            self._priv_lbl.setStyleSheet(f"color: {pal.warning_text}; font-size: 11px; font-weight: 600; border: none; background: transparent;")
            self._btn_sidebar_admin.setVisible(True)
        else:
            self._priv_icon.setPixmap(render_pixmap("shield", pal.text_muted, 14))
            self._priv_lbl.setText("普通权限（画面识别正常）")
            self._priv_lbl.setStyleSheet(f"color: {pal.text_secondary}; font-size: 11px; border: none; background: transparent;")
            self._btn_sidebar_admin.setVisible(True)

    def _on_window_status(self, status: WindowStatus | None) -> None:
        self._last_window_status = status
        self._update_priv_label(status)
        self._update_window_dot(status)
        if status is None:
            self._win_title.setText("未检测到游戏")
            self._win_detail.setText("请打开《崩坏：星穹铁道》并停在黑市或 Lv.11 棋盘")
            return

        self._win_title.setText(status.title)
        if status.minimized:
            self._win_detail.setText("窗口已最小化 · 启动时自动恢复")
        else:
            fg = "前台" if status.foreground else "后台可采集"
            elev = " · 管理员" if status.game_elevated else ""
            self._win_detail.setText(f"{status.width} × {status.height} · {fg}{elev}")

    def _on_phase_changed(self, phase: str, detail: str) -> None:
        self._hud.update_phase(phase)
        if self._active_page != 0:
            self._pending_phase = (phase, detail)
            return
        self._pending_phase = None
        self._stepper.set_phase(phase, detail)

    def _on_stats_updated(self, snap: StatsSnapshot) -> None:
        self._hud.update_stats(snap)
        # Keep top-bar elapsed clock anchored to FarmStats.elapsed to prevent wall-clock drift.
        if snap.elapsed > 0:
            self._active_run_seconds = snap.elapsed
            if self._controller.mode == "farming":
                self._active_segment_start = monotonic()
            else:
                self._active_segment_start = None
            self._clock_lbl.setText(_fmt_clock(snap.elapsed))

        if self._active_page != 0:
            self._pending_stats_snap = snap
            return
        self._pending_stats_snap = None
        self._apply_dashboard_stats(snap)

    def _apply_dashboard_stats(self, snap: StatsSnapshot) -> None:
        # Card 1: Current gold balance
        if snap.current_gold is not None:
            delta_txt = None
            delta_tone = "neutral"
            if snap.gold_change is not None and snap.gold_change != 0:
                delta_txt = f"{snap.gold_change:+,}"
                delta_tone = "good" if snap.gold_change > 0 else "neutral"
            sub = f"起始 {snap.initial_gold:,} 金" if snap.initial_gold is not None else "已确认余额"
            if snap.phase_name == "selling" and snap.round_sell_gold_gain > 0:
                sub += f" · 本阶段 +{snap.round_sell_gold_gain:,}"
            elif snap.net_profit is not None:
                sub += f" · 净收益 {snap.net_profit:+,}"
            self._kpi_gold.set_data(f"{snap.current_gold:,}", sub, delta=delta_txt, delta_tone=delta_tone)
        else:
            self._kpi_gold.set_data("—", "等待首次确认黑市余额")

        # Card 2: Unified full-cycle combined net gold rate
        if snap.combined_rate_per_min is not None:
            r = snap.combined_rate_per_min
            tone = "accent" if snap.rate_source == "buy_est" else ("good" if r >= 0 else "error")
            sub = f"{r * 60:+,.0f} 金/h"
            if snap.rate_source == "buy_est" and snap.effective_sec_per_proj_sell is not None:
                sub += f" · 含卖约 {snap.effective_sec_per_proj_sell:.2f}s/个"
            if snap.rate_source == "settled":
                if snap.obs_gold_per_projector is not None:
                    sub += f" · 实测 {snap.obs_gold_per_projector:.2f}金/个"
            elif snap.effective_gold_per_projector is not None:
                sub += f" · {snap.effective_gold_per_projector:.2f}金/个"
            if snap.rate_source == "sell_live" and snap.round_buy_seconds_eq > 0:
                sub += f" · 计入买时 {format_eta(snap.round_buy_seconds_eq)}"
            self._kpi_rate.set_data(
                f"{r:+.1f} /min",
                sub,
                delta=snap.rate_source_label,
                delta_tone=tone,
            )
        elif snap.rate_source == "warmup":
            if snap.phase_name == "buying":
                sub = (
                    "等待当前流程的变现实测"
                    if snap.effective_sec_per_proj_sell is None
                    else "满 3 次购买且 ≥10s 后稳定估算（含卖耗时）"
                )
            else:
                sub = "等待批末清零，采集耗时与产出"
            self._kpi_rate.set_data("采样中", sub, delta="预热", delta_tone="neutral")
        else:
            self._kpi_rate.set_data("—", "开始采购或变现后自动计算全周期速率")

        # Card 3: Projectors bought / consumed & sell ETA
        if snap.phase_name == "selling" and snap.round_start_projectors is not None:
            rem = snap.round_remaining_projectors or 0
            eta_part = f" · 卖完约 {format_eta(snap.sell_eta_sec)}" if snap.sell_eta_sec is not None else ""
            self._kpi_purchases.set_title("棋盘消耗投影仪")
            self._kpi_purchases.set_data(
                f"已用 {snap.round_projectors_used:,}",
                f"剩 {rem:,} 个{eta_part} · 买 {snap.purchases:,} 次",
                delta=f"剩 {rem:,}" if rem > 0 else "已清空",
                delta_tone="accent" if rem > 0 else "good",
            )
        elif snap.purchases > 0:
            self._kpi_purchases.set_title("累计购买投影仪")
            total_got = snap.purchases * snap.projectors_per_purchase
            sub = f"预估净 {snap.estimated_yield:+,} 金 · " if snap.estimated_yield is not None else ""
            if snap.est_sell_all_sec is not None:
                sub += f"预计卖约 {format_eta(snap.est_sell_all_sec)}"
            else:
                sub += f"刷新 {snap.refreshes:,} 次"
            self._kpi_purchases.set_data(
                f"{snap.purchases:,} 次",
                sub,
                delta=f"+{total_got:,} 个",
                delta_tone="accent",
            )
        else:
            self._kpi_purchases.set_title("累计购买投影仪")
            self._kpi_purchases.set_data(
                f"{snap.purchases:,} 次",
                f"刷新 {snap.refreshes:,} 次 · 每次 +{snap.projectors_per_purchase} 个投影仪",
            )

        # Card 4: Cycle progress + current stage speed & ETA badge
        eta_badge = None
        eta_tone = "neutral"
        if snap.phase_name == "selling" and snap.sell_eta_sec is not None:
            eta_badge = f"卖余 {format_eta(snap.sell_eta_sec)}"
            eta_tone = "accent"
        elif snap.phase_name == "buying" and snap.buy_eta_sec is not None:
            eta_badge = f"买余 {format_eta(snap.buy_eta_sec)}"
            eta_tone = "neutral"

        stage_txt = snap.current_stage_rate_text
        if stage_txt:
            sub_round = f"{stage_txt} · 复制 {snap.copies} / 卖 {snap.sales}"
        else:
            sub_round = f"复制 {snap.copies} · 出售 {snap.sales} · 刷新 {snap.refreshes}"
        self._kpi_rounds.set_data(
            f"第 {snap.rounds} 轮",
            sub_round,
            delta=eta_badge,
            delta_tone=eta_tone,
        )

    def _on_telemetry_added(self, point: TelemetryPoint) -> None:
        self._chart.add_point(point)

    def _on_board_updated(self, slots, projector_qty, reserve_full: bool) -> None:
        if self._active_page != 0:
            self._pending_board_state = (slots, projector_qty, reserve_full)
            return
        self._pending_board_state = None
        self._bench.update_state(slots, projector_qty, reserve_full)

    def _refresh_diag_dots(self, *, force: bool = False) -> None:
        pal = THEME.palette
        for key, dot in self._diag_dots.items():
            state = self._diag_state.get(key, (False, "—"))
            prev = self._last_diag_rendered.get(key)
            if not force and prev == state:
                continue
            detected, txt = state
            prev_detected = prev[0] if prev is not None else None
            self._last_diag_rendered[key] = state
            lbl = self._diag_labels[key]
            lbl.setText(txt)
            if force or prev_detected != detected:
                c = pal.good_text if detected else pal.border_strong
                dot.setStyleSheet(f"background-color: {c}; border-radius: 3px; border: none;")
                lbl.setStyleSheet(
                    f"color: {pal.text_primary if detected else pal.text_muted}; "
                    f"font-family: 'Cascadia Mono', Consolas, monospace; font-size: 11px; border: none; background: transparent;"
                )

    def _on_frame_ready(self, packet: FramePacket) -> None:
        if self._active_page != 0:
            self._pending_frame_packet = packet
            return
        self._apply_frame_packet(packet)

    def _apply_frame_packet(self, packet: FramePacket) -> None:
        self._viewport.set_frame(packet)
        ov = packet.overlay
        iface_map = {"shop": "黑市商店", "board": "Lv.11 棋盘", "unknown": "未识别界面"}
        self._set_badge(
            self._iface_chip,
            iface_map.get(ov.interface, ov.interface),
            "good" if ov.interface in ("shop", "board") else "neutral",
        )

        proj_txt = "—"
        if ov.projector is not None:
            qty = f"×{ov.projector_qty}" if ov.projector_qty is not None else "×?"
            proj_txt = f"{_fmt_pt(ov.projector.center)} {qty}"

        self._diag_state = {
            "offer": (ov.offer is not None, _fmt_pt(ov.offer)),
            "refresh": (ov.refresh is not None, _fmt_pt(ov.refresh)),
            "target": (ov.target is not None, _fmt_pt(ov.target)),
            "market": (ov.market_entry is not None, _fmt_pt(ov.market_entry)),
            "projector": (ov.projector is not None, proj_txt),
            "gold": (ov.gold is not None, f"{ov.gold:,}" if ov.gold is not None else "—"),
        }
        self._refresh_diag_dots()

        if ov.interface == "board":
            self._bench.update_state(ov.slots, ov.projector_qty, ov.reserve_full)
        if self._controller.mode not in ("farming", "paused") and ov.gold is not None:
            self._kpi_gold.set_data(f"{ov.gold:,}", f"最新画面识别（{packet.captured_at}）")

    def _render_recent_feed(self) -> None:
        pal = THEME.palette
        if not self._recent_events:
            self._feed_lbl.setText(f'<span style="color:{pal.text_muted};">暂无运行事件</span>')
            return
        dot_map = {
            "INFO": pal.accent,
            "WARNING": pal.warning_text,
            "ERROR": pal.error_text,
            "CRITICAL": pal.error_text,
        }
        txt_map = {
            "INFO": pal.log_info,
            "WARNING": pal.log_warning,
            "ERROR": pal.log_error,
            "CRITICAL": pal.log_error,
        }
        lines = []
        for t, lvl, msg in self._recent_events:
            short = msg if len(msg) <= 32 else msg[:31] + "…"
            dc = dot_map.get(lvl, pal.text_muted)
            tc = txt_map.get(lvl, pal.text_secondary)
            lines.append(
                f'<span style="color:{dc};">●</span> '
                f'<span style="color:{pal.log_ts};">{escape(t)}</span> '
                f'<span style="color:{tc};">{escape(short)}</span>'
            )
        self._feed_lbl.setText("<br>".join(lines))

    def _flush_recent_feed(self) -> None:
        if self._feed_timer.isActive():
            self._feed_timer.stop()
        self._feed_dirty = False
        self._render_recent_feed()

    def _on_log_received(self, ts: str, level: str, message: str) -> None:
        self._log_panel.append_log(ts, level, message)
        if level in ("INFO", "WARNING", "ERROR", "CRITICAL"):
            self._recent_events.append((ts[:8], level, message))
            self._feed_dirty = True
            if self._active_page == 0 and not self._feed_timer.isActive():
                self._feed_timer.start()

    def _on_run_finished(self, ok: bool, message: str) -> None:
        if not ok:
            needs_admin = "管理员权限" in message
            self._show_banner(message, tone="warning" if needs_admin else "error", show_admin_btn=needs_admin)
        self._controller.load_history_async()

    def _tick_clock(self) -> None:
        if self._active_segment_start is not None and self._controller.mode == "farming":
            elapsed = self._active_run_seconds + max(0.0, monotonic() - self._active_segment_start)
            self._clock_lbl.setText(_fmt_clock(elapsed))
