"""Focus-safe always-on-top compact floating HUD capsule supporting live Dark & Light themes."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from metrics import format_eta
from ui.controller import StatsSnapshot
from ui.icons import make_icon, render_pixmap
from ui.theme import THEME, Palette, make_noactivate_topmost


class FloatingHudWindow(QWidget):
    """Non-activating topmost pill HUD so clicking or dragging never steals focus from the game."""

    pause_requested = Signal()
    resume_requested = Signal()
    stop_requested = Signal()
    restore_requested = Signal()
    position_changed = Signal(int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._drag_offset: QPoint | None = None
        self._run_state = "idle"  # "idle" | "farming" | "paused"

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._shell = QFrame()
        self._shell.setObjectName("HudShell")
        outer.addWidget(self._shell)

        row = QHBoxLayout(self._shell)
        row.setContentsMargins(10, 7, 10, 7)
        row.setSpacing(9)

        # Drag handle grip affordance
        self._grip = QLabel()
        self._grip.setFixedSize(14, 14)
        self._grip.setCursor(Qt.CursorShape.SizeAllCursor)
        self._grip.setToolTip("按住拖动悬浮条")
        row.addWidget(self._grip)

        self._dot = QLabel()
        self._dot.setFixedSize(8, 8)
        row.addWidget(self._dot)

        self._phase = QLabel("待命中")
        row.addWidget(self._phase)

        self._div1 = QFrame()
        self._div1.setFixedSize(1, 14)
        row.addWidget(self._div1)

        self._metrics = QLabel("金币 —  ·  速率 —  ·  已购 0")
        row.addWidget(self._metrics)

        self._div2 = QFrame()
        self._div2.setFixedSize(1, 14)
        row.addWidget(self._div2)

        self._pause_btn = QPushButton("暂停 F7")
        self._pause_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._pause_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pause_btn.setEnabled(False)
        self._pause_btn.clicked.connect(self._on_pause_btn_clicked)
        row.addWidget(self._pause_btn)

        self._stop_btn = QPushButton("停止 F8")
        self._stop_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self.stop_requested.emit)
        row.addWidget(self._stop_btn)

        self._restore_btn = QPushButton("主窗口")
        self._restore_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._restore_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._restore_btn.clicked.connect(self.restore_requested.emit)
        row.addWidget(self._restore_btn)

        self._apply_theme(THEME.palette)
        THEME.theme_changed.connect(self._apply_theme)

        self.set_opacity_percent(82)
        self.restore_position(-1, -1)

    def restore_position(self, x: int | None, y: int | None) -> None:
        """Restore saved HUD position clamped to visible screens (including negative multi-monitor coords)."""
        self.adjustSize()
        screens = QApplication.screens()
        has_saved = x is not None and y is not None and not (x == -1 and y == -1)
        if has_saved and screens:
            assert x is not None and y is not None
            for scr in screens:
                geo = scr.availableGeometry()
                if geo.contains(x + 20, y + 10):
                    cx = max(geo.left() + 8, min(geo.right() - max(200, self.width()) - 8, x))
                    cy = max(geo.top() + 8, min(geo.bottom() - max(40, self.height()) - 8, y))
                    self.move(cx, cy)
                    return
        primary = QApplication.primaryScreen()
        if primary is not None:
            geo = primary.availableGeometry()
            default_x = geo.left() + max(16, (geo.width() - max(460, self.width())) // 2)
            self.move(default_x, geo.top() + 14)
        else:
            self.move(320, 14)

    def reset_stats(self) -> None:
        self._phase.setText("识别界面")
        self._metrics.setText("金币 —  ·  速率 —  ·  已购 0")
        self.adjustSize()

    def _on_pause_btn_clicked(self) -> None:
        if self._run_state == "paused":
            self.resume_requested.emit()
        elif self._run_state == "farming":
            self.pause_requested.emit()

    def _apply_theme(self, pal: Palette) -> None:
        is_farming = self._run_state == "farming"
        is_paused = self._run_state == "paused"
        is_active = is_farming or is_paused

        self._shell.setStyleSheet(
            f"QFrame#HudShell {{"
            f"  background-color: {pal.hud_bg};"
            f"  border: 1px solid {pal.warning_border if is_paused else pal.hud_border};"
            f"  border-radius: 12px;"
            f"}}"
        )
        self._grip.setPixmap(render_pixmap("grip", pal.text_muted, 14))
        self._grip.setStyleSheet("border: none; background: transparent;")
        dot_c = pal.warning_text if is_paused else (pal.good_text if is_farming else pal.text_muted)
        self._dot.setStyleSheet(f"background-color: {dot_c}; border-radius: 4px; border: none;")
        phase_c = pal.warning_text if is_paused else pal.accent_text
        self._phase.setStyleSheet(
            f"color: {phase_c}; font-size: 12px; font-weight: 700; border: none; background: transparent;"
        )
        self._metrics.setStyleSheet(
            f"color: {pal.text_primary}; font-family: 'Cascadia Mono', Consolas, 'Microsoft YaHei UI', monospace; "
            f"font-size: 12px; font-weight: 500; border: none; background: transparent;"
        )
        for d in (self._div1, self._div2):
            d.setStyleSheet(f"background-color: {pal.hud_divider}; border: none;")

        dis_bg = "#252834" if pal.is_dark else "#ECEEF4"
        dis_bd = "#313646" if pal.is_dark else "#DCE0EA"
        dis_fg = "#656D84" if pal.is_dark else "#9AA2B8"

        if is_paused:
            self._pause_btn.setText("继续 F7")
            self._pause_btn.setIcon(make_icon("play", pal.text_on_accent, 11))
            self._pause_btn.setStyleSheet(
                f"QPushButton {{ background: {pal.accent}; border: 1px solid {pal.accent_strong}; color: {pal.text_on_accent}; "
                f"border-radius: 7px; padding: 4px 10px; font-size: 11px; font-weight: 700; }}"
                f"QPushButton:hover {{ background: {pal.accent_strong}; }}"
            )
        else:
            self._pause_btn.setText("暂停 F7")
            self._pause_btn.setIcon(make_icon("pause", pal.warning_text if is_farming else dis_fg, 11))
            self._pause_btn.setStyleSheet(
                f"QPushButton {{ background: {pal.warning_surface}; border: 1px solid {pal.warning_border}; color: {pal.warning_text}; "
                f"border-radius: 7px; padding: 4px 10px; font-size: 11px; font-weight: 700; }}"
                f"QPushButton:hover {{ background: {pal.accent_surface_hover}; }}"
                f"QPushButton:disabled {{ background: {dis_bg}; border-color: {dis_bd}; color: {dis_fg}; }}"
            )
        self._pause_btn.setIconSize(QSize(11, 11))

        self._stop_btn.setIcon(make_icon("stop", "#FFFFFF" if is_active else dis_fg, 11))
        self._stop_btn.setIconSize(QSize(11, 11))
        self._stop_btn.setStyleSheet(
            f"QPushButton {{ background: {pal.error}; border: 1px solid {pal.error_hover}; color: #FFFFFF; "
            f"border-radius: 7px; padding: 4px 10px; font-size: 11px; font-weight: 700; }}"
            f"QPushButton:hover {{ background: {pal.error_hover}; }}"
            f"QPushButton:disabled {{ background: {dis_bg}; border-color: {dis_bd}; color: {dis_fg}; }}"
        )
        self._restore_btn.setIcon(make_icon("restore", pal.text_secondary, 12))
        self._restore_btn.setIconSize(QSize(12, 12))
        self._restore_btn.setStyleSheet(
            f"QPushButton {{ background: {pal.bg_elevated}; border: 1px solid {pal.border}; "
            f"color: {pal.text_secondary}; border-radius: 7px; padding: 4px 9px; font-size: 11px; font-weight: 500; }}"
            f"QPushButton:hover {{ color: {pal.text_primary}; background: {pal.bg_hover}; border-color: {pal.border_strong}; }}"
        )

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        make_noactivate_topmost(int(self.winId()))

    def set_opacity_percent(self, percent: int) -> None:
        self.setWindowOpacity(max(0.45, min(1.0, percent / 100.0)))

    def set_run_state(self, state: str) -> None:
        normalized = state if state in ("farming", "paused") else "idle"
        self._run_state = normalized
        active = normalized in ("farming", "paused")
        self._pause_btn.setEnabled(active)
        self._stop_btn.setEnabled(active)
        if normalized == "paused":
            self._phase.setText("已暂停")
        elif normalized == "idle":
            self._phase.setText("已停止")
        self._apply_theme(THEME.palette)
        self.adjustSize()

    def set_running(self, running: bool) -> None:
        self.set_run_state("farming" if running else "idle")

    def update_phase(self, phase: str) -> None:
        labels = {
            "idle": "待命中",
            "watching": "实时监视",
            "paused": "已暂停",
            "detecting": "识别界面",
            "locating_target": "定位角色",
            "opening_market": "进入黑市",
            "closing_market": "返回棋盘",
            "shopping": "黑市采购",
            "copying": "棋盘复制",
            "selling": "待售出售",
        }
        self._phase.setText(labels.get(phase, phase))
        self.adjustSize()

    def update_stats(self, snap: StatsSnapshot) -> None:
        gold = f"{snap.current_gold:,}" if snap.current_gold is not None else "—"
        if snap.combined_rate_per_min is not None:
            prefix = "预估" if snap.rate_source == "buy_est" else "综合"
            rate_str = f"{prefix} {snap.combined_rate_per_min:+.0f}/min"
        elif snap.rate_source == "warmup":
            rate_str = "采样中"
        else:
            rate_str = "速率 —"

        if snap.phase_name == "selling" and snap.round_remaining_projectors is not None:
            tail = f"剩 {snap.round_remaining_projectors:,} 个"
            if snap.sell_eta_sec is not None:
                tail += f" · 卖约 {format_eta(snap.sell_eta_sec)}"
        elif snap.phase_name == "buying" and snap.buy_eta_sec is not None:
            sell_part = f" / 卖约 {format_eta(snap.est_sell_all_sec)}" if snap.est_sell_all_sec is not None else ""
            tail = f"已购 {snap.purchases} · 买余 {format_eta(snap.buy_eta_sec)}{sell_part}"
        else:
            tail = f"已购 {snap.purchases} · 第 {snap.rounds} 轮"

        self._metrics.setText(f"金币 {gold}  ·  {rate_str}  ·  {tail}")
        self.adjustSize()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        was_dragging = self._drag_offset is not None
        self._drag_offset = None
        if was_dragging:
            pos = self.pos()
            self.position_changed.emit(pos.x(), pos.y())
        event.accept()
