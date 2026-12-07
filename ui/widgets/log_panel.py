"""Live syntax-colored log console with batched QTextCursor rendering, segmented filter, and dual theme."""

from __future__ import annotations

import os
from collections import deque
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ui.icons import make_icon, render_pixmap
from ui.theme import THEME, Palette
from ui.widgets.controls import SegmentedControl
from ui.widgets.toggle import ToggleSwitch

_LEVEL_RANK = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}
_MAX_VISIBLE_BLOCKS = 2500


class LogPanelWidget(QWidget):
    """Full-featured live session log viewer backed by separated INFO+ and DEBUG ring buffers."""

    min_level_changed = Signal(str)

    def __init__(self, log_path: Path, initial_level: str = "INFO", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._log_path = log_path
        # Separate buffers ensure high-frequency DEBUG entries never evict INFO/WARNING/ERROR logs.
        self._entries_info: deque[tuple[int, str, str, str]] = deque(maxlen=2500)
        self._entries_debug: deque[tuple[int, str, str, str]] = deque(maxlen=1500)
        self._pending_append: list[tuple[str, str, str]] = []
        self._needs_rebuild = False
        self._footer_dirty = False
        self._seq: int = 0
        self._min_level = initial_level if initial_level in _LEVEL_RANK else "INFO"
        self._search = ""
        self._auto_scroll = True
        self._warn_err_count = 0
        self._visible_count = 0

        self._fmt_ts = QTextCharFormat()
        self._fmt_level: dict[str, QTextCharFormat] = {}
        self._fmt_msg: dict[str, QTextCharFormat] = {}

        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(40)
        self._flush_timer.timeout.connect(self.flush_pending)

        self._footer_timer = QTimer(self)
        self._footer_timer.setSingleShot(True)
        self._footer_timer.setInterval(100)
        self._footer_timer.timeout.connect(self._update_footer)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        card = QFrame()
        card.setObjectName("Card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 14, 16, 14)
        cl.setSpacing(12)

        # Header row 1: Title + issue counter + file actions
        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        title = QLabel("实时运行日志")
        title.setProperty("role", "section-title")
        top_row.addWidget(title)

        self._issue_badge = QLabel("")
        self._issue_badge.setProperty("badge", "warning")
        self._issue_badge.setVisible(False)
        top_row.addWidget(self._issue_badge)

        top_row.addStretch(1)

        self._auto_cb = ToggleSwitch("自动滚动")
        self._auto_cb.setChecked(True)
        self._auto_cb.toggled.connect(self._on_auto_scroll)
        top_row.addWidget(self._auto_cb)

        self._btn_copy = QPushButton("复制日志")
        self._btn_copy.setProperty("variant", "ghost")
        self._btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_copy.clicked.connect(self._copy_visible)
        top_row.addWidget(self._btn_copy)

        self._btn_clear = QPushButton("清空")
        self._btn_clear.setProperty("variant", "ghost")
        self._btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_clear.clicked.connect(self.clear)
        top_row.addWidget(self._btn_clear)

        self._btn_open = QPushButton("打开 farm.log")
        self._btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_open.clicked.connect(self._open_log_file)
        top_row.addWidget(self._btn_open)
        cl.addLayout(top_row)

        # Toolbar row 2: Segmented level filter + wide search box
        filter_row = QHBoxLayout()
        filter_row.setSpacing(10)

        self._level_seg = SegmentedControl(
            [("DEBUG", "全部 DEBUG"), ("INFO", "常规 INFO+"), ("WARNING", "警告 / 错误")],
            initial=self._min_level,
        )
        self._level_seg.value_changed.connect(self.set_min_level)
        filter_row.addWidget(self._level_seg)

        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("搜索关键字，如 投影仪、耗时、超时…")
        self._search_edit.setClearButtonEnabled(True)
        self._search_edit.setMinimumWidth(240)
        self._search_edit.setMaximumWidth(360)
        self._search_action = self._search_edit.addAction(
            make_icon("search", THEME.palette.text_muted, 14),
            QLineEdit.ActionPosition.LeadingPosition,
        )
        self._search_edit.textChanged.connect(self._on_search_changed)
        filter_row.addWidget(self._search_edit, 1)

        filter_row.addStretch(1)
        cl.addLayout(filter_row)

        # Main stack: Empty state vs Live Log Console
        self._stack = QStackedWidget()

        empty_box = QFrame()
        empty_box.setObjectName("InsetPanel")
        el = QVBoxLayout(empty_box)
        el.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.setSpacing(8)
        self._empty_icon = QLabel()
        self._empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        el.addWidget(self._empty_icon)
        self._empty_title = QLabel("当前暂无可显示的会话日志")
        self._empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_title.setProperty("role", "card-title")
        el.addWidget(self._empty_title)
        self._empty_sub = QLabel("启动「单次识别」「实时监视」或「开始刷金币」后，日志会实时流式显示在这里")
        self._empty_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_sub.setProperty("role", "muted")
        el.addWidget(self._empty_sub)
        self._stack.addWidget(empty_box)

        self._editor = QPlainTextEdit()
        self._editor.setReadOnly(True)
        self._editor.setMaximumBlockCount(_MAX_VISIBLE_BLOCKS)
        self._editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._stack.addWidget(self._editor)

        cl.addWidget(self._stack, 1)

        footer = QHBoxLayout()
        self._count_lbl = QLabel("已缓存 0 条本会话日志 · 持久化写入 farm.log")
        self._count_lbl.setProperty("role", "muted")
        footer.addWidget(self._count_lbl)
        footer.addStretch(1)
        cl.addLayout(footer)

        root.addWidget(card, 1)

        self._apply_theme(THEME.palette)
        THEME.theme_changed.connect(self._apply_theme)

    def showEvent(self, event) -> None:  # noqa: N802
        self.flush_pending()
        super().showEvent(event)

    def _rebuild_formats(self, pal: Palette) -> None:
        ts_fmt = QTextCharFormat()
        ts_fmt.setForeground(QColor(pal.log_ts))
        self._fmt_ts = ts_fmt

        color_map = {
            "DEBUG": pal.log_debug,
            "INFO": pal.log_info,
            "WARNING": pal.log_warning,
            "ERROR": pal.log_error,
            "CRITICAL": pal.log_error,
        }
        self._fmt_level.clear()
        self._fmt_msg.clear()
        for lvl, hex_color in color_map.items():
            qcol = QColor(hex_color)
            lf = QTextCharFormat()
            lf.setForeground(qcol)
            lf.setFontWeight(QFont.Weight.DemiBold)
            mf = QTextCharFormat()
            mf.setForeground(qcol)
            self._fmt_level[lvl] = lf
            self._fmt_msg[lvl] = mf

    def _apply_theme(self, pal: Palette) -> None:
        self._rebuild_formats(pal)
        self._search_action.setIcon(make_icon("search", pal.text_muted, 14))
        self._btn_copy.setIcon(make_icon("copy", pal.text_secondary, 14))
        self._btn_copy.setIconSize(QSize(14, 14))
        self._btn_clear.setIcon(make_icon("trash", pal.text_secondary, 14))
        self._btn_clear.setIconSize(QSize(14, 14))
        self._btn_open.setIcon(make_icon("file_text", pal.text_primary, 14))
        self._btn_open.setIconSize(QSize(14, 14))
        self._empty_icon.setPixmap(render_pixmap("logs", pal.text_muted, 30, 1.5))
        if self._entries_info or self._entries_debug:
            if self.isVisible():
                self._rebuild()
            else:
                self._pending_append.clear()
                self._needs_rebuild = True
                self._footer_dirty = True

    def _matches(self, level: str, message: str) -> bool:
        if _LEVEL_RANK.get(level, 0) < _LEVEL_RANK.get(self._min_level, 20):
            return False
        if self._search and self._search not in message.lower() and self._search not in level.lower():
            return False
        return True

    def _iter_entries(self) -> list[tuple[str, str, str]]:
        if _LEVEL_RANK.get(self._min_level, 20) <= _LEVEL_RANK["DEBUG"] and self._entries_debug:
            merged = sorted(
                (*self._entries_info, *self._entries_debug),
                key=lambda item: item[0],
            )
            return [(ts, lvl, msg) for _, ts, lvl, msg in merged]
        return [(ts, lvl, msg) for _, ts, lvl, msg in self._entries_info]

    def _total_cached(self) -> int:
        return len(self._entries_info) + len(self._entries_debug)

    def _insert_entries_batch(self, entries: list[tuple[str, str, str]], *, clear_first: bool) -> None:
        fmt_ts = self._fmt_ts
        fmt_level = self._fmt_level
        fmt_msg = self._fmt_msg
        default_lvl = fmt_level["INFO"]
        default_msg = fmt_msg["INFO"]

        self._editor.setUpdatesEnabled(False)
        try:
            if clear_first:
                self._editor.clear()
            if entries:
                cur = self._editor.textCursor()
                cur.movePosition(QTextCursor.MoveOperation.End)
                cur.beginEditBlock()
                has_text = not self._editor.document().isEmpty()
                for ts, lvl, msg in entries:
                    if has_text:
                        cur.insertBlock()
                    else:
                        has_text = True
                    cur.insertText(f"{ts}  ", fmt_ts)
                    cur.insertText(f"{lvl:<7} ", fmt_level.get(lvl, default_lvl))
                    cur.insertText(msg, fmt_msg.get(lvl, default_msg))
                cur.endEditBlock()
                if self._auto_scroll:
                    sb = self._editor.verticalScrollBar()
                    sb.setValue(sb.maximum())
        finally:
            self._editor.setUpdatesEnabled(True)

    def _schedule_footer_update(self) -> None:
        self._footer_dirty = True
        if self.isVisible() and not self._footer_timer.isActive():
            self._footer_timer.start()

    def _update_footer(self) -> None:
        self._footer_dirty = False
        if self._warn_err_count > 0:
            self._issue_badge.setText(f"{self._warn_err_count} 条警告/错误")
            self._issue_badge.setVisible(True)
        else:
            self._issue_badge.setVisible(False)
        total = self._total_cached()
        displayed = min(self._visible_count, _MAX_VISIBLE_BLOCKS)
        self._count_lbl.setText(
            f"显示 {displayed} / {total} 条会话日志 · 轮转写入 {self._log_path.name}"
        )
        if displayed > 0:
            self._stack.setCurrentIndex(1)
        else:
            if total > 0:
                self._empty_title.setText("没有匹配当前筛选条件的日志")
                self._empty_sub.setText("可切换日志级别或清空关键字以查看全部记录")
            else:
                self._empty_title.setText("当前暂无可显示的会话日志")
                self._empty_sub.setText("启动「单次识别」「实时监视」或「开始刷金币」后，日志会实时流式显示在这里")
            self._stack.setCurrentIndex(0)

    def flush_pending(self) -> None:
        if self._flush_timer.isActive():
            self._flush_timer.stop()
        if self._needs_rebuild:
            self._rebuild()
            return
        if self._pending_append:
            batch = self._pending_append
            self._pending_append = []
            self._visible_count = min(_MAX_VISIBLE_BLOCKS, self._visible_count + len(batch))
            self._insert_entries_batch(batch, clear_first=False)
            self._footer_dirty = True
        if self._footer_dirty:
            if self._footer_timer.isActive():
                self._footer_timer.stop()
            self._update_footer()

    def append_log(self, ts: str, level: str, message: str) -> None:
        self._seq += 1
        if _LEVEL_RANK.get(level, 20) < _LEVEL_RANK["INFO"]:
            self._entries_debug.append((self._seq, ts, level, message))
        else:
            self._entries_info.append((self._seq, ts, level, message))
        if level in ("WARNING", "ERROR", "CRITICAL"):
            self._warn_err_count += 1
        if self._matches(level, message) and not self._needs_rebuild:
            self._pending_append.append((ts, level, message))
            if len(self._pending_append) > _MAX_VISIBLE_BLOCKS:
                self._pending_append.clear()
                self._needs_rebuild = True
        self._footer_dirty = True
        if self.isVisible():
            if not self._flush_timer.isActive():
                self._flush_timer.start()

    def inject_buffered_debug(self, entries: list[tuple[str, str, str]]) -> None:
        if not entries:
            return
        for ts, level, message in entries:
            self._seq += 1
            self._entries_debug.append((self._seq, ts, level, message))
        if self._min_level == "DEBUG":
            if self.isVisible():
                self._rebuild()
            else:
                self._pending_append.clear()
                self._needs_rebuild = True
                self._footer_dirty = True

    def set_min_level(self, level: str, *, emit: bool = True) -> None:
        if level not in _LEVEL_RANK:
            return
        changed = level != self._min_level
        self._min_level = level
        self._level_seg.set_value(level, emit=False)
        if self.isVisible():
            self._rebuild()
        else:
            self._pending_append.clear()
            self._needs_rebuild = True
            self._footer_dirty = True
        if emit and changed:
            self.min_level_changed.emit(level)

    def _on_search_changed(self, text: str) -> None:
        self._search = text.strip().lower()
        if self.isVisible():
            self._rebuild()
        else:
            self._pending_append.clear()
            self._needs_rebuild = True
            self._footer_dirty = True

    def _on_auto_scroll(self, checked: bool) -> None:
        self._auto_scroll = checked
        if checked and self.isVisible():
            sb = self._editor.verticalScrollBar()
            sb.setValue(sb.maximum())

    def _rebuild(self) -> None:
        self._needs_rebuild = False
        self._pending_append.clear()
        if self._flush_timer.isActive():
            self._flush_timer.stop()
        matched = [
            (ts, lvl, msg)
            for ts, lvl, msg in self._iter_entries()
            if self._matches(lvl, msg)
        ]
        if len(matched) > _MAX_VISIBLE_BLOCKS:
            matched = matched[-_MAX_VISIBLE_BLOCKS:]
        self._visible_count = len(matched)
        self._insert_entries_batch(matched, clear_first=True)
        self._update_footer()

    def _copy_visible(self) -> None:
        lines = [
            f"{ts} {lvl:<7} {msg}"
            for ts, lvl, msg in self._iter_entries()
            if self._matches(lvl, msg)
        ]
        if not lines:
            return
        QApplication.clipboard().setText("\n".join(lines))
        self._btn_copy.setText("已复制")
        QTimer.singleShot(1400, lambda: self._btn_copy.setText("复制日志"))

    def clear(self) -> None:
        self._entries_info.clear()
        self._entries_debug.clear()
        self._pending_append.clear()
        self._needs_rebuild = False
        if self._flush_timer.isActive():
            self._flush_timer.stop()
        self._warn_err_count = 0
        self._visible_count = 0
        self._editor.clear()
        self._update_footer()

    def _open_log_file(self) -> None:
        if self._log_path.exists():
            os.startfile(str(self._log_path))
