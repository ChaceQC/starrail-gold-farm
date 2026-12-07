"""Historical farming session analytics, fast C++-backed table, and untruncated detail strip."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ui.icons import make_icon
from ui.log_parser import HistoricalSession
from ui.theme import THEME, Palette
from ui.widgets.controls import SegmentedControl
from ui.widgets.kpi_card import KpiCard

_HEADERS = ("启动时间", "类型", "耗时", "轮数", "购买 / 消耗", "金币变化", "综合速率", "结束状态")
_MIN_COL_WIDTHS = (146, 72, 74, 58, 98, 136, 138)
_MAX_COL_WIDTHS = (176, 100, 112, 82, 168, 240, 236)
_ALIGNMENTS = (
    Qt.AlignmentFlag.AlignCenter,
    Qt.AlignmentFlag.AlignCenter,
    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
)


def _fmt_duration(seconds: float) -> str:
    s = int(round(max(0.0, seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


@dataclass(frozen=True, slots=True)
class _DisplayRow:
    session: HistoricalSession
    cells: tuple[str, str, str, str, str, str, str, str]
    gold_positive: bool
    rate_tone: str  # "good" | "error" | "neutral"
    reason_tone: str  # "warning" | "error" | "good" | "default"


def _build_display_row(s: HistoricalSession) -> _DisplayRow:
    if s.start_gold is not None and s.end_gold is not None and s.gold_change is not None:
        gold_txt = f"{s.start_gold:,} → {s.end_gold:,} ({s.gold_change:+,})"
    else:
        gold_txt = "—"

    if s.purchases > 0 and s.projectors_used > 0:
        vol_txt = f"买{s.purchases:,} / 用{s.projectors_used:,}"
    elif s.projectors_used > 0:
        vol_txt = f"用 {s.projectors_used:,} 个"
    elif s.purchases > 0:
        vol_txt = f"买 {s.purchases:,} 次"
    else:
        vol_txt = "—"

    if s.combined_rate_per_min is not None:
        tag = s.rate_source_label or "综合"
        rate_txt = f"{tag} {s.combined_rate_per_min:+.1f}/min"
        rate_tone = "good" if s.combined_rate_per_min >= 0 else "error"
    elif not s.is_new_format and s.run_kind == "纯采购":
        rate_txt = "纯采购（旧日志未计卖时）"
        rate_tone = "neutral"
    elif not s.is_new_format and s.run_kind == "纯变现" and s.rate_per_min is not None:
        rate_txt = f"毛变现 {s.rate_per_min:+.0f}/min（未含买时）"
        rate_tone = "neutral"
    elif s.rounds > 0 and s.net_profit is not None and s.rate_per_min is not None:
        rate_txt = f"{s.rate_per_min:+.1f}/min ({s.rate_per_min * 60:+,.0f}/h)"
        rate_tone = "good" if s.rate_per_min >= 0 else "error"
    else:
        rate_txt = "—"
        rate_tone = "neutral"

    reason = s.stop_reason or ("自然完成" if s.rounds > 0 else "已结束")
    if s.stop_reason:
        is_focus = "失去焦点" in s.stop_reason or "F8" in s.stop_reason or "手动" in s.stop_reason
        reason_tone = "warning" if is_focus else "error"
    elif s.rounds > 0:
        reason_tone = "good"
    else:
        reason_tone = "default"

    cells = (
        s.started_at,
        s.run_kind or "—",
        _fmt_duration(s.duration_sec) if s.duration_sec > 0 else "—",
        f"{s.rounds} 轮",
        vol_txt,
        gold_txt,
        rate_txt,
        reason,
    )
    return _DisplayRow(
        session=s,
        cells=cells,
        gold_positive=bool(s.gold_change is not None and s.gold_change > 0),
        rate_tone=rate_tone,
        reason_tone=reason_tone,
    )


class HistoryPageWidget(QWidget):
    refresh_requested = Signal()

    def __init__(self, log_path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._log_path = log_path
        self._all_sessions: list[HistoricalSession] = []
        self._all_rows: list[_DisplayRow] = []
        self._visible_rows: list[_DisplayRow] = []
        self._filtered_sessions: list[HistoricalSession] = []
        self._filter_mode = "all"  # "all" | "productive" | "stopped"
        self._projectors_per_purchase: int = 3
        self._theme_dirty = False
        # Pure-ASCII columns use monospace; mixed CJK columns keep UI font to avoid font-fallback stalls.
        self._mono_font = QFont("Cascadia Mono", 9)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        # Summary KPI row
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self._kpi_sessions = KpiCard("历史运行")
        self._kpi_purchases = KpiCard("累计购买投影仪")
        self._kpi_duration = KpiCard("累计刷金时长")
        self._kpi_best_rate = KpiCard("最佳效率记录", hero=True)
        for card in (self._kpi_sessions, self._kpi_purchases, self._kpi_duration, self._kpi_best_rate):
            kpi_row.addWidget(card, 1)
        root.addLayout(kpi_row)

        # Main history card
        card = QFrame()
        card.setObjectName("Card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 14, 16, 14)
        cl.setSpacing(12)

        header = QHBoxLayout()
        header.setSpacing(10)
        title = QLabel("历史运行记录")
        title.setProperty("role", "section-title")
        header.addWidget(title)

        self._status_lbl = QLabel("正在解析日志...")
        self._status_lbl.setProperty("role", "muted")
        header.addWidget(self._status_lbl)

        header.addStretch(1)

        self._filter_seg = SegmentedControl(
            [("all", "全部记录"), ("productive", "有产出"), ("stopped", "异常/失焦")],
            initial="all",
            compact=True,
        )
        self._filter_seg.value_changed.connect(self._on_filter_changed)
        header.addWidget(self._filter_seg)

        self._btn_refresh = QPushButton("重新解析")
        self._btn_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_refresh.clicked.connect(self._on_refresh)
        header.addWidget(self._btn_refresh)

        self._btn_open = QPushButton("打开 farm.log")
        self._btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_open.clicked.connect(self._open_log)
        header.addWidget(self._btn_open)
        cl.addLayout(header)

        # Native C++-backed QTableWidget avoids Python model-crossing overhead during paintEvent.
        self._table = QTableWidget(0, len(_HEADERS))
        self._table.setHorizontalHeaderLabels(list(_HEADERS))
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self._table.verticalHeader().setDefaultSectionSize(38)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._table.setAlternatingRowColors(True)
        self._table.setShowGrid(False)
        self._table.setWordWrap(False)
        self._table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._table.itemSelectionChanged.connect(self._update_detail_strip)

        hdr = self._table.horizontalHeader()
        hdr.setHighlightSections(False)
        # Interactive + one-shot width fitting avoids Qt's O(N^2) ResizeToContents 4-second stall!
        for col_idx, default_w in enumerate(_MIN_COL_WIDTHS):
            hdr.setSectionResizeMode(col_idx, QHeaderView.ResizeMode.Interactive)
            hdr.resizeSection(col_idx, default_w)
        hdr.setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        cl.addWidget(self._table, 1)

        # Selected-row full detail strip (prevents truncated error/reason inspection)
        self._detail_bar = QFrame()
        self._detail_bar.setObjectName("InsetPanel")
        dl = QHBoxLayout(self._detail_bar)
        dl.setContentsMargins(14, 10, 12, 10)
        dl.setSpacing(12)

        detail_col = QVBoxLayout()
        detail_col.setSpacing(3)
        self._detail_meta = QLabel("点击上方任意运行记录可查看完整结束原因与统计明细")
        self._detail_meta.setProperty("role", "muted")
        self._detail_reason = QLabel("")
        self._detail_reason.setWordWrap(True)
        self._detail_reason.setProperty("role", "secondary")
        detail_col.addWidget(self._detail_meta)
        detail_col.addWidget(self._detail_reason)
        dl.addLayout(detail_col, 1)

        self._btn_copy_row = QPushButton("复制记录")
        self._btn_copy_row.setProperty("variant", "ghost")
        self._btn_copy_row.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_copy_row.setEnabled(False)
        self._btn_copy_row.clicked.connect(self._copy_selected)
        dl.addWidget(self._btn_copy_row)
        cl.addWidget(self._detail_bar)

        root.addWidget(card, 1)

        self._apply_theme(THEME.palette)
        THEME.theme_changed.connect(self._apply_theme)

    def showEvent(self, event) -> None:  # noqa: N802
        self.ensure_rendered()
        super().showEvent(event)

    def ensure_rendered(self) -> None:
        if self._theme_dirty:
            self._theme_dirty = False
            self._recolor_table_items(THEME.palette)

    def _apply_theme(self, pal: Palette) -> None:
        self._btn_refresh.setIcon(make_icon("refresh", pal.text_primary, 14))
        self._btn_refresh.setIconSize(QSize(14, 14))
        self._btn_open.setIcon(make_icon("file_text", pal.text_primary, 14))
        self._btn_open.setIconSize(QSize(14, 14))
        self._btn_copy_row.setIcon(make_icon("copy", pal.text_secondary, 13))
        self._btn_copy_row.setIconSize(QSize(13, 13))
        if self._visible_rows:
            if self.isVisible():
                self._theme_dirty = False
                self._recolor_table_items(pal)
            else:
                self._theme_dirty = True

    def _recolor_table_items(self, pal: Palette) -> None:
        c_good = QColor(pal.good_text)
        c_warn = QColor(pal.warning_text)
        c_err = QColor(pal.error_text)
        c_sec = QColor(pal.text_secondary)
        self._table.setUpdatesEnabled(False)
        try:
            for row, r in enumerate(self._visible_rows):
                if r.gold_positive:
                    it5 = self._table.item(row, 5)
                    if it5 is not None:
                        it5.setForeground(c_good)
                it6 = self._table.item(row, 6)
                if it6 is not None:
                    it6.setForeground(c_good if r.rate_tone == "good" else (c_err if r.rate_tone == "error" else c_sec))
                it7 = self._table.item(row, 7)
                if it7 is not None:
                    if r.reason_tone == "warning":
                        it7.setForeground(c_warn)
                    elif r.reason_tone == "error":
                        it7.setForeground(c_err)
                    elif r.reason_tone == "good":
                        it7.setForeground(c_good)
        finally:
            self._table.setUpdatesEnabled(True)

    def _on_refresh(self) -> None:
        self._status_lbl.setText("正在后台解析 farm.log...")
        self.refresh_requested.emit()

    def _on_filter_changed(self, mode: str) -> None:
        self._filter_mode = mode
        self._render_table()

    def _open_log(self) -> None:
        if self._log_path.exists():
            os.startfile(str(self._log_path))

    def set_projectors_per_purchase(self, count: int) -> None:
        k = max(1, int(count))
        if k != self._projectors_per_purchase:
            self._projectors_per_purchase = k
            if self._all_sessions:
                total_purchases = sum(s.purchases for s in self._all_sessions)
                self._kpi_purchases.set_data(
                    f"{total_purchases:,} 次",
                    f"约 {total_purchases * self._projectors_per_purchase:,} 个投影仪（按 {self._projectors_per_purchase} 个/次）",
                )

    def set_sessions(self, sessions: list[HistoricalSession]) -> None:
        self._all_sessions = sessions
        self._all_rows = [_build_display_row(s) for s in sessions]
        total_runs = len(sessions)
        total_purchases = sum(s.purchases for s in sessions)
        total_sec = sum(s.duration_sec for s in sessions)

        # Only pick genuine full-cycle combined rates (>= 60s) so legacy sell-only bursts don't pollute the KPI.
        settled_rates = [
            s.combined_rate_per_min
            for s in sessions
            if s.combined_rate_per_min is not None
            and s.rate_source_label in ("实际结算", "综合实时")
            and s.duration_sec >= 60.0
        ]
        est_rates = [
            s.combined_rate_per_min
            for s in sessions
            if s.combined_rate_per_min is not None
            and s.rate_source_label == "采购预估"
            and s.duration_sec >= 60.0
        ]
        legacy_settled = [
            s.rate_per_min
            for s in sessions
            if not s.is_new_format and s.rounds > 0 and s.net_profit is not None and s.rate_per_min is not None
        ]
        if settled_rates:
            best_rate = max(settled_rates)
            kind = "综合实测"
        elif est_rates:
            best_rate = max(est_rates)
            kind = "综合预估"
        elif legacy_settled:
            best_rate = max(legacy_settled)
            kind = "历史结算"
        else:
            best_rate = None
            kind = ""

        self._kpi_sessions.set_data(f"{total_runs} 次", "已解析 farm.log 自动运行记录")
        self._kpi_purchases.set_data(
            f"{total_purchases:,} 次",
            f"约 {total_purchases * self._projectors_per_purchase:,} 个投影仪（按 {self._projectors_per_purchase} 个/次）",
        )
        self._kpi_duration.set_data(_fmt_duration(total_sec), "所有自动运行记录累计时长")
        if best_rate is not None:
            self._kpi_best_rate.set_data(
                f"{best_rate:+.1f} /min",
                f"{best_rate * 60:+,.0f} 金币/h · {kind}",
                delta=kind,
                delta_tone="accent",
            )
        else:
            self._kpi_best_rate.set_data("—", "尚无完整综合效率记录")

        size_mb = self._log_path.stat().st_size / (1024 * 1024) if self._log_path.exists() else 0.0
        self._status_lbl.setText(f"共 {total_runs} 条 · farm.log ({size_mb:.1f} MB)")
        self._render_table()

    def _fit_column_widths(self, rows: list[_DisplayRow]) -> None:
        hdr = self._table.horizontalHeader()
        fm_ui = QFontMetrics(self._table.font())
        fm_mono = QFontMetrics(self._mono_font)
        fm_hdr = QFontMetrics(hdr.font())

        for col in range(7):
            fm = fm_mono if col in (0, 2) else fm_ui
            longest = ""
            max_chars = 0
            for r in rows:
                txt = r.cells[col]
                score = len(txt) + sum(1 for ch in txt if ord(ch) > 127)
                if score > max_chars:
                    max_chars = score
                    longest = txt
            w = max(
                _MIN_COL_WIDTHS[col],
                fm_hdr.horizontalAdvance(_HEADERS[col]) + 28,
                (fm.horizontalAdvance(longest) + 28) if longest else 0,
            )
            hdr.resizeSection(col, min(_MAX_COL_WIDTHS[col], w))

    def _render_table(self) -> None:
        pal = THEME.palette
        self._theme_dirty = False
        prev_selected = self._selected_session()
        prev_key = (prev_selected.started_at, prev_selected.ended_at) if prev_selected is not None else None

        if self._filter_mode == "productive":
            rows = [
                r for r in self._all_rows
                if r.session.purchases > 0 or r.session.projectors_used > 0 or r.session.rounds > 0 or r.session.saw_sell
            ]
        elif self._filter_mode == "stopped":
            rows = [r for r in self._all_rows if bool(r.session.stop_reason)]
        else:
            rows = list(self._all_rows)
        self._visible_rows = rows
        self._filtered_sessions = [r.session for r in rows]

        c_good = QColor(pal.good_text)
        c_warn = QColor(pal.warning_text)
        c_err = QColor(pal.error_text)
        c_sec = QColor(pal.text_secondary)
        mono = self._mono_font

        self._table.setUpdatesEnabled(False)
        self._table.blockSignals(True)
        try:
            self._table.setRowCount(len(rows))
            for row, r in enumerate(rows):
                for col, text in enumerate(r.cells):
                    item = QTableWidgetItem(text)
                    item.setToolTip(text)
                    item.setTextAlignment(_ALIGNMENTS[col])
                    if col in (0, 2):
                        item.setFont(mono)
                    if col == 5 and r.gold_positive:
                        item.setForeground(c_good)
                    elif col == 6:
                        item.setForeground(
                            c_good if r.rate_tone == "good" else (c_err if r.rate_tone == "error" else c_sec)
                        )
                    elif col == 7:
                        if r.reason_tone == "warning":
                            item.setForeground(c_warn)
                        elif r.reason_tone == "error":
                            item.setForeground(c_err)
                        elif r.reason_tone == "good":
                            item.setForeground(c_good)
                    self._table.setItem(row, col, item)
            self._fit_column_widths(rows)
            if rows:
                target_row = 0
                if prev_key is not None:
                    for idx, r in enumerate(rows):
                        if (r.session.started_at, r.session.ended_at) == prev_key:
                            target_row = idx
                            break
                self._table.selectRow(target_row)
        finally:
            self._table.blockSignals(False)
            self._table.setUpdatesEnabled(True)

        self._update_detail_strip()

    def _selected_session(self) -> HistoricalSession | None:
        row = self._table.currentRow()
        if 0 <= row < len(self._filtered_sessions):
            return self._filtered_sessions[row]
        return None

    def _update_detail_strip(self) -> None:
        s = self._selected_session()
        if s is None:
            self._detail_meta.setText("暂无选中记录")
            self._detail_reason.setText("")
            self._btn_copy_row.setEnabled(False)
            return

        self._btn_copy_row.setEnabled(True)
        end_part = f" → {s.ended_at[11:]}" if s.ended_at and len(s.ended_at) >= 19 else ""
        gold_part = (
            f"金币 {s.start_gold:,} → {s.end_gold:,} ({s.gold_change:+,})"
            if s.start_gold is not None and s.end_gold is not None and s.gold_change is not None
            else "未记录余额"
        )
        extra_parts: list[str] = []
        if s.projectors_used > 0:
            rem_txt = f" / 剩 {s.remaining_projectors:,}" if s.remaining_projectors is not None else ""
            unit_txt = f"（{s.gold_per_projector:.2f}金/个）" if s.gold_per_projector is not None else ""
            extra_parts.append(f"消耗 {s.projectors_used:,}{rem_txt}{unit_txt}")
        if s.net_profit is not None:
            extra_parts.append(f"等效净收益 {s.net_profit:+,}")
        if s.combined_rate_per_min is not None:
            extra_parts.append(
                f"{s.rate_source_label or '综合'} {s.combined_rate_per_min:+.1f}/min"
                f" ({s.combined_rate_per_min * 60:+,.0f}/h)"
            )
        extra = ("  ·  " + "  ·  ".join(extra_parts)) if extra_parts else ""
        self._detail_meta.setText(
            f"[{s.run_kind or '自动运行'}] {s.started_at}{end_part}  ·  耗时 {_fmt_duration(s.duration_sec)}  ·  "
            f"买 {s.purchases:,} 次  ·  {s.rounds} 轮  ·  {gold_part}{extra}"
        )
        reason = s.stop_reason or ("自然完成全部可用轮次" if s.rounds > 0 else "已正常结束")
        self._detail_reason.setText(f"结束说明：{reason}")

    def _copy_selected(self) -> None:
        s = self._selected_session()
        if s is None:
            return
        text = f"{self._detail_meta.text()}\n{self._detail_reason.text()}"
        QApplication.clipboard().setText(text)
        self._btn_copy_row.setText("已复制")
        QTimer.singleShot(1400, lambda: self._btn_copy_row.setText("复制记录"))
