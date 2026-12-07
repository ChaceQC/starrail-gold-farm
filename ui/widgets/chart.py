"""Interactive single-axis QPainter chart + accessible table view with dual-mode validated palettes."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from metrics import format_eta
from ui.controller import TelemetryPoint
from ui.theme import THEME, Palette
from ui.widgets.controls import SegmentedControl


def _nice_ticks(low: float, high: float, count: int = 4) -> list[float]:
    if high <= low:
        high = low + 10.0
    span = high - low
    raw_step = span / max(1, count - 1)
    mag = 10 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.5:
        step = 1 * mag
    elif norm <= 3.0:
        step = 2 * mag
    elif norm <= 7.0:
        step = 5 * mag
    else:
        step = 10 * mag
    start = math.floor(low / step) * step
    ticks = []
    v = start
    while v <= high + step * 0.5:
        ticks.append(v)
        v += step
        if len(ticks) > 8:
            break
    if len(ticks) < 2:
        ticks = [low, high]
    return ticks


def _format_axis(val: float, compact: bool, unit: str = "") -> str:
    if compact and abs(val) >= 1000:
        scaled = val / 1000.0
        if abs(scaled - round(scaled)) < 1e-6:
            return f"{int(round(scaled))}K{unit}"
        return f"{scaled:.1f}K{unit}"
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val)):,}{unit}"
    return f"{val:,.1f}{unit}"


def _format_elapsed(sec: float) -> str:
    s = int(max(0, sec))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class _LinePlotCanvas(QWidget):
    """Single-series 2px line + ~10% wash, hairline gridlines, endpoint ring, hover crosshair."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumHeight(180)
        self._points: list[tuple[float, float, str, str]] = []  # (x_sec, y_val, time_label, extra)
        self._series_role = "gold"  # "gold" | "jade"
        self._unit = ""
        self._empty_text = "启动自动刷金币后，实时绘制金币余额变化曲线"
        self._hover_idx: int | None = None
        self._empty_font = QFont("Microsoft YaHei UI", 9)
        self._tick_font = QFont("Cascadia Mono", 8)
        self._val_font = QFont("Microsoft YaHei UI", 9)
        self._val_font.setBold(True)
        self._val_fm = QFontMetrics(self._val_font)
        self._tip_font1 = QFont("Microsoft YaHei UI", 8)
        self._tip_fm1 = QFontMetrics(self._tip_font1)
        self._tip_font2 = QFont("Microsoft YaHei UI", 9)
        self._tip_font2.setBold(True)
        self._tip_fm2 = QFontMetrics(self._tip_font2)
        THEME.theme_changed.connect(self._on_theme)

    def _on_theme(self, _palette: Palette) -> None:
        self.update()

    def set_series(
        self,
        points: list[tuple[float, float, str, str]],
        *,
        series_role: str = "gold",
        unit: str = "",
        empty_text: str | None = None,
    ) -> None:
        self._points = points
        self._series_role = series_role
        self._unit = unit
        if empty_text is not None:
            self._empty_text = empty_text
        if self._hover_idx is not None and self._hover_idx >= len(points):
            self._hover_idx = None
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(56.0, 20.0, max(40.0, self.width() - 74.0), max(40.0, self.height() - 44.0))

    def _index_for_x(self, mx: float) -> int | None:
        if not self._points:
            return None
        if len(self._points) == 1:
            return 0
        rect = self._plot_rect()
        x0 = self._points[0][0]
        x1 = self._points[-1][0]
        span = max(1e-6, x1 - x0)
        best_i = 0
        best_dist = float("inf")
        for i, (xv, _, _, _) in enumerate(self._points):
            px = rect.left() + ((xv - x0) / span) * rect.width()
            dist = abs(px - mx)
            if dist < best_dist:
                best_dist = dist
                best_i = i
        return best_i

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        rect = self._plot_rect().adjusted(-12, -10, 12, 12)
        if rect.contains(pos) and self._points:
            self._hover_idx = self._index_for_x(pos.x())
        else:
            self._hover_idx = None
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover_idx = None
        self.update()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if not self._points:
            super().keyPressEvent(event)
            return
        if event.key() == Qt.Key.Key_Left:
            self._hover_idx = (len(self._points) - 1) if self._hover_idx is None else max(0, self._hover_idx - 1)
            self.update()
        elif event.key() == Qt.Key.Key_Right:
            self._hover_idx = 0 if self._hover_idx is None else min(len(self._points) - 1, self._hover_idx + 1)
            self.update()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = THEME.palette
        series_color = QColor(pal.series_gold if self._series_role == "gold" else pal.series_jade)
        rect = self._plot_rect()

        if not self._points:
            # Subtle quiet ghost curve at bottom + unobstructed empty caption above
            base_y = self.height() - 26.0
            left_x = 18.0
            right_x = self.width() - 18.0
            span_w = max(40.0, right_x - left_x)

            p.setPen(QPen(QColor(pal.gridline), 1.0))
            p.drawLine(QPointF(left_x, base_y), QPointF(right_x, base_y))

            ghost_pts = [
                (0.00, 0.14),
                (0.18, 0.24),
                (0.36, 0.20),
                (0.55, 0.34),
                (0.76, 0.30),
                (1.00, 0.44),
            ]
            g_path = QPainterPath()
            for idx, (fx, fy) in enumerate(ghost_pts):
                gx = left_x + fx * span_w
                gy = base_y - fy * max(40.0, self.height() * 0.45)
                if idx == 0:
                    g_path.moveTo(gx, gy)
                else:
                    g_path.lineTo(gx, gy)
            ghost_line = QColor(pal.border_strong)
            ghost_line.setAlpha(110 if pal.is_dark else 130)
            p.setPen(QPen(ghost_line, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawPath(g_path)

            p.setPen(QColor(pal.text_muted))
            p.setFont(self._empty_font)
            p.drawText(
                QRectF(16, 18, self.width() - 32, max(40, self.height() * 0.48)),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._empty_text,
            )
            p.end()
            return

        ys = [pt[1] for pt in self._points]
        y_min, y_max = min(ys), max(ys)
        pad_y = max(1.0, (y_max - y_min) * 0.14)
        ticks = _nice_ticks(max(0.0, y_min - pad_y) if y_min >= 0 else y_min - pad_y, y_max + pad_y, 4)
        lo, hi = ticks[0], ticks[-1]
        if hi <= lo:
            hi = lo + 1.0
        compact_y = max(abs(lo), abs(hi)) >= 10000

        # Hairline solid gridlines + Y-axis labels in secondary text ink
        p.setFont(self._tick_font)
        for i, tv in enumerate(ticks):
            gy = rect.bottom() - ((tv - lo) / (hi - lo)) * rect.height()
            is_base = i == 0
            p.setPen(QPen(QColor(pal.axis if is_base else pal.gridline), 1.0))
            p.drawLine(QPointF(rect.left(), gy), QPointF(rect.right(), gy))
            p.setPen(QColor(pal.text_secondary))
            p.drawText(
                QRectF(0, gy - 9, rect.left() - 8, 18),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                _format_axis(tv, compact_y),
            )

        # Map data points
        x0 = self._points[0][0]
        x1 = self._points[-1][0]
        x_span = max(1e-6, x1 - x0)
        coords: list[QPointF] = []
        for xv, yv, _, _ in self._points:
            px = rect.left() + (rect.width() * 0.5 if len(self._points) == 1 else ((xv - x0) / x_span) * rect.width())
            py = rect.bottom() - ((yv - lo) / (hi - lo)) * rect.height()
            coords.append(QPointF(px, py))

        # X-axis labels
        p.setPen(QColor(pal.text_secondary))
        x_indices = [0] if len(self._points) == 1 else sorted({0, len(self._points) // 2, len(self._points) - 1})
        for xi in x_indices:
            lbl = _format_elapsed(self._points[xi][0])
            cx = coords[xi].x()
            align = Qt.AlignmentFlag.AlignLeft if xi == 0 else (
                Qt.AlignmentFlag.AlignRight if xi == len(self._points) - 1 else Qt.AlignmentFlag.AlignHCenter
            )
            box = QRectF(max(rect.left(), cx - 32), rect.bottom() + 6, 64, 18)
            if xi == len(self._points) - 1:
                box = QRectF(rect.right() - 64, rect.bottom() + 6, 64, 18)
            p.drawText(box, align | Qt.AlignmentFlag.AlignVCenter, lbl)

        # ~10% area wash + 2px smooth line
        if len(coords) >= 2:
            line_path = QPainterPath(coords[0])
            for pt in coords[1:]:
                line_path.lineTo(pt)

            area_path = QPainterPath(line_path)
            area_path.lineTo(coords[-1].x(), rect.bottom())
            area_path.lineTo(coords[0].x(), rect.bottom())
            area_path.closeSubpath()

            grad = QLinearGradient(0, rect.top(), 0, rect.bottom())
            grad.setColorAt(0.0, QColor(series_color.red(), series_color.green(), series_color.blue(), 30 if pal.is_dark else 26))
            grad.setColorAt(1.0, QColor(series_color.red(), series_color.green(), series_color.blue(), 3))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(grad))
            p.drawPath(area_path)

            pen = QPen(series_color, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(line_path)

        # Endpoint dot (r=4.5 -> 9px) with 2px surface ring
        last_pt = coords[-1]
        p.setPen(QPen(QColor(pal.bg_card), 2.0))
        p.setBrush(QBrush(series_color))
        p.drawEllipse(last_pt, 4.5, 4.5)

        if self._hover_idx is None:
            end_val = _format_axis(self._points[-1][1], False, self._unit)
            p.setFont(self._val_font)
            tw = self._val_fm.horizontalAdvance(end_val)
            tx = min(self.width() - tw - 4, last_pt.x() - tw / 2)
            ty = max(12.0, last_pt.y() - 10.0)
            p.setPen(QColor(pal.text_primary))
            p.drawText(QPointF(max(rect.left(), tx), ty), end_val)

        # Interactive hover crosshair + theme-aware tooltip card
        if self._hover_idx is not None:
            idx = self._hover_idx
            hpt = coords[idx]
            xv, yv, tstr, extra = self._points[idx]
            p.setPen(QPen(QColor(pal.border_strong), 1.0))
            p.drawLine(QPointF(hpt.x(), rect.top()), QPointF(hpt.x(), rect.bottom()))

            p.setPen(QPen(QColor(pal.bg_card), 2.5))
            p.setBrush(QBrush(series_color))
            p.drawEllipse(hpt, 5.5, 5.5)

            line1 = f"{tstr}  (+{_format_elapsed(xv)})"
            line2 = f"{_format_axis(yv, False, self._unit)}" + (f"  ·  {extra}" if extra else "")
            tw = max(self._tip_fm1.horizontalAdvance(line1), self._tip_fm2.horizontalAdvance(line2)) + 24
            th = 44
            tx = hpt.x() + 12
            if tx + tw > self.width() - 6:
                tx = hpt.x() - tw - 12
            tx = max(6.0, tx)
            ty = max(6.0, min(self.height() - th - 6, hpt.y() - th / 2))
            box = QRectF(tx, ty, tw, th)

            tip_bg = QColor(pal.bg_elevated)
            tip_bg.setAlpha(246)
            p.setBrush(QBrush(tip_bg))
            p.setPen(QPen(QColor(pal.border_strong), 1.0))
            p.drawRoundedRect(box, 8, 8)

            p.setFont(self._tip_font1)
            p.setPen(QColor(pal.text_secondary))
            p.drawText(QRectF(tx + 10, ty + 5, tw - 20, 15), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, line1)

            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(series_color))
            p.drawEllipse(QPointF(tx + 14, ty + 30), 3.5, 3.5)
            p.setFont(self._tip_font2)
            p.setPen(QColor(pal.text_primary))
            p.drawText(QRectF(tx + 23, ty + 22, tw - 30, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, line2)

        p.end()


class EfficiencyChartWidget(QFrame):
    """Card with single-axis SegmentedControl (Gold | Rate | Table) and dual-mode validated chart."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._telemetry: list[TelemetryPoint] = []
        self._active_mode = "rate"
        self._plot_dirty = False
        self._table_dirty = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 12, 15, 12)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(8)
        self._title = QLabel("综合刷金速率（金币/min）")
        self._title.setProperty("role", "card-title")
        header.addWidget(self._title)
        header.addStretch(1)

        self._seg = SegmentedControl(
            [("rate", "速率"), ("gold", "金币"), ("table", "明细")],
            initial="rate",
            compact=True,
        )
        self._seg.value_changed.connect(self._switch)
        header.addWidget(self._seg)
        layout.addLayout(header)

        self._stack = QStackedWidget()
        self._plot = _LinePlotCanvas()
        self._stack.addWidget(self._plot)

        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(["时间", "耗时", "阶段", "金币", "综合/min", "进度 / 预估"])
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(32)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setAlternatingRowColors(True)
        self._table.setShowGrid(False)
        self._table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._stack.addWidget(self._table)
        layout.addWidget(self._stack, 1)
        self._refresh()

    def showEvent(self, event) -> None:  # noqa: N802
        self.flush_pending()
        super().showEvent(event)

    def flush_pending(self) -> None:
        if self._active_mode == "table":
            if self._table_dirty:
                self._rebuild_table()
        elif self._plot_dirty:
            self._plot_dirty = False
            self._refresh()

    @staticmethod
    def _row_values(point: TelemetryPoint) -> list[str]:
        rate = point.combined_rate_per_min
        phase_labels = {"buying": "采购", "selling": "变现", "overhead": "切换", "idle": "完成"}
        phase_str = phase_labels.get(point.phase_name, point.phase_name)
        if point.phase_name == "selling" and point.remaining_projectors is not None:
            prog_str = f"剩{point.remaining_projectors:,}"
            if point.eta_sec is not None:
                prog_str += f" · 约{format_eta(point.eta_sec)}"
        elif point.phase_name == "buying" and point.eta_sec is not None:
            prog_str = f"买{point.purchases} · 余{format_eta(point.eta_sec)}"
        else:
            prog_str = f"买{point.purchases} · {point.rounds}轮"
        return [
            point.timestamp,
            _format_elapsed(point.elapsed_sec),
            phase_str,
            f"{point.gold:,}",
            f"{rate:+.1f}" if rate is not None else point.rate_source_label,
            prog_str,
        ]

    def _populate_table_row(self, row: int, point: TelemetryPoint) -> None:
        for col, text in enumerate(self._row_values(point)):
            item = QTableWidgetItem(text)
            item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                if col in (3, 4)
                else Qt.AlignmentFlag.AlignCenter
            )
            self._table.setItem(row, col, item)

    def _rebuild_table(self) -> None:
        self._table_dirty = False
        recent = list(reversed(self._telemetry[-300:]))
        self._table.setUpdatesEnabled(False)
        try:
            self._table.setRowCount(len(recent))
            for row, pt in enumerate(recent):
                self._populate_table_row(row, pt)
        finally:
            self._table.setUpdatesEnabled(True)

    def _switch(self, mode: str) -> None:
        self._active_mode = mode
        if mode == "gold":
            self._title.setText("金币余额走势")
            self._stack.setCurrentIndex(0)
            self._plot_dirty = False
            self._refresh()
        elif mode == "rate":
            self._title.setText("综合刷金速率（金币/min）")
            self._stack.setCurrentIndex(0)
            self._plot_dirty = False
            self._refresh()
        else:
            self._title.setText("本轮采集明细")
            if self._table_dirty:
                self._rebuild_table()
            self._stack.setCurrentIndex(1)

    def clear(self) -> None:
        self._telemetry.clear()
        self._table_dirty = False
        self._plot_dirty = False
        self._table.setRowCount(0)
        self._refresh()

    def add_point(self, point: TelemetryPoint) -> None:
        self._telemetry.append(point)
        if len(self._telemetry) > 1000:
            self._telemetry = self._telemetry[-1000:]

        if self._active_mode == "table" and self.isVisible():
            if self._table_dirty:
                self._rebuild_table()
            else:
                self._table.setUpdatesEnabled(False)
                try:
                    self._table.insertRow(0)
                    self._populate_table_row(0, point)
                    if self._table.rowCount() > 300:
                        self._table.removeRow(self._table.rowCount() - 1)
                finally:
                    self._table.setUpdatesEnabled(True)
        else:
            self._table_dirty = True

        if self._active_mode != "table":
            if self.isVisible():
                self._plot_dirty = False
                self._refresh()
            else:
                self._plot_dirty = True

    def _refresh(self) -> None:
        if self._active_mode == "gold":
            pts = []
            for t in self._telemetry:
                if t.phase_name == "selling" and t.remaining_projectors is not None:
                    extra = f"剩 {t.remaining_projectors:,} 个"
                    if t.eta_sec is not None:
                        extra += f" · 约 {format_eta(t.eta_sec)}"
                else:
                    extra = f"已购 {t.purchases} · 第 {t.rounds} 轮"
                pts.append((t.elapsed_sec, float(t.gold), t.timestamp, extra))
            self._plot.set_series(
                pts,
                series_role="gold",
                unit=" 金",
                empty_text="启动自动刷金币后，实时绘制金币余额变化曲线",
            )
        elif self._active_mode == "rate":
            pts = []
            for t in self._telemetry:
                r = t.combined_rate_per_min
                if r is not None:
                    unit_part = f" · {t.gold_per_projector:.2f}金/个" if t.gold_per_projector is not None else ""
                    eta_part = f" · 余 {format_eta(t.eta_sec)}" if t.eta_sec is not None else ""
                    extra = f"{t.rate_source_label} · {r * 60:+.0f}/h{unit_part}{eta_part}"
                    pts.append((t.elapsed_sec, float(r), t.timestamp, extra))
            self._plot.set_series(
                pts,
                series_role="jade",
                unit=" /min",
                empty_text="采样稳定后显示综合刷金速率（含买+卖全周期）",
            )
