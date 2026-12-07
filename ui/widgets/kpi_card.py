"""KPI stat tiles, connected 4-stage pipeline stepper, and 9-slot reserve bench visualizer."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from reserve import Slot
from ui.theme import THEME, Palette


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class _ElidedLabel(QLabel):
    """Single-line label that elides gracefully on the right without forcing minimum width."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._full_text = text
        self.setMinimumWidth(40)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def setText(self, text: str) -> None:  # noqa: N802
        self._full_text = text
        self.setToolTip(text)
        self._update_elided()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_elided()

    def _update_elided(self) -> None:
        fm = QFontMetrics(self.font())
        avail = max(20, self.width() - 4)
        super().setText(fm.elidedText(self._full_text, Qt.TextElideMode.ElideRight, avail))


class KpiCard(QFrame):
    """Quiet, high-legibility stat tile with proportional figure, optional hero accent, and semantic delta."""

    def __init__(self, label: str, *, hero: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._hero = hero
        self._delta_tone = "neutral"
        self.setObjectName("KpiCard")
        self.setProperty("hero", hero)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 13, 16, 13)
        layout.setSpacing(5)

        top = QHBoxLayout()
        top.setSpacing(6)

        if hero:
            self._accent_pip = QLabel()
            self._accent_pip.setFixedSize(7, 7)
            top.addWidget(self._accent_pip)
        else:
            self._accent_pip = None

        self._label = QLabel(label)
        self._label.setProperty("role", "secondary")
        top.addWidget(self._label)
        top.addStretch(1)

        self._delta = QLabel("")
        self._delta.setVisible(False)
        self._delta.setProperty("badge", "neutral")
        top.addWidget(self._delta)
        layout.addLayout(top)

        self._value = QLabel("—")
        font_size = 26 if hero else 22
        self._value.setStyleSheet(f"font-size: {font_size}px; font-weight: 700; border: none; background: transparent;")
        layout.addWidget(self._value)

        self._sub = _ElidedLabel("等待数据")
        self._sub.setProperty("role", "muted")
        layout.addWidget(self._sub)

        self._apply_theme(THEME.palette)
        THEME.theme_changed.connect(self._apply_theme)

    def _apply_theme(self, palette: Palette) -> None:
        if self._accent_pip is not None:
            self._accent_pip.setStyleSheet(
                f"background-color: {palette.accent}; border-radius: 3px; border: none;"
            )
        font_size = 26 if self._hero else 22
        self._value.setStyleSheet(
            f"color: {palette.text_primary}; font-size: {font_size}px; font-weight: 700; border: none; background: transparent;"
        )

    def set_title(self, label: str) -> None:
        if self._label.text() != label:
            self._label.setText(label)

    def set_data(
        self,
        value: str,
        subtitle: str = "",
        *,
        delta: str | None = None,
        delta_tone: str = "neutral",  # "good" | "warning" | "error" | "accent" | "neutral"
    ) -> None:
        self._value.setText(value)
        self._sub.setText(subtitle)
        if delta:
            self._delta.setVisible(True)
            self._delta.setText(delta)
            tone = delta_tone if delta_tone in ("good", "warning", "error", "accent", "neutral") else "neutral"
            if self._delta_tone != tone:
                self._delta_tone = tone
                self._delta.setProperty("badge", tone)
                _repolish(self._delta)
        else:
            self._delta.setVisible(False)


class _PipelineStrip(QWidget):
    """QPainter connected 4-step horizontal pipeline with crisp nodes and subtle connectors."""

    _STEPS = (
        ("locating_target", "定位目标"),
        ("shopping", "黑市采购"),
        ("copying", "棋盘复制"),
        ("selling", "待售出售"),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active_idx = -1
        self._paused = False
        self.setFixedHeight(32)
        self.setFixedWidth(416)
        THEME.theme_changed.connect(self._on_theme)

    def _on_theme(self, _palette: Palette) -> None:
        self.update()

    def set_paused(self, paused: bool) -> None:
        if paused != self._paused:
            self._paused = paused
            self.update()

    def set_active_key(self, key: str) -> None:
        idx = -1
        for i, (k, _) in enumerate(self._STEPS):
            if k == key:
                idx = i
                break
        if idx != self._active_idx:
            self._active_idx = idx
            self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = THEME.palette

        cy = self.height() / 2.0
        n = len(self._STEPS)
        step_w = 88.0
        conn_w = 20.0
        x = 2.0

        label_font = QFont("Microsoft YaHei UI", 9)
        num_font = QFont("Microsoft YaHei UI", 8)
        num_font.setBold(True)

        active_fill = pal.warning if self._paused else pal.accent
        active_border = pal.warning if self._paused else (pal.accent if pal.is_dark else pal.accent_dim)
        active_text = pal.warning_text if self._paused else pal.accent_text

        for i, (_, title) in enumerate(self._STEPS):
            is_active = i == self._active_idx
            is_done = self._active_idx > i >= 0
            pill_rect = QRectF(x, cy - 13.0, step_w, 26.0)

            if is_active:
                bg = QColor(active_fill)
                bg.setAlpha(36 if pal.is_dark else 38)
                p.setBrush(QBrush(bg))
                p.setPen(QPen(QColor(active_border), 1.2))
                p.drawRoundedRect(pill_rect, 8, 8)
            else:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(Qt.PenStyle.NoPen)

            # Circle badge
            cx = x + 14.0
            r = 8.0
            if is_active:
                p.setBrush(QBrush(QColor(active_fill)))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(QPointF(cx, cy), r, r)
                p.setFont(num_font)
                p.setPen(QColor(pal.text_on_accent))
                p.drawText(QRectF(cx - r, cy - r, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, str(i + 1))
            elif is_done:
                done_bg = QColor(pal.good)
                done_bg.setAlpha(42)
                p.setBrush(QBrush(done_bg))
                p.setPen(QPen(QColor(pal.good), 1.1))
                p.drawEllipse(QPointF(cx, cy), r, r)
                chk = QPainterPath()
                chk.moveTo(cx - 3.2, cy + 0.2)
                chk.lineTo(cx - 0.8, cy + 2.8)
                chk.lineTo(cx + 3.5, cy - 2.4)
                p.setPen(QPen(QColor(pal.good_text), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(chk)
            else:
                p.setBrush(QBrush(QColor(pal.bg_elevated)))
                p.setPen(QPen(QColor(pal.border_strong), 1.0))
                p.drawEllipse(QPointF(cx, cy), r, r)
                p.setFont(num_font)
                p.setPen(QColor(pal.text_muted))
                p.drawText(QRectF(cx - r, cy - r, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, str(i + 1))

            # Step label
            label_font.setBold(is_active)
            p.setFont(label_font)
            p.setPen(QColor(active_text if is_active else (pal.text_primary if is_done else pal.text_secondary)))
            p.drawText(QRectF(x + 26.0, cy - 11.0, step_w - 28.0, 22.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)

            # Connector line to next node
            if i < n - 1:
                line_x1 = x + step_w + 3.0
                line_x2 = x + step_w + conn_w - 3.0
                line_color = QColor(active_fill if is_done else pal.border_strong)
                p.setPen(QPen(line_color, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(line_x1, cy), QPointF(line_x2, cy))

            x += step_w + conn_w

        p.end()


class PhaseStepperWidget(QFrame):
    """Sleek horizontal 4-stage pipeline card showing live position & detail in the cycle."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setFixedHeight(50)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 8, 16, 8)
        layout.setSpacing(12)

        self._strip = _PipelineStrip()
        layout.addWidget(self._strip)

        sep = QFrame()
        sep.setObjectName("VHairline")
        sep.setFixedHeight(22)
        layout.addWidget(sep)

        self._detail = _ElidedLabel("待命中 · 点击「实时监视」可无干扰预览识别框")
        self._detail.setProperty("role", "secondary")
        layout.addWidget(self._detail, 1)

    def set_phase(self, phase: str, detail: str = "") -> None:
        if phase == "paused":
            self._strip.set_paused(True)
        else:
            self._strip.set_paused(False)
            active_key = phase
            if phase in ("opening_market", "closing_market"):
                active_key = "shopping"
            elif phase in ("detecting", "watching", "idle"):
                active_key = ""
            self._strip.set_active_key(active_key)
        if detail:
            self._detail.setText(detail)


class _BenchCanvas(QWidget):
    """QPainter 9-slot bench strip mirroring the Lv.11 reserve row with crisp dual-theme depth."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._occupied: list[bool] | None = None
        self._reserve_full = False
        self.setFixedHeight(44)
        THEME.theme_changed.connect(self._on_theme)

    def _on_theme(self, _palette: Palette) -> None:
        self.update()

    def update_slots(self, slots: tuple[Slot, ...] | None, reserve_full: bool = False) -> None:
        self._occupied = [s.occupied for s in slots] if slots is not None else None
        self._reserve_full = reserve_full
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = THEME.palette
        w = self.width()
        h = self.height()

        count = len(self._occupied) if self._occupied else 9
        gap = 6.0
        slot_w = max(18.0, (w - gap * (count - 1) - 2.0) / count)
        slot_h = h - 4.0

        font = QFont("Microsoft YaHei UI", 9)
        font.setBold(True)
        p.setFont(font)

        for i in range(count):
            x = 1.0 + i * (slot_w + gap)
            rect = QRectF(x, 2.0, slot_w, slot_h)

            if self._occupied is None:
                p.setBrush(QBrush(QColor(pal.bg_input)))
                p.setPen(QPen(QColor(pal.border), 1.0))
                p.drawRoundedRect(rect, 7, 7)
                p.setPen(QColor(pal.text_muted))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(i + 1))
            elif self._occupied[i]:
                fill = QColor(pal.error if self._reserve_full else pal.series_gold)
                bg = QColor(fill.red(), fill.green(), fill.blue(), 46 if pal.is_dark else 34)
                p.setBrush(QBrush(bg))
                p.setPen(QPen(fill, 1.4))
                p.drawRoundedRect(rect, 7, 7)
                # Sleek top indicator pill inside occupied slot
                bar = QRectF(x + 6.0, 6.0, max(6.0, slot_w - 12.0), 3.0)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(fill))
                p.drawRoundedRect(bar, 1.5, 1.5)
                p.setPen(QColor(pal.text_primary))
                p.drawText(rect.adjusted(0, 4, 0, 0), Qt.AlignmentFlag.AlignCenter, f"#{i + 1}")
            else:
                p.setBrush(QBrush(QColor(pal.bg_elevated if not pal.is_dark else pal.bg_input)))
                p.setPen(QPen(QColor(pal.border_subtle), 1.0))
                p.drawRoundedRect(rect, 7, 7)
                p.setPen(QColor(pal.text_muted))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(i + 1))

        p.end()


class ReserveBenchWidget(QFrame):
    """Card displaying the Lv.11 9-slot reserve bench + Perfect Projector inventory count."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 12, 15, 12)
        layout.setSpacing(10)

        header = QHBoxLayout()
        header.setSpacing(7)
        title = QLabel("Lv.11 备战席与投影仪")
        title.setProperty("role", "card-title")
        header.addWidget(title)
        header.addStretch(1)

        self._full_badge = QLabel("备战席已满")
        self._full_badge.setProperty("badge", "error")
        self._full_badge.setVisible(False)
        header.addWidget(self._full_badge)

        self._proj_badge = QLabel("投影仪 —")
        self._proj_badge.setProperty("badge", "neutral")
        header.addWidget(self._proj_badge)

        self._occ_badge = QLabel("待售 —/9")
        self._occ_badge.setProperty("badge", "neutral")
        header.addWidget(self._occ_badge)
        layout.addLayout(header)

        self._canvas = _BenchCanvas()
        layout.addWidget(self._canvas)

    def _set_badge_tone(self, lbl: QLabel, tone: str) -> None:
        if lbl.property("badge") != tone:
            lbl.setProperty("badge", tone)
            _repolish(lbl)

    def reset(self) -> None:
        self._canvas.update_slots(None, False)
        self._full_badge.setVisible(False)
        self._proj_badge.setText("投影仪 —")
        self._set_badge_tone(self._proj_badge, "neutral")
        self._occ_badge.setText("待售 —/9")
        self._set_badge_tone(self._occ_badge, "neutral")

    def update_state(
        self, slots: tuple[Slot, ...] | None, projector_qty: int | None, reserve_full: bool = False,
    ) -> None:
        self._canvas.update_slots(slots, reserve_full)
        self._full_badge.setVisible(reserve_full)
        if slots is not None:
            occ = sum(s.occupied for s in slots)
            total = len(slots)
            self._occ_badge.setText(f"待售 {occ}/{total}")
            self._set_badge_tone(self._occ_badge, "warning" if occ == total else "neutral")
        if projector_qty is not None:
            self._proj_badge.setText(f"投影仪 ×{projector_qty}")
            self._set_badge_tone(self._proj_badge, "accent")
        elif slots is not None:
            self._proj_badge.setText("投影仪 无")
            self._set_badge_tone(self._proj_badge, "neutral")
