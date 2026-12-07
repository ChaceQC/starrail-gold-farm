"""Custom QPainter Win11-style pill toggle switch supporting live Dark & Light themes."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QSizePolicy, QWidget

from ui.theme import THEME, Palette


class ToggleSwitch(QAbstractButton):
    """Native QPainter toggle switch with theme-aware gold active track and crisp knob."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setText(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._track_w = 38
        self._track_h = 20
        THEME.theme_changed.connect(self._on_theme)

    def _on_theme(self, _palette: Palette) -> None:
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        fm = self.fontMetrics()
        text_w = fm.horizontalAdvance(self.text()) + 10 if self.text() else 0
        return QSize(self._track_w + text_w + 4, max(self._track_h + 6, fm.height() + 6))

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pal = THEME.palette

        cy = self.height() / 2.0
        track = QRectF(1.0, cy - self._track_h / 2.0, self._track_w, self._track_h)
        r = self._track_h / 2.0

        checked = self.isChecked()
        hovered = self.underMouse()
        if checked:
            fill = QColor(pal.accent_strong if hovered else pal.accent)
            border = QColor(pal.accent_strong if pal.is_dark else pal.accent_dim)
            knob = QColor("#161207" if pal.is_dark else "#FFFFFF")
        else:
            fill = QColor(pal.bg_hover if hovered else pal.bg_elevated)
            border = QColor(pal.border_strong)
            knob = QColor(pal.text_secondary if pal.is_dark else "#FFFFFF")

        p.setBrush(QBrush(fill))
        p.setPen(QPen(border, 1.0))
        p.drawRoundedRect(track, r, r)

        knob_r = 6.5
        kx = (track.right() - knob_r - 3.5) if checked else (track.left() + knob_r + 3.5)
        if not checked and not pal.is_dark:
            # Subtle ring around white knob in light mode for crisp definition
            p.setPen(QPen(QColor(pal.border_strong), 0.9))
        else:
            p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(knob))
        p.drawEllipse(QPointF(kx, cy), knob_r, knob_r)

        if self.text():
            p.setPen(QColor(pal.text_primary if self.isEnabled() else pal.text_muted))
            text_rect = QRectF(self._track_w + 10, 0, self.width() - self._track_w - 10, self.height())
            p.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.text())

        p.end()
