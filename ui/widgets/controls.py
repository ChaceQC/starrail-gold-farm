"""Shared high-craft native controls: vector-chevron SpinBoxes and SegmentedControl."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QStyleOptionSpinBox,
    QWidget,
)

from ui.icons import make_icon
from ui.theme import THEME, Palette


def _paint_spin_chevrons(widget: QSpinBox | QDoubleSpinBox) -> None:
    opt = QStyleOptionSpinBox()
    widget.initStyleOption(opt)
    up_rect = widget.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, opt, QStyle.SubControl.SC_SpinBoxUp, widget)
    dn_rect = widget.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, opt, QStyle.SubControl.SC_SpinBoxDown, widget)

    p = QPainter(widget)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pal = THEME.palette
    color = QColor(pal.text_secondary if widget.isEnabled() else pal.text_muted)
    pen = QPen(color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)

    if up_rect.isValid():
        cx = up_rect.center().x() + 0.5
        cy = up_rect.center().y() + 1.0
        up_path = QPainterPath()
        up_path.moveTo(cx - 3.2, cy + 1.4)
        up_path.lineTo(cx, cy - 1.8)
        up_path.lineTo(cx + 3.2, cy + 1.4)
        p.drawPath(up_path)

    if dn_rect.isValid():
        cx = dn_rect.center().x() + 0.5
        cy = dn_rect.center().y()
        dn_path = QPainterPath()
        dn_path.moveTo(cx - 3.2, cy - 1.4)
        dn_path.lineTo(cx, cy + 1.8)
        dn_path.lineTo(cx + 3.2, cy - 1.4)
        p.drawPath(dn_path)

    p.end()


class CleanSpinBox(QSpinBox):
    """Compact integer spinbox with crisp QPainter chevrons in both dark & light modes."""

    def __init__(self, *, width: int = 136, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedWidth(width)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        THEME.theme_changed.connect(self._on_theme)

    def _on_theme(self, _palette: Palette) -> None:
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        _paint_spin_chevrons(self)


class CleanDoubleSpinBox(QDoubleSpinBox):
    """Compact float spinbox with crisp QPainter chevrons in both dark & light modes."""

    def __init__(self, *, width: int = 124, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedWidth(width)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        THEME.theme_changed.connect(self._on_theme)

    def _on_theme(self, _palette: Palette) -> None:
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        _paint_spin_chevrons(self)


class SegmentedControl(QFrame):
    """Sleek pill segmented switcher with optional crisp vector icons per option."""

    value_changed = Signal(str)

    def __init__(
        self,
        items: list[tuple[str, str, str | None]] | list[tuple[str, str]],
        *,
        initial: str | None = None,
        compact: bool = False,
        expand: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SegmentedTrack")
        self._buttons: dict[str, QPushButton] = {}
        self._icons: dict[str, str | None] = {}
        self._current: str = ""
        self._icon_size = 13 if compact else 14

        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)

        for entry in items:
            if len(entry) == 3:
                key, label, icon_name = entry
            else:
                key, label = entry
                icon_name = None
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setProperty("segment", True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if compact:
                btn.setStyleSheet("padding: 3px 9px; font-size: 11px;")
            if expand:
                btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.clicked.connect(lambda _checked=False, k=key: self._select(k, emit=True))
            layout.addWidget(btn, 1 if expand else 0)
            self._buttons[key] = btn
            self._icons[key] = icon_name

        if not expand:
            self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        first_key = initial if initial in self._buttons else next(iter(self._buttons))
        self._select(first_key, emit=False)
        THEME.theme_changed.connect(self._apply_theme)

    @property
    def value(self) -> str:
        return self._current

    def set_value(self, key: str, *, emit: bool = False) -> None:
        if key in self._buttons:
            self._select(key, emit=emit)

    def _select(self, key: str, *, emit: bool) -> None:
        changed = key != self._current
        self._current = key
        for k, btn in self._buttons.items():
            btn.blockSignals(True)
            btn.setChecked(k == key)
            btn.blockSignals(False)
        self._apply_theme(THEME.palette)
        if emit and changed:
            self.value_changed.emit(key)

    def _apply_theme(self, palette: Palette) -> None:
        for k, btn in self._buttons.items():
            icon_name = self._icons.get(k)
            if icon_name:
                color = palette.accent_text if k == self._current else palette.text_secondary
                btn.setIcon(make_icon(icon_name, color, self._icon_size))
                btn.setIconSize(QSize(self._icon_size, self._icon_size))
