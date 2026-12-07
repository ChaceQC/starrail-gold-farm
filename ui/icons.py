"""Crisp HiDPI vector icon renderer using QPainter paths (zero external assets)."""

from __future__ import annotations

import math
from functools import lru_cache

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


@lru_cache(maxsize=512)
def render_pixmap(name: str, color: str, size: int = 16, stroke: float = 1.75) -> QPixmap:
    """Render a crisp 2x HiDPI vector icon from a 24x24 virtual grid."""
    dpr = 2
    px_size = size * dpr
    pm = QPixmap(px_size, px_size)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.scale(size / 24.0, size / 24.0)

    c = QColor(color)
    pen = QPen(c, stroke, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    if name == "dashboard":
        # Four clean rounded bento squares
        p.drawRoundedRect(QRectF(3.5, 3.5, 7.2, 7.2), 1.8, 1.8)
        p.drawRoundedRect(QRectF(13.3, 3.5, 7.2, 7.2), 1.8, 1.8)
        p.drawRoundedRect(QRectF(3.5, 13.3, 7.2, 7.2), 1.8, 1.8)
        p.drawRoundedRect(QRectF(13.3, 13.3, 7.2, 7.2), 1.8, 1.8)

    elif name == "logs":
        # Terminal console frame with prompt chevron and line
        p.drawRoundedRect(QRectF(3.0, 4.0, 18.0, 16.0), 2.5, 2.5)
        path = QPainterPath()
        path.moveTo(7.2, 9.2)
        path.lineTo(10.4, 12.0)
        path.lineTo(7.2, 14.8)
        p.drawPath(path)
        p.drawLine(QPointF(12.6, 14.8), QPointF(16.8, 14.8))

    elif name == "history":
        # Trend chart / bar analytics inside subtle axis
        p.drawLine(QPointF(4.0, 19.5), QPointF(20.0, 19.5))
        p.drawLine(QPointF(6.5, 19.5), QPointF(6.5, 13.5))
        p.drawLine(QPointF(12.0, 19.5), QPointF(12.0, 9.0))
        p.drawLine(QPointF(17.5, 19.5), QPointF(17.5, 5.5))

    elif name == "settings":
        # Three crisp horizontal sliders
        p.drawLine(QPointF(4.0, 7.0), QPointF(20.0, 7.0))
        p.drawLine(QPointF(4.0, 12.0), QPointF(20.0, 12.0))
        p.drawLine(QPointF(4.0, 17.0), QPointF(20.0, 17.0))
        p.setBrush(QBrush(c))
        p.drawEllipse(QPointF(9.0, 7.0), 2.0, 2.0)
        p.drawEllipse(QPointF(15.5, 12.0), 2.0, 2.0)
        p.drawEllipse(QPointF(10.5, 17.0), 2.0, 2.0)

    elif name == "hud":
        # Picture-in-picture floating monitor card
        p.drawRoundedRect(QRectF(3.0, 4.5, 18.0, 15.0), 2.4, 2.4)
        p.setBrush(QBrush(c))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(11.5, 11.5, 7.0, 5.2), 1.3, 1.3)

    elif name == "play":
        # Solid clean rounded play triangle
        path = QPainterPath()
        path.moveTo(7.5, 5.2)
        path.lineTo(18.5, 12.0)
        path.lineTo(7.5, 18.8)
        path.closeSubpath()
        p.setBrush(QBrush(c))
        p.setPen(QPen(c, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(path)

    elif name == "stop":
        # Solid rounded square
        p.setBrush(QBrush(c))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(6.2, 6.2, 11.6, 11.6), 2.2, 2.2)

    elif name == "pause":
        # Two crisp solid rounded vertical bars matching play/stop weight
        p.setBrush(QBrush(c))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(6.4, 5.4, 4.1, 13.2), 1.5, 1.5)
        p.drawRoundedRect(QRectF(13.5, 5.4, 4.1, 13.2), 1.5, 1.5)

    elif name == "eye":
        path = QPainterPath()
        path.moveTo(2.8, 12.0)
        path.cubicTo(6.0, 6.2, 18.0, 6.2, 21.2, 12.0)
        path.cubicTo(18.0, 17.8, 6.0, 17.8, 2.8, 12.0)
        p.drawPath(path)
        p.drawEllipse(QPointF(12.0, 12.0), 2.8, 2.8)

    elif name == "scan":
        # Viewfinder brackets + center reticle dot
        for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            cx = 12.0 + sx * 7.8
            cy = 12.0 + sy * 7.8
            path = QPainterPath()
            path.moveTo(cx - sx * 3.8, cy)
            path.lineTo(cx, cy)
            path.lineTo(cx, cy - sy * 3.8)
            p.drawPath(path)
        p.setBrush(QBrush(c))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(12.0, 12.0), 2.2, 2.2)

    elif name == "sun":
        p.drawEllipse(QPointF(12.0, 12.0), 4.0, 4.0)
        for i in range(8):
            ang = math.radians(i * 45)
            p.drawLine(
                QPointF(12.0 + 7.0 * math.cos(ang), 12.0 + 7.0 * math.sin(ang)),
                QPointF(12.0 + 9.4 * math.cos(ang), 12.0 + 9.4 * math.sin(ang)),
            )

    elif name == "moon":
        path = QPainterPath()
        path.moveTo(19.2, 14.3)
        path.cubicTo(17.8, 17.8, 13.8, 19.8, 10.1, 18.5)
        path.cubicTo(6.1, 17.2, 4.2, 12.7, 5.8, 8.7)
        path.cubicTo(6.8, 6.2, 9.0, 4.6, 11.6, 4.3)
        path.cubicTo(9.8, 7.6, 10.6, 11.8, 13.8, 13.8)
        path.cubicTo(15.5, 14.9, 17.5, 15.0, 19.2, 14.3)
        path.closeSubpath()
        p.drawPath(path)

    elif name == "monitor":
        p.drawRoundedRect(QRectF(3.0, 4.0, 18.0, 12.5), 2.0, 2.0)
        p.drawLine(QPointF(8.5, 20.0), QPointF(15.5, 20.0))
        p.drawLine(QPointF(12.0, 16.5), QPointF(12.0, 20.0))

    elif name == "shield":
        path = QPainterPath()
        path.moveTo(12.0, 3.2)
        path.lineTo(19.2, 6.2)
        path.lineTo(19.2, 11.8)
        path.cubicTo(19.2, 16.2, 15.8, 19.5, 12.0, 20.8)
        path.cubicTo(8.2, 19.5, 4.8, 16.2, 4.8, 11.8)
        path.lineTo(4.8, 6.2)
        path.closeSubpath()
        p.drawPath(path)
        # Small checkmark inside
        chk = QPainterPath()
        chk.moveTo(9.0, 12.2)
        chk.lineTo(11.1, 14.3)
        chk.lineTo(15.2, 9.8)
        p.drawPath(chk)

    elif name == "shield_alert":
        path = QPainterPath()
        path.moveTo(12.0, 3.2)
        path.lineTo(19.2, 6.2)
        path.lineTo(19.2, 11.8)
        path.cubicTo(19.2, 16.2, 15.8, 19.5, 12.0, 20.8)
        path.cubicTo(8.2, 19.5, 4.8, 16.2, 4.8, 11.8)
        path.lineTo(4.8, 6.2)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(12.0, 8.6), QPointF(12.0, 12.8))
        p.setBrush(QBrush(c))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(12.0, 15.6), 1.1, 1.1)

    elif name == "layers":
        top = QPainterPath()
        top.moveTo(12.0, 4.2)
        top.lineTo(20.0, 8.4)
        top.lineTo(12.0, 12.6)
        top.lineTo(4.0, 8.4)
        top.closeSubpath()
        p.drawPath(top)
        mid = QPainterPath()
        mid.moveTo(4.0, 12.6)
        mid.lineTo(12.0, 16.8)
        mid.lineTo(20.0, 12.6)
        p.drawPath(mid)
        bot = QPainterPath()
        bot.moveTo(4.0, 16.4)
        bot.lineTo(12.0, 20.4)
        bot.lineTo(20.0, 16.4)
        p.drawPath(bot)

    elif name == "image":
        p.drawRoundedRect(QRectF(3.5, 4.5, 17.0, 15.0), 2.2, 2.2)
        p.drawEllipse(QPointF(8.5, 9.2), 1.5, 1.5)
        mtn = QPainterPath()
        mtn.moveTo(4.2, 17.4)
        mtn.lineTo(9.8, 12.2)
        mtn.lineTo(13.5, 15.6)
        mtn.lineTo(16.4, 13.0)
        mtn.lineTo(19.8, 17.4)
        p.drawPath(mtn)

    elif name == "refresh":
        path = QPainterPath()
        path.arcMoveTo(QRectF(4.5, 4.5, 15.0, 15.0), 40)
        path.arcTo(QRectF(4.5, 4.5, 15.0, 15.0), 40, 295)
        p.drawPath(path)
        arr = QPainterPath()
        arr.moveTo(17.8, 4.4)
        arr.lineTo(18.8, 8.6)
        arr.lineTo(14.6, 8.2)
        p.drawPath(arr)

    elif name == "folder":
        path = QPainterPath()
        path.moveTo(3.5, 7.2)
        path.lineTo(3.5, 17.8)
        path.cubicTo(3.5, 18.8, 4.3, 19.5, 5.2, 19.5)
        path.lineTo(18.8, 19.5)
        path.cubicTo(19.7, 19.5, 20.5, 18.8, 20.5, 17.8)
        path.lineTo(20.5, 9.2)
        path.cubicTo(20.5, 8.2, 19.7, 7.5, 18.8, 7.5)
        path.lineTo(11.4, 7.5)
        path.lineTo(9.4, 5.2)
        path.lineTo(5.2, 5.2)
        path.cubicTo(4.2, 5.2, 3.5, 6.0, 3.5, 7.2)
        path.closeSubpath()
        p.drawPath(path)

    elif name == "file_text":
        path = QPainterPath()
        path.moveTo(6.0, 3.5)
        path.lineTo(14.0, 3.5)
        path.lineTo(18.5, 8.0)
        path.lineTo(18.5, 20.5)
        path.lineTo(6.0, 20.5)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(14.0, 3.5), QPointF(14.0, 8.0))
        p.drawLine(QPointF(14.0, 8.0), QPointF(18.5, 8.0))
        p.drawLine(QPointF(9.0, 12.2), QPointF(15.2, 12.2))
        p.drawLine(QPointF(9.0, 15.8), QPointF(15.2, 15.8))

    elif name == "copy":
        p.drawRoundedRect(QRectF(8.5, 8.5, 11.5, 11.5), 2.0, 2.0)
        back = QPainterPath()
        back.moveTo(6.0, 15.2)
        back.lineTo(5.0, 15.2)
        back.cubicTo(4.2, 15.2, 3.8, 14.6, 3.8, 13.8)
        back.lineTo(3.8, 5.2)
        back.cubicTo(3.8, 4.4, 4.4, 3.8, 5.2, 3.8)
        back.lineTo(13.8, 3.8)
        back.cubicTo(14.6, 3.8, 15.2, 4.4, 15.2, 5.2)
        back.lineTo(15.2, 6.0)
        p.drawPath(back)

    elif name == "trash":
        p.drawLine(QPointF(4.5, 6.8), QPointF(19.5, 6.8))
        p.drawLine(QPointF(9.2, 6.8), QPointF(9.8, 4.4))
        p.drawLine(QPointF(9.8, 4.4), QPointF(14.2, 4.4))
        p.drawLine(QPointF(14.2, 4.4), QPointF(14.8, 6.8))
        p.drawRoundedRect(QRectF(6.5, 6.8, 11.0, 13.0), 1.8, 1.8)
        p.drawLine(QPointF(10.0, 10.6), QPointF(10.0, 16.0))
        p.drawLine(QPointF(14.0, 10.6), QPointF(14.0, 16.0))

    elif name == "camera":
        p.drawRoundedRect(QRectF(3.2, 7.2, 17.6, 12.2), 2.4, 2.4)
        top = QPainterPath()
        top.moveTo(8.0, 7.2)
        top.lineTo(9.5, 4.8)
        top.lineTo(14.5, 4.8)
        top.lineTo(16.0, 7.2)
        p.drawPath(top)
        p.drawEllipse(QPointF(12.0, 13.2), 3.3, 3.3)

    elif name == "activity":
        path = QPainterPath()
        path.moveTo(3.0, 12.5)
        path.lineTo(7.2, 12.5)
        path.lineTo(9.6, 6.2)
        path.lineTo(14.2, 17.8)
        path.lineTo(16.8, 12.5)
        path.lineTo(21.0, 12.5)
        p.drawPath(path)

    elif name == "close":
        p.drawLine(QPointF(6.5, 6.5), QPointF(17.5, 17.5))
        p.drawLine(QPointF(17.5, 6.5), QPointF(6.5, 17.5))

    elif name == "check":
        path = QPainterPath()
        path.moveTo(5.0, 12.6)
        path.lineTo(9.8, 17.2)
        path.lineTo(19.0, 7.4)
        p.drawPath(path)

    elif name == "chevron_down":
        path = QPainterPath()
        path.moveTo(6.5, 9.2)
        path.lineTo(12.0, 14.8)
        path.lineTo(17.5, 9.2)
        p.drawPath(path)

    elif name == "chevron_right":
        path = QPainterPath()
        path.moveTo(9.2, 6.5)
        path.lineTo(14.8, 12.0)
        path.lineTo(9.2, 17.5)
        p.drawPath(path)

    elif name == "chevron_up":
        path = QPainterPath()
        path.moveTo(6.5, 14.8)
        path.lineTo(12.0, 9.2)
        path.lineTo(17.5, 14.8)
        p.drawPath(path)

    elif name == "arrow_right":
        p.drawLine(QPointF(5.0, 12.0), QPointF(18.5, 12.0))
        path = QPainterPath()
        path.moveTo(13.5, 7.0)
        path.lineTo(18.8, 12.0)
        path.lineTo(13.5, 17.0)
        p.drawPath(path)

    elif name == "grip":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(c))
        for gx in (9.0, 15.0):
            for gy in (6.5, 12.0, 17.5):
                p.drawEllipse(QPointF(gx, gy), 1.45, 1.45)

    elif name == "restore":
        p.drawRoundedRect(QRectF(4.2, 6.2, 13.6, 13.6), 2.0, 2.0)
        p.drawLine(QPointF(13.0, 4.2), QPointF(19.8, 4.2))
        p.drawLine(QPointF(19.8, 4.2), QPointF(19.8, 11.0))
        p.drawLine(QPointF(11.8, 12.2), QPointF(19.5, 4.5))

    elif name == "search":
        p.drawEllipse(QPointF(10.8, 10.8), 5.8, 5.8)
        p.drawLine(QPointF(15.2, 15.2), QPointF(19.8, 19.8))

    elif name == "alert":
        path = QPainterPath()
        path.moveTo(12.0, 3.8)
        path.lineTo(20.4, 18.8)
        path.lineTo(3.6, 18.8)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(12.0, 9.5), QPointF(12.0, 13.8))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(c))
        p.drawEllipse(QPointF(12.0, 16.4), 1.1, 1.1)

    elif name == "lock":
        p.drawRoundedRect(QRectF(5.2, 10.8, 13.6, 9.6), 2.4, 2.4)
        shackle = QPainterPath()
        shackle.moveTo(8.2, 10.8)
        shackle.lineTo(8.2, 7.6)
        shackle.arcTo(QRectF(8.2, 3.8, 7.6, 7.6), 180, -180)
        shackle.lineTo(15.8, 10.8)
        p.drawPath(shackle)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(c))
        p.drawEllipse(QPointF(12.0, 15.6), 1.2, 1.2)

    elif name == "sparkle":
        star = QPainterPath()
        star.moveTo(12.0, 3.2)
        star.quadTo(12.3, 11.7, 20.8, 12.0)
        star.quadTo(12.3, 12.3, 12.0, 20.8)
        star.quadTo(11.7, 12.3, 3.2, 12.0)
        star.quadTo(11.7, 11.7, 12.0, 3.2)
        star.closeSubpath()
        p.drawPath(star)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(c))
        p.drawEllipse(QPointF(18.2, 5.8), 1.1, 1.1)

    p.end()
    return pm


@lru_cache(maxsize=512)
def make_icon(name: str, color: str, size: int = 16, stroke: float = 1.75) -> QIcon:
    return QIcon(render_pixmap(name, color, size, stroke))
