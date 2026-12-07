"""Hardware-accelerated game frame preview canvas with live CV overlays and interactive empty state."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from ui.controller import FramePacket
from ui.icons import make_icon
from ui.theme import THEME, Palette


class GameViewportWidget(QWidget):
    """Renders the captured game window with toggleable recognition overlays and clean empty state."""

    watch_requested = Signal()
    sample_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(460, 260)
        self._packet: FramePacket | None = None
        self._pixmap: QPixmap | None = None
        self._show_overlays = True
        self._empty_cache: tuple[tuple[int, int, float, str], QPixmap] | None = None
        self._scaled_cache: tuple[tuple[int, int, int, float], QPixmap] | None = None

        self._tag_font = QFont("Microsoft YaHei UI", 8)
        self._tag_font.setBold(True)
        self._tag_fm = QFontMetrics(self._tag_font)
        self._banner_font = QFont("Microsoft YaHei UI", 9)
        self._banner_font.setBold(True)

        # Interactive empty-state overlay buttons (centered below painted empty graphic)
        overlay_layout = QVBoxLayout(self)
        overlay_layout.setContentsMargins(24, 24, 24, 24)
        overlay_layout.addStretch(10)
        overlay_layout.addSpacing(86)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.addStretch(1)

        self._empty_watch_btn = QPushButton("开启实时监视")
        self._empty_watch_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._empty_watch_btn.clicked.connect(self.watch_requested.emit)
        btn_row.addWidget(self._empty_watch_btn)

        self._empty_sample_btn = QPushButton("加载离线示例")
        self._empty_sample_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._empty_sample_btn.clicked.connect(self.sample_requested.emit)
        btn_row.addWidget(self._empty_sample_btn)

        btn_row.addStretch(1)
        overlay_layout.addLayout(btn_row)
        overlay_layout.addStretch(8)

        self._style_empty_buttons()
        THEME.theme_changed.connect(self._on_theme)

    def _on_theme(self, _palette: Palette) -> None:
        self._empty_cache = None
        self._style_empty_buttons()
        self.update()

    def _style_empty_buttons(self) -> None:
        # Stage stays dark in both modes for crisp video-monitor contrast
        self._empty_watch_btn.setIcon(make_icon("eye", "#171207", 14))
        self._empty_watch_btn.setIconSize(QSize(14, 14))
        self._empty_watch_btn.setStyleSheet(
            "QPushButton { background-color: #DFB65C; border: 1px solid #ECC978; color: #171207; "
            "border-radius: 8px; padding: 6px 14px; font-size: 12px; font-weight: 700; }"
            "QPushButton:hover { background-color: #ECC978; }"
        )
        self._empty_sample_btn.setIcon(make_icon("image", "#D2D7E4", 14))
        self._empty_sample_btn.setIconSize(QSize(14, 14))
        self._empty_sample_btn.setStyleSheet(
            "QPushButton { background-color: rgba(35, 39, 50, 220); border: 1px solid #3A4052; color: #E4E7F0; "
            "border-radius: 8px; padding: 6px 14px; font-size: 12px; font-weight: 500; }"
            "QPushButton:hover { background-color: #2E3342; border-color: #4F576F; }"
        )

    @property
    def show_overlays(self) -> bool:
        return self._show_overlays

    def set_show_overlays(self, enabled: bool) -> None:
        self._show_overlays = enabled
        self.update()

    def set_frame(self, packet: FramePacket) -> None:
        self._packet = packet
        self._pixmap = QPixmap.fromImage(packet.image)
        self._scaled_cache = None
        if self._empty_watch_btn.isVisible():
            self._empty_watch_btn.setVisible(False)
            self._empty_sample_btn.setVisible(False)
        self.update()

    def clear_frame(self) -> None:
        self._packet = None
        self._pixmap = None
        self._scaled_cache = None
        self._empty_watch_btn.setVisible(True)
        self._empty_sample_btn.setVisible(True)
        self.update()

    def _get_empty_pixmap(self, w: int, h: int, dpr: float, pal: Palette) -> QPixmap:
        key = (w, h, dpr, pal.name)
        if self._empty_cache is not None and self._empty_cache[0] == key:
            return self._empty_cache[1]

        pm = QPixmap(max(1, round(w * dpr)), max(1, round(h * dpr)))
        pm.setDevicePixelRatio(dpr)
        # Opaque fill with card surface color makes drawPixmap a fast memcpy blit instead of alpha-blending!
        pm.fill(QColor(pal.bg_card))

        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        outer = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        clip = QPainterPath()
        clip.addRoundedRect(outer, 10, 10)
        p.save()
        p.setClipPath(clip)
        p.fillRect(outer, QColor(pal.stage_bg))

        # Sparse dot matrix cached once per (size, dpr, theme) instead of redrawing 700+ ellipses every frame.
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor(pal.stage_grid)))
        step = 24
        for gx in range(step, w, step):
            for gy in range(step, h, step):
                p.drawEllipse(QPointF(gx, gy), 1.0, 1.0)

        cx, cy = w / 2.0, h / 2.0 - 44.0
        tile = QRectF(cx - 24, cy - 24, 48, 48)
        p.setBrush(QBrush(QColor("#171A23")))
        p.setPen(QPen(QColor("#2B3040"), 1.0))
        p.drawRoundedRect(tile, 12, 12)

        p.setPen(QPen(QColor("#DFB65C"), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            bx = cx + sx * 10.5
            by = cy + sy * 10.5
            bp = QPainterPath()
            bp.moveTo(bx - sx * 5.0, by)
            bp.lineTo(bx, by)
            bp.lineTo(bx, by - sy * 5.0)
            p.drawPath(bp)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor("#DFB65C")))
        p.drawEllipse(QPointF(cx, cy), 3.0, 3.0)

        title_font = QFont("Microsoft YaHei UI", 11)
        title_font.setBold(True)
        p.setFont(title_font)
        p.setPen(QColor(pal.stage_text))
        p.drawText(QRectF(24, cy + 34, w - 48, 22), Qt.AlignmentFlag.AlignCenter, "尚未采集游戏画面")

        p.setFont(QFont("Microsoft YaHei UI", 9))
        p.setPen(QColor(pal.stage_muted))
        p.drawText(
            QRectF(28, cy + 58, w - 56, 22),
            Qt.AlignmentFlag.AlignCenter,
            "支持 Windows 窗口采集 · 游戏无需置顶即可实时预览识别锚点",
        )
        p.restore()

        p.setPen(QPen(QColor(pal.stage_border), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(outer, 10, 10)
        p.end()

        self._empty_cache = (key, pm)
        return pm

    def _get_scaled_frame(self, draw_w: float, draw_h: float, dpr: float) -> QPixmap:
        assert self._pixmap is not None and self._packet is not None
        pw = max(1, round(draw_w * dpr))
        ph = max(1, round(draw_h * dpr))
        key = (id(self._packet), pw, ph, dpr)
        if self._scaled_cache is not None and self._scaled_cache[0] == key:
            return self._scaled_cache[1]
        scaled = self._pixmap.scaled(
            pw,
            ph,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        scaled.setDevicePixelRatio(dpr)
        self._scaled_cache = (key, scaled)
        return scaled

    def _draw_tag(
        self,
        p: QPainter,
        x: float,
        y: float,
        text: str,
        accent: QColor,
        placed: list[QRectF],
        *,
        above: bool = True,
    ) -> None:
        p.setFont(self._tag_font)
        fm = self._tag_fm
        dot_space = 13.0
        tw = fm.horizontalAdvance(text) + dot_space + 14.0
        th = fm.height() + 7.0
        tx = max(8.0, min(self.width() - tw - 8.0, x - tw / 2.0))
        ty = (y - th - 6.0) if above else (y + 6.0)
        ty = max(8.0, min(self.height() - th - 8.0, ty))
        rect = QRectF(tx, ty, tw, th)

        for _ in range(4):
            hit = next((r for r in placed if r.intersects(rect.adjusted(-2, -2, 2, 2))), None)
            if hit is None:
                break
            if above:
                rect.moveTop(max(8.0, hit.top() - th - 4.0))
            else:
                rect.moveTop(min(self.height() - th - 8.0, hit.bottom() + 4.0))
        placed.append(rect)

        # Clean translucent dark glass pill with subtle white hairline + accent swatch dot
        p.setPen(QPen(QColor(255, 255, 255, 38), 1.0))
        p.setBrush(QBrush(QColor(15, 17, 23, 224)))
        p.drawRoundedRect(rect, 6, 6)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(accent))
        p.drawEllipse(QPointF(rect.left() + 9.0, rect.center().y()), 3.2, 3.2)

        p.setPen(QColor("#F3F5F9"))
        text_rect = QRectF(rect.left() + 17.0, rect.top(), rect.width() - 22.0, rect.height())
        p.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)

    def _draw_reticle(
        self,
        p: QPainter,
        x: float,
        y: float,
        radius: float,
        color: QColor,
        label: str,
        placed: list[QRectF],
        *,
        above: bool = True,
    ) -> None:
        # Soft halo + thin crisp ring
        p.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 26)))
        p.setPen(QPen(color, 1.6))
        p.drawEllipse(QPointF(x, y), radius, radius)

        # Subtle crosshair ticks
        tick = radius + 5.0
        gap = max(4.0, radius * 0.5)
        p.setPen(QPen(color, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(x - tick, y), QPointF(x - gap, y))
        p.drawLine(QPointF(x + gap, y), QPointF(x + tick, y))
        p.drawLine(QPointF(x, y - tick), QPointF(x, y - gap))
        p.drawLine(QPointF(x, y + gap), QPointF(x, y + tick))

        # Center point with dark ring
        p.setPen(QPen(QColor("#0D0E12"), 1.8))
        p.setBrush(QBrush(color))
        p.drawEllipse(QPointF(x, y), 3.2, 3.2)

        anchor_y = (y - radius - 4.0) if above else (y + radius + 4.0)
        self._draw_tag(p, x, anchor_y, label, color, placed, above=above)

    def paintEvent(self, event) -> None:  # noqa: N802
        pal = THEME.palette
        w, h = self.width(), self.height()
        dpr = max(1.0, float(self.devicePixelRatioF()))

        if self._pixmap is None or self._packet is None:
            p = QPainter(self)
            p.drawPixmap(0, 0, self._get_empty_pixmap(w, h, dpr, pal))
            p.end()
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        outer = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        clip = QPainterPath()
        clip.addRoundedRect(outer, 10, 10)
        p.save()
        p.setClipPath(clip)

        p.fillRect(outer, QColor(pal.stage_bg))

        # Aspect-fit game frame inside stage using cached scaled pixmap (no per-repaint resampling)
        pad = 2.0
        avail_w = max(1.0, w - 2.0 * pad)
        avail_h = max(1.0, h - 2.0 * pad)
        img_w = self._pixmap.width()
        img_h = self._pixmap.height()
        scale = min(avail_w / img_w, avail_h / img_h)
        draw_w = img_w * scale
        draw_h = img_h * scale
        ox = (w - draw_w) / 2.0
        oy = (h - draw_h) / 2.0
        scaled_pm = self._get_scaled_frame(draw_w, draw_h, dpr)
        p.drawPixmap(QPointF(ox, oy), scaled_pm)

        if self._show_overlays:
            ov = self._packet.overlay
            sx = draw_w / max(1, self._packet.source_width)
            sy = draw_h / max(1, self._packet.source_height)

            def map_pt(pt: tuple[int, int]) -> tuple[float, float]:
                return ox + pt[0] * sx, oy + pt[1] * sy

            def map_box(x: int, y: int, bw: int, bh: int) -> QRectF:
                return QRectF(ox + x * sx, oy + y * sy, bw * sx, bh * sy)

            placed: list[QRectF] = []

            # Bottom-left minimal glass pill
            iface_map = {"shop": "黑市商店", "board": "Lv.11 棋盘", "unknown": "未识别界面"}
            gold_str = f"金币 {ov.gold:,}" if ov.gold is not None else "金币 —"
            hud_text = f"{iface_map.get(ov.interface, ov.interface)}  ·  {gold_str}  ·  {self._packet.captured_at}"
            p.setFont(self._tag_font)
            pill_w = self._tag_fm.horizontalAdvance(hud_text) + 20.0
            pill = QRectF(ox + 10.0, oy + draw_h - 32.0, pill_w, 22.0)
            p.setBrush(QBrush(QColor(15, 17, 23, 220)))
            p.setPen(QPen(QColor(255, 255, 255, 36), 1.0))
            p.drawRoundedRect(pill, 6, 6)
            p.setPen(QColor("#F3F5F9"))
            p.drawText(pill, Qt.AlignmentFlag.AlignCenter, hud_text)
            placed.append(pill)

            if ov.shop_title is not None:
                m = ov.shop_title
                rect = map_box(m.x, m.y, m.w, m.h)
                c = QColor("#9887EF")
                p.setBrush(QBrush(QColor(c.red(), c.green(), c.blue(), 26)))
                p.setPen(QPen(c, 1.5))
                p.drawRoundedRect(rect, 4, 4)
                self._draw_tag(p, rect.center().x(), rect.top(), f"黑市主理人 {m.score:.2f}", c, placed, above=True)

            if ov.offer is not None:
                px, py = map_pt(ov.offer)
                self._draw_reticle(p, px, py, 19.0, QColor("#ECC978"), "完美投影仪 · 9金", placed, above=True)

            if ov.refresh is not None:
                px, py = map_pt(ov.refresh)
                self._draw_reticle(p, px, py, 13.0, QColor("#00A888"), "刷新商品", placed, above=False)

            if ov.market_entry is not None:
                px, py = map_pt(ov.market_entry)
                self._draw_reticle(p, px, py, 13.0, QColor("#9887EF"), "黑市入口", placed, above=True)

            if ov.target is not None:
                px, py = map_pt(ov.target)
                self._draw_reticle(p, px, py, 20.0, QColor("#F87171"), "复制目标", placed, above=True)

            if ov.sell is not None:
                px, py = map_pt(ov.sell)
                self._draw_reticle(p, px, py, 15.0, QColor("#F59E0B"), "出售区", placed, above=True)

            if ov.projector is not None:
                m = ov.projector
                rect = map_box(m.x, m.y, m.w, m.h)
                c = QColor("#ECC978")
                p.setBrush(QBrush(QColor(c.red(), c.green(), c.blue(), 34)))
                p.setPen(QPen(c, 1.8))
                p.drawRoundedRect(rect, 4, 4)
                qty_txt = f"×{ov.projector_qty}" if ov.projector_qty is not None else "数量?"
                self._draw_tag(p, rect.center().x(), rect.top(), f"投影仪 {qty_txt}", c, placed, above=True)

            if ov.slots:
                box_w = max(14.0, 62.0 * (draw_w / 1600.0))
                box_h = max(18.0, 80.0 * (draw_h / 900.0))
                p.setFont(self._tag_font)
                for idx, slot in enumerate(ov.slots, 1):
                    cx, cy = map_pt(slot.point)
                    rect = QRectF(cx - box_w / 2.0, cy - box_h / 2.0, box_w, box_h)
                    if slot.occupied:
                        c = QColor("#ECC978")
                        p.setBrush(QBrush(QColor(c.red(), c.green(), c.blue(), 38)))
                        p.setPen(QPen(c, 1.6))
                    else:
                        c = QColor("#7B849B")
                        p.setBrush(QBrush(QColor(15, 17, 23, 80)))
                        p.setPen(QPen(c, 1.0))
                    p.drawRoundedRect(rect, 4, 4)
                    p.setPen(QColor("#F3F5F9") if slot.occupied else QColor("#A6ADBF"))
                    p.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(idx))

            if ov.reserve_full:
                banner = QRectF(ox + draw_w * 0.28, oy + 14.0, draw_w * 0.44, 28.0)
                p.setBrush(QBrush(QColor(220, 60, 61, 224)))
                p.setPen(QPen(QColor("#FCA5A5"), 1.0))
                p.drawRoundedRect(banner, 7, 7)
                p.setFont(self._banner_font)
                p.setPen(QColor("#FFFFFF"))
                p.drawText(banner, Qt.AlignmentFlag.AlignCenter, "检测到：备战席已满，无法投影")

        p.restore()
        p.setPen(QPen(QColor(pal.stage_border), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(outer, 10, 10)
        p.end()
