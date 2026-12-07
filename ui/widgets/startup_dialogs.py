"""Polished, theme-aware startup dialogs for usage consent and first-use guidance."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui.icons import make_icon, render_pixmap
from ui.theme import THEME, Palette, apply_window_chrome, build_app_icon


def _make_text_label(
    text: str,
    *,
    color: str,
    font_size: int = 12,
    rich: bool = False,
    line_height: int = 138,
) -> QLabel:
    if rich:
        lbl = QLabel(f'<p style="margin:0; line-height:{line_height}%;">{text}</p>')
        lbl.setTextFormat(Qt.TextFormat.RichText)
    else:
        lbl = QLabel(text)
        lbl.setTextFormat(Qt.TextFormat.PlainText)
    lbl.setWordWrap(True)
    lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
    lbl.setStyleSheet(
        f"color: {color}; font-size: {font_size}px; border: none; background: transparent;"
    )
    return lbl


def _make_header(
    *,
    icon_name: str,
    title: str,
    subtitle: str,
    badge_text: str,
    badge_variant: str,
    pal: Palette,
) -> QFrame:
    header = QFrame()
    header.setObjectName("DialogHeader")
    hl = QHBoxLayout(header)
    hl.setContentsMargins(22, 16, 22, 15)
    hl.setSpacing(13)

    icon_box = QLabel()
    icon_box.setFixedSize(40, 40)
    icon_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
    icon_box.setStyleSheet(
        f"background-color: {pal.accent_surface};"
        f"border: 1px solid {pal.accent_border};"
        "border-radius: 10px;"
    )
    icon_box.setPixmap(render_pixmap(icon_name, pal.accent_text, 20, stroke=1.8))
    hl.addWidget(icon_box, 0, Qt.AlignmentFlag.AlignVCenter)

    col = QVBoxLayout()
    col.setContentsMargins(0, 0, 0, 0)
    col.setSpacing(3)

    title_row = QHBoxLayout()
    title_row.setContentsMargins(0, 0, 0, 0)
    title_row.setSpacing(10)

    title_lbl = QLabel(title)
    title_lbl.setStyleSheet(
        f"color: {pal.text_primary}; font-size: 15px; font-weight: 700; border: none; background: transparent;"
    )
    title_row.addWidget(title_lbl)
    title_row.addStretch(1)

    badge = QLabel(badge_text)
    badge.setProperty("badge", badge_variant)
    title_row.addWidget(badge, 0, Qt.AlignmentFlag.AlignVCenter)
    col.addLayout(title_row)

    sub_lbl = _make_text_label(subtitle, color=pal.text_secondary, font_size=12)
    col.addWidget(sub_lbl)

    hl.addLayout(col, 1)
    return header


class _StartupDialogBase(QDialog):
    """Shared chrome & sizing behavior for startup modal dialogs."""

    def __init__(self, *, title: str, width: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pal = THEME.palette
        self._target_width = width
        self.setObjectName("StartupDialog")
        self.setWindowTitle(title)
        self.setWindowIcon(build_app_icon(64, dark=self._pal.is_dark))
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint)
        self.setModal(True)

    def _finalize_size(self) -> None:
        self.setFixedWidth(self._target_width)
        self.ensurePolished()
        if self.layout() is not None:
            self.layout().activate()
            hint_h = self.layout().totalHeightForWidth(self._target_width)
            if hint_h <= 0:
                hint_h = self.sizeHint().height()
            self.setFixedSize(self._target_width, hint_h)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        apply_window_chrome(int(self.winId()), THEME.palette)


class UsageAgreementDialog(_StartupDialogBase):
    """Structured opt-in dialog explaining minimal anonymous usage statistics."""

    def __init__(
        self,
        destination: tuple[str, int] | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(title="使用数据统计协议", width=568, parent=parent)
        self._destination = destination
        pal = self._pal

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(
            _make_header(
                icon_name="shield",
                title="使用数据统计协议",
                subtitle="为了解打开软件的设备数、打开次数与使用时长，本软件仅在你同意后记录以下数据。",
                badge_text="使用统计",
                badge_variant="accent",
                pal=pal,
            )
        )

        body = QWidget()
        body.setObjectName("TransparentBox")
        bl = QVBoxLayout(body)
        bl.setContentsMargins(20, 15, 20, 15)
        bl.setSpacing(11)

        bl.addWidget(self._build_scope_card(pal))
        bl.addWidget(self._build_privacy_banner(pal))
        bl.addWidget(self._build_transport_card(pal))
        root.addWidget(body)

        root.addWidget(self._build_footer(pal))
        self._finalize_size()

    def _build_scope_card(self, pal: Palette) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 13, 16, 13)
        cl.setSpacing(10)

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(7)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(render_pixmap("history", pal.accent_text, 14, stroke=1.9))
        icon_lbl.setStyleSheet("border: none; background: transparent;")
        head.addWidget(icon_lbl)

        title_lbl = QLabel("记录内容")
        title_lbl.setProperty("role", "card-title")
        head.addWidget(title_lbl)
        head.addStretch(1)

        count_lbl = QLabel("仅 3 项字段")
        count_lbl.setProperty("role", "muted")
        head.addWidget(count_lbl)
        cl.addLayout(head)

        line = QFrame()
        line.setObjectName("Hairline")
        cl.addWidget(line)

        emphasis = f"color: {pal.text_primary}; font-weight: 600;"
        items = (
            (
                "本软件专用设备编号",
                f"在本机由 Windows 系统标识单向哈希生成，用于设备去重；升级不变，"
                f'<span style="{emphasis}">原始标识绝不上传</span>。',
            ),
            (
                "随机启动编号",
                "每次进入主界面时随机生成，用于统计打开次数并关联当次退出记录。",
            ),
            (
                "单次使用时长",
                "记录进入主界面至正常退出的时长（秒，含闲置）；若程序异常关闭，仅计打开次数，不计时长。",
            ),
        )

        rows_layout = QVBoxLayout()
        rows_layout.setContentsMargins(0, 0, 0, 0)
        rows_layout.setSpacing(10)
        for tag_text, desc_html in items:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(11)

            tag = QLabel(tag_text)
            tag.setFixedWidth(92)
            tag.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tag.setStyleSheet(
                f"background-color: {pal.bg_elevated};"
                f"color: {pal.text_primary};"
                f"border: 1px solid {pal.border};"
                "border-radius: 6px;"
                "padding: 2px 6px;"
                "font-size: 11px;"
                "font-weight: 600;"
            )
            row.addWidget(tag, 0, Qt.AlignmentFlag.AlignTop)

            desc = _make_text_label(desc_html, color=pal.text_secondary, font_size=12, rich=True, line_height=138)
            row.addWidget(desc, 1)
            rows_layout.addLayout(row)

        cl.addLayout(rows_layout)
        return card

    def _build_privacy_banner(self, pal: Palette) -> QFrame:
        banner = QFrame()
        banner.setObjectName("GoodBanner")
        hl = QHBoxLayout(banner)
        hl.setContentsMargins(14, 11, 15, 11)
        hl.setSpacing(11)

        icon_lbl = QLabel()
        icon_lbl.setPixmap(render_pixmap("shield", pal.good_text, 18, stroke=1.9))
        icon_lbl.setStyleSheet("border: none; background: transparent; padding-top: 1px;")
        hl.addWidget(icon_lbl, 0, Qt.AlignmentFlag.AlignTop)

        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)

        title = QLabel("隐私承诺 · 绝不采集以下信息")
        title.setStyleSheet(
            f"color: {pal.good_text}; font-size: 12px; font-weight: 700; border: none; background: transparent;"
        )
        col.addWidget(title)

        desc = _make_text_label(
            "不会采集游戏账号、游戏 UID、角色与对局数据、游戏内操作、屏幕截图或运行日志；"
            "统计记录本身不含个人身份信息及具体时间戳。",
            color=pal.text_primary,
            font_size=12,
            rich=True,
            line_height=138,
        )
        col.addWidget(desc)
        hl.addLayout(col, 1)
        return banner

    def _build_transport_card(self, pal: Palette) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 12, 16, 12)
        cl.setSpacing(8)

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(7)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(render_pixmap("lock", pal.text_secondary, 14, stroke=1.9))
        icon_lbl.setStyleSheet("border: none; background: transparent;")
        head.addWidget(icon_lbl)

        title_lbl = QLabel("传输与存储")
        title_lbl.setProperty("role", "card-title")
        head.addWidget(title_lbl)
        head.addStretch(1)

        mode_badge = QLabel("HTTPS 加密上传" if self._destination else "仅限本机保存")
        mode_badge.setProperty("badge", "neutral")
        head.addWidget(mode_badge)
        cl.addLayout(head)

        if self._destination is not None:
            note = _make_text_label(
                "数据通过 HTTPS 加密发送至软件发布者配置的统计服务；若网络异常导致发送失败，"
                "将暂存于本机并在后续启动时重试，发送成功后自动清理暂存。",
                color=pal.text_secondary,
                font_size=12,
                rich=True,
                line_height=138,
            )
            cl.addWidget(note)
        else:
            note = _make_text_label(
                "当前版本未配置远程统计服务，上述记录仅保存在本机，不会上传至任何服务器；"
                "若后续启用或更换统计服务地址，程序会重新征得您的同意。",
                color=pal.text_secondary,
                font_size=12,
                rich=True,
                line_height=138,
            )
            cl.addWidget(note)

        return card

    def _build_footer(self, pal: Palette) -> QFrame:
        footer = QFrame()
        footer.setObjectName("DialogFooter")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(20, 13, 20, 14)
        fl.setSpacing(10)

        hint = QLabel("同意后才开始记录；拒绝或关闭窗口将退出程序。")
        hint.setProperty("role", "muted")
        fl.addWidget(hint, 1)

        self._refuse_btn = QPushButton("拒绝并退出")
        self._refuse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._refuse_btn.setMinimumWidth(98)
        # Keep Reject as default button so pressing Enter accidentally never grants silent opt-in.
        self._refuse_btn.setAutoDefault(True)
        self._refuse_btn.setDefault(True)
        self._refuse_btn.clicked.connect(self.reject)
        fl.addWidget(self._refuse_btn)

        self._agree_btn = QPushButton("同意并继续")
        self._agree_btn.setProperty("variant", "primary")
        self._agree_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._agree_btn.setIcon(make_icon("check", pal.text_on_accent, 14, stroke=2.2))
        self._agree_btn.setIconSize(QSize(14, 14))
        self._agree_btn.setMinimumWidth(116)
        self._agree_btn.setAutoDefault(False)
        self._agree_btn.setDefault(False)
        self._agree_btn.clicked.connect(self.accept)
        fl.addWidget(self._agree_btn)

        return footer


class FirstUseNoticeDialog(_StartupDialogBase):
    """Structured checklist dialog shown once before entering the main window."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(title="首次使用提示", width=516, parent=parent)
        pal = self._pal

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(
            _make_header(
                icon_name="sparkle",
                title="首次使用提示",
                subtitle="启动自动刷金前，请确认游戏设置符合以下 4 项提醒。",
                badge_text="使用前必看",
                badge_variant="warning",
                pal=pal,
            )
        )

        body = QWidget()
        body.setObjectName("TransparentBox")
        bl = QVBoxLayout(body)
        bl.setContentsMargins(20, 15, 20, 15)
        bl.setSpacing(10)

        tips = (
            (
                "1",
                "将「黑市主理人」羁绊排在列表第一位",
                "必须",
                "error",
                "须位于左侧羁绊列表首位，否则无法正常打开黑市，自动刷金不会生效。",
            ),
            (
                "2",
                "不要保留有晶矿",
                "必须",
                "error",
                "请提前用掉或清空晶矿，否则自动操作过程中容易发生误触并导致失败。",
            ),
            (
                "3",
                "将阿哈放在前台最右侧",
                "推荐",
                "accent",
                "建议给阿哈带上「30% 额外获得」的光环，否则会降低刷金效率。",
            ),
            (
                "4",
                "尽量让投影仪位于装备栏最左侧",
                "推荐",
                "accent",
                "先清空，再退出重进，投影仪就会在最左侧。",
            ),
        )
        for number, title, badge_text, tone, desc in tips:
            bl.addWidget(self._build_tip_card(number, title, badge_text, tone, desc, pal))

        root.addWidget(body)
        root.addWidget(self._build_footer(pal))
        self._finalize_size()

    def _build_tip_card(
        self,
        number: str,
        title: str,
        badge_text: str,
        tone: str,
        desc: str,
        pal: Palette,
    ) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        hl = QHBoxLayout(card)
        hl.setContentsMargins(15, 12, 15, 12)
        hl.setSpacing(13)

        if tone == "error":
            num_bg, num_border, num_fg = pal.error_surface, pal.error_border, pal.error_text
        else:
            num_bg, num_border, num_fg = pal.accent_surface, pal.accent_border, pal.accent_text

        num_lbl = QLabel(number)
        num_lbl.setFixedSize(28, 28)
        num_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        num_lbl.setStyleSheet(
            f"background-color: {num_bg};"
            f"color: {num_fg};"
            f"border: 1px solid {num_border};"
            "border-radius: 8px;"
            "font-size: 13px;"
            "font-weight: 700;"
        )
        hl.addWidget(num_lbl, 0, Qt.AlignmentFlag.AlignTop)

        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(8)

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(
            f"color: {pal.text_primary}; font-size: 13px; font-weight: 700; border: none; background: transparent;"
        )
        title_lbl.setWordWrap(True)
        top.addWidget(title_lbl, 1)

        badge = QLabel(badge_text)
        badge.setProperty("badge", tone)
        top.addWidget(badge, 0, Qt.AlignmentFlag.AlignVCenter)
        col.addLayout(top)

        desc_lbl = _make_text_label(desc, color=pal.text_secondary, font_size=12)
        col.addWidget(desc_lbl)

        hl.addLayout(col, 1)
        return card

    def _build_footer(self, pal: Palette) -> QFrame:
        footer = QFrame()
        footer.setObjectName("DialogFooter")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(20, 13, 20, 14)
        fl.setSpacing(10)

        hint = QLabel("此提示仅在首次启动时显示。")
        hint.setProperty("role", "muted")
        fl.addWidget(hint, 1)

        self._confirm_btn = QPushButton("我知道了")
        self._confirm_btn.setProperty("variant", "primary")
        self._confirm_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._confirm_btn.setIcon(make_icon("check", pal.text_on_accent, 14, stroke=2.2))
        self._confirm_btn.setIconSize(QSize(14, 14))
        self._confirm_btn.setMinimumWidth(112)
        self._confirm_btn.setDefault(True)
        self._confirm_btn.clicked.connect(self.accept)
        fl.addWidget(self._confirm_btn)

        return footer
