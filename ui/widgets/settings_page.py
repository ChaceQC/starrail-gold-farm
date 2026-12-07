"""Clean, human-centered Settings page: Theme switcher, Stop targets, Timing presets, and Diagnostic tiles."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from farm import (
    ACTION_RETRIES,
    COPY_ANIMATION_PAUSE,
    COPY_BATCH_SELL_INTERVAL,
    CYCLE_PROJECTOR_BATCH,
    POLL_INTERVAL,
    PROJECTOR_RECHECK_PAUSE,
    SELL_FULL_CHECK_INTERVAL,
    SELL_FULL_CHECK_ROUNDS,
    SELL_PANEL_TIMEOUT,
    SELL_RECHECK_PAUSE,
    SHOP_REFRESH_RELEASE_PAUSE,
    SHOP_REFRESH_SETTLE,
    SHOP_SAMPLE_GAP,
)
from metrics import MetricsStore, format_eta
from ui.icons import make_icon, render_pixmap
from ui.settings import SETTINGS_PATH, UiSettings
from ui.theme import THEME, Palette
from ui.widgets.controls import CleanDoubleSpinBox, CleanSpinBox, SegmentedControl
from ui.widgets.toggle import ToggleSwitch

# Curated timing presets (values in seconds; retries/rounds in count)
_TIMING_PRESETS: dict[str, dict[str, float | int]] = {
    "fast": {
        "poll_interval": 0.01,
        "action_retries": 3,
        "shop_refresh_settle": 0.20,
        "shop_sample_gap": 0.05,
        "shop_refresh_release_pause": 0.02,
        "copy_animation_pause": 0.07,
        "projector_recheck_pause": 0.25,
        "sell_full_check_interval": 0.40,
        "sell_full_check_rounds": 3,
        "sell_recheck_pause": 0.60,
        "sell_panel_timeout": 1.0,
    },
    "balanced": {
        "poll_interval": POLL_INTERVAL,
        "action_retries": ACTION_RETRIES,
        "shop_refresh_settle": SHOP_REFRESH_SETTLE,
        "shop_sample_gap": SHOP_SAMPLE_GAP,
        "shop_refresh_release_pause": SHOP_REFRESH_RELEASE_PAUSE,
        "copy_animation_pause": COPY_ANIMATION_PAUSE,
        "projector_recheck_pause": PROJECTOR_RECHECK_PAUSE,
        "sell_full_check_interval": SELL_FULL_CHECK_INTERVAL,
        "sell_full_check_rounds": SELL_FULL_CHECK_ROUNDS,
        "sell_recheck_pause": SELL_RECHECK_PAUSE,
        "sell_panel_timeout": SELL_PANEL_TIMEOUT,
    },
    "safe": {
        "poll_interval": 0.02,
        "action_retries": 5,
        "shop_refresh_settle": 0.36,
        "shop_sample_gap": 0.10,
        "shop_refresh_release_pause": 0.05,
        "copy_animation_pause": 0.14,
        "projector_recheck_pause": 0.45,
        "sell_full_check_interval": 0.60,
        "sell_full_check_rounds": 4,
        "sell_recheck_pause": 1.10,
        "sell_panel_timeout": 1.8,
    },
}


def _hairline() -> QFrame:
    line = QFrame()
    line.setObjectName("Hairline")
    return line


def _setting_row(title: str, desc: str, control: QWidget, *, tooltip: str = "") -> QWidget:
    row_w = QWidget()
    row_w.setObjectName("SettingRow")
    if tooltip:
        row_w.setToolTip(tooltip)
    hl = QHBoxLayout(row_w)
    hl.setContentsMargins(0, 6, 0, 6)
    hl.setSpacing(16)

    text_col = QVBoxLayout()
    text_col.setContentsMargins(0, 0, 0, 0)
    text_col.setSpacing(2)
    t_lbl = QLabel(title)
    t_lbl.setProperty("role", "setting-title")
    text_col.addWidget(t_lbl)
    if desc:
        d_lbl = QLabel(desc)
        d_lbl.setProperty("role", "muted")
        d_lbl.setWordWrap(True)
        text_col.addWidget(d_lbl)
    hl.addLayout(text_col, 1)
    hl.addWidget(control, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return row_w


class _ToolTile(QFrame):
    """Structured diagnostic action card with icon, title, concise description, and action button."""

    clicked = Signal()

    def __init__(
        self,
        icon_name: str,
        title: str,
        desc: str,
        btn_text: str,
        *,
        variant: str = "default",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ToolTile")
        self._icon_name = icon_name
        self._variant = variant

        hl = QHBoxLayout(self)
        hl.setContentsMargins(14, 12, 14, 12)
        hl.setSpacing(12)

        self._icon_box = QLabel()
        self._icon_box.setFixedSize(36, 36)
        self._icon_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hl.addWidget(self._icon_box, 0, Qt.AlignmentFlag.AlignTop)

        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(3)
        t_lbl = QLabel(title)
        t_lbl.setProperty("role", "card-title")
        d_lbl = QLabel(desc)
        d_lbl.setProperty("role", "muted")
        d_lbl.setWordWrap(True)
        col.addWidget(t_lbl)
        col.addWidget(d_lbl)
        hl.addLayout(col, 1)

        self._btn = QPushButton(btn_text)
        if variant == "warning":
            self._btn.setProperty("variant", "warning")
        self._btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn.clicked.connect(self.clicked.emit)
        hl.addWidget(self._btn, 0, Qt.AlignmentFlag.AlignVCenter)

        self._apply_theme(THEME.palette)
        THEME.theme_changed.connect(self._apply_theme)

    def set_enabled(self, enabled: bool) -> None:
        self._btn.setEnabled(enabled)

    def _apply_theme(self, pal: Palette) -> None:
        if self._variant == "warning":
            bg = pal.warning_surface
            bd = pal.warning_border
            ic = pal.warning_text
        else:
            bg = pal.bg_elevated
            bd = pal.border
            ic = pal.accent_text
        self._icon_box.setStyleSheet(
            f"background-color: {bg}; border: 1px solid {bd}; border-radius: 9px;"
        )
        self._icon_box.setPixmap(render_pixmap(self._icon_name, ic, 18))


class SettingsPageWidget(QWidget):
    settings_changed = Signal(object)  # UiSettings
    theme_mode_requested = Signal(str)  # "dark" | "light" | "system"
    capture_refresh_requested = Signal()
    background_probe_requested = Signal()
    relaunch_admin_requested = Signal()
    reset_metrics_requested = Signal()

    def __init__(
        self,
        settings: UiSettings,
        project_dir: Path,
        parent: QWidget | None = None,
        *,
        settings_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._settings_path = settings_path or SETTINGS_PATH
        self._project_dir = project_dir
        self._loading = False
        self._busy = False
        self._advanced_open = False
        self._adv_built = False
        self._last_metrics_texts: tuple[str, str] = ("", "")

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(200)
        self._save_timer.timeout.connect(self._flush_settings_save)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        # Keep the slim 8px vertical scrollbar space reserved so first reveal doesn't reflow wrapped labels twice.
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        outer.addWidget(scroll)

        body = QWidget()
        body.setObjectName("TransparentBox")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 6, 8)
        layout.setSpacing(14)
        scroll.setWidget(body)

        # Row 1: Two balanced cards (Appearance & HUD | Stop Conditions)
        top_grid = QGridLayout()
        top_grid.setSpacing(14)

        # Card 1: Appearance & Floating HUD
        appear_card = QFrame()
        appear_card.setObjectName("Card")
        al = QVBoxLayout(appear_card)
        al.setContentsMargins(18, 16, 18, 14)
        al.setSpacing(6)
        al.addWidget(self._section_header("外观与悬浮监控条", "支持深浅主题即时切换；悬浮条采用不抢焦点置顶机制"))
        al.addSpacing(4)

        self._theme_seg = SegmentedControl(
            [("system", "跟随系统", "monitor"), ("light", "浅色", "sun"), ("dark", "深色", "moon")],
            initial=settings.theme_mode,
        )
        self._theme_seg.value_changed.connect(self._on_theme_selected)
        al.addWidget(_setting_row("界面主题", "立即应用于主窗口、图表与悬浮监控条", self._theme_seg))
        al.addWidget(_hairline())

        self._cb_hud = ToggleSwitch()
        al.addWidget(_setting_row("自动运行时显示悬浮监控条", "单屏挂机推荐开启，置顶显示且绝不抢占游戏焦点", self._cb_hud))
        al.addWidget(_hairline())

        self._cb_overlays = ToggleSwitch()
        al.addWidget(_setting_row("预览画面绘制识别标注框", "在实时画面中叠加显示锚点、投影仪与 9 格备战席", self._cb_overlays))
        al.addWidget(_hairline())

        op_wrap = QWidget()
        op_wrap.setObjectName("OpacityWrap")
        op_row = QHBoxLayout(op_wrap)
        op_row.setContentsMargins(0, 0, 0, 0)
        op_row.setSpacing(10)
        self._hud_opacity = QSlider(Qt.Orientation.Horizontal)
        self._hud_opacity.setRange(55, 100)
        self._hud_opacity.setFixedWidth(148)
        self._hud_opacity_lbl = QLabel("82%")
        self._hud_opacity_lbl.setProperty("role", "mono")
        self._hud_opacity_lbl.setFixedWidth(36)
        self._hud_opacity_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        op_row.addWidget(self._hud_opacity)
        op_row.addWidget(self._hud_opacity_lbl)
        al.addWidget(_setting_row("悬浮监控条透明度", "调整游戏叠加层的不透明度", op_wrap))
        al.addWidget(_hairline())

        self._watch_fps = CleanSpinBox(width=104)
        self._watch_fps.setRange(1, 15)
        self._watch_fps.setSuffix(" FPS")
        al.addWidget(_setting_row("实时监视帧率", "仅影响只读预览刷新频率，不影响挂机识别速度", self._watch_fps))

        top_grid.addWidget(appear_card, 0, 0)

        # Card 2: Run Strategy, Stop Conditions & Diagnostics
        stop_card = QFrame()
        stop_card.setObjectName("Card")
        sl = QVBoxLayout(stop_card)
        sl.setContentsMargins(18, 16, 18, 14)
        sl.setSpacing(6)

        stop_hdr = QHBoxLayout()
        stop_hdr.setSpacing(8)
        stop_hdr.addWidget(
            self._section_header(
                "运行策略与自动停机",
                f"循环每轮买 {CYCLE_PROJECTOR_BATCH} 个；F7 暂停/继续，F8 急停",
            ),
            1,
        )
        self._busy_lock_badge = QLabel("运行中已锁定")
        self._busy_lock_badge.setProperty("badge", "warning")
        self._busy_lock_badge.setToolTip("自动运行期间已锁定运行参数，停止运行后可修改")
        self._busy_lock_badge.setVisible(False)
        stop_hdr.addWidget(self._busy_lock_badge, 0, Qt.AlignmentFlag.AlignTop)
        sl.addLayout(stop_hdr)
        sl.addSpacing(4)

        self._run_mode_seg = SegmentedControl(
            [
                ("sell_first", "先清库存"),
                ("cycle", "完整循环"),
                ("sell_only", "仅变现"),
                ("buy_only", "仅采购"),
            ],
            initial=settings.run_mode,
            compact=True,
        )
        self._run_mode_seg.value_changed.connect(self._on_run_mode_selected)
        sl.addWidget(
            _setting_row(
                "运行模式",
                "「先清库存」会先卖掉背包现有投影仪再进黑市；「仅变现」只清库存绝不买货",
                self._run_mode_seg,
            )
        )
        sl.addWidget(_hairline())

        self._max_purchases = CleanSpinBox(width=136)
        self._max_purchases.setRange(0, 99999)
        self._max_purchases.setSingleStep(50)
        self._max_purchases.setSpecialValueText("不额外限制")
        self._max_purchases.setSuffix(" 次/轮")
        sl.addWidget(
            _setting_row(
                "单轮最大采购次数",
                "可进一步限制每轮黑市下单次数；设为 0 时只按运行模式的规则采购",
                self._max_purchases,
            )
        )
        sl.addWidget(_hairline())

        self._copy_batch_sell_interval = CleanSpinBox(width=132)
        self._copy_batch_sell_interval.setRange(1, 2_147_483_647)
        self._copy_batch_sell_interval.setSuffix(" 次")
        sl.addWidget(
            _setting_row(
                "每复制多少次卖清备战席",
                f"按成功复制计数，默认 {COPY_BATCH_SELL_INTERVAL} 次；卖清后继续用本轮库存",
                self._copy_batch_sell_interval,
            )
        )
        sl.addWidget(_hairline())

        self._copy_sell_interval = CleanSpinBox(width=132)
        self._copy_sell_interval.setRange(0, 2_147_483_647)
        self._copy_sell_interval.setSpecialValueText("关闭")
        self._copy_sell_interval.setSuffix(" 次")
        sl.addWidget(
            _setting_row(
                "每复制多少次出售 1 位",
                "默认关闭；设定次数后，按成功复制的次数尝试出售备战席最左侧的角色",
                self._copy_sell_interval,
            )
        )
        sl.addWidget(_hairline())

        self._max_rounds = CleanSpinBox(width=132)
        self._max_rounds.setRange(0, 9999)
        self._max_rounds.setSpecialValueText("不限")
        self._max_rounds.setSuffix(" 轮")
        sl.addWidget(_setting_row("最大运行轮数", "每完成一次「采购 → 复制 → 清空备战席」计为 1 轮", self._max_rounds))
        sl.addWidget(_hairline())

        self._target_gold = CleanSpinBox(width=148)
        self._target_gold.setRange(0, 9_999_999)
        self._target_gold.setSingleStep(1000)
        self._target_gold.setSpecialValueText("不限")
        self._target_gold.setSuffix(" 金币")
        sl.addWidget(_setting_row("目标金币停机", "循环在用完本轮投影仪并售清后检查；清理已有库存时每次售清备战席检查", self._target_gold))
        sl.addWidget(_hairline())

        self._cb_pause_focus = ToggleSwitch()
        sl.addWidget(
            _setting_row(
                "游戏失焦时自动暂停",
                "切窗口或弹窗抢焦点时自动暂停（按 F7 恢复）；关闭则失焦立即停止",
                self._cb_pause_focus,
            )
        )
        sl.addWidget(_hairline())

        self._cb_err_shot = ToggleSwitch()
        sl.addWidget(
            _setting_row(
                "异常自动保存现场截图",
                "遇到金额不符或重试耗尽时将当帧保存到 debug_captures/（最多保留 30 张）",
                self._cb_err_shot,
            )
        )
        sl.addWidget(_hairline())

        self._cb_file_debug = ToggleSwitch()
        sl.addWidget(
            _setting_row(
                "写入详细 DEBUG 文件日志",
                "默认仅将 INFO+ 写入轮转日志（10 MB×3 份），排查时序问题时可按需开启",
                self._cb_file_debug,
            )
        )
        sl.addStretch(1)

        top_grid.addWidget(stop_card, 0, 1)
        top_grid.setColumnStretch(0, 10)
        top_grid.setColumnStretch(1, 11)
        layout.addLayout(top_grid)

        # Card 2.5: Rate Model Baseline & Cross-Session Pending Lot
        metrics_card = QFrame()
        metrics_card.setObjectName("Card")
        ml = QVBoxLayout(metrics_card)
        ml.setContentsMargins(18, 16, 18, 14)
        ml.setSpacing(8)

        mh = QHBoxLayout()
        mh.setSpacing(10)
        mh.addWidget(
            self._section_header(
                "刷金速率基线与跨会话账本",
                "预估使用同版实测的买卖耗时与单投影仪产出；未卖完库存的真实采购时间和成本会跨重启保留",
            ),
            1,
        )
        self._btn_reset_metrics = QPushButton("重置基线与账本")
        self._btn_reset_metrics.setProperty("variant", "ghost")
        self._btn_reset_metrics.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_reset_metrics.setToolTip("换新对局或更换复制目标角色时，可一键清零历史速率基线与未结清库存账本")
        self._btn_reset_metrics.clicked.connect(self.reset_metrics_requested.emit)
        mh.addWidget(self._btn_reset_metrics)
        ml.addLayout(mh)

        self._proj_per_buy = CleanSpinBox(width=142)
        self._proj_per_buy.setRange(0, 6)
        self._proj_per_buy.setSpecialValueText("自动 (默认3)")
        self._proj_per_buy.setSuffix(" 个/次")
        ml.addWidget(
            _setting_row(
                "单次购买获得投影仪数",
                "黑市点 1 次完美投影仪增加的背包数量；设为「自动」时默认按 3 个并在棋盘启动时自动校准",
                self._proj_per_buy,
            )
        )

        metrics_panel = QFrame()
        metrics_panel.setObjectName("InsetPanel")
        mpl = QVBoxLayout(metrics_panel)
        mpl.setContentsMargins(12, 9, 12, 9)
        mpl.setSpacing(4)
        self._metrics_baseline_lbl = QLabel("滚动实测基线：读取中...")
        self._metrics_baseline_lbl.setProperty("role", "secondary")
        self._metrics_baseline_lbl.setWordWrap(True)
        self._metrics_pending_lbl = QLabel("跨会话未结清库存账本：读取中...")
        self._metrics_pending_lbl.setProperty("role", "muted")
        self._metrics_pending_lbl.setWordWrap(True)
        mpl.addWidget(self._metrics_baseline_lbl)
        mpl.addWidget(self._metrics_pending_lbl)
        ml.addWidget(metrics_panel)
        layout.addWidget(metrics_card)

        # Card 3: Automation Timing Presets + Collapsible Advanced Tuning
        timing_card = QFrame()
        timing_card.setObjectName("Card")
        tml = QVBoxLayout(timing_card)
        tml.setContentsMargins(18, 16, 18, 14)
        tml.setSpacing(10)

        th = QHBoxLayout()
        th.setSpacing(10)
        th.addWidget(self._section_header("自动化时序与重试策略", "根据电脑帧率与动画流畅度选择预设；偶发识别超时建议切至「稳健防超时」"), 1)

        self._preset_seg = SegmentedControl(
            [("fast", "极速"), ("balanced", "标准推荐"), ("safe", "稳健防超时"), ("custom", "自定义")],
            initial="balanced",
        )
        self._preset_seg.value_changed.connect(self._on_preset_selected)
        th.addWidget(self._preset_seg)

        self._btn_reset = QPushButton("恢复默认")
        self._btn_reset.setProperty("variant", "ghost")
        self._btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_reset.clicked.connect(self._reset_defaults)
        th.addWidget(self._btn_reset)
        tml.addLayout(th)

        # Summary + collapsible trigger bar
        toggle_bar = QHBoxLayout()
        toggle_bar.setSpacing(8)
        self._timing_summary = QLabel("")
        self._timing_summary.setProperty("role", "muted")
        toggle_bar.addWidget(self._timing_summary, 1)

        self._btn_expand_adv = QPushButton("展开高级微调 (11 项)")
        self._btn_expand_adv.setProperty("variant", "ghost")
        self._btn_expand_adv.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_expand_adv.clicked.connect(self._toggle_advanced)
        toggle_bar.addWidget(self._btn_expand_adv)
        tml.addLayout(toggle_bar)

        # Advanced container built lazily on first expand so initial render & page switch stay snappy.
        self._adv_container = QWidget()
        self._adv_container.setObjectName("TransparentBox")
        self._adv_container.setVisible(False)
        tml.addWidget(self._adv_container)
        layout.addWidget(timing_card)

        # Card 4: Diagnostic & Utility Action Tiles (2x2)
        tools_card = QFrame()
        tools_card.setObjectName("Card")
        dl = QVBoxLayout(tools_card)
        dl.setContentsMargins(18, 16, 18, 16)
        dl.setSpacing(12)
        dl.addWidget(self._section_header("诊断与辅助工具", "用于排查特效遮挡、验证输入权限或快速定位项目文件"))

        tool_grid = QGridLayout()
        tool_grid.setSpacing(10)

        self._tile_refresh = _ToolTile(
            "camera",
            "刷新首帧截图诊断",
            "刷新一次黑市并保存动画后首帧至 refresh-after.png",
            "立即捕获",
        )
        self._tile_refresh.clicked.connect(self.capture_refresh_requested.emit)

        self._tile_probe = _ToolTile(
            "activity",
            "后台输入兼容检测",
            "不激活游戏窗口，检测后台黑市进出消息是否响应",
            "运行检测",
        )
        self._tile_probe.clicked.connect(self.background_probe_requested.emit)

        self._tile_admin = _ToolTile(
            "shield_alert",
            "以管理员身份重启",
            "若游戏以管理员运行，提权本程序以允许模拟点击",
            "提权重启",
            variant="warning",
        )
        self._tile_admin.clicked.connect(self.relaunch_admin_requested.emit)

        self._tile_dir = _ToolTile(
            "folder",
            "打开数据目录",
            "在资源管理器查看 farm.log、配置及离线诊断截图",
            "打开目录",
        )
        self._tile_dir.clicked.connect(lambda: os.startfile(str(self._project_dir)))

        tool_grid.addWidget(self._tile_refresh, 0, 0)
        tool_grid.addWidget(self._tile_probe, 0, 1)
        tool_grid.addWidget(self._tile_admin, 1, 0)
        tool_grid.addWidget(self._tile_dir, 1, 1)
        tool_grid.setColumnStretch(0, 1)
        tool_grid.setColumnStretch(1, 1)
        dl.addLayout(tool_grid)

        layout.addWidget(tools_card)
        layout.addStretch(1)

        self._load_into_widgets(settings)
        self._connect_signals()
        self._apply_theme(THEME.palette)
        THEME.theme_changed.connect(self._apply_theme)

    def _apply_theme(self, pal: Palette) -> None:
        chev = "chevron_up" if self._advanced_open else "chevron_down"
        self._btn_expand_adv.setIcon(make_icon(chev, pal.text_secondary, 14))
        self._btn_expand_adv.setIconSize(QSize(14, 14))
        self._btn_reset.setIcon(make_icon("refresh", pal.text_secondary, 13))
        self._btn_reset.setIconSize(QSize(13, 13))
        self._btn_reset_metrics.setIcon(make_icon("refresh", pal.text_secondary, 13))
        self._btn_reset_metrics.setIconSize(QSize(13, 13))

    def _ensure_advanced_built(self) -> None:
        if self._adv_built:
            return
        self._adv_built = True
        adv_l = QVBoxLayout(self._adv_container)
        adv_l.setContentsMargins(0, 4, 0, 0)
        adv_l.setSpacing(10)

        self._sp_poll = self._make_dspin(0.01, 0.50, 0.01, " s")
        self._sp_retries = CleanSpinBox(width=116)
        self._sp_retries.setRange(0, 10)
        self._sp_retries.setSuffix(" 次")
        self._sp_shop_settle = self._make_dspin(0.00, 0.80, 0.01, " s")
        self._sp_shop_gap = self._make_dspin(0.01, 0.30, 0.01, " s")
        self._sp_shop_release = self._make_dspin(0.02, 0.40, 0.01, " s")
        self._sp_copy_anim = self._make_dspin(0.01, 0.50, 0.01, " s")
        self._sp_proj_recheck = self._make_dspin(0.10, 1.50, 0.05, " s")
        self._sp_sell_full_interval = self._make_dspin(0.05, 5.00, 0.05, " s")
        self._sp_sell_full_rounds = CleanSpinBox(width=116)
        self._sp_sell_full_rounds.setRange(1, 10)
        self._sp_sell_full_rounds.setSuffix(" 轮")
        self._sp_sell_recheck = self._make_dspin(0.20, 3.0, 0.10, " s")
        self._sp_sell_panel = self._make_dspin(0.50, 5.0, 0.10, " s")

        groups = [
            (
                "通用轮询与重试",
                [
                    ("画面轮询间隔", "等待界面变化与购买扣款确认的单帧检测间隔", "POLL_INTERVAL", self._sp_poll),
                    ("操作最大重试次数", "点击或拖动未确认生效时的额外重试次数", "ACTION_RETRIES", self._sp_retries),
                ],
            ),
            (
                "黑市商店识别时序",
                [
            ("刷新特效稳定等待", "点击刷新后到抓取首帧的等待时长", "SHOP_REFRESH_SETTLE", self._sp_shop_settle),
            ("黑市补帧间隔", "首帧疑似时到补帧的最短间隔；标价被特效遮挡时，补帧最早在刷新后 0.4 秒", "SHOP_SAMPLE_GAP", self._sp_shop_gap),
                    ("黑市点击松手停留", "点击商品或刷新按钮松手后的停留时长（缩短可提速）", "SHOP_REFRESH_RELEASE_PAUSE", self._sp_shop_release),
                ],
            ),
            (
                "棋盘复制与出售时序",
                [
                    ("复制拖动间隔", "每次拖放投影仪后单帧检查满席与图标的等待", "COPY_ANIMATION_PAUSE", self._sp_copy_anim),
                    ("投影仪复查等待", "未检测到投影仪或数量异常时的复检等待", "PROJECTOR_RECHECK_PAUSE", self._sp_proj_recheck),
                    ("满席 9/9 检测间隔", "满席退出复制后每次单帧复检是否 9/9 的时间间隔", "SELL_FULL_CHECK_INTERVAL", self._sp_sell_full_interval),
                    ("满席 9/9 确认轮数", "连续检测到 9/9 满员达到该轮数才开始卖角色", "SELL_FULL_CHECK_ROUNDS", self._sp_sell_full_rounds),
                    ("出售区弹出超时", "首次提起角色定位左侧出售区坐标的等待超时", "SELL_PANEL_TIMEOUT", self._sp_sell_panel),
                    ("出售失败复查等待", "整批出售未减少时重定位待售行前的等待", "SELL_RECHECK_PAUSE", self._sp_sell_recheck),
                ],
            ),
        ]

        for group_title, items in groups:
            box = QFrame()
            box.setObjectName("InsetPanel")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(14, 10, 14, 10)
            bl.setSpacing(4)

            gt = QLabel(group_title)
            gt.setProperty("role", "card-title")
            bl.addWidget(gt)

            grid = QGridLayout()
            grid.setHorizontalSpacing(24)
            grid.setVerticalSpacing(6)
            for idx, (lbl, desc, const_name, widget) in enumerate(items):
                r = idx // 2
                c = idx % 2
                widget.setToolTip(f"对应参数：{const_name}")
                grid.addWidget(_setting_row(lbl, desc, widget, tooltip=f"对应 farm.py 常量：{const_name}"), r, c)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)
            bl.addLayout(grid)
            adv_l.addWidget(box)

        self._load_advanced_values(self._settings)
        for w in self._advanced_widgets():
            w.valueChanged.connect(self._emit_updated)
            w.setEnabled(not self._busy)

    def _advanced_widgets(self) -> tuple[QWidget, ...]:
        if not self._adv_built:
            return ()
        return (
            self._sp_poll,
            self._sp_retries,
            self._sp_shop_settle,
            self._sp_shop_gap,
            self._sp_shop_release,
            self._sp_copy_anim,
            self._sp_proj_recheck,
            self._sp_sell_full_interval,
            self._sp_sell_full_rounds,
            self._sp_sell_recheck,
            self._sp_sell_panel,
        )

    def _load_advanced_values(self, s: UiSettings) -> None:
        if not self._adv_built:
            return
        was_loading = self._loading
        self._loading = True
        self._sp_poll.setValue(s.poll_interval)
        self._sp_retries.setValue(s.action_retries)
        self._sp_shop_settle.setValue(s.shop_refresh_settle)
        self._sp_shop_gap.setValue(s.shop_sample_gap)
        self._sp_shop_release.setValue(s.shop_refresh_release_pause)
        self._sp_copy_anim.setValue(s.copy_animation_pause)
        self._sp_proj_recheck.setValue(s.projector_recheck_pause)
        self._sp_sell_full_interval.setValue(s.sell_full_check_interval)
        self._sp_sell_full_rounds.setValue(s.sell_full_check_rounds)
        self._sp_sell_recheck.setValue(s.sell_recheck_pause)
        self._sp_sell_panel.setValue(s.sell_panel_timeout)
        self._loading = was_loading

    def _commit_spinboxes(self) -> None:
        boxes: tuple[QWidget, ...] = (
            self._max_purchases,
            self._copy_batch_sell_interval,
            self._copy_sell_interval,
            self._max_rounds,
            self._target_gold,
            self._proj_per_buy,
            self._watch_fps,
            *self._advanced_widgets(),
        )
        for w in boxes:
            if hasattr(w, "interpretText"):
                w.interpretText()

    def flush_save(self) -> None:
        self._commit_spinboxes()
        if self._save_timer.isActive():
            self._save_timer.stop()
            self._settings.save(self._settings_path)

    def _schedule_save(self) -> None:
        self._save_timer.start()

    def _flush_settings_save(self) -> None:
        self._settings.save(self._settings_path)

    def update_metrics_store(self, store: MetricsStore) -> None:
        b = store.baseline
        p = store.pending
        k = b.projectors_per_purchase
        buy_sec = b.sec_per_purchase
        buy_unit_sec = b.sec_per_proj_buy
        sell_sec = b.sec_per_proj_sell
        gold_per_projector = b.gold_per_projector
        buy_txt = (
            f"采购 {buy_sec:.2f}s/次（每次 {k} 个，{buy_unit_sec:.2f}s/个）"
            if buy_sec is not None and buy_unit_sec is not None else "采购待采样"
        )
        sell_txt = (
            f"变现 {sell_sec:.2f}s/个 · 产出 {gold_per_projector:.2f} 金/个"
            if sell_sec is not None and gold_per_projector is not None else "变现耗时与产出待采样"
        )
        baseline_txt = f"滚动实测基线：{buy_txt} · {sell_txt}"
        if buy_sec is not None and sell_sec is not None and gold_per_projector is not None:
            net_per_buy = k * gold_per_projector - b.purchase_price
            cycle_sec = buy_sec + k * sell_sec
            ref_rate = net_per_buy * 60.0 / cycle_sec if cycle_sec > 0 else 0.0
            baseline_txt += f" · 基准综合速率约 {ref_rate:+.1f} 金/min"
        if p.projectors > 0:
            pending_txt = (
                f"未结清库存账本：{p.projectors:,} 个投影仪 · 累计前序买时 {format_eta(p.buy_seconds)} · "
                f"累计采购成本 {p.buy_cost:,.0f} 金"
                + (f"（更新于 {p.updated_at[11:19]}）" if len(p.updated_at) >= 19 else "")
            )
        else:
            pending_txt = "未结清库存账本：当前无跨会话未卖完库存（下次分段购买时自动累计）"
        if self._last_metrics_texts != (baseline_txt, pending_txt):
            self._last_metrics_texts = (baseline_txt, pending_txt)
            self._metrics_baseline_lbl.setText(baseline_txt)
            self._metrics_pending_lbl.setText(pending_txt)

    def sync_theme_mode(self, mode: str) -> None:
        self._theme_seg.set_value(mode, emit=False)

    def sync_run_mode(self, mode: str) -> None:
        self._settings.run_mode = mode
        self._run_mode_seg.set_value(mode, emit=False)

    def _on_theme_selected(self, mode: str) -> None:
        self._settings.theme_mode = mode
        self._schedule_save()
        self.theme_mode_requested.emit(mode)

    def _on_run_mode_selected(self, mode: str) -> None:
        if self._loading:
            return
        self._settings.run_mode = mode
        self._schedule_save()
        self.settings_changed.emit(self._settings)

    def _toggle_advanced(self) -> None:
        self._advanced_open = not self._advanced_open
        if self._advanced_open:
            self._ensure_advanced_built()
        self._adv_container.setVisible(self._advanced_open)
        self._btn_expand_adv.setText("收起高级微调" if self._advanced_open else "展开高级微调 (11 项)")
        self._apply_theme(THEME.palette)

    def _section_header(self, title: str, subtitle: str) -> QWidget:
        box = QWidget()
        box.setObjectName("SectionHeader")
        l = QVBoxLayout(box)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(2)
        t = QLabel(title)
        t.setProperty("role", "section-title")
        s = QLabel(subtitle)
        s.setProperty("role", "muted")
        s.setWordWrap(True)
        l.addWidget(t)
        l.addWidget(s)
        return box

    def _make_dspin(self, low: float, high: float, step: float, suffix: str) -> CleanDoubleSpinBox:
        sp = CleanDoubleSpinBox(width=116)
        sp.setDecimals(2)
        sp.setRange(low, high)
        sp.setSingleStep(step)
        sp.setSuffix(suffix)
        return sp

    def _detect_preset(self, s: UiSettings) -> str:
        for name, vals in _TIMING_PRESETS.items():
            matched = True
            for k, v in vals.items():
                cur = getattr(s, k)
                if isinstance(v, float):
                    if abs(float(cur) - v) > 1e-3:
                        matched = False
                        break
                elif cur != v:
                    matched = False
                    break
            if matched:
                return name
        return "custom"

    def _refresh_timing_summary(self) -> None:
        s = self._settings
        self._timing_summary.setText(
            f"当前：轮询 {s.poll_interval:.2f}s · 刷新稳定 {s.shop_refresh_settle:.2f}s · "
            f"复制间隔 {s.copy_animation_pause:.2f}s · 满席 {s.sell_full_check_interval:.2f}s×{s.sell_full_check_rounds}轮 · 重试 {s.action_retries} 次"
        )
        self._preset_seg.set_value(self._detect_preset(s), emit=False)

    def _on_preset_selected(self, preset: str) -> None:
        if preset not in _TIMING_PRESETS:
            if not self._advanced_open:
                self._toggle_advanced()
            return
        vals = _TIMING_PRESETS[preset]
        for k, v in vals.items():
            setattr(self._settings, k, v)
        self._load_into_widgets(self._settings)
        self._schedule_save()
        self.settings_changed.emit(self._settings)

    def _load_into_widgets(self, s: UiSettings) -> None:
        self._loading = True
        self._theme_seg.set_value(s.theme_mode, emit=False)
        self._run_mode_seg.set_value(s.run_mode, emit=False)
        self._max_purchases.setValue(s.max_purchases_per_round)
        self._copy_batch_sell_interval.setValue(s.copy_batch_sell_interval)
        self._copy_sell_interval.setValue(s.copy_sell_interval)
        self._max_rounds.setValue(s.max_rounds)
        self._target_gold.setValue(s.target_gold)
        self._cb_pause_focus.setChecked(s.pause_on_focus_loss)
        self._cb_err_shot.setChecked(s.save_error_screenshots)
        self._cb_file_debug.setChecked(s.file_log_debug)
        self._proj_per_buy.setValue(s.projectors_per_purchase)
        self._cb_hud.setChecked(s.show_hud_on_run)
        self._cb_overlays.setChecked(s.show_overlays)
        self._hud_opacity.setValue(s.hud_opacity)
        self._hud_opacity_lbl.setText(f"{s.hud_opacity}%")
        self._watch_fps.setValue(s.watch_fps)
        self._load_advanced_values(s)
        self._loading = False
        self._refresh_timing_summary()

    def _connect_signals(self) -> None:
        for w in (
            self._max_purchases, self._copy_batch_sell_interval, self._copy_sell_interval,
            self._max_rounds, self._target_gold, self._proj_per_buy,
            self._watch_fps,
        ):
            w.valueChanged.connect(self._emit_updated)
        self._cb_hud.toggled.connect(self._emit_updated)
        self._cb_overlays.toggled.connect(self._emit_updated)
        self._cb_pause_focus.toggled.connect(self._emit_updated)
        self._cb_err_shot.toggled.connect(self._emit_updated)
        self._cb_file_debug.toggled.connect(self._emit_updated)
        self._hud_opacity.valueChanged.connect(self._on_opacity_changed)

    def _on_opacity_changed(self, value: int) -> None:
        self._hud_opacity_lbl.setText(f"{value}%")
        self._emit_updated()

    def _emit_updated(self, *_args) -> None:
        if self._loading:
            return
        s = self._settings
        s.run_mode = self._run_mode_seg.value
        s.max_purchases_per_round = self._max_purchases.value()
        s.copy_batch_sell_interval = self._copy_batch_sell_interval.value()
        s.copy_sell_interval = self._copy_sell_interval.value()
        s.max_rounds = self._max_rounds.value()
        s.target_gold = self._target_gold.value()
        s.pause_on_focus_loss = self._cb_pause_focus.isChecked()
        s.save_error_screenshots = self._cb_err_shot.isChecked()
        s.file_log_debug = self._cb_file_debug.isChecked()
        s.projectors_per_purchase = self._proj_per_buy.value()
        s.show_hud_on_run = self._cb_hud.isChecked()
        s.show_overlays = self._cb_overlays.isChecked()
        s.hud_opacity = self._hud_opacity.value()
        s.watch_fps = self._watch_fps.value()
        if self._adv_built:
            s.poll_interval = round(self._sp_poll.value(), 3)
            s.action_retries = self._sp_retries.value()
            s.shop_refresh_settle = round(self._sp_shop_settle.value(), 3)
            s.shop_sample_gap = round(self._sp_shop_gap.value(), 3)
            s.shop_refresh_release_pause = round(self._sp_shop_release.value(), 3)
            s.copy_animation_pause = round(self._sp_copy_anim.value(), 3)
            s.projector_recheck_pause = round(self._sp_proj_recheck.value(), 3)
            s.sell_full_check_interval = round(self._sp_sell_full_interval.value(), 3)
            s.sell_full_check_rounds = self._sp_sell_full_rounds.value()
            s.sell_recheck_pause = round(self._sp_sell_recheck.value(), 3)
            s.sell_panel_timeout = round(self._sp_sell_panel.value(), 3)
        self._schedule_save()
        self._refresh_timing_summary()
        self.settings_changed.emit(s)

    def _reset_defaults(self) -> None:
        fresh = UiSettings()
        fresh.theme_mode = self._settings.theme_mode
        fresh.show_overlays = self._settings.show_overlays
        fresh.show_hud_on_run = self._settings.show_hud_on_run
        fresh.hud_opacity = self._settings.hud_opacity
        fresh.hud_x = self._settings.hud_x
        fresh.hud_y = self._settings.hud_y
        fresh.watch_fps = self._settings.watch_fps
        fresh.log_min_level = self._settings.log_min_level
        self._settings = fresh
        self._load_into_widgets(fresh)
        self._schedule_save()
        self.settings_changed.emit(fresh)

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._tile_refresh.set_enabled(not busy)
        self._tile_probe.set_enabled(not busy)
        self._btn_reset_metrics.setEnabled(not busy)
        self._busy_lock_badge.setVisible(busy)
        for widget in (
            self._run_mode_seg,
            self._max_purchases,
            self._copy_batch_sell_interval,
            self._copy_sell_interval,
            self._max_rounds,
            self._target_gold,
            self._cb_pause_focus,
            self._cb_err_shot,
            self._proj_per_buy,
            self._preset_seg,
            self._btn_reset,
            *self._advanced_widgets(),
        ):
            widget.setEnabled(not busy)
