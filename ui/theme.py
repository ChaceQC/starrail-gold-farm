"""Dual-mode (Dark & Light) design system, theme manager, Windows DWM chrome, and QSS builder."""

from __future__ import annotations

import ctypes as ct
import math
from dataclasses import dataclass

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap


@dataclass(frozen=True, slots=True)
class Palette:
    name: str
    is_dark: bool

    # Surfaces (layered elevation without noisy borders)
    bg_window: str
    bg_sidebar: str
    bg_topbar: str
    bg_card: str
    bg_elevated: str
    bg_input: str
    bg_input_focus: str
    bg_hover: str
    bg_pressed: str
    bg_table_alt: str

    # Viewport / monitor stage (stays deep in both modes for crisp game frame contrast)
    stage_bg: str
    stage_grid: str
    stage_border: str
    stage_text: str
    stage_muted: str

    # Hairline borders & chart chrome
    border: str
    border_subtle: str
    border_strong: str
    gridline: str
    axis: str

    # Typography inks (AA+ verified; text always wears text tokens, never chart series hue)
    text_primary: str
    text_secondary: str
    text_muted: str
    text_on_accent: str

    # Brand accent — Star Rail Astral Gold (one clear primary accent across the entire UI)
    accent: str
    accent_strong: str
    accent_dim: str
    accent_text: str
    accent_surface: str
    accent_surface_hover: str
    accent_border: str

    # Secondary brand violet (used subtly for Black Market detection boxes)
    violet: str
    violet_surface: str

    # Validated dataviz categorical series (passed validate_palette.js in both light & dark)
    series_gold: str
    series_jade: str
    series_violet: str

    # Status tokens (paired with icon + text, never hue alone)
    good: str
    good_text: str
    good_surface: str
    good_border: str
    warning: str
    warning_text: str
    warning_surface: str
    warning_border: str
    error: str
    error_hover: str
    error_pressed: str
    error_text: str
    error_surface: str
    error_border: str

    # Log syntax inks
    log_debug: str
    log_info: str
    log_warning: str
    log_error: str
    log_ts: str

    # Floating HUD translucent surfaces
    hud_bg: str
    hud_border: str
    hud_divider: str

    # Selection & scrollbar
    selection_bg: str
    scrollbar_handle: str
    scrollbar_hover: str

    # Windows 11 DWM colors (0x00BBGGRR)
    dwm_caption_bgr: int
    dwm_border_bgr: int


DARK_PALETTE = Palette(
    name="dark",
    is_dark=True,
    bg_window="#111216",
    bg_sidebar="#16181E",
    bg_topbar="#16181E",
    bg_card="#1B1D24",
    bg_elevated="#232630",
    bg_input="#13151B",
    bg_input_focus="#171A22",
    bg_hover="#2A2E3B",
    bg_pressed="#323747",
    bg_table_alt="#1F222A",
    stage_bg="#0D0E12",
    stage_grid="#1D202A",
    stage_border="#282C38",
    stage_text="#E4E7F0",
    stage_muted="#8790A6",
    border="#282C38",
    border_subtle="#21242E",
    border_strong="#3A4052",
    gridline="#262934",
    axis="#41475A",
    text_primary="#F2F4F8",
    text_secondary="#A6ADBF",
    text_muted="#7E869B",
    text_on_accent="#171207",
    accent="#DFB65C",
    accent_strong="#ECC978",
    accent_dim="#BA8F38",
    accent_text="#EED089",
    accent_surface="rgba(223, 182, 92, 0.13)",
    accent_surface_hover="rgba(223, 182, 92, 0.20)",
    accent_border="rgba(223, 182, 92, 0.36)",
    violet="#9887EF",
    violet_surface="rgba(152, 135, 239, 0.14)",
    series_gold="#D28E05",
    series_jade="#00A888",
    series_violet="#9887EF",
    good="#10B981",
    good_text="#4ADE80",
    good_surface="rgba(16, 185, 129, 0.14)",
    good_border="rgba(16, 185, 129, 0.36)",
    warning="#F59E0B",
    warning_text="#FCD34D",
    warning_surface="rgba(245, 158, 11, 0.14)",
    warning_border="rgba(245, 158, 11, 0.40)",
    error="#DC3C3D",
    error_hover="#EB4D4E",
    error_pressed="#BD2E2F",
    error_text="#F87171",
    error_surface="rgba(220, 60, 61, 0.15)",
    error_border="rgba(220, 60, 61, 0.42)",
    log_debug="#7E869B",
    log_info="#E6EAF2",
    log_warning="#FCD34D",
    log_error="#F87171",
    log_ts="#6F778D",
    hud_bg="rgba(22, 24, 30, 236)",
    hud_border="rgba(223, 182, 92, 0.38)",
    hud_divider="#313644",
    selection_bg="#343A4E",
    scrollbar_handle="#343949",
    scrollbar_hover="#4B5268",
    dwm_caption_bgr=0x001E1816,  # #16181E
    dwm_border_bgr=0x00382C28,   # #282C38
)


LIGHT_PALETTE = Palette(
    name="light",
    is_dark=False,
    bg_window="#F3F4F8",
    bg_sidebar="#FAFBFD",
    bg_topbar="#FAFBFD",
    bg_card="#FFFFFF",
    bg_elevated="#EEF0F5",
    bg_input="#F7F8FB",
    bg_input_focus="#FFFFFF",
    bg_hover="#E5E8F0",
    bg_pressed="#D9DEE9",
    bg_table_alt="#F8F9FC",
    stage_bg="#14161D",
    stage_grid="#252936",
    stage_border="#D5DAE5",
    stage_text="#EEF0F6",
    stage_muted="#9AA3B8",
    border="#E3E6EF",
    border_subtle="#ECEFF5",
    border_strong="#C9CFD9",
    gridline="#ECEEF3",
    axis="#C5CAD6",
    text_primary="#14171F",
    text_secondary="#4E566A",
    text_muted="#687188",
    text_on_accent="#1E1605",
    accent="#DCA638",
    accent_strong="#E6B64E",
    accent_dim="#C28D24",
    accent_text="#966407",
    accent_surface="rgba(210, 146, 20, 0.12)",
    accent_surface_hover="rgba(210, 146, 20, 0.19)",
    accent_border="rgba(184, 126, 12, 0.34)",
    violet="#6A4CE2",
    violet_surface="rgba(106, 76, 226, 0.10)",
    series_gold="#C98500",
    series_jade="#009E7E",
    series_violet="#6A4CE2",
    good="#0AAC23",
    good_text="#047857",
    good_surface="rgba(16, 185, 129, 0.12)",
    good_border="rgba(16, 185, 129, 0.34)",
    warning="#D97706",
    warning_text="#A16207",
    warning_surface="rgba(245, 158, 11, 0.13)",
    warning_border="rgba(217, 119, 6, 0.36)",
    error="#DC3C3D",
    error_hover="#E84B4C",
    error_pressed="#BE2D2E",
    error_text="#C42526",
    error_surface="rgba(220, 60, 61, 0.10)",
    error_border="rgba(220, 60, 61, 0.34)",
    log_debug="#747D94",
    log_info="#1D222E",
    log_warning="#A16207",
    log_error="#C42526",
    log_ts="#7D869C",
    hud_bg="rgba(255, 255, 255, 242)",
    hud_border="rgba(184, 126, 12, 0.42)",
    hud_divider="#DDE1EB",
    selection_bg="#E9DFC5",
    scrollbar_handle="#CBD1DF",
    scrollbar_hover="#AEB6C9",
    dwm_caption_bgr=0x00FDBBFA & 0x00FBFBFA,  # computed below cleanly
    dwm_border_bgr=0x00EFE6E3,   # #E3E6EF
)
# Fix exact BGR for #FAFBFD -> R=FA, G=FB, B=FD -> 0x00FDFBFA
LIGHT_PALETTE = Palette(
    **{**{f: getattr(LIGHT_PALETTE, f) for f in Palette.__dataclass_fields__}, "dwm_caption_bgr": 0x00FDFBFA}
)


def detect_system_theme() -> str:
    """Read Windows AppsUseLightTheme registry value; return 'light' or 'dark'."""
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
        ) as key:
            val, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
            return "light" if int(val) == 1 else "dark"
    except Exception:
        return "dark"


class ThemeManager(QObject):
    """Application-wide reactive theme controller supporting dark, light, and system modes."""

    theme_changed = Signal(object)  # Palette

    def __init__(self) -> None:
        super().__init__()
        self._mode = "dark"  # "dark" | "light" | "system"
        self._palette: Palette = DARK_PALETTE

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def resolved_mode(self) -> str:
        return self._palette.name

    @property
    def palette(self) -> Palette:
        return self._palette

    def set_mode(self, mode: str, *, emit: bool = True) -> Palette:
        if mode not in ("dark", "light", "system"):
            mode = "dark"
        self._mode = mode
        resolved = detect_system_theme() if mode == "system" else mode
        new_palette = LIGHT_PALETTE if resolved == "light" else DARK_PALETTE
        changed = new_palette is not self._palette
        self._palette = new_palette
        if emit and changed:
            self.theme_changed.emit(new_palette)
        return new_palette

    def refresh_emit(self) -> None:
        self.theme_changed.emit(self._palette)


THEME = ThemeManager()
PALETTE = DARK_PALETTE  # backwards-compatible default reference


def apply_window_chrome(hwnd: int, palette: Palette | None = None) -> None:
    """Sync Windows 10/11 titlebar light/dark mode, caption tint, and border color."""
    p = palette or THEME.palette
    try:
        dwm = ct.WinDLL("dwmapi", use_last_error=True)
        dark = ct.c_int(1 if p.is_dark else 0)
        for attr in (20, 19):
            res = dwm.DwmSetWindowAttribute(
                ct.c_void_p(hwnd), ct.c_uint(attr), ct.byref(dark), ct.sizeof(dark),
            )
            if res == 0:
                break
        caption_bgr = ct.c_uint(p.dwm_caption_bgr)
        dwm.DwmSetWindowAttribute(
            ct.c_void_p(hwnd), ct.c_uint(35), ct.byref(caption_bgr), ct.sizeof(caption_bgr),
        )
        border_bgr = ct.c_uint(p.dwm_border_bgr)
        dwm.DwmSetWindowAttribute(
            ct.c_void_p(hwnd), ct.c_uint(34), ct.byref(border_bgr), ct.sizeof(border_bgr),
        )
    except Exception:
        pass


def apply_windows_dark_titlebar(hwnd: int) -> None:
    """Backwards-compatible helper delegating to current theme chrome."""
    apply_window_chrome(hwnd, THEME.palette)


def make_noactivate_topmost(hwnd: int) -> None:
    """Apply WS_EX_NOACTIVATE so a floating HUD never steals foreground focus from the game."""
    try:
        user32 = ct.WinDLL("user32", use_last_error=True)
        GWL_EXSTYLE = -20
        WS_EX_NOACTIVATE = 0x08000000
        WS_EX_TOPMOST = 0x00000008
        WS_EX_TOOLWINDOW = 0x00000080
        if ct.sizeof(ct.c_void_p) == 8:
            get_style = user32.GetWindowLongPtrW
            set_style = user32.SetWindowLongPtrW
            get_style.restype = ct.c_longlong
            get_style.argtypes = (ct.c_void_p, ct.c_int)
            set_style.restype = ct.c_longlong
            set_style.argtypes = (ct.c_void_p, ct.c_int, ct.c_longlong)
        else:
            get_style = user32.GetWindowLongW
            set_style = user32.SetWindowLongW
        style = get_style(ct.c_void_p(hwnd), GWL_EXSTYLE)
        set_style(ct.c_void_p(hwnd), GWL_EXSTYLE, style | WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW)
    except Exception:
        pass


def build_app_icon(size: int = 64, *, dark: bool = True) -> QIcon:
    """Paint a crisp HiDPI geometric Star Rail Black Market gold-coin & astral star icon."""
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    margin = size * 0.05
    rect = QRectF(margin, margin, size - 2 * margin, size - 2 * margin)

    bg = QLinearGradient(0, 0, size, size)
    if dark:
        bg.setColorAt(0.0, QColor("#242838"))
        bg.setColorAt(1.0, QColor("#12141B"))
        border_c = QColor("#3E455C")
    else:
        bg.setColorAt(0.0, QColor("#272B3A"))
        bg.setColorAt(1.0, QColor("#171A24"))
        border_c = QColor("#4A5066")
    p.setBrush(QBrush(bg))
    p.setPen(QPen(border_c, max(1.0, size * 0.024)))
    p.drawRoundedRect(rect, size * 0.24, size * 0.24)

    cx, cy = size * 0.5, size * 0.5
    r_outer = size * 0.31
    hex_path = QPainterPath()
    for i in range(6):
        angle = math.radians(60 * i - 30)
        px = cx + r_outer * math.cos(angle)
        py = cy + r_outer * math.sin(angle)
        if i == 0:
            hex_path.moveTo(px, py)
        else:
            hex_path.lineTo(px, py)
    hex_path.closeSubpath()

    gold_grad = QLinearGradient(cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer)
    gold_grad.setColorAt(0.0, QColor("#FAE4A2"))
    gold_grad.setColorAt(0.5, QColor("#E2B95F"))
    gold_grad.setColorAt(1.0, QColor("#BA8829"))
    p.setPen(
        QPen(
            QBrush(gold_grad),
            max(1.8, size * 0.052),
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
    )
    p.setBrush(QColor(226, 185, 95, 28))
    p.drawPath(hex_path)

    r_star = size * 0.165
    r_inner = size * 0.050
    star = QPainterPath()
    for i in range(8):
        angle = math.radians(45 * i - 90)
        r = r_star if i % 2 == 0 else r_inner
        pt = QPointF(cx + r * math.cos(angle), cy + r * math.sin(angle))
        if i == 0:
            star.moveTo(pt)
        else:
            star.lineTo(pt)
    star.closeSubpath()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(gold_grad))
    p.drawPath(star)

    p.end()
    return QIcon(pm)


def build_stylesheet(palette: Palette | None = None) -> str:
    p = palette or THEME.palette
    disabled_bg = "#1A1D25" if p.is_dark else "#ECEEF4"
    disabled_border = "#232734" if p.is_dark else "#E0E4EE"
    disabled_fg = "#5A6278" if p.is_dark else "#9DA5B8"
    primary_disabled_bg = "#3A3424" if p.is_dark else "#E8DEC5"
    primary_disabled_border = "#4A412C" if p.is_dark else "#D9CAA5"
    primary_disabled_fg = "#80755C" if p.is_dark else "#9A8F73"
    nav_indicator = p.accent if p.is_dark else p.accent_dim
    card_hover_border = "#353B4D" if p.is_dark else "#D2D7E4"

    return f"""
    QWidget {{
        color: {p.text_primary};
        font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
        font-size: 13px;
        selection-background-color: {p.selection_bg};
        selection-color: {p.text_primary};
    }}
    QMainWindow, QDialog#StartupDialog, QWidget#MainCanvas {{
        background-color: {p.bg_window};
    }}
    QFrame#DialogHeader {{
        background-color: {p.bg_topbar};
        border: none;
        border-bottom: 1px solid {p.border};
    }}
    QFrame#DialogFooter {{
        background-color: {p.bg_topbar};
        border: none;
        border-top: 1px solid {p.border};
    }}
    QFrame#Sidebar {{
        background-color: {p.bg_sidebar};
        border-right: 1px solid {p.border};
    }}
    QFrame#TopBar {{
        background-color: {p.bg_topbar};
        border-bottom: 1px solid {p.border};
    }}
    QFrame#Card, QFrame#KpiCard {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 12px;
    }}
    QFrame#KpiCard[hero="true"] {{
        background-color: {p.bg_card};
        border: 1px solid {p.accent_border};
        border-radius: 12px;
    }}
    QFrame#SubCard {{
        background-color: {p.bg_elevated};
        border: 1px solid {p.border_subtle};
        border-radius: 9px;
    }}
    QFrame#SidebarDock {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 10px;
    }}
    QFrame#InsetPanel {{
        background-color: {p.bg_input};
        border: 1px solid {p.border_subtle};
        border-radius: 9px;
    }}
    QFrame#ToolTile {{
        background-color: {p.bg_input};
        border: 1px solid {p.border};
        border-radius: 10px;
    }}
    QFrame#ToolTile:hover {{
        background-color: {p.bg_elevated};
        border-color: {card_hover_border};
    }}
    QFrame#Hairline {{
        background-color: {p.border_subtle};
        border: none;
        max-height: 1px;
        min-height: 1px;
    }}
    QFrame#VHairline {{
        background-color: {p.border};
        border: none;
        max-width: 1px;
        min-width: 1px;
    }}
    QFrame#GoodBanner {{
        background-color: {p.good_surface};
        border: 1px solid {p.good_border};
        border-radius: 10px;
    }}
    QFrame#AlertBanner {{
        background-color: {p.warning_surface};
        border: 1px solid {p.warning_border};
        border-radius: 10px;
    }}
    QFrame#ErrorBanner {{
        background-color: {p.error_surface};
        border: 1px solid {p.error_border};
        border-radius: 10px;
    }}

    /* Semantic Label Roles */
    QWidget#SettingRow, QWidget#SectionHeader, QWidget#OpacityWrap, QWidget#TransparentBox {{
        background: transparent;
        border: none;
    }}
    QLabel[role="setting-title"] {{
        color: {p.text_primary};
        font-size: 13px;
        font-weight: 500;
        border: none;
        background: transparent;
    }}
    QLabel[role="card-title"] {{
        color: {p.text_primary};
        font-size: 13px;
        font-weight: 700;
        border: none;
        background: transparent;
    }}
    QLabel[role="section-title"] {{
        color: {p.text_primary};
        font-size: 14px;
        font-weight: 700;
        border: none;
        background: transparent;
    }}
    QLabel[role="secondary"] {{
        color: {p.text_secondary};
        font-size: 12px;
        border: none;
        background: transparent;
    }}
    QLabel[role="muted"] {{
        color: {p.text_muted};
        font-size: 11px;
        border: none;
        background: transparent;
    }}
    QLabel[role="mono"] {{
        color: {p.text_primary};
        font-family: "Cascadia Mono", "Consolas", monospace;
        font-size: 12px;
        border: none;
        background: transparent;
    }}
    QLabel[role="kbd"] {{
        color: {p.text_muted};
        background-color: {p.bg_elevated};
        border: 1px solid {p.border};
        border-radius: 5px;
        padding: 2px 7px;
        font-family: "Cascadia Mono", "Consolas", "Microsoft YaHei UI", monospace;
        font-size: 11px;
        font-weight: 600;
    }}

    /* Semantic Badges / Pills */
    QLabel[badge="neutral"] {{
        background-color: {p.bg_elevated};
        color: {p.text_secondary};
        border: 1px solid {p.border};
        border-radius: 6px;
        padding: 3px 9px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel[badge="accent"] {{
        background-color: {p.accent_surface};
        color: {p.accent_text};
        border: 1px solid {p.accent_border};
        border-radius: 6px;
        padding: 3px 9px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel[badge="good"] {{
        background-color: {p.good_surface};
        color: {p.good_text};
        border: 1px solid {p.good_border};
        border-radius: 6px;
        padding: 3px 9px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel[badge="warning"] {{
        background-color: {p.warning_surface};
        color: {p.warning_text};
        border: 1px solid {p.warning_border};
        border-radius: 6px;
        padding: 3px 9px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel[badge="error"] {{
        background-color: {p.error_surface};
        color: {p.error_text};
        border: 1px solid {p.error_border};
        border-radius: 6px;
        padding: 3px 9px;
        font-size: 11px;
        font-weight: 600;
    }}

    /* Sidebar Navigation */
    QPushButton[nav="true"] {{
        background-color: transparent;
        border: none;
        border-left: 3px solid transparent;
        border-radius: 8px;
        color: {p.text_secondary};
        text-align: left;
        padding: 9px 12px;
        font-size: 13px;
        font-weight: 500;
    }}
    QPushButton[nav="true"]:hover {{
        background-color: {p.bg_elevated};
        color: {p.text_primary};
    }}
    QPushButton[nav="true"][active="true"] {{
        background-color: {p.accent_surface};
        border-left: 3px solid {nav_indicator};
        color: {p.accent_text};
        font-weight: 700;
    }}

    /* Segmented Control Track & Items */
    QFrame#SegmentedTrack {{
        background-color: {p.bg_input};
        border: 1px solid {p.border};
        border-radius: 8px;
    }}
    QPushButton[segment="true"] {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        color: {p.text_secondary};
        padding: 4px 10px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton[segment="true"]:hover {{
        color: {p.text_primary};
        background-color: {p.bg_elevated};
    }}
    QPushButton[segment="true"]:checked {{
        background-color: {p.bg_card};
        border: 1px solid {p.border_strong};
        color: {p.text_primary};
        font-weight: 600;
    }}

    /* Standard Secondary Buttons */
    QPushButton {{
        background-color: {p.bg_elevated};
        border: 1px solid {p.border};
        border-radius: 8px;
        color: {p.text_primary};
        padding: 7px 14px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: {p.bg_hover};
        border-color: {p.border_strong};
    }}
    QPushButton:pressed {{
        background-color: {p.bg_pressed};
    }}
    QPushButton:disabled {{
        background-color: {disabled_bg};
        border-color: {disabled_border};
        color: {disabled_fg};
    }}
    QPushButton:checked[toggle-accent="true"] {{
        background-color: {p.accent_surface};
        border: 1px solid {p.accent_border};
        color: {p.accent_text};
        font-weight: 600;
    }}

    /* Primary Gold CTA */
    QPushButton[variant="primary"] {{
        background-color: {p.accent};
        border: 1px solid {p.accent_strong};
        color: {p.text_on_accent};
        font-weight: 700;
        padding: 8px 18px;
        border-radius: 8px;
    }}
    QPushButton[variant="primary"]:hover {{
        background-color: {p.accent_strong};
    }}
    QPushButton[variant="primary"]:pressed {{
        background-color: {p.accent_dim};
    }}
    QPushButton[variant="primary"]:disabled {{
        background-color: {primary_disabled_bg};
        border-color: {primary_disabled_border};
        color: {primary_disabled_fg};
    }}

    /* Danger Stop CTA */
    QPushButton[variant="danger"] {{
        background-color: {p.error};
        border: 1px solid {p.error_hover};
        color: #FFFFFF;
        font-weight: 700;
        padding: 8px 18px;
        border-radius: 8px;
    }}
    QPushButton[variant="danger"]:hover {{
        background-color: {p.error_hover};
    }}
    QPushButton[variant="danger"]:pressed {{
        background-color: {p.error_pressed};
    }}

    /* Compact Chip Button */
    QPushButton[chip="true"] {{
        background-color: {p.bg_elevated};
        border: 1px solid {p.border};
        border-radius: 7px;
        color: {p.text_secondary};
        padding: 4px 10px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton[chip="true"]:hover {{
        background-color: {p.bg_hover};
        color: {p.text_primary};
        border-color: {p.border_strong};
    }}
    QPushButton[chip="true"]:checked {{
        background-color: {p.accent_surface};
        border-color: {p.accent_border};
        color: {p.accent_text};
        font-weight: 600;
    }}

    /* Subtle Ghost Button */
    QPushButton[variant="ghost"] {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        color: {p.text_secondary};
        padding: 4px 9px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton[variant="ghost"]:hover {{
        background-color: {p.bg_elevated};
        color: {p.text_primary};
    }}

    /* Warning CTA (Restart as Admin) */
    QPushButton[variant="warning"] {{
        background-color: {p.warning_surface};
        border: 1px solid {p.warning_border};
        color: {p.warning_text};
        font-weight: 600;
        padding: 6px 12px;
        border-radius: 7px;
    }}
    QPushButton[variant="warning"]:hover {{
        background-color: {p.accent_surface_hover};
    }}

    /* Inputs */
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background-color: {p.bg_input};
        border: 1px solid {p.border};
        border-radius: 7px;
        color: {p.text_primary};
        padding: 5px 10px;
        min-height: 22px;
    }}
    QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
        border-color: {p.border_strong};
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        background-color: {p.bg_input_focus};
        border-color: {p.accent};
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 22px;
        border-left: 1px solid {p.border_subtle};
        border-top-right-radius: 6px;
        border-bottom-right-radius: 6px;
        background: transparent;
    }}
    QComboBox QAbstractItemView {{
        background-color: {p.bg_card};
        color: {p.text_primary};
        border: 1px solid {p.border_strong};
        border-radius: 8px;
        padding: 4px;
        selection-background-color: {p.accent_surface};
        selection-color: {p.accent_text};
        outline: none;
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        background-color: transparent;
        border-left: 1px solid {p.border_subtle};
        border-top-right-radius: 6px;
        width: 24px;
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        background-color: transparent;
        border-left: 1px solid {p.border_subtle};
        border-bottom-right-radius: 6px;
        width: 24px;
    }}
    QSpinBox::up-button:hover, QSpinBox::down-button:hover,
    QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {{
        background-color: {p.bg_hover};
    }}
    /* Hide default Qt spinbox arrows — CleanSpinBox paints crisp vector chevrons */
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow,
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: none;
        width: 0px;
        height: 0px;
        border: none;
    }}

    QSlider::groove:horizontal {{
        height: 5px;
        background: {p.bg_elevated};
        border: 1px solid {p.border};
        border-radius: 3px;
    }}
    QSlider::sub-page:horizontal {{
        background: {p.accent};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        background: {p.bg_card};
        border: 2px solid {p.accent};
        width: 14px;
        height: 14px;
        margin: -6px 0;
        border-radius: 8px;
    }}
    QSlider::handle:horizontal:hover {{
        background: {p.accent_strong};
        border-color: {p.accent_strong};
    }}

    /* Tables */
    QTableWidget, QTableView {{
        background-color: {p.bg_card};
        alternate-background-color: {p.bg_table_alt};
        border: 1px solid {p.border_subtle};
        border-radius: 9px;
        gridline-color: transparent;
        outline: none;
        show-decoration-selected: 1;
    }}
    QTableWidget::item, QTableView::item {{
        padding: 8px 12px;
        border: none;
        border-bottom: 1px solid {p.border_subtle};
    }}
    QTableWidget::item:hover, QTableView::item:hover {{
        background-color: {p.bg_elevated};
    }}
    QTableWidget::item:selected, QTableView::item:selected {{
        background-color: {p.accent_surface};
        color: {p.text_primary};
        border: none;
        border-bottom: 1px solid {p.accent_border};
    }}
    QHeaderView::section {{
        background-color: {p.bg_elevated};
        color: {p.text_secondary};
        border: none;
        border-bottom: 1px solid {p.border};
        padding: 9px 12px;
        font-size: 12px;
        font-weight: 600;
    }}
    QHeaderView::section:first {{
        border-top-left-radius: 8px;
    }}
    QHeaderView::section:last {{
        border-top-right-radius: 8px;
    }}
    QTableCornerButton::section {{
        background-color: {p.bg_elevated};
        border: none;
    }}

    /* Plain text log console */
    QPlainTextEdit {{
        background-color: {p.bg_input};
        border: 1px solid {p.border};
        border-radius: 9px;
        font-family: "Cascadia Mono", "Consolas", "Microsoft YaHei UI", monospace;
        font-size: 12px;
        color: {p.text_primary};
        padding: 8px 10px;
    }}

    /* Scrollbars */
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {p.scrollbar_handle};
        border-radius: 4px;
        min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {p.scrollbar_hover};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: none;
        height: 0px;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: {p.scrollbar_handle};
        border-radius: 4px;
        min-width: 28px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {p.scrollbar_hover};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: none;
        width: 0px;
    }}

    QScrollArea {{
        border: none;
        background: transparent;
    }}
    QToolTip {{
        background-color: {p.bg_elevated};
        color: {p.text_primary};
        border: 1px solid {p.border_strong};
        border-radius: 7px;
        padding: 6px 10px;
        font-size: 12px;
    }}
    """
