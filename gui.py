"""Native Windows desktop frontend entry point for starrail-gold-farm."""

from __future__ import annotations

import sys
from pathlib import Path

from app_info import APP_VERSION, DATA_DIR, USAGE_ENDPOINT
from desktop import is_current_process_elevated, relaunch_as_admin, use_physical_pixels


def main() -> int:
    if not is_current_process_elevated():
        return 0 if relaunch_as_admin(Path(__file__).resolve(), tuple(sys.argv[1:])) else 1

    DATA_DIR.mkdir(exist_ok=True)
    # Align process DPI awareness with Windows Graphics Capture & Win32 coordinates before QApplication starts.
    use_physical_pixels()

    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication, QDialog

    from ui.main_window import MainWindow
    from ui.settings import UiSettings
    from ui.theme import THEME, build_app_icon, build_stylesheet
    from ui.widgets.startup_dialogs import FirstUseNoticeDialog, UsageAgreementDialog
    from usage_stats import UsageSession, usage_destination

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("黑市刷金助手")
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName("starrail-gold-farm")
    app.setFont(QFont("Microsoft YaHei UI", 9))

    settings = UiSettings.load()
    pal = THEME.set_mode(settings.theme_mode, emit=False)
    app.setWindowIcon(build_app_icon(64, dark=pal.is_dark))
    app.setStyleSheet(build_stylesheet(pal))

    startup_settings = QSettings()
    startup_settings.setFallbacksEnabled(False)
    destination = usage_destination(USAGE_ENDPOINT)
    consent_scope = f"{destination[0]}:{destination[1]}" if destination else "local"
    if startup_settings.value("usage_agreement_v1", "", type=str) != consent_scope:
        agreement = UsageAgreementDialog(destination)
        if agreement.exec() != QDialog.DialogCode.Accepted:
            return 0
        startup_settings.setValue("usage_agreement_v1", consent_scope)
        startup_settings.sync()

    if not startup_settings.value("first_use_notice_seen", False, type=bool):
        notice = FirstUseNoticeDialog()
        notice.exec()
        startup_settings.setValue("first_use_notice_seen", True)
        startup_settings.sync()

    window = MainWindow()
    window.show()
    usage = UsageSession(DATA_DIR, destination)
    result = app.exec()
    usage.finish()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
