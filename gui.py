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
    from PySide6.QtWidgets import QApplication, QMessageBox

    from ui.main_window import MainWindow
    from ui.settings import UiSettings
    from ui.theme import THEME, build_app_icon, build_stylesheet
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
        agreement = QMessageBox()
        agreement.setWindowTitle("使用数据统计协议")
        transmission = (
            f"记录通过 HTTPS 发送到软件发布者配置的统计服务（{destination[0]}）。"
            "发送失败时暂存在本机，之后重试。"
            if destination else "当前未配置统计接收服务，记录只保存在本机。"
        )
        agreement.setText(
            "统计目的：了解实际打开软件的设备数量、打开次数和每次使用时长。\n\n"
            "设备识别：软件在本机用 Windows 安装标识计算本软件专用的设备编号。"
            "原始安装标识不会发送。同一 Windows 安装中升级软件不会更换编号，设备数不等于人数。\n\n"
            "记录范围：每次进入主界面产生一条会话记录，包含设备编号、随机会话编号，"
            "以及从进入主界面到正常退出的时长（以秒计，包含闲置）。"
            "打开次数按会话计数，异常退出的会话可能没有时长。"
            "这项统计不包含账号、游戏 UID 或游戏内操作。\n\n"
            f"{transmission}\n\n"
            "同意后才开始记录。拒绝或关闭本窗口，程序会退出。"
        )
        agree = agreement.addButton("同意并继续", QMessageBox.ButtonRole.AcceptRole)
        refuse = agreement.addButton("拒绝并退出", QMessageBox.ButtonRole.RejectRole)
        agreement.setDefaultButton(refuse)
        agreement.setEscapeButton(refuse)
        agreement.exec()
        if agreement.clickedButton() != agree:
            return 0
        startup_settings.setValue("usage_agreement_v1", consent_scope)
        startup_settings.sync()

    if not startup_settings.value("first_use_notice_seen", False, type=bool):
        notice = QMessageBox()
        notice.setWindowTitle("首次使用提示")
        notice.setText(
            "1. 黑市主理人羁绊必须在列表第一位，否则无法生效\n"
            "2. 不要保留有晶矿，否则可能会误触导致失败\n"
            "3. 建议给阿哈带上30%额外获得的光环，否则会降低刷钱效率"
        )
        notice.addButton("我知道了", QMessageBox.ButtonRole.AcceptRole)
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
