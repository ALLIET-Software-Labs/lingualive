"""Composition root for the desktop app."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QSystemTrayIcon

from lingualive.config import Settings
from lingualive.controller import Controller
from lingualive.hotkey import HotkeyManager, display_hotkey
from lingualive.logging_setup import setup_logging
from lingualive.paths import configure_environment
from lingualive.ui.overlay import Overlay
from lingualive.ui.settings_window import SettingsWindow
from lingualive.ui.theme import STYLESHEET, app_icon, apply_palette
from lingualive.ui.tray import TrayIcon

SERVER_NAME = "LinguaLive.singleton"


def another_instance_is_running() -> bool:
    socket = QLocalSocket()
    socket.connectToServer(SERVER_NAME)
    if not socket.waitForConnected(250):
        return False
    socket.write(b"show")
    socket.flush()
    socket.waitForBytesWritten(250)
    socket.disconnectFromServer()
    return True


class App:
    def __init__(self, qt_app: QApplication, settings: Settings) -> None:
        self.qt = qt_app
        self.settings = settings
        self.controller = Controller(settings)
        self.overlay = Overlay(settings)
        self.window = SettingsWindow(settings, self.controller, self.overlay)
        self.tray = TrayIcon(settings.hotkey)
        self.hotkeys = HotkeyManager()
        self._holding_final = False
        self._final_at = 0.0
        self._wire()
        self.server = QLocalServer()
        QLocalServer.removeServer(SERVER_NAME)
        self.server.listen(SERVER_NAME)
        self.server.newConnection.connect(self._show_settings)
        self.clock = QTimer()
        self.clock.setInterval(100)
        self.clock.timeout.connect(self._tick)
        self.clock.start()
        self.hotkeys.set_hotkey(settings.hotkey)
        self.tray.show()

    def _wire(self) -> None:
        self.overlay.settingsRequested.connect(self._show_settings)
        self.controller.captionChanged.connect(self._on_caption)
        self.controller.statusChanged.connect(self._on_status)
        self.controller.errorChanged.connect(self._on_error)
        self.controller.modelActivityChanged.connect(self.window.set_status)
        self.window.hotkeyChanged.connect(self._rebind)
        self.window.trayHint.connect(self._tray_hint)
        self.hotkeys.triggered.connect(self.controller.toggle)
        self.hotkeys.failed.connect(self.window.set_status)
        self.tray.toggle_action.triggered.connect(self.controller.toggle)
        self.tray.settings_action.triggered.connect(self._show_settings)
        self.tray.copy_action.triggered.connect(self._copy_caption)
        self.tray.quit_action.triggered.connect(self.shutdown)
        self.tray.activated.connect(self._tray_activated)

    def _rebind(self, hotkey: str) -> None:
        self.hotkeys.set_hotkey(hotkey)
        self.tray.set_hotkey(hotkey)

    def _on_caption(self, committed: str, provisional: str, language: str, finalized: bool) -> None:
        self.overlay.show_caption(committed, provisional, language, finalized)
        self.tray.set_has_caption(True)
        self._holding_final = bool(finalized and committed and not provisional)
        self._final_at = time.monotonic()

    def _on_status(self, status: str) -> None:
        if status == "loading":
            self.overlay.show_status("Loading the speech model…")
            self.window.set_status("Loading the speech model…")
            self.window.set_listening(True)
            self.tray.set_running(True)
        elif status == "listening":
            self.overlay.show_listening()
            self.window.set_status("Listening. Speech is translated on this computer.")
            self.window.set_listening(True)
            self.tray.set_running(True)
        elif status == "needs-model":
            self.overlay.hide()
            self.window.show_page(2)
            self.window.set_status("Download a speech model to start. Audio stays on this computer.")
            self.window.set_listening(False)
            self.tray.set_running(False)
            self._show_settings()
        elif status == "error":
            self.window.set_listening(False)
            self.tray.set_running(False)
        elif status == "idle":
            self.overlay.hide()
            self.window.set_status("Ready")
            self.window.set_listening(False)
            self.tray.set_running(False)
            self._holding_final = False

    def _on_error(self, message: str) -> None:
        self.window.set_status(message)
        self.overlay.show_status(message, error=True)
        self._show_settings()

    def _tick(self) -> None:
        listening = self.controller.running
        self.window.meter.set_level(self.controller.level if listening else 0.0)
        # A pause between sentences used to hide the bar after 4 seconds, which
        # looked like the captions had closed. Leave them up through a normal
        # quiet stretch, and clear only after the audio has been finished a while.
        if listening and self._holding_final and time.monotonic() - self._final_at > 20:
            self.overlay.clear_caption()
            self._holding_final = False

    def _show_settings(self) -> None:
        socket = self.server.nextPendingConnection()
        if socket is not None:
            socket.disconnectFromServer()
            socket.deleteLater()
        self.window.show()
        self.window.raise_()
        self.window.activateWindow()

    def _tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._show_settings()

    def _copy_caption(self) -> None:
        text = self.controller.last_caption.strip()
        if not text:
            return
        self.qt.clipboard().setText(text)
        self.tray.showMessage("LinguaLive", "Caption copied.", QSystemTrayIcon.MessageIcon.NoIcon, 1500)

    def _tray_hint(self) -> None:
        shortcut = display_hotkey(self.settings.hotkey)
        self.tray.showMessage(
            "LinguaLive is still running",
            f"Press {shortcut} to show captions.",
            QSystemTrayIcon.MessageIcon.NoIcon,
            3500,
        )

    def shutdown(self) -> None:
        self.clock.stop()
        self.hotkeys.clear()
        self.controller.stop()
        self.overlay.hide()
        self.tray.hide()
        self.server.close()
        self.qt.quit()


def run_check_ui(qt_app: QApplication) -> int:
    settings = Settings()
    settings.font_size = 28
    settings.opacity = 0.92
    overlay = Overlay(settings)
    controller = Controller(settings)
    window = SettingsWindow(settings, controller, overlay)
    window.write_on_close = False
    window.show()
    qt_app.processEvents()
    overlay.show_preview()
    qt_app.processEvents()
    out = Path("build")
    out.mkdir(exist_ok=True)
    settings_image = out / "ui-settings.png"
    overlay_image = out / "ui-overlay.png"
    window.show_page(2)
    qt_app.processEvents()
    models_image = out / "ui-models.png"
    window.grab().save(str(models_image))
    window.show_page(1)
    qt_app.processEvents()
    overlay.show_preview()
    qt_app.processEvents()
    captions_image = out / "ui-captions.png"
    window.grab().save(str(captions_image))
    window.show_page(0)
    qt_app.processEvents()
    window.grab().save(str(settings_image))
    overlay.panel.grab().save(str(overlay_image))
    window.close()
    overlay.close()
    if settings_image.stat().st_size < 1000 or overlay_image.stat().st_size < 500:
        print("UI check failed: screenshots were empty", file=sys.stderr)
        return 1
    print(f"wrote {settings_image} and {overlay_image}")
    return 0


def list_devices() -> int:
    from lingualive.audio.devices import list_input_devices, list_output_devices

    inputs = list_input_devices()
    outputs = list_output_devices()
    if not inputs and not outputs:
        print("No audio devices found.", file=sys.stderr)
        return 1
    for device in inputs:
        print(f"input\t{device.id}\t{device.name}\tdefault={int(device.is_default)}")
    for device in outputs:
        print(f"output\t{device.id}\t{device.name}\tdefault={int(device.is_default)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    configure_environment()
    setup_logging()
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LinguaLive.Desktop")
    if "--list-devices" in argv:
        return list_devices()

    check_ui = "--check-ui" in argv
    qt_app = QApplication(argv)
    qt_app.setApplicationName("LinguaLive")
    qt_app.setOrganizationName("LinguaLive")
    qt_app.setQuitOnLastWindowClosed(False)
    qt_app.setStyle("Fusion")
    qt_app.setStyleSheet(STYLESHEET)
    apply_palette(qt_app)
    qt_app.setWindowIcon(app_icon(64))
    if check_ui:
        code = run_check_ui(qt_app)
        return code
    if another_instance_is_running():
        return 0

    settings = Settings.load()
    app = App(qt_app, settings)
    if not settings.first_run_complete or not QSystemTrayIcon.isSystemTrayAvailable():
        app.window.show()
    qt_app._lingualive = app  # type: ignore[attr-defined]
    return qt_app.exec()
