"""System tray icon and menu."""

from __future__ import annotations

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from lingualive.hotkey import display_hotkey
from lingualive.ui.theme import app_icon


class TrayIcon(QSystemTrayIcon):
    def __init__(self, hotkey: str) -> None:
        super().__init__(app_icon(32))
        self.hotkey = hotkey
        self.menu = QMenu()
        self.toggle_action = QAction("Start listening")
        self.settings_action = QAction("Settings")
        self.copy_action = QAction("Copy last caption")
        self.copy_action.setEnabled(False)
        quit_action = QAction("Quit")
        self.menu.addAction(self.toggle_action)
        self.menu.addAction(self.settings_action)
        self.menu.addAction(self.copy_action)
        self.menu.addSeparator()
        self.menu.addAction(quit_action)
        self.setContextMenu(self.menu)
        self.quit_action = quit_action
        self.set_running(False)

    def set_hotkey(self, hotkey: str) -> None:
        self.hotkey = hotkey
        self._tooltip(self.toggle_action.text().startswith("Stop"))

    def set_running(self, running: bool) -> None:
        self.toggle_action.setText("Stop listening" if running else "Start listening")
        self.setIcon(app_icon(32, listening=running))
        self._tooltip(running)

    def set_has_caption(self, has_caption: bool) -> None:
        self.copy_action.setEnabled(has_caption)

    def _tooltip(self, running: bool) -> None:
        shortcut = display_hotkey(self.hotkey)
        if running:
            self.setToolTip(f"LinguaLive is listening · {shortcut} to hide")
        else:
            self.setToolTip(f"LinguaLive · {shortcut} to listen")
