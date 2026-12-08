"""Open LinguaLive from Windows startup or a Linux login session.

There is no account. The checkbox only adds or removes an autostart entry.
"""

from __future__ import annotations

import sys
from pathlib import Path


def startup_command() -> str:
    if getattr(sys, "frozen", False):
        return f'"{sys.executable}"'
    return f'"{sys.executable}" -m lingualive'


def set_launch_at_startup(enabled: bool) -> None:
    if sys.platform == "win32":
        _set_windows(enabled)
    elif sys.platform.startswith("linux"):
        _set_linux(enabled)


def _set_windows(enabled: bool) -> None:
    import winreg

    path = r"Software\Microsoft\Windows\CurrentVersion\Run"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path, 0, winreg.KEY_SET_VALUE) as key:
        if enabled:
            winreg.SetValueEx(key, "LinguaLive", 0, winreg.REG_SZ, startup_command())
            return
        try:
            winreg.DeleteValue(key, "LinguaLive")
        except FileNotFoundError:
            pass


def _linux_autostart_path() -> Path:
    return Path.home() / ".config" / "autostart" / "lingualive.desktop"


def _set_linux(enabled: bool) -> None:
    path = _linux_autostart_path()
    if not enabled:
        if path.exists():
            path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "[Desktop Entry]",
                "Type=Application",
                "Name=LinguaLive",
                "Comment=Live English subtitles",
                f"Exec={startup_command()}",
                "X-GNOME-Autostart-enabled=true",
                "Terminal=false",
                "",
            ]
        ),
        encoding="utf-8",
    )
