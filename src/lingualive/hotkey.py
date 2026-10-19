"""Global shortcut parsing. The listener is started only by the running app."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

_MODIFIERS = {
    "ctrl": "<ctrl>",
    "control": "<ctrl>",
    "shift": "<shift>",
    "alt": "<alt>",
    "altgr": "<alt_gr>",
    "win": "<cmd>",
    "super": "<cmd>",
    "cmd": "<cmd>",
    "meta": "<cmd>",
}
_NAMED = {
    "space": "<space>",
    "tab": "<tab>",
    "enter": "<enter>",
    "return": "<enter>",
    "esc": "<esc>",
    "escape": "<esc>",
    "up": "<up>",
    "down": "<down>",
    "left": "<left>",
    "right": "<right>",
}
_MODIFIER_TOKENS = set(_MODIFIERS.values())


def normalize_hotkey(sequence: str) -> str:
    parts = [part.strip().lower() for part in sequence.replace(" ", "").split("+")]
    return "+".join(part for part in parts if part)


def display_hotkey(hotkey: str) -> str:
    names = {
        "ctrl": "Ctrl",
        "control": "Ctrl",
        "shift": "Shift",
        "alt": "Alt",
        "win": "Win",
        "meta": "Win",
        "super": "Win",
        "cmd": "Cmd",
    }
    parts = []
    for part in normalize_hotkey(hotkey).split("+"):
        if not part:
            continue
        if part in names:
            parts.append(names[part])
        elif len(part) == 1:
            parts.append(part.upper())
        else:
            parts.append(part.capitalize())
    return "+".join(parts)


def to_pynput(hotkey: str) -> str:
    parts = [part for part in normalize_hotkey(hotkey).split("+") if part]
    if not parts:
        raise ValueError("Choose a shortcut with at least one key.")
    converted: list[str] = []
    for part in parts:
        if part in _MODIFIERS:
            converted.append(_MODIFIERS[part])
        elif part in _NAMED:
            converted.append(_NAMED[part])
        elif part.startswith("f") and part[1:].isdigit():
            converted.append(f"<{part}>")
        elif len(part) == 1 and part.isprintable():
            converted.append(part)
        else:
            raise ValueError(f"LinguaLive can't use the {part} key in a global shortcut.")
    if not any(token in _MODIFIER_TOKENS for token in converted):
        raise ValueError("Add Ctrl, Alt, Shift, or the Windows key so the shortcut doesn't block typing.")
    return "+".join(converted)


class HotkeyManager(QObject):
    triggered = Signal()
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._listener = None
        self.hotkey = ""

    def set_hotkey(self, hotkey: str) -> None:
        self.clear()
        try:
            spec = to_pynput(hotkey)
        except ValueError as exc:
            self.failed.emit(str(exc))
            return
        try:
            from pynput import keyboard
        except Exception as exc:
            self.failed.emit(f"Global shortcuts are unavailable: {exc}")
            return
        try:
            listener = keyboard.GlobalHotKeys({spec: self._emit})
            listener.daemon = True
            listener.start()
        except Exception as exc:
            self.failed.emit(
                "Couldn't register that shortcut. It may already be used by another app. "
                f"({exc})"
            )
            return
        self._listener = listener
        self.hotkey = normalize_hotkey(hotkey)

    def clear(self) -> None:
        listener = self._listener
        self._listener = None
        if listener is not None:
            try:
                listener.stop()
            except Exception:
                pass

    def _emit(self) -> None:
        self.triggered.emit()
