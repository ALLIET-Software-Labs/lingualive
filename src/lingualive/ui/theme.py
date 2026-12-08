"""Colors, type, and the application icon."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPalette, QPixmap

INK = "#14120e"
INK_RAISED = "#1c1914"
PANEL = "#221e18"
LINE = "#3a342b"
CREAM = "#f6f1e7"
MUTED = "#a89c8c"
AMBER = "#ef9f45"
AMBER_DEEP = "#2a1c0c"
LIVE = "#7dcea0"
DANGER = "#e07a5f"

FONT_STACK = ["Segoe UI", "Ubuntu", "Noto Sans", "DejaVu Sans", "Sans Serif"]


def ui_font(pixels: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    font = QFont()
    font.setFamilies(FONT_STACK)
    font.setPixelSize(pixels)
    font.setWeight(weight)
    return font


def apply_palette(app) -> None:
    palette = app.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor(INK))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(CREAM))
    palette.setColor(QPalette.ColorRole.Base, QColor("#201c17"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(PANEL))
    palette.setColor(QPalette.ColorRole.Text, QColor(CREAM))
    palette.setColor(QPalette.ColorRole.Button, QColor(PANEL))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(CREAM))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(AMBER))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(AMBER_DEEP))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(PANEL))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(CREAM))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#8c8275"))
    app.setPalette(palette)


def branded_icon_path() -> Path | None:
    """The app icon, from the install bundle or the project assets folder."""
    candidates: list[Path] = []
    bundled = getattr(sys, "_MEIPASS", None)
    if bundled:
        candidates.append(Path(bundled) / "assets" / "lingualive-icon.jpg")
    candidates.append(Path(__file__).resolve().parents[3] / "assets" / "lingualive-icon.jpg")
    for path in candidates:
        if path.is_file():
            return path
    return None


def app_icon(size: int = 64, listening: bool = False) -> QIcon:
    icon_path = branded_icon_path()
    if icon_path is not None:
        pixmap = QPixmap(str(icon_path))
        if not pixmap.isNull():
            return QIcon(pixmap.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(AMBER if listening else "#2c261f"))
    radius = size * 0.24
    painter.drawRoundedRect(0, 0, size, size, radius, radius)
    painter.setPen(QColor(AMBER_DEEP if listening else CREAM))
    painter.setFont(ui_font(int(size * 0.4), QFont.Weight.DemiBold))
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "Ll")
    painter.end()
    return QIcon(pixmap)


STYLESHEET = f"""
QWidget {{
    color: {CREAM};
    font-family: "Segoe UI", "Ubuntu", "Noto Sans", sans-serif;
    font-size: 14px;
}}
QWidget#root {{
    background: {INK};
}}
QWidget#rail {{
    background: {INK_RAISED};
    border-right: 1px solid {LINE};
}}
QLabel#wordmark {{
    font-size: 22px;
    font-weight: 600;
    color: {CREAM};
}}
QLabel#tagline, QLabel#muted, QLabel#footerStatus {{
    color: {MUTED};
}}
QLabel#pageTitle {{
    font-size: 26px;
    font-weight: 600;
}}
QLabel#pageSubtitle {{
    color: {MUTED};
    font-size: 14px;
}}
QLabel#sectionLabel {{
    font-size: 13px;
    font-weight: 600;
    color: {CREAM};
}}
QPushButton#navButton {{
    text-align: left;
    padding: 10px 12px;
    border: 1px solid transparent;
    border-radius: 10px;
    background: transparent;
    color: {CREAM};
}}
QPushButton#navButton:checked {{
    background: #3a2a18;
    color: {CREAM};
}}
QPushButton#navButton:hover {{
    background: #2a241c;
}}
QPushButton#primaryButton {{
    background: {AMBER};
    color: {AMBER_DEEP};
    border: none;
    border-radius: 10px;
    padding: 10px 16px;
    font-weight: 600;
}}
QPushButton#primaryButton:hover {{
    background: #f3b15f;
}}
QPushButton#primaryButton:disabled {{
    background: #5c4a32;
    color: #c8b49a;
}}
QPushButton#quietButton, QPushButton#segment {{
    background: transparent;
    color: {CREAM};
    border: 1px solid {LINE};
    border-radius: 10px;
    padding: 8px 12px;
}}
QPushButton#quietButton:hover, QPushButton#segment:hover {{
    border-color: #6a5b48;
}}
QPushButton#segment:checked {{
    background: {AMBER};
    color: {AMBER_DEEP};
    border-color: {AMBER};
    font-weight: 600;
}}
QFrame#card {{
    background: {PANEL};
    border: 1px solid {LINE};
    border-radius: 14px;
}}
QFrame#notice {{
    background: #3a2a18;
    border: 1px solid #6a4b28;
    border-radius: 12px;
}}
QComboBox, QKeySequenceEdit {{
    background: #201c17;
    border: 1px solid {LINE};
    border-radius: 8px;
    padding: 6px 8px;
    min-height: 22px;
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
}}
QComboBox QAbstractItemView {{
    background: #201c17;
    color: {CREAM};
    selection-background-color: #3a2a18;
    border: 1px solid {LINE};
}}
QCheckBox {{
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid #6a5b48;
    border-radius: 4px;
    background: #201c17;
}}
QCheckBox::indicator:checked {{
    background: {AMBER};
    border-color: {AMBER};
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: #3a342b;
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 16px;
    margin: -6px 0;
    background: {AMBER};
    border-radius: 8px;
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
"""
