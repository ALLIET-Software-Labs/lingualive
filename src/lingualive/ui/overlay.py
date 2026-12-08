"""Always-on-top caption overlay."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from lingualive.config import Settings
from lingualive.languages import language_name
from lingualive.ui.theme import AMBER, CREAM, DANGER, MUTED, ui_font


def _word_key(word: str) -> str:
    return "".join(character for character in word.casefold() if character.isalnum() or character in "'’")


# Pairs made only of these words show up in almost every sentence. Sharing
# one of them is not evidence that the new guess is the same stretch of speech.
_COMMON_WORDS = {
    "a", "an", "the", "and", "or", "but", "to", "of", "in", "on", "at", "for",
    "from", "with", "by", "as", "is", "are", "was", "were", "be", "been", "being",
    "it", "its", "this", "that", "these", "those", "we", "you", "they", "he", "she",
    "i", "my", "our", "your", "their", "have", "has", "had", "do", "did", "just",
    "not", "so", "if", "into", "over", "about", "there", "going", "doing", "only",
    "thing", "what", "when", "where", "which", "would", "could", "should",
}


def _distinctive(token: str) -> bool:
    return len(token) >= 4 and token not in _COMMON_WORDS


def _novel_tail(previous: list[str], incoming: list[str]) -> list[str]:
    """Words in the new guess that were not already said in the visible line."""
    old = [_word_key(word) for word in previous]
    new = [_word_key(word) for word in incoming]
    if len(old) < 2 or len(new) < 2:
        return list(incoming)
    pairs = {
        (old[index], old[index + 1])
        for index in range(len(old) - 1)
        if _distinctive(old[index]) or _distinctive(old[index + 1])
    }
    shared_end = 0
    for index in range(len(new) - 1):
        pair = (new[index], new[index + 1])
        if pair in pairs and (_distinctive(pair[0]) or _distinctive(pair[1])):
            shared_end = index + 2
    if shared_end == 0:
        return list(incoming)
    recent = {token for token in old[-8:] if token}
    tail = incoming[shared_end:]
    while tail and _word_key(tail[0]) in recent:
        tail = tail[1:]
    return tail


def collapse_repeated_span(words: list[str]) -> list[str]:
    """Drop a phrase that shows up again in the line the reader is still on.

    "out and this out and this" and a whole sentence pasted a second time are
    the same words coming back, including short words like "out" and "this".
    """
    keys = [_word_key(word) for word in words]
    drop: set[int] = set()
    count = len(keys)
    for size, limit in ((4, 24), (3, 24), (2, 6)):
        seen: dict[tuple[str, ...], int] = {}
        index = 0
        while index + size <= count:
            if index in drop:
                index += 1
                continue
            unit = tuple(keys[index : index + size])
            if not any(unit):
                index += 1
                continue
            prior = seen.get(unit)
            if prior is not None and index - prior <= limit:
                drop.update(range(index, index + size))
            elif prior is None:
                seen[unit] = index
            index += 1
    if not drop:
        return list(words)
    return [word for index, word in enumerate(words) if index not in drop]


def merge_caption_words(previous: list[str], incoming: list[str]) -> list[str]:
    """Add words the reader has not already seen. A rephrased guess is not a second copy."""
    if not incoming:
        return collapse_repeated_span(previous)
    if not previous:
        return collapse_repeated_span(incoming)
    old = [_word_key(word) for word in previous]
    new = [_word_key(word) for word in incoming]
    if len(new) >= len(old) and new[: len(old)] == old:
        joined = previous + incoming[len(old) :]
    elif len(new) <= len(old) and (old[-len(new) :] == new or old[: len(new)] == new):
        joined = list(previous)
    else:
        overlap = 0
        for size in range(min(len(old), len(new)), 0, -1):
            if old[-size:] == new[:size]:
                overlap = size
                break
        if overlap:
            joined = previous + incoming[overlap:]
        else:
            joined = previous + _novel_tail(previous, incoming)
    return collapse_repeated_span(joined)


def live_caption_words(stable: list[str], provisional: list[str]) -> list[str]:
    """Locked words stay. The latest guess replaces only the unstable ending."""
    if not provisional:
        return list(stable)
    old = [_word_key(word) for word in stable]
    new = [_word_key(word) for word in provisional]
    start = 0
    for size in range(min(len(old), len(new)), 0, -1):
        if old[-size:] == new[:size]:
            start = size
            break
    return list(stable) + list(provisional[start:])


def _gear_path(center: float = 14.0) -> QPainterPath:
    """A toothed cog. A ring with spokes reads as a sun at this size."""
    import math

    path = QPainterPath()
    path.setFillRule(Qt.FillRule.OddEvenFill)
    teeth = 6
    outer = 9.0
    inner = 6.2
    points: list[tuple[float, float]] = []
    for tooth in range(teeth):
        base = (tooth / teeth) * math.tau - math.pi / 2
        span = math.tau / teeth
        for fraction, radius in ((0.08, inner), (0.28, outer), (0.72, outer), (0.92, inner)):
            angle = base + fraction * span
            points.append((center + math.cos(angle) * radius, center + math.sin(angle) * radius))
    path.moveTo(points[0][0], points[0][1])
    for x, y in points[1:]:
        path.lineTo(x, y)
    path.closeSubpath()
    path.addEllipse(center - 2.3, center - 2.3, 4.6, 4.6)
    return path


class IconButton(QPushButton):
    """Small close or settings control drawn to match the caption card."""

    def __init__(self, kind: str, tip: str) -> None:
        super().__init__()
        self._kind = kind
        self.setFixedSize(28, 28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFlat(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolTip(tip)
        self.setAccessibleName(tip)

    def paintEvent(self, _event) -> None:
        from PySide6.QtGui import QColor, QPainter

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.underMouse():
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(246, 241, 231, 36))
            painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 8, 8)
        pen = QPen(QColor(CREAM))
        pen.setWidthF(1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self._kind == "close":
            painter.drawLine(9, 9, 19, 19)
            painter.drawLine(19, 9, 9, 19)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(CREAM))
            painter.drawPath(_gear_path())
        painter.end()


class Overlay(QWidget):
    settingsRequested = Signal()
    closed = Signal()

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._settings = settings
        self._align = settings.position
        self._anchor: QPoint | None = None
        self._user_moved = False
        self._drag_offset: QPoint | None = None
        self._click_through = False
        self._dismissed = False
        self._mode = "hidden"
        self._caption_source = ""
        self._stable_words: list[str] = []
        self._live_words: list[str] = []
        self._locked_lines: list[str] = []
        self._line_width = 0
        self.setWindowTitle("LinguaLive captions")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._apply_flags(False)

        self.panel = QFrame()
        self.panel.setObjectName("captionPanel")
        self.panel.setMouseTracking(True)
        self.panel.installEventFilter(self)
        self._resize_edge = ""
        self._resize_origin: QPoint | None = None
        self._resize_geometry = None
        shadow = QGraphicsDropShadowEffect(self.panel)
        shadow.setBlurRadius(28)
        shadow.setOffset(0, 10)
        shadow.setColor(self._color(0, 0, 0, 160))
        self.panel.setGraphicsEffect(shadow)

        self.dot = QLabel()
        self.dot.setFixedSize(8, 8)
        self.language = QLabel("Detecting")
        self.language.setFont(ui_font(12, QFont.Weight.DemiBold))
        self.committed = QLabel("")
        self.committed.setWordWrap(True)
        self.committed.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.committed.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self.committed.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.committed.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.provisional = QLabel("")
        self.provisional.hide()
        self.provisional.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.language.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.dot.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self.settings_button = IconButton("settings", "Settings")
        self.close_button = IconButton("close", "Hide captions")
        self.settings_button.clicked.connect(self.settingsRequested.emit)
        self.close_button.clicked.connect(self._hide_captions)

        badge = QHBoxLayout()
        badge.setContentsMargins(0, 0, 0, 0)
        badge.setSpacing(4)
        badge.addWidget(self.dot, 0, Qt.AlignmentFlag.AlignVCenter)
        badge.addWidget(self.language, 0, Qt.AlignmentFlag.AlignVCenter)
        badge.addStretch(1)
        badge.addWidget(self.settings_button, 0, Qt.AlignmentFlag.AlignVCenter)
        badge.addWidget(self.close_button, 0, Qt.AlignmentFlag.AlignVCenter)

        body = QVBoxLayout(self.panel)
        body.setContentsMargins(28, 10, 20, 12)
        body.setSpacing(6)
        body.addLayout(badge)
        body.addWidget(self.committed)
        body.addWidget(self.provisional)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.panel)

        self.apply_appearance(settings)
        self._set_dot(AMBER)
        self.committed.setAccessibleName("Live English subtitles")
        screen = QApplication.primaryScreen()
        if screen is not None:
            screen.availableGeometryChanged.connect(self._on_screen_changed)
        self._apply_fixed_shape()

    def apply_appearance(self, settings: Settings) -> None:
        self._settings = settings
        self._style_panel()
        # A saved size and position stay where the user put them.
        if settings.overlay_anchor_x is None:
            self._align = settings.position if settings.position in ("top", "bottom") else "bottom"
        if settings.click_through != self._click_through:
            visible = self.isVisible()
            self._apply_flags(settings.click_through)
            if visible:
                self.show()
        self.language.setVisible(settings.show_language and self._mode == "caption")
        if self._mode == "caption":
            self._use_caption_fonts()
        else:
            self._use_status_fonts()
        if self.isVisible():
            self._relayout()

    def show_caption(self, committed: str, provisional: str, language: str, finalized: bool) -> None:
        if not committed and not provisional:
            return
        if finalized:
            text = committed.strip()
        else:
            text = f"{committed} {provisional}".strip()
        self._caption_source = text
        self._mode = "caption"
        self._use_caption_fonts()
        self.committed.setWordWrap(False)
        self.language.setText(language_name(language or None))
        self.language.setVisible(self._settings.show_language)
        self._set_dot(AMBER)
        self._present()
        self.provisional.clear()
        self.provisional.hide()
        self._enqueue_caption(text)

    def clear_caption(self) -> None:
        """Remove a finished line so it does not sit on screen after the speech has moved on."""
        if self._mode != "caption":
            return
        self._mode = "hidden"
        self._caption_source = ""
        self._stable_words = []
        self._live_words = []
        self._locked_lines = []
        self.committed.clear()
        self.committed.setAccessibleName("Live English subtitles")
        self.provisional.clear()
        self.hide()

    def show_preview(self) -> None:
        self._dismissed = False
        self.show_caption("The train arrives at seven.", "The doors are open.", "es", False)
        self.language.setText("Preview")
        self.language.setVisible(True)

    def show_listening(self) -> None:
        self._dismissed = False
        self._mode = "status"
        self._use_status_fonts()
        self.committed.setWordWrap(True)
        self.committed.setTextFormat(Qt.TextFormat.PlainText)
        self.committed.setText("Listening")
        self.committed.setAccessibleName("Listening")
        self.provisional.hide()
        self.provisional.clear()
        self.language.hide()
        self._set_dot("#7dcea0")
        self._present()

    def show_status(self, message: str, *, error: bool = False) -> None:
        self._dismissed = False
        self._mode = "error" if error else "status"
        self._use_status_fonts()
        self.committed.setWordWrap(True)
        self.committed.setTextFormat(Qt.TextFormat.PlainText)
        self.committed.setText(message)
        self.provisional.hide()
        self.provisional.clear()
        self.language.hide()
        self._set_dot(DANGER if error else AMBER)
        self._present()

    def mousePressEvent(self, event) -> None:
        self._begin_pointer(event.position().toPoint(), event.globalPosition().toPoint(), event.button())

    def mouseMoveEvent(self, event) -> None:
        self._move_pointer(event.position().toPoint(), event.globalPosition().toPoint())

    def mouseReleaseEvent(self, event) -> None:
        self._end_pointer()

    def eventFilter(self, watched, event) -> bool:
        if watched is not self.panel or self._click_through:
            return super().eventFilter(watched, event)
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress:
            self._begin_pointer(event.position().toPoint(), event.globalPosition().toPoint(), event.button())
            return True
        if kind == QEvent.Type.MouseMove:
            self._move_pointer(event.position().toPoint(), event.globalPosition().toPoint())
            return True
        if kind == QEvent.Type.MouseButtonRelease:
            self._end_pointer()
            return True
        return super().eventFilter(watched, event)

    def _begin_pointer(self, local: QPoint, global_pos: QPoint, button) -> None:
        if self._click_through or button != Qt.MouseButton.LeftButton:
            return
        edge = self._edge_at(local)
        if edge:
            self._resize_edge = edge
            self._resize_origin = global_pos
            self._resize_geometry = self.frameGeometry()
            self._drag_offset = None
            return
        self._resize_edge = ""
        self._drag_offset = global_pos - self.frameGeometry().topLeft()

    def _move_pointer(self, local: QPoint, global_pos: QPoint) -> None:
        if self._click_through:
            return
        if self._resize_edge and self._resize_origin is not None and self._resize_geometry is not None:
            self._resize_to(global_pos)
            return
        if self._drag_offset is not None:
            geo = self._screen_geo()
            pos = global_pos - self._drag_offset
            x = min(max(geo.left(), pos.x()), geo.right() - self.width() + 1)
            y = min(max(geo.top(), pos.y()), geo.bottom() - self.height() + 1)
            self.move(x, y)
            return
        self._set_resize_cursor(self._edge_at(local))

    def _end_pointer(self) -> None:
        moved = self._drag_offset is not None or bool(self._resize_edge)
        self._drag_offset = None
        self._resize_edge = ""
        self._resize_origin = None
        self._resize_geometry = None
        self.panel.setCursor(Qt.CursorShape.ArrowCursor)
        if not moved:
            return
        frame = self.frameGeometry()
        self._settings.overlay_anchor_x = frame.x()
        self._settings.overlay_anchor_y = frame.y()
        self._settings.overlay_width = frame.width()
        self._settings.overlay_height = frame.height()
        self._user_moved = True
        self._settings.save()

    def _edge_at(self, local: QPoint) -> str:
        margin = 10
        left = local.x() <= margin
        right = local.x() >= self.width() - margin
        top = local.y() <= margin
        bottom = local.y() >= self.height() - margin
        if top and left:
            return "tl"
        if top and right:
            return "tr"
        if bottom and left:
            return "bl"
        if bottom and right:
            return "br"
        if left:
            return "l"
        if right:
            return "r"
        if top:
            return "t"
        if bottom:
            return "b"
        return ""

    def _set_resize_cursor(self, edge: str) -> None:
        cursors = {
            "l": Qt.CursorShape.SizeHorCursor,
            "r": Qt.CursorShape.SizeHorCursor,
            "t": Qt.CursorShape.SizeVerCursor,
            "b": Qt.CursorShape.SizeVerCursor,
            "tl": Qt.CursorShape.SizeFDiagCursor,
            "br": Qt.CursorShape.SizeFDiagCursor,
            "tr": Qt.CursorShape.SizeBDiagCursor,
            "bl": Qt.CursorShape.SizeBDiagCursor,
        }
        self.panel.setCursor(cursors.get(edge, Qt.CursorShape.ArrowCursor))

    def _resize_to(self, global_pos: QPoint) -> None:
        start = self._resize_geometry
        origin = self._resize_origin
        if start is None or origin is None:
            return
        dx = global_pos.x() - origin.x()
        dy = global_pos.y() - origin.y()
        geo = self._screen_geo()
        min_w, min_h = 360, self._min_height()
        x, y, w, h = start.x(), start.y(), start.width(), start.height()
        edge = self._resize_edge
        if "l" in edge:
            x += dx
            w -= dx
        if "r" in edge:
            w += dx
        if "t" in edge:
            y += dy
            h -= dy
        if "b" in edge:
            h += dy
        if w < min_w:
            if "l" in edge:
                x -= min_w - w
            w = min_w
        if h < min_h:
            if "t" in edge:
                y -= min_h - h
            h = min_h
        w = min(w, geo.width())
        h = min(h, geo.height())
        x = min(max(geo.left(), x), geo.right() - w + 1)
        y = min(max(geo.top(), y), geo.bottom() - h + 1)
        self.setFixedSize(w, h)
        self.panel.setFixedSize(w, h)
        self.move(x, y)
        self._fit_current_caption()

    def _min_height(self) -> int:
        return 28 + QFontMetrics(self._caption_font()).lineSpacing() + 28

    def place_preset(self, position: str) -> None:
        self._settings.position = position
        self._settings.overlay_anchor_x = None
        self._settings.overlay_anchor_y = None
        self._user_moved = False
        self._align = position
        self._anchor = None
        if self.isVisible():
            self._relayout()

    def _hide_captions(self) -> None:
        self._dismissed = True
        self.hide()
        self.closed.emit()

    def _apply_fixed_shape(self) -> None:
        """Keep the size the user chose. The first launch is a wide bar they can move and resize."""
        geo = self._screen_geo()
        if self._settings.overlay_width and self._settings.overlay_height:
            width = self._settings.overlay_width
            height = self._settings.overlay_height
        else:
            width = min(960, max(480, geo.width() - 160))
            height = self._default_height()
        width = max(360, min(int(width), geo.width()))
        height = max(self._min_height(), min(int(height), geo.height()))
        self.panel.setFixedSize(width, height)
        self.setFixedSize(width, height)
        self._size_caption_label()

    def _default_height(self) -> int:
        text_height = QFontMetrics(self._caption_font()).lineSpacing() * 2 + 8
        return 10 + 28 + 6 + text_height + 12

    def _size_caption_label(self) -> None:
        text_height = max(QFontMetrics(self._caption_font()).lineSpacing(), self.height() - 56)
        self.committed.setFixedHeight(text_height)

    def _enqueue_caption(self, text: str) -> None:
        """Add words onto the line. A word that has been shown stays shown."""
        incoming = text.split()
        if not self._line_width:
            self._line_width = self._caption_line_width()
        if not incoming and not self._stable_words:
            return
        merged = merge_caption_words(self._stable_words, incoming)
        old = [_word_key(word) for word in self._stable_words]
        new = [_word_key(word) for word in merged]
        if new[: len(old)] != old:
            self._locked_lines = []
            self._stable_words = []
            self._append_words(merged)
        else:
            self._append_words(merged[len(self._stable_words) :])
        self._paint_caption()

    def _paint_caption(self) -> None:
        shown = self._visible_lines()
        if not shown or shown == self.committed.text():
            return
        self.committed.setTextFormat(Qt.TextFormat.PlainText)
        self.committed.setText(shown)
        self.committed.setAccessibleName(shown)

    def _append_words(self, words: list[str]) -> None:
        if not words:
            return
        metrics = QFontMetrics(self._caption_font())
        width = self._caption_line_width()
        if not self._locked_lines:
            self._locked_lines = [""]
        for word in words:
            candidate = f"{self._locked_lines[-1]} {word}".strip()
            if self._locked_lines[-1] and metrics.horizontalAdvance(candidate) > width:
                self._locked_lines.append(word)
            else:
                self._locked_lines[-1] = candidate
            self._stable_words.append(word)

    def _visible_lines(self) -> str:
        # Show only the lines that fit, so a word is never sliced by the box.
        # The newest line stays. An older line leaves once the box is full.
        lines = [line for line in self._locked_lines if line]
        return "\n".join(lines[-self._line_capacity() :])

    def _caption_line_width(self) -> int:
        # Margins are 48px. Extra slack keeps the last glyph inside the card.
        return max(280, self.width() - 72)

    def _line_capacity(self) -> int:
        spacing = max(1, QFontMetrics(self._caption_font()).lineSpacing())
        height = self.committed.height() or spacing * 2
        return max(1, (height + 2) // spacing)

    def _fit_current_caption(self) -> None:
        self._size_caption_label()
        if self._mode != "caption" or not self._stable_words:
            return
        width = self._caption_line_width()
        if not self._line_width or abs(width - self._line_width) <= 8:
            return
        kept = list(self._stable_words)
        self._line_width = width
        self._locked_lines = []
        self._stable_words = []
        self._append_words(kept)
        shown = self._visible_lines()
        if shown and shown != self.committed.text():
            self.committed.setText(shown)

    def _present(self) -> None:
        if self._dismissed:
            return
        if self._drag_offset is None and not self._resize_edge:
            self._relayout()
        if not self.isVisible():
            self.show()
        self.raise_()

    def _relayout(self) -> None:
        if self._drag_offset is not None or self._resize_edge:
            return
        self._apply_fixed_shape()
        geo = self._screen_geo()
        if self._settings.overlay_anchor_x is not None and self._settings.overlay_anchor_y is not None:
            x = self._settings.overlay_anchor_x
            y = self._settings.overlay_anchor_y
        elif self._align == "top":
            x = geo.left() + max(0, (geo.width() - self.width()) // 2)
            y = geo.top() + 24
        else:
            x = geo.left() + max(0, (geo.width() - self.width()) // 2)
            y = geo.bottom() - self.height() - 24
        x = min(max(geo.left(), x), max(geo.left(), geo.right() - self.width() + 1))
        y = min(max(geo.top(), y), max(geo.top(), geo.bottom() - self.height() + 1))
        self.move(x, y)

    def _on_screen_changed(self, *_args) -> None:
        if self.isVisible() and not self._dismissed:
            self._relayout()

    def _screen_geo(self):
        screen = self.screen() if self.isVisible() else None
        if screen is None:
            screen = QApplication.primaryScreen()
        return screen.availableGeometry()

    def _apply_flags(self, click_through: bool) -> None:
        self._click_through = click_through
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        if click_through:
            flags |= Qt.WindowType.WindowTransparentForInput
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, click_through)

    def _style_panel(self) -> None:
        alpha = int(self._settings.opacity * 255)
        self.panel.setStyleSheet(
            "QFrame#captionPanel {"
            f"background-color: rgba(18, 14, 10, {alpha});"
            "border-radius: 16px;"
            "border: 1px solid rgba(246, 241, 231, 28);"
            "}"
            f"QLabel {{ color: {CREAM}; background: transparent; }}"
        )
        self.provisional.setStyleSheet(f"color: {MUTED}; background: transparent;")

    def _caption_font(self) -> QFont:
        font = QFont(self._settings.caption_font)
        font.setFamilies([self._settings.caption_font, "Segoe UI", "Ubuntu", "Noto Sans", "Sans Serif"])
        font.setPixelSize(self._settings.font_size)
        font.setWeight(QFont.Weight.DemiBold)
        return font

    def _use_caption_fonts(self) -> None:
        # The app stylesheet pins every label at 14px, so the caption size has to
        # be set on this label or the card and the text will not match.
        color = self._settings.caption_color
        family = self._settings.caption_font
        self.committed.setStyleSheet(
            "background: transparent; "
            f"color: {color}; font-family: \"{family}\"; "
            f"font-size: {self._settings.font_size}px; font-weight: 600;"
        )

    def _use_status_fonts(self) -> None:
        size = min(22, self._settings.font_size)
        self.committed.setStyleSheet(
            f"color: {CREAM}; background: transparent; font-size: {size}px; font-weight: 600;"
        )

    def _set_dot(self, color: str) -> None:
        self.dot.setStyleSheet(f"background: {color}; border-radius: 4px;")

    @staticmethod
    def _color(red: int, green: int, blue: int, alpha: int):
        from PySide6.QtGui import QColor

        return QColor(red, green, blue, alpha)
