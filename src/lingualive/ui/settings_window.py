"""Settings window."""

from __future__ import annotations

import logging
import sys
import threading

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from lingualive import __version__
from lingualive.config import CAPTION_COLORS, CAPTION_FONTS, PRESETS, DEVICE_PREFERENCES, Settings
from lingualive.controller import Controller
from lingualive.errors import humanize_error
from lingualive.hotkey import display_hotkey, normalize_hotkey, to_pynput
from lingualive.languages import LANGUAGE_CHOICES
from lingualive.paths import log_path, models_dir
from lingualive.startup import set_launch_at_startup
from lingualive.ui.overlay import Overlay
from lingualive.ui.theme import CREAM, MUTED, ui_font

log = logging.getLogger(__name__)

PAGES = (
    ("audio", "Audio"),
    ("captions", "Captions"),
    ("models", "Models"),
    ("shortcuts", "Shortcuts"),
    ("privacy", "Privacy"),
)

PAGE_COPY = {
    "audio": ("Audio", "Choose what LinguaLive listens to."),
    "captions": ("Captions", "Make the overlay easy to read from across the room."),
    "models": ("Models", "Pick Low, Medium, or High. A model marked on this PC is ready, and speech stays on this computer."),
    "shortcuts": ("Shortcuts", "Show and hide live captions without leaving what you're watching."),
    "privacy": ("Privacy", "Audio and subtitles never leave this machine."),
}


class Segmented(QWidget):
    changed = Signal(str)

    def __init__(self, options: list[tuple[str, str]]) -> None:
        super().__init__()
        self._buttons: dict[str, QPushButton] = {}
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        for ident, label in options:
            button = QPushButton(label)
            button.setCheckable(True)
            button.setObjectName("segment")
            button.setAccessibleName(label)
            button.clicked.connect(lambda _checked=False, value=ident: self.set_value(value, emit=True))
            self._buttons[ident] = button
            layout.addWidget(button)
        layout.addStretch(1)

    def value(self) -> str:
        for ident, button in self._buttons.items():
            if button.isChecked():
                return ident
        return next(iter(self._buttons))

    def set_value(self, ident: str, emit: bool = False) -> None:
        if ident not in self._buttons:
            return
        for key, button in self._buttons.items():
            button.setChecked(key == ident)
        if emit:
            self.changed.emit(ident)


class LevelMeter(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._level = 0.0
        self.setFixedHeight(14)
        self.setMinimumWidth(180)
        self.setAccessibleName("Input level")

    def set_level(self, value: float) -> None:
        self._level = max(0.0, min(1.0, value))
        self.update()

    def paintEvent(self, _event) -> None:
        from PySide6.QtGui import QColor, QPainter

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        bounds = self.rect().adjusted(0, 3, 0, -3)
        painter.setBrush(QColor("#2a241c"))
        painter.drawRoundedRect(bounds, 4, 4)
        span = int(bounds.width() * min(1.0, self._level * 8))
        if span > 0:
            painter.setBrush(QColor("#e07a5f" if self._level > 0.18 else "#7dcea0"))
            filled = bounds.adjusted(0, 0, -(bounds.width() - span), 0)
            painter.drawRoundedRect(filled, 4, 4)
        painter.end()


class ModelCard(QFrame):
    def __init__(self, on_click) -> None:
        super().__init__()
        self._on_click = on_click
        self.setObjectName("card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_click()
        super().mousePressEvent(event)


class SettingsWindow(QWidget):
    hotkeyChanged = Signal(str)
    trayHint = Signal()
    downloadFinished = Signal(bool, str)

    def __init__(self, settings: Settings, controller: Controller, overlay: Overlay) -> None:
        super().__init__()
        self.settings = settings
        self.controller = controller
        self.overlay = overlay
        self._loading = True
        self._downloading = False
        self.write_on_close = True
        self.setObjectName("root")
        self.setWindowTitle("LinguaLive")
        self.resize(1000, 820)
        self.setMinimumSize(860, 600)

        self.stack = QStackedWidget()
        self.nav_buttons: list[QPushButton] = []
        self._build_audio()
        self._build_captions()
        self._build_models()
        self._build_shortcuts()
        self._build_privacy()

        rail = QWidget()
        rail.setObjectName("rail")
        rail.setFixedWidth(220)
        rail_layout = QVBoxLayout(rail)
        rail_layout.setContentsMargins(16, 22, 16, 18)
        rail_layout.setSpacing(4)
        wordmark = QLabel("LinguaLive")
        wordmark.setObjectName("wordmark")
        tagline = QLabel("Live English subtitles")
        tagline.setObjectName("tagline")
        tagline.setWordWrap(True)
        rail_layout.addWidget(wordmark)
        rail_layout.addWidget(tagline)
        rail_layout.addSpacing(18)
        nav_group = QButtonGroup(self)
        nav_group.setExclusive(True)
        for index, (ident, label) in enumerate(PAGES):
            button = QPushButton(label)
            button.setObjectName("navButton")
            button.setCheckable(True)
            button.setAccessibleName(label)
            button.clicked.connect(lambda _checked=False, page=index: self.show_page(page))
            nav_group.addButton(button)
            self.nav_buttons.append(button)
            rail_layout.addWidget(button)
        rail_layout.addStretch(1)
        version = QLabel(f"Version {__version__}")
        version.setObjectName("muted")
        rail_layout.addWidget(version)

        self.page_title = QLabel("Audio")
        self.page_title.setObjectName("pageTitle")
        self.page_subtitle = QLabel("")
        self.page_subtitle.setObjectName("pageSubtitle")
        self.page_subtitle.setWordWrap(True)

        self.footer_status = QLabel("Ready")
        self.footer_status.setObjectName("footerStatus")
        self.footer_status.setWordWrap(True)
        self.start_button = QPushButton("Start listening")
        self.start_button.setObjectName("primaryButton")
        self.start_button.setAccessibleName("Start listening")
        self.start_button.clicked.connect(self._toggle_listening)

        footer = QHBoxLayout()
        footer.addWidget(self.footer_status, 1)
        footer.addWidget(self.start_button, 0)

        main = QVBoxLayout()
        main.setContentsMargins(28, 24, 28, 20)
        main.setSpacing(14)
        main.addWidget(self.page_title)
        main.addWidget(self.page_subtitle)
        main.addWidget(self.stack, 1)
        main.addLayout(footer)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(rail)
        root.addLayout(main, 1)

        self.downloadFinished.connect(self._apply_download_result)
        self._load_widgets()
        self.show_page(0)
        self._loading = False
        self._refresh_model_status()

    def show_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        ident = PAGES[index][0]
        title, subtitle = PAGE_COPY[ident]
        self.page_title.setText(title)
        self.page_subtitle.setText(subtitle)
        self.nav_buttons[index].setChecked(True)
        if ident == "models":
            self._refresh_model_status()
        if ident == "captions" and not self.controller.running:
            self.overlay.apply_appearance(self.settings)
            self.overlay.show_preview()
        elif ident != "captions" and not self.controller.running and self.overlay.isVisible():
            if self.overlay._mode == "caption" and self.overlay.language.text() == "Preview":
                self.overlay.hide()

    def set_status(self, text: str) -> None:
        self.footer_status.setText(text)

    def set_listening(self, listening: bool) -> None:
        self.start_button.setText("Stop listening" if listening else "Start listening")
        self.start_button.setAccessibleName(self.start_button.text())

    def closeEvent(self, event) -> None:
        if not self.write_on_close:
            event.accept()
            return
        self.settings.first_run_complete = True
        self.settings.save()
        if not self.controller.running:
            self.overlay.hide()
        if not self.settings.hinted_tray:
            self.settings.hinted_tray = True
            self.settings.save()
            self.trayHint.emit()
        event.accept()

    def _toggle_listening(self) -> None:
        self._persist()
        self.controller.toggle()

    def _persist(self) -> None:
        if self._loading:
            return
        previous_audio = (
            self.settings.audio_source,
            self.settings.input_device,
            self.settings.output_device,
        )
        previous_model = (self.settings.model_preset, self.settings.device_preference)
        settings = self.settings
        settings.audio_source = self.source.value()
        settings.input_device = self.mic_combo.currentData()
        settings.output_device = self.speaker_combo.currentData()
        settings.language = self.language_combo.currentData()
        settings.launch_at_startup = self.startup_check.isChecked()
        settings.font_size = self.font_slider.value()
        settings.caption_font = self.font_combo.currentData()
        settings.caption_color = self.color_combo.currentData()
        settings.opacity = self.opacity_slider.value() / 100
        settings.position = self.position.value()
        settings.show_language = self.language_check.isChecked()
        settings.click_through = self.click_through_check.isChecked()
        settings.model_preset = self._selected_preset()
        settings.device_preference = self.device_combo.currentData()
        settings.clamped()
        settings.save()
        self.overlay.apply_appearance(settings)
        self._sync_source_enabled()
        self.controller.notify_settings(previous_audio, previous_model)

    def _load_widgets(self) -> None:
        settings = self.settings
        self.source.set_value(settings.audio_source)
        self._fill_devices()
        self._select_combo(self.mic_combo, settings.input_device)
        self._select_combo(self.speaker_combo, settings.output_device)
        self._select_combo(self.language_combo, settings.language)
        self.startup_check.setChecked(settings.launch_at_startup)
        self.font_slider.setValue(settings.font_size)
        self._select_combo(self.font_combo, settings.caption_font)
        self._select_combo(self.color_combo, settings.caption_color)
        self.opacity_slider.setValue(int(settings.opacity * 100))
        self.font_value.setText(f"{settings.font_size} px")
        self.opacity_value.setText(f"{int(settings.opacity * 100)}%")
        self.position.set_value(settings.position)
        self.language_check.setChecked(settings.show_language)
        self.click_through_check.setChecked(settings.click_through)
        self.hotkey_edit.setKeySequence(QKeySequence(display_hotkey(settings.hotkey)))
        for preset_id, button in self.preset_buttons.items():
            button.setChecked(preset_id == settings.model_preset)
        self._select_combo(self.device_combo, settings.device_preference)
        self._sync_source_enabled()

    def _build_audio(self) -> None:
        page = self._page()
        self.notice = QFrame()
        self.notice.setObjectName("notice")
        notice_layout = QVBoxLayout(self.notice)
        self.notice_label = QLabel("")
        self.notice_label.setWordWrap(True)
        notice_button = QPushButton("Go to Models")
        notice_button.setObjectName("quietButton")
        notice_button.clicked.connect(lambda: self.show_page(2))
        notice_layout.addWidget(self.notice_label)
        notice_layout.addWidget(notice_button, 0, Qt.AlignmentFlag.AlignLeft)
        page.layout().addWidget(self.notice)

        page.layout().addWidget(self._label("Source"))
        self.source = Segmented(
            [("microphone", "Microphone"), ("system", "System audio"), ("both", "Both")]
        )
        self.source.changed.connect(self._persist)
        page.layout().addWidget(self.source)

        page.layout().addWidget(self._label("Microphone"))
        self.mic_combo = QComboBox()
        self.mic_combo.setAccessibleName("Microphone")
        self.mic_combo.currentIndexChanged.connect(self._persist)
        page.layout().addWidget(self.mic_combo)

        page.layout().addWidget(self._label("Speaker to capture"))
        self.speaker_hint = QLabel("System audio is what the computer is playing, such as a video or a call.")
        self.speaker_hint.setObjectName("muted")
        self.speaker_hint.setWordWrap(True)
        self.speaker_combo = QComboBox()
        self.speaker_combo.setAccessibleName("Speaker")
        self.speaker_combo.currentIndexChanged.connect(self._persist)
        page.layout().addWidget(self.speaker_hint)
        page.layout().addWidget(self.speaker_combo)

        refresh = QPushButton("Refresh devices")
        refresh.setObjectName("quietButton")
        refresh.clicked.connect(self._refresh_devices)
        page.layout().addWidget(refresh, 0, Qt.AlignmentFlag.AlignLeft)

        page.layout().addWidget(self._label("Input level"))
        self.meter = LevelMeter()
        page.layout().addWidget(self.meter)

        page.layout().addWidget(self._label("Spoken language"))
        self.language_combo = QComboBox()
        self.language_combo.setAccessibleName("Spoken language")
        for code, name in LANGUAGE_CHOICES:
            self.language_combo.addItem(name, code)
        self.language_combo.currentIndexChanged.connect(self._persist)
        language_hint = QLabel(
            "Auto-detect is right for mixed conversations. Pin a language if the guess is wrong."
        )
        language_hint.setObjectName("muted")
        language_hint.setWordWrap(True)
        page.layout().addWidget(language_hint)
        page.layout().addWidget(self.language_combo)

        startup_label = (
            "Start LinguaLive when Windows starts"
            if sys.platform == "win32"
            else "Start LinguaLive when I log in"
        )
        self.startup_check = QCheckBox(startup_label)
        self.startup_check.toggled.connect(self._startup_toggled)
        startup_hint = QLabel("LinguaLive has no account. This only opens the app in the tray.")
        startup_hint.setObjectName("muted")
        startup_hint.setWordWrap(True)
        page.layout().addSpacing(8)
        page.layout().addWidget(self.startup_check)
        page.layout().addWidget(startup_hint)
        page.layout().addStretch(1)
        self.stack.addWidget(self._scroll(page))

    def _build_captions(self) -> None:
        page = self._page()
        page.layout().addWidget(self._label("Text size"))
        font_row = QHBoxLayout()
        self.font_slider = QSlider(Qt.Orientation.Horizontal)
        self.font_slider.setRange(18, 48)
        self.font_slider.setAccessibleName("Caption text size")
        self.font_value = QLabel("28 px")
        self.font_slider.valueChanged.connect(self._font_changed)
        font_row.addWidget(self.font_slider, 1)
        font_row.addWidget(self.font_value)
        page.layout().addLayout(font_row)

        page.layout().addWidget(self._label("Font"))
        self.font_combo = QComboBox()
        self.font_combo.setAccessibleName("Caption font")
        for family in CAPTION_FONTS:
            self.font_combo.addItem(family, family)
        self.font_combo.currentIndexChanged.connect(self._caption_style_changed)
        page.layout().addWidget(self.font_combo)

        page.layout().addWidget(self._label("Text color"))
        self.color_combo = QComboBox()
        self.color_combo.setAccessibleName("Caption text color")
        for color, name in CAPTION_COLORS:
            self.color_combo.addItem(name, color)
        self.color_combo.currentIndexChanged.connect(self._caption_style_changed)
        page.layout().addWidget(self.color_combo)

        page.layout().addWidget(self._label("Background strength"))
        opacity_row = QHBoxLayout()
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(55, 98)
        self.opacity_slider.setAccessibleName("Caption background strength")
        self.opacity_value = QLabel("90%")
        self.opacity_slider.valueChanged.connect(self._opacity_changed)
        opacity_row.addWidget(self.opacity_slider, 1)
        opacity_row.addWidget(self.opacity_value)
        page.layout().addLayout(opacity_row)

        page.layout().addWidget(self._label("Position"))
        self.position = Segmented([("bottom", "Bottom"), ("top", "Top")])
        self.position.changed.connect(self._position_changed)
        page.layout().addWidget(self.position)
        drag_hint = QLabel("Drag the bar anywhere. Drag an edge or a corner to change its width and height.")
        drag_hint.setObjectName("muted")
        drag_hint.setWordWrap(True)
        page.layout().addWidget(drag_hint)

        self.language_check = QCheckBox("Show the detected language")
        self.language_check.toggled.connect(self._persist)
        self.click_through_check = QCheckBox("Let clicks pass through the overlay")
        self.click_through_check.toggled.connect(self._persist)
        page.layout().addWidget(self.language_check)
        page.layout().addWidget(self.click_through_check)
        page.layout().addStretch(1)
        self.stack.addWidget(self._scroll(page))

    def _build_models(self) -> None:
        page = self._page()
        self.preset_buttons: dict[str, QRadioButton] = {}
        self.preset_group = QButtonGroup(self)
        for preset in PRESETS.values():
            button = QRadioButton(f"{preset.label}  ·  {preset.download_size}")
            button.setFont(ui_font(15, QFont.Weight.DemiBold))
            button.setAccessibleName(f"{preset.label} model")
            card = ModelCard(lambda preset_id=preset.id, radio=button: radio.setChecked(True))
            layout = QVBoxLayout(card)
            layout.setContentsMargins(14, 12, 14, 12)
            detail = QLabel(preset.summary)
            detail.setObjectName("muted")
            detail.setWordWrap(True)
            detail.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            layout.addWidget(button)
            layout.addWidget(detail)
            self.preset_group.addButton(button)
            self.preset_buttons[preset.id] = button
            button.toggled.connect(lambda checked, preset_id=preset.id: self._preset_toggled(preset_id, checked))
            page.layout().addWidget(card)

        page.layout().addWidget(self._label("Processing"))
        self.device_combo = QComboBox()
        self.device_combo.setAccessibleName("Processing device")
        labels = {"auto": "Auto", "cuda": "GPU", "cpu": "CPU"}
        for ident in DEVICE_PREFERENCES:
            self.device_combo.addItem(labels[ident], ident)
        self.device_combo.currentIndexChanged.connect(self._persist)
        self.gpu_label = QLabel("")
        self.gpu_label.setObjectName("muted")
        self.gpu_label.setWordWrap(True)
        page.layout().addWidget(self.device_combo)
        page.layout().addWidget(self.gpu_label)

        self.model_status = QLabel("")
        self.model_status.setWordWrap(True)
        self.download_button = QPushButton("Download model")
        self.download_button.setObjectName("primaryButton")
        self.download_button.clicked.connect(lambda: self._download(None))
        self.other_downloads = QWidget()
        other_layout = QHBoxLayout(self.other_downloads)
        other_layout.setContentsMargins(0, 0, 0, 0)
        other_layout.setSpacing(8)
        self.other_download_buttons: dict[str, QPushButton] = {}
        for preset in PRESETS.values():
            button = QPushButton(f"Download {preset.label}")
            button.setObjectName("quietButton")
            button.clicked.connect(lambda _checked=False, preset_id=preset.id: self._download(preset_id))
            self.other_download_buttons[preset.id] = button
            other_layout.addWidget(button)
        other_layout.addStretch(1)
        page.layout().addWidget(self.model_status)
        page.layout().addWidget(self.download_button, 0, Qt.AlignmentFlag.AlignLeft)
        page.layout().addWidget(self.other_downloads)
        page.layout().addStretch(1)
        self.stack.addWidget(self._scroll(page))

    def _build_shortcuts(self) -> None:
        page = self._page()
        page.layout().addWidget(self._label("Show or hide captions"))
        self.hotkey_edit = QKeySequenceEdit()
        self.hotkey_edit.setAccessibleName("Caption shortcut")
        self.hotkey_edit.keySequenceChanged.connect(self._hotkey_changed)
        self.hotkey_hint = QLabel("Include Ctrl, Alt, or Shift so the shortcut doesn't block typing.")
        self.hotkey_hint.setObjectName("muted")
        self.hotkey_hint.setWordWrap(True)
        page.layout().addWidget(self.hotkey_edit)
        page.layout().addWidget(self.hotkey_hint)
        page.layout().addStretch(1)
        self.stack.addWidget(self._scroll(page))

    def _build_privacy(self) -> None:
        page = self._page()
        body = QLabel(
            "LinguaLive listens only while captions are on. Speech is recognized and translated "
            "to English on this computer. Captions are not saved, and they are not sent to a server.\n\n"
            f"The log records timings and errors, not the words that were said. It is stored at:\n{log_path()}\n\n"
            "The only network use is a model download you start yourself. Files come from Hugging Face "
            f"and stay in:\n{models_dir()}\n\n"
            "Hugging Face telemetry is disabled. After the download, LinguaLive works offline.\n\n"
            "LinguaLive is MIT licensed. Speech recognition uses faster-whisper (MIT). "
            "The interface uses Qt via PySide6 (LGPL)."
        )
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        page.layout().addWidget(body)
        page.layout().addStretch(1)
        self.stack.addWidget(self._scroll(page))

    def _page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(10)
        return page

    def _scroll(self, page: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        return scroll

    def _label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("sectionLabel")
        return label

    def _refresh_devices(self) -> None:
        self._fill_devices()
        self._persist()

    def _fill_devices(self) -> None:
        from lingualive.audio.devices import list_input_devices, list_output_devices

        was_loading = self._loading
        self._loading = True
        current_mic = self.mic_combo.currentData()
        current_speaker = self.speaker_combo.currentData()
        self.mic_combo.clear()
        self.speaker_combo.clear()
        inputs = list_input_devices()
        outputs = list_output_devices()
        if not inputs:
            self.mic_combo.addItem("No microphone found", None)
        for device in inputs:
            label = f"{device.name} (default)" if device.is_default else device.name
            self.mic_combo.addItem(label, device.id)
        if not outputs:
            self.speaker_combo.addItem("No speaker found", None)
        for device in outputs:
            label = f"{device.name} (default)" if device.is_default else device.name
            self.speaker_combo.addItem(label, device.id)
        self._select_combo(self.mic_combo, current_mic or self.settings.input_device)
        self._select_combo(self.speaker_combo, current_speaker or self.settings.output_device)
        self._loading = was_loading

    def _select_combo(self, combo: QComboBox, value) -> None:
        if value is None:
            for row in range(combo.count()):
                if "(default)" in combo.itemText(row):
                    combo.setCurrentIndex(row)
                    return
        index = combo.findData(value)
        if index < 0 and value is not None:
            for row in range(combo.count()):
                if combo.itemData(row) is not None and str(combo.itemData(row)) == str(value):
                    index = row
                    break
        if index >= 0:
            combo.setCurrentIndex(index)

    def _sync_source_enabled(self) -> None:
        source = self.source.value()
        self.mic_combo.setEnabled(source in {"microphone", "both"})
        self.speaker_combo.setEnabled(source in {"system", "both"})

    def _font_changed(self, value: int) -> None:
        self.font_value.setText(f"{value} px")
        self._persist()
        if not self.controller.running and not self._loading:
            self.overlay.show_preview()

    def _caption_style_changed(self) -> None:
        self._persist()
        if not self.controller.running and not self._loading:
            self.overlay.show_preview()

    def _opacity_changed(self, value: int) -> None:
        self.opacity_value.setText(f"{value}%")
        self._persist()
        if not self.controller.running and not self._loading:
            self.overlay.show_preview()

    def _position_changed(self, position: str) -> None:
        self.overlay.place_preset(position)
        self._persist()
        if not self.controller.running:
            self.overlay.show_preview()

    def _startup_toggled(self, enabled: bool) -> None:
        self._persist()
        if self._loading:
            return
        try:
            set_launch_at_startup(enabled)
        except Exception as exc:
            log.warning("startup setting failed: %s", exc)
            self.set_status(humanize_error(exc))

    def _hotkey_changed(self, sequence: QKeySequence) -> None:
        if self._loading:
            return
        text = sequence.toString(QKeySequence.SequenceFormat.PortableText)
        if not text:
            return
        try:
            to_pynput(text)
        except ValueError as exc:
            self.hotkey_hint.setText(str(exc))
            return
        self.settings.hotkey = normalize_hotkey(text)
        self.settings.save()
        self.hotkey_hint.setText(f"Captions toggle with {display_hotkey(self.settings.hotkey)}.")
        self.hotkeyChanged.emit(self.settings.hotkey)

    def _selected_preset(self) -> str:
        for preset_id, button in self.preset_buttons.items():
            if button.isChecked():
                return preset_id
        return self.settings.model_preset

    def _preset_toggled(self, preset_id: str, checked: bool) -> None:
        if not checked or self._loading:
            return
        self._persist()
        self._refresh_model_status()

    def _refresh_model_status(self) -> None:
        from lingualive.pipeline.asr import cuda_available, preset_is_downloaded

        preset = PRESETS[self._selected_preset()]
        try:
            ready = {preset_id: preset_is_downloaded(preset_id) for preset_id in PRESETS}
        except Exception as exc:
            log.warning("model check failed: %s", exc)
            ready = {preset_id: False for preset_id in PRESETS}
        for preset_id, button in self.preset_buttons.items():
            item = PRESETS[preset_id]
            suffix = "  ·  on this PC" if ready.get(preset_id) else ""
            button.setText(f"{item.label}  ·  {item.download_size}{suffix}")
        selected_ready = ready.get(preset.id, False)
        installed = [PRESETS[preset_id].label for preset_id, present in ready.items() if present]
        gpu = cuda_available()
        self.gpu_label.setText(
            "An NVIDIA GPU is available." if gpu else "No NVIDIA GPU was found. LinguaLive will use the CPU."
        )
        show_other = False
        for preset_id, button in self.other_download_buttons.items():
            show = not ready.get(preset_id, False) and preset_id != preset.id
            button.setVisible(show)
            button.setEnabled(not self._downloading)
            show_other = show_other or show
        self.other_downloads.setVisible(show_other)
        if selected_ready:
            missing = [PRESETS[preset_id].label for preset_id, present in ready.items() if not present]
            if missing:
                self.model_status.setText(
                    f"{preset.label} is already on this PC, so that download is skipped. "
                    f"You can still download {', '.join(missing)}."
                )
            else:
                self.model_status.setText(f"{preset.label} is already on this PC. Nothing to download.")
            self.download_button.setText("Already on this PC")
            self.download_button.setEnabled(False)
            self.notice.hide()
        else:
            if installed:
                self.model_status.setText(
                    f"{', '.join(installed)} already on this PC. "
                    f"Download {preset.label} if you want that size, or choose one that is already here."
                )
                self.notice_label.setText(
                    f"{', '.join(installed)} is already installed. "
                    f"Choose it, or download {preset.label}."
                )
            else:
                self.model_status.setText(
                    f"The {preset.label} model ({preset.download_size}) is not on this computer yet."
                )
                self.notice_label.setText(
                    f"Download the {preset.label} speech model before the first session. "
                    "It stays on this computer, and LinguaLive does not need a network after that."
                )
            self.download_button.setText(f"Download {preset.label}")
            self.download_button.setEnabled(not self._downloading)
            self.notice.show()

    def _download(self, preset_id: str | None = None) -> None:
        if self._downloading:
            return
        if not isinstance(preset_id, str):
            preset_id = self._selected_preset()
        from lingualive.pipeline.asr import preset_is_downloaded

        preset = PRESETS[preset_id]
        if preset_is_downloaded(preset.id):
            self.set_status(f"{preset.label} is already on this PC. Download skipped.")
            self._refresh_model_status()
            return
        self._downloading = True
        self.download_button.setEnabled(False)
        for button in self.other_download_buttons.values():
            button.setEnabled(False)
        self.model_status.setText(
            f"Downloading the {preset.label} model. This can take a few minutes and only happens once."
        )
        threading.Thread(
            target=self._download_worker,
            args=(preset.id, preset.model),
            name="lingualive-download",
            daemon=True,
        ).start()

    def _download_worker(self, _preset_id: str, model_name: str) -> None:
        try:
            from lingualive.pipeline.asr import download_model_files

            download_model_files(model_name)
        except Exception as exc:
            self.downloadFinished.emit(False, humanize_error(exc))
            return
        self.downloadFinished.emit(True, "Model downloaded. LinguaLive can work offline.")

    def _apply_download_result(self, ok: bool, message: str) -> None:
        self._downloading = False
        self.set_status(message if message else "Download failed.")
        if ok:
            log.info("model download finished")
        self._refresh_model_status()
