"""Persisted settings. Transcripts are never stored."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from lingualive.paths import config_path

log = logging.getLogger(__name__)

AUDIO_SOURCES = ("microphone", "system", "both")
MODEL_PRESETS = ("low", "medium", "high")
DEVICE_PREFERENCES = ("auto", "cuda", "cpu")
CAPTION_POSITIONS = ("bottom", "top")
CAPTION_FONTS = ("Segoe UI", "Calibri", "Arial", "Georgia", "Verdana")
CAPTION_COLORS = (
    ("#ffffff", "White"),
    ("#f6f1e7", "Cream"),
    ("#ffe14a", "Yellow"),
    ("#7dcea0", "Green"),
)


def _optional_span(value: int | None, low: int, high: int) -> int | None:
    if value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return min(high, max(low, number))


@dataclass
class Preset:
    id: str
    label: str
    model: str
    compute_cuda: str
    compute_cpu: str
    beam_size: int
    download_size: str
    summary: str


# Tuned for a 6 GB GPU and 16 GB of RAM. Medium is the default because it
# identifies languages more reliably than the turbo model while staying fast
# enough for short live windows.
PRESETS: dict[str, Preset] = {
    "low": Preset(
        id="low",
        label="Low",
        model="small",
        compute_cuda="int8_float16",
        compute_cpu="int8",
        beam_size=1,
        download_size="About 500 MB",
        summary="Fastest and lightest. Fine for clear speech in common languages. Weaker on many Indian languages and noisy rooms.",
    ),
    "medium": Preset(
        id="medium",
        label="Medium",
        model="medium",
        compute_cuda="int8_float16",
        compute_cpu="int8",
        beam_size=1,
        download_size="About 1.5 GB",
        summary="Recommended for this computer. Better recognition across Indian and international languages, and comfortable on a 6 GB GPU.",
    ),
    "high": Preset(
        id="high",
        label="High",
        model="large-v3-turbo",
        compute_cuda="float16",
        compute_cpu="int8_float16",
        beam_size=1,
        download_size="About 1.6 GB",
        summary="Best accuracy at live speed. If auto-detect picks the wrong language, pin the spoken language.",
    ),
}


@dataclass
class Settings:
    audio_source: str = "microphone"
    input_device: str | None = None
    output_device: str | None = None
    model_preset: str = "medium"
    device_preference: str = "auto"
    language: str = "auto"
    font_size: int = 28
    caption_font: str = "Segoe UI"
    caption_color: str = "#ffffff"
    opacity: float = 0.9
    position: str = "bottom"
    show_language: bool = True
    click_through: bool = False
    hotkey: str = "ctrl+shift+l"
    launch_at_startup: bool = False
    overlay_anchor_x: int | None = None
    overlay_anchor_y: int | None = None
    overlay_width: int | None = None
    overlay_height: int | None = None
    first_run_complete: bool = False
    hinted_tray: bool = False

    def clamped(self) -> Settings:
        self.audio_source = self.audio_source if self.audio_source in AUDIO_SOURCES else "microphone"
        self.model_preset = self.model_preset if self.model_preset in MODEL_PRESETS else "medium"
        self.device_preference = (
            self.device_preference if self.device_preference in DEVICE_PREFERENCES else "auto"
        )
        self.position = self.position if self.position in CAPTION_POSITIONS else "bottom"
        self.font_size = int(min(48, max(18, self.font_size)))
        self.opacity = float(min(0.98, max(0.55, self.opacity)))
        if self.caption_font not in CAPTION_FONTS:
            self.caption_font = "Segoe UI"
        allowed_colors = {color for color, _name in CAPTION_COLORS}
        if self.caption_color not in allowed_colors:
            self.caption_color = "#ffffff"
        self.overlay_width = _optional_span(self.overlay_width, 320, 4096)
        self.overlay_height = _optional_span(self.overlay_height, 72, 1600)
        if not self.hotkey:
            self.hotkey = "ctrl+shift+l"
        return self

    def preset(self) -> Preset:
        return PRESETS[self.model_preset]

    def save(self, path: Path | None = None) -> None:
        target = path or config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self.clamped())
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(target)

    @classmethod
    def load(cls, path: Path | None = None) -> Settings:
        target = path or config_path()
        if not target.exists():
            return cls()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("settings file unreadable, using defaults: %s", exc)
            return cls()
        if not isinstance(raw, dict):
            return cls()
        known = {item.name for item in fields(cls)}
        values = {key: value for key, value in raw.items() if key in known}
        try:
            return cls(**values).clamped()
        except TypeError as exc:
            log.warning("settings file ignored: %s", exc)
            return cls()
