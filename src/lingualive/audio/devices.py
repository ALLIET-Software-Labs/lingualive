"""Enumerate microphones and playback devices used for loopback capture."""

from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioDevice:
    id: str
    name: str
    is_default: bool = False


def list_input_devices() -> list[AudioDevice]:
    try:
        import sounddevice as sd
    except Exception as exc:
        log.warning("sounddevice unavailable: %s", exc)
        return []
    try:
        devices = list(sd.query_devices())
        default_index = sd.default.device[0]
    except Exception as exc:
        log.warning("input device query failed: %s", exc)
        return []
    default_name = ""
    if isinstance(default_index, int) and 0 <= default_index < len(devices):
        default_name = str(devices[default_index]["name"])

    best: dict[str, tuple[int, int, str]] = {}
    for index, device in enumerate(devices):
        if int(device["max_input_channels"]) < 1:
            continue
        raw_name = str(device["name"])
        if is_hidden_device(raw_name):
            continue
        host = _host_name(sd, int(device["hostapi"]))
        label = " ".join(raw_name.split())
        rank = _host_rank(host)
        current = best.get(label)
        if current is None or rank < current[0]:
            best[label] = (rank, index, raw_name)

    found: list[AudioDevice] = []
    for label, (_rank, index, raw_name) in best.items():
        found.append(
            AudioDevice(
                id=str(index),
                name=label,
                is_default=bool(default_name) and raw_name == default_name,
            )
        )
    if found and not any(device.is_default for device in found):
        friendly_default = " ".join(default_name.split())
        found = [
            AudioDevice(device.id, device.name, device.name == friendly_default)
            for device in found
        ]
    found.sort(key=lambda device: (not device.is_default, device.name.lower()))
    return found


def is_hidden_device(name: str) -> bool:
    """Skip Windows mapper entries and raw driver paths."""
    compact = " ".join(name.split())
    if not compact or compact in {"Input", "Output", "Microphone"}:
        return True
    lowered = compact.lower()
    if "sound mapper" in lowered or lowered.startswith("primary sound"):
        return True
    if "@" in compact or "system32" in lowered:
        return True
    if compact.endswith("()") or compact.endswith("( )"):
        return True
    return False


def _host_rank(host: str) -> int:
    text = host.lower()
    if "wasapi" in text:
        return 0
    if "pulse" in text or "pipewire" in text or "alsa" in text:
        return 0
    if "directsound" in text:
        return 1
    if "mme" in text:
        return 2
    return 3


def list_output_devices() -> list[AudioDevice]:
    try:
        import soundcard as sc
    except Exception as exc:
        log.warning("soundcard unavailable: %s", exc)
        return []
    try:
        speakers = list(sc.all_speakers())
    except Exception as exc:
        log.warning("speaker query failed: %s", exc)
        return []
    default_name = None
    try:
        default_name = sc.default_speaker().name
    except Exception as exc:
        log.info("no default speaker: %s", exc)
    return [
        AudioDevice(id=speaker.name, name=speaker.name, is_default=speaker.name == default_name)
        for speaker in speakers
    ]


def default_input_id() -> str | None:
    for device in list_input_devices():
        if device.is_default:
            return device.id
    devices = list_input_devices()
    return devices[0].id if devices else None


def default_output_id() -> str | None:
    for device in list_output_devices():
        if device.is_default:
            return device.id
    devices = list_output_devices()
    return devices[0].id if devices else None


def _host_name(sounddevice, hostapi: int) -> str:
    try:
        return str(sounddevice.query_hostapis(hostapi)["name"])
    except Exception:
        return ""
