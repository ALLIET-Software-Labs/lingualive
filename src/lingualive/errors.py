"""Turn exceptions into sentences a person can act on."""

from __future__ import annotations


def humanize_error(exc: BaseException) -> str:
    text = str(exc).strip() or exc.__class__.__name__
    lowered = text.lower()
    if "out of memory" in lowered or "cublas" in lowered or "cuda" in lowered and "memory" in lowered:
        return "The GPU ran out of memory. Choose the Low preset, or set Processing to CPU."
    if "localentrynotfound" in lowered or "cannot find" in lowered and "model" in lowered:
        return (
            "The speech model isn't on this computer yet. "
            "Open Models and download it. After that, LinguaLive works offline."
        )
    if any(token in lowered for token in ("portaudio", "invalid device", "device unavailable", "unanticipated host")):
        return "Couldn't open that audio device. Choose another microphone or speaker under Audio."
    if "loopback" in lowered or "pulse" in lowered or "pipewire" in lowered:
        return (
            "Couldn't capture system audio. On Linux, PipeWire or PulseAudio needs to be running. "
            "On Windows, pick the speaker the sound is playing through."
        )
    if any(token in lowered for token in ("getaddrinfo", "name resolution", "timed out", "network", "connection")):
        return "Download failed because the network was unreachable. The app will work offline once the model is saved."
    if len(text) > 280:
        return text[:277] + "..."
    return text
