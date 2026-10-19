"""Mix microphone and system-audio streams without waiting forever for either side."""

from __future__ import annotations

import numpy as np

TARGET_RATE = 16_000


class StreamMixer:
    def __init__(self) -> None:
        self._buffers = {
            "microphone": np.zeros(0, dtype=np.float32),
            "system": np.zeros(0, dtype=np.float32),
        }

    def reset(self) -> None:
        self._buffers["microphone"] = np.zeros(0, dtype=np.float32)
        self._buffers["system"] = np.zeros(0, dtype=np.float32)

    def push(self, source: str, samples: np.ndarray, mode: str) -> np.ndarray | None:
        incoming = np.asarray(samples, dtype=np.float32).reshape(-1)
        if incoming.size == 0:
            return None
        if mode != "both":
            return incoming
        if source not in self._buffers:
            raise KeyError(source)
        self._buffers[source] = np.concatenate([self._buffers[source], incoming])
        mic = self._buffers["microphone"]
        system = self._buffers["system"]
        count = min(mic.size, system.size)
        if count >= TARGET_RATE // 20:
            mixed = np.clip(mic[:count] + system[:count], -1.0, 1.0) * np.float32(0.7)
            self._buffers["microphone"] = mic[count:]
            self._buffers["system"] = system[count:]
            return np.ascontiguousarray(mixed, dtype=np.float32)
        # One device stalled. Emit what we already have so captions don't freeze.
        longer = "microphone" if mic.size >= system.size else "system"
        if self._buffers[longer].size >= int(TARGET_RATE * 0.45):
            take = int(TARGET_RATE * 0.2)
            data = self._buffers[longer][:take]
            self._buffers[longer] = self._buffers[longer][take:]
            return np.ascontiguousarray(data)
        return None
