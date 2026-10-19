"""Energy voice activity detection with a short noise-floor calibration."""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


class EnergyVad:
    def __init__(
        self,
        sample_rate: int = 16_000,
        frame_s: float = 0.02,
        hangover_s: float = 1.0,
        attack_s: float = 0.06,
        calib_s: float = 0.2,
        min_rms: float = 0.005,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame = max(1, int(frame_s * sample_rate))
        self.hangover_s = hangover_s
        self.hangover_frames = max(1, int(round(hangover_s / frame_s)))
        self.attack_frames = max(1, int(round(attack_s / frame_s)))
        self.min_rms = min_rms
        # A loud burst used to raise this estimate, and then every later frame
        # looked like noise. The cap keeps the threshold near quiet speech.
        self.noise_cap = 0.012
        self.noise = 0.004
        self.recover_rms = max(min_rms * 2, 0.015)
        self.recover_frames = max(1, int(round(0.2 / frame_s)))
        self.is_speech = False
        self.active_speech_frames = 0
        self._pending = np.zeros(0, dtype=np.float32)
        self._speech_frames = 0
        self._silence_frames = 0
        self._hot = 0
        self._endpoint = False
        self._calib_left = max(0, int(round(calib_s / frame_s)))

    def reset_counts(self) -> None:
        """Clear the current utterance without forgetting the noise floor."""
        self.active_speech_frames = 0
        self._speech_frames = 0
        self._silence_frames = 0

    def update(self, samples: np.ndarray) -> None:
        data = np.concatenate(
            [self._pending, np.asarray(samples, dtype=np.float32).reshape(-1)]
        )
        while data.size >= self.frame:
            frame = data[: self.frame]
            data = data[self.frame :]
            self._on_frame(frame)
        self._pending = data

    def consume_endpoint(self) -> bool:
        fired = self._endpoint
        self._endpoint = False
        return fired

    def nudge(self) -> None:
        """Drop a stuck noise floor so the next words are heard again."""
        self.noise = min(self.noise, self.min_rms)
        self._hot = 0

    def _on_frame(self, frame: np.ndarray) -> None:
        level = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        if self._calib_left > 0:
            self.noise = min(self.noise_cap, (0.9 * self.noise) + (0.1 * level))
            self._calib_left -= 1
            return
        if self._consider(level):
            return
        if level >= self.recover_rms:
            self._hot += 1
            if self._hot >= self.recover_frames:
                pulled = min(self.noise, max(self.min_rms * 0.5, level / 6.0))
                if pulled < self.noise * 0.5:
                    log.info("voice detector refound speech (noise %.3f -> %.3f)", self.noise, pulled)
                self.noise = pulled
                self._hot = 0
                if self._consider(level):
                    return
        else:
            self._hot = 0
        self.noise = min(self.noise_cap, (0.995 * self.noise) + (0.005 * level))
        self._speech_frames = 0
        if self.is_speech:
            self._silence_frames += 1
            if self._silence_frames >= self.hangover_frames:
                self.is_speech = False
                self._silence_frames = 0
                self._endpoint = True

    def _consider(self, level: float) -> bool:
        threshold = max(self.min_rms, self.noise * 3.5)
        if level < threshold:
            return False
        self._speech_frames += 1
        self.active_speech_frames += 1
        self._silence_frames = 0
        self._hot = 0
        if not self.is_speech and self._speech_frames >= self.attack_frames:
            self.is_speech = True
        return True
