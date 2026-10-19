"""Mono conversion, resampling, and a gentle gain stage for quiet microphones."""

from __future__ import annotations

import numpy as np


def to_mono(audio: np.ndarray) -> np.ndarray:
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 1:
        return np.ascontiguousarray(samples)
    if samples.ndim != 2:
        raise ValueError(f"expected 1 or 2 dimensions, got {samples.ndim}")
    # sounddevice uses (frames, channels). A column vector is the same.
    if samples.shape[0] == 1 and samples.shape[1] > 8:
        samples = samples.T
    return np.ascontiguousarray(samples.mean(axis=1, dtype=np.float32))


def resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    if source_rate == target_rate or samples.size == 0:
        return np.ascontiguousarray(samples)
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    import soxr

    converted = soxr.resample(samples, source_rate, target_rate)
    return np.ascontiguousarray(converted, dtype=np.float32)


class SlowGain:
    """One gain for the whole session, so noise and speech stay in proportion.

    A fresh gain on every 50 ms chunk made quiet gaps louder than the speech
    that followed. The voice detector then treated the speech as noise and
    stopped transcribing until the session was restarted.
    """

    def __init__(self, target_peak: float = 0.3, max_gain: float = 10.0, sample_rate: int = 16_000) -> None:
        self.target_peak = target_peak
        self.max_gain = max_gain
        self.sample_rate = sample_rate
        self.gain = 1.0

    def apply(self, audio: np.ndarray) -> np.ndarray:
        samples = np.nan_to_num(np.asarray(audio, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
        if samples.size == 0:
            return samples
        peak = float(np.max(np.abs(samples)))
        if peak < 0.0008:
            return samples
        wanted = min(self.max_gain, max(1.0, self.target_peak / peak))
        alpha = min(1.0, samples.size / (0.25 * self.sample_rate))
        self.gain = ((1.0 - alpha) * self.gain) + (alpha * wanted)
        if self.gain <= 1.01:
            return samples
        return np.clip(samples * np.float32(self.gain), -1.0, 1.0)


def lift_quiet(audio: np.ndarray, target_peak: float = 0.4, max_gain: float = 16.0) -> np.ndarray:
    """Raise quiet loopback or mic audio so speech clears the voice detector.

    Digital silence stays put. A constant gain would also raise the noise floor,
    but the detector's absolute floor was ignoring video dialogue that was real
    speech, just quiet.
    """
    samples = np.nan_to_num(np.asarray(audio, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    if samples.size == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    if peak < 0.0008 or peak >= 0.18:
        return samples
    gain = min(max_gain, target_peak / peak)
    return np.clip(samples * gain, -1.0, 1.0)


def prepare_audio(audio: np.ndarray) -> np.ndarray:
    """Replace non-finite samples and lift very quiet speech toward a usable level."""
    samples = lift_quiet(audio)
    if samples.size == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    level = float(np.sqrt(np.mean(np.square(samples))))
    if 0.0 < peak < 0.2 and level > 0.004:
        samples = samples * (0.45 / peak)
    return np.clip(samples, -1.0, 1.0)


def rms(audio: np.ndarray) -> float:
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples))))
