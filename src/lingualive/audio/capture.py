"""Capture microphone audio, system loopback, or both, as 16 kHz mono."""

from __future__ import annotations

import logging
import queue
import sys
import threading

import numpy as np

from lingualive.audio.mix import StreamMixer
from lingualive.audio.resample import resample, rms, to_mono

log = logging.getLogger(__name__)

TARGET_RATE = 16_000


class CaptureEngine:
    """Push 16 kHz mono frames onto a queue. Device I/O runs off the caller thread."""

    def __init__(self, source: str, input_device: str | None, output_device: str | None) -> None:
        if source not in {"microphone", "system", "both"}:
            raise ValueError(source)
        self.source = source
        self.input_device = input_device
        self.output_device = output_device
        self.error: str | None = None
        self.level = 0.0
        # 50 ms frames. Keep about 30 seconds so a slow decode does not discard
        # the start of a sentence.
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=600)
        self._dropped = 0
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._mixer = StreamMixer()
        self._lock = threading.Lock()

    def start(self) -> None:
        self._stop.clear()
        self._mixer.reset()
        if self.source in {"microphone", "both"}:
            thread = threading.Thread(target=self._microphone_loop, name="lingualive-microphone", daemon=True)
            thread.start()
            self._threads.append(thread)
        if self.source in {"system", "both"}:
            thread = threading.Thread(target=self._loopback_loop, name="lingualive-loopback", daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=1.5)
        self._threads.clear()

    def drain(self, timeout: float = 0.15) -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        try:
            frames.append(self._queue.get(timeout=timeout))
        except queue.Empty:
            return frames
        while True:
            try:
                frames.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return frames

    def _microphone_loop(self) -> None:
        try:
            import sounddevice as sd

            device = int(self.input_device) if self.input_device not in (None, "") else None
            info = sd.query_devices(device, "input")
            channel_choices = []
            for count in (min(2, int(info["max_input_channels"])), 1):
                if count >= 1 and count not in channel_choices:
                    channel_choices.append(count)
            rates = []
            for rate in (int(info["default_samplerate"] or 0), 48_000, 44_100, 16_000):
                if rate > 0 and rate not in rates:
                    rates.append(rate)
            last_error: Exception | None = None
            for channels in channel_choices:
                for rate in rates:
                    try:
                        self._read_microphone(sd, device, channels, rate)
                        return
                    except Exception as exc:
                        last_error = exc
                        if self._stop.is_set():
                            return
                        log.info(
                            "microphone open failed rate=%s channels=%s: %s",
                            rate,
                            channels,
                            exc,
                        )
            raise RuntimeError(f"Couldn't open the microphone ({last_error}).")
        except Exception as exc:
            message = str(exc)
            if not message.startswith("Couldn't open"):
                message = f"Couldn't open the microphone ({exc})."
            self._fail(message)

    def _read_microphone(self, sounddevice, device, channels: int, rate: int) -> None:
        frames = max(1, rate // 20)
        with sounddevice.InputStream(
            device=device,
            channels=channels,
            samplerate=rate,
            dtype="float32",
            blocksize=frames,
        ) as stream:
            while not self._stop.is_set():
                data, overflowed = stream.read(frames)
                if overflowed:
                    log.info("microphone overflow")
                mono = to_mono(np.asarray(data, dtype=np.float32))
                self._emit("microphone", resample(mono, rate, TARGET_RATE))

    def _loopback_loop(self) -> None:
        com_ready = _init_com()
        try:
            import warnings

            # WASAPI sets this flag whenever a buffer is a little late. The
            # samples are still valid, and warning on every block buries the log.
            warnings.filterwarnings("ignore", message="data discontinuity in recording")
            while not self._stop.is_set():
                if not self._record_loopback():
                    return
                if self._stop.is_set():
                    return
                log.info("system audio went quiet, reopening the loopback device")
        except Exception as exc:
            log.warning("system audio capture failed: %s", exc)
            self._fail(
                "Couldn't capture system audio. Pick the speaker the sound is playing through, "
                "or switch the source to the microphone."
            )
        finally:
            if com_ready:
                _uninit_com()

    def _record_loopback(self) -> bool:
        """Capture until stop, or return True when the device has gone silent."""
        import soundcard as sc

        speaker_name = self.output_device or sc.default_speaker().name
        loopback = sc.get_microphone(id=speaker_name, include_loopback=True)
        rate = 48_000
        frames = rate // 20
        silent = 0
        heard = False
        with loopback.recorder(samplerate=rate, channels=2) as recorder:
            while not self._stop.is_set():
                data = recorder.record(numframes=frames)
                mono = to_mono(np.asarray(data, dtype=np.float32))
                if rms(mono) < 1e-4:
                    silent += int(mono.size)
                    if heard and silent >= rate * 12:
                        return True
                else:
                    heard = True
                    silent = 0
                self._emit("system", resample(mono, rate, TARGET_RATE))
        return False

    def _emit(self, source: str, samples: np.ndarray) -> None:
        mixed = self._mixer.push(source, samples, self.source)
        if mixed is None or mixed.size == 0:
            return
        self.level = rms(mixed)
        self._enqueue(mixed)

    def _enqueue(self, samples: np.ndarray) -> None:
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self._dropped += 1
                if self._dropped == 1 or self._dropped % 50 == 0:
                    log.warning("capture fell behind and dropped %d frames", self._dropped)
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(samples)
        except queue.Full:
            pass

    def _fail(self, message: str) -> None:
        with self._lock:
            if self.error is None:
                self.error = message
        self._stop.set()


def _init_com() -> bool:
    if sys.platform != "win32":
        return False
    import ctypes

    # WASAPI loopback runs on a worker thread. COM is initialized per thread,
    # and 0x800401f0 means this thread has not called CoInitializeEx yet.
    multithreaded = 0x0
    result = ctypes.windll.ole32.CoInitializeEx(None, multithreaded)
    # S_OK (0) or S_FALSE (1) means the thread is ready. RPC_E_CHANGED_MODE
    # means it was already initialized in another apartment, which is usable.
    return result in (0, 1)


def _uninit_com() -> None:
    import ctypes

    ctypes.windll.ole32.CoUninitialize()
