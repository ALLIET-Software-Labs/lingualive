"""Listen loop: capture audio, translate it locally, publish caption updates."""

from __future__ import annotations

import gc
import logging
import threading
import time

from PySide6.QtCore import QObject, Signal

from lingualive.audio.capture import CaptureEngine
from lingualive.config import Settings
from lingualive.errors import humanize_error
from lingualive.pipeline.asr import SpeechEngine, preset_is_downloaded
from lingualive.pipeline.session import LiveSession

log = logging.getLogger(__name__)


class Controller(QObject):
    captionChanged = Signal(str, str, str, bool)
    statusChanged = Signal(str)
    errorChanged = Signal(str)
    modelActivityChanged = Signal(str)

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.settings = settings
        self.running = False
        self.level = 0.0
        self.last_caption = ""
        self._starting = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._capture: CaptureEngine | None = None
        self._lock = threading.Lock()

    def toggle(self) -> None:
        if self.running or self._starting:
            self.stop()
        else:
            self.start()

    def start(self) -> None:
        if self.running or self._starting:
            return
        self._starting = True
        self._stop.clear()
        self._thread = threading.Thread(target=self._listen, name="lingualive-listen", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        capture = self._capture
        if capture is not None:
            capture.stop()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=12)
        self.running = False
        self._starting = False
        self.level = 0.0
        self.statusChanged.emit("idle")

    def notify_settings(self, previous_audio: tuple, previous_model: tuple) -> None:
        """Restart capture only when the device or the model actually changed."""
        current_audio = (
            self.settings.audio_source,
            self.settings.input_device,
            self.settings.output_device,
        )
        current_model = (self.settings.model_preset, self.settings.device_preference)
        if self.running and (current_audio != previous_audio or current_model != previous_model):
            self.stop()
            self.start()

    def _listen(self) -> None:
        capture: CaptureEngine | None = None
        try:
            self.statusChanged.emit("loading")
            with self._lock:
                settings = self.settings
            if not preset_is_downloaded(settings.model_preset):
                self.statusChanged.emit("needs-model")
                return
            engine = SpeechEngine.load(settings.preset(), settings.device_preference)
            if self._stop.is_set():
                return
            self.modelActivityChanged.emit(f"{settings.preset().label} model on {engine.device.upper()}")
            capture = CaptureEngine(settings.audio_source, settings.input_device, settings.output_device)
            self._capture = capture
            capture.start()
            if capture.error:
                raise RuntimeError(capture.error)
            if self._stop.is_set():
                return
            self.running = True
            self._starting = False
            self.statusChanged.emit("listening")
            session = LiveSession()
            last_infer = time.perf_counter()
            while not self._stop.is_set():
                if capture.error:
                    raise RuntimeError(capture.error)
                frames = capture.drain(0.04)
                if frames:
                    self.level = capture.level
                for frame in frames:
                    session.add_audio(frame)
                kind = session.due()
                if kind is None:
                    # Audio is arriving, but the detector has not opened an
                    # utterance for several seconds. Drop the noise floor.
                    if frames and self.level > 0.008 and time.perf_counter() - last_infer > 5.0:
                        session.vad.nudge()
                        last_infer = time.perf_counter()
                        log.info("voice detector reset, level=%.4f", self.level)
                    continue
                last_infer = time.perf_counter()
                with self._lock:
                    settings = self.settings
                audio = session.begin_inference()
                started = time.perf_counter()
                user_language = None if settings.language == "auto" else settings.language
                spoken = user_language or session.recognition_language()
                transcript = engine.transcribe(
                    audio,
                    language=spoken,
                    prompt=session.prompt_text(),
                )
                elapsed = time.perf_counter() - started
                update = session.apply(transcript, final=kind == "final")
                log.info(
                    "infer kind=%s device=%s audio=%.2fs elapsed=%.0fms words=%d lang=%s silence=%.2f task=%s",
                    kind,
                    engine.device,
                    audio.size / 16_000,
                    elapsed * 1000,
                    len(transcript.words),
                    transcript.language,
                    transcript.no_speech_prob,
                    "transcribe" if spoken == "en" else "translate",
                )
                self._publish(update)
        except Exception as exc:
            log.exception("listening stopped")
            self.errorChanged.emit(humanize_error(exc))
            self.statusChanged.emit("error")
        finally:
            if capture is not None:
                capture.stop()
            self._capture = None
            self.running = False
            self._starting = False
            self.level = 0.0
            gc.collect()

    def _publish(self, update) -> None:
        if not update.committed and not update.provisional:
            return
        self.last_caption = f"{update.committed} {update.provisional}".strip()
        self.captionChanged.emit(
            update.committed,
            update.provisional,
            update.language or "",
            update.finalized,
        )
