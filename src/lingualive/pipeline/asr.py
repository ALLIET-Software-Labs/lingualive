"""Local Whisper speech translation via faster-whisper.

One model writes English. English speech is transcribed; every other language is translated.
Nothing here sends audio off the machine. Model files are downloaded only
when the user asks, into the LinguaLive cache.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np

from lingualive.audio.resample import prepare_audio
from lingualive.config import PRESETS, Preset
from lingualive.paths import configure_environment, models_dir
from lingualive.pipeline.agreement import is_doubtful_phrase, phrase_is_live, strip_phantom_words
from lingualive.pipeline.types import Transcript, Word

log = logging.getLogger(__name__)

configure_environment()


def register_cuda_libraries() -> None:
    """Make the CUDA libraries visible to CTranslate2 on Windows.

    The NVIDIA driver is not enough. The CUDA 12 runtime ships in the
    nvidia-cublas and nvidia-cudnn packages. A packaged app keeps those
    DLLs beside the program instead of on PATH.
    """
    if sys.platform != "win32":
        return
    import importlib.util

    directories: list[Path] = []
    for package in ("nvidia.cublas", "nvidia.cudnn"):
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            continue
        for location in spec.submodule_search_locations:
            directories.append(Path(location) / "bin")
    roots = [Path(sys.executable).resolve().parent]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    for root in roots:
        directories.append(root)
        nvidia = root / "nvidia"
        if nvidia.is_dir():
            directories.extend(path for path in nvidia.glob("*/bin") if path.is_dir())
    seen: set[str] = set()
    for directory in directories:
        if not directory.is_dir():
            continue
        key = str(directory)
        if key in seen:
            continue
        seen.add(key)
        try:
            os.add_dll_directory(key)
        except (AttributeError, OSError) as exc:
            log.info("could not add DLL directory %s: %s", directory, exc)
        os.environ["PATH"] = key + os.pathsep + os.environ.get("PATH", "")


class SpeechEngine:
    def __init__(self, model, preset: Preset, device: str) -> None:
        self._model = model
        self.preset = preset
        self.device = device
        self.beam_size = preset.beam_size

    @classmethod
    def load(cls, preset: Preset, preference: str) -> SpeechEngine:
        device, compute_types = resolve_device(preference, preset)
        model = _load_with_fallback(preset.model, device, compute_types)
        if model is None and device == "cuda":
            log.warning("CUDA load failed, falling back to CPU")
            model = _load_with_fallback(preset.model, "cpu", [preset.compute_cpu, "int8"])
            device = "cpu"
        if model is None:
            raise RuntimeError(f"Couldn't load the {preset.label} speech model.")
        return cls(model, preset, device)

    def transcribe(
        self,
        audio: np.ndarray,
        language: str | None,
        prompt: str | None = None,
    ) -> Transcript:
        try:
            return self._transcribe(audio, language, prompt)
        except RuntimeError as exc:
            if self.device != "cuda":
                raise
            log.warning("GPU inference failed (%s). Switching this session to the CPU.", exc)
            model = _load_with_fallback(self.preset.model, "cpu", [self.preset.compute_cpu, "int8"])
            if model is None:
                raise
            self._model = model
            self.device = "cpu"
            return self._transcribe(audio, language, prompt)

    def _transcribe(
        self,
        audio: np.ndarray,
        language: str | None,
        prompt: str | None,
    ) -> Transcript:
        samples = prepare_audio(audio)
        if samples.size < 1600:
            return Transcript(words=[], discarded=True)
        # Word timestamps run a second alignment pass and roughly double the wait.
        # Segment text is enough for live captions; times are spread across the segment
        # so the buffer can still be trimmed.
        # English is recognized as it is spoken. Translate waits until it can
        # write a finished English sentence, which is why a whole line arrived at once.
        task = speech_task(language)
        audio_s = samples.size / 16_000
        segments, info = self._model.transcribe(
            samples,
            language=language,
            task=task,
            beam_size=self.beam_size,
            best_of=1,
            patience=1.0,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            word_timestamps=False,
            # Silence in the clip makes the model emit one word and stop.
            # Keep the speech, with a little pad so a soft word is not cut off.
            vad_filter=True,
            vad_parameters={
                "threshold": 0.35,
                "min_speech_duration_ms": 120,
                "min_silence_duration_ms": 300,
                "speech_pad_ms": 160,
            },
            # Text-only sampling ends after the first sure word, so a 2s clip
            # came back as one word and the caption fell a sentence behind.
            # Timestamp tokens walk the rest of this clip. The loop guard below
            # stops the same line from being written again.
            without_timestamps=False,
            max_new_tokens=token_budget(audio_s),
            # The library would otherwise throw the segment away when a short,
            # padded clip looks like silence. We decide that from the text.
            no_speech_threshold=None,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
        )
        words: list[Word] = []
        kept_any = False
        heard_speech = 0.0
        seen_text: set[str] = set()
        word_cap = max(16, int(audio_s * 8) + 6)
        for segment in segments:
            no_speech = float(getattr(segment, "no_speech_prob", 0.0) or 0.0)
            text = (segment.text or "").strip()
            if not text:
                continue
            if text in seen_text:
                break
            seen_text.add(text)
            # A 30-second padded clip often scores as "no speech" while the
            # words are real. Keep a phrase. Drop only a tiny fragment.
            if no_speech >= 0.98 and len(text.split()) < 3:
                continue
            segment_words = getattr(segment, "words", None) or []
            if segment_words:
                built = [
                    Word(token.word, float(token.start), float(token.end))
                    for token in segment_words
                    if (getattr(token, "word", "") or "").strip()
                ]
            else:
                start, end = clip_segment_span(float(segment.start), float(segment.end), audio_s)
                built = words_from_text(text, start, end)
            if is_doubtful_phrase(built, no_speech) or not phrase_is_live(built, no_speech):
                continue
            kept_any = True
            heard_speech = max(heard_speech, no_speech)
            words.extend(built)
            if len(words) >= word_cap:
                break
        words = strip_phantom_words(words)
        language_code = getattr(info, "language", None)
        probability = float(getattr(info, "language_probability", 0.0) or 0.0)
        if not kept_any or not words:
            return Transcript(
                words=[],
                language=language_code,
                language_probability=probability,
                no_speech_prob=heard_speech,
                discarded=True,
            )
        return Transcript(
            words=words,
            language=language_code,
            language_probability=probability,
            no_speech_prob=heard_speech,
        )


_WEIGHT_BYTES = 8_000_000


def model_repo_id(model_name: str) -> str:
    from faster_whisper.utils import _MODELS

    if "/" in model_name:
        return model_name
    repo = _MODELS.get(model_name)
    if repo is None:
        raise ValueError(model_name)
    return repo


def weights_are_present(root: Path, minimum_bytes: int = _WEIGHT_BYTES) -> bool:
    """True when a snapshot contains a real model.bin, not a partial download."""
    if not root.is_dir():
        return False
    for path in root.glob("snapshots/*/model.bin"):
        try:
            if path.is_file() and path.stat().st_size >= minimum_bytes:
                return True
        except OSError:
            continue
    return False


def model_is_downloaded(model_name: str) -> bool:
    try:
        repo = model_repo_id(model_name)
    except ValueError:
        return False
    folder = models_dir() / ("models--" + repo.replace("/", "--"))
    if weights_are_present(folder):
        return True
    from faster_whisper.utils import download_model

    try:
        download_model(
            model_name,
            cache_dir=str(models_dir()),
            local_files_only=True,
        )
        return True
    except Exception as exc:
        log.info("model %s is not in the local cache: %s", model_name, exc)
        return False


def speech_task(language: str | None) -> str:
    """English is recognized directly. Every other language is translated into English."""
    if (language or "").lower() == "en":
        return "transcribe"
    return "translate"


def clip_segment_span(start: float, end: float, audio_seconds: float) -> tuple[float, float]:
    """Keep word times inside the audio that was actually sent.

    Whisper pads every clip to 30 seconds. A two-word line then looks like it
    covers half a minute, and the live window will not move on.
    """
    audio_seconds = max(audio_seconds, 0.0)
    start = max(0.0, start)
    end = max(start, end)
    if audio_seconds <= 0:
        return start, end
    if end - start > audio_seconds + 0.05 or start >= audio_seconds:
        return 0.0, audio_seconds
    return start, min(end, audio_seconds)


def token_budget(audio_seconds: float) -> int:
    """Enough tokens for the words in this clip, including timestamp tokens.

    Without a cap, a repetition loop writes a paragraph and the caption
    appears only after that loop finishes.
    """
    return min(48, max(32, int(max(audio_seconds, 0.0) * 8) + 24))


def words_from_text(text: str, start: float, end: float) -> list[Word]:
    parts = [part for part in text.split() if part]
    if not parts:
        return []
    span = max(end - start, 0.02 * len(parts))
    step = span / len(parts)
    words: list[Word] = []
    for index, part in enumerate(parts):
        token = part if index == 0 else f" {part}"
        words.append(Word(token, start + index * step, start + (index + 1) * step))
    return words


def download_model_files(model_name: str) -> str:
    from faster_whisper.utils import download_model

    return download_model(
        model_name,
        cache_dir=str(models_dir()),
        local_files_only=False,
    )


def preset_is_downloaded(preset_id: str) -> bool:
    return model_is_downloaded(PRESETS[preset_id].model)


def cuda_available() -> bool:
    register_cuda_libraries()
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception as exc:
        log.info("CUDA check failed: %s", exc)
        return False


def resolve_device(preference: str, preset: Preset) -> tuple[str, list[str]]:
    gpu = preference in {"auto", "cuda"} and cuda_available()
    if preference == "cuda" and not gpu:
        raise RuntimeError("No NVIDIA GPU was found. Set Processing to CPU or Auto.")
    if gpu:
        return "cuda", [preset.compute_cuda, "int8_float16", "int8"]
    return "cpu", [preset.compute_cpu, "int8"]


def _load_with_fallback(model_name: str, device: str, compute_types: list[str]):
    from faster_whisper import WhisperModel

    threads = min(6, os.cpu_count() or 4)
    register_cuda_libraries()
    last_error: Exception | None = None
    seen: set[str] = set()
    for compute_type in compute_types:
        if compute_type in seen:
            continue
        seen.add(compute_type)
        try:
            log.info("loading %s on %s (%s)", model_name, device, compute_type)
            return WhisperModel(
                model_name,
                device=device,
                device_index=0,
                compute_type=compute_type,
                cpu_threads=threads if device == "cpu" else 4,
                num_workers=1,
                download_root=str(models_dir()),
                local_files_only=True,
            )
        except Exception as exc:
            last_error = exc
            log.warning("load failed device=%s compute=%s: %s", device, compute_type, exc)
    if last_error is not None:
        log.error("all load attempts failed: %s", last_error)
    return None
