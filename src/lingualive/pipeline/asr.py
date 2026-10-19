"""Local Whisper speech translation via faster-whisper.

One model both recognizes speech and writes English (``task='translate'``).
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
from lingualive.pipeline.agreement import is_doubtful_phrase, strip_phantom_words
from lingualive.pipeline.types import Transcript, Word

log = logging.getLogger(__name__)

configure_environment()


def register_cuda_libraries() -> None:
    """Make pip-installed CUDA libraries visible to CTranslate2 on Windows.

    The NVIDIA driver is not enough. faster-whisper's Windows build looks for
    the CUDA 12 runtime, which ships in the ``nvidia-cublas-cu12`` and
    ``nvidia-cudnn-cu12`` packages rather than on PATH.
    """
    if sys.platform != "win32":
        return
    import importlib.util

    for package in ("nvidia.cublas", "nvidia.cudnn"):
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            continue
        for location in spec.submodule_search_locations:
            bin_dir = Path(location) / "bin"
            if not bin_dir.is_dir():
                continue
            try:
                os.add_dll_directory(str(bin_dir))
            except (AttributeError, OSError) as exc:
                log.info("could not add DLL directory %s: %s", bin_dir, exc)
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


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
        segments, info = self._model.transcribe(
            samples,
            language=language,
            task="translate",
            beam_size=self.beam_size,
            best_of=1,
            patience=1.0,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=prompt,
            word_timestamps=False,
            vad_filter=False,
            # Timestamp tokens let a short clip emit the same line over and over
            # for seconds. Text-only sampling finishes one pass and moves on.
            without_timestamps=True,
            max_new_tokens=token_budget(samples.size / 16_000),
            no_speech_threshold=0.9,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
        )
        words: list[Word] = []
        kept_any = False
        heard_speech = 0.0
        for segment in segments:
            no_speech = float(getattr(segment, "no_speech_prob", 0.0) or 0.0)
            text = (segment.text or "").strip()
            if no_speech >= 0.95 or not text:
                continue
            segment_words = getattr(segment, "words", None) or []
            if segment_words:
                built = [
                    Word(token.word, float(token.start), float(token.end))
                    for token in segment_words
                    if (getattr(token, "word", "") or "").strip()
                ]
            else:
                built = words_from_text(text, float(segment.start), float(segment.end))
            if is_doubtful_phrase(built, no_speech):
                continue
            kept_any = True
            heard_speech = max(heard_speech, no_speech)
            words.extend(built)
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


def token_budget(audio_seconds: float) -> int:
    """Keep one decode to about the words that fit in this audio.

    Without a cap, a repetition loop writes a paragraph and the caption
    appears only after that loop finishes.
    """
    return max(16, int(max(audio_seconds, 0.0) * 8) + 8)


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
