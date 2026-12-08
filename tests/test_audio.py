from pathlib import Path

import numpy as np

from lingualive.audio.mix import StreamMixer
from lingualive.audio.resample import prepare_audio, resample, to_mono
from lingualive.pipeline.asr import clip_segment_span, speech_task, token_budget, weights_are_present, words_from_text


def test_stereo_downmix_and_resample():
    stereo = np.column_stack(
        [np.ones(4800, dtype=np.float32), np.zeros(4800, dtype=np.float32)]
    )
    mono = to_mono(stereo)
    assert mono.shape == (4800,)
    assert np.allclose(mono, 0.5)
    converted = resample(mono, 48_000, 16_000)
    assert abs(converted.shape[0] - 1600) <= 8


def test_prepare_audio_lifts_quiet_speech_and_drops_nan():
    samples = np.array([0.05, -0.05, np.nan], dtype=np.float32)
    prepared = prepare_audio(samples)
    assert np.isfinite(prepared).all()
    assert float(np.max(np.abs(prepared))) > 0.2


def test_mixer_sums_both_sources_and_does_not_wait_forever():
    mixer = StreamMixer()
    mic = np.ones(1600, dtype=np.float32) * 0.4
    system = np.ones(1600, dtype=np.float32) * 0.4
    assert mixer.push("microphone", mic, "both") is None
    mixed = mixer.push("system", system, "both")
    assert mixed is not None
    assert mixed.shape[0] == 1600
    assert float(np.max(mixed)) < 0.7

    stalled = StreamMixer()
    only_mic = np.ones(16_000, dtype=np.float32) * 0.2
    emitted = stalled.push("microphone", only_mic, "both")
    assert emitted is not None
    assert emitted.shape[0] == int(16_000 * 0.2)


def test_weights_are_present_requires_a_real_snapshot(tmp_path: Path):
    assert weights_are_present(tmp_path) is False
    snapshot = tmp_path / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    partial = snapshot / "model.bin"
    partial.write_bytes(b"x" * 32)
    assert weights_are_present(tmp_path, minimum_bytes=1) is True
    assert weights_are_present(tmp_path, minimum_bytes=10_000) is False


def test_two_seconds_of_audio_cannot_grow_a_paragraph():
    assert token_budget(2.0) <= 48
    assert token_budget(1.6) < token_budget(2.0)
    assert token_budget(0.2) >= 16


def test_words_from_text_spreads_across_the_segment():
    words = words_from_text("Let's do this.", 0.0, 1.2)
    assert [word.text.strip() for word in words] == ["Let's", "do", "this."]
    assert words[0].start == 0.0
    assert words[-1].end == 1.2


def test_english_is_transcribed_and_other_languages_are_translated():
    assert speech_task("en") == "transcribe"
    assert speech_task("EN") == "transcribe"
    assert speech_task("hi") == "translate"
    assert speech_task(None) == "translate"


def test_a_padded_segment_is_clipped_to_the_real_audio():
    assert clip_segment_span(0.0, 30.0, 1.2) == (0.0, 1.2)
    assert clip_segment_span(0.2, 0.8, 1.2) == (0.2, 0.8)
