import numpy as np

from lingualive.audio.mix import StreamMixer
from lingualive.audio.resample import prepare_audio, resample, to_mono
from lingualive.pipeline.agreement import is_standalone_hallucination, join_words, phrase_is_live, tail_words
from lingualive.pipeline.session import LiveSession
from lingualive.pipeline.types import Transcript, Word
from lingualive.pipeline.vad import EnergyVad


def tone(seconds: float, amplitude: float = 0.2, sample_rate: int = 16_000) -> np.ndarray:
    count = int(seconds * sample_rate)
    time = np.linspace(0, seconds, count, endpoint=False)
    return (amplitude * np.sin(2 * np.pi * 220 * time)).astype(np.float32)


def silence(seconds: float, sample_rate: int = 16_000) -> np.ndarray:
    return np.zeros(int(seconds * sample_rate), dtype=np.float32)


def words_for(text: str, duration: float) -> list[Word]:
    parts = text.split()
    step = duration / max(1, len(parts))
    words = []
    for index, part in enumerate(parts):
        token = part if index == 0 else f" {part}"
        words.append(Word(token, index * step, min(duration, (index + 1) * step)))
    return words


def session(**kwargs) -> LiveSession:
    vad = EnergyVad(calib_s=0, hangover_s=kwargs.pop("hangover_s", 0.4), min_rms=0.01)
    defaults = dict(vad=vad, infer_interval_s=0.5, min_audio_s=0.4, min_speech_s=0.2)
    defaults.update(kwargs)
    return LiveSession(**defaults)


def test_two_passes_commit_only_the_agreed_prefix():
    live = session()
    live.add_audio(tone(0.8))
    assert live.due() == "partial"
    first = live.apply(
        Transcript(words_for("hola amigo", 0.8), language="es", language_probability=0.5),
        final=False,
    )
    assert "hola" in first.committed
    assert first.provisional == "amigo"

    live.add_audio(tone(0.8))
    assert live.due() == "partial"
    second = live.apply(
        Transcript(words_for("hola amigo ahora", 1.6), language="es", language_probability=0.95),
        final=False,
    )
    assert second.committed == "hola amigo"
    assert second.provisional == "ahora"
    assert second.language == "es"
    assert live.locked_language == "es"


def test_endpoint_flushes_the_tail_and_resets():
    live = session()
    live.add_audio(tone(1.0))
    live.apply(Transcript(words_for("hola amigo", 1.0), language="es", language_probability=0.9), final=False)
    live.add_audio(tone(0.6))
    live.apply(
        Transcript(words_for("hola amigo ahora", 1.6), language="es", language_probability=0.9),
        final=False,
    )
    live.add_audio(silence(0.7))
    assert live.due() == "final"
    final = live.apply(
        Transcript(words_for("hola amigo ahora mismo", 1.6), language="es", language_probability=0.9),
        final=True,
    )
    assert final.finalized
    assert final.committed == "hola amigo ahora mismo"
    assert final.provisional == ""
    assert live.pcm.size == 0
    assert live.locked_language is None


def test_committed_words_do_not_get_rewritten():
    live = session()
    live.add_audio(tone(1.0))
    live.apply(Transcript(words_for("hola amigo", 1.0), language="es", language_probability=0.9), final=False)
    live.add_audio(tone(0.6))
    agreed = live.apply(
        Transcript(words_for("hola amigo", 1.6), language="es", language_probability=0.9),
        final=False,
    )
    assert agreed.committed == "hola amigo"
    revised = live.apply(
        Transcript(words_for("goodbye friend", 1.6), language="en", language_probability=0.4),
        final=False,
    )
    assert revised.committed == "hola amigo"
    assert "goodbye" not in revised.committed.lower()
    punctuated = live.apply(
        Transcript(words_for("hola, amigo again", 1.6), language="es", language_probability=0.9),
        final=False,
    )
    assert punctuated.committed == "hola amigo"
    assert "again" in punctuated.provisional


def test_words_missing_from_the_join_still_appear():
    live = session()
    live.add_audio(tone(1.0))
    live.apply(Transcript(words_for("look at these pools", 1.0), language="en", language_probability=0.9), final=False)
    live.apply(Transcript(words_for("look at these pools", 1.0), language="en", language_probability=0.9), final=False)
    first = live.apply(
        Transcript(words_for("and they even have", 0.9), language="en", language_probability=0.9),
        final=False,
    )
    assert "even" in f"{first.committed} {first.provisional}".lower()
    assert "pools" in first.committed.lower()
    update = live.apply(
        Transcript(words_for("they even have their own", 1.0), language="en", language_probability=0.9),
        final=False,
    )
    shown = f"{update.committed} {update.provisional}".lower()
    assert "even" in shown
    assert "have" in shown
    assert "pools" in shown


def test_unshown_speech_stays_in_the_next_read():
    live = session()
    live.add_audio(tone(2.0))
    first = live.begin_inference()
    assert first.size >= int(1.5 * live.sample_rate)
    live.apply(Transcript(words_for("look at these pools", 1.0), language="en", language_probability=0.9), final=False)
    live.add_audio(tone(0.4))
    second = live.begin_inference()
    buffer_s = live.pcm.size / live.sample_rate
    assert live._infer_offset + second.size / live.sample_rate >= buffer_s - 0.05
    assert live._infer_offset <= max(live._shown_until, 0.05)


def test_a_caught_up_line_keeps_the_recent_audio():
    live = session()
    live.add_audio(tone(2.0))
    live._shown_until = 1.7
    audio = live.begin_inference()
    assert audio.size >= int(1.9 * live.sample_rate)


def test_a_repeated_you_does_not_cut_the_rest_of_the_sentence():
    live = session()
    live.add_audio(tone(1.0))
    live.apply(Transcript(words_for("you don't want to", 1.0), language="en", language_probability=0.9), final=False)
    live.apply(Transcript(words_for("you don't want to", 1.0), language="en", language_probability=0.9), final=False)
    update = live.apply(
        Transcript(
            words_for("feel itchy and you look good", 1.4),
            language="en",
            language_probability=0.9,
        ),
        final=False,
    )
    shown = f"{update.committed} {update.provisional}".lower()
    assert "feel" in shown
    assert "itchy" in shown
    assert "look" in shown
    assert "good" in shown
    assert "want" in shown


def test_a_quiet_scrap_is_not_treated_as_the_line():

    scrap = [Word("every", 0.0, 0.3)]
    assert phrase_is_live(scrap, 0.8) is False
    sentence = words_for("itchy scalp and you look good", 1.2)
    assert phrase_is_live(sentence, 0.8) is True
    assert phrase_is_live(scrap, 0.1) is True


def test_a_pause_keeps_the_word_that_was_still_open():
    live = session()
    live.add_audio(tone(1.0))
    live.apply(Transcript(words_for("look at these pools", 1.0), language="en", language_probability=0.9), final=False)
    live.provisional.append(Word(" tonight", 0.8, 1.0))
    final = live.apply(
        Transcript(words=[], language="en", language_probability=0.9, discarded=True),
        final=True,
    )
    assert "pools" in final.committed.lower()
    assert "tonight" in final.committed.lower()


def test_a_continuation_is_shown_on_the_first_guess():
    live = session()
    live.add_audio(tone(1.0))
    live.apply(Transcript(words_for("look at these pools", 1.0), language="en", language_probability=0.9), final=False)
    live.apply(Transcript(words_for("look at these pools", 1.0), language="en", language_probability=0.9), final=False)
    update = live.apply(
        Transcript(words_for("these pools and they even", 1.2), language="en", language_probability=0.9),
        final=False,
    )
    shown = f"{update.committed} {update.provisional}".lower()
    assert "pools" in shown
    assert "even" in shown


def test_one_shared_word_is_enough_to_keep_going():
    live = session()
    live.add_audio(tone(1.0))
    live.apply(Transcript(words_for("look at these pools", 1.0), language="en", language_probability=0.9), final=False)
    live.apply(Transcript(words_for("look at these pools", 1.0), language="en", language_probability=0.9), final=False)
    update = live.apply(
        Transcript(words_for("pools and they even", 0.8), language="en", language_probability=0.9),
        final=False,
    )
    shown = f"{update.committed} {update.provisional}".lower()
    assert "and" in shown
    assert "even" in shown or "they" in shown


def test_a_shifted_window_keeps_adding_words():
    live = session()
    live.add_audio(tone(1.0))
    live.apply(Transcript(words_for("people were out and this", 1.0), language="en", language_probability=0.9), final=False)
    live.apply(Transcript(words_for("people were out and this", 1.0), language="en", language_probability=0.9), final=False)
    update = live.apply(
        Transcript(words_for("out and this night was going", 1.2), language="en", language_probability=0.9),
        final=False,
    )
    shown = f"{update.committed} {update.provisional}".lower()
    assert "night" in shown
    assert "going" in shown or "was" in shown
    assert "goodbye" not in shown


def test_channel_outro_is_not_shown():
    live = session()
    update = live.apply(
        Transcript(
            words_for("Subscribe to my channel for more videos!", 1.2),
            language="en",
            language_probability=0.9,
        ),
        final=True,
    )
    assert update.committed == ""
    mixed = live.apply(
        Transcript(words_for("She ran away. Subscribe to my channel for more videos!", 2.0), language="en", language_probability=0.9),
        final=False,
    )
    shown = f"{mixed.committed} {mixed.provisional}".lower()
    assert "subscribe" not in shown
    assert "ran" in shown


def test_a_real_thank_you_is_shown():
    live = session()
    live.add_audio(tone(1.0))
    update = live.apply(
        Transcript(words_for("thank you", 1.0), language="en", language_probability=0.9, no_speech_prob=0.05),
        final=False,
    )
    shown = f"{update.committed} {update.provisional}".lower()
    assert "thank" in shown and "you" in shown
    sentence = live.apply(
        Transcript(words_for("thank you for coming", 1.2), language="en", language_probability=0.9, no_speech_prob=0.05),
        final=False,
    )
    assert "coming" in f"{sentence.committed} {sentence.provisional}".lower()


def test_thank_you_on_silence_is_still_dropped():
    live = session()
    live.add_audio(tone(1.0))
    update = live.apply(
        Transcript(words_for("thank you", 1.0), language="en", language_probability=0.9, no_speech_prob=0.8),
        final=False,
    )
    assert "thank" not in f"{update.committed} {update.provisional}".lower()


def test_known_hallucination_is_dropped():
    live = session()
    update = live.apply(
        Transcript([Word("Thanks for watching!", 0.0, 1.0)], language="en", language_probability=0.2),
        final=True,
    )
    assert update.committed == ""
    assert is_standalone_hallucination([Word("Thanks for watching!", 0, 1)])


def test_repeated_token_loop_collapses():
    live = session()
    words = [Word(" bye" if index else "bye", index * 0.2, index * 0.2 + 0.15) for index in range(6)]
    update = live.apply(Transcript(words, language="en", language_probability=0.9), final=True)
    assert update.committed == "bye"


def test_short_blip_is_not_transcribed():
    live = session(hangover_s=0.3, min_speech_s=0.35)
    live.add_audio(tone(0.12))
    live.add_audio(silence(0.5))
    assert live.due() is None
    assert live.pcm.size == 0


def test_partial_waits_for_enough_audio():
    live = session()
    live.add_audio(tone(0.3))
    assert live.due() is None


def test_trim_keeps_text_without_duplicating_it():
    live = session(max_buffer_s=2.0, min_speech_s=0.2)
    live.add_audio(tone(1.0))
    live.apply(Transcript(words_for("one two three", 1.0), language="es", language_probability=0.9), final=False)
    live.add_audio(tone(1.0))
    live.apply(
        Transcript(words_for("one two three four", 2.0), language="es", language_probability=0.91),
        final=False,
    )
    live.add_audio(tone(1.4))
    update = live.apply(
        Transcript(words_for("one two three four five", 3.4), language="es", language_probability=0.92),
        final=False,
    )
    combined = f"{update.committed} {update.provisional}".lower()
    for word in ("one", "two", "three", "four"):
        assert combined.count(word) == 1
    assert live.pcm.size <= int(2.0 * live.sample_rate) + 50


def test_live_tail_is_shown_before_the_buffer_is_trimmed():
    live = session(max_buffer_s=2.0)
    live.add_audio(tone(3.0))
    update = live.apply(
        Transcript(words_for("one two three four five", 3.0), language="en", language_probability=0.9),
        final=False,
    )
    assert "five" in f"{update.committed} {update.provisional}"
    assert live.pcm.size <= int(2.0 * live.sample_rate) + 50


def test_an_empty_english_pass_still_pins_the_language():
    live = session()
    live.add_audio(tone(1.2))
    live.apply(
        Transcript(words=[], language="en", language_probability=0.8, discarded=True),
        final=False,
    )
    assert live.display_language == "en"
    assert live.sticky_language == "en"
    assert live.recognition_language() == "en"


def test_a_weak_language_guess_is_not_pinned():
    live = session()
    live.add_audio(tone(1.2))
    live.apply(
        Transcript(words=[], language="en", language_probability=0.4, discarded=True),
        final=False,
    )
    assert live.recognition_language() is None


def test_audio_behind_the_caption_is_not_skipped_to_catch_up():
    live = session()
    live.add_audio(tone(2.0))
    live._shown_until = 0.3
    audio = live.begin_inference()
    assert live._infer_offset <= 0.31
    assert live._infer_offset + audio.size / live.sample_rate >= 1.95


def test_empty_result_still_caps_the_buffer():
    live = session(max_buffer_s=2.0)
    live.add_audio(tone(3.0))
    live.apply(Transcript(words=[], language="en", language_probability=0.4, discarded=True), final=False)
    assert live.pcm.size <= int(2.0 * live.sample_rate) + 50


def test_quiet_audio_still_reaches_the_recognizer():
    live = session()
    live.add_audio(tone(0.8, amplitude=0.008))
    assert live.due() == "partial"


def test_sentence_trim_keeps_the_tail():
    live = session(max_buffer_s=8.0)
    live.add_audio(tone(5.0))
    words = words_for("Hello there. More is coming now", 5.0)
    update = live.apply(Transcript(words, language="en", language_probability=0.9), final=False)
    live.add_audio(tone(0.5))
    update = live.apply(
        Transcript(words_for("Hello there. More is coming now today", 5.5), language="en", language_probability=0.91),
        final=False,
    )
    assert "today" in f"{update.committed} {update.provisional}"
    assert "Hello" not in update.committed
    assert live.pcm.size < int(5.0 * live.sample_rate)


def test_tail_and_join():
    assert tail_words("one two three", max_words=2) == "…two three"
    assert join_words([Word("Hello", 0, 0.2), Word(" there", 0.2, 0.4)]) == "Hello there"
    assert join_words([Word("life.So", 0, 0.4)]) == "life. So"
    assert join_words([Word("ofThe", 0, 0.4)]) == "of The"


def test_previous_line_is_not_glued_onto_the_next():
    live = session()
    live.add_audio(tone(1.0))
    live.apply(Transcript(words_for("dog stays out", 1.0), language="en", language_probability=0.9), final=False)
    live.add_audio(tone(0.6))
    live.apply(Transcript(words_for("dog stays out", 1.6), language="en", language_probability=0.9), final=False)
    live.add_audio(silence(0.6))
    assert live.due() == "final"
    final = live.apply(
        Transcript(words_for("dog stays out", 1.6), language="en", language_probability=0.9),
        final=True,
    )
    assert "dog" in final.committed.lower()
    live.add_audio(tone(1.0))
    update = live.apply(
        Transcript(words_for("dog stays out she ran away", 1.0), language="en", language_probability=0.9),
        final=False,
    )
    shown = f"{update.committed} {update.provisional}".lower().split()
    assert "dog" not in shown
    assert "ran" in shown


def test_a_long_hypothesis_does_not_land_as_a_paragraph():
    live = session(max_buffer_s=2.0)
    live.add_audio(tone(2.0))
    repeated = words_for("she ran away from the house", 2.0) * 12
    update = live.apply(
        Transcript(repeated, language="en", language_probability=0.9),
        final=False,
    )
    shown = f"{update.committed} {update.provisional}".split()
    assert len(shown) <= 12
    assert "ran" in f"{update.committed} {update.provisional}".lower()
    live.add_audio(tone(0.4))
    grown = live.apply(
        Transcript(words_for("she ran away from the house tonight", 2.0), language="en", language_probability=0.9),
        final=False,
    )
    assert "tonight" in f"{grown.committed} {grown.provisional}".lower()


def test_pause_freezes_instead_of_rewriting():
    live = session()
    live.add_audio(tone(1.0))
    live.apply(Transcript(words_for("hola amigo", 1.0), language="es", language_probability=0.9), final=False)
    live.add_audio(tone(0.6))
    agreed = live.apply(
        Transcript(words_for("hola amigo ahora", 1.6), language="es", language_probability=0.9),
        final=False,
    )
    assert agreed.committed == "hola amigo"
    live.add_audio(silence(0.6))
    assert live.due() == "final"
