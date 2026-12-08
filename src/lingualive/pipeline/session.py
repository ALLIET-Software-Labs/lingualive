"""Turn a stream of audio into stable English caption updates.

Whisper reads a whole buffer at once. This session re-reads the current
utterance on a short interval, shows that hypothesis immediately, and commits
the word prefix two passes share. The audio window stays a few seconds long
so the next pass is about the words being spoken now. Silence ends the utterance.
"""

from __future__ import annotations

import numpy as np

from lingualive.audio.resample import SlowGain
from lingualive.pipeline.agreement import (
    common_prefix_count,
    drop_repeated_loop,
    is_doubtful_phrase,
    is_standalone_hallucination,
    join_words,
    limit_to_speech_rate,
    normalize_token,
    strip_phantom_words,
)
from lingualive.pipeline.types import CaptionUpdate, Transcript, Word
from lingualive.pipeline.vad import EnergyVad


# A single one of these is not enough to decide two guesses are the same stretch.
_SHORT_JOIN_WORDS = {
    "a", "an", "the", "and", "or", "but", "to", "of", "in", "on", "for",
    "you", "i", "it", "is", "be", "that", "this", "so", "we", "they",
}


class LiveSession:
    def __init__(
        self,
        sample_rate: int = 16_000,
        infer_interval_s: float = 0.15,
        min_audio_s: float = 0.2,
        min_speech_s: float = 0.25,
        max_buffer_s: float = 2.0,
        vad: EnergyVad | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.infer_interval_s = infer_interval_s
        self.min_audio_s = min_audio_s
        self.min_speech_s = min_speech_s
        self.max_buffer_s = max_buffer_s
        self.vad = vad or EnergyVad(sample_rate)
        self.pcm = np.zeros(0, dtype=np.float32)
        self.new_since_infer = 0
        self.suppress_until_new = 0
        self.prev_norms: list[str] | None = None
        self.committed: list[Word] = []
        self.history: list[Word] = []
        self.provisional: list[Word] = []
        self.locked_language: str | None = None
        self.sticky_language: str | None = None
        self.display_language: str | None = None
        self.language_probability = 0.0
        self._carry = ""
        self._gain = SlowGain(sample_rate=sample_rate)
        self._quiet_samples = 0
        self._utterance_open = False
        self._infer_offset = 0.0
        # How far into the buffer the words on screen already cover.
        # Audio before this stays out of the next read only after it was shown.
        self._shown_until = 0.0
        self._fresh_tail = False
        self._pending_norms: list[str] | None = None
        # Empty decodes in a row. While this is above zero the next read keeps
        # the whole unshown stretch, so a quiet first guess cannot drop words.
        self._empty_streak = 0

    def add_audio(self, samples: np.ndarray) -> None:
        incoming = self._gain.apply(samples)
        if incoming.size == 0:
            return
        level = float(np.sqrt(np.mean(np.square(incoming)) + 1e-12))
        if level < 0.015:
            self._quiet_samples += int(incoming.size)
        else:
            self._quiet_samples = 0
        if self.suppress_until_new > 0:
            self.suppress_until_new = max(0, self.suppress_until_new - int(incoming.size))
        was_speech = self.vad.is_speech
        self.vad.update(incoming)
        speaking = self.vad.is_speech
        if not was_speech and not speaking and not self._utterance_open:
            self.pcm = _tail(np.concatenate([self.pcm, incoming]), int(0.3 * self.sample_rate))
            self.new_since_infer = 0
            return
        self._utterance_open = True
        self.pcm = np.concatenate([self.pcm, incoming])
        self.new_since_infer += int(incoming.size)

    def due(self) -> str | None:
        # A paused video still sends near-silence. Freeze on that, instead of
        # asking the model again and letting it rewrite the line.
        if (
            self._utterance_open
            and self._quiet_samples >= int(0.45 * self.sample_rate)
            and self.pcm.size
        ):
            heard = self.vad.active_speech_frames * self.vad.frame
            self._quiet_samples = 0
            if heard >= int(self.min_speech_s * self.sample_rate):
                self._trim_endpoint_silence()
                return "final"
            self._reset_utterance()
            return None
        if self.vad.consume_endpoint():
            heard = self.vad.active_speech_frames * self.vad.frame
            if heard >= int(self.min_speech_s * self.sample_rate) and self.pcm.size:
                self._trim_endpoint_silence()
                return "final"
            self._reset_utterance()
            return None
        if not self.vad.is_speech or not self._utterance_open:
            return None
        if self.suppress_until_new > 0:
            return None
        if self.new_since_infer < int(self.infer_interval_s * self.sample_rate):
            return None
        if self.pcm.size < int(self.min_audio_s * self.sample_rate):
            return None
        return "partial"

    def begin_inference(self) -> np.ndarray:
        # Trim before the model sees the audio. A pause used to be the only
        # moment the buffer was cut, so the line updated then and not during speech.
        self._maybe_trim()
        self.new_since_infer = 0
        # Whisper pads every clip to 30 seconds, so a 0.8s slice takes the same
        # GPU time as the whole buffer and simply returns fewer words. Those
        # missing words then show up only when the sentence is already over.
        # Keep the recent audio until the model has had a chance to say it.
        cap = int(self.max_buffer_s * self.sample_rate)
        start = self.pcm.size - cap
        if start < 0:
            start = 0
        self._infer_offset = start / self.sample_rate
        slice_s = (self.pcm.size - start) / self.sample_rate
        self._fresh_tail = slice_s <= 0.9
        return self.pcm[start:].copy()

    def suppress_partials(self, seconds: float) -> None:
        self.suppress_until_new = int(seconds * self.sample_rate)
        self.new_since_infer = 0

    def recognition_language(self) -> str | None:
        """Language to pass into the next decode, once a guess is strong enough.

        English is the one that must be pinned early. The translate task holds
        a sentence; transcribe writes the words as they are recognized.
        """
        if self.sticky_language:
            return self.sticky_language
        if self.display_language == "en" and self.language_probability >= 0.5:
            return "en"
        if self.display_language and self.language_probability >= 0.8:
            return self.display_language
        return None

    def prompt_text(self) -> str | None:
        """No caption prompt. Those words are not in this audio, and the model repeats them instead of the words being said."""
        return None

    def apply(self, transcript: Transcript, *, final: bool) -> CaptionUpdate:
        offset = self._infer_offset
        self._infer_offset = 0.0
        if offset:
            for word in transcript.words:
                word.start += offset
                word.end += offset
        # An empty decode still names the language. Remember it, or English
        # stays on the translate task and the next seconds come back blank.
        if transcript.language and transcript.language_probability >= self.language_probability:
            self.display_language = transcript.language
            self.language_probability = transcript.language_probability
            audio_s = self.pcm.size / self.sample_rate
            if transcript.language_probability >= 0.75 and audio_s >= 1.0:
                self.sticky_language = transcript.language
            if (
                self.locked_language is None
                and transcript.language_probability >= 0.8
                and audio_s >= 1.5
                and not transcript.discarded
            ):
                self.locked_language = transcript.language

        if transcript.discarded:
            self._empty_streak += 1
            if final:
                return self._finish_current()
            update = self._update(False)
            self._maybe_trim()
            return update

        words = strip_phantom_words(
            self._strip_history_prefix(drop_repeated_loop(list(transcript.words)))
        )
        words = limit_to_speech_rate(words, self.pcm.size / self.sample_rate)
        if is_doubtful_phrase(words, transcript.no_speech_prob):
            words = []
        if not words:
            self._empty_streak += 1
            if final:
                return self._finish_current()
            update = self._update(False)
            self._maybe_trim()
            return update
        self._empty_streak = 0
        norms = [normalize_token(word.text) for word in words]
        committed_norms = [normalize_token(word.text) for word in self.committed]
        committed_before = len(self.committed)

        # A word stays spelled the way it first appeared. Later passes may only
        # add new words at the end, so the line the reader is on does not move.
        if (
            self.prev_norms is not None
            and common_prefix_count(committed_norms, norms) < len(committed_norms)
        ):
            # The window slid. Keep the locked words and add whatever follows them,
            # so the line does not freeze until a later pass happens to line up.
            if self._continue_from_locked(words, final=final):
                self._pending_norms = None
            elif self._accept_repeated_tail(words, final=final):
                pass
            elif self._append_unjoined(words, final=final):
                pass
            elif final:
                self._advance_shown(committed_before)
                return self._finish_current()
        else:
            self._extend_locked(words, final=final)
            self.prev_norms = [normalize_token(word.text) for word in self.committed + self.provisional]
            self._pending_norms = None
        self._advance_shown(committed_before)

        if final:
            return self._finish_current()

        visible = self.history + self.committed + self.provisional
        if is_standalone_hallucination(visible):
            self.provisional = []
            if is_standalone_hallucination(self.history + self.committed):
                self.committed = []
                self.history = []
            update = self._update(False)
            self._maybe_trim()
            return update
        # Snapshot the live line first. Trimming drops confirmed audio and
        # clears the in-progress tail; the caption has to keep that tail.
        update = self._update(False)
        self._maybe_trim()
        return update

    def _continue_from_locked(self, words: list[Word], *, final: bool) -> bool:
        """Append the part of a shifted guess that follows the words already locked."""
        locked = [normalize_token(word.text) for word in self.committed if normalize_token(word.text)]
        incoming = [normalize_token(word.text) for word in words]
        if not locked or not incoming:
            return False
        filled = [index for index, token in enumerate(incoming) if token]
        tokens = [incoming[index] for index in filled]
        best_end = -1
        limit = min(len(locked), len(tokens), 8)
        for size in range(limit, 0, -1):
            suffix = locked[-size:]
            # One tiny word such as "you" shows up in almost every line.
            # Joining on it cuts off the words that came before it.
            if size == 1 and suffix[0] in _SHORT_JOIN_WORDS:
                continue
            for start in range(len(tokens) - size + 1):
                if tokens[start : start + size] != suffix:
                    continue
                best_end = filled[start + size - 1] + 1
                break
            if best_end >= 0:
                break
        if best_end < 0:
            return False
        tail = words[best_end:]
        if not tail and not final:
            return False
        self._extend_locked(list(self.committed) + list(tail), final=final)
        self.prev_norms = [normalize_token(word.text) for word in self.committed + self.provisional]
        return True

    def _accept_repeated_tail(self, words: list[Word], *, final: bool) -> bool:
        """Add a phrase that does not join the locked line, once two passes agree on it.

        A single different guess is a rephrase and stays off the caption.
        The same new words on the next pass are speech the short window heard
        without the word that would have joined them to the line.
        """
        incoming = [normalize_token(word.text) for word in words if normalize_token(word.text)]
        if not incoming:
            return False
        pending = self._pending_norms
        self._pending_norms = incoming
        if not pending:
            return False
        start, end = _agreed_span(pending, incoming)
        if end <= start:
            return False
        agreed = _take_token_range(words, start, end)
        return self._append_novel(agreed, final=final)

    def _append_unjoined(self, words: list[Word], *, final: bool) -> bool:
        """Add a new phrase on this pass.

        Only a copy of the ending already on screen is skipped. Cutting at any
        repeated word such as "you" was dropping the rest of the sentence.
        """
        incoming = [word for word in words if normalize_token(word.text)]
        if len(incoming) < 3:
            return False
        return self._append_novel(incoming, final=final)

    def _preview_fresh_tail(self, words: list[Word]) -> bool:
        """Show this pass now. The next pass locks the words that stay.

        Waiting for a second agreeing pass is what held a whole clause and then
        printed it at once. The overlay can replace this tail if the next
        guess is different, so a one-off rephrase does not stick.
        """
        incoming = [word for word in words if normalize_token(word.text)]
        if not incoming:
            return False
        locked = [normalize_token(word.text) for word in self.committed if normalize_token(word.text)]
        tokens = [normalize_token(word.text) for word in incoming]
        start = 0
        for size in range(min(len(locked), len(tokens)), 0, -1):
            if locked[-size:] == tokens[:size]:
                start = size
                break
        tail = incoming[start:]
        if not tail:
            return False
        self.provisional = [_clone(word) for word in tail[:8]]
        return True

    def _append_novel(self, words: list[Word], *, final: bool) -> bool:
        locked = [
            normalize_token(word.text)
            for word in self.committed + self.provisional
            if normalize_token(word.text)
        ]
        incoming_words = [word for word in words if normalize_token(word.text)]
        incoming = [normalize_token(word.text) for word in incoming_words]
        if not incoming:
            return False
        start = 0
        for size in range(min(len(locked), len(incoming)), 0, -1):
            if locked[-size:] == incoming[:size]:
                start = size
                break
        tail = incoming_words[start:]
        if not tail:
            return False
        self._extend_locked(list(self.committed) + list(self.provisional) + tail, final=final)
        self.prev_norms = [normalize_token(word.text) for word in self.committed + self.provisional]
        return True

    def _advance_shown(self, committed_before: int) -> None:
        added = len(self.committed) - committed_before
        if added <= 0 or self.pcm.size == 0:
            return
        duration = self.pcm.size / self.sample_rate
        self._shown_until = min(duration, self._shown_until + added * 0.32)

    def _extend_locked(self, words: list[Word], *, final: bool) -> None:
        """Append words. Keep any spelling already on screen, and leave only the last word open."""
        if final:
            self._lock_through(words, len(words))
            self.provisional = []
            return
        if not words:
            return
        rest = words[len(self.committed) :]
        if not rest:
            return
        old = list(self.provisional)
        old_norms = [normalize_token(word.text) for word in old]
        rest_norms = [normalize_token(word.text) for word in rest]
        shared = common_prefix_count(old_norms, rest_norms)
        if shared:
            self._lock_through(words, len(self.committed) + shared)
            rest = words[len(self.committed) :]
            old = old[shared:]
        if len(rest) > 1:
            self._lock_through(words, len(words) - 1)
            rest = words[len(self.committed) :]
            old = []
        if not rest:
            self.provisional = []
        elif old and normalize_token(old[0].text) == normalize_token(rest[0].text):
            self.provisional = [_clone(old[0])]
        else:
            self.provisional = [_clone(rest[0])]

    def _lock_through(self, words: list[Word], count: int) -> None:
        start = len(self.committed)
        for offset, word in enumerate(words[start:count]):
            shown = self.provisional[offset] if offset < len(self.provisional) else None
            if shown is not None and normalize_token(shown.text) == normalize_token(word.text):
                self.committed.append(_clone(shown))
            else:
                self.committed.append(_clone(word))

    def _finish_current(self) -> CaptionUpdate:
        """Lock the open tail, then close. A pause used to drop those words."""
        if self.provisional:
            combined = list(self.committed) + list(self.provisional)
            self._lock_through(combined, len(combined))
            self.provisional = []
        return self._finish(self.history + self.committed)

    def _finish(self, words: list[Word]) -> CaptionUpdate:
        words = drop_repeated_loop(list(words))
        if is_standalone_hallucination(words):
            words = []
        text = join_words(words).strip()
        if text:
            self._carry = text[-160:]
        update = CaptionUpdate(
            committed=join_words(words),
            provisional="",
            language=self.display_language,
            language_probability=self.language_probability,
            finalized=True,
        )
        self._reset_utterance()
        return update

    def _update(self, final: bool) -> CaptionUpdate:
        committed, provisional = self._shown_words()
        return CaptionUpdate(
            committed=join_words(committed),
            provisional=join_words(provisional),
            language=self.display_language,
            language_probability=self.language_probability,
            finalized=final,
        )

    def _shown_words(self) -> tuple[list[Word], list[Word]]:
        """The words on screen. Finished audio can leave; the spelling does not change."""
        return list(self.committed), list(self.provisional)

    def _trim_endpoint_silence(self) -> None:
        trim = int((self.vad.hangover_s - 0.15) * self.sample_rate)
        if trim > 0 and self.pcm.size > trim + int(0.2 * self.sample_rate):
            self.pcm = self.pcm[:-trim]

    def _maybe_trim(self) -> None:
        sentence_cut = self._sentence_cut_samples()
        if sentence_cut:
            self._cut(sentence_cut)
        max_samples = int(self.max_buffer_s * self.sample_rate)
        if self.pcm.size <= max_samples:
            return
        if not self.committed:
            dropped = self.pcm.size - max_samples
            self.pcm = self.pcm[-max_samples:]
            if dropped > 0:
                self._shown_until = max(0.0, self._shown_until - dropped / self.sample_rate)
            self.prev_norms = None
            self.provisional = []
            self.new_since_infer = 0
            return
        overflow = self.pcm.size - max_samples
        preferred = int(max(0.0, self.committed[-1].end - 0.4) * self.sample_rate)
        keep_floor = int(0.8 * self.sample_rate)
        if 0 < preferred < self.pcm.size - keep_floor:
            cut_samples = max(overflow, preferred)
        else:
            cut_samples = overflow
        self._cut(cut_samples)
        max_samples = int(self.max_buffer_s * self.sample_rate)
        if self.pcm.size > max_samples:
            self.pcm = self.pcm[-max_samples:]
            self.new_since_infer = 0

    def _sentence_cut_samples(self) -> int:
        """Drop a finished sentence once the window is long enough to slow the next pass."""
        if len(self.committed) < 2 or self.pcm.size < int(4.5 * self.sample_rate):
            return 0
        audio_s = self.pcm.size / self.sample_rate
        cut_time = 0.0
        for word in self.committed[:-1]:
            if word.text.rstrip().endswith((".", "?", "!")) and 1.0 <= word.end <= audio_s - 1.2:
                cut_time = word.end
        if cut_time <= 0:
            return 0
        return int(cut_time * self.sample_rate)

    def _cut(self, cut_samples: int) -> None:
        if cut_samples <= 0 or cut_samples >= self.pcm.size:
            return
        cut_time = cut_samples / self.sample_rate
        self.pcm = self.pcm[cut_samples:]
        self._shown_until = max(0.0, self._shown_until - cut_time)
        kept: list[Word] = []
        for word in self.committed:
            if word.end <= cut_time + 0.05:
                self.history.append(word)
            else:
                moved = _clone(word)
                moved.start = max(0.0, word.start - cut_time)
                moved.end = max(0.0, word.end - cut_time)
                kept.append(moved)
        self.committed = kept
        self.prev_norms = [normalize_token(word.text) for word in kept] or None
        self.provisional = []
        self.new_since_infer = 0

    def _strip_history_prefix(self, words: list[Word]) -> list[Word]:
        source = self.history
        if not source and self._carry:
            source = [Word(part, 0.0, 0.0) for part in self._carry.split()]
        history = [normalize_token(word.text) for word in source if normalize_token(word.text)]
        incoming = [normalize_token(word.text) for word in words if normalize_token(word.text)]
        overlap = 0
        limit = min(len(history), len(incoming))
        for size in range(limit, 0, -1):
            if history[-size:] == incoming[:size]:
                overlap = size
                break
        if overlap == 0:
            return words
        # Map from non-empty tokens back onto the original word list.
        seen = 0
        index = 0
        while index < len(words) and seen < overlap:
            if normalize_token(words[index].text):
                seen += 1
            index += 1
        return words[index:]

    def _reset_utterance(self) -> None:
        self.pcm = np.zeros(0, dtype=np.float32)
        self.prev_norms = None
        self.committed = []
        self.history = []
        self.provisional = []
        self.new_since_infer = 0
        self._utterance_open = False
        self.locked_language = None
        self.display_language = None
        self.language_probability = 0.0
        self._quiet_samples = 0
        self._shown_until = 0.0
        self._fresh_tail = False
        self._pending_norms = None
        self._empty_streak = 0
        self.vad.reset_counts()


def _same_tokens(left: list[Word], right: list[Word]) -> bool:
    return [normalize_token(word.text) for word in left] == [normalize_token(word.text) for word in right]


def _clone(word: Word) -> Word:
    return Word(word.text, word.start, word.end)


_SMALL_WORDS = {
    "a", "an", "the", "and", "or", "but", "to", "of", "in", "on", "at", "for",
    "it", "is", "we", "you", "they", "i", "my", "be", "do", "so", "if",
}


def _content_word(token: str) -> bool:
    return len(token) >= 4 and token not in _SMALL_WORDS


def _agreed_span(previous: list[str], incoming: list[str]) -> tuple[int, int]:
    """Token range in ``incoming`` that both passes share."""
    if not previous or not incoming:
        return (0, 0)
    shared = common_prefix_count(previous, incoming)
    if shared >= 2 or (shared == 1 and _content_word(incoming[0])):
        return (0, shared)
    limit = min(len(previous), len(incoming))
    for size in range(limit, 1, -1):
        for start in range(len(incoming) - size + 1):
            chunk = incoming[start : start + size]
            for origin in range(len(previous) - size + 1):
                if previous[origin : origin + size] == chunk:
                    return (start, start + size)
    return (0, 0)


def _take_token_range(words: list[Word], start: int, end: int) -> list[Word]:
    if end <= start:
        return []
    taken: list[Word] = []
    seen = 0
    for word in words:
        if normalize_token(word.text):
            if start <= seen < end:
                taken.append(word)
            seen += 1
            if seen >= end:
                break
        elif start <= seen < end:
            taken.append(word)
    return taken


def _latest_phrase(words: list[Word], max_words: int = 18) -> list[Word]:
    """Keep the sentence being spoken, and drop words that have already scrolled off."""
    if not words:
        return []
    start = 0
    for index, word in enumerate(words[:-1]):
        if word.text.rstrip().endswith((".", "?", "!")):
            start = index + 1
    recent = words[start:]
    if len([word for word in recent if normalize_token(word.text)]) < 4 and start > 0:
        previous = 0
        for index, word in enumerate(words[: start - 1]):
            if word.text.rstrip().endswith((".", "?", "!")):
                previous = index + 1
        recent = words[previous:]
    filled = [word for word in recent if normalize_token(word.text)]
    if len(filled) > max_words:
        return filled[-max_words:]
    return recent


def _tail(samples: np.ndarray, keep: int) -> np.ndarray:
    if samples.size <= keep:
        return samples
    return samples[-keep:]
