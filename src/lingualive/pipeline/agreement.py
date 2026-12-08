"""Stable caption text: agree twice, then keep the prefix."""

from __future__ import annotations

import re

from lingualive.pipeline.types import Word

_GLUE_PUNCT = re.compile(r"([.!?])([A-Za-z])")
_GLUE_CASE = re.compile(r"([a-z])([A-Z])")

# Whisper learned these from subtitled web videos. It prints them on music,
# silence, and room noise even when nobody said them. Longer ones are removed
# even from the middle of a real line. The short ones are dropped only when
# they are the entire caption, so a real "thank you" inside a sentence stays.
_PHANTOM_SPANS = (
    "thanks for watching and ill see you in the next video",
    "thank you for watching and ill see you in the next video",
    "subscribe to my channel for more videos",
    "please subscribe to my channel",
    "dont forget to subscribe to my channel",
    "please like and subscribe",
    "thanks for watching",
    "thank you for watching",
    "subscribe to my channel",
    "like and subscribe",
    "dont forget to subscribe",
    "see you in the next video",
    "see you next time",
    "thanks for listening",
    "subtitles by the amara org community",
    "amara org community",
)
_PHANTOM_ONLY = _PHANTOM_SPANS + (
    "music",
    "applause",
    "silence",
)
# People really say these. They are also what Whisper invents on silence.
# Drop them only when the model itself doubts that anyone was speaking.
_DOUBTFUL_PHRASES = (
    "thank you",
    "thanks",
    "you",
)


def normalize_token(token: str) -> str:
    return "".join(character for character in token.casefold() if character.isalnum() or character in "'’")


def common_prefix_count(left: list[str], right: list[str]) -> int:
    count = 0
    for first, second in zip(left, right):
        if first != second:
            break
        count += 1
    return count


def join_words(words: list[Word]) -> str:
    raw = " ".join("".join(word.text for word in words).split())
    # Whisper sometimes returns "ofThe" or "life.So" as one token.
    raw = _GLUE_PUNCT.sub(r"\1 \2", raw)
    return _GLUE_CASE.sub(r"\1 \2", raw)


def phrase(words: list[Word]) -> str:
    raw = join_words(words)
    return " ".join(token for token in (normalize_token(part) for part in raw.split()) if token)


def is_standalone_hallucination(words: list[Word]) -> bool:
    text = phrase(words)
    return bool(text) and text in _PHANTOM_ONLY


def is_doubtful_phrase(words: list[Word], no_speech_prob: float) -> bool:
    """A bare "thank you" on silence is invented. The same words in real speech stay."""
    text = phrase(words)
    return bool(text) and text in _DOUBTFUL_PHRASES and no_speech_prob >= 0.3


def phrase_is_live(words: list[Word], no_speech_prob: float) -> bool:
    """A single scrap on silence is not the sentence. Two real words stay."""
    count = sum(1 for word in words if normalize_token(word.text))
    if count >= 2:
        return True
    return no_speech_prob < 0.8


def strip_phantom_words(words: list[Word]) -> list[Word]:
    """Drop invented outros. Words someone actually said stay in place."""
    if not words:
        return []
    if is_standalone_hallucination(words):
        return []
    tokens: list[str] = []
    indexes: list[int] = []
    for index, word in enumerate(words):
        token = normalize_token(word.text)
        if token:
            tokens.append(token)
            indexes.append(index)
    if not tokens:
        return []
    spans = sorted(_PHANTOM_SPANS, key=lambda item: len(item.split()), reverse=True)
    drop: set[int] = set()
    cursor = 0
    while cursor < len(tokens):
        matched = False
        for phantom in spans:
            parts = phantom.split()
            size = len(parts)
            if tokens[cursor : cursor + size] == parts:
                drop.update(indexes[cursor : cursor + size])
                cursor += size
                matched = True
                break
        if not matched:
            cursor += 1
    if not drop:
        return words
    kept = [word for index, word in enumerate(words) if index not in drop]
    if not kept or is_standalone_hallucination(kept):
        return []
    return kept


def drop_repeated_loop(words: list[Word]) -> list[Word]:
    """Collapse a caption that is the same token four or more times."""
    tokens = [normalize_token(word.text) for word in words]
    filled = [token for token in tokens if token]
    if len(filled) >= 4 and len(set(filled)) == 1:
        for word in words:
            if normalize_token(word.text):
                return [word]
    return drop_stutter(collapse_repeated_phrases(words))


def collapse_repeated_phrases(words: list[Word]) -> list[Word]:
    """Keep one copy when the model repeats a phrase back to back."""
    filled = [index for index, word in enumerate(words) if normalize_token(word.text)]
    tokens = [normalize_token(words[index].text) for index in filled]
    if len(tokens) < 6:
        return words
    drop: set[int] = set()
    size = min(12, len(tokens) // 2)
    while size >= 3:
        cursor = 0
        while cursor + size * 2 <= len(tokens):
            unit = tokens[cursor : cursor + size]
            nxt = cursor + size
            if tokens[nxt : nxt + size] != unit:
                cursor += 1
                continue
            while nxt + size <= len(tokens) and tokens[nxt : nxt + size] == unit:
                drop.update(filled[nxt : nxt + size])
                nxt += size
            cursor = nxt
        size -= 1
    if not drop:
        return words
    return [word for index, word in enumerate(words) if index not in drop]


def drop_stutter(words: list[Word]) -> list[Word]:
    """Drop a short phrase that the model says again a few words later.

    "little bit of little bit" and "Tartar it's pretty Tartar it's Tartar"
    are the same stretch heard twice, not two lines.
    """
    filled = [index for index, word in enumerate(words) if normalize_token(word.text)]
    tokens = [normalize_token(words[index].text) for index in filled]
    if len(tokens) < 4:
        return words
    drop: set[int] = set()
    for size in (3, 2):
        start = 0
        while start + size <= len(tokens):
            if any(filled[start + offset] in drop for offset in range(size)):
                start += 1
                continue
            unit = tokens[start : start + size]
            cursor = start + size
            window = min(len(tokens) - size + 1, start + size + 6)
            while cursor < window:
                if tokens[cursor : cursor + size] != unit:
                    cursor += 1
                    continue
                drop.update(filled[cursor : cursor + size])
                extra = cursor + size
                if extra < len(tokens) and tokens[extra] in unit:
                    drop.add(filled[extra])
                cursor += size
                window = min(len(tokens) - size + 1, cursor + 6)
            start += 1
    if not drop:
        return words
    return [word for index, word in enumerate(words) if index not in drop]


def limit_to_speech_rate(words: list[Word], audio_seconds: float) -> list[Word]:
    """Drop a runaway paragraph. A normal sentence in this clip stays whole."""
    words = drop_repeated_loop(words)
    limit = max(14, int(max(audio_seconds, 0.5) * 6) + 4)
    content = [index for index, word in enumerate(words) if normalize_token(word.text)]
    if len(content) <= limit:
        return words
    allowed = set(content[:limit])
    return [word for index, word in enumerate(words) if index in allowed]


def tail_words(text: str, max_words: int = 28) -> str:
    parts = text.split()
    if len(parts) <= max_words:
        return text
    return "…" + " ".join(parts[-max_words:])
