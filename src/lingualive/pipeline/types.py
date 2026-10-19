"""Words and transcripts passed between the recognizer and the session."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Transcript:
    words: list[Word]
    language: str | None = None
    language_probability: float = 0.0
    no_speech_prob: float = 0.0
    discarded: bool = False


@dataclass(frozen=True)
class CaptionUpdate:
    committed: str
    provisional: str
    language: str | None
    language_probability: float
    finalized: bool
