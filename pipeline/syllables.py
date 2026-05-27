"""Split aligned words into orthographic syllables and distribute time intervals.

We use pyphen (Hunspell hyphenation patterns) for the split. To map a word's
`(t_start, t_end)` to its syllables, we partition the duration proportionally to
syllable character length — a coarse but defensible first pass. The DESIGN doc
notes vowel-onset detection as a Phase 2+ refinement.
"""

from __future__ import annotations

from dataclasses import dataclass

import pyphen


@dataclass
class SyllableEvent:
    syllable: str
    t_start: float
    t_end: float


_HYPHENATOR = pyphen.Pyphen(lang="en_US")


def split_word(word: str) -> list[str]:
    """Return orthographic syllables for a word, or [word] if no hyphenation possible."""
    cleaned = word.strip()
    if not cleaned:
        return []
    parts = [p for p in _HYPHENATOR.inserted(cleaned).split("-") if p]
    return parts or [cleaned]


def distribute_word_time(word: str, t_start: float, t_end: float) -> list[SyllableEvent]:
    """Spread a word's time interval across its syllables, weighted by char count."""
    syls = split_word(word)
    if not syls:
        return []
    if len(syls) == 1:
        return [SyllableEvent(syls[0], t_start, t_end)]

    total_chars = sum(len(s) for s in syls)
    duration = max(t_end - t_start, 0.0)
    out: list[SyllableEvent] = []
    cursor = t_start
    for s in syls:
        frac = len(s) / total_chars
        dur = duration * frac
        out.append(SyllableEvent(s, cursor, cursor + dur))
        cursor += dur
    return out
