"""Forced alignment of user-provided lyrics to audio timestamps via WhisperX.

Strategy:
  1. Run WhisperX transcription + wav2vec2 alignment on the vocal stem to get
     word-level timestamps from what Whisper *hears*.
  2. Sequence-align the heard-word stream against the user's lyric tokens using
     `difflib.SequenceMatcher`, so we trust the lyric text but inherit timing.
  3. For lyric words with no matching heard word (typical when Whisper drops or
     mishears), interpolate timing from the surrounding anchors.

This keeps the user's exact words/spelling in the output while leveraging
WhisperX's robust acoustic timing.
"""

from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher
from pathlib import Path

import torch
import whisperx

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[\w']+")
_PUNCT_STRIP = ".,!?;:\"'-()[]"


def _device_and_compute_type() -> tuple[str, str]:
    if torch.cuda.is_available():
        return "cuda", "float16"
    return "cpu", "int8"


def _extract_whisperx_words(audio_path: Path, model_name: str) -> tuple[list[dict], str]:
    """Run WhisperX and return (words, language)."""
    device, compute_type = _device_and_compute_type()
    audio = whisperx.load_audio(str(audio_path))

    logger.info("WhisperX transcribing on %s (model=%s, compute=%s)", device, model_name, compute_type)
    asr = whisperx.load_model(model_name, device, compute_type=compute_type)
    transcribed = asr.transcribe(audio, batch_size=16)
    language = transcribed.get("language", "en")

    logger.info("WhisperX aligning words (lang=%s)", language)
    align_model, metadata = whisperx.load_align_model(language_code=language, device=device)
    aligned = whisperx.align(
        transcribed["segments"],
        align_model,
        metadata,
        audio,
        device,
        return_char_alignments=False,
    )

    words: list[dict] = []
    for segment in aligned.get("segments", []):
        for w in segment.get("words", []):
            if "start" in w and "end" in w and w.get("word"):
                words.append(
                    {
                        "word": str(w["word"]),
                        "start": float(w["start"]),
                        "end": float(w["end"]),
                    }
                )
    return words, language


def _normalize(token: str) -> str:
    return token.strip(_PUNCT_STRIP).lower()


def align_lyrics(
    audio_path: Path,
    lyrics_text: str,
    model_name: str = "base",
) -> list[dict]:
    """Return a list of `{"word", "start", "end"}` for each lyric word, in order.

    `audio_path` should point to the isolated vocal stem for best results.
    """
    lyric_tokens = _WORD_RE.findall(lyrics_text)
    if not lyric_tokens:
        raise ValueError("No words found in lyrics text")

    heard, _language = _extract_whisperx_words(Path(audio_path), model_name=model_name)
    if not heard:
        raise RuntimeError("WhisperX produced no word-level alignments — check that the vocal stem has speech")

    heard_norm = [_normalize(w["word"]) for w in heard]
    lyric_norm = [w.lower() for w in lyric_tokens]

    matcher = SequenceMatcher(a=heard_norm, b=lyric_norm, autojunk=False)
    aligned: list[dict] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                heard_w = heard[i1 + offset]
                aligned.append(
                    {
                        "word": lyric_tokens[j1 + offset],
                        "start": heard_w["start"],
                        "end": heard_w["end"],
                    }
                )
        elif tag == "delete":
            # Heard words with no lyric counterpart — discard
            continue
        else:  # "replace" or "insert": lyric words to place by interpolation
            count = j2 - j1
            if count == 0:
                continue
            prev_end = aligned[-1]["end"] if aligned else (heard[i1 - 1]["end"] if i1 > 0 else 0.0)
            next_start = heard[i2]["start"] if i2 < len(heard) else (heard[-1]["end"] if heard else prev_end + count * 0.3)
            span = max(next_start - prev_end, 0.05 * count)
            for k in range(count):
                aligned.append(
                    {
                        "word": lyric_tokens[j1 + k],
                        "start": prev_end + span * k / count,
                        "end": prev_end + span * (k + 1) / count,
                    }
                )

    return aligned
