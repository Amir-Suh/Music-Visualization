"""Component C — align the provided lyrics to the vocal stem, down to syllables.

vocals.wav + lyrics.txt  ->  syllables.json

We FORCE-ALIGN the user-provided lyrics (we do NOT transcribe): WhisperX's wav2vec2
alignment model maps the known words to their audible boundaries on the isolated vocal
stem. Then each word is split into syllables with `pyphen`, and the word's time span is
distributed across its syllables (weighted by syllable length).

Why the vocal stem and not the mix? Forced aligners are built for speech; singing
(melisma, sustained vowels) trips them up. Aligning on the isolated voice is the single
biggest accuracy win available without a singing-specific model.

syllables.json schema:
    [{"word": "hello", "syllable": "hel", "start": 1.20, "end": 1.42, "line": 0}, ...]

Example:
    python align.py --audio ../data/out/song/vocals.wav --lyrics ../data/input/lyrics.txt \
                    --out ../data/out/song/syllables.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)  # letters only (drop punctuation/digits)

# Apostrophes are removed BEFORE tokenizing so contractions and possessives stay a single
# word ("couldn't" -> "couldnt", "king's" -> "kings") instead of splitting on the apostrophe.
# Covers straight ', curly ’, modifier letters, and backtick.
_APOSTROPHE_TABLE = {ord(c): None for c in "'’ʼʻ`"}


def strip_apostrophes(text: str) -> str:
    return text.translate(_APOSTROPHE_TABLE)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Force-align lyrics to a vocal stem, to syllables.")
    p.add_argument("--audio", required=True, help="Vocal stem (.wav, mono 16 kHz)")
    p.add_argument("--lyrics", required=True, help="Lyrics transcript (.txt)")
    p.add_argument("--out", required=True, help="Output syllables.json")
    p.add_argument("--language", default="en", help="Language code for the align model (default en)")
    p.add_argument("--device", default=None, help="torch device (default: cuda if available)")
    return p.parse_args()


def read_lyric_words(lyrics_path: Path) -> tuple[list[str], list[int]]:
    """Flatten lyrics to a word list plus the source line index for each word."""
    words: list[str] = []
    line_of_word: list[int] = []
    for line_idx, raw_line in enumerate(lyrics_path.read_text(encoding="utf-8").splitlines()):
        for tok in WORD_RE.findall(strip_apostrophes(raw_line)):
            words.append(tok)
            line_of_word.append(line_idx)
    return words, line_of_word


def syllabify(word: str, dic) -> list[str]:
    """Split a word into syllables via pyphen; fall back to the whole word."""
    core = WORD_RE.findall(strip_apostrophes(word))
    text = core[0] if core else word
    parts = dic.inserted(text).split("-")
    parts = [p for p in parts if p]
    return parts if parts else [text]


def split_word_time(start: float, end: float, syllables: list[str]) -> list[tuple[float, float]]:
    """Distribute [start, end] across syllables, weighted by character length."""
    weights = [max(1, len(s)) for s in syllables]
    total = sum(weights)
    spans, t = [], start
    span = max(0.0, end - start)
    for w in weights:
        seg = span * (w / total)
        spans.append((round(t, 3), round(t + seg, 3)))
        t += seg
    return spans


def main() -> int:
    args = parse_args()
    audio_path = Path(args.audio).expanduser().resolve()
    lyrics_path = Path(args.lyrics).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    for label, pth in (("audio", audio_path), ("lyrics", lyrics_path)):
        if not pth.exists():
            print(f"ERROR: {label} not found: {pth}", file=sys.stderr)
            return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)

    words, line_of_word = read_lyric_words(lyrics_path)
    if not words:
        print("ERROR: no words found in lyrics file", file=sys.stderr)
        return 2

    import pyphen
    import torch
    import whisperx

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[C] WhisperX align on {device}; {len(words)} lyric words")

    audio = whisperx.load_audio(str(audio_path))
    duration = len(audio) / 16000.0

    # One segment carrying ALL provided words spanning the whole clip -> forced alignment.
    segments = [{"start": 0.0, "end": duration, "text": " ".join(words)}]
    model_a, metadata = whisperx.load_align_model(language_code=args.language, device=device)
    result = whisperx.align(segments, model_a, metadata, audio, device,
                            return_char_alignments=False)

    aligned_words = [w for seg in result["segments"] for w in seg.get("words", [])]

    dic = pyphen.Pyphen(lang="en_US")
    syllables_out: list[dict] = []
    skipped = 0
    for idx, w in enumerate(aligned_words):
        start, end = w.get("start"), w.get("end")
        token = w.get("word", "").strip()
        if start is None or end is None or end <= start or not token:
            skipped += 1
            continue
        line = line_of_word[idx] if idx < len(line_of_word) else line_of_word[-1]
        sylls = syllabify(token, dic)
        clean = WORD_RE.findall(strip_apostrophes(token))
        word_clean = clean[0] if clean else token
        for syl, (s, e) in zip(sylls, split_word_time(start, end, sylls)):
            syllables_out.append({
                "word": word_clean,
                "syllable": syl,
                "start": s,
                "end": e,
                "line": line,
            })

    out_path.write_text(json.dumps(syllables_out, indent=2), encoding="utf-8")
    print(f"[C] Wrote {out_path}  ({len(syllables_out)} syllables from "
          f"{len(aligned_words) - skipped}/{len(aligned_words)} aligned words; "
          f"{skipped} unaligned)")
    if skipped > len(aligned_words) * 0.3:
        print("[C] WARNING: many words failed to align — common on singing. "
              "Consider the MFA fallback (see ../README.md).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
