"""End-to-end Phase 1 pipeline CLI.

Pipeline stages:
    1. isolate_vocals      — Demucs htdemucs → vocals.wav
    2. align_lyrics        — WhisperX word timings, mapped onto user lyrics
    3. distribute_word_time — pyphen syllabification per word
    4. estimate_pitch      — torchcrepe f0 per frame
    5. aggregate + render  — median MIDI per syllable, SVG + JSON output

Example:
    python -m pipeline.main --audio samples/song.mp3 --lyrics samples/song.txt \\
        --output-dir outputs/song/
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import numpy as np

from .align import align_lyrics
from .pitch import PitchTrack, estimate_pitch, hz_to_midi
from .render import render_visualization
from .separate import isolate_vocals
from .syllables import SyllableEvent, distribute_word_time

logger = logging.getLogger("pipeline")


def aggregate_syllable_pitch(
    syllable_events: Iterable[SyllableEvent],
    pitch_track: PitchTrack,
    min_confidence: float = 0.5,
) -> list[dict]:
    """For each syllable, take the median MIDI pitch over high-confidence frames.

    Syllables with no qualifying frames (e.g., unvoiced consonants only) are dropped.
    """
    times = pitch_track.times
    midi_all = hz_to_midi(pitch_track.frequencies)
    conf = pitch_track.confidence

    rendered: list[dict] = []
    for event in syllable_events:
        mask = (times >= event.t_start) & (times < event.t_end) & (conf >= min_confidence)
        if not mask.any():
            continue
        median_midi = float(np.median(midi_all[mask]))
        rendered.append(
            {
                "syllable": event.syllable,
                "t_start": event.t_start,
                "t_end": event.t_end,
                "midi": median_midi,
            }
        )
    return rendered


def run(
    audio_path: Path,
    lyrics_path: Path,
    output_dir: Path,
    whisper_model: str = "base",
    min_confidence: float = 0.5,
) -> dict:
    audio_path = Path(audio_path)
    lyrics_path = Path(lyrics_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vocals_path = output_dir / "vocals.wav"
    svg_path = output_dir / "visualization.svg"
    json_path = output_dir / "data.json"

    logger.info("Stage 1/5: vocal isolation (Demucs)")
    isolate_vocals(audio_path, vocals_path)

    logger.info("Stage 2/5: forced alignment (WhisperX)")
    lyrics_text = lyrics_path.read_text(encoding="utf-8")
    word_alignments = align_lyrics(vocals_path, lyrics_text, model_name=whisper_model)
    logger.info("aligned %d lyric words", len(word_alignments))

    logger.info("Stage 3/5: syllable splitting (pyphen)")
    syllable_events: list[SyllableEvent] = []
    for w in word_alignments:
        syllable_events.extend(distribute_word_time(w["word"], w["start"], w["end"]))
    logger.info("produced %d syllables", len(syllable_events))

    logger.info("Stage 4/5: pitch estimation (torchcrepe)")
    pitch_track = estimate_pitch(vocals_path)

    logger.info("Stage 5/5: aggregate + render")
    rendered = aggregate_syllable_pitch(syllable_events, pitch_track, min_confidence=min_confidence)
    render_visualization(rendered, svg_path, json_path, title=audio_path.stem)

    logger.info("done — wrote %s and %s", svg_path, json_path)
    return {
        "svg": svg_path,
        "json": json_path,
        "vocals": vocals_path,
        "syllables_rendered": len(rendered),
        "syllables_total": len(syllable_events),
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Phase 1 pitch-contour visualizer pipeline")
    parser.add_argument("--audio", type=Path, required=True, help="Input .mp3 audio file")
    parser.add_argument("--lyrics", type=Path, required=True, help="Input .txt lyric transcript")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Where to write vocals.wav, visualization.svg, data.json")
    parser.add_argument(
        "--whisper-model",
        default="base",
        help="Whisper model size: tiny | base | small | medium | large-v3 (larger = slower + better)",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="Drop pitch frames with periodicity below this threshold (0–1)",
    )
    args = parser.parse_args()

    result = run(
        audio_path=args.audio,
        lyrics_path=args.lyrics,
        output_dir=args.output_dir,
        whisper_model=args.whisper_model,
        min_confidence=args.min_confidence,
    )

    print(f"\nRendered {result['syllables_rendered']} / {result['syllables_total']} syllables")
    print(f"SVG:  {result['svg']}")
    print(f"JSON: {result['json']}")


if __name__ == "__main__":
    main()
