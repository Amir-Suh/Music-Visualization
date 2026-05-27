"""Vocal isolation via Demucs (htdemucs).

Wraps Meta's Demucs source-separation model to extract the `vocals` stem from a
mixed audio file. GPU is used automatically when available; CPU is a slow but
working fallback for short clips.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from demucs.api import Separator, save_audio

logger = logging.getLogger(__name__)


def isolate_vocals(
    audio_path: Path,
    output_path: Path,
    model_name: str = "htdemucs",
) -> Path:
    """Run Demucs and write the isolated vocal stem to `output_path`.

    Returns the resolved output path.
    """
    audio_path = Path(audio_path)
    output_path = Path(output_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Demucs separating '%s' on %s (model=%s)", audio_path.name, device, model_name)

    separator = Separator(model=model_name, device=device)
    _origin, separated = separator.separate_audio_file(str(audio_path))

    if "vocals" not in separated:
        raise RuntimeError(
            f"Demucs model '{model_name}' did not produce a 'vocals' stem; got {list(separated)}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_audio(separated["vocals"], str(output_path), samplerate=separator.samplerate)
    logger.info("Wrote vocal stem to %s", output_path)
    return output_path
