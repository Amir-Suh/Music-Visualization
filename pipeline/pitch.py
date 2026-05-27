"""Per-frame fundamental-frequency estimation via torchcrepe.

CREPE is a deep-learning f0 estimator that returns both a Hz value and a
periodicity/confidence score per frame. We filter low-confidence frames in the
aggregation step (see `pipeline.main`) to suppress unvoiced segments.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchaudio
import torchcrepe

logger = logging.getLogger(__name__)

_TARGET_SR = 16000


@dataclass
class PitchTrack:
    times: np.ndarray         # (N,) seconds
    frequencies: np.ndarray   # (N,) Hz
    confidence: np.ndarray    # (N,) in [0, 1]


def estimate_pitch(
    vocals_path: Path,
    hop_length_samples: int = 160,
    fmin: float = 50.0,
    fmax: float = 1500.0,
    model: str = "full",
) -> PitchTrack:
    """Estimate per-frame f0 over a vocal stem.

    Default hop of 160 samples at 16 kHz = 10 ms temporal resolution.
    """
    vocals_path = Path(vocals_path)
    if not vocals_path.exists():
        raise FileNotFoundError(f"Vocals file not found: {vocals_path}")

    audio, sr = torchaudio.load(str(vocals_path))
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    if sr != _TARGET_SR:
        audio = torchaudio.functional.resample(audio, sr, _TARGET_SR)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    audio = audio.to(device)

    logger.info("torchcrepe predicting f0 on %s (hop=%d, fmin=%.0f, fmax=%.0f)", device, hop_length_samples, fmin, fmax)
    pitch, periodicity = torchcrepe.predict(
        audio,
        sample_rate=_TARGET_SR,
        hop_length=hop_length_samples,
        fmin=fmin,
        fmax=fmax,
        model=model,
        decoder=torchcrepe.decode.viterbi,
        return_periodicity=True,
        device=device,
    )

    pitch_np = pitch.squeeze(0).detach().cpu().numpy()
    conf_np = periodicity.squeeze(0).detach().cpu().numpy()
    times = np.arange(len(pitch_np)) * (hop_length_samples / _TARGET_SR)
    return PitchTrack(times=times, frequencies=pitch_np, confidence=conf_np)


def hz_to_midi(hz):
    """Convert Hz to MIDI note number. A4 (440 Hz) = MIDI 69."""
    arr = np.asarray(hz, dtype=np.float64)
    safe = np.maximum(arr, 1e-6)
    return 12.0 * np.log2(safe / 440.0) + 69.0
