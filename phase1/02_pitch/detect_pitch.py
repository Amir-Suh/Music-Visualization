"""Component B — estimate the lead-vocal melody (fundamental frequency over time).

vocals.wav (mono 16 kHz)  ->  pitch.json

Default method is `torchcrepe` (CREPE, GPU). `--method pyin` runs librosa's pYIN as a
no-extra-model CPU baseline so you can A/B the contour shape.

Output frames carry both Hz and **semitones** (MIDI-style), because the visualization places
syllable nodes on a semitone axis where equal vertical distance = equal musical interval.

pitch.json schema:
    {
      "source": "vocals.wav", "method": "torchcrepe",
      "sample_rate": 16000, "hop_s": 0.01,
      "frames": [{"t": 1.00, "f0": 220.0, "semitone": 57.0, "conf": 0.92, "voiced": true}, ...]
    }
Unvoiced frames have f0=null, semitone=null, voiced=false.

Example:
    python detect_pitch.py --in ../data/out/song/vocals.wav --out ../data/out/song/pitch.json
    python detect_pitch.py --in ../data/out/song/vocals.wav --out ../data/out/song/pitch.json --method pyin
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

TARGET_SR = 16000
FMIN = 65.0     # ~C2, low male vocal
FMAX = 1100.0   # ~C6+, high female vocal / falsetto


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Estimate vocal melody (F0 over time).")
    p.add_argument("--in", dest="in_path", required=True, help="Vocal stem (.wav, mono 16 kHz)")
    p.add_argument("--out", dest="out_path", required=True, help="Output pitch.json")
    p.add_argument("--method", choices=["torchcrepe", "pyin"], default="torchcrepe")
    p.add_argument("--hop-ms", type=float, default=10.0, help="Frame hop in ms (default 10)")
    p.add_argument("--confidence", type=float, default=0.21,
                   help="torchcrepe periodicity threshold below which a frame is unvoiced")
    p.add_argument("--model", choices=["full", "tiny"], default="full",
                   help="torchcrepe model size")
    p.add_argument("--device", default=None, help="torch device (default: cuda if available)")
    return p.parse_args()


def hz_to_semitone(f0: float) -> float:
    """MIDI-style: 69 + 12*log2(f0/440). A4 (440 Hz) -> 69."""
    return 69.0 + 12.0 * math.log2(f0 / 440.0)


def run_torchcrepe(y, hop_length, threshold, model, device):
    import torch
    import torchcrepe

    audio = torch.tensor(y, dtype=torch.float32).unsqueeze(0)  # (1, samples)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[B] torchcrepe on {device} (model={model})")

    pitch, periodicity = torchcrepe.predict(
        audio, TARGET_SR, hop_length=hop_length,
        fmin=FMIN, fmax=FMAX, model=model,
        batch_size=2048, device=device, return_periodicity=True,
    )
    # Clean octave jitter: median-filter periodicity, mean-filter pitch (standard recipe).
    win = 3
    periodicity = torchcrepe.filter.median(periodicity, win)
    pitch = torchcrepe.filter.mean(pitch, win)

    f0 = pitch.squeeze(0).cpu().numpy()
    conf = periodicity.squeeze(0).cpu().numpy()
    voiced = conf >= threshold
    return f0, conf, voiced


def run_pyin(y, hop_length):
    import numpy as np
    import librosa

    print("[B] librosa.pyin (CPU baseline)")
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=FMIN, fmax=FMAX, sr=TARGET_SR, hop_length=hop_length,
    )
    f0 = np.nan_to_num(f0, nan=0.0)
    voiced = voiced_flag.astype(bool)
    conf = voiced_prob
    return f0, conf, voiced


def main() -> int:
    args = parse_args()
    in_path = Path(args.in_path).expanduser().resolve()
    out_path = Path(args.out_path).expanduser().resolve()
    if not in_path.exists():
        print(f"ERROR: input not found: {in_path}", file=sys.stderr)
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import librosa  # noqa: F401  (also used for load)

    y, _ = librosa.load(str(in_path), sr=TARGET_SR, mono=True)
    hop_length = max(1, round(TARGET_SR * args.hop_ms / 1000.0))  # 160 @ 10 ms / 16 kHz

    if args.method == "torchcrepe":
        f0, conf, voiced = run_torchcrepe(
            y, hop_length, args.confidence, args.model, args.device)
    else:
        f0, conf, voiced = run_pyin(y, hop_length)

    hop_s = hop_length / TARGET_SR
    frames = []
    for i in range(len(f0)):
        is_voiced = bool(voiced[i]) and float(f0[i]) > 0.0
        hz = float(f0[i]) if is_voiced else None
        frames.append({
            "t": round(i * hop_s, 4),
            "f0": round(hz, 3) if hz else None,
            "semitone": round(hz_to_semitone(hz), 3) if hz else None,
            "conf": round(float(conf[i]), 4),
            "voiced": is_voiced,
        })

    out = {
        "source": in_path.name,
        "method": args.method,
        "sample_rate": TARGET_SR,
        "hop_s": round(hop_s, 5),
        "frames": frames,
    }
    out_path.write_text(json.dumps(out), encoding="utf-8")

    n_voiced = sum(f["voiced"] for f in frames)
    print(f"[B] Wrote {out_path}  ({len(frames)} frames, {n_voiced} voiced)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
