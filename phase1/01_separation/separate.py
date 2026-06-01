"""Component A — isolate the lead vocal from a song.

mp3 (full mix)  ->  vocals.wav (mono, 16 kHz)

Uses `audio-separator` (actively maintained; NumPy-2 safe) instead of the archived
`demucs` package. Default model is Demucs `htdemucs_ft`; pass --model to A/B a
Roformer vocal model (often higher quality on vocals).

Output is mono 16 kHz because that is what torchcrepe (Component B) and the wav2vec2
aligner (Component C) expect downstream.

Example:
    python separate.py --in ../data/input/song.mp3 --out ../data/out/song/vocals.wav
    python separate.py --in song.mp3 --out vocals.wav --model model_bs_roformer_ep_317_sdr_12.9755.ckpt
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

TARGET_SR = 16000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Isolate the lead vocal from a song.")
    p.add_argument("--in", dest="in_path", required=True, help="Input audio (mp3/wav/...)")
    p.add_argument("--out", dest="out_path", required=True, help="Output vocal stem (.wav)")
    p.add_argument(
        "--model",
        default="htdemucs_ft.yaml",
        help="audio-separator model filename (default: htdemucs_ft.yaml). "
        "Try a Roformer model for higher vocal quality.",
    )
    return p.parse_args()


def find_vocal_stem(output_files: list[str], search_dir: Path) -> Path:
    """audio-separator names outputs like '<name>_(Vocals)_<model>.wav'. Pick that one."""
    candidates = [Path(f) for f in output_files]
    # output_files may be bare filenames; resolve against the output dir.
    resolved = [c if c.is_absolute() else (search_dir / c.name) for c in candidates]
    for path in resolved:
        if "vocal" in path.name.lower():
            return path
    raise RuntimeError(
        "No 'Vocals' stem found in separator output: "
        + ", ".join(p.name for p in resolved)
    )


def main() -> int:
    args = parse_args()
    in_path = Path(args.in_path).expanduser().resolve()
    out_path = Path(args.out_path).expanduser().resolve()
    if not in_path.exists():
        print(f"ERROR: input not found: {in_path}", file=sys.stderr)
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Imported lazily so --help works without the heavy stack installed.
    import librosa
    import soundfile as sf
    import torch
    from audio_separator.separator import Separator

    print(f"[A] CUDA available: {torch.cuda.is_available()}")
    print(f"[A] Separating with model '{args.model}' ...")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        separator = Separator(output_dir=str(tmp_dir), output_format="WAV")
        separator.load_model(model_filename=args.model)
        output_files = separator.separate(str(in_path))
        vocal_stem = find_vocal_stem(output_files, tmp_dir)
        print(f"[A] Vocal stem: {vocal_stem.name}")

        # Downmix to mono + resample to 16 kHz for the downstream components.
        y, _ = librosa.load(str(vocal_stem), sr=TARGET_SR, mono=True)
        sf.write(str(out_path), y, TARGET_SR, subtype="PCM_16")

    dur = len(y) / TARGET_SR
    print(f"[A] Wrote {out_path}  ({dur:.1f}s, mono, {TARGET_SR} Hz)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
