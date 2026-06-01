# Phase 1 — Core Processing Proof of Concept

Validate the three risky algorithms **in isolation**, then eyeball them together on a real clip:

| Step | Folder | Library | In → Out |
|---|---|---|---|
| **A. Vocal separation** | `01_separation/` | `audio-separator` | `song.mp3` → `vocals.wav` (mono 16 kHz) |
| **B. Pitch detection** | `02_pitch/` | `torchcrepe` (or `librosa.pyin`) | `vocals.wav` → `pitch.json` |
| **C. Lyric → syllable alignment** | `03_alignment/` | `WhisperX` + `pyphen` | `vocals.wav` + `lyrics.txt` → `syllables.json` |
| **Fuse + eyeball** | `sanity_plot.py` | matplotlib | `pitch.json` + `syllables.json` → `overlay.png` |

## Why three separate virtual environments?

Verified June 2026, the dependency pins **collide** if installed together:

- `audio-separator` 0.44.2 → `torch>=2.3`, `numpy>=2`
- `torchcrepe` 0.0.24 → `torch` (flexible), `librosa>=0.9.1`
- `whisperx` 3.8.6 → **`torch~=2.8.0`**, `numpy>=2.1`, Python 3.10–3.13

WhisperX's tight `torch` pin fights a shared resolver. Each component therefore gets its **own
venv** and they hand off via **files (WAV + JSON)** — which is also exactly "test them
separately." If one stack breaks, the others are unaffected.

> **Dropped Demucs on purpose.** The classic `demucs` 4.0.1 (Sep 2023) repo was archived
> 2025-01-01 and **breaks under NumPy 2.x** (`musdb` uses removed `np.float_`). `audio-separator`
> is maintained, NumPy-2-safe, and bundles Demucs *and* newer Roformer vocal models.

## Prerequisites

- **Windows + NVIDIA GPU (CUDA).** Have a recent NVIDIA driver. The `requirements.txt` files
  install CUDA `torch` wheels from the PyTorch `cu128` index. If your driver is older, change
  the index URL to match your CUDA (e.g. `cu126`) — see each `requirements.txt` header.
- **Python 3.10–3.13** on `PATH` (WhisperX caps at <3.14).
- **ffmpeg** on `PATH` (audio decode). `winget install Gyan.FFmpeg` or `choco install ffmpeg`.
- **Hugging Face**: WhisperX downloads a wav2vec2 alignment model on first run (no token needed
  for alignment; a token is only needed if you later enable diarization).
- **cuDNN gotcha:** WhisperX's `ctranslate2` CUDA backend needs matching cuDNN libraries on
  `PATH`. If you hit a `cudnn` load error, install the NVIDIA cuDNN for CUDA 12 redistributable,
  or run alignment on CPU (`--device cpu`) — alignment is light enough to tolerate CPU.

## Quick start

1. Drop a short clip with **clear lead vocals** and its lyrics into `data/input/` — **any
   filename works**; the orchestrator auto-detects the single `.mp3` and single `.txt`:
   - one `.mp3` (e.g. `Humpty-Dumpty.mp3`)
   - one `.txt` of the lyrics (plain text; one line per lyric line is ideal)
   - If you keep more than one `.mp3`/`.txt` in the folder, pick explicitly with
     `-Song <path>` / `-Lyrics <path>`.
2. From this `phase1` folder, run the orchestrator (creates venvs, installs, runs A→B→C→plot):
   ```powershell
   ./run_phase1.ps1
   ```
   The default CUDA wheels are **cu126** (matches driver ≥ 555 / CUDA 12.6). On a newer driver
   (≥ 570) you may pass `-CudaIndex https://download.pytorch.org/whl/cu128`.
3. Open `data/out/<song>/overlay.png` (e.g. `data/out/Humpty-Dumpty/overlay.png`). Syllable
   markers should sit on the melodic contour.

## Testing more songs

Each run writes to its own folder `data/out/<song-filename>/` (containing `vocals.wav`,
`pitch.json`, `syllables.json`, `overlay.png`), so songs never overwrite each other. The venvs
are built once, so **add `-SkipInstall`** to skip the ~15-min install on every later run:

```powershell
# Replace the file in data/input/ (keep exactly one .mp3 + one .txt), then:
./run_phase1.ps1 -SkipInstall

# Or keep several songs in data/input/ and pick one:
./run_phase1.ps1 -SkipInstall -Song data/input/NewSong.mp3 -Lyrics data/input/NewSong.txt
```

`-Clean` rebuilds the venvs from scratch (only needed if a venv gets corrupted).

### Run a single component (debugging)

```powershell
# A — separation  (writes the per-song stem; reuse the same folder for B and C)
& 01_separation/.venv/Scripts/python.exe 01_separation/separate.py `
    --in data/input/song.mp3 --out data/out/song/vocals.wav

# B — pitch (torchcrepe; use --method pyin for the CPU baseline)
& 02_pitch/.venv/Scripts/python.exe 02_pitch/detect_pitch.py `
    --in data/out/song/vocals.wav --out data/out/song/pitch.json --method torchcrepe

# C — alignment
& 03_alignment/.venv/Scripts/python.exe 03_alignment/align.py `
    --audio data/out/song/vocals.wav --lyrics data/input/lyrics.txt --out data/out/song/syllables.json
```

## Data contracts (the file hand-off between components)

**`pitch.json`**
```json
{
  "source": "vocals.wav",
  "method": "torchcrepe",
  "sample_rate": 16000,
  "hop_s": 0.01,
  "frames": [
    {"t": 1.00, "f0": 220.0, "semitone": 57.0, "conf": 0.92, "voiced": true}
  ]
}
```
`semitone` is MIDI-style (`69 + 12*log2(f0/440)`), so equal vertical distance = equal musical
interval — the axis the final visualization uses for "intuitive relative pitch."

**`syllables.json`**
```json
[
  {"word": "hello", "syllable": "hel", "start": 1.20, "end": 1.42, "line": 0}
]
```

## What "good" looks like

- **A**: `vocals.wav` plays back as the isolated lead voice (instruments gone).
- **B**: `f0` values sit in vocal range (~80–800 Hz); `torchcrepe` and `pyin` agree on contour shape.
- **C**: syllable count ≈ lyric syllable count; spot-check 2–3 timestamps against the audio.
- **Fused**: in `overlay.png`, syllable markers land on the pitch line at sensible times.

If C is too loose on real songs (melisma/sustained vowels), the planned fallback is **MFA**
(phone-level, conda) behind the same `syllables.json` contract — no other component changes.
