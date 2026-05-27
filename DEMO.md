# Phase 1 Demo & Testing Guide

This guide walks through running the Phase 1 pipeline end-to-end on your local
machine to validate the proof-of-concept described in [DESIGN.md](DESIGN.md).

> **Goal:** Given an `.mp3` and a `.txt` of lyrics, produce
> `visualization.svg` (the pitch-time line graph) and `data.json` (the
> machine-readable payload the future API/UI will consume).

---

## 1. Prerequisites

| Requirement | Notes |
|---|---|
| **Python 3.10 or 3.11** | WhisperX + torchcrepe wheels are picky about Python. Avoid 3.12+ for now. |
| **ffmpeg** on PATH | Demucs and WhisperX both decode audio through ffmpeg. Verify with `ffmpeg -version`. |
| **~10 GB free disk** | Model weights: Demucs ~80 MB, Whisper-base ~140 MB, wav2vec2 aligner ~360 MB, plus CUDA wheels. |
| **GPU (recommended)** | NVIDIA GPU + CUDA 11.8/12.x makes Demucs and torchcrepe ~10× faster. CPU works for short clips (< 1 min). |

### Install ffmpeg (Windows)

```powershell
winget install Gyan.FFmpeg
# then restart the shell so PATH refreshes
```

---

## 2. Install the Pipeline

From the repository root (`Music-Visualization/`):

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch first, matching your hardware
#    GPU (CUDA 12.1):
pip install torch==2.3.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
#    CPU only:
# pip install torch==2.3.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cpu

# 3. Install the project (pulls demucs, whisperx, torchcrepe, pyphen, matplotlib)
pip install -e .
```

**Why install torch first?** Demucs/WhisperX list torch as a dep without an
index URL, so pip would pull the default CPU wheel. Installing torch explicitly
ensures you get the GPU build when you want it.

### Sanity check the install

```powershell
python -c "import torch, demucs, whisperx, torchcrepe, pyphen, matplotlib; print('OK', torch.__version__, 'cuda:', torch.cuda.is_available())"
```

You should see `OK 2.3.1 cuda: True` (or `False` on CPU).

---

## 3. Prepare Test Inputs

Drop a short audio clip (10–60 seconds is plenty) and matching lyrics into
`samples/`. The `samples/` folder is in `.gitignore`, so your inputs stay local.

```
samples/
├── twinkle.mp3      # your audio
└── twinkle.txt      # exact lyrics, plain text, one line is fine
```

### Suggested test clips (varying difficulty)

| Clip | Why |
|---|---|
| **Easy:** a cappella nursery rhyme or solo vocal | Clean vocals → strong pitch detection; validates the happy path. |
| **Medium:** pop song with prominent vocal | Real-world signal with instrumentation; stresses Demucs separation. |
| **Hard:** song with backing harmonies | Reveals f0 errors from harmonic bleed — informs Phase 2 robustness work. |

### Lyrics file format

* Plain UTF-8 text.
* Punctuation and line breaks are fine — the tokenizer extracts `[\w']+` runs.
* Must match the audio in order. Verses/choruses should appear in the order
  they're sung.

---

## 4. Run the Pipeline

```powershell
python -m pipeline.main `
    --audio samples/twinkle.mp3 `
    --lyrics samples/twinkle.txt `
    --output-dir outputs/twinkle/
```

You'll see five stages log to stderr:

```
[INFO] pipeline: Stage 1/5: vocal isolation (Demucs)
[INFO] pipeline.separate: Demucs separating 'twinkle.mp3' on cuda (model=htdemucs)
[INFO] pipeline: Stage 2/5: forced alignment (WhisperX)
[INFO] pipeline.align: WhisperX transcribing on cuda (model=base, compute=float16)
[INFO] pipeline.align: WhisperX aligning words (lang=en)
[INFO] pipeline: aligned 42 lyric words
[INFO] pipeline: Stage 3/5: syllable splitting (pyphen)
[INFO] pipeline: produced 58 syllables
[INFO] pipeline: Stage 4/5: pitch estimation (torchcrepe)
[INFO] pipeline.pitch: torchcrepe predicting f0 on cuda (hop=160, fmin=50, fmax=1500)
[INFO] pipeline: Stage 5/5: aggregate + render
[INFO] pipeline.render: Wrote SVG visualization to outputs/twinkle/visualization.svg
[INFO] pipeline.render: Wrote JSON payload to outputs/twinkle/data.json

Rendered 55 / 58 syllables
SVG:  outputs/twinkle/visualization.svg
JSON: outputs/twinkle/data.json
```

### Expected output files

```
outputs/twinkle/
├── vocals.wav             # Demucs-isolated vocal stem (~10 MB/min)
├── visualization.svg      # the downloadable graph
└── data.json              # [{syllable, t_start, t_end, midi}, ...]
```

### CLI flags

| Flag | Default | Purpose |
|---|---|---|
| `--audio` | (required) | Input mixed audio. |
| `--lyrics` | (required) | Lyric transcript. |
| `--output-dir` | `outputs/` | Output destination. |
| `--whisper-model` | `base` | `tiny` for speed, `large-v3` for accuracy. |
| `--min-confidence` | `0.5` | Drop torchcrepe frames below this periodicity. Raise to be stricter. |

---

## 5. Manual Verification (the test plan from DESIGN §5)

Open `outputs/<song>/visualization.svg` in a browser. Check:

1. **Syllable count is sensible** — roughly matches the syllable count you'd
   count by hand from the lyrics. The CLI prints `rendered / total`; a big gap
   (e.g., `12 / 58`) usually means the vocal stem was too quiet for torchcrepe
   to find pitch — try `--min-confidence 0.3` or check that Demucs separated
   cleanly by playing `vocals.wav`.
2. **Pitch contour matches the melody you know** — sing the song and trace the
   line. Direction of motion (up/down) is the easiest sanity check. Octave
   errors (notes 12 semitones off) are a known torchcrepe failure mode on
   noisy stems.
3. **Syllable labels under each dot** read in time order. If labels are
   scrambled relative to the lyrics, alignment failed — try
   `--whisper-model small` or `--whisper-model medium`.

### Cross-checks

* Play `vocals.wav` — it should sound like the lead vocal with most
  instrumentation removed.
* Inspect `data.json` — every entry should have `t_start < t_end` and a
  plausible `midi` value (typical sung range: MIDI 40–80).

---

## 6. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `torch.cuda.is_available()` is `False` but you have an NVIDIA GPU | Installed CPU wheel of torch | Reinstall torch with the CUDA index URL (see step 2). |
| `RuntimeError: ffmpeg not found` | ffmpeg not on PATH | Install ffmpeg, restart shell. |
| Whisper transcribes garbled text | Strong instrumentation in vocal stem | Try a longer Whisper model (`small`/`medium`); confirm Demucs separation by listening to `vocals.wav`. |
| Many `0/N syllables rendered` | torchcrepe found no high-confidence pitch | Lower `--min-confidence` to `0.3`, or check the vocal stem audibly. |
| Alignment is offset by several words | Lyrics file disagrees with audio order | Edit the `.txt` to match the actual sung order (including repeated choruses). |
| Demucs out-of-memory on GPU | Long song + small GPU | Use a shorter clip, or run on CPU (much slower). |
| WhisperX `load_align_model` fails for non-English | Missing wav2vec2 model for that language | Stick to English songs in Phase 1; non-English is a known DESIGN-doc risk. |

---

## 7. What "Phase 1 success" looks like

Per DESIGN §5, Phase 1 is validated when you can run the pipeline on three
reference clips (one easy, one medium, one hard) and the SVGs visibly trace
the melodies you know. Save those three SVGs — they're the artifacts that
unblock Phase 2 (wrapping this in the FastAPI service).
