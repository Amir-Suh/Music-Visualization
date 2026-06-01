# Component C — Lyric → Syllable Alignment

Align the **provided lyrics** to the vocal stem and break them into timed syllables.

`vocals.wav` + `lyrics.txt` → `syllables.json`

## Approach

- **Forced alignment, not transcription.** The user gives us the exact lyrics, so we force-align
  them — we never trust ASR to read singing. WhisperX's wav2vec2 stage maps the known words to
  their audible boundaries.
- **On the isolated vocal stem.** Forced aligners are built for *speech*; singing (melisma,
  sustained vowels) trips them up. Aligning on the separated voice is the biggest accuracy win
  available without a singing-specific model.
- **Syllables via `pyphen`.** Each aligned word is split into syllables, and the word's
  `(start, end)` is distributed across them (weighted by syllable length).

## Install (own venv)

```powershell
py -3.12 -m venv .venv
& .venv/Scripts/python.exe -m pip install --upgrade pip
& .venv/Scripts/python.exe -m pip install torch==2.8.* torchaudio==2.8.* --index-url https://download.pytorch.org/whl/cu128
& .venv/Scripts/python.exe -m pip install -r requirements.txt
```

**cuDNN gotcha:** WhisperX's `ctranslate2` CUDA backend needs matching cuDNN on `PATH`. If you
hit a `cudnn` load error, install NVIDIA cuDNN for CUDA 12, or run with `--device cpu`
(alignment is light enough for CPU).

## Run

```powershell
& .venv/Scripts/python.exe align.py --audio ../data/out/song/vocals.wav --lyrics ../data/input/lyrics.txt --out ../data/out/song/syllables.json
```

Flags: `--language en`, `--device cuda|cpu`.

## Verify

- Total syllable count ≈ the syllable count of your lyrics.
- Spot-check 2–3 timestamps against the audio — the word should be sounding at that time.
- The script warns if >30% of words fail to align (common on heavily sung passages).

## Fallback (if singing alignment is too loose)

Swap WhisperX for **Montreal Forced Aligner** (MFA, conda) — phone-level GMM-HMM alignment is
more accurate on singing, and phones group cleanly into syllables. It writes the **same**
`syllables.json` contract, so Components A, B and the plot are unaffected.
