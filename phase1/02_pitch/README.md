# Component B — Pitch Detection

Estimate the lead-vocal melody (fundamental frequency over time).

`vocals.wav` → `pitch.json`

## Method

- **`torchcrepe`** (default) — the maintained PyTorch port of CREPE, the accepted SOTA
  monophonic F0 tracker. Runs on the GPU. We restrict to vocal range (~65–1100 Hz) and clean
  octave jitter with a median/mean filter + periodicity (confidence) gate.
- **`librosa.pyin`** (`--method pyin`) — classic pYIN, no extra model download. A good CPU
  **baseline** to sanity-check the contour shape.

Each frame carries Hz **and** semitones (`69 + 12*log2(f0/440)`) so the visualization can use a
semitone Y-axis (equal vertical distance = equal musical interval).

## Install (own venv)

```powershell
py -3.12 -m venv .venv
& .venv/Scripts/python.exe -m pip install --upgrade pip
& .venv/Scripts/python.exe -m pip install torch==2.8.* torchaudio==2.8.* --index-url https://download.pytorch.org/whl/cu128
& .venv/Scripts/python.exe -m pip install -r requirements.txt
```

## Run

```powershell
& .venv/Scripts/python.exe detect_pitch.py --in ../data/out/song/vocals.wav --out ../data/out/song/pitch.json
# CPU baseline for comparison:
& .venv/Scripts/python.exe detect_pitch.py --in ../data/out/song/vocals.wav --out ../data/out/song/pitch_pyin.json --method pyin
```

Useful flags: `--confidence 0.21` (voicing gate), `--model full|tiny`, `--hop-ms 10`,
`--device cuda|cpu`.

## Verify

- Voiced `f0` values fall in vocal range (~80–800 Hz for most singing).
- `torchcrepe` and `pyin` agree on the overall **contour shape** (rises/falls line up), even if
  exact values differ slightly.
- Unvoiced gaps (breaths, instrumental rests) come back as `voiced: false`.
