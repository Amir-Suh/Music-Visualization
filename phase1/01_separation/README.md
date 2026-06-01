# Component A — Vocal Separation

Isolate the **lead vocal** from a full mix.

`song.mp3` → `vocals.wav` (mono, 16 kHz)

## Why `audio-separator` (not `demucs`)

The classic `demucs` package (4.0.1, Sept 2023) had its repo **archived 2025-01-01** and
**breaks under NumPy 2.x** (its `musdb` dep uses the removed `np.float_`). `audio-separator`
0.44.2 is **actively maintained**, installs on `numpy>=2 / torch>=2.3`, and exposes **both**
Demucs models **and** newer **Roformer** vocal models — a maintained dependency *and* better
quality behind one API.

## Install (own venv)

```powershell
py -3.12 -m venv .venv
& .venv/Scripts/python.exe -m pip install --upgrade pip
# CUDA torch first, then the rest (see requirements.txt header for non-CUDA / other CUDA):
& .venv/Scripts/python.exe -m pip install torch==2.8.* torchaudio==2.8.* --index-url https://download.pytorch.org/whl/cu128
& .venv/Scripts/python.exe -m pip install -r requirements.txt
```

## Run

```powershell
& .venv/Scripts/python.exe separate.py --in ../data/input/song.mp3 --out ../data/out/song/vocals.wav
```

- Default model: `htdemucs_ft.yaml`.
- A/B a Roformer model: `--model model_bs_roformer_ep_317_sdr_12.9755.ckpt`
  (audio-separator downloads model weights on first use).

## Verify

- `../data/stems/vocals.wav` exists and **plays back as the isolated lead voice** (instruments
  gone, no obvious harmony bleed).
- It is mono, 16 kHz — the format Components B and C expect.
