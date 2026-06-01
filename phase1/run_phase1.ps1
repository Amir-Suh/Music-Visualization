<#
    run_phase1.ps1 — end-to-end Phase 1 orchestrator.

    Creates three isolated venvs (one per component), installs their pinned,
    NumPy-2-safe dependencies (CUDA torch first), then runs:

        A) separation -> vocals.wav
        B) pitch       -> pitch.json
        C) alignment   -> syllables.json
        +) sanity plot -> overlay.png

    Inputs are auto-detected from data/input/ (the single .mp3 and single .txt).
    Use -Song / -Lyrics to choose explicitly when more than one file is present.

    Usage:
        ./run_phase1.ps1                  # full setup + run (CUDA cu126 by default)
        ./run_phase1.ps1 -Clean           # delete + rebuild the venvs, then run
        ./run_phase1.ps1 -SkipInstall     # re-run pipeline only (venvs already built)
        ./run_phase1.ps1 -CudaIndex https://download.pytorch.org/whl/cu128   # newer driver (>=570)
        ./run_phase1.ps1 -Song data/input/MySong.mp3 -Lyrics data/input/MySong.txt
        ./run_phase1.ps1 -CpuOnly         # install CPU torch (no GPU)
#>
param(
    [string]$CudaIndex = "https://download.pytorch.org/whl/cu126",
    [string]$Song,
    [string]$Lyrics,
    [switch]$CpuOnly,
    [switch]$SkipInstall,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

function Get-BasePython {
    # WhisperX caps at <3.14; prefer 3.12, then any 3.x.
    foreach ($cand in @(@('py', '-3.12'), @('py', '-3.11'), @('py', '-3.10'), @('py', '-3'), @('python'))) {
        try {
            & $cand[0] @($cand[1..($cand.Count - 1)]) --version 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { return $cand }
        } catch { }
    }
    throw "No suitable Python (3.10-3.13) found on PATH."
}

function Invoke-Checked {
    # NB: do NOT name the array param $Args — it collides with the automatic $args
    # variable and the passed values are silently dropped (turns `py -m venv x` into
    # bare `py`, which opens an interactive REPL and hangs).
    param([string]$Exe, [string[]]$ArgList, [string]$What)
    Write-Host ">> $What" -ForegroundColor Cyan
    & $Exe @ArgList
    if ($LASTEXITCODE -ne 0) { throw "FAILED ($LASTEXITCODE): $What" }
}

$base = Get-BasePython
Write-Host "Base Python: $($base -join ' ')" -ForegroundColor DarkGray

function Setup-Component {
    # Side-effect only. Do NOT capture this with `$x = Setup-Component ...`: a PowerShell
    # function returns its whole success-output stream, so capturing it would fold all the
    # pip stdout into $x and corrupt the python.exe path. Callers compute the path themselves.
    param([string]$Dir)
    $venv = Join-Path $Dir ".venv"
    $py = Join-Path $venv "Scripts\python.exe"
    if ($Clean -and (Test-Path $venv)) {
        Write-Host ">> removing existing venv in $Dir (-Clean)" -ForegroundColor Yellow
        Remove-Item $venv -Recurse -Force
    }
    if (-not (Test-Path $py)) {
        Invoke-Checked $base[0] (@($base[1..($base.Count - 1)]) + @('-m', 'venv', $venv)) "create venv in $Dir"
    }
    if (-not $SkipInstall) {
        Invoke-Checked $py @('-m', 'pip', 'install', '--upgrade', 'pip') "upgrade pip ($Dir)"
        # Install torch + torchaudio + torchVISION together and pinned, from the same index.
        # Otherwise the later `-r requirements.txt` step pulls the latest torchvision, which
        # drags in a newer CPU-only torch and silently replaces the CUDA build.
        # (torch 2.8 <-> torchaudio 2.8 <-> torchvision 0.23 — the trio whisperx also pins.)
        $torchPkgs = @('torch==2.8.*', 'torchaudio==2.8.*', 'torchvision==0.23.*')
        if ($CpuOnly) {
            Invoke-Checked $py (@('-m', 'pip', 'install') + $torchPkgs) "install CPU torch ($Dir)"
        } else {
            Invoke-Checked $py (@('-m', 'pip', 'install') + $torchPkgs + @('--index-url', $CudaIndex)) "install CUDA torch ($Dir)"
        }
        Invoke-Checked $py @('-m', 'pip', 'install', '-r', (Join-Path $Dir 'requirements.txt')) "install requirements ($Dir)"
    }
}

# --- inputs (auto-detected; any filename works) ---------------------------
$inputDir = Join-Path $root "data\input"

function Resolve-SingleInput {
    param([string]$Explicit, [string]$Pattern, [string]$Label)
    if ($Explicit) {
        if (-not (Test-Path -LiteralPath $Explicit)) { throw "Missing -$Label input: $Explicit" }
        return (Resolve-Path -LiteralPath $Explicit).Path
    }
    $found = @(Get-ChildItem -LiteralPath $inputDir -Filter $Pattern -File)
    if ($found.Count -eq 0) {
        throw "No $Pattern found in ${inputDir} - drop your file there (or pass -$Label <path>)."
    }
    if ($found.Count -gt 1) {
        throw ("Multiple $Pattern files in ${inputDir}: " + ($found.Name -join ', ') +
               " - pick one with -$Label <path>.")
    }
    return $found[0].FullName
}

$song   = Resolve-SingleInput $Song   "*.mp3" "Song"
$lyrics = Resolve-SingleInput $Lyrics "*.txt" "Lyrics"

# Per-song output folder so runs don't overwrite each other.
$slug   = [System.IO.Path]::GetFileNameWithoutExtension($song)
$outDir = Join-Path $root "data\out\$slug"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

Write-Host "Input song:   $song"   -ForegroundColor DarkGray
Write-Host "Input lyrics: $lyrics" -ForegroundColor DarkGray
Write-Host "Output dir:   $outDir" -ForegroundColor DarkGray

# --- setup ----------------------------------------------------------------
# Call as bare statements (NOT `$x = ...`) so the pip output streams to the console
# instead of being captured into the variable (see note in Setup-Component).
Setup-Component (Join-Path $root "01_separation")
Setup-Component (Join-Path $root "02_pitch")
Setup-Component (Join-Path $root "03_alignment")

$pyA = Join-Path $root "01_separation\.venv\Scripts\python.exe"
$pyB = Join-Path $root "02_pitch\.venv\Scripts\python.exe"
$pyC = Join-Path $root "03_alignment\.venv\Scripts\python.exe"

# --- pipeline -------------------------------------------------------------
$vocals  = Join-Path $outDir "vocals.wav"
$pitch   = Join-Path $outDir "pitch.json"
$syl     = Join-Path $outDir "syllables.json"
$overlay = Join-Path $outDir "overlay.png"

Invoke-Checked $pyA @((Join-Path $root "01_separation\separate.py"), '--in', $song, '--out', $vocals) "A: separate vocals"
Invoke-Checked $pyB @((Join-Path $root "02_pitch\detect_pitch.py"), '--in', $vocals, '--out', $pitch) "B: detect pitch"
Invoke-Checked $pyC @((Join-Path $root "03_alignment\align.py"), '--audio', $vocals, '--lyrics', $lyrics, '--out', $syl) "C: align syllables"
Invoke-Checked $pyB @((Join-Path $root "sanity_plot.py"), '--pitch', $pitch, '--syllables', $syl, '--out', $overlay) "Fuse: sanity plot"

Write-Host ""
Write-Host "Done. Open $overlay" -ForegroundColor Green
