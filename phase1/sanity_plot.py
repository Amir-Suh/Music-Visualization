"""Fusion sanity check — overlay syllable markers on the pitch contour.

pitch.json + syllables.json  ->  overlay.png

This is the "did all three components work TOGETHER" check. Each syllable becomes a node
placed at its midpoint time and the median pitch (in semitones) of the voiced frames it
spans — i.e. a preview of the final melody graph. A glance tells you whether syllables land
on sensible notes at sensible times.

Runs in the Component B venv (it already has matplotlib). No GPU needed.

Example:
    python sanity_plot.py --pitch data/out/song/pitch.json \
                          --syllables data/out/song/syllables.json \
                          --out data/out/song/overlay.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Overlay syllables on the pitch contour.")
    p.add_argument("--pitch", required=True, help="pitch.json from Component B")
    p.add_argument("--syllables", required=True, help="syllables.json from Component C")
    p.add_argument("--out", required=True, help="Output PNG")
    return p.parse_args()


def load_contour(pitch_path: Path):
    """Return (times, semitones) with NaN at unvoiced frames so the line breaks at rests."""
    data = json.loads(pitch_path.read_text(encoding="utf-8"))
    times, semis = [], []
    for f in data["frames"]:
        times.append(f["t"])
        semis.append(f["semitone"] if (f["voiced"] and f["semitone"] is not None) else float("nan"))
    return times, semis, data.get("method", "?")


def median_semitone(frames, start: float, end: float):
    vals = [f["semitone"] for f in frames
            if f["voiced"] and f["semitone"] is not None and start <= f["t"] <= end]
    return median(vals) if vals else None


def main() -> int:
    args = parse_args()
    pitch_path = Path(args.pitch).expanduser().resolve()
    syl_path = Path(args.syllables).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pdata = json.loads(pitch_path.read_text(encoding="utf-8"))
    frames = pdata["frames"]
    times, semis, method = load_contour(pitch_path)
    syllables = json.loads(syl_path.read_text(encoding="utf-8"))

    fig, ax = plt.subplots(figsize=(max(10, len(syllables) * 0.25), 5))
    ax.plot(times, semis, color="#4c72b0", linewidth=1.0, alpha=0.7,
            label=f"pitch contour ({method})", zorder=1)

    # Place each syllable node at its midpoint time and median pitch over its span.
    node_x, node_y, labels = [], [], []
    voiced_semis = [s for s in semis if s == s]  # drop NaN
    fallback_y = median(voiced_semis) if voiced_semis else 60.0
    for syl in syllables:
        mid = (syl["start"] + syl["end"]) / 2.0
        y = median_semitone(frames, syl["start"], syl["end"])
        node_x.append(mid)
        node_y.append(y if y is not None else fallback_y)
        labels.append(syl["syllable"])

    if node_x:
        ax.plot(node_x, node_y, color="#c44e52", linewidth=1.2, zorder=2)
        ax.scatter(node_x, node_y, color="#c44e52", s=28, zorder=3, label="syllable nodes")
        for x, y, lab in zip(node_x, node_y, labels):
            ax.annotate(lab, (x, y), textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=7, color="#333333")

    ax.set_xlabel("time (s)")
    ax.set_ylabel("relative pitch (semitones, MIDI)")
    ax.set_title("Phase 1 sanity check — syllables on the vocal melody contour")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    print(f"[plot] Wrote {out_path}  ({len(syllables)} syllable nodes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
