"""Render the syllable-pitch contour as a downloadable SVG plus a JSON payload.

The JSON mirrors the format the frontend (Phase 3) will consume:
  [{"syllable": str, "t_start": float, "t_end": float, "midi": float}, ...]
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def render_visualization(
    syllable_events: Sequence[dict],
    output_svg: Path,
    output_json: Path | None = None,
    title: str = "Vocal Pitch Contour",
) -> None:
    """Plot the pitch-time graph and write SVG (+ optional JSON)."""
    if not syllable_events:
        raise ValueError("No syllable events to render — check alignment and pitch confidence threshold.")

    xs = [(e["t_start"] + e["t_end"]) / 2.0 for e in syllable_events]
    ys = [e["midi"] for e in syllable_events]

    fig_width = max(12.0, len(syllable_events) * 0.22)
    fig, ax = plt.subplots(figsize=(fig_width, 6))

    ax.plot(xs, ys, "-", linewidth=1.4, color="#94a3b8", zorder=1)
    ax.scatter(xs, ys, s=55, color="#2563eb", zorder=2, edgecolors="white", linewidths=1.0)

    for event, x, y in zip(syllable_events, xs, ys):
        ax.annotate(
            event["syllable"],
            (x, y),
            xytext=(0, -16),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#1e293b",
        )

    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pitch (MIDI note)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    output_svg = Path(output_svg)
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_svg, format="svg", bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote SVG visualization to %s", output_svg)

    if output_json is not None:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(list(syllable_events), indent=2))
        logger.info("Wrote JSON payload to %s", output_json)
