"""Shared plotting choices: style file, class colours and markers, map colour scale.

Class colours are the first three slots of a colour-blind-checked palette; each class also
has its own marker shape and a text label, so colour never carries identity alone. Radar maps
use a single neutral ink ramp (light = weak, dark = strong) so class markers stand out on top.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

STYLE = Path(__file__).resolve().parents[2] / "assets" / "style.mplstyle"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"

CLASS_STYLE = {
    "pedestrian": {"color": "#2a78d6", "marker": "o"},
    "cyclist": {"color": "#eb6834", "marker": "^"},
    "car": {"color": "#1baf7a", "marker": "s"},
}
OTHER_STYLE = {"color": INK_SECONDARY, "marker": "D"}

MAP_CMAP = LinearSegmentedColormap.from_list(
    "radar_ink", ["#fcfcfb", "#c3c2b7", "#898781", "#52514e", "#0b0b0b"]
)


def use_style() -> None:
    plt.style.use(STYLE)


def class_style(name: str) -> dict:
    return CLASS_STYLE.get(name, OTHER_STYLE)
