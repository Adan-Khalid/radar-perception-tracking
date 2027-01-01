"""Results chart: baseline against the chosen method at each stage, with 95 % intervals.

Reads reports/final/<tag>_summary.csv (scripts/summarise_final.py) and writes
reports/figures/results_<tag>.png: three panels (detection recall of moving objects, tracking
MOTA and IDF1 on all labelled objects, classification macro-F1 per track), each with the baseline
and the method used, as dots with interval bars and the value written next to each dot.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from radar_perception.plotting import INK_SECONDARY, SURFACE, use_style

REPO = Path(__file__).resolve().parents[1]
BASE, CHOSEN = "#6250d6", "#eda100"
PANELS = [
    ("Detection: moving objects found", [
        ("detection recall, moving objects", "ca", "CA-CFAR (baseline)", BASE),
        ("detection recall, moving objects", "os", "OS-CFAR", CHOSEN),
    ]),
    ("Tracking: all labelled objects", [
        ("tracking MOTA, all objects", "nearest neighbour", "MOTA, baseline", BASE),
        ("tracking MOTA, all objects", "Kalman with speed", "MOTA, Kalman", CHOSEN),
        ("tracking IDF1, all objects", "nearest neighbour", "IDF1, baseline", BASE),
        ("tracking IDF1, all objects", "Kalman with speed", "IDF1, Kalman", CHOSEN),
    ]),
    ("Class per track: macro-F1", [
        ("classification macro-F1, tracks", "speed only, depth-2 tree", "speed only", BASE),
        ("classification macro-F1, tracks", "random forest, window features", "forest", CHOSEN),
    ]),
]  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="test_day")
    ap.add_argument("--day-label", default="test day, first scoring")
    args = ap.parse_args(argv)
    rows = list(csv.DictReader(open(REPO / "reports" / "final" / f"{args.tag}_summary.csv",
                                    encoding="utf-8")))  # fmt: skip
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.4), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.6, 1]})  # fmt: skip
    for ax, (title, items) in zip(axes, PANELS, strict=True):
        labels = []
        for y, (metric, method, label, color) in enumerate(items):
            r = next(r for r in rows if r["metric"] == metric and r["method"] == method)
            v, lo, hi = float(r["value"]), float(r["ci_low"]), float(r["ci_high"])
            ax.plot([lo, hi], [y, y], color=color, lw=2.0, solid_capstyle="round")
            ax.plot(v, y, "o", color=color, ms=8, mec=SURFACE, mew=1.5)
            ax.annotate(f"{v:.2f}", (v, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8, color=INK_SECONDARY)  # fmt: skip
            labels.append(label)
        ax.set_yticks(range(len(items)), labels)
        ax.set_ylim(-0.6, len(items) - 0.4)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[1].set_xlabel(f"Value with 95 % interval ({args.day_label})")
    out = REPO / "reports" / "figures" / f"results_{args.tag}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
