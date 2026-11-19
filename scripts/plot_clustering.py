"""Clustering figures.

1. reports/figures/clustering_tradeoff.png (from reports/clustering/<tag>/grid.csv, min_samples 2):
   (a) split rate against merge rate as eps grows, (b) recall of moving objects against
   precision, for plain DBSCAN and speed-aware DBSCAN (weight 0.5 m per m/s).
2. reports/figures/clusters_<sequence>_<frame>.png: one frame's moving points, the clusters of
   the chosen setting (configs/pipeline.yaml, clustering) and the labelled objects.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Circle

from radar_perception.cluster import ClusterConfig, cluster_frame, summarise_clusters
from radar_perception.cube import ProcessingConfig
from radar_perception.labels import group_by_frame, range_rates, read_sequence_labels
from radar_perception.plotting import (
    INK,
    INK_MUTED,
    INK_SECONDARY,
    SURFACE,
    class_style,
    use_style,
)
from radar_perception.radar_config import RadarConfig

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
CACHE = REPO / "data" / "cache"
FIGS = REPO / "reports" / "figures"
SERIES = {
    "plain": {"color": "#6250d6", "marker": "o", "weight": "0.0", "label": "plain (x, y)"},
    "speed-aware": {"color": "#eda100", "marker": "s", "weight": "0.5",
                    "label": "speed-aware (x, y, 0.5 m per m/s)"},
}  # fmt: skip


def plot_tradeoff(tag: str) -> None:
    rows = list(
        csv.DictReader(open(REPO / "reports/clustering" / tag / "grid.csv", encoding="utf-8"))
    )
    use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")
    for name, st in SERIES.items():
        g = [r for r in rows if r["distance"] == name and r["min_samples"] == "2"
             and float(r["speed_weight_m_per_m_per_s"]) == float(st["weight"])]  # fmt: skip
        g.sort(key=lambda r: float(r["eps_m"]))
        kw = dict(color=st["color"], marker=st["marker"], ms=6, mec=SURFACE, mew=1.0, lw=2.0)
        ax1.plot([float(r["merge_rate"]) for r in g], [float(r["split_rate"]) for r in g],
                 label=st["label"], **kw)  # fmt: skip
        ax2.plot([float(r["precision"]) for r in g], [float(r["recall_moving"]) for r in g], **kw)
        if name == "plain":
            for r in g:
                xy = (float(r["merge_rate"]), float(r["split_rate"]))
                ax1.annotate(
                    f"eps {float(r['eps_m']):g} m",
                    xy,
                    xytext=(6, 2),
                    textcoords="offset points",
                    fontsize=7.5,
                    color=INK_SECONDARY,
                )
    ax1.set_xlabel("Merge rate (labelled objects swallowed by a neighbour)")
    ax1.set_ylabel("Split rate (extra clusters per object)")
    ax1.set_title("(a) Larger eps: fewer splits, more merges")
    ax1.legend(loc="upper right", fontsize=7.5)
    ax2.set_xlabel("Precision (clusters matched to a label)")
    ax2.set_ylabel("Recall of moving objects")
    ax2.set_title("(b) Speed adds little on these scenes")
    out = FIGS / "clustering_tradeoff.png"
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}")


def plot_frame(seq: str, frame: int | None) -> None:
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    with open(REPO / "configs" / "pipeline.yaml", encoding="utf-8") as f:
        cc = ClusterConfig.from_dict(yaml.safe_load(f)["clustering"])
    pts = dict(np.load(CACHE / f"points_{seq}_os.npz"))
    _, objects = read_sequence_labels(RAW / seq / "text_labels")
    by_frame = group_by_frame(objects)
    rates = range_rates(objects, 1.0 / cfg.frame_period_s)
    if frame is None:  # the frame with the most moving labelled objects

        def n_moving(k):
            return sum(abs(rates.get((o.uid, o.frame), 0.0)) >= 0.5
                       for o in by_frame.get(int(k) + pc.label_frame_offset, []))  # fmt: skip

        frame = int(max(np.unique(pts["frame"]), key=n_moving))
    sel = pts["frame"] == frame
    p = {k: v[sel] for k, v in pts.items() if v.shape == pts["frame"].shape}
    idx, labels = cluster_frame(p, cc, cfg.max_speed_m_per_s)
    clusters = summarise_clusters(p, idx, labels, cfg.max_speed_m_per_s)

    use_style()
    fig, ax = plt.subplots(figsize=(5.6, 4.6), layout="constrained")
    still = np.abs(p["speed_m_per_s"]) < cc.min_speed_m_per_s
    ax.plot(p["x_m"][still], p["y_m"][still], ".", ms=3, color="#c3c2b7", label="still points")
    ax.plot(p["x_m"][~still], p["y_m"][~still], "o", ms=4, color=INK_MUTED, mec="none",
            label="moving points")  # fmt: skip
    for c in clusters:
        ax.add_patch(Circle((c["x_m"], c["y_m"]), max(c["extent_m"], 0.3), fill=False,
                            ec=INK, lw=1.0))  # fmt: skip
        ax.plot(c["x_m"], c["y_m"], "+", ms=8, color=INK, mew=1.4)
    for o in by_frame.get(frame + pc.label_frame_offset, []):
        st = class_style(o.class_name)
        ax.plot(o.x, o.y, st["marker"], color=st["color"], ms=10, mfc="none", mew=1.6)
        ax.annotate(o.class_name, (o.x, o.y), xytext=(9, -3), textcoords="offset points",
                    fontsize=7.5, color=INK_SECONDARY,
                    bbox={"boxstyle": "round,pad=0.15", "fc": SURFACE, "ec": "none",
                          "alpha": 0.9})  # fmt: skip
    ax.plot([], [], "+", color=INK, ms=8, mew=1.4, label=f"{len(clusters)} clusters (centre, size)")
    ax.set_aspect("equal")
    ax.set_xlim(-14, 14)
    ax.set_ylim(0, 26)
    ax.set_xlabel("x (m), lateral")
    ax.set_ylabel("y (m), forward")
    ax.set_title(f"Clusters of moving points, frame {frame}, {seq}")
    ax.legend(loc="upper left", fontsize=7.5)
    out = FIGS / f"clusters_{seq}_{frame}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", default="2019_04_30_mlms000")
    ap.add_argument("--frame", type=int, default=None)
    ap.add_argument("--tag", default="dev_2seq")
    args = ap.parse_args(argv)
    plot_tradeoff(args.tag)
    plot_frame(args.sequence, args.frame)
    return 0


if __name__ == "__main__":
    sys.exit(main())
