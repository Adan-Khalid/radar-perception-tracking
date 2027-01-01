"""Tracks against labelled paths for one sequence, two baselines next to the Kalman tracker.

Each labelled object's path is drawn in its class colour; each reported track is a thin ink line.
The panel titles count how many track IDs each tracker used: a tracker that keeps identities
uses few. The label IDs are not a target: the labels often give one road user several IDs.

Output: reports/figures/tracks_<sequence>.png
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from radar_perception.cluster import ClusterConfig, cluster_frame, summarise_clusters
from radar_perception.controls import ManagedNearestNeighbourTracker
from radar_perception.labels import MAIN_CLASSES, read_sequence_labels
from radar_perception.plotting import INK, class_style, use_style
from radar_perception.radar_config import RadarConfig
from radar_perception.tracker import NearestNeighbourTracker, Tracker, TrackerConfig

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
CACHE = REPO / "data" / "cache"
MIN_TRACK_FRAMES = 5


def segments(path: list, max_gap_frames: int = 3, max_jump_m: float = 2.0) -> list[np.ndarray]:
    """Split a labelled path where the label skips frames or jumps across the scene (an ID
    reused for another object, see DECISIONS D5), so no false straight line is drawn."""
    out, cur = [], [path[0]]
    for prev, nxt in zip(path, path[1:], strict=False):
        jump = np.hypot(nxt[1] - prev[1], nxt[2] - prev[2])
        if nxt[0] - prev[0] > max_gap_frames or jump > max_jump_m:
            out.append(cur)
            cur = []
        cur.append(nxt)
    out.append(cur)
    return [np.array([(x, y) for _, x, y in s]) for s in out if len(s) > 1]


def run(seq: str, tracker, cc: ClusterConfig, v_max: float) -> dict[int, list]:
    pts = dict(np.load(CACHE / f"points_{seq}_os.npz"))
    keys = [k for k, v in pts.items() if v.shape == pts["frame"].shape]
    paths = defaultdict(list)
    for k in range(int(pts["frame"].min()), int(pts["frame"].max()) + 1):
        sel = pts["frame"] == k
        p = {key: pts[key][sel] for key in keys}
        idx, labels = cluster_frame(p, cc, v_max)
        cl = summarise_clusters(p, idx, labels, v_max)
        z = np.array([[c["x_m"], c["y_m"], c["speed_m_per_s"]] for c in cl]).reshape(-1, 3)
        for h in tracker.step(k, z):
            paths[h["track_id"]].append((k, h["x_m"], h["y_m"]))
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", default="2019_04_30_mlms000")
    args = ap.parse_args(argv)
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    with open(REPO / "configs" / "pipeline.yaml", encoding="utf-8") as f:
        conf = yaml.safe_load(f)
    cc = ClusterConfig.from_dict(conf["clustering"])
    tc = TrackerConfig.from_dict({**conf["tracker"], "max_speed_m_per_s": cfg.max_speed_m_per_s})
    fps = 1.0 / cfg.frame_period_s
    v_max = cfg.max_speed_m_per_s

    _, objects = read_sequence_labels(RAW / args.sequence / "text_labels")
    label_paths = defaultdict(list)
    for o in objects:
        if o.class_name in MAIN_CLASSES:
            label_paths[(o.uid, o.class_name)].append((o.frame, o.x, o.y))

    results = {
        "Linked frame to frame": run(args.sequence, NearestNeighbourTracker(1.5), cc, v_max),
        "Same, with track management": run(
            args.sequence, ManagedNearestNeighbourTracker(tc), cc, v_max
        ),
        "Kalman tracker with speed": run(args.sequence, Tracker(tc, fps), cc, v_max),
    }
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4), sharey=True, layout="constrained")
    for ax, (name, paths) in zip(axes, results.items(), strict=True):
        seen = set()
        for (_, cls), path in label_paths.items():
            st = class_style(cls)
            for seg in segments(sorted(path)):
                ax.plot(seg[:, 0], seg[:, 1], color=st["color"], lw=5, solid_capstyle="round",
                        label=f"labelled {cls}" if cls not in seen else None)  # fmt: skip
                seen.add(cls)
        long = {tid: p for tid, p in paths.items() if len(p) >= MIN_TRACK_FRAMES}
        for p in long.values():
            xy = np.array([(x, y) for _, x, y in p])
            ax.plot(xy[:, 0], xy[:, 1], color=INK, lw=0.8)
        ax.plot([], [], color=INK, lw=0.8, label="reported track")
        ax.set_title(f"{name}: {len(long)} track IDs (5+ frames)\n"
                     f"{len(label_paths)} label IDs")  # fmt: skip
        ax.set_aspect("equal")
        ax.set_xlim(-14, 14)
        ax.set_ylim(0, 26)
        ax.set_xlabel("x (m), lateral")
    axes[0].set_ylabel("y (m), forward")
    axes[0].legend(loc="lower right", fontsize=7.5)
    out = REPO / "reports" / "figures" / f"tracks_{args.sequence}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}")
    for name, paths in results.items():
        n = sum(len(p) >= MIN_TRACK_FRAMES for p in paths.values())
        print(f"{name}: {n} IDs with 5+ frames, {len(paths)} in all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
