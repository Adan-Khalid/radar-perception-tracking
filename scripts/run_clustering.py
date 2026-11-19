"""Tune and compare plain and speed-aware DBSCAN on tuning-day sequences.

For every setting in the grid, every frame's moving OS-CFAR points are clustered and the clusters
are matched one-to-one to the labelled objects (gate: 1 m plus half the box diagonal). Scored:
- recall of moving and of still labelled objects,
- precision: share of clusters matched to a labelled object (unmatched clusters are false or
  unlabelled moving things, so this is a lower bound),
- split rate: extra clusters inside a labelled object's gate, per labelled object,
- merge rate: labelled objects left unmatched because a cluster matched to a neighbour covers them,
- median distance from cluster centre to the labelled box centre.

Only tuning-day sequences are used (configs/split.yaml). Outputs: reports/clustering/<tag>/grid.csv
and best.csv (best setting per distance by F1 of moving recall and precision).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
import yaml

from radar_perception.cluster import ClusterConfig, cluster_frame, match, summarise_clusters
from radar_perception.cube import ProcessingConfig
from radar_perception.labels import (
    MAIN_CLASSES,
    group_by_frame,
    range_rates,
    read_sequence_labels,
)
from radar_perception.radar_config import RadarConfig

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
CACHE = REPO / "data" / "cache"
OUT = REPO / "reports" / "clustering"
EPS_M = (0.5, 0.75, 1.0, 1.5, 2.0)
SPEED_WEIGHTS = (0.1, 0.25, 0.5, 1.0, 2.0)  # metres per m/s
MIN_SAMPLES = (1, 2)
GRID_PLAIN = [
    ClusterConfig(eps_m=e, speed_weight=0.0, min_samples=m)
    for e, m in itertools.product(EPS_M, MIN_SAMPLES)
]
GRID_SPEED = [
    ClusterConfig(eps_m=e, speed_weight=w, min_samples=m)
    for e, w, m in itertools.product(EPS_M[1:], SPEED_WEIGHTS, MIN_SAMPLES)
]


def tuning_sequences() -> list[str]:
    with open(REPO / "configs" / "split.yaml", encoding="utf-8") as f:
        days = yaml.safe_load(f)["tune"]
    return sorted(p.stem.removeprefix("points_").removesuffix("_os")
                  for p in CACHE.glob("points_*_os.npz")
                  if p.stem.removeprefix("points_")[:10] in days)  # fmt: skip


def load(seq: str, fps: float, offset: int, moving_rate: float):
    pts = dict(np.load(CACHE / f"points_{seq}_os.npz"))
    _, objects = read_sequence_labels(RAW / seq / "text_labels")
    by_frame = group_by_frame([o for o in objects if o.class_name in MAIN_CLASSES])
    rates = range_rates(objects, fps)
    frames = []
    for k in np.unique(pts["frame"]):
        sel = pts["frame"] == k
        objs = by_frame.get(int(k) + offset, [])
        moving = [abs(rates.get((o.uid, o.frame), 0.0)) >= moving_rate for o in objs]
        per_point = {key: val[sel] for key, val in pts.items() if val.shape == pts["frame"].shape}
        frames.append((per_point, objs, moving))
    return frames


def score(frames, cfg: ClusterConfig, v_max: float) -> dict:
    n = {"moving": 0, "still": 0, "moving_found": 0, "still_found": 0,
         "clusters": 0, "matched": 0, "split": 0, "merged": 0}  # fmt: skip
    errors = []
    for points, objs, moving in frames:
        idx, labels = cluster_frame(points, cfg, v_max)
        clusters = summarise_clusters(points, idx, labels, v_max)
        r = match(clusters, objs)
        n["clusters"] += len(clusters)
        n["matched"] += len(r["pairs"])
        n["split"] += r["split"]
        n["merged"] += r["merged"]
        found = {j for _, j in r["pairs"]}
        for j, mv in enumerate(moving):
            key = "moving" if mv else "still"
            n[key] += 1
            n[f"{key}_found"] += j in found
        errors += [e for (_, j), e in zip(r["pairs"], r["errors_m"], strict=True) if moving[j]]
    recall = n["moving_found"] / max(n["moving"], 1)
    precision = n["matched"] / max(n["clusters"], 1)
    labels_total = max(n["moving"] + n["still"], 1)
    return {
        "distance": "speed-aware" if cfg.speed_weight > 0 else "plain",
        "eps_m": cfg.eps_m, "speed_weight_m_per_m_per_s": cfg.speed_weight,
        "min_samples": cfg.min_samples,
        "recall_moving": round(recall, 3),
        "recall_still": round(n["still_found"] / max(n["still"], 1), 3),
        "precision": round(precision, 3),
        "f1": round(2 * recall * precision / max(recall + precision, 1e-9), 3),
        "split_rate": round(n["split"] / labels_total, 3),
        "merge_rate": round(n["merged"] / labels_total, 3),
        "clusters_per_frame": round(n["clusters"] / len(frames), 2),
        "median_centre_error_m": round(float(np.median(errors)), 3) if errors else None,
        "moving_labels": n["moving"], "still_labels": n["still"],
    }  # fmt: skip


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(REPO)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--tag", default="default", help="results go to reports/clustering/<tag>/")
    args = ap.parse_args(argv)
    out_dir = OUT / args.tag
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    with open(REPO / "configs" / "pipeline.yaml", encoding="utf-8") as f:
        moving_rate = float(yaml.safe_load(f)["evaluation"]["moving_label_rate_m_per_s"])
    seqs = args.sequences or tuning_sequences()
    print(f"tuning sequences with point clouds: {seqs}")
    frames = []
    for s in seqs:
        frames += load(s, 1.0 / cfg.frame_period_s, pc.label_frame_offset, moving_rate)
    rows = []
    for c in GRID_PLAIN + GRID_SPEED:
        rows.append({**score(frames, c, cfg.max_speed_m_per_s), "sequences": len(seqs)})
        print({k: rows[-1][k] for k in ("distance", "eps_m", "speed_weight_m_per_m_per_s",
                                        "min_samples", "recall_moving", "precision", "f1",
                                        "merge_rate", "split_rate")})  # fmt: skip
    write_csv(out_dir / "grid.csv", rows)
    best = [max((r for r in rows if r["distance"] == d), key=lambda r: (r["f1"], -r["merge_rate"]))
            for d in ("plain", "speed-aware")]  # fmt: skip
    write_csv(out_dir / "best.csv", best)
    for b in best:
        print("best:", b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
