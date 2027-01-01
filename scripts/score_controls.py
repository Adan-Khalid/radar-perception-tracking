"""Two controls for the tracking result: a fairer baseline, and the angle correction (D22, E18).

Same points, clustering, tracker settings and scoring as scripts/run_tracking.py (all labelled
objects), with two additions fixed before this was run:
- nearest neighbour with the Kalman tracker's own track management (radar_perception.controls);
- every tracker once on the published angles and once with the textbook transmitter correction
  (data/cache/timing_<sequence>.npz from scripts/check_tx_timing.py).
On the test day this is a second scoring; v1.0.0 scored it once.

Outputs in reports/tracking/controls/: per_recording.csv (counts, resumable), summary.csv,
paired_idf1.csv (differences with 95 % intervals from resampling recordings).
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from pathlib import Path

import motmetrics as mm
import numpy as np
import yaml
from run_tracking import ground_truth, make_trackers

from radar_perception.cluster import (
    ClusterConfig,
    cluster_frame,
    label_gate_m,
    summarise_clusters,
)
from radar_perception.controls import ManagedNearestNeighbourTracker
from radar_perception.cube import ProcessingConfig
from radar_perception.radar_config import RadarConfig
from radar_perception.tracker import TrackerConfig

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "data" / "cache"
OUT = REPO / "reports" / "tracking" / "controls"
COUNTS = ["num_objects", "num_misses", "num_false_positives", "num_switches", "idtp", "idfp",
          "idfn"]  # fmt: skip
DAYS = {"tune": "tuning", "validate": "validation", "test": "test"}
MANAGED = "nearest neighbour, managed"
TRACKERS = ["nearest neighbour", MANAGED, "Kalman, position only", "Kalman with speed"]


def score(seq: str, angles: str, pc, cfg, cc, tc) -> list[dict]:
    pts = dict(np.load(CACHE / f"points_{seq}_os.npz"))
    per_point = [k for k, v in pts.items() if v.shape == pts["frame"].shape]
    if angles == "corrected":
        pts["angle_deg"] = np.load(CACHE / f"timing_{seq}.npz")["corrected"]
        theta = np.radians(pts["angle_deg"])
        pts["x_m"], pts["y_m"] = pts["range_m"] * np.sin(theta), pts["range_m"] * np.cos(theta)
    fps = 1.0 / cfg.frame_period_s
    gt, _, others = ground_truth(seq, fps)
    trackers = {**make_trackers(tc, fps), MANAGED: ManagedNearestNeighbourTracker(tc)}
    accs = {name: mm.MOTAccumulator(auto_id=False) for name in trackers}
    for k in range(int(pts["frame"].min()), int(pts["frame"].max()) + 1):
        sel = pts["frame"] == k
        p = {key: pts[key][sel] for key in per_point}
        idx, labels = cluster_frame(p, cc, cfg.max_speed_m_per_s)
        clusters = summarise_clusters(p, idx, labels, cfg.max_speed_m_per_s)
        z = np.array([[c["x_m"], c["y_m"], c["speed_m_per_s"]] for c in clusters]).reshape(-1, 3)
        objs, oth = (g.get(k + pc.label_frame_offset, []) for g in (gt, others))
        o_xy, oth_xy = (np.array([[o.x, o.y] for o in g]).reshape(-1, 2) for g in (objs, oth))
        o_gate, oth_gate = (np.array([label_gate_m(o) for o in g]) for g in (objs, oth))
        for name, tracker in trackers.items():
            hyps = tracker.step(k, z)
            h_xy = np.array([[h["x_m"], h["y_m"]] for h in hyps]).reshape(-1, 2)
            d = np.linalg.norm(o_xy[:, None, :] - h_xy[None, :, :], axis=2)
            dist = np.where(d <= o_gate[:, None], d, np.nan)
            d_oth = np.linalg.norm(oth_xy[:, None, :] - h_xy[None, :, :], axis=2)
            on_other = (d_oth <= oth_gate[:, None]).any(axis=0)
            keep = ~(on_other & np.isnan(dist).all(axis=0))  # D19: ignore zones
            ids = [h["track_id"] for h, kp in zip(hyps, keep, strict=True) if kp]
            accs[name].update([o.uid for o in objs], ids, dist[:, keep], frameid=k)
    metrics = mm.metrics.create()
    rows = []
    for name in TRACKERS:
        r = metrics.compute(accs[name], metrics=COUNTS).iloc[0]
        rows.append({"sequence": seq, "angles": angles, "tracker": name,
                     **{c: int(r[c]) for c in COUNTS}})  # fmt: skip
    return rows


def pooled(rows: list[dict]) -> dict:
    s = {c: sum(int(r[c]) for r in rows) for c in COUNTS}
    errors = s["num_misses"] + s["num_false_positives"] + s["num_switches"]
    return {
        "mota": 1 - errors / s["num_objects"],
        "idf1": 2 * s["idtp"] / (2 * s["idtp"] + s["idfp"] + s["idfn"]),
        "switches": s["num_switches"],
    }


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=None, help="0 or 1: half of the recordings only")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=FutureWarning)
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    conf = yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    split = yaml.safe_load((REPO / "configs" / "split.yaml").read_text(encoding="utf-8"))
    cc = ClusterConfig.from_dict(conf["clustering"])
    tc = TrackerConfig.from_dict({**conf["tracker"], "max_speed_m_per_s": cfg.max_speed_m_per_s})
    seqs = sorted(p.stem[7:-3] for p in CACHE.glob("points_*_os.npz"))
    rows = []
    for i, seq in enumerate(seqs):
        for angles in ("published", "corrected"):
            part = CACHE / f"controls_{seq}_{angles}.csv"
            if not part.exists() and (args.part is None or i % 2 == args.part):
                write(part, score(seq, angles, pc, cfg, cc, tc))
                print(f"{seq} {angles}", flush=True)
            if part.exists():
                with open(part, encoding="utf-8") as f:
                    rows += list(csv.DictReader(f))
    if args.part is not None:
        return 0
    write(OUT / "per_recording.csv", rows)

    rng = np.random.default_rng(0)
    summary, paired = [], []
    for key, days in DAYS.items():
        names = [s for s in seqs if s[:10] in split[key]]
        draws = [rng.integers(0, len(names), len(names)) for _ in range(2000)]
        for angles in ("published", "corrected"):
            table = {
                (r["sequence"], r["tracker"]): r
                for r in rows
                if r["angles"] == angles and r["sequence"] in names
            }
            for t in TRACKERS:
                m = pooled([table[s, t] for s in names])
                summary.append(
                    {"days": days, "recordings": len(names), "angles": angles, "tracker": t,
                     "idf1": round(m["idf1"], 3), "mota": round(m["mota"], 3),
                     "switches": m["switches"]}
                )  # fmt: skip
            for other in TRACKERS[:-1]:

                def gain(sample, table=table, other=other):
                    a = pooled([table[s, "Kalman with speed"] for s in sample])["idf1"]
                    return a - pooled([table[s, other] for s in sample])["idf1"]

                boot = [gain([names[i] for i in d]) for d in draws]
                low, high = np.nanpercentile(boot, [2.5, 97.5])
                better = sum(gain([s]) > 0 for s in names if int(table[s, other]["idfn"]) > 0)
                paired.append({"days": days, "angles": angles,
                               "difference": f"Kalman with speed minus {other}",
                               "idf1_gain": round(gain(names), 3), "ci_low": round(low, 3),
                               "ci_high": round(high, 3), "better_in": better,
                               "recordings": len(names)})  # fmt: skip
    write(OUT / "summary.csv", summary)
    write(OUT / "paired_idf1.csv", paired)
    for r in summary + paired:
        print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
