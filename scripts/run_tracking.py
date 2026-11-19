"""Track the clusters of every tuning-day sequence and score the tracks against the labels.

Trackers, run on the same clusters (configs/pipeline.yaml, clustering):
- nearest neighbour (baseline): no filter, IDs carried to the nearest cluster in the next frame;
- Kalman, position only: constant-velocity Kalman filter, gating, assignment, track management;
- Kalman with speed: the same, also measuring radial speed (with the circular innovation).

Ground truth: the labelled pedestrians, cyclists and cars, with their track IDs (an ID repeated
within one frame keeps its first row, DECISIONS D14). A track matches a labelled object within
1 m plus half the box diagonal. Two views: all labelled objects, and moving ones only (tracks
near a still object are then ignored rather than counted as false). Labelled road users outside
the three classes (motorbike, bus, truck, class code 1) are ignore zones in both views (D19).

Outputs (reports/tracking/<tag>/): settings.txt, summary.csv (overall MOT metrics per tracker
and view), per_sequence.csv, speed.csv (speed error of matched tracks, incl. beyond the wrap).
Tracker settings can be overridden per run with --set, and each run is saved under --tag.
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import motmetrics as mm
import numpy as np
import yaml

from radar_perception.cluster import ClusterConfig, cluster_frame, label_gate_m, summarise_clusters
from radar_perception.cube import ProcessingConfig
from radar_perception.labels import (
    MAIN_CLASSES,
    group_by_frame,
    range_rates,
    read_sequence_labels,
)
from radar_perception.radar_config import RadarConfig
from radar_perception.tracker import NearestNeighbourTracker, Tracker, TrackerConfig

warnings.filterwarnings("ignore", category=FutureWarning)
REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
CACHE = REPO / "data" / "cache"
OUT = REPO / "reports" / "tracking"
METRICS = [
    "mota",
    "idf1",
    "num_switches",
    "num_false_positives",
    "num_misses",
    "recall",
    "precision",
    "mostly_tracked",
    "mostly_lost",
    "num_unique_objects",
    "motp",
    "num_objects",
    "idtp",
    "idfp",
    "idfn",
]  # fmt: skip (raw counts for confidence intervals)


def tuning_sequences() -> list[str]:
    with open(REPO / "configs" / "split.yaml", encoding="utf-8") as f:
        days = yaml.safe_load(f)["tune"]
    return sorted(p.stem.removeprefix("points_").removesuffix("_os")
                  for p in CACHE.glob("points_*_os.npz")
                  if p.stem.removeprefix("points_")[:10] in days)  # fmt: skip


def make_trackers(tc: TrackerConfig, fps: float) -> dict:
    return {
        "nearest neighbour": NearestNeighbourTracker(max_distance_m=1.5),
        "Kalman, position only": Tracker(TrackerConfig(**{**tc.__dict__, "use_speed": False}), fps),
        "Kalman with speed": Tracker(TrackerConfig(**{**tc.__dict__, "use_speed": True}), fps),
    }


def ground_truth(seq: str, fps: float):
    _, objects = read_sequence_labels(RAW / seq / "text_labels")
    rates = range_rates(objects, fps)
    by_frame = {}
    for f, objs in group_by_frame([o for o in objects if o.class_name in MAIN_CLASSES]).items():
        seen, keep = set(), []
        for o in objs:
            if o.uid not in seen:  # D14: an ID repeated in a frame keeps its first row
                seen.add(o.uid)
                keep.append(o)
        by_frame[f] = keep
    others = group_by_frame([o for o in objects if o.class_name not in MAIN_CLASSES])
    return by_frame, rates, others


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE",
        help="override tracker settings, e.g. report_coasting_frames=0",
    )  # fmt: skip
    ap.add_argument("--cluster", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override clustering settings, e.g. eps_m=1.0")  # fmt: skip
    ap.add_argument("--tag", default="default", help="results go to reports/tracking/<tag>/")
    args = ap.parse_args(argv)
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    with open(REPO / "configs" / "pipeline.yaml", encoding="utf-8") as f:
        conf = yaml.safe_load(f)
    cc = ClusterConfig.from_dict(
        {**conf["clustering"], **dict(kv.split("=", 1) for kv in args.cluster)}
    )
    overrides = dict(kv.split("=", 1) for kv in args.set)
    tc = TrackerConfig.from_dict(
        {**conf.get("tracker", {}), **overrides, "max_speed_m_per_s": cfg.max_speed_m_per_s}
    )
    print(f"tracker settings: {tc}")
    moving_rate = float(conf["evaluation"]["moving_label_rate_m_per_s"])
    fps = 1.0 / cfg.frame_period_s
    seqs = args.sequences or tuning_sequences()
    print(f"sequences: {seqs}")

    accs = defaultdict(list)  # (tracker, view) -> accumulators
    names = defaultdict(list)
    speed_rows = []
    for seq in seqs:
        pts = dict(np.load(CACHE / f"points_{seq}_os.npz"))
        per_point = [k for k, v in pts.items() if v.shape == pts["frame"].shape]
        gt, rates, others = ground_truth(seq, fps)
        trackers = make_trackers(tc, fps)
        acc = {
            (t, v): mm.MOTAccumulator(auto_id=False) for t in trackers for v in ("all", "moving")
        }
        frames = np.arange(int(pts["frame"].min()), int(pts["frame"].max()) + 1)
        for k in frames:
            sel = pts["frame"] == k
            p = {key: pts[key][sel] for key in per_point}
            idx, labels = cluster_frame(p, cc, cfg.max_speed_m_per_s)
            clusters = summarise_clusters(p, idx, labels, cfg.max_speed_m_per_s)
            z = np.array([[c["x_m"], c["y_m"], c["speed_m_per_s"]] for c in clusters]).reshape(
                -1, 3
            )
            objs = gt.get(int(k) + pc.label_frame_offset, [])
            o_xy = np.array([[o.x, o.y] for o in objs]).reshape(-1, 2)
            gates = np.array([label_gate_m(o) for o in objs])
            o_rate = [rates.get((o.uid, o.frame)) for o in objs]
            is_moving = np.array([r is not None and abs(r) >= moving_rate for r in o_rate], bool)
            # D19: labelled road users outside the three classes (motorbike, bus, truck, class
            # code 1) are ignore zones: a track on one counts neither as a match nor as false.
            oth = others.get(int(k) + pc.label_frame_offset, [])
            oth_xy = np.array([[o.x, o.y] for o in oth]).reshape(-1, 2)
            oth_gates = np.array([label_gate_m(o) for o in oth])
            for name, tr in trackers.items():
                hyps = tr.step(int(k), z)
                h_xy = np.array([[h["x_m"], h["y_m"]] for h in hyps]).reshape(-1, 2)
                d = np.linalg.norm(o_xy[:, None, :] - h_xy[None, :, :], axis=2)
                dist = np.where(d <= gates[:, None], d, np.nan)
                h_ids = [h["track_id"] for h in hyps]
                none = np.zeros(len(hyps), bool)
                near_main = (~np.isnan(dist)).any(axis=0) if len(objs) else none
                d_oth = np.linalg.norm(oth_xy[:, None, :] - h_xy[None, :, :], axis=2)
                near_other = (d_oth <= oth_gates[:, None]).any(axis=0) if len(oth) else none
                keep_all = ~(near_other & ~near_main)
                acc[(name, "all")].update(
                    [o.uid for o in objs],
                    [h for h, kp in zip(h_ids, keep_all, strict=True) if kp],
                    dist[:, keep_all], frameid=int(k),
                )  # fmt: skip
                near_still = (~np.isnan(dist[~is_moving])).any(axis=0) if (~is_moving).any() \
                    else np.zeros(len(hyps), bool)  # fmt: skip
                keep_h = ~near_still & keep_all
                acc[(name, "moving")].update(
                    [o.uid for o, m in zip(objs, is_moving, strict=True) if m],
                    [h for h, kp in zip(h_ids, keep_h, strict=True) if kp],
                    dist[np.ix_(is_moving, keep_h)], frameid=int(k),
                )  # fmt: skip
                for i in range(len(objs)):  # speed of the closest track inside the gate
                    if o_rate[i] is None or np.all(np.isnan(dist[i])):
                        continue
                    j = int(np.nanargmin(dist[i]))
                    speed_rows.append({"tracker": name, "label_rate": o_rate[i],
                                       "track_speed": hyps[j]["radial_speed_m_per_s"]})  # fmt: skip
        for key, a in acc.items():
            accs[key].append(a)
            names[key].append(seq)
        print(f"{seq}: {len(frames)} frames tracked")

    mh = mm.metrics.create()
    summary_rows, seq_rows = [], []
    for (name, view), a in accs.items():
        df = mh.compute_many(a, metrics=METRICS, names=names[(name, view)], generate_overall=True)
        for seq_name, row in df.iterrows():
            rec = {"tracker": name, "view": view, "sequence": seq_name,
                   **{m: round(float(row[m]), 4) for m in METRICS}}  # fmt: skip
            (summary_rows if seq_name == "OVERALL" else seq_rows).append(rec)
    shown = ("tracker", "view", "mota", "idf1", "num_switches", "num_false_positives",
             "num_misses", "recall", "precision")  # fmt: skip
    for r in summary_rows:
        print({k: r[k] for k in shown})

    speed_out = []
    v_max = cfg.max_speed_m_per_s
    for name in ("nearest neighbour", "Kalman, position only", "Kalman with speed"):
        rows = [r for r in speed_rows if r["tracker"] == name]
        lab = np.array([r["label_rate"] for r in rows])
        trk = np.array([r["track_speed"] for r in rows])
        bands = (
            ("all", np.ones(len(lab), bool)),
            (f"beyond +-{v_max:.2f} m/s", np.abs(lab) > v_max),
        )
        for band, sel in bands:
            e = np.abs(trk[sel] - lab[sel])
            speed_out.append({
                "tracker": name, "labelled_speed": band, "matches": int(sel.sum()),
                "median_abs_speed_error_m_per_s": round(float(np.median(e)), 3) if len(e) else None,
                "share_within_1_m_per_s": round(float(np.mean(e <= 1.0)), 3) if len(e) else None,
            })  # fmt: skip
    for r in speed_out:
        print(r)

    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    settings = [f"sequences: {seqs}", f"clustering: {cc}", f"tracker: {tc}", ""]
    (out / "settings.txt").write_text("\n".join(settings), encoding="utf-8")
    for path, rows in ((out / "summary.csv", summary_rows), (out / "per_sequence.csv", seq_rows),
                       (out / "speed.csv", speed_out)):  # fmt: skip
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
