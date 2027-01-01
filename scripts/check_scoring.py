"""How much do the labels and the scoring rules decide? Checks behind EXPERIMENTS E19.

Works from the cached point clouds and the label files; nothing is tuned. Outputs in
reports/checks/:
- scoring_label_match.csv: per recording, the share of moving labelled positions with a moving
  radar point at the labelled range (1 m) and speed (1 m/s), whatever its direction; the same for
  labels moved by 300 to 500 frames (chance); and the azimuth of the labels and of those points;
- scoring_chance_level.csv: the detection rule of the README (any point within 1 m and 10
  degrees), the same rule for a moving point only, and the rule applied to points of a frame 5 or
  10 s away in the same recording (chance);
- scoring_cyclists_os_ca.csv: cyclists at 10 to 15 m that OS-CFAR finds and CA-CFAR misses;
- scoring_speeds_beyond_limit.csv: labelled speeds beyond the limit that the radar supports;
- scoring_label_ids.csv: label IDs, and how many objects are labelled at the same time;
- scoring_class_tracks.csv: label IDs behind the test-day tracks that the classifier is scored on.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from radar_perception.cluster import label_gate_m
from radar_perception.labels import (
    MAIN_CLASSES,
    group_by_frame,
    label_azimuth_deg,
    label_range_m,
    range_rates,
    read_sequence_labels,
)
from radar_perception.radar_config import RadarConfig

REPO = Path(__file__).resolve().parents[1]
RAW, CACHE = REPO / "data" / "raw", REPO / "data" / "cache"
OUT = REPO / "reports" / "checks"
DAYS = {"tune": "tuning", "validate": "validation", "test": "test"}
NONE = np.array([], dtype=int)


class Points:
    """Point cloud of one recording with quick access to the points of a frame."""

    def __init__(self, seq: str, method: str):
        p = np.load(CACHE / f"points_{seq}_{method}.npz")
        self.range, self.speed = p["range_m"], p["speed_m_per_s"]
        self.angle, self.snr = p["angle_deg"], p["snr_db"]
        order = np.argsort(p["frame"], kind="stable")
        frames, start = np.unique(p["frame"][order], return_index=True)
        self.index = dict(zip(frames.tolist(), np.split(order, start[1:]), strict=True))
        self.last = int(frames[-1])

    def at(self, frame: int) -> np.ndarray:
        return self.index.get(frame, NONE)

    def shifted(self, frame: int, by: int) -> int:
        return frame + by if frame + by <= self.last else frame - by


def write(name: str, rows: list[dict]) -> None:
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


def objects_behind_scored_tracks() -> list[dict]:
    """Label ID that each scored test-day track followed most often, counted per class."""
    path = REPO / "reports" / "classification" / "test_day_final" / "predictions_tracks.csv"
    with open(path, encoding="utf-8") as f:
        tracks = sorted(
            {(r["sequence"], int(r["track_id"]), r["label"]) for r in csv.DictReader(f)}
        )
    ids = {}
    for seq, track, label in tracks:
        d = np.load(CACHE / f"tracks_{seq}.npz")
        use = d["track_id"] == track
        _, objects = read_sequence_labels(RAW / seq / "text_labels")
        by_frame = group_by_frame([o for o in objects if o.class_name in MAIN_CLASSES])
        votes = Counter()
        for k, x, y in zip(d["frame"][use], d["x_m"][use], d["y_m"][use], strict=True):
            near = [
                (np.hypot(o.x - x, o.y - y), o.uid, label_gate_m(o)) for o in by_frame.get(k, [])
            ]
            near = [(dist, uid) for dist, uid, gate in near if dist <= gate]
            if near:
                votes[min(near)[1]] += 1
        ids.setdefault(label, []).append((seq, votes.most_common(1)[0][0]))
    return [{"class": c, "scored_tracks": len(v), "label_ids": len(set(v))} for c, v in ids.items()]


def main() -> int:
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    v_max = cfg.max_speed_m_per_s
    split = yaml.safe_load((REPO / "configs" / "split.yaml").read_text(encoding="utf-8"))
    match_rows, chance_rows, cyclist_rows, speed_rows, id_rows = [], [], [], [], []
    for key, days in DAYS.items():
        seqs = sorted(p.stem[7:-3] for p in CACHE.glob("points_*_os.npz"))
        seqs = [s for s in seqs if s[:10] in split[key]]
        found = {m: {"any": [], "moving": [], "chance": []} for m in ("ca", "os")}
        extra = Counter()
        beyond = Counter()
        for seq in seqs:
            cloud = {m: Points(seq, m) for m in ("ca", "os")}
            _, objects = read_sequence_labels(RAW / seq / "text_labels")
            rates = range_rates(objects, 1.0 / cfg.frame_period_s)
            objects = [o for o in objects if o.class_name in MAIN_CLASSES]
            per_frame = Counter(o.frame for o in objects)
            ids, most = len({o.uid for o in objects}), max(per_frame.values(), default=0)
            id_rows.append({"days": days, "sequence": seq, "label_ids": ids,
                            "most_labelled_at_once": most})  # fmt: skip
            hit, chance, label_az, radar_az = [], [], [], []
            for o in objects:
                rate, r, az = rates.get((o.uid, o.frame)), label_range_m(o), label_azimuth_deg(o)

                def in_gate(c, frame, dr=1.0, da=10.0, r=r, az=az):
                    i = c.at(frame)
                    near = (np.abs(c.range[i] - r) <= dr) & (np.abs(c.angle[i] - az) <= da)
                    return i[near]

                if o.class_name == "cyclist" and 10 <= r < 15:
                    a, b = in_gate(cloud["os"], o.frame), in_gate(cloud["ca"], o.frame)
                    if len(a) and not len(b):
                        wide = in_gate(cloud["ca"], o.frame, 2.0, 15.0)
                        extra["frames"] += 1
                        extra["still"] += not (np.abs(cloud["os"].speed[a]) >= 0.3).any()
                        extra["ca_near"] += bool((np.abs(cloud["ca"].speed[wide]) >= 0.3).any())
                if rate is None or abs(rate) < 0.5:
                    continue
                for m, c in cloud.items():
                    i = in_gate(c, o.frame)
                    found[m]["any"].append(len(i) > 0)
                    found[m]["moving"].append(bool((np.abs(c.speed[i]) >= 0.3).any()))
                    for by in (150, 300):
                        found[m]["chance"].append(len(in_gate(c, c.shifted(o.frame, by))) > 0)
                c = cloud["os"]

                def same_motion(frame, c=c, r=r, rate=rate):
                    i = c.at(frame)
                    dv = (c.speed[i] - rate + v_max) % (2 * v_max) - v_max
                    near = (np.abs(c.range[i] - r) < 1.0) & (np.abs(dv) < 1.0)
                    return i[near & (np.abs(c.speed[i]) >= 0.3)]

                if abs(rate) < 15:
                    i = same_motion(o.frame)
                    hit.append(len(i) > 0)
                    chance += [len(same_motion(c.shifted(o.frame, b))) > 0 for b in (300, 400, 500)]
                    if len(i):
                        label_az.append(az)
                        radar_az.append(c.angle[i[np.argmax(c.snr[i])]])
                if abs(rate) > v_max:
                    i = in_gate(c, o.frame)
                    dv = (c.speed[i] - rate + v_max) % (2 * v_max) - v_max
                    beyond["positions"] += 1
                    beyond["supported"] += bool((np.abs(dv) < 1.0).any())
            if len(hit) >= 30:
                low, high = np.percentile(label_az, [5, 95]), np.percentile(radar_az, [5, 95])
                match_rows.append({
                    "days": days, "sequence": seq, "moving_labelled_positions": len(hit),
                    "range_and_speed_match": round(float(np.mean(hit)), 3),
                    "chance": round(float(np.mean(chance)), 3),
                    "label_azimuth_deg_5_95": f"{low[0]:.0f} to {low[1]:.0f}",
                    "radar_azimuth_deg_5_95": f"{high[0]:.0f} to {high[1]:.0f}",
                })  # fmt: skip
        for m, f in found.items():
            chance_rows.append({"days": days, "method": m, "positions": len(f["any"]),
                                "found": round(float(np.mean(f["any"])), 3),
                                "found_with_a_moving_point": round(float(np.mean(f["moving"])), 3),
                                "chance": round(float(np.mean(f["chance"])), 3)})  # fmt: skip
        cyclist_rows.append({"days": days, "found_by_os_missed_by_ca": extra["frames"],
                             "os_points_all_still": extra["still"],
                             "ca_moving_point_within_2_m_15_deg": extra["ca_near"]})  # fmt: skip
        speed_rows.append({"days": days, "labelled_beyond_limit": beyond["positions"],
                           "with_a_radar_point_at_that_speed": beyond["supported"]})  # fmt: skip
    write("scoring_label_match.csv", match_rows)
    write("scoring_chance_level.csv", chance_rows)
    write("scoring_cyclists_os_ca.csv", cyclist_rows)
    write("scoring_speeds_beyond_limit.csv", speed_rows)
    write("scoring_label_ids.csv", id_rows)
    write("scoring_class_tracks.csv", objects_behind_scored_tracks())
    return 0


if __name__ == "__main__":
    sys.exit(main())
