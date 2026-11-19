"""Track every sequence and store, per tracked object and frame, what the classifier needs.

For each frame: cluster the OS-CFAR points, update the tracker (configs/pipeline.yaml), match the
reported tracks to the labelled objects (Hungarian, gate 1 m plus half the box diagonal) to get
a class, and compute each track's micro-Doppler profile from the raw frame (beam steered to the
track's azimuth, still clutter removed; radar_perception.features).

Output per sequence: data/cache/tracks_<sequence>.npz with one row per (frame, track):
frame, track_id, class_code (index into pedestrian, cyclist, car; -1 if no labelled object
matched), x_m, y_m, vx, vy, radial_speed, cluster points, extent, speed_spread, power_db,
range_m, and profile (relative dB, one value per Doppler bin).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from radar_perception.cluster import ClusterConfig, cluster_frame, label_gate_m, summarise_clusters
from radar_perception.cube import ProcessingConfig
from radar_perception.features import doppler_profile, moving_cube, profile_db
from radar_perception.frames import load_frame
from radar_perception.labels import MAIN_CLASSES, group_by_frame, read_sequence_labels
from radar_perception.radar_config import RadarConfig
from radar_perception.tracker import Tracker, TrackerConfig

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
CACHE = REPO / "data" / "cache"


def match_classes(reports: list[dict], objects: list) -> list[int]:
    codes = [-1] * len(reports)
    if not reports or not objects:
        return codes
    h = np.array([[r["x_m"], r["y_m"]] for r in reports])
    o = np.array([[ob.x, ob.y] for ob in objects])
    d = np.linalg.norm(h[:, None, :] - o[None, :, :], axis=2)
    inside = d <= np.array([label_gate_m(ob) for ob in objects])[None, :]
    rows, cols = linear_sum_assignment(np.where(inside, d, 1e6))
    for i, j in zip(rows, cols, strict=True):
        if inside[i, j]:
            codes[i] = MAIN_CLASSES.index(objects[j].class_name)
    return codes


def build(seq: str, cfg, pc, cc, tc) -> int:
    fps = 1.0 / cfg.frame_period_s
    v_max = cfg.max_speed_m_per_s
    pts = dict(np.load(CACHE / f"points_{seq}_os.npz"))
    keys = [k for k, v in pts.items() if v.shape == pts["frame"].shape]
    _, objects = read_sequence_labels(RAW / seq / "text_labels")
    by_frame = group_by_frame([o for o in objects if o.class_name in MAIN_CLASSES])
    tracker = Tracker(tc, fps)
    out = defaultdict(list)
    for k in range(int(pts["frame"].min()), int(pts["frame"].max()) + 1):
        sel = pts["frame"] == k
        p = {key: pts[key][sel] for key in keys}
        idx, labels = cluster_frame(p, cc, v_max)
        clusters = summarise_clusters(p, idx, labels, v_max)
        z = np.array([[c["x_m"], c["y_m"], c["speed_m_per_s"]] for c in clusters]).reshape(-1, 3)
        reports = tracker.step(k, z)
        if not reports:
            continue
        codes = match_classes(reports, by_frame.get(k + pc.label_frame_offset, []))
        _, adc = load_frame(RAW / seq / "radar_raw_frame" / f"{k:06d}.mat")
        cube = moving_cube(adc, pc)
        for r, code in zip(reports, codes, strict=True):
            c = clusters[r["measurement_index"]]
            rng = float(np.hypot(r["x_m"], r["y_m"]))
            az = float(np.degrees(np.arctan2(r["x_m"], r["y_m"])))
            prof = profile_db(doppler_profile(cube, rng, az, cfg, pc))
            for name, val in (
                ("frame", k), ("track_id", r["track_id"]), ("class_code", code),
                ("x_m", r["x_m"]), ("y_m", r["y_m"]), ("vx", r["vx_m_per_s"]),
                ("vy", r["vy_m_per_s"]), ("radial_speed", r["radial_speed_m_per_s"]),
                ("points", c["points"]), ("extent", c["extent_m"]),
                ("speed_spread", c["speed_spread_m_per_s"]), ("power_db", c["power_db"]),
                ("range_m", rng),
            ):  # fmt: skip
                out[name].append(val)
            out["profile"].append(prof.astype(np.float32))
    arrays = {k: np.asarray(v) for k, v in out.items()}
    np.savez_compressed(CACHE / f"tracks_{seq}.npz", **arrays)
    return len(arrays.get("frame", []))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    with open(REPO / "configs" / "pipeline.yaml", encoding="utf-8") as f:
        conf = yaml.safe_load(f)
    with open(REPO / "configs" / "split.yaml", encoding="utf-8") as f:
        split = yaml.safe_load(f)
    cc = ClusterConfig.from_dict(conf["clustering"])
    tc = TrackerConfig.from_dict({**conf["tracker"], "max_speed_m_per_s": cfg.max_speed_m_per_s})
    days = split["tune"] + split["validate"]  # the test day is never touched here
    seqs = args.sequences or sorted(
        p.stem.removeprefix("points_").removesuffix("_os")
        for p in CACHE.glob("points_*_os.npz")
        if p.stem.removeprefix("points_")[:10] in days
    )
    for seq in seqs:
        if (CACHE / f"tracks_{seq}.npz").exists() and not args.overwrite:
            print(f"{seq}: already built")
            continue
        t0 = time.perf_counter()
        n = build(seq, cfg, pc, cc, tc)
        print(f"{seq}: {n} track rows in {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
