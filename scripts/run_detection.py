"""Run CFAR detection on every frame of the given sequences and save the point clouds.

Both detectors (CA, the baseline, and OS) run on the same range-Doppler maps with the guard,
training and false-alarm settings in configs/pipeline.yaml. Output per sequence and method:
data/cache/points_<sequence>_<method>.npz with one array per point field plus the radar frame
index of every point and the run time per frame.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from radar_perception.cfar import CfarConfig
from radar_perception.cube import ProcessingConfig
from radar_perception.frames import frame_index, load_frame
from radar_perception.pointcloud import POINT_FIELDS, points_from_cube, range_doppler_cube
from radar_perception.radar_config import RadarConfig

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
CACHE = REPO / "data" / "cache"
METHODS = ("ca", "os")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sequences", nargs="+")
    args = ap.parse_args(argv)
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    with open(REPO / "configs" / "pipeline.yaml", encoding="utf-8") as f:
        base = CfarConfig.from_dict(yaml.safe_load(f)["cfar"])
    cfars = {m: replace(base, method=m) for m in METHODS}

    for seq in args.sequences:
        files = sorted((RAW / seq / "radar_raw_frame").glob("*.mat"), key=frame_index)
        out = {m: defaultdict(list) for m in METHODS}
        t_fft, t_det = [], {m: [] for m in METHODS}
        for n, path in enumerate(files):
            _, adc = load_frame(path)
            t0 = time.perf_counter()
            rd = range_doppler_cube(adc, pc)
            t_fft.append(time.perf_counter() - t0)
            for m in METHODS:
                t0 = time.perf_counter()
                pts = points_from_cube(rd, cfg, pc, cfars[m])
                t_det[m].append(time.perf_counter() - t0)
                for k in POINT_FIELDS:
                    out[m][k].append(pts[k])
                out[m]["frame"].append(np.full(len(pts["range_m"]), frame_index(path)))
            if n % 150 == 0:
                print(f"  {seq}: frame {n + 1}/{len(files)}", flush=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        for m in METHODS:
            arrays = {k: np.concatenate(v) for k, v in out[m].items()}
            arrays["fft_time_s"] = np.asarray(t_fft)
            arrays["detect_time_s"] = np.asarray(t_det[m])
            np.savez_compressed(CACHE / f"points_{seq}_{m}.npz", **arrays)
            print(
                f"{seq} {m}: {len(arrays['frame'])} points in {len(files)} frames "
                f"({len(arrays['frame']) / len(files):.1f} per frame); median time per frame: "
                f"FFTs {np.median(t_fft) * 1e3:.1f} ms, detection and angles "
                f"{np.median(t_det[m]) * 1e3:.1f} ms"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
