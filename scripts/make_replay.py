"""Write a Rerun recording (.rrd) of one tracked sequence, to replay in the Rerun viewer.

Three views on one timeline:
- camera: the camera frame (re-encoded at 960 x 720 to keep the file small),
- radar: a bird's-eye view in metres (forward is up), drawn like a radar display: range rings
  every 5 m, still points (dark), moving points (light), labelled boxes in class colours, and
  every reported track with its ID and a 1.5 s trail,
- range_doppler: the range-Doppler map of the frame (bright = strong, range up, speed across).

Open it with:  uv run rerun data/cache/replay/<sequence>.rrd
Output: data/cache/replay/<sequence>.rrd (not in git; it holds camera images).
"""

from __future__ import annotations

import argparse
import io
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import yaml
from PIL import Image

from radar_perception.cluster import ClusterConfig, cluster_frame, summarise_clusters
from radar_perception.cube import ProcessingConfig, channel_power, to_db
from radar_perception.frames import load_frame
from radar_perception.labels import MAIN_CLASSES, group_by_frame, read_sequence_labels
from radar_perception.plotting import CLASS_STYLE
from radar_perception.pointcloud import range_doppler_cube
from radar_perception.radar_config import RadarConfig
from radar_perception.tracker import Tracker, TrackerConfig

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
CACHE = REPO / "data" / "cache"
TRAIL_FRAMES = 45
TRACK_COLOR = (237, 161, 0)


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def bev(x, y) -> np.ndarray:
    """Radar x-y (y forward) to view coordinates (2D views draw y downwards)."""
    return np.column_stack([np.asarray(x, float), -np.asarray(y, float)])


def log_static_grid(max_range: float) -> None:
    th = np.radians(np.linspace(-70, 70, 141))
    rings, labels = [], []
    for r in range(5, int(max_range) + 1, 5):
        rings.append(bev(r * np.sin(th), r * np.cos(th)))
        labels.append(f"{r} m")
    rays = [bev([0, max_range * np.sin(a)], [0, max_range * np.cos(a)])
            for a in np.radians([-60, -30, 0, 30, 60])]  # fmt: skip
    rr.log("radar/grid/rings", rr.LineStrips2D(rings, colors=(70, 70, 70), radii=0.03,
                                               labels=labels), static=True)  # fmt: skip
    rr.log("radar/grid/rays", rr.LineStrips2D(rays, colors=(55, 55, 55), radii=0.02), static=True)


def jpeg_bytes(path: Path, width: int = 960) -> bytes:
    img = Image.open(path)
    img = img.resize((width, round(img.height * width / img.width)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", default="2019_04_30_mlms000")
    args = ap.parse_args(argv)
    seq = args.sequence
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    with open(REPO / "configs" / "pipeline.yaml", encoding="utf-8") as f:
        conf = yaml.safe_load(f)
    cc = ClusterConfig.from_dict(conf["clustering"])
    tc = TrackerConfig.from_dict({**conf["tracker"], "max_speed_m_per_s": cfg.max_speed_m_per_s})
    fps = 1.0 / cfg.frame_period_s
    v_max = cfg.max_speed_m_per_s

    pts = dict(np.load(CACHE / f"points_{seq}_os.npz"))
    keys = [k for k, v in pts.items() if v.shape == pts["frame"].shape]
    _, objects = read_sequence_labels(RAW / seq / "text_labels")
    by_frame = group_by_frame([o for o in objects if o.class_name in MAIN_CLASSES])
    tracker = Tracker(tc, fps)
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=TRAIL_FRAMES))

    out = CACHE / "replay" / f"{seq}.rrd"
    out.parent.mkdir(parents=True, exist_ok=True)
    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial2DView(origin="camera", name="Camera"),
            rrb.Spatial2DView(origin="radar", name="Radar, bird's-eye view (m)"),
            rrb.Spatial2DView(origin="range_doppler", name="Range-Doppler (range up)"),
            column_shares=[1.3, 1.2, 0.8],
        )
    )
    rr.init("radar_perception_tracking", spawn=False)
    rr.save(out, default_blueprint=blueprint)
    log_static_grid(25.0)

    first = int(pts["frame"].min())
    for k in range(first, int(pts["frame"].max()) + 1):
        rr.set_time("frame", sequence=k)
        rr.set_time("time", duration=(k - first) / fps)
        image = RAW / seq / "images_0" / f"{k + pc.label_frame_offset:010d}.jpg"
        if image.exists():
            rr.log("camera/image", rr.EncodedImage(contents=jpeg_bytes(image),
                                                    media_type="image/jpeg"))  # fmt: skip

        sel = pts["frame"] == k
        p = {key: pts[key][sel] for key in keys}
        moving = np.abs(p["speed_m_per_s"]) >= cc.min_speed_m_per_s
        rr.log("radar/points/still", rr.Points2D(bev(p["x_m"][~moving], p["y_m"][~moving]),
                                                 radii=0.07, colors=(95, 95, 95)))  # fmt: skip
        rr.log("radar/points/moving", rr.Points2D(bev(p["x_m"][moving], p["y_m"][moving]),
                                                  radii=0.11, colors=(225, 225, 225)))  # fmt: skip

        objs = by_frame.get(k + pc.label_frame_offset, [])
        rr.log("radar/labelled", rr.Boxes2D(
            centers=bev([o.x for o in objs], [o.y for o in objs]),
            sizes=[(o.width, o.length) for o in objs],
            colors=[hex_rgb(CLASS_STYLE[o.class_name]["color"]) for o in objs],
            labels=[o.class_name for o in objs], radii=0.05,
        ))  # fmt: skip

        idx, labels = cluster_frame(p, cc, v_max)
        cl = summarise_clusters(p, idx, labels, v_max)
        z = np.array([[c["x_m"], c["y_m"], c["speed_m_per_s"]] for c in cl]).reshape(-1, 3)
        reported = tracker.step(k, z)
        for h in reported:
            trails[h["track_id"]].append((h["x_m"], -h["y_m"]))
        rr.log("radar/tracks/position", rr.Points2D(
            bev([h["x_m"] for h in reported], [h["y_m"] for h in reported]),
            radii=0.22, colors=TRACK_COLOR,
            labels=[f"T{h['track_id']} {h['radial_speed_m_per_s']:+.1f} m/s" for h in reported],
        ))  # fmt: skip
        live = {h["track_id"] for h in reported}
        rr.log("radar/tracks/trail", rr.LineStrips2D(
            [list(trails[t]) for t in live if len(trails[t]) > 1],
            colors=TRACK_COLOR, radii=0.05,
        ))  # fmt: skip

        _, adc = load_frame(RAW / seq / "radar_raw_frame" / f"{k:06d}.mat")
        db = to_db(channel_power(range_doppler_cube(adc, pc)))
        lo, hi = np.median(db) + 3.0, np.percentile(db, 99.95)
        img = (np.clip((db - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        rr.log("range_doppler/map", rr.Image(np.flipud(img)))
        if (k - first) % 150 == 0:
            print(f"  frame {k - first + 1}", flush=True)

    rr.disconnect()
    print(f"wrote {out.relative_to(REPO)} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
