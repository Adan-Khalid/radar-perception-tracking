"""Estimate the radar's own velocity in every frame, and tell moving from parked recordings.

Uses the OS-CFAR point clouds (data/cache/points_<sequence>_os.npz from run_detection.py) of
all recordings (configs/split.yaml); no motion compensation is chosen from it, so no day is spared.
Outputs:
- reports/checks/ego_speed_by_sequence.csv: frames fitted, median and 95th-percentile own
  speed, median share of points consistent with a still world, and a verdict per sequence
- reports/figures/ego_speed.png: (a) speed against angle for one frame with the fitted
  still-world curve, (b) estimated own speed over time for every sequence
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from radar_perception.egomotion import design_matrix, fit_ego_velocity
from radar_perception.plotting import INK, INK_MUTED, INK_SECONDARY, use_style

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "data" / "cache"
PARKED_BELOW_M_PER_S = 0.3
FPS = 30.0


def per_frame(points: dict) -> list[dict]:
    rows = []
    for k in np.unique(points["frame"]):
        sel = points["frame"] == k
        fit = fit_ego_velocity(points["angle_deg"][sel], points["speed_m_per_s"][sel])
        if fit is None:
            continue
        rows.append({"frame": int(k), "vx": fit.vx, "vy": fit.vy, "speed": fit.speed,
                     "inlier_share": float(fit.inliers.mean())})  # fmt: skip
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--example-sequence", default="2019_04_30_mlms000")
    ap.add_argument("--example-frame", type=int, default=89)
    args = ap.parse_args(argv)
    with open(REPO / "configs" / "split.yaml", encoding="utf-8") as f:
        days = [d for part in yaml.safe_load(f).values() for d in part]  # every recording
    files = sorted(f for f in CACHE.glob("points_*_os.npz")
                   if f.stem.removeprefix("points_")[:10] in days)  # fmt: skip
    if not files:
        print("no point clouds; run scripts/run_detection.py first")
        return 1

    summary, series = [], {}
    for f in files:
        seq = f.stem.removeprefix("points_").removesuffix("_os")
        rows = per_frame(dict(np.load(f)))
        speed = np.array([r["speed"] for r in rows])
        series[seq] = rows
        p95 = float(np.percentile(speed, 95))
        summary.append({
            "sequence": seq, "frames_fitted": len(rows),
            "median_speed_m_per_s": round(float(np.median(speed)), 3),
            "p95_speed_m_per_s": round(p95, 3),
            "median_still_share": round(float(np.median([r["inlier_share"] for r in rows])), 3),
            "verdict": "parked" if p95 < PARKED_BELOW_M_PER_S else "moving",
        })  # fmt: skip
        print(summary[-1])
    out = REPO / "reports" / "checks" / "ego_speed_by_sequence.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    print(f"wrote {out.relative_to(REPO)}")

    use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")
    pts = dict(np.load(CACHE / f"points_{args.example_sequence}_os.npz"))
    sel = pts["frame"] == args.example_frame
    a, v = pts["angle_deg"][sel], pts["speed_m_per_s"][sel]
    fit = fit_ego_velocity(a, v)
    ax1.plot(a[~fit.inliers], v[~fit.inliers], "o", ms=5, mfc="none", mec=INK_MUTED, mew=1.0,
             label="not consistent with a still world")  # fmt: skip
    ax1.plot(a[fit.inliers], v[fit.inliers], "o", ms=5, color=INK, mec="none",
             label="consistent with a still world")  # fmt: skip
    grid = np.linspace(-70, 70, 141)
    ax1.plot(grid, design_matrix(grid) @ np.array([fit.vx, fit.vy]), color=INK_SECONDARY,
             lw=1.2, ls="--", label=f"fit: own speed {fit.speed:.2f} m/s")  # fmt: skip
    ax1.set_xlabel("Azimuth (deg)")
    ax1.set_ylabel("Radial speed (m/s)")
    ax1.set_title(f"(a) Detections of frame {args.example_frame}, {args.example_sequence}")
    ax1.legend(loc="lower left", fontsize=7.5)
    for rows in series.values():  # one thin neutral line per sequence (colour means class)
        t = (np.array([r["frame"] for r in rows]) - rows[0]["frame"]) / FPS
        ax2.plot(t, [r["speed"] for r in rows], lw=0.8, color=INK_MUTED)
    ax2.axhline(PARKED_BELOW_M_PER_S, color=INK, lw=0.8, ls=":")
    ax2.text(0.3, PARKED_BELOW_M_PER_S + 0.01, "parked if 95 % of frames are below this",
             fontsize=7.5, color=INK_SECONDARY)  # fmt: skip
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Estimated own speed (m/s)")
    ax2.set_title(f"(b) Own speed in every frame, {len(series)} sequences")
    fig_out = REPO / "reports" / "figures" / "ego_speed.png"
    fig.savefig(fig_out)
    plt.close(fig)
    print(f"wrote {fig_out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
