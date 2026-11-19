"""Grouping moving detections into objects with DBSCAN, and scoring clusters against labels.

DBSCAN joins points that are within a distance eps of each other (directly or through a chain
of such points); min_samples sets how many neighbours a point needs to start a cluster. The
distance between two detections is either

- plain: d = sqrt(dx^2 + dy^2), position only, or
- speed-aware: d = sqrt(dx^2 + dy^2 + (w dv)^2), where dv is the speed difference and w (metres
  per m/s) says how much one m/s of speed difference counts compared with one metre.

Speed wraps around at +-v_max, so dv is circular: min(|v_i - v_j|, 2 v_max - |v_i - v_j|). A car
moving at the speed limit can show points at +7.9 and -7.9 m/s that are really neighbours.

Only moving detections (|v| >= 0.3 m/s) are clustered: the still world (walls, poles, parked
cars, ground) would otherwise form most clusters. A person standing completely still is then
only found through small body motion; that limit is reported in the evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN

from .labels import ObjectLabel


@dataclass(frozen=True)
class ClusterConfig:
    eps_m: float = 1.0
    speed_weight: float = 0.0  # metres per m/s; 0 = plain position-only distance
    min_samples: int = 1
    min_speed_m_per_s: float = 0.3

    @classmethod
    def from_dict(cls, d: dict) -> ClusterConfig:
        return cls(
            eps_m=float(d.get("eps_m", 1.0)),
            speed_weight=float(d.get("speed_weight", 0.0)),
            min_samples=int(d.get("min_samples", 1)),
            min_speed_m_per_s=float(d.get("min_speed_m_per_s", 0.3)),
        )


def circular_speed_difference(v: np.ndarray, v_max: float) -> np.ndarray:
    """Pairwise |v_i - v_j| on a circle of circumference 2 v_max."""
    d = np.abs(v[:, None] - v[None, :])
    return np.minimum(d, 2 * v_max - d)


def pairwise_distance(
    x: np.ndarray, y: np.ndarray, v: np.ndarray, speed_weight: float, v_max: float
) -> np.ndarray:
    d2 = (x[:, None] - x[None, :]) ** 2 + (y[:, None] - y[None, :]) ** 2
    if speed_weight > 0:
        d2 = d2 + (speed_weight * circular_speed_difference(v, v_max)) ** 2
    return np.sqrt(d2)


def cluster_frame(points: dict, cfg: ClusterConfig, v_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Cluster one frame's moving points. Returns (indices of moving points, cluster labels);
    label -1 marks noise (only possible with min_samples > 1)."""
    idx = np.nonzero(np.abs(points["speed_m_per_s"]) >= cfg.min_speed_m_per_s)[0]
    if len(idx) == 0:
        return idx, np.zeros(0, dtype=int)
    dist = pairwise_distance(
        points["x_m"][idx], points["y_m"][idx], points["speed_m_per_s"][idx],
        cfg.speed_weight, v_max,
    )  # fmt: skip
    labels = DBSCAN(eps=cfg.eps_m, min_samples=cfg.min_samples, metric="precomputed").fit_predict(
        dist
    )
    return idx, labels


def summarise_clusters(
    points: dict, idx: np.ndarray, labels: np.ndarray, v_max: float
) -> list[dict]:
    """One row per cluster: power-weighted centre, speed, size and strength."""
    out = []
    for c in sorted(set(labels.tolist()) - {-1}):
        m = idx[labels == c]
        w = 10 ** (points["power_db"][m] / 10)
        w = w / w.sum()
        v = points["speed_m_per_s"][m]
        ref = v[np.argmax(w)]
        v_rel = (v - ref + v_max) % (2 * v_max) - v_max  # unwrap around the strongest point
        x, y = float(w @ points["x_m"][m]), float(w @ points["y_m"][m])
        out.append({
            "x_m": x, "y_m": y, "speed_m_per_s": float(ref + w @ v_rel),
            "points": len(m), "power_db": float(points["power_db"][m].max()),
            "extent_m": float(np.max(np.hypot(points["x_m"][m] - x, points["y_m"][m] - y))),
            "speed_spread_m_per_s": float(np.sqrt(max(0.0, w @ v_rel**2 - (w @ v_rel) ** 2))),
        })  # fmt: skip
    return out


def label_gate_m(o: ObjectLabel, base_m: float = 1.0) -> float:
    """How far a cluster centre may be from a labelled box centre: base + half the box diagonal
    (larger objects are seen at their near surface, not their centre)."""
    return base_m + 0.5 * float(np.hypot(o.width, o.length))


def match(clusters: list[dict], objects: list[ObjectLabel], base_m: float = 1.0) -> dict:
    """One-to-one matching of clusters to labelled objects (Hungarian, within each label's gate).

    Returns matched pairs, how many labels were split (more than one cluster in the gate),
    and how many unmatched labels were merged (their gate holds a cluster matched to another
    label)."""
    n_c, n_o = len(clusters), len(objects)
    if n_c == 0 or n_o == 0:
        return {"pairs": [], "split": 0, "merged": 0, "errors_m": []}
    cx = np.array([c["x_m"] for c in clusters])
    cy = np.array([c["y_m"] for c in clusters])
    dist = np.hypot(cx[:, None] - np.array([o.x for o in objects])[None, :],
                    cy[:, None] - np.array([o.y for o in objects])[None, :])  # fmt: skip
    gates = np.array([label_gate_m(o, base_m) for o in objects])
    inside = dist <= gates[None, :]
    cost = np.where(inside, dist, 1e6)
    rows, cols = linear_sum_assignment(cost)
    pairs = [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if inside[r, c]]
    matched_c = {r for r, _ in pairs}
    matched_o = {c for _, c in pairs}
    split = int(sum(max(0, int(inside[:, j].sum()) - 1) for j in range(n_o)))
    merged = int(sum(1 for j in range(n_o)
                     if j not in matched_o and any(inside[i, j] for i in matched_c)))  # fmt: skip
    return {"pairs": pairs, "split": split, "merged": merged,
            "errors_m": [float(dist[r, c]) for r, c in pairs]}  # fmt: skip
