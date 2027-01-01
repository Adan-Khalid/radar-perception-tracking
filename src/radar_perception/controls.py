"""A fairer baseline for the tracker: nearest neighbour with the same track management.

NearestNeighbourTracker (tracker.py) links a cluster to the previous frame only: one missed frame
starts a new ID, and every cluster is reported at once. The Kalman tracker confirms tracks and
bridges missed frames. This baseline does both too, with the same settings, but has no motion
model and no speed. Comparing the three separates filtering from track management.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .tracker import TrackerConfig


class ManagedNearestNeighbourTracker:
    def __init__(self, cfg: TrackerConfig, max_distance_m: float = 1.5):
        self.cfg = cfg
        self.max_distance_m = max_distance_m
        self.tracks: list[dict] = []
        self.next_id = 1

    def step(self, frame: int, measurements: np.ndarray) -> list[dict]:
        cfg = self.cfg
        pos = measurements[:, :2] if len(measurements) else np.zeros((0, 2))
        assigned_t, assigned_m = set(), set()
        for t in self.tracks:
            t["age"] += 1
        if len(pos) and self.tracks:
            last = np.array([t["xy"] for t in self.tracks])
            d = np.linalg.norm(last[:, None, :] - pos[None, :, :], axis=2)
            rows, cols = linear_sum_assignment(np.where(d <= self.max_distance_m, d, 1e9))
            for i, j in zip(rows, cols, strict=True):
                if d[i, j] <= self.max_distance_m:
                    self.tracks[i].update(xy=pos[j], hits=self.tracks[i]["hits"] + 1, misses=0)
                    assigned_t.add(i)
                    assigned_m.add(j)
        for i, t in enumerate(self.tracks):
            if i not in assigned_t:
                t["misses"] += 1
            if t["hits"] >= cfg.confirm_hits and t["age"] <= cfg.confirm_window:
                t["confirmed"] = True
        self.tracks = [
            t
            for t in self.tracks
            if (t["confirmed"] and t["misses"] < cfg.max_misses)
            or (not t["confirmed"] and t["age"] < cfg.confirm_window)
        ]
        for j in range(len(pos)):
            if j not in assigned_m:
                new = {"id": self.next_id, "xy": pos[j], "hits": 1, "misses": 0, "age": 1}
                self.tracks.append({**new, "confirmed": False})
                self.next_id += 1
        return [
            {"track_id": t["id"], "x_m": float(t["xy"][0]), "y_m": float(t["xy"][1])}
            for t in self.tracks
            if t["confirmed"] and t["misses"] == 0
        ]
