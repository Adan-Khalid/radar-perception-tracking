"""The radar's own velocity from the Doppler of still objects.

Seen from a radar moving with velocity (v_x, v_y) (x lateral, y forward), a still object at
azimuth theta has radial speed

    v_r = -(v_x sin(theta) + v_y cos(theta))

(negative = getting closer, the sign convention of this project). Every still point in a frame
lies on that curve; moving objects do not. A robust fit (RANSAC: fit to random pairs of points,
keep the fit most points agree with, then refit by least squares on those) recovers (v_x, v_y)
and marks which points are still. A parked radar gives (0, 0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EgoFit:
    vx: float
    vy: float
    inliers: np.ndarray  # bool per point: consistent with a still world
    rms_residual: float

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))


def design_matrix(angle_deg: np.ndarray) -> np.ndarray:
    th = np.radians(angle_deg)
    return -np.column_stack([np.sin(th), np.cos(th)])


def fit_ego_velocity(
    angle_deg: np.ndarray,
    speed_m_per_s: np.ndarray,
    threshold_m_per_s: float = 0.15,
    iterations: int = 200,
    min_points: int = 8,
    seed: int = 0,
) -> EgoFit | None:
    """RANSAC fit of the radar velocity. Returns None with too few points."""
    a = np.asarray(angle_deg, dtype=float)
    v = np.asarray(speed_m_per_s, dtype=float)
    if len(v) < min_points:
        return None
    A = design_matrix(a)
    rng = np.random.default_rng(seed)
    best = np.zeros(len(v), dtype=bool)
    for _ in range(iterations):
        i, j = rng.choice(len(v), size=2, replace=False)
        sub = A[[i, j]]
        if abs(np.linalg.det(sub)) < 1e-3:  # two points at nearly the same angle
            continue
        guess = np.linalg.solve(sub, v[[i, j]])
        inliers = np.abs(A @ guess - v) <= threshold_m_per_s
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < min_points:
        return None
    sol, *_ = np.linalg.lstsq(A[best], v[best], rcond=None)
    inliers = np.abs(A @ sol - v) <= threshold_m_per_s
    rms = float(np.sqrt(np.mean((A[inliers] @ sol - v[inliers]) ** 2)))
    return EgoFit(vx=float(sol[0]), vy=float(sol[1]), inliers=inliers, rms_residual=rms)
