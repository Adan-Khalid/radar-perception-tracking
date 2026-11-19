"""Multi-object tracking of radar clusters.

Each track holds a constant-velocity state x = [px, py, vx, vy] (x lateral, y forward, metres
and m/s) and its covariance P. Every frame:

1. Predict: x <- F x, P <- F P F' + Q, with F the constant-velocity transition over dt and Q the
   continuous white-acceleration noise (spectral density q per axis):
   Q_axis = q [[dt^3/3, dt^2/2], [dt^2/2, dt]].
2. Gate: a cluster can only update a track if its Mahalanobis distance d^2 = nu' S^-1 nu is below
   a chi-square threshold (nu: innovation, S: its covariance).
3. Assign: one cluster per track and one track per cluster, minimising the total d^2
   (Hungarian method, a global nearest-neighbour association).
4. Update: Kalman update with the measurement z = [px, py, v_r]. The radial speed
   v_r = (px vx + py vy) / r is nonlinear in the state, so its row is linearised at the
   prediction (extended Kalman filter). Speed wraps at +-v_max, so its innovation is taken on the
   circle: a track moving away at 10 m/s matches a measured -6.2 m/s, and the track's position
   history decides which of the aliases is true. This is how the tracker unwraps speed.
5. Manage tracks: an unassigned cluster starts a tentative track; a tentative track is confirmed
   after M hits in its first N frames, else dropped; a confirmed track is deleted after K frames
   in a row without a cluster. A new cluster whose measured speed is near the wrap (|v_r| above
   alias_above_m_per_s) starts two tentative tracks, one at the measured speed and one at its
   alias v_r - sign(v_r) 2 v_max; the wrong one stops matching within a few frames and is never
   confirmed. Starting only from the measured (possibly wrapped) speed would point the track the
   wrong way, and the gate would then reject the object's own detections.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2


@dataclass(frozen=True)
class TrackerConfig:
    process_noise: float = 2.0  # q, (m/s^2)^2 per Hz: white-acceleration spectral density
    sigma_range_m: float = 0.15
    sigma_angle_deg: float = 2.0
    sigma_speed_m_per_s: float = 0.3
    use_speed: bool = True  # measure radial speed as well as position
    gate_probability: float = 0.99
    confirm_hits: int = 3  # M
    confirm_window: int = 5  # N
    max_misses: int = 8  # K, frames
    report_coasting_frames: int = 3  # report a confirmed track this long after its last hit
    init_speed_sigma_m_per_s: float = 4.0
    max_speed_m_per_s: float = 8.11  # speed wrap
    alias_above_m_per_s: float = 4.0  # also start a track at the alias of faster measured speeds

    @classmethod
    def from_dict(cls, d: dict) -> TrackerConfig:
        fields = cls.__dataclass_fields__

        def cast(k, v):
            kind = type(getattr(cls, k))
            if kind is bool and isinstance(v, str):
                return v.strip().lower() in ("1", "true", "yes")
            return kind(v)

        return cls(**{k: cast(k, v) for k, v in d.items() if k in fields})


def transition(dt: float) -> np.ndarray:
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    return F


def process_noise(dt: float, q: float) -> np.ndarray:
    """Continuous white-acceleration noise for the state order [px, py, vx, vy]."""
    a, b, c = dt**3 / 3, dt**2 / 2, dt
    Q = np.zeros((4, 4))
    for p, v in ((0, 2), (1, 3)):
        Q[p, p], Q[p, v], Q[v, p], Q[v, v] = a, b, b, c
    return q * Q


def position_covariance(px: float, py: float, sigma_r: float, sigma_theta_rad: float) -> np.ndarray:
    """Polar measurement errors (range, azimuth) mapped to x-y: J diag(sr^2, st^2) J'."""
    r = float(np.hypot(px, py))
    th = float(np.arctan2(px, py))
    J = np.array([[np.sin(th), r * np.cos(th)], [np.cos(th), -r * np.sin(th)]])
    return J @ np.diag([sigma_r**2, sigma_theta_rad**2]) @ J.T


def wrap_speed(dv: np.ndarray | float, v_max: float) -> np.ndarray | float:
    return (np.asarray(dv) + v_max) % (2 * v_max) - v_max


def radial_speed(x: np.ndarray) -> float:
    r = float(np.hypot(x[0], x[1]))
    return float((x[0] * x[2] + x[1] * x[3]) / max(r, 1e-6))


@dataclass
class Track:
    track_id: int
    x: np.ndarray
    P: np.ndarray
    last_frame: int
    hits: int = 1
    age: int = 1  # frames since birth
    misses: int = 0
    confirmed: bool = False
    history: list = field(default_factory=list)
    last_measurement: int | None = None  # index of the cluster of the last update


class Tracker:
    def __init__(self, cfg: TrackerConfig, fps: float):
        self.cfg = cfg
        self.fps = fps
        self.tracks: list[Track] = []
        self.next_id = 1
        self.frame: int | None = None
        dof = 3 if cfg.use_speed else 2
        self.gate = float(chi2.ppf(cfg.gate_probability, dof))

    # Measurement model -------------------------------------------------------------------
    def _measurement(self, x: np.ndarray, z: np.ndarray):
        """Predicted measurement, Jacobian H, noise R and innovation nu for state x and z."""
        cfg = self.cfg
        R_xy = position_covariance(z[0], z[1], cfg.sigma_range_m, np.radians(cfg.sigma_angle_deg))
        if not cfg.use_speed:
            H = np.zeros((2, 4))
            H[0, 0] = H[1, 1] = 1.0
            return H, R_xy, z[:2] - x[:2]
        r = max(float(np.hypot(x[0], x[1])), 1e-6)
        vr = radial_speed(x)
        H = np.zeros((3, 4))
        H[0, 0] = H[1, 1] = 1.0
        H[2] = [x[2] / r - vr * x[0] / r**2, x[3] / r - vr * x[1] / r**2, x[0] / r, x[1] / r]
        R = np.zeros((3, 3))
        R[:2, :2] = R_xy
        R[2, 2] = cfg.sigma_speed_m_per_s**2
        nu = np.array([z[0] - x[0], z[1] - x[1], wrap_speed(z[2] - vr, cfg.max_speed_m_per_s)])
        return H, R, nu

    # One frame ---------------------------------------------------------------------------
    def step(self, frame: int, measurements: np.ndarray) -> list[dict]:
        """measurements: (n, 3) array of cluster [x, y, radial speed]. Returns reported tracks."""
        cfg = self.cfg
        dt = 1.0 / self.fps if self.frame is None else (frame - self.frame) / self.fps
        self.frame = frame
        F, Q = transition(dt), process_noise(dt, cfg.process_noise)
        for t in self.tracks:
            t.x = F @ t.x
            t.P = F @ t.P @ F.T + Q
            t.age += 1

        n_t, n_m = len(self.tracks), len(measurements)
        cost = np.full((n_t, n_m), np.inf)
        cache = {}
        for i, t in enumerate(self.tracks):
            for j, z in enumerate(measurements):
                H, R, nu = self._measurement(t.x, z)
                S = H @ t.P @ H.T + R
                d2 = float(nu @ np.linalg.solve(S, nu))
                if d2 <= self.gate:
                    cost[i, j] = d2
                    cache[i, j] = (H, R, nu, S)
        assigned_t, assigned_m = set(), set()
        if n_t and n_m and np.isfinite(cost).any():
            rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e9))
            for i, j in zip(rows, cols, strict=True):
                if np.isfinite(cost[i, j]):
                    H, R, nu, S = cache[i, j]
                    t = self.tracks[i]
                    K = t.P @ H.T @ np.linalg.inv(S)
                    t.x = t.x + K @ nu
                    t.P = (np.eye(4) - K @ H) @ t.P
                    t.P = 0.5 * (t.P + t.P.T)
                    t.hits += 1
                    t.misses = 0
                    t.last_frame = frame
                    t.last_measurement = j
                    assigned_t.add(i)
                    assigned_m.add(j)
        for i, t in enumerate(self.tracks):
            if i not in assigned_t:
                t.misses += 1
            if not t.confirmed and t.hits >= cfg.confirm_hits and t.age <= cfg.confirm_window:
                t.confirmed = True
        self.tracks = [
            t for t in self.tracks
            if (t.confirmed and t.misses < cfg.max_misses)
            or (not t.confirmed and t.age < cfg.confirm_window)
        ]  # fmt: skip
        for j, z in enumerate(measurements):
            if j not in assigned_m:
                self.tracks.append(self._new_track(frame, z, z[2]))
                if cfg.use_speed and abs(z[2]) >= cfg.alias_above_m_per_s:
                    alias = z[2] - np.sign(z[2]) * 2 * cfg.max_speed_m_per_s
                    self.tracks.append(self._new_track(frame, z, alias))
        out = []
        for t in self.tracks:
            if t.confirmed and t.misses <= cfg.report_coasting_frames:
                out.append({
                    "track_id": t.track_id, "x_m": float(t.x[0]), "y_m": float(t.x[1]),
                    "vx_m_per_s": float(t.x[2]), "vy_m_per_s": float(t.x[3]),
                    "radial_speed_m_per_s": radial_speed(t.x), "coasting": t.misses > 0,
                    "measurement_index": t.last_measurement if t.misses == 0 else None,
                })  # fmt: skip
        return out

    def _new_track(self, frame: int, z: np.ndarray, radial_speed_m_per_s: float) -> Track:
        cfg = self.cfg
        r = max(float(np.hypot(z[0], z[1])), 1e-6)
        los = np.array([z[0], z[1]]) / r
        v0 = los * radial_speed_m_per_s if cfg.use_speed else np.zeros(2)
        P = np.zeros((4, 4))
        P[:2, :2] = position_covariance(z[0], z[1], cfg.sigma_range_m,
                                        np.radians(cfg.sigma_angle_deg))  # fmt: skip
        P[2:, 2:] = np.eye(2) * cfg.init_speed_sigma_m_per_s**2
        t = Track(self.next_id, np.array([z[0], z[1], v0[0], v0[1]]), P, frame)
        self.next_id += 1
        return t


class NearestNeighbourTracker:
    """Baseline: no filter. Each cluster takes the ID of the nearest cluster in the previous
    frame (one-to-one, within max_distance_m), otherwise a new ID. Every cluster is reported."""

    def __init__(self, max_distance_m: float = 1.5):
        self.max_distance_m = max_distance_m
        self.prev = np.zeros((0, 2))
        self.prev_ids: list[int] = []
        self.next_id = 1

    def step(self, frame: int, measurements: np.ndarray) -> list[dict]:
        pos = measurements[:, :2] if len(measurements) else np.zeros((0, 2))
        ids = [0] * len(pos)
        if len(pos) and len(self.prev):
            d = np.linalg.norm(pos[:, None, :] - self.prev[None, :, :], axis=2)
            rows, cols = linear_sum_assignment(np.where(d <= self.max_distance_m, d, 1e9))
            for i, j in zip(rows, cols, strict=True):
                if d[i, j] <= self.max_distance_m:
                    ids[i] = self.prev_ids[j]
        for i in range(len(ids)):
            if ids[i] == 0:
                ids[i] = self.next_id
                self.next_id += 1
        self.prev, self.prev_ids = pos.copy(), ids
        return [{"track_id": ids[i], "x_m": float(pos[i, 0]), "y_m": float(pos[i, 1]),
                 "radial_speed_m_per_s": float(measurements[i, 2]), "coasting": False}
                for i in range(len(ids))]  # fmt: skip
