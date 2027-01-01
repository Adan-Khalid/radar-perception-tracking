"""Is the phase from the second transmitter's later firing in the samples? A check without labels.

TX2 fires one chirp after TX1. A target moving at Doppler frequency f_D gains the phase
2 pi f_D T_chirp in between, on all four TX2 antennas. Two quantities show whether it is there:

- the jump: the phase step from the last TX1 antenna to the first TX2 antenna, minus the ordinary
  step between neighbouring antennas. It grows with 2 pi f_D T_chirp if the phase is in the data
  (slope 1) and does not depend on speed if it was removed (slope 0);
- the one-transmitter angle: taken only from steps between receivers that listen to the same
  chirp, so the later firing cannot enter it. It is coarser, but free of this error.
"""

from __future__ import annotations

import numpy as np

from .mimo import virtual_array

SLOPES = np.linspace(-1.0, 2.0, 301)


def antenna_step(snapshots: np.ndarray, order: str = "tx0_first") -> np.ndarray:
    """Phase step between neighbouring receivers of the same transmitter. snapshots (n, rx, tx)."""
    v = virtual_array(snapshots, order)
    half = v.shape[-1] // 2
    a, b = v[..., :half], v[..., half:]
    steps = (a[..., 1:] * a[..., :-1].conj()).sum(-1) + (b[..., 1:] * b[..., :-1].conj()).sum(-1)
    return np.angle(steps)


def transmitter_jump(snapshots: np.ndarray, order: str = "tx0_first") -> np.ndarray:
    """Phase step from the TX1 half to the TX2 half, minus the ordinary antenna step."""
    v = virtual_array(snapshots, order)
    half = v.shape[-1] // 2
    step = antenna_step(snapshots, order)
    return np.angle(v[..., half] * v[..., half - 1].conj() * np.exp(-1j * step))


def one_transmitter_angle_deg(
    snapshots: np.ndarray, spacing_wavelengths: float, order: str = "tx0_first", sign: int = 1
) -> np.ndarray:
    u = antenna_step(snapshots, order) / (2 * np.pi * spacing_wavelengths)
    return sign * np.degrees(np.arcsin(np.clip(u, -1.0, 1.0)))


def jump_sums(jump: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Sum of exp(j (jump - k expected)) for every slope k; sums of recordings can be added."""
    return np.array([np.exp(1j * (jump - k * expected)).sum() for k in SLOPES])


def best_slope(sums: np.ndarray) -> float:
    """The slope at which the phases line up best (a constant offset does not matter)."""
    return float(SLOPES[int(np.argmax(np.abs(sums)))])


def robust_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Slope of a straight line with Huber weights, so stray matches have little say."""
    c = np.polyfit(x, y, 1)
    for _ in range(8):
        e = np.abs(y - np.polyval(c, x))
        scale = 1.345 * 1.4826 * np.median(e) + 1e-6
        c = np.polyfit(x, y, 1, w=np.sqrt(np.minimum(1.0, scale / np.maximum(e, 1e-9))))
    return float(c[0])
