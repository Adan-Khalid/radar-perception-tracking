"""CFAR detection on the range-Doppler power map.

CFAR (constant false alarm rate): every cell under test (CUT) is compared with a threshold made
from its neighbours, so the detector adapts to the local noise and clutter level. A guard band
around the CUT is left out, so a target's own spread does not raise its threshold; the ring of
cells outside the guard band are the training cells.

- CA-CFAR (cell averaging) uses the mean of the training cells. It is optimal in uniform noise,
  but a strong target among the training cells raises the threshold and can hide a weaker one
  next to it (masking).
- OS-CFAR (ordered statistic) uses the k-th smallest training cell (here k = 0.75 N). A few
  strong cells among the training cells barely move it, so it resists masking, at a small cost
  in uniform noise.

Threshold factors come from the noise model. Each cell is the power summed over L = 8 antenna
channels of complex Gaussian noise, so it is Gamma(L) distributed (exponential when L = 1).
- CA: X / mean(training) follows an F(2L, 2LN) distribution, so the factor is its upper
  quantile at the wanted false-alarm probability.
- OS: Pfa(alpha) = E[ P(X > alpha Z_k) ], where Z_k, the k-th smallest of N training cells, has
  F(Z_k) ~ Beta(k, N - k + 1). The expectation is integrated numerically and solved for alpha.

The Doppler axis is circular (speed wraps around), so training windows wrap along it; along
range the map is mirrored at the edges.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import integrate, ndimage, optimize, stats


@dataclass(frozen=True)
class CfarConfig:
    method: str = "os"  # "ca" or "os"
    guard: tuple[int, int] = (2, 4)  # cells each side: range, Doppler
    train: tuple[int, int] = (6, 8)
    pfa: float = 1e-5
    os_rank_fraction: float = 0.75
    looks: int = 8
    peak_grouping: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> CfarConfig:
        return cls(
            method=str(d.get("method", "os")),
            guard=tuple(int(v) for v in d.get("guard", (2, 4))),
            train=tuple(int(v) for v in d.get("train", (6, 8))),
            pfa=float(d.get("pfa", 1e-5)),
            os_rank_fraction=float(d.get("os_rank_fraction", 0.75)),
            looks=int(d.get("looks", 8)),
            peak_grouping=bool(d.get("peak_grouping", True)),
        )


def training_footprint(guard: tuple[int, int], train: tuple[int, int]) -> np.ndarray:
    """Boolean window: True on training cells, False on the CUT and guard cells."""
    half = (guard[0] + train[0], guard[1] + train[1])
    fp = np.ones((2 * half[0] + 1, 2 * half[1] + 1), dtype=bool)
    fp[train[0] : train[0] + 2 * guard[0] + 1, train[1] : train[1] + 2 * guard[1] + 1] = False
    return fp


def ca_threshold_factor(pfa: float, n_train: int, looks: int = 8) -> float:
    return float(stats.f.isf(pfa, 2 * looks, 2 * looks * n_train))


def _os_pfa(alpha: float, n_train: int, rank: int, looks: int) -> float:
    beta = stats.beta(rank, n_train - rank + 1)
    noise = stats.gamma(looks)

    def integrand(u: float) -> float:
        return beta.pdf(u) * noise.sf(alpha * noise.ppf(u))

    lo, hi = beta.ppf(1e-12), beta.ppf(1 - 1e-12)
    val, _ = integrate.quad(integrand, lo, hi, points=[beta.median()], limit=200, epsabs=0)
    return val


@lru_cache(maxsize=64)
def os_threshold_factor(pfa: float, n_train: int, rank: int, looks: int = 8) -> float:
    def f(log_alpha: float) -> float:
        p = _os_pfa(np.exp(log_alpha), n_train, rank, looks)
        return np.log(max(p, 1e-300)) - np.log(pfa)

    return float(np.exp(optimize.brentq(f, np.log(1e-2), np.log(1e3), xtol=1e-6)))


def _pad(power: np.ndarray, half: tuple[int, int]) -> np.ndarray:
    p = np.pad(power, ((half[0], half[0]), (0, 0)), mode="reflect")
    return np.pad(p, ((0, 0), (half[1], half[1])), mode="wrap")


def _crop(x: np.ndarray, half: tuple[int, int]) -> np.ndarray:
    return x[half[0] : x.shape[0] - half[0], half[1] : x.shape[1] - half[1]]


def noise_estimate(power: np.ndarray, cfg: CfarConfig) -> tuple[np.ndarray, float]:
    """Noise level at every cell and the threshold factor, for the configured method."""
    fp = training_footprint(cfg.guard, cfg.train)
    n = int(fp.sum())
    half = (fp.shape[0] // 2, fp.shape[1] // 2)
    padded = _pad(power, half)
    if cfg.method == "ca":
        level = ndimage.correlate(padded, fp.astype(float) / n, mode="constant")
        alpha = ca_threshold_factor(cfg.pfa, n, cfg.looks)
    elif cfg.method == "os":
        rank = max(1, int(round(cfg.os_rank_fraction * n)))
        level = ndimage.rank_filter(padded, rank=rank - 1, footprint=fp, mode="constant")
        alpha = os_threshold_factor(cfg.pfa, n, rank, cfg.looks)
    else:
        raise ValueError(f"unknown CFAR method {cfg.method!r}")
    return _crop(level, half), alpha


def local_peaks(power: np.ndarray) -> np.ndarray:
    """Cells that are the largest in their 3 x 3 neighbourhood (Doppler wraps around)."""
    padded = _pad(power, (1, 1))
    return power >= _crop(ndimage.maximum_filter(padded, size=3, mode="constant"), (1, 1))


def detect(power: np.ndarray, cfg: CfarConfig) -> tuple[np.ndarray, np.ndarray]:
    """Detections (bool map) and the per-cell noise estimate."""
    level, alpha = noise_estimate(power, cfg)
    hits = power > alpha * level
    if cfg.peak_grouping:
        hits &= local_peaks(power)
    return hits, level
