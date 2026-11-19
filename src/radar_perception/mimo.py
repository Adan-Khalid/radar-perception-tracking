"""Direction of arrival with two transmitters taking turns (TDM-MIMO).

Each of the 2 transmitters is heard by the 4 receivers, giving 8 virtual antennas in a line at
half-wavelength spacing. A target at azimuth theta adds a phase step 2 pi d sin(theta) from one
virtual antenna to the next, so an FFT across the 8 antennas gives an angle spectrum.

The catch: the two transmitters do not fire at the same time. The second one fires one chirp
(60 us) after the first, and a moving target has moved in between. That adds an extra phase
2 pi f_D T_chirp to every antenna of the second transmitter, which bends the angle spectrum.
It is removed using the target's Doppler frequency f_D from the Doppler FFT.

If the target is faster than the speed limit, its Doppler bin is wrapped: the true f_D differs
from the bin's by a whole number k of 1 / Tc. With Tc = 2 T_chirp the correction is then off by
k pi, which only matters for odd k. Both cases are tried and the one with the stronger, sharper
angle peak wins; it also tells whether the speed wrapped.
"""

from __future__ import annotations

import numpy as np


def virtual_array(snapshot: np.ndarray, order: str = "tx0_first") -> np.ndarray:
    """(..., n_rx, n_tx) to (..., n_rx * n_tx), virtual index = tx * n_rx + rx."""
    if order == "tx1_first":
        snapshot = snapshot[..., ::-1]
    elif order != "tx0_first":
        raise ValueError(f"unknown virtual order {order!r}")
    moved = np.moveaxis(snapshot, -1, -2)  # (..., n_tx, n_rx)
    return moved.reshape(*moved.shape[:-2], -1)


def compensate_tdm(
    snapshot: np.ndarray,
    doppler_hz: np.ndarray | float,
    chirp_duration_s: float,
    delayed_tx: int = 1,
    wrapped: bool = False,
    motion_phase: bool = True,
) -> np.ndarray:
    """Remove the motion phase of the later transmitter. snapshot: (..., n_rx, n_tx).

    doppler_hz is the Doppler frequency of the bin (the data's own phase rate, no sign
    convention applied); it broadcasts against snapshot[..., 0, 0]. wrapped=True adds pi, the
    case of an odd number of wraps. motion_phase=False skips the 2 pi f_D T_chirp term, for data
    in which that phase has already been removed using the measured (possibly wrapped) speed:
    there only the leftover pi of a wrapped target remains.
    """
    phase = 2 * np.pi * np.asarray(doppler_hz) * chirp_duration_s * float(motion_phase)
    phase = phase + (np.pi if wrapped else 0.0)
    out = np.array(snapshot, dtype=complex, copy=True)
    out[..., delayed_tx] *= np.exp(-1j * phase)[..., None]
    return out


def angle_spectrum(virtual: np.ndarray, n_fft: int = 256) -> np.ndarray:
    """Power of the FFT across the virtual antennas, zero angle in the centre."""
    spec = np.fft.fftshift(np.fft.fft(virtual, n=n_fft, axis=-1), axes=-1)
    return np.abs(spec) ** 2


def angle_axis_deg(n_fft: int, spacing_wavelengths: float, sign: int = 1) -> np.ndarray:
    """Azimuth of each angle bin; sin(theta) = (spatial frequency) / spacing."""
    u = np.fft.fftshift(np.fft.fftfreq(n_fft)) / spacing_wavelengths
    return sign * np.degrees(np.arcsin(np.clip(u, -1.0, 1.0)))


def doppler_bin_hz(n_fft: int, loop_time_s: float) -> np.ndarray:
    """Doppler frequency of each (centred) Doppler bin, in the data's own phase direction."""
    return np.fft.fftshift(np.fft.fftfreq(n_fft, d=loop_time_s))


def estimate_angle(
    snapshot: np.ndarray,
    doppler_hz: float,
    chirp_duration_s: float,
    spacing_wavelengths: float,
    n_fft: int = 256,
    order: str = "tx0_first",
    delayed_tx: int = 1,
    sign: int = 1,
    mode: str = "auto",
    motion_phase: bool = True,
) -> dict:
    """Angle of one range-Doppler cell. snapshot: (n_rx, n_tx).

    mode: "none" (no correction), "no_wrap", "wrap", or "auto" (pick the stronger peak of
    no_wrap and wrap). motion_phase is passed to compensate_tdm. Returns angle, peak power,
    and whether the wrapped case was chosen.
    """
    axis = angle_axis_deg(n_fft, spacing_wavelengths, sign)

    def peak(wrapped: bool | None):
        snap = snapshot
        if wrapped is not None:
            snap = compensate_tdm(
                snapshot, doppler_hz, chirp_duration_s, delayed_tx, wrapped, motion_phase
            )
        p = angle_spectrum(virtual_array(snap, order), n_fft)
        i = int(np.argmax(p))
        return {"angle_deg": float(axis[i]), "peak_power": float(p[i]), "wrapped": wrapped}

    if mode == "none":
        return peak(None)
    if mode == "no_wrap":
        return peak(False)
    if mode == "wrap":
        return peak(True)
    if mode == "auto":
        a, b = peak(False), peak(True)
        return a if a["peak_power"] >= b["peak_power"] else b
    raise ValueError(f"unknown mode {mode!r}")


def estimate_angles(
    snapshots: np.ndarray,
    doppler_hz: np.ndarray,
    chirp_duration_s: float,
    spacing_wavelengths: float,
    n_fft: int = 256,
    order: str = "tx0_first",
    delayed_tx: int = 1,
    sign: int = 1,
    tdm_correction: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Angles of many cells at once. snapshots: (n, n_rx, n_tx); doppler_hz: (n,).

    With tdm_correction, each cell gets the TX2 motion-phase correction and the wrap test
    (as estimate_angle with mode="auto"); without, the plain angle FFT. Returns the angles in
    degrees and, per cell, whether the wrapped case was chosen (all False without correction).
    """
    axis = angle_axis_deg(n_fft, spacing_wavelengths, sign)
    if len(snapshots) == 0:
        return np.zeros(0), np.zeros(0, dtype=bool)
    if not tdm_correction:
        p = angle_spectrum(virtual_array(snapshots, order), n_fft)
        return axis[np.argmax(p, axis=-1)], np.zeros(len(snapshots), dtype=bool)
    spectra = [
        angle_spectrum(
            virtual_array(
                compensate_tdm(snapshots, doppler_hz, chirp_duration_s, delayed_tx, w), order
            ),
            n_fft,
        )
        for w in (False, True)
    ]
    peak = np.stack([s.max(axis=-1) for s in spectra])  # (2, n)
    wrapped = peak[1] > peak[0]
    best = np.where(wrapped[:, None], spectra[1], spectra[0])
    return axis[np.argmax(best, axis=-1)], wrapped


def unwrap_speed(speed_m_per_s: float, wrapped: bool, max_speed_m_per_s: float) -> float:
    """If the angle test says the speed wrapped once, move it to the nearest alias outside."""
    if not wrapped:
        return speed_m_per_s
    return speed_m_per_s - np.sign(speed_m_per_s) * 2 * max_speed_m_per_s
