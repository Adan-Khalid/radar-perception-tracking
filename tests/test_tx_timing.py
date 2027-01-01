"""The timing check must tell a present motion phase from a removed one, and the managed
nearest-neighbour baseline must follow the same track rules as the Kalman tracker."""

from pathlib import Path

import numpy as np
import pytest

from radar_perception.controls import ManagedNearestNeighbourTracker
from radar_perception.cube import ProcessingConfig, channel_power
from radar_perception.mimo import compensate_tdm, doppler_bin_hz
from radar_perception.pointcloud import range_doppler_cube
from radar_perception.radar_config import RadarConfig
from radar_perception.simulate import Target, simulate_frame
from radar_perception.tracker import Tracker, TrackerConfig
from radar_perception.tx_timing import (
    best_slope,
    jump_sums,
    one_transmitter_angle_deg,
    robust_slope,
    transmitter_jump,
)

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cells():
    """Strongest cell of simulated targets at several speeds and angles, with its Doppler."""
    cfg, pc = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml"), ProcessingConfig()
    truth = [(v, az) for v in (-6.0, 2.0, 7.0) for az in (-30.0, 20.0)]
    snaps, dopplers = [], []
    for v, az in truth:
        rd = range_doppler_cube(simulate_frame(cfg, [Target(12.0, v, az)]), pc)
        i, j = np.unravel_index(np.argmax(channel_power(rd)), rd.shape[:2])
        snaps.append(rd[i, j])
        dopplers.append(doppler_bin_hz(pc.doppler_n_fft, cfg.loop_time_s)[j])
    return cfg, np.array(snaps), np.array(dopplers), np.array([az for _, az in truth])


def test_slope_is_one_with_the_phase_and_zero_without(cells):
    cfg, snaps, f_d, _ = cells
    expected = 2 * np.pi * f_d * cfg.chirp_duration_s
    removed = compensate_tdm(snaps, f_d, cfg.chirp_duration_s)
    left = np.angle(np.exp(1j * (transmitter_jump(snaps) - expected)))
    assert np.abs(left).max() < 0.05  # the jump itself, not only its slope
    assert best_slope(jump_sums(transmitter_jump(snaps), expected)) == pytest.approx(1, abs=0.03)
    assert best_slope(jump_sums(transmitter_jump(removed), expected)) == pytest.approx(0, abs=0.03)


def test_one_transmitter_angle_is_free_of_the_motion_phase(cells):
    cfg, snaps, _, az = cells
    est = one_transmitter_angle_deg(snaps, cfg.element_spacing_wavelengths)
    assert np.abs(est - az).max() < 0.5


def test_robust_slope_ignores_stray_matches():
    x = np.linspace(-5, 5, 200)
    y = 0.7 * x + 1.0
    y[::20] += 40.0
    assert robust_slope(x, y) == pytest.approx(0.7, abs=0.02)


def walk(tracker, frames, missing=()):
    """IDs reported for one person walking sideways, seen in every frame except the missing."""
    ids = []
    for k in range(frames):
        z = np.zeros((0, 3)) if k in missing else np.array([[0.05 * k, 10.0, 0.0]])
        ids += [r["track_id"] for r in tracker.step(k, z)]
    return ids


@pytest.mark.parametrize("missing", [(), range(20, 27), range(20, 28), range(3, 40)])
def test_managed_baseline_follows_the_tracker_rules(missing):
    cfg = TrackerConfig(
        use_speed=False, confirm_hits=5, confirm_window=8, max_misses=8, report_coasting_frames=0
    )
    managed = walk(ManagedNearestNeighbourTracker(cfg), 60, missing)
    kalman = walk(Tracker(cfg, 30.0), 60, missing)
    assert len(managed) == len(kalman)  # reported in the same number of frames
    assert len(set(managed)) == len(set(kalman))  # and with the same number of IDs
