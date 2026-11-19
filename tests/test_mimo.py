from pathlib import Path

import numpy as np
import pytest

from radar_perception.cube import (
    ProcessingConfig,
    channel_power,
    doppler_fft,
    range_fft,
    speed_axis_m_per_s,
)
from radar_perception.mimo import (
    compensate_tdm,
    doppler_bin_hz,
    estimate_angle,
    unwrap_speed,
    virtual_array,
)
from radar_perception.radar_config import RadarConfig
from radar_perception.simulate import Target, simulate_frame

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")


@pytest.fixture(scope="module")
def pc():
    return ProcessingConfig()


def strongest_cell(cfg, pc, adc):
    rd = doppler_fft(range_fft(adc, pc), pc)
    i, j = np.unravel_index(np.argmax(channel_power(rd)), rd.shape[:2])
    return rd[i, j], doppler_bin_hz(pc.doppler_n_fft, cfg.loop_time_s)[j], j


def angle(cfg, pc, snapshot, f_d, **kw):
    return estimate_angle(
        snapshot, f_d, cfg.chirp_duration_s, cfg.element_spacing_wavelengths, **kw
    )


def test_virtual_array_order():
    snap = np.arange(8).reshape(4, 2)  # [rx, tx]
    assert virtual_array(snap).tolist() == [0, 2, 4, 6, 1, 3, 5, 7]
    assert virtual_array(snap, "tx1_first").tolist() == [1, 3, 5, 7, 0, 2, 4, 6]


@pytest.mark.parametrize("az", [-35.0, -10.0, 0.0, 20.0, 40.0])
def test_angle_of_a_moving_target_after_correction(cfg, pc, az):
    snap, f_d, _ = strongest_cell(cfg, pc, simulate_frame(cfg, [Target(12.0, 5.0, az)]))
    est = angle(cfg, pc, snap, f_d, mode="auto")
    assert est["wrapped"] is False
    assert abs(est["angle_deg"] - az) < 1.0


def test_correction_matters_for_a_fast_target(cfg, pc):
    snap, f_d, _ = strongest_cell(cfg, pc, simulate_frame(cfg, [Target(12.0, 6.0, 25.0)]))
    without = angle(cfg, pc, snap, f_d, mode="none")
    with_fix = angle(cfg, pc, snap, f_d, mode="no_wrap")
    assert abs(with_fix["angle_deg"] - 25.0) < abs(without["angle_deg"] - 25.0)
    assert with_fix["peak_power"] > without["peak_power"]


def test_wrapped_speed_is_detected_and_unwrapped(cfg, pc):
    v_true, az = 10.0, -15.0  # faster than the +-8.1 m/s limit
    adc = simulate_frame(cfg, [Target(14.0, v_true, az)])
    snap, f_d, j = strongest_cell(cfg, pc, adc)
    v_measured = speed_axis_m_per_s(cfg, pc)[j]
    assert v_measured < 0  # wrapped to the other side
    est = angle(cfg, pc, snap, f_d, mode="auto")
    assert est["wrapped"] is True
    assert abs(est["angle_deg"] - az) < 1.0
    v = unwrap_speed(v_measured, est["wrapped"], cfg.max_speed_m_per_s)
    assert abs(v - v_true) <= cfg.speed_resolution_m_per_s


@pytest.mark.parametrize("v_true, wraps", [(5.0, False), (-3.0, False), (10.0, True)])
def test_wrap_test_on_data_already_corrected_with_the_measured_speed(cfg, pc, v_true, wraps):
    # Mimic a recording whose TX2 motion phase was removed using the measured (possibly
    # wrapped) Doppler bin: a wrapped target keeps a leftover phase of pi.
    az = 12.0
    snap, f_d, _ = strongest_cell(cfg, pc, simulate_frame(cfg, [Target(10.0, v_true, az)]))
    pre = compensate_tdm(snap, f_d, cfg.chirp_duration_s)
    est = angle(cfg, pc, pre, f_d, mode="auto", motion_phase=False)
    assert est["wrapped"] is wraps
    assert abs(est["angle_deg"] - az) < 1.0
    # Correcting such data a second time biases the angle, more for faster targets.
    twice = angle(cfg, pc, pre, f_d, mode="no_wrap", motion_phase=True)
    if not wraps:
        assert abs(twice["angle_deg"] - az) > 1.0


def test_wrong_virtual_order_gives_a_weaker_peak(cfg, pc):
    # Not 30 degrees: there the phase across 4 antennas is exactly 2 pi and the two
    # transmitter blocks can be swapped without any change.
    snap, f_d, _ = strongest_cell(cfg, pc, simulate_frame(cfg, [Target(9.0, 1.0, 20.0)]))
    right = angle(cfg, pc, snap, f_d, mode="no_wrap", order="tx0_first")
    wrong = angle(cfg, pc, snap, f_d, mode="no_wrap", order="tx1_first")
    assert right["peak_power"] > wrong["peak_power"]
    assert right["angle_deg"] > 0  # positive angle = positive x in the simulator
