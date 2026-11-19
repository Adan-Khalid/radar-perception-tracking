import numpy as np
import pytest
from scipy import stats

from radar_perception.cfar import (
    CfarConfig,
    ca_threshold_factor,
    detect,
    os_threshold_factor,
    training_footprint,
)

LOOKS = 8


def test_footprint_counts():
    fp = training_footprint((2, 4), (6, 8))
    assert fp.shape == (17, 25)
    assert fp.sum() == 17 * 25 - 5 * 9
    assert not fp[8, 12]  # the cell under test


def test_ca_factor_gives_the_design_false_alarm_rate():
    rng = np.random.default_rng(1)
    n, pfa, trials = 40, 1e-2, 200_000
    alpha = ca_threshold_factor(pfa, n, LOOKS)
    x = rng.gamma(LOOKS, size=trials)
    mean = rng.gamma(LOOKS * n, size=trials) / n  # sum of n Gamma(L) cells is Gamma(nL)
    assert np.mean(x > alpha * mean) == pytest.approx(pfa, rel=0.1)


def test_os_factor_gives_the_design_false_alarm_rate():
    rng = np.random.default_rng(2)
    n, k, pfa, trials = 40, 30, 1e-2, 100_000
    alpha = os_threshold_factor(pfa, n, k, LOOKS)
    x = rng.gamma(LOOKS, size=trials)
    z = np.sort(rng.gamma(LOOKS, size=(trials, n)), axis=1)[:, k - 1]
    assert np.mean(x > alpha * z) == pytest.approx(pfa, rel=0.1)


def test_os_factor_matches_the_exponential_closed_form():
    # For L = 1 (exponential noise) Pfa = prod_{i<k} (N - i) / (N - i + alpha).
    n, k, alpha_true = 24, 18, 6.0
    pfa = np.prod([(n - i) / (n - i + alpha_true) for i in range(k)])
    assert os_threshold_factor(float(pfa), n, k, 1) == pytest.approx(alpha_true, rel=1e-3)


@pytest.mark.parametrize("method", ["ca", "os"])
def test_noise_only_map_false_alarm_rate(method):
    rng = np.random.default_rng(3)
    cfg = CfarConfig(method=method, guard=(1, 2), train=(4, 6), pfa=1e-3, peak_grouping=False)
    maps = [rng.gamma(LOOKS, size=(128, 255)) for _ in range(6)]
    rate = np.mean([detect(m, cfg)[0].mean() for m in maps])
    assert rate == pytest.approx(1e-3, rel=0.3)


def test_os_finds_a_weak_target_that_ca_misses_next_to_a_strong_one():
    rng = np.random.default_rng(4)
    power = rng.gamma(LOOKS, size=(128, 255))
    snr = 10 ** (np.array([40.0, 16.0]) / 10)
    power[60, 100] += LOOKS * snr[0]  # strong target
    power[60, 108] += LOOKS * snr[1]  # weak target 8 Doppler bins away
    base = {"guard": (1, 2), "train": (4, 8), "pfa": 1e-5, "peak_grouping": False}
    ca = detect(power, CfarConfig(method="ca", **base))[0]
    os_ = detect(power, CfarConfig(method="os", **base))[0]
    assert ca[60, 100] and os_[60, 100]
    assert os_[60, 108] and not ca[60, 108]


def test_peak_grouping_keeps_one_cell_per_blob():
    power = np.ones((64, 64))
    power[30:33, 40:43] = 1000.0
    power[31, 41] = 2000.0
    cfg = CfarConfig(method="ca", guard=(2, 2), train=(4, 4), pfa=1e-4)
    hits, _ = detect(power, cfg)
    assert hits.sum() == 1 and hits[31, 41]


def test_threshold_rises_with_lower_pfa():
    assert ca_threshold_factor(1e-6, 100) > ca_threshold_factor(1e-3, 100)
    assert stats.f.isf(1e-3, 16, 1600) == pytest.approx(ca_threshold_factor(1e-3, 100))


def test_point_cloud_of_a_synthetic_frame():
    from pathlib import Path

    from radar_perception.cube import ProcessingConfig
    from radar_perception.pointcloud import points_from_cube, range_doppler_cube
    from radar_perception.radar_config import RadarConfig
    from radar_perception.simulate import Target, simulate_frame

    repo = Path(__file__).resolve().parents[1]
    cfg = RadarConfig.from_yaml(repo / "configs" / "radar.yaml")
    pc = ProcessingConfig()  # textbook timing, as the simulator writes it
    targets = [Target(6.0, 1.5, -20.0, 1.0), Target(15.0, -3.0, 25.0, 0.5)]
    adc = simulate_frame(cfg, targets, noise_std=0.05, seed=5)
    pts = points_from_cube(range_doppler_cube(adc, pc), cfg, pc, CfarConfig(method="os"))
    for t in targets:
        near = (
            np.hypot(
                pts["x_m"] - t.range_m * np.sin(np.radians(t.azimuth_deg)),
                pts["y_m"] - t.range_m * np.cos(np.radians(t.azimuth_deg)),
            )
            < 0.5
        )
        assert near.any()
        k = np.argmax(np.where(near, pts["power_db"], -np.inf))
        assert abs(pts["speed_m_per_s"][k] - t.speed_m_per_s) <= cfg.speed_resolution_m_per_s
