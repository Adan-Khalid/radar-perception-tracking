import datetime

import numpy as np
import pytest

from radar_perception.tracker import (
    NearestNeighbourTracker,
    Track,
    Tracker,
    TrackerConfig,
    position_covariance,
    process_noise,
    radial_speed,
    wrap_speed,
)

FPS = 30.0
V_MAX = 8.11


# Stone Soup keeps timestamps to the microsecond, so the comparisons use 25 frames per second
# (0.04 s, exact in microseconds) rather than 30 (0.0333... s, rounded).
FPS_EXACT = 25.0


def test_process_noise_matches_stone_soup():
    from stonesoup.models.transition.linear import ConstantVelocity

    dt, q = 1 / FPS_EXACT, 2.0
    ss = ConstantVelocity(noise_diff_coeff=q).covar(time_interval=datetime.timedelta(seconds=dt))
    mine = process_noise(dt, q)
    np.testing.assert_allclose(mine[np.ix_([0, 2], [0, 2])], ss, rtol=1e-12)
    np.testing.assert_allclose(mine[np.ix_([1, 3], [1, 3])], ss, rtol=1e-12)


def test_one_predict_and_update_matches_stone_soup():
    from stonesoup.models.measurement.linear import LinearGaussian
    from stonesoup.models.transition.linear import (
        CombinedLinearGaussianTransitionModel,
        ConstantVelocity,
    )
    from stonesoup.predictor.kalman import KalmanPredictor
    from stonesoup.types.detection import Detection
    from stonesoup.types.hypothesis import SingleHypothesis
    from stonesoup.types.state import GaussianState
    from stonesoup.updater.kalman import KalmanUpdater

    cfg = TrackerConfig(use_speed=False, process_noise=2.0)
    x0 = np.array([1.5, 9.0, 0.4, -1.2])
    P0 = np.diag([0.2, 0.3, 1.0, 1.5])
    z = np.array([1.53, 8.97, 0.0])
    R = position_covariance(z[0], z[1], cfg.sigma_range_m, np.radians(cfg.sigma_angle_deg))

    tracker = Tracker(cfg, FPS_EXACT)
    tracker.frame = 0
    tracker.tracks = [Track(1, x0.copy(), P0.copy(), last_frame=0)]
    tracker.step(1, z[None, :])
    mine = tracker.tracks[0]

    order = [0, 2, 1, 3]  # Stone Soup orders the state [px, vx, py, vy]
    t0 = datetime.datetime(2019, 4, 30)
    t1 = t0 + datetime.timedelta(seconds=1 / FPS_EXACT)
    model = CombinedLinearGaussianTransitionModel([ConstantVelocity(2.0), ConstantVelocity(2.0)])
    meas = LinearGaussian(ndim_state=4, mapping=(0, 2), noise_covar=R)
    prior = GaussianState(x0[order].reshape(-1, 1), P0[np.ix_(order, order)], timestamp=t0)
    pred = KalmanPredictor(model).predict(prior, timestamp=t1)
    det = Detection(z[:2].reshape(-1, 1), timestamp=t1, measurement_model=meas)
    post = KalmanUpdater(meas).update(SingleHypothesis(pred, det))

    np.testing.assert_allclose(mine.x[order], np.asarray(post.state_vector).ravel(), atol=1e-10)
    np.testing.assert_allclose(mine.P[np.ix_(order, order)], np.asarray(post.covar), atol=1e-10)


def simulate_track(start, velocity, frames, noise=(0.05, 0.05, 0.1), seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(frames):
        p = np.asarray(start) + np.asarray(velocity) * k / FPS
        vr = radial_speed(np.r_[p, velocity])
        z = np.array([p[0] + rng.normal(0, noise[0]), p[1] + rng.normal(0, noise[1]),
                      float(wrap_speed(vr + rng.normal(0, noise[2]), V_MAX))])  # fmt: skip
        out.append(z)
    return out


def run(tracker, measurements_per_frame):
    reports = []
    for k, ms in enumerate(measurements_per_frame):
        reports.append(tracker.step(k, np.atleast_2d(ms) if len(ms) else np.zeros((0, 3))))
    return reports


def test_a_walker_keeps_one_id_and_its_velocity():
    zs = simulate_track([2.0, 10.0], [0.3, 1.4], 60)
    reports = run(Tracker(TrackerConfig(), FPS), [[z] for z in zs])
    ids = {r["track_id"] for rep in reports[5:] for r in rep}
    assert ids == {1}
    last = reports[-1][0]
    assert last["vx_m_per_s"] == pytest.approx(0.3, abs=0.3)
    assert last["vy_m_per_s"] == pytest.approx(1.4, abs=0.3)


def test_tracker_unwraps_a_speed_beyond_the_limit():
    zs = simulate_track([0.0, 4.0], [0.0, 10.0], 45)  # 10 m/s away; Doppler shows about -6.2
    assert zs[0][2] < 0
    reports = run(Tracker(TrackerConfig(), FPS), [[z] for z in zs])
    assert reports[-1][0]["radial_speed_m_per_s"] == pytest.approx(10.0, abs=0.5)


def test_a_short_blip_is_never_confirmed():
    zs = simulate_track([5.0, 12.0], [1.0, 0.0], 2)  # seen in 2 frames only
    reports = run(Tracker(TrackerConfig(), FPS), [[zs[0]], [zs[1]], [], [], [], []])
    assert all(len(rep) == 0 for rep in reports)


def test_a_track_coasts_through_a_short_gap():
    zs = simulate_track([-3.0, 8.0], [0.8, 0.8], 40)
    frames = [[z] for z in zs]
    for k in range(20, 23):  # three frames without a detection
        frames[k] = []
    reports = run(Tracker(TrackerConfig(), FPS), frames)
    assert {r["track_id"] for rep in reports[5:] for r in rep} == {1}


def test_baseline_keeps_ids_for_small_steps_only():
    nn = NearestNeighbourTracker(max_distance_m=1.5)
    a = nn.step(0, np.array([[0.0, 5.0, 1.0]]))[0]["track_id"]
    b = nn.step(1, np.array([[0.1, 5.1, 1.0]]))[0]["track_id"]
    c = nn.step(2, np.array([[3.0, 9.0, 1.0]]))[0]["track_id"]
    assert a == b and c != b


def test_reports_which_cluster_updated_each_track():
    zs = simulate_track([2.0, 10.0], [0.3, 1.4], 20)
    tracker = Tracker(TrackerConfig(), FPS)
    decoy = np.array([-6.0, 15.0, 0.0])  # a far, still cluster listed first every frame
    reports = [tracker.step(k, np.vstack([decoy, z])) for k, z in enumerate(zs)]
    walker = [r for r in reports[-1] if abs(r["x_m"] - 2.0) < 1.5]
    assert walker and walker[0]["measurement_index"] == 1


@pytest.mark.parametrize("state", [(2.0, 9.0, -1.5, 3.0), (-6.0, 14.0, 4.0, -7.0)])
def test_radial_speed_derivatives_match_numerical_ones(state):
    x = np.array(state)
    z = np.array([x[0], x[1], radial_speed(x)])
    H, _, nu = Tracker(TrackerConfig(max_speed_m_per_s=V_MAX), FPS)._measurement(x, z)
    step = 1e-6
    numeric = [
        (radial_speed(x + step * e) - radial_speed(x - step * e)) / (2 * step) for e in np.eye(4)
    ]
    np.testing.assert_allclose(H[2], numeric, atol=1e-6)
    np.testing.assert_allclose(nu, 0.0, atol=1e-9)
