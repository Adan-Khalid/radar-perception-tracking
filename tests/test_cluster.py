import numpy as np
import pytest

from radar_perception.cluster import (
    ClusterConfig,
    circular_speed_difference,
    cluster_frame,
    label_gate_m,
    match,
    summarise_clusters,
)
from radar_perception.labels import ObjectLabel

V_MAX = 8.11


def pts(xyv, power_db=60.0):
    a = np.asarray(xyv, dtype=float)
    return {"x_m": a[:, 0], "y_m": a[:, 1], "speed_m_per_s": a[:, 2],
            "power_db": np.full(len(a), power_db)}  # fmt: skip


def n_clusters(points, cfg):
    _, labels = cluster_frame(points, cfg, V_MAX)
    return len(set(labels.tolist()) - {-1})


def test_circular_speed_difference_wraps():
    d = circular_speed_difference(np.array([7.9, -7.9, 0.0]), V_MAX)
    assert d[0, 1] == pytest.approx(2 * V_MAX - 15.8)
    assert d[0, 2] == pytest.approx(7.9)


def test_speed_separates_two_people_side_by_side():
    # Two walkers 0.6 m apart, one coming (-1.4 m/s), one going (+1.2 m/s).
    p = pts([[0.0, 8.0, -1.4], [0.2, 8.1, -1.3], [0.6, 8.0, 1.2], [0.8, 8.1, 1.3]])
    assert n_clusters(p, ClusterConfig(eps_m=1.0, speed_weight=0.0)) == 1
    assert n_clusters(p, ClusterConfig(eps_m=1.0, speed_weight=1.0)) == 2


def test_car_across_the_speed_wrap_stays_one_object():
    p = pts([[0.0, 10.0, 7.9], [0.4, 10.3, -8.0], [0.8, 10.6, 7.7]])
    assert n_clusters(p, ClusterConfig(eps_m=1.0, speed_weight=1.0)) == 1


def test_still_points_are_not_clustered():
    p = pts([[0.0, 5.0, 0.0], [3.0, 5.0, 0.1], [6.0, 5.0, 1.0]])
    idx, labels = cluster_frame(p, ClusterConfig(), V_MAX)
    assert idx.tolist() == [2] and len(labels) == 1


def test_summary_speed_unwraps_around_the_strongest_point():
    p = pts([[0.0, 10.0, 8.0], [0.1, 10.0, -8.0]])
    p["power_db"] = np.array([60.0, 60.0])
    idx, labels = cluster_frame(p, ClusterConfig(eps_m=1.0, speed_weight=1.0), V_MAX)
    s = summarise_clusters(p, idx, labels, V_MAX)[0]
    assert abs(abs(s["speed_m_per_s"]) - 8.11) < 0.15  # near the wrap, not near 0


def test_matching_counts_splits_and_merges():
    walker = ObjectLabel(frame=0, uid=1, class_id=0, x=0.0, y=8.0, width=0.7, length=0.7)
    other = ObjectLabel(frame=0, uid=2, class_id=0, x=0.6, y=8.0, width=0.7, length=0.7)
    one_blob = [{"x_m": 0.3, "y_m": 8.0}]
    r = match(one_blob, [walker, other])
    assert len(r["pairs"]) == 1 and r["merged"] == 1
    two_pieces = [{"x_m": 0.0, "y_m": 7.8}, {"x_m": 0.1, "y_m": 8.6}]
    r = match(two_pieces, [walker])
    assert len(r["pairs"]) == 1 and r["split"] == 1
    assert label_gate_m(walker) == pytest.approx(1.0 + 0.5 * np.hypot(0.7, 0.7))
