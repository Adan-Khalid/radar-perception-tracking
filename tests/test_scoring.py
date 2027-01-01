"""Known-answer tests of the scoring scripts on one small made-up recording of 60 frames.

- Person 1 walks away at 1.5 m/s with two radar points exactly on the label.
- Person 2 does the same further out, but its points lie 2 m behind the label: outside the
  detection gate (1 m) and outside the track gate (1.5 m for a person), so it is never found and
  its track is a false one.
- Person 3 stands still and has no points: it counts among all objects, not among moving ones.
"""

import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import evaluate_detection  # noqa: E402
import run_tracking  # noqa: E402
import score_controls  # noqa: E402
import summarise_final  # noqa: E402

from radar_perception.cluster import ClusterConfig  # noqa: E402
from radar_perception.cube import ProcessingConfig  # noqa: E402
from radar_perception.labels import range_rates, read_sequence_labels  # noqa: E402
from radar_perception.radar_config import RadarConfig  # noqa: E402
from radar_perception.tracker import TrackerConfig  # noqa: E402

SEQ, FRAMES = "2019_05_29_made_up", 60


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    shutil.copytree(REPO / "configs", root / "configs")
    labels = root / "data" / "raw" / SEQ / "text_labels"
    labels.mkdir(parents=True)
    (root / "data" / "cache").mkdir(parents=True)
    rows = []
    for k in range(1, FRAMES + 1):
        step = 0.05 * k  # 1.5 m/s at 30 frames per second
        people = [(1, 0.0, 10 + step), (2, 0.0, 18 + step), (3, 4.0, 4.0)]
        text = "\n".join(f"{uid},0,{x},{y},0.7,0.7" for uid, x, y in people)
        (labels / f"{k:010d}.csv").write_text(text + "\n", encoding="utf-8")
        rows += [(k, 10 + step)] * 2 + [(k, 20 + step)] * 2
    frame, rng = np.array(rows, dtype=float).T
    zero = np.zeros(len(rng))
    points = {
        "frame": frame.astype(int), "range_m": rng, "speed_m_per_s": zero + 1.5,
        "angle_deg": zero, "x_m": zero, "y_m": rng, "power_db": zero + 60, "snr_db": zero + 20,
        "range_bin": zero, "doppler_bin": zero, "wrapped": zero.astype(bool),
        "fft_time_s": np.ones(FRAMES), "detect_time_s": np.ones(FRAMES),
    }  # fmt: skip
    for method in ("ca", "os"):
        np.savez(root / "data" / "cache" / f"points_{SEQ}_{method}.npz", **points)
    patch = pytest.MonkeyPatch()
    for module in (evaluate_detection, run_tracking, score_controls, summarise_final):
        patch.setattr(module, "REPO", root)
        for name, path in (("RAW", root / "data" / "raw"), ("CACHE", root / "data" / "cache")):
            if hasattr(module, name):
                patch.setattr(module, name, path)
    patch.setattr(evaluate_detection, "OUT", root / "reports" / "detection")
    patch.setattr(run_tracking, "OUT", root / "reports" / "tracking")
    yield root
    patch.undo()


def table(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # no cyclists or cars in this recording
def test_detection_counts_only_points_inside_the_gate(world):
    evaluate_detection.main([SEQ, "--tag", "t"])
    rows = table(world / "reports" / "detection" / "t" / "recall_by_sequence.csv")
    got = {(r["method"], r["motion"]): (int(r["objects"]), int(r["found"])) for r in rows}
    for method in ("ca", "os"):
        assert got[method, "moving"] == (2 * FRAMES, FRAMES)  # person 1 always, person 2 never
        assert got[method, "still"] == (FRAMES, 0)


def test_tracking_counts(world):
    run_tracking.main(["--sequences", SEQ, "--tag", "t"])
    rows = table(world / "reports" / "tracking" / "t" / "per_sequence.csv")
    late = 4  # a track is confirmed, and reported, at its fifth hit
    for r in rows:
        first = 0 if r["tracker"] == "nearest neighbour" else late
        everyone = 3 if r["view"] == "all" else 2
        assert float(r["num_objects"]) == everyone * FRAMES
        assert float(r["num_misses"]) == (everyone - 1) * FRAMES + first
        assert float(r["num_false_positives"]) == FRAMES - first
        assert float(r["num_switches"]) == 0
        assert float(r["idtp"]) == FRAMES - first


def test_summary_uses_every_kind_of_error(world):
    path = world / "reports" / "classification" / "c" / "predictions_tracks.csv"
    path.parent.mkdir(parents=True)
    pairs = [("pedestrian", "pedestrian"), ("cyclist", "cyclist"), ("car", "cyclist")]
    lines = [f"forest,{SEQ},{i},{y},{p}" for i, (y, p) in enumerate(pairs)]
    path.write_text("\n".join(["model,sequence,track_id,label,predicted", *lines, ""]))
    (world / "reports" / "final").mkdir(parents=True)
    summarise_final.main(["--tag", "t", "--classification-tag", "c"])
    rows = table(world / "reports" / "final" / "t_summary.csv")
    value = {(r["metric"], r["method"]): float(r["value"]) for r in rows}
    assert value["detection recall, moving objects", "os"] == pytest.approx(0.5)
    # Nearest neighbour, all objects: 120 misses and 60 false tracks on 180 objects.
    assert value["tracking MOTA, all objects", "nearest neighbour"] == pytest.approx(0.0)
    # IDTP 60, IDFP 60, IDFN 120.
    assert value["tracking IDF1, all objects", "nearest neighbour"] == pytest.approx(0.4)
    # F1 per class: 1, 2/3 and 0.
    assert value["classification macro-F1, tracks", "forest"] == pytest.approx(5 / 9, abs=1e-3)


def test_controls_score_like_the_main_script(world):
    cfg = RadarConfig.from_yaml(world / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(world / "configs" / "pipeline.yaml")
    tc = TrackerConfig(confirm_hits=5, confirm_window=8, max_misses=8, report_coasting_frames=0)
    rows = score_controls.score(SEQ, "published", pc, cfg, ClusterConfig(eps_m=1.0), tc)
    by_name = {r["tracker"]: r for r in rows}
    assert by_name["nearest neighbour"]["num_false_positives"] == FRAMES
    assert by_name[score_controls.MANAGED]["num_false_positives"] == FRAMES - 4
    assert by_name[score_controls.MANAGED]["idtp"] == FRAMES - 4
    total = score_controls.pooled([by_name["nearest neighbour"]])
    assert total["mota"] == pytest.approx(0.0)
    assert total["idf1"] == pytest.approx(0.4)


def test_label_speed_is_right_at_both_ends_of_a_track(world):
    _, objects = read_sequence_labels(world / "data" / "raw" / SEQ / "text_labels")
    rates = range_rates(objects, 30.0)
    walking = [rates[1, k] for k in range(1, FRAMES + 1)]
    assert walking == pytest.approx([1.5] * FRAMES)
