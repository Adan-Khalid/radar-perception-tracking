"""Headline numbers with 95 % bootstrap confidence intervals, for one scored day.

- Detection recall (moving and still objects): resampling sequences, recomputing found/objects.
- Tracking MOTA and IDF1: resampling sequences, recomputing from the raw counts
  (MOTA = 1 - (misses + false tracks + ID switches) / objects;
  IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN)).
- Classification macro-F1 per track: resampling tracks.
Frames inside one sequence are not independent, which is why sequences (not frames) are resampled.

Inputs: reports/detection/<tag>/recall_by_sequence.csv, reports/tracking/<tag>/per_sequence.csv,
reports/classification/<classification tag>/predictions_tracks.csv.
Output: reports/final/<tag>_summary.csv. Seed 0, 2,000 resamples.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from radar_perception.labels import MAIN_CLASSES

REPO = Path(__file__).resolve().parents[1]
N_BOOT = 2000
SEED = 0


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def n_objects(units: list[dict]) -> int:
    return int(sum(float(r["num_objects"]) for r in units))


def boot(units: list, stat, rng) -> tuple[float, float, float]:
    value = stat(units)
    draws = [stat([units[i] for i in rng.integers(0, len(units), len(units))])
             for _ in range(N_BOOT)]  # fmt: skip
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return value, float(lo), float(hi)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="detection and tracking run tag, e.g. test_day")
    ap.add_argument("--classification-tag", required=True)
    ap.add_argument("--exclude-sequences", nargs="*", default=[],
                    help="post-hoc only: leave these sequences out")  # fmt: skip
    args = ap.parse_args(argv)
    skip = set(args.exclude_sequences)
    rng = np.random.default_rng(SEED)
    rows = []

    det = [r for r in read(REPO / "reports" / "detection" / args.tag / "recall_by_sequence.csv")
           if r["sequence"] not in skip]  # fmt: skip
    for method in sorted({r["method"] for r in det}):
        for motion in ("moving", "still"):
            per_seq = defaultdict(lambda: [0, 0])
            for r in det:
                if r["method"] == method and r["motion"] == motion:
                    per_seq[r["sequence"]][0] += int(r["found"])
                    per_seq[r["sequence"]][1] += int(r["objects"])
            units = list(per_seq.values())

            def recall(u):
                return sum(f for f, _ in u) / max(sum(n for _, n in u), 1)

            v, lo, hi = boot(units, recall, rng)
            rows.append({"metric": f"detection recall, {motion} objects", "method": method,
                         "value": v, "ci_low": lo, "ci_high": hi, "units": len(units),
                         "unit": "sequences", "count": sum(n for _, n in units)})  # fmt: skip

    trk = [r for r in read(REPO / "reports" / "tracking" / args.tag / "per_sequence.csv")
           if r["sequence"] not in skip]  # fmt: skip
    for tracker, view in sorted({(r["tracker"], r["view"]) for r in trk}):
        units = [r for r in trk if r["tracker"] == tracker and r["view"] == view]

        def mota(u):
            obj = sum(float(r["num_objects"]) for r in u)
            err = sum(
                float(r[k])
                for r in u
                for k in ("num_misses", "num_false_positives", "num_switches")
            )
            return 1 - err / obj if obj else np.nan

        def idf1(u):
            tp = sum(float(r["idtp"]) for r in u)
            fp = sum(float(r["idfp"]) for r in u)
            fn = sum(float(r["idfn"]) for r in u)
            return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan

        for name, stat in (("MOTA", mota), ("IDF1", idf1)):
            v, lo, hi = boot(units, stat, rng)
            rows.append({"metric": f"tracking {name}, {view} objects", "method": tracker,
                         "value": v, "ci_low": lo, "ci_high": hi, "units": len(units),
                         "unit": "sequences", "count": n_objects(units)})  # fmt: skip

    cls = read(
        REPO / "reports" / "classification" / args.classification_tag / "predictions_tracks.csv"
    )
    for model in sorted({r["model"] for r in cls}):
        units = [(MAIN_CLASSES.index(r["label"]), MAIN_CLASSES.index(r["predicted"]))
                 for r in cls if r["model"] == model and r["sequence"] not in skip]  # fmt: skip

        def macro_f1(u):
            y, p = zip(*u, strict=True)
            return f1_score(y, p, labels=range(3), average="macro", zero_division=0)

        v, lo, hi = boot(units, macro_f1, rng)
        per_class = {c: sum(1 for y, _ in units if y == i) for i, c in enumerate(MAIN_CLASSES)}
        rows.append({"metric": "classification macro-F1, tracks", "method": model,
                     "value": v, "ci_low": lo, "ci_high": hi, "units": len(units),
                     "unit": "tracks",
                     "count": "; ".join(f"{c} {n}" for c, n in per_class.items())})  # fmt: skip
        for i, c in enumerate(MAIN_CLASSES):
            sub = [(y, p) for y, p in units if y == i]
            if sub:
                hit = sum(1 for y, p in sub if y == p)
                rows.append({"metric": f"classification recall, {c} tracks", "method": model,
                             "value": hit / len(sub), "ci_low": "", "ci_high": "",
                             "units": len(sub), "unit": "tracks", "count": len(sub)})  # fmt: skip

    for r in rows:
        for k in ("value", "ci_low", "ci_high"):
            if isinstance(r[k], float):
                r[k] = round(r[k], 3)
    suffix = ("_without_" + "_".join(sorted(skip))) if skip else ""
    out = REPO / "reports" / "final" / f"{args.tag}{suffix}_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            f"{r['metric']:42s} {r['method']:32s} {r['value']}  "
            f"[{r['ci_low']}, {r['ci_high']}]  n={r['units']} {r['unit']}"
        )
    print(f"wrote {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
