"""Count labelled objects and tracks per sequence and per recording day.

Reads data/raw/<sequence>/text_labels/ for every sequence present and writes:
- reports/data/label_counts_by_sequence.csv
- reports/data/label_counts_by_day.csv
- reports/data/label_checks.csv (one row per check, per sequence)
"""

from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from radar_perception.labels import CLASS_NAMES, MAIN_CLASSES, read_sequence_labels

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
OUT = REPO / "reports" / "data"
ALL_CLASSES = list(CLASS_NAMES.values())


def summarise(seq: str) -> tuple[dict, list[dict]]:
    frames, objects = read_sequence_labels(RAW / seq / "text_labels")
    per_frame = Counter(o.frame for o in objects)
    expected = set(range(min(frames), max(frames) + 1))
    missing = sorted(expected - set(frames))

    uid_classes: dict[int, set[str]] = defaultdict(set)
    uid_frames: dict[int, list[int]] = defaultdict(list)
    sizes: dict[str, set[tuple[float, float]]] = defaultdict(set)
    for o in objects:
        uid_classes[o.uid].add(o.class_name)
        uid_frames[o.uid].append(o.frame)
        sizes[o.class_name].add((o.width, o.length))

    row = {
        "sequence": seq,
        "day": seq[:10],
        "label_files": len(frames),
        "first_frame": min(frames),
        "last_frame": max(frames),
        "missing_frames_in_range": len(missing),
        "frames_without_objects": sum(1 for f in frames if per_frame[f] == 0),
        "max_objects_in_a_frame": max(per_frame.values(), default=0),
        "x_min_m": round(min(o.x for o in objects), 2),
        "x_max_m": round(max(o.x for o in objects), 2),
        "y_min_m": round(min(o.y for o in objects), 2),
        "y_max_m": round(max(o.y for o in objects), 2),
    }
    for name in ALL_CLASSES:
        row[f"{name}_boxes"] = sum(1 for o in objects if o.class_name == name)
    for name in ALL_CLASSES:
        row[f"{name}_tracks"] = sum(1 for c in uid_classes.values() if c == {name})

    lengths = [max(f) - min(f) + 1 for f in uid_frames.values()]
    gaps = [
        (max(f) - min(f) + 1) - len(set(f)) for f in uid_frames.values()
    ]  # frames inside a track's life where the track is not labelled
    checks = [
        {
            "sequence": seq,
            "check": "uid keeps one class",
            "value": all(len(c) == 1 for c in uid_classes.values()),
        },
        {
            "sequence": seq,
            "check": "uid appears at most once per frame",
            "value": all(len(f) == len(set(f)) for f in uid_frames.values()),
        },
        {"sequence": seq, "check": "tracks", "value": len(uid_frames)},
        {"sequence": seq, "check": "shortest track (frames)", "value": min(lengths)},
        {"sequence": seq, "check": "longest track (frames)", "value": max(lengths)},
        {"sequence": seq, "check": "frames missing inside tracks", "value": sum(gaps)},
        {"sequence": seq, "check": "missing label files", "value": ";".join(map(str, missing))},
        {
            "sequence": seq,
            "check": "box sizes per class (width x length m)",
            "value": "; ".join(
                f"{k}: " + ", ".join(f"{wd:g}x{ln:g}" for wd, ln in sorted(v))
                for k, v in sorted(sizes.items())
            ),
        },
    ]
    return row, checks


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(REPO)}")


def main() -> int:
    seqs = sorted(p.parent.name for p in RAW.glob("*/text_labels"))
    if not seqs:
        print("no label folders found; run scripts/download_sequences.py --labels-only --all")
        return 1
    rows, checks = [], []
    for seq in seqs:
        r, c = summarise(seq)
        rows.append(r)
        checks.extend(c)
    write_csv(OUT / "label_counts_by_sequence.csv", rows)
    write_csv(OUT / "label_checks.csv", checks)

    days: dict[str, dict] = {}
    for r in rows:
        d = days.setdefault(r["day"], {"day": r["day"], "sequences": 0, "label_files": 0})
        d["sequences"] += 1
        d["label_files"] += r["label_files"]
        for name in ALL_CLASSES:
            for kind in ("boxes", "tracks"):
                d[f"{name}_{kind}"] = d.get(f"{name}_{kind}", 0) + r[f"{name}_{kind}"]
    write_csv(OUT / "label_counts_by_day.csv", list(days.values()))

    for d in days.values():
        main_tracks = ", ".join(f"{n} {d[f'{n}_tracks']}" for n in MAIN_CLASSES)
        print(f"{d['day']}: {d['sequences']} sequences, tracks: {main_tracks}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
