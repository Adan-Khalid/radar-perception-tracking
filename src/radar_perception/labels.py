"""Per-frame object labels of the recordings.

Each frame has a CSV file named after the frame index (for example 0000000102.csv) with one
row per object and no header: uid, class, x, y, width, length. uid is the object's tracking ID
within the sequence; x (lateral) and y (forward) are the box centre in metres; width and length
are the box size in metres. Some files write integers as "12.00", so every value is read as a
float and the IDs are checked to be whole numbers.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

CLASS_NAMES = {0: "pedestrian", 2: "car", 3: "motorbike", 5: "bus", 7: "truck", 80: "cyclist"}
MAIN_CLASSES = ("pedestrian", "cyclist", "car")


@dataclass(frozen=True)
class ObjectLabel:
    frame: int
    uid: int
    class_id: int
    x: float
    y: float
    width: float
    length: float

    @property
    def class_name(self) -> str:
        return CLASS_NAMES.get(self.class_id, f"class_{self.class_id}")


def _whole(value: str, what: str, path: Path) -> int:
    f = float(value)
    if f != round(f):
        raise ValueError(f"{path}: {what} {value!r} is not a whole number")
    return int(round(f))


def frame_index(path: Path) -> int:
    return int(path.stem)


def read_label_file(path: Path) -> list[ObjectLabel]:
    frame = frame_index(path)
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for line_no, row in enumerate(csv.reader(f), start=1):
            if not row or all(not c.strip() for c in row):
                continue
            if len(row) != 6:
                raise ValueError(f"{path}:{line_no}: expected 6 values, got {len(row)}")
            rows.append(
                ObjectLabel(
                    frame=frame,
                    uid=_whole(row[0], "uid", path),
                    class_id=_whole(row[1], "class", path),
                    x=float(row[2]),
                    y=float(row[3]),
                    width=float(row[4]),
                    length=float(row[5]),
                )
            )
    return rows


def label_range_m(o: ObjectLabel) -> float:
    return float(math.hypot(o.x, o.y))


def label_azimuth_deg(o: ObjectLabel) -> float:
    """Azimuth of the box centre: 0 straight ahead, positive towards positive x."""
    return float(math.degrees(math.atan2(o.x, o.y)))


def group_by_frame(objects: list[ObjectLabel]) -> dict[int, list[ObjectLabel]]:
    out: dict[int, list[ObjectLabel]] = defaultdict(list)
    for o in objects:
        out[o.frame].append(o)
    return dict(out)


def range_rates(
    objects: list[ObjectLabel], fps: float, half_window: int = 3
) -> dict[tuple[int, int], float]:
    """Labelled range rate per (uid, frame): centred difference over +-half_window frames,
    else one-sided, else over +-1 frame. IDs repeated within a frame keep their last row."""
    rng = {(o.uid, o.frame): label_range_m(o) for o in objects}
    h = half_window
    rates = {}
    for uid, frame in rng:
        for lo, hi in ((-h, h), (0, h), (-h, 0), (-1, 1)):
            a, b = (uid, frame + lo), (uid, frame + hi)
            if a in rng and b in rng:
                rates[(uid, frame)] = (rng[b] - rng[a]) * fps / (hi - lo)
                break
    return rates


def read_sequence_labels(label_dir: Path) -> tuple[list[int], list[ObjectLabel]]:
    """All label files of one sequence: the frame indices present, and every object row."""
    files = sorted(label_dir.glob("*.csv"), key=frame_index)
    frames = [frame_index(p) for p in files]
    objects = [obj for p in files for obj in read_label_file(p)]
    return frames, objects
