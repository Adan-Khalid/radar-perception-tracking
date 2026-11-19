"""Record a fingerprint of every setting and source file before the test day is scored.

Writes reports/final/frozen_settings.txt: the time, and the SHA-256 of the configs, the package
source and the scripts used for the final run. If any of them changes after the test-day run,
the fingerprint shows it, so the test-day numbers cannot quietly come from tuned-after settings.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FILES = [
    *sorted((REPO / "configs").glob("*.yaml")),
    *sorted((REPO / "src" / "radar_perception").glob("*.py")),
    *[REPO / "scripts" / n for n in (
        "run_detection.py", "evaluate_detection.py", "run_tracking.py",
        "build_track_dataset.py", "train_classifier.py", "summarise_final.py",
    )],
]  # fmt: skip


def main() -> int:
    out = REPO / "reports" / "final" / "frozen_settings.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"frozen at {dt.datetime.now(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}", ""]
    for f in FILES:
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        lines.append(f"{digest}  {f.relative_to(REPO).as_posix()}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(REPO)} ({len(FILES)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
