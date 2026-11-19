"""Write the radar limits implied by the recorded chirp settings.

Output: reports/data/radar_limits.csv (quantity, value, unit, formula). The values come from
configs/radar.yaml through radar_perception.radar_config, so they change if a setting changes.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from radar_perception.radar_config import RadarConfig

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports" / "data" / "radar_limits.csv"

ROWS = [
    ("wavelength_mm", "Wavelength", "mm", "c / f0", 3),
    ("sampled_bandwidth_mhz", "Bandwidth swept while sampling", "MHz", "S * N / fs", 1),
    ("range_resolution_m", "Range resolution", "m", "c / (2 B)", 3),
    ("max_range_m", "Maximum range (complex samples)", "m", "fs * c / (2 S)", 2),
    ("loop_time_us", "Time between chirps of one transmitter", "us", "n_tx * T_chirp", 1),
    ("max_speed_m_per_s", "Maximum unambiguous speed (+-)", "m/s", "lambda / (4 Tc)", 2),
    ("speed_resolution_m_per_s", "Speed resolution", "m/s", "lambda / (2 L Tc)", 4),
    ("n_virtual", "Virtual antennas", "", "n_tx * n_rx", 0),
    ("angle_resolution_deg", "Angle resolution at boresight", "deg", "1 / (N_v d)", 1),
    ("active_frame_time_ms", "Chirping time per frame", "ms", "L * Tc", 2),
    ("frame_period_ms", "Frame period", "ms", "from config", 2),
]


def main() -> int:
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    limits = cfg.limits()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["quantity", "value", "unit", "formula"])
        for key, name, unit, formula, digits in ROWS:
            value = limits[key]
            w.writerow([name, f"{value:.{digits}f}", unit, formula])
            print(f"{name:42s} {value:10.{digits}f} {unit}")
    print(f"wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
