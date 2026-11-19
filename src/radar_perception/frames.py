"""Raw radar frames and camera images of the recordings.

Each radar frame is a MATLAB .mat file holding one array of raw ADC samples. The dataset
README gives the order as samples (fast time), chirps (slow time), receivers, transmitters.
This module only reads files; it does not change the sample order.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import scipy.io


def frame_index(path: Path) -> int:
    return int(path.stem)


def mat_header(path: Path) -> str:
    """The 116-byte text header of a .mat file (says the MAT-file version)."""
    with open(path, "rb") as f:
        return f.read(116).decode("latin-1", "replace").strip()


def load_frame(path: Path) -> tuple[str, np.ndarray]:
    """Return (variable name, array) of the single data variable in a frame file."""
    header = mat_header(path)
    if "MATLAB 7.3" in header:
        raise NotImplementedError(f"{path.name} is a MAT 7.3 (HDF5) file; needs h5py")
    data = scipy.io.loadmat(path)
    names = [k for k in data if not k.startswith("__")]
    if len(names) != 1:
        raise ValueError(f"{path.name}: expected one variable, found {names}")
    return names[0], np.asarray(data[names[0]])


def jpeg_size(path: Path) -> tuple[int, int]:
    """(width, height) from a JPEG's start-of-frame marker, without an image library."""
    with open(path, "rb") as f:
        if f.read(2) != b"\xff\xd8":
            raise ValueError(f"{path.name} is not a JPEG file")
        while True:
            marker = f.read(2)
            if len(marker) < 2 or marker[0] != 0xFF:
                raise ValueError(f"{path.name}: no frame header found")
            if marker[1] in (0xD8, 0x01) or 0xD0 <= marker[1] <= 0xD7:
                continue
            (length,) = struct.unpack(">H", f.read(2))
            if 0xC0 <= marker[1] <= 0xCF and marker[1] not in (0xC4, 0xC8, 0xCC):
                _precision, height, width = struct.unpack(">BHH", f.read(5))
                return width, height
            f.seek(length - 2, 1)
