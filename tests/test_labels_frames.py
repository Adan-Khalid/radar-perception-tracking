import struct

import numpy as np
import pytest
import scipy.io

from radar_perception.frames import jpeg_size, load_frame
from radar_perception.labels import read_label_file, read_sequence_labels


def test_label_rows_parse_both_number_styles(tmp_path):
    p = tmp_path / "0000000102.csv"
    p.write_text("12.00,0.00,0.97,4.15,0.70,0.70\n1,80,1.61,5.30,0.6,1.7\n", encoding="utf-8")
    rows = read_label_file(p)
    assert [(r.frame, r.uid, r.class_name) for r in rows] == [
        (102, 12, "pedestrian"),
        (102, 1, "cyclist"),
    ]
    assert rows[1].y == pytest.approx(5.30)


def test_fractional_ids_are_rejected(tmp_path):
    p = tmp_path / "0000000001.csv"
    p.write_text("1.5,0,0,1,0.7,0.7\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_label_file(p)


def test_empty_label_file_means_no_objects(tmp_path):
    d = tmp_path / "text_labels"
    d.mkdir()
    (d / "0000000003.csv").write_text("", encoding="utf-8")
    (d / "0000000004.csv").write_text("7,2,0,9,1.8,4.5\n", encoding="utf-8")
    frames, objects = read_sequence_labels(d)
    assert frames == [3, 4]
    assert [o.frame for o in objects] == [4]


def test_load_frame_returns_the_single_variable(tmp_path):
    x = (np.arange(24) + 1j * np.arange(24)).reshape(2, 3, 4)
    scipy.io.savemat(tmp_path / "000001.mat", {"adcData": x})
    name, y = load_frame(tmp_path / "000001.mat")
    assert name == "adcData"
    assert np.array_equal(y, x)


def test_jpeg_size_reads_the_frame_header(tmp_path):
    # Minimal JPEG: SOI, an APP0 segment, then a baseline SOF0 with height 1080, width 1440.
    app0 = (
        b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    )
    sof0 = b"\xff\xc0" + struct.pack(">HBHH", 11, 8, 1080, 1440) + b"\x01\x01\x11\x00"
    p = tmp_path / "0000000000.jpg"
    p.write_bytes(b"\xff\xd8" + app0 + sof0 + b"\xff\xd9")
    assert jpeg_size(p) == (1440, 1080)
