import io
import os
import zipfile

import pytest

from radar_perception import archive as archive_mod
from radar_perception.archive import Archive, safe_destination


class LocalSource:
    """Stands in for the remote archive: serves byte ranges from memory."""

    def __init__(self, data: bytes):
        self.data = bytearray(data)
        self.size = len(data)
        self.reads = 0
        self.downloads = 0

    def read(self, start, length):
        self.reads += 1
        return bytes(self.data[start : start + length])

    def download(self, start, length, dest, progress=None):
        self.downloads += 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(bytes(self.data[start : start + length]))


def make_zip(files, compression=zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compression) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def sample_files():
    # Labels of seqA come first and the large frames after them, so seqA's labels lie
    # well before the cached tail of the archive and must come from a downloaded span.
    files = {}
    for i in range(5):
        files[f"Automotive/seqA/text_labels/{i:010d}.csv"] = f"{i},0,1.5,{i}.0,0.6,0.6\n".encode()
    for i in range(3):
        files[f"Automotive/seqA/radar_raw_frame/{i:06d}.mat"] = os.urandom(50_000)
    for i in range(2):
        files[f"Automotive/seqB/text_labels/{i:010d}.csv"] = f"{i},2,0.0,9.0,2.0,4.5\n".encode()
    return files


@pytest.fixture
def small_tail(monkeypatch):
    # Keep the cached tail small so entries really come from downloaded spans.
    monkeypatch.setattr(archive_mod, "TAIL_BYTES", 4096)


def test_fetch_one_folder_matches_the_original_files(tmp_path, small_tail):
    files = sample_files()
    src = LocalSource(make_zip(files))
    arc = Archive(src, tmp_path / "cache")
    infos = [i for i in arc.infos if "/seqA/text_labels/" in i.filename]

    assert len(arc.spans_for(infos)) == 1  # written one after another, so one span

    rows = arc.fetch(infos, tmp_path / "raw", strip_prefix="Automotive")
    assert len(rows) == 5
    for name, data in files.items():
        out = tmp_path / "raw" / name.removeprefix("Automotive/")
        assert out.exists() == ("/seqA/text_labels/" in name)
        if out.exists():
            assert out.read_bytes() == data
    assert arc.raw.remote_reads == 0  # everything came from the tail cache or the span
    assert not list((tmp_path / "cache").glob("part_*"))  # span files removed after use
    arc.close()


def test_corrupted_bytes_are_caught_by_crc(tmp_path, small_tail):
    files = sample_files()
    src = LocalSource(make_zip(files, compression=zipfile.ZIP_STORED))
    arc = Archive(src, tmp_path / "cache")
    target = next(i for i in arc.infos if i.filename.endswith("seqA/text_labels/0000000002.csv"))
    _, end = arc._ranges[target.filename]
    src.data[end - 2] ^= 0xFF  # flip one byte of the stored file content

    with pytest.raises(zipfile.BadZipFile):
        arc.fetch([target], tmp_path / "raw", strip_prefix="Automotive")
    arc.close()


def test_unsafe_names_are_refused(tmp_path):
    with pytest.raises(ValueError):
        safe_destination(tmp_path, "../outside.csv")
    with pytest.raises(ValueError):
        safe_destination(tmp_path, "/absolute/outside.csv")
    dest, rel = safe_destination(tmp_path, "Automotive/seqA/a.csv", "Automotive")
    assert rel == "seqA/a.csv"
    assert dest == (tmp_path / "seqA" / "a.csv").resolve()
